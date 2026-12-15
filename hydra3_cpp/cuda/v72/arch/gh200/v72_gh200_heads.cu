#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "hydra3/v72/arch/gh200_opt.hpp"
#include "v72/arch/gh200/detail/gh200_ptx.cuh"

namespace hydra3::v72::gh200 {
namespace {

namespace ptx = hydra3::v72::gh200::detail;
using Bf16 = __nv_bfloat16;
using Sz = std::size_t;
using U32 = std::uint32_t;

constexpr U32 kFullMask = 0xFFFFFFFFU;
constexpr int kPmaWarps = 4;
constexpr int kPmaThreads = kPmaWarps * 32;
constexpr int kPmaMaxChunks = 2;  // 2 * 32 * 8 = 512 max width
constexpr int kPmaMaxSeq = 64;

__device__ __forceinline__ float2 u32_to_f2(U32 u) noexcept {
    __nv_bfloat162 b;
    *reinterpret_cast<U32*>(&b) = u;
    return __bfloat1622float2(b);
}

__device__ __forceinline__ U32 f2_to_u32(float a, float b) noexcept {
    const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const U32*>(&h);
}

__device__ __forceinline__ float warp_sum(float v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

__device__ __forceinline__ float half_warp_sum(float v) noexcept {
    const U32 mask = ((threadIdx.x & 16U) == 0U) ? 0x0000FFFFU : 0xFFFF0000U;
    v += __shfl_xor_sync(mask, v, 8);
    v += __shfl_xor_sync(mask, v, 4);
    v += __shfl_xor_sync(mask, v, 2);
    v += __shfl_xor_sync(mask, v, 1);
    return v;
}

__device__ __forceinline__ float dot_u4_bf16(uint4 a, uint4 b) noexcept {
    const float2 a0 = u32_to_f2(a.x);
    const float2 a1 = u32_to_f2(a.y);
    const float2 a2 = u32_to_f2(a.z);
    const float2 a3 = u32_to_f2(a.w);
    const float2 b0 = u32_to_f2(b.x);
    const float2 b1 = u32_to_f2(b.y);
    const float2 b2 = u32_to_f2(b.z);
    const float2 b3 = u32_to_f2(b.w);
    return fmaf(
        a0.x,
        b0.x,
        fmaf(
            a0.y,
            b0.y,
            fmaf(
                a1.x,
                b1.x,
                fmaf(a1.y, b1.y, fmaf(a2.x, b2.x, fmaf(a2.y, b2.y, fmaf(a3.x, b3.x, a3.y * b3.y))))
            )
        )
    );
}

// -----------------------------------------------------------------------------
// 1A. 1-Read SMEM-Cached Exact W=384 PMA-4 Forward (1 CTA/state, 4 warps = 4 seeds)
//     Reads encoded[39, 384] ONCE into 30 KB SMEM (half DRAM reads, 4x CTAs/SM vs Pass-1)!
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(kPmaThreads, 5) v72_pma4_pool_fwd_gh200_w384_kernel(
    Pma4V72Config cfg,
    Pma4V72FwdViews v
) {
    __shared__ uint4 s_enc[40][48];  // 30,720 B (fits 7 CTAs/SM on Hopper 228 KiB, 3 on sm_120)
    __shared__ float s_attn[kV72PmaSeeds][40];

    const int b = static_cast<int>(blockIdx.x);
    if (b >= cfg.batch) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;  // 1 warp per seed s = 0..3
    const int lane = tid & 31;
    const int seq = cfg.seq_len;
    const auto* enc_b = reinterpret_cast<const uint4*>(
        v.encoded + static_cast<Sz>(b) * static_cast<Sz>(seq) * 384U
    );

    // Coalesced single DRAM read of entire [seq, 384] state into SMEM!
    const int total_u4 = seq * 48;
    for (int i = tid; i < total_u4; i += kPmaThreads) {
        const int t = i / 48;
        const int c = i - t * 48;
        s_enc[t][c] = enc_b[i];
    }
    __syncthreads();

    const int hw = lane >> 4;  // 0..1 (2 tokens at a time per warp!)
    const int hl = lane & 15;  // 0..15 (16 lanes x 3 uint4s = 384 exact!)
    const auto* seed_p = reinterpret_cast<const uint4*>(v.seeds + static_cast<Sz>(warp) * 384U);
    const uint4 q0 = seed_p[hl];
    const uint4 q1 = seed_p[hl + 16];
    const uint4 q2 = seed_p[hl + 32];
    const float inv_sqrt_w = rsqrtf(384.0F);

    for (int t0 = 0; t0 < seq; t0 += 2) {
        const int t = t0 + hw;
        float dot = 0.0F;
        if (t < seq) {
            dot = dot_u4_bf16(q0, s_enc[t][hl]) + dot_u4_bf16(q1, s_enc[t][hl + 16]) +
                dot_u4_bf16(q2, s_enc[t][hl + 32]);
        }
        dot = half_warp_sum(dot);
        if (t < seq && hl == 0) {
            s_attn[warp][t] = dot * inv_sqrt_w;
        }
    }
    __syncwarp();

    // Warp-parallel softmax over seq <= 40 (lanes 0..31)
    float mx = -INFINITY;
    for (int t = lane; t < seq; t += 32) {
        mx = fmaxf(mx, s_attn[warp][t]);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(kFullMask, mx, off));
    }
    float sm = 0.0F;
    for (int t = lane; t < seq; t += 32) {
        const float e = __expf(s_attn[warp][t] - mx);
        s_attn[warp][t] = e;
        sm += e;
    }
    const float inv_sm = __frcp_rn(warp_sum(sm));
    const Sz aoff = (static_cast<Sz>(b) * static_cast<Sz>(kV72PmaSeeds) + static_cast<Sz>(warp)) *
        static_cast<Sz>(seq);
    for (int t = lane; t < seq; t += 32) {
        const float a = s_attn[warp][t] * inv_sm;
        s_attn[warp][t] = a;
        if (v.attn_w_out != nullptr) {
            v.attn_w_out[aoff + static_cast<Sz>(t)] = a;
        }
    }
    __syncwarp();

    // Weighted sum straight from SMEM s_enc -> zero second DRAM read!
    Bf16* dst_b = v.pooled_out +
        (static_cast<Sz>(b) * static_cast<Sz>(kV72PmaSeeds) + static_cast<Sz>(warp)) * 384U;
    for (int idx = lane; idx < 48; idx += 32) {
        float o[8]{};
        for (int t = 0; t < seq; ++t) {
            const float a = s_attn[warp][t];
            const uint4 xv = s_enc[t][idx];
            const float2 x0 = u32_to_f2(xv.x);
            const float2 x1 = u32_to_f2(xv.y);
            const float2 x2 = u32_to_f2(xv.z);
            const float2 x3 = u32_to_f2(xv.w);
            o[0] = fmaf(a, x0.x, o[0]);
            o[1] = fmaf(a, x0.y, o[1]);
            o[2] = fmaf(a, x1.x, o[2]);
            o[3] = fmaf(a, x1.y, o[3]);
            o[4] = fmaf(a, x2.x, o[4]);
            o[5] = fmaf(a, x2.y, o[5]);
            o[6] = fmaf(a, x3.x, o[6]);
            o[7] = fmaf(a, x3.y, o[7]);
        }
        const uint4 out_v = make_uint4(
            f2_to_u32(o[0], o[1]),
            f2_to_u32(o[2], o[3]),
            f2_to_u32(o[4], o[5]),
            f2_to_u32(o[6], o[7])
        );
        ptx::st_global_v4_u32(dst_b + idx * 8, out_v);
    }
}

// -----------------------------------------------------------------------------
// 1B. Generic W<=512 Warp-Per-State PMA-4 Forward Fallback
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(kPmaThreads, 4) v72_pma4_pool_fwd_gh200_kernel(
    Pma4V72Config cfg,
    Pma4V72FwdViews v
) {
    __shared__ float s_attn[kPmaWarps][kV72PmaSeeds][kPmaMaxSeq];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int b = static_cast<int>(blockIdx.x) * kPmaWarps + warp;
    if (b >= cfg.batch) {
        return;
    }

    const int vecs = cfg.width >> 3;
    const Sz w = static_cast<Sz>(cfg.width);
    const float inv_sqrt_w = rsqrtf(static_cast<float>(cfg.width));

    uint4 qv[kV72PmaSeeds][kPmaMaxChunks];
#pragma unroll
    for (int s = 0; s < kV72PmaSeeds; ++s) {
#pragma unroll
        for (int c = 0; c < kPmaMaxChunks; ++c) {
            const int idx = lane + c * 32;
            qv[s][c] = (idx < vecs)
                ? *reinterpret_cast<const uint4*>(v.seeds + static_cast<Sz>(s) * w + idx * 8)
                : uint4{};
        }
    }

    const Bf16* enc_b = v.encoded + static_cast<Sz>(b) * static_cast<Sz>(cfg.seq_len) * w;
    for (int t = 0; t < cfg.seq_len; ++t) {
        uint4 xv[kPmaMaxChunks];
#pragma unroll
        for (int c = 0; c < kPmaMaxChunks; ++c) {
            const int idx = lane + c * 32;
            xv[c] = (idx < vecs)
                ? *reinterpret_cast<const uint4*>(enc_b + static_cast<Sz>(t) * w + idx * 8)
                : uint4{};
        }
#pragma unroll
        for (int s = 0; s < kV72PmaSeeds; ++s) {
            float dot = 0.0F;
#pragma unroll
            for (int c = 0; c < kPmaMaxChunks; ++c) {
                if (lane + c * 32 < vecs) {
                    dot += dot_u4_bf16(qv[s][c], xv[c]);
                }
            }
            dot = warp_sum(dot);
            if (lane == 0) {
                s_attn[warp][s][t] = dot * inv_sqrt_w;
            }
        }
    }
    __syncwarp();

    if (lane < kV72PmaSeeds) {
        const int s = lane;
        float mx = s_attn[warp][s][0];
        for (int t = 1; t < cfg.seq_len; ++t) {
            mx = fmaxf(mx, s_attn[warp][s][t]);
        }
        float sm = 0.0F;
        for (int t = 0; t < cfg.seq_len; ++t) {
            const float e = __expf(s_attn[warp][s][t] - mx);
            s_attn[warp][s][t] = e;
            sm += e;
        }
        const float inv_sm = 1.0F / sm;
        const Sz aoff = (static_cast<Sz>(b) * static_cast<Sz>(kV72PmaSeeds) + static_cast<Sz>(s)) *
            static_cast<Sz>(cfg.seq_len);
        for (int t = 0; t < cfg.seq_len; ++t) {
            const float a = s_attn[warp][s][t] * inv_sm;
            s_attn[warp][s][t] = a;
            if (v.attn_w_out != nullptr) {
                v.attn_w_out[aoff + static_cast<Sz>(t)] = a;
            }
        }
    }
    __syncwarp();

#pragma unroll
    for (int c = 0; c < kPmaMaxChunks; ++c) {
        const int idx = lane + c * 32;
        if (idx >= vecs) {
            continue;
        }
        float o[kV72PmaSeeds][8]{};
        for (int t = 0; t < cfg.seq_len; ++t) {
            const uint4 xv =
                *reinterpret_cast<const uint4*>(enc_b + static_cast<Sz>(t) * w + idx * 8);
            const float2 x0 = u32_to_f2(xv.x);
            const float2 x1 = u32_to_f2(xv.y);
            const float2 x2 = u32_to_f2(xv.z);
            const float2 x3 = u32_to_f2(xv.w);
#pragma unroll
            for (int s = 0; s < kV72PmaSeeds; ++s) {
                const float a = s_attn[warp][s][t];
                o[s][0] = fmaf(a, x0.x, o[s][0]);
                o[s][1] = fmaf(a, x0.y, o[s][1]);
                o[s][2] = fmaf(a, x1.x, o[s][2]);
                o[s][3] = fmaf(a, x1.y, o[s][3]);
                o[s][4] = fmaf(a, x2.x, o[s][4]);
                o[s][5] = fmaf(a, x2.y, o[s][5]);
                o[s][6] = fmaf(a, x3.x, o[s][6]);
                o[s][7] = fmaf(a, x3.y, o[s][7]);
            }
        }
#pragma unroll
        for (int s = 0; s < kV72PmaSeeds; ++s) {
            const Sz out_idx =
                static_cast<Sz>(b) * static_cast<Sz>(kV72PmaSeeds) + static_cast<Sz>(s);
            *reinterpret_cast<uint4*>(v.pooled_out + out_idx * w + idx * 8) = make_uint4(
                f2_to_u32(o[s][0], o[s][1]),
                f2_to_u32(o[s][2], o[s][3]),
                f2_to_u32(o[s][4], o[s][5]),
                f2_to_u32(o[s][6], o[s][7])
            );
        }
    }
}

// -----------------------------------------------------------------------------
// 2A. Single-Read Bank-Conflict-Free Exact W=384 PMA-4 Backward (GH200)
//     Reads encoded[39, 384] ONCE into 30 KB SMEM (half DRAM reads vs Pass-1),
//     accumulates d_seeds in pure CTA registers (zero SMEM bank conflicts!),
//     and flushes via warp shuffle + red.global.v4.f32 (37.25 KB SMEM -> 6 CTAs/SM, STACK: 0!).
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(kPmaThreads, 5) v72_pma4_pool_bwd_gh200_w384_kernel(
    Pma4V72Config cfg,
    Pma4V72BwdViews v
) {
    __shared__ uint4 s_enc[40][48];  // 30,720 B
    __shared__ uint4 s_q[kV72PmaSeeds][48];  // 3,072 B
    __shared__ uint4 s_dp[kV72PmaSeeds][48];  // 3,072 B
    __shared__ float s_dz[kV72PmaSeeds][40];  // 640 B
    __shared__ float s_attn[kV72PmaSeeds][40];  // 640 B (total 38,144 B -> 6 CTAs/SM on GH200!)

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;  // 0..3 (1 warp per seed)
    const int lane = tid & 31;  // 0..31
    const int hw = lane >> 4;  // 0..1
    const int hl = lane & 15;  // 0..15
    const int ghw = tid >> 4;  // 0..7 (8 half-warps across CTA)
    const int seq = cfg.seq_len;
    const float inv_sqrt_w = rsqrtf(384.0F);

    for (int i = tid; i < kV72PmaSeeds * 48; i += kPmaThreads) {
        const int s = i / 48;
        const int c = i - s * 48;
        s_q[s][c] = __ldg(reinterpret_cast<const uint4*>(v.seeds + static_cast<Sz>(s) * 384U) + c);
    }
    __syncthreads();

    float ds0[8]{};
    float ds1[8]{};
    float ds2[8]{};

    auto accum_f8 = [](float dst[8], uint4 xv, float dz) {
        const float2 x0 = u32_to_f2(xv.x);
        const float2 x1 = u32_to_f2(xv.y);
        const float2 x2 = u32_to_f2(xv.z);
        const float2 x3 = u32_to_f2(xv.w);
        dst[0] = fmaf(dz, x0.x, dst[0]);
        dst[1] = fmaf(dz, x0.y, dst[1]);
        dst[2] = fmaf(dz, x1.x, dst[2]);
        dst[3] = fmaf(dz, x1.y, dst[3]);
        dst[4] = fmaf(dz, x2.x, dst[4]);
        dst[5] = fmaf(dz, x2.y, dst[5]);
        dst[6] = fmaf(dz, x3.x, dst[6]);
        dst[7] = fmaf(dz, x3.y, dst[7]);
    };

    const int total_u4 = seq * 48;
    const int total_attn = kV72PmaSeeds * seq;
    const int stride_b = static_cast<int>(gridDim.x);
    for (int b = static_cast<int>(blockIdx.x); b < cfg.batch; b += stride_b) {
        const auto* enc_b = reinterpret_cast<const uint4*>(
            v.encoded + static_cast<Sz>(b) * static_cast<Sz>(seq) * 384U
        );
        for (int i = tid; i < total_u4; i += kPmaThreads) {
            const int t = i / 48;
            const int c = i - t * 48;
            s_enc[t][c] = __ldg(enc_b + i);
        }
        const auto* dp_b = reinterpret_cast<const uint4*>(
            v.d_pooled + static_cast<Sz>(b) * static_cast<Sz>(kV72PmaSeeds) * 384U
        );
        for (int i = tid; i < kV72PmaSeeds * 48; i += kPmaThreads) {
            const int s = i / 48;
            const int c = i - s * 48;
            s_dp[s][c] = __ldg(dp_b + i);
        }
        const float* attn_b =
            v.attn_w + static_cast<Sz>(b) * static_cast<Sz>(kV72PmaSeeds) * static_cast<Sz>(seq);
        for (int i = tid; i < total_attn; i += kPmaThreads) {
            const int s = i / seq;
            const int t = i - s * seq;
            s_attn[s][t] = __ldg(attn_b + i);
        }
        __syncthreads();

        // Warp s computes dz[s][0..seq-1] from SMEM (0 global reads, 0 dead lanes).
        const uint4 dp0 = s_dp[warp][hl];
        const uint4 dp1 = s_dp[warp][hl + 16];
        const uint4 dp2 = s_dp[warp][hl + 32];
        for (int t0 = 0; t0 < seq; t0 += 2) {
            const int t = t0 + hw;
            float dot = 0.0F;
            if (t < seq) {
                dot = dot_u4_bf16(dp0, s_enc[t][hl]) + dot_u4_bf16(dp1, s_enc[t][hl + 16]) +
                    dot_u4_bf16(dp2, s_enc[t][hl + 32]);
            }
            dot = half_warp_sum(dot);
            if (t < seq && hl == 0) {
                s_dz[warp][t] = dot;
            }
        }
        __syncwarp();

        float m = 0.0F;
        for (int t = lane; t < seq; t += 32) {
            m = fmaf(s_attn[warp][t], s_dz[warp][t], m);
        }
        m = warp_sum(m);
        for (int t = lane; t < seq; t += 32) {
            s_dz[warp][t] = s_attn[warp][t] * (s_dz[warp][t] - m) * inv_sqrt_w;
        }
        __syncthreads();

        // Pass 1: d_encoded += sum_s (a[s,t]*dp[s] + dz[s,t]*q[s]) (8 half-warps, 0 dead lanes).
        float* denc_b = v.d_encoded_f32_io + static_cast<Sz>(b) * static_cast<Sz>(seq) * 384U;
        for (int t = ghw; t < seq; t += 8) {
            float a_t[kV72PmaSeeds];
            float dz_t[kV72PmaSeeds];
#pragma unroll
            for (int s = 0; s < kV72PmaSeeds; ++s) {
                a_t[s] = s_attn[s][t];
                dz_t[s] = s_dz[s][t];
            }
            auto update_denc_chunk = [&](int idx) {
                float dx[8]{};
#pragma unroll
                for (int s = 0; s < kV72PmaSeeds; ++s) {
                    const float a = a_t[s];
                    const float dz = dz_t[s];
                    const uint4 d_u = s_dp[s][idx];
                    const uint4 q_u = s_q[s][idx];
                    const float2 d0 = u32_to_f2(d_u.x);
                    const float2 d1 = u32_to_f2(d_u.y);
                    const float2 d2 = u32_to_f2(d_u.z);
                    const float2 d3 = u32_to_f2(d_u.w);
                    const float2 q0 = u32_to_f2(q_u.x);
                    const float2 q1 = u32_to_f2(q_u.y);
                    const float2 q2 = u32_to_f2(q_u.z);
                    const float2 q3 = u32_to_f2(q_u.w);
                    dx[0] = fmaf(a, d0.x, fmaf(dz, q0.x, dx[0]));
                    dx[1] = fmaf(a, d0.y, fmaf(dz, q0.y, dx[1]));
                    dx[2] = fmaf(a, d1.x, fmaf(dz, q1.x, dx[2]));
                    dx[3] = fmaf(a, d1.y, fmaf(dz, q1.y, dx[3]));
                    dx[4] = fmaf(a, d2.x, fmaf(dz, q2.x, dx[4]));
                    dx[5] = fmaf(a, d2.y, fmaf(dz, q2.y, dx[5]));
                    dx[6] = fmaf(a, d3.x, fmaf(dz, q3.x, dx[6]));
                    dx[7] = fmaf(a, d3.y, fmaf(dz, q3.y, dx[7]));
                }
                float* dst = denc_b + static_cast<Sz>(t) * 384U + idx * 8;
                const float4 v0 = *reinterpret_cast<const float4*>(dst);
                const float4 v1 = *reinterpret_cast<const float4*>(dst + 4);
                *reinterpret_cast<float4*>(dst) =
                    make_float4(v0.x + dx[0], v0.y + dx[1], v0.z + dx[2], v0.w + dx[3]);
                *reinterpret_cast<float4*>(dst + 4) =
                    make_float4(v1.x + dx[4], v1.y + dx[5], v1.z + dx[6], v1.w + dx[7]);
            };
#pragma unroll 1
            for (int ch = 0; ch < 3; ++ch) {
                update_denc_chunk(hl + ch * 16);
            }
        }

        // Pass 2: d_seeds[warp] += sum_t dz[warp,t] * s_enc[t] straight in registers (0 SMEM writes).
        if (v.d_seeds_f32_io != nullptr) {
            for (int t = hw; t < seq; t += 2) {
                const float dz = s_dz[warp][t];
                accum_f8(ds0, s_enc[t][hl], dz);
                accum_f8(ds1, s_enc[t][hl + 16], dz);
                accum_f8(ds2, s_enc[t][hl + 32], dz);
            }
        }
        __syncthreads();
    }

    if (v.d_seeds_f32_io != nullptr) {
        auto flush_chunk = [&](float ds[8], int idx) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                ds[k] += __shfl_xor_sync(kFullMask, ds[k], 16);
            }
            if (hw == 0) {
                float* dst = v.d_seeds_f32_io + static_cast<Sz>(warp) * 384U + idx * 8;
                ptx::red_global_add_v4_f32(dst, ds[0], ds[1], ds[2], ds[3]);
                ptx::red_global_add_v4_f32(dst + 4, ds[4], ds[5], ds[6], ds[7]);
            }
        };
        flush_chunk(ds0, hl);
        flush_chunk(ds1, hl + 16);
        flush_chunk(ds2, hl + 32);
    }
}

// -----------------------------------------------------------------------------
// 2B. Generic W<=512 Bank-Padded 132-SM PMA-4 Backward Fallback (18m/21m)
// -----------------------------------------------------------------------------
template <int kSmemCols, int kSmemSeq, bool kCacheDp>
__global__ void __launch_bounds__(kPmaThreads, 4) v72_pma4_pool_bwd_gh200_kernel(
    Pma4V72Config cfg,
    Pma4V72BwdViews v
) {
    __shared__ uint4 s_q[kV72PmaSeeds][kSmemCols];  // 3..4 KB
    __shared__ uint4 s_dp[kCacheDp ? kPmaWarps : 1][kCacheDp ? kV72PmaSeeds : 1]
                         [kCacheDp ? kSmemCols : 1];  // 12 KB for W<=384, 16 B for W>384
    __shared__ float s_dz[kPmaWarps][kV72PmaSeeds][kSmemSeq];  // 2.5..4 KB
    __shared__ float s_dseeds[kPmaWarps][kV72PmaSeeds][8][kSmemCols + 1];  // +1 bank-conflict pad!

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int vecs = cfg.width >> 3;
    const Sz w = static_cast<Sz>(cfg.width);
    const float inv_sqrt_w = rsqrtf(static_cast<float>(cfg.width));

    for (int i = tid; i < kV72PmaSeeds * vecs; i += kPmaThreads) {
        const int s = i / vecs;
        const int c = i - s * vecs;
        s_q[s][c] = *reinterpret_cast<const uint4*>(v.seeds + static_cast<Sz>(s) * w + c * 8);
    }
#pragma unroll
    for (int s = 0; s < kV72PmaSeeds; ++s) {
#pragma unroll
        for (int c = 0; c < kPmaMaxChunks; ++c) {
            const int idx = lane + c * 32;
            if (idx < kSmemCols) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    s_dseeds[warp][s][i][idx] = 0.0F;
                }
            }
        }
    }
    __syncthreads();

    const int total_warps = static_cast<int>(gridDim.x) * kPmaWarps;
    const int global_warp = static_cast<int>(blockIdx.x) * kPmaWarps + warp;
    for (int b = global_warp; b < cfg.batch; b += total_warps) {
        if constexpr (kCacheDp) {
#pragma unroll
            for (int s = 0; s < kV72PmaSeeds; ++s) {
                const Sz bs =
                    static_cast<Sz>(b) * static_cast<Sz>(kV72PmaSeeds) + static_cast<Sz>(s);
#pragma unroll
                for (int c = 0; c < kPmaMaxChunks; ++c) {
                    const int idx = lane + c * 32;
                    if (idx < vecs) {
                        s_dp[warp][s][idx] =
                            *reinterpret_cast<const uint4*>(v.d_pooled + bs * w + idx * 8);
                    }
                }
            }
            __syncwarp();
        }

        auto load_dp = [&](int s, int idx) -> uint4 {
            if constexpr (kCacheDp) {
                return s_dp[warp][s][idx];
            } else {
                const Sz bs =
                    static_cast<Sz>(b) * static_cast<Sz>(kV72PmaSeeds) + static_cast<Sz>(s);
                return __ldg(reinterpret_cast<const uint4*>(v.d_pooled + bs * w + idx * 8));
            }
        };

        const Bf16* enc_b = v.encoded + static_cast<Sz>(b) * static_cast<Sz>(cfg.seq_len) * w;
        const Sz a_base =
            static_cast<Sz>(b) * static_cast<Sz>(kV72PmaSeeds) * static_cast<Sz>(cfg.seq_len);

        for (int t = 0; t < cfg.seq_len; ++t) {
            uint4 xv[kPmaMaxChunks];
#pragma unroll
            for (int c = 0; c < kPmaMaxChunks; ++c) {
                const int idx = lane + c * 32;
                xv[c] = (idx < vecs)
                    ? *reinterpret_cast<const uint4*>(enc_b + static_cast<Sz>(t) * w + idx * 8)
                    : uint4{};
            }
#pragma unroll
            for (int s = 0; s < kV72PmaSeeds; ++s) {
                float dot = 0.0F;
#pragma unroll
                for (int c = 0; c < kPmaMaxChunks; ++c) {
                    const int idx = lane + c * 32;
                    if (idx < vecs) {
                        dot += dot_u4_bf16(load_dp(s, idx), xv[c]);
                    }
                }
                dot = warp_sum(dot);
                if (lane == 0) {
                    s_dz[warp][s][t] = dot;
                }
            }
        }
        __syncwarp();

        if (lane < kV72PmaSeeds) {
            const int s = lane;
            const Sz aoff = a_base + static_cast<Sz>(s) * static_cast<Sz>(cfg.seq_len);
            float m = 0.0F;
            for (int t = 0; t < cfg.seq_len; ++t) {
                m = fmaf(v.attn_w[aoff + static_cast<Sz>(t)], s_dz[warp][s][t], m);
            }
            for (int t = 0; t < cfg.seq_len; ++t) {
                s_dz[warp][s][t] =
                    v.attn_w[aoff + static_cast<Sz>(t)] * (s_dz[warp][s][t] - m) * inv_sqrt_w;
            }
        }
        __syncwarp();

        float* denc_b = v.d_encoded_f32_io + static_cast<Sz>(b) * static_cast<Sz>(cfg.seq_len) * w;
        for (int t = 0; t < cfg.seq_len; ++t) {
            float a_t[kV72PmaSeeds];
            float dz_t[kV72PmaSeeds];
#pragma unroll
            for (int s = 0; s < kV72PmaSeeds; ++s) {
                a_t[s] = v.attn_w
                             [a_base + static_cast<Sz>(s) * static_cast<Sz>(cfg.seq_len) +
                              static_cast<Sz>(t)];
                dz_t[s] = s_dz[warp][s][t];
            }
#pragma unroll
            for (int c = 0; c < kPmaMaxChunks; ++c) {
                const int idx = lane + c * 32;
                if (idx >= vecs) {
                    continue;
                }
                const uint4 xv =
                    *reinterpret_cast<const uint4*>(enc_b + static_cast<Sz>(t) * w + idx * 8);
                const float2 x0 = u32_to_f2(xv.x);
                const float2 x1 = u32_to_f2(xv.y);
                const float2 x2 = u32_to_f2(xv.z);
                const float2 x3 = u32_to_f2(xv.w);

                float dx[8]{};
#pragma unroll 1
                for (int s = 0; s < kV72PmaSeeds; ++s) {
                    const float a = a_t[s];
                    const float dz = dz_t[s];
                    const uint4 dp_u = load_dp(s, idx);
                    const uint4 q_u = s_q[s][idx];
                    const float2 d0 = u32_to_f2(dp_u.x);
                    const float2 d1 = u32_to_f2(dp_u.y);
                    const float2 d2 = u32_to_f2(dp_u.z);
                    const float2 d3 = u32_to_f2(dp_u.w);
                    const float2 q0 = u32_to_f2(q_u.x);
                    const float2 q1 = u32_to_f2(q_u.y);
                    const float2 q2 = u32_to_f2(q_u.z);
                    const float2 q3 = u32_to_f2(q_u.w);
                    dx[0] = fmaf(a, d0.x, fmaf(dz, q0.x, dx[0]));
                    dx[1] = fmaf(a, d0.y, fmaf(dz, q0.y, dx[1]));
                    dx[2] = fmaf(a, d1.x, fmaf(dz, q1.x, dx[2]));
                    dx[3] = fmaf(a, d1.y, fmaf(dz, q1.y, dx[3]));
                    dx[4] = fmaf(a, d2.x, fmaf(dz, q2.x, dx[4]));
                    dx[5] = fmaf(a, d2.y, fmaf(dz, q2.y, dx[5]));
                    dx[6] = fmaf(a, d3.x, fmaf(dz, q3.x, dx[6]));
                    dx[7] = fmaf(a, d3.y, fmaf(dz, q3.y, dx[7]));

                    s_dseeds[warp][s][0][idx] = fmaf(dz, x0.x, s_dseeds[warp][s][0][idx]);
                    s_dseeds[warp][s][1][idx] = fmaf(dz, x0.y, s_dseeds[warp][s][1][idx]);
                    s_dseeds[warp][s][2][idx] = fmaf(dz, x1.x, s_dseeds[warp][s][2][idx]);
                    s_dseeds[warp][s][3][idx] = fmaf(dz, x1.y, s_dseeds[warp][s][3][idx]);
                    s_dseeds[warp][s][4][idx] = fmaf(dz, x2.x, s_dseeds[warp][s][4][idx]);
                    s_dseeds[warp][s][5][idx] = fmaf(dz, x2.y, s_dseeds[warp][s][5][idx]);
                    s_dseeds[warp][s][6][idx] = fmaf(dz, x3.x, s_dseeds[warp][s][6][idx]);
                    s_dseeds[warp][s][7][idx] = fmaf(dz, x3.y, s_dseeds[warp][s][7][idx]);
                }

                float* dst = denc_b + static_cast<Sz>(t) * w + idx * 8;
                const float4 v0 = *reinterpret_cast<const float4*>(dst);
                const float4 v1 = *reinterpret_cast<const float4*>(dst + 4);
                *reinterpret_cast<float4*>(dst) =
                    make_float4(v0.x + dx[0], v0.y + dx[1], v0.z + dx[2], v0.w + dx[3]);
                *reinterpret_cast<float4*>(dst + 4) =
                    make_float4(v1.x + dx[4], v1.y + dx[5], v1.z + dx[6], v1.w + dx[7]);
            }
        }
    }

    __syncthreads();
    if (v.d_seeds_f32_io != nullptr) {
        const int w4 = cfg.width >> 2;
        for (int s = 0; s < kV72PmaSeeds; ++s) {
            float* dst_s = v.d_seeds_f32_io + static_cast<Sz>(s) * w;
            if (tid < w4) {
                const int j0 = tid * 4;
                const int idx = j0 >> 3;
                const int k0 = j0 & 7;
                float t[4];
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    t[m] = s_dseeds[0][s][k0 + m][idx] + s_dseeds[1][s][k0 + m][idx] +
                        s_dseeds[2][s][k0 + m][idx] + s_dseeds[3][s][k0 + m][idx];
                }
                ptx::red_global_add_v4_f32(dst_s + j0, t[0], t[1], t[2], t[3]);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 3. Vectorized 128-bit float4 / 64-bit bf16x4 EditScorer Backward (GH200)
//    Replaces scalar 1-BF16/1-F32 transactions with 4x wider coalesced vector ops
//    and scales grid across all 132 Hopper SMs + red.global.v4.f32 epilogue!
// -----------------------------------------------------------------------------
struct DecodedDescGh200 {
    int kind;
    int src;
    int pri;
    bool src_ok;
    bool pri_ok;
    U32 scal_mask;
    int uniq_cnt;
    U32 uniq_face_pack;
    U32 uniq_n_pack;
    U32 uniq_red_mask;
};

__device__ __forceinline__ DecodedDescGh200 decode_desc_gh200(const std::int8_t* row) noexcept {
    DecodedDescGh200 d{};
    const int kr = static_cast<int>(row[1]);
    d.kind = (kr < 0) ? 0 : ((kr >= kV72ActionKindCount) ? (kV72ActionKindCount - 1) : kr);
    d.src = static_cast<int>(row[2]);
    d.src_ok = (d.src >= 0 && d.src < kV72SeatTokens);
    d.pri = static_cast<int>(row[3]);
    d.pri_ok = (d.pri >= 0 && d.pri < kV72TileFaces);

    U32 sm = ((d.pri_ok && static_cast<int>(row[4]) > 0) ? 1U : 0U) |
        ((static_cast<int>(row[5]) > 0) ? 2U : 0U) | ((static_cast<int>(row[6]) > 0) ? 4U : 0U) |
        ((static_cast<int>(row[15]) > 0) ? 8U : 0U) | (d.src_ok ? 16U : 0U) | (d.pri_ok ? 32U : 0U);

    U32 rem_pack = 0xFFFFFFFFU;
    U32 rred_mask = 0U;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int rf = static_cast<int>(row[7 + j]);
        const unsigned int ju = static_cast<unsigned int>(j);
        if (rf >= 0 && rf < kV72TileFaces) {
            rem_pack &= ~(0xFFU << (ju * 8U));
            rem_pack |= (static_cast<U32>(rf) << (ju * 8U));
            sm |= (1U << (6U + ju));
            if (static_cast<int>(row[11 + j]) > 0) {
                rred_mask |= (1U << ju);
                sm |= (1U << (10U + ju));
            }
        }
    }
    d.scal_mask = sm;

    int uc = 0;
    U32 uf_pack = 0U;
    U32 un_pack = 0U;
    U32 ur_mask = 0U;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const U32 f = (rem_pack >> (static_cast<unsigned int>(i) * 8U)) & 0xFFU;
        if (f == 0xFFU) {
            continue;
        }
        bool seen = false;
#pragma unroll
        for (int j = 0; j < i; ++j) {
            if (((rem_pack >> (static_cast<unsigned int>(j) * 8U)) & 0xFFU) == f) {
                seen = true;
            }
        }
        if (seen) {
            continue;
        }
        U32 cnt = 0U;
        U32 has_r = 0U;
#pragma unroll
        for (int j = i; j < 4; ++j) {
            if (((rem_pack >> (static_cast<unsigned int>(j) * 8U)) & 0xFFU) == f) {
                ++cnt;
                has_r |= ((rred_mask >> static_cast<unsigned int>(j)) & 1U);
            }
        }
        const unsigned int ucu = static_cast<unsigned int>(uc);
        uf_pack |= (f << (ucu * 8U));
        un_pack |= (((cnt > 4U ? 4U : cnt) - 1U) << (ucu * 2U));
        ur_mask |= (has_r << ucu);
        ++uc;
    }
    d.uniq_cnt = uc;
    d.uniq_face_pack = uf_pack;
    d.uniq_n_pack = un_pack;
    d.uniq_red_mask = ur_mask;
    return d;
}

__device__ __forceinline__ float siluf_fast_gh200(float x) noexcept {
    return x * __frcp_rn(1.0F + __expf(-x));
}

__device__ __forceinline__ float dsilu_fast(float x) noexcept {
    const float s = __frcp_rn(1.0F + __expf(-x));
    return s * fmaf(x, 1.0F - s, 1.0F);
}

__device__ __forceinline__ void add_vec12_bf16(
    float acc[12],
    const Bf16* base_ptr,
    int col_u4,
    int col_u2
) noexcept {
    const uint4 u4 = __ldg(reinterpret_cast<const uint4*>(base_ptr + col_u4));
    const uint2 u2 = __ldg(reinterpret_cast<const uint2*>(base_ptr + col_u2));
    const float2 f0 = u32_to_f2(u4.x);
    const float2 f1 = u32_to_f2(u4.y);
    const float2 f2 = u32_to_f2(u4.z);
    const float2 f3 = u32_to_f2(u4.w);
    const float2 f4 = u32_to_f2(u2.x);
    const float2 f5 = u32_to_f2(u2.y);
    acc[0] += f0.x;
    acc[1] += f0.y;
    acc[2] += f1.x;
    acc[3] += f1.y;
    acc[4] += f2.x;
    acc[5] += f2.y;
    acc[6] += f3.x;
    acc[7] += f3.y;
    acc[8] += f4.x;
    acc[9] += f4.y;
    acc[10] += f5.x;
    acc[11] += f5.y;
}

// -----------------------------------------------------------------------------
// 3A. Vectorized 100%-Active-Lane Exact W=384 EditScorer Forward (GH200)
//     4 warps/CTA (1 warp/candidate, 32 lanes x (uint4 + uint2) = 384 exact):
//     0% idle threads (vs 62.5% in generic!), 0 intra-warp divergence, STACK: 0!
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 6) v72_edit_scorer_fwd_gh200_w384_kernel(
    EditScorerV72Config cfg,
    EditScorerV72FwdViews v
) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= cfg.batch) {
        return;
    }
    const int lc = static_cast<int>(v.legal_count[b]);
    if (lc <= 0) {
        return;
    }
    const Sz off = static_cast<Sz>(v.offsets[b]);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;  // 0..3
    const int lane = tid & 31;  // 0..31
    const int col_u4 = lane * 8;  // 0..248 (covers 0..255)
    const int col_u2 = 256 + lane * 4;  // 256..380 (covers 256..383)

    float base_f[12]{};
    add_vec12_bf16(base_f, v.glob_proj + static_cast<Sz>(b) * 384U, col_u4, col_u2);
    add_vec12_bf16(base_f, v.b_scorer, col_u4, col_u2);

    const Bf16* tp_b = v.tile_prim + static_cast<Sz>(b) * static_cast<Sz>(kV72TileFaces) * 384U;
    const Bf16* te_b = v.tile_edit + static_cast<Sz>(b) * static_cast<Sz>(kV72TileFaces) * 384U;
    const Bf16* sp_b = v.seat_proj + static_cast<Sz>(b) * static_cast<Sz>(kV72SeatTokens) * 384U;

    for (int k = warp; k < lc; k += 4) {
        const Sz crow = off + static_cast<Sz>(k);
        const DecodedDescGh200 d = decode_desc_gh200(v.desc_i8 + crow * kV72ActionDescWidth);

        float acc[12];
#pragma unroll
        for (int i = 0; i < 12; ++i) {
            acc[i] = base_f[i];
        }

        const Bf16* pri_p = d.pri_ok ? (tp_b + static_cast<Sz>(d.pri) * 384U) : v.null_prim;
        const Bf16* src_p = d.src_ok ? (sp_b + static_cast<Sz>(d.src) * 384U) : v.null_seat;
        add_vec12_bf16(acc, pri_p, col_u4, col_u2);
        add_vec12_bf16(acc, src_p, col_u4, col_u2);
        add_vec12_bf16(acc, v.kind_emb + static_cast<Sz>(d.kind) * 384U, col_u4, col_u2);

        U32 mask = d.scal_mask;
        while (mask != 0U) {
            const int bit = __ffs(static_cast<int>(mask)) - 1;
            mask &= (mask - 1U);
            add_vec12_bf16(acc, v.scal_emb + static_cast<Sz>(bit) * 384U, col_u4, col_u2);
        }

        for (int u = 0; u < d.uniq_cnt; ++u) {
            const unsigned int uu = static_cast<unsigned int>(u);
            const int f = static_cast<int>((d.uniq_face_pack >> (uu * 8U)) & 0xFFU);
            const int cn = static_cast<int>((d.uniq_n_pack >> (uu * 2U)) & 3U);
            add_vec12_bf16(acc, te_b + static_cast<Sz>(f) * 384U, col_u4, col_u2);
            add_vec12_bf16(acc, v.edit_cnt_emb + static_cast<Sz>(cn) * 384U, col_u4, col_u2);
            if (((d.uniq_red_mask >> uu) & 1U) != 0U) {
                add_vec12_bf16(acc, v.edit_red_emb, col_u4, col_u2);
            }
        }

        Bf16* dst_pre = v.h_pre_out + crow * 384U;
        Bf16* dst_act = v.h_act_out + crow * 384U;
        ptx::st_global_v4_u32(
            dst_pre + col_u4,
            make_uint4(
                f2_to_u32(acc[0], acc[1]),
                f2_to_u32(acc[2], acc[3]),
                f2_to_u32(acc[4], acc[5]),
                f2_to_u32(acc[6], acc[7])
            )
        );
        *reinterpret_cast<uint2*>(dst_pre + col_u2) =
            make_uint2(f2_to_u32(acc[8], acc[9]), f2_to_u32(acc[10], acc[11]));

        ptx::st_global_v4_u32(
            dst_act + col_u4,
            make_uint4(
                f2_to_u32(siluf_fast_gh200(acc[0]), siluf_fast_gh200(acc[1])),
                f2_to_u32(siluf_fast_gh200(acc[2]), siluf_fast_gh200(acc[3])),
                f2_to_u32(siluf_fast_gh200(acc[4]), siluf_fast_gh200(acc[5])),
                f2_to_u32(siluf_fast_gh200(acc[6]), siluf_fast_gh200(acc[7]))
            )
        );
        *reinterpret_cast<uint2*>(dst_act + col_u2) = make_uint2(
            f2_to_u32(siluf_fast_gh200(acc[8]), siluf_fast_gh200(acc[9])),
            f2_to_u32(siluf_fast_gh200(acc[10]), siluf_fast_gh200(acc[11]))
        );
    }
}

__device__ __forceinline__ void f4_accum(float* dst, float4 add) noexcept {
    const float4 cur = *reinterpret_cast<const float4*>(dst);
    *reinterpret_cast<float4*>(dst) =
        make_float4(cur.x + add.x, cur.y + add.y, cur.z + add.z, cur.w + add.w);
}

__global__ void __launch_bounds__(32, 8) v72_edit_scorer_bwd_gh200_kernel(
    EditScorerV72Config cfg,
    EditScorerV72BwdViews v
) {
    constexpr int kTblRows = 35;
    alignas(16) __shared__ float4 s_tbl[kTblRows][32];  // 17,920 B (0 bank conflicts via float4!)

    const int lane = static_cast<int>(threadIdx.x);
    const int col = static_cast<int>(blockIdx.y) * 128 + lane * 4;
    if (col >= cfg.width) {
        return;
    }
    const float4 z4 = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
#pragma unroll
    for (int r = 0; r < kTblRows; ++r) {
        s_tbl[r][lane] = z4;
    }

    auto add_tbl = [&](int r, float4 dp) {
        float4 cur = s_tbl[r][lane];
        cur.x += dp.x;
        cur.y += dp.y;
        cur.z += dp.z;
        cur.w += dp.w;
        s_tbl[r][lane] = cur;
    };

    const Sz w = static_cast<Sz>(cfg.width);
    const int stride_b = static_cast<int>(gridDim.x);
    for (int b = static_cast<int>(blockIdx.x); b < cfg.batch; b += stride_b) {
        const Sz off = static_cast<Sz>(v.offsets[b]);
        const int lc = static_cast<int>(v.legal_count[b]);
        if (lc <= 0) {
            continue;
        }
        float4 dg_b = z4;
        float* dtp_b =
            v.d_tile_prim_f32_io + static_cast<Sz>(b) * static_cast<Sz>(kV72TileFaces) * w + col;
        float* dte_b =
            v.d_tile_edit_f32_io + static_cast<Sz>(b) * static_cast<Sz>(kV72TileFaces) * w + col;
        float* dsp_b =
            v.d_seat_proj_f32_io + static_cast<Sz>(b) * static_cast<Sz>(kV72SeatTokens) * w + col;

        for (int k = 0; k < lc; ++k) {
            const Sz crow = off + static_cast<Sz>(k);
            const DecodedDescGh200 d = decode_desc_gh200(v.desc_i8 + crow * kV72ActionDescWidth);
            const uint2 pre_u = *reinterpret_cast<const uint2*>(v.h_pre + crow * w + col);
            const uint2 da_u = *reinterpret_cast<const uint2*>(v.d_h_act + crow * w + col);
            const float2 p0 = u32_to_f2(pre_u.x);
            const float2 p1 = u32_to_f2(pre_u.y);
            const float2 a0 = u32_to_f2(da_u.x);
            const float2 a1 = u32_to_f2(da_u.y);
            const float4 dp = make_float4(
                a0.x * dsilu_fast(p0.x),
                a0.y * dsilu_fast(p0.y),
                a1.x * dsilu_fast(p1.x),
                a1.y * dsilu_fast(p1.y)
            );

            dg_b.x += dp.x;
            dg_b.y += dp.y;
            dg_b.z += dp.z;
            dg_b.w += dp.w;
            if (d.pri_ok) {
                f4_accum(dtp_b + static_cast<Sz>(d.pri) * w, dp);
            } else {
                add_tbl(27, dp);
            }
            if (d.src_ok) {
                f4_accum(dsp_b + static_cast<Sz>(d.src) * w, dp);
            } else {
                add_tbl(28, dp);
            }
            add_tbl(d.kind, dp);

            U32 mask = d.scal_mask;
            while (mask != 0U) {
                const int bit = __ffs(static_cast<int>(mask)) - 1;
                mask &= (mask - 1U);
                add_tbl(13 + bit, dp);
            }
            for (int u = 0; u < d.uniq_cnt; ++u) {
                const unsigned int uu = static_cast<unsigned int>(u);
                const int f = static_cast<int>((d.uniq_face_pack >> (uu * 8U)) & 0xFFU);
                const int cn = static_cast<int>((d.uniq_n_pack >> (uu * 2U)) & 3U);
                f4_accum(dte_b + static_cast<Sz>(f) * w, dp);
                add_tbl(29 + cn, dp);
                if (((d.uniq_red_mask >> uu) & 1U) != 0U) {
                    add_tbl(33, dp);
                }
            }
            add_tbl(34, dp);
        }
        f4_accum(v.d_glob_proj_f32_io + static_cast<Sz>(b) * w + col, dg_b);
    }

    auto flush_row = [&](float* dst, int r) {
        const float4 t = s_tbl[r][lane];
        if (dst != nullptr && (t.x != 0.0F || t.y != 0.0F || t.z != 0.0F || t.w != 0.0F)) {
            ptx::red_global_add_v4_f32(dst, t.x, t.y, t.z, t.w);
        }
    };
    if (v.d_kind_emb_f32_io != nullptr) {
        for (int k = 0; k < kV72ActionKindCount; ++k) {
            flush_row(v.d_kind_emb_f32_io + static_cast<Sz>(k) * w + col, k);
        }
    }
    if (v.d_scal_emb_f32_io != nullptr) {
        for (int s = 0; s < kV72ScalarFlagCount; ++s) {
            flush_row(v.d_scal_emb_f32_io + static_cast<Sz>(s) * w + col, 13 + s);
        }
    }
    flush_row(v.d_null_prim_f32_io ? (v.d_null_prim_f32_io + col) : nullptr, 27);
    flush_row(v.d_null_seat_f32_io ? (v.d_null_seat_f32_io + col) : nullptr, 28);
    if (v.d_edit_cnt_emb_f32_io != nullptr) {
        for (int c = 0; c < 4; ++c) {
            flush_row(v.d_edit_cnt_emb_f32_io + static_cast<Sz>(c) * w + col, 29 + c);
        }
    }
    flush_row(v.d_edit_red_emb_f32_io ? (v.d_edit_red_emb_f32_io + col) : nullptr, 33);
    flush_row(v.d_b_scorer_f32_io ? (v.d_b_scorer_f32_io + col) : nullptr, 34);
}

// -----------------------------------------------------------------------------
// 4. Vectorized 128-bit Hopper SiLU + Bias Backward (W=384 & General W%8==0)
//    Replaces scalar 1-BF16/thread kernel with coalesced uint4 loads,
//    st.global.v4.u32 stores, and 1 red.global.v4.f32 per CTA (STACK: 0!).
// -----------------------------------------------------------------------------
__device__ __forceinline__ uint4 silu_bwd_u4_accum(uint4 pre_u, uint4 da_u, float db[8]) noexcept {
    auto pair = [](U32 pu, U32 du, float& b0, float& b1) -> U32 {
        const float2 pf = u32_to_f2(pu);
        const float2 df = u32_to_f2(du);
        const float o0 = df.x * dsilu_fast(pf.x);
        const float o1 = df.y * dsilu_fast(pf.y);
        b0 += o0;
        b1 += o1;
        return f2_to_u32(o0, o1);
    };
    return make_uint4(
        pair(pre_u.x, da_u.x, db[0], db[1]),
        pair(pre_u.y, da_u.y, db[2], db[3]),
        pair(pre_u.z, da_u.z, db[4], db[5]),
        pair(pre_u.w, da_u.w, db[6], db[7])
    );
}

__global__ void __launch_bounds__(128, 5) v72_silu_bias_bwd_gh200_w384_kernel(
    SiluBiasBwdGh200Config cfg,
    SiluBiasBwdGh200Views v
) {
    __shared__ float s_db[8][8][50];  // 12.8 KB, 0 bank conflicts
    const int tid = static_cast<int>(threadIdx.x);
    const int hw = tid >> 4;  // 0..7
    const int hl = tid & 15;  // 0..15

    float db0[8]{};
    float db1[8]{};
    float db2[8]{};

    const int total_hw = static_cast<int>(gridDim.x) * 8;
    const int global_hw = static_cast<int>(blockIdx.x) * 8 + hw;
    for (int r = global_hw; r < cfg.rows; r += total_hw) {
        const Sz off = static_cast<Sz>(r) * 384U;
        const auto* pre8 = reinterpret_cast<const uint4*>(v.pre + off);
        const auto* da8 = reinterpret_cast<const uint4*>(v.d_act + off);
        Bf16* dst = v.d_pre_out + off;

        const uint4 o0 = silu_bwd_u4_accum(__ldg(pre8 + hl), __ldg(da8 + hl), db0);
        const uint4 o1 = silu_bwd_u4_accum(__ldg(pre8 + hl + 16), __ldg(da8 + hl + 16), db1);
        const uint4 o2 = silu_bwd_u4_accum(__ldg(pre8 + hl + 32), __ldg(da8 + hl + 32), db2);
        ptx::st_global_v4_u32(dst + hl * 8, o0);
        ptx::st_global_v4_u32(dst + (hl + 16) * 8, o1);
        ptx::st_global_v4_u32(dst + (hl + 32) * 8, o2);
    }

    if (v.d_bias_f32_io != nullptr) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            s_db[hw][k][hl] = db0[k];
            s_db[hw][k][hl + 16] = db1[k];
            s_db[hw][k][hl + 32] = db2[k];
        }
        __syncthreads();
        if (tid < 96) {
            const int j0 = tid * 4;
            const int idx = j0 >> 3;
            const int k0 = j0 & 7;
            float t0 = 0.0F;
            float t1 = 0.0F;
            float t2 = 0.0F;
            float t3 = 0.0F;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                t0 += s_db[w][k0][idx];
                t1 += s_db[w][k0 + 1][idx];
                t2 += s_db[w][k0 + 2][idx];
                t3 += s_db[w][k0 + 3][idx];
            }
            ptx::red_global_add_v4_f32(v.d_bias_f32_io + j0, t0, t1, t2, t3);
        }
    }
}

__global__ void __launch_bounds__(128, 6) v72_silu_bias_bwd_gh200_kernel(
    SiluBiasBwdGh200Config cfg,
    SiluBiasBwdGh200Views v
) {
    const int cols8 = cfg.cols >> 3;
    const int c8 = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
    if (c8 >= cols8) {
        return;
    }
    const Sz cs = static_cast<Sz>(cfg.cols);
    float db[8]{};
    for (int r = static_cast<int>(blockIdx.y); r < cfg.rows; r += static_cast<int>(gridDim.y)) {
        const Sz off = static_cast<Sz>(r) * cs;
        const uint4 pu = __ldg(reinterpret_cast<const uint4*>(v.pre + off) + c8);
        const uint4 du = __ldg(reinterpret_cast<const uint4*>(v.d_act + off) + c8);
        ptx::st_global_v4_u32(v.d_pre_out + off + c8 * 8, silu_bwd_u4_accum(pu, du, db));
    }
    if (v.d_bias_f32_io != nullptr) {
        ptx::red_global_add_v4_f32(v.d_bias_f32_io + c8 * 8, db[0], db[1], db[2], db[3]);
        ptx::red_global_add_v4_f32(v.d_bias_f32_io + c8 * 8 + 4, db[4], db[5], db[6], db[7]);
    }
}

}  // namespace

bool try_launch_v72_pma4_pool_fwd_gh200(
    const Pma4V72Config& cfg,
    const Pma4V72FwdViews& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0) {
        return true;
    }
    if (cfg.width <= 0 || cfg.width > 512 || (cfg.width & 7) != 0 || cfg.seeds != kV72PmaSeeds ||
        cfg.seq_len <= 0 || cfg.seq_len > kPmaMaxSeq) {
        return false;
    }
    if (cfg.width == 384 && cfg.seq_len <= 40 && ptx::al16(v.encoded) && ptx::al16(v.seeds) &&
        ptx::al16(v.pooled_out)) {
        v72_pma4_pool_fwd_gh200_w384_kernel<<<
            static_cast<unsigned int>(cfg.batch),
            kPmaThreads,
            0U,
            stream>>>(cfg, v);
        return true;
    }
    const unsigned int blocks = static_cast<unsigned int>((cfg.batch + kPmaWarps - 1) / kPmaWarps);
    v72_pma4_pool_fwd_gh200_kernel<<<blocks, kPmaThreads, 0U, stream>>>(cfg, v);
    return true;
}

bool try_launch_v72_pma4_pool_bwd_gh200(
    const Pma4V72Config& cfg,
    const Pma4V72BwdViews& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0) {
        return true;
    }
    if (cfg.width <= 0 || cfg.width > 512 || (cfg.width & 7) != 0 || cfg.seeds != kV72PmaSeeds ||
        cfg.seq_len <= 0 || cfg.seq_len > kPmaMaxSeq || !ptx::al16(v.d_seeds_f32_io)) {
        return false;
    }
    const int sm = ptx::query_cur_sm_count();
    if (cfg.width == 384 && cfg.seq_len <= 40 && ptx::al16(v.encoded) && ptx::al16(v.seeds) &&
        ptx::al16(v.d_pooled) && ptx::al16(v.d_encoded_f32_io)) {
        const int max_b = sm * 5;
        const unsigned int blocks =
            static_cast<unsigned int>((cfg.batch < max_b) ? cfg.batch : max_b);
        v72_pma4_pool_bwd_gh200_w384_kernel<<<blocks, kPmaThreads, 0U, stream>>>(cfg, v);
        return true;
    }
    const int need = (cfg.batch + kPmaWarps - 1) / kPmaWarps;
    const int max_b = sm * 4;  // 528 CTAs on 132-SM GH200!
    const unsigned int blocks = static_cast<unsigned int>((need < max_b) ? need : max_b);
    if (cfg.width <= 384 && cfg.seq_len <= 40) {
        v72_pma4_pool_bwd_gh200_kernel<48, 40, true><<<blocks, kPmaThreads, 0U, stream>>>(cfg, v);
    } else {
        v72_pma4_pool_bwd_gh200_kernel<64, kPmaMaxSeq, false>
            <<<blocks, kPmaThreads, 0U, stream>>>(cfg, v);
    }
    return true;
}

bool try_launch_v72_edit_scorer_fwd_gh200(
    const EditScorerV72Config& cfg,
    const EditScorerV72FwdViews& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0) {
        return true;
    }
    if (cfg.width != 384 || !ptx::al16(v.tile_prim) || !ptx::al16(v.tile_edit) ||
        !ptx::al16(v.seat_proj) || !ptx::al16(v.glob_proj) || !ptx::al16(v.kind_emb) ||
        !ptx::al16(v.scal_emb) || !ptx::al16(v.null_prim) || !ptx::al16(v.null_seat) ||
        !ptx::al16(v.edit_cnt_emb) || !ptx::al16(v.edit_red_emb) || !ptx::al16(v.b_scorer) ||
        !ptx::al16(v.h_pre_out) || !ptx::al16(v.h_act_out)) {
        return false;
    }
    v72_edit_scorer_fwd_gh200_w384_kernel<<<
        static_cast<unsigned int>(cfg.batch),
        128U,
        0U,
        stream>>>(cfg, v);
    return true;
}

bool try_launch_v72_edit_scorer_bwd_gh200(
    const EditScorerV72Config& cfg,
    const EditScorerV72BwdViews& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0) {
        return true;
    }
    if (cfg.width <= 0 || (cfg.width & 3) != 0 || !ptx::al16(v.d_tile_prim_f32_io) ||
        !ptx::al16(v.d_tile_edit_f32_io) || !ptx::al16(v.d_seat_proj_f32_io) ||
        !ptx::al16(v.d_glob_proj_f32_io) || !ptx::al16(v.d_kind_emb_f32_io) ||
        !ptx::al16(v.d_scal_emb_f32_io) || !ptx::al16(v.d_null_prim_f32_io) ||
        !ptx::al16(v.d_null_seat_f32_io) || !ptx::al16(v.d_edit_cnt_emb_f32_io) ||
        !ptx::al16(v.d_edit_red_emb_f32_io) || !ptx::al16(v.d_b_scorer_f32_io)) {
        return false;
    }
    const unsigned int gy = static_cast<unsigned int>((cfg.width + 127) / 128);
    const int sm = ptx::query_cur_sm_count();
    const int max_gx = std::max(1, (sm * 8) / static_cast<int>(gy));  // 352x3 = 1,056 CTAs on GH200
    const unsigned int gx = static_cast<unsigned int>((cfg.batch < max_gx) ? cfg.batch : max_gx);
    v72_edit_scorer_bwd_gh200_kernel<<<dim3(gx, gy, 1U), 32U, 0U, stream>>>(cfg, v);
    return true;
}

bool try_launch_v72_silu_bias_bwd_gh200(
    const SiluBiasBwdGh200Config& cfg,
    const SiluBiasBwdGh200Views& v,
    cudaStream_t stream
) {
    if (cfg.rows <= 0 || cfg.cols <= 0) {
        return true;
    }
    if ((cfg.cols & 7) != 0 || !ptx::al16(v.pre) || !ptx::al16(v.d_act) ||
        !ptx::al16(v.d_pre_out) || !ptx::al16(v.d_bias_f32_io)) {
        return false;
    }
    const int sm = ptx::query_cur_sm_count();
    if (cfg.cols == 384) {
        const int need = (cfg.rows + 7) / 8;
        const int max_b = sm * 5;
        const unsigned int blocks = static_cast<unsigned int>((need < max_b) ? need : max_b);
        v72_silu_bias_bwd_gh200_w384_kernel<<<blocks, 128U, 0U, stream>>>(cfg, v);
        return true;
    }
    const int cols8 = cfg.cols >> 3;
    const unsigned int gx = static_cast<unsigned int>((cols8 + 127) / 128);
    const int max_gy = std::max(1, (sm * 6) / static_cast<int>(gx));
    const unsigned int gy = static_cast<unsigned int>((cfg.rows < max_gy) ? cfg.rows : max_gy);
    v72_silu_bias_bwd_gh200_kernel<<<dim3(gx, gy, 1U), 128U, 0U, stream>>>(cfg, v);
    return true;
}

}  // namespace hydra3::v72::gh200
