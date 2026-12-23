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

// 1A-256. 1-Read SMEM-Cached Exact W=256 PMA-4 Forward (1 CTA/state, 4 warps = 4 seeds)
//         16 lanes x 2 uint4 = 256 exact on dot product AND 32 lanes x 1 uint4 = 256 exact
//         on weighted sum -> 0% dead lanes on EVERY phase, 20.6 KiB SMEM, STACK: 0!
__global__ void __launch_bounds__(kPmaThreads, 6) v72_pma4_pool_fwd_gh200_w256_kernel(
    Pma4V72Config cfg,
    Pma4V72FwdViews v
) {
    __shared__ uint4 s_enc[40][32];  // 20,480 B (10 CTAs/SM on Hopper 228 KiB, 4 on non-Hopper)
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
        v.encoded + static_cast<Sz>(b) * static_cast<Sz>(seq) * 256U
    );

    // Coalesced single DRAM read of entire [seq, 256] state into SMEM (zero div/mod).
    const int total_u4 = seq * 32;
    for (int i = tid; i < total_u4; i += kPmaThreads) {
        s_enc[i >> 5][i & 31] = enc_b[i];
    }
    __syncthreads();

    const int hw = lane >> 4;  // 0..1 (2 tokens at a time per warp)
    const int hl = lane & 15;  // 0..15 (16 lanes x 2 uint4s = 256 exact)
    const auto* seed_p = reinterpret_cast<const uint4*>(v.seeds + static_cast<Sz>(warp) * 256U);
    const uint4 q0 = seed_p[hl];
    const uint4 q1 = seed_p[hl + 16];
    constexpr float kInvSqrt256 = 0.0625F;

    for (int t0 = 0; t0 < seq; t0 += 2) {
        const int t = t0 + hw;
        float dot = 0.0F;
        if (t < seq) {
            dot = dot_u4_bf16(q0, s_enc[t][hl]) + dot_u4_bf16(q1, s_enc[t][hl + 16]);
        }
        dot = half_warp_sum(dot);
        if (t < seq && hl == 0) {
            s_attn[warp][t] = dot * kInvSqrt256;
        }
    }
    __syncwarp();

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

    // 32 lanes x 1 uint4 = 256 exact -> zero loop, 0% dead lanes, zero second DRAM read!
    Bf16* dst_b = v.pooled_out +
        (static_cast<Sz>(b) * static_cast<Sz>(kV72PmaSeeds) + static_cast<Sz>(warp)) * 256U;
    float o[8]{};
    for (int t = 0; t < seq; ++t) {
        const float a = s_attn[warp][t];
        const uint4 xv = s_enc[t][lane];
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
    ptx::st_global_v4_u32(dst_b + lane * 8, out_v);
}

// 1A. 1-Read SMEM-Cached Exact W=384 PMA-4 Forward (1 CTA/state, 4 warps = 4 seeds)
//     Reads encoded[39, 384] ONCE into 30 KB SMEM (half DRAM reads, 4x CTAs/SM vs Pass-1)!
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

// 1B. Generic W<=512 Warp-Per-State PMA-4 Forward Fallback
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

// 2A-256. Single-Read Bank-Conflict-Free Exact W=256 PMA-4 Backward (GH200)
//         16 lanes x 2 uint4 = 256 exact -> 0% dead lanes, 25.25 KiB SMEM -> 6+ CTAs/SM, STACK: 0!
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
constexpr int kPmaBwdW256MinBlocks = 6;
#else
constexpr int kPmaBwdW256MinBlocks = 3;
#endif

__global__ void __launch_bounds__(
    kPmaThreads,
    kPmaBwdW256MinBlocks
) v72_pma4_pool_bwd_gh200_w256_kernel(Pma4V72Config cfg, Pma4V72BwdViews v) {
    __shared__ uint4 s_enc[40][32];  // 20,480 B
    __shared__ uint4 s_q[kV72PmaSeeds][32];  // 2,048 B
    __shared__ uint4 s_dp[kV72PmaSeeds][32];  // 2,048 B
    __shared__ float s_dz[kV72PmaSeeds][40];  // 640 B
    __shared__ float s_attn[kV72PmaSeeds][40];  // 640 B (total 25,856 B -> 8 CTAs/SM Hopper!)

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;  // 0..3 (1 warp per seed)
    const int lane = tid & 31;  // 0..31
    const int hw = lane >> 4;  // 0..1
    const int hl = lane & 15;  // 0..15
    const int ghw = tid >> 4;  // 0..7 (8 half-warps across CTA)
    const int seq = cfg.seq_len;
    constexpr float kInvSqrt256 = 0.0625F;

    s_q[warp][lane] =
        __ldg(reinterpret_cast<const uint4*>(v.seeds + static_cast<Sz>(warp) * 256U) + lane);
    __syncthreads();

    float ds0[8]{};
    float ds1[8]{};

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

    const int total_u4 = seq * 32;
    const int total_attn = kV72PmaSeeds * seq;
    const int stride_b = static_cast<int>(gridDim.x);
    for (int b = static_cast<int>(blockIdx.x); b < cfg.batch; b += stride_b) {
        const auto* enc_b = reinterpret_cast<const uint4*>(
            v.encoded + static_cast<Sz>(b) * static_cast<Sz>(seq) * 256U
        );
        for (int i = tid; i < total_u4; i += kPmaThreads) {
            s_enc[i >> 5][i & 31] = __ldg(enc_b + i);
        }
        const auto* dp_b = reinterpret_cast<const uint4*>(
            v.d_pooled + static_cast<Sz>(b) * static_cast<Sz>(kV72PmaSeeds) * 256U
        );
        s_dp[warp][lane] = __ldg(dp_b + tid);
        const float* attn_b =
            v.attn_w + static_cast<Sz>(b) * static_cast<Sz>(kV72PmaSeeds) * static_cast<Sz>(seq);
        for (int i = tid; i < total_attn; i += kPmaThreads) {
            const int s = i / seq;
            const int t = i - s * seq;
            s_attn[s][t] = __ldg(attn_b + i);
        }
        __syncthreads();

        const uint4 dp0 = s_dp[warp][hl];
        const uint4 dp1 = s_dp[warp][hl + 16];
        for (int t0 = 0; t0 < seq; t0 += 2) {
            const int t = t0 + hw;
            float dot = 0.0F;
            if (t < seq) {
                dot = dot_u4_bf16(dp0, s_enc[t][hl]) + dot_u4_bf16(dp1, s_enc[t][hl + 16]);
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
            s_dz[warp][t] = s_attn[warp][t] * (s_dz[warp][t] - m) * kInvSqrt256;
        }
        __syncthreads();

        float* denc_b = v.d_encoded_f32_io + static_cast<Sz>(b) * static_cast<Sz>(seq) * 256U;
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
                float* dst = denc_b + static_cast<Sz>(t) * 256U + idx * 8;
                const float4 v0 = *reinterpret_cast<const float4*>(dst);
                const float4 v1 = *reinterpret_cast<const float4*>(dst + 4);
                *reinterpret_cast<float4*>(dst) =
                    make_float4(v0.x + dx[0], v0.y + dx[1], v0.z + dx[2], v0.w + dx[3]);
                *reinterpret_cast<float4*>(dst + 4) =
                    make_float4(v1.x + dx[4], v1.y + dx[5], v1.z + dx[6], v1.w + dx[7]);
            };
#pragma unroll 1
            for (int ch = 0; ch < 2; ++ch) {
                update_denc_chunk(hl + ch * 16);
            }
        }

        if (v.d_seeds_f32_io != nullptr) {
            for (int t = hw; t < seq; t += 2) {
                const float dz = s_dz[warp][t];
                accum_f8(ds0, s_enc[t][hl], dz);
                accum_f8(ds1, s_enc[t][hl + 16], dz);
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
                float* dst = v.d_seeds_f32_io + static_cast<Sz>(warp) * 256U + idx * 8;
                ptx::red_global_add_v4_f32(dst, ds[0], ds[1], ds[2], ds[3]);
                ptx::red_global_add_v4_f32(dst + 4, ds[4], ds[5], ds[6], ds[7]);
            }
        };
        flush_chunk(ds0, hl);
        flush_chunk(ds1, hl + 16);
    }
}

// 2A. Single-Read Bank-Conflict-Free Exact W=384 PMA-4 Backward (GH200)
//     Reads encoded[39, 384] ONCE into 30 KB SMEM (half DRAM reads vs Pass-1),
//     accumulates d_seeds in pure CTA registers (zero SMEM bank conflicts!),
//     and flushes via warp shuffle + red.global.v4.f32 (37.25 KB SMEM -> 6 CTAs/SM, STACK: 0!).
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

// 2B. Generic W<=512 Bank-Padded 132-SM PMA-4 Backward Fallback (18m/21m)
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
        cfg.seq_len <= 0 || cfg.seq_len > kPmaMaxSeq || v.encoded == nullptr ||
        v.seeds == nullptr || v.pooled_out == nullptr || !ptx::al16(v.encoded) ||
        !ptx::al16(v.seeds) || !ptx::al16(v.pooled_out)) {
        return false;
    }
    if (cfg.width == 256 && cfg.seq_len <= 40) {
        v72_pma4_pool_fwd_gh200_w256_kernel<<<
            static_cast<unsigned int>(cfg.batch),
            kPmaThreads,
            0U,
            stream>>>(cfg, v);
        return true;
    }
    if (cfg.width == 384 && cfg.seq_len <= 40) {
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
        cfg.seq_len <= 0 || cfg.seq_len > kPmaMaxSeq || v.encoded == nullptr ||
        v.seeds == nullptr || v.d_pooled == nullptr || v.attn_w == nullptr ||
        v.d_encoded_f32_io == nullptr || !ptx::al16(v.encoded) || !ptx::al16(v.seeds) ||
        !ptx::al16(v.d_pooled) || !ptx::al16(v.d_encoded_f32_io) || !ptx::al16(v.d_seeds_f32_io)) {
        return false;
    }
    const int sm = ptx::query_cur_sm_count();
    if (cfg.width == 256 && cfg.seq_len <= 40) {
        const int max_b = sm * (ptx::query_cur_is_hopper() ? 6 : 3);
        const unsigned int blocks =
            static_cast<unsigned int>((cfg.batch < max_b) ? cfg.batch : max_b);
        v72_pma4_pool_bwd_gh200_w256_kernel<<<blocks, kPmaThreads, 0U, stream>>>(cfg, v);
        return true;
    }
    if (cfg.width == 384 && cfg.seq_len <= 40) {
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

}  // namespace hydra3::v72::gh200
