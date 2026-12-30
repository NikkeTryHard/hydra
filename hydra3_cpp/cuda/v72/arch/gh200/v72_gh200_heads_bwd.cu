#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "hydra3/v72/arch/gh200_opt.hpp"
#include "v72/arch/gh200/detail/gh200_ptx.cuh"
#include "v72_gh200_heads_detail.cuh"

namespace hydra3::v72::gh200 {
using namespace heads_detail;
namespace ptx = hydra3::v72::gh200::detail;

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

}  // namespace hydra3::v72::gh200
