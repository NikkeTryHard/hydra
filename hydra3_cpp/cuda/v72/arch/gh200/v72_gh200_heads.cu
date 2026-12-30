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

__global__ void v72_pma4_pool_fwd_gh200_w256_kernel(Pma4V72Config cfg, Pma4V72FwdViews v);
__global__ void v72_pma4_pool_fwd_gh200_w384_kernel(Pma4V72Config cfg, Pma4V72FwdViews v);
__global__ void v72_pma4_pool_fwd_gh200_kernel(Pma4V72Config cfg, Pma4V72FwdViews v);
__global__ void v72_pma4_pool_bwd_gh200_w256_kernel(Pma4V72Config cfg, Pma4V72BwdViews v);
__global__ void v72_pma4_pool_bwd_gh200_w384_kernel(Pma4V72Config cfg, Pma4V72BwdViews v);

namespace {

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
