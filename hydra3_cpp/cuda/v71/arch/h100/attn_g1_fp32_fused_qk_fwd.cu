#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "detail/v71_vec4_common.cuh"
#include "hydra3/v71/arch/h100_tf32.cuh"
#include "v71/arch/h100/detail/h100_env.cuh"
#include "v71/arch/h100/detail/h100_vec_helpers.cuh"

namespace hydra3::v71::kernels {

namespace {

using Sz = std::size_t;
using detail::warp_sum_f32;
using h100_vec::is_al;
using h100_vec::warp_max_f32;

constexpr int kS = 39;
constexpr int kD = 64;
constexpr int kRowsPad = 41;  // odd stride -> zero SMEM bank conflicts on [64][41]
constexpr int kThreads = 128;
constexpr int kWarps = kThreads / 32;  // 4 warps
constexpr float kInvD = 1.0F / static_cast<float>(kD);
constexpr float kScale = 0.125F;  // 1 / sqrt(64)

__device__ __forceinline__ Sz sz(int x) noexcept {
    return static_cast<Sz>(x);
}

__device__ __forceinline__ float sigmoid_f32(float z) noexcept {
    return 1.0F / (1.0F + expf(-z));
}

// Persistent Hopper Pure-IEEE-FP32 Fused QK-RMSNorm + G1 Attention Forward (T=39, HD=64):
//   - 100% pure IEEE FP32 math (fmaf / rsqrtf / expf) — zero TF32 or BF16 rounding.
//   - Eliminates q_norm / k_norm HBM round-trips during FP32 eval & inference, and replaces
//     common's 39-shuffle-per-row dot product with register-tiled 5x2 FFMA + register softmax
//     + warp-shuffle P@V (5.0 FMA/LDS, zero SMEM for S/P, ~31 KiB SMEM -> 6 CTAs/SM, STACK: 0).
template <bool kWriteTrain, bool kComputeHealth>
__global__ __launch_bounds__(kThreads, 6) void v71_attn_g1_fused_qk_fwd_fp32_h100_kernel(
    AttnG1FusedQkTf32Config cfg,
    AttnG1FusedQkFp32FwdViews v
) {
    alignas(16) __shared__ float s_q_t[kD][kRowsPad];
    alignas(16) __shared__ float s_k_t[kD][kRowsPad];
    alignas(16) __shared__ float s_v[kS + 1][kD];
    __shared__ float s_health[kWarps][4];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0 = lane;
    const int d1 = lane + 32;

    const int h = static_cast<int>(blockIdx.y);
    const int b0 = static_cast<int>(blockIdx.x);
    const int b_stride = static_cast<int>(gridDim.x);
    const int heads = cfg.heads;
    const Sz w = sz(heads) * sz(kD);
    const Sz qs = 4U * w;
    const Sz ho = sz(h) * sz(kD);

    // Hoist per-head Q/K RMSNorm gammas once into registers (zero SMEM / zero initial sync).
    const float qg0 = __ldg(v.q_gamma + ho + sz(d0));
    const float qg1 = __ldg(v.q_gamma + ho + sz(d1));
    const float kg0 = __ldg(v.k_gamma + ho + sz(d0));
    const float kg1 = __ldg(v.k_gamma + ho + sz(d1));

    if (tid < kD) {
        s_q_t[tid][kS] = 0.0F;
        s_k_t[tid][kS] = 0.0F;
    }
    if constexpr (kComputeHealth) {
        if (tid < kWarps * 4) {
            s_health[tid >> 2][tid & 3] = 0.0F;
        }
    }
    __syncthreads();

    float h_sum = 0.0F;
    float h_sum2 = 0.0F;
    float h_lo = 0.0F;
    float h_hi = 0.0F;

    for (int b = b0; b < cfg.batch; b += b_stride) {
        const Sz bt_base = sz(b) * sz(kS);

        // Stage 1: Cooperative QK-RMSNorm + V staging into SMEM (4 warps across 39 tokens).
        for (int r = warp; r < kS; r += kWarps) {
            const Sz row = bt_base + sz(r);
            const Sz q_base = row * qs + ho;
            const Sz k_base = q_base + 2U * w;
            const Sz v_base = q_base + 3U * w;

            const float q0 = __ldg(v.qgkv + q_base + sz(d0));
            const float q1 = __ldg(v.qgkv + q_base + sz(d1));
            const float rq = rsqrtf(warp_sum_f32(fmaf(q0, q0, q1 * q1)) * kInvD + cfg.rms_eps);
            const float qn0 = q0 * rq * qg0;
            const float qn1 = q1 * rq * qg1;
            s_q_t[d0][r] = qn0;
            s_q_t[d1][r] = qn1;

            const float k0 = __ldg(v.qgkv + k_base + sz(d0));
            const float k1 = __ldg(v.qgkv + k_base + sz(d1));
            const float rk = rsqrtf(warp_sum_f32(fmaf(k0, k0, k1 * k1)) * kInvD + cfg.rms_eps);
            const float kn0 = k0 * rk * kg0;
            const float kn1 = k1 * rk * kg1;
            s_k_t[d0][r] = kn0;
            s_k_t[d1][r] = kn1;

            s_v[r][d0] = __ldg(v.qgkv + v_base + sz(d0));
            s_v[r][d1] = __ldg(v.qgkv + v_base + sz(d1));

            if constexpr (kWriteTrain) {
                const Sz out_base = row * w + ho;
                if (v.q_norm_out != nullptr) {
                    v.q_norm_out[out_base + sz(d0)] = qn0;
                    v.q_norm_out[out_base + sz(d1)] = qn1;
                }
                if (v.k_norm_out != nullptr) {
                    v.k_norm_out[out_base + sz(d0)] = kn0;
                    v.k_norm_out[out_base + sz(d1)] = kn1;
                }
                if (lane == 0) {
                    const Sz rh = row * sz(heads) + sz(h);
                    if (v.q_rstd_out != nullptr) {
                        v.q_rstd_out[rh] = rq;
                    }
                    if (v.k_rstd_out != nullptr) {
                        v.k_rstd_out[rh] = rk;
                    }
                }
            }
        }
        __syncthreads();

        // Stage 2: Each warp owns 10 query rows (2 register-tiled passes of 5 rows):
        //   S = Q @ K^T (5x2 FFMA, zero bank conflicts, zero shuffles)
        //   -> register softmax (2 shuffles/row, zero SMEM)
        //   -> O = P @ V (5.0 FMA/LDS via __shfl_sync) -> G1 sigmoid gate -> coalesced store.
        const bool k1_valid = (lane < (kS - 32));
        for (int pass = 0; pass < 2; ++pass) {
            const int r_base = warp * 10 + pass * 5;
            float s0[5] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
            float s1[5] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F};

#pragma unroll 4
            for (int d = 0; d < kD; ++d) {
                const float kv0 = s_k_t[d][lane];
                const float kv1 = k1_valid ? s_k_t[d][lane + 32] : 0.0F;
#pragma unroll
                for (int m = 0; m < 5; ++m) {
                    const float qv = s_q_t[d][r_base + m];
                    s0[m] = fmaf(qv, kv0, s0[m]);
                    s1[m] = fmaf(qv, kv1, s1[m]);
                }
            }

            // Pure IEEE FP32 register softmax across all 39 keys.
#pragma unroll
            for (int m = 0; m < 5; ++m) {
                const float x0 = s0[m] * kScale;
                const float x1 = k1_valid ? (s1[m] * kScale) : -INFINITY;
                const float mx = warp_max_f32(fmaxf(x0, x1));
                const float e0 = expf(x0 - mx);
                const float e1 = k1_valid ? expf(x1 - mx) : 0.0F;
                const float se = warp_sum_f32(e0 + e1);
                const float inv_se = 1.0F / se;
                s0[m] = e0 * inv_se;
                s1[m] = e1 * inv_se;
                if constexpr (kWriteTrain) {
                    const int r = r_base + m;
                    if (lane == 0 && r < kS && v.lse_out != nullptr) {
                        const Sz lse_idx = (sz(b) * sz(heads) + sz(h)) * sz(kS) + sz(r);
                        v.lse_out[lse_idx] = mx + logf(se);
                    }
                }
            }

            // O = P @ V in registers (d0 = lane, d1 = lane + 32).
            float o0[5] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
            float o1[5] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll 1
            for (int k = 0; k < 32; ++k) {
                const float vv0 = s_v[k][d0];
                const float vv1 = s_v[k][d1];
#pragma unroll
                for (int m = 0; m < 5; ++m) {
                    const float pm = __shfl_sync(0xFFFFFFFFU, s0[m], k);
                    o0[m] = fmaf(pm, vv0, o0[m]);
                    o1[m] = fmaf(pm, vv1, o1[m]);
                }
            }
#pragma unroll 1
            for (int k = 0; k < (kS - 32); ++k) {
                const float vv0 = s_v[32 + k][d0];
                const float vv1 = s_v[32 + k][d1];
#pragma unroll
                for (int m = 0; m < 5; ++m) {
                    const float pm = __shfl_sync(0xFFFFFFFFU, s1[m], k);
                    o0[m] = fmaf(pm, vv0, o0[m]);
                    o1[m] = fmaf(pm, vv1, o1[m]);
                }
            }

            // Fused G1 sigmoid gate + coalesced output write.
#pragma unroll
            for (int m = 0; m < 5; ++m) {
                const int r = r_base + m;
                if (r >= kS) {
                    continue;
                }
                const Sz row = bt_base + sz(r);
                const Sz out_base = row * w + ho;
                const Sz g_base = row * qs + w + ho;
                const float gate0 = sigmoid_f32(__ldg(v.qgkv + g_base + sz(d0)));
                const float gate1 = sigmoid_f32(__ldg(v.qgkv + g_base + sz(d1)));
                if constexpr (kWriteTrain) {
                    if (v.attn_raw_out != nullptr) {
                        v.attn_raw_out[out_base + sz(d0)] = o0[m];
                        v.attn_raw_out[out_base + sz(d1)] = o1[m];
                    }
                }
                v.out_gated[out_base + sz(d0)] = o0[m] * gate0;
                v.out_gated[out_base + sz(d1)] = o1[m] * gate1;
                if constexpr (kComputeHealth) {
                    h_sum += gate0 + gate1;
                    h_sum2 = fmaf(gate0, gate0, fmaf(gate1, gate1, h_sum2));
                    h_lo += ((gate0 < 0.05F) ? 1.0F : 0.0F) + ((gate1 < 0.05F) ? 1.0F : 0.0F);
                    h_hi += ((gate0 > 0.95F) ? 1.0F : 0.0F) + ((gate1 > 0.95F) ? 1.0F : 0.0F);
                }
            }
        }
        if (b + b_stride < cfg.batch) {
            __syncthreads();
        }
    }

    if constexpr (kComputeHealth) {
        if (v.g1_head_stats != nullptr) {
            h_sum = warp_sum_f32(h_sum);
            h_sum2 = warp_sum_f32(h_sum2);
            h_lo = warp_sum_f32(h_lo);
            h_hi = warp_sum_f32(h_hi);
            if (lane == 0) {
                s_health[warp][0] = h_sum;
                s_health[warp][1] = h_sum2;
                s_health[warp][2] = h_lo;
                s_health[warp][3] = h_hi;
            }
            __syncthreads();
            if (tid < 4) {
                const float tot =
                    s_health[0][tid] + s_health[1][tid] + s_health[2][tid] + s_health[3][tid];
                atomicAdd(v.g1_head_stats + sz(h) * 4U + sz(tid), tot);
            }
        }
    }
}

}  // namespace

bool try_launch_v71_attn_g1_fused_qk_fwd_fp32_h100(
    const AttnG1FusedQkTf32Config& cfg,
    const AttnG1FusedQkFp32FwdViews& v,
    cudaStream_t stream
) {
    const bool ok = (cfg.batch > 0) && (cfg.seq_len == kS) && (cfg.heads > 0) &&
        (cfg.head_dim == kD) && (v.qgkv != nullptr) && (v.q_gamma != nullptr) &&
        (v.k_gamma != nullptr) && (v.out_gated != nullptr) && is_al(v.qgkv, 15U) &&
        is_al(v.q_gamma, 15U) && is_al(v.k_gamma, 15U) && is_al(v.out_gated, 15U);
    if (!ok) {
        return false;
    }
    const int max_wave_ctas = std::max(1, detail::query_cur_sm_count() * 6);
    const int b_ctas = std::min(cfg.batch, std::max(1, max_wave_ctas / cfg.heads));
    const dim3 grid(static_cast<unsigned int>(b_ctas), static_cast<unsigned int>(cfg.heads), 1U);
    const bool write_train = (v.q_norm_out != nullptr) || (v.k_norm_out != nullptr) ||
        (v.lse_out != nullptr) || (v.attn_raw_out != nullptr) || (v.q_rstd_out != nullptr) ||
        (v.k_rstd_out != nullptr);
    const bool health = cfg.compute_health && (v.g1_head_stats != nullptr);
    if (write_train) {
        if (health) {
            v71_attn_g1_fused_qk_fwd_fp32_h100_kernel<true, true>
                <<<grid, kThreads, 0U, stream>>>(cfg, v);
        } else {
            v71_attn_g1_fused_qk_fwd_fp32_h100_kernel<true, false>
                <<<grid, kThreads, 0U, stream>>>(cfg, v);
        }
    } else if (health) {
        v71_attn_g1_fused_qk_fwd_fp32_h100_kernel<false, true>
            <<<grid, kThreads, 0U, stream>>>(cfg, v);
    } else {
        v71_attn_g1_fused_qk_fwd_fp32_h100_kernel<false, false>
            <<<grid, kThreads, 0U, stream>>>(cfg, v);
    }
    return true;
}

}  // namespace hydra3::v71::kernels
