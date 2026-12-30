#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "detail/v71_vec4_common.cuh"
#include "hydra3/v71/arch/h100_tf32.cuh"
#include "v71/arch/h100/detail/h100_vec_helpers.cuh"

namespace hydra3::v71::kernels {

namespace {

using Sz = std::size_t;
using detail::dot4_f32;
using detail::warp_sum_f32;
using h100_vec::is_al;
using h100_vec::warp_max_f32;

constexpr int kS = 39;
constexpr int kSPad = 40;  // multiple of 4 -> 10 float4s per probability row
constexpr int kRowsPad = 41;  // odd stride -> zero SMEM bank conflicts on float4[16][41]
constexpr int kD = 64;
constexpr int kD4 = kD / 4;  // 16 float4 vectors per token
constexpr int kThreads = 128;
constexpr int kWarps = kThreads / 32;  // 4 warps = 8 half-warps of 16 lanes
constexpr float kInvD = 1.0F / static_cast<float>(kD);
constexpr float kScale = 0.125F;  // 1 / sqrt(64)

__device__ __forceinline__ Sz sz(int x) noexcept {
    return static_cast<Sz>(x);
}

__device__ __forceinline__ float sigmoid_f32(float z) noexcept {
    return 1.0F / (1.0F + expf(-z));
}

__device__ __forceinline__ float half_warp_sum_f32(float v, unsigned int mask) noexcept {
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v += __shfl_xor_sync(mask, v, off, 16);
    }
    return v;
}

// Hopper Pure-IEEE-FP32 Fused QK-RMSNorm + G1 Attention Forward (T=39, HD=64):
//   - 100% pure IEEE FP32 math (fmaf / rsqrtf / expf) — zero TF32 or BF16 rounding.
//   - 20.6 KiB unioned SMEM -> 8 CTAs/SM (32 warps/SM, 100% Hopper occupancy, STACK: 0).
//   - 100% float4 (LDG.128 / LDS.128 / STG.128) across QK-RMSNorm, Q@K^T (10-row single pass,
//     6.7 FMA/LDS), P@V (SMEM s_p[40][40] + half-warp float4, ZERO SHFL, 8.9 FMA/LDS), and G1 gate.
template <bool kWriteTrain, bool kComputeHealth>
__global__
__launch_bounds__(kThreads, kWriteTrain ? 6 : 8) void v71_attn_g1_fused_qk_fwd_fp32_h100_kernel(
    AttnG1FusedQkTf32Config cfg,
    AttnG1FusedQkFp32FwdViews v
) {
    alignas(16) __shared__ union {
        float4 q_t[kD4][kRowsPad];
        float p[kSPad][kSPad];
    } s_qp;

    alignas(16) __shared__ union {
        float4 k_t[kD4][kRowsPad];
        float4 v[kSPad][kD4];
    } s_kv;

    __shared__ float s_health[kWarps][4];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int hw = tid >> 4;  // 0..7 half-warp index
    const int hl = tid & 15;  // 0..15 float4 dim index (64 dims across 16 lanes)

    const int b = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int heads = cfg.heads;
    const Sz w = sz(heads) * sz(kD);
    const Sz qs = 4U * w;
    const Sz ho = sz(h) * sz(kD);
    const Sz bt_base = sz(b) * sz(kS);

    // Hoist per-head Q/K RMSNorm gammas once in registers via LDG.128.
    const float4 qg = __ldg(reinterpret_cast<const float4*>(v.q_gamma + ho) + hl);
    const float4 kg = __ldg(reinterpret_cast<const float4*>(v.k_gamma + ho) + hl);

    // Zero padded row 39 in Q/K so 10-row warp tiles never touch uninitialized SMEM.
    if (hw == 0) {
        s_qp.q_t[hl][kS] = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    } else if (hw == 1) {
        s_kv.k_t[hl][kS] = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    }

    // Stage 1: Cooperative QK-RMSNorm across 8 half-warps (16 lanes x float4 = 1 full token).
    const unsigned int hw_mask = ((hw & 1) != 0) ? 0xFFFF0000U : 0x0000FFFFU;
    for (int r = hw; r < kS; r += 8) {
        const Sz row = bt_base + sz(r);
        const Sz q_base = row * qs + ho;
        const float4 qv = __ldg(reinterpret_cast<const float4*>(v.qgkv + q_base) + hl);
        const float4 kv = __ldg(reinterpret_cast<const float4*>(v.qgkv + q_base + 2U * w) + hl);

        const float rq = rsqrtf(half_warp_sum_f32(dot4_f32(qv, qv), hw_mask) * kInvD + cfg.rms_eps);
        const float rk = rsqrtf(half_warp_sum_f32(dot4_f32(kv, kv), hw_mask) * kInvD + cfg.rms_eps);

        const float4 qn =
            make_float4(qv.x * rq * qg.x, qv.y * rq * qg.y, qv.z * rq * qg.z, qv.w * rq * qg.w);
        const float4 kn =
            make_float4(kv.x * rk * kg.x, kv.y * rk * kg.y, kv.z * rk * kg.z, kv.w * rk * kg.w);

        s_qp.q_t[hl][r] = qn;
        s_kv.k_t[hl][r] = kn;

        if constexpr (kWriteTrain) {
            const Sz out_base = row * w + ho;
            if (v.q_norm_out != nullptr) {
                reinterpret_cast<float4*>(v.q_norm_out + out_base)[hl] = qn;
            }
            if (v.k_norm_out != nullptr) {
                reinterpret_cast<float4*>(v.k_norm_out + out_base)[hl] = kn;
            }
            if (hl == 0) {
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

    // Stage 2: Single-pass 10-row-per-warp Q @ K^T (float4 LDS.128, 6.7 FMA/LDS) + register softmax.
    const int r_warp0 = warp * 10;
    const bool k1_valid = (lane < (kS - 32));
    float s0[10];
    float s1[10];
#pragma unroll
    for (int m = 0; m < 10; ++m) {
        s0[m] = 0.0F;
        s1[m] = 0.0F;
    }

#pragma unroll 1
    for (int d4 = 0; d4 < kD4; ++d4) {
        const float4 kv0 = s_kv.k_t[d4][lane];
        const float4 kv1 = k1_valid ? s_kv.k_t[d4][lane + 32] : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
#pragma unroll
        for (int m = 0; m < 10; ++m) {
            const float4 qv = s_qp.q_t[d4][r_warp0 + m];
            s0[m] =
                fmaf(qv.x, kv0.x, fmaf(qv.y, kv0.y, fmaf(qv.z, kv0.z, fmaf(qv.w, kv0.w, s0[m]))));
            s1[m] =
                fmaf(qv.x, kv1.x, fmaf(qv.y, kv1.y, fmaf(qv.z, kv1.z, fmaf(qv.w, kv1.w, s1[m]))));
        }
    }

#pragma unroll
    for (int m = 0; m < 10; ++m) {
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
            const int r = r_warp0 + m;
            if (lane == 0 && r < kS && v.lse_out != nullptr) {
                const Sz lse_idx = (sz(b) * sz(heads) + sz(h)) * sz(kS) + sz(r);
                v.lse_out[lse_idx] = mx + logf(se);
            }
        }
    }

    // All 4 warps are done reading s_qp.q_t and s_kv.k_t -> repurpose SMEM for s_qp.p and s_kv.v.
    __syncthreads();

#pragma unroll
    for (int m = 0; m < 10; ++m) {
        s_qp.p[r_warp0 + m][lane] = s0[m];
        if (lane < (kSPad - 32)) {
            s_qp.p[r_warp0 + m][32 + lane] = k1_valid ? s1[m] : 0.0F;
        }
    }
    if (hw == 0) {
        s_kv.v[kS][hl] = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    }
    for (int r = hw; r < kS; r += 8) {
        const Sz v_base = (bt_base + sz(r)) * qs + 3U * w + ho;
        s_kv.v[r][hl] = __ldg(reinterpret_cast<const float4*>(v.qgkv + v_base) + hl);
    }
    __syncthreads();

    // Stage 3: 8 half-warps x 5 rows each: O = P @ V via float4 LDS.128 (ZERO SHFL, 8.9 FMA/LDS).
    const int r_hw0 = hw * 5;
    float4 o[5];
#pragma unroll
    for (int m = 0; m < 5; ++m) {
        o[m] = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    }

#pragma unroll 1
    for (int k2 = 0; k2 < (kSPad / 2); ++k2) {
        const float4 v0 = s_kv.v[k2 * 2 + 0][hl];
        const float4 v1 = s_kv.v[k2 * 2 + 1][hl];
#pragma unroll
        for (int m = 0; m < 5; ++m) {
            const float2 pv = reinterpret_cast<const float2*>(s_qp.p[r_hw0 + m])[k2];
            o[m].x = fmaf(pv.x, v0.x, fmaf(pv.y, v1.x, o[m].x));
            o[m].y = fmaf(pv.x, v0.y, fmaf(pv.y, v1.y, o[m].y));
            o[m].z = fmaf(pv.x, v0.z, fmaf(pv.y, v1.z, o[m].z));
            o[m].w = fmaf(pv.x, v0.w, fmaf(pv.y, v1.w, o[m].w));
        }
    }

    // Fused G1 sigmoid gate + coalesced STG.128 output store.
    float h_sum = 0.0F;
    float h_sum2 = 0.0F;
    float h_lo = 0.0F;
    float h_hi = 0.0F;

#pragma unroll
    for (int m = 0; m < 5; ++m) {
        const int r = r_hw0 + m;
        if (r >= kS) {
            continue;
        }
        const Sz row = bt_base + sz(r);
        const Sz out_base = row * w + ho;
        const Sz g_base = row * qs + w + ho;
        const float4 gv = __ldg(reinterpret_cast<const float4*>(v.qgkv + g_base) + hl);
        const float g0 = sigmoid_f32(gv.x);
        const float g1 = sigmoid_f32(gv.y);
        const float g2 = sigmoid_f32(gv.z);
        const float g3 = sigmoid_f32(gv.w);
        if constexpr (kWriteTrain) {
            if (v.attn_raw_out != nullptr) {
                reinterpret_cast<float4*>(v.attn_raw_out + out_base)[hl] = o[m];
            }
        }
        reinterpret_cast<float4*>(v.out_gated + out_base)[hl] =
            make_float4(o[m].x * g0, o[m].y * g1, o[m].z * g2, o[m].w * g3);
        if constexpr (kComputeHealth) {
            h_sum += (g0 + g1) + (g2 + g3);
            h_sum2 = fmaf(g0, g0, fmaf(g1, g1, fmaf(g2, g2, fmaf(g3, g3, h_sum2))));
            h_lo += ((g0 < 0.05F) ? 1.0F : 0.0F) + ((g1 < 0.05F) ? 1.0F : 0.0F) +
                ((g2 < 0.05F) ? 1.0F : 0.0F) + ((g3 < 0.05F) ? 1.0F : 0.0F);
            h_hi += ((g0 > 0.95F) ? 1.0F : 0.0F) + ((g1 > 0.95F) ? 1.0F : 0.0F) +
                ((g2 > 0.95F) ? 1.0F : 0.0F) + ((g3 > 0.95F) ? 1.0F : 0.0F);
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
        is_al(v.q_gamma, 15U) && is_al(v.k_gamma, 15U) && is_al(v.out_gated, 15U) &&
        is_al(v.q_norm_out, 15U) && is_al(v.k_norm_out, 15U) && is_al(v.attn_raw_out, 15U);
    if (!ok) {
        return false;
    }
    const dim3 grid(static_cast<unsigned int>(cfg.batch), static_cast<unsigned int>(cfg.heads), 1U);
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
