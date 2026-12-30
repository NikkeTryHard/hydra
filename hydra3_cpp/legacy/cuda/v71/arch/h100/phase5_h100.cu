#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "detail/v71_vec4_common.cuh"
#include "hydra3/v71/arch/h100_phase5.cuh"
#include "v71/arch/h100/detail/h100_env.cuh"
#include "v71/arch/h100/detail/h100_vec_helpers.cuh"

namespace hydra3::v71::kernels {

namespace {

using u8 = std::uint8_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using sz = std::size_t;
using detail::dot4_f32;
using detail::warp_sum_f32;
using h100_vec::is_al;

constexpr int kQHeadFwdThreads = 64;
constexpr int kQHeadBwdThreads = 128;
constexpr int kActDim16 = 16;
constexpr float kDescScale = 1.0F / 32.0F;
constexpr float kMinHuberDelta = 1.0e-6F;

struct F4 {
    float v0, v1, v2, v3;
};

struct Softmax4 {
    float lse;
    F4 p;
};

// Hopper Vectorized VRPO Bilinear Q-Head Forward & Persistent SMEM Backward
__device__ __forceinline__ float vrpo_eff_lambda_h100(
    float lam_sp,
    float lam_lg,
    const u8* flags,
    int idx
) noexcept {
    if (lam_lg >= 0.0F && flags != nullptr && ((flags[idx] & kStepFlagIsLeague) != 0U)) {
        return lam_lg;
    }
    return lam_sp;
}

__device__ __forceinline__ F4 vrpo_util_weights4(float lam, bool centered) noexcept {
    if (!centered) {
        return {90.0F, 45.0F, 0.0F, -15.0F * lam};
    }
    const float wb = (9.0F - lam) / 24.0F;
    const float var_sp = fmaxf((lam * lam + 6.0F * lam + 33.0F) / 192.0F, 0.0F);
    const float inv_s = 1.0F / fmaxf(sqrtf(var_sp), 1.0e-6F);
    const float u0 = (1.0F - wb) * inv_s, u1 = (0.5F - wb) * inv_s;
    return {u0, u1, -wb * inv_s, (-lam / 6.0F - wb) * inv_s};
}

__device__ __forceinline__ Softmax4 softmax4_regs(F4 z) noexcept {
    const float m = fmaxf(fmaxf(z.v0, z.v1), fmaxf(z.v2, z.v3));
    const float e0 = expf(z.v0 - m), e1 = expf(z.v1 - m), e2 = expf(z.v2 - m), e3 = expf(z.v3 - m);
    const float se = fmaxf(e0 + e1 + e2 + e3, 1.0e-30F), inv = 1.0F / se;
    return {m + logf(se), {e0 * inv, e1 * inv, e2 * inv, e3 * inv}};
}

__device__ __forceinline__ float4 unpack_i8x4(int word) noexcept {
    const int b0 = (word << 24) >> 24;
    const int b1 = (word << 16) >> 24;
    const int b2 = (word << 8) >> 24;
    const int b3 = word >> 24;
    return make_float4(
        static_cast<float>(b0) * kDescScale,
        static_cast<float>(b1) * kDescScale,
        static_cast<float>(b2) * kDescScale,
        static_cast<float>(b3) * kDescScale
    );
}

__device__ __forceinline__ float desc16_dot_f4(
    float4 a0,
    float4 a1,
    float4 a2,
    float4 a3,
    const float* w
) noexcept {
    const auto* w4 = reinterpret_cast<const float4*>(w);
    return dot4_f32(a0, __ldg(w4 + 0)) + dot4_f32(a1, __ldg(w4 + 1)) + dot4_f32(a2, __ldg(w4 + 2)) +
        dot4_f32(a3, __ldg(w4 + 3));
}

__global__ void __launch_bounds__(kQHeadFwdThreads, 6) v71_vrpo_q_head_fwd_h100_kernel(
    V71VrpoQHeadConfig cfg,
    V71VrpoQHeadViews views
) {
    __shared__ float s_warp[4][2];
    __shared__ float s_base[4];
    __shared__ float s_hp[4][kVrpoMaxRank];

    const int b = static_cast<int>(blockIdx.x);
    if (b >= cfg.batch || cfg.cand_cap <= 0) {
        return;
    }
    const int lc = static_cast<int>(views.legal_count[b]);
    const u32 off = views.offsets[b];
    if (lc <= 0 || static_cast<u64>(off) + static_cast<u64>(lc) > static_cast<u64>(cfg.cand_cap)) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int pd4 = cfg.priv_dim >> 2;
    const bool has_wp = cfg.priv_dim > 0 && views.priv_f32 != nullptr && views.w_priv != nullptr;
    const bool bil_ok = cfg.rank > 0 && cfg.priv_dim > 0 && views.priv_f32 != nullptr &&
        views.desc_i8 != nullptr && views.u_priv != nullptr && views.u_act != nullptr;
    const int rnk = bil_ok ? ((cfg.rank < kVrpoMaxRank) ? cfg.rank : kVrpoMaxRank) : 0;
    const float inv_r = (rnk > 0) ? rsqrtf(static_cast<float>(rnk)) : 0.0F;
    const auto* x4 = (views.priv_f32 != nullptr)
        ? reinterpret_cast<const float4*>(
              views.priv_f32 + static_cast<sz>(b) * static_cast<sz>(cfg.priv_dim)
          )
        : nullptr;

#pragma unroll
    for (int r = 0; r < 4; ++r) {
        float d = 0.0F;
        if (has_wp) {
            const auto* w4 = reinterpret_cast<const float4*>(
                views.w_priv + static_cast<sz>(r) * static_cast<sz>(cfg.priv_dim)
            );
            for (int i = tid; i < pd4; i += kQHeadFwdThreads) {
                d += dot4_f32(__ldg(w4 + i), __ldg(x4 + i));
            }
        }
        const float ws = warp_sum_f32(d);
        if (lane == 0) {
            s_warp[r][warp] = ws;
        }
    }
    if (rnk > 0) {
        const sz r_sz = static_cast<sz>(cfg.rank);
        for (int rf = warp; rf < 4 * rnk; rf += 2) {
            const int r = rf / rnk;
            const int f = rf - r * rnk;
            const sz rf_idx = static_cast<sz>(r) * r_sz + static_cast<sz>(f);
            const auto* u4 = reinterpret_cast<const float4*>(
                views.u_priv + rf_idx * static_cast<sz>(cfg.priv_dim)
            );
            float hp = 0.0F;
            for (int i = lane; i < pd4; i += 32) {
                hp += dot4_f32(__ldg(u4 + i), __ldg(x4 + i));
            }
            const float ws = warp_sum_f32(hp);
            if (lane == 0) {
                s_hp[r][f] = ws;
            }
        }
    }
    __syncthreads();
    if (tid < 4) {
        const float b_r = (views.bias != nullptr) ? views.bias[tid] : 0.0F;
        const float bl_r = (views.base_logits_v4 != nullptr)
            ? views.base_logits_v4[static_cast<sz>(b) * 4U + static_cast<sz>(tid)]
            : 0.0F;
        s_base[tid] = (isfinite(bl_r) ? bl_r : 0.0F) + b_r + s_warp[tid][0] + s_warp[tid][1];
    }
    __syncthreads();

    const float eff_lam =
        vrpo_eff_lambda_h100(cfg.ppo_lambda, cfg.ppo_lambda_lg, views.step_flags, b);
    const F4 uw = vrpo_util_weights4(eff_lam, cfg.use_sigma_sp_centered);
    const sz r_sz = static_cast<sz>(cfg.rank);
    for (int k = tid; k < lc; k += kQHeadFwdThreads) {
        const sz cidx = static_cast<sz>(off) + static_cast<sz>(k);
        float4 a0{0.0F, 0.0F, 0.0F, 0.0F}, a1{0.0F, 0.0F, 0.0F, 0.0F};
        float4 a2{0.0F, 0.0F, 0.0F, 0.0F}, a3{0.0F, 0.0F, 0.0F, 0.0F};
        if (views.desc_i8 != nullptr) {
            const int4 dw = __ldg(reinterpret_cast<const int4*>(views.desc_i8 + cidx * 16U));
            a0 = unpack_i8x4(dw.x);
            a1 = unpack_i8x4(dw.y);
            a2 = unpack_i8x4(dw.z);
            a3 = unpack_i8x4(dw.w);
        }
        float zr[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            float z = s_base[r];
            if (views.desc_i8 != nullptr && views.w_act != nullptr) {
                z += desc16_dot_f4(a0, a1, a2, a3, views.w_act + static_cast<sz>(r) * 16U);
            }
            if (rnk > 0) {
                float bil = 0.0F;
                const sz ro = static_cast<sz>(r) * r_sz;
                for (int f = 0; f < rnk; ++f) {
                    const float ha = desc16_dot_f4(
                        a0,
                        a1,
                        a2,
                        a3,
                        views.u_act + (ro + static_cast<sz>(f)) * 16U
                    );
                    bil = fmaf(s_hp[r][f], ha, bil);
                }
                z = fmaf(inv_r, bil, z);
            }
            zr[r] = z;
        }
        const F4 z4{zr[0], zr[1], zr[2], zr[3]};
        const Softmax4 sm = softmax4_regs(z4);
        if (views.q_logits_v4_out != nullptr) {
            *reinterpret_cast<float4*>(views.q_logits_v4_out + cidx * 4U) =
                make_float4(z4.v0, z4.v1, z4.v2, z4.v3);
        }
        if (views.q_probs_v4_out != nullptr) {
            *reinterpret_cast<float4*>(views.q_probs_v4_out + cidx * 4U) =
                make_float4(sm.p.v0, sm.p.v1, sm.p.v2, sm.p.v3);
        }
        if (views.q_pred_out != nullptr) {
            views.q_pred_out[cidx] =
                sm.p.v0 * uw.v0 + sm.p.v1 * uw.v1 + sm.p.v2 * uw.v2 + sm.p.v3 * uw.v3;
        }
    }
}

// Persistent SM-wave VRPO Q-Head Backward: accumulates d_bias, d_w_priv, d_w_act, d_u_act,
// and d_u_priv inside dynamic SMEM across all assigned decisions and flushes ONCE per CTA!
__global__ void __launch_bounds__(
    kQHeadBwdThreads,
    1
) v71_vrpo_q_head_bwd_h100_kernel(V71VrpoQHeadConfig cfg, V71VrpoQHeadViews views, int rnk) {
    extern __shared__ float dyn_smem[];
    __shared__ float s_hp[4][32];
    __shared__ float s_ha[4][32];
    __shared__ float s_base[4];
    __shared__ float s_dz[4];
    __shared__ float s_a16[16];
    __shared__ float s_dbias[4];
    __shared__ float s_loss;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int pd = cfg.priv_dim;
    const int pd4 = pd >> 2;
    const sz r_sz = static_cast<sz>(cfg.rank);
    const float inv_r = (rnk > 0) ? rsqrtf(static_cast<float>(rnk)) : 0.0F;

    const sz n_wp = (views.d_w_priv != nullptr) ? static_cast<sz>(4 * pd) : 0U;
    const sz n_wa = (views.d_w_act != nullptr) ? 64U : 0U;
    const sz n_ua = (rnk > 0 && views.d_u_act != nullptr) ? static_cast<sz>(4 * rnk * 16) : 0U;
    const sz n_up = (rnk > 0 && views.d_u_priv != nullptr) ? static_cast<sz>(4 * rnk * pd) : 0U;
    float* const sm_wp = dyn_smem;
    float* const sm_wa = sm_wp + n_wp;
    float* const sm_ua = sm_wa + n_wa;
    float* const sm_up = sm_ua + n_ua;
    const sz tot_sm = n_wp + n_wa + n_ua + n_up;
    for (sz i = static_cast<sz>(tid); i < tot_sm; i += static_cast<sz>(kQHeadBwdThreads)) {
        dyn_smem[i] = 0.0F;
    }
    if (tid < 4) {
        s_dbias[tid] = 0.0F;
    }
    if (tid == 0) {
        s_loss = 0.0F;
    }
    __syncthreads();

    const bool has_wp = pd > 0 && views.priv_f32 != nullptr && views.w_priv != nullptr;

    for (int b = static_cast<int>(blockIdx.x); b < cfg.batch; b += static_cast<int>(gridDim.x)) {
        const int lc = static_cast<int>(views.legal_count[b]);
        const int k_ch = static_cast<int>(views.chosen_idx[b]);
        const u32 off = views.offsets[b];
        const float w_b = (views.weight != nullptr) ? views.weight[b] : 1.0F;
        if (lc <= 0 || k_ch >= lc || !(w_b > 0.0F) ||
            static_cast<u64>(off) + static_cast<u64>(k_ch) >= static_cast<u64>(cfg.cand_cap)) {
            continue;
        }
        const float* const xp = (views.priv_f32 != nullptr)
            ? (views.priv_f32 + static_cast<sz>(b) * static_cast<sz>(pd))
            : nullptr;
        const auto* const x4 = reinterpret_cast<const float4*>(xp);
        const sz abase = (static_cast<sz>(off) + static_cast<sz>(k_ch)) * 16U;
        if (tid < 16) {
            s_a16[tid] = (views.desc_i8 != nullptr)
                ? (static_cast<float>(views.desc_i8[abase + static_cast<sz>(tid)]) * kDescScale)
                : 0.0F;
        }
        __syncthreads();

        // 4 warps compute s_base[0..3] in parallel (1 warp per rank r!).
        {
            float d = 0.0F;
            if (has_wp) {
                const auto* w4 = reinterpret_cast<const float4*>(
                    views.w_priv + static_cast<sz>(warp) * static_cast<sz>(pd)
                );
                for (int i = lane; i < pd4; i += 32) {
                    d += dot4_f32(__ldg(w4 + i), __ldg(x4 + i));
                }
            }
            if (views.desc_i8 != nullptr && views.w_act != nullptr && lane < 16) {
                d = fmaf(
                    __ldg(views.w_act + static_cast<sz>(warp) * 16U + static_cast<sz>(lane)),
                    s_a16[lane],
                    d
                );
            }
            const float ws = warp_sum_f32(d);
            if (lane == 0) {
                const float br = (views.bias != nullptr) ? views.bias[warp] : 0.0F;
                const float bl = (views.base_logits_v4 != nullptr)
                    ? views.base_logits_v4[static_cast<sz>(b) * 4U + static_cast<sz>(warp)]
                    : 0.0F;
                s_base[warp] = (isfinite(bl) ? bl : 0.0F) + br + ws;
            }
        }

        // 4 warps compute hp[r][f] & ha[r][f] across f = 0..rnk-1 in parallel.
        if (rnk > 0) {
            for (int rf = warp; rf < 4 * rnk; rf += 4) {
                const int r = rf / rnk;
                const int f = rf - r * rnk;
                const sz rf_idx = static_cast<sz>(r) * r_sz + static_cast<sz>(f);
                const auto* u4 =
                    reinterpret_cast<const float4*>(views.u_priv + rf_idx * static_cast<sz>(pd));
                float hp = 0.0F;
                for (int i = lane; i < pd4; i += 32) {
                    hp += dot4_f32(__ldg(u4 + i), __ldg(x4 + i));
                }
                const float hps = warp_sum_f32(hp);
                float ha = 0.0F;
                if (lane < 16) {
                    ha = __ldg(views.u_act + rf_idx * 16U + static_cast<sz>(lane)) * s_a16[lane];
                }
                const float has = warp_sum_f32(ha);
                if (lane == 0) {
                    s_hp[r][f] = hps;
                    s_ha[r][f] = has;
                }
            }
        }
        __syncthreads();

        if (tid == 0) {
            float zr[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                float z = s_base[r];
                if (rnk > 0) {
                    float bil = 0.0F;
                    for (int f = 0; f < rnk; ++f) {
                        bil = fmaf(s_hp[r][f], s_ha[r][f], bil);
                    }
                    z = fmaf(inv_r, bil, z);
                }
                zr[r] = z;
            }
            const F4 z{zr[0], zr[1], zr[2], zr[3]};
            const Softmax4 sm = softmax4_regs(z);
            const F4& p = sm.p;
            const float scale = cfg.loss_scale * w_b;
            float loss_raw = 0.0F;
            F4 dz{0.0F, 0.0F, 0.0F, 0.0F};
            if (views.q_target_v4 != nullptr) {
                const float* tp = views.q_target_v4 + static_cast<sz>(b) * 4U;
                const float t0 = tp[0], t1 = tp[1], t2 = tp[2], t3 = tp[3], l = sm.lse;
                loss_raw = -t0 * (z.v0 - l) - t1 * (z.v1 - l) - t2 * (z.v2 - l) - t3 * (z.v3 - l);
                dz = {
                    scale * (p.v0 - t0),
                    scale * (p.v1 - t1),
                    scale * (p.v2 - t2),
                    scale * (p.v3 - t3)
                };
            } else {
                const float eff_lam =
                    vrpo_eff_lambda_h100(cfg.ppo_lambda, cfg.ppo_lambda_lg, views.step_flags, b);
                const F4 uw = vrpo_util_weights4(eff_lam, cfg.use_sigma_sp_centered);
                const float qp = p.v0 * uw.v0 + p.v1 * uw.v1 + p.v2 * uw.v2 + p.v3 * uw.v3;
                const float err = qp - views.q_target[b];
                const float ae = fabsf(err);
                const float dlt = fmaxf(cfg.huber_delta, kMinHuberDelta);
                loss_raw = (ae <= dlt) ? (0.5F * err * err) : (dlt * (ae - 0.5F * dlt));
                const float gq = scale * ((ae <= dlt) ? err : ((err > 0.0F) ? dlt : -dlt));
                dz = {
                    gq * p.v0 * (uw.v0 - qp),
                    gq * p.v1 * (uw.v1 - qp),
                    gq * p.v2 * (uw.v2 - qp),
                    gq * p.v3 * (uw.v3 - qp)
                };
            }
            s_dz[0] = dz.v0;
            s_dz[1] = dz.v1;
            s_dz[2] = dz.v2;
            s_dz[3] = dz.v3;
            s_dbias[0] += dz.v0;
            s_dbias[1] += dz.v1;
            s_dbias[2] += dz.v2;
            s_dbias[3] += dz.v3;
            s_loss += scale * loss_raw;
        }
        __syncthreads();

        const float dz0 = s_dz[0], dz1 = s_dz[1], dz2 = s_dz[2], dz3 = s_dz[3];
        if (n_wp > 0U && xp != nullptr) {
            for (int i = tid; i < pd; i += kQHeadBwdThreads) {
                const float xi = xp[i];
                sm_wp[0 * pd + i] = fmaf(dz0, xi, sm_wp[0 * pd + i]);
                sm_wp[1 * pd + i] = fmaf(dz1, xi, sm_wp[1 * pd + i]);
                sm_wp[2 * pd + i] = fmaf(dz2, xi, sm_wp[2 * pd + i]);
                sm_wp[3 * pd + i] = fmaf(dz3, xi, sm_wp[3 * pd + i]);
            }
        }
        if (n_wa > 0U && tid < 64) {
            const int r = tid >> 4;
            const int j = tid & 15;
            sm_wa[tid] = fmaf(s_dz[r], s_a16[j], sm_wa[tid]);
        }
        if (n_ua > 0U) {
            const int tot_ua = 4 * rnk * 16;
            for (int idx = tid; idx < tot_ua; idx += kQHeadBwdThreads) {
                const int rf = idx >> 4;
                const int j = idx & 15;
                const int r = rf / rnk;
                const int f = rf - r * rnk;
                sm_ua[idx] = fmaf(s_dz[r] * inv_r * s_hp[r][f], s_a16[j], sm_ua[idx]);
            }
        }
        if (n_up > 0U && xp != nullptr) {
            const int tot_up = 4 * rnk * pd;
            for (int idx = tid; idx < tot_up; idx += kQHeadBwdThreads) {
                const int rf = idx / pd;
                const int i = idx - rf * pd;
                const int r = rf / rnk;
                const int f = rf - r * rnk;
                sm_up[idx] = fmaf(s_dz[r] * inv_r * s_ha[r][f], xp[i], sm_up[idx]);
            }
        }
        __syncthreads();
    }

    // Single coalesced CTA flush to global memory (36x fewer atomics!).
    if (tid == 0 && views.d_loss_out != nullptr && s_loss != 0.0F) {
        atomicAdd(views.d_loss_out, s_loss);
    }
    if (tid < 4 && views.d_bias != nullptr && s_dbias[tid] != 0.0F) {
        atomicAdd(&views.d_bias[tid], s_dbias[tid]);
    }
    if (n_wp > 0U) {
        for (sz i = static_cast<sz>(tid); i < n_wp; i += static_cast<sz>(kQHeadBwdThreads)) {
            if (sm_wp[i] != 0.0F) {
                atomicAdd(&views.d_w_priv[i], sm_wp[i]);
            }
        }
    }
    if (n_wa > 0U && tid < 64 && sm_wa[tid] != 0.0F) {
        atomicAdd(&views.d_w_act[tid], sm_wa[tid]);
    }
    if (n_ua > 0U) {
        for (int idx = tid; idx < 4 * rnk * 16; idx += kQHeadBwdThreads) {
            if (sm_ua[idx] != 0.0F) {
                const int rf = idx >> 4;
                const int j = idx & 15;
                const int r = rf / rnk;
                const int f = rf - r * rnk;
                atomicAdd(
                    &views.d_u_act
                         [(static_cast<sz>(r) * r_sz + static_cast<sz>(f)) * 16U +
                          static_cast<sz>(j)],
                    sm_ua[idx]
                );
            }
        }
    }
    if (n_up > 0U) {
        for (int idx = tid; idx < 4 * rnk * pd; idx += kQHeadBwdThreads) {
            if (sm_up[idx] != 0.0F) {
                const int rf = idx / pd;
                const int i = idx - rf * pd;
                const int r = rf / rnk;
                const int f = rf - r * rnk;
                atomicAdd(
                    &views.d_u_priv
                         [(static_cast<sz>(r) * r_sz + static_cast<sz>(f)) * static_cast<sz>(pd) +
                          static_cast<sz>(i)],
                    sm_up[idx]
                );
            }
        }
    }
}

}  // namespace

bool try_launch_v71_vrpo_q_head_fwd_h100(
    const V71VrpoQHeadConfig& cfg,
    const V71VrpoQHeadViews& views,
    cudaStream_t stream
) {
    const bool ok = cfg.batch > 0 && cfg.cand_cap > 0 && cfg.priv_dim >= 0 &&
        (cfg.priv_dim & 3) == 0 && cfg.act_dim == kActDim16 && cfg.rank >= 0 &&
        views.offsets != nullptr && views.legal_count != nullptr &&
        (views.q_pred_out != nullptr || views.q_logits_v4_out != nullptr ||
         views.q_probs_v4_out != nullptr) &&
        is_al(views.priv_f32, 15U) && is_al(views.desc_i8, 15U) && is_al(views.w_priv, 15U) &&
        is_al(views.w_act, 15U) && is_al(views.u_priv, 15U) && is_al(views.u_act, 15U) &&
        is_al(views.q_logits_v4_out, 15U) && is_al(views.q_probs_v4_out, 15U);
    if (!ok) {
        return false;
    }
    v71_vrpo_q_head_fwd_h100_kernel<<<
        static_cast<unsigned int>(cfg.batch),
        kQHeadFwdThreads,
        0U,
        stream>>>(cfg, views);
    return true;
}

bool try_launch_v71_vrpo_q_head_bwd_h100(
    const V71VrpoQHeadConfig& cfg,
    const V71VrpoQHeadViews& views,
    cudaStream_t stream
) {
    const bool bil_ok = cfg.rank > 0 && cfg.priv_dim > 0 && views.priv_f32 != nullptr &&
        views.desc_i8 != nullptr && views.u_priv != nullptr && views.u_act != nullptr;
    const int rnk = bil_ok ? ((cfg.rank < kVrpoMaxRank) ? cfg.rank : kVrpoMaxRank) : 0;
    const bool ok = cfg.batch >= 16 && cfg.cand_cap > 0 && cfg.priv_dim > 0 &&
        cfg.priv_dim <= 256 && (cfg.priv_dim & 3) == 0 && cfg.act_dim == kActDim16 && rnk <= 32 &&
        views.offsets != nullptr && views.legal_count != nullptr && views.chosen_idx != nullptr &&
        (views.q_target_v4 != nullptr || views.q_target != nullptr) && is_al(views.priv_f32, 15U) &&
        is_al(views.desc_i8, 15U) && is_al(views.w_priv, 15U) && is_al(views.w_act, 15U) &&
        is_al(views.u_priv, 15U) && is_al(views.u_act, 15U);
    if (!ok) {
        return false;
    }
    const sz n_wp = (views.d_w_priv != nullptr) ? static_cast<sz>(4 * cfg.priv_dim) : 0U;
    const sz n_wa = (views.d_w_act != nullptr) ? 64U : 0U;
    const sz n_ua = (rnk > 0 && views.d_u_act != nullptr) ? static_cast<sz>(4 * rnk * 16) : 0U;
    const sz n_up =
        (rnk > 0 && views.d_u_priv != nullptr) ? static_cast<sz>(4 * rnk * cfg.priv_dim) : 0U;
    const sz dyn_bytes = (n_wp + n_wa + n_ua + n_up) * sizeof(float);
    constexpr sz kMaxDynBytes = 94U * 1024U;
    if (dyn_bytes > kMaxDynBytes) {
        return false;
    }
    if (dyn_bytes > 48U * 1024U) {
        static thread_local int configured_dev = -1;
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) {
            return false;
        }
        if (configured_dev != dev) {
            if (cudaFuncSetAttribute(
                    v71_vrpo_q_head_bwd_h100_kernel,
                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                    static_cast<int>(kMaxDynBytes)
                ) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
            configured_dev = dev;
        }
    }
    const int grid_ctas = std::min(cfg.batch, std::max(1, detail::query_cur_sm_count()));
    v71_vrpo_q_head_bwd_h100_kernel<<<
        static_cast<unsigned int>(grid_ctas),
        kQHeadBwdThreads,
        dyn_bytes,
        stream>>>(cfg, views, rnk);
    return true;
}

}  // namespace hydra3::v71::kernels
