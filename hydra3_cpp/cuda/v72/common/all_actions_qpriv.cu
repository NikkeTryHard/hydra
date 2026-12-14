#include <cuda_runtime.h>

#include <cfloat>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "hydra3/v72/all_actions_qpriv.hpp"

namespace hydra3::v72 {
namespace {

constexpr int kThreads = 128;
constexpr int kWarpSize = 32;
constexpr int kWarpsPerBlock = kThreads / kWarpSize;

__device__ __forceinline__ float warp_max(float v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFU, v, off));
    }
    return v;
}

__device__ __forceinline__ float warp_sum(float v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFU, v, off);
    }
    return v;
}

__device__ __forceinline__ float clampf(float x, float lo, float hi) noexcept {
    return fminf(fmaxf(x, lo), hi);
}

// 1 warp per decision: zero SMEM, zero local spills (STACK: 0), exact analytical VJP.
__global__ void __launch_bounds__(kThreads, 4) v72_all_actions_qpriv_loss_kernel(
    AllActionsQPrivConfig cfg,
    AllActionsQPrivViews v
) {
    const int warp_id =
        static_cast<int>(blockIdx.x) * kWarpsPerBlock + static_cast<int>(threadIdx.x) / kWarpSize;
    const int lane = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
    if (warp_id >= cfg.batch) {
        return;
    }

    const std::uint32_t off = v.offsets[warp_id];
    const int lc = static_cast<int>(v.legal_count[warp_id]);
    if (lc <= 0) {
        return;
    }
    if (lc == 1 || (v.hero_mask != nullptr && v.hero_mask[warp_id] == 0U)) {
        for (int a = lane; a < lc; a += kWarpSize) {
            v.d_logits[off + static_cast<std::uint32_t>(a)] = 0.0F;
        }
        return;
    }

    const int chosen = static_cast<int>(v.chosen_idx[warp_id]);
    const float adv_td = (v.adv_td_chosen != nullptr) ? v.adv_td_chosen[warp_id] : 0.0F;

    // 1. Exact log-softmax max and sum_exp across legal actions.
    float max_l = -FLT_MAX;
    for (int a = lane; a < lc; a += kWarpSize) {
        max_l = fmaxf(max_l, v.logits[off + static_cast<std::uint32_t>(a)]);
    }
    max_l = warp_max(max_l);

    float sum_exp = 0.0F;
    float v_exp = 0.0F;
    float old_p_sum = 0.0F;
    for (int a = lane; a < lc; a += kWarpSize) {
        const std::uint32_t idx = off + static_cast<std::uint32_t>(a);
        sum_exp += expf(v.logits[idx] - max_l);
        const float p_old = expf(v.old_logp[idx]);
        old_p_sum += p_old;
        v_exp += p_old * v.q_priv[idx];
    }
    sum_exp = warp_sum(sum_exp);
    v_exp = warp_sum(v_exp);
    old_p_sum = warp_sum(old_p_sum);
    if (old_p_sum > 1.0e-7F) {
        v_exp /= old_p_sum;
    }
    const float log_z = max_l + logf(fmaxf(sum_exp, 1.0e-30F));

    // 2. Per-action surrogate loss & gradient wrt logp[a] (sum_g needed for softmax VJP).
    const float r_lo = 1.0F - cfg.clip_lo;
    const float r_hi = 1.0F + cfg.clip_hi;
    const float w_q = cfg.alpha_q;
    const float w_dapo = cfg.dr_control_variate ? 1.0F : (1.0F - cfg.alpha_q);

    float loss_all_act = 0.0F;
    float loss_dapo = 0.0F;
    float sum_g_logp = 0.0F;
    float ch_clip = 0.0F;
    float ch_dual = 0.0F;
    float ch_rdev = 0.0F;

    for (int a = lane; a < lc; a += kWarpSize) {
        const std::uint32_t idx = off + static_cast<std::uint32_t>(a);
        const float logp = v.logits[idx] - log_z;
        const float old_lp = v.old_logp[idx];
        const float p_old = expf(old_lp);
        const float ratio = expf(clampf(logp - old_lp, -20.0F, 20.0F));
        const float ratio_clip = clampf(ratio, r_lo, r_hi);
        const float a_q =
            (w_q > 0.0F) ? clampf(v.q_priv[idx] - v_exp, -cfg.adv_clip, cfg.adv_clip) : 0.0F;

        float g_lp = 0.0F;

        // Theorem G6 Unbiased All-Actions Q_priv Surrogate (or §4.2 Exact-Clipped DR Control
        // Variate):
        // When dr_control_variate is enabled, define h(a) = min(ratio(a) * a_q(a), ratio_clip(a) *
        // a_q(a)) and form L_CV = w_q * (1{a == chosen} * h(chosen) - sum_b p_old(b) * h(b)).
        // Because both the sampled and all-action terms share the exact same clipped surrogate
        // h(a), E_{chosen ~ pi_old}[grad L_CV] == 0 identically even when off-policy clipping,
        // dual-clip, or opposite-sign (adv_td, a_q) are active, while collapsing identically to
        // -(adv_td - w_q * a_q) when unclipped on-policy.
        if (w_q > 0.0F) {
            const float surr_u = ratio * a_q;
            const float surr_c = ratio_clip * a_q;
            const bool use_u = (surr_u <= surr_c);
            const float eff_surr = use_u ? surr_u : surr_c;
            loss_all_act += -p_old * eff_surr;
            if (use_u) {
                // d(-p_old * ratio * a_q) / d(logp) = -p_old * ratio * a_q = -pi_theta * a_q.
                g_lp += -w_q * p_old * ratio * a_q;
            }
            if (cfg.dr_control_variate && a == chosen) {
                loss_all_act += eff_surr;
                if (use_u) {
                    g_lp += w_q * ratio * a_q;
                }
            }
        }

        // Standard DAPO Clip-Higher + Dual-Clip on chosen action (pure adv_td so DR cancellation
        // is never broken by asymmetric clipping between adv_td and a_q).
        if (a == chosen) {
            ch_rdev = fabsf(ratio - 1.0F);
            if (ratio < r_lo || ratio > r_hi) {
                ch_clip = 1.0F;
            }
            if (w_dapo > 0.0F) {
                const float surr_u = ratio * adv_td;
                const float surr_c = ratio_clip * adv_td;
                const float min_uc = fminf(surr_u, surr_c);
                if (adv_td < 0.0F && cfg.dual_clip > 1.0F) {
                    const float floor_v = cfg.dual_clip * adv_td;
                    const float eff = fmaxf(min_uc, floor_v);
                    loss_dapo += -eff;
                    if (min_uc < floor_v) {
                        ch_dual = 1.0F;
                    }
                    if (min_uc >= floor_v && surr_u <= surr_c) {
                        g_lp += -w_dapo * ratio * adv_td;
                    }
                } else {
                    loss_dapo += -min_uc;
                    if (surr_u <= surr_c) {
                        g_lp += -w_dapo * ratio * adv_td;
                    }
                }
            }
        }
        sum_g_logp += g_lp;
    }

    sum_g_logp = warp_sum(sum_g_logp);
    loss_all_act = warp_sum(loss_all_act);
    loss_dapo = warp_sum(loss_dapo);
    if (v.diag_out != nullptr) {
        ch_clip = warp_sum(ch_clip);
        ch_dual = warp_sum(ch_dual);
        ch_rdev = warp_sum(ch_rdev);
    }

    // 3. Exact softmax VJP: dL/dlogits[a] = (g_logp[a] - pi_theta[a] * sum_g_logp) * loss_scale.
    for (int a = lane; a < lc; a += kWarpSize) {
        const std::uint32_t idx = off + static_cast<std::uint32_t>(a);
        const float logp = v.logits[idx] - log_z;
        const float pi_cur = expf(logp);
        const float old_lp = v.old_logp[idx];
        const float p_old = expf(old_lp);
        const float ratio = expf(clampf(logp - old_lp, -20.0F, 20.0F));
        const float ratio_clip = clampf(ratio, r_lo, r_hi);
        const float a_q =
            (w_q > 0.0F) ? clampf(v.q_priv[idx] - v_exp, -cfg.adv_clip, cfg.adv_clip) : 0.0F;

        float g_lp = 0.0F;
        if (w_q > 0.0F) {
            if (ratio * a_q <= ratio_clip * a_q) {
                g_lp += -w_q * p_old * ratio * a_q;
                if (cfg.dr_control_variate && a == chosen) {
                    g_lp += w_q * ratio * a_q;
                }
            }
        }
        if (w_dapo > 0.0F && a == chosen) {
            const float surr_u = ratio * adv_td;
            const float surr_c = ratio_clip * adv_td;
            const float min_uc = fminf(surr_u, surr_c);
            if (adv_td < 0.0F && cfg.dual_clip > 1.0F) {
                const float floor_v = cfg.dual_clip * adv_td;
                if (min_uc >= floor_v && surr_u <= surr_c) {
                    g_lp += -w_dapo * ratio * adv_td;
                }
            } else if (surr_u <= surr_c) {
                g_lp += -w_dapo * ratio * adv_td;
            }
        }
        v.d_logits[idx] = (g_lp - pi_cur * sum_g_logp) * cfg.loss_scale;
    }

    if (lane == 0) {
        if (v.loss_out != nullptr) {
            atomicAdd(&v.loss_out[0], loss_all_act * cfg.loss_scale);
            atomicAdd(&v.loss_out[1], loss_dapo * cfg.loss_scale);
        }
        if (v.diag_out != nullptr) {
            atomicAdd(&v.diag_out[0], ch_clip);
            atomicAdd(&v.diag_out[1], ch_dual);
            atomicAdd(&v.diag_out[2], 1.0F);
            atomicAdd(&v.diag_out[3], adv_td);
            atomicAdd(&v.diag_out[4], adv_td * adv_td);
            atomicAdd(&v.diag_out[5], ch_rdev);
        }
    }
}

}  // namespace

void launch_v72_all_actions_qpriv_loss(
    const AllActionsQPrivConfig& cfg,
    const AllActionsQPrivViews& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0) {
        return;
    }
    const unsigned int blocks =
        static_cast<unsigned int>((cfg.batch + kWarpsPerBlock - 1) / kWarpsPerBlock);
    v72_all_actions_qpriv_loss_kernel<<<blocks, kThreads, 0U, stream>>>(cfg, v);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(
            std::string("v72_all_actions_qpriv_loss: ") + cudaGetErrorString(err)
        );
    }
}

}  // namespace hydra3::v72
