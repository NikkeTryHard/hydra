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

    // 1. Exact log-softmax max, sum_exp, and stop-grad baseline b_base across legal actions.
    //    - Legacy (live_vpi=false, kuba_baseline=false): b_base = V_exp^{pi_old}.
    //    - live_vpi=true (VR-1C): b_base = sg(sum_a pi_theta(a) Q_priv(w, a)), strictly zero-bias
    //      because b_base is action-independent and stop-gradiented so E_{A~pi_old}[grad L_CV] == 0
    //      for all theta across PPO epochs!
    //    - kuba_baseline=true (VR-1D, Kuba et al. NeurIPS 2021):
    //        b*_Kuba = ((1 + S2) * E_pi[Q] - 2 * E_pi[pi * Q]) / (1 - S2), S2 = sum_a pi(a)^2
    //      with smooth fallback to E_pi[Q] when 1 - S2 <= 1e-4.
    float max_l = -FLT_MAX;
    for (int a = lane; a < lc; a += kWarpSize) {
        max_l = fmaxf(max_l, v.logits[off + static_cast<std::uint32_t>(a)]);
    }
    max_l = warp_max(max_l);

    float sum_exp = 0.0F;
    float v_exp_old = 0.0F;
    float old_p_sum = 0.0F;
    float v_exp_live_num = 0.0F;
    float s2_num = 0.0F;
    float e2_num = 0.0F;
    for (int a = lane; a < lc; a += kWarpSize) {
        const std::uint32_t idx = off + static_cast<std::uint32_t>(a);
        const float ex = expf(v.logits[idx] - max_l);
        const float p_old = expf(v.old_logp[idx]);
        const float qv = v.q_priv[idx];
        sum_exp += ex;
        old_p_sum += p_old;
        v_exp_old += p_old * qv;
        if (cfg.live_vpi) {
            v_exp_live_num += ex * qv;
            if (cfg.kuba_baseline) {
                const float ex2 = ex * ex;
                s2_num += ex2;
                e2_num += ex2 * qv;
            }
        } else if (cfg.kuba_baseline) {
            const float po2 = p_old * p_old;
            s2_num += po2;
            e2_num += po2 * qv;
        }
    }
    sum_exp = warp_sum(sum_exp);
    v_exp_old = warp_sum(v_exp_old);
    old_p_sum = warp_sum(old_p_sum);
    if (old_p_sum > 1.0e-7F) {
        v_exp_old /= old_p_sum;
    }
    const float log_z = max_l + logf(fmaxf(sum_exp, 1.0e-30F));

    float b_base = v_exp_old;
    if (cfg.live_vpi || cfg.kuba_baseline) {
        float e1 = v_exp_old;
        float s2 = 0.0F;
        float e2 = 0.0F;
        if (cfg.live_vpi) {
            const float inv_se = 1.0F / fmaxf(sum_exp, 1.0e-30F);
            e1 = warp_sum(v_exp_live_num) * inv_se;
            if (cfg.kuba_baseline) {
                const float inv_se2 = inv_se * inv_se;
                s2 = warp_sum(s2_num) * inv_se2;
                e2 = warp_sum(e2_num) * inv_se2;
            }
        } else if (cfg.kuba_baseline) {
            const float inv_op = (old_p_sum > 1.0e-7F) ? (1.0F / old_p_sum) : 1.0F;
            const float inv_op2 = inv_op * inv_op;
            s2 = warp_sum(s2_num) * inv_op2;
            e2 = warp_sum(e2_num) * inv_op2;
        }
        b_base = e1;
        if (cfg.kuba_baseline && (1.0F - s2) > 1.0e-4F) {
            b_base = ((1.0F + s2) * e1 - 2.0F * e2) / (1.0F - s2);
        }
    }
    // Shift chosen advantage by state-only (v_exp_old - b_base) so adv_eff and a_q share the
    // exact same zero-bias baseline b_base (preserving adv_eff - a_q[A] == trace at c=1!).
    const float adv_eff =
        (cfg.live_vpi || cfg.kuba_baseline) ? (adv_td + (v_exp_old - b_base)) : adv_td;

    // 2. Per-action surrogate loss & gradient wrt logp[a] (sum_g needed for softmax VJP).
    const int cat = (v.cat_win != nullptr) ? static_cast<int>(v.cat_win[warp_id] & 3U) : 0;
    const float r_lo = 1.0F - cfg.clip_lo;
    const float r_hi = 1.0F + cfg.clip_hi;
    const float w_q = (cfg.adaptive_cstar && cfg.dr_control_variate)
        ? (cfg.alpha_q * cfg.cstar_cat[cat])
        : cfg.alpha_q;
    const float w_dapo = cfg.dr_control_variate ? 1.0F : (1.0F - cfg.alpha_q);
    const bool want_cstar_stats = (v.cstar_stats_out != nullptr && cfg.dr_control_variate);
    const bool need_aq = (w_q > 0.0F) || want_cstar_stats;

    float loss_all_act = 0.0F;
    float loss_dapo = 0.0F;
    float sum_g_dapo = 0.0F;
    float sum_g_cv = 0.0F;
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
            need_aq ? clampf(v.q_priv[idx] - b_base, -cfg.adv_clip, cfg.adv_clip) : 0.0F;

        float g_cv_lp = 0.0F;
        float g_dapo_lp = 0.0F;

        // Theorem G6 Unbiased All-Actions Q_priv Surrogate (or §4.2 Exact-Clipped DR Control
        // Variate):
        // When dr_control_variate is enabled, define h(a) = min(ratio(a) * a_q(a), ratio_clip(a) *
        // a_q(a)) and form L_CV = w_q * (1{a == chosen} * h(chosen) - sum_b p_old(b) * h(b)).
        // Because both the sampled and all-action terms share the exact same clipped surrogate
        // h(a), E_{chosen ~ pi_old}[grad L_CV] == 0 identically even when off-policy clipping,
        // dual-clip, or opposite-sign (adv_eff, a_q) are active, while collapsing identically to
        // -(adv_eff - w_q * a_q) when unclipped on-policy.
        if (need_aq) {
            const float surr_u = ratio * a_q;
            const float surr_c = ratio_clip * a_q;
            const bool use_u = (surr_u <= surr_c);
            const float eff_surr = use_u ? surr_u : surr_c;
            if (w_q > 0.0F) {
                loss_all_act += -p_old * eff_surr;
                if (cfg.dr_control_variate && a == chosen) {
                    loss_all_act += eff_surr;
                }
            }
            if (use_u) {
                // Unit CV grad wrt logp: d(-p_old * ratio * a_q)/d(logp) = -p_old * ratio * a_q.
                g_cv_lp += -p_old * ratio * a_q;
                if (cfg.dr_control_variate && a == chosen) {
                    g_cv_lp += ratio * a_q;
                }
            }
        }

        // Standard DAPO Clip-Higher + Dual-Clip on chosen action (pure adv_eff so DR cancellation
        // is never broken by asymmetric clipping between adv_eff and a_q).
        if (a == chosen) {
            ch_rdev = fabsf(ratio - 1.0F);
            if (ratio < r_lo || ratio > r_hi) {
                ch_clip = 1.0F;
            }
            if (w_dapo > 0.0F) {
                const float surr_u = ratio * adv_eff;
                const float surr_c = ratio_clip * adv_eff;
                const float min_uc = fminf(surr_u, surr_c);
                if (adv_eff < 0.0F && cfg.dual_clip > 1.0F) {
                    const float floor_v = cfg.dual_clip * adv_eff;
                    const float eff = fmaxf(min_uc, floor_v);
                    loss_dapo += -eff;
                    if (min_uc < floor_v) {
                        ch_dual = 1.0F;
                    }
                    if (min_uc >= floor_v && surr_u <= surr_c) {
                        g_dapo_lp += -w_dapo * ratio * adv_eff;
                    }
                } else {
                    loss_dapo += -min_uc;
                    if (surr_u <= surr_c) {
                        g_dapo_lp += -w_dapo * ratio * adv_eff;
                    }
                }
            }
        }
        sum_g_dapo += g_dapo_lp;
        sum_g_cv += g_cv_lp;
    }

    sum_g_dapo = warp_sum(sum_g_dapo);
    sum_g_cv = warp_sum(sum_g_cv);
    const float sum_g_logp = sum_g_dapo + w_q * sum_g_cv;
    loss_all_act = warp_sum(loss_all_act);
    loss_dapo = warp_sum(loss_dapo);
    if (v.diag_out != nullptr) {
        ch_clip = warp_sum(ch_clip);
        ch_dual = warp_sum(ch_dual);
        ch_rdev = warp_sum(ch_rdev);
    }

    // 3. Exact softmax VJP: dL/dlogits[a] = (g_logp[a] - pi_theta[a] * sum_g_logp) * loss_scale.
    //    When cstar_stats_out != nullptr (on-policy ep==0), also accumulate logit-space
    //    Cov(g_MC, g_CV) = <-u, v> and Var(g_CV) = <v, v> per category for lagged-EMA c*_kappa!
    float dot_neg_uv = 0.0F;
    float dot_vv = 0.0F;
    for (int a = lane; a < lc; a += kWarpSize) {
        const std::uint32_t idx = off + static_cast<std::uint32_t>(a);
        const float logp = v.logits[idx] - log_z;
        const float pi_cur = expf(logp);
        const float old_lp = v.old_logp[idx];
        const float p_old = expf(old_lp);
        const float ratio = expf(clampf(logp - old_lp, -20.0F, 20.0F));
        const float ratio_clip = clampf(ratio, r_lo, r_hi);
        const float a_q =
            need_aq ? clampf(v.q_priv[idx] - b_base, -cfg.adv_clip, cfg.adv_clip) : 0.0F;

        float g_cv_lp = 0.0F;
        if (need_aq && ratio * a_q <= ratio_clip * a_q) {
            g_cv_lp += -p_old * ratio * a_q;
            if (cfg.dr_control_variate && a == chosen) {
                g_cv_lp += ratio * a_q;
            }
        }
        float g_dapo_lp = 0.0F;
        if (w_dapo > 0.0F && a == chosen) {
            const float surr_u = ratio * adv_eff;
            const float surr_c = ratio_clip * adv_eff;
            const float min_uc = fminf(surr_u, surr_c);
            if (adv_eff < 0.0F && cfg.dual_clip > 1.0F) {
                const float floor_v = cfg.dual_clip * adv_eff;
                if (min_uc >= floor_v && surr_u <= surr_c) {
                    g_dapo_lp += -w_dapo * ratio * adv_eff;
                }
            } else if (surr_u <= surr_c) {
                g_dapo_lp += -w_dapo * ratio * adv_eff;
            }
        }
        if (want_cstar_stats) {
            const float u_a = g_dapo_lp - pi_cur * sum_g_dapo;
            const float v_a = g_cv_lp - pi_cur * sum_g_cv;
            v.d_logits[idx] = (u_a + w_q * v_a) * cfg.loss_scale;
            dot_neg_uv += (-u_a) * v_a;
            dot_vv += v_a * v_a;
        } else {
            const float g_lp = g_dapo_lp + w_q * g_cv_lp;
            v.d_logits[idx] = (g_lp - pi_cur * sum_g_logp) * cfg.loss_scale;
        }
    }
    if (want_cstar_stats) {
        dot_neg_uv = warp_sum(dot_neg_uv);
        dot_vv = warp_sum(dot_vv);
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
        if (want_cstar_stats) {
            atomicAdd(&v.cstar_stats_out[cat], dot_neg_uv);
            atomicAdd(&v.cstar_stats_out[4 + cat], dot_vv);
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
