#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "hydra3/shared/simbav2_hlgauss.cuh"
#include "hydra3/v72/v72_model.hpp"
#include "hydra3/v72/v72_rl.hpp"
#include "hydra3/v72/v72_rng.hpp"
#include "hydra3/v72/v72_wave4_ops.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/token_wire.hpp"
#include "v72/runtime/v72_terminal_critic.cuh"
#include "v72_rl_ops_detail.cuh"

namespace hydra3::v72 {
using namespace rl_ops_detail;

__global__ void __launch_bounds__(128, 4) v72_gae_4seat_semimdp_kernel(
    RlSeatGaeV72Config cfg,
    RlSeatGaeV72Views v
) {
    const int g = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
    if (g >= cfg.games) {
        return;
    }
    const Sz b = static_cast<Sz>(cfg.games);
    const bool has_lane_lam = (v.lane_lambda_b != nullptr);
    const float lam = has_lane_lam ? v.lane_lambda_b[g] : cfg.uma_lambda;
    const V72PayoffVec pv = rl_payoff_vec_dev(cfg.utility_mode, lam, has_lane_lam);
    const float u0 = pv.u[0];
    const float u1 = pv.u[1];
    const float u2 = pv.u[2];
    const float u3 = pv.u[3];
    const bool use_qb = cfg.use_q_boost && (v.q_chosen_tb != nullptr);
    const bool use_qb4 = use_qb && cfg.qboost_4seat && (v.v_exp4_rel_tb != nullptr) &&
        (v.q_chosen4_rel_tb != nullptr);
    const bool use_opp_cv = use_qb4 && (cfg.opp_cv_scale != 0.0F);
    const bool use_cv = (v.chance_cv4_tb != nullptr) || use_opp_cv;

    float gae0 = 0.0F;
    float gae1 = 0.0F;
    float gae2 = 0.0F;
    float gae3 = 0.0F;
    float nv0 = 0.0F;
    float nv1 = 0.0F;
    float nv2 = 0.0F;
    float nv3 = 0.0F;
    float ar0 = 0.0F;
    float ar1 = 0.0F;
    float ar2 = 0.0F;
    float ar3 = 0.0F;
    float kp0 = 0.0F;
    float kp1 = 0.0F;
    float kp2 = 0.0F;
    float kp3 = 0.0F;
    float cv_gae0 = 0.0F;
    float cv_gae1 = 0.0F;
    float cv_gae2 = 0.0F;
    float cv_gae3 = 0.0F;
    float cv_ar0 = 0.0F;
    float cv_ar1 = 0.0F;
    float cv_ar2 = 0.0F;
    float cv_ar3 = 0.0F;
    U32 kres_mask = 0U;

    auto load_boot_rp = [&](int p, float& nv_out) -> float4 {
        float4 rp = make_float4(0.25F, 0.25F, 0.25F, 0.25F);
        if (v.boot_rank4_abs_b != nullptr) {
            const float* bp =
                v.boot_rank4_abs_b + (static_cast<Sz>(g) * 4U + static_cast<Sz>(p)) * 4U;
            rp = make_float4(bp[0], bp[1], bp[2], bp[3]);
            nv_out = rp.x * u0 + rp.y * u1 + rp.z * u2 + rp.w * u3;
        } else {
            nv_out = 0.0F;
        }
        if (v.boot_v_exp_abs_b != nullptr) {
            nv_out = v.boot_v_exp_abs_b[static_cast<Sz>(g) * 4U + static_cast<Sz>(p)];
        }
        return rp;
    };
    float4 rp0 = load_boot_rp(0, nv0);
    float4 rp1 = load_boot_rp(1, nv1);
    float4 rp2 = load_boot_rp(2, nv2);
    float4 rp3 = load_boot_rp(3, nv3);

    auto one_hot_rk = [](int rk) -> float4 {
        return make_float4(
            (rk == 0) ? 1.0F : 0.0F,
            (rk == 1) ? 1.0F : 0.0F,
            (rk == 2) ? 1.0F : 0.0F,
            (rk == 3) ? 1.0F : 0.0F
        );
    };
    auto select_f4 = [](int s, float a0, float a1, float a2, float a3) -> float {
        if (s == 0) {
            return a0;
        }
        if (s == 1) {
            return a1;
        }
        if (s == 2) {
            return a2;
        }
        return a3;
    };
    auto select_rp = [&](int s) -> float4 {
        if (s == 0) {
            return rp0;
        }
        if (s == 1) {
            return rp1;
        }
        if (s == 2) {
            return rp2;
        }
        return rp3;
    };

    for (int t = cfg.horizon - 1; t >= 0; --t) {
        const Sz idx = static_cast<Sz>(t) * b + static_cast<Sz>(g);
        const bool is_valid = (v.valid_tb == nullptr) || (v.valid_tb[idx] != 0U);
        if (!is_valid) {
            v.adv_out_tb[idx] = 0.0F;
            v.ret_out_tb[idx] = 0.0F;
            if (v.adv_raw_out_tb != nullptr) {
                v.adv_raw_out_tb[idx] = 0.0F;
            }
            if (v.hlgauss_pts_out_tb != nullptr) {
                v.hlgauss_pts_out_tb[idx] = 0.0F;
            }
            if (v.hlgauss_mask_out_tb != nullptr) {
                v.hlgauss_mask_out_tb[idx] = 0.0F;
            }
            if (v.rank4_soft_out_tb != nullptr) {
                float* dst = v.rank4_soft_out_tb + idx * 16U;
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    dst[i] = 0.0F;
                }
            }
            continue;
        }

        const bool is_term = (v.term_done_tb != nullptr) && (v.term_done_tb[idx] != 0U);
        const bool is_kyoku =
            is_term || ((v.kyoku_done_tb != nullptr) && (v.kyoku_done_tb[idx] != 0U));
        if (is_term) {
            gae0 = 0.0F;
            gae1 = 0.0F;
            gae2 = 0.0F;
            gae3 = 0.0F;
            nv0 = 0.0F;
            nv1 = 0.0F;
            nv2 = 0.0F;
            nv3 = 0.0F;
            ar0 = 0.0F;
            ar1 = 0.0F;
            ar2 = 0.0F;
            ar3 = 0.0F;
            cv_gae0 = 0.0F;
            cv_gae1 = 0.0F;
            cv_gae2 = 0.0F;
            cv_gae3 = 0.0F;
            cv_ar0 = 0.0F;
            cv_ar1 = 0.0F;
            cv_ar2 = 0.0F;
            cv_ar3 = 0.0F;
            const int rk0 = (v.term_rank4_abs_tb != nullptr)
                ? static_cast<int>(v.term_rank4_abs_tb[idx * 4U + 0U])
                : 0;
            const int rk1 = (v.term_rank4_abs_tb != nullptr)
                ? static_cast<int>(v.term_rank4_abs_tb[idx * 4U + 1U])
                : 1;
            const int rk2 = (v.term_rank4_abs_tb != nullptr)
                ? static_cast<int>(v.term_rank4_abs_tb[idx * 4U + 2U])
                : 2;
            const int rk3 = (v.term_rank4_abs_tb != nullptr)
                ? static_cast<int>(v.term_rank4_abs_tb[idx * 4U + 3U])
                : 3;
            rp0 = one_hot_rk(rk0);
            rp1 = one_hot_rk(rk1);
            rp2 = one_hot_rk(rk2);
            rp3 = one_hot_rk(rk3);
        }
        if (is_kyoku) {
            kp0 = 0.0F;
            kp1 = 0.0F;
            kp2 = 0.0F;
            kp3 = 0.0F;
            kres_mask = 0xFU;
        }
        ar0 += v.rewards4_tb[idx * 4U + 0U];
        ar1 += v.rewards4_tb[idx * 4U + 1U];
        ar2 += v.rewards4_tb[idx * 4U + 2U];
        ar3 += v.rewards4_tb[idx * 4U + 3U];
        if (v.chance_cv4_tb != nullptr) {
            cv_ar0 += v.chance_cv4_tb[idx * 4U + 0U];
            cv_ar1 += v.chance_cv4_tb[idx * 4U + 1U];
            cv_ar2 += v.chance_cv4_tb[idx * 4U + 2U];
            cv_ar3 += v.chance_cv4_tb[idx * 4U + 3U];
        }
        if (v.ds4_pts_tb != nullptr) {
            kp0 += v.ds4_pts_tb[idx * 4U + 0U];
            kp1 += v.ds4_pts_tb[idx * 4U + 1U];
            kp2 += v.ds4_pts_tb[idx * 4U + 2U];
            kp3 += v.ds4_pts_tb[idx * 4U + 3U];
        }

        const int act = static_cast<int>(v.actor_seat_tb[idx]) & 3;
        const bool is_forced = (v.legal_count_tb != nullptr) && (v.legal_count_tb[idx] <= 1U);
        if (is_forced) {
            // Forced lc <= 1 post-Riichi tsumogiri ticks carry rewards & VR-2 CVs straight
            // through without bootstrapping OOD V_priv(s_t) or applying gae_lambda decay.
            const float cur_ar = select_f4(act, ar0, ar1, ar2, ar3);
            const float cur_nv = select_f4(act, nv0, nv1, nv2, nv3);
            v.adv_out_tb[idx] = 0.0F;
            if (v.adv_raw_out_tb != nullptr) {
                v.adv_raw_out_tb[idx] = 0.0F;
            }
            v.ret_out_tb[idx] = cur_ar + cfg.gamma * cur_nv;
        } else {
            const float vt = v.v_exp_tb[idx];
            const float cur_ar = select_f4(act, ar0, ar1, ar2, ar3);
            const float cur_nv = select_f4(act, nv0, nv1, nv2, nv3);
            const float cur_gae = select_f4(act, gae0, gae1, gae2, gae3);
            float new_trace = 0.0F;
            float adv_raw = 0.0F;
            if (use_qb) {
                // Fan & Farina (arXiv:2605.19235) Q-Boosting:
                //   delta^+_t = r_t + gamma * V_exp(w_{t+1}) - Q_priv(w_t, A_t)
                //   trace_t   = delta^+_t + gamma * lambda * trace_{t+1}
                //   adv_t     = (Q_priv(w_t, A_t) - V_exp(w_t)) + trace_t
                //   ret_t     = Q_priv(w_t, A_t) + trace_t   (= adv_t + V_exp(w_t))
                // Eliminates future hero action-sampling variance from the GAE trace!
                const float qt = v.q_chosen_tb[idx];
                const float delta_plus = cur_ar + cfg.gamma * cur_nv - qt;
                new_trace = delta_plus + cfg.gamma * cfg.gae_lambda * cur_gae;
                adv_raw = (qt - vt) + new_trace;
                v.ret_out_tb[idx] = qt + new_trace;
            } else {
                const float delta = cur_ar + cfg.gamma * cur_nv - vt;
                new_trace = delta + cfg.gamma * cfg.gae_lambda * cur_gae;
                adv_raw = new_trace;
                v.ret_out_tb[idx] = new_trace + vt;
            }
            // Actor-only zero-mean CV trace (VR-2 chance CV + [P0-4] lagged-gated 4-seat opp CV).
            // NEVER added to ar0..ar3 / ret_out_tb so PrivQCritic targets stay 100% uncorrupted!
            float new_cv_trace = 0.0F;
            if (use_cv) {
                const float cur_cv_ar = select_f4(act, cv_ar0, cv_ar1, cv_ar2, cv_ar3);
                const float cur_cv_gae = select_f4(act, cv_gae0, cv_gae1, cv_gae2, cv_gae3);
                new_cv_trace = cur_cv_ar + cfg.gamma * cfg.gae_lambda * cur_cv_gae;
                if (act == 0) {
                    cv_gae0 = new_cv_trace;
                    cv_ar0 = 0.0F;
                } else if (act == 1) {
                    cv_gae1 = new_cv_trace;
                    cv_ar1 = 0.0F;
                } else if (act == 2) {
                    cv_gae2 = new_cv_trace;
                    cv_ar2 = 0.0F;
                } else {
                    cv_gae3 = new_cv_trace;
                    cv_ar3 = 0.0F;
                }
            }
            v.adv_out_tb[idx] = adv_raw + new_cv_trace;
            if (v.adv_raw_out_tb != nullptr) {
                v.adv_raw_out_tb[idx] = adv_raw;
            }

            if (act == 0) {
                gae0 = new_trace;
                ar0 = 0.0F;
                nv0 = vt;
            } else if (act == 1) {
                gae1 = new_trace;
                ar1 = 0.0F;
                nv1 = vt;
            } else if (act == 2) {
                gae2 = new_trace;
                ar2 = 0.0F;
                nv2 = vt;
            } else {
                gae3 = new_trace;
                ar3 = 0.0F;
                nv3 = vt;
            }

            // [P0-4] VR-1C Full 4-Seat All-Ply Q-Boosting (actor-only via cv_ar0..3, ZERO extra
            // regs): Subtract cfg.opp_cv_scale * (Q^(p)(w_t, A_t) - V_exp^(p)(w_t)) strictly into
            // actor-only cv_ar[p] (never ar[p]!), staying 0.0F during critic_only warmup.
            if (use_opp_cv) {
                const float* ve4 = v.v_exp4_rel_tb + idx * 4U;
                const float* qc4 = v.q_chosen4_rel_tb + idx * 4U;
                const float sc = cfg.opp_cv_scale;
                const float d1 = sc * (qc4[1] - ve4[1]);
                const float d2 = sc * (qc4[2] - ve4[2]);
                const float d3 = sc * (qc4[3] - ve4[3]);
                if (act == 0) {
                    cv_ar1 -= d1;
                    cv_ar2 -= d2;
                    cv_ar3 -= d3;
                } else if (act == 1) {
                    cv_ar2 -= d1;
                    cv_ar3 -= d2;
                    cv_ar0 -= d3;
                } else if (act == 2) {
                    cv_ar3 -= d1;
                    cv_ar0 -= d2;
                    cv_ar1 -= d3;
                } else {
                    cv_ar0 -= d1;
                    cv_ar1 -= d2;
                    cv_ar2 -= d3;
                }
            }
        }

        if (v.rank4_soft_out_tb != nullptr) {
            float* dst = v.rank4_soft_out_tb + idx * 16U;
#pragma unroll
            for (int rel = 0; rel < 4; ++rel) {
                const float4 rp = select_rp((act + rel) & 3);
                dst[rel * 4 + 0] = rp.x;
                dst[rel * 4 + 1] = rp.y;
                dst[rel * 4 + 2] = rp.z;
                dst[rel * 4 + 3] = rp.w;
            }
        }
        // Keep rp0..rp3 strictly equal to terminal one-hot or post-horizon privq_ema bootstrap
        // (never overwrite with stale in-rollout v_rk4_act[t_last] across earlier kyokus!).
        if (v.hlgauss_pts_out_tb != nullptr) {
            v.hlgauss_pts_out_tb[idx] = select_f4(act, kp0, kp1, kp2, kp3);
        }
        if (v.hlgauss_mask_out_tb != nullptr) {
            v.hlgauss_mask_out_tb[idx] =
                (((kres_mask >> static_cast<U32>(act)) & 1U) != 0U) ? 1.0F : 0.0F;
        }
    }
}

// [P0-4] Lightweight companion kernel (~18 regs, STACK: 0) emitting the unit 4-seat opponent CV
// trace (opp_cv_scale = 1.0, uncontaminated by chance_cv4_tb and active even when opp_cv_scale=0)
// so trainers compute lagged cstar_opp = clip(-Cov(adv_raw, opp_cv_unit) / Var, 0, 1) cleanly.
__global__ void __launch_bounds__(128, 6) v72_opp_cv_unit_trace_kernel(
    RlSeatGaeV72Config cfg,
    RlSeatGaeV72Views v
) {
    const int g = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
    if (g >= cfg.games || v.opp_cv_unit_out_tb == nullptr) {
        return;
    }
    const Sz b = static_cast<Sz>(cfg.games);
    const bool use_qb4 = cfg.use_q_boost && (v.q_chosen_tb != nullptr) && cfg.qboost_4seat &&
        (v.v_exp4_rel_tb != nullptr) && (v.q_chosen4_rel_tb != nullptr);
    if (!use_qb4) {
        for (int t = 0; t < cfg.horizon; ++t) {
            v.opp_cv_unit_out_tb[static_cast<Sz>(t) * b + static_cast<Sz>(g)] = 0.0F;
        }
        return;
    }
    float ocv_gae0 = 0.0F;
    float ocv_gae1 = 0.0F;
    float ocv_gae2 = 0.0F;
    float ocv_gae3 = 0.0F;
    float ocv_ar0 = 0.0F;
    float ocv_ar1 = 0.0F;
    float ocv_ar2 = 0.0F;
    float ocv_ar3 = 0.0F;
    const float gl = cfg.gamma * cfg.gae_lambda;
    for (int t = cfg.horizon - 1; t >= 0; --t) {
        const Sz idx = static_cast<Sz>(t) * b + static_cast<Sz>(g);
        const bool is_valid = (v.valid_tb == nullptr) || (v.valid_tb[idx] != 0U);
        if (!is_valid) {
            v.opp_cv_unit_out_tb[idx] = 0.0F;
            continue;
        }
        if (v.term_done_tb != nullptr && v.term_done_tb[idx] != 0U) {
            ocv_gae0 = 0.0F;
            ocv_gae1 = 0.0F;
            ocv_gae2 = 0.0F;
            ocv_gae3 = 0.0F;
            ocv_ar0 = 0.0F;
            ocv_ar1 = 0.0F;
            ocv_ar2 = 0.0F;
            ocv_ar3 = 0.0F;
        }
        if (v.legal_count_tb != nullptr && v.legal_count_tb[idx] <= 1U) {
            v.opp_cv_unit_out_tb[idx] = 0.0F;
            continue;
        }
        const int act = static_cast<int>(v.actor_seat_tb[idx]) & 3;
        float cur_ar = ocv_ar3;
        float cur_gae = ocv_gae3;
        if (act == 0) {
            cur_ar = ocv_ar0;
            cur_gae = ocv_gae0;
        } else if (act == 1) {
            cur_ar = ocv_ar1;
            cur_gae = ocv_gae1;
        } else if (act == 2) {
            cur_ar = ocv_ar2;
            cur_gae = ocv_gae2;
        }
        const float unit_trace = cur_ar + gl * cur_gae;
        v.opp_cv_unit_out_tb[idx] = unit_trace;
        if (act == 0) {
            ocv_gae0 = unit_trace;
            ocv_ar0 = 0.0F;
        } else if (act == 1) {
            ocv_gae1 = unit_trace;
            ocv_ar1 = 0.0F;
        } else if (act == 2) {
            ocv_gae2 = unit_trace;
            ocv_ar2 = 0.0F;
        } else {
            ocv_gae3 = unit_trace;
            ocv_ar3 = 0.0F;
        }
        const float* ve4 = v.v_exp4_rel_tb + idx * 4U;
        const float* qc4 = v.q_chosen4_rel_tb + idx * 4U;
        const float d1 = qc4[1] - ve4[1];
        const float d2 = qc4[2] - ve4[2];
        const float d3 = qc4[3] - ve4[3];
        if (act == 0) {
            ocv_ar1 -= d1;
            ocv_ar2 -= d2;
            ocv_ar3 -= d3;
        } else if (act == 1) {
            ocv_ar2 -= d1;
            ocv_ar3 -= d2;
            ocv_ar0 -= d3;
        } else if (act == 2) {
            ocv_ar3 -= d1;
            ocv_ar0 -= d2;
            ocv_ar1 -= d3;
        } else {
            ocv_ar0 -= d1;
            ocv_ar1 -= d2;
            ocv_ar2 -= d3;
        }
    }
}

// Strictly public-information criticality score: H(pi_old(. | o_t)) from public old_logp.
// Never conditions on hidden world w_true, preserving unbiasedness of E_{w | o_t}[RevKL].
__global__ void __launch_bounds__(256, 4) v72_public_entropy_stats_kernel(
    int games,
    RlPublicCritStatsViews v
) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    float ent = 0.0F;
    float valid = 0.0F;
    if (g < games) {
        const int lc = static_cast<int>(v.legal_count[g]);
        const bool is_h = (v.hero_mask == nullptr || v.hero_mask[g] != 0U);
        if (is_h && lc >= 2) {
            const U32 off = v.offsets[g];
            float h = 0.0F;
            for (int k = 0; k < lc; ++k) {
                const float lp = v.old_logp[off + static_cast<U32>(k)];
                h -= expf(lp) * lp;
            }
            ent = fmaxf(0.0F, h);
            valid = 1.0F;
        }
        v.crit_out[g] = ent;
    }
    float s1 = ent * valid;
    float s2 = ent * ent * valid;
    float cn = valid;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        s1 += __shfl_down_sync(kFullMask, s1, d);
        s2 += __shfl_down_sync(kFullMask, s2, d);
        cn += __shfl_down_sync(kFullMask, cn, d);
    }
    if ((threadIdx.x & 31U) == 0U && cn > 0.0F) {
        atomicAdd(v.stats3_out + 0, s1);
        atomicAdd(v.stats3_out + 1, s2);
        atomicAdd(v.stats3_out + 2, cn);
    }
}

}  // namespace hydra3::v72
