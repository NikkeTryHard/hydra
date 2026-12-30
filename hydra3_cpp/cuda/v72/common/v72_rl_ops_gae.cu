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

// 4. Expected-SARSA Value V_exp(w_t), Semi-MDP GAE, & Chosen-Action Q Scatter

__global__ void __launch_bounds__(kThreads, 6) v72_compute_v_exp_kernel(
    int batch,
    RlExpectedValViews v
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = static_cast<int>(blockIdx.x) * kWarpsPerBlk + warp;
    if (g >= batch) {
        return;
    }
    const U32 off = v.offsets[g];
    const int lc = static_cast<int>(v.legal_count[g]);
    const bool want4 = (v.q_priv4_rel != nullptr && v.v_exp4_rel_out != nullptr);
    float ve = 0.0F;
    float ve1 = 0.0F;
    float ve2 = 0.0F;
    float ve3 = 0.0F;
    float ps = 0.0F;
    for (int a = lane; a < lc; a += kWarp) {
        const U32 idx = off + static_cast<U32>(a);
        const float p = expf(v.old_logp[idx]);
        ps += p;
        ve += p * v.q_priv[idx];
        if (want4) {
            const float* q4 = v.q_priv4_rel + static_cast<Sz>(idx) * 4U;
            ve1 += p * q4[1];
            ve2 += p * q4[2];
            ve3 += p * q4[3];
        }
    }
    ve = warp_sum(ve);
    ps = warp_sum(ps);
    if (want4) {
        ve1 = warp_sum(ve1);
        ve2 = warp_sum(ve2);
        ve3 = warp_sum(ve3);
    }
    if (lane == 0) {
        const float inv_ps = (ps > 1.0e-7F) ? (1.0F / ps) : 0.0F;
        const float v0 = ve * inv_ps;
        v.v_exp_out[g] = v0;
        const int ch = (v.chosen_idx != nullptr) ? static_cast<int>(v.chosen_idx[g]) : -1;
        if (v.q_chosen_out != nullptr && v.chosen_idx != nullptr) {
            v.q_chosen_out[g] = (ch >= 0 && ch < lc) ? v.q_priv[off + static_cast<U32>(ch)] : v0;
        }
        if (want4) {
            const float v1 = ve1 * inv_ps;
            const float v2 = ve2 * inv_ps;
            const float v3 = ve3 * inv_ps;
            float* dst_v = v.v_exp4_rel_out + static_cast<Sz>(g) * 4U;
            dst_v[0] = v0;
            dst_v[1] = v1;
            dst_v[2] = v2;
            dst_v[3] = v3;
            if (v.q_chosen4_rel_out != nullptr && v.chosen_idx != nullptr) {
                float* dst_q = v.q_chosen4_rel_out + static_cast<Sz>(g) * 4U;
                if (ch >= 0 && ch < lc) {
                    const float* q4 =
                        v.q_priv4_rel + static_cast<Sz>(off + static_cast<U32>(ch)) * 4U;
                    dst_q[0] = q4[0];
                    dst_q[1] = q4[1];
                    dst_q[2] = q4[2];
                    dst_q[3] = q4[3];
                } else {
                    dst_q[0] = v0;
                    dst_q[1] = v1;
                    dst_q[2] = v2;
                    dst_q[3] = v3;
                }
            }
        }
    }
}

// Pure V_head state value: v_exp_out[i] = sum_{r=0..3} v_rk4_act_b4[i*4 + r] * u[r] (STACK: 0).
__global__ void __launch_bounds__(256, 4) v72_compute_v_state_from_rk4_kernel(
    int batch,
    const float* __restrict__ v_rk4_act_b4,
    const float* __restrict__ lane_lambda_opt,
    V72UtilityMode utility_mode,
    float default_lambda,
    float* __restrict__ v_exp_out
) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i >= batch) {
        return;
    }
    const bool has_lam = (lane_lambda_opt != nullptr);
    const float lam = has_lam ? lane_lambda_opt[i] : default_lambda;
    const V72PayoffVec pv = rl_payoff_vec_dev(utility_mode, lam, has_lam);
    const float* p = v_rk4_act_b4 + static_cast<Sz>(i) * 4U;
    v_exp_out[i] = p[0] * pv.u[0] + p[1] * pv.u[1] + p[2] * pv.u[2] + p[3] * pv.u[3];
}

// VR-1C Unified Truncation Head: computes abs-seat bootstrap values [B, 4] from Q_scorer V_exp
// on the acting seat (and all 4 seats when q_priv4_rel != nullptr), falling back cleanly to
// V_state (boot_rank4_abs . u) for non-acting seats when 4-seat Q-Boost is off or lc == 0.
__global__ void __launch_bounds__(kThreads, 6) v72_compute_boot_v_exp4_kernel(RlBootVExpArgs a) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = static_cast<int>(blockIdx.x) * kWarpsPerBlk + warp;
    if (g >= a.games) {
        return;
    }
    const U32 off = a.offsets[g];
    const int lc = static_cast<int>(a.legal_count[g]);
    const int cur = (a.cur_player != nullptr) ? (static_cast<int>(a.cur_player[g]) & 3) : 0;
    const bool has_all4 = (a.q_priv4_rel != nullptr);

    float ve0 = 0.0F;
    float ve1 = 0.0F;
    float ve2 = 0.0F;
    float ve3 = 0.0F;
    float ps = 0.0F;
    for (int k = lane; k < lc; k += kWarp) {
        const U32 idx = off + static_cast<U32>(k);
        const float p = expf(a.beh_logp[idx]);
        ps += p;
        ve0 += p * a.q_priv[idx];
        if (has_all4) {
            const float* q4 = a.q_priv4_rel + static_cast<Sz>(idx) * 4U;
            ve1 += p * q4[1];
            ve2 += p * q4[2];
            ve3 += p * q4[3];
        }
    }
    ve0 = warp_sum(ve0);
    ps = warp_sum(ps);
    if (has_all4) {
        ve1 = warp_sum(ve1);
        ve2 = warp_sum(ve2);
        ve3 = warp_sum(ve3);
    }
    if (lane == 0) {
        const bool has_lam = (a.lane_lambda != nullptr);
        const float lam = has_lam ? a.lane_lambda[g] : a.uma_lambda;
        const V72PayoffVec pv = rl_payoff_vec_dev(a.utility_mode, lam, has_lam);
        float* dst = a.boot_v_exp_abs_out + static_cast<Sz>(g) * 4U;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            if (a.boot_rank4_abs != nullptr) {
                const float* bp =
                    a.boot_rank4_abs + (static_cast<Sz>(g) * 4U + static_cast<Sz>(p)) * 4U;
                dst[p] = bp[0] * pv.u[0] + bp[1] * pv.u[1] + bp[2] * pv.u[2] + bp[3] * pv.u[3];
            } else {
                dst[p] = 0.0F;
            }
        }
        if (lc > 0 && ps > 1.0e-7F) {
            const float inv_ps = 1.0F / ps;
            dst[cur] = ve0 * inv_ps;
            if (has_all4) {
                dst[(cur + 1) & 3] = ve1 * inv_ps;
                dst[(cur + 2) & 3] = ve2 * inv_ps;
                dst[(cur + 3) & 3] = ve3 * inv_ps;
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) v72_gae_expected_sarsa_kernel(
    RlGaeV72Config cfg,
    RlGaeV72Views v
) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= cfg.games) {
        return;
    }
    const Sz b = static_cast<Sz>(cfg.games);
    float gae = 0.0F;
    float next_v = (v.v_bootstrap_b != nullptr) ? v.v_bootstrap_b[g] : 0.0F;
    for (int t = cfg.horizon - 1; t >= 0; --t) {
        const Sz idx = static_cast<Sz>(t) * b + static_cast<Sz>(g);
        const float nonterm = (v.dones_tb[idx] != 0U) ? 0.0F : 1.0F;
        const float vt = v.v_exp_tb[idx];
        const float delta = v.rewards_tb[idx] + cfg.gamma * next_v * nonterm - vt;
        gae = delta + cfg.gamma * cfg.gae_lambda * nonterm * gae;
        v.adv_out_tb[idx] = gae;
        v.ret_out_tb[idx] = gae + vt;
        next_v = vt;
    }
}

__global__ void __launch_bounds__(256, 4) v72_scatter_chosen_q_targets_kernel(
    int batch,
    RlScatterChosenQViews v
) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= batch) {
        return;
    }
    if (v.hero_mask != nullptr && v.hero_mask[g] == 0U) {
        return;
    }
    if (v.mask_tv_heldout) {
        const int gs = (v.games_stride > 0) ? v.games_stride : batch;
        const int gl = g % gs;
        if (rl_tv_is_heldout_lane(gl, gs)) {
            return;
        }
    }
    const int lc = static_cast<int>(v.legal_count[g]);
    const int ch = static_cast<int>(v.chosen_idx[g]);
    if (lc <= 0 || ch < 0 || ch >= lc) {
        return;
    }
    const U32 idx = v.offsets[g] + static_cast<U32>(ch);
    v.q_targets_out[idx] = v.ret_b[g];
    v.q_mask_out[idx] = 1.0F;
    if (v.rank4_soft_tb != nullptr && v.q_rank4_tgt_out != nullptr &&
        v.q_rank4_mask_out != nullptr) {
        const float* src = v.rank4_soft_tb + static_cast<Sz>(g) * 16U;  // rel=0 is acting seat!
        float* dst = v.q_rank4_tgt_out + static_cast<Sz>(idx) * 4U;
        dst[0] = src[0];
        dst[1] = src[1];
        dst[2] = src[2];
        dst[3] = src[3];
        v.q_rank4_mask_out[idx] = 1.0F;
        if (v.q_rank4_opp_tgt_out != nullptr) {
            float* dst_opp = v.q_rank4_opp_tgt_out + static_cast<Sz>(idx) * 12U;
#pragma unroll
            for (int k = 0; k < 12; ++k) {
                dst_opp[k] = src[4 + k];
            }
            if (v.q_rank4_opp_mask_out != nullptr) {
                v.q_rank4_opp_mask_out[idx] = 1.0F;
            }
        }
    }
}

// Converts post-horizon PrivQCritic rank4_logits [B, 4, 4] (relative to cur_player) into
// absolute-seat placement probability distributions [B, 4, 4].
__global__ void __launch_bounds__(256, 4) v72_extract_boot_rank4_probs_kernel(
    int games,
    const float* rank4_logits_rel,
    const std::uint8_t* cur_player_b,
    float* boot_rank4_abs_out
) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= games) {
        return;
    }
    const int cur = (cur_player_b != nullptr) ? (static_cast<int>(cur_player_b[g]) & 3) : 0;
    for (int rel = 0; rel < 4; ++rel) {
        const int abs_seat = (cur + rel) & 3;
        const float* src = rank4_logits_rel + (static_cast<Sz>(g) * 4U + static_cast<Sz>(rel)) * 4U;
        const float l0 = src[0];
        const float l1 = src[1];
        const float l2 = src[2];
        const float l3 = src[3];
        const float mx = fmaxf(fmaxf(l0, l1), fmaxf(l2, l3));
        const float e0 = expf(l0 - mx);
        const float e1 = expf(l1 - mx);
        const float e2 = expf(l2 - mx);
        const float e3 = expf(l3 - mx);
        const float inv = 1.0F / fmaxf(e0 + e1 + e2 + e3, 1.0e-30F);
        float* dst =
            boot_rank4_abs_out + (static_cast<Sz>(g) * 4U + static_cast<Sz>(abs_seat)) * 4U;
        dst[0] = e0 * inv;
        dst[1] = e1 * inv;
        dst[2] = e2 * inv;
        dst[3] = e3 * inv;
    }
}

__global__ void __launch_bounds__(256, 4) v72_extract_act_rank4_probs_kernel(
    int games,
    const float* rank4_logits_rel,
    float* act_rank4_out
) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= games) {
        return;
    }
    const float* src = rank4_logits_rel + static_cast<Sz>(g) * 16U;
    const float l0 = src[0];
    const float l1 = src[1];
    const float l2 = src[2];
    const float l3 = src[3];
    const float mx = fmaxf(fmaxf(l0, l1), fmaxf(l2, l3));
    const float e0 = expf(l0 - mx);
    const float e1 = expf(l1 - mx);
    const float e2 = expf(l2 - mx);
    const float e3 = expf(l3 - mx);
    const float inv = 1.0F / fmaxf(e0 + e1 + e2 + e3, 1.0e-30F);
    float* dst = act_rank4_out + static_cast<Sz>(g) * 4U;
    dst[0] = e0 * inv;
    dst[1] = e1 * inv;
    dst[2] = e2 * inv;
    dst[3] = e3 * inv;
}

}  // namespace hydra3::v72
