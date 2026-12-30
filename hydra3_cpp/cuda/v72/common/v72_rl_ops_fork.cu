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

// Single-CTA without-replacement selector for rollout-wide counterfactual forks (STACK: 0):
//   - Pass 1 (slots [slot_base .. slot_base + n_unif - 1]): exact Philox SRS over all eligible
//     lanes (done == 0 && lc >= 2) for unbiased calibration measurements.
//   - Pass 2 (slots [slot_base + n_unif .. slot_base + n_unif + n_strat - 1]): exact
//     Efraimidis-Spirakis weighted sampling without replacement prioritizing riichi/dama,
//     marginal calls, push/fold vs opponent riichi or multi-meld threats, and Oorasu/tight-score
//     placement-changing spots.
__global__ void __launch_bounds__(256, 1) v72_fork_select_wave_kernel(RlForkSelectWaveArgs a) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_min_v[8];
    __shared__ int s_min_g[8];

    auto pick_min = [&](int out_slot, std::uint8_t is_unif) {
        float bv = 1.0e30F;
        int bg = -1;
        for (int g = tid; g < a.games; g += 256) {
            const float kv = a.scratch_keys_b[g];
            if (kv < bv || (kv == bv && (bg < 0 || g < bg))) {
                bv = kv;
                bg = g;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFU, bv, off);
            const int og = __shfl_down_sync(0xFFFFFFFFU, bg, off);
            if (ov < bv || (ov == bv && og >= 0 && (bg < 0 || og < bg))) {
                bv = ov;
                bg = og;
            }
        }
        if (lane == 0) {
            s_min_v[warp] = bv;
            s_min_g[warp] = bg;
        }
        __syncthreads();
        if (tid == 0) {
            float gv = 1.0e30F;
            int gg = -1;
            for (int w = 0; w < 8; ++w) {
                if (s_min_v[w] < gv ||
                    (s_min_v[w] == gv && s_min_g[w] >= 0 && (gg < 0 || s_min_g[w] < gg))) {
                    gv = s_min_v[w];
                    gg = s_min_g[w];
                }
            }
            const bool ok = (gv < 1.0e29F && gg >= 0);
            a.fork_src_lane[out_slot] = ok ? gg : -1;
            a.fork_src_t[out_slot] = a.cur_t;
            a.fork_is_unif[out_slot] = is_unif;
            if (ok) {
                a.scratch_keys_b[gg] = 1.0e30F;
            }
        }
        __syncthreads();
    };

    for (int g = tid; g < a.games; g += 256) {
        const bool is_hero = (a.hero_mask == nullptr) || (a.hero_mask[g] != 0U);
        const bool is_tv_ho = a.mask_tv_heldout && rl_tv_is_heldout_lane(g, a.games);
        const bool elig = (!is_tv_ho && a.meta_pre[g].done == 0U && a.lc[g] >= 2U && is_hero);
        a.scratch_keys_b[g] = elig
            ? philox_uniform_open(0U, static_cast<U32>(g), a.rng_step, a.rng_stream_id, a.rng_seed)
            : 1.0e30F;
    }
    __syncthreads();
    for (int i = 0; i < a.n_unif; ++i) {
        pick_min(a.slot_base + i, 1U);
    }

    if (a.n_strat > 0) {
        for (int g = tid; g < a.games; g += 256) {
            if (a.scratch_keys_b[g] >= 1.0e29F) {
                continue;
            }
            const mahcu::LaneRolloutMeta& mp = a.meta_pre[g];
            const int hero = static_cast<int>(mp.current_player) & 3;
            const std::uint8_t cw = (a.cat_win != nullptr) ? a.cat_win[g] : 0U;
            const int cat = static_cast<int>(cw & 3U);
            const bool win_legal = (cw & 0x80U) != 0U;
            float w = 1.0F;
            if (!win_legal) {
                if (cat == 1) {
                    w += 7.0F;  // Riichi vs dama
                } else if (cat == 2) {
                    w += 5.0F;  // Marginal chi/pon/kan call vs pass
                }
                const std::uint8_t opp_m =
                    static_cast<std::uint8_t>(0xFU & ~(1U << static_cast<unsigned>(hero)));
                const bool opp_riichi = (mp.riichi_mask & opp_m) != 0U;
                const bool opp_open2 = ((mp.open_meld_mask >> 4U) & opp_m) != 0U;
                if (opp_riichi || opp_open2) {
                    w += 5.0F;  // Push vs fold against riichi or multi-meld open threat
                }
                if (mp.round >= 6) {
                    w += 5.0F;  // South-3 / South-4 Oorasu placement-deciding hands
                } else if (mp.round >= 4) {
                    const std::int32_t hs = mp.scores[hero];
                    std::int32_t min_gap = 100000;
                    for (int p = 0; p < 4; ++p) {
                        if (p != hero) {
                            const std::int32_t gap =
                                (hs >= mp.scores[p]) ? (hs - mp.scores[p]) : (mp.scores[p] - hs);
                            if (gap < min_gap) {
                                min_gap = gap;
                            }
                        }
                    }
                    if (min_gap <= 40) {
                        w += 3.0F;  // Tight South placement battle (<= 4,000 pts)
                    }
                }
            }
            const float u = philox_uniform_open(
                1U,
                static_cast<U32>(g),
                a.rng_step,
                a.rng_stream_id,
                a.rng_seed
            );
            a.scratch_keys_b[g] = -logf(fmaxf(u, 1.0e-7F)) / w;
        }
        __syncthreads();
        for (int i = 0; i < a.n_strat; ++i) {
            pick_min(a.slot_base + a.n_unif + i, 0U);
        }
    }
}

__global__ void __launch_bounds__(64, 4) v72_fork_sample_alt_kernel(RlForkSampleAltArgs a) {
    const int fi = static_cast<int>(blockIdx.x) * 64 + static_cast<int>(threadIdx.x);
    if (fi >= a.num_forks) {
        return;
    }
    const bool indexed = (a.fork_src_lane != nullptr && a.fork_src_t != nullptr);
    const int g = indexed ? a.fork_src_lane[fi] : (a.src_offset + fi);
    const int ft = indexed ? a.fork_src_t[fi] : 0;
    a.fork_done_2f[fi] = 0U;
    a.fork_done_2f[a.num_forks + fi] = 0U;
    a.fork_acc_r_2f[fi] = 0.0F;
    a.fork_acc_r_2f[a.num_forks + fi] = 0.0F;
    a.fork_steps_2f[fi] = 0U;
    a.fork_steps_2f[a.num_forks + fi] = 0U;
    if (g < 0 || (indexed && (g >= a.games || ft < 0))) {
        a.fork_valid[fi] = 0U;
        a.fork_alt_idx[fi] = 0U;
        a.fork_alt_qprob[fi] = 1.0F;
        a.fork_root_seat[fi] = 0U;
        a.fork_c_a[fi] = 0.0F;
        a.fork_c_b[fi] = 0.0F;
        a.fork_actions_2f[fi] = 0;
        a.fork_actions_2f[a.num_forks + fi] = 0;
        a.fork_done_2f[fi] = 1U;
        a.fork_done_2f[a.num_forks + fi] = 1U;
        return;
    }
    const Sz tb = indexed ? (static_cast<Sz>(ft) * static_cast<Sz>(a.games) + static_cast<Sz>(g))
                          : static_cast<Sz>(g);
    const Sz cand_base = indexed ? (static_cast<Sz>(ft) * static_cast<Sz>(a.cap_cands)) : 0U;
    const bool is_done = (a.valid_tb != nullptr)
        ? (a.valid_tb[tb] == 0U)
        : (a.meta_pre != nullptr ? (a.meta_pre[g].done != 0U) : false);
    const std::uint8_t seat = (a.actor_seat_tb != nullptr)
        ? static_cast<std::uint8_t>(a.actor_seat_tb[tb] & 3U)
        : static_cast<std::uint8_t>((a.meta_pre != nullptr ? a.meta_pre[g].current_player : 0) & 3);
    const int lc = static_cast<int>(a.lc[tb]);
    const U32 off = a.offsets[tb];
    const int ch = static_cast<int>(a.chosen_idx[tb]);
    a.fork_root_seat[fi] = seat;

    const Sz c_off = cand_base + static_cast<Sz>(off);
    const std::int32_t act_a = (lc > 0 && ch >= 0 && ch < lc)
        ? static_cast<std::int32_t>(
              static_cast<std::uint8_t>(a.desc_compact[(c_off + static_cast<Sz>(ch)) * 16U])
          )
        : 0;
    a.fork_actions_2f[fi] = act_a;
    if (is_done || lc < 2 || ch < 0 || ch >= lc) {
        a.fork_valid[fi] = 0U;
        a.fork_alt_idx[fi] = static_cast<std::uint8_t>(ch >= 0 ? ch : 0);
        a.fork_alt_qprob[fi] = 1.0F;
        a.fork_c_a[fi] = 0.0F;
        a.fork_c_b[fi] = 0.0F;
        a.fork_actions_2f[a.num_forks + fi] = act_a;
        a.fork_done_2f[fi] = 1U;
        a.fork_done_2f[a.num_forks + fi] = 1U;
        return;
    }

    float mx = -1.0e30F;
    for (int k = 0; k < lc; ++k) {
        if (k == ch) {
            continue;
        }
        const Sz idx = c_off + static_cast<Sz>(k);
        const float sc = a.old_logp[idx] + 2.0F * a.q_priv[idx];
        mx = fmaxf(mx, sc);
    }
    float se = 0.0F;
    for (int k = 0; k < lc; ++k) {
        if (k == ch) {
            continue;
        }
        const Sz idx = c_off + static_cast<Sz>(k);
        se += expf((a.old_logp[idx] + 2.0F * a.q_priv[idx]) - mx);
    }
    const float inv_se = 1.0F / fmaxf(se, 1.0e-30F);
    const float unif = 1.0F / static_cast<float>(lc - 1);
    const float u =
        philox_uniform_open(0U, static_cast<U32>(fi), a.rng_step, a.rng_stream_id, a.rng_seed);

    // 50% policy+critic proposal + 50% uniform exploration so undervalued actions both networks
    // currently misrank receive substantial counterfactual coverage (exact importance weight qk).
    float cdf = 0.0F;
    int picked = (ch == 0) ? 1 : 0;
    float picked_q = unif;
    for (int k = 0; k < lc; ++k) {
        if (k == ch) {
            continue;
        }
        const Sz idx = c_off + static_cast<Sz>(k);
        const float p_soft = expf((a.old_logp[idx] + 2.0F * a.q_priv[idx]) - mx) * inv_se;
        const float qk = 0.50F * p_soft + 0.50F * unif;
        cdf += qk;
        picked = k;
        picked_q = qk;
        if (u <= cdf) {
            break;
        }
    }

    a.fork_valid[fi] = 1U;
    a.fork_alt_idx[fi] = static_cast<std::uint8_t>(picked);
    a.fork_alt_qprob[fi] = fmaxf(picked_q, 1.0e-6F);
    a.fork_c_a[fi] = a.q_priv[c_off + static_cast<Sz>(ch)];
    a.fork_c_b[fi] = a.q_priv[c_off + static_cast<Sz>(picked)];
    a.fork_actions_2f[a.num_forks + fi] = static_cast<std::int32_t>(
        static_cast<std::uint8_t>(a.desc_compact[(c_off + static_cast<Sz>(picked)) * 16U])
    );
}

__global__ void __launch_bounds__(64, 4) v72_fork_step_accum_kernel(RlForkStepAccumArgs a) {
    const int lane = static_cast<int>(blockIdx.x) * 64 + static_cast<int>(threadIdx.x);
    if (lane >= 2 * a.num_forks || a.done_2f[lane] != 0U) {
        return;
    }
    const int fi = (lane < a.num_forks) ? lane : (lane - a.num_forks);
    const int seat = static_cast<int>(a.root_seat_f[fi]) & 3;
    const mahcu::LaneRolloutMeta& mp = a.pre[lane];
    const mahcu::LaneRolloutMeta& mn = a.post[lane];
    const int src_g =
        (a.lane_lambda_b != nullptr && a.fork_src_lane != nullptr) ? a.fork_src_lane[fi] : -1;
    const bool has_lane_lam = (src_g >= 0);
    const float lam = has_lane_lam ? a.lane_lambda_b[src_g] : a.uma_lambda;
    const V72PayoffVec pv = rl_payoff_vec_dev(a.utility_mode, lam, has_lane_lam);

    if (mp.done != 0U) {
        a.done_2f[lane] = 1U;
        return;
    }
    a.steps_2f[lane] = static_cast<std::uint8_t>(a.steps_2f[lane] + 1U);
    if (mn.done != 0U) {
        const int rk = fork_seat_rank_of(mn, seat);
        a.acc_r_2f[lane] += a.gamma_pow * pv.u[rk];
        float* dst = a.term_rk4_2f + static_cast<Sz>(lane) * 4U;
        dst[0] = (rk == 0) ? 1.0F : 0.0F;
        dst[1] = (rk == 1) ? 1.0F : 0.0F;
        dst[2] = (rk == 2) ? 1.0F : 0.0F;
        dst[3] = (rk == 3) ? 1.0F : 0.0F;
        a.done_2f[lane] = 1U;
    } else if (a.score_shaping_weight != 0.0F) {
        const float ds_pts =
            static_cast<float>(mn.scores[seat] - mp.scores[seat]) * kV72ScoreUnitPts;
        a.acc_r_2f[lane] += a.gamma_pow * ds_pts * (1.0F / 25000.0F) * a.score_shaping_weight;
    }
}

__global__ void __launch_bounds__(64, 4) v72_fork_finalize_returns_kernel(RlForkFinalizeArgs a) {
    const int fi = static_cast<int>(blockIdx.x) * 64 + static_cast<int>(threadIdx.x);
    if (fi >= a.num_forks) {
        return;
    }
    const int seat = static_cast<int>(a.root_seat_f[fi]) & 3;
    const int src_g =
        (a.lane_lambda_b != nullptr && a.fork_src_lane != nullptr) ? a.fork_src_lane[fi] : -1;
    const bool has_lane_lam = (src_g >= 0);
    const float lam = has_lane_lam ? a.lane_lambda_b[src_g] : a.uma_lambda;
    const V72PayoffVec pv = rl_payoff_vec_dev(a.utility_mode, lam, has_lane_lam);

    auto eval_branch = [&](int lane, float& g_out, float* rk4_out) {
        if (a.done_2f[lane] != 0U) {
            g_out = a.acc_r_2f[lane];
            const float* src = a.term_rk4_2f + static_cast<Sz>(lane) * 4U;
            rk4_out[0] = src[0];
            rk4_out[1] = src[1];
            rk4_out[2] = src[2];
            rk4_out[3] = src[3];
        } else {
            const float* bp =
                a.boot_rk4_abs_2f + (static_cast<Sz>(lane) * 4U + static_cast<Sz>(seat)) * 4U;
            const float v_boot =
                bp[0] * pv.u[0] + bp[1] * pv.u[1] + bp[2] * pv.u[2] + bp[3] * pv.u[3];
            const float disc = powf(a.gamma, static_cast<float>(a.steps_2f[lane]));
            g_out = a.acc_r_2f[lane] + disc * v_boot;
            rk4_out[0] = bp[0];
            rk4_out[1] = bp[1];
            rk4_out[2] = bp[2];
            rk4_out[3] = bp[3];
        }
    };
    eval_branch(fi, a.g_a_out[fi], a.rk4_a_out + static_cast<Sz>(fi) * 4U);
    eval_branch(a.num_forks + fi, a.g_b_out[fi], a.rk4_b_out + static_cast<Sz>(fi) * 4U);
}

__global__ void __launch_bounds__(64, 4) v72_fork_scatter_critic_pair_kernel(
    RlForkScatterCriticArgs a
) {
    const int fi = static_cast<int>(blockIdx.x) * 64 + static_cast<int>(threadIdx.x);
    if (fi >= a.num_forks || a.fork_valid[fi] == 0U) {
        return;
    }
    int g = a.src_offset + fi;
    int g_lane = (a.games > 0) ? (g % a.games) : g;
    if (a.fork_src_lane != nullptr && a.fork_src_t != nullptr) {
        const int ft = a.fork_src_t[fi];
        const int sl = a.fork_src_lane[fi];
        if (sl < 0) {
            return;
        }
        g_lane = sl;
        if (ft == a.cur_t0) {
            g = sl;
        } else if (a.cur_t1 >= 0 && ft == a.cur_t1) {
            g = a.games + sl;
        } else {
            return;
        }
    }
    if (a.mask_tv_heldout && a.games > 0 && rl_tv_is_heldout_lane(g_lane, a.games)) {
        return;
    }
    const int lc = static_cast<int>(a.lc[g]);
    const int ch = static_cast<int>(a.chosen_idx[g]);
    const int alt = static_cast<int>(a.fork_alt_idx[fi]);
    if (lc < 2 || ch < 0 || ch >= lc || alt < 0 || alt >= lc) {
        return;
    }
    const U32 ia = a.offsets[g] + static_cast<U32>(ch);
    const U32 ib = a.offsets[g] + static_cast<U32>(alt);
    a.q_tgt_io[ib] = a.fork_g_b[fi];
    a.q_mask_io[ib] = 1.0F;
    if (a.q_rk4_tgt_io != nullptr && a.q_rk4_mask_io != nullptr && a.fork_rk4_b != nullptr) {
        const float* src = a.fork_rk4_b + static_cast<Sz>(fi) * 4U;
        float* dst = a.q_rk4_tgt_io + static_cast<Sz>(ib) * 4U;
        dst[0] = src[0];
        dst[1] = src[1];
        dst[2] = src[2];
        dst[3] = src[3];
        a.q_rk4_mask_io[ib] = 1.0F;
    }
    if (a.q_pair_grad_io != nullptr && a.q_pred != nullptr && a.pair_weight > 0.0F) {
        const float pred_gap = a.q_pred[ib] - a.q_pred[ia];
        const float true_gap = a.fork_g_b[fi] - a.fork_g_a[fi];
        const float mb_mult = static_cast<float>((a.num_mb_critic > 0) ? a.num_mb_critic : 1);
        const float g_pair =
            (a.pair_weight * mb_mult / fmaxf(1.0F, static_cast<float>(a.num_forks))) *
            (pred_gap - true_gap);
        atomicAdd(&a.q_pair_grad_io[ib], g_pair);
        atomicAdd(&a.q_pair_grad_io[ia], -g_pair);
    }
}

__global__ void __launch_bounds__(256, 4) v72_regret_gauge_grad_kernel(RlRegretGaugeArgs a) {
    const int b = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (b >= a.batch) {
        return;
    }
    const U32 off = a.offsets[b];
    const int lc = static_cast<int>(a.lc[b]);
    if (lc <= 0) {
        return;
    }
    const bool heldout = a.mask_tv_heldout &&
        rl_tv_is_heldout_lane(
                             b % ((a.games_stride > 0) ? a.games_stride : a.batch),
                             (a.games_stride > 0) ? a.games_stride : a.batch
        );
    const bool nonhero = (a.hero_mask != nullptr) && (a.hero_mask[b] == 0U);
    if (heldout || nonhero || lc < 2 || a.gauge_weight <= 0.0F || a.old_logp == nullptr) {
        for (int k = 0; k < lc; ++k) {
            a.regret_grad_out[off + static_cast<U32>(k)] = 0.0F;
        }
        return;
    }
    float mean_d = 0.0F;
    for (int k = 0; k < lc; ++k) {
        const U32 idx = off + static_cast<U32>(k);
        mean_d += expf(a.old_logp[idx]) * a.regret_pred[idx];
    }
    const float sc = (a.gauge_weight / static_cast<float>(a.batch)) * mean_d;
    for (int k = 0; k < lc; ++k) {
        const U32 idx = off + static_cast<U32>(k);
        a.regret_grad_out[idx] = sc * expf(a.old_logp[idx]);
    }
}

__global__ void __launch_bounds__(64, 4) v72_fork_scatter_regret_pair_kernel(
    RlForkRegretPairArgs a
) {
    const int fi = static_cast<int>(blockIdx.x) * 64 + static_cast<int>(threadIdx.x);
    if (fi >= a.num_forks || a.fork_valid[fi] == 0U || a.regret_weight <= 0.0F) {
        return;
    }
    if (a.fork_src_lane == nullptr || a.fork_src_t == nullptr) {
        return;
    }
    const int ft = a.fork_src_t[fi];
    const int sl = a.fork_src_lane[fi];
    if (sl < 0) {
        return;
    }
    if (a.mask_tv_heldout && a.games > 0 && rl_tv_is_heldout_lane(sl, a.games)) {
        return;
    }
    int g = -1;
    if (ft == a.cur_t0) {
        g = sl;
    } else if (a.cur_t1 >= 0 && ft == a.cur_t1) {
        g = a.games + sl;
    } else {
        return;
    }
    const int lc = static_cast<int>(a.lc[g]);
    const int ch = static_cast<int>(a.chosen_idx[g]);
    const int alt = static_cast<int>(a.fork_alt_idx[fi]);
    if (lc < 2 || ch < 0 || ch >= lc || alt < 0 || alt >= lc) {
        return;
    }
    const U32 ia = a.offsets[g] + static_cast<U32>(ch);
    const U32 ib = a.offsets[g] + static_cast<U32>(alt);
    const float pred_gap = a.regret_pred[ib] - a.regret_pred[ia];
    const float true_gap = a.fork_g_b[fi] - a.fork_g_a[fi];
    const float err = pred_gap - true_gap;
    const float delta = fmaxf(a.huber_delta, 1.0e-3F);
    const float h_grad = (fabsf(err) <= delta) ? err : ((err > 0.0F) ? delta : -delta);
    const float mb_mult = static_cast<float>((a.num_mb_critic > 0) ? a.num_mb_critic : 1);
    const float g_reg =
        (a.regret_weight * mb_mult / fmaxf(1.0F, static_cast<float>(a.num_forks))) * h_grad;
    atomicAdd(&a.regret_grad_io[ib], g_reg);
    atomicAdd(&a.regret_grad_io[ia], -g_reg);
    if (a.metrics2_io != nullptr) {
        atomicAdd(&a.metrics2_io[0], err * err);
        atomicAdd(&a.metrics2_io[1], 1.0F);
    }
}

__global__ void __launch_bounds__(64, 4) v72_fork_extract_regret_kernel(RlForkExtractRegretArgs a) {
    const int fi = static_cast<int>(blockIdx.x) * 64 + static_cast<int>(threadIdx.x);
    if (fi >= a.num_forks) {
        return;
    }
    if (a.fork_valid[fi] == 0U || a.fork_src_lane == nullptr || a.fork_src_t == nullptr) {
        a.fork_d_a_out[fi] = 0.0F;
        a.fork_d_b_out[fi] = 0.0F;
        return;
    }
    const int g = a.fork_src_lane[fi];
    const int ft = a.fork_src_t[fi];
    if (g < 0 || g >= a.games || ft < 0) {
        a.fork_d_a_out[fi] = 0.0F;
        a.fork_d_b_out[fi] = 0.0F;
        return;
    }
    const Sz tb = static_cast<Sz>(ft) * static_cast<Sz>(a.games) + static_cast<Sz>(g);
    const int lc = static_cast<int>(a.lc[tb]);
    const int ch = static_cast<int>(a.chosen_idx[tb]);
    const int alt = static_cast<int>(a.fork_alt_idx[fi]);
    if (lc < 2 || ch < 0 || ch >= lc || alt < 0 || alt >= lc) {
        a.fork_d_a_out[fi] = 0.0F;
        a.fork_d_b_out[fi] = 0.0F;
        return;
    }
    const Sz c_off =
        static_cast<Sz>(ft) * static_cast<Sz>(a.cap_cands) + static_cast<Sz>(a.offsets[tb]);
    a.fork_d_a_out[fi] = a.regret_priv[c_off + static_cast<Sz>(ch)];
    a.fork_d_b_out[fi] = a.regret_priv[c_off + static_cast<Sz>(alt)];
}

__global__ void __launch_bounds__(256, 4) v72_blend_f32_kernel(RlBlendF32Args a) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i >= a.n) {
        return;
    }
    const float wb = a.weight_b;
    a.out[i] = (1.0F - wb) * a.a[i] + wb * a.b[i];
}

}  // namespace hydra3::v72
