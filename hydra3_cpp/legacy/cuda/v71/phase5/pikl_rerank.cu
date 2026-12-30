#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "hydra3/device_profile.hpp"
#include "hydra3/v71/arch/h100_phase5.cuh"
#include "hydra3/v71/phase5.hpp"
#include "v71/common/oorasu_math.cuh"

namespace hydra3::v71::kernels {

namespace {

using oorasu_detail::add_seat;
using oorasu_detail::apply_noten_transfer;
using oorasu_detail::apply_win_transfer;
using oorasu_detail::clamp_lc;
using oorasu_detail::i64;
using oorasu_detail::oorasu_is_game_end;
using oorasu_detail::rank_of_seat;
using oorasu_detail::Scores4;
using oorasu_detail::sz;
using oorasu_detail::tenhou_10d_rank_util;
using oorasu_detail::tenhou_10d_util;
using oorasu_detail::u32;
using oorasu_detail::u64;
using oorasu_detail::u8;
using oorasu_detail::Winds4;

constexpr int kRerankThreads = 64;
constexpr float kIneligibleLogit = -1.0e9F;
constexpr float kMinTau = 1.0e-6F;
constexpr float kMinSumExp = 1.0e-30F;
constexpr float kMinLogProb = 1.0e-20F;
constexpr int kNoSeat = static_cast<int>(kAllLastNoSeat);

static_assert(kRerankThreads >= kMaxLegalCandsV71);

__device__ __forceinline__ float load_p4_util(const float* p4, sz rb, float lam) {
    const float u = tenhou_10d_util(p4[rb], p4[rb + 1U], p4[rb + 3U], lam);
    return isfinite(u) ? u : 0.0F;
}

}  // namespace

// 1 block of 64 threads per decision with tiny static SMEM (~704 B, STACK: 0 on all archs).
// Implements 1-ply fixed-magnet piKL (arXiv:2112.07544 Eq. 5-7, Thm 1) with optional
// per-decision tau, Ganzfried-Sandholm gift-margin relaxation, variance risk penalty,
// and exact D_KL(pi_pikl || pi_prior) diagnostic output.
__global__ void __launch_bounds__(kRerankThreads, 4) v71_pikl_rerank_kernel(
    V71PiklRerankConfig cfg,
    V71PiklRerankViews views
) {
    __shared__ float s_prior[kMaxLegalCandsV71];
    __shared__ float s_util[kMaxLegalCandsV71];
    __shared__ float s_pikl[kMaxLegalCandsV71];
    __shared__ float s_prob[kMaxLegalCandsV71];
    __shared__ u8 s_elig[kMaxLegalCandsV71];
    __shared__ float s_max_val, s_lse_prior, s_ev_prior, s_inv_sum;
    __shared__ int s_best_k;

    const int b = static_cast<int>(blockIdx.x);
    if (b >= cfg.batch) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const u32 off = views.offsets[b];
    const int lc = clamp_lc(static_cast<int>(views.legal_count[b]), off, cfg.cand_cap);
    if (lc <= 0) {
        if (tid == 0) {
            views.chosen_idx_out[b] = 0U;
            if (views.ev_gain_out != nullptr) {
                views.ev_gain_out[b] = 0.0F;
            }
            if (views.kl_out != nullptr) {
                views.kl_out[b] = 0.0F;
            }
        }
        return;
    }

    const float raw_tau = (views.tau_per_dec != nullptr) ? views.tau_per_dec[b] : cfg.tau_pikl;
    const float tau_base = isfinite(raw_tau) ? raw_tau : cfg.tau_pikl;
    float tau_eff = tau_base;
    if (tau_base > kMinTau && views.gift_margin != nullptr && cfg.gift_relax_scale > 0.0F) {
        const float raw_g = views.gift_margin[b];
        const float g = isfinite(raw_g) ? fmaxf(raw_g, 0.0F) : 0.0F;
        tau_eff = fmaxf(cfg.min_tau_floor, tau_base / (1.0F + cfg.gift_relax_scale * g));
    }

    if (tid < lc) {
        const sz idx = static_cast<sz>(off) + static_cast<sz>(tid);
        const float z = views.prior_logits[idx];
        s_prior[tid] = isfinite(z) ? z : kIneligibleLogit;
        const float* q = views.q_1ply_v4 + idx * 4U;
        const float u = tenhou_10d_util(q[0], q[1], q[3], cfg.ppo_lambda, cfg.risk_var_coef);
        s_util[tid] = isfinite(u) ? u : 0.0F;
        s_elig[tid] = (views.cand_mask == nullptr || views.cand_mask[idx] != 0U) ? 1U : 0U;
    }
    __syncthreads();

    if (tid == 0) {
        int elig_cnt = 0;
        for (int k = 0; k < lc; ++k) {
            elig_cnt += static_cast<int>(s_elig[k]);
        }
        if (elig_cnt == 0) {
            for (int k = 0; k < lc; ++k) {
                s_elig[k] = 1U;
            }
            elig_cnt = lc;
        }
        if (cfg.top_k > 0 && cfg.top_k < elig_cnt) {
            for (int pick = 0; pick < cfg.top_k; ++pick) {
                int best = -1;
                float best_z = 0.0F;
                for (int k = 0; k < lc; ++k) {
                    if (s_elig[k] == 1U && (best < 0 || s_prior[k] > best_z)) {
                        best = k;
                        best_z = s_prior[k];
                    }
                }
                if (best >= 0) {
                    s_elig[best] = 2U;
                }
            }
            for (int k = 0; k < lc; ++k) {
                s_elig[k] = (s_elig[k] == 2U) ? 1U : 0U;
            }
        }
        bool have_max = false;
        float max_z = 0.0F;
        for (int k = 0; k < lc; ++k) {
            if (s_elig[k] != 0U && (!have_max || s_prior[k] > max_z)) {
                max_z = s_prior[k];
                have_max = true;
            }
        }
        s_max_val = max_z;
    }
    __syncthreads();
    if (tid < lc) {
        s_prob[tid] = (s_elig[tid] != 0U) ? expf(s_prior[tid] - s_max_val) : 0.0F;
    }
    __syncthreads();
    if (tid == 0) {
        float sum_e = 0.0F, sum_eu = 0.0F;
        for (int k = 0; k < lc; ++k) {
            if (s_elig[k] != 0U) {
                sum_e += s_prob[k];
                sum_eu += s_prob[k] * s_util[k];
            }
        }
        const float safe_se = fmaxf(sum_e, kMinSumExp);
        s_lse_prior = s_max_val + logf(safe_se);
        s_ev_prior = sum_eu / safe_se;
    }
    __syncthreads();
    const bool soft_pikl = (tau_eff > kMinTau);
    if (tid < lc) {
        if (s_elig[tid] == 0U) {
            s_pikl[tid] = kIneligibleLogit;
        } else if (soft_pikl) {
            const float lp_raw = s_prior[tid] - s_lse_prior;
            const float lp = isfinite(lp_raw) ? lp_raw : kIneligibleLogit;
            const float pl = lp + s_util[tid] / tau_eff;
            s_pikl[tid] = isfinite(pl) ? pl : kIneligibleLogit;
        } else {
            s_pikl[tid] = s_util[tid];
        }
    }
    __syncthreads();
    if (tid == 0) {
        int best_k = -1;
        float best_v = 0.0F;
        for (int k = 0; k < lc; ++k) {
            if (s_elig[k] != 0U && (best_k < 0 || s_pikl[k] > best_v)) {
                best_k = k;
                best_v = s_pikl[k];
            }
        }
        s_best_k = (best_k >= 0) ? best_k : 0;
        s_max_val = best_v;
    }
    __syncthreads();
    if (tid < lc) {
        s_prob[tid] = soft_pikl ? ((s_elig[tid] != 0U) ? expf(s_pikl[tid] - s_max_val) : 0.0F)
                                : ((tid == s_best_k) ? 1.0F : 0.0F);
    }
    __syncthreads();

    if (tid == 0) {
        float ev_pikl = s_util[s_best_k], inv_sum = 1.0F;
        if (soft_pikl) {
            float sum_p = 0.0F, sum_pu = 0.0F;
            for (int k = 0; k < lc; ++k) {
                if (s_elig[k] != 0U) {
                    sum_p += s_prob[k];
                    sum_pu += s_prob[k] * s_util[k];
                }
            }
            inv_sum = 1.0F / fmaxf(sum_p, kMinSumExp);
            ev_pikl = sum_pu * inv_sum;
        }
        s_inv_sum = inv_sum;
        views.chosen_idx_out[b] = static_cast<u8>(s_best_k);
        if (views.ev_gain_out != nullptr) {
            views.ev_gain_out[b] = ev_pikl - s_ev_prior;
        }
        if (views.kl_out != nullptr) {
            float kl = 0.0F;
            for (int k = 0; k < lc; ++k) {
                if (s_elig[k] != 0U) {
                    const float pk = s_prob[k] * inv_sum;
                    if (pk > 0.0F) {
                        kl += pk * (logf(fmaxf(pk, kMinLogProb)) - (s_prior[k] - s_lse_prior));
                    }
                }
            }
            views.kl_out[b] = isfinite(kl) ? fmaxf(0.0F, kl) : 0.0F;
        }
    }
    __syncthreads();

    if (tid < lc) {
        const sz idx = static_cast<sz>(off) + static_cast<sz>(tid);
        if (views.pikl_logits_out != nullptr) {
            views.pikl_logits_out[idx] = s_pikl[tid];
        }
        if (views.pikl_probs_out != nullptr) {
            views.pikl_probs_out[idx] = s_prob[tid] * s_inv_sum;
        }
    }
}

// Exact MahCu All-Last (Oorasu) pMCPA operator aligned with mahcu/{state,round,rules}.hpp:
// models Chokugeki vs Side-Ron vs Tsumo 4-seat transfers, non-identity init_wind Kamicha
// tie-breaking, exact is_game_end (target_score=30000, West 1..4, tobi, auto agariyame),
// kyotaku Ron/Tsumo vs Ryukyoku asymmetry, Sashikomi, Minogashi, and Keiten.
__global__ void __launch_bounds__(kRerankThreads, 4) v71_all_last_pmcpa_kernel(
    V71AllLastPmcpaConfig cfg,
    V71AllLastPmcpaViews views
) {
    __shared__ float s_prior[kMaxLegalCandsV71];
    __shared__ float s_util[kMaxLegalCandsV71];
    __shared__ float s_logit[kMaxLegalCandsV71];
    __shared__ float s_exp[kMaxLegalCandsV71];
    __shared__ float s_max_prior, s_lse_prior;

    const int b = static_cast<int>(blockIdx.x);
    if (b >= cfg.batch) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const u32 off = views.offsets[b];
    const int lc = clamp_lc(static_cast<int>(views.legal_count[b]), off, cfg.cand_cap);
    if (lc <= 0) {
        if (tid == 0) {
            views.chosen_idx_out[b] = 0U;
        }
        return;
    }
    const sz sb = static_cast<sz>(b) * 4U;
    const std::int32_t* sp = views.scores4 + sb;
    const Scores4 base_s{i64{sp[0]}, i64{sp[1]}, i64{sp[2]}, i64{sp[3]}};
    Winds4 winds{0, 1, 2, 3};
    if (views.init_wind4 != nullptr) {
        const u8* wp = views.init_wind4 + sb;
        winds = {int{wp[0]}, int{wp[1]}, int{wp[2]}, int{wp[3]}};
    }
    const int seat = (views.seat[b] < 4U) ? int{views.seat[b]} : 0;
    const int dlr = (views.dealer != nullptr && views.dealer[b] < 4U) ? int{views.dealer[b]} : 3;
    const int rnd = (views.round_num != nullptr) ? int{views.round_num[b]} : cfg.round_limit;
    const i64 kyo_pts = (views.kyotaku != nullptr) ? (i64{views.kyotaku[b]} * 1000) : 0;
    const i64 honba_n = (views.honba != nullptr) ? i64{views.honba[b]} : 0;
    const bool oorasu_mode = (views.dealer != nullptr) || (views.round_num != nullptr) ||
        (views.cont_p4 != nullptr) || (views.win_kind != nullptr) ||
        (views.deal_in_winner_seat != nullptr) || (views.ryukyoku_tenpai_mask != nullptr);
    const bool use_prior = (cfg.tau_al > kMinTau) && (views.prior_logits != nullptr);

    if (tid < lc) {
        const sz idx = static_cast<sz>(off) + static_cast<sz>(tid);
        const float raw_pw = views.win_prob[idx], raw_pd = views.deal_in_prob[idx];
        const float p_win = isfinite(raw_pw) ? fminf(fmaxf(raw_pw, 0.0F), 1.0F) : 0.0F;
        const float p_di = isfinite(raw_pd) ? fminf(fmaxf(raw_pd, 0.0F), 1.0F - p_win) : 0.0F;
        const float p_ryu = fmaxf(0.0F, 1.0F - p_win - p_di);
        const sz rb = idx * 4U;
        const float u_ryu_base = load_p4_util(views.ryukyoku_p4, rb, cfg.ppo_lambda);
        const float u_cont = (views.cont_p4 != nullptr)
            ? load_p4_util(views.cont_p4, rb, cfg.ppo_lambda)
            : u_ryu_base;

        // Win branch (SelfOnly / Ron Chokugeki-or-Side / Tsumo split).
        const u8 wk = (views.win_kind != nullptr) ? views.win_kind[idx] : kAllLastWinSelfOnly;
        const int w_tgt =
            (views.win_target_seat != nullptr) ? int{views.win_target_seat[idx]} : kNoSeat;
        const Scores4 s_win = apply_win_transfer(
            base_s,
            {seat, dlr, w_tgt, wk, i64{views.win_delta_pts[idx]}, honba_n, kyo_pts}
        );
        const bool win_ends =
            (!oorasu_mode) || oorasu_is_game_end(cfg, s_win, winds, rnd, dlr, seat == dlr);
        const float u_win = win_ends
            ? tenhou_10d_rank_util(rank_of_seat(s_win, winds, seat), cfg.ppo_lambda)
            : u_cont;

        // Deal-in branch (supports Sashikomi & recipient overtake).
        Scores4 s_di = base_s;
        const i64 dd = i64{views.deal_in_delta_pts[idx]};
        const int di_w =
            (views.deal_in_winner_seat != nullptr) ? int{views.deal_in_winner_seat[idx]} : kNoSeat;
        bool di_dlr_cont = false;
        if (di_w < 4 && di_w != seat) {
            const i64 pay = ((dd < 0) ? -dd : dd) + 300 * honba_n;
            add_seat(s_di, seat, -pay);
            add_seat(s_di, di_w, pay + kyo_pts);
            di_dlr_cont = (di_w == dlr);
        } else {
            add_seat(s_di, seat, dd);
        }
        const bool di_ends =
            (!oorasu_mode) || oorasu_is_game_end(cfg, s_di, winds, rnd, dlr, di_dlr_cont);
        const float u_di = di_ends
            ? tenhou_10d_rank_util(rank_of_seat(s_di, winds, seat), cfg.ppo_lambda)
            : u_cont;

        // Ryukyoku branch (exact Keiten noten; uncollected kyotaku excluded pre-end).
        float u_ryu = u_ryu_base;
        if (views.ryukyoku_tenpai_mask != nullptr && views.ryukyoku_tenpai_mask[idx] < 16U) {
            const unsigned int mask = static_cast<unsigned int>(views.ryukyoku_tenpai_mask[idx]);
            const Scores4 s_ryu = apply_noten_transfer(base_s, mask);
            const bool dlr_ten = ((mask >> static_cast<unsigned int>(dlr)) & 1U) != 0U;
            u_ryu = oorasu_is_game_end(cfg, s_ryu, winds, rnd, dlr, dlr_ten)
                ? tenhou_10d_rank_util(rank_of_seat(s_ryu, winds, seat), cfg.ppo_lambda)
                : u_cont;
        }
        s_util[tid] = p_win * u_win + p_di * u_di + p_ryu * u_ryu;
        if (use_prior) {
            const float z = views.prior_logits[idx];
            s_prior[tid] = isfinite(z) ? z : kIneligibleLogit;
        }
    }
    __syncthreads();

    if (use_prior) {
        if (tid == 0) {
            float max_z = s_prior[0];
            for (int k = 1; k < lc; ++k) {
                max_z = (s_prior[k] > max_z) ? s_prior[k] : max_z;
            }
            s_max_prior = max_z;
        }
        __syncthreads();
        if (tid < lc) {
            s_exp[tid] = expf(s_prior[tid] - s_max_prior);
        }
        __syncthreads();
        if (tid == 0) {
            float sum_e = 0.0F;
            for (int k = 0; k < lc; ++k) {
                sum_e += s_exp[k];
            }
            s_lse_prior = s_max_prior + logf(fmaxf(sum_e, kMinSumExp));
        }
        __syncthreads();
        if (tid < lc) {
            const float lp_raw = s_prior[tid] - s_lse_prior;
            const float lp = isfinite(lp_raw) ? lp_raw : kIneligibleLogit;
            const float lg = lp + s_util[tid] / cfg.tau_al;
            s_logit[tid] = isfinite(lg) ? lg : kIneligibleLogit;
        }
    } else if (tid < lc) {
        s_logit[tid] = s_util[tid];
    }
    __syncthreads();

    if (tid < lc) {
        const sz idx = static_cast<sz>(off) + static_cast<sz>(tid);
        if (views.pmcpa_util_out != nullptr) {
            views.pmcpa_util_out[idx] = s_util[tid];
        }
        if (views.pmcpa_logits_out != nullptr) {
            views.pmcpa_logits_out[idx] = s_logit[tid];
        }
    }
    if (tid == 0) {
        int best_k = 0;
        float best_v = s_logit[0];
        for (int k = 1; k < lc; ++k) {
            if (s_logit[k] > best_v) {
                best_v = s_logit[k];
                best_k = k;
            }
        }
        views.chosen_idx_out[b] = static_cast<u8>(best_k);
    }
}

void launch_v71_pikl_rerank(
    const V71PiklRerankConfig& cfg,
    const V71PiklRerankViews& views,
    cudaStream_t stream
) {
    if (cfg.batch <= 0 || cfg.cand_cap <= 0 || views.prior_logits == nullptr ||
        views.q_1ply_v4 == nullptr || views.offsets == nullptr || views.legal_count == nullptr ||
        views.chosen_idx_out == nullptr) {
        return;
    }
    if (hydra3::query_device_profile().arch_tier == hydra3::GpuArchTier::HopperH100 &&
        try_launch_v71_pikl_rerank_h100(cfg, views, stream)) {
        return;
    }
    const auto grid = static_cast<unsigned int>(cfg.batch);
    v71_pikl_rerank_kernel<<<grid, kRerankThreads, 0U, stream>>>(cfg, views);
}

void launch_v71_all_last_pmcpa(
    const V71AllLastPmcpaConfig& cfg,
    const V71AllLastPmcpaViews& views,
    cudaStream_t stream
) {
    if (cfg.batch <= 0 || cfg.cand_cap <= 0 || views.scores4 == nullptr || views.seat == nullptr ||
        views.offsets == nullptr || views.legal_count == nullptr || views.win_prob == nullptr ||
        views.win_delta_pts == nullptr || views.deal_in_prob == nullptr ||
        views.deal_in_delta_pts == nullptr || views.ryukyoku_p4 == nullptr ||
        views.chosen_idx_out == nullptr) {
        return;
    }
    if (hydra3::query_device_profile().arch_tier == hydra3::GpuArchTier::HopperH100 &&
        try_launch_v71_all_last_pmcpa_h100(cfg, views, stream)) {
        return;
    }
    const auto grid = static_cast<unsigned int>(cfg.batch);
    v71_all_last_pmcpa_kernel<<<grid, kRerankThreads, 0U, stream>>>(cfg, views);
}

void launch_v71_belief_bregman_project(
    const hydra3::kernels::v8::Cd1BregmanConfig& cfg,
    const hydra3::kernels::v8::Cd1FwdViews& views,
    cudaStream_t stream
) {
    hydra3::kernels::v8::launch_v8_cd1_bregman_dykstra_4x37_fwd(cfg, views, stream);
}

}  // namespace hydra3::v71::kernels
