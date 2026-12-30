#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "detail/v71_vec4_common.cuh"
#include "hydra3/v71/arch/h100_phase5.cuh"
#include "v71/arch/h100/detail/h100_vec_helpers.cuh"
#include "v71/common/oorasu_math.cuh"

namespace hydra3::v71::kernels {

namespace {

using detail::warp_sum_f32;
using h100_vec::is_al;
using h100_vec::warp_max_f32;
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
using oorasu_detail::u8;
using oorasu_detail::Winds4;

constexpr unsigned int kFullMask = 0xFFFFFFFFU;
constexpr int kRerankThreads = 64;
constexpr float kIneligibleLogit = -1.0e9F;
constexpr float kMinTau = 1.0e-6F;
constexpr float kMinSumExp = 1.0e-30F;
constexpr float kMinLogProb = 1.0e-20F;
constexpr int kNoSeat = static_cast<int>(kAllLastNoSeat);

static_assert(kRerankThreads >= kMaxLegalCandsV71);

inline void check_h100_cuda(cudaError_t err, const char* tag) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(tag) + ": " + cudaGetErrorString(err));
    }
}

struct ValIdx {
    float v;
    int i;
};

__device__ __forceinline__ ValIdx better_vi(ValIdx a, ValIdx b) noexcept {
    if (b.i < 0) {
        return a;
    }
    if (a.i < 0) {
        return b;
    }
    return (b.v > a.v || (b.v == a.v && b.i < a.i)) ? b : a;
}

__device__ __forceinline__ ValIdx warp_argmax_f32(float v, int idx) noexcept {
    ValIdx cur{v, idx};
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(kFullMask, cur.v, off);
        const int oi = __shfl_xor_sync(kFullMask, cur.i, off);
        cur = better_vi(cur, {ov, oi});
    }
    return cur;
}

// 2-warp (64-thread) parallel reductions over SMEM scratch (zero tid==0 serial loops).
struct Warp2RedSmem {
    float v[2];
    int i[2];
};

__device__ __forceinline__ float block64_sum(float x, int warp, int lane, Warp2RedSmem& sm) {
    const float ws = warp_sum_f32(x);
    if (lane == 0) {
        sm.v[warp] = ws;
    }
    __syncthreads();
    const float out = sm.v[0] + sm.v[1];
    __syncthreads();
    return out;
}

__device__ __forceinline__ float block64_max(float x, int warp, int lane, Warp2RedSmem& sm) {
    const float wm = warp_max_f32(x);
    if (lane == 0) {
        sm.v[warp] = wm;
    }
    __syncthreads();
    const float out = fmaxf(sm.v[0], sm.v[1]);
    __syncthreads();
    return out;
}

__device__ __forceinline__ ValIdx
block64_argmax(float v, int idx, int warp, int lane, Warp2RedSmem& sm) {
    const ValIdx w = warp_argmax_f32(v, idx);
    if (lane == 0) {
        sm.v[warp] = w.v;
        sm.i[warp] = w.i;
    }
    __syncthreads();
    const ValIdx out = better_vi({sm.v[0], sm.i[0]}, {sm.v[1], sm.i[1]});
    __syncthreads();
    return out;
}

__device__ __forceinline__ float load_p4_util(const float* p4, sz rb, float lam) noexcept {
    const float4 q = *reinterpret_cast<const float4*>(p4 + rb);
    const float u = tenhou_10d_util(q.x, q.y, q.w, lam);
    return isfinite(u) ? u : 0.0F;
}

// 1. Hopper Warp-Parallel 1-Ply piKL Reranker (zero serial tid==0 loops)
__global__ void __launch_bounds__(kRerankThreads, 8) v71_pikl_rerank_h100_kernel(
    V71PiklRerankConfig cfg,
    V71PiklRerankViews views
) {
    __shared__ Warp2RedSmem red;
    const int b = static_cast<int>(blockIdx.x);
    if (b >= cfg.batch) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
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

    const bool active = (tid < lc);
    float my_prior = kIneligibleLogit;
    float my_util = 0.0F;
    u8 my_elig = 0U;
    if (active) {
        const sz idx = static_cast<sz>(off) + static_cast<sz>(tid);
        const float z = __ldg(views.prior_logits + idx);
        my_prior = isfinite(z) ? z : kIneligibleLogit;
        const float* q = views.q_1ply_v4 + idx * 4U;
        const float u = tenhou_10d_util(q[0], q[1], q[3], cfg.ppo_lambda, cfg.risk_var_coef);
        my_util = isfinite(u) ? u : 0.0F;
        my_elig = (views.cand_mask == nullptr || views.cand_mask[idx] != 0U) ? 1U : 0U;
    }

    // Parallel eligible count via __ballot_sync.
    const int w_elig = __popc(__ballot_sync(kFullMask, active && my_elig != 0U));
    if (lane == 0) {
        red.i[warp] = w_elig;
    }
    __syncthreads();
    int elig_cnt = red.i[0] + red.i[1];
    __syncthreads();
    if (elig_cnt == 0) {
        my_elig = active ? 1U : 0U;
        elig_cnt = lc;
    }
    if (cfg.top_k > 0 && cfg.top_k < elig_cnt) {
        u8 picked = 0U;
        for (int pick = 0; pick < cfg.top_k; ++pick) {
            const bool cand = (my_elig != 0U) && (picked == 0U);
            const ValIdx best =
                block64_argmax(cand ? my_prior : -INFINITY, cand ? tid : -1, warp, lane, red);
            if (best.i == tid) {
                picked = 1U;
            }
        }
        my_elig = picked;
    }

    const float max_z = block64_max((my_elig != 0U) ? my_prior : -INFINITY, warp, lane, red);
    const float prior_e = (my_elig != 0U) ? expf(my_prior - max_z) : 0.0F;
    const float sum_e = block64_sum(prior_e, warp, lane, red);
    const float sum_eu = block64_sum(prior_e * my_util, warp, lane, red);
    const float safe_se = fmaxf(sum_e, kMinSumExp);
    const float lse_prior = max_z + logf(safe_se);
    const float ev_prior = sum_eu / safe_se;

    const bool soft_pikl = (tau_eff > kMinTau);
    float my_pikl = kIneligibleLogit;
    if (active && my_elig != 0U) {
        if (soft_pikl) {
            const float lp_raw = my_prior - lse_prior;
            const float lp = isfinite(lp_raw) ? lp_raw : kIneligibleLogit;
            const float pl = lp + my_util / tau_eff;
            my_pikl = isfinite(pl) ? pl : kIneligibleLogit;
        } else {
            my_pikl = my_util;
        }
    }

    const ValIdx best = block64_argmax(
        (my_elig != 0U) ? my_pikl : -INFINITY,
        (my_elig != 0U) ? tid : -1,
        warp,
        lane,
        red
    );
    const int best_k = (best.i >= 0) ? best.i : 0;
    const float max_pikl = best.v;

    const float unnorm_p = soft_pikl ? ((my_elig != 0U) ? expf(my_pikl - max_pikl) : 0.0F)
                                     : ((tid == best_k) ? 1.0F : 0.0F);
    float inv_sum = 1.0F;
    float ev_pikl = 0.0F;
    if (soft_pikl) {
        const float sum_p = block64_sum(unnorm_p, warp, lane, red);
        const float sum_pu = block64_sum(unnorm_p * my_util, warp, lane, red);
        inv_sum = 1.0F / fmaxf(sum_p, kMinSumExp);
        ev_pikl = sum_pu * inv_sum;
    } else {
        ev_pikl = block64_sum((tid == best_k) ? my_util : 0.0F, warp, lane, red);
    }

    const float pk = unnorm_p * inv_sum;
    float kl_tot = 0.0F;
    if (views.kl_out != nullptr) {
        const float term = (my_elig != 0U && pk > 0.0F)
            ? (pk * (logf(fmaxf(pk, kMinLogProb)) - (my_prior - lse_prior)))
            : 0.0F;
        kl_tot = block64_sum(term, warp, lane, red);
    }

    if (tid == 0) {
        views.chosen_idx_out[b] = static_cast<u8>(best_k);
        if (views.ev_gain_out != nullptr) {
            views.ev_gain_out[b] = ev_pikl - ev_prior;
        }
        if (views.kl_out != nullptr) {
            views.kl_out[b] = isfinite(kl_tot) ? fmaxf(0.0F, kl_tot) : 0.0F;
        }
    }
    if (active) {
        const sz idx = static_cast<sz>(off) + static_cast<sz>(tid);
        if (views.pikl_logits_out != nullptr) {
            views.pikl_logits_out[idx] = my_pikl;
        }
        if (views.pikl_probs_out != nullptr) {
            views.pikl_probs_out[idx] = pk;
        }
    }
}

// 2. Hopper Warp-Parallel Exact MahCu All-Last (Oorasu) pMCPA Operator
__global__ void __launch_bounds__(kRerankThreads, 8) v71_all_last_pmcpa_h100_kernel(
    V71AllLastPmcpaConfig cfg,
    V71AllLastPmcpaViews views
) {
    __shared__ Warp2RedSmem red;
    const int b = static_cast<int>(blockIdx.x);
    if (b >= cfg.batch) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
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

    const bool active = (tid < lc);
    float my_util = 0.0F;
    float my_prior = kIneligibleLogit;
    if (active) {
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

        float u_ryu = u_ryu_base;
        if (views.ryukyoku_tenpai_mask != nullptr && views.ryukyoku_tenpai_mask[idx] < 16U) {
            const unsigned int mask = static_cast<unsigned int>(views.ryukyoku_tenpai_mask[idx]);
            const Scores4 s_ryu = apply_noten_transfer(base_s, mask);
            const bool dlr_ten = ((mask >> static_cast<unsigned int>(dlr)) & 1U) != 0U;
            u_ryu = oorasu_is_game_end(cfg, s_ryu, winds, rnd, dlr, dlr_ten)
                ? tenhou_10d_rank_util(rank_of_seat(s_ryu, winds, seat), cfg.ppo_lambda)
                : u_cont;
        }
        my_util = p_win * u_win + p_di * u_di + p_ryu * u_ryu;
        if (use_prior) {
            const float z = __ldg(views.prior_logits + idx);
            my_prior = isfinite(z) ? z : kIneligibleLogit;
        }
    }

    float my_logit = my_util;
    if (use_prior) {
        const float max_p = block64_max(active ? my_prior : -INFINITY, warp, lane, red);
        const float e_p = active ? expf(my_prior - max_p) : 0.0F;
        const float sum_e = block64_sum(e_p, warp, lane, red);
        const float lse_p = max_p + logf(fmaxf(sum_e, kMinSumExp));
        if (active) {
            const float lp_raw = my_prior - lse_p;
            const float lp = isfinite(lp_raw) ? lp_raw : kIneligibleLogit;
            const float lg = lp + my_util / cfg.tau_al;
            my_logit = isfinite(lg) ? lg : kIneligibleLogit;
        }
    }

    if (active) {
        const sz idx = static_cast<sz>(off) + static_cast<sz>(tid);
        if (views.pmcpa_util_out != nullptr) {
            views.pmcpa_util_out[idx] = my_util;
        }
        if (views.pmcpa_logits_out != nullptr) {
            views.pmcpa_logits_out[idx] = my_logit;
        }
    }
    const ValIdx best =
        block64_argmax(active ? my_logit : -INFINITY, active ? tid : -1, warp, lane, red);
    if (tid == 0) {
        views.chosen_idx_out[b] = static_cast<u8>((best.i >= 0) ? best.i : 0);
    }
}

}  // namespace

bool try_launch_v71_pikl_rerank_h100(
    const V71PiklRerankConfig& cfg,
    const V71PiklRerankViews& views,
    cudaStream_t stream
) {
    if (cfg.batch <= 0 || cfg.cand_cap <= 0 || views.prior_logits == nullptr ||
        views.q_1ply_v4 == nullptr || views.offsets == nullptr || views.legal_count == nullptr ||
        views.chosen_idx_out == nullptr) {
        return false;
    }
    v71_pikl_rerank_h100_kernel<<<
        static_cast<unsigned int>(cfg.batch),
        kRerankThreads,
        0U,
        stream>>>(cfg, views);
    check_h100_cuda(cudaGetLastError(), "v71_pikl_rerank_h100");
    return true;
}

bool try_launch_v71_all_last_pmcpa_h100(
    const V71AllLastPmcpaConfig& cfg,
    const V71AllLastPmcpaViews& views,
    cudaStream_t stream
) {
    if (cfg.batch <= 0 || cfg.cand_cap <= 0 || views.scores4 == nullptr || views.seat == nullptr ||
        views.offsets == nullptr || views.legal_count == nullptr || views.win_prob == nullptr ||
        views.win_delta_pts == nullptr || views.deal_in_prob == nullptr ||
        views.deal_in_delta_pts == nullptr || views.ryukyoku_p4 == nullptr ||
        views.chosen_idx_out == nullptr || !is_al(views.ryukyoku_p4, 15U) ||
        !is_al(views.cont_p4, 15U)) {
        return false;
    }
    v71_all_last_pmcpa_h100_kernel<<<
        static_cast<unsigned int>(cfg.batch),
        kRerankThreads,
        0U,
        stream>>>(cfg, views);
    check_h100_cuda(cudaGetLastError(), "v71_all_last_pmcpa_h100");
    return true;
}

}  // namespace hydra3::v71::kernels
