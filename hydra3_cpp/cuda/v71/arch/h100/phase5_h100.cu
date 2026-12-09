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

using i64 = std::int64_t;
using u8 = std::uint8_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using sz = std::size_t;
using detail::dot4_f32;
using detail::warp_sum_f32;
using h100_vec::is_al;
using h100_vec::warp_max_f32;

constexpr unsigned int kFullMask = 0xFFFFFFFFU;
constexpr int kRerankThreads = 64;
constexpr int kQHeadFwdThreads = 64;
constexpr int kQHeadBwdThreads = 128;
constexpr int kActDim16 = 16;
constexpr float kDescScale = 1.0F / 32.0F;
constexpr float kMinHuberDelta = 1.0e-6F;
constexpr float kIneligibleLogit = -1.0e9F;
constexpr float kMinTau = 1.0e-6F;
constexpr float kMinSumExp = 1.0e-30F;
constexpr float kMinLogProb = 1.0e-20F;
constexpr int kNoSeat = static_cast<int>(kAllLastNoSeat);

static_assert(kRerankThreads >= kMaxLegalCandsV71);

struct ValIdx {
    float v;
    int i;
};

struct F4 {
    float v0, v1, v2, v3;
};

struct Softmax4 {
    float lse;
    F4 p;
};

struct Scores4 {
    i64 s0, s1, s2, s3;
};

struct Winds4 {
    int w0, w1, w2, w3;
};

struct WinXfer {
    int seat, dlr, tgt;
    u8 wk;
    i64 wd, honba_n, kyo_pts;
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

__device__ __forceinline__ int clamp_lc(int lc_raw, u32 off, int cand_cap) noexcept {
    if (lc_raw <= 0 || cand_cap <= 0 || static_cast<u64>(off) >= static_cast<u64>(cand_cap)) {
        return 0;
    }
    const int capped = (lc_raw < kMaxLegalCandsV71) ? lc_raw : kMaxLegalCandsV71;
    const u64 avail = static_cast<u64>(cand_cap) - static_cast<u64>(off);
    return (static_cast<u64>(capped) > avail) ? static_cast<int>(avail) : capped;
}

__device__ __forceinline__ float tenhou_10d_util(
    float p0,
    float p1,
    float p3,
    float lam,
    float risk_var_coef = 0.0F
) noexcept {
    const float u3 = -15.0F * lam;
    const float u = 90.0F * p0 + 45.0F * p1 + u3 * p3;
    if (risk_var_coef <= 0.0F) {
        return u;
    }
    const float eu2 = p0 * 8100.0F + p1 * 2025.0F + p3 * (u3 * u3);
    return u - risk_var_coef * fmaxf(0.0F, eu2 - u * u);
}

__device__ __forceinline__ float tenhou_10d_rank_util(int rank0, float lam) noexcept {
    return (rank0 == 0) ? 90.0F : ((rank0 == 1) ? 45.0F : ((rank0 == 2) ? 0.0F : (-15.0F * lam)));
}

__device__ __forceinline__ void add_seat(Scores4& s, int seat, i64 delta) noexcept {
    s.s0 += (seat == 0) ? delta : 0;
    s.s1 += (seat == 1) ? delta : 0;
    s.s2 += (seat == 2) ? delta : 0;
    s.s3 += (seat == 3) ? delta : 0;
}

__device__ __forceinline__ bool beats_kamicha(i64 sa, int wa, i64 sb, int wb) noexcept {
    return (sa > sb) || (sa == sb && wa < wb);
}

__device__ __forceinline__ int rank_of_seat(const Scores4& s, Winds4 w, int seat) noexcept {
    const i64 ms = (seat == 0) ? s.s0 : ((seat == 1) ? s.s1 : ((seat == 2) ? s.s2 : s.s3));
    const int mw = (seat == 0) ? w.w0 : ((seat == 1) ? w.w1 : ((seat == 2) ? w.w2 : w.w3));
    return static_cast<int>(seat != 0 && beats_kamicha(s.s0, w.w0, ms, mw)) +
        static_cast<int>(seat != 1 && beats_kamicha(s.s1, w.w1, ms, mw)) +
        static_cast<int>(seat != 2 && beats_kamicha(s.s2, w.w2, ms, mw)) +
        static_cast<int>(seat != 3 && beats_kamicha(s.s3, w.w3, ms, mw));
}

__device__ __forceinline__ int first_place_seat(const Scores4& s, Winds4 w) noexcept {
    int p = 0, bw = w.w0;
    i64 bs = s.s0;
    if (beats_kamicha(s.s1, w.w1, bs, bw)) {
        p = 1;
        bs = s.s1;
        bw = w.w1;
    }
    if (beats_kamicha(s.s2, w.w2, bs, bw)) {
        p = 2;
        bs = s.s2;
        bw = w.w2;
    }
    return beats_kamicha(s.s3, w.w3, bs, bw) ? 3 : p;
}

__device__ __forceinline__ bool oorasu_is_game_end(
    const V71AllLastPmcpaConfig& cfg,
    const Scores4& s,
    Winds4 w,
    int rnd,
    int dlr,
    bool dealer_continues
) noexcept {
    const bool tobi = cfg.enable_tobi && ((s.s0 < 0) || (s.s1 < 0) || (s.s2 < 0) || (s.s3 < 0));
    const i64 b01 = (s.s0 > s.s1) ? s.s0 : s.s1;
    const i64 b23 = (s.s2 > s.s3) ? s.s2 : s.s3;
    const i64 best = (b01 > b23) ? b01 : b23;
    const bool final_r = (rnd >= cfg.round_limit);
    const bool last_ex = (rnd >= cfg.round_limit + cfg.sudden_death_rounds);
    const bool deal_pass =
        (!dealer_continues) || (cfg.enable_agariyame && first_place_seat(s, w) == dlr);
    const bool west_end = cfg.enable_west_round
        ? ((last_ex && !dealer_continues) ||
           (final_r && deal_pass && best >= static_cast<i64>(cfg.target_score)))
        : (final_r && deal_pass);
    return tobi || west_end;
}

__device__ __forceinline__ float load_p4_util(const float* p4, sz rb, float lam) noexcept {
    const float4 q = *reinterpret_cast<const float4*>(p4 + rb);
    const float u = tenhou_10d_util(q.x, q.y, q.w, lam);
    return isfinite(u) ? u : 0.0F;
}

__device__ __forceinline__ Scores4 apply_win_transfer(Scores4 s, const WinXfer& x) noexcept {
    if (x.wk == kAllLastWinRon) {
        const i64 pay = x.wd + 300 * x.honba_n;
        add_seat(s, x.seat, pay + x.kyo_pts);
        if (x.tgt < 4 && x.tgt != x.seat) {
            add_seat(s, x.tgt, -pay);
        }
    } else if (x.wk == kAllLastWinTsumo) {
        const i64 basic = (x.wd > 0) ? x.wd : 0;
        const i64 ko_pay = ((basic + 99) / 100) * 100;
        const i64 oya_pay = ((2 * basic + 99) / 100) * 100;
        if (x.seat == x.dlr) {
            const i64 each = oya_pay + 100 * x.honba_n;
            s = {s.s0 - each, s.s1 - each, s.s2 - each, s.s3 - each};
            add_seat(s, x.seat, each + 3 * oya_pay + 300 * x.honba_n + x.kyo_pts);
        } else {
            const i64 k_out = ko_pay + 100 * x.honba_n;
            const i64 o_out = oya_pay + 100 * x.honba_n;
            s = {s.s0 - k_out, s.s1 - k_out, s.s2 - k_out, s.s3 - k_out};
            add_seat(s, x.dlr, k_out - o_out);
            add_seat(s, x.seat, k_out + 2 * ko_pay + oya_pay + 300 * x.honba_n + x.kyo_pts);
        }
    } else {
        add_seat(s, x.seat, x.wd);
    }
    return s;
}

__device__ __forceinline__ Scores4 apply_noten_transfer(Scores4 s, unsigned int mask) noexcept {
    const int n_ten = static_cast<int>(__popc(mask & 0xFU));
    if (n_ten >= 1 && n_ten <= 3) {
        const i64 gain = 3000 / n_ten;
        const i64 loss = 3000 / (4 - n_ten);
        s.s0 += (((mask >> 0U) & 1U) != 0U) ? gain : -loss;
        s.s1 += (((mask >> 1U) & 1U) != 0U) ? gain : -loss;
        s.s2 += (((mask >> 2U) & 1U) != 0U) ? gain : -loss;
        s.s3 += (((mask >> 3U) & 1U) != 0U) ? gain : -loss;
    }
    return s;
}

// ============================================================================
// 1. Hopper Warp-Parallel 1-Ply piKL Reranker (zero serial tid==0 loops)
// ============================================================================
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

// ============================================================================
// 2. Hopper Warp-Parallel Exact MahCu All-Last (Oorasu) pMCPA Operator
// ============================================================================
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

// ============================================================================
// 3. Hopper Vectorized VRPO Bilinear Q-Head Forward & Persistent SMEM Backward
// ============================================================================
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
    return true;
}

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
