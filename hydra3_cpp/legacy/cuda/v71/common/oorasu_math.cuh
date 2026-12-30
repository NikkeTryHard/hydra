#pragma once

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "hydra3/v71/phase5.hpp"

namespace hydra3::v71::kernels::oorasu_detail {

using i64 = std::int64_t;
using u8 = std::uint8_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using sz = std::size_t;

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

// Exact mahcu::rank_order comparator (mahcu/include/mahcu/state.hpp:205-207):
// descending score, exact ties broken by smaller init_wind (0=East < 1 < 2 < 3).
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

// Exact mahcu::is_game_end predicate (mahcu/include/mahcu/round.hpp:147-173).
// Scalar-only registers guarantee STACK: 0 across sm_80/sm_90a/sm_120/sm_120a.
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

}  // namespace hydra3::v71::kernels::oorasu_detail
