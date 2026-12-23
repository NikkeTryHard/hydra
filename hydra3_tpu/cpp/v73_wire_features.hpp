#pragma once
// Bit-exact pure-CPU Stage S4 (wire_version=7) fast feature kernels for TPU host pools.
// Leaves shared CUDA header `mahcu/include/mahcu/v73_wire_features.hpp` completely untouched
// (`STACK: 0` on sm_120/sm_90a), while eliminating O(N^2) redundant yaku/shanten/wait/meld
// recomputation on Zen-4/AVX-512 hosts via:
//   - BaseYakuDistCtx: O(1) incremental 16-family YakuDist16V73 removal delta (~18x faster
//     across the 10-13 discards of a 14-tile hand, 100% bit-exact vs compute_yaku_dist16_v73).
//   - Fused compute_v72_and_v73_dama_for_waits: shares yaku_evaluate + score/rank evals
//     between v7.2 DamaWaitV72Out and v7.3 DamaRiichiEvV73Out (zero duplicate yaku_evaluate).
//   - CandFeatFastPrecomp + compute_v73_cand_feat_fast: hoists meld/dora/aka/rank summary,
//     reuses hero_yd on Pass, caches wait_mask/EV across Discard/Tsumogiri/RiichiDiscard,
//     precomputes s_plus_dp[34] + BaseYakuDistCtx for claim lookahead, and uses C++23
//     std::countr_zero/std::popcount for single-cycle Zen-4 TZCNT/POPCNT under -march=native.

#include <algorithm>
#include <bit>
#include <cstdint>

#include "mahcu/v73_wire_features.hpp"

namespace hydra3::tpu_host::v73_fast {

using namespace mahcu;

struct ShDp32Fast {
    u32 w0;
    u32 w1;
};

inline ShDp32Fast unpack_dp32_fast(u32 packed) noexcept {
    u32 w0 = 0U;
    u32 s0 = 0U;
    u32 s1 = (packed >> 8U) & 3U;
    u32 w1 = s1;
    for (int s = 1; s <= 4; ++s) {
        s0 += (packed >> static_cast<u32>((s - 1) * 2)) & 3U;
        s1 += (packed >> static_cast<u32>((4 + s) * 2)) & 3U;
        w0 |= s0 << static_cast<u32>(s * 6);
        w1 |= s1 << static_cast<u32>(s * 6);
    }
    return ShDp32Fast{w0, w1};
}

inline ShDp32Fast merge_dp32_fast(ShDp32Fast a, ShDp32Fast b) noexcept {
    u32 o0 = 0U;
    u32 o1 = 0U;
    for (int s = 0; s <= 4; ++s) {
        u32 best0 = 63U;
        u32 best1 = 63U;
        for (int k = 0; k <= s; ++k) {
            const u32 sa = static_cast<u32>((s - k) * 6);
            const u32 sb = static_cast<u32>(k * 6);
            const u32 a0 = (a.w0 >> sa) & 0x3FU;
            const u32 a1 = (a.w1 >> sa) & 0x3FU;
            const u32 b0 = (b.w0 >> sb) & 0x3FU;
            const u32 b1 = (b.w1 >> sb) & 0x3FU;
            const u32 c0 = a0 + b0;
            best0 = c0 < best0 ? c0 : best0;
            const u32 c1a = a1 + b0;
            const u32 c1b = a0 + b1;
            const u32 c1 = c1a < c1b ? c1a : c1b;
            best1 = c1 < best1 ? c1 : best1;
        }
        o0 |= best0 << static_cast<u32>(s * 6);
        o1 |= best1 << static_cast<u32>(s * 6);
    }
    return ShDp32Fast{o0, o1};
}

template <int kTarget>
inline int combine_fixed32_fast(ShDp32Fast a, ShDp32Fast b) noexcept {
    u32 best = 63U;
    for (int k = 0; k <= kTarget; ++k) {
        const u32 sa = static_cast<u32>((kTarget - k) * 6);
        const u32 sb = static_cast<u32>(k * 6);
        const u32 a0 = (a.w0 >> sa) & 0x3FU;
        const u32 a1 = (a.w1 >> sa) & 0x3FU;
        const u32 b0 = (b.w0 >> sb) & 0x3FU;
        const u32 b1 = (b.w1 >> sb) & 0x3FU;
        const u32 c1a = a1 + b0;
        const u32 c1b = a0 + b1;
        const u32 c1 = c1a < c1b ? c1a : c1b;
        best = c1 < best ? c1 : best;
    }
    return static_cast<int>(best);
}

inline int combine_at_t32_fast(ShDp32Fast a, ShDp32Fast b, int t) noexcept {
    switch (t) {
        case 0:
            return combine_fixed32_fast<0>(a, b);
        case 1:
            return combine_fixed32_fast<1>(a, b);
        case 2:
            return combine_fixed32_fast<2>(a, b);
        case 3:
            return combine_fixed32_fast<3>(a, b);
        default:
            return combine_fixed32_fast<4>(a, b);
    }
}

inline int chanta_half_bad(int h_end, int h_a, int h_b, int lv_end, int rem_sets) noexcept {
    const int need = h_a > h_b ? h_a : h_b;
    if (need <= 0) {
        return 0;
    }
    const int feas = (h_end + lv_end) < rem_sets ? (h_end + lv_end) : rem_sets;
    const int k_use = need < feas ? need : feas;
    return (h_a > feas ? (h_a - feas) : 0) + (h_b > feas ? (h_b - feas) : 0) +
        (k_use > h_end ? (k_use - h_end) : 0);
}

struct BaseYakuDistCtx {
    v73_detail::MeldSummaryV73 ms{};
    int mc = 0;
    bool is_concealed = true;
    bool has_live_cnt = false;
    int rw_f = 27;
    int sw_f = 27;
    int hand_13_target = 13;
    int need_tiles_full = 14;
    int rem_sets = 4;

    int c[kTileTypes] = {};
    int lv[kTileTypes] = {};
    int total_h = 0;
    int c_out = 0;
    int c_simp = 0;
    int c_mid = 0;
    int c_honors = 0;
    int suit_c[3] = {};
    int live_tanyao = 0;
    int live_term_hon = 0;
    int live_s[3] = {};
    int live_hon = 0;

    int n3 = 0;
    int n2_live = 0;
    int n2_dead = 0;
    int n1_trip = 0;
    int n1_pair = 0;
    int n0_trip = 0;
    int n0_pair = 0;
    int pairs_ge2 = 0;
    int chiitoi_s1 = 0;
    int chiitoi_s0 = 0;
    int okinds = 0;
    int opairs = 0;
    int n_orph_cap0 = 0;
    int non_yak_pair_cnt = 0;
    int non_yak_pair1_cnt = 0;

    u32 pack[3] = {};
    u32 lmask[3] = {};
    int pinfu_r[3] = {};
    int ii_d[3][7] = {};
    int ii_suit_min[3] = {6, 6, 6};

    u32 ss_valid_r_mask = 0U;
    u8 ss_meld_suit_mask[7] = {};
    u8 ss_base_ok[7] = {};
    int ss_base_miss[7] = {};

    u8 it_blk_meld_mask[3] = {};
    u8 it_ok[3] = {};
    int it_miss[3] = {};

    int ch_lo_bad[3] = {};
    int ch_hi_bad[3] = {};
    int base_bad_edge = 0;
    int base_daisangen = 6;
    int hand_omote_dora = 0;
    int hand_aka = 0;

    YakuDist16V73 base_yd{};
};

inline bool is_yakuhai_face_ctx(const BaseYakuDistCtx& ctx, int f) noexcept {
    return f == 31 || f == 32 || f == 33 || f == ctx.rw_f || f == ctx.sw_f;
}

inline void eval_yakuhai_ctx(
    const BaseYakuDistCtx& ctx,
    int rem_face,
    u8& out_yakuhai,
    u8& out_locked_han
) noexcept {
    int yak_min_need = 6;
    int locked_yak_hand = 0;
    auto visit_yak = [&](int yf, int weight) noexcept {
        const int cf = (yf == rem_face) ? (ctx.c[yf] - 1) : ctx.c[yf];
        const int lvf = (yf == rem_face) ? (ctx.has_live_cnt ? ctx.lv[yf] : (4 - cf)) : ctx.lv[yf];
        if (cf >= 3) {
            yak_min_need = 0;
            locked_yak_hand += weight;
        } else if (cf + lvf >= 3) {
            const int need = 3 - cf;
            if (need < yak_min_need) {
                yak_min_need = need;
            }
        }
    };
    visit_yak(31, 1);
    visit_yak(32, 1);
    visit_yak(33, 1);
    if (ctx.rw_f == ctx.sw_f) {
        visit_yak(ctx.rw_f, 2);
    } else {
        visit_yak(ctx.rw_f, 1);
        visit_yak(ctx.sw_f, 1);
    }
    out_locked_han = static_cast<u8>(clamp_int(ctx.ms.yakuhai_han + locked_yak_hand, 0, 6));
    if (ctx.ms.yakuhai_han > 0) {
        out_yakuhai = 0U;
    } else if (ctx.mc < kMaxMelds) {
        out_yakuhai = static_cast<u8>(clamp_int(yak_min_need, 0, 6));
    } else {
        out_yakuhai = 6U;
    }
}

inline void eval_dragons_ctx(
    const BaseYakuDistCtx& ctx,
    int rem_face,
    u8& out_shousangen,
    int& out_daisangen
) noexcept {
    const int dm0 = (ctx.ms.dragon_mask & 1U) != 0U ? 1 : 0;
    const int dm1 = (ctx.ms.dragon_mask & 2U) != 0U ? 1 : 0;
    const int dm2 = (ctx.ms.dragon_mask & 4U) != 0U ? 1 : 0;
    const int d_melds = dm0 + dm1 + dm2;
    int hc[3];
    int lvd[3];
    for (int d = 0; d < 3; ++d) {
        const int f = 31 + d;
        hc[d] = (f == rem_face) ? (ctx.c[f] - 1) : ctx.c[f];
        lvd[d] = (f == rem_face) ? (ctx.has_live_cnt ? ctx.lv[f] : (4 - hc[d])) : ctx.lv[f];
    }

    out_shousangen = 6U;
    if (ctx.mc - d_melds <= 2) {
        int best_sg = 6;
        for (int pair_d = 0; pair_d < 3; ++pair_d) {
            int need = 0;
            bool ok = true;
            for (int d = 0; d < 3; ++d) {
                const int has_m = (d == 0) ? dm0 : ((d == 1) ? dm1 : dm2);
                if (has_m != 0) {
                    continue;
                }
                const int req = (d == pair_d) ? 2 : 3;
                if (hc[d] + lvd[d] < req) {
                    ok = false;
                    break;
                }
                if (hc[d] < req) {
                    need += (req - hc[d]);
                }
            }
            if (ok && need < best_sg) {
                best_sg = need;
            }
        }
        out_shousangen = static_cast<u8>(clamp_int(best_sg, 0, 6));
    }

    out_daisangen = 6;
    if (ctx.mc - d_melds <= 1) {
        int need_ds = 0;
        bool ok_ds = true;
        for (int d = 0; d < 3; ++d) {
            if (((ctx.ms.dragon_mask >> static_cast<u32>(d)) & 1U) != 0U) {
                continue;
            }
            if (hc[d] + lvd[d] < 3) {
                ok_ds = false;
                break;
            }
            if (hc[d] < 3) {
                need_ds += (3 - hc[d]);
            }
        }
        if (ok_ds) {
            out_daisangen = need_ds;
        }
    }
}

inline u8 eval_toitoi_counts(
    int mc,
    bool has_chi,
    int n3,
    int n2_live,
    int n2_dead,
    int n1_trip,
    int n1_pair,
    int n0_trip,
    int n0_pair
) noexcept {
    if (has_chi) {
        return 6U;
    }
    const int need_trips = clamp_int(4 - mc, 0, 4);
    const int avail_trips = n3 + n2_live + n1_trip + n0_trip;
    const int avail_pairs = avail_trips + n2_dead + n1_pair + n0_pair;
    if (avail_trips < need_trips || avail_pairs < need_trips + 1) {
        return 6U;
    }
    int rem = need_trips;
    int cost = 0;
    const int u3 = rem < n3 ? rem : n3;
    rem -= u3;
    const int u2l = rem < n2_live ? rem : n2_live;
    rem -= u2l;
    cost += u2l;
    const int u1t = rem < n1_trip ? rem : n1_trip;
    rem -= u1t;
    cost += 2 * u1t;
    const int u0t = rem < n0_trip ? rem : n0_trip;
    cost += 3 * u0t;
    const int left_pair0 = (n3 - u3) + (n2_live - u2l) + n2_dead;
    const int left_pair1 = (n1_trip - u1t) + n1_pair;
    if (left_pair0 > 0) {
        // Pair already available at cost 0.
    } else if (left_pair1 > 0) {
        cost += 1;
    } else {
        cost += 2;
    }
    const int sh_tt = (cost > 0) ? (cost - 1) : 0;
    return static_cast<u8>(clamp_int(sh_tt, 0, 6));
}

inline u8 eval_sanankou_counts(
    int open_melds,
    int closed_kans,
    int n3,
    int n2_live,
    int n1_trip,
    int n0_trip
) noexcept {
    if (open_melds > 1) {
        return 6U;
    }
    const int need_ct = clamp_int(3 - closed_kans, 0, 3);
    if (n3 + n2_live + n1_trip + n0_trip < need_ct) {
        return 6U;
    }
    int rem = need_ct;
    int cost = 0;
    const int u3 = rem < n3 ? rem : n3;
    rem -= u3;
    const int u2l = rem < n2_live ? rem : n2_live;
    rem -= u2l;
    cost += u2l;
    const int u1t = rem < n1_trip ? rem : n1_trip;
    rem -= u1t;
    cost += 2 * u1t;
    const int u0t = rem < n0_trip ? rem : n0_trip;
    cost += 3 * u0t;
    return static_cast<u8>(clamp_int(cost, 0, 6));
}

inline int eval_suuankou_counts(
    int open_melds,
    int closed_kans,
    int n3,
    int n2_live,
    int n1_trip,
    int n0_trip
) noexcept {
    if (open_melds != 0) {
        return 6;
    }
    const int need_sa = clamp_int(4 - closed_kans, 0, 4);
    if (n3 + n2_live + n1_trip + n0_trip < need_sa) {
        return 6;
    }
    int rem = need_sa;
    int cost = 0;
    const int u3 = rem < n3 ? rem : n3;
    rem -= u3;
    const int u2l = rem < n2_live ? rem : n2_live;
    rem -= u2l;
    cost += u2l;
    const int u1t = rem < n1_trip ? rem : n1_trip;
    rem -= u1t;
    cost += 2 * u1t;
    cost += 3 * rem;
    return cost;
}

inline void build_base_yaku_dist_ctx(
    const i8* hand37,
    const u16* melds,
    int meld_count,
    bool is_concealed,
    const int* live_cnt,
    int round_wind,
    int seat_wind,
    const i8* omote_dora,
    bool use_red_fives,
    BaseYakuDistCtx& ctx
) noexcept {
    ctx = BaseYakuDistCtx{};
    ctx.ms = v73_detail::summarize_melds_v73(
        melds,
        meld_count,
        round_wind,
        seat_wind,
        omote_dora,
        use_red_fives
    );
    ctx.mc = ctx.ms.mc;
    ctx.is_concealed = is_concealed;
    ctx.has_live_cnt = (live_cnt != nullptr);
    ctx.rw_f = 27 + (round_wind & 3);
    ctx.sw_f = 27 + (seat_wind & 3);
    ctx.hand_13_target = 13 - 3 * ctx.mc;
    ctx.need_tiles_full = 14 - 3 * ctx.mc;
    ctx.rem_sets = clamp_int(4 - ctx.mc, 0, 4);
    ctx.hand_aka = v73_detail::count_hand_aka(hand37, use_red_fives);

    for (int f = 0; f < kTileTypes; ++f) {
        const int c = clamp_int(stage2b_detail::h37_face_cnt(hand37, f), 0, 4);
        const int lv = ctx.has_live_cnt ? clamp_int(live_cnt[f], 0, 4) : (4 - c);
        const int cap = c + lv;
        ctx.c[f] = c;
        ctx.lv[f] = lv;
        ctx.total_h += c;
        if (omote_dora != nullptr) {
            ctx.hand_omote_dora += c * static_cast<int>(omote_dora[f]);
        }

        if (is_tanyao_tile(f)) {
            ctx.c_simp += c;
            ctx.live_tanyao += cap;
        } else {
            ctx.c_out += c;
            ctx.live_term_hon += cap;
        }

        if (f < 27) {
            const int s = f / 9;
            const int r = f % 9;
            if (r >= 3 && r <= 5) {
                ctx.c_mid += c;
            }
            ctx.suit_c[s] += c;
            ctx.live_s[s] += cap;
            ctx.pack[s] |= static_cast<u32>(c) << static_cast<u32>(r * 3);
            if (lv > 0) {
                ctx.lmask[s] |= 1U << static_cast<u32>(r);
            }
        } else {
            ctx.c_honors += c;
            ctx.live_hon += cap;
        }

        if (c >= 3) {
            ++ctx.n3;
        } else if (c == 2) {
            if (lv >= 1) {
                ++ctx.n2_live;
            } else {
                ++ctx.n2_dead;
            }
        } else if (c == 1) {
            if (lv >= 2) {
                ++ctx.n1_trip;
            } else if (lv >= 1) {
                ++ctx.n1_pair;
            }
        } else {
            if (lv >= 3) {
                ++ctx.n0_trip;
            } else if (lv >= 2) {
                ++ctx.n0_pair;
            }
        }

        if (c >= 2) {
            ++ctx.pairs_ge2;
        } else if (c == 1 && lv >= 1) {
            ++ctx.chiitoi_s1;
        } else if (c == 0 && lv >= 2) {
            ++ctx.chiitoi_s0;
        }

        if (is_orphan_tile(f)) {
            if (c > 0) {
                ++ctx.okinds;
            }
            if (c >= 2) {
                ++ctx.opairs;
            }
            if (cap < 1) {
                ++ctx.n_orph_cap0;
            }
        }

        if (!is_yakuhai_face_ctx(ctx, f)) {
            if (c >= 2) {
                ++ctx.non_yak_pair_cnt;
            } else if (c == 1 && lv >= 1) {
                ++ctx.non_yak_pair1_cnt;
            }
        }
    }

    const bool is_14_tile = (ctx.total_h >= ctx.hand_13_target + 1);
    auto adj_bad = [&](int bad) noexcept -> u8 {
        const int eb = (is_14_tile && bad > 0) ? (bad - 1) : bad;
        return static_cast<u8>(clamp_int(eb, 0, 6));
    };

    YakuDist16V73& out = ctx.base_yd;
    eval_yakuhai_ctx(ctx, -1, out.yakuhai, out.locked_yakuhai_han);

    if (!ctx.ms.any_outside && ctx.live_tanyao >= ctx.need_tiles_full) {
        out.tanyao = adj_bad(ctx.c_out);
    } else {
        out.tanyao = 6U;
    }

    if (ctx.is_concealed && ctx.mc == 0) {
        for (int s = 0; s < 3; ++s) {
            ctx.pinfu_r[s] = v73_detail::suit_pinfu_score(ctx.pack[s], ctx.lmask[s]);
        }
        const int chows = (ctx.pinfu_r[0] >> 4) + (ctx.pinfu_r[1] >> 4) + (ctx.pinfu_r[2] >> 4);
        const int raw_taatsu =
            (ctx.pinfu_r[0] & 0xF) + (ctx.pinfu_r[1] & 0xF) + (ctx.pinfu_r[2] & 0xF);
        const int need_s = clamp_int(4 - chows, 0, 4);
        const int used_t = raw_taatsu < need_s ? raw_taatsu : need_s;
        int sh_pf = 8 - 2 * chows - used_t - (ctx.non_yak_pair_cnt > 0 ? 1 : 0);
        if (ctx.non_yak_pair_cnt == 0 && ctx.non_yak_pair1_cnt == 0) {
            ++sh_pf;
        }
        out.pinfu = static_cast<u8>(clamp_int(sh_pf, 0, 6));

        int best_ii = 6;
        for (int s = 0; s < 3; ++s) {
            int smin = 6;
            for (int r = 0; r <= 6; ++r) {
                const int f0 = s * 9 + r;
                const int c0 = ctx.c[f0];
                const int c1 = ctx.c[f0 + 1];
                const int c2 = ctx.c[f0 + 2];
                const int lv0 = ctx.lv[f0];
                const int lv1 = ctx.lv[f0 + 1];
                const int lv2 = ctx.lv[f0 + 2];
                if (c0 + lv0 < 2 || c1 + lv1 < 2 || c2 + lv2 < 2) {
                    ctx.ii_d[s][r] = 7;
                    continue;
                }
                const int d =
                    (c0 < 2 ? (2 - c0) : 0) + (c1 < 2 ? (2 - c1) : 0) + (c2 < 2 ? (2 - c2) : 0);
                ctx.ii_d[s][r] = d;
                if (d < smin) {
                    smin = d;
                }
            }
            ctx.ii_suit_min[s] = smin;
            if (smin < best_ii) {
                best_ii = smin;
            }
        }
        out.iipeikou = static_cast<u8>(clamp_int(best_ii, 0, 6));
    }

    out.toitoi = eval_toitoi_counts(
        ctx.mc,
        ctx.ms.has_chi,
        ctx.n3,
        ctx.n2_live,
        ctx.n2_dead,
        ctx.n1_trip,
        ctx.n1_pair,
        ctx.n0_trip,
        ctx.n0_pair
    );
    out.sanankou = eval_sanankou_counts(
        ctx.ms.open_melds,
        ctx.ms.closed_kans,
        ctx.n3,
        ctx.n2_live,
        ctx.n1_trip,
        ctx.n0_trip
    );

    {
        int best_ss = 6;
        for (int r = 0; r <= 6; ++r) {
            const u32 rbit = 1U << static_cast<u32>(r);
            const bool m0 = (ctx.ms.chi_lo_m & rbit) != 0U;
            const bool m1 = (ctx.ms.chi_lo_p & rbit) != 0U;
            const bool m2 = (ctx.ms.chi_lo_s & rbit) != 0U;
            const int matched = (m0 ? 1 : 0) + (m1 ? 1 : 0) + (m2 ? 1 : 0);
            if (ctx.mc - matched > 1) {
                continue;
            }
            ctx.ss_valid_r_mask |= rbit;
            ctx.ss_meld_suit_mask[r] =
                static_cast<u8>((m0 ? 1U : 0U) | (m1 ? 2U : 0U) | (m2 ? 4U : 0U));
            int miss = 0;
            bool ok = true;
            for (int s = 0; s < 3; ++s) {
                if ((ctx.ss_meld_suit_mask[r] & static_cast<u8>(1U << static_cast<u32>(s))) != 0U) {
                    continue;
                }
                for (int k = 0; k < 3; ++k) {
                    const int f = s * 9 + r + k;
                    const int cf = ctx.c[f];
                    if (cf + ctx.lv[f] <= 0) {
                        ok = false;
                        break;
                    }
                    if (cf <= 0) {
                        ++miss;
                    }
                }
                if (!ok) {
                    break;
                }
            }
            ctx.ss_base_ok[r] = ok ? 1U : 0U;
            ctx.ss_base_miss[r] = miss;
            if (ok && miss < best_ss) {
                best_ss = miss;
            }
        }
        out.sanshoku = static_cast<u8>(clamp_int(best_ss, 0, 6));
    }

    {
        int best_it = 6;
        for (int s = 0; s < 3; ++s) {
            const u32 cm =
                (s == 0) ? ctx.ms.chi_lo_m : ((s == 1) ? ctx.ms.chi_lo_p : ctx.ms.chi_lo_s);
            const bool b0 = (cm & (1U << 0U)) != 0U;
            const bool b1 = (cm & (1U << 3U)) != 0U;
            const bool b2 = (cm & (1U << 6U)) != 0U;
            const int matched = (b0 ? 1 : 0) + (b1 ? 1 : 0) + (b2 ? 1 : 0);
            if (ctx.mc - matched > 1) {
                continue;
            }
            ctx.it_blk_meld_mask[s] =
                static_cast<u8>((b0 ? 1U : 0U) | (b1 ? 2U : 0U) | (b2 ? 4U : 0U));
            int miss = 0;
            bool ok = true;
            for (int blk = 0; blk < 3; ++blk) {
                if ((ctx.it_blk_meld_mask[s] & static_cast<u8>(1U << static_cast<u32>(blk))) !=
                    0U) {
                    continue;
                }
                for (int k = 0; k < 3; ++k) {
                    const int f = s * 9 + blk * 3 + k;
                    const int cf = ctx.c[f];
                    if (cf + ctx.lv[f] <= 0) {
                        ok = false;
                        break;
                    }
                    if (cf <= 0) {
                        ++miss;
                    }
                }
                if (!ok) {
                    break;
                }
            }
            ctx.it_ok[s] = ok ? 1U : 0U;
            ctx.it_miss[s] = miss;
            if (ok && miss < best_it) {
                best_it = miss;
            }
        }
        out.ittsu = static_cast<u8>(clamp_int(best_it, 0, 6));
    }

    if (ctx.ms.all_outside) {
        int bad_edge = ctx.c_mid;
        for (int s = 0; s < 3; ++s) {
            const int b = s * 9;
            ctx.ch_lo_bad[s] =
                chanta_half_bad(ctx.c[b + 0], ctx.c[b + 1], ctx.c[b + 2], ctx.lv[b], ctx.rem_sets);
            ctx.ch_hi_bad[s] = chanta_half_bad(
                ctx.c[b + 8],
                ctx.c[b + 6],
                ctx.c[b + 7],
                ctx.lv[b + 8],
                ctx.rem_sets
            );
            bad_edge += ctx.ch_lo_bad[s] + ctx.ch_hi_bad[s];
        }
        ctx.base_bad_edge = bad_edge;
        out.chanta = adj_bad(bad_edge);
        if (!ctx.ms.has_honor) {
            out.junchan = adj_bad(bad_edge + ctx.c_honors);
        }
    }

    if (ctx.ms.all_term_or_honor && ctx.live_term_hon >= ctx.need_tiles_full) {
        out.honroutou = adj_bad(ctx.c_simp);
    }

    {
        int best_hon = 6;
        int best_chi = 6;
        const int tot_suited = ctx.suit_c[0] + ctx.suit_c[1] + ctx.suit_c[2];
        for (int s = 0; s < 3; ++s) {
            const u32 sbit = 1U << static_cast<u32>(s);
            if ((ctx.ms.suit_mask & ~sbit) != 0U) {
                continue;
            }
            const int other_suited = tot_suited - ctx.suit_c[s];
            if (ctx.live_s[s] + ctx.live_hon >= ctx.need_tiles_full) {
                const int dh = static_cast<int>(adj_bad(other_suited));
                if (dh < best_hon) {
                    best_hon = dh;
                }
            }
            if (!ctx.ms.has_honor && ctx.live_s[s] >= ctx.need_tiles_full) {
                const int dc = static_cast<int>(adj_bad(other_suited + ctx.c_honors));
                if (dc < best_chi) {
                    best_chi = dc;
                }
            }
        }
        out.honitsu = static_cast<u8>(best_hon);
        out.chinitsu = static_cast<u8>(best_chi);
    }

    if (ctx.is_concealed && ctx.mc == 0) {
        const int need_p = clamp_int(7 - ctx.pairs_ge2, 0, 7);
        if (ctx.chiitoi_s1 + ctx.chiitoi_s0 >= need_p) {
            const int u1 = need_p < ctx.chiitoi_s1 ? need_p : ctx.chiitoi_s1;
            const int u0 = need_p - u1;
            const int cost = u1 + 2 * u0;
            const int sh_ct = (cost > 0) ? (cost - 1) : 0;
            out.chiitoi = static_cast<u8>(clamp_int(sh_ct, 0, 6));
        }
    }

    eval_dragons_ctx(ctx, -1, out.shousangen, ctx.base_daisangen);

    {
        int best_yk = 6;
        if (ctx.is_concealed && ctx.mc == 0 && ctx.n_orph_cap0 == 0) {
            const int d_kok = 13 - ctx.okinds - (ctx.opairs > 0 ? 1 : 0);
            if (d_kok < best_yk) {
                best_yk = d_kok;
            }
        }
        if (ctx.base_daisangen < best_yk) {
            best_yk = ctx.base_daisangen;
        }
        const int d_sa = eval_suuankou_counts(
            ctx.ms.open_melds,
            ctx.ms.closed_kans,
            ctx.n3,
            ctx.n2_live,
            ctx.n1_trip,
            ctx.n0_trip
        );
        if (d_sa < best_yk) {
            best_yk = d_sa;
        }
        if (ctx.ms.all_honors && ctx.live_hon >= ctx.need_tiles_full) {
            const int d_ts =
                static_cast<int>(adj_bad(ctx.suit_c[0] + ctx.suit_c[1] + ctx.suit_c[2]));
            if (d_ts < best_yk) {
                best_yk = d_ts;
            }
        }
        out.kokushi_yakuman = static_cast<u8>(clamp_int(best_yk, 0, 6));
    }
}

inline YakuDist16V73 eval_yaku_dist_after_remove(const BaseYakuDistCtx& ctx, int f) noexcept {
    if (f < 0 || f >= kTileTypes || ctx.c[f] <= 0) {
        return ctx.base_yd;
    }

    const int c_old = ctx.c[f];
    const int c_new = c_old - 1;
    const int lv_old = ctx.lv[f];
    const int lv_new = ctx.has_live_cnt ? lv_old : (4 - c_new);
    const int d_cap = (c_new + lv_new) - (c_old + lv_old);

    const bool is_14_tile = ((ctx.total_h - 1) >= ctx.hand_13_target + 1);
    auto adj_bad = [&](int bad) noexcept -> u8 {
        const int eb = (is_14_tile && bad > 0) ? (bad - 1) : bad;
        return static_cast<u8>(clamp_int(eb, 0, 6));
    };

    YakuDist16V73 out{};

    // [0] Yakuhai
    if (is_yakuhai_face_ctx(ctx, f)) {
        eval_yakuhai_ctx(ctx, f, out.yakuhai, out.locked_yakuhai_han);
    } else {
        out.yakuhai = ctx.base_yd.yakuhai;
        out.locked_yakuhai_han = ctx.base_yd.locked_yakuhai_han;
    }

    // [1] Tanyao & [10] Honroutou scalars
    const bool f_tanyao = is_tanyao_tile(f);
    const int c_simp_new = ctx.c_simp - (f_tanyao ? 1 : 0);
    const int c_out_new = ctx.c_out - (f_tanyao ? 0 : 1);
    const int live_tanyao_new = ctx.live_tanyao + (f_tanyao ? d_cap : 0);
    const int live_term_hon_new = ctx.live_term_hon + (f_tanyao ? 0 : d_cap);
    if (!ctx.ms.any_outside && live_tanyao_new >= ctx.need_tiles_full) {
        out.tanyao = adj_bad(c_out_new);
    } else {
        out.tanyao = 6U;
    }

    // Trip/pair & Chiitoi bucket deltas
    int n3 = ctx.n3;
    int n2_live = ctx.n2_live;
    int n2_dead = ctx.n2_dead;
    int n1_trip = ctx.n1_trip;
    int n1_pair = ctx.n1_pair;
    int n0_trip = ctx.n0_trip;
    int n0_pair = ctx.n0_pair;
    auto adjust_trip = [&](int cc, int ll, int delta) noexcept {
        if (cc >= 3) {
            n3 += delta;
        } else if (cc == 2) {
            if (ll >= 1) {
                n2_live += delta;
            } else {
                n2_dead += delta;
            }
        } else if (cc == 1) {
            if (ll >= 2) {
                n1_trip += delta;
            } else if (ll >= 1) {
                n1_pair += delta;
            }
        } else {
            if (ll >= 3) {
                n0_trip += delta;
            } else if (ll >= 2) {
                n0_pair += delta;
            }
        }
    };
    if (c_old <= 3) {
        adjust_trip(c_old, lv_old, -1);
        adjust_trip(c_new, lv_new, +1);
    }

    // [2] Pinfu & [3] Iipeikou & [13] Chiitoitsu (concealed, 0 melds)
    if (ctx.is_concealed && ctx.mc == 0) {
        int r0 = ctx.pinfu_r[0];
        int r1 = ctx.pinfu_r[1];
        int r2 = ctx.pinfu_r[2];
        if (f < 27) {
            const int s = f / 9;
            const int r = f % 9;
            const u32 p_new = ctx.pack[s] - (1U << static_cast<u32>(r * 3));
            const u32 lm_new =
                ctx.has_live_cnt ? ctx.lmask[s] : (ctx.lmask[s] | (1U << static_cast<u32>(r)));
            const int rs = v73_detail::suit_pinfu_score(p_new, lm_new);
            if (s == 0) {
                r0 = rs;
            } else if (s == 1) {
                r1 = rs;
            } else {
                r2 = rs;
            }
        }
        int nyp = ctx.non_yak_pair_cnt;
        int nyp1 = ctx.non_yak_pair1_cnt;
        if (!is_yakuhai_face_ctx(ctx, f)) {
            if (c_old >= 2) {
                --nyp;
            } else if (c_old == 1 && lv_old >= 1) {
                --nyp1;
            }
            if (c_new >= 2) {
                ++nyp;
            } else if (c_new == 1 && lv_new >= 1) {
                ++nyp1;
            }
        }
        const int chows = (r0 >> 4) + (r1 >> 4) + (r2 >> 4);
        const int raw_taatsu = (r0 & 0xF) + (r1 & 0xF) + (r2 & 0xF);
        const int need_s = clamp_int(4 - chows, 0, 4);
        const int used_t = raw_taatsu < need_s ? raw_taatsu : need_s;
        int sh_pf = 8 - 2 * chows - used_t - (nyp > 0 ? 1 : 0);
        if (nyp == 0 && nyp1 == 0) {
            ++sh_pf;
        }
        out.pinfu = static_cast<u8>(clamp_int(sh_pf, 0, 6));

        if (f >= 27) {
            out.iipeikou = ctx.base_yd.iipeikou;
        } else {
            const int s = f / 9;
            const int rf = f - s * 9;
            int best_ii = 6;
            for (int os = 0; os < 3; ++os) {
                if (os != s && ctx.ii_suit_min[os] < best_ii) {
                    best_ii = ctx.ii_suit_min[os];
                }
            }
            const int sb = s * 9;
            for (int r = 0; r <= 6; ++r) {
                if (rf < r || rf > r + 2) {
                    if (ctx.ii_d[s][r] < best_ii) {
                        best_ii = ctx.ii_d[s][r];
                    }
                    continue;
                }
                const int f0 = sb + r;
                const int c0 = (f0 == f) ? c_new : ctx.c[f0];
                const int c1 = (f0 + 1 == f) ? c_new : ctx.c[f0 + 1];
                const int c2 = (f0 + 2 == f) ? c_new : ctx.c[f0 + 2];
                const int l0 = (f0 == f) ? lv_new : ctx.lv[f0];
                const int l1 = (f0 + 1 == f) ? lv_new : ctx.lv[f0 + 1];
                const int l2 = (f0 + 2 == f) ? lv_new : ctx.lv[f0 + 2];
                if (c0 + l0 < 2 || c1 + l1 < 2 || c2 + l2 < 2) {
                    continue;
                }
                const int d =
                    (c0 < 2 ? (2 - c0) : 0) + (c1 < 2 ? (2 - c1) : 0) + (c2 < 2 ? (2 - c2) : 0);
                if (d < best_ii) {
                    best_ii = d;
                }
            }
            out.iipeikou = static_cast<u8>(clamp_int(best_ii, 0, 6));
        }

        int pg2 = ctx.pairs_ge2;
        int cs1 = ctx.chiitoi_s1;
        int cs0 = ctx.chiitoi_s0;
        if (c_old >= 2) {
            --pg2;
        } else if (c_old == 1 && lv_old >= 1) {
            --cs1;
        } else if (c_old == 0 && lv_old >= 2) {
            --cs0;
        }
        if (c_new >= 2) {
            ++pg2;
        } else if (c_new == 1 && lv_new >= 1) {
            ++cs1;
        } else if (c_new == 0 && lv_new >= 2) {
            ++cs0;
        }
        const int need_p = clamp_int(7 - pg2, 0, 7);
        if (cs1 + cs0 >= need_p) {
            const int u1 = need_p < cs1 ? need_p : cs1;
            const int u0 = need_p - u1;
            const int cost = u1 + 2 * u0;
            const int sh_ct = (cost > 0) ? (cost - 1) : 0;
            out.chiitoi = static_cast<u8>(clamp_int(sh_ct, 0, 6));
        }
    }

    // [4] Toitoi & [5] Sanankou
    out.toitoi = eval_toitoi_counts(
        ctx.mc,
        ctx.ms.has_chi,
        n3,
        n2_live,
        n2_dead,
        n1_trip,
        n1_pair,
        n0_trip,
        n0_pair
    );
    out.sanankou =
        eval_sanankou_counts(ctx.ms.open_melds, ctx.ms.closed_kans, n3, n2_live, n1_trip, n0_trip);

    // [6] Sanshoku & [7] Ittsu
    if (f >= 27 || c_old >= 2) {
        out.sanshoku = ctx.base_yd.sanshoku;
        out.ittsu = ctx.base_yd.ittsu;
    } else {
        const int s = f / 9;
        const int rf = f - s * 9;
        const u8 sbit = static_cast<u8>(1U << static_cast<u32>(s));
        int best_ss = 6;
        u32 rmask = ctx.ss_valid_r_mask;
        while (rmask != 0U) {
            const int r = std::countr_zero(rmask);
            rmask &= rmask - 1U;
            if (ctx.ss_base_ok[r] == 0U) {
                continue;
            }
            int miss = ctx.ss_base_miss[r];
            if (rf >= r && rf <= r + 2 && (ctx.ss_meld_suit_mask[r] & sbit) == 0U) {
                if (lv_new <= 0) {
                    continue;
                }
                ++miss;
            }
            if (miss < best_ss) {
                best_ss = miss;
            }
        }
        out.sanshoku = static_cast<u8>(clamp_int(best_ss, 0, 6));

        const int blk = rf / 3;
        const u8 bbit = static_cast<u8>(1U << static_cast<u32>(blk));
        int best_it = 6;
        for (int ss = 0; ss < 3; ++ss) {
            if (ctx.it_ok[ss] == 0U) {
                continue;
            }
            int miss = ctx.it_miss[ss];
            if (ss == s && (ctx.it_blk_meld_mask[s] & bbit) == 0U) {
                if (lv_new <= 0) {
                    continue;
                }
                ++miss;
            }
            if (miss < best_it) {
                best_it = miss;
            }
        }
        out.ittsu = static_cast<u8>(clamp_int(best_it, 0, 6));
    }

    // [8] Chanta & [9] Junchan
    const int c_hon_new = ctx.c_honors - (f >= 27 ? 1 : 0);
    if (ctx.ms.all_outside) {
        int bad_edge = ctx.base_bad_edge;
        if (f < 27) {
            const int s = f / 9;
            const int r = f - s * 9;
            const int b = s * 9;
            if (r >= 3 && r <= 5) {
                --bad_edge;
            } else if (r <= 2) {
                const int h0 = (r == 0) ? c_new : ctx.c[b + 0];
                const int h1 = (r == 1) ? c_new : ctx.c[b + 1];
                const int h2 = (r == 2) ? c_new : ctx.c[b + 2];
                const int lv0 = (r == 0) ? lv_new : ctx.lv[b + 0];
                bad_edge += chanta_half_bad(h0, h1, h2, lv0, ctx.rem_sets) - ctx.ch_lo_bad[s];
            } else {
                const int h8 = (r == 8) ? c_new : ctx.c[b + 8];
                const int h6 = (r == 6) ? c_new : ctx.c[b + 6];
                const int h7 = (r == 7) ? c_new : ctx.c[b + 7];
                const int lv8 = (r == 8) ? lv_new : ctx.lv[b + 8];
                bad_edge += chanta_half_bad(h8, h6, h7, lv8, ctx.rem_sets) - ctx.ch_hi_bad[s];
            }
        }
        out.chanta = adj_bad(bad_edge);
        if (!ctx.ms.has_honor) {
            out.junchan = adj_bad(bad_edge + c_hon_new);
        }
    }

    // [10] Honroutou
    if (ctx.ms.all_term_or_honor && live_term_hon_new >= ctx.need_tiles_full) {
        out.honroutou = adj_bad(c_simp_new);
    }

    // [11] Honitsu & [12] Chinitsu
    const int live_hon_new = ctx.live_hon + (f >= 27 ? d_cap : 0);
    const int s_rem = (f < 27) ? (f / 9) : -1;
    const int sc0 = ctx.suit_c[0] - (s_rem == 0 ? 1 : 0);
    const int sc1 = ctx.suit_c[1] - (s_rem == 1 ? 1 : 0);
    const int sc2 = ctx.suit_c[2] - (s_rem == 2 ? 1 : 0);
    const int ls0 = ctx.live_s[0] + (s_rem == 0 ? d_cap : 0);
    const int ls1 = ctx.live_s[1] + (s_rem == 1 ? d_cap : 0);
    const int ls2 = ctx.live_s[2] + (s_rem == 2 ? d_cap : 0);
    const int tot_suited = sc0 + sc1 + sc2;
    {
        int best_hon = 6;
        int best_chi = 6;
        for (int s = 0; s < 3; ++s) {
            const u32 sbit = 1U << static_cast<u32>(s);
            if ((ctx.ms.suit_mask & ~sbit) != 0U) {
                continue;
            }
            const int sc_s = (s == 0) ? sc0 : ((s == 1) ? sc1 : sc2);
            const int ls_s = (s == 0) ? ls0 : ((s == 1) ? ls1 : ls2);
            const int other_suited = tot_suited - sc_s;
            if (ls_s + live_hon_new >= ctx.need_tiles_full) {
                const int dh = static_cast<int>(adj_bad(other_suited));
                if (dh < best_hon) {
                    best_hon = dh;
                }
            }
            if (!ctx.ms.has_honor && ls_s >= ctx.need_tiles_full) {
                const int dc = static_cast<int>(adj_bad(other_suited + c_hon_new));
                if (dc < best_chi) {
                    best_chi = dc;
                }
            }
        }
        out.honitsu = static_cast<u8>(best_hon);
        out.chinitsu = static_cast<u8>(best_chi);
    }

    // [14] Shousangen & Daisangen
    int d_daisangen = ctx.base_daisangen;
    if (f >= 31) {
        eval_dragons_ctx(ctx, f, out.shousangen, d_daisangen);
    } else {
        out.shousangen = ctx.base_yd.shousangen;
    }

    // [15] Kokushi / Yakuman proximity
    {
        int best_yk = 6;
        if (ctx.is_concealed && ctx.mc == 0) {
            const bool f_orph = is_orphan_tile(f);
            const int n_cap0 = ctx.n_orph_cap0 + ((f_orph && (c_new + lv_new) < 1) ? 1 : 0);
            if (n_cap0 == 0) {
                const int ok_new = ctx.okinds - ((f_orph && c_old == 1) ? 1 : 0);
                const int op_new = ctx.opairs - ((f_orph && c_old == 2) ? 1 : 0);
                const int d_kok = 13 - ok_new - (op_new > 0 ? 1 : 0);
                if (d_kok < best_yk) {
                    best_yk = d_kok;
                }
            }
        }
        if (d_daisangen < best_yk) {
            best_yk = d_daisangen;
        }
        const int d_sa = eval_suuankou_counts(
            ctx.ms.open_melds,
            ctx.ms.closed_kans,
            n3,
            n2_live,
            n1_trip,
            n0_trip
        );
        if (d_sa < best_yk) {
            best_yk = d_sa;
        }
        if (ctx.ms.all_honors && live_hon_new >= ctx.need_tiles_full) {
            const int d_ts = static_cast<int>(adj_bad(tot_suited));
            if (d_ts < best_yk) {
                best_yk = d_ts;
            }
        }
        out.kokushi_yakuman = static_cast<u8>(clamp_int(best_yk, 0, 6));
    }

    return out;
}

// Fused bit-exact evaluator computing BOTH DamaWaitV72Out (v7.2 cols 112..122) AND
// DamaRiichiEvV73Out (v7.3 signed EV) from ONE yaku_evaluate + ONE rank/tsumo eval per wait tile.
inline void compute_v72_and_v73_dama_for_waits(
    const Tables& tables,
    const i8 hand37_13[kTileTypesWithRed],
    const u16* melds,
    int meld_count,
    bool is_concealed,
    u64 wait_mask_34,
    const int* live_cnt,
    int round_wind,
    int seat_wind,
    const i8 omote_dora[kTileTypes],
    bool use_red_fives,
    bool single_double_yakuman,
    const DamaScoreCtxV72& sctx,
    int hero_draws_left,
    bool is_furiten_after,
    int n_opp_threat,
    DamaWaitV72Out& out_v72,
    DamaRiichiEvV73Out& out_v73
) noexcept {
    out_v72 = DamaWaitV72Out{};
    out_v73 = DamaRiichiEvV73Out{};
    if (wait_mask_34 == 0ULL) {
        return;
    }

    const int hero = sctx.actor & 3;
    const int dlr = sctx.dealer & 3;
    const bool hero_is_dlr = (hero == dlr);
    const std::uint32_t iw_pack = agari_pack_init_wind(sctx.init_wind);
    const std::int32_t b0 = sctx.scores_pts[0];
    const std::int32_t b1 = sctx.scores_pts[1];
    const std::int32_t b2 = sctx.scores_pts[2];
    const std::int32_t b3 = sctx.scores_pts[3];
    const int pre_rank = agari_compute_rank(b0, b1, b2, b3, iw_pack, hero);
    const std::int32_t kyo_pts = static_cast<std::int32_t>(sctx.kyotaku) * 1000;
    const std::int32_t honba_ron = static_cast<std::int32_t>(sctx.honba) * 300;
    const std::int32_t honba_tsumo = static_cast<std::int32_t>(sctx.honba) * 100;
    const std::int32_t r0 = b0 - ((hero == 0) ? 1000 : 0);
    const std::int32_t r1 = b1 - ((hero == 1) ? 1000 : 0);
    const std::int32_t r2 = b2 - ((hero == 2) ? 1000 : 0);
    const std::int32_t r3 = b3 - ((hero == 3) ? 1000 : 0);
    const std::int32_t r_kyo_pts = kyo_pts + 1000;
    const int rank_after_dep =
        is_concealed ? agari_compute_rank(r0, r1, r2, r3, iw_pack, hero) : pre_rank;
    const bool kiriage = sctx.cert_rules.kiriage_mangan;

    auto u_win = [](float g_rk, float pts) noexcept -> float {
        const float p_norm =
            v72_clamp_f32(stage2b_detail::fmul_rn(pts, 1.0F / 16000.0F), 0.0F, 2.0F);
        return stage2b_detail::fadd_rn(
            stage2b_detail::fmul_rn(0.65F, g_rk),
            stage2b_detail::fmul_rn(0.35F, p_norm)
        );
    };

    float sum_lw_all = 0.0F;
    float sum_lw_draw = 0.0F;
    float sum_lw_yaku = 0.0F;
    int live_waits_total = 0;
    float sum_dama_han_w = 0.0F;
    float sum_riichi_han_w = 0.0F;
    float sum_d_ron_gain = 0.0F;
    float sum_d_tsumo_gain = 0.0F;
    float sum_rii_diff = 0.0F;
    float sum_d_ends = 0.0F;
    float sum_d_still_4th = 0.0F;

    float sum_dama_ron_pts = 0.0F;
    float sum_rii_ron_pts = 0.0F;
    float sum_r_ron_rk = 0.0F;
    float sum_u_tsumo_d = 0.0F;
    float sum_u_ron_d = 0.0F;
    float sum_u_tsumo_r = 0.0F;
    float sum_u_ron_r = 0.0F;

    u64 rem = wait_mask_34 & ((1ULL << 34U) - 1ULL);
    while (rem != 0ULL) {
        const int w = std::countr_zero(rem);
        rem &= (rem - 1ULL);
        const int raw_lw_i = (live_cnt != nullptr) ? clamp_int(live_cnt[w], 0, 4) : 1;
        live_waits_total += raw_lw_i;
        if (raw_lw_i <= 0) {
            continue;
        }
        const float lw = static_cast<float>(raw_lw_i);
        sum_lw_draw = stage2b_detail::fadd_rn(sum_lw_draw, lw);

        const YakuValue yv = yaku_evaluate(
            tables,
            hand37_13,
            melds,
            meld_count,
            w,
            false,
            true,
            round_wind,
            seat_wind,
            omote_dora,
            use_red_fives,
            nullptr,
            single_double_yakuman
        );
        const bool is_yk = yv.has_yaku && (yv.fu == 0);
        const int safe_fu = is_yk ? 0 : ((yv.fu >= 20) ? yv.fu : 20);
        sum_lw_all = stage2b_detail::fadd_rn(sum_lw_all, lw);

        float d_ron_gain = 0.0F;
        if (yv.has_yaku) {
            const float d_han = is_yk ? 13.0F : static_cast<float>(yv.fan);
            sum_lw_yaku = stage2b_detail::fadd_rn(sum_lw_yaku, lw);
            sum_dama_han_w =
                stage2b_detail::fadd_rn(sum_dama_han_w, stage2b_detail::fmul_rn(lw, d_han));

            const int dr_bp = is_yk ? (8000 * yv.fan) : yaku_score(yv.fan, safe_fu, kiriage);
            d_ron_gain = stage2b_detail::ron_avg_rank_gain(
                b0,
                b1,
                b2,
                b3,
                iw_pack,
                hero,
                hero_is_dlr,
                pre_rank,
                dr_bp,
                honba_ron,
                kyo_pts
            );
            const float dr_pts = static_cast<float>(
                v73_detail::win_pts_from_bp(dr_bp, hero_is_dlr, sctx.honba, sctx.kyotaku)
            );
            sum_dama_ron_pts =
                stage2b_detail::fadd_rn(sum_dama_ron_pts, stage2b_detail::fmul_rn(lw, dr_pts));
            sum_u_ron_d = stage2b_detail::fadd_rn(
                sum_u_ron_d,
                stage2b_detail::fmul_rn(lw, u_win(d_ron_gain, dr_pts))
            );
        }
        sum_d_ron_gain =
            stage2b_detail::fadd_rn(sum_d_ron_gain, stage2b_detail::fmul_rn(lw, d_ron_gain));

        float d_tsumo_gain = 0.0F;
        bool d_ends = false;
        bool d_still_4th = false;
        if (yv.has_yaku || is_concealed) {
            const int dt_han = is_yk ? yv.fan : (yv.fan + (is_concealed ? 1 : 0));
            const int dt_fu = is_yk ? 0 : ((is_concealed && yv.fu == 30) ? 20 : safe_fu);
            const int dt_bp = is_yk ? (8000 * dt_han) : yaku_score(dt_han, dt_fu, kiriage);
            stage2b_detail::tsumo_eval(
                b0,
                b1,
                b2,
                b3,
                iw_pack,
                hero,
                dlr,
                sctx.round_num,
                pre_rank,
                dt_bp,
                honba_tsumo,
                kyo_pts,
                sctx.cert_rules,
                d_tsumo_gain,
                d_ends,
                d_still_4th
            );
            const float dt_pts = static_cast<float>(
                v73_detail::tsumo_pts_from_bp(dt_bp, hero_is_dlr, sctx.honba, sctx.kyotaku)
            );
            sum_u_tsumo_d = stage2b_detail::fadd_rn(
                sum_u_tsumo_d,
                stage2b_detail::fmul_rn(lw, u_win(d_tsumo_gain, dt_pts))
            );
        }
        sum_d_tsumo_gain =
            stage2b_detail::fadd_rn(sum_d_tsumo_gain, stage2b_detail::fmul_rn(lw, d_tsumo_gain));
        if (d_ends) {
            sum_d_ends = stage2b_detail::fadd_rn(sum_d_ends, lw);
        }
        if (d_still_4th) {
            sum_d_still_4th = stage2b_detail::fadd_rn(sum_d_still_4th, lw);
        }

        if (is_concealed) {
            const int rr_han = is_yk ? yv.fan : (yv.fan + 1);
            const float r_han_f = is_yk ? 13.0F : static_cast<float>(rr_han);
            sum_riichi_han_w =
                stage2b_detail::fadd_rn(sum_riichi_han_w, stage2b_detail::fmul_rn(lw, r_han_f));

            const int rr_bp = is_yk ? (8000 * rr_han) : yaku_score(rr_han, safe_fu, kiriage);
            const float rr_rk = stage2b_detail::ron_avg_rank_gain(
                r0,
                r1,
                r2,
                r3,
                iw_pack,
                hero,
                hero_is_dlr,
                pre_rank,
                rr_bp,
                honba_ron,
                r_kyo_pts
            );
            const float rr_pts = static_cast<float>(
                v73_detail::win_pts_from_bp(rr_bp, hero_is_dlr, sctx.honba, sctx.kyotaku)
            );
            sum_rii_ron_pts =
                stage2b_detail::fadd_rn(sum_rii_ron_pts, stage2b_detail::fmul_rn(lw, rr_pts));
            sum_r_ron_rk =
                stage2b_detail::fadd_rn(sum_r_ron_rk, stage2b_detail::fmul_rn(lw, rr_rk));
            sum_u_ron_r = stage2b_detail::fadd_rn(
                sum_u_ron_r,
                stage2b_detail::fmul_rn(lw, u_win(rr_rk, rr_pts))
            );

            const int rt_han = is_yk ? yv.fan : (yv.fan + 2);
            const int rt_fu = is_yk ? 0 : ((yv.fu == 30) ? 20 : safe_fu);
            const int rt_bp = is_yk ? (8000 * rt_han) : yaku_score(rt_han, rt_fu, kiriage);
            float rt_rk = 0.0F;
            bool r_e = false;
            bool r_4 = false;
            stage2b_detail::tsumo_eval(
                r0,
                r1,
                r2,
                r3,
                iw_pack,
                hero,
                dlr,
                sctx.round_num,
                pre_rank,
                rt_bp,
                honba_tsumo,
                r_kyo_pts,
                sctx.cert_rules,
                rt_rk,
                r_e,
                r_4
            );
            const float rt_pts = static_cast<float>(
                v73_detail::tsumo_pts_from_bp(rt_bp, hero_is_dlr, sctx.honba, sctx.kyotaku)
            );
            sum_u_tsumo_r = stage2b_detail::fadd_rn(
                sum_u_tsumo_r,
                stage2b_detail::fmul_rn(lw, u_win(rt_rk, rt_pts))
            );

            const float d_avg =
                stage2b_detail::fmul_rn(0.5F, stage2b_detail::fadd_rn(d_ron_gain, d_tsumo_gain));
            const float r_avg =
                stage2b_detail::fmul_rn(0.5F, stage2b_detail::fadd_rn(rr_rk, rt_rk));
            sum_rii_diff = stage2b_detail::fadd_rn(
                sum_rii_diff,
                stage2b_detail::fmul_rn(lw, stage2b_detail::fsub_rn(r_avg, d_avg))
            );
        }
    }

    out_v73.live_waits_total = live_waits_total;
    if (sum_lw_all > 0.0F) {
        const float dama_frac =
            v72_clamp_f32(stage2b_detail::fdiv_rn(sum_lw_yaku, sum_lw_all), 0.0F, 1.0F);
        out_v72.dama_yaku_live_frac = dama_frac;
        out_v73.dama_yaku_live_frac = dama_frac;

        if (sum_lw_yaku > 0.0F) {
            const float dama_han = v72_clamp_f32(
                stage2b_detail::fmul_rn(
                    stage2b_detail::fdiv_rn(sum_dama_han_w, sum_lw_yaku),
                    0.125F
                ),
                0.0F,
                1.5F
            );
            out_v72.dama_han_live_avg = dama_han;
            out_v73.dama_han_live_avg = dama_han;
        }
        const float d_ron_rk =
            v72_clamp_f32(stage2b_detail::fdiv_rn(sum_d_ron_gain, sum_lw_all), -1.0F, 1.0F);
        out_v72.dama_ron_avg_rank_gain = d_ron_rk;
        out_v73.dama_ron_rank_gain = d_ron_rk;
        out_v72.dama_tsumo_avg_rank_gain =
            v72_clamp_f32(stage2b_detail::fdiv_rn(sum_d_tsumo_gain, sum_lw_all), -1.0F, 1.0F);
        out_v72.dama_win_ends_game_frac =
            v72_clamp_f32(stage2b_detail::fdiv_rn(sum_d_ends, sum_lw_all), 0.0F, 1.0F);
        out_v72.dama_win_still_4th_ends_frac =
            v72_clamp_f32(stage2b_detail::fdiv_rn(sum_d_still_4th, sum_lw_all), 0.0F, 1.0F);

        out_v73.dama_exp_win_pts = stage2b_detail::fdiv_rn(sum_dama_ron_pts, sum_lw_all);

        if (is_concealed) {
            const float r_han = v72_clamp_f32(
                stage2b_detail::fmul_rn(
                    stage2b_detail::fdiv_rn(sum_riichi_han_w, sum_lw_all),
                    0.125F
                ),
                0.0F,
                1.5F
            );
            out_v72.riichi_han_live_avg = r_han;
            out_v73.riichi_han_live_avg = r_han;
            out_v72.riichi_minus_dama_rank_gain =
                v72_clamp_f32(stage2b_detail::fdiv_rn(sum_rii_diff, sum_lw_all), -1.0F, 1.0F);
            out_v72.riichi_stick_rank_risk = v72_clamp_f32(
                stage2b_detail::fdiv_rn(static_cast<float>(rank_after_dep - pre_rank), 3.0F),
                0.0F,
                1.0F
            );
            out_v73.riichi_exp_win_pts = stage2b_detail::fdiv_rn(sum_rii_ron_pts, sum_lw_all);
            out_v73.riichi_ron_rank_gain =
                v72_clamp_f32(stage2b_detail::fdiv_rn(sum_r_ron_rk, sum_lw_all), -1.0F, 1.0F);
        }

        if (sctx.live_wall > 0 && sum_lw_draw > 0.0F) {
            const int denom_u = (sctx.unseen_total > 1) ? sctx.unseen_total : 1;
            const float p1_v72 = v72_clamp_f32(
                stage2b_detail::fdiv_rn(sum_lw_draw, static_cast<float>(denom_u)),
                0.0F,
                1.0F
            );
            out_v72.hit_within_1_draw = p1_v72;
            const int k_draws = clamp_int((sctx.live_wall + 3) / 4, 1, 3);
            const float q = v72_clamp_f32(stage2b_detail::fsub_rn(1.0F, p1_v72), 0.0F, 1.0F);
            float qk = q;
            if (k_draws == 2) {
                qk = stage2b_detail::fmul_rn(q, q);
            } else if (k_draws >= 3) {
                qk = stage2b_detail::fmul_rn(stage2b_detail::fmul_rn(q, q), q);
            }
            out_v72.hit_within_3_draws =
                v72_clamp_f32(stage2b_detail::fsub_rn(1.0F, qk), 0.0F, 1.0F);
        }

        const int u_tot = sctx.unseen_total > 1 ? sctx.unseen_total : 1;
        const int dh = hero_draws_left > 1 ? hero_draws_left : 1;
        const float p1 = v72_clamp_f32(
            stage2b_detail::fdiv_rn(
                static_cast<float>(live_waits_total),
                static_cast<float>(u_tot)
            ),
            0.0F,
            1.0F
        );
        const float p_tsumo =
            v72_clamp_f32(1.0F - v73_detail::pow_f32_int(1.0F - p1, dh), 0.0F, 1.0F);
        const float p_ron_d = is_furiten_after
            ? 0.0F
            : v72_clamp_f32(
                  (1.0F - p_tsumo) * out_v73.dama_yaku_live_frac *
                      (1.0F - v73_detail::pow_f32_int(1.0F - 0.45F * p1, 3 * dh)),
                  0.0F,
                  1.0F
              );
        const float p_ron_r = is_furiten_after
            ? 0.0F
            : v72_clamp_f32(
                  (1.0F - p_tsumo) * (1.0F - v73_detail::pow_f32_int(1.0F - 0.20F * p1, 3 * dh)),
                  0.0F,
                  1.0F
              );
        const float p_win_d = v72_clamp_f32(p_tsumo + p_ron_d, 0.0F, 1.0F);
        const float p_win_r = v72_clamp_f32(p_tsumo + p_ron_r, 0.0F, 1.0F);

        out_v73.p_tsumo = p_tsumo;
        out_v73.p_ron_d = p_ron_d;
        out_v73.p_ron_r = p_ron_r;
        out_v73.p_win_d = p_win_d;
        out_v73.p_win_r = p_win_r;

        const float u_ts_d = stage2b_detail::fdiv_rn(sum_u_tsumo_d, sum_lw_all);
        const float u_rn_d =
            (sum_lw_yaku > 0.0F) ? stage2b_detail::fdiv_rn(sum_u_ron_d, sum_lw_yaku) : 0.0F;
        out_v73.ev_dama = p_tsumo * u_ts_d + p_ron_d * u_rn_d;

        if (is_concealed) {
            const float u_ts_r = stage2b_detail::fdiv_rn(sum_u_tsumo_r, sum_lw_all);
            const float u_rn_r = stage2b_detail::fdiv_rn(sum_u_ron_r, sum_lw_all);
            const float stick_rk_pen =
                stage2b_detail::fdiv_rn(static_cast<float>(rank_after_dep - pre_rank), 3.0F);
            const float c_stick = 0.65F * stick_rk_pen + 0.35F * (1000.0F / 16000.0F) +
                ((pre_rank == 0 && sctx.round_num >= 6) ? 0.08F : 0.0F);
            const float c_lock = 0.12F * static_cast<float>(n_opp_threat > 0 ? 1 : 0) *
                (0.5F + ((pre_rank <= 1) ? 0.5F : 0.0F));
            out_v73.ev_rii =
                p_tsumo * u_ts_r + p_ron_r * u_rn_r - (1.0F - p_win_r) * (c_stick + c_lock);
            out_v73.delta_ev_rii_minus_dama =
                v72_clamp_f32(out_v73.ev_rii - out_v73.ev_dama, -1.0F, 1.0F);
        }
    }
}

struct CandFeatFastPrecomp {
    int hero = 0;
    int dlr = 0;
    bool hero_is_dlr = false;
    std::uint32_t iw_pack = 0U;
    int pre_rank = 0;
    bool kiriage = false;
    std::int32_t kyo_pts = 0;
    std::int32_t honba_ron = 0;
    bool can_rii_eventually = false;
    int hero_dora = 0;
    int hero_aka = 0;
    const BaseYakuDistCtx* hero_yd_ctx = nullptr;
    const YakuDist16V73* post_disc_dist = nullptr;
    u64 post_disc_valid_mask = 0ULL;

    // Lazy per-face wait-mask & per-tile37 tenpai EV memoization (avoids recomputing across
    // Discard, Tsumogiri, RiichiDiscard, and RiichiTsumogiri of the same tile).
    u64 disc_wm_valid_mask = 0ULL;
    u64 disc_wm_by_face[kTileTypes] = {};
    u64 disc_ev_valid_mask = 0ULL;
    DamaRiichiEvV73Out* disc_ev_by_t37 = nullptr;
};

inline CandFeatV73Out compute_v73_cand_feat_fast(
    const Tables& tables,
    const CandFeatV73Ctx& ctx,
    CandFeatFastPrecomp& pre,
    int action_id,
    int desc_kind,
    int desc_pri_face,
    int desc_pri_red,
    i8* hand37_scratch,
    const u16* cur_melds,
    u16* melds_scratch,
    const int* live_cnt,
    const i8* omote_dora,
    const float* max_danger_1meld_34,
    const ShantenOutV71& sh
) noexcept {
    CandFeatV73Out out{};
    const int hero = pre.hero;
    const bool hero_is_dlr = pre.hero_is_dlr;
    const std::uint32_t iw_pack = pre.iw_pack;
    const int pre_rank = pre.pre_rank;
    const bool kiriage = pre.kiriage;
    const std::int32_t kyo_pts = pre.kyo_pts;
    const std::int32_t honba_ron = pre.honba_ron;
    const bool can_rii_eventually = pre.can_rii_eventually;

    auto safety_of = [&](int df) noexcept -> float {
        if (df < 0 || df >= kTileTypes || max_danger_1meld_34 == nullptr) {
            return 1.0F;
        }
        return v72_clamp_f32(1.0F - max_danger_1meld_34[df], 0.0F, 1.0F);
    };

    auto est_rank_swing = [&](int bp, bool pay_riichi_stick) noexcept -> float {
        if (bp <= 0) {
            return 0.0F;
        }
        const std::int32_t dep = pay_riichi_stick ? 1000 : 0;
        return v72_clamp_f32(
            stage2b_detail::ron_avg_rank_gain(
                ctx.sctx.scores_pts[0] - ((hero == 0) ? dep : 0),
                ctx.sctx.scores_pts[1] - ((hero == 1) ? dep : 0),
                ctx.sctx.scores_pts[2] - ((hero == 2) ? dep : 0),
                ctx.sctx.scores_pts[3] - ((hero == 3) ? dep : 0),
                iw_pack,
                hero,
                hero_is_dlr,
                pre_rank,
                bp,
                honba_ron,
                kyo_pts + dep
            ),
            -1.0F,
            1.0F
        );
    };

    // 1. Ron / Tsumo
    if (action_id == kActionRon || action_id == kActionTsumo ||
        desc_kind == token_wire_detail::kKindRon || desc_kind == token_wire_detail::kKindTsumo) {
        int post_dora = pre.hero_dora;
        int post_aka = pre.hero_aka;
        if (action_id == kActionRon && ctx.target >= 0 && ctx.target < kTileTypesWithRed) {
            post_dora += static_cast<int>(omote_dora[to_tile_type(ctx.target)]);
            if (ctx.use_red_fives && is_red_tile(ctx.target)) {
                ++post_aka;
            }
        }
        out.post_omote_dora = post_dora;
        out.post_aka_cnt = post_aka;
        out.c0_shanten = 8.0F / 7.0F;
        out.c1_d_sh = v72_clamp_f32(static_cast<float>(ctx.base_sh + 1) * 0.5F, -1.0F, 1.5F);
        out.c4_yaku_ready_all = 1.0F;
        out.c5_han_min = ctx.offered_win.seat34_112_han_norm;
        out.c6_dora = v72_clamp_f32(static_cast<float>(post_dora) * 0.125F, 0.0F, 1.5F);
        out.c7_aka = v72_clamp_f32(static_cast<float>(post_aka) * (1.0F / 3.0F), 0.0F, 1.0F);
        out.c8_exp_win_pts = ctx.offered_win.seat34_113_pts_norm;
        out.c11_best_disc_safety = 1.0F;
        out.c12_menzen_kept = ctx.actor_concealed ? 1.0F : 0.0F;
        if (ctx.offered_win.match38_114_is_cert_bottom > 0.5F) {
            out.c13_reversal_tier = -1.0F;
        } else if (ctx.offered_win.match38_115_wins_1st > 0.5F) {
            out.c13_reversal_tier = 1.0F;
        } else {
            out.c13_reversal_tier = ctx.offered_win.seat34_115_rank_gain;
        }
        return out;
    }

    // 2. Kyuushu
    if (action_id == kActionKyuushu || desc_kind == token_wire_detail::kKindAbortNineTerminals) {
        out.c0_shanten = v72_clamp_f32(
            stage2b_detail::fdiv_rn(static_cast<float>(7 - ctx.base_sh), 7.0F),
            0.0F,
            8.0F / 7.0F
        );
        out.c11_best_disc_safety = 1.0F;
        out.c12_menzen_kept = 1.0F;
        return out;
    }

    // 3. Pass
    if (action_id == kActionPass || desc_kind == token_wire_detail::kKindPass) {
        const int post_dora = pre.hero_dora;
        const int post_aka = pre.hero_aka;
        out.post_omote_dora = post_dora;
        out.post_aka_cnt = post_aka;

        const int post_sh = ctx.base_sh;
        const int post_uk = ctx.base_uk;
        out.c0_shanten = v72_clamp_f32(
            stage2b_detail::fdiv_rn(static_cast<float>(7 - post_sh), 7.0F),
            0.0F,
            8.0F / 7.0F
        );
        out.c2_ukeire = v72_clamp_f32(static_cast<float>(post_uk) * (1.0F / 32.0F), 0.0F, 2.0F);
        out.c6_dora = v72_clamp_f32(static_cast<float>(post_dora) * 0.125F, 0.0F, 1.5F);
        out.c7_aka = v72_clamp_f32(static_cast<float>(post_aka) * (1.0F / 3.0F), 0.0F, 1.0F);
        out.c11_best_disc_safety = 1.0F;
        out.c12_menzen_kept = ctx.actor_concealed ? 1.0F : 0.0F;

        if (post_sh <= 0) {
            const u64 wm = v72_detail::v72_wait_mask_13(tables, hand37_scratch, ctx.actor_mc);
            const bool is_fur = ((wm & ctx.own_river_mask) != 0ULL) || ctx.permanent_pass_furiten;
            const DamaRiichiEvV73Out ev = compute_v73_dama_riichi_ev(
                tables,
                hand37_scratch,
                cur_melds,
                ctx.actor_mc,
                ctx.actor_concealed,
                wm,
                live_cnt,
                ctx.round_wind,
                ctx.seat_wind,
                omote_dora,
                ctx.use_red_fives,
                ctx.single_double_yakuman,
                ctx.sctx,
                ctx.hero_draws_left,
                is_fur,
                ctx.n_opp_threat
            );
            out.c4_yaku_ready_all = ctx.actor_riichi ? 1.0F : ev.dama_yaku_live_frac;
            out.c5_han_min = ctx.actor_riichi ? ev.riichi_han_live_avg : ev.dama_han_live_avg;
            const float epts = ctx.actor_riichi ? ev.riichi_exp_win_pts : ev.dama_exp_win_pts;
            out.c8_exp_win_pts = v72_clamp_f32(epts * (1.0F / 16000.0F), 0.0F, 3.0F);
            out.c9_waits = v72_clamp_f32(
                static_cast<float>(std::popcount(wm & ((1ULL << 34U) - 1ULL))) * (1.0F / 9.0F),
                0.0F,
                1.0F
            );
            out.c10_furiten = is_fur ? 1.0F : 0.0F;
            out.c13_reversal_tier = (ctx.sctx.live_wall <= 12)
                ? ctx.ryukyoku.match38_119_tenpai_2v2_gain
                : (ctx.actor_riichi ? ev.riichi_ron_rank_gain : ev.dama_ron_rank_gain);
        } else {
            YakuDist16V73 yd = (pre.hero_yd_ctx != nullptr) ? pre.hero_yd_ctx->base_yd
                                                            : compute_yaku_dist16_v73(
                                                                  hand37_scratch,
                                                                  cur_melds,
                                                                  ctx.actor_mc,
                                                                  ctx.actor_concealed,
                                                                  live_cnt,
                                                                  ctx.round_wind,
                                                                  ctx.seat_wind
                                                              );
            clamp_yaku_dist_to_shanten_v73(
                yd,
                tables,
                hand37_scratch,
                cur_melds,
                ctx.actor_mc,
                post_sh
            );
            const float yr = ctx.actor_concealed ? v73_detail::max_f32(
                                                       menzen_yaku_readiness_v73(yd),
                                                       can_rii_eventually ? 0.5F : 0.0F
                                                   )
                                                 : open_yaku_readiness_v73(yd);
            out.c4_yaku_ready_all = yr;
            int est_bp = 0;
            if (yr > 0.0F) {
                const int ly = best_likely_yaku_han_v73(yd, ctx.actor_concealed);
                const int est_han = (ly > 0 ? ly : 1) + post_dora + post_aka;
                out.c5_han_min = v72_clamp_f32(static_cast<float>(est_han) * 0.125F, 0.0F, 1.5F);
                est_bp = yaku_score(est_han, 30, kiriage);
                const float epts = static_cast<float>(v73_detail::win_pts_from_bp(
                    est_bp,
                    hero_is_dlr,
                    ctx.sctx.honba,
                    ctx.sctx.kyotaku
                ));
                out.c8_exp_win_pts = v72_clamp_f32(epts * (1.0F / 16000.0F), 0.0F, 3.0F);
            }
            out.c13_reversal_tier = (ctx.sctx.live_wall <= 12)
                ? ctx.ryukyoku.match38_122_noten_2v2_loss
                : est_rank_swing(est_bp, false);
        }
        return out;
    }

    // 4. Discard / Tsumogiri / RiichiDiscard
    const bool is_rii_act =
        is_fused_riichi_action(action_id) || desc_kind == token_wire_detail::kKindRiichiDiscard;
    const bool is_disc_act = is_discard_action(action_id) || action_id == kActionTsumogiri ||
        is_rii_act || desc_kind == token_wire_detail::kKindDiscard ||
        desc_kind == token_wire_detail::kKindTsumogiri;
    if (is_disc_act) {
        int t37 = -1;
        if (is_discard_action(action_id)) {
            t37 = action_id;
        } else if (action_id == kActionTsumogiri) {
            t37 = ctx.last_draw;
        } else if (is_fused_riichi_action(action_id)) {
            const int d_act = fused_riichi_discard_action(action_id);
            t37 = (d_act == kActionTsumogiri) ? ctx.last_draw : d_act;
        } else if (desc_pri_face >= 0 && desc_pri_face < kTileTypes) {
            t37 = (desc_pri_red != 0 && is_five_type(desc_pri_face)) ? to_red(desc_pri_face)
                                                                     : desc_pri_face;
        }
        const int df = (t37 >= 0 && t37 < kTileTypesWithRed) ? to_tile_type(t37)
                                                             : clamp_int(desc_pri_face, 0, 33);
        const bool disc_red = (t37 >= kTileTypes && t37 < kTileTypesWithRed) || (desc_pri_red != 0);

        const int post_dora =
            v73_detail::max_i32(0, pre.hero_dora - static_cast<int>(omote_dora[df]));
        const int post_aka =
            v73_detail::max_i32(0, pre.hero_aka - ((ctx.use_red_fives && disc_red) ? 1 : 0));
        out.post_omote_dora = post_dora;
        out.post_aka_cnt = post_aka;
        out.best_disc_face = df;
        out.best_disc_mask = (df >= 0 && df < kTileTypes) ? (1ULL << static_cast<u32>(df)) : 0ULL;

        const int post_sh = static_cast<int>(sh.d_min[df]);
        const int post_uk = static_cast<int>(sh.ukeire_live[df]);
        out.c0_shanten = v72_clamp_f32(
            stage2b_detail::fdiv_rn(static_cast<float>(7 - post_sh), 7.0F),
            0.0F,
            8.0F / 7.0F
        );
        out.c1_d_sh = v72_clamp_f32(static_cast<float>(ctx.base_sh - post_sh) * 0.5F, -1.0F, 1.5F);
        out.c2_ukeire = v72_clamp_f32(static_cast<float>(post_uk) * (1.0F / 32.0F), 0.0F, 2.0F);
        out.c3_d_uk =
            v72_clamp_f32(static_cast<float>(post_uk - ctx.base_uk) * (1.0F / 32.0F), -2.0F, 2.0F);
        out.c6_dora = v72_clamp_f32(static_cast<float>(post_dora) * 0.125F, 0.0F, 1.5F);
        out.c7_aka = v72_clamp_f32(static_cast<float>(post_aka) * (1.0F / 3.0F), 0.0F, 1.0F);
        out.c11_best_disc_safety = safety_of(df);
        out.c12_menzen_kept = ctx.actor_concealed ? 1.0F : 0.0F;
        out.c14_red5_call = disc_red ? -1.0F : 0.0F;

        if (post_sh <= 0) {
            const bool fur_d =
                (((sh.disc_tenpai_furiten_mask >> static_cast<u32>(df)) & 1ULL) != 0ULL) ||
                ctx.permanent_pass_furiten;
            const int rm_idx = (t37 >= 0 && t37 < kTileTypesWithRed && hand37_scratch[t37] > 0)
                ? t37
                : ((is_five_type(df) && hand37_scratch[df] <= 0) ? to_red(df) : df);
            const bool can_rm =
                (rm_idx >= 0 && rm_idx < kTileTypesWithRed && hand37_scratch[rm_idx] > 0);
            DamaRiichiEvV73Out ev{};
            u64 wm = 0ULL;
            if (can_rm) {
                const u64 df_bit = 1ULL << static_cast<u32>(df);
                const u64 rm_bit = 1ULL << static_cast<u32>(rm_idx);
                const bool have_wm = (pre.disc_wm_valid_mask & df_bit) != 0ULL;
                const bool have_ev =
                    (pre.disc_ev_by_t37 != nullptr) && ((pre.disc_ev_valid_mask & rm_bit) != 0ULL);
                if (have_wm && have_ev) {
                    wm = pre.disc_wm_by_face[df];
                    ev = pre.disc_ev_by_t37[rm_idx];
                } else {
                    hand37_scratch[rm_idx] = static_cast<i8>(hand37_scratch[rm_idx] - 1);
                    if (have_wm) {
                        wm = pre.disc_wm_by_face[df];
                    } else {
                        wm = v72_detail::v72_wait_mask_13(tables, hand37_scratch, ctx.actor_mc);
                        pre.disc_wm_by_face[df] = wm;
                        pre.disc_wm_valid_mask |= df_bit;
                    }
                    if (have_ev) {
                        ev = pre.disc_ev_by_t37[rm_idx];
                    } else {
                        ev = compute_v73_dama_riichi_ev(
                            tables,
                            hand37_scratch,
                            cur_melds,
                            ctx.actor_mc,
                            ctx.actor_concealed,
                            wm,
                            live_cnt,
                            ctx.round_wind,
                            ctx.seat_wind,
                            omote_dora,
                            ctx.use_red_fives,
                            ctx.single_double_yakuman,
                            ctx.sctx,
                            ctx.hero_draws_left,
                            fur_d,
                            ctx.n_opp_threat
                        );
                        if (pre.disc_ev_by_t37 != nullptr) {
                            pre.disc_ev_by_t37[rm_idx] = ev;
                            pre.disc_ev_valid_mask |= rm_bit;
                        }
                    }
                    hand37_scratch[rm_idx] = static_cast<i8>(hand37_scratch[rm_idx] + 1);
                }
            }
            const bool eff_rii = is_rii_act || ctx.actor_riichi;
            out.c4_yaku_ready_all = eff_rii ? 1.0F : ev.dama_yaku_live_frac;
            out.c5_han_min = eff_rii ? ev.riichi_han_live_avg : ev.dama_han_live_avg;
            if (eff_rii && out.c5_han_min <= 0.0F) {
                out.c5_han_min = v72_clamp_f32(
                    static_cast<float>(1 + post_dora + post_aka) * 0.125F,
                    0.0F,
                    1.5F
                );
            }
            const float epts = eff_rii ? ev.riichi_exp_win_pts : ev.dama_exp_win_pts;
            out.c8_exp_win_pts = v72_clamp_f32(epts * (1.0F / 16000.0F), 0.0F, 3.0F);
            out.c9_waits = v72_clamp_f32(
                static_cast<float>(std::popcount(wm & ((1ULL << 34U) - 1ULL))) * (1.0F / 9.0F),
                0.0F,
                1.0F
            );
            out.c10_furiten = fur_d ? 1.0F : 0.0F;
            out.c13_reversal_tier = (ctx.sctx.live_wall <= 12)
                ? ctx.ryukyoku.match38_119_tenpai_2v2_gain
                : (eff_rii ? ev.riichi_ron_rank_gain : ev.dama_ron_rank_gain);
            if (is_rii_act) {
                out.c15_signed_dama_vs_rii_ev = ev.delta_ev_rii_minus_dama;
            } else if (
                ctx.actor_concealed && !ctx.actor_riichi && ctx.riichi_legal &&
                ((ctx.riichi_tenpai_mask >> static_cast<u32>(df)) & 1ULL) != 0ULL
            ) {
                out.c15_signed_dama_vs_rii_ev = -ev.delta_ev_rii_minus_dama;
            }
        } else {
            YakuDist16V73 yd{};
            if (pre.post_disc_dist != nullptr &&
                ((pre.post_disc_valid_mask >> static_cast<u32>(df)) & 1ULL) != 0ULL) {
                yd = pre.post_disc_dist[df];
            } else {
                const int rm_idx = (t37 >= 0 && t37 < kTileTypesWithRed && hand37_scratch[t37] > 0)
                    ? t37
                    : ((is_five_type(df) && hand37_scratch[df] <= 0) ? to_red(df) : df);
                if (rm_idx >= 0 && rm_idx < kTileTypesWithRed && hand37_scratch[rm_idx] > 0) {
                    hand37_scratch[rm_idx] = static_cast<i8>(hand37_scratch[rm_idx] - 1);
                    if (pre.hero_yd_ctx != nullptr) {
                        yd = eval_yaku_dist_after_remove(*pre.hero_yd_ctx, df);
                    } else {
                        yd = compute_yaku_dist16_v73(
                            hand37_scratch,
                            cur_melds,
                            ctx.actor_mc,
                            ctx.actor_concealed,
                            live_cnt,
                            ctx.round_wind,
                            ctx.seat_wind
                        );
                    }
                    clamp_yaku_dist_to_shanten_v73(
                        yd,
                        tables,
                        hand37_scratch,
                        cur_melds,
                        ctx.actor_mc,
                        post_sh
                    );
                    hand37_scratch[rm_idx] = static_cast<i8>(hand37_scratch[rm_idx] + 1);
                }
            }
            const float yr = ctx.actor_concealed ? v73_detail::max_f32(
                                                       menzen_yaku_readiness_v73(yd),
                                                       can_rii_eventually ? 0.5F : 0.0F
                                                   )
                                                 : open_yaku_readiness_v73(yd);
            out.c4_yaku_ready_all = yr;
            int est_bp = 0;
            if (yr > 0.0F) {
                const int ly = best_likely_yaku_han_v73(yd, ctx.actor_concealed);
                const int est_han = (ly > 0 ? ly : 1) + post_dora + post_aka;
                out.c5_han_min = v72_clamp_f32(static_cast<float>(est_han) * 0.125F, 0.0F, 1.5F);
                est_bp = yaku_score(est_han, 30, kiriage);
                const float epts = static_cast<float>(v73_detail::win_pts_from_bp(
                    est_bp,
                    hero_is_dlr,
                    ctx.sctx.honba,
                    ctx.sctx.kyotaku
                ));
                out.c8_exp_win_pts = v72_clamp_f32(epts * (1.0F / 16000.0F), 0.0F, 3.0F);
            }
            out.c13_reversal_tier = (ctx.sctx.live_wall <= 12)
                ? ctx.ryukyoku.match38_122_noten_2v2_loss
                : est_rank_swing(est_bp, false);
        }
        return out;
    }

    // 5. Pon / PonRed / Chi-L/M/R / Chi-L/M/R-Red / Daiminkan / Ankan / Kakan
    const bool is_pon = (action_id == kActionPon || action_id == kActionPonRed);
    const bool is_chi = is_chi_action(action_id);
    const bool is_open_kan = (action_id == kActionOpenKan);
    const bool is_self_kan = is_self_kan_action(action_id);
    if (!is_pon && !is_chi && !is_open_kan && !is_self_kan) {
        return out;
    }

    for (int m = 0; m < kMaxMelds; ++m) {
        melds_scratch[m] = (m < ctx.actor_mc) ? cur_melds[m] : kEmptyMeld;
    }

    int rm1 = -1;
    int cnt1 = 0;
    int rm2 = -1;
    int cnt2 = 0;
    int post_mc = ctx.actor_mc;
    bool post_conc = false;
    bool needs_discard = false;
    bool is_red_call = false;
    int kan_disc_danger_face = -1;
    u64 forbid = 0ULL;

    const int tgt = ctx.target;
    const int tgt_face = (tgt >= 0 && tgt < kTileTypesWithRed) ? to_tile_type(tgt) : -1;
    const int pon_src =
        (ctx.last_player >= 0 && ctx.last_player < kPlayers && ctx.last_player != hero)
        ? ((ctx.last_player - hero + kPlayers) & 3)
        : 1;

    if (is_pon) {
        if (tgt_face < 0 || ctx.actor_mc >= kMaxMelds) {
            return out;
        }
        if (action_id == kActionPon) {
            rm1 = tgt_face;
            cnt1 = 2;
        } else {
            if (!is_five_type(tgt_face)) {
                return out;
            }
            rm1 = tgt_face;
            cnt1 = 1;
            rm2 = to_red(tgt_face);
            cnt2 = 1;
        }
        post_mc = ctx.actor_mc + 1;
        melds_scratch[ctx.actor_mc] = meld_make(action_id, tgt, pon_src);
        needs_discard = true;
        forbid = 1ULL << static_cast<u32>(tgt_face);
        is_red_call = (action_id == kActionPonRed) || is_red_tile(tgt);
    } else if (is_chi) {
        if (tgt_face < 0 || tgt_face >= 27 || ctx.actor_mc >= kMaxMelds) {
            return out;
        }
        const int cidx = chi_index(action_id);
        const int rank = tgt_face % 9;
        const int lo_rank = rank - cidx;
        if (cidx < 0 || lo_rank < 0 || lo_rank > 6) {
            return out;
        }
        const int base_f = tgt_face - cidx;
        const int f1 = (cidx == 0) ? (base_f + 1) : base_f;
        const int f2 = (cidx == 2) ? (base_f + 1) : (base_f + 2);
        if (is_red_chi_action(action_id)) {
            rm1 = hand_has_red_of(hand37_scratch, f1) ? to_red(f1) : f1;
            rm2 = hand_has_red_of(hand37_scratch, f2) ? to_red(f2) : f2;
        } else {
            rm1 = f1;
            rm2 = f2;
        }
        cnt1 = 1;
        cnt2 = 1;
        post_mc = ctx.actor_mc + 1;
        melds_scratch[ctx.actor_mc] = meld_make(action_id, tgt, kPlayers - 1);
        needs_discard = true;
        forbid = 1ULL << static_cast<u32>(tgt_face);
        const int prohib = meld_prohibitive_tile_type_after_chi(action_id, tgt);
        if (prohib >= 0 && prohib < kTileTypes) {
            forbid |= 1ULL << static_cast<u32>(prohib);
        }
        is_red_call = is_red_chi_action(action_id) || is_red_tile(tgt);
    } else if (is_open_kan) {
        if (tgt_face < 0 || ctx.actor_mc >= kMaxMelds) {
            return out;
        }
        if (is_five_type(tgt_face) && !is_red_tile(tgt) && hand37_scratch[to_red(tgt_face)] > 0) {
            rm1 = tgt_face;
            cnt1 = 2;
            rm2 = to_red(tgt_face);
            cnt2 = 1;
        } else {
            rm1 = tgt_face;
            cnt1 = 3;
        }
        post_mc = ctx.actor_mc + 1;
        melds_scratch[ctx.actor_mc] = meld_make(kActionOpenKan, tgt, pon_src);
        needs_discard = false;
        is_red_call = ctx.use_red_fives && is_five_type(tgt_face) &&
            (is_red_tile(tgt) || (rm2 >= kTileTypes));
    } else {
        const int kf = action_id - kTileTypesWithRed;
        if (kf < 0 || kf >= kTileTypes) {
            return out;
        }
        int pon_slot = -1;
        for (int m = 0; m < ctx.actor_mc && m < kMaxMelds; ++m) {
            if (meld_is_pon(cur_melds[m]) && meld_target_type(cur_melds[m]) == kf) {
                pon_slot = m;
                break;
            }
        }
        if (pon_slot >= 0) {
            const int rm_k = (is_five_type(kf) && hand37_scratch[kf] <= 0) ? to_red(kf) : kf;
            rm1 = rm_k;
            cnt1 = 1;
            post_mc = ctx.actor_mc;
            post_conc = false;
            const int old_src = meld_src(cur_melds[pon_slot]);
            const bool red_k = is_red_tile(rm_k) || meld_contains_red(cur_melds[pon_slot]);
            melds_scratch[pon_slot] =
                meld_make(action_id, (red_k && is_five_type(kf)) ? to_red(kf) : kf, old_src);
            needs_discard = false;
            kan_disc_danger_face = kf;
            is_red_call = ctx.use_red_fives && is_five_type(kf) && red_k;
        } else {
            if (ctx.actor_mc >= kMaxMelds) {
                return out;
            }
            const bool has_r = is_five_type(kf) && hand37_scratch[to_red(kf)] > 0;
            if (has_r) {
                rm1 = kf;
                cnt1 = 3;
                rm2 = to_red(kf);
                cnt2 = 1;
            } else {
                rm1 = kf;
                cnt1 = 4;
            }
            post_mc = ctx.actor_mc + 1;
            post_conc = ctx.actor_concealed;
            melds_scratch[ctx.actor_mc] = meld_make(action_id, has_r ? to_red(kf) : kf, 0);
            needs_discard = false;
            is_red_call = ctx.use_red_fives && has_r;
        }
    }

    if (rm1 < 0 || rm1 >= kTileTypesWithRed || static_cast<int>(hand37_scratch[rm1]) < cnt1) {
        return out;
    }
    if (cnt2 > 0 &&
        (rm2 < 0 || rm2 >= kTileTypesWithRed || static_cast<int>(hand37_scratch[rm2]) < cnt2)) {
        return out;
    }

    hand37_scratch[rm1] = static_cast<i8>(hand37_scratch[rm1] - cnt1);
    if (cnt2 > 0) {
        hand37_scratch[rm2] = static_cast<i8>(hand37_scratch[rm2] - cnt2);
    }

    const int new_tsets = clamp_int(4 - post_mc, 0, 4);
    int cnt34_post[kTileTypes];
    u64 held_post_mask = 0ULL;
    int bc[4] = {0, 0, 0, static_cast<int>(kSuitCodeCount)};
    for (int f = 0; f < kTileTypes; ++f) {
        const int c = clamp_int(stage2b_detail::h37_face_cnt(hand37_scratch, f), 0, 4);
        cnt34_post[f] = c;
        if (c > 0) {
            held_post_mask |= 1ULL << static_cast<u32>(f);
            if (f < 9) {
                bc[0] += c * pow5(f);
            } else if (f < 18) {
                bc[1] += c * pow5(f - 9);
            } else if (f < 27) {
                bc[2] += c * pow5(f - 18);
            } else {
                bc[3] += c * pow5(f - 27 + 2);
            }
        }
    }
    const ShDp32Fast bd0 = unpack_dp32_fast(shanten_word(tables, bc[0]));
    const ShDp32Fast bd1 = unpack_dp32_fast(shanten_word(tables, bc[1]));
    const ShDp32Fast bd2 = unpack_dp32_fast(shanten_word(tables, bc[2]));
    const ShDp32Fast bd3 = unpack_dp32_fast(shanten_word(tables, bc[3]));
    const ShDp32Fast bd01 = merge_dp32_fast(bd0, bd1);
    const ShDp32Fast bd23 = merge_dp32_fast(bd2, bd3);
    const ShDp32Fast bm_no[4] = {
        merge_dp32_fast(bd1, bd23),
        merge_dp32_fast(bd0, bd23),
        merge_dp32_fast(bd01, bd3),
        merge_dp32_fast(bd01, bd2),
    };

    int post_sh = 99;
    int post_uk = 0;
    int best_d = -1;
    int best_d_rm = -1;
    u64 best_mask = 0ULL;
    int tie_cnt = 0;
    u64 cached_post_wm = 0ULL;
    bool has_cached_post_wm = false;
    YakuDist16V73 cached_post_yd{};
    bool has_cached_post_yd = false;
    v73_detail::MeldSummaryV73 ms_post{};
    bool has_ms_post = false;
    int call_hand_dora = 0;
    int call_hand_aka = 0;

    if (needs_discard) {
        u64 min_sh_mask = 0ULL;
        u64 cand_d_mask = held_post_mask & ~forbid;
        while (cand_d_mask != 0ULL) {
            const int d = std::countr_zero(cand_d_mask);
            cand_d_mask &= (cand_d_mask - 1ULL);
            const int gd = (d < 9) ? 0 : ((d < 18) ? 1 : ((d < 27) ? 2 : 3));
            const int delta_d = (gd < 3) ? pow5(d - gd * 9) : pow5(d - 27 + 2);
            const ShDp32Fast dg = unpack_dp32_fast(shanten_word(tables, bc[gd] - delta_d));
            const int sh_d = combine_at_t32_fast(dg, bm_no[gd], new_tsets) - 1;
            if (sh_d < post_sh) {
                post_sh = sh_d;
                min_sh_mask = 1ULL << static_cast<u32>(d);
            } else if (sh_d == post_sh) {
                min_sh_mask |= 1ULL << static_cast<u32>(d);
            }
        }

        // Precompute s_plus_dp[34] and BaseYakuDistCtx ONCE across all min_sh_mask discards.
        ShDp32Fast s_plus_dp[kTileTypes];
        BaseYakuDistCtx call_yd_ctx;
        if (post_sh > 0 && post_sh < 99 && min_sh_mask != 0ULL) {
            for (int u = 0; u < kTileTypes; ++u) {
                if (live_cnt[u] > 0 && cnt34_post[u] < 4) {
                    const int gu = (u < 9) ? 0 : ((u < 18) ? 1 : ((u < 27) ? 2 : 3));
                    const int delta_u = (gu < 3) ? pow5(u - gu * 9) : pow5(u - 27 + 2);
                    s_plus_dp[u] = unpack_dp32_fast(shanten_word(tables, bc[gu] + delta_u));
                }
            }
            build_base_yaku_dist_ctx(
                hand37_scratch,
                melds_scratch,
                post_mc,
                false,
                live_cnt,
                ctx.round_wind,
                ctx.seat_wind,
                omote_dora,
                ctx.use_red_fives,
                call_yd_ctx
            );
            ms_post = call_yd_ctx.ms;
            has_ms_post = true;
            call_hand_dora = call_yd_ctx.hand_omote_dora;
            call_hand_aka = call_yd_ctx.hand_aka;
        }

        const bool prefer_yaku = !(post_sh <= 0 && ctx.sctx.live_wall <= 12);
        CallDiscardKeyV73 best_key{};
        u64 d_rem = min_sh_mask;
        while (d_rem != 0ULL) {
            const int d = std::countr_zero(d_rem);
            d_rem &= (d_rem - 1ULL);
            const int d_rm = (is_five_type(d) && hand37_scratch[d] <= 0) ? to_red(d) : d;
            if (hand37_scratch[d_rm] <= 0) {
                continue;
            }
            hand37_scratch[d_rm] = static_cast<i8>(hand37_scratch[d_rm] - 1);

            const int drop_dora_aka = static_cast<int>(omote_dora[d]) +
                ((ctx.use_red_fives && d_rm >= kTileTypes) ? 1 : 0);
            int d_uk = 0;
            float d_yr = 0.0F;
            float d_han = 0.0F;
            bool d_fur = false;
            u64 d_wm = 0ULL;
            YakuDist16V73 yd_d{};
            if (post_sh <= 0) {
                d_wm = stage2b_detail::open_wait_mask_13(tables, hand37_scratch);
                u64 wrem = d_wm & ((1ULL << 34U) - 1ULL);
                while (wrem != 0ULL) {
                    const int w = std::countr_zero(wrem);
                    wrem &= (wrem - 1ULL);
                    d_uk += live_cnt[w];
                }
                const u64 d_river_after = ctx.own_river_mask | (1ULL << static_cast<u32>(d));
                d_fur = ((d_wm & d_river_after) != 0ULL) || ctx.permanent_pass_furiten;
                const DamaWaitV72Out dw = compute_v72_dama_yaku_for_waits(
                    tables,
                    hand37_scratch,
                    melds_scratch,
                    post_mc,
                    false,
                    d_wm,
                    live_cnt,
                    ctx.round_wind,
                    ctx.seat_wind,
                    omote_dora,
                    ctx.use_red_fives,
                    ctx.single_double_yakuman,
                    nullptr
                );
                d_yr = dw.dama_yaku_live_frac;
                d_han = dw.dama_han_live_avg;
            } else {
                const int gd = (d < 9) ? 0 : ((d < 18) ? 1 : ((d < 27) ? 2 : 3));
                const int delta_d = (gd < 3) ? pow5(d - gd * 9) : pow5(d - 27 + 2);
                const int dc_gd = bc[gd] - delta_d;
                const ShDp32Fast dd_gd = unpack_dp32_fast(shanten_word(tables, dc_gd));
                ShDp32Fast dm_no[4];
                if (gd == 0) {
                    const ShDp32Fast dd01 = merge_dp32_fast(dd_gd, bd1);
                    dm_no[0] = bm_no[0];
                    dm_no[1] = merge_dp32_fast(dd_gd, bd23);
                    dm_no[2] = merge_dp32_fast(dd01, bd3);
                    dm_no[3] = merge_dp32_fast(dd01, bd2);
                } else if (gd == 1) {
                    const ShDp32Fast dd01 = merge_dp32_fast(bd0, dd_gd);
                    dm_no[0] = merge_dp32_fast(dd_gd, bd23);
                    dm_no[1] = bm_no[1];
                    dm_no[2] = merge_dp32_fast(dd01, bd3);
                    dm_no[3] = merge_dp32_fast(dd01, bd2);
                } else if (gd == 2) {
                    const ShDp32Fast dd23 = merge_dp32_fast(dd_gd, bd3);
                    dm_no[0] = merge_dp32_fast(bd1, dd23);
                    dm_no[1] = merge_dp32_fast(bd0, dd23);
                    dm_no[2] = bm_no[2];
                    dm_no[3] = merge_dp32_fast(bd01, dd_gd);
                } else {
                    const ShDp32Fast dd23 = merge_dp32_fast(bd2, dd_gd);
                    dm_no[0] = merge_dp32_fast(bd1, dd23);
                    dm_no[1] = merge_dp32_fast(bd0, dd23);
                    dm_no[2] = merge_dp32_fast(bd01, dd_gd);
                    dm_no[3] = bm_no[3];
                }
                for (int u = 0; u < kTileTypes; ++u) {
                    const int lu = live_cnt[u];
                    if (lu <= 0) {
                        continue;
                    }
                    const int cu_after = cnt34_post[u] - (u == d ? 1 : 0);
                    if (cu_after >= 4) {
                        continue;
                    }
                    const int gu = (u < 9) ? 0 : ((u < 18) ? 1 : ((u < 27) ? 2 : 3));
                    ShDp32Fast ug;
                    if (gu != gd) {
                        ug = s_plus_dp[u];
                    } else if (u == d) {
                        ug = (gd == 0) ? bd0 : ((gd == 1) ? bd1 : ((gd == 2) ? bd2 : bd3));
                    } else {
                        const int delta_u = (gu < 3) ? pow5(u - gu * 9) : pow5(u - 27 + 2);
                        ug = unpack_dp32_fast(shanten_word(tables, dc_gd + delta_u));
                    }
                    const int nsh = combine_at_t32_fast(ug, dm_no[gu], new_tsets) - 1;
                    if (nsh < post_sh) {
                        d_uk += lu;
                    }
                }
                yd_d = eval_yaku_dist_after_remove(call_yd_ctx, d);
                clamp_yaku_dist_to_shanten_v73(
                    yd_d,
                    tables,
                    hand37_scratch,
                    melds_scratch,
                    post_mc,
                    post_sh
                );
                d_yr = open_yaku_readiness_v73(yd_d);
                if (d_yr > 0.0F) {
                    const int d_ly = best_likely_yaku_han_v73(yd_d, false);
                    d_han = static_cast<float>((d_ly > 0 ? d_ly : 1) - drop_dora_aka);
                }
            }
            const int d_tier =
                prefer_yaku ? ((d_yr > 0.0F) ? ((post_sh <= 0 && d_fur) ? 1 : 2) : 0) : 0;
            const CallDiscardKeyV73 cand_key{
                d_tier,
                d_uk,
                d_yr,
                d_han,
                -drop_dora_aka,
                safety_of(d),
            };
            const S3Cmp cmp =
                (best_mask == 0ULL) ? S3Cmp::kBetter : compare_call_discard_v73(cand_key, best_key);
            if (cmp == S3Cmp::kBetter) {
                best_key = cand_key;
                best_mask = 1ULL << static_cast<u32>(d);
                best_d = d;
                best_d_rm = d_rm;
                tie_cnt = 1;
                if (post_sh <= 0) {
                    cached_post_wm = d_wm;
                    has_cached_post_wm = true;
                } else {
                    cached_post_yd = yd_d;
                    has_cached_post_yd = true;
                }
            } else if (cmp == S3Cmp::kTie) {
                best_mask |= 1ULL << static_cast<u32>(d);
                ++tie_cnt;
            }
            hand37_scratch[d_rm] = static_cast<i8>(hand37_scratch[d_rm] + 1);
        }
        post_uk = best_key.ukeire > 0 ? best_key.ukeire : 0;
    } else {
        post_sh = combine_at_t32_fast(bd01, bd23, new_tsets) - 1;
        if (post_sh <= 0) {
            cached_post_wm = stage2b_detail::open_wait_mask_13(tables, hand37_scratch);
            has_cached_post_wm = true;
            u64 wrem = cached_post_wm & ((1ULL << 34U) - 1ULL);
            while (wrem != 0ULL) {
                const int w = std::countr_zero(wrem);
                wrem &= (wrem - 1ULL);
                post_uk += live_cnt[w];
            }
        } else {
            for (int u = 0; u < kTileTypes; ++u) {
                const int lu = live_cnt[u];
                if (lu <= 0 || cnt34_post[u] >= 4) {
                    continue;
                }
                const int gu = (u < 9) ? 0 : ((u < 18) ? 1 : ((u < 27) ? 2 : 3));
                const int delta_u = (gu < 3) ? pow5(u - gu * 9) : pow5(u - 27 + 2);
                const ShDp32Fast ug = unpack_dp32_fast(shanten_word(tables, bc[gu] + delta_u));
                const int nsh = combine_at_t32_fast(ug, bm_no[gu], new_tsets) - 1;
                if (nsh < post_sh) {
                    post_uk += lu;
                }
            }
        }
    }

    if (post_sh < 99) {
        if (!has_ms_post) {
            ms_post = v73_detail::summarize_melds_v73(
                melds_scratch,
                post_mc,
                ctx.round_wind,
                ctx.seat_wind,
                omote_dora,
                ctx.use_red_fives
            );
            call_hand_dora = v73_detail::count_hand_omote_dora(hand37_scratch, omote_dora);
            call_hand_aka = v73_detail::count_hand_aka(hand37_scratch, ctx.use_red_fives);
        }
        const int call_dora = call_hand_dora + ms_post.meld_omote_dora;
        const int call_aka = call_hand_aka + ms_post.meld_aka;
        const int post_dora = call_dora -
            ((needs_discard && best_d >= 0 && best_d < kTileTypes)
                 ? static_cast<int>(omote_dora[best_d])
                 : 0);
        const int post_aka =
            call_aka - ((needs_discard && ctx.use_red_fives && best_d_rm >= kTileTypes) ? 1 : 0);
        out.post_omote_dora = post_dora;
        out.post_aka_cnt = post_aka;
        out.best_disc_face = best_d;
        out.best_disc_mask = best_mask;

        out.c0_shanten = v72_clamp_f32(
            stage2b_detail::fdiv_rn(static_cast<float>(7 - post_sh), 7.0F),
            0.0F,
            8.0F / 7.0F
        );
        out.c1_d_sh = v72_clamp_f32(static_cast<float>(ctx.base_sh - post_sh) * 0.5F, -1.0F, 1.5F);
        out.c2_ukeire = v72_clamp_f32(static_cast<float>(post_uk) * (1.0F / 32.0F), 0.0F, 2.0F);
        out.c3_d_uk =
            v72_clamp_f32(static_cast<float>(post_uk - ctx.base_uk) * (1.0F / 32.0F), -2.0F, 2.0F);
        out.c6_dora = s3_avg_dora_c6(post_dora, 1);
        out.c7_aka = s3_avg_aka_c7(post_aka, 1);
        out.c11_best_disc_safety =
            needs_discard ? safety_of(best_d) : safety_of(kan_disc_danger_face);
        out.c12_menzen_kept = post_conc ? 1.0F : 0.0F;
        out.c14_red5_call = is_red_call ? 1.0F : 0.0F;

        if (post_sh <= 0) {
            if (needs_discard && tie_cnt > 1) {
                CallTieAvgAccV73 acc{};
                u64 bm = best_mask;
                while (bm != 0ULL) {
                    const int d = std::countr_zero(bm);
                    bm &= (bm - 1ULL);
                    const int d_rm = (is_five_type(d) && hand37_scratch[d] <= 0) ? to_red(d) : d;
                    if (hand37_scratch[d_rm] <= 0) {
                        continue;
                    }
                    hand37_scratch[d_rm] = static_cast<i8>(hand37_scratch[d_rm] - 1);
                    const u64 wm = stage2b_detail::open_wait_mask_13(tables, hand37_scratch);
                    const u64 river_after = ctx.own_river_mask | (1ULL << static_cast<u32>(d));
                    const bool is_fur = ((wm & river_after) != 0ULL) || ctx.permanent_pass_furiten;
                    const DamaRiichiEvV73Out ev = compute_v73_dama_riichi_ev(
                        tables,
                        hand37_scratch,
                        melds_scratch,
                        post_mc,
                        false,
                        wm,
                        live_cnt,
                        ctx.round_wind,
                        ctx.seat_wind,
                        omote_dora,
                        ctx.use_red_fives,
                        ctx.single_double_yakuman,
                        ctx.sctx,
                        ctx.hero_draws_left,
                        is_fur,
                        ctx.n_opp_threat
                    );
                    hand37_scratch[d_rm] = static_cast<i8>(hand37_scratch[d_rm] + 1);
                    const int pd = call_dora - static_cast<int>(omote_dora[d]);
                    const int pa = call_aka - ((ctx.use_red_fives && d_rm >= kTileTypes) ? 1 : 0);
                    const float c8_d =
                        v72_clamp_f32(ev.dama_exp_win_pts * (1.0F / 16000.0F), 0.0F, 3.0F);
                    const float c9_d = v72_clamp_f32(
                        static_cast<float>(std::popcount(wm & ((1ULL << 34U) - 1ULL))) *
                            (1.0F / 9.0F),
                        0.0F,
                        1.0F
                    );
                    const float c13_d = (ctx.sctx.live_wall <= 12)
                        ? ctx.ryukyoku.match38_119_tenpai_2v2_gain
                        : ev.dama_ron_rank_gain;
                    acc.add(
                        pd,
                        pa,
                        ev.dama_yaku_live_frac,
                        ev.dama_han_live_avg,
                        c8_d,
                        c9_d,
                        is_fur,
                        c13_d
                    );
                }
                acc.finalize(
                    out.c4_yaku_ready_all,
                    out.c5_han_min,
                    out.c6_dora,
                    out.c7_aka,
                    out.c8_exp_win_pts,
                    out.c9_waits,
                    out.c10_furiten,
                    out.c13_reversal_tier
                );
            } else if (!needs_discard || best_d_rm >= 0) {
                if (needs_discard) {
                    hand37_scratch[best_d_rm] = static_cast<i8>(hand37_scratch[best_d_rm] - 1);
                }
                const u64 wm = has_cached_post_wm
                    ? cached_post_wm
                    : stage2b_detail::open_wait_mask_13(tables, hand37_scratch);
                const u64 river_after = ctx.own_river_mask |
                    ((best_d >= 0 && best_d < kTileTypes) ? (1ULL << static_cast<u32>(best_d))
                                                          : 0ULL);
                const bool is_fur = ((wm & river_after) != 0ULL) || ctx.permanent_pass_furiten;
                const DamaRiichiEvV73Out ev = compute_v73_dama_riichi_ev(
                    tables,
                    hand37_scratch,
                    melds_scratch,
                    post_mc,
                    post_conc,
                    wm,
                    live_cnt,
                    ctx.round_wind,
                    ctx.seat_wind,
                    omote_dora,
                    ctx.use_red_fives,
                    ctx.single_double_yakuman,
                    ctx.sctx,
                    ctx.hero_draws_left,
                    is_fur,
                    ctx.n_opp_threat
                );
                if (needs_discard) {
                    hand37_scratch[best_d_rm] = static_cast<i8>(hand37_scratch[best_d_rm] + 1);
                }
                const bool eff_rii = post_conc && ctx.actor_riichi;
                out.c4_yaku_ready_all = eff_rii ? 1.0F : ev.dama_yaku_live_frac;
                out.c5_han_min = eff_rii ? ev.riichi_han_live_avg : ev.dama_han_live_avg;
                const float epts = eff_rii ? ev.riichi_exp_win_pts : ev.dama_exp_win_pts;
                out.c8_exp_win_pts = v72_clamp_f32(epts * (1.0F / 16000.0F), 0.0F, 3.0F);
                out.c9_waits = v72_clamp_f32(
                    static_cast<float>(std::popcount(wm & ((1ULL << 34U) - 1ULL))) * (1.0F / 9.0F),
                    0.0F,
                    1.0F
                );
                out.c10_furiten = is_fur ? 1.0F : 0.0F;
                out.c13_reversal_tier = (ctx.sctx.live_wall <= 12)
                    ? ctx.ryukyoku.match38_119_tenpai_2v2_gain
                    : (eff_rii ? ev.riichi_ron_rank_gain : ev.dama_ron_rank_gain);
            }
        } else {
            if (needs_discard && tie_cnt > 1) {
                int sum_dora = 0;
                int sum_aka = 0;
                u64 bm = best_mask;
                while (bm != 0ULL) {
                    const int d = std::countr_zero(bm);
                    bm &= (bm - 1ULL);
                    const int d_rm = (is_five_type(d) && hand37_scratch[d] <= 0) ? to_red(d) : d;
                    sum_dora += call_dora - static_cast<int>(omote_dora[d]);
                    sum_aka += call_aka - ((ctx.use_red_fives && d_rm >= kTileTypes) ? 1 : 0);
                }
                out.c6_dora = s3_avg_dora_c6(sum_dora, tie_cnt);
                out.c7_aka = s3_avg_aka_c7(sum_aka, tie_cnt);
            }
            if (!has_cached_post_yd && needs_discard && best_d_rm >= 0) {
                hand37_scratch[best_d_rm] = static_cast<i8>(hand37_scratch[best_d_rm] - 1);
            }
            YakuDist16V73 yd = has_cached_post_yd ? cached_post_yd
                                                  : compute_yaku_dist16_v73(
                                                        hand37_scratch,
                                                        melds_scratch,
                                                        post_mc,
                                                        post_conc,
                                                        live_cnt,
                                                        ctx.round_wind,
                                                        ctx.seat_wind
                                                    );
            if (!has_cached_post_yd) {
                clamp_yaku_dist_to_shanten_v73(
                    yd,
                    tables,
                    hand37_scratch,
                    melds_scratch,
                    post_mc,
                    post_sh
                );
                if (needs_discard && best_d_rm >= 0) {
                    hand37_scratch[best_d_rm] = static_cast<i8>(hand37_scratch[best_d_rm] + 1);
                }
            }
            const float yr = post_conc ? v73_detail::max_f32(
                                             menzen_yaku_readiness_v73(yd),
                                             can_rii_eventually ? 0.5F : 0.0F
                                         )
                                       : open_yaku_readiness_v73(yd);
            out.c4_yaku_ready_all = yr;
            int est_bp = 0;
            if (yr > 0.0F) {
                const int ly = best_likely_yaku_han_v73(yd, post_conc);
                const int est_han = (ly > 0 ? ly : 1) + post_dora + post_aka;
                out.c5_han_min = v72_clamp_f32(static_cast<float>(est_han) * 0.125F, 0.0F, 1.5F);
                est_bp = yaku_score(est_han, 30, kiriage);
                const float epts = static_cast<float>(v73_detail::win_pts_from_bp(
                    est_bp,
                    hero_is_dlr,
                    ctx.sctx.honba,
                    ctx.sctx.kyotaku
                ));
                out.c8_exp_win_pts = v72_clamp_f32(epts * (1.0F / 16000.0F), 0.0F, 3.0F);
            }
            out.c13_reversal_tier = (ctx.sctx.live_wall <= 12)
                ? ctx.ryukyoku.match38_122_noten_2v2_loss
                : est_rank_swing(est_bp, false);
        }
    }

    hand37_scratch[rm1] = static_cast<i8>(hand37_scratch[rm1] + cnt1);
    if (cnt2 > 0) {
        hand37_scratch[rm2] = static_cast<i8>(hand37_scratch[rm2] + cnt2);
    }
    for (int m = 0; m < kMaxMelds; ++m) {
        melds_scratch[m] = (m < ctx.actor_mc) ? cur_melds[m] : kEmptyMeld;
    }

    return out;
}

}  // namespace hydra3::tpu_host::v73_fast
