#pragma once
#include "shanten_dp.hpp"

namespace hydra3::tpu_host::v73_fast {

using namespace mahcu;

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

}  // namespace hydra3::tpu_host::v73_fast
