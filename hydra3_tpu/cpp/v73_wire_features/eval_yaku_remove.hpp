#pragma once
#include "build_yaku_dist.hpp"

namespace hydra3::tpu_host::v73_fast {

using namespace mahcu;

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

}  // namespace hydra3::tpu_host::v73_fast
