#pragma once
#include "yaku_ctx.hpp"

namespace hydra3::tpu_host::v73_fast {

using namespace mahcu;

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

}  // namespace hydra3::tpu_host::v73_fast
