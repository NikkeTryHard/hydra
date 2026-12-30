#pragma once

namespace mahcu {

MAHCU_HD MAHCU_V73_INLINE YakuDist16V73 compute_yaku_dist16_v73(
    const i8* hand37,
    const u16* melds,
    int meld_count,
    bool is_concealed,
    const int* live_cnt,
    int round_wind,
    int seat_wind
) noexcept {
    YakuDist16V73 out{};
    const v73_detail::MeldSummaryV73 ms =
        v73_detail::summarize_melds_v73(melds, meld_count, round_wind, seat_wind, nullptr, false);
    const int mc = ms.mc;
    const int rw_f = 27 + (round_wind & 3);
    const int sw_f = 27 + (seat_wind & 3);
    auto is_yakuhai_face = [&](int f) noexcept -> bool {
        return f == 31 || f == 32 || f == 33 || f == rw_f || f == sw_f;
    };

    int total_h = 0;
    int c_out = 0;
    int c_simp = 0;
    int c_mid = 0;
    int c_honors = 0;
    int suit_c0 = 0;
    int suit_c1 = 0;
    int suit_c2 = 0;
    int live_tanyao = 0;
    int live_term_hon = 0;
    int live_s0 = 0;
    int live_s1 = 0;
    int live_s2 = 0;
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
    bool all_orph_avail = true;
    int yak_min_need = 6;
    int locked_yak_hand = 0;
    bool has_non_yak_pair = false;
    bool has_non_yak_pair1 = false;
    u32 pack0 = 0U;
    u32 pack1 = 0U;
    u32 pack2 = 0U;
    u32 lmask0 = 0U;
    u32 lmask1 = 0U;
    u32 lmask2 = 0U;

    for (int f = 0; f < kTileTypes; ++f) {
        const int c = clamp_int(stage2b_detail::h37_face_cnt(hand37, f), 0, 4);
        const int lv = (live_cnt != nullptr) ? clamp_int(live_cnt[f], 0, 4) : (4 - c);
        const int cap = c + lv;
        total_h += c;

        if (is_tanyao_tile(f)) {
            c_simp += c;
            live_tanyao += cap;
        } else {
            c_out += c;
            live_term_hon += cap;
        }

        if (f < 27) {
            const int s = f / 9;
            const int r = f % 9;
            if (r >= 3 && r <= 5) {
                c_mid += c;
            }
            if (s == 0) {
                suit_c0 += c;
                live_s0 += cap;
                pack0 |= static_cast<u32>(c) << static_cast<u32>(r * 3);
                if (lv > 0) {
                    lmask0 |= 1U << static_cast<u32>(r);
                }
            } else if (s == 1) {
                suit_c1 += c;
                live_s1 += cap;
                pack1 |= static_cast<u32>(c) << static_cast<u32>(r * 3);
                if (lv > 0) {
                    lmask1 |= 1U << static_cast<u32>(r);
                }
            } else {
                suit_c2 += c;
                live_s2 += cap;
                pack2 |= static_cast<u32>(c) << static_cast<u32>(r * 3);
                if (lv > 0) {
                    lmask2 |= 1U << static_cast<u32>(r);
                }
            }
        } else {
            c_honors += c;
            live_hon += cap;
        }

        if (c >= 3) {
            ++n3;
        } else if (c == 2) {
            if (lv >= 1) {
                ++n2_live;
            } else {
                ++n2_dead;
            }
        } else if (c == 1) {
            if (lv >= 2) {
                ++n1_trip;
            } else if (lv >= 1) {
                ++n1_pair;
            }
        } else {
            if (lv >= 3) {
                ++n0_trip;
            } else if (lv >= 2) {
                ++n0_pair;
            }
        }

        if (c >= 2) {
            ++pairs_ge2;
        } else if (c == 1 && lv >= 1) {
            ++chiitoi_s1;
        } else if (c == 0 && lv >= 2) {
            ++chiitoi_s0;
        }

        if (is_orphan_tile(f)) {
            if (c > 0) {
                ++okinds;
            }
            if (c >= 2) {
                ++opairs;
            }
            if (cap < 1) {
                all_orph_avail = false;
            }
        }

        if (is_yakuhai_face(f)) {
            if (c >= 3) {
                yak_min_need = 0;
                if (f >= 31) {
                    ++locked_yak_hand;
                } else {
                    if (f == rw_f) {
                        ++locked_yak_hand;
                    }
                    if (f == sw_f) {
                        ++locked_yak_hand;
                    }
                }
            } else if (cap >= 3) {
                const int need = 3 - c;
                if (need < yak_min_need) {
                    yak_min_need = need;
                }
            }
        } else {
            if (c >= 2) {
                has_non_yak_pair = true;
            } else if (c == 1 && lv >= 1) {
                has_non_yak_pair1 = true;
            }
        }
    }

    const int hand_13_target = 13 - 3 * mc;
    const bool is_14_tile = (total_h >= hand_13_target + 1);
    const int need_tiles_full = 14 - 3 * mc;
    auto adj_bad = [&](int bad) noexcept -> u8 {
        const int eb = (is_14_tile && bad > 0) ? (bad - 1) : bad;
        return static_cast<u8>(clamp_int(eb, 0, 6));
    };
    // [0] Yakuhai
    out.locked_yakuhai_han = static_cast<u8>(clamp_int(ms.yakuhai_han + locked_yak_hand, 0, 6));
    if (ms.yakuhai_han > 0) {
        out.yakuhai = 0U;
    } else if (mc < kMaxMelds) {
        out.yakuhai = static_cast<u8>(clamp_int(yak_min_need, 0, 6));
    } else {
        out.yakuhai = 6U;
    }

    // [1] Tanyao
    if (!ms.any_outside && live_tanyao >= need_tiles_full) {
        out.tanyao = adj_bad(c_out);
    } else {
        out.tanyao = 6U;
    }

    // [2] Pinfu (concealed, 0 melds)
    if (is_concealed && mc == 0) {
        const int r0 = v73_detail::suit_pinfu_score(pack0, lmask0);
        const int r1 = v73_detail::suit_pinfu_score(pack1, lmask1);
        const int r2 = v73_detail::suit_pinfu_score(pack2, lmask2);
        const int chows = (r0 >> 4) + (r1 >> 4) + (r2 >> 4);
        const int raw_taatsu = (r0 & 0xF) + (r1 & 0xF) + (r2 & 0xF);
        const int need_s = clamp_int(4 - chows, 0, 4);
        const int used_t = raw_taatsu < need_s ? raw_taatsu : need_s;
        int sh_pf = 8 - 2 * chows - used_t - (has_non_yak_pair ? 1 : 0);
        if (!has_non_yak_pair && !has_non_yak_pair1) {
            ++sh_pf;
        }
        out.pinfu = static_cast<u8>(clamp_int(sh_pf, 0, 6));
    }

    // [3] Iipeikou / Ryanpeikou (concealed, 0 melds)
    if (is_concealed && mc == 0) {
        int best_ii = 6;
        for (int s = 0; s < 3; ++s) {
            for (int r = 0; r <= 6; ++r) {
                const int f0 = s * 9 + r;
                const int c0 = stage2b_detail::h37_face_cnt(hand37, f0);
                const int c1 = stage2b_detail::h37_face_cnt(hand37, f0 + 1);
                const int c2 = stage2b_detail::h37_face_cnt(hand37, f0 + 2);
                const int lv0 = (live_cnt != nullptr) ? live_cnt[f0] : (4 - c0);
                const int lv1 = (live_cnt != nullptr) ? live_cnt[f0 + 1] : (4 - c1);
                const int lv2 = (live_cnt != nullptr) ? live_cnt[f0 + 2] : (4 - c2);
                if (c0 + lv0 < 2 || c1 + lv1 < 2 || c2 + lv2 < 2) {
                    continue;
                }
                const int d =
                    (c0 < 2 ? (2 - c0) : 0) + (c1 < 2 ? (2 - c1) : 0) + (c2 < 2 ? (2 - c2) : 0);
                if (d < best_ii) {
                    best_ii = d;
                }
            }
        }
        out.iipeikou = static_cast<u8>(clamp_int(best_ii, 0, 6));
    }

    // [4] Toitoi (open-valid if no Chi melds)
    if (!ms.has_chi) {
        const int need_trips = clamp_int(4 - mc, 0, 4);
        const int avail_trips = n3 + n2_live + n1_trip + n0_trip;
        const int avail_pairs = avail_trips + n2_dead + n1_pair + n0_pair;
        if (avail_trips >= need_trips && avail_pairs >= need_trips + 1) {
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
            rem -= u0t;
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
            out.toitoi = static_cast<u8>(clamp_int(sh_tt, 0, 6));
        }
    }

    // [5] Sanankou (open-valid when open_melds <= 1)
    if (ms.open_melds <= 1) {
        const int need_ct = clamp_int(3 - ms.closed_kans, 0, 3);
        const int avail_ct = n3 + n2_live + n1_trip + n0_trip;
        if (avail_ct >= need_ct) {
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
            rem -= u0t;
            cost += 3 * u0t;
            out.sanankou = static_cast<u8>(clamp_int(cost, 0, 6));
        }
    }

    // [6] Sanshoku Doujun (open-valid)
    {
        int best_ss = 6;
        for (int r = 0; r <= 6; ++r) {
            const u32 rbit = 1U << static_cast<u32>(r);
            const bool m0 = (ms.chi_lo_m & rbit) != 0U;
            const bool m1 = (ms.chi_lo_p & rbit) != 0U;
            const bool m2 = (ms.chi_lo_s & rbit) != 0U;
            const int matched = (m0 ? 1 : 0) + (m1 ? 1 : 0) + (m2 ? 1 : 0);
            if (mc - matched > 1) {
                continue;
            }
            int miss = 0;
            bool ok = true;
            for (int s = 0; s < 3; ++s) {
                if ((s == 0 && m0) || (s == 1 && m1) || (s == 2 && m2)) {
                    continue;
                }
                for (int k = 0; k < 3; ++k) {
                    const int f = s * 9 + r + k;
                    const int cf = stage2b_detail::h37_face_cnt(hand37, f);
                    const int lv = (live_cnt != nullptr) ? live_cnt[f] : (4 - cf);
                    if (cf + lv <= 0) {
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
            if (ok && miss < best_ss) {
                best_ss = miss;
            }
        }
        out.sanshoku = static_cast<u8>(clamp_int(best_ss, 0, 6));
    }

    // [7] Ittsu (123 + 456 + 789 in one suit, open-valid)
    {
        int best_it = 6;
        for (int s = 0; s < 3; ++s) {
            const u32 cm = (s == 0) ? ms.chi_lo_m : ((s == 1) ? ms.chi_lo_p : ms.chi_lo_s);
            const bool b0 = (cm & (1U << 0U)) != 0U;
            const bool b1 = (cm & (1U << 3U)) != 0U;
            const bool b2 = (cm & (1U << 6U)) != 0U;
            const int matched = (b0 ? 1 : 0) + (b1 ? 1 : 0) + (b2 ? 1 : 0);
            if (mc - matched > 1) {
                continue;
            }
            int miss = 0;
            bool ok = true;
            for (int blk = 0; blk < 3; ++blk) {
                if ((blk == 0 && b0) || (blk == 1 && b1) || (blk == 2 && b2)) {
                    continue;
                }
                for (int k = 0; k < 3; ++k) {
                    const int f = s * 9 + blk * 3 + k;
                    const int cf = stage2b_detail::h37_face_cnt(hand37, f);
                    const int lv = (live_cnt != nullptr) ? live_cnt[f] : (4 - cf);
                    if (cf + lv <= 0) {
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
            if (ok && miss < best_it) {
                best_it = miss;
            }
        }
        out.ittsu = static_cast<u8>(clamp_int(best_it, 0, 6));
    }

    // [8] Chanta & [9] Junchan (open-valid when all melds have terminals/honors)
    if (ms.all_outside) {
        int bad_edge = c_mid;
        const int rem_sets = clamp_int(4 - mc, 0, 4);
        for (int s = 0; s < 3; ++s) {
            const int b = s * 9;
            const int h0 = stage2b_detail::h37_face_cnt(hand37, b + 0);
            const int h1 = stage2b_detail::h37_face_cnt(hand37, b + 1);
            const int h2 = stage2b_detail::h37_face_cnt(hand37, b + 2);
            const int lv0 = (live_cnt != nullptr) ? live_cnt[b + 0] : (4 - h0);
            const int need_lo = h1 > h2 ? h1 : h2;
            if (need_lo > 0) {
                const int feas = (h0 + lv0) < rem_sets ? (h0 + lv0) : rem_sets;
                const int k_use = need_lo < feas ? need_lo : feas;
                bad_edge += (h1 > feas ? (h1 - feas) : 0) + (h2 > feas ? (h2 - feas) : 0) +
                    (k_use > h0 ? (k_use - h0) : 0);
            }
            const int h6 = stage2b_detail::h37_face_cnt(hand37, b + 6);
            const int h7 = stage2b_detail::h37_face_cnt(hand37, b + 7);
            const int h8 = stage2b_detail::h37_face_cnt(hand37, b + 8);
            const int lv8 = (live_cnt != nullptr) ? live_cnt[b + 8] : (4 - h8);
            const int need_hi = h6 > h7 ? h6 : h7;
            if (need_hi > 0) {
                const int feas = (h8 + lv8) < rem_sets ? (h8 + lv8) : rem_sets;
                const int k_use = need_hi < feas ? need_hi : feas;
                bad_edge += (h6 > feas ? (h6 - feas) : 0) + (h7 > feas ? (h7 - feas) : 0) +
                    (k_use > h8 ? (k_use - h8) : 0);
            }
        }
        out.chanta = adj_bad(bad_edge);
        if (!ms.has_honor) {
            out.junchan = adj_bad(bad_edge + c_honors);
        }
    }

    // [10] Honroutou (open-valid if all melds are terminal/honor Pon/Kan)
    if (ms.all_term_or_honor && live_term_hon >= need_tiles_full) {
        out.honroutou = adj_bad(c_simp);
    }

    // [11] Honitsu & [12] Chinitsu (open-valid)
    {
        int best_hon = 6;
        int best_chi = 6;
        for (int s = 0; s < 3; ++s) {
            const u32 sbit = 1U << static_cast<u32>(s);
            if ((ms.suit_mask & ~sbit) != 0U) {
                continue;
            }
            const int sc_s = (s == 0) ? suit_c0 : ((s == 1) ? suit_c1 : suit_c2);
            const int ls_s = (s == 0) ? live_s0 : ((s == 1) ? live_s1 : live_s2);
            const int other_suited = (suit_c0 + suit_c1 + suit_c2) - sc_s;
            if (ls_s + live_hon >= need_tiles_full) {
                const int dh = static_cast<int>(adj_bad(other_suited));
                if (dh < best_hon) {
                    best_hon = dh;
                }
            }
            if (!ms.has_honor && ls_s >= need_tiles_full) {
                const int dc = static_cast<int>(adj_bad(other_suited + c_honors));
                if (dc < best_chi) {
                    best_chi = dc;
                }
            }
        }
        out.honitsu = static_cast<u8>(best_hon);
        out.chinitsu = static_cast<u8>(best_chi);
    }

    // [13] Chiitoitsu (concealed, 0 melds)
    if (is_concealed && mc == 0) {
        const int need_p = clamp_int(7 - pairs_ge2, 0, 7);
        if (chiitoi_s1 + chiitoi_s0 >= need_p) {
            const int u1 = need_p < chiitoi_s1 ? need_p : chiitoi_s1;
            const int u0 = need_p - u1;
            const int cost = u1 + 2 * u0;
            const int sh_ct = (cost > 0) ? (cost - 1) : 0;
            out.chiitoi = static_cast<u8>(clamp_int(sh_ct, 0, 6));
        }
    }

    // [14] Shousangen / Daisangen (open-valid)
    {
        const int dm0 = (ms.dragon_mask & 1U) != 0U ? 1 : 0;
        const int dm1 = (ms.dragon_mask & 2U) != 0U ? 1 : 0;
        const int dm2 = (ms.dragon_mask & 4U) != 0U ? 1 : 0;
        const int d_melds = dm0 + dm1 + dm2;
        if (mc - d_melds <= 2) {
            const int hc0 = stage2b_detail::h37_face_cnt(hand37, 31);
            const int hc1 = stage2b_detail::h37_face_cnt(hand37, 32);
            const int hc2 = stage2b_detail::h37_face_cnt(hand37, 33);
            const int lv0 = (live_cnt != nullptr) ? live_cnt[31] : (4 - hc0);
            const int lv1 = (live_cnt != nullptr) ? live_cnt[32] : (4 - hc1);
            const int lv2 = (live_cnt != nullptr) ? live_cnt[33] : (4 - hc2);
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
                    const int hc = (d == 0) ? hc0 : ((d == 1) ? hc1 : hc2);
                    const int lv = (d == 0) ? lv0 : ((d == 1) ? lv1 : lv2);
                    if (hc + lv < req) {
                        ok = false;
                        break;
                    }
                    if (hc < req) {
                        need += (req - hc);
                    }
                }
                if (ok && need < best_sg) {
                    best_sg = need;
                }
            }
            out.shousangen = static_cast<u8>(clamp_int(best_sg, 0, 6));
        }
    }

    // [15] Kokushi / Yakuman proximity (min over Kokushi, Daisangen, Suuankou, Tsuuiisou)
    {
        int best_yk = 6;
        if (is_concealed && mc == 0 && all_orph_avail) {
            const int d_kok = 13 - okinds - (opairs > 0 ? 1 : 0);
            if (d_kok < best_yk) {
                best_yk = d_kok;
            }
        }
        // Daisangen
        const int dm0 = (ms.dragon_mask & 1U) != 0U ? 1 : 0;
        const int dm1 = (ms.dragon_mask & 2U) != 0U ? 1 : 0;
        const int dm2 = (ms.dragon_mask & 4U) != 0U ? 1 : 0;
        if (mc - (dm0 + dm1 + dm2) <= 1) {
            int need_ds = 0;
            bool ok_ds = true;
            for (int d = 0; d < 3; ++d) {
                if (((ms.dragon_mask >> static_cast<u32>(d)) & 1U) != 0U) {
                    continue;
                }
                const int hc = stage2b_detail::h37_face_cnt(hand37, 31 + d);
                const int lv = (live_cnt != nullptr) ? live_cnt[31 + d] : (4 - hc);
                if (hc + lv < 3) {
                    ok_ds = false;
                    break;
                }
                if (hc < 3) {
                    need_ds += (3 - hc);
                }
            }
            if (ok_ds && need_ds < best_yk) {
                best_yk = need_ds;
            }
        }
        // Suuankou
        if (ms.open_melds == 0) {
            const int need_sa = clamp_int(4 - ms.closed_kans, 0, 4);
            if (n3 + n2_live + n1_trip + n0_trip >= need_sa) {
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
                if (cost < best_yk) {
                    best_yk = cost;
                }
            }
        }
        // Tsuuiisou
        if (ms.all_honors && live_hon >= need_tiles_full) {
            const int d_ts = static_cast<int>(adj_bad(suit_c0 + suit_c1 + suit_c2));
            if (d_ts < best_yk) {
                best_yk = d_ts;
            }
        }
        out.kokushi_yakuman = static_cast<u8>(clamp_int(best_yk, 0, 6));
    }

    return out;
}

}  // namespace mahcu
