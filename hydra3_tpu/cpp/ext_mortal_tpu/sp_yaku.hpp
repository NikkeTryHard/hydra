#pragma once

namespace hydra3::tpu_ext {
namespace detail {
inline YakuValue sp_leaf_yaku_tsumo(
    const Tables& tables,
    const SpMeldInfo& mi,
    const ShantenBase6& sb,
    const i8* dora34,
    u32 wm,
    u32 wp,
    u32 ws,
    u32 wz,
    int win_t37,
    int wf,
    int prev_w,
    int seat_w,
    bool assume_r,
    int base_hand_dora,
    int base_red_fan
) noexcept {
    const bool is_hand_concealed = (mi.meld_flags & kMeldConcealed) != 0U;
    const bool meld_outside = (mi.meld_flags & kMeldHasOutside) != 0U;

    const u32 h_ge3 = ((wz & (wz >> 1U)) | (wz >> 2U)) & 0x00049249U;
    const u32 h_eq2 = (~wz & (wz >> 1U) & ~(wz >> 2U)) & 0x00049249U;
    const u32 h_eq3 = (wz & (wz >> 1U) & ~(wz >> 2U)) & 0x00049249U;
    const u32 flat_h_ge3 = mahcu::swar::pack7_step3(h_ge3) | static_cast<u32>(mi.meld_hz_triplets);
    const u32 flat_h_ge2 = mahcu::swar::pack7_step3(((wz >> 1U) | (wz >> 2U)) & 0x00049249U) |
        static_cast<u32>(mi.meld_hz_triplets);

    const int four_winds = std::popcount(flat_h_ge3 & 0x0FU);
    const int three_dragons = std::popcount((flat_h_ge3 >> 4U) & 0x07U);

    const u32 suited_or = wm | wp | ws;
    const bool has_tanyao =
        ((mi.meld_flags & kMeldHasTanyao) != 0U) || ((suited_or & 0x00FFFFF8U) != 0U);
    const bool has_honor = ((mi.meld_flags & kMeldHasHonor) != 0U) || ((wz & 0x001FFFFFU) != 0U);
    const bool suited0 = ((mi.meld_flags & kMeldSuited0) != 0U) || ((wm & 0x07FFFFFFU) != 0U);
    const bool suited1 = ((mi.meld_flags & kMeldSuited1) != 0U) || ((wp & 0x07FFFFFFU) != 0U);
    const bool suited2 = ((mi.meld_flags & kMeldSuited2) != 0U) || ((ws & 0x07FFFFFFU) != 0U);
    const int flush_suits = (suited0 ? 1 : 0) + (suited1 ? 1 : 0) + (suited2 ? 1 : 0);
    const bool is_flush = (flush_suits == 1);
    const bool has_suited = (flush_suits > 0);
    const bool has_outside_in_flatten =
        ((mi.meld_flags & kMeldHasTerminal) != 0U) || ((suited_or & 0x07000007U) != 0U);
    const bool is_all_green = ((mi.meld_flags & kMeldAllGreen) != 0U) &&
        ((wm & 0x07FFFFFFU) == 0U) && ((wp & 0x07FFFFFFU) == 0U) && ((ws & 0x071C7007U) == 0U) &&
        ((wz & 0x001C7FFFU) == 0U);

    const int c_seat = static_cast<int>((wz >> static_cast<u32>(seat_w * 3)) & 7U);
    const int c_prev = static_cast<int>((wz >> static_cast<u32>(prev_w * 3)) & 7U);
    const bool is_pinfu_base = is_hand_concealed && (mi.mc == 0U) && (wf < 27) &&
        ((h_ge3 & 0x00000249U) == 0U) && (c_seat == 0) && (c_prev == 0) &&
        ((wz & 0x001FF000U) == 0U);

    const int concealed_honor_pungs = std::popcount(h_ge3) + static_cast<int>(mi.n_closed_kan);
    const bool seat_pair = (c_seat == 2);
    const bool prev_pair = (c_prev == 2);
    const int wind_pair_fu =
        (seat_w == prev_w && seat_pair) ? 4 : ((seat_pair ? 2 : 0) + (prev_pair ? 2 : 0));
    const bool any_dragon_pair = (h_eq2 & 0x00049000U) != 0U;
    int fu_base = 2 + static_cast<int>(mi.meld_fu_total) + wind_pair_fu +
        (any_dragon_pair ? 2 : 0) + 8 * std::popcount(h_eq3);
    if (wf >= 27 && ((wz >> static_cast<u32>((wf - 27) * 3)) & 7U) == 2U) {
        fu_base += 2;
    }

    const int code0 = sb.code[0] + ((wf < 9) ? pow5(wf) : 0);
    const int code1 = sb.code[1] + ((wf >= 9 && wf < 18) ? pow5(wf - 9) : 0);
    const int code2 = sb.code[2] + ((wf >= 18 && wf < 27) ? pow5(wf - 18) : 0);
    const int wf_suit = (wf < 27) ? (wf / 9) : -1;
    const int wf_pos = (wf < 27) ? (wf - wf_suit * 9) : 0;

    int best_key = -1;
    int best_p_fan = 0;
    bool best_p_has_yaku = false;
    bool best_p_ryan = false;
    int fu_best = 20;
    bool four_pungs = false;
    bool any_nine_gates = false;

    const u32* const y0 = &tables.yaku[static_cast<std::size_t>(code0) * 3U];
    const u32* const y1 = &tables.yaku[static_cast<std::size_t>(code1) * 3U];
    const u32* const y2 = &tables.yaku[static_cast<std::size_t>(code2) * 3U];
    const u32 y0_0 = y0[0];
    const u32 y1_0 = y1[0];
    const u32 y2_0 = y2[0];

    for (int pat = 0; pat < 3; ++pat) {
        const u32 e0 = (pat == 0) ? y0_0 : y0[pat];
        const u32 e1 = (pat == 0) ? y1_0 : y1[pat];
        const u32 e2 = (pat == 0) ? y2_0 : y2[pat];
        if (pat > 0 && e0 == y0_0 && e1 == y1_0 && e2 == y2_0) {
            continue;
        }
        bool ps_pinfu = is_pinfu_base;
        bool ps_outside = meld_outside;
        int ps_dc = 0;
        u32 ps_chow = mi.meld_chow;
        u32 ps_pung = mi.meld_pung;
        int ps_cpung = concealed_honor_pungs;
        bool ps_ng = false;
        int ps_fu = fu_base;

        for (int suit = 0; suit < 3; ++suit) {
            const u32 entry = (suit == 0) ? e0 : ((suit == 1) ? e1 : e2);
            const int head = static_cast<int>(entry & 0xFU);
            const int chow = static_cast<int>((entry >> 4U) & 0x7FU);
            const int pung = static_cast<int>((entry >> 11U) & 0x1FFU);
            const int n_pung = static_cast<int>((entry >> 20U) & 0x7U);
            const int n_dc = static_cast<int>((entry >> 23U) & 0x3U);
            const int out_c = static_cast<int>((entry >> 25U) & 0x1U);
            const int ng_c = static_cast<int>(entry >> 26U);

            const bool in_range = (suit == wf_suit);
            const int open_end = ((chow ^ (chow & 1)) << 2) | (chow ^ (chow & 0x40));
            ps_pinfu = ps_pinfu && (!in_range || (((open_end >> wf_pos) & 1) == 1)) && (pung == 0);
            ps_outside = ps_outside && (out_c == 1);
            ps_dc += n_dc;
            ps_chow |= static_cast<u32>(chow) << static_cast<u32>(9 * suit);
            ps_pung |= static_cast<u32>(pung) << static_cast<u32>(9 * suit);
            ps_cpung += n_pung;
            ps_ng = ps_ng || (ng_c == 1);

            const int outside_pung = pung & 0x101;
            const int n_outside_pung = (outside_pung & 1) + ((outside_pung >> 8) & 1);
            const bool strong = in_range &&
                (((((1 << head) | ((chow & 1) << 2) | (chow & 0x40) | (chow << 1)) >> wf_pos) &
                  1) == 1);
            ps_fu += 4 * n_pung + 4 * n_outside_pung + (strong ? 2 : 0);
        }

        if (ps_pinfu) {
            ps_fu = 0;
        }
        ps_fu += 20;
        if (!is_hand_concealed && ps_fu == 20) {
            ps_fu += 10;
        }

        four_pungs = four_pungs || (ps_cpung == 4);
        any_nine_gates = any_nine_gates || ps_ng;

        int p_fan = 0;
        bool p_has_yaku = false;
        const bool p_ryan = (ps_dc == 2);
        if (ps_pinfu) {
            p_fan += is_hand_concealed ? 1 : 0;
            p_has_yaku = true;
        }
        if (is_hand_concealed && ps_dc == 1) {
            p_fan += 1;
            p_has_yaku = true;
        }
        if (p_ryan) {
            p_fan += is_hand_concealed ? 3 : 0;
            p_has_yaku = true;
        }
        if (ps_outside && has_honor && has_tanyao) {
            p_fan += is_hand_concealed ? 2 : 1;
            p_has_yaku = true;
        }
        if (ps_outside && !has_honor) {
            p_fan += is_hand_concealed ? 3 : 2;
            p_has_yaku = true;
        }
        if (((ps_chow & 0x49U) == 0x49U) || (((ps_chow >> 9U) & 0x49U) == 0x49U) ||
            (((ps_chow >> 18U) & 0x49U) == 0x49U)) {
            p_fan += is_hand_concealed ? 2 : 1;
            p_has_yaku = true;
        }
        if ((ps_chow & (ps_chow >> 9U) & (ps_chow >> 18U) & 0xFFU) != 0U) {
            p_fan += is_hand_concealed ? 2 : 1;
            p_has_yaku = true;
        }
        if ((ps_pung & (ps_pung >> 9U) & (ps_pung >> 18U) & 0x1FFU) != 0U) {
            p_fan += 2;
            p_has_yaku = true;
        }
        if (ps_chow == 0U) {
            p_fan += 2;
            p_has_yaku = true;
        }
        if (ps_cpung == 3) {
            p_fan += 2;
            p_has_yaku = true;
        }
        if (mi.n_kan == 3U) {
            p_fan += 2;
            p_has_yaku = true;
        }

        const int key = p_fan * 200 + ps_fu;
        if (pat == 0 || key > best_key) {
            best_key = key;
            best_p_fan = p_fan;
            best_p_has_yaku = p_has_yaku;
            best_p_ryan = p_ryan;
            fu_best = ps_fu;
        }
    }

    const int rem10 = fu_best % 10;
    if (rem10 != 0) {
        fu_best += 10 - rem10;
    }

    if (!best_p_ryan && mi.mc == 0U) {
        const u32 p_m = (~wm & (wm >> 1U) & ~(wm >> 2U)) & 0x01249249U;
        const u32 p_p = (~wp & (wp >> 1U) & ~(wp >> 2U)) & 0x01249249U;
        const u32 p_s = (~ws & (ws >> 1U) & ~(ws >> 2U)) & 0x01249249U;
        const int hand_pairs =
            std::popcount(p_m | (p_p << 1U) | (p_s << 2U)) + std::popcount(h_eq2);
        if (hand_pairs == 7) {
            best_p_fan = 2;
            best_p_has_yaku = true;
            fu_best = 25;
        }
    }

    if (three_dragons == 3 || four_pungs || !has_suited || is_all_green || !has_tanyao ||
        any_nine_gates || four_winds >= 3 || mi.n_kan == 4U) {
        int ym = 0;
        if (three_dragons == 3) {
            ++ym;
        }
        if (four_pungs) {
            const int wtc = swar_cnt(wm, wp, ws, wz, wf);
            if (wtc >= 3) {
                ++ym;
            }
            if (wtc == 2) {
                ++ym;
            }
        }
        if (!has_suited) {
            ++ym;
        }
        if (is_all_green) {
            ++ym;
        }
        if (!has_tanyao && !has_honor) {
            ++ym;
        }
        if (any_nine_gates) {
            ++ym;
        }
        if (!has_tanyao) {
            const bool all_o = ((wm & 7U) != 0U) && (((wm >> 24U) & 7U) != 0U) &&
                ((wp & 7U) != 0U) && (((wp >> 24U) & 7U) != 0U) && ((ws & 7U) != 0U) &&
                (((ws >> 24U) & 7U) != 0U) &&
                (((wz | (wz >> 1U) | (wz >> 2U)) & 0x00049249U) == 0x00049249U);
            if (all_o) {
                ++ym;
            }
        }
        if (four_winds == 4) {
            ++ym;
        }
        if (four_winds == 3 && ((flat_h_ge2 & 0x0FU) == 0x0FU)) {
            ++ym;
        }
        if (mi.n_kan == 4U) {
            ++ym;
        }
        if (ym > 0) {
            return {true, ym, 0};
        }
    }

    int h_fan = 0;
    bool h_has_yaku = false;
    if (!has_honor && !has_outside_in_flatten) {
        h_fan += 1;
        h_has_yaku = true;
    }
    if (is_flush && has_honor) {
        h_fan += is_hand_concealed ? 3 : 2;
        h_has_yaku = true;
    }
    if (is_flush && !has_honor) {
        h_fan += is_hand_concealed ? 6 : 5;
        h_has_yaku = true;
    }
    if (!has_tanyao) {
        h_fan += 2;
        h_has_yaku = true;
    }
    if ((flat_h_ge3 & 0x10U) != 0U) {
        h_fan += 1;
        h_has_yaku = true;
    }
    if ((flat_h_ge3 & 0x20U) != 0U) {
        h_fan += 1;
        h_has_yaku = true;
    }
    if ((flat_h_ge3 & 0x40U) != 0U) {
        h_fan += 1;
        h_has_yaku = true;
    }
    if (((flat_h_ge2 & 0x70U) == 0x70U) && (three_dragons >= 2)) {
        h_fan += 2;
        h_has_yaku = true;
    }
    if (is_hand_concealed) {
        h_fan += 1;
        h_has_yaku = true;
    }
    if (assume_r) {
        h_fan += is_hand_concealed ? 1 : 0;
        h_has_yaku = true;
    }
    if (((flat_h_ge3 >> static_cast<u32>(prev_w)) & 1U) != 0U) {
        h_fan += 1;
        h_has_yaku = true;
    }
    if (((flat_h_ge3 >> static_cast<u32>(seat_w)) & 1U) != 0U) {
        h_fan += 1;
        h_has_yaku = true;
    }

    const bool has_yaku = best_p_has_yaku || h_has_yaku;
    const int fan_dora =
        base_hand_dora + static_cast<int>(dora34[wf]) + static_cast<int>(mi.meld_dora_fan);
    const int red_fan = base_red_fan + ((win_t37 >= 34) ? 1 : 0);
    return {has_yaku, best_p_fan + h_fan + fan_dora + red_fan, fu_best};
}

inline u32 insert_drawn_sorted(u32 key, u8 t37) noexcept {
    u8 a0 = static_cast<u8>(key & 0xFFU);
    u8 a1 = static_cast<u8>((key >> 8U) & 0xFFU);
    u8 a2 = static_cast<u8>((key >> 16U) & 0xFFU);
    u8 a3 = t37;
    auto cswap = [](u8& x, u8& y) noexcept {
        if (y < x) {
            const u8 t = x;
            x = y;
            y = t;
        }
    };
    cswap(a2, a3);
    cswap(a1, a2);
    cswap(a0, a1);
    return static_cast<u32>(a0) | (static_cast<u32>(a1) << 8U) | (static_cast<u32>(a2) << 16U) |
        0xFF000000U;
}

inline u32 hash_sp_key(u32 hm, u32 hp, u32 hs, u32 hz, u32 dk, u32 kind_sh) noexcept {
    u32 h = hm * 2654435761U;
    h ^= hp * 2246822519U;
    h = (h << 13U) | (h >> 19U);
    h ^= hs * 3266489917U;
    h ^= hz * 668265263U;
    h = (h << 15U) | (h >> 17U);
    h ^= dk * 374761393U;
    h ^= kind_sh * 1640531527U;
    h ^= (h >> 16U);
    return h;
}

inline bool cand_better(const SpCandSummary& a, const SpCandSummary& b) noexcept {
    if (a.ev[0] != b.ev[0]) {
        return a.ev[0] > b.ev[0];
    }
    if (a.wp[0] != b.wp[0]) {
        return a.wp[0] > b.wp[0];
    }
    if (a.tp[0] != b.tp[0]) {
        return a.tp[0] > b.tp[0];
    }
    if (a.shanten_down != b.shanten_down) {
        return a.shanten_down < b.shanten_down;
    }
    if (a.n_req_tiles != b.n_req_tiles) {
        return a.n_req_tiles > b.n_req_tiles;
    }
    return discard_priority_key(static_cast<int>(a.t37)) >
        discard_priority_key(static_cast<int>(b.t37));
}

inline bool cand_better_ukeire(const SpCandSummary& a, const SpCandSummary& b) noexcept {
    if (a.shanten_down != b.shanten_down) {
        return a.shanten_down < b.shanten_down;
    }
    if (a.n_req_tiles != b.n_req_tiles) {
        return a.n_req_tiles > b.n_req_tiles;
    }
    return discard_priority_key(static_cast<int>(a.t37)) >
        discard_priority_key(static_cast<int>(b.t37));
}
}  // namespace detail
}  // namespace hydra3::tpu_ext
