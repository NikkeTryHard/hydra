// Shared visible-count and exact no-ura yaku breakpoint helpers.
#pragma once

#include "basic_detail.cuh"

namespace mahcu::aivat_detail {

// Compute exact face count in visible tables (all 4 hands + unclaimed rivers + melds + revealed dora)
// for a single face `f in 0..33` using zero stack memory!
__device__ __forceinline__ int compute_visible_face_cnt(
    const fast::DeviceBatch& batch,
    const fast::ColdMeta& cm,
    int g,
    u32 dm,
    int n_dora,
    int f
) noexcept {
    int vis = 0;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const u32 hm = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandM0 + p)];
        const u32 hp = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandP0 + p)];
        const u32 hs = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandS0 + p)];
        const u32 hz = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandZ0 + p)];
        vis += swar_face_cnt(hm, hp, hs, hz, f);

        const int dc = static_cast<int>((dm >> static_cast<u32>(p * 5)) & 31U);
        for (int i = 0; i < dc && i < kMaxRiverTiles; ++i) {
            const u16 rv = batch.river[fast::aosoa_idx(g, 96, p * 24 + i)];
            if (rv != kEmptyRiver && !river_is_called_away(rv) &&
                to_tile_type(river_tile(rv)) == f) {
                ++vis;
            }
        }
        const int mc = static_cast<int>((hz >> 24U) & 7U);
        for (int m = 0; m < mc && m < kMaxMelds; ++m) {
            const u16 mw = batch.melds[fast::aosoa_idx(g, 16, p * 4 + m)];
            if (meld_is_empty(mw))
                continue;
            const int tgt = meld_target_type(mw);
            if (meld_is_chi(mw)) {
                const int lo = tgt - chi_index(meld_action(mw));
                if (f >= lo && f < lo + 3)
                    ++vis;
            } else if (tgt == f) {
                vis += meld_is_kan(mw) ? 4 : 3;
            }
        }
    }
    for (int d = 0; d < n_dora && d < kMaxDoraIndicators; ++d) {
        const int di = static_cast<int>(cm.dora_indicators[d]);
        if (di >= 0 && to_tile_type(di) == f)
            ++vis;
    }
    return vis;
}

__device__ __forceinline__ int player_meld_face_cnt(
    const fast::DeviceBatch& batch,
    int g,
    int p,
    u32 hz,
    int f
) noexcept {
    int c = 0;
    const int mc = static_cast<int>((hz >> 24U) & 7U);
    for (int m = 0; m < mc && m < kMaxMelds; ++m) {
        const u16 mw = batch.melds[fast::aosoa_idx(g, 16, p * 4 + m)];
        if (meld_is_empty(mw))
            continue;
        const int tgt = meld_target_type(mw);
        if (meld_is_chi(mw)) {
            const int lo = tgt - chi_index(meld_action(mw));
            if (f >= lo && f < lo + 3)
                ++c;
        } else if (tgt == f) {
            c += meld_is_kan(mw) ? 4 : 3;
        }
    }
    return c;
}

__device__ __forceinline__ int player_full_face_cnt(
    const fast::DeviceBatch& batch,
    int g,
    int p,
    int f
) noexcept {
    const u32 hm = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandM0 + p)];
    const u32 hp = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandP0 + p)];
    const u32 hs = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandS0 + p)];
    const u32 hz = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandZ0 + p)];
    return swar_face_cnt(hm, hp, hs, hz, f) + player_meld_face_cnt(batch, g, p, hz, f);
}

__device__ __forceinline__ void yaku_accum_suit_rt(
    YakuPatternState& state,
    const Tables& tables,
    int code,
    int suit,
    int last_tile_type,
    bool is_ron,
    int pattern
) noexcept {
    const bool in_range = (last_tile_type >= 0) && (suit == last_tile_type / 9);
    const int pos = (last_tile_type >= 0) ? (last_tile_type % 9) : 0;

    const u32 entry = yaku_entry(tables, code, pattern);
    const i32 head = static_cast<i32>(entry & 0xFU);
    const i32 chow = static_cast<i32>((entry >> 4U) & 0x7FU);
    const i32 pung = static_cast<i32>((entry >> 11U) & 0x1FFU);
    const i32 n_pung = static_cast<i32>((entry >> 20U) & 0x7U);
    const i32 n_double_chow_c = static_cast<i32>((entry >> 23U) & 0x3U);
    const i32 outside_c = static_cast<i32>((entry >> 25U) & 0x1U);
    const i32 nine_gates_c = static_cast<i32>(entry >> 26U);

    const i32 open_end = ((chow ^ (chow & 1)) << 2) | (chow ^ (chow & 0x40));
    state.is_pinfu = state.is_pinfu && (!in_range || ((open_end >> pos) & 1) == 1) && pung == 0;
    state.has_outside = state.has_outside && outside_c == 1;
    state.n_double_chow += n_double_chow_c;
    state.all_chow |= chow << (9 * suit);
    state.all_pung |= pung << (9 * suit);

    const i32 chow_range = chow | (chow << 1) | (chow << 2);
    const bool loss =
        is_ron && in_range && ((chow_range >> pos) & 1) == 0 && ((pung >> pos) & 1) == 1;
    state.n_concealed_pung += n_pung - (loss ? 1 : 0);
    state.nine_gates = state.nine_gates || nine_gates_c == 1;

    const i32 outside_pung = pung & 0b100000001;
    const i32 n_outside_pung = (outside_pung & 1) + ((outside_pung >> 8) & 1);
    const bool strong = in_range &&
        ((((1 << head) | ((chow & 1) << 2) | (chow & 0x40) | (chow << 1)) >> pos) & 1) == 1;
    const bool outside_loss = loss && ((outside_pung >> pos) & 1) == 1;
    state.fu += 4 * n_pung + 4 * n_outside_pung - (loss ? 2 : 0) - (outside_loss ? 2 : 0) +
        (strong ? 2 : 0);
}

// Register-only, STACK: 0 exact MahJax yaku+fu basic-points scorer (without ura dora!).
// IMPORTANT: (hm, hp, hs, hz) MUST be the exact 13-tile pre-win hand (strictly G^- measurable,
// NEVER containing the drawn winning tile) so exp and obs share identical pre-draw filtration!
// Returns 0 when the hand has no legal yaku on `win_f` (exact ato-zuke guard).
__device__ __forceinline__ int exact_swar_yaku_bp_no_ura(
    const fast::DeviceBatch& batch,
    const Tables& tables,
    const fast::ColdMeta& cm,
    int g,
    int p,
    u32 hm,
    u32 hp,
    u32 hs,
    u32 hz,
    int win_f,
    bool is_tsumo,
    int n_dora,
    bool is_riichi,
    bool is_dbl_r,
    bool is_ippatsu,
    bool is_haitei
) noexcept {
    u32 wm = hm, wp = hp, ws = hs, wz = hz;
    swar_add_face(wm, wp, ws, wz, win_f, 1);

    const bool is_ron = !is_tsumo;
    const int mc = static_cast<int>((hz >> 24U) & 7U);

    bool is_concealed = true;
    bool has_outside = true;
    i32 meld_chow = 0;
    i32 meld_pung = 0;
    int n_kan = 0;
    int n_closed_kan = 0;
    i32 meld_fu_total = 0;
    // Red fives counted strictly from pre-win hand + melds (G^- measurable across 34 faces).
    i32 red_fan = __popc((hz >> 21U) & 7U);
    u32 meld_honor_ge3 = 0U;
    u32 meld_suits = 0U;
    bool meld_has_tanyao = false;
    bool meld_has_honor = false;
    bool meld_has_term = false;
    bool meld_all_green = true;

#pragma unroll 1
    for (int m = 0; m < mc && m < kMaxMelds; ++m) {
        const u16 mw = batch.melds[fast::aosoa_idx(g, 16, p * 4 + m)];
        if (meld_is_empty(mw))
            continue;
        is_concealed = is_concealed && meld_is_closed_kan(mw);
        has_outside = has_outside && meld_has_outside(mw);
        n_kan += meld_is_kan(mw) ? 1 : 0;
        n_closed_kan += meld_is_closed_kan(mw) ? 1 : 0;
        meld_fu_total += meld_fu(mw);
        if (meld_contains_red(mw))
            ++red_fan;
        const int tgt = meld_target_type(mw);
        if (meld_is_chi(mw)) {
            const int start = clamp_int(tgt - chi_index(meld_action(mw)), 0, 31);
            meld_chow |= (1 << start);
            meld_suits |= (1U << static_cast<u32>(start / 9));
            meld_has_tanyao = true;
            const int sr = start % 9;
            if (sr == 0 || sr == 6)
                meld_has_term = true;
            if (start != 19)
                meld_all_green = false;
        } else if (tgt < 27) {
            meld_pung |= (1 << tgt);
            meld_suits |= (1U << static_cast<u32>(tgt / 9));
            const int r = tgt % 9;
            if (r == 0 || r == 8)
                meld_has_term = true;
            else
                meld_has_tanyao = true;
            if (!(tgt == 19 || tgt == 20 || tgt == 21 || tgt == 23 || tgt == 25))
                meld_all_green = false;
        } else {
            meld_has_honor = true;
            meld_honor_ge3 |= (1U << static_cast<u32>(tgt - 27));
            if (tgt != 32)
                meld_all_green = false;
        }
    }

    auto hcnt = [&](int h) -> int {
        return static_cast<int>((wz >> static_cast<u32>(h * 3)) & 7U);
    };
    const int pw_h = static_cast<int>(cm.round) / 4;
    const int sw_h = static_cast<int>(cm.seat_wind[p]);

    const bool is_pinfu_base = is_concealed && (mc == 0) && (win_f < 27) && (hcnt(0) < 3) &&
        (hcnt(1) < 3) && (hcnt(2) < 3) && (hcnt(3) < 3) && (hcnt(sw_h) == 0) && (hcnt(pw_h) == 0) &&
        (hcnt(4) == 0) && (hcnt(5) == 0) && (hcnt(6) == 0);

    int honor_triplets = 0;
    i32 honor_fu = 0;
    bool any_dragon_pair = false;
#pragma unroll
    for (int h = 0; h < 7; ++h) {
        const int c = hcnt(h);
        if (c >= 3)
            ++honor_triplets;
        if (c == 3)
            honor_fu += 4 * ((is_ron && win_f == 27 + h) ? 1 : 2);
        if (h >= 4 && c == 2)
            any_dragon_pair = true;
    }
    const i32 concealed_honor_pungs =
        honor_triplets + n_closed_kan - ((is_ron && win_f >= 27 && hcnt(win_f - 27) >= 3) ? 1 : 0);
    const bool seat_pair = (hcnt(sw_h) == 2);
    const bool prev_pair = (hcnt(pw_h) == 2);
    const i32 wind_pair_fu =
        (sw_h == pw_h && seat_pair) ? 4 : ((seat_pair ? 2 : 0) + (prev_pair ? 2 : 0));
    const i32 fu_base = (is_ron ? 0 : 2) + meld_fu_total + wind_pair_fu + honor_fu +
        (any_dragon_pair ? 2 : 0) + ((win_f >= 27 && hcnt(win_f - 27) == 2) ? 2 : 0);

    // Flattened hand + meld structural indicators (zero local arrays!)
    const bool hand_has_tanyao =
        ((wm & 0x00FFFFF8U) != 0U) || ((wp & 0x00FFFFF8U) != 0U) || ((ws & 0x00FFFFF8U) != 0U);
    const bool has_tanyao = hand_has_tanyao || meld_has_tanyao;
    const bool has_honor = ((wz & 0x001FFFFFU) != 0U) || meld_has_honor;
    const bool hand_has_term =
        ((wm & 0x07000007U) != 0U) || ((wp & 0x07000007U) != 0U) || ((ws & 0x07000007U) != 0U);
    const bool has_term = hand_has_term || meld_has_term;
    const u32 suits_mask = meld_suits | (((wm & 0x07FFFFFFU) != 0U) ? 1U : 0U) |
        (((wp & 0x07FFFFFFU) != 0U) ? 2U : 0U) | (((ws & 0x07FFFFFFU) != 0U) ? 4U : 0U);
    const int flush_suits = __popc(suits_mask);
    const bool is_flush = (flush_suits == 1);
    const bool has_suited = (flush_suits > 0);

    // Evaluate all 3 MahJax decomposition patterns sequentially in ONE YakuPatternState (low regs!).
    const int code0 = suit_code9(wm);
    const int code1 = suit_code9(wp);
    const int code2 = suit_code9(ws);
    i32 best_key = -1;
    u64 best_mask = 0ULL;
    i32 fu_best = 30;
    bool any_four_pungs = false;
    bool any_nine_gates = false;
#pragma unroll 1
    for (int pat = 0; pat < 3; ++pat) {
        YakuPatternState st{};
        reset_pattern_state(
            st,
            is_pinfu_base,
            has_outside,
            meld_chow,
            meld_pung,
            concealed_honor_pungs,
            fu_base
        );
        yaku_accum_suit_rt(st, tables, code0, 0, win_f, is_ron, pat);
        yaku_accum_suit_rt(st, tables, code1, 1, win_f, is_ron, pat);
        yaku_accum_suit_rt(st, tables, code2, 2, win_f, is_ron, pat);
        finish_pattern_fu(st, is_concealed, is_ron);
        if (st.n_concealed_pung == 4)
            any_four_pungs = true;
        if (st.nine_gates)
            any_nine_gates = true;
        const u64 mk = pattern_yaku_mask(st, is_concealed, has_honor, has_tanyao, n_kan);
        const i32 key = mask_fan(mk, is_concealed) * 200 + st.fu;
        if (key > best_key) {
            best_key = key;
            best_mask = mk;
            fu_best = st.fu;
        }
    }
    fu_best += (10 - fu_best % 10) % 10;

    // Chiitoitsu check (only possible when closed with 0 melds and not Ryanpeikou)
    if (mc == 0 && ((best_mask >> kYakuTwicePureDoubleChis) & 1ULL) == 0ULL) {
        int pairs2 = 0;
        auto cnt_p9 = [&](u32 w) {
#pragma unroll
            for (int r = 0; r < 9; ++r) {
                pairs2 += (((w >> static_cast<u32>(r * 3)) & 7U) == 2U) ? 1 : 0;
            }
        };
        cnt_p9(wm);
        cnt_p9(wp);
        cnt_p9(ws);
#pragma unroll
        for (int h = 0; h < 7; ++h) {
            pairs2 += (hcnt(h) == 2) ? 1 : 0;
        }
        if (pairs2 >= 7) {
            best_mask = 1ULL << kYakuSevenPairs;
            fu_best = 25;
        }
    }

    // Non-pattern yaku (100% parity with mahcu::yaku_evaluate)
    if (!has_honor && !has_term)
        best_mask |= 1ULL << kYakuAllSimples;
    if (is_flush && has_honor)
        best_mask |= 1ULL << kYakuHalfFlush;
    if (is_flush && !has_honor)
        best_mask |= 1ULL << kYakuFullFlush;
    if (!has_tanyao)
        best_mask |= 1ULL << kYakuAllTerminalsAndHonors;

    auto honor_ge3 = [&](int h) -> bool {
        return (hcnt(h) >= 3) || (((meld_honor_ge3 >> static_cast<u32>(h)) & 1U) != 0U);
    };
    auto honor_ge2 = [&](int h) -> bool {
        return (hcnt(h) >= 2) || (((meld_honor_ge3 >> static_cast<u32>(h)) & 1U) != 0U);
    };
    const int three_dragons =
        (honor_ge3(4) ? 1 : 0) + (honor_ge3(5) ? 1 : 0) + (honor_ge3(6) ? 1 : 0);
    const int four_winds = (honor_ge3(0) ? 1 : 0) + (honor_ge3(1) ? 1 : 0) +
        (honor_ge3(2) ? 1 : 0) + (honor_ge3(3) ? 1 : 0);
    if (honor_ge3(4))
        best_mask |= 1ULL << kYakuWhiteDragon;
    if (honor_ge3(5))
        best_mask |= 1ULL << kYakuGreenDragon;
    if (honor_ge3(6))
        best_mask |= 1ULL << kYakuRedDragon;
    if (three_dragons >= 2 && honor_ge2(4) && honor_ge2(5) && honor_ge2(6))
        best_mask |= 1ULL << kYakuLittleThreeDragons;
    if (is_concealed && is_tsumo)
        best_mask |= 1ULL << kYakuFullyConcealedHand;
    if (is_riichi)
        best_mask |= 1ULL << kYakuRiichi;
    if (honor_ge3(pw_h))
        best_mask |= 1ULL << (kYakuPrevalentWindEast + pw_h);
    if (honor_ge3(sw_h))
        best_mask |= 1ULL << (kYakuSeatWindEast + sw_h);

    // Yakuman check
    const int win_cnt = swar_face_cnt(wm, wp, ws, wz, win_f);
    const bool four_conc_win = any_four_pungs && ((win_cnt >= 3 && is_tsumo) || (win_cnt == 2));
    const bool all_orphans = (mc == 0) && !has_tanyao && ((wm & 7U) != 0U) &&
        (((wm >> 24U) & 7U) != 0U) && ((wp & 7U) != 0U) && (((wp >> 24U) & 7U) != 0U) &&
        ((ws & 7U) != 0U) && (((ws >> 24U) & 7U) != 0U) && (hcnt(0) > 0) && (hcnt(1) > 0) &&
        (hcnt(2) > 0) && (hcnt(3) > 0) && (hcnt(4) > 0) && (hcnt(5) > 0) && (hcnt(6) > 0);
    const bool all_green = meld_all_green && ((wm & 0x07FFFFFFU) == 0U) &&
        ((wp & 0x07FFFFFFU) == 0U) && ((ws & 0x071C7007U) == 0U) && ((wz & 0x001C7FFFU) == 0U);
    int yakuman_cnt = 0;
    if (three_dragons == 3)
        ++yakuman_cnt;
    if (four_conc_win)
        ++yakuman_cnt;
    if (!has_suited)
        ++yakuman_cnt;
    if (all_green)
        ++yakuman_cnt;
    if (!has_tanyao && !has_honor)
        ++yakuman_cnt;
    if (any_nine_gates)
        ++yakuman_cnt;
    if (all_orphans)
        ++yakuman_cnt;
    if (four_winds == 4 ||
        (four_winds == 3 && honor_ge2(0) && honor_ge2(1) && honor_ge2(2) && honor_ge2(3))) {
        ++yakuman_cnt;
    }
    if (n_kan == 4)
        ++yakuman_cnt;
    if (yakuman_cnt > 0) {
        return yaku_score(yakuman_cnt, 0, false);
    }

    const bool has_yaku = (best_mask != 0ULL) || is_dbl_r || is_ippatsu || is_haitei;
    if (!has_yaku) {
        return 0;
    }

    i32 han = mask_fan(best_mask, is_concealed) + red_fan + (is_dbl_r ? 1 : 0) +
        (is_ippatsu ? 1 : 0) + (is_haitei ? 1 : 0);
    // Omote dora hits (strictly G^- measurable; never reads ura_dora_indicators!)
    for (int d = 0; d < n_dora && d < kMaxDoraIndicators; ++d) {
        const int di = static_cast<int>(cm.dora_indicators[d]);
        if (di >= 0) {
            const int df = dora_next_face(to_tile_type(di));
            han += swar_face_cnt(wm, wp, ws, wz, df) + player_meld_face_cnt(batch, g, p, hz, df);
        }
    }
    return yaku_score(han, fu_best, false);
}

}  // namespace mahcu::aivat_detail
