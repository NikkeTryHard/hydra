// Yaku detection, fan and fu, ported from the pinned MahJax scorer.
//
// The per-suit decomposition comes from MahJax's own packed cache: each entry
// already lists the three candidate meld layouts with their chow/pung bit
// masks, exactly as the JAX judge consumes them. Keeping that table and the
// judge's selection rule is what makes scores line up bit for bit instead of
// merely "usually".
#pragma once

#include "h3sim/action.hpp"
#include "h3sim/common.hpp"
#include "h3sim/hand.hpp"
#include "h3sim/meld.hpp"
#include "h3sim/tables.hpp"

namespace h3sim {

inline constexpr int kYakuCount = 52;
inline constexpr int kYakuPatterns = 3;

// Indices into the packed fan tables; the order is MahJax's.
enum : u8 {
    kYakuFullyConcealedHand = 0,
    kYakuRiichi = 1,
    kYakuIppatsu = 2,
    kYakuRobbingKan = 3,
    kYakuDrawAfterKan = 4,
    kYakuBottomOfTheSea = 5,
    kYakuBottomOfTheRiver = 6,
    kYakuPinfu = 7,
    kYakuAllSimples = 8,
    kYakuPureDoubleChis = 9,
    kYakuSeatWindEast = 10,
    kYakuSeatWindSouth = 11,
    kYakuSeatWindWest = 12,
    kYakuSeatWindNorth = 13,
    kYakuPrevalentWindEast = 14,
    kYakuPrevalentWindSouth = 15,
    kYakuPrevalentWindWest = 16,
    kYakuPrevalentWindNorth = 17,
    kYakuWhiteDragon = 18,
    kYakuGreenDragon = 19,
    kYakuRedDragon = 20,
    kYakuDoubleRiichi = 21,
    kYakuSevenPairs = 22,
    kYakuOutsideHand = 23,
    kYakuPureStraight = 24,
    kYakuMixedTripleChis = 25,
    kYakuTriplePons = 26,
    kYakuThreeKans = 27,
    kYakuAllPons = 28,
    kYakuThreeConcealedPons = 29,
    kYakuLittleThreeDragons = 30,
    kYakuAllTerminalsAndHonors = 31,
    kYakuTwicePureDoubleChis = 32,
    kYakuTerminalsInAllSets = 33,
    kYakuHalfFlush = 34,
    kYakuFullFlush = 35,
    kYakuRenhou = 36,
    kYakuBlessingOfHeaven = 37,
    kYakuBlessingOfEarth = 38,
    kYakuBigThreeDragons = 39,
    kYakuFourConcealedPons = 40,
    kYakuCompletedFourConcealedPons = 41,
    kYakuAllHonors = 42,
    kYakuAllGreen = 43,
    kYakuAllTerminals = 44,
    kYakuNineGates = 45,
    kYakuPureNineGates = 46,
    kYakuThirteenOrphans = 47,
    kYakuCompletedThirteenOrphans = 48,
    kYakuBigFourWinds = 49,
    kYakuLittleFourWinds = 50,
    kYakuFourKans = 51,
};

// Fan values for open and closed hands. A switch keeps the lookup callable
// from device code, where a namespace-scope host table is not visible.
H3SIM_HD constexpr i32 fan_of(bool closed, int index) {
    switch (index) {
    case kYakuFullyConcealedHand:
        return closed ? 1 : 0;
    case kYakuRiichi:
        return closed ? 1 : 0;
    case kYakuPinfu:
        return closed ? 1 : 0;
    case kYakuAllSimples:
        return 1;
    case kYakuPureDoubleChis:
        return closed ? 1 : 0;
    case kYakuSeatWindEast:
    case kYakuSeatWindSouth:
    case kYakuSeatWindWest:
    case kYakuSeatWindNorth:
    case kYakuPrevalentWindEast:
    case kYakuPrevalentWindSouth:
    case kYakuPrevalentWindWest:
    case kYakuPrevalentWindNorth:
    case kYakuWhiteDragon:
    case kYakuGreenDragon:
    case kYakuRedDragon:
        return 1;
    case kYakuSevenPairs:
        return 2;
    case kYakuOutsideHand:
        return closed ? 2 : 1;
    case kYakuPureStraight:
        return closed ? 2 : 1;
    case kYakuMixedTripleChis:
        return closed ? 2 : 1;
    case kYakuTriplePons:
    case kYakuThreeKans:
    case kYakuAllPons:
    case kYakuThreeConcealedPons:
    case kYakuLittleThreeDragons:
    case kYakuAllTerminalsAndHonors:
        return 2;
    case kYakuTwicePureDoubleChis:
        return closed ? 3 : 0;
    case kYakuTerminalsInAllSets:
        return closed ? 3 : 2;
    case kYakuHalfFlush:
        return closed ? 3 : 2;
    case kYakuFullFlush:
        return closed ? 6 : 5;
    default:
        return 0;
    }
}

// Scoring tiers above 4 fan, in hundreds of points (MahJax's SCORES table).
H3SIM_HD constexpr i32 score_tier(int tier) {
    switch (tier) {
    case 0:
        return 2000;
    case 1:
        return 2000;
    case 2:
        return 3000;
    case 3:
        return 3000;
    case 4:
        return 4000;
    case 5:
        return 4000;
    case 6:
        return 4000;
    case 7:
        return 6000;
    case 8:
        return 6000;
    case 9:
        return 8000;
    case 10:
        return 8000;
    default:
        return 8000;
    }
}

// Basic points from fan and fu. A yakuman (fu == 0) is paid flat.
H3SIM_HD inline i32 yaku_score(i32 fan, i32 fu) {
    if (fu == 0) {
        return 8000 * fan;
    }
    const i32 capped_fan = fan < 5 ? fan : 5;
    const i32 raw = fu * (1 << (capped_fan + 2));
    if (raw < 2000) {
        return raw;
    }
    return score_tier(clamp_int(fan - 4, 0, 11));
}

struct YakuValue {
    bool has_yaku;
    i32 fan;
    i32 fu;
};

struct YakuBreakdown {
    u8 yaku[kYakuCount] = {};
    i32 fan_yaku = 0;
    i32 fan_dora = 0;
    i32 red_fan = 0;
    i32 tile_count = 0;
    i32 pattern_fu[kYakuPatterns] = {};
    i32 best_pattern = 0;
    i32 meld_fu = 0;
    i32 base_fu = 0;
    u8 hand_concealed = 0;
};

// One suit's contribution to the accumulator, mirroring MahJax's update().
struct YakuAccumulator {
    bool is_pinfu[kYakuPatterns];
    bool has_outside[kYakuPatterns];
    i32 n_double_chow[kYakuPatterns];
    i32 all_chow[kYakuPatterns];
    i32 all_pung[kYakuPatterns];
    i32 n_concealed_pung[kYakuPatterns];
    bool nine_gates[kYakuPatterns];
    i32 fu[kYakuPatterns];
};

H3SIM_HD inline bool chow_has_pattern(i32 chow, i32 pattern) {
    // pattern is a 27-bit block of three suit bitfields; 0b1001001 marks runs
    // 123, 456 and 789 within one suit.
    return ((chow & pattern) == pattern);
}

H3SIM_HD inline bool is_pure_straight(i32 chow) {
    constexpr i32 kRunPattern = 0b1001001;
    for (int suit = 0; suit < 3; ++suit) {
        const i32 shifted = chow >> (9 * suit);
        if ((shifted & kRunPattern) == kRunPattern) {
            return true;
        }
    }
    return false;
}

H3SIM_HD inline bool is_triple_chow(i32 chow) {
    constexpr i32 kTripletPattern = 0b1000000001000000001;
    for (int shift = 0; shift < 8; ++shift) {
        if (((chow >> shift) & kTripletPattern) == kTripletPattern) {
            return true;
        }
    }
    return false;
}

H3SIM_HD inline bool is_triple_pung(i32 pung) {
    constexpr i32 kTripletPattern = 0b1000000001000000001;
    for (int shift = 0; shift < 9; ++shift) {
        if (((pung >> shift) & kTripletPattern) == kTripletPattern) {
            return true;
        }
    }
    return false;
}

H3SIM_HD inline void yaku_accumulate_suit(YakuAccumulator &acc, const Tables &tables, int code,
                                          int suit, int last_tile_type, bool is_ron) {
    const bool in_range = last_tile_type >= 0 && suit == last_tile_type / 9;
    const int pos = last_tile_type >= 0 ? last_tile_type % 9 : 0;

    for (int pattern = 0; pattern < kYakuPatterns; ++pattern) {
        const u32 entry = yaku_entry(tables, code, pattern);
        const i32 head = static_cast<i32>(entry & 0xFU);
        const i32 chow = static_cast<i32>((entry >> 4) & 0x7FU);
        const i32 pung = static_cast<i32>((entry >> 11) & 0x1FFU);
        const i32 n_pung = static_cast<i32>((entry >> 20) & 0x7U);
        const i32 n_double_chow_c = static_cast<i32>((entry >> 23) & 0x3U);
        const i32 outside_c = static_cast<i32>((entry >> 25) & 0x1U);
        const i32 nine_gates_c = static_cast<i32>(entry >> 26);

        const i32 open_end = ((chow ^ (chow & 1)) << 2) | (chow ^ (chow & 0x40));
        acc.is_pinfu[pattern] =
                acc.is_pinfu[pattern] && (!in_range || ((open_end >> pos) & 1) == 1) && pung == 0;
        acc.has_outside[pattern] = acc.has_outside[pattern] && outside_c == 1;
        acc.n_double_chow[pattern] += n_double_chow_c;
        acc.all_chow[pattern] |= chow << (9 * suit);
        acc.all_pung[pattern] |= pung << (9 * suit);

        const i32 chow_range = chow | (chow << 1) | (chow << 2);
        const bool loss =
                is_ron && in_range && ((chow_range >> pos) & 1) == 0 && ((pung >> pos) & 1) == 1;
        acc.n_concealed_pung[pattern] += n_pung - (loss ? 1 : 0);
        acc.nine_gates[pattern] = acc.nine_gates[pattern] || nine_gates_c == 1;

        const i32 outside_pung = pung & 0b100000001;
        const i32 n_outside_pung = (outside_pung & 1) + ((outside_pung >> 8) & 1);
        const bool strong =
                in_range &&
                ((((1 << head) | ((chow & 1) << 2) | (chow & 0x40) | (chow << 1)) >> pos) & 1) == 1;
        const bool outside_loss = loss && ((outside_pung >> pos) & 1) == 1;
        acc.fu[pattern] += 4 * n_pung + 4 * n_outside_pung - (loss ? 2 : 0) -
                           (outside_loss ? 2 : 0) + (strong ? 2 : 0);
    }
}

H3SIM_HD inline void meld_addition(u16 meld, i32 *addition) {
    if (meld_is_empty(meld)) {
        return;
    }
    const int target = meld_target_type(meld);
    addition[target] += 3 * (meld_is_pon(meld) ? 1 : 0) + 4 * (meld_is_kan(meld) ? 1 : 0);
    if (meld_is_chi(meld)) {
        // MahJax clips the run start into the suit range. Real melds never
        // need it; random fuzz cases can hand us an impossible chi.
        const int start = clamp_int(target - chi_index(meld_action(meld)), 0, 31);
        for (int offset = 0; offset < 3; ++offset) {
            addition[start + offset] += 1;
        }
    }
}

// Score a candidate winning hand. `dora_by_type` already includes ura dora when
// the winner is in riichi; `use_red_fives` controls the red-five fan.
H3SIM_HD inline YakuValue yaku_evaluate(const Tables &tables, const i8 *hand37, const u16 *melds,
                                        int n_meld, int last_tile, bool riichi_hand, bool is_ron,
                                        int prevalent_wind, int seat_wind, const i32 *dora_by_type,
                                        bool use_red_fives, YakuBreakdown *breakdown = nullptr) {
    if (last_tile < 0) {
        return {false, 0, 0};
    }
    i8 hand[kTileTypesWithRed];
    for (int face = 0; face < kTileTypesWithRed; ++face) {
        hand[face] = hand37[face];
    }
    hand_add37(hand, last_tile);

    i32 red_fan = 0;
    if (use_red_fives) {
        red_fan += hand[34] + hand[35] + hand[36];
        for (int slot = 0; slot < n_meld; ++slot) {
            red_fan += meld_contains_red(melds[slot]) ? 1 : 0;
        }
    }

    i32 counts[kTileTypes];
    hand_to_34(hand, counts);
    const int last_type = to_tile_type(last_tile);
    const int seat_tile = 27 + seat_wind;
    const int prevalent_tile = 27 + prevalent_wind;

    bool is_hand_concealed = true;
    bool has_outside = true;
    i32 meld_chow = 0;
    i32 meld_pung = 0;
    int n_kan = 0;
    int n_closed_kan = 0;
    i32 meld_fu_total = 0;
    for (int slot = 0; slot < kMaxMelds; ++slot) {
        const u16 meld = melds[slot];
        if (meld_is_empty(meld)) {
            continue;
        }
        is_hand_concealed = is_hand_concealed && meld_is_closed_kan(meld);
        has_outside = has_outside && meld_has_outside(meld);
        n_kan += meld_is_kan(meld) ? 1 : 0;
        n_closed_kan += meld_is_closed_kan(meld) ? 1 : 0;
        meld_fu_total += meld_fu(meld);
        if (meld_is_chi(meld)) {
            const int start =
                    clamp_int(meld_target_type(meld) - chi_index(meld_action(meld)), 0, 31);
            meld_chow |= 1 << start;
        } else if ((meld_is_pon(meld) || meld_is_kan(meld)) && meld_target_type(meld) < 27) {
            meld_pung |= 1 << meld_target_type(meld);
        }
    }

    const bool is_pinfu_base =
            is_hand_concealed && n_meld == 0 && last_type < 27 && counts[27] < 3 &&
            counts[28] < 3 && counts[29] < 3 && counts[30] < 3 && counts[seat_tile] == 0 &&
            counts[prevalent_tile] == 0 && counts[31] == 0 && counts[32] == 0 && counts[33] == 0;

    int honor_triplets = 0;
    for (int honor = 27; honor < kTileTypes; ++honor) {
        honor_triplets += counts[honor] >= 3 ? 1 : 0;
    }
    const i32 concealed_honor_pungs =
            honor_triplets + n_closed_kan -
            ((is_ron && last_type >= 27 && counts[last_type] >= 3) ? 1 : 0);

    const bool seat_pair = counts[seat_tile] == 2;
    const bool prevalent_pair = counts[prevalent_tile] == 2;
    const bool renfu_pair = seat_tile == prevalent_tile && seat_pair;
    i32 wind_pair_fu = 0;
    if (renfu_pair) {
        wind_pair_fu = 4;
    } else {
        wind_pair_fu += seat_pair ? 2 : 0;
        wind_pair_fu += prevalent_pair ? 2 : 0;
    }

    i32 fu_base = (is_ron ? 0 : 2) + meld_fu_total + wind_pair_fu;
    bool any_dragon_pair = false;
    for (int dragon = 31; dragon < 34; ++dragon) {
        any_dragon_pair = any_dragon_pair || counts[dragon] == 2;
    }
    fu_base += any_dragon_pair ? 2 : 0;
    for (int honor = 27; honor < 34; ++honor) {
        if (counts[honor] == 3) {
            const bool ron_penalty = is_ron && last_type == honor;
            fu_base += 4 * (ron_penalty ? 1 : 2);
        }
    }
    if (last_type >= 27 && counts[last_type] == 2) {
        fu_base += 1;
    }

    YakuAccumulator acc{};
    for (int pattern = 0; pattern < kYakuPatterns; ++pattern) {
        acc.is_pinfu[pattern] = is_pinfu_base;
        acc.has_outside[pattern] = has_outside;
        acc.all_chow[pattern] = meld_chow;
        acc.all_pung[pattern] = meld_pung;
        acc.n_concealed_pung[pattern] = concealed_honor_pungs;
        acc.fu[pattern] = fu_base;
    }
    for (int suit = 0; suit < 3; ++suit) {
        int code = 0;
        for (int rank = 0; rank < 9; ++rank) {
            code += counts[suit * 9 + rank] * pow5(rank);
        }
        yaku_accumulate_suit(acc, tables, code, suit, last_type, is_ron);
    }
    for (int pattern = 0; pattern < kYakuPatterns; ++pattern) {
        if (acc.is_pinfu[pattern]) {
            acc.fu[pattern] = 0;
        }
        acc.fu[pattern] += 20;
        if (is_hand_concealed && is_ron) {
            acc.fu[pattern] += 10;
        }
        if (!is_hand_concealed && acc.fu[pattern] == 20) {
            acc.fu[pattern] += 10;
        }
    }

    i32 flatten[kTileTypes];
    for (int type = 0; type < kTileTypes; ++type) {
        flatten[type] = counts[type];
    }
    for (int slot = 0; slot < kMaxMelds; ++slot) {
        meld_addition(melds[slot], flatten);
    }

    int four_winds = 0;
    for (int wind = 27; wind < 31; ++wind) {
        four_winds += flatten[wind] >= 3 ? 1 : 0;
    }
    int three_dragons = 0;
    for (int dragon = 31; dragon < 34; ++dragon) {
        three_dragons += flatten[dragon] >= 3 ? 1 : 0;
    }
    bool has_tanyao = false;
    for (int tile = 0; tile < kTileTypes; ++tile) {
        has_tanyao = has_tanyao || (is_tanyao_tile(tile) && flatten[tile] != 0);
    }
    bool has_honor = false;
    for (int honor = 27; honor < 34; ++honor) {
        has_honor = has_honor || flatten[honor] > 0;
    }
    int flush_suits = 0;
    for (int suit = 0; suit < 3; ++suit) {
        bool any = false;
        for (int rank = 0; rank < 9; ++rank) {
            any = any || flatten[suit * 9 + rank] > 0;
        }
        flush_suits += any ? 1 : 0;
    }
    const bool is_flush = flush_suits == 1;

    bool yaku[kYakuCount][kYakuPatterns] = {};
    for (int pattern = 0; pattern < kYakuPatterns; ++pattern) {
        yaku[kYakuPinfu][pattern] = acc.is_pinfu[pattern];
        yaku[kYakuPureDoubleChis][pattern] = is_hand_concealed && acc.n_double_chow[pattern] == 1;
        yaku[kYakuTwicePureDoubleChis][pattern] = acc.n_double_chow[pattern] == 2;
        yaku[kYakuOutsideHand][pattern] = acc.has_outside[pattern] && has_honor && has_tanyao;
        yaku[kYakuTerminalsInAllSets][pattern] = acc.has_outside[pattern] && !has_honor;
        yaku[kYakuPureStraight][pattern] = is_pure_straight(acc.all_chow[pattern]);
        yaku[kYakuMixedTripleChis][pattern] = is_triple_chow(acc.all_chow[pattern]);
        yaku[kYakuTriplePons][pattern] = is_triple_pung(acc.all_pung[pattern]);
        yaku[kYakuAllPons][pattern] = acc.all_chow[pattern] == 0;
        yaku[kYakuThreeConcealedPons][pattern] = acc.n_concealed_pung[pattern] == 3;
        yaku[kYakuThreeKans][pattern] = n_kan == 3;
    }

    int best_pattern = 0;
    i32 best_key = -1;
    for (int pattern = 0; pattern < kYakuPatterns; ++pattern) {
        i32 fan_sum = 0;
        for (int index = 0; index < kYakuCount; ++index) {
            if (yaku[index][pattern]) {
                fan_sum += fan_of(is_hand_concealed, index);
            }
        }
        const i32 key = fan_sum * 200 + acc.fu[pattern];
        if (key > best_key) {
            best_key = key;
            best_pattern = pattern;
        }
    }

    bool yaku_best[kYakuCount] = {};
    for (int index = 0; index < kYakuCount; ++index) {
        yaku_best[index] = yaku[index][best_pattern];
    }
    i32 fu_best = acc.fu[best_pattern];
    fu_best += (10 - fu_best % 10) % 10;

    int hand_pairs = 0;
    for (int type = 0; type < kTileTypes; ++type) {
        hand_pairs += counts[type] == 2 ? 1 : 0;
    }
    const bool is_mentsu_hand = yaku_best[kYakuTwicePureDoubleChis] || hand_pairs < 7;
    if (!is_mentsu_hand) {
        for (int index = 0; index < kYakuCount; ++index) {
            yaku_best[index] = index == kYakuSevenPairs;
        }
        fu_best = 25;
    }

    bool has_outside_in_flatten = false;
    for (int tile = 0; tile < 27; ++tile) {
        const int rank = tile % 9;
        has_outside_in_flatten =
                has_outside_in_flatten || ((rank == 0 || rank == 8) && flatten[tile] > 0);
    }
    yaku_best[kYakuAllSimples] = !has_honor && !has_outside_in_flatten;
    yaku_best[kYakuHalfFlush] = is_flush && has_honor;
    yaku_best[kYakuFullFlush] = is_flush && !has_honor;
    yaku_best[kYakuAllTerminalsAndHonors] = !has_tanyao;
    yaku_best[kYakuWhiteDragon] = flatten[31] >= 3;
    yaku_best[kYakuGreenDragon] = flatten[32] >= 3;
    yaku_best[kYakuRedDragon] = flatten[33] >= 3;
    yaku_best[kYakuLittleThreeDragons] =
            flatten[31] >= 2 && flatten[32] >= 2 && flatten[33] >= 2 && three_dragons >= 2;
    yaku_best[kYakuFullyConcealedHand] = is_hand_concealed && !is_ron;
    yaku_best[kYakuRiichi] = riichi_hand;
    yaku_best[kYakuPrevalentWindEast + prevalent_wind] = flatten[prevalent_tile] >= 3;
    yaku_best[kYakuSeatWindEast + seat_wind] = flatten[seat_tile] >= 3;

    const int win_tile_count = counts[last_type];
    bool four_pungs = false;
    for (int pattern = 0; pattern < kYakuPatterns; ++pattern) {
        four_pungs = four_pungs || acc.n_concealed_pung[pattern] == 4;
    }
    const bool four_concealed_tsumo = four_pungs && win_tile_count >= 3 && !is_ron;
    const bool four_concealed_single = four_pungs && win_tile_count == 2;
    bool all_orphans = true;
    for (int tile = 0; tile < kTileTypes; ++tile) {
        if (is_orphan_tile(tile)) {
            all_orphans = all_orphans && counts[tile] > 0;
        }
    }
    const bool thirteen_orphans = all_orphans && !has_tanyao;
    const bool thirteen_orphans_thirteen_wait = thirteen_orphans && win_tile_count == 2;
    const int rank = last_type % 9;
    bool any_nine_gates = false;
    for (int pattern = 0; pattern < kYakuPatterns; ++pattern) {
        any_nine_gates = any_nine_gates || acc.nine_gates[pattern];
    }
    const bool nine_gates_nine_wait =
            any_nine_gates && win_tile_count == ((rank == 0 || rank == 8) ? 4 : 2);

    bool yakuman[kYakuCount] = {};
    yakuman[kYakuBigThreeDragons] = three_dragons == 3;
    yakuman[kYakuFourConcealedPons] = four_concealed_tsumo;
    yakuman[kYakuCompletedFourConcealedPons] = four_concealed_single;
    bool has_suited = false;
    for (int type = 0; type < 27; ++type) {
        has_suited = has_suited || flatten[type] > 0;
    }
    yakuman[kYakuAllHonors] = !has_suited;
    int all_green = 0;
    int flatten_total = 0;
    for (int type = 0; type < kTileTypes; ++type) {
        if (is_all_green_tile(type)) {
            all_green += flatten[type];
        }
        flatten_total += flatten[type];
    }
    yakuman[kYakuAllGreen] = all_green == flatten_total;
    yakuman[kYakuAllTerminals] = !has_tanyao && !has_honor;
    yakuman[kYakuNineGates] = any_nine_gates && !nine_gates_nine_wait;
    yakuman[kYakuPureNineGates] = nine_gates_nine_wait;
    yakuman[kYakuThirteenOrphans] = thirteen_orphans && !thirteen_orphans_thirteen_wait;
    yakuman[kYakuCompletedThirteenOrphans] = thirteen_orphans_thirteen_wait;
    yakuman[kYakuBigFourWinds] = four_winds == 4;
    yakuman[kYakuLittleFourWinds] = flatten[27] >= 2 && flatten[28] >= 2 && flatten[29] >= 2 &&
                                    flatten[30] >= 2 && four_winds == 3;
    yakuman[kYakuFourKans] = n_kan == 4;

    i32 yakuman_count = 0;
    for (int index = 0; index < kYakuCount; ++index) {
        yakuman_count += yakuman[index] ? 1 : 0;
    }
    if (yakuman_count > 0) {
        if (breakdown != nullptr) {
            *breakdown = YakuBreakdown{};
            breakdown->fan_yaku = yakuman_count;
            breakdown->red_fan = red_fan;
        }
        return {true, yakuman_count, 0};
    }

    i32 fan_yaku = 0;
    bool has_yaku = false;
    for (int index = 0; index < kYakuCount; ++index) {
        if (yaku_best[index]) {
            fan_yaku += fan_of(is_hand_concealed, index);
            has_yaku = true;
        }
    }
    i32 fan_dora = 0;
    for (int type = 0; type < kTileTypes; ++type) {
        fan_dora += flatten[type] * dora_by_type[type];
    }
    if (breakdown != nullptr) {
        breakdown->fan_yaku = fan_yaku;
        breakdown->fan_dora = fan_dora;
        breakdown->red_fan = red_fan;
        breakdown->best_pattern = best_pattern;
        breakdown->meld_fu = meld_fu_total;
        breakdown->base_fu = fu_base;
        breakdown->hand_concealed = is_hand_concealed ? 1 : 0;
        for (int pattern = 0; pattern < kYakuPatterns; ++pattern) {
            breakdown->pattern_fu[pattern] = acc.fu[pattern];
        }
        breakdown->tile_count = 0;
        for (int type = 0; type < kTileTypes; ++type) {
            breakdown->tile_count += counts[type];
        }
        for (int index = 0; index < kYakuCount; ++index) {
            breakdown->yaku[index] = yaku_best[index] ? 1 : 0;
        }
    }
    return {has_yaku, fan_yaku + fan_dora + red_fan, fu_best};
}

} // namespace h3sim
