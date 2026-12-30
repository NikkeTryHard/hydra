#pragma once

#include "mahcu/action.hpp"
#include "mahcu/common.hpp"
#include "mahcu/hand.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/tables.hpp"

namespace mahcu {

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
MAHCU_HD constexpr i32 fan_of(bool closed, int index) {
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
MAHCU_HD constexpr i32 score_tier(int tier) {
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

// Basic points from fan and fu. A yakuman, indicated by fu equal to 0, is paid flat.
MAHCU_HD inline i32 yaku_score(i32 fan, i32 fu, bool enable_kiriage_mangan = false) {
    if (fu == 0) {
        return 8000 * fan;
    }
    if (enable_kiriage_mangan && ((fan == 4 && fu == 30) || (fan == 3 && fu == 60))) {
        return 2000;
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

// Zero-stack face counts.
//
// The judge used to keep i32 counts[34] and i32 flatten[34] in local memory.
// Both now live in one register pack: 34 faces across six 32-bit words, with six
// 5-bit fields per word. Five bits cover every reachable value, including the
// synthetic meld stacks the yaku fuzz harness builds, where four independent kan
// melds add 16 on top of a 5-copy hand face. Every accessor selects its word with
// an explicit compare chain, because a dynamically indexed array would send the
// whole pack straight back to local memory.
struct TileCounts {
    u32 w0;
    u32 w1;
    u32 w2;
    u32 w3;
    u32 w4;
    u32 w5;
};

MAHCU_HD MAHCU_INLINE i32 tile_count_get(const TileCounts& counts, int index) {
    const u32 idx = static_cast<u32>(index);
    const u32 shift = (idx % 6U) * 5U;
    switch (idx / 6U) {
        case 0U:
            return static_cast<i32>((counts.w0 >> shift) & 0x1FU);
        case 1U:
            return static_cast<i32>((counts.w1 >> shift) & 0x1FU);
        case 2U:
            return static_cast<i32>((counts.w2 >> shift) & 0x1FU);
        case 3U:
            return static_cast<i32>((counts.w3 >> shift) & 0x1FU);
        case 4U:
            return static_cast<i32>((counts.w4 >> shift) & 0x1FU);
        case 5U:
            return static_cast<i32>((counts.w5 >> shift) & 0x1FU);
        default:
            return 0;
    }
}

MAHCU_HD MAHCU_INLINE void tile_count_add(TileCounts& counts, int index, u32 delta) {
    const u32 idx = static_cast<u32>(index);
    const u32 inc = delta << ((idx % 6U) * 5U);
    switch (idx / 6U) {
        case 0U:
            counts.w0 += inc;
            break;
        case 1U:
            counts.w1 += inc;
            break;
        case 2U:
            counts.w2 += inc;
            break;
        case 3U:
            counts.w3 += inc;
            break;
        case 4U:
            counts.w4 += inc;
            break;
        case 5U:
            counts.w5 += inc;
            break;
        default:
            break;
    }
}

template <int Base>
MAHCU_HD MAHCU_INLINE u32 pack_six_faces(const i8* hand37) {
    u32 word = 0U;
    for (int face = 0; face < 6; ++face) {
        // Counts sit in five-bit fields. A rules-invalid action can leave a
        // negative copy; clamp it instead of shifting a sign-extended value
        // across the neighbouring field.
        const int count = static_cast<int>(hand37[Base + face]);
        const u32 field = static_cast<u32>(count < 0 ? 0 : (count > 31 ? 31 : count));
        word |= field << (face * 5);
    }
    return word;
}

// A red-five count as a field increment; negative copies clamp to zero.
MAHCU_HD MAHCU_INLINE u32 red_field(i8 red) {
    return static_cast<u32>(red < 0 ? 0 : red);
}

// 37-face red-aware hand to the six-word 34-face pack, red fives folded into
// their type exactly like hand_to_34.
MAHCU_HD MAHCU_INLINE TileCounts hand_counts(const i8* hand37) {
    TileCounts counts{};
    counts.w0 = pack_six_faces<0>(hand37);
    counts.w1 = pack_six_faces<6>(hand37);
    counts.w2 = pack_six_faces<12>(hand37);
    counts.w3 = pack_six_faces<18>(hand37);
    counts.w4 = pack_six_faces<24>(hand37);
    // Faces 30..33 only: 34 and 35 in the source are the red-five counts,
    // which belong folded into faces 4 and 13.
    counts.w5 = pack_six_faces<30>(hand37) & 0x000FFFFFU;
    tile_count_add(counts, 4, red_field(hand37[34]));
    tile_count_add(counts, 13, red_field(hand37[35]));
    tile_count_add(counts, 22, red_field(hand37[36]));
    return counts;
}

MAHCU_HD MAHCU_INLINE i32 pack_word_sum(u32 word) {
    i32 sum = 0;
    for (int field = 0; field < 6; ++field) {
        sum += static_cast<i32>((word >> (field * 5)) & 0x1FU);
    }
    return sum;
}

MAHCU_HD MAHCU_INLINE i32 pack_word_pairs(u32 word) {
    i32 pairs = 0;
    for (int field = 0; field < 6; ++field) {
        pairs += ((word >> (field * 5)) & 0x1FU) == 2U ? 1 : 0;
    }
    return pairs;
}

MAHCU_HD MAHCU_INLINE i32 tile_counts_total(const TileCounts& counts) {
    return pack_word_sum(counts.w0) + pack_word_sum(counts.w1) + pack_word_sum(counts.w2) +
        pack_word_sum(counts.w3) + pack_word_sum(counts.w4) + pack_word_sum(counts.w5);
}

MAHCU_HD MAHCU_INLINE i32 tile_counts_pairs(const TileCounts& counts) {
    return pack_word_pairs(counts.w0) + pack_word_pairs(counts.w1) + pack_word_pairs(counts.w2) +
        pack_word_pairs(counts.w3) + pack_word_pairs(counts.w4) + pack_word_pairs(counts.w5);
}

template <int Suit>
MAHCU_HD MAHCU_INLINE int suit_count_code(const TileCounts& counts) {
    i32 code = 0;
    for (int rank = 0; rank < 9; ++rank) {
        code += tile_count_get(counts, Suit * 9 + rank) * pow5(rank);
    }
    return code;
}

template <int Suit>
MAHCU_HD MAHCU_INLINE bool suit_has_any(const TileCounts& counts) {
    bool any = false;
    for (int rank = 0; rank < 9; ++rank) {
        any = any || tile_count_get(counts, Suit * 9 + rank) > 0;
    }
    return any;
}

template <int Suit>
MAHCU_HD MAHCU_INLINE bool suit_has_tanyao(const TileCounts& counts) {
    bool any = false;
    for (int rank = 1; rank < 8; ++rank) {
        any = any || tile_count_get(counts, Suit * 9 + rank) > 0;
    }
    return any;
}

template <int Suit>
MAHCU_HD MAHCU_INLINE bool suit_has_terminal(const TileCounts& counts) {
    return tile_count_get(counts, Suit * 9) > 0 || tile_count_get(counts, Suit * 9 + 8) > 0;
}

template <int Suit>
MAHCU_HD MAHCU_INLINE i32 suit_dora_sum(const TileCounts& counts, const i8* dora_by_type) {
    i32 sum = 0;
    for (int rank = 0; rank < 9; ++rank) {
        sum += tile_count_get(counts, Suit * 9 + rank) *
            static_cast<i32>(dora_by_type[Suit * 9 + rank]);
    }
    return sum;
}

// One pattern's slice of MahJax's update(): all the state the three pattern
// candidates keep separately, as plain scalars.
struct YakuPatternState {
    bool is_pinfu;
    bool has_outside;
    i32 n_double_chow;
    i32 all_chow;
    i32 all_pung;
    i32 n_concealed_pung;
    bool nine_gates;
    i32 fu;
};

MAHCU_HD MAHCU_INLINE void reset_pattern_state(
    YakuPatternState& state,
    bool is_pinfu_base,
    bool has_outside,
    i32 meld_chow,
    i32 meld_pung,
    i32 concealed_honor_pungs,
    i32 fu_base
) {
    state.is_pinfu = is_pinfu_base;
    state.has_outside = has_outside;
    state.n_double_chow = 0;
    state.all_chow = meld_chow;
    state.all_pung = meld_pung;
    state.n_concealed_pung = concealed_honor_pungs;
    state.nine_gates = false;
    state.fu = fu_base;
}

MAHCU_HD inline bool chow_has_pattern(i32 chow, i32 pattern) {
    // pattern is a 27-bit block of three suit bitfields; 0b1001001 marks runs
    // 123, 456 and 789 within one suit.
    return ((chow & pattern) == pattern);
}

MAHCU_HD inline bool is_pure_straight(i32 chow) {
    constexpr i32 kRunPattern = 0b1001001;
    for (int suit = 0; suit < 3; ++suit) {
        const i32 shifted = chow >> (9 * suit);
        if ((shifted & kRunPattern) == kRunPattern) {
            return true;
        }
    }
    return false;
}

MAHCU_HD inline bool is_triple_chow(i32 chow) {
    constexpr i32 kTripletPattern = 0b1000000001000000001;
    for (int shift = 0; shift < 8; ++shift) {
        if (((chow >> shift) & kTripletPattern) == kTripletPattern) {
            return true;
        }
    }
    return false;
}

MAHCU_HD inline bool is_triple_pung(i32 pung) {
    constexpr i32 kTripletPattern = 0b1000000001000000001;
    for (int shift = 0; shift < 9; ++shift) {
        if (((pung >> shift) & kTripletPattern) == kTripletPattern) {
            return true;
        }
    }
    return false;
}

// `Pattern` is the MahJax decomposition slot; instantiating this three times
// keeps every accumulator field in a register.
template <int Pattern>
MAHCU_HD MAHCU_INLINE void yaku_accumulate_suit(
    YakuPatternState& state,
    const Tables& tables,
    int code,
    int suit,
    int last_tile_type,
    bool is_ron
) {
    const bool in_range = last_tile_type >= 0 && suit == last_tile_type / 9;
    const int pos = last_tile_type >= 0 ? last_tile_type % 9 : 0;

    const u32 entry = yaku_entry(tables, code, Pattern);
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

// A meld's contribution to the flattened count vector. MahJax clips the run
// start into the suit range: real melds never need it, random fuzz cases can
// hand us an impossible chi.
MAHCU_HD MAHCU_INLINE void meld_count_addition(TileCounts& counts, u16 meld) {
    if (meld_is_empty(meld)) {
        return;
    }
    const int target = meld_target_type(meld);
    u32 amount = 0U;
    if (meld_is_pon(meld)) {
        amount += 3U;
    }
    if (meld_is_kan(meld)) {
        amount += 4U;
    }
    tile_count_add(counts, target, amount);
    if (meld_is_chi(meld)) {
        const int start = clamp_int(target - chi_index(meld_action(meld)), 0, 31);
        for (int offset = 0; offset < 3; ++offset) {
            tile_count_add(counts, start + offset, 1U);
        }
    }
}

}  // namespace mahcu
