// Yaku detection, fan and fu, ported from the pinned MahJax scorer.
//
// The per-suit decomposition comes from MahJax's own packed cache: each entry
// already lists the three candidate meld layouts with their chow/pung bit
// masks, exactly as the JAX judge consumes them. Keeping that table and the
// judge's selection rule is what makes scores line up bit for bit instead of
// merely "usually".
//
// The judge is written for device code first: it keeps no arrays in local
// memory. Counts live in a six-word, 5-bit-per-face register pack, the three
// MahJax decomposition patterns are three scalars instead of three accumulator
// arrays, and the yaku set is a 64-bit mask. `ptxas` reports STACK 0 for the
// look-ahead kernel that calls this on every lane.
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

// The eleven pattern-dependent yaku of MahJax's judge, as a bit mask.
MAHCU_HD MAHCU_INLINE u64 pattern_yaku_mask(
    const YakuPatternState& state,
    bool concealed,
    bool has_honor,
    bool has_tanyao,
    int n_kan
) {
    u64 mask = 0ULL;
    if (state.is_pinfu) {
        mask |= 1ULL << kYakuPinfu;
    }
    if (concealed && state.n_double_chow == 1) {
        mask |= 1ULL << kYakuPureDoubleChis;
    }
    if (state.n_double_chow == 2) {
        mask |= 1ULL << kYakuTwicePureDoubleChis;
    }
    if (state.has_outside && has_honor && has_tanyao) {
        mask |= 1ULL << kYakuOutsideHand;
    }
    if (state.has_outside && !has_honor) {
        mask |= 1ULL << kYakuTerminalsInAllSets;
    }
    if (is_pure_straight(state.all_chow)) {
        mask |= 1ULL << kYakuPureStraight;
    }
    if (is_triple_chow(state.all_chow)) {
        mask |= 1ULL << kYakuMixedTripleChis;
    }
    if (is_triple_pung(state.all_pung)) {
        mask |= 1ULL << kYakuTriplePons;
    }
    if (state.all_chow == 0) {
        mask |= 1ULL << kYakuAllPons;
    }
    if (state.n_concealed_pung == 3) {
        mask |= 1ULL << kYakuThreeConcealedPons;
    }
    if (n_kan == 3) {
        mask |= 1ULL << kYakuThreeKans;
    }
    return mask;
}

MAHCU_HD MAHCU_INLINE void finish_pattern_fu(YakuPatternState& state, bool concealed, bool is_ron) {
    if (state.is_pinfu) {
        state.fu = 0;
    }
    state.fu += 20;
    if (concealed && is_ron) {
        state.fu += 10;
    }
    if (!concealed && state.fu == 20) {
        state.fu += 10;
    }
}

// The thirteen orphan faces, in MahJax's enumeration order. A constexpr
// switch keeps the lookup usable from device code.
MAHCU_HD constexpr int orphan_tile_of(int index) {
    switch (index) {
        case 0:
            return 0;
        case 1:
            return 8;
        case 2:
            return 9;
        case 3:
            return 17;
        case 4:
            return 18;
        case 5:
            return 26;
        case 6:
            return 27;
        case 7:
            return 28;
        case 8:
            return 29;
        case 9:
            return 30;
        case 10:
            return 31;
        case 11:
            return 32;
        default:
            return 33;
    }
}

MAHCU_HD MAHCU_INLINE int low_bit_index(u64 value) {
#ifdef __CUDA_ARCH__
    return __ffsll(static_cast<long long>(value)) - 1;
#else
    return __builtin_ctzll(value);
#endif
}

MAHCU_HD MAHCU_INLINE i32 mask_fan(u64 mask, bool concealed) {
    i32 fan = 0;
    u64 rest = mask;
    while (rest != 0ULL) {
        fan += fan_of(concealed, low_bit_index(rest));
        rest &= rest - 1ULL;
    }
    return fan;
}

// Score a candidate winning hand. `dora_by_type` already includes ura dora when
// the winner is in riichi; `use_red_fives` controls the red-five fan.
MAHCU_HD inline YakuValue yaku_evaluate(
    const Tables& tables,
    const i8* hand37,
    const u16* melds,
    int n_meld,
    int last_tile,
    bool riichi_hand,
    bool is_ron,
    int prevalent_wind,
    int seat_wind,
    const i8* dora_by_type,
    bool use_red_fives,
    YakuBreakdown* breakdown = nullptr,
    bool enable_single_double_yakuman = false
) {
    if (last_tile < 0) {
        return {false, 0, 0};
    }

    // Red fives, counted from the raw 37-face hand plus the winning tile: a
    // red win tile raises exactly one of the three red faces by one.
    i32 red_fan = 0;
    if (use_red_fives) {
        red_fan += static_cast<i32>(hand37[34]) + static_cast<i32>(hand37[35]) +
            static_cast<i32>(hand37[36]) + (last_tile >= kTileTypes ? 1 : 0);
        for (int slot = 0; slot < n_meld && slot < kMaxMelds; ++slot) {
            red_fan += meld_contains_red(melds[slot]) ? 1 : 0;
        }
    }

    const int last_type = to_tile_type(last_tile);
    TileCounts counts = hand_counts(hand37);
    // The winning tile folds into its tile type for every last_tile value:
    // indices 34..36 are the red fives of faces 4, 13 and 22.
    tile_count_add(counts, last_type, 1U);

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

    const bool is_pinfu_base = is_hand_concealed && n_meld == 0 && last_type < 27 &&
        tile_count_get(counts, 27) < 3 && tile_count_get(counts, 28) < 3 &&
        tile_count_get(counts, 29) < 3 && tile_count_get(counts, 30) < 3 &&
        tile_count_get(counts, seat_tile) == 0 && tile_count_get(counts, prevalent_tile) == 0 &&
        tile_count_get(counts, 31) == 0 && tile_count_get(counts, 32) == 0 &&
        tile_count_get(counts, 33) == 0;

    int honor_triplets = 0;
    for (int honor = 27; honor < kTileTypes; ++honor) {
        honor_triplets += tile_count_get(counts, honor) >= 3 ? 1 : 0;
    }
    const i32 concealed_honor_pungs = honor_triplets + n_closed_kan -
        ((is_ron && last_type >= 27 && tile_count_get(counts, last_type) >= 3) ? 1 : 0);

    const bool seat_pair = tile_count_get(counts, seat_tile) == 2;
    const bool prevalent_pair = tile_count_get(counts, prevalent_tile) == 2;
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
        any_dragon_pair = any_dragon_pair || tile_count_get(counts, dragon) == 2;
    }
    fu_base += any_dragon_pair ? 2 : 0;
    for (int honor = 27; honor < 34; ++honor) {
        if (tile_count_get(counts, honor) == 3) {
            const bool ron_penalty = is_ron && last_type == honor;
            fu_base += 4 * (ron_penalty ? 1 : 2);
        }
    }
    if (last_type >= 27 && tile_count_get(counts, last_type) == 2) {
        fu_base += 2;
    }

    YakuPatternState pattern0{};
    YakuPatternState pattern1{};
    YakuPatternState pattern2{};
    reset_pattern_state(
        pattern0,
        is_pinfu_base,
        has_outside,
        meld_chow,
        meld_pung,
        concealed_honor_pungs,
        fu_base
    );
    reset_pattern_state(
        pattern1,
        is_pinfu_base,
        has_outside,
        meld_chow,
        meld_pung,
        concealed_honor_pungs,
        fu_base
    );
    reset_pattern_state(
        pattern2,
        is_pinfu_base,
        has_outside,
        meld_chow,
        meld_pung,
        concealed_honor_pungs,
        fu_base
    );

    const int code0 = suit_count_code<0>(counts);
    const int code1 = suit_count_code<1>(counts);
    const int code2 = suit_count_code<2>(counts);
    yaku_accumulate_suit<0>(pattern0, tables, code0, 0, last_type, is_ron);
    yaku_accumulate_suit<0>(pattern0, tables, code1, 1, last_type, is_ron);
    yaku_accumulate_suit<0>(pattern0, tables, code2, 2, last_type, is_ron);
    yaku_accumulate_suit<1>(pattern1, tables, code0, 0, last_type, is_ron);
    yaku_accumulate_suit<1>(pattern1, tables, code1, 1, last_type, is_ron);
    yaku_accumulate_suit<1>(pattern1, tables, code2, 2, last_type, is_ron);
    yaku_accumulate_suit<2>(pattern2, tables, code0, 0, last_type, is_ron);
    yaku_accumulate_suit<2>(pattern2, tables, code1, 1, last_type, is_ron);
    yaku_accumulate_suit<2>(pattern2, tables, code2, 2, last_type, is_ron);

    finish_pattern_fu(pattern0, is_hand_concealed, is_ron);
    finish_pattern_fu(pattern1, is_hand_concealed, is_ron);
    finish_pattern_fu(pattern2, is_hand_concealed, is_ron);

    TileCounts flatten = counts;
    for (int slot = 0; slot < kMaxMelds; ++slot) {
        meld_count_addition(flatten, melds[slot]);
    }

    int four_winds = 0;
    for (int wind = 27; wind < 31; ++wind) {
        four_winds += tile_count_get(flatten, wind) >= 3 ? 1 : 0;
    }
    int three_dragons = 0;
    for (int dragon = 31; dragon < 34; ++dragon) {
        three_dragons += tile_count_get(flatten, dragon) >= 3 ? 1 : 0;
    }
    const bool has_tanyao =
        suit_has_tanyao<0>(flatten) || suit_has_tanyao<1>(flatten) || suit_has_tanyao<2>(flatten);
    bool has_honor = false;
    for (int honor = 27; honor < 34; ++honor) {
        has_honor = has_honor || tile_count_get(flatten, honor) > 0;
    }
    const bool suited0 = suit_has_any<0>(flatten);
    const bool suited1 = suit_has_any<1>(flatten);
    const bool suited2 = suit_has_any<2>(flatten);
    const int flush_suits = (suited0 ? 1 : 0) + (suited1 ? 1 : 0) + (suited2 ? 1 : 0);
    const bool is_flush = flush_suits == 1;
    const bool has_suited = flush_suits > 0;
    const bool has_outside_in_flatten = suit_has_terminal<0>(flatten) ||
        suit_has_terminal<1>(flatten) || suit_has_terminal<2>(flatten);

    const i32 flatten_total = tile_counts_total(flatten);
    const i32 all_green = tile_count_get(flatten, 19) + tile_count_get(flatten, 20) +
        tile_count_get(flatten, 21) + tile_count_get(flatten, 23) + tile_count_get(flatten, 25) +
        tile_count_get(flatten, 32);

    const u64 mask0 = pattern_yaku_mask(pattern0, is_hand_concealed, has_honor, has_tanyao, n_kan);
    const u64 mask1 = pattern_yaku_mask(pattern1, is_hand_concealed, has_honor, has_tanyao, n_kan);
    const u64 mask2 = pattern_yaku_mask(pattern2, is_hand_concealed, has_honor, has_tanyao, n_kan);

    int best_pattern = 0;
    i32 best_key = mask_fan(mask0, is_hand_concealed) * 200 + pattern0.fu;
    u64 best_mask = mask0;
    i32 fu_best = pattern0.fu;
    const i32 key1 = mask_fan(mask1, is_hand_concealed) * 200 + pattern1.fu;
    if (key1 > best_key) {
        best_key = key1;
        best_pattern = 1;
        best_mask = mask1;
        fu_best = pattern1.fu;
    }
    const i32 key2 = mask_fan(mask2, is_hand_concealed) * 200 + pattern2.fu;
    if (key2 > best_key) {
        best_pattern = 2;
        best_mask = mask2;
        fu_best = pattern2.fu;
    }
    fu_best += (10 - fu_best % 10) % 10;

    const i32 hand_pairs = tile_counts_pairs(counts);
    const bool is_mentsu_hand =
        ((best_mask >> kYakuTwicePureDoubleChis) & 1ULL) != 0ULL || hand_pairs < 7;
    if (!is_mentsu_hand) {
        best_mask = 1ULL << kYakuSevenPairs;
        fu_best = 25;
    }

    if (!has_honor && !has_outside_in_flatten) {
        best_mask |= 1ULL << kYakuAllSimples;
    }
    if (is_flush && has_honor) {
        best_mask |= 1ULL << kYakuHalfFlush;
    }
    if (is_flush && !has_honor) {
        best_mask |= 1ULL << kYakuFullFlush;
    }
    if (!has_tanyao) {
        best_mask |= 1ULL << kYakuAllTerminalsAndHonors;
    }
    const bool dragon31 = tile_count_get(flatten, 31) >= 3;
    const bool dragon32 = tile_count_get(flatten, 32) >= 3;
    const bool dragon33 = tile_count_get(flatten, 33) >= 3;
    if (dragon31) {
        best_mask |= 1ULL << kYakuWhiteDragon;
    }
    if (dragon32) {
        best_mask |= 1ULL << kYakuGreenDragon;
    }
    if (dragon33) {
        best_mask |= 1ULL << kYakuRedDragon;
    }
    if (tile_count_get(flatten, 31) >= 2 && tile_count_get(flatten, 32) >= 2 &&
        tile_count_get(flatten, 33) >= 2 && three_dragons >= 2) {
        best_mask |= 1ULL << kYakuLittleThreeDragons;
    }
    if (is_hand_concealed && !is_ron) {
        best_mask |= 1ULL << kYakuFullyConcealedHand;
    }
    if (riichi_hand) {
        best_mask |= 1ULL << kYakuRiichi;
    }
    if (tile_count_get(flatten, prevalent_tile) >= 3) {
        best_mask |= 1ULL << (kYakuPrevalentWindEast + prevalent_wind);
    }
    if (tile_count_get(flatten, seat_tile) >= 3) {
        best_mask |= 1ULL << (kYakuSeatWindEast + seat_wind);
    }

    const i32 win_tile_count = tile_count_get(counts, last_type);
    const bool four_pungs = pattern0.n_concealed_pung == 4 || pattern1.n_concealed_pung == 4 ||
        pattern2.n_concealed_pung == 4;
    const bool four_concealed_tsumo = four_pungs && win_tile_count >= 3 && !is_ron;
    const bool four_concealed_single = four_pungs && win_tile_count == 2;
    bool all_orphans = true;
    for (int o = 0; o < 13; ++o) {
        const int tile = orphan_tile_of(o);
        all_orphans = all_orphans && tile_count_get(counts, tile) > 0;
    }
    const bool thirteen_orphans = all_orphans && !has_tanyao;
    const bool thirteen_orphans_thirteen_wait = thirteen_orphans && win_tile_count == 2;
    const int rank = last_type % 9;
    const bool any_nine_gates = pattern0.nine_gates || pattern1.nine_gates || pattern2.nine_gates;
    const bool nine_gates_nine_wait =
        any_nine_gates && win_tile_count == ((rank == 0 || rank == 8) ? 4 : 2);

    const i32 double_ym = enable_single_double_yakuman ? 2 : 1;
    i32 yakuman_count = 0;
    if (three_dragons == 3) {
        ++yakuman_count;
    }
    if (four_concealed_tsumo) {
        ++yakuman_count;
    }
    if (four_concealed_single) {
        yakuman_count += double_ym;
    }
    if (!has_suited) {
        ++yakuman_count;
    }
    if (all_green == flatten_total) {
        ++yakuman_count;
    }
    if (!has_tanyao && !has_honor) {
        ++yakuman_count;
    }
    if (any_nine_gates && !nine_gates_nine_wait) {
        ++yakuman_count;
    }
    if (nine_gates_nine_wait) {
        yakuman_count += double_ym;
    }
    if (thirteen_orphans && !thirteen_orphans_thirteen_wait) {
        ++yakuman_count;
    }
    if (thirteen_orphans_thirteen_wait) {
        yakuman_count += double_ym;
    }
    if (four_winds == 4) {
        yakuman_count += double_ym;
    }
    if (tile_count_get(flatten, 27) >= 2 && tile_count_get(flatten, 28) >= 2 &&
        tile_count_get(flatten, 29) >= 2 && tile_count_get(flatten, 30) >= 2 && four_winds == 3) {
        ++yakuman_count;
    }
    if (n_kan == 4) {
        ++yakuman_count;
    }

    if (yakuman_count > 0) {
        if (breakdown != nullptr) {
            *breakdown = YakuBreakdown{};
            breakdown->fan_yaku = yakuman_count;
            breakdown->red_fan = red_fan;
        }
        return {true, yakuman_count, 0};
    }

    const i32 fan_yaku = mask_fan(best_mask, is_hand_concealed);
    const bool has_yaku = best_mask != 0ULL;
    const i32 fan_dora = suit_dora_sum<0>(flatten, dora_by_type) +
        suit_dora_sum<1>(flatten, dora_by_type) + suit_dora_sum<2>(flatten, dora_by_type) +
        tile_count_get(flatten, 27) * static_cast<i32>(dora_by_type[27]) +
        tile_count_get(flatten, 28) * static_cast<i32>(dora_by_type[28]) +
        tile_count_get(flatten, 29) * static_cast<i32>(dora_by_type[29]) +
        tile_count_get(flatten, 30) * static_cast<i32>(dora_by_type[30]) +
        tile_count_get(flatten, 31) * static_cast<i32>(dora_by_type[31]) +
        tile_count_get(flatten, 32) * static_cast<i32>(dora_by_type[32]) +
        tile_count_get(flatten, 33) * static_cast<i32>(dora_by_type[33]);
    if (breakdown != nullptr) {
        breakdown->fan_yaku = fan_yaku;
        breakdown->fan_dora = fan_dora;
        breakdown->red_fan = red_fan;
        breakdown->best_pattern = best_pattern;
        breakdown->meld_fu = meld_fu_total;
        breakdown->base_fu = fu_base;
        breakdown->hand_concealed = static_cast<u8>(is_hand_concealed ? 1 : 0);
        breakdown->pattern_fu[0] = pattern0.fu;
        breakdown->pattern_fu[1] = pattern1.fu;
        breakdown->pattern_fu[2] = pattern2.fu;
        breakdown->tile_count = tile_counts_total(counts);
        for (int index = 0; index < kYakuCount; ++index) {
            breakdown->yaku[index] = static_cast<u8>(((best_mask >> index) & 1ULL) != 0ULL ? 1 : 0);
        }
    }
    return {has_yaku, fan_yaku + fan_dora + red_fan, fu_best};
}

}  // namespace mahcu
