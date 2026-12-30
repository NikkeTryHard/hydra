#pragma once

namespace mahcu {

// Counts of the 34 ordinary faces, red fives folded into their type.
MAHCU_HD inline void hand_to_34(const i8* hand, i32* out) {
    for (int tile = 0; tile < kTileTypes; ++tile) {
        out[tile] = hand[tile];
    }
    out[4] += hand[34];
    out[13] += hand[35];
    out[22] += hand[36];
}

// Adds to a 37-face hand. The tile id is the storage index, so a red five
// increments its own face rather than the black five's.
MAHCU_HD inline void hand_add37(i8* hand, int tile, int amount = 1) {
    hand[tile] = static_cast<i8>(hand[tile] + amount);
}

MAHCU_HD inline void hand_sub37(i8* hand, int tile, int amount = 1) {
    // A count never goes below zero. Illegal actions are still applied (the
    // reference penalties are computed on the stepped state), and a negative
    // count would later fold into a three-bit SWAR field and index the lookup
    // tables far out of range.
    const int idx = jax_idx_write(tile, kTileTypesWithRed);
    if (idx < 0) {
        return;
    }
    const int next = static_cast<int>(hand[idx]) - amount;
    hand[idx] = static_cast<i8>(next < 0 ? 0 : next);
}

MAHCU_HD inline bool hand_has_red_of(const i8* hand, int tile_type) {
    return is_five_type(tile_type) && hand[to_red(tile_type)] > 0;
}

MAHCU_HD inline bool hand_can_no_red_chi(const i8* hand, int tile, int action) {
    const int type = to_tile_type(tile);
    if (type < 0 || type >= 27) {
        return false;
    }
    const int idx = chi_index(action);
    const int rank = type % 9;
    if (idx == 0) {
        return rank < 7 && hand[type + 1] > 0 && hand[type + 2] > 0;
    }
    if (idx == 1) {
        return rank > 0 && rank < 8 && hand[type - 1] > 0 && hand[type + 1] > 0;
    }
    if (idx == 2) {
        return rank > 1 && hand[type - 2] > 0 && hand[type - 1] > 0;
    }
    return false;
}

MAHCU_HD inline bool hand_can_red_chi(const i8* hand37, int tile, int action) {
    const int type = to_tile_type(tile);
    const int idx = chi_index(action);
    const int base_action = kActionChiL + 2 * idx;

    // MahJax tests the black-only shape against the folded counts: a red five
    // can stand in for a black one in the run, and the redness is checked
    // separately below.
    i32 folded[kTileTypes];
    hand_to_34(hand37, folded);
    i8 folded_i8[kTileTypes];
    for (int face = 0; face < kTileTypes; ++face) {
        folded_i8[face] = static_cast<i8>(folded[face]);
    }
    if (!hand_can_no_red_chi(folded_i8, tile, base_action)) {
        return false;
    }
    if (idx == 0) {
        return hand_has_red_of(hand37, type + 1) || hand_has_red_of(hand37, type + 2);
    }
    if (idx == 1) {
        return hand_has_red_of(hand37, type - 1) || hand_has_red_of(hand37, type + 1);
    }
    return hand_has_red_of(hand37, type - 2) || hand_has_red_of(hand37, type - 1);
}

MAHCU_HD inline bool hand_can_chi(const i8* hand, int tile, int action) {
    return is_red_chi_action(action) ? hand_can_red_chi(hand, tile, action)
                                     : hand_can_no_red_chi(hand, tile, action);
}

// Only ordinary copies count: a red five cannot be ponned as the black pair.
MAHCU_HD inline bool hand_can_no_red_pon(const i8* hand, int tile) {
    return hand[jax_idx_read(to_tile_type(tile), kTileTypesWithRed)] >= 2;
}

MAHCU_HD inline bool hand_can_red_pon(const i8* hand, int tile) {
    const int type = to_tile_type(tile);
    return is_five_type(type) && hand[type] > 0 && hand[to_red(type)] > 0;
}

MAHCU_HD inline bool hand_can_pon(const i8* hand, int tile) {
    return hand_can_no_red_pon(hand, tile) || hand_can_red_pon(hand, tile);
}

MAHCU_HD inline bool hand_can_open_kan(const i8* hand, int tile) {
    const int type = jax_idx_read(to_tile_type(tile), kTileTypesWithRed);
    if (is_five_type(type)) {
        return hand[type] == 3 || (hand[to_red(type)] == 1 && hand[type] == 2);
    }
    return hand[type] == 3;
}

MAHCU_HD inline bool hand_can_added_kan(const i8* hand, int tile) {
    const int type = to_tile_type(tile);
    const int count = hand[type] + (is_five_type(type) ? hand[to_red(type)] : 0);
    return count == 1;
}

MAHCU_HD inline bool hand_can_closed_kan(const i8* hand, int tile) {
    const int type = to_tile_type(tile);
    if (is_five_type(type)) {
        return hand[type] == 4 || (hand[type] == 3 && hand[to_red(type)] == 1);
    }
    return hand[type] == 4;
}

// Helper shared by the completion queries: whether a 34-face count vector can
// be split into complete sets, with the pair tracked by the caller.
MAHCU_HD inline void hand_suit_codes(const i32* counts, i32* codes, i32* sums) {
    for (int suit = 0; suit < 3; ++suit) {
        codes[suit] = 0;
        sums[suit] = 0;
        for (int rank = 0; rank < 9; ++rank) {
            const int count = counts[suit * 9 + rank];
            codes[suit] += count * pow5(rank);
            sums[suit] += count;
        }
    }
}

// Which draws complete a 13-tile hand, for every face. This is MahJax's
// cache-based fast path: one table probe per suit plus one per candidate.
MAHCU_HD inline void hand_can_win_all(const Tables& tables, const i8* hand37, bool* out34) {
#if defined(__CUDA_ARCH__)
    // Device fast path: the SWAR wait mask is bit-for-bit equal to this
    // routine for every 3n+1-tile hand except a thirteen-orphans candidate, so
    // those shapes fall through to the exact table walk below.
    if (tables.hand_bits != nullptr && tables.suit_flags != nullptr) {
        u32 hm;
        u32 hp;
        u32 hs;
        u32 hz;
        int tot = 0;
        const bool packed = swar::pack_hand37(hand37, hm, hp, hs, hz, tot);
        const bool plausibly_13 = tot == 1 || tot == 4 || tot == 7 || tot == 10 || tot == 13;
        if (packed && plausibly_13 && !swar::fast_kokushi_candidate(hm, hp, hs)) {
            const u64 mask = swar::fast_can_win_mask(tables, hm, hp, hs, hz);
            for (int tile = 0; tile < kTileTypes; ++tile) {
                out34[tile] = ((mask >> static_cast<u32>(tile)) & 1ULL) != 0ULL;
            }
            return;
        }
    }
#endif
    i32 counts[kTileTypes];
    hand_to_34(hand37, counts);

    i32 codes[3] = {};
    i32 sums[3] = {};
    hand_suit_codes(counts, codes, sums);

    int base_heads = 0;
    int guaranteed_bad_suits = 0;
    for (int suit = 0; suit < 3; ++suit) {
        const int rem = sums[suit] % 3;
        base_heads += rem == 2 ? 1 : 0;
        guaranteed_bad_suits += rem == 1 ? 1 : 0;
    }
    bool honors_ok[7];
    int bad_honors = 0;
    for (int honor = 0; honor < 7; ++honor) {
        const int count = counts[27 + honor];
        honors_ok[honor] = count != 1 && count != 4;
        bad_honors += honors_ok[honor] ? 0 : 1;
        base_heads += count == 2 ? 1 : 0;
    }

    int pair_count = 0;
    int orphan_sum = 0;
    int orphan_missing = 0;
    for (int type = 0; type < kTileTypes; ++type) {
        const int count = counts[type];
        pair_count += count == 2 ? 1 : 0;
        if (is_orphan_tile(type)) {
            orphan_sum += count;
            orphan_missing += count == 0 ? 1 : 0;
        }
    }

    const bool seven_pairs_possible = pair_count >= 6;
    const bool orphans_possible = orphan_missing <= 1 && orphan_sum >= 13 && orphan_sum <= 14;
    bool std_possible = (guaranteed_bad_suits + bad_honors <= 1) && (base_heads <= 2);

    bool suit_melds[3] = {false, false, false};
    if (std_possible) {
        int bad_suits = 0;
        for (int suit = 0; suit < 3; ++suit) {
            if (sums[suit] % 3 != 1) {
                suit_melds[suit] = hand_shape_is_melds(tables, codes[suit]);
            }
            bad_suits += suit_melds[suit] ? 0 : 1;
        }
        std_possible = (bad_suits + bad_honors <= 1);
    }

    if (!std_possible && !seven_pairs_possible && !orphans_possible) {
        for (int tile = 0; tile < kTileTypes; ++tile) {
            out34[tile] = false;
        }
        return;
    }

    const bool all_honors_ok = bad_honors == 0;
    const bool other_suits[3] = {
        suit_melds[1] && suit_melds[2],
        suit_melds[0] && suit_melds[2],
        suit_melds[0] && suit_melds[1],
    };

    for (int tile = 0; tile < kTileTypes; ++tile) {
        if (counts[tile] >= 4) {
            out34[tile] = false;
            continue;
        }
        bool standard = false;
        if (std_possible) {
            if (tile < 27) {
                const int suit = suit_of_tile(tile);
                const int heads = base_heads - (sums[suit] % 3 == 2 ? 1 : 0) +
                    ((sums[suit] + 1) % 3 == 2 ? 1 : 0);
                if (other_suits[suit] && all_honors_ok && heads == 1 && (sums[suit] + 1) % 3 != 1) {
                    const int new_code = codes[suit] + pow5(tile % 9);
                    standard = hand_shape_is_melds(tables, new_code);
                }
            } else {
                const int honor = tile - 27;
                const int count = counts[tile];
                const int heads = base_heads - (count == 2 ? 1 : 0) + (count == 1 ? 1 : 0);
                const bool other_honors_ok = bad_honors == (honors_ok[honor] ? 0 : 1);
                standard = other_honors_ok && count != 0 && count != 3 && heads == 1 &&
                    suit_melds[0] && suit_melds[1] && suit_melds[2];
            }
        }

        const int seven_pairs_here =
            pair_count - (counts[tile] == 2 ? 1 : 0) + (counts[tile] == 1 ? 1 : 0);
        const bool is_orphan = is_orphan_tile(tile);
        const bool missing_ok =
            orphan_missing == 0 || (orphan_missing == 1 && is_orphan && counts[tile] == 0);
        const bool orphans_ok = missing_ok && (orphan_sum + (is_orphan ? 1 : 0)) == 14;

        out34[tile] = standard || seven_pairs_here == 7 || orphans_ok;
    }
}

// Whether this 14-tile hand is complete.
MAHCU_HD inline bool hand_can_tsumo(const Tables& tables, const i8* hand37) {
    i32 counts[kTileTypes];
    hand_to_34(hand37, counts);

    bool all_orphans = true;
    int orphan_total = 0;
    for (int tile = 0; tile < kTileTypes; ++tile) {
        if (!is_orphan_tile(tile)) {
            continue;
        }
        all_orphans = all_orphans && counts[tile] > 0;
        orphan_total += counts[tile];
    }
    const bool thirteen_orphans = all_orphans && orphan_total == 14;

    int pairs = 0;
    for (int type = 0; type < kTileTypes; ++type) {
        pairs += counts[type] == 2 ? 1 : 0;
    }
    const bool seven_pairs = pairs == 7;

    i32 codes[3] = {};
    i32 sums[3] = {};
    hand_suit_codes(counts, codes, sums);
    bool shape_ok = true;
    int heads = 0;
    for (int suit = 0; suit < 3; ++suit) {
        shape_ok = shape_ok && hand_shape_is_melds(tables, codes[suit]);
        heads += sums[suit] % 3 == 2 ? 1 : 0;
    }
    bool honors_valid = true;
    for (int honor = 0; honor < 7; ++honor) {
        const int count = counts[27 + honor];
        honors_valid = honors_valid && count != 1 && count != 4;
        heads += count == 2 ? 1 : 0;
    }
    return (shape_ok && honors_valid && heads == 1) || thirteen_orphans || seven_pairs;
}

// A hand can never wait on a face it already holds four of.
MAHCU_HD inline bool hand_can_ron(const Tables& tables, const i8* hand37, int tile) {
    const int type = to_tile_type(tile);
    i32 folded[kTileTypes];
    hand_to_34(hand37, folded);
    if (folded[type] >= 4) {
        return false;
    }
    i8 added[kTileTypesWithRed];
    for (int face = 0; face < kTileTypesWithRed; ++face) {
        added[face] = hand37[face];
    }
    hand_add37(added, tile);
    return hand_can_tsumo(tables, added);
}

}  // namespace mahcu
