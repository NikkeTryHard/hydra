#pragma once

namespace mahcu {

// Whether any single draw completes this 13-tile hand.
MAHCU_HD inline bool hand_is_tenpai(const Tables& tables, const i8* hand37) {
    i32 counts[kTileTypes];
    hand_to_34(hand37, counts);

    i32 codes[3] = {};
    i32 sums[3] = {};
    hand_suit_codes(counts, codes, sums);

    bool complete[10];
    bool drawable[10];
    int residue[10];
    for (int suit = 0; suit < 3; ++suit) {
        const u8 flags = suit_shape_flags(tables, codes[suit]);
        complete[suit] = (flags & kSuitComplete) != 0;
        drawable[suit] = (flags & kSuitOneDraw) != 0;
        residue[suit] = sums[suit] % 3;
    }
    for (int honor = 0; honor < 7; ++honor) {
        const int count = counts[27 + honor];
        complete[3 + honor] = count != 1 && count != 4;
        drawable[3 + honor] = count == 1 || count == 2;
        residue[3 + honor] = count % 3;
    }

    int incomplete = 0;
    int pair_total = 0;
    for (int group = 0; group < 10; ++group) {
        incomplete += complete[group] ? 0 : 1;
        pair_total += residue[group] == 2 ? 1 : 0;
    }
    bool standard = false;
    for (int group = 0; group < 10 && !standard; ++group) {
        const int other_incomplete = incomplete - (complete[group] ? 0 : 1);
        const int pairs_after =
            pair_total - (residue[group] == 2 ? 1 : 0) + (residue[group] == 1 ? 1 : 0);
        standard = drawable[group] && other_incomplete == 0 && pairs_after == 1;
    }

    int tile_pairs = 0;
    int orphan_sum = 0;
    int orphan_missing = 0;
    for (int type = 0; type < kTileTypes; ++type) {
        tile_pairs += counts[type] == 2 ? 1 : 0;
        if (is_orphan_tile(type)) {
            orphan_sum += counts[type];
            orphan_missing += counts[type] == 0 ? 1 : 0;
        }
    }
    bool seven_pairs = false;
    bool orphans = false;
    for (int tile = 0; tile < kTileTypes; ++tile) {
        seven_pairs = seven_pairs ||
            (tile_pairs - (counts[tile] == 2 ? 1 : 0) + (counts[tile] == 1 ? 1 : 0)) == 7;

        const bool is_orphan = is_orphan_tile(tile);
        const bool missing_ok =
            orphan_missing == 0 || (orphan_missing == 1 && is_orphan && counts[tile] == 0);
        orphans = orphans || (missing_ok && orphan_sum + (is_orphan ? 1 : 0) == 14);
    }
    return standard || seven_pairs || orphans;
}

// For each face, whether discarding one copy leaves a tenpai hand. The same
// ten group flags are used as hand_is_tenpai, so a discard and its wait agree.
MAHCU_HD inline void hand_discard_tenpai_all(const Tables& tables, const i8* hand37, bool* out34) {
    i32 counts[kTileTypes];
    hand_to_34(hand37, counts);

    i32 codes[3] = {};
    i32 sums[3] = {};
    hand_suit_codes(counts, codes, sums);

    int zero_count = 0;
    int one_count = 0;
    int two_count = 0;
    int three_count = 0;
    int orphan_sum = 0;
    int orphan_missing = 0;
    int non_orphan_lt4 = 0;
    bool is_orphan[kTileTypes] = {};
    for (int tile = 0; tile < kTileTypes; ++tile) {
        const int count = counts[tile];
        zero_count += count == 0 ? 1 : 0;
        one_count += count == 1 ? 1 : 0;
        two_count += count == 2 ? 1 : 0;
        three_count += count == 3 ? 1 : 0;
        is_orphan[tile] = is_orphan_tile(tile);
        if (is_orphan[tile]) {
            orphan_sum += count;
            orphan_missing += count == 0 ? 1 : 0;
        } else if (count < 4) {
            ++non_orphan_lt4;
        }
    }

    bool base_complete[10];
    bool base_drawable[10];
    int base_residue[10];
    int guaranteed_incomplete = 0;
    for (int suit = 0; suit < 3; ++suit) {
        base_residue[suit] = sums[suit] % 3;
        guaranteed_incomplete += base_residue[suit] == 1 ? 1 : 0;
    }
    for (int honor = 0; honor < 7; ++honor) {
        const int count = counts[27 + honor];
        base_complete[3 + honor] = count != 1 && count != 4;
        base_drawable[3 + honor] = count == 1 || count == 2;
        base_residue[3 + honor] = count % 3;
        guaranteed_incomplete += base_complete[3 + honor] ? 0 : 1;
    }

    const bool seven_pairs_possible = two_count >= 5;
    const bool orphans_possible = orphan_missing <= 1 && orphan_sum >= 13 && orphan_sum <= 15;
    if (guaranteed_incomplete >= 3 && !seven_pairs_possible && !orphans_possible) {
        for (int tile = 0; tile < kTileTypes; ++tile) {
            out34[tile] = false;
        }
        return;
    }

    int base_incomplete = 0;
    int base_pairs = 0;
    for (int suit = 0; suit < 3; ++suit) {
        const u8 flags = suit_shape_flags(tables, codes[suit]);
        base_complete[suit] = (flags & kSuitComplete) != 0;
        base_drawable[suit] = (flags & kSuitOneDraw) != 0;
    }
    for (int group = 0; group < 10; ++group) {
        base_incomplete += base_complete[group] ? 0 : 1;
        base_pairs += base_residue[group] == 2 ? 1 : 0;
    }

    const bool std_possible = base_incomplete <= 2;
    if (!std_possible && !seven_pairs_possible && !orphans_possible) {
        for (int tile = 0; tile < kTileTypes; ++tile) {
            out34[tile] = false;
        }
        return;
    }

    for (int tile = 0; tile < kTileTypes; ++tile) {
        if (counts[tile] == 0) {
            out34[tile] = false;
            continue;
        }
        bool standard = false;
        if (std_possible) {
            const int group = group_of_tile(tile);
            const int incomplete_others = base_incomplete - (base_complete[group] ? 0 : 1);
            if (incomplete_others <= 1) {
                bool new_complete = false;
                bool new_drawable = false;
                int new_residue = 0;
                if (tile < 27) {
                    const int after = codes[suit_of_tile(tile)] - pow5(tile % 9);
                    const u8 flags = suit_shape_flags(tables, after);
                    new_complete = (flags & kSuitComplete) != 0;
                    new_drawable = (flags & kSuitOneDraw) != 0;
                    new_residue = (base_residue[group] + 2) % 3;
                } else {
                    const int after = counts[tile] - 1;
                    new_complete = after != 1 && after != 4;
                    new_drawable = after == 1 || after == 2;
                    new_residue = after % 3;
                }

                const int pairs_others = base_pairs - (base_residue[group] == 2 ? 1 : 0);
                standard = new_drawable && incomplete_others == 0 &&
                    pairs_others + (new_residue == 1) == 1;
                if (new_complete && !standard) {
                    for (int other = 0; other < 10 && !standard; ++other) {
                        if (other == group) {
                            continue;
                        }
                        const int pairs_after = pairs_others + (new_residue == 2 ? 1 : 0) -
                            (base_residue[other] == 2 ? 1 : 0) + (base_residue[other] == 1 ? 1 : 0);
                        standard = base_drawable[other] &&
                            incomplete_others == (base_complete[other] ? 0 : 1) && pairs_after == 1;
                    }
                }
            }
        }

        const int zero_after = zero_count + (counts[tile] == 1 ? 1 : 0);
        const int one_after = one_count - (counts[tile] == 1 ? 1 : 0) + (counts[tile] == 2 ? 1 : 0);
        const int two_after = two_count - (counts[tile] == 2 ? 1 : 0) + (counts[tile] == 3 ? 1 : 0);
        const int three_after =
            three_count - (counts[tile] == 3 ? 1 : 0) + (counts[tile] == 4 ? 1 : 0);
        const bool seven_pairs = (two_after == 6 && one_after > 0) ||
            (two_after == 7 && (zero_after + three_after) > 0) || (two_after == 8);

        const int orphan_sum_after = orphan_sum - (is_orphan[tile] ? 1 : 0);
        const int missing_after = orphan_missing + (is_orphan[tile] && counts[tile] == 1 ? 1 : 0);
        const int non_orphan_term =
            non_orphan_lt4 + ((!is_orphan[tile] && counts[tile] == 4) ? 1 : 0);
        const bool orphans = (orphan_sum_after == 13 && missing_after <= 1) ||
            (orphan_sum_after == 14 && missing_after == 0 && non_orphan_term > 0);
        out34[tile] = standard || seven_pairs || orphans;
    }
}

MAHCU_HD inline bool hand_can_riichi(const Tables& tables, const i8* hand37) {
#if defined(__CUDA_ARCH__)
    // `fast_prove_not_riichi` is a sound 14-tile rejection: true means no
    // discard leaves the hand tenpai, so the ten-way table walk can be skipped.
    if (tables.hand_bits != nullptr && tables.suit_flags != nullptr) {
        u32 hm;
        u32 hp;
        u32 hs;
        u32 hz;
        int tot = 0;
        if (swar::pack_hand37(hand37, hm, hp, hs, hz, tot) && tot == 14 &&
            swar::fast_prove_not_riichi(tables, hm, hp, hs, hz)) {
            return false;
        }
    }
#endif
    bool tenpai[kTileTypes];
    hand_discard_tenpai_all(tables, hand37, tenpai);
    for (bool ready : tenpai) {
        if (ready) {
            return true;
        }
    }
    return false;
}

MAHCU_HD inline bool hand_can_kyuushu(const i8* hand37) {
    i32 counts[kTileTypes];
    hand_to_34(hand37, counts);
    int kinds = 0;
    for (int tile = 0; tile < kTileTypes; ++tile) {
        kinds += is_orphan_tile(tile) && counts[tile] > 0 ? 1 : 0;
    }
    return kinds >= 9;
}

MAHCU_HD inline void hand_closed_kan(i8* hand, int tile);

MAHCU_HD inline bool hand_can_closed_kan_after_riichi(
    const Tables& tables,
    const i8* hand37,
    int tile,
    const bool* original_can_win
) {
    if (tile < 0 || tile >= kTileTypes || original_can_win[tile] ||
        !hand_can_closed_kan(hand37, tile)) {
        return false;
    }
    i8 after[kTileTypesWithRed];
    for (int face = 0; face < kTileTypesWithRed; ++face) {
        after[face] = hand37[face];
    }
    hand_closed_kan(after, tile);
    bool new_can_win[kTileTypes];
    hand_can_win_all(tables, after, new_can_win);
    for (int type = 0; type < kTileTypes; ++type) {
        if (original_can_win[type] != new_can_win[type]) {
            return false;
        }
    }
    return true;
}

MAHCU_HD inline void hand_remove_one_of_type(i8* hand, int tile_type) {
    if (is_five_type(tile_type) && hand[tile_type] <= 0) {
        hand_sub37(hand, to_red(tile_type));
        return;
    }
    hand_sub37(hand, tile_type);
}

MAHCU_HD inline void hand_chi_no_red(i8* hand, int tile, int action) {
    const int type = to_tile_type(tile);
    const int start = type - chi_index(action);
    for (int offset = 0; offset < 3; ++offset) {
        const int face = start + offset;
        if (face != type) {
            hand_sub37(hand, face);
        }
    }
}

MAHCU_HD inline void hand_chi_red(i8* hand, int tile, int action) {
    const int type = to_tile_type(tile);
    const int start = type - chi_index(action);
    for (int offset = 0; offset < 3; ++offset) {
        const int face = start + offset;
        if (face == type) {
            continue;
        }
        hand_sub37(hand, hand_has_red_of(hand, face) ? to_red(face) : face);
    }
}

MAHCU_HD inline void hand_chi(i8* hand, int tile, int action) {
    if (is_red_chi_action(action)) {
        hand_chi_red(hand, tile, action);
    } else {
        hand_chi_no_red(hand, tile, action);
    }
}

MAHCU_HD inline void hand_pon_no_red(i8* hand, int tile) {
    hand_sub37(hand, to_tile_type(tile), 2);
}

MAHCU_HD inline void hand_pon_red(i8* hand, int tile) {
    const int type = to_tile_type(tile);
    hand_sub37(hand, type);
    hand_sub37(hand, to_red(type));
}

MAHCU_HD inline void hand_pon(i8* hand, int tile, int action) {
    if (action == kActionPonRed) {
        hand_pon_red(hand, tile);
    } else {
        hand_pon_no_red(hand, tile);
    }
}

MAHCU_HD inline void hand_open_kan(i8* hand, int tile) {
    const int type = to_tile_type(tile);
    if (!is_five_type(type)) {
        hand_sub37(hand, type, 3);
        return;
    }
    if (!is_red_tile(tile) && hand[to_red(type)] > 0) {
        hand_sub37(hand, type, 2);
        hand_sub37(hand, to_red(type));
    } else {
        hand_sub37(hand, type, 3);
    }
}

MAHCU_HD inline void hand_added_kan(i8* hand, int tile) {
    hand_remove_one_of_type(hand, to_tile_type(tile));
}

MAHCU_HD inline void hand_closed_kan(i8* hand, int tile) {
    const int type = to_tile_type(tile);
    if (is_five_type(type) && hand[to_red(type)] > 0) {
        hand_sub37(hand, to_red(type));
        hand_sub37(hand, type, 3);
    } else {
        hand_sub37(hand, type, 4);
    }
}

}  // namespace mahcu
