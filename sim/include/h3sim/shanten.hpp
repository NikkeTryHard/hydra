// Shanten (distance to a ready hand) in standard notation.
//
// MahJax precomputes marginal meld costs for every one-suit shape, then chooses
// the cheapest allocation of up to four melds across three suits plus honors.
// This module ports that decision procedure and the two special shapes, using
// the pinned engine's own table so the numbers cannot drift.
#pragma once

#include "h3sim/common.hpp"
#include "h3sim/tables.hpp"

namespace h3sim {

inline constexpr int kShantenNotInHand = 14;

// Raw (one-based) normal shanten before the conventional -1.
H3SIM_HD inline int shanten_normal(const Tables &tables, const i32 *counts34) {
    i32 codes[4] = {};
    for (int suit = 0; suit < 3; ++suit) {
        for (int rank = 0; rank < 9; ++rank) {
            codes[suit] += counts34[suit * 9 + rank] * pow5(rank);
        }
    }
    i32 honor_code = kSuitCodeCount;
    for (int honor = 0; honor < 7; ++honor) {
        honor_code += counts34[27 + honor] * pow5(honor + 2);
    }
    codes[3] = honor_code;

    int without_pair[4][5];
    int with_pair[4][5];
    for (int group = 0; group < 4; ++group) {
        const u32 packed = tables.shanten[static_cast<std::size_t>(codes[group])];
        without_pair[group][0] = 0;
        with_pair[group][0] = static_cast<int>((packed >> 8U) & 3U);
        for (int step = 1; step <= 4; ++step) {
            without_pair[group][step] =
                    without_pair[group][step - 1] +
                    static_cast<int>((packed >> (static_cast<u32>(step - 1) * 2U)) & 3U);
            with_pair[group][step] =
                    with_pair[group][step - 1] +
                    static_cast<int>((packed >> (static_cast<u32>(4 + step) * 2U)) & 3U);
        }
    }

    int total_tiles = 0;
    for (int type = 0; type < kTileTypes; ++type) {
        total_tiles += counts34[type];
    }
    const int target_sets = total_tiles / 3 < 4 ? total_tiles / 3 : 4;

    int best = 1 << 30;
    for (int a = 0; a <= 4; ++a) {
        for (int b = 0; a + b <= 4; ++b) {
            for (int c = 0; a + b + c <= 4; ++c) {
                for (int d = 0; a + b + c + d <= 4; ++d) {
                    if (a + b + c + d != target_sets) {
                        continue;
                    }
                    const int alloc[4] = {a, b, c, d};
                    int costs = 0;
                    int pair_extra = 1 << 30;
                    for (int group = 0; group < 4; ++group) {
                        costs += without_pair[group][alloc[group]];
                        const int extra =
                                with_pair[group][alloc[group]] - without_pair[group][alloc[group]];
                        pair_extra = extra < pair_extra ? extra : pair_extra;
                    }
                    const int total = costs + pair_extra;
                    best = total < best ? total : best;
                }
            }
        }
    }
    return best;
}

H3SIM_HD inline int shanten_seven_pairs(const i32 *counts34) {
    int pairs = 0;
    int kinds = 0;
    for (int type = 0; type < kTileTypes; ++type) {
        pairs += counts34[type] >= 2 ? 1 : 0;
        kinds += counts34[type] > 0 ? 1 : 0;
    }
    const int missing_kinds = 7 - kinds;
    return 7 - pairs + (missing_kinds > 0 ? missing_kinds : 0);
}

H3SIM_HD inline int shanten_thirteen_orphans(const i32 *counts34) {
    int pairs = 0;
    int kinds = 0;
    for (int tile = 0; tile < kTileTypes; ++tile) {
        if (!is_orphan_tile(tile)) {
            continue;
        }
        pairs += counts34[tile] >= 2 ? 1 : 0;
        kinds += counts34[tile] > 0 ? 1 : 0;
    }
    return 14 - kinds - (pairs > 0 ? 1 : 0);
}

// Standard notation: 0 is tenpai, -1 is a complete hand.
H3SIM_HD inline int shanten_number(const Tables &tables, const i32 *counts34) {
    const int normal = shanten_normal(tables, counts34);
    const int pairs = shanten_seven_pairs(counts34);
    const int orphans = shanten_thirteen_orphans(counts34);
    int best = normal < pairs ? normal : pairs;
    best = orphans < best ? orphans : best;
    return best - 1;
}

// After discarding each held face, the three shaped shanten numbers. Entries
// for faces the hand does not hold are kShantenNotInHand.
H3SIM_HD inline void shanten_detailed_discard(const Tables &tables, const i8 *hand37, i8 *out34x3) {
    i32 counts[kTileTypes];
    for (int type = 0; type < kTileTypes; ++type) {
        counts[type] = hand37[type];
    }
    counts[4] += hand37[34];
    counts[13] += hand37[35];
    counts[22] += hand37[36];

    for (int tile = 0; tile < kTileTypes; ++tile) {
        if (counts[tile] == 0) {
            out34x3[tile * 3 + 0] = kShantenNotInHand;
            out34x3[tile * 3 + 1] = kShantenNotInHand;
            out34x3[tile * 3 + 2] = kShantenNotInHand;
            continue;
        }
        --counts[tile];
        const int normal = shanten_normal(tables, counts) - 1;
        const int pairs = shanten_seven_pairs(counts) - 1;
        const int orphans = shanten_thirteen_orphans(counts) - 1;
        out34x3[tile * 3 + 0] = static_cast<i8>(normal);
        out34x3[tile * 3 + 1] = static_cast<i8>(pairs);
        out34x3[tile * 3 + 2] = static_cast<i8>(orphans);
        ++counts[tile];
    }
}

} // namespace h3sim
