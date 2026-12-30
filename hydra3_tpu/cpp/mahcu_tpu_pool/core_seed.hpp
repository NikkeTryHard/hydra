#pragma once

#include "mahcu_tpu_wire.hpp"
#include "mahcu_tpu_wire_packed.hpp"

namespace hydra3::tpu_host {

using namespace mahcu;

inline constexpr int kAivat28Channels = 28;

// VR-3 AIVAT-28 strictly zero-mean analytical channels (sign convention: E[V] - V(obs)).
// Prunes the 4 collinear 7d/Mr duplicates from legacy 20 -> 16 base channels (0..15) and adds
// 12 O(37) analytical channels (16..27) covering red-5 draw luck, shanten-neutral dora/ukeire/
// wait-width upgrades, defensive genbutsu/suji replenishment vs active Riichi, and opening-deal
// ukeire, optionally priced & Jacobian-scaled by H3Grp2Mlp under each seat's active A4 u4.
enum Aivat28Channel : int {
    kAivat28UraUtil = 0,
    kAivat28OwnTsumoUtil = 1,
    kAivat28OppTsumoUtil = 2,
    kAivat28OwnImp1 = 3,
    kAivat28OwnImp2 = 4,
    kAivat28OwnImp3 = 5,
    kAivat28OppImp1 = 6,
    kAivat28OppImp2 = 7,
    kAivat28OwnForcedDi = 8,
    kAivat28OppForcedToSelf = 9,
    kAivat28OppForcedToOther = 10,
    kAivat28OwnDrawnDanger = 11,
    kAivat28OppDrawnChance = 12,
    kAivat28KanDora = 13,
    kAivat28DealShanten = 14,
    kAivat28DealDora = 15,
    kAivat28OwnRed5 = 16,
    kAivat28OppRed5 = 17,
    kAivat28OwnDoraKeep = 18,
    kAivat28OppDoraKeep = 19,
    kAivat28OwnUkeireImp = 20,
    kAivat28OppUkeireImp = 21,
    kAivat28OwnWaitWidth = 22,
    kAivat28OppWaitWidth = 23,
    kAivat28OwnSafeDraw = 24,
    kAivat28OppSafeDraw = 25,
    kAivat28OwnSujiSafeDraw = 26,
    kAivat28DealUkeire = 27,
};

inline u64 splitmix64(u64 x) noexcept {
    x += static_cast<u64>(0x9E3779B97F4A7C15ULL);
    x = (x ^ (x >> 30U)) * static_cast<u64>(0xBF58476D1CE4E5B9ULL);
    x = (x ^ (x >> 27U)) * static_cast<u64>(0x94D049BB133111EBULL);
    return x ^ (x >> 31U);
}

inline u64 derive_game_seed(
    u64 base_seed,
    int rank,
    int cohort,
    int game_idx,
    u64 gen_idx
) noexcept {
    const u64 k = (static_cast<u64>(rank) << 48U) ^ (static_cast<u64>(cohort) << 40U) ^
        (static_cast<u64>(game_idx) << 16U) ^ gen_idx;
    return splitmix64(base_seed ^ splitmix64(k));
}

// Verified TPU-1 contract (fixed in 12047994): ds4_pts emits raw 100-pt MahCu score deltas
// matching scores4 (Python multiplies by SCORE_UNIT_PTS = 100.0 for 1-pt units).
inline constexpr bool kDs4PtsRawPoints = false;
inline constexpr float kDs4PtsUnitPts = 100.0F;

}  // namespace hydra3::tpu_host
