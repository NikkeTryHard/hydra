// Deterministic wall generation for the device path.
//
// The counter-based SplitMix64 stream is not trying to reproduce JAX's
// Threefry: the parity path injects walls explicitly. For self-play it gives
// each (game, deal) pair an independent, cheap, reproducible permutation.
#pragma once

#include "mahcu/common.hpp"

namespace mahcu {

struct WallRng {
    u64 state;
};

// Separate games in a batch with an odd 64-bit increment; adding the lane
// index keeps lanes independent without another RNG state.
MAHCU_HD inline u64 lane_seed(u64 base, int lane) {
    return base + static_cast<u64>(static_cast<unsigned long long>(lane) *
                               0x9E3779B97F4A7C15ULL);
}

MAHCU_HD inline u64 splitmix64(u64 &state) {
    state += 0x9E3779B97F4A7C15ULL;
    u64 z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

MAHCU_HD inline u32 rng_below(WallRng &rng, u32 bound) {
    // Lemire's multiply-high reduction: unbiased enough for a 136-way shuffle
    // and branch-free on both host and device.
    const u64 random = splitmix64(rng.state) >> 32;
    return static_cast<u32>((random * bound) >> 32);
}

MAHCU_HD inline void canonical_wall(i8 *wall) {
    for (int id = 0; id < kPhysicalTiles; ++id) {
        wall[id] = static_cast<i8>(tile_from_id(id));
    }
}

// Shuffles the 136 physical faces for one deal. `seed` identifies the game,
// `deal` the round's ordinal within the game.
MAHCU_HD inline void shuffle_wall(u64 seed, u32 deal, i8 *wall) {
    canonical_wall(wall);
    WallRng rng{seed ^ (static_cast<u64>(deal) * 0x9E3779B97F4A7C15ULL)};
    for (int index = kPhysicalTiles - 1; index > 0; --index) {
        const u32 other = rng_below(rng, static_cast<u32>(index + 1));
        const i8 swap = wall[index];
        wall[index] = wall[other];
        wall[other] = swap;
    }
}

} // namespace mahcu
