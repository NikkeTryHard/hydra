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

// SplitMix64 bijective finalizer (Stafford Mix13). Provides full 64-bit bit
// avalanche so adjacent lanes, epochs, or deals never share shifted streams.
MAHCU_HD inline u64 mix_u64(u64 x) {
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// Independently derive one lane's wall seed from (base, lane). Mixing through
// Stafford Mix13 eliminates the Weyl-increment collision where
// `base + lane * 0x9E3779B97F4A7C15ULL` shifted splitmix64's internal state by
// one step per lane (reusing 134/135 Fisher-Yates draws across adjacent games).
MAHCU_HD inline u64 lane_seed(u64 base, int lane) {
    const u64 h_base = mix_u64(base ^ 0x9E3779B97F4A7C15ULL);
    const u64 h_lane = mix_u64(
        static_cast<u64>(static_cast<u32>(lane)) * 0x9E3779B97F4A7C15ULL + 0xD6E8FEB86659FD93ULL
    );
    return mix_u64(h_base ^ h_lane);
}

MAHCU_HD inline u64 splitmix64(u64& state) {
    state += 0x9E3779B97F4A7C15ULL;
    return mix_u64(state);
}

// Independently initialize a WallRng stream for a (seed, deal) pair. Preserves
// bit-identical walls when duplicate-deal lanes share (seed, deal), while
// preventing distinct seeds or deals from colliding on shifted SplitMix64
// streams.
MAHCU_HD inline WallRng wall_rng_init(u64 seed, u32 deal) {
    const u64 h_seed = mix_u64(seed ^ 0x243F6A8885A308D3ULL);
    const u64 h_deal =
        mix_u64(static_cast<u64>(deal) * 0x9E3779B97F4A7C15ULL + 0xA0761D6478BD642FULL);
    return WallRng{mix_u64(h_seed ^ h_deal)};
}

// Independently initialize the initial-dealer RNG for one game seed.
MAHCU_HD inline WallRng dealer_rng_init(u64 seed) {
    return WallRng{mix_u64(seed ^ 0xA5A5A5A5DEADBEEFULL)};
}

MAHCU_HD inline u32 rng_below(WallRng& rng, u32 bound) {
    // Lemire's multiply-high reduction: unbiased enough for a 136-way shuffle
    // and branch-free on both host and device.
    const u64 random = splitmix64(rng.state) >> 32;
    return static_cast<u32>((random * bound) >> 32);
}

MAHCU_HD inline void canonical_wall(i8* wall) {
    for (int id = 0; id < kPhysicalTiles; ++id) {
        wall[id] = static_cast<i8>(tile_from_id(id));
    }
}

// Shuffles the 136 physical faces for one deal. `seed` identifies the game,
// `deal` the round's ordinal within the game.
MAHCU_HD inline void shuffle_wall(u64 seed, u32 deal, i8* wall) {
    canonical_wall(wall);
    WallRng rng = wall_rng_init(seed, deal);
    for (int index = kPhysicalTiles - 1; index > 0; --index) {
        const u32 other = rng_below(rng, static_cast<u32>(index + 1));
        const i8 swap = wall[index];
        wall[index] = wall[other];
        wall[other] = swap;
    }
}

}  // namespace mahcu
