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

inline constexpr u8 kDrawnDeckSentinel = 0x7FU;
// Lives inside fast::kDeckStride=144 trailing padding (bytes 136..143).
inline constexpr int kDeckSeatCntOff = 136;
inline constexpr int kDeckPerSeatFlagOff = 140;

// Call-resilient per-seat draw queue lookup (exact bijection onto [last_deck_ix..83]):
// partitions the live-wall tiles by seat congruence class relative to dealer so Chi/Pon never
// shift non-calling seats' draws out of phase. Clamps both primary and fallback scans to
// [lo..83] where lo = max(last_deck_ix, kDeadWallTiles) so post-Kan dead-wall extension slots
// [14..last_deck_ix-1] are never drawn. Falls back to lo - 1 only if all live-wall slots are
// already drawn (e.g. Haitei discard yaku_lookahead).
template <typename DeckElem>
MAHCU_HD MAHCU_INLINE int peek_seat_draw_ix(
    const DeckElem* deck,
    const u8* seat_cnt4,
    int dealer,
    int draw_p,
    int last_deck_ix = kDeadWallTiles
) noexcept {
    const int lo = (last_deck_ix > kDeadWallTiles) ? last_deck_ix : kDeadWallTiles;
    const int rel = (draw_p - dealer) & 3;
    const int ix = kFirstDrawIndex - (4 * static_cast<int>(seat_cnt4[draw_p]) + rel);
    if (ix >= lo && static_cast<u8>(deck[ix]) < static_cast<u8>(kTileTypesWithRed)) {
        return ix;
    }
    for (int j = lo; j <= kFirstDrawIndex; ++j) {
        if (static_cast<u8>(deck[j]) < static_cast<u8>(kTileTypesWithRed)) {
            return j;
        }
    }
    return lo - 1;
}

}  // namespace mahcu
