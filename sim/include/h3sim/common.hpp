// Shared compile-time vocabulary for the simulator core.
//
// The core is compiled twice: once for the host reference engine and once for
// the CUDA batch kernel. H3SIM_HD keeps a single definition usable from both,
// so the rule code cannot drift between the two builds.
#pragma once

#include <cstdint>

#ifdef __CUDACC__
#define H3SIM_HD __host__ __device__
#define H3SIM_INLINE __forceinline__
#else
#define H3SIM_HD
#define H3SIM_INLINE inline
#endif

#if defined(__CUDACC__) || defined(__clang__)
#define H3SIM_RESTRICT __restrict__
#else
#define H3SIM_RESTRICT
#endif

namespace h3sim {

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using i8 = std::int8_t;
using i16 = std::int16_t;
using i32 = std::int32_t;

// The table geometry is fixed by the four-player game and mirrors MahJax.
inline constexpr int kPlayers = 4;
inline constexpr int kTileTypes = 34;
inline constexpr int kTileTypesWithRed = 37;
inline constexpr int kPhysicalTiles = 136;
inline constexpr int kCopiesPerTile = 4;

inline constexpr int kInitialHandTiles = 13;
inline constexpr int kMaxHandTiles = 14;
inline constexpr int kMaxMelds = 4;
inline constexpr int kMaxRiverTiles = 24;
inline constexpr int kMaxDoraIndicators = 5;
inline constexpr int kDeadWallTiles = 14;
inline constexpr int kMaxActions = 87;
inline constexpr int kActionHistoryLength = 200;

// Wall layout. Hands are dealt from the end of the shuffled wall; draws walk
// down from kFirstDrawIndex and stop at the haitei index, which each kan raises.
inline constexpr int kFirstDrawIndex = kPhysicalTiles - 1 - kInitialHandTiles * kPlayers;
inline constexpr int kRinshanIndex = 10;
inline constexpr int kFirstDoraIndicatorIndex = 9;

inline constexpr int kStartingScore = 250; // hundreds of points
inline constexpr int kTargetScore = 300;   // hundreds of points
inline constexpr int kRiichiBetScore = 10; // hundreds of points
inline constexpr int kHonbaScore = 3;      // hundreds of points
inline constexpr int kHonbaPerPayer = kHonbaScore / (kPlayers - 1);
inline constexpr int kNotenPenaltyScore = 30;
inline constexpr int kMinLiveDrawsForRiichi = 4;
inline constexpr int kSuddenDeathRounds = kPlayers;
inline constexpr int kMaxKansPerRound = 4;

// Rule switches. Hydra3 trains on the MahJax "red" preset, so the defaults
// describe that preset; the struct exists to keep the switches explicit rather
// than scattered through the rules.
struct RuleConfig {
    bool use_red_fives{true};
    bool allow_double_ron{true};
    bool enable_special_abortive_draw{true};
    bool enable_pao{true};
    bool enable_ippatsu{true};
    bool enable_kan_dora{true};
    bool enable_ura_dora{true};
};

H3SIM_HD constexpr int clamp_int(int value, int low, int high) {
    if (value < low) {
        return low;
    }
    if (value > high) {
        return high;
    }
    return value;
}

H3SIM_HD inline bool is_five_type(int tile_type) {
    return tile_type == 4 || tile_type == 13 || tile_type == 22;
}

// Red fives are the first physical copy of each five.
H3SIM_HD inline bool is_red_tile(int tile) {
    return tile >= kTileTypes;
}

H3SIM_HD inline int to_tile_type(int tile) {
    if (tile == 34) {
        return 4;
    }
    if (tile == 35) {
        return 13;
    }
    if (tile == 36) {
        return 22;
    }
    return tile;
}

H3SIM_HD inline int to_red(int tile_type) {
    if (tile_type == 4) {
        return 34;
    }
    if (tile_type == 13) {
        return 35;
    }
    if (tile_type == 22) {
        return 36;
    }
    return tile_type;
}

// Physical wall id to the tile it holds. The red five ids are remapped to the
// 34..36 red-aware faces.
H3SIM_HD inline int tile_from_id(int tile_id) {
    if (tile_id == 4 * 4 || tile_id == 13 * 4 || tile_id == 22 * 4) {
        return 34 + (tile_id / 4 - 4) / 9; // 16 -> 34, 52 -> 35, 88 -> 36
    }
    return tile_id / 4;
}

H3SIM_HD inline bool is_terminal_or_honor(int tile_type) {
    const int rank = tile_type % 9;
    return tile_type >= 27 || rank == 0 || rank == 8;
}

H3SIM_HD inline bool is_wind(int tile_type) {
    return tile_type >= 27 && tile_type < 31;
}

H3SIM_HD inline bool is_dragon(int tile_type) {
    return tile_type >= 31;
}

// The tile a dora indicator points at.
H3SIM_HD constexpr int dora_of_indicator(int tile_type) {
    // Suited tiles advance within their suit; winds and dragons cycle within
    // their own group. This is the same mapping as the pinned engine's table,
    // written as arithmetic: a function-local constexpr array would be
    // materialised in local memory on every call.
    if (tile_type < 27) {
        const int rank = tile_type % 9;
        return tile_type - rank + (rank == 8 ? 0 : rank + 1);
    }
    if (tile_type < 31) {
        return 27 + (tile_type - 27 + 1) % 4;
    }
    return 31 + (tile_type - 31 + 1) % 3;
}

} // namespace h3sim
