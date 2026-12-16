// Shared compile-time vocabulary for the simulator core.
//
// The core is compiled twice: once for the host reference engine and once for
// the CUDA batch kernel. MAHCU_HD keeps a single definition usable from both,
// so the rule code cannot drift between the two builds.
#pragma once

#include <cstdint>

#ifdef __CUDACC__
#define MAHCU_HD __host__ __device__
#define MAHCU_INLINE __forceinline__
#else
#define MAHCU_HD
#define MAHCU_INLINE inline
#endif

#if defined(__CUDACC__) || defined(__clang__)
#define MAHCU_RESTRICT __restrict__
#else
#define MAHCU_RESTRICT
#endif

namespace mahcu {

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

inline constexpr int kStartingScore = 250;  // hundreds of points
inline constexpr int kTargetScore = 300;  // hundreds of points
inline constexpr int kRiichiBetScore = 10;  // hundreds of points
inline constexpr int kHonbaScore = 3;  // hundreds of points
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
    // v8 multi-ruleset extensions (defaults preserve bit-exact MahJax red_4p / Tenhou):
    bool enable_triple_ron_abort{true};
    bool enable_single_double_yakuman{false};
    bool enable_per_yakuman_pao{false};
    bool enable_kiriage_mangan{false};
    bool enable_tobi{true};
    bool enable_west_round{true};
    bool enable_agariyame{true};
    bool enable_nagashi_mangan{true};
    bool enable_kokushi_ankan_chankan{false};
    bool multi_ron_all_honba{false};
    bool enable_suukantsu_pao{false};

    static MAHCU_HD constexpr RuleConfig tenhou_houou() noexcept {
        return RuleConfig{};
    }

    static MAHCU_HD constexpr RuleConfig majsoul_throne() noexcept {
        RuleConfig c{};
        c.enable_triple_ron_abort = false;
        c.enable_single_double_yakuman = true;
        c.enable_per_yakuman_pao = true;
        c.enable_kokushi_ankan_chankan = true;
        return c;
    }

    static MAHCU_HD constexpr RuleConfig mleague() noexcept {
        RuleConfig c{};
        c.allow_double_ron = false;
        c.enable_special_abortive_draw = false;
        c.enable_triple_ron_abort = false;
        c.enable_per_yakuman_pao = true;
        c.enable_kiriage_mangan = true;
        c.enable_tobi = false;
        c.enable_west_round = false;
        c.enable_agariyame = false;
        c.enable_nagashi_mangan = false;
        c.enable_kokushi_ankan_chankan = true;
        return c;
    }
};

struct RuleMeta {
    bool is_tenhou{true};
    float raw_score_weight{0.0F};
    float uma_norm[kPlayers]{0.0F, 0.0F, 0.0F, 0.0F};
    float lobby_skill_tier{1.0F};
    float era_year_norm{0.0F};
    float human_vs_selfplay{0.0F};
};

inline constexpr int kRuleVector12Width = 12;  // Match cols 16..27
inline constexpr int kRuleVectorExt5Width = 5;  // Match cols 37..41

MAHCU_HD inline void encode_rule_vector_12(
    const RuleConfig& rules,
    const RuleMeta& meta,
    float out12[kRuleVector12Width]
) noexcept {
    out12[0] = meta.is_tenhou ? 1.0F : 0.0F;
    out12[1] = rules.enable_kiriage_mangan ? 1.0F : 0.0F;
    out12[2] = rules.enable_triple_ron_abort ? 1.0F : 0.0F;
    out12[3] = rules.enable_single_double_yakuman ? 1.0F : 0.0F;
    out12[4] = meta.raw_score_weight;
    out12[5] = meta.uma_norm[0];
    out12[6] = meta.uma_norm[1];
    out12[7] = meta.uma_norm[2];
    out12[8] = meta.uma_norm[3];
    out12[9] = meta.lobby_skill_tier;
    out12[10] = meta.era_year_norm;
    out12[11] = meta.human_vs_selfplay;
}

MAHCU_HD inline void encode_rule_vector_ext5(
    const RuleConfig& rules,
    float out5[kRuleVectorExt5Width]
) noexcept {
    out5[0] = rules.allow_double_ron ? 1.0F : 0.0F;
    out5[1] = rules.enable_tobi ? 1.0F : 0.0F;
    out5[2] = rules.enable_west_round ? 1.0F : 0.0F;
    out5[3] = rules.enable_agariyame ? 1.0F : 0.0F;
    out5[4] = rules.enable_special_abortive_draw ? 1.0F : 0.0F;
}

MAHCU_HD constexpr int clamp_int(int value, int low, int high) {
    if (value < low) {
        return low;
    }
    if (value > high) {
        return high;
    }
    return value;
}

// JAX-compatible negative index wrapping for parity on applied illegal actions:
// reads wrap once from the end and clamp to [0, n - 1]; writes wrap once and
// return -1 if still out of range (matching JAX `.at[i].set(...)` no-op drop).
MAHCU_HD constexpr int jax_idx_read(int idx, int n) noexcept {
    if (idx < 0) {
        idx += n;
    }
    return clamp_int(idx, 0, n - 1);
}

MAHCU_HD constexpr int jax_idx_write(int idx, int n) noexcept {
    if (idx < 0) {
        idx += n;
    }
    return (idx >= 0 && idx < n) ? idx : -1;
}

MAHCU_HD inline bool is_five_type(int tile_type) {
    return tile_type == 4 || tile_type == 13 || tile_type == 22;
}

// Red fives are the first physical copy of each five.
MAHCU_HD inline bool is_red_tile(int tile) {
    return tile >= kTileTypes;
}

MAHCU_HD inline int to_tile_type(int tile) {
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

MAHCU_HD inline int to_red(int tile_type) {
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
MAHCU_HD inline int tile_from_id(int tile_id) {
    if (tile_id == 4 * 4 || tile_id == 13 * 4 || tile_id == 22 * 4) {
        return 34 + (tile_id / 4 - 4) / 9;  // 16 -> 34, 52 -> 35, 88 -> 36
    }
    return tile_id / 4;
}

MAHCU_HD inline bool is_terminal_or_honor(int tile_type) {
    const int rank = ((tile_type % 9) + 9) % 9;
    return tile_type >= 27 || rank == 0 || rank == 8;
}

MAHCU_HD inline bool is_wind(int tile_type) {
    return tile_type >= 27 && tile_type < 31;
}

MAHCU_HD inline bool is_dragon(int tile_type) {
    return tile_type >= 31;
}

// The tile a dora indicator points at.
MAHCU_HD constexpr int dora_of_indicator(int tile_type) {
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

}  // namespace mahcu
