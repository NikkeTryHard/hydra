// The one-discard look-ahead cache: for every seat, judge the ron on the tile
// on offer and the tsumo on the tile the next draw will bring.
#pragma once

#include "mahcu/common.hpp"
#include "mahcu/state.hpp"
#include "mahcu/tables.hpp"
#include "mahcu/yaku.hpp"

namespace mahcu {

// Dora and ura-dora counts by face, from a set of indicators. Slot 0 is
// ordinary dora, slot 1 is ura dora; a riichi hand scores both.
MAHCU_HD inline void dora_rows(const RuleConfig &config, const i8 *indicators,
                               const i8 *ura_indicators, i8 rows[2][kTileTypes]) {
    for (int index = 0; index < kMaxDoraIndicators; ++index) {
        const int indicator = indicators[index];
        if (indicator >= 0) {
            rows[0][dora_of_indicator(to_tile_type(indicator))] += 1;
        }
        const int ura = ura_indicators[index];
        if (config.enable_ura_dora && ura >= 0) {
            rows[1][dora_of_indicator(to_tile_type(ura))] += 1;
        }
    }
}

MAHCU_HD inline void dora_indicators_for_state(const State &state, i8 *indicators,
                                               i8 *ura_indicators) {
    for (int index = 0; index < kMaxDoraIndicators; ++index) {
        indicators[index] = state.round.dora_indicators[index];
        ura_indicators[index] = state.round.ura_dora_indicators[index];
    }
}

// `dora` is already selected for this hand: ura dora are folded in exactly for
// a riichi winner, as MahJax's judge does.
MAHCU_HD inline YakuValue judge_hand(const Tables &tables, const State &state,
                                     const RuleConfig &config, int player, bool is_ron,
                                     int last_tile, const i8 *dora) {
    return yaku_evaluate(tables, state.players.hand_with_red[player], state.players.melds[player],
                         state.players.meld_counts[player], last_tile,
                         state.players.riichi[player] != 0, is_ron, state.round.round / kPlayers,
                         state.round.seat_wind[player], dora, config.use_red_fives);
}

MAHCU_HD inline void select_dora(const i8 rows[2][kTileTypes], bool riichi, i8 *out) {
    for (int type = 0; type < kTileTypes; ++type) {
        out[type] = static_cast<i8>(rows[0][type] + (riichi ? rows[1][type] : 0));
    }
}

// Fills the per-seat look-ahead caches. `ron_indicators` may point at the
// pre-kan indicators, so a robbed added kan is judged with the old dora set.
// When `kLazyYaku` is true, non-winning (player, slot) pairs whose `can_win`
// bit is zero are skipped (caller relies on `kForceCurrentTsumo` after a kan
// whose post-kan `can_win` has not been recomputed yet).
template <bool kLazyYaku = false, bool kForceCurrentTsumo = false>
MAHCU_HD inline void yaku_lookahead(const Tables &tables, const State &state,
                                    const RuleConfig &config, int tile, int next_tile,
                                    const i8 *ron_indicators, const i8 *ron_ura_indicators,
                                    u8 has_yaku[kPlayers][2], i32 fan[kPlayers][2],
                                    i32 fu[kPlayers][2]) {
    const int tile_type = to_tile_type(tile);
    const int next_type = to_tile_type(next_tile);
    const int current = state.current_player;
    const int next_drawer = next_seat(current);
    if constexpr (kLazyYaku) {
        bool any_win = false;
        for (int player = 0; player < kPlayers; ++player) {
            if (player != current && state.players.can_win[player][tile_type] != 0) {
                any_win = true;
            }
        }
        if constexpr (kForceCurrentTsumo) {
            if (hand_can_ron(tables, state.players.hand_with_red[current], next_tile)) {
                any_win = true;
            }
        } else {
            if (state.players.can_win[next_drawer][next_type] != 0) {
                any_win = true;
            }
        }
        if (!any_win) {
            return;
        }
    }

    i8 state_indicators[kMaxDoraIndicators];
    i8 state_ura[kMaxDoraIndicators];
    dora_indicators_for_state(state, state_indicators, state_ura);

    i8 tsumo_rows[2][kTileTypes] = {};
    dora_rows(config, state_indicators, state_ura, tsumo_rows);
    i8 ron_rows[2][kTileTypes] = {};
    if (ron_indicators != nullptr) {
        dora_rows(config, ron_indicators, ron_ura_indicators, ron_rows);
    } else {
        for (int row = 0; row < 2; ++row) {
            for (int type = 0; type < kTileTypes; ++type) {
                ron_rows[row][type] = tsumo_rows[row][type];
            }
        }
    }

    for (int player = 0; player < kPlayers; ++player) {
        bool need_ron = true;
        bool need_tsumo = true;
        if constexpr (kLazyYaku) {
            need_ron = (player != current) && (state.players.can_win[player][tile_type] != 0);
            if constexpr (kForceCurrentTsumo) {
                need_tsumo = (player == current) &&
                             hand_can_ron(tables, state.players.hand_with_red[player], next_tile);
            } else {
                need_tsumo = (player == next_drawer) &&
                             (state.players.can_win[player][next_type] != 0);
            }
            if (!need_ron && !need_tsumo) {
                continue;
            }
        }
        const bool riichi = state.players.riichi[player] != 0;
        if (need_ron) {
            i8 ron_dora[kTileTypes];
            select_dora(ron_rows, riichi, ron_dora);
            const YakuValue ron = judge_hand(tables, state, config, player, true, tile, ron_dora);
            has_yaku[player][kWinCurrentTile] = ron.has_yaku ? 1 : 0;
            fan[player][kWinCurrentTile] = ron.fan;
            fu[player][kWinCurrentTile] = ron.fu;
        }
        if (need_tsumo) {
            i8 tsumo_dora[kTileTypes];
            select_dora(tsumo_rows, riichi, tsumo_dora);
            const YakuValue tsumo =
                    judge_hand(tables, state, config, player, false, next_tile, tsumo_dora);
            has_yaku[player][kWinNextDraw] = tsumo.has_yaku ? 1 : 0;
            fan[player][kWinNextDraw] = tsumo.fan;
            fu[player][kWinNextDraw] = tsumo.fu;
        }
    }
}

} // namespace mahcu
