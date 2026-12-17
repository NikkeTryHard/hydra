// Rule transitions: one action in, one decision state out.
//
// Each function is a direct port of the corresponding MahJax `_apply_action`
// branch. Keeping the branches separate rather than evaluating all of them
// (as JAX's pure switch does) avoids work without changing which state is
// selected; side effects only ever land in the chosen branch.
#pragma once

#include "mahcu/action.hpp"
#include "mahcu/common.hpp"
#include "mahcu/evaluate.hpp"
#include "mahcu/hand.hpp"
#include "mahcu/mask.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/river.hpp"
#include "mahcu/round.hpp"
#include "mahcu/state.hpp"
#include "mahcu/tables.hpp"
#include "mahcu/wall.hpp"

namespace mahcu {

MAHCU_HD inline void copy_hand37(const i8* source, i8* destination) {
    for (int face = 0; face < kTileTypesWithRed; ++face) {
        destination[face] = source[face];
    }
}

MAHCU_HD inline void clear_all_action_rows(PlayerState& players) {
    for (int player = 0; player < kPlayers; ++player) {
        for (int action = 0; action < kMaxActions; ++action) {
            players.legal_action_mask[player][action] = 0;
        }
    }
}

MAHCU_HD inline void sync_env_mask(State& state) {
    for (int action = 0; action < kMaxActions; ++action) {
        state.legal_action_mask[action] =
            state.players.legal_action_mask[state.current_player][action];
    }
}

// Every row gets KYUUSHU; the next step must be the acknowledgement.
MAHCU_HD inline void trigger_special_abortive_draw(State& state) {
    for (int player = 0; player < kPlayers; ++player) {
        for (int action = 0; action < kMaxActions; ++action) {
            state.players.legal_action_mask[player][action] = 0;
        }
        state.players.legal_action_mask[player][kActionKyuushu] = 1;
    }
    state.round.draw_next = 0;
    state.round.kan_declared = 0;
    state.round.is_abortive_draw_normal = 0;
    sync_env_mask(state);
}

MAHCU_HD inline void append_meld(State& state, u16 meld, int player) {
    const int slot = state.players.meld_counts[player];
    if (slot < kMaxMelds) {
        state.players.melds[player][slot] = meld;
    }
    state.players.meld_counts[player] = static_cast<i8>(slot + 1);
}

MAHCU_HD inline void reveal_pending_kan_dora(State& state, const RuleConfig& config);
MAHCU_HD inline void turn_over_kan_dora(State& state, const RuleConfig& config);

MAHCU_HD inline void reveal_pending_kan_dora(State& state, const RuleConfig& config) {
    int total_kans = 0;
    for (int player = 0; player < kPlayers; ++player) {
        total_kans += state.players.n_kan[player];
    }
    if (state.round.n_kan_doras < total_kans) {
        turn_over_kan_dora(state, config);
    }
}

MAHCU_HD inline void turn_over_kan_dora(State& state, const RuleConfig& config) {
    const int k = state.round.n_kan_doras + 1;
    state.round.n_kan_doras = static_cast<i8>(k);
    if (!config.enable_kan_dora) {
        return;
    }
    const int indicator_index = kFirstDoraIndicatorIndex - 2 * k;
    if (k < kMaxDoraIndicators) {
        state.round.dora_indicators[k] = state.round.deck[indicator_index];
        if (config.enable_ura_dora) {
            state.round.ura_dora_indicators[k] = state.round.deck[indicator_index - 1];
        }
    }
}

// Riichi becomes live at the declarer's next transition. The rewards array is
// overwritten with just the stick cost, exactly as the source does.
MAHCU_HD inline void accept_riichi(State& state, const RuleConfig& config) {
    const int last = state.round.last_player;
    if (last < 0) {
        return;
    }
    const bool already = state.players.riichi[last] != 0;
    if (already) {
        return;
    }
    const bool declared = state.players.riichi_declared[last] != 0;
    if (!declared) {
        state.players.riichi_declared[last] = 0;
        return;
    }
    state.round.score[last] -= kRiichiBetScore;
    for (int player = 0; player < kPlayers; ++player) {
        state.rewards[player] = 0.0F;
    }
    state.rewards[last] = static_cast<float>(-kRiichiBetScore);
    state.round.kyotaku = static_cast<i8>(state.round.kyotaku + 1);
    state.players.riichi[last] = 1;
    state.players.ippatsu[last] = config.enable_ippatsu ? 1 : 0;
    state.players.double_riichi[last] =
        is_uninterrupted_first_turn(state, state.round.next_deck_ix) ? 1 : 0;
    state.players.riichi_declared[last] = 0;
}

MAHCU_HD inline void clear_furiten_by_pass(State& state, int player) {
    state.players.furiten_by_pass[player] =
        state.players.furiten_by_pass[player] && state.players.riichi[player];
}

MAHCU_HD inline void promote_next_draw_yaku(State& state, int player) {
    state.players.has_yaku[player][kWinCurrentTile] = state.players.has_yaku[player][kWinNextDraw];
    state.players.fan[player][kWinCurrentTile] = state.players.fan[player][kWinNextDraw];
    state.players.fu[player][kWinCurrentTile] = state.players.fu[player][kWinNextDraw];
}

MAHCU_HD inline bool is_four_wind_draw(const State& state) {
    for (int player = 0; player < kPlayers; ++player) {
        if (state.players.discard_counts[player] <= 0) {
            return false;
        }
    }
    const int first = river_tile(state.players.river[0][0]);
    if (first < 0 || !is_wind(to_tile_type(first))) {
        return false;
    }
    for (int player = 1; player < kPlayers; ++player) {
        const int tile = river_tile(state.players.river[player][0]);
        if (tile != first) {
            return false;
        }
    }
    return is_uninterrupted_first_turn(state, state.round.next_deck_ix);
}

MAHCU_HD inline void append_action_history(State& state, int action) {
    const bool is_recorded = action != kActionPass && action != kActionRon;
    const bool is_tsumogiri = action == kActionTsumogiri;
    const bool is_discard = is_discard_action(action) || is_tsumogiri;
    // History is stored in seven bits per entry in the packed device state, so
    // an out-of-range action (an illegal step still records its id) is masked
    // to the same value on both engines instead of surviving as -1 on one.
    const int recorded_action =
        is_tsumogiri ? static_cast<int>(state.round.last_draw) : (action & 0x7F);
    const i8 history_action = static_cast<i8>(recorded_action);
    i8 history_tsumogiri = -1;
    if (is_discard) {
        history_tsumogiri = is_tsumogiri ? 1 : 0;
    }

    const int cursor = state.round.round_step;
    int index = cursor;
    if (index >= kActionHistoryLength) {
        index = kActionHistoryLength - 1;
    }
    if (is_recorded) {
        state.round.action_history[0][index] = state.current_player;
        state.round.action_history[1][index] = history_action;
        state.round.action_history[2][index] = history_tsumogiri;
        state.round.round_step =
            cursor + 1 > kActionHistoryLength ? kActionHistoryLength : cursor + 1;
        state.round.history_overflow =
            state.round.history_overflow || cursor >= kActionHistoryLength;
    }
}

// Draws.

MAHCU_HD inline void draw(State& state, const Tables& tables, const RuleConfig& config);
MAHCU_HD inline void draw_rinshan(State& state, const Tables& tables, const RuleConfig& config);
MAHCU_HD inline void draw_replacement(
    State& state,
    const Tables& tables,
    int rinshan_tile,
    const RuleConfig& config
);

MAHCU_HD inline void draw(State& state, const Tables& tables, const RuleConfig& config) {
    accept_riichi(state, config);
    const int current = state.current_player;

    bool special = false;
    if (is_four_wind_draw(state)) {
        special = true;
    }
    bool all_riichi = true;
    for (int player = 0; player < kPlayers; ++player) {
        all_riichi = all_riichi && state.players.riichi[player] != 0;
    }
    special = special || all_riichi;
    const bool special_draw = config.enable_special_abortive_draw && special;

    if (special_draw) {
        trigger_special_abortive_draw(state);
        return;
    }

    const bool is_haitei = state.round.next_deck_ix == state.round.last_deck_ix;
    const bool per_seat = state.round.per_seat_queues != 0U;
    const int draw_ix = per_seat ? peek_seat_draw_ix(
                                       state.round.deck,
                                       state.round.seat_draw_cnt,
                                       state.round.dealer,
                                       current,
                                       static_cast<int>(state.round.last_deck_ix)
                                   )
                                 : state.round.next_deck_ix;
    const int new_tile = state.round.deck[draw_ix];
    i8 hand_with_red[kTileTypesWithRed];
    copy_hand37(state.players.hand_with_red[current], hand_with_red);
    hand_add37(hand_with_red, new_tile);

    const int previous_next_deck_ix = state.round.next_deck_ix;
    state.round.is_haitei = is_haitei ? 1 : 0;
    u8 mask[kMaxActions] = {};
    if (state.players.riichi[current] != 0) {
        mask_after_draw_in_riichi(tables, state, hand_with_red, current, new_tile, mask);
    } else {
        mask_after_draw(tables, state, hand_with_red, current, new_tile, config, -1, mask);
    }

    clear_furiten_by_pass(state, current);
    promote_next_draw_yaku(state, current);
    state.round.target = -1;
    state.round.next_deck_ix = previous_next_deck_ix - 1;
    if (per_seat) {
        state.round.deck[draw_ix] = static_cast<i8>(kDrawnDeckSentinel);
        state.round.seat_draw_cnt[current] =
            static_cast<u8>(state.round.seat_draw_cnt[current] + 1U);
    }
    state.round.last_draw = static_cast<i8>(new_tile);
    state.round.draw_next = 0;
    for (int action = 0; action < kMaxActions; ++action) {
        state.players.legal_action_mask[current][action] = mask[action];
        state.legal_action_mask[action] = mask[action];
    }
    set_player_hand(state.players, current, hand_with_red);
}

MAHCU_HD inline void draw_replacement(
    State& state,
    const Tables& tables,
    int rinshan_tile,
    const RuleConfig& config
) {
    const int current = state.current_player;
    // can_win describes the 13-tile hand before this replacement is added.
    bool can_win[kTileTypes];
    hand_can_win_all(tables, state.players.hand_with_red[current], can_win);
    for (int type = 0; type < kTileTypes; ++type) {
        state.players.can_win[current][type] = can_win[type] ? 1 : 0;
    }

    i8 hand_with_red[kTileTypesWithRed];
    copy_hand37(state.players.hand_with_red[current], hand_with_red);
    hand_add37(hand_with_red, rinshan_tile);

    state.round.is_haitei = live_wall_is_empty(state) ? 1 : 0;
    u8 mask[kMaxActions] = {};
    if (state.players.riichi[current] != 0) {
        mask_after_draw_in_riichi(tables, state, hand_with_red, current, rinshan_tile, mask);
    } else {
        const int live_draws_left = state.round.next_deck_ix - state.round.last_deck_ix + 1;
        mask_after_draw(
            tables,
            state,
            hand_with_red,
            current,
            rinshan_tile,
            config,
            live_draws_left,
            mask
        );
    }

    promote_next_draw_yaku(state, current);
    state.round.last_draw = static_cast<i8>(rinshan_tile);
    state.round.is_haitei = 0;
    for (int action = 0; action < kMaxActions; ++action) {
        state.players.legal_action_mask[current][action] = mask[action];
        state.legal_action_mask[action] = mask[action];
    }
    set_player_hand(state.players, current, hand_with_red);
}

MAHCU_HD inline void draw_rinshan(State& state, const Tables& tables, const RuleConfig& config) {
    reveal_pending_kan_dora(state, config);
    const int current = state.current_player;
    int n_kan = 0;
    for (int player = 0; player < kPlayers; ++player) {
        n_kan += state.players.n_kan[player];
    }
    const int rinshan_tile = state.round.deck[kRinshanIndex + n_kan];
    const bool kan_dora_pre_flipped = state.round.n_kan_doras > n_kan;

    for (int player = 0; player < kPlayers; ++player) {
        state.players.ippatsu[player] = 0;
    }
    state.round.can_after_kan = 1;
    state.players.n_kan[current] = static_cast<i8>(state.players.n_kan[current] + 1);
    state.round.kan_declared = 0;
    if (!kan_dora_pre_flipped) {
        state.round.last_deck_ix = static_cast<i8>(state.round.last_deck_ix + 1);
    }
    draw_replacement(state, tables, rinshan_tile, config);
}

// Discards.

template <bool kLazyYaku = false>
MAHCU_HD inline void discard(
    State& state,
    const Tables& tables,
    int action,
    const RuleConfig& config
) {
    reveal_pending_kan_dora(state, config);
    const int current = state.current_player;
    const bool had_after_kan = state.round.can_after_kan != 0;
    const bool is_tsumogiri = action == kActionTsumogiri;
    const int tile = is_tsumogiri ? state.round.last_draw : action;
    const bool declared_riichi = state.players.riichi_declared[current] != 0;

    const int river_index = state.players.discard_counts[current];
    if (river_index < kMaxRiverTiles) {
        state.players.river[current][river_index] =
            river_pack_discard(tile, is_tsumogiri, declared_riichi);
    }
    state.players.discard_counts[current] = static_cast<i8>(river_index + 1);

    i8 hand_with_red[kTileTypesWithRed];
    copy_hand37(state.players.hand_with_red[current], hand_with_red);
    hand_sub37(hand_with_red, tile);

    state.round.last_draw = -1;
    state.players.has_nagashi_mangan[current] =
        state.players.has_nagashi_mangan[current] && is_terminal_or_honor(to_tile_type(tile));
    set_player_hand(state.players, current, hand_with_red);

    const int next_ix = (state.round.per_seat_queues != 0U)
        ? peek_seat_draw_ix(
              state.round.deck,
              state.round.seat_draw_cnt,
              state.round.dealer,
              next_seat(current),
              static_cast<int>(state.round.last_deck_ix)
          )
        : state.round.next_deck_ix;
    const int next_tile = state.round.deck[next_ix];
    u8 has_yaku[kPlayers][2] = {};
    i32 fan[kPlayers][2] = {};
    i32 fu[kPlayers][2] = {};
    yaku_lookahead<kLazyYaku, false>(
        tables,
        state,
        config,
        tile,
        next_tile,
        nullptr,
        nullptr,
        has_yaku,
        fan,
        fu
    );
    for (int player = 0; player < kPlayers; ++player) {
        state.players.has_yaku[player][kWinCurrentTile] = has_yaku[player][kWinCurrentTile];
        state.players.has_yaku[player][kWinNextDraw] = has_yaku[player][kWinNextDraw];
        state.players.fan[player][kWinCurrentTile] = fan[player][kWinCurrentTile];
        state.players.fan[player][kWinNextDraw] = fan[player][kWinNextDraw];
        state.players.fu[player][kWinCurrentTile] = fu[player][kWinCurrentTile];
        state.players.fu[player][kWinNextDraw] = fu[player][kWinNextDraw];
    }

    bool can_win[kTileTypes];
    hand_can_win_all(tables, state.players.hand_with_red[current], can_win);
    for (int type = 0; type < kTileTypes; ++type) {
        state.players.can_win[current][type] = can_win[type] ? 1 : 0;
    }

    bool furiten_by_river = false;
    for (int slot = 0; slot < kMaxRiverTiles; ++slot) {
        const int river_tile_face = river_tile(state.players.river[current][slot]);
        if (river_tile_face >= 0 &&
            can_win[jax_idx_read(to_tile_type(river_tile_face), kTileTypes)]) {
            furiten_by_river = true;
        }
    }
    state.players.furiten_by_discard[current] = furiten_by_river ? 1 : 0;
    state.players.ippatsu[current] = 0;

    u8 legal4p[kPlayers * kMaxActions] = {};
    for (int player = 0; player < kPlayers; ++player) {
        mask_after_discard_no_chi(
            state,
            state.players.hand_with_red[player],
            player,
            tile,
            config,
            legal4p + player * kMaxActions
        );
    }
    const int left = next_seat(current);
    const bool haitei = state.round.is_haitei || live_wall_is_empty(state);
    if (!state.players.riichi[left] && !haitei) {
        u8 chi_mask[kMaxActions] = {};
        mask_for_chi(state.players.hand_with_red[left], tile, chi_mask);
        for (int chi_action = kActionChiL; chi_action <= kActionChiRRed; ++chi_action) {
            legal4p[left * kMaxActions + chi_action] = chi_mask[chi_action] != 0 ? 1 : 0;
        }
    }
    for (int action_index = 0; action_index < kMaxActions; ++action_index) {
        legal4p[current * kMaxActions + action_index] = 0;
    }

    for (int player = 0; player < kPlayers; ++player) {
        if (player == current) {
            continue;
        }
        const bool completed =
            state.players.can_win[player][jax_idx_read(to_tile_type(tile), kTileTypes)] != 0;
        const bool ron_offered = legal4p[player * kMaxActions + kActionRon] != 0;
        if (completed && !ron_offered) {
            state.players.furiten_by_pass[player] = 1;
        }
    }

    const bool four_kan =
        config.enable_special_abortive_draw && had_after_kan && is_four_kan_draw(state);
    const bool four_wind = config.enable_special_abortive_draw && is_four_wind_draw(state);
    if (four_kan || four_wind) {
        for (int player = 0; player < kPlayers; ++player) {
            for (int action_index = 0; action_index < kMaxActions; ++action_index) {
                if (action_index != kActionRon) {
                    legal4p[player * kMaxActions + action_index] = 0;
                }
            }
        }
    }

    int next_meld = 0;
    bool any_meld = false;
    next_meld_player(legal4p, current, next_meld, any_meld);
    bool any_ron = false;
    for (int player = 0; player < kPlayers; ++player) {
        any_ron = any_ron || legal4p[player * kMaxActions + kActionRon] != 0;
    }
    const bool no_ron = !any_ron;
    const bool no_meld = !any_meld;
    const bool abortive_normal = live_wall_is_empty(state);

    state.round.can_after_kan = 0;
    state.round.is_haitei = (state.round.is_haitei || abortive_normal) ? 1 : 0;

    if (four_kan && no_ron) {
        state.round.last_player = static_cast<i8>(current);
        state.round.target = static_cast<i8>(tile);
        accept_riichi(state, config);
        trigger_special_abortive_draw(state);
        return;
    }

    if (no_meld || (abortive_normal && no_ron)) {
        state.current_player = static_cast<i8>(next_seat(current));
        state.round.last_player = static_cast<i8>(current);
        state.round.target = -1;
        state.round.draw_next = 1;
        state.round.is_abortive_draw_normal = abortive_normal ? 1 : 0;
        sync_env_mask(state);
        return;
    }

    for (int player = 0; player < kPlayers; ++player) {
        for (int action_index = 0; action_index < kMaxActions; ++action_index) {
            state.players.legal_action_mask[player][action_index] =
                legal4p[player * kMaxActions + action_index];
        }
    }
    state.current_player = static_cast<i8>(next_meld);
    state.round.last_player = static_cast<i8>(current);
    state.round.target = static_cast<i8>(tile);
    state.round.draw_next = 0;
    state.players.legal_action_mask[next_meld][kActionPass] = 1;
    sync_env_mask(state);
}

// Calls.

MAHCU_HD inline void open_kan(State& state, const Tables& tables, const RuleConfig& config) {
    (void)tables;
    const int current = state.current_player;
    const int last = jax_idx_read(state.round.last_player, kPlayers);
    accept_riichi(state, config);
    clear_furiten_by_pass(state, current);
    const int src = seats_after(last, current);
    append_meld(state, meld_make(kActionOpenKan, state.round.target, src), current);
    i8 hand[kTileTypesWithRed];
    copy_hand37(state.players.hand_with_red[current], hand);
    hand_open_kan(hand, state.round.target);
    state.players.is_hand_concealed[current] = 0;
    if (state.players.discard_counts[last] > 0) {
        const int river_index = state.players.discard_counts[last] - 1;
        if (river_index < kMaxRiverTiles) {
            state.players.river[last][river_index] =
                river_mark_claimed(state.players.river[last][river_index], kActionOpenKan, src);
        }
    }
    state.round.target = -1;
    state.players.has_nagashi_mangan[last] = 0;
    set_player_hand(state.players, current, hand);
}

MAHCU_HD inline void pon(State& state, int action, const Tables& tables, const RuleConfig& config) {
    (void)tables;
    const int current = state.current_player;
    const int last = jax_idx_read(state.round.last_player, kPlayers);
    const int target = state.round.target;
    accept_riichi(state, config);
    clear_furiten_by_pass(state, current);
    const int src = seats_after(last, current);
    append_meld(state, meld_make(action, target, src), current);

    i8 hand[kTileTypesWithRed];
    copy_hand37(state.players.hand_with_red[current], hand);
    hand_pon(hand, target, action);
    state.players.is_hand_concealed[current] = 0;
    const int t_idx = jax_idx_write(to_tile_type(target), kTileTypes);
    if (t_idx >= 0) {
        state.players.pon[current][t_idx] =
            static_cast<u8>((src << 2) | (state.players.meld_counts[current] - 1));
    }
    if (state.players.discard_counts[last] > 0) {
        const int river_index = state.players.discard_counts[last] - 1;
        if (river_index < kMaxRiverTiles) {
            state.players.river[last][river_index] =
                river_mark_claimed(state.players.river[last][river_index], action, src);
        }
    }

    clear_all_action_rows(state.players);
    u8 tile_mask[kTileTypesWithRed] = {};
    for (int face = 0; face < kTileTypesWithRed; ++face) {
        tile_mask[face] = hand[face] > 0 ? 1 : 0;
    }
    set_tile_type_action(tile_mask, to_tile_type(target), 0);
    for (int face = 0; face < kTileTypesWithRed; ++face) {
        state.players.legal_action_mask[current][face] = tile_mask[face];
    }
    for (int player = 0; player < kPlayers; ++player) {
        state.players.ippatsu[player] = 0;
    }
    state.round.target = -1;
    state.round.draw_next = 0;
    state.players.has_nagashi_mangan[last] = 0;
    set_player_hand(state.players, current, hand);
    sync_env_mask(state);
}

MAHCU_HD inline void chi(State& state, int action, const Tables& tables, const RuleConfig& config) {
    (void)tables;
    const int current = state.current_player;
    const int last = jax_idx_read(state.round.last_player, kPlayers);
    const int target = state.round.target;
    accept_riichi(state, config);
    clear_furiten_by_pass(state, current);
    append_meld(state, meld_make(action, target, kPlayers - 1), current);

    i8 hand[kTileTypesWithRed];
    copy_hand37(state.players.hand_with_red[current], hand);
    hand_chi(hand, target, action);
    state.players.is_hand_concealed[current] = 0;

    u8 legal4p[kPlayers * kMaxActions] = {};
    mask_after_chi(hand, current, target, action, legal4p);
    for (int player = 0; player < kPlayers; ++player) {
        for (int action_index = 0; action_index < kMaxActions; ++action_index) {
            state.players.legal_action_mask[player][action_index] =
                legal4p[player * kMaxActions + action_index];
        }
    }
    if (state.players.discard_counts[last] > 0) {
        const int river_index = state.players.discard_counts[last] - 1;
        if (river_index < kMaxRiverTiles) {
            state.players.river[last][river_index] =
                river_mark_claimed(state.players.river[last][river_index], action, kPlayers - 1);
        }
    }
    for (int player = 0; player < kPlayers; ++player) {
        state.players.ippatsu[player] = 0;
    }
    state.round.target = -1;
    state.round.draw_next = 0;
    state.players.has_nagashi_mangan[last] = 0;
    set_player_hand(state.players, current, hand);
    sync_env_mask(state);
}

MAHCU_HD inline void closed_kan(State& state, int target) {
    const int current = state.current_player;
    append_meld(state, meld_make(target + kTileTypesWithRed, target, 0), current);
    i8 hand[kTileTypesWithRed];
    copy_hand37(state.players.hand_with_red[current], hand);
    hand_closed_kan(hand, target);
    set_player_hand(state.players, current, hand);
}

MAHCU_HD inline void added_kan(State& state, int target) {
    const int current = state.current_player;
    const int pon = state.players.pon[current][target];
    const int pon_src = pon >> 2;
    const int pon_index = pon & 0b11;
    if (pon_index < kMaxMelds) {
        state.players.melds[current][pon_index] =
            meld_make(target + kTileTypesWithRed, target, pon_src);
    }
    i8 hand[kTileTypesWithRed];
    copy_hand37(state.players.hand_with_red[current], hand);
    hand_added_kan(hand, target);
    state.players.pon[current][target] = 0;
    set_player_hand(state.players, current, hand);
}

MAHCU_HD inline void self_kan(State& state, int action, bool is_added) {
    const int target = action - kTileTypesWithRed;
    if (is_added) {
        added_kan(state, target);
    } else {
        closed_kan(state, target);
    }
}

MAHCU_HD inline bool hand_can_kokushi_ron(const i8* hand34, int meld_count, int tile_type) {
    if (meld_count != 0 || !is_terminal_or_honor(tile_type)) {
        return false;
    }
    for (int face = 0; face < kTileTypes; ++face) {
        if (!is_terminal_or_honor(face) && hand34[face] != 0) {
            return false;
        }
    }
    int orphan_sum = 0;
    for (int o = 0; o < 13; ++o) {
        const int face = orphan_tile_of(o);
        const int count = static_cast<int>(hand34[face]);
        if (count + (face == tile_type ? 1 : 0) <= 0) {
            return false;
        }
        orphan_sum += count;
    }
    return orphan_sum == kInitialHandTiles;
}

template <bool kLazyYaku = false>
MAHCU_HD inline void kan(State& state, int action, const Tables& tables, const RuleConfig& config) {
    // Snapshot pre-reveal dora state BEFORE reveal_pending_kan_dora so any robbed added kan
    // scores and observes Kan #1's deferred indicator still face down (Tenhou rule
    // chankan_precedes_pending_kan_dora = true, matching MahJax logic.py:1254-1259, 1334-1336).
    i8 face_down_dora[kMaxDoraIndicators];
    i8 face_down_ura[kMaxDoraIndicators];
    for (int index = 0; index < kMaxDoraIndicators; ++index) {
        face_down_dora[index] = state.round.dora_indicators[index];
        face_down_ura[index] = state.round.ura_dora_indicators[index];
    }
    const i8 face_down_kan_doras = state.round.n_kan_doras;

    reveal_pending_kan_dora(state, config);
    const int current = state.current_player;
    const int self_type = action - kTileTypesWithRed;
    int self_tile = self_type;
    if (hand_has_red_of(state.players.hand_with_red[current], self_type) &&
        state.players.hand_with_red[current][self_type] == 0) {
        self_tile = to_red(self_type);
    }
    const bool is_open_kan = action == kActionOpenKan;
    const int tile = is_open_kan ? state.round.target : self_tile;
    int n_kan = 0;
    for (int player = 0; player < kPlayers; ++player) {
        n_kan += state.players.n_kan[player];
    }
    const int rinshan_tile = state.round.deck[kRinshanIndex + n_kan];
    const int tile_type = jax_idx_read(to_tile_type(tile), kTileTypes);
    const bool is_added_kan = state.players.pon[current][tile_type] != 0;

    if (is_open_kan) {
        open_kan(state, tables, config);
    } else {
        self_kan(state, action, is_added_kan);
    }

    const bool is_closed_kan = !is_open_kan && !is_added_kan;
    if (is_closed_kan) {
        turn_over_kan_dora(state, config);
        state.round.last_deck_ix = static_cast<i8>(state.round.last_deck_ix + 1);
    }

    u8 has_yaku[kPlayers][2] = {};
    i32 fan[kPlayers][2] = {};
    i32 fu[kPlayers][2] = {};
    yaku_lookahead<kLazyYaku, true>(
        tables,
        state,
        config,
        tile,
        rinshan_tile,
        face_down_dora,
        face_down_ura,
        has_yaku,
        fan,
        fu
    );
    for (int player = 0; player < kPlayers; ++player) {
        state.players.has_yaku[player][kWinCurrentTile] = has_yaku[player][kWinCurrentTile];
        state.players.has_yaku[player][kWinNextDraw] = has_yaku[player][kWinNextDraw];
        state.players.fan[player][kWinCurrentTile] = fan[player][kWinCurrentTile];
        state.players.fan[player][kWinNextDraw] = fan[player][kWinNextDraw];
        state.players.fu[player][kWinCurrentTile] = fu[player][kWinCurrentTile];
        state.players.fu[player][kWinNextDraw] = fu[player][kWinNextDraw];
    }

    const int type = tile_type;
    u8 legal4p[kPlayers * kMaxActions] = {};
    for (int player = 0; player < kPlayers; ++player) {
        if (player == current) {
            continue;
        }
        const bool can_rob = is_added_kan ? (state.players.can_win[player][type] != 0)
                                          : (is_closed_kan && config.enable_kokushi_ankan_chankan &&
                                             hand_can_kokushi_ron(
                                                 state.players.hand[player],
                                                 state.players.meld_counts[player],
                                                 type
                                             ));
        legal4p[player * kMaxActions + kActionRon] =
            (can_rob && !is_furiten(state.players, player)) ? 1 : 0;
    }
    for (int player = 0; player < kPlayers; ++player) {
        for (int action_index = 0; action_index < kMaxActions; ++action_index) {
            state.players.legal_action_mask[player][action_index] =
                legal4p[player * kMaxActions + action_index];
        }
    }
    sync_env_mask(state);

    int next_ron = 0;
    bool can_any_ron = false;
    next_ron_player(legal4p, current, next_ron, can_any_ron);

    const bool allow_chankan =
        is_added_kan || (is_closed_kan && config.enable_kokushi_ankan_chankan);
    if (allow_chankan && can_any_ron) {
        for (int player = 0; player < kPlayers; ++player) {
            for (int action_index = 0; action_index < kMaxActions; ++action_index) {
                state.players.legal_action_mask[player][action_index] =
                    action_index == kActionRon ? legal4p[player * kMaxActions + kActionRon] : 0;
            }
        }
        state.current_player = static_cast<i8>(next_ron);
        state.round.target = static_cast<i8>(tile);
        state.round.last_player = static_cast<i8>(current);
        state.players.legal_action_mask[next_ron][kActionPass] = 1;
        state.round.kan_declared = 1;
        state.round.draw_next = 0;
        for (int index = 0; index < kMaxDoraIndicators; ++index) {
            state.round.dora_indicators[index] = face_down_dora[index];
            state.round.ura_dora_indicators[index] = face_down_ura[index];
        }
        state.round.n_kan_doras = face_down_kan_doras;
        if (is_closed_kan) {
            state.round.last_deck_ix = static_cast<i8>(state.round.last_deck_ix - 1);
        }
        sync_env_mask(state);
        return;
    }

    clear_all_action_rows(state.players);
    state.round.target = -1;
    if (is_added_kan) {
        state.round.last_player = static_cast<i8>(current);
    }
    state.round.kan_declared = 1;
    state.round.draw_next = 0;
    sync_env_mask(state);
}

// Riichi.

MAHCU_HD inline void riichi(State& state, const Tables& tables) {
    const int current = state.current_player;
    bool tenpai[kTileTypes];
    hand_discard_tenpai_all(tables, state.players.hand_with_red[current], tenpai);

    bool candidates[kTileTypesWithRed] = {};
    for (int type = 0; type < kTileTypes; ++type) {
        candidates[type] = tenpai[type];
    }
    candidates[34] = tenpai[4];
    candidates[35] = tenpai[13];
    candidates[36] = tenpai[22];

    for (int action = 0; action < kMaxActions; ++action) {
        state.players.legal_action_mask[current][action] = 0;
    }
    for (int face = 0; face < kTileTypesWithRed; ++face) {
        state.players.legal_action_mask[current][face] =
            (candidates[face] && state.players.hand_with_red[current][face] > 0) ? 1 : 0;
    }
    const int last_draw = state.round.last_draw;
    const int draw_idx = jax_idx_read(last_draw, kTileTypesWithRed);
    const int mask_idx = jax_idx_write(last_draw, kMaxActions);
    if (mask_idx >= 0) {
        state.players.legal_action_mask[current][mask_idx] =
            (state.players.hand_with_red[current][draw_idx] >= 2 && candidates[draw_idx]) ? 1 : 0;
    }
    state.players.legal_action_mask[current][kActionTsumogiri] = candidates[draw_idx] ? 1 : 0;
    state.players.riichi_declared[current] = 1;
    state.round.draw_next = 0;
    sync_env_mask(state);
}

// Wins.

MAHCU_HD inline i32 ceil_hundred(i32 value) {
    return (value + 99) / 100;
}

MAHCU_HD inline i32 win_score(i32 basic_score, bool dealer) {
    return ceil_hundred(basic_score * (dealer ? 6 : 4));
}

MAHCU_HD inline void tsumo_payments(int winner, int dealer, i32 basic_score, i32 honba, i32* out) {
    const i32 s1 = ceil_hundred(basic_score);
    const i32 s2 = ceil_hundred(basic_score * 2);
    for (int player = 0; player < kPlayers; ++player) {
        out[player] = 0;
    }
    if (dealer == winner) {
        for (int player = 0; player < kPlayers; ++player) {
            out[player] = -s2 - honba;
        }
        out[winner] = s2 * (kPlayers - 1) + (kPlayers - 1) * honba;
        return;
    }
    for (int player = 0; player < kPlayers; ++player) {
        out[player] = -s1 - honba;
    }
    out[dealer] = -s2 - honba;
    out[winner] = s1 * (kPlayers - 2) + s2 + (kPlayers - 1) * honba;
}

MAHCU_HD inline void mangan_tsumo(const State& state, int winner, i32* out) {
    tsumo_payments(winner, state.round.dealer, yaku_score(5, 30), 0, out);
}

struct PaoInfo {
    bool active{false};
    int liable{-1};
    i32 pao_yakuman_mult{0};
};

MAHCU_HD inline PaoInfo pao_info(const State& state, int winner, const RuleConfig& config) {
    const u16* melds = state.players.melds[winner];
    bool has_dragon[3] = {};
    bool has_wind[4] = {};
    int last_dragon_slot = -1;
    int last_wind_slot = -1;
    int kan_count = 0;
    int last_kan_slot = -1;
    for (int slot = 0; slot < kMaxMelds; ++slot) {
        const u16 meld = melds[slot];
        if (slot >= state.players.meld_counts[winner] || meld_is_empty(meld)) {
            continue;
        }
        const int target = meld_target_type(meld);
        if (target >= 31 && target <= 33) {
            has_dragon[target - 31] = true;
            last_dragon_slot = slot;
        } else if (target >= 27 && target <= 30) {
            has_wind[target - 27] = true;
            last_wind_slot = slot;
        }
        if (meld_is_kan(meld)) {
            ++kan_count;
            last_kan_slot = slot;
        }
    }
    const bool big_three_dragons = has_dragon[0] && has_dragon[1] && has_dragon[2];
    const bool big_four_winds = has_wind[0] && has_wind[1] && has_wind[2] && has_wind[3];
    const bool four_kans = config.enable_suukantsu_pao && kan_count == kMaxMelds;

    int last_index = -1;
    i32 pao_mult = 0;
    if (big_three_dragons) {
        last_index = last_dragon_slot;
        pao_mult = 1;
    } else if (big_four_winds) {
        last_index = last_wind_slot;
        pao_mult = config.enable_single_double_yakuman ? 2 : 1;
    } else if (four_kans) {
        last_index = last_kan_slot;
        pao_mult = 1;
    }
    if (last_index < 0) {
        return {};
    }
    const u16 confirming = melds[last_index];
    const int act = meld_action(confirming);
    const int src = meld_src(confirming);
    const bool open_set = act == kActionPon || act == kActionPonRed || act == kActionOpenKan ||
        (is_self_kan_action(act) && src != 0);
    if (!open_set) {
        return {};
    }
    return {true, (winner + src) % kPlayers, pao_mult};
}

MAHCU_HD inline bool pao_active(const State& state, int winner, int& liable) {
    const PaoInfo info = pao_info(state, winner, RuleConfig{});
    if (!info.active) {
        return false;
    }
    liable = info.liable;
    return true;
}

MAHCU_HD inline void record_rons(State& state, const bool* winners) {
    for (int distance = 0; distance < kPlayers; ++distance) {
        const int seat = ((state.round.last_player + distance) % kPlayers + kPlayers) % kPlayers;
        if (!winners[seat]) {
            continue;
        }
        const int cursor = state.round.round_step;
        int index = cursor < kActionHistoryLength ? cursor : kActionHistoryLength - 1;
        state.round.action_history[0][index] = static_cast<i8>(seat);
        state.round.action_history[1][index] = static_cast<i8>(kActionRon);
        state.round.action_history[2][index] = -1;
        state.round.round_step =
            cursor + 1 > kActionHistoryLength ? kActionHistoryLength : cursor + 1;
        state.round.history_overflow =
            state.round.history_overflow || cursor >= kActionHistoryLength;
    }
}

MAHCU_HD inline void settle_ron(State& state) {
    bool winners[kPlayers];
    for (int player = 0; player < kPlayers; ++player) {
        winners[player] = state.pending_winners[player] != 0;
    }
    int last_winner = 0;
    int best_distance = -1;
    for (int player = 0; player < kPlayers; ++player) {
        if (!winners[player]) {
            continue;
        }
        const int distance = seats_after(player, state.round.last_player);
        if (distance > best_distance) {
            best_distance = distance;
            last_winner = player;
        }
    }
    record_rons(state, winners);
    for (int player = 0; player < kPlayers; ++player) {
        state.players.has_won[player] = (state.players.has_won[player] != 0) || winners[player];
    }
    for (int player = 0; player < kPlayers; ++player) {
        state.round.score[player] = static_cast<i32>(
            static_cast<float>(state.round.score[player]) + state.pending_rewards[player]
        );
        state.rewards[player] = state.pending_rewards[player];
        state.pending_rewards[player] = 0.0F;
        state.pending_winners[player] = 0;
    }
    state.current_player = static_cast<i8>(last_winner);
    state.round.terminated_round = 1;
    state.round.kyotaku = 0;
    state.round.kan_declared = 0;
    state.round.draw_next = 0;
    clear_all_action_rows(state.players);
    for (int player = 0; player < kPlayers; ++player) {
        state.players.legal_action_mask[player][kActionDummy] = 1;
    }
    sync_env_mask(state);
}

MAHCU_HD inline void ron(State& state, const RuleConfig& config) {
    const int current = state.current_player;
    const bool ippatsu = state.players.ippatsu[current] && state.players.riichi[current];
    const bool double_riichi = state.players.double_riichi[current] != 0;
    const bool robbing = state.round.kan_declared != 0;
    const bool houtei = state.round.is_haitei && !robbing;
    const bool is_yakuman = state.players.fu[current][kWinCurrentTile] == 0;
    i32 fan = state.players.fan[current][kWinCurrentTile];
    if (!is_yakuman) {
        fan += (ippatsu ? 1 : 0) + (double_riichi ? 1 : 0) + (robbing ? 1 : 0) + (houtei ? 1 : 0);
    }
    const i32 basic_score =
        yaku_score(fan, state.players.fu[current][kWinCurrentTile], config.enable_kiriage_mangan);
    const i32 score = win_score(basic_score, state.round.dealer == current);
    bool first_ron = true;
    for (int player = 0; player < kPlayers; ++player) {
        first_ron = first_ron && state.pending_winners[player] == 0;
    }
    const bool honba_paid = first_ron || config.multi_ron_all_honba;
    const i32 honba = honba_paid ? state.round.honba * kHonbaScore : 0;

    const int last = jax_idx_read(state.round.last_player, kPlayers);
    float normal_reward[kPlayers] = {};
    normal_reward[current] = static_cast<float>(score + honba);
    normal_reward[last] = static_cast<float>(-score - honba);

    const PaoInfo pao = config.enable_pao ? pao_info(state, current, config) : PaoInfo{};
    const bool is_pao = pao.active;
    float pao_reward[kPlayers] = {};
    pao_reward[current] = static_cast<float>(score + honba);
    if (is_pao) {
        if (config.enable_per_yakuman_pao && is_yakuman) {
            const i32 pao_mult = clamp_int(pao.pao_yakuman_mult, 0, fan);
            const i32 non_pao_mult = fan - pao_mult;
            const bool is_dealer = state.round.dealer == current;
            const i32 pao_score = pao_mult > 0
                ? win_score(yaku_score(pao_mult, 0, config.enable_kiriage_mangan), is_dealer)
                : 0;
            const i32 non_pao_score = non_pao_mult > 0
                ? win_score(yaku_score(non_pao_mult, 0, config.enable_kiriage_mangan), is_dealer)
                : 0;
            pao_reward[pao.liable] -=
                static_cast<float>(pao_score) / 2.0F + static_cast<float>(honba);
            pao_reward[last] -=
                static_cast<float>(pao_score) / 2.0F + static_cast<float>(non_pao_score);
        } else {
            pao_reward[pao.liable] = static_cast<float>(-score) / 2.0F - static_cast<float>(honba);
            pao_reward[last] += static_cast<float>(-score) / 2.0F;
        }
    }

    float reward[kPlayers];
    for (int player = 0; player < kPlayers; ++player) {
        reward[player] = is_pao ? pao_reward[player] : normal_reward[player];
    }
    if (first_ron) {
        reward[current] += static_cast<float>(kRiichiBetScore * state.round.kyotaku);
    }

    for (int player = 0; player < kPlayers; ++player) {
        const float base = first_ron ? 0.0F : state.pending_rewards[player];
        state.pending_rewards[player] = base + reward[player];
    }
    state.pending_winners[current] = 1;

    u8 remaining[kPlayers * kMaxActions] = {};
    for (int player = 0; player < kPlayers; ++player) {
        remaining[player * kMaxActions + kActionRon] =
            state.players.legal_action_mask[player][kActionRon];
    }
    remaining[current * kMaxActions + kActionRon] = 0;
    int next_ron = 0;
    bool can_any_ron = false;
    next_ron_player(remaining, state.round.last_player, next_ron, can_any_ron);

    u8 open_mask[kMaxActions] = {};
    claims_open_to(state.players.legal_action_mask[0], current, open_mask);
    for (int action_index = 0; action_index < kMaxActions; ++action_index) {
        state.players.legal_action_mask[current][action_index] =
            state.players.legal_action_mask[current][action_index] && !open_mask[action_index];
    }

    int winner_count = 0;
    for (int player = 0; player < kPlayers; ++player) {
        winner_count += state.pending_winners[player] != 0 ? 1 : 0;
    }
    const bool triple_ron =
        config.enable_special_abortive_draw && config.enable_triple_ron_abort && winner_count >= 3;
    if (triple_ron) {
        bool winners[kPlayers];
        for (int player = 0; player < kPlayers; ++player) {
            winners[player] = state.pending_winners[player] != 0;
        }
        record_rons(state, winners);
        for (int player = 0; player < kPlayers; ++player) {
            state.pending_rewards[player] = 0.0F;
            state.pending_winners[player] = 0;
        }
        trigger_special_abortive_draw(state);
        return;
    }

    const bool continue_ron = config.allow_double_ron && can_any_ron;
    if (continue_ron) {
        state.current_player = static_cast<i8>(next_ron);
        state.players.legal_action_mask[next_ron][kActionPass] = 1;
        state.round.draw_next = 0;
        sync_env_mask(state);
        return;
    }
    settle_ron(state);
}

MAHCU_HD inline void tsumo(State& state, const RuleConfig& config) {
    const int current = state.current_player;
    const int dealer = state.round.dealer;
    const bool can_after_kan = state.round.can_after_kan != 0;
    const bool ippatsu = state.players.ippatsu[current] && state.players.riichi[current];
    const bool double_riichi = state.players.double_riichi[current] != 0;
    const bool is_haitei = state.round.is_haitei && !can_after_kan;
    const bool pure_first_turn = is_uninterrupted_first_turn(state, state.round.next_deck_ix);
    const bool hand_yakuman = state.players.fu[current][kWinCurrentTile] == 0;
    const bool is_yakuman = hand_yakuman || pure_first_turn;

    i32 fan = state.players.fan[current][kWinCurrentTile];
    if (hand_yakuman) {
        fan += pure_first_turn ? 1 : 0;
    } else if (pure_first_turn) {
        fan = 1;
    }
    if (!is_yakuman) {
        fan += (can_after_kan ? 1 : 0) + (ippatsu ? 1 : 0) + (double_riichi ? 1 : 0) +
            (is_haitei ? 1 : 0);
    }
    const i32 fu = is_yakuman ? 0 : state.players.fu[current][kWinCurrentTile];
    const i32 basic_score = yaku_score(fan, fu, config.enable_kiriage_mangan);
    const i32 honba = state.round.honba * kHonbaPerPayer;
    float normal_reward[kPlayers] = {};
    i32 payments[kPlayers] = {};
    tsumo_payments(current, dealer, basic_score, honba, payments);
    for (int player = 0; player < kPlayers; ++player) {
        normal_reward[player] = static_cast<float>(payments[player]);
    }

    const PaoInfo pao = config.enable_pao ? pao_info(state, current, config) : PaoInfo{};
    const bool is_pao = pao.active;
    float pao_reward[kPlayers] = {};
    if (is_pao) {
        if (config.enable_per_yakuman_pao && is_yakuman) {
            const i32 pao_mult = clamp_int(pao.pao_yakuman_mult, 0, fan);
            const i32 non_pao_mult = fan - pao_mult;
            if (non_pao_mult > 0) {
                i32 non_pao_pay[kPlayers] = {};
                tsumo_payments(
                    current,
                    dealer,
                    yaku_score(non_pao_mult, 0, config.enable_kiriage_mangan),
                    0,
                    non_pao_pay
                );
                for (int player = 0; player < kPlayers; ++player) {
                    pao_reward[player] = static_cast<float>(non_pao_pay[player]);
                }
            }
            const i32 pao_total =
                (pao_mult > 0 ? win_score(
                                    yaku_score(pao_mult, 0, config.enable_kiriage_mangan),
                                    dealer == current
                                )
                              : 0) +
                (kPlayers - 1) * honba;
            pao_reward[current] += static_cast<float>(pao_total);
            pao_reward[pao.liable] -= static_cast<float>(pao_total);
        } else {
            pao_reward[current] = normal_reward[current];
            pao_reward[pao.liable] = -normal_reward[current];
        }
    }
    float reward[kPlayers];
    for (int player = 0; player < kPlayers; ++player) {
        reward[player] = is_pao ? pao_reward[player] : normal_reward[player];
    }
    reward[current] += static_cast<float>(kRiichiBetScore * state.round.kyotaku);

    for (int player = 0; player < kPlayers; ++player) {
        state.rewards[player] = reward[player];
        state.round.score[player] =
            static_cast<i32>(static_cast<float>(state.round.score[player]) + reward[player]);
    }
    state.round.terminated_round = 1;
    state.round.kyotaku = 0;
    state.players.has_won[current] = 1;
    clear_all_action_rows(state.players);
    for (int player = 0; player < kPlayers; ++player) {
        state.players.legal_action_mask[player][kActionDummy] = 1;
    }
    sync_env_mask(state);
}

MAHCU_HD inline void noten_payments(const bool* tenpai, i32* out) {
    int tenpai_count = 0;
    for (int player = 0; player < kPlayers; ++player) {
        tenpai_count += tenpai[player] ? 1 : 0;
    }
    for (int player = 0; player < kPlayers; ++player) {
        out[player] = 0;
    }
    if (tenpai_count == 0 || tenpai_count == kPlayers) {
        return;
    }
    for (int player = 0; player < kPlayers; ++player) {
        out[player] = tenpai[player] ? kNotenPenaltyScore / tenpai_count
                                     : -kNotenPenaltyScore / (kPlayers - tenpai_count);
    }
}

MAHCU_HD inline void nagashi_payments(const State& state, i32* out) {
    for (int player = 0; player < kPlayers; ++player) {
        out[player] = 0;
    }
    for (int winner = 0; winner < kPlayers; ++winner) {
        if (state.players.has_nagashi_mangan[winner] == 0) {
            continue;
        }
        i32 payment[kPlayers] = {};
        mangan_tsumo(state, winner, payment);
        for (int player = 0; player < kPlayers; ++player) {
            out[player] += payment[player];
        }
    }
}

MAHCU_HD inline void abortive_draw_normal(State& state, const RuleConfig& config = RuleConfig{}) {
    bool tenpai[kPlayers] = {};
    bool any_nagashi = false;
    for (int player = 0; player < kPlayers; ++player) {
        for (int type = 0; type < kTileTypes; ++type) {
            tenpai[player] = tenpai[player] || state.players.can_win[player][type] != 0;
        }
        if (config.enable_nagashi_mangan) {
            any_nagashi = any_nagashi || state.players.has_nagashi_mangan[player] != 0;
        }
    }
    i32 rewards[kPlayers] = {};
    if (any_nagashi) {
        nagashi_payments(state, rewards);
    } else {
        noten_payments(tenpai, rewards);
    }
    for (int player = 0; player < kPlayers; ++player) {
        state.rewards[player] = static_cast<float>(rewards[player]);
        state.round.score[player] = static_cast<i32>(
            static_cast<float>(state.round.score[player]) + static_cast<float>(rewards[player])
        );
    }
    clear_all_action_rows(state.players);
    for (int player = 0; player < kPlayers; ++player) {
        state.players.legal_action_mask[player][kActionDummy] = 1;
    }
    state.round.terminated_round = 1;
    state.round.draw_next = 0;
    sync_env_mask(state);
}

// Passes.

MAHCU_HD inline void pass(State& state, const RuleConfig& config) {
    const int current = state.current_player;
    const bool can_robbing_kan = state.round.kan_declared != 0;
    const bool was_ron = state.players.legal_action_mask[current][kActionRon] != 0;
    if (was_ron) {
        state.players.furiten_by_pass[current] = 1;
    }

    u8 open_mask[kMaxActions] = {};
    claims_open_to(state.players.legal_action_mask[0], current, open_mask);
    for (int action_index = 0; action_index < kMaxActions; ++action_index) {
        state.players.legal_action_mask[current][action_index] =
            state.players.legal_action_mask[current][action_index] && !open_mask[action_index];
    }

    u8 post_ron[kPlayers * kMaxActions] = {};
    for (int player = 0; player < kPlayers; ++player) {
        post_ron[player * kMaxActions + kActionRon] =
            state.players.legal_action_mask[player][kActionRon];
    }
    int next_ron = 0;
    bool can_any_ron = false;
    next_ron_player(post_ron, state.round.last_player, next_ron, can_any_ron);
    bool is_post_ron = false;
    for (int player = 0; player < kPlayers; ++player) {
        is_post_ron = is_post_ron || state.pending_winners[player] != 0;
    }

    int next_meld = 0;
    bool can_any_meld = false;
    next_meld_player(
        state.players.legal_action_mask[0],
        state.round.last_player,
        next_meld,
        can_any_meld
    );
    const bool no_meld = !can_any_meld;
    const bool abortive_normal = live_wall_is_empty(state);

    // The post-ron state is only built when a pending ron will actually be
    // continued; the ordinary pass path would otherwise run settle_ron on data
    // that is immediately discarded. Every value needed by the branches is
    // computed above, so the pass transition can mutate the state in place
    // instead of carrying a 2.2 KiB local copy through the hot path.
    if (is_post_ron) {
        if (config.allow_double_ron && can_any_ron) {
            state.current_player = static_cast<i8>(next_ron);
            state.players.legal_action_mask[next_ron][kActionPass] = 1;
            state.round.draw_next = 0;
            sync_env_mask(state);
        } else {
            settle_ron(state);
        }
    } else if (no_meld) {
        const int next_player =
            can_robbing_kan ? state.round.last_player : next_seat(state.round.last_player);
        // When a Kokushi Ankan Chankan window passes with no Ron, restore the closed kan's
        // immediate kan-dora/uradora flip and last_deck_ix shift that kan() rolled back during
        // the Chankan window (matching RiichiEnv v0.4.12 _resolve_kan and yaku_lookahead).
        if (can_robbing_kan && config.enable_kokushi_ankan_chankan &&
            state.round.last_player >= 0 && state.round.target >= 0) {
            const int kan_maker = jax_idx_read(state.round.last_player, kPlayers);
            const int kan_type = to_tile_type(state.round.target);
            const int mcnt = clamp_int(state.players.meld_counts[kan_maker], 0, kMaxMelds);
            bool was_closed_kan = false;
            for (int slot = 0; slot < mcnt; ++slot) {
                const u16 meld = state.players.melds[kan_maker][slot];
                if (meld_is_closed_kan(meld) && meld_target_type(meld) == kan_type) {
                    was_closed_kan = true;
                    break;
                }
            }
            if (was_closed_kan) {
                reveal_pending_kan_dora(state, config);
                turn_over_kan_dora(state, config);
                state.round.last_deck_ix = static_cast<i8>(state.round.last_deck_ix + 1);
            }
        }
        state.current_player = static_cast<i8>(next_player);
        state.round.target = -1;
        state.round.draw_next = can_robbing_kan ? 0 : 1;
        state.round.is_abortive_draw_normal = abortive_normal ? 1 : 0;
        sync_env_mask(state);
    } else {
        state.current_player = static_cast<i8>(next_meld);
        state.players.legal_action_mask[next_meld][kActionPass] = 1;
        sync_env_mask(state);
    }

    const bool four_kan_draw =
        config.enable_special_abortive_draw && !can_robbing_kan && is_four_kan_draw(state);
    if (four_kan_draw && !is_post_ron && no_meld) {
        accept_riichi(state, config);
        trigger_special_abortive_draw(state);
    }
}

// Game flow.

MAHCU_HD inline void advance_to_next_decision(
    State& state,
    const Tables& tables,
    const RuleConfig& config
);

MAHCU_HD inline void advance_to_next_decision(
    State& state,
    const Tables& tables,
    const RuleConfig& config
) {
    if (state.round.draw_next && !state.round.is_abortive_draw_normal) {
        draw(state, tables, config);
    }
    if (state.round.kan_declared && !state.round.is_abortive_draw_normal) {
        bool any_ron = false;
        for (int player = 0; player < kPlayers; ++player) {
            any_ron = any_ron || state.players.legal_action_mask[player][kActionRon] != 0;
        }
        if (!any_ron) {
            draw_rinshan(state, tables, config);
        }
    }
    if (state.round.is_abortive_draw_normal && state.round.dummy_count == 0 && !state.terminated) {
        abortive_draw_normal(state, config);
    }
    u8 open_mask[kMaxActions] = {};
    claims_open_to(state.players.legal_action_mask[0], state.current_player, open_mask);
    for (int action_index = 0; action_index < kMaxActions; ++action_index) {
        state.legal_action_mask[action_index] = open_mask[action_index];
    }
}

template <bool kLazyYaku = false>
MAHCU_HD inline void apply_action(
    State& state,
    int action,
    const Tables& tables,
    const PreparedRound& next_round,
    const RuleConfig& config
) {
    append_action_history(state, action);
    switch (action_kind(action)) {
        case ActionKind::kDiscard:
            discard<kLazyYaku>(state, tables, action, config);
            break;
        case ActionKind::kKan:
            kan<kLazyYaku>(state, action, tables, config);
            break;
        case ActionKind::kRiichi:
            riichi(state, tables);
            break;
        case ActionKind::kRon:
            ron(state, config);
            break;
        case ActionKind::kTsumo:
            tsumo(state, config);
            break;
        case ActionKind::kPon:
            pon(state, action, tables, config);
            break;
        case ActionKind::kChi:
            chi(state, action, tables, config);
            break;
        case ActionKind::kPass:
            pass(state, config);
            break;
        case ActionKind::kKyuushu:
            special_next_round<kLazyYaku>(tables, state, next_round, config);
            break;
        case ActionKind::kDummy:
            break;
    }
    advance_to_next_decision(state, tables, config);
}

}  // namespace mahcu
