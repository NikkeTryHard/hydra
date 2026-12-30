#pragma once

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

}  // namespace mahcu
