#pragma once

namespace mahcu {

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

}  // namespace mahcu
