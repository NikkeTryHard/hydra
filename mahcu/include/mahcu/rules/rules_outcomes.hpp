#pragma once

namespace mahcu {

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
