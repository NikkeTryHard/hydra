// Round setup: wall preparation, dealing, carry-over and game-end decisions.
#pragma once

#include "h3sim/common.hpp"
#include "h3sim/evaluate.hpp"
#include "h3sim/hand.hpp"
#include "h3sim/mask.hpp"
#include "h3sim/state.hpp"
#include "h3sim/tables.hpp"

namespace h3sim {

// The next round's wall and the values derived from it. MahJax calls this
// "prepared assets": producing it consumes a random key, and it is only used
// when the current step actually ends the round.
struct PreparedRound {
    i8 deck[kPhysicalTiles] = {};
    i8 dora_indicators[kMaxDoraIndicators] = {};
    i8 ura_dora_indicators[kMaxDoraIndicators] = {};
    i8 hands[kPlayers][kTileTypesWithRed] = {};
    bool can_win[kPlayers][kTileTypes] = {};
};

// Turn a shuffled wall of physical ids (0..135) into faces, then deal. The
// caller supplies the permutation; this keeps the rule engine independent of
// the random number generator.
H3SIM_HD H3SIM_HD inline void prepare_round_assets_from_faces(const Tables &tables,
                                                              const RuleConfig &config,
                                                              const i8 *faces,
                                                              PreparedRound &prepared) {
    for (int index = 0; index < kPhysicalTiles; ++index) {
        int tile = faces[index];
        if (!config.use_red_fives) {
            tile = to_tile_type(tile);
        }
        prepared.deck[index] = static_cast<i8>(tile);
    }
    for (int index = 0; index < kMaxDoraIndicators; ++index) {
        prepared.dora_indicators[index] = -1;
        prepared.ura_dora_indicators[index] = -1;
    }
    prepared.dora_indicators[0] = prepared.deck[kFirstDoraIndicatorIndex];
    if (config.enable_ura_dora) {
        prepared.ura_dora_indicators[0] = prepared.deck[kFirstDoraIndicatorIndex - 1];
    }
    for (int player = 0; player < kPlayers; ++player) {
        for (int face = 0; face < kTileTypesWithRed; ++face) {
            prepared.hands[player][face] = 0;
        }
    }
    const int deal_start = kPhysicalTiles - kInitialHandTiles * kPlayers;
    for (int player = 0; player < kPlayers; ++player) {
        for (int tile = 0; tile < kInitialHandTiles; ++tile) {
            const int face = prepared.deck[deal_start + player * kInitialHandTiles + tile];
            prepared.hands[player][face] = static_cast<i8>(prepared.hands[player][face] + 1);
        }
        hand_can_win_all(tables, prepared.hands[player], prepared.can_win[player]);
    }
}

H3SIM_HD inline void prepare_round_assets(const Tables &tables, const RuleConfig &config,
                                          const u8 *physical_ids, PreparedRound &prepared) {
    for (int index = 0; index < kPhysicalTiles; ++index) {
        int tile = tile_from_id(physical_ids[index]);
        if (!config.use_red_fives) {
            tile = to_tile_type(tile);
        }
        prepared.deck[index] = static_cast<i8>(tile);
    }
    for (int index = 0; index < kMaxDoraIndicators; ++index) {
        prepared.dora_indicators[index] = -1;
        prepared.ura_dora_indicators[index] = -1;
    }
    prepared.dora_indicators[0] = prepared.deck[kFirstDoraIndicatorIndex];
    if (config.enable_ura_dora) {
        prepared.ura_dora_indicators[0] = prepared.deck[kFirstDoraIndicatorIndex - 1];
    }

    for (int player = 0; player < kPlayers; ++player) {
        for (int face = 0; face < kTileTypesWithRed; ++face) {
            prepared.hands[player][face] = 0;
        }
    }
    const int deal_start = kPhysicalTiles - kInitialHandTiles * kPlayers;
    for (int player = 0; player < kPlayers; ++player) {
        for (int tile = 0; tile < kInitialHandTiles; ++tile) {
            const int face = prepared.deck[deal_start + player * kInitialHandTiles + tile];
            prepared.hands[player][face] = static_cast<i8>(prepared.hands[player][face] + 1);
        }
        hand_can_win_all(tables, prepared.hands[player], prepared.can_win[player]);
    }
}

H3SIM_HD inline void set_hand34(PlayerState &players, int player) {
    for (int type = 0; type < kTileTypes; ++type) {
        players.hand[player][type] = players.hand_with_red[player][type];
    }
    players.hand[player][4] =
            static_cast<i8>(players.hand[player][4] + players.hand_with_red[player][34]);
    players.hand[player][13] =
            static_cast<i8>(players.hand[player][13] + players.hand_with_red[player][35]);
    players.hand[player][22] =
            static_cast<i8>(players.hand[player][22] + players.hand_with_red[player][36]);
}

H3SIM_HD inline void set_player_hand(PlayerState &players, int player, const i8 *hand_with_red) {
    for (int face = 0; face < kTileTypesWithRed; ++face) {
        players.hand_with_red[player][face] = hand_with_red[face];
    }
    set_hand34(players, player);
}

H3SIM_HD inline void set_player_hand_from_34(PlayerState &players, int player, const i8 *hand34) {
    for (int type = 0; type < kTileTypes; ++type) {
        players.hand[player][type] = hand34[type];
    }
    for (int type = 0; type < kTileTypes; ++type) {
        players.hand_with_red[player][type] = hand34[type];
    }
    players.hand_with_red[player][34] = 0;
    players.hand_with_red[player][35] = 0;
    players.hand_with_red[player][36] = 0;
}

H3SIM_HD inline bool will_dealer_continue(const State &state) {
    const int dealer = state.round.dealer;
    bool any_won = false;
    for (int player = 0; player < kPlayers; ++player) {
        any_won = any_won || state.players.has_won[player] != 0;
    }
    const bool dealer_won = state.players.has_won[dealer] != 0;
    const bool other_won = any_won && !dealer_won;

    bool dealer_tenpai = false;
    for (int type = 0; type < kTileTypes; ++type) {
        dealer_tenpai = dealer_tenpai || state.players.can_win[dealer][type] != 0;
    }
    return (dealer_tenpai && !other_won) || dealer_won;
}

H3SIM_HD inline bool is_game_end(const State &state, bool dealer_continues) {
    const RoundState &round = state.round;
    const bool final_round = round.round >= round.round_limit;
    const bool last_extra_round = round.round >= round.round_limit + kSuddenDeathRounds;

    int order[kPlayers];
    rank_order(round, order);
    const bool deal_passes = !dealer_continues || order[0] == round.dealer;

    bool any_negative = false;
    i32 best_score = round.score[0];
    for (int player = 0; player < kPlayers; ++player) {
        any_negative = any_negative || round.score[player] < 0;
        best_score = round.score[player] > best_score ? round.score[player] : best_score;
    }
    return any_negative || (last_extra_round && !dealer_continues) ||
           (final_round && deal_passes && best_score >= kTargetScore);
}

// The fresh state the next round is dealt into. Only the listed fields carry
// over; everything else reverts to MahJax's dataclass defaults.
H3SIM_HD inline State carry_over(const State &state, bool dealer_continues) {
    State next;
    reset_state(next);
    const int dealer = state.round.dealer;
    const int next_dealer = dealer_continues ? dealer : next_seat(dealer);
    bool any_won = false;
    for (int player = 0; player < kPlayers; ++player) {
        any_won = any_won || state.players.has_won[player] != 0;
    }
    next.current_player = static_cast<i8>(next_dealer);
    next.round.dealer = static_cast<i8>(next_dealer);
    for (int player = 0; player < kPlayers; ++player) {
        next.round.seat_wind[player] =
                static_cast<i8>((player - next_dealer + kPlayers) % kPlayers);
        next.round.init_wind[player] = state.round.init_wind[player];
        next.round.order_points[player] = state.round.order_points[player];
        next.round.score[player] = state.round.score[player];
    }
    next.round.round =
            dealer_continues ? state.round.round : static_cast<i8>(state.round.round + 1);
    next.round.round_limit = state.round.round_limit;
    next.round.honba = (!any_won || dealer_continues) ? state.round.honba + 1 : 0;
    next.round.kyotaku = state.round.kyotaku;
    return next;
}

// Port of _init_for_next_round_from_prepared. The dealer has already been put
// in current_player by carry_over.
H3SIM_HD inline void init_round_from_prepared(const Tables &tables, State &state,
                                              const PreparedRound &prepared,
                                              const RuleConfig &config) {
    state.round.last_player = -1;
    for (int index = 0; index < kPhysicalTiles; ++index) {
        state.round.deck[index] = prepared.deck[index];
    }
    for (int index = 0; index < kMaxDoraIndicators; ++index) {
        state.round.dora_indicators[index] = prepared.dora_indicators[index];
        state.round.ura_dora_indicators[index] = prepared.ura_dora_indicators[index];
    }
    for (int player = 0; player < kPlayers; ++player) {
        set_player_hand(state.players, player, prepared.hands[player]);
        for (int type = 0; type < kTileTypes; ++type) {
            state.players.can_win[player][type] = prepared.can_win[player][type];
        }
    }

    const int current = state.current_player;
    const int new_tile = state.round.deck[state.round.next_deck_ix];
    const int new_type = to_tile_type(new_tile);
    const int next_index = state.round.next_deck_ix - 1;

    // The judge is called on the 13-tile hand with last_draw pointing at the
    // tile that is about to be added.
    State eval_state = state;
    eval_state.round.last_draw = static_cast<i8>(new_tile);
    i32 dora_state[2][kTileTypes] = {};
    dora_rows(config, eval_state.round.dora_indicators, eval_state.round.ura_dora_indicators,
              dora_state);
    const YakuValue judged =
            judge_hand(tables, eval_state, config, current, false, new_tile, dora_state[0]);

    i8 hand_with_red[kTileTypesWithRed];
    for (int face = 0; face < kTileTypesWithRed; ++face) {
        hand_with_red[face] = state.players.hand_with_red[current][face];
    }
    hand_add37(hand_with_red, new_tile);

    // The mask is built before next_deck_ix advances, matching MahJax, and
    // sees can_win but not the fresh has_yaku columns.
    State mask_state = state;
    mask_state.players.can_win[current][new_type] = prepared.can_win[current][new_type];
    u8 mask[kMaxActions] = {};
    mask_after_draw(tables, mask_state, hand_with_red, current, new_tile, config, -1, mask);

    state.players.has_yaku[current][kWinCurrentTile] =
            prepared.can_win[current][new_type] != 0 ? 1 : 0;
    state.players.fan[current][kWinCurrentTile] = judged.fu == 0 ? judged.fan : 0;
    state.players.fu[current][kWinCurrentTile] = 0;
    state.round.next_deck_ix = next_index;
    state.round.last_draw = static_cast<i8>(new_tile);
    state.round.target = -1;
    state.round.draw_next = 0;
    state.round.kan_declared = 0;
    state.round.can_after_kan = 0;
    for (int player = 0; player < kPlayers; ++player) {
        for (int action = 0; action < kMaxActions; ++action) {
            state.players.legal_action_mask[player][action] = 0;
        }
    }
    for (int action = 0; action < kMaxActions; ++action) {
        state.players.legal_action_mask[current][action] = mask[action];
        state.legal_action_mask[action] = mask[action];
    }
    set_player_hand(state.players, current, hand_with_red);
}

// Game-end transition shared by env.step and the special abortive draw path.
// Returns true when the game terminated.
H3SIM_HD inline bool start_next_round_or_end_game(const Tables &tables, State &state,
                                                  const PreparedRound &prepared,
                                                  const RuleConfig &config) {
    i32 final[kPlayers];
    final_score(state.round, final);
    const bool dealer_continues = will_dealer_continue(state);
    const bool game_end = is_game_end(state, dealer_continues);

    if (game_end) {
        i32 old_score[kPlayers];
        for (int player = 0; player < kPlayers; ++player) {
            old_score[player] = state.round.score[player];
            state.round.score[player] = final[player];
            state.rewards[player] =
                    static_cast<float>(static_cast<double>(state.rewards[player]) +
                                       static_cast<double>(final[player] - old_score[player]));
        }
        state.terminated = 1;
        return true;
    }

    State next = carry_over(state, dealer_continues);
    init_round_from_prepared(tables, next, prepared, config);
    next.current_player = next.round.dealer;
    for (int player = 0; player < kPlayers; ++player) {
        next.rewards[player] = state.rewards[player];
    }
    next.step_count = state.step_count;
    state = next;
    return false;
}

// Nine terminals (and the other special abortive draws, when played as
// KYUUSHU) redeal at once with the dealer continuing and one more honba.
H3SIM_HD inline void special_next_round(const Tables &tables, State &state,
                                        const PreparedRound &prepared, const RuleConfig &config) {
    State next = carry_over(state, true);
    init_round_from_prepared(tables, next, prepared, config);
    state = next;
}

} // namespace h3sim
