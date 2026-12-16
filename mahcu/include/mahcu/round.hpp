// Round setup: wall preparation, dealing, carry-over and game-end decisions.
#pragma once

#include "mahcu/common.hpp"
#include "mahcu/evaluate.hpp"
#include "mahcu/hand.hpp"
#include "mahcu/mask.hpp"
#include "mahcu/state.hpp"
#include "mahcu/tables.hpp"
#include "mahcu/wall.hpp"

namespace mahcu {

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
MAHCU_HD MAHCU_HD inline void prepare_round_assets_from_faces(
    const Tables& tables,
    const RuleConfig& config,
    const i8* faces,
    PreparedRound& prepared
) {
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

MAHCU_HD inline void prepare_round_assets(
    const Tables& tables,
    const RuleConfig& config,
    const u8* physical_ids,
    PreparedRound& prepared
) {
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

MAHCU_HD inline void set_hand34(PlayerState& players, int player) {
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

MAHCU_HD inline void set_player_hand(PlayerState& players, int player, const i8* hand_with_red) {
    for (int face = 0; face < kTileTypesWithRed; ++face) {
        players.hand_with_red[player][face] = hand_with_red[face];
    }
    set_hand34(players, player);
}

MAHCU_HD inline void set_player_hand_from_34(PlayerState& players, int player, const i8* hand34) {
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

MAHCU_HD inline bool will_dealer_continue(const State& state) {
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

MAHCU_HD inline bool is_game_end(
    const State& state,
    bool dealer_continues,
    const RuleConfig& config = RuleConfig{}
) {
    const RoundState& round = state.round;
    const bool final_round = round.round >= round.round_limit;
    const bool last_extra_round = round.round >= round.round_limit + kSuddenDeathRounds;

    int order[kPlayers];
    rank_order(round, order);
    const bool deal_passes =
        !dealer_continues || (config.enable_agariyame && order[0] == round.dealer);

    bool any_negative = false;
    i32 best_score = round.score[0];
    for (int player = 0; player < kPlayers; ++player) {
        any_negative = any_negative || round.score[player] < 0;
        best_score = round.score[player] > best_score ? round.score[player] : best_score;
    }
    const bool tobi_end = config.enable_tobi && any_negative;
    const bool west_end = config.enable_west_round
        ? ((last_extra_round && !dealer_continues) ||
           (final_round && deal_passes && best_score >= kTargetScore))
        : (final_round && deal_passes);
    return tobi_end || west_end;
}

// In-place carry-over. The old state fields needed for the next round are
// copied into small local arrays, then reset_state clears the 2.2 KiB state.
// This avoids a full State local and copy on every round transition.
MAHCU_HD inline void carry_over_in_place(State& state, bool dealer_continues) {
    const int dealer = state.round.dealer;
    const int next_dealer = dealer_continues ? dealer : next_seat(dealer);
    bool any_won = false;
    for (int player = 0; player < kPlayers; ++player) {
        any_won = any_won || state.players.has_won[player] != 0;
    }
    i8 init_wind[kPlayers];
    i32 order_points[kPlayers];
    i32 score[kPlayers];
    for (int player = 0; player < kPlayers; ++player) {
        init_wind[player] = state.round.init_wind[player];
        order_points[player] = state.round.order_points[player];
        score[player] = state.round.score[player];
    }
    const i8 round = state.round.round;
    const i8 round_limit = state.round.round_limit;
    const i32 honba = state.round.honba;
    const i8 kyotaku = state.round.kyotaku;
    const u8 per_seat_queues = state.round.per_seat_queues;

    reset_state(state);
    state.current_player = static_cast<i8>(next_dealer);
    state.round.dealer = static_cast<i8>(next_dealer);
    for (int player = 0; player < kPlayers; ++player) {
        state.round.seat_wind[player] =
            static_cast<i8>((player - next_dealer + kPlayers) % kPlayers);
        state.round.init_wind[player] = init_wind[player];
        state.round.order_points[player] = order_points[player];
        state.round.score[player] = score[player];
    }
    state.round.round = dealer_continues ? round : static_cast<i8>(round + 1);
    state.round.round_limit = round_limit;
    state.round.honba = (!any_won || dealer_continues) ? honba + 1 : 0;
    state.round.kyotaku = kyotaku;
    state.round.per_seat_queues = per_seat_queues;
}

// Port of _init_for_next_round_from_prepared. The dealer has already been put
// in current_player by carry_over.
template <bool kLazyYaku = false>
MAHCU_HD inline void init_round_from_prepared(
    const Tables& tables,
    State& state,
    const PreparedRound& prepared,
    const RuleConfig& config
) {
    state.round.last_player = -1;
    for (int index = 0; index < kPhysicalTiles; ++index) {
        state.round.deck[index] = prepared.deck[index];
    }
    for (int player = 0; player < kPlayers; ++player) {
        state.round.seat_draw_cnt[player] = 0U;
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
    // tile that is about to be added. Mutate that field directly: it is set to
    // the same tile later, so a full 2.2 KiB State copy is unnecessary.
    state.round.last_draw = static_cast<i8>(new_tile);
    YakuValue judged{false, 0, 1};
    if (!kLazyYaku || prepared.can_win[current][new_type] != 0) {
        i8 dora_state[2][kTileTypes] = {};
        dora_rows(config, state.round.dora_indicators, state.round.ura_dora_indicators, dora_state);
        judged = judge_hand(tables, state, config, current, false, new_tile, dora_state[0]);
    }

    i8 hand_with_red[kTileTypesWithRed];
    for (int face = 0; face < kTileTypesWithRed; ++face) {
        hand_with_red[face] = state.players.hand_with_red[current][face];
    }
    hand_add37(hand_with_red, new_tile);

    // The mask is built before next_deck_ix advances, matching MahJax, and
    // sees can_win but not the fresh has_yaku columns. can_win was populated
    // from the prepared round above, so the state can be read directly.
    u8 mask[kMaxActions] = {};
    mask_after_draw(tables, state, hand_with_red, current, new_tile, config, -1, mask);

    state.players.has_yaku[current][kWinCurrentTile] =
        prepared.can_win[current][new_type] != 0 ? 1 : 0;
    state.players.fan[current][kWinCurrentTile] = judged.fu == 0 ? judged.fan : 0;
    state.players.fu[current][kWinCurrentTile] = 0;
    state.round.next_deck_ix = next_index;
    if (state.round.per_seat_queues != 0U) {
        state.round.deck[kFirstDrawIndex] = static_cast<i8>(kDrawnDeckSentinel);
        state.round.seat_draw_cnt[current] = 1U;
    }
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
template <bool kLazyYaku = false>
MAHCU_HD inline bool start_next_round_or_end_game(
    const Tables& tables,
    State& state,
    const PreparedRound& prepared,
    const RuleConfig& config
) {
    i32 final[kPlayers];
    final_score(state.round, final);
    const bool dealer_continues = will_dealer_continue(state);
    const bool game_end = is_game_end(state, dealer_continues, config);

    if (game_end) {
        i32 old_score[kPlayers];
        for (int player = 0; player < kPlayers; ++player) {
            old_score[player] = state.round.score[player];
            state.round.score[player] = final[player];
            state.rewards[player] = static_cast<float>(
                static_cast<double>(state.rewards[player]) +
                static_cast<double>(final[player] - old_score[player])
            );
        }
        state.terminated = 1;
        return true;
    }

    float old_rewards[kPlayers];
    for (int player = 0; player < kPlayers; ++player) {
        old_rewards[player] = state.rewards[player];
    }
    const i32 old_step_count = state.step_count;
    carry_over_in_place(state, dealer_continues);
    init_round_from_prepared<kLazyYaku>(tables, state, prepared, config);
    state.current_player = state.round.dealer;
    for (int player = 0; player < kPlayers; ++player) {
        state.rewards[player] = old_rewards[player];
    }
    state.step_count = old_step_count;
    return false;
}

// Nine terminals (and the other special abortive draws, when played as
// KYUUSHU) redeal at once with the dealer continuing and one more honba.
template <bool kLazyYaku = false>
MAHCU_HD inline void special_next_round(
    const Tables& tables,
    State& state,
    const PreparedRound& prepared,
    const RuleConfig& config
) {
    carry_over_in_place(state, true);
    init_round_from_prepared<kLazyYaku>(tables, state, prepared, config);
}

}  // namespace mahcu
