// Game state, laid out to match MahJax's EnvState field for field.
//
// Field names follow the JAX state so a parity test can compare arrays without
// a translation table. Counts are signed bytes exactly as upstream, because
// some rules intentionally observe the same wrapping (kyotaku, n_kan, dora
// counters). Everything here is plain aggregate data: the CUDA kernel keeps one
// instance per game in device memory and the host reference uses the same type.
#pragma once

#include <cstring>
#include <type_traits>

#include "mahcu/action.hpp"
#include "mahcu/common.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/river.hpp"

namespace mahcu {

// Columns of the cached has_yaku/fan/fu look-ahead: the tile now on offer and
// the tile the next draw will bring.
inline constexpr int kWinCurrentTile = 0;
inline constexpr int kWinNextDraw = 1;

struct PlayerState {
    i8 hand[kPlayers][kTileTypes] = {};
    i8 hand_with_red[kPlayers][kTileTypesWithRed] = {};
    i8 hand_ids[kPlayers][kMaxHandTiles] = {};
    u8 legal_action_mask[kPlayers][kMaxActions] = {};
    bool can_win[kPlayers][kTileTypes] = {};
    bool has_yaku[kPlayers][2] = {};
    i32 fan[kPlayers][2] = {};
    i32 fu[kPlayers][2] = {};
    u16 melds[kPlayers][kMaxMelds] = {};
    i8 meld_counts[kPlayers] = {};
    u16 river[kPlayers][kMaxRiverTiles] = {};
    i8 discard_counts[kPlayers] = {};
    bool riichi[kPlayers] = {};
    bool riichi_declared[kPlayers] = {};
    bool double_riichi[kPlayers] = {};
    bool ippatsu[kPlayers] = {};
    bool furiten_by_discard[kPlayers] = {};
    bool furiten_by_pass[kPlayers] = {};
    bool is_hand_concealed[kPlayers] = {};
    u8 pon[kPlayers][kTileTypes] = {};
    bool has_won[kPlayers] = {};
    i8 n_kan[kPlayers] = {};
    bool has_nagashi_mangan[kPlayers] = {};
};

struct RoundState {
    i8 action_history[3][kActionHistoryLength] = {};
    i32 round_step = 0;
    bool history_overflow = false;
    i8 round = 0;
    i8 round_limit = 7;
    bool terminated_round = false;
    i32 honba = 0;
    i8 kyotaku = 0;
    i8 init_wind[kPlayers] = {};
    i8 seat_wind[kPlayers] = {};
    i8 dealer = 0;
    i32 order_points[kPlayers] = {};
    i32 score[kPlayers] = {};
    i8 deck[kPhysicalTiles] = {};
    i32 next_deck_ix = kFirstDrawIndex;
    i8 last_deck_ix = kDeadWallTiles;
    bool draw_next = false;
    i8 last_draw = -1;
    i8 last_player = -1;
    i8 dora_indicators[kMaxDoraIndicators] = {};
    i8 ura_dora_indicators[kMaxDoraIndicators] = {};
    bool is_abortive_draw_normal = false;
    i8 dummy_count = 0;
    bool is_haitei = false;
    i8 target = -1;
    i8 n_kan_doras = 0;
    bool kan_declared = false;
    bool can_after_kan = false;
    bool can_robbing_kan = false;
    u8 seat_draw_cnt[kPlayers] = {};
    u8 per_seat_queues = 0;
};

struct State {
    i8 current_player = 0;
    u8 legal_action_mask[kMaxActions] = {};
    PlayerState players{};
    RoundState round{};
    i32 step_count = 0;
    float rewards[kPlayers] = {};
    float pending_rewards[kPlayers] = {};
    bool pending_winners[kPlayers] = {};
    bool terminated = false;
    bool truncated = false;
};

// The values MahJax's dataclass defaults give a freshly constructed state.
// _carry_over relies on them: every field it does not copy must revert here.
MAHCU_HD inline void reset_state(State& state) {
    // Assigning State{} would build a 2,256-byte stack temporary before copying
    // it back. A plain zero fill plus the three nonzero default initializers is
    // bit-for-bit identical and never puts the state in registers or local
    // memory. Every other field in State, PlayerState, and RoundState defaults
    // to 0; round_limit, next_deck_ix, and last_deck_ix are restored at the
    // bottom.
    static_assert(
        std::is_trivially_copyable_v<PlayerState>,
        "PlayerState must be trivially copyable"
    );
    static_assert(
        std::is_trivially_copyable_v<RoundState>,
        "RoundState must be trivially copyable"
    );
    state.current_player = 0;
    std::memset(state.legal_action_mask, 0, sizeof(state.legal_action_mask));
    std::memset(static_cast<void*>(&state.players), 0, sizeof(state.players));
    std::memset(static_cast<void*>(&state.round), 0, sizeof(state.round));
    state.step_count = 0;
    for (int player = 0; player < kPlayers; ++player) {
        state.rewards[player] = 0.0F;
        state.pending_rewards[player] = 0.0F;
        state.pending_winners[player] = false;
    }
    state.terminated = false;
    state.truncated = false;
    state.round.last_draw = -1;
    state.round.last_player = -1;
    state.round.target = -1;

    for (int player = 0; player < kPlayers; ++player) {
        for (int slot = 0; slot < kMaxMelds; ++slot) {
            state.players.melds[player][slot] = kEmptyMeld;
        }
        for (int slot = 0; slot < kMaxRiverTiles; ++slot) {
            state.players.river[player][slot] = kEmptyRiver;
        }
        for (int tile = 0; tile < kMaxHandTiles; ++tile) {
            state.players.hand_ids[player][tile] = -1;
        }
        state.players.is_hand_concealed[player] = 1;
        state.players.has_nagashi_mangan[player] = 1;
        state.round.init_wind[player] = static_cast<i8>(player);
        state.round.seat_wind[player] = static_cast<i8>(player);
        state.round.score[player] = kStartingScore;
    }
    for (int index = 0; index < 3; ++index) {
        for (int step = 0; step < kActionHistoryLength; ++step) {
            state.round.action_history[index][step] = -1;
        }
    }
    for (int index = 0; index < kMaxDoraIndicators; ++index) {
        state.round.dora_indicators[index] = -1;
        state.round.ura_dora_indicators[index] = -1;
    }
    state.round.round_limit = 7;
    state.round.next_deck_ix = kFirstDrawIndex;
    state.round.last_deck_ix = kDeadWallTiles;
}

MAHCU_HD inline bool is_furiten(const PlayerState& players, int player) {
    return players.furiten_by_discard[player] != 0 || players.furiten_by_pass[player] != 0;
}

MAHCU_HD inline bool kan_limit_reached(const State& state) {
    int total = 0;
    for (int player = 0; player < kPlayers; ++player) {
        total += state.players.n_kan[player];
    }
    return total >= kMaxKansPerRound;
}

MAHCU_HD inline bool live_wall_is_empty(const State& state) {
    return state.round.next_deck_ix < state.round.last_deck_ix;
}

MAHCU_HD inline bool is_four_kan_draw(const State& state) {
    if (!kan_limit_reached(state)) {
        return false;
    }
    int players_with_kans = 0;
    for (int player = 0; player < kPlayers; ++player) {
        players_with_kans += state.players.n_kan[player] > 0 ? 1 : 0;
    }
    return players_with_kans >= 2;
}

MAHCU_HD inline int next_seat(int player) {
    return (player + 1) % kPlayers;
}

MAHCU_HD inline int seats_after(int player, int reference) {
    return (player - reference + kPlayers) % kPlayers;
}

// Rank order used at game end: score descending, ties by the wind the player
// started with. MahJax uses a stable lexsort of (init_wind, -score).
MAHCU_HD inline void rank_order(const RoundState& round, int* order) {
    for (int player = 0; player < kPlayers; ++player) {
        order[player] = player;
    }
    for (int i = 1; i < kPlayers; ++i) {
        const int key = order[i];
        int j = i - 1;
        while (j >= 0) {
            const int prior = order[j];
            const bool before = round.score[key] > round.score[prior] ||
                (round.score[key] == round.score[prior] &&
                 round.init_wind[key] < round.init_wind[prior]);
            if (!before) {
                break;
            }
            order[j + 1] = prior;
            --j;
        }
        order[j + 1] = key;
    }
}

// Raw score plus uma; the riichi sticks go to the top-ranked player.
MAHCU_HD inline void final_score(const RoundState& round, i32* out) {
    int order[kPlayers];
    rank_order(round, order);
    for (int player = 0; player < kPlayers; ++player) {
        out[player] = round.score[player];
    }
    for (int rank = 0; rank < kPlayers; ++rank) {
        out[order[rank]] += round.order_points[rank];
    }
    out[order[0]] += kRiichiBetScore * round.kyotaku;
}

}  // namespace mahcu
