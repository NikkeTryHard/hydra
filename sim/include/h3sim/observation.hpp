// Observation encoder: the seat-rotated dict MahJax exposes.
//
// This is the compatibility surface a policy consumes, so every field here is
// defined by the pinned encoder rather than by what looks convenient. The
// struct is plain data so the CUDA kernel can write it into a device buffer.
#pragma once

#include "h3sim/common.hpp"
#include "h3sim/hand.hpp"
#include "h3sim/mask.hpp"
#include "h3sim/meld.hpp"
#include "h3sim/river.hpp"
#include "h3sim/shanten.hpp"
#include "h3sim/state.hpp"
#include "h3sim/tables.hpp"

namespace h3sim {

struct Observation {
    i8 hand[kTileTypes] = {};
    u8 is_red[kTileTypes] = {};
    i8 last_draw = -1;
    i8 shanten_count = 0;
    i8 discard_shanten[kTileTypes][3] = {};
    u8 can_win[kTileTypes] = {};
    i8 discard_can_win[kTileTypes][kTileTypes] = {};
    u8 furiten = 0;
    u8 is_discard_node = 0;
    i8 melds[3][kPlayers][kMaxMelds] = {};
    i8 action_history[3][kActionHistoryLength] = {};
    i32 scores[kPlayers] = {};
    i8 round = 0;
    i8 round_limit = 0;
    i32 honba = 0;
    i8 kyotaku = 0;
    i8 prevalent_wind = 0;
    i8 seat_wind = 0;
    i8 dora_indicators[kMaxDoraIndicators] = {};
    u8 ippatsu[kPlayers] = {};
    u8 riichi[kPlayers] = {};
    u8 is_hand_concealed[kPlayers] = {};
    i32 wall_remaining = 0;
    i8 tiles_seen[kTileTypes] = {};
    i8 target = -1;
    i8 last_player = -1;
};

// A 34-face count vector in the 37-face layout the hand helpers expect.
H3SIM_HD inline void counts34_to_hand37(const i32 *counts, i8 *hand37) {
    for (int face = 0; face < kTileTypesWithRed; ++face) {
        hand37[face] = 0;
    }
    for (int type = 0; type < kTileTypes; ++type) {
        hand37[type] = static_cast<i8>(counts[type]);
    }
}

H3SIM_HD inline void observe(const Tables &tables, const State &state, Observation &out) {
    out = Observation{};
    const int current = state.current_player;
    const int order[kPlayers] = {(current + 0) % kPlayers, (current + 1) % kPlayers,
                                 (current + 2) % kPlayers, (current + 3) % kPlayers};

    for (int type = 0; type < kTileTypes; ++type) {
        out.hand[type] = state.players.hand[current][type];
    }
    out.is_red[4] = state.players.hand_with_red[current][34] > 0 ? 1 : 0;
    out.is_red[13] = state.players.hand_with_red[current][35] > 0 ? 1 : 0;
    out.is_red[22] = state.players.hand_with_red[current][36] > 0 ? 1 : 0;

    const bool is_discard_node =
            !state.terminated && (mask_any(state.legal_action_mask, 0, kTileTypesWithRed - 1) ||
                                  state.legal_action_mask[kActionTsumogiri] != 0);
    out.is_discard_node = is_discard_node ? 1 : 0;

    const bool holds_draw =
            !state.terminated && (is_discard_node || state.legal_action_mask[kActionTsumo] != 0);
    out.last_draw = holds_draw ? state.round.last_draw : static_cast<i8>(-1);

    i32 counts[kTileTypes];
    hand_to_34(state.players.hand_with_red[current], counts);
    out.shanten_count = static_cast<i8>(shanten_number(tables, counts));
    shanten_detailed_discard(tables, state.players.hand_with_red[current],
                             &out.discard_shanten[0][0]);

    for (int type = 0; type < kTileTypes; ++type) {
        out.can_win[type] = state.players.can_win[current][type];
    }

    // Per-discard wait table: for each held face, which draws complete the
    // 13-tile hand left after discarding it.
    for (int type = 0; type < kTileTypes; ++type) {
        for (int wait = 0; wait < kTileTypes; ++wait) {
            out.discard_can_win[type][wait] = -1;
        }
        if (!is_discard_node || counts[type] == 0) {
            continue;
        }
        i32 after[kTileTypes];
        for (int face = 0; face < kTileTypes; ++face) {
            after[face] = clamp_int(counts[face] - (face == type ? 1 : 0), 0, 4);
        }
        i8 after37[kTileTypesWithRed];
        counts34_to_hand37(after, after37);
        bool waits[kTileTypes];
        hand_can_win_all(tables, after37, waits);
        for (int wait = 0; wait < kTileTypes; ++wait) {
            out.discard_can_win[type][wait] = waits[wait] ? 1 : 0;
        }
    }

    out.furiten = is_furiten(state.players, current) ? 1 : 0;

    for (int row = 0; row < kPlayers; ++row) {
        const int seat = order[row];
        for (int slot = 0; slot < kMaxMelds; ++slot) {
            const u16 meld = state.players.melds[seat][slot];
            out.melds[0][row][slot] = static_cast<i8>(meld_action(meld));
            out.melds[1][row][slot] = static_cast<i8>(meld_target_tile(meld));
            out.melds[2][row][slot] = static_cast<i8>(meld_src(meld));
        }
        out.scores[row] = state.round.score[seat];
        out.ippatsu[row] = state.players.ippatsu[seat];
        out.riichi[row] = state.players.riichi[seat];
        out.is_hand_concealed[row] = state.players.is_hand_concealed[seat];
    }

    for (int channel = 0; channel < 3; ++channel) {
        for (int step = 0; step < kActionHistoryLength; ++step) {
            out.action_history[channel][step] = state.round.action_history[channel][step];
        }
    }
    for (int step = 0; step < kActionHistoryLength; ++step) {
        const i8 player = state.round.action_history[0][step];
        if (player >= 0) {
            out.action_history[0][step] = static_cast<i8>((player - current + kPlayers) % kPlayers);
        }
    }

    out.round = state.round.round;
    out.round_limit = state.round.round_limit;
    out.honba = state.round.honba;
    out.kyotaku = state.round.kyotaku;
    out.prevalent_wind = static_cast<i8>(state.round.round / kPlayers);
    out.seat_wind = state.round.seat_wind[current];
    for (int index = 0; index < kMaxDoraIndicators; ++index) {
        out.dora_indicators[index] = state.round.dora_indicators[index];
    }
    out.wall_remaining = clamp_int(state.round.next_deck_ix - state.round.last_deck_ix + 1, 0, 70);

    i32 seen[kTileTypes];
    for (int type = 0; type < kTileTypes; ++type) {
        seen[type] = state.players.hand[current][type];
    }
    for (int row = 0; row < kPlayers; ++row) {
        const int seat = order[row];
        for (int slot = 0; slot < kMaxRiverTiles; ++slot) {
            const u16 entry = state.players.river[seat][slot];
            const int tile = river_tile(entry);
            if (tile >= 0 && !river_is_called_away(entry)) {
                seen[to_tile_type(tile)] += 1;
            }
        }
    }
    for (int seat = 0; seat < kPlayers; ++seat) {
        for (int slot = 0; slot < kMaxMelds; ++slot) {
            const u16 meld = state.players.melds[seat][slot];
            if (meld_is_empty(meld)) {
                continue;
            }
            const int target = meld_target_type(meld);
            if (meld_is_chi(meld)) {
                const int low = clamp_int(target - chi_index(meld_action(meld)), 0, 31);
                for (int offset = 0; offset < 3; ++offset) {
                    seen[low + offset] += 1;
                }
            } else {
                seen[target] += meld_is_kan(meld) ? 4 : 3;
            }
        }
    }
    for (int index = 0; index < kMaxDoraIndicators; ++index) {
        const int indicator = state.round.dora_indicators[index];
        if (indicator >= 0) {
            seen[to_tile_type(indicator)] += 1;
        }
    }
    for (int type = 0; type < kTileTypes; ++type) {
        out.tiles_seen[type] = static_cast<i8>(seen[type]);
    }

    out.target = state.round.target;
    out.last_player =
            state.round.last_player >= 0
                    ? static_cast<i8>((state.round.last_player - current + kPlayers) % kPlayers)
                    : static_cast<i8>(-1);
}

} // namespace h3sim
