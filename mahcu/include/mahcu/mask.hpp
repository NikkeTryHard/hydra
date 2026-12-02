// Legal-action masks and claim priority.
//
// The masks are the primary wire surface a policy sees, so this module mirrors
// MahJax's mask writers exactly: which faces are discardable after a draw,
// which calls are open to which seat, and how simultaneous claims queue.
#pragma once

#include "mahcu/action.hpp"
#include "mahcu/common.hpp"
#include "mahcu/hand.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/state.hpp"
#include "mahcu/tables.hpp"

namespace mahcu {

MAHCU_HD inline void clear_mask(u8 *mask) {
    for (int action = 0; action < kMaxActions; ++action) {
        mask[action] = 0;
    }
}

// Sets a face and, for fives, its red twin: kuikae forbids the whole face.
MAHCU_HD inline void set_tile_type_action(u8 *mask, int tile_type, u8 value) {
    mask[tile_type] = value;
    if (is_five_type(tile_type)) {
        mask[to_red(tile_type)] = value;
    }
}

MAHCU_HD inline bool is_uninterrupted_first_turn(const State &state, int next_deck_ix) {
    const int live_draws_made = kFirstDrawIndex - next_deck_ix;
    int meld_count = 0;
    for (int player = 0; player < kPlayers; ++player) {
        meld_count += state.players.meld_counts[player];
    }
    return live_draws_made <= kPlayers && meld_count == 0;
}

MAHCU_HD inline void mask_for_pon_open_kan(const i8 *hand37, int tile, bool cannot_kan, u8 *mask) {
    clear_mask(mask);
    mask[kActionPon] = hand_can_no_red_pon(hand37, tile) ? 1 : 0;
    mask[kActionPonRed] = hand_can_red_pon(hand37, tile) ? 1 : 0;
    mask[kActionOpenKan] = (hand_can_open_kan(hand37, tile) && !cannot_kan) ? 1 : 0;
}

MAHCU_HD inline void mask_after_draw(const Tables &tables, const State &state, const i8 *hand37,
                                     int player, int new_tile, const RuleConfig &config,
                                     int live_draws_left, u8 *mask) {
    clear_mask(mask);
    const int new_type = to_tile_type(new_tile);
    for (int face = 0; face < kTileTypesWithRed; ++face) {
        mask[face] = hand37[face] > 0 ? 1 : 0;
    }
    mask[new_tile] = hand37[new_tile] >= 2 ? 1 : 0;
    mask[kActionTsumogiri] = 1;

    const bool cannot_kan = kan_limit_reached(state);
    if (!state.round.is_haitei && !cannot_kan) {
        for (int type = 0; type < kTileTypes; ++type) {
            const bool can_kan =
                    hand_can_closed_kan(hand37, type) ||
                    (state.players.pon[player][type] > 0 && hand_can_added_kan(hand37, type));
            mask[kTileTypesWithRed + type] = can_kan ? 1 : 0;
        }
    }

    const int remaining = live_draws_left >= 0
                                  ? live_draws_left
                                  : state.round.next_deck_ix - state.round.last_deck_ix;
    const bool no_next_draw = remaining < kMinLiveDrawsForRiichi;
    const bool cannot_afford = state.round.score[player] < kRiichiBetScore;
    const bool can_riichi = !state.players.riichi[player] &&
                            state.players.is_hand_concealed[player] && !no_next_draw &&
                            !cannot_afford && hand_can_riichi(tables, hand37);
    mask[kActionRiichi] = can_riichi ? 1 : 0;

    const bool can_tsumo = state.players.can_win[player][new_type] != 0;
    const bool tsumo_yaku_ok = state.players.is_hand_concealed[player] ||
                               state.round.can_after_kan || state.round.is_haitei ||
                               state.players.has_yaku[player][kWinNextDraw];
    mask[kActionTsumo] = (can_tsumo && tsumo_yaku_ok) ? 1 : 0;

    const bool can_kyuushu = config.enable_special_abortive_draw && hand_can_kyuushu(hand37) &&
                             is_uninterrupted_first_turn(state, state.round.next_deck_ix - 1);
    mask[kActionKyuushu] = can_kyuushu ? 1 : 0;
}

MAHCU_HD inline void mask_after_draw_in_riichi(const Tables &tables, const State &state,
                                               const i8 *hand37, int player, int new_tile,
                                               u8 *mask) {
    clear_mask(mask);
    const int new_type = to_tile_type(new_tile);
    mask[kActionTsumogiri] = 1;
    bool original_can_win[kTileTypes];
    for (int type = 0; type < kTileTypes; ++type) {
        original_can_win[type] = state.players.can_win[player][type] != 0;
    }
    const bool can_closed_kan =
            hand_can_closed_kan_after_riichi(tables, hand37, new_type, original_can_win) &&
            !state.round.is_haitei && !kan_limit_reached(state);
    mask[kTileTypesWithRed + new_type] = can_closed_kan ? 1 : 0;
    mask[kActionTsumo] = state.players.can_win[player][new_type] != 0 ? 1 : 0;
}

MAHCU_HD inline void discard_tile_mask_after_chi(const i8 *hand_after_chi, int target, int action,
                                                 u8 *tile_mask37) {
    for (int face = 0; face < kTileTypesWithRed; ++face) {
        tile_mask37[face] = hand_after_chi[face] > 0 ? 1 : 0;
    }
    const int prohibitive = meld_prohibitive_tile_type_after_chi(action, target);
    if (prohibitive >= 0) {
        set_tile_type_action(tile_mask37, prohibitive, 0);
    }
    set_tile_type_action(tile_mask37, to_tile_type(target), 0);
}

MAHCU_HD inline void mask_for_chi(const i8 *hand37, int tile, u8 *mask) {
    clear_mask(mask);
    for (int action = kActionChiL; action <= kActionChiRRed; ++action) {
        if (!hand_can_chi(hand37, tile, action)) {
            mask[action] = 0;
            continue;
        }
        i8 after[kTileTypesWithRed];
        for (int face = 0; face < kTileTypesWithRed; ++face) {
            after[face] = hand37[face];
        }
        hand_chi(after, tile, action);
        u8 tile_mask[kTileTypesWithRed] = {};
        discard_tile_mask_after_chi(after, tile, action, tile_mask);
        bool has_discard = false;
        for (int face = 0; face < kTileTypesWithRed; ++face) {
            has_discard = has_discard || tile_mask[face] != 0;
        }
        mask[action] = has_discard ? 1 : 0;
    }
}

MAHCU_HD inline void mask_after_chi(const i8 *hand_after_chi37, int player, int target, int action,
                                    u8 *mask4p) {
    for (int p = 0; p < kPlayers; ++p) {
        for (int face = 0; face < kMaxActions; ++face) {
            mask4p[p * kMaxActions + face] = 0;
        }
    }
    u8 tile_mask[kTileTypesWithRed] = {};
    discard_tile_mask_after_chi(hand_after_chi37, target, action, tile_mask);
    for (int face = 0; face < kTileTypesWithRed; ++face) {
        mask4p[player * kMaxActions + face] = tile_mask[face];
    }
}

MAHCU_HD inline void mask_after_discard_no_chi(const State &state, const i8 *hand37, int player,
                                               int tile, const RuleConfig &config, u8 *out87) {
    (void)config;
    const bool haitei = state.round.is_haitei || live_wall_is_empty(state);
    const bool cannot_meld = state.players.riichi[player] || haitei;
    const bool cannot_kan = kan_limit_reached(state);
    mask_for_pon_open_kan(hand37, tile, cannot_kan, out87);
    if (cannot_meld) {
        out87[kActionPon] = 0;
        out87[kActionPonRed] = 0;
        out87[kActionOpenKan] = 0;
    }
    const int type = to_tile_type(tile);
    const bool can_ron = state.players.can_win[player][type] != 0;
    const bool has_yaku = state.players.has_yaku[player][kWinCurrentTile] != 0;
    out87[kActionRon] =
            ((has_yaku || haitei) && can_ron && !is_furiten(state.players, player)) ? 1 : 0;
}

// The subset of a player's stored row they may answer now. RON outranks every
// call; PON/OPEN_KAN wait for another player's RON; CHI also waits for PON.
MAHCU_HD inline void claims_open_to(const u8 *mask4p, int player, u8 *out87) {
    bool other_ron = false;
    bool other_pon = false;
    for (int p = 0; p < kPlayers; ++p) {
        if (p == player) {
            continue;
        }
        const u8 *row = mask4p + p * kMaxActions;
        other_ron = other_ron || row[kActionRon] != 0;
        other_pon = other_pon || row[kActionPon] != 0 || row[kActionPonRed] != 0 ||
                    row[kActionOpenKan] != 0;
    }
    const u8 *row = mask4p + player * kMaxActions;
    for (int action = 0; action < kMaxActions; ++action) {
        out87[action] = row[action];
    }
    if (other_ron) {
        out87[kActionPon] = 0;
        out87[kActionPonRed] = 0;
        out87[kActionOpenKan] = 0;
    }
    if (other_ron || other_pon) {
        for (int action = kActionChiL; action <= kActionChiRRed; ++action) {
            out87[action] = 0;
        }
    }
    if (out87[kActionRon] != 0) {
        for (int action = 0; action < kMaxActions; ++action) {
            if (action != kActionRon && action != kActionPass) {
                out87[action] = 0;
            }
        }
    }
}

MAHCU_HD inline bool mask_any(const u8 *mask, int begin, int end) {
    for (int action = begin; action <= end; ++action) {
        if (mask[action] != 0) {
            return true;
        }
    }
    return false;
}

// Highest-priority claimant: RON, then OPEN_KAN, then PON, then CHI. Among
// several ron candidates the seat closest after the discarder answers first.
MAHCU_HD inline void next_meld_player(const u8 *mask4p, int discarded_player, int &index,
                                      bool &can_any) {
    can_any = false;
    index = 0;
    int best_priority = -1;
    for (int player = 0; player < kPlayers; ++player) {
        const u8 *row = mask4p + player * kMaxActions;
        int priority = -1;
        if (row[kActionRon] != 0) {
            priority = 3;
        } else if (row[kActionOpenKan] != 0) {
            priority = 2;
        } else if (row[kActionPon] != 0 || row[kActionPonRed] != 0) {
            priority = 1;
        } else if (mask_any(row, kActionChiL, kActionChiRRed)) {
            priority = 0;
        }
        can_any = can_any || priority >= 0;
        if (priority > best_priority) {
            best_priority = priority;
            index = player;
        }
    }

    int ron_count = 0;
    for (int player = 0; player < kPlayers; ++player) {
        ron_count += mask4p[player * kMaxActions + kActionRon] != 0 ? 1 : 0;
    }
    if (ron_count > 1) {
        int best_distance = 1 << 30;
        for (int player = 0; player < kPlayers; ++player) {
            if (mask4p[player * kMaxActions + kActionRon] == 0) {
                continue;
            }
            const int distance = seats_after(player, discarded_player);
            if (distance < best_distance) {
                best_distance = distance;
                index = player;
            }
        }
    }
}

MAHCU_HD inline void next_ron_player(const u8 *mask4p, int discarded_player, int &index,
                                     bool &can_any) {
    index = 0;
    can_any = false;
    int best_distance = 1 << 30;
    for (int player = 0; player < kPlayers; ++player) {
        if (mask4p[player * kMaxActions + kActionRon] == 0) {
            continue;
        }
        can_any = true;
        const int distance = seats_after(player, discarded_player);
        if (distance < best_distance) {
            best_distance = distance;
            index = player;
        }
    }
}

} // namespace mahcu
