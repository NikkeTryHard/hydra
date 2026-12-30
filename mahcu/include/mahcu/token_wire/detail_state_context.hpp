#pragma once

namespace mahcu {
namespace token_wire_detail {

struct MeldInfo {
    int seat = -1;
    int slot = -1;
    bool empty = true;
    int action = -1;
    int target = -1;
    int src = -1;
    bool target_red = false;
    bool chi = false;
    bool pon = false;
    bool open_kan = false;
    bool self_kan = false;
    bool ankan = false;
    bool kakan = false;
    bool kan = false;
    int chi_index = -1;
    int low = 0;
    int kind = 0;
    int count = 0;
    bool present[4] = {};
    int face[4] = {-1, -1, -1, -1};
    bool called[4] = {};
    bool contains_red = false;
    bool red[4] = {};
    // Filled after the action-history scan.
    int call = 0;
    int exposure[4] = {};
    int source[4] = {kAbsentSeat, kAbsentSeat, kAbsentSeat, kAbsentSeat};
    bool drawn[4] = {};
};

MAHCU_HD inline void decode_meld(const State& state, int seat, int slot, MeldInfo& meld) {
    meld.seat = seat;
    meld.slot = slot;
    const u16 word = state.players.melds[seat][slot];
    meld.empty = (word == kEmptyMeld);
    if (meld.empty) {
        return;
    }
    meld.action = static_cast<int>(word & 0x7FU);
    meld.target = static_cast<int>((word >> 7) & 0x3FU);
    meld.src = static_cast<int>((word >> 13) & 0x3U);
    meld.target_red = ((word >> 15) & 1U) != 0;
    meld.chi = meld.action >= kActionChiL && meld.action <= kActionChiRRed;
    meld.pon = meld.action == kActionPon || meld.action == kActionPonRed;
    meld.open_kan = meld.action == kActionOpenKan;
    meld.self_kan = meld.action >= kTileTypesWithRed && meld.action < kActionTsumogiri;
    meld.ankan = meld.self_kan && meld.src == 0;
    meld.kakan = meld.self_kan && meld.src != 0;
    meld.kan = meld.open_kan || meld.self_kan;
    if (meld.action == kActionChiL || meld.action == kActionChiLRed) {
        meld.chi_index = 0;
    } else if (meld.action == kActionChiM || meld.action == kActionChiMRed) {
        meld.chi_index = 1;
    } else if (meld.action == kActionChiR || meld.action == kActionChiRRed) {
        meld.chi_index = 2;
    }
    meld.low = meld.target - meld.chi_index;
    if (meld.chi) {
        meld.kind = kKindChi;
    } else if (meld.pon) {
        meld.kind = kKindPon;
    } else if (meld.open_kan) {
        meld.kind = kKindDaiminkan;
    } else if (meld.ankan) {
        meld.kind = kKindAnkan;
    } else if (meld.kakan) {
        meld.kind = kKindKakan;
    } else {
        meld.kind = 0;
    }
    meld.count = (meld.chi || meld.pon) ? 3 : (meld.kan ? 4 : 0);
    meld.contains_red = meld.target_red || meld.action == kActionPonRed ||
        meld.action == kActionChiLRed || meld.action == kActionChiMRed ||
        meld.action == kActionChiRRed || (meld.kan && is_five_face(meld.target));
    for (int tile_slot = 0; tile_slot < 4; ++tile_slot) {
        if (tile_slot < meld.count) {
            const int face = meld.chi ? meld.low + tile_slot : meld.target;
            if (face >= 0 && face < kTileTypes) {
                meld.present[tile_slot] = true;
                meld.face[tile_slot] = face;
                meld.called[tile_slot] = meld.chi
                    ? (tile_slot == meld.chi_index)
                    : ((meld.pon || meld.open_kan || meld.kakan) && tile_slot == 0);
            }
        }
        // red_slot in mahjax_tokens.py:480-492.
        bool red_slot = false;
        if (meld.chi) {
            red_slot = is_five_face(meld.face[tile_slot]);
        } else if (meld.ankan) {
            red_slot = tile_slot == 0;
        } else if (meld.target_red) {
            red_slot = tile_slot == 0;
        } else {
            red_slot = tile_slot == 1;
        }
        meld.red[tile_slot] = meld.present[tile_slot] && meld.contains_red && red_slot;
    }
}

MAHCU_HD inline bool action_legal(const State& state, int action) {
    return action >= 0 && action < kMaxActions && state.legal_action_mask[action] != 0;
}

MAHCU_HD inline bool any_action_legal(const State& state, int first, int last) {
    for (int action = first; action <= last; ++action) {
        if (state.legal_action_mask[action] != 0) {
            return true;
        }
    }
    return false;
}

struct EncodingContext {
    int actor = 0;
    bool active = false;
    bool is_discard_node = false;
    bool holds_draw = false;
    bool drawn_present = false;
    int drawn_face = -1;
    bool drawn_red = false;
    bool indicator_present[kMaxDoraIndicators] = {};
    int indicator_face[kMaxDoraIndicators] = {};
    bool indicator_red[kMaxDoraIndicators] = {};
    int discard_position[4][kMaxRiverTiles] = {};
    int creation_position[4][kMaxMelds] = {};
    int call_raw[4][kMaxMelds] = {};
    int public_count[kTileTypes] = {};
    int public_red_count[kTileTypes] = {};
    bool riichi_tile_present[kTileTypes] = {};
    bool riichi_called[kPlayers] = {};
    PublicCopy public_top[kTileTypes][kPublicCopySlots] = {};
    int public_top_length[kTileTypes] = {};
    MeldInfo melds[4][kMaxMelds] = {};
};

MAHCU_HD inline void prepare_context(const State& state, EncodingContext& context) {
    context.actor = static_cast<int>(state.current_player);
    context.active = state.terminated == 0 && state.truncated == 0;
    context.is_discard_node = context.active &&
        (any_action_legal(state, 0, kTileTypesWithRed - 1) ||
         state.legal_action_mask[kActionTsumogiri] != 0);
    context.holds_draw =
        context.active && (context.is_discard_node || state.legal_action_mask[kActionTsumo] != 0);
    const int last_draw = static_cast<int>(state.round.last_draw);
    context.drawn_present = context.holds_draw && last_draw >= 0 && last_draw < kTileTypesWithRed;
    context.drawn_face = context.drawn_present ? tile_face(last_draw) : -1;
    context.drawn_red = context.drawn_present && last_draw >= kTileTypes;

    for (int index = 0; index < kMaxDoraIndicators; ++index) {
        const int indicator = static_cast<int>(state.round.dora_indicators[index]);
        context.indicator_present[index] = indicator >= 0;
        context.indicator_face[index] = tile_face(indicator);
        context.indicator_red[index] = context.indicator_present[index] && indicator >= kTileTypes;
    }

    for (int seat = 0; seat < kPlayers; ++seat) {
        for (int slot = 0; slot < kMaxMelds; ++slot) {
            decode_meld(state, seat, slot, context.melds[seat][slot]);
        }
    }

    // Public action history is [player, action, tsumogiri] per step
    // (mahjax_tokens.py:324-360, 450-460).
    bool kakan_occurrence[kActionHistoryLength] = {};
    for (int step = 0; step < kActionHistoryLength; ++step) {
        const int player = static_cast<int>(state.round.action_history[0][step]);
        const int action = static_cast<int>(state.round.action_history[1][step]);
        if (player < 0) {
            continue;
        }
        for (int seat = 0; seat < kPlayers; ++seat) {
            for (int slot = 0; slot < kMaxMelds; ++slot) {
                const MeldInfo& meld = context.melds[seat][slot];
                if (!meld.empty && meld.kakan && seat == player && meld.action == action) {
                    kakan_occurrence[step] = true;
                }
            }
        }
    }

    int discard_seen[kPlayers] = {};
    int creation_seen[kPlayers] = {};
    for (int step = 0; step < kActionHistoryLength; ++step) {
        const int player = static_cast<int>(state.round.action_history[0][step]);
        const int action = static_cast<int>(state.round.action_history[1][step]);
        if (player < 0) {
            continue;
        }
        const bool is_discard = action >= 0 && action < kTileTypesWithRed;
        const bool is_chi = action >= kActionChiL && action <= kActionChiRRed;
        const bool is_pon = action == kActionPon || action == kActionPonRed;
        const bool is_open_kan = action == kActionOpenKan;
        const bool is_self_kan = action >= kTileTypesWithRed && action < kActionTsumogiri;
        if (is_discard && player < kPlayers) {
            const int slot = discard_seen[player];
            if (slot < kMaxRiverTiles) {
                context.discard_position[player][slot] = step + 1;
            }
            ++discard_seen[player];
        }
        const bool creation_event =
            is_chi || is_pon || is_open_kan || (is_self_kan && !kakan_occurrence[step]);
        if (creation_event && player < kPlayers) {
            const int slot = creation_seen[player];
            if (slot < kMaxMelds) {
                context.creation_position[player][slot] = step + 1;
            }
            ++creation_seen[player];
        }
        if (is_self_kan) {
            for (int seat = 0; seat < kPlayers; ++seat) {
                for (int slot = 0; slot < kMaxMelds; ++slot) {
                    const MeldInfo& meld = context.melds[seat][slot];
                    if (!meld.empty && meld.kakan && seat == player && meld.action == action) {
                        const int position = step + 1;
                        if (position > context.call_raw[seat][slot]) {
                            // call_raw still holds the scratch kakan position here.
                            context.call_raw[seat][slot] = position;
                        }
                    }
                }
            }
        }
    }

    for (int seat = 0; seat < kPlayers; ++seat) {
        for (int slot = 0; slot < kMaxMelds; ++slot) {
            const int kakan_position = context.call_raw[seat][slot];
            const int creation = context.creation_position[seat][slot];
            MeldInfo& meld = context.melds[seat][slot];
            if (meld.empty) {
                context.call_raw[seat][slot] = 0;
                continue;
            }
            meld.call = (meld.kakan && kakan_position > 0) ? kakan_position : creation;
            context.call_raw[seat][slot] = meld.call;
        }
    }

    // Called-copy exposure: resolve the source river discard once per meld
    // (mahjax_tokens.py:482-521).
    for (int seat = 0; seat < kPlayers; ++seat) {
        for (int slot = 0; slot < kMaxMelds; ++slot) {
            MeldInfo& meld = context.melds[seat][slot];
            if (meld.empty) {
                continue;
            }
            const int call_raw = context.call_raw[seat][slot];
            int source_abs = kAbsentSeat;
            int called_exposure = 0;
            bool called_drawn = false;
            const bool may_call = meld.chi || meld.pon || meld.open_kan || meld.kakan;
            if (may_call && meld.src >= 0 && meld.src < kPlayers) {
                source_abs = (seat + meld.src) % kPlayers;
                const int target_tile = meld.target_red ? red_tile(meld.target) : meld.target;
                const int expected_type = meld.chi
                    ? 3 + meld.chi_index
                    : ((meld.pon || meld.kakan) ? 1 : (meld.open_kan ? 2 : 0));
                int best_slot = -1;
                int best_position = 0;
                for (int river_slot = 0; river_slot < kMaxRiverTiles; ++river_slot) {
                    const u16 entry = state.players.river[source_abs][river_slot];
                    if (entry == kEmptyRiver || (entry & kRiverGrayBit) == 0) {
                        continue;
                    }
                    const int river_tile = static_cast<int>(entry & kRiverTileMask);
                    const int river_type = static_cast<int>((entry >> kRiverMeldTypeShift) & 0x7U);
                    const int position = context.discard_position[source_abs][river_slot];
                    if (river_tile != target_tile || river_type != expected_type || position <= 0) {
                        continue;
                    }
                    if (call_raw > 0 && position >= call_raw) {
                        continue;
                    }
                    if (position > best_position) {
                        best_position = position;
                        best_slot = river_slot;
                    }
                }
                if (best_slot >= 0) {
                    called_exposure = best_position;
                    called_drawn =
                        (state.players.river[source_abs][best_slot] & kRiverTsumogiriBit) != 0;
                }
            }
            for (int tile_slot = 0; tile_slot < 4; ++tile_slot) {
                if (!meld.present[tile_slot]) {
                    continue;
                }
                if (meld.called[tile_slot]) {
                    meld.exposure[tile_slot] = called_exposure;
                    meld.source[tile_slot] = source_abs;
                    meld.drawn[tile_slot] = called_drawn;
                } else {
                    meld.exposure[tile_slot] = call_raw;
                    meld.source[tile_slot] = kAbsentSeat;
                    meld.drawn[tile_slot] = false;
                }
            }
        }
    }

    // One pass over the 165 public candidates (96 discards, 64 meld tiles,
    // 5 indicators), preserving mahjax_tokens.py candidate order.
    int candidate_index = 0;
    for (int seat = 0; seat < kPlayers; ++seat) {
        for (int slot = 0; slot < kMaxRiverTiles; ++slot, ++candidate_index) {
            const u16 entry = state.players.river[seat][slot];
            if (entry == kEmptyRiver) {
                continue;
            }
            const int tile = static_cast<int>(entry & kRiverTileMask);
            const int face = tile_face(tile);
            const bool riichi = (entry & kRiverRiichiBit) != 0;
            const bool gray = (entry & kRiverGrayBit) != 0;
            if (face >= 0 && face < kTileTypes && riichi) {
                context.riichi_tile_present[face] = true;
                if (gray) {
                    context.riichi_called[seat] = true;
                }
            }
            if (gray) {
                continue;
            }
            if (face < 0 || face >= kTileTypes) {
                continue;
            }
            ++context.public_count[face];
            const bool red = tile >= kTileTypes;
            const bool drawn = (entry & kRiverTsumogiriBit) != 0;
            if (red) {
                ++context.public_red_count[face];
            }
            PublicCopy copy;
            copy.exposure = context.discard_position[seat][slot];
            copy.call = 0;
            copy.origin = 3;
            copy.owner_abs = seat;
            copy.source_abs = kAbsentSeat;
            copy.kind = riichi ? kKindRiichiDiscard : (drawn ? kKindTsumogiri : kKindDiscard);
            copy.index = candidate_index;
            copy.red = red;
            copy.drawn = drawn;
            context.public_top_length[face] =
                insert_public_copy(context.public_top[face], context.public_top_length[face], copy);
        }
    }
    for (int seat = 0; seat < kPlayers; ++seat) {
        for (int slot = 0; slot < kMaxMelds; ++slot) {
            const MeldInfo& meld = context.melds[seat][slot];
            for (int tile_slot = 0; tile_slot < 4; ++tile_slot, ++candidate_index) {
                if (!meld.present[tile_slot]) {
                    continue;
                }
                const int face = meld.face[tile_slot];
                ++context.public_count[face];
                if (meld.red[tile_slot]) {
                    ++context.public_red_count[face];
                }
                PublicCopy copy;
                copy.exposure = meld.exposure[tile_slot];
                copy.call = meld.call;
                copy.origin = 4;
                copy.owner_abs = seat;
                copy.source_abs = meld.source[tile_slot];
                copy.kind = meld.kind;
                copy.index = candidate_index;
                copy.red = meld.red[tile_slot];
                copy.drawn = meld.drawn[tile_slot];
                context.public_top_length[face] = insert_public_copy(
                    context.public_top[face],
                    context.public_top_length[face],
                    copy
                );
            }
        }
    }
    for (int index = 0; index < kMaxDoraIndicators; ++index, ++candidate_index) {
        if (!context.indicator_present[index]) {
            continue;
        }
        const int face = context.indicator_face[index];
        if (face < 0 || face >= kTileTypes) {
            continue;
        }
        ++context.public_count[face];
        if (context.indicator_red[index]) {
            ++context.public_red_count[face];
        }
        PublicCopy copy;
        copy.exposure = index + 1;
        copy.call = 0;
        copy.origin = 5;
        copy.owner_abs = kAbsentSeat;
        copy.source_abs = kAbsentSeat;
        copy.kind = 13;
        copy.index = candidate_index;
        copy.red = context.indicator_red[index];
        copy.drawn = false;
        context.public_top_length[face] =
            insert_public_copy(context.public_top[face], context.public_top_length[face], copy);
    }
}

}  // namespace token_wire_detail
}  // namespace mahcu
