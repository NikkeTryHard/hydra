#pragma once

namespace mahcu {

// Writes exactly 87*16 row-major int32 descriptors.  Illegal actions are
// entirely -1, matching mahjax_actions.py:363-379.
MAHCU_HD inline void encode_action_descriptors(const State& state, std::int32_t* out) {
    using namespace token_wire_detail;
    for (int index = 0; index < kActionDescriptorInts; ++index) {
        out[index] = -1;
    }

    const int actor = static_cast<int>(state.current_player);
    const i8* hand = state.players.hand_with_red[actor];
    const int target = static_cast<int>(state.round.target);
    const int last_player = static_cast<int>(state.round.last_player);
    const int last_draw = static_cast<int>(state.round.last_draw);
    const bool kan_declared = state.round.kan_declared != 0;
    const bool riichi_discard_phase = state.players.riichi_declared[actor] != 0;
    const int target_face = tile_face(target);
    const bool target_red = is_red_tile_id(target);

    // Offered discard of the source seat (mahjax_actions.py:162-175).
    int offered_drawn = 0;
    {
        const int source_seat = last_player < 0 ? 0 : (last_player > 3 ? 3 : last_player);
        const int discard_count = static_cast<int>(state.players.discard_counts[source_seat]);
        int river_index = discard_count - 1;
        if (river_index < 0) {
            river_index = 0;
        }
        if (river_index > kMaxRiverTiles - 1) {
            river_index = kMaxRiverTiles - 1;
        }
        const u16 discard = state.players.river[source_seat][river_index];
        const bool discard_valid = last_player >= 0 && discard_count > 0 && discard != kEmptyRiver;
        offered_drawn = (discard_valid && (discard & kRiverTsumogiriBit) != 0) ? 1 : 0;
    }

    for (int action = 0; action < kActionDescriptorCount; ++action) {
        if (!action_legal(state, action)) {
            continue;
        }
        std::int32_t* row = out + action * kActionDescriptorWidth;
        const bool hand_discard = action < kTileTypesWithRed;
        const bool tsumogiri = action == kActionTsumogiri;
        const bool self_kan = action >= kTileTypesWithRed && action < kActionTsumogiri;
        const int kan_face = action - kTileTypesWithRed;
        const bool riichi = action == kActionRiichi;
        const bool tsumo = action == kActionTsumo;
        const bool ron = action == kActionRon;
        const bool pon = action == kActionPon || action == kActionPonRed;
        const bool open_kan = action == kActionOpenKan;
        const bool chi = action >= kActionChiL && action <= kActionChiRRed;
        const bool pass = action == kActionPass;
        const bool kyuushu = action == kActionKyuushu;
        const bool claim = pon || open_kan || chi || ron;
        const bool discard_family = hand_discard || tsumogiri;

        const bool has_pon =
            kan_face >= 0 && kan_face < kTileTypes && state.players.pon[actor][kan_face] > 0;
        const int kan_kind = has_pon ? kKindKakan : kKindAnkan;
        int kind = kKindAcceptAbortiveDraw;
        if (kyuushu) {
            kind = kKindAbortNineTerminals;
        }
        if (pass) {
            kind = kKindPass;
        }
        if (chi) {
            kind = kKindChi;
        }
        if (open_kan) {
            kind = kKindDaiminkan;
        }
        if (pon) {
            kind = kKindPon;
        }
        if (ron) {
            kind = kKindRon;
        }
        if (tsumo) {
            kind = kKindTsumo;
        }
        if (riichi) {
            kind = kKindRiichiDiscard;
        }
        if (self_kan) {
            kind = kan_kind;
        }
        if (discard_family) {
            kind = riichi_discard_phase ? kKindRiichiDiscard
                                        : (tsumogiri ? kKindTsumogiri : kKindDiscard);
        }

        const int source = claim ? mod4(last_player - actor) : kAbsentSeat;

        const bool kakan = self_kan && kind == kKindKakan;
        const bool ankan = self_kan && kind == kKindAnkan;
        int primary = -1;
        if (hand_discard) {
            primary = action;
        }
        if (tsumogiri) {
            primary = last_draw;
        }
        if (kakan) {
            primary = kan_face;
        }
        if (claim) {
            primary = target;
        }
        if (tsumo) {
            primary = last_draw;
        }
        const int primary_face = tile_face(primary);

        const bool kakan_red = is_five_face(kan_face) && own_red_count(hand, kan_face) > 0 &&
            own_black_count(hand, kan_face) == 0;
        int primary_red = 0;
        if (hand_discard) {
            primary_red = is_red_tile_id(action) ? 1 : 0;
        }
        if (tsumogiri) {
            primary_red = is_red_tile_id(last_draw) ? 1 : 0;
        }
        if (kakan) {
            primary_red = kakan_red ? 1 : 0;
        }
        if (claim) {
            primary_red = target_red ? 1 : 0;
        }
        if (tsumo) {
            primary_red = is_red_tile_id(last_draw) ? 1 : 0;
        }

        const int chi_slot =
            action >= kActionChiL && action <= kActionChiRRed ? action - kActionChiL : 0;
        const bool chi_red_action =
            action == kActionChiLRed || action == kActionChiMRed || action == kActionChiRRed;
        const int chi_first = target_face + chi_first_offset(chi_slot);
        const int chi_second = target_face + chi_second_offset(chi_slot);
        const bool chi_red_first =
            chi_red_action && is_five_face(chi_first) && own_red_count(hand, chi_first) > 0;
        const bool chi_red_second =
            chi_red_action && is_five_face(chi_second) && own_red_count(hand, chi_second) > 0;
        const bool pon_red = action == kActionPonRed && is_five_face(target_face) &&
            own_red_count(hand, target_face) > 0;
        const bool open_kan_red =
            is_five_face(target_face) && !target_red && own_red_count(hand, target_face) > 0;
        const bool ankan_red = is_five_face(kan_face) && own_red_count(hand, kan_face) > 0;

        int removal0 = -1;
        int removal1 = -1;
        int removal2 = -1;
        int removal3 = -1;
        if (hand_discard) {
            removal0 = tile_face(action);
        }
        if (tsumogiri) {
            removal0 = tile_face(last_draw);
        }
        if (self_kan) {
            removal0 = kan_face;
        }
        if (chi) {
            removal0 = chi_first;
        }
        if (pon || open_kan) {
            removal0 = target_face;
        }
        if (ankan) {
            removal1 = kan_face;
        }
        if (chi) {
            removal1 = chi_second;
        }
        if (pon || open_kan) {
            removal1 = target_face;
        }
        if (ankan) {
            removal2 = kan_face;
        }
        if (open_kan) {
            removal2 = target_face;
        }
        if (ankan) {
            removal3 = kan_face;
        }

        int removal_red0 = 0;
        int removal_red1 = 0;
        if (hand_discard) {
            removal_red0 = is_red_tile_id(action) ? 1 : 0;
        }
        if (tsumogiri) {
            removal_red0 = is_red_tile_id(last_draw) ? 1 : 0;
        }
        if (kakan) {
            removal_red0 = kakan_red ? 1 : 0;
        }
        if (ankan) {
            removal_red0 = ankan_red ? 1 : 0;
        }
        if (chi) {
            removal_red0 = chi_red_first ? 1 : 0;
        }
        if (pon) {
            removal_red0 = pon_red ? 1 : 0;
        }
        if (open_kan) {
            removal_red0 = open_kan_red ? 1 : 0;
        }
        if (chi) {
            removal_red1 = chi_red_second ? 1 : 0;
        }

        int from_draw = 0;
        if (tsumogiri) {
            from_draw = 1;
        } else if (claim) {
            from_draw = (ron && kan_declared) ? 0 : offered_drawn;
        }

        row[kActionId] = action;
        row[kActionKind] = kind;
        row[kActionSource] = source;
        row[kActionPrimaryFace] = primary_face;
        row[kActionPrimaryRed] = primary_red;
        row[kActionDrawnDiscard] = from_draw;
        row[kActionDeclareRiichi] = kind == kKindRiichiDiscard ? 1 : 0;
        row[kActionRemovalFirst + 0] = removal0;
        row[kActionRemovalFirst + 1] = removal1;
        row[kActionRemovalFirst + 2] = removal2;
        row[kActionRemovalFirst + 3] = removal3;
        row[kActionRemovalRedFirst + 0] = removal_red0;
        row[kActionRemovalRedFirst + 1] = removal_red1;
        row[kActionRemovalRedFirst + 2] = 0;
        row[kActionRemovalRedFirst + 3] = 0;
        row[kActionClaimIntent] =
            (kind == kKindChi || kind == kKindPon || kind == kKindDaiminkan || kind == kKindRon)
            ? 1
            : 0;
    }
}

}  // namespace mahcu
