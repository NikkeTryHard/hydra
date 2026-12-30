
#pragma once

namespace mahcu {

// Optional v8 token wire side-band features and B2_pub public-observer mode.
struct TokenExtV8 {
    const float* seat_ext_4x27{nullptr};  // optional [4, 27] Seat rows 34..37 cols 21..47
    const float* rule_vec_12{nullptr};  // optional [12] Match cols 16..27
    const float* phase_vec_8{nullptr};  // optional [8] Match cols 28..35
    const float* rule_ext_5{nullptr};  // optional [5] Match cols 37..41
    bool public_observer_view{false};  // Match col 36 (B2_pub public-observer view)
};

namespace token_wire_detail {

template <typename Out>
MAHCU_HD inline void encode_actor_tokens_impl(const State& state, const TokenExtV8* ext, Out* out) {
    EncodingContext context;
    prepare_context(state, context);

    const bool public_view = (ext != nullptr) && ext->public_observer_view;
    const int actor = context.actor;
    for (int face = 0; face < kTileTypes; ++face) {
        const int hand_count = public_view ? 0 : static_cast<int>(state.players.hand[actor][face]);
        const bool own_red = !public_view && is_five_face(face) &&
            state.players.hand_with_red[actor][34 + face / 9] > 0;
        const bool is_drawn_face =
            !public_view && context.drawn_present && context.drawn_face == face;
        const int held = hand_count < 4 ? hand_count : 4;

        const int base = face * kTokenWidth;
        store_token(out, base + 0, static_cast<float>(hand_count));
        store_token(out, base + 1, own_red ? 1.0F : 0.0F);
        store_token(out, base + 2, is_drawn_face ? 1.0F : 0.0F);
        store_token(out, base + 3, (context.drawn_red && is_drawn_face) ? 1.0F : 0.0F);
        store_token(out, base + 4, static_cast<float>(context.public_count[face]));
        store_token(out, base + 5, static_cast<float>(context.public_red_count[face]));
        for (int index = 0; index < kMaxDoraIndicators; ++index) {
            const bool visible =
                context.indicator_present[index] && context.indicator_face[index] == face;
            store_token(out, base + kTokenIndicatorFirst + index, visible ? 1.0F : 0.0F);
        }

        for (int record = 0; record < kTokenCopyRecords; ++record) {
            const int offset = base + kTokenCopyRecordFirst + record * kTokenCopyRecordWidth;
            const bool own_present = record < held;
            if (own_present) {
                const bool own_drawn = is_drawn_face && record == (held - 1);
                const int origin = own_drawn ? 2 : 1;
                const bool has_concealed_red =
                    own_red && (is_drawn_face ? (!context.drawn_red && held >= 2) : (held >= 1));
                const int concealed_red_slot = is_drawn_face ? (held - 2) : (held - 1);
                const bool red = (own_drawn && own_red && context.drawn_red) ||
                    (has_concealed_red && record == concealed_red_slot);
                store_token(out, offset + 0, 1.0F);
                store_token(out, offset + 1, static_cast<float>(origin));
                store_token(out, offset + 2, 0.0F);
                store_token(out, offset + 3, static_cast<float>(kAbsentSeat));
                store_token(out, offset + 4, 0.0F);
                store_token(out, offset + 5, 0.0F);
                store_token(out, offset + 6, red ? 1.0F : 0.0F);
                store_token(out, offset + 7, own_drawn ? 1.0F : 0.0F);
                store_token(out, offset + 8, 0.0F);
                continue;
            }
            const int public_index = record - held;
            if (public_index < context.public_top_length[face]) {
                const PublicCopy& copy = context.public_top[face][public_index];
                const int owner =
                    copy.owner_abs < kPlayers ? mod4(copy.owner_abs - actor) : kAbsentSeat;
                const int source =
                    copy.source_abs < kPlayers ? mod4(copy.source_abs - actor) : kAbsentSeat;
                store_token(out, offset + 0, 1.0F);
                store_token(out, offset + 1, static_cast<float>(copy.origin));
                store_token(out, offset + 2, static_cast<float>(owner));
                store_token(out, offset + 3, static_cast<float>(source));
                store_token(
                    out,
                    offset + 4,
                    copy.exposure > 0 ? static_cast<float>(copy.exposure) * kInvHistoryScale : 0.0F
                );
                store_token(
                    out,
                    offset + 5,
                    copy.call > 0 ? static_cast<float>(copy.call) * kInvHistoryScale : 0.0F
                );
                store_token(out, offset + 6, copy.red ? 1.0F : 0.0F);
                store_token(out, offset + 7, copy.drawn ? 1.0F : 0.0F);
                store_token(out, offset + 8, static_cast<float>(copy.kind));
                continue;
            }
            for (int field = 0; field < kTokenCopyRecordWidth; ++field) {
                store_token(out, offset + field, 0.0F);
            }
        }
        store_token(
            out,
            base + kTokenReservedFeature,
            context.riichi_tile_present[face] ? 1.0F : 0.0F
        );
    }

    // Seat rows 34..37 (mahjax_tokens.py:668-722), with Kamicha init_wind tie-break.
    int rank[kPlayers] = {};
    for (int seat = 0; seat < kPlayers; ++seat) {
        int better = 0;
        for (int other = 0; other < kPlayers; ++other) {
            const bool ahead = state.round.score[other] > state.round.score[seat] ||
                (state.round.score[other] == state.round.score[seat] &&
                 state.round.init_wind[other] < state.round.init_wind[seat]);
            if (ahead) {
                ++better;
            }
        }
        rank[seat] = better + 1;
    }
    int last_public[kPlayers] = {};
    int last_discard[kPlayers] = {};
    int last_call[kPlayers] = {};
    int last_riichi[kPlayers] = {};
    for (int step = 0; step < kActionHistoryLength; ++step) {
        const int player = static_cast<int>(state.round.action_history[0][step]);
        const int action = static_cast<int>(state.round.action_history[1][step]);
        if (player < 0 || player >= kPlayers) {
            continue;
        }
        const int position = step + 1;
        last_public[player] = position;
        if (action >= 0 && action < kTileTypesWithRed) {
            last_discard[player] = position;
        }
        if ((action >= kActionChiL && action <= kActionChiRRed) || action == kActionPon ||
            action == kActionPonRed || action == kActionOpenKan ||
            (action >= kTileTypesWithRed && action < kActionTsumogiri)) {
            last_call[player] = position;
        }
        if (action == kActionRiichi) {
            last_riichi[player] = position;
        }
    }
    const int round_index = static_cast<int>(state.round.round);
    const int round_wind = round_index / 4;
    const int dealer = static_cast<int>(state.round.dealer);
    const bool furiten = !public_view &&
        (state.players.furiten_by_discard[actor] != 0 || state.players.furiten_by_pass[actor] != 0);
    const int furiten_ordinal = furiten ? (state.players.riichi[actor] != 0 ? 2 : 1) : 0;
    for (int relative = 0; relative < kPlayers; ++relative) {
        const int seat = (actor + relative) % kPlayers;
        const int base = (kTokenSeatToken + relative) * kTokenWidth;
        const int last_public_raw = last_public[seat];
        const int last_discard_raw = last_discard[seat];
        const int last_call_raw = last_call[seat];
        const int last_riichi_raw = last_riichi[seat];
        int riichi_state = 0;
        if (state.players.riichi[seat] != 0) {
            riichi_state = 2;
        } else if (state.players.riichi_declared[seat] != 0) {
            riichi_state = 1;
        }
        store_token(out, base + 0, 1.0F);
        store_token(out, base + 1, static_cast<float>(relative) * kInvThree);
        store_token(out, base + 2, static_cast<float>(state.round.seat_wind[seat]) * kInvThree);
        store_token(out, base + 3, dealer == seat ? 1.0F : 0.0F);
        store_token(out, base + 4, scale_score(state.round.score[seat]));
        store_token(out, base + 5, static_cast<float>(rank[seat] - 1) * kInvThree);
        store_token(out, base + 6, static_cast<float>(riichi_state) * kInvTwo);
        store_token(out, base + 7, static_cast<float>(state.players.ippatsu[seat]));
        store_token(out, base + 8, static_cast<float>(state.players.meld_counts[seat]) * kInvFour);
        store_token(
            out,
            base + 9,
            last_public_raw > 0 ? static_cast<float>(last_public_raw) * kInvHistoryScale : 0.0F
        );
        store_token(
            out,
            base + 10,
            last_discard_raw > 0 ? static_cast<float>(last_discard_raw) * kInvHistoryScale : 0.0F
        );
        store_token(
            out,
            base + 11,
            last_call_raw > 0 ? static_cast<float>(last_call_raw) * kInvHistoryScale : 0.0F
        );
        store_token(
            out,
            base + 12,
            last_riichi_raw > 0 ? static_cast<float>(last_riichi_raw) * kInvHistoryScale : 0.0F
        );
        store_token(out, base + 13, static_cast<float>(state.round.init_wind[seat]) * kInvThree);
        store_token(out, base + 14, state.current_player == seat ? 1.0F : 0.0F);
        store_token(
            out,
            base + 15,
            relative == 0 ? static_cast<float>(furiten_ordinal) * kInvThree : 0.0F
        );
        const bool is_self = relative == 0;
        const bool can_tsumo =
            !public_view && is_self && context.active && state.legal_action_mask[kActionTsumo] != 0;
        const bool can_riichi = !public_view && is_self && context.active &&
            state.legal_action_mask[kActionRiichi] != 0;
        store_token(out, base + 16, can_tsumo ? 1.0F : 0.0F);
        store_token(out, base + 17, can_riichi ? 1.0F : 0.0F);
        store_token(out, base + 18, static_cast<float>(mod4(dealer - seat)) * kInvThree);
        store_token(
            out,
            base + 19,
            static_cast<float>(mod4(static_cast<int>(state.round.seat_wind[seat]) - round_wind)) *
                kInvThree
        );
        store_token(out, base + 20, context.riichi_called[seat] ? 1.0F : 0.0F);
        const float* seat_ext = (ext != nullptr && ext->seat_ext_4x27 != nullptr)
            ? (ext->seat_ext_4x27 + relative * 27)
            : nullptr;
        for (int column = 21; column < kTokenWidth; ++column) {
            store_token(out, base + column, seat_ext != nullptr ? seat_ext[column - 21] : 0.0F);
        }
    }

    // Match row 38 (mahjax_tokens.py:724-773).
    const int match_base = kTokenMatchToken * kTokenWidth;
    const int live_wall_raw =
        state.round.next_deck_ix - static_cast<int>(state.round.last_deck_ix) + 1;
    const int live_wall = live_wall_raw > 0 ? live_wall_raw : 0;
    int kan_count = 0;
    for (int seat = 0; seat < kPlayers; ++seat) {
        kan_count += static_cast<int>(state.players.n_kan[seat]);
    }
    int phase = 0;
    if (context.active) {
        if (context.is_discard_node ||
            (!public_view && state.legal_action_mask[kActionTsumo] != 0)) {
            phase = 1;
        } else if (state.round.kan_declared != 0) {
            phase = 3;
        } else {
            phase = 2;
        }
    }
    int score_max = state.round.score[0];
    int score_min = state.round.score[0];
    for (int seat = 1; seat < kPlayers; ++seat) {
        if (state.round.score[seat] > score_max) {
            score_max = state.round.score[seat];
        }
        if (state.round.score[seat] < score_min) {
            score_min = state.round.score[seat];
        }
    }
    store_token(out, match_base + 0, 1.0F);
    store_token(out, match_base + 1, static_cast<float>(round_wind) * kInvThree);
    store_token(
        out,
        match_base + 2,
        static_cast<float>((round_index % 4 + 4) % 4 + 1) * kInvSixteen
    );
    store_token(out, match_base + 3, static_cast<float>(state.round.honba) * kInvEight);
    store_token(out, match_base + 4, static_cast<float>(state.round.kyotaku) * kInvFour);
    store_token(out, match_base + 5, static_cast<float>(mod4(dealer - actor)) * kInvThree);
    store_token(out, match_base + 6, static_cast<float>(live_wall) * kInvSeventy);
    store_token(out, match_base + 7, static_cast<float>(kan_count) * kInvFour);
    store_token(out, match_base + 8, static_cast<float>(phase) * kInvFive);
    store_token(out, match_base + 9, dealer == actor ? 1.0F : 0.0F);
    store_token(out, match_base + 10, static_cast<float>(state.round.seat_wind[actor]) * kInvThree);
    store_token(out, match_base + 11, static_cast<float>(round_index) * kInvSixteen);
    store_token(out, match_base + 12, scale_score(score_max - score_min));
    store_token(out, match_base + 13, scale_score(state.round.score[actor]));
    store_token(out, match_base + 14, static_cast<float>(rank[actor] - 1) * kInvThree);
    store_token(
        out,
        match_base + 15,
        static_cast<float>(mod4(static_cast<int>(state.current_player) - actor)) * kInvThree
    );
    for (int i = 0; i < kRuleVector12Width; ++i) {
        const float value =
            (ext != nullptr && ext->rule_vec_12 != nullptr) ? ext->rule_vec_12[i] : 0.0F;
        store_token(out, match_base + 16 + i, value);
    }
    for (int i = 0; i < 8; ++i) {
        const float value =
            (ext != nullptr && ext->phase_vec_8 != nullptr) ? ext->phase_vec_8[i] : 0.0F;
        store_token(out, match_base + 28 + i, value);
    }
    store_token(out, match_base + 36, public_view ? 1.0F : 0.0F);
    for (int i = 0; i < kRuleVectorExt5Width; ++i) {
        const float value =
            (ext != nullptr && ext->rule_ext_5 != nullptr) ? ext->rule_ext_5[i] : 0.0F;
        store_token(out, match_base + 37 + i, value);
    }
    for (int column = 42; column < kTokenWidth; ++column) {
        store_token(out, match_base + column, 0.0F);
    }
}

}  // namespace token_wire_detail

// Writes exactly 39*48 row-major float32 values.  Every element is written.
MAHCU_HD inline void encode_actor_tokens(const State& state, float* out) {
    token_wire_detail::encode_actor_tokens_impl(state, nullptr, out);
}

// Writes exactly 39*48 bfloat16 values as host-readable bit patterns.
MAHCU_HD inline void encode_actor_tokens_bf16(const State& state, std::uint16_t* out) {
    token_wire_detail::encode_actor_tokens_impl(state, nullptr, out);
}

// Writes v8 [39, 48] float32 tokens with optional side-band and B2_pub sanitization.
MAHCU_HD inline void encode_actor_tokens_v8(const State& state, const TokenExtV8* ext, float* out) {
    token_wire_detail::encode_actor_tokens_impl(state, ext, out);
}

// Writes v8 [39, 48] bfloat16 bit patterns with optional side-band and B2_pub sanitization.
MAHCU_HD inline void encode_actor_tokens_v8_bf16(
    const State& state,
    const TokenExtV8* ext,
    std::uint16_t* out
) {
    token_wire_detail::encode_actor_tokens_impl(state, ext, out);
}

#if defined(__CUDACC__)
// Device-native bfloat16 variant.  Same values as the bit-pattern writer.
MAHCU_HD inline void encode_actor_tokens_bf16(const State& state, __nv_bfloat16* out) {
    token_wire_detail::encode_actor_tokens_impl(state, nullptr, out);
}

MAHCU_HD inline void encode_actor_tokens_v8_bf16(
    const State& state,
    const TokenExtV8* ext,
    __nv_bfloat16* out
) {
    token_wire_detail::encode_actor_tokens_impl(state, ext, out);
}
#endif

}  // namespace mahcu
