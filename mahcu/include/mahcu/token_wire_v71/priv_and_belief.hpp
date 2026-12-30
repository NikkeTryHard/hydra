#pragma once

namespace mahcu {

// Writes dense [125, 16] i8 descriptors (-1 for illegal) and optional compact CSR rows.
// Uses canonical codebase layout: [2]=source(4), [3]=face, [4]=red, [5]=from_draw, [6]=declare_riichi.
inline int encode_action_descriptors_v71(
    const State& state,
    u64 riichi_tenpai_mask,
    i8* dense_out_125x16,
    i8* compact_out_opt = nullptr
) noexcept {
    using namespace token_wire_detail;
    std::int32_t legacy[kActionDescriptorInts];
    encode_action_descriptors(state, legacy);
    if (dense_out_125x16 != nullptr) {
        std::memset(dense_out_125x16, -1, static_cast<std::size_t>(kActionDescriptorIntsV71));
    }
    int count = 0;
    auto emit_row = [&](int act, const i8 row16[16]) {
        if (dense_out_125x16 != nullptr) {
            std::memcpy(dense_out_125x16 + act * kActionWidthV71, row16, 16U);
        }
        if (compact_out_opt != nullptr) {
            std::memcpy(compact_out_opt + count * kActionWidthV71, row16, 16U);
        }
        ++count;
    };
    for (int act = 0; act < kMaxActions; ++act) {
        if (act == kActionRiichi || state.legal_action_mask[act] == 0U) {
            continue;
        }
        i8 row[16];
        for (int c = 0; c < 16; ++c) {
            row[c] = static_cast<i8>(legacy[act * 16 + c]);
        }
        emit_row(act, row);
    }
    const bool active = state.terminated == 0 && state.truncated == 0;
    if (active && state.legal_action_mask[kActionRiichi] != 0U) {
        auto emit_riichi = [&](int act_id, int tile37, i8 from_draw) {
            const int f = tile_face(tile37);
            const i8 red = is_red_tile_id(tile37) ? static_cast<i8>(1) : static_cast<i8>(0);
            const i8 row[16] = {
                static_cast<i8>(act_id),
                static_cast<i8>(kKindRiichiDiscard),
                static_cast<i8>(kAbsentSeat),
                static_cast<i8>(f),
                red,
                from_draw,
                static_cast<i8>(1),
                static_cast<i8>(f),
                static_cast<i8>(-1),
                static_cast<i8>(-1),
                static_cast<i8>(-1),
                red,
                static_cast<i8>(0),
                static_cast<i8>(0),
                static_cast<i8>(0),
                static_cast<i8>(0)
            };
            emit_row(act_id, row);
        };
        for (int t37 = 0; t37 < kTileTypesWithRed; ++t37) {
            const int f = tile_face(t37);
            if (state.legal_action_mask[t37] != 0U &&
                ((riichi_tenpai_mask >> static_cast<u32>(f)) & 1ULL) != 0ULL) {
                emit_riichi(kActionRiichiDiscardFirst + t37, t37, static_cast<i8>(0));
            }
        }
        const int ld = static_cast<int>(state.round.last_draw);
        if (state.legal_action_mask[kActionTsumogiri] != 0U && ld >= 0 && ld < kTileTypesWithRed &&
            ((riichi_tenpai_mask >> static_cast<u32>(tile_face(ld))) & 1ULL) != 0ULL) {
            emit_riichi(kActionRiichiTsumogiri, ld, static_cast<i8>(1));
        }
    }
    return count;
}

// Strictly order-invariant 160-float privileged critic features + B1/B2a/B2b ground truth.
inline void extract_priv_and_belief_v71(
    const State& state,
    float* priv_out_160,
    BeliefTargetsV71* belief_out,
    const Tables* tables_opt = nullptr
) noexcept {
    using namespace token_wire_detail;
    using namespace v71_detail;
    const int actor = static_cast<int>(state.current_player);
    bool opp_cw[kPlayers][kTileTypes] = {};
    for (int p = 0; p < kPlayers; ++p) {
        if (tables_opt != nullptr && state.round.kan_declared != 0 &&
            p == static_cast<int>(state.round.last_player)) {
            hand_can_win_all(*tables_opt, state.players.hand_with_red[p], opp_cw[p]);
        } else {
            for (int f = 0; f < kTileTypes; ++f) {
                opp_cw[p][f] = state.players.can_win[p][f];
            }
        }
    }
    int pub_cnt[kTileTypes] = {};
    int pub_red[3] = {};
    int dora_mult[kTileTypes] = {};
    int ura_mult[kTileTypes] = {};
    int ura_cnt = 0;
    for (int i = 0; i < kMaxDoraIndicators; ++i) {
        const int ind = static_cast<int>(state.round.dora_indicators[i]);
        if (ind >= 0) {
            const int f = tile_face(ind);
            ++pub_cnt[f];
            if (is_red_tile_id(ind)) {
                pub_red[f / 9] = 1;
            }
            ++dora_mult[dora_of_indicator(f)];
        }
        const int ura = static_cast<int>(state.round.ura_dora_indicators[i]);
        if (ura >= 0) {
            ++ura_cnt;
            ++ura_mult[dora_of_indicator(tile_face(ura))];
        }
    }
    for (int p = 0; p < kPlayers; ++p) {
        const int dcnt = static_cast<int>(state.players.discard_counts[p]);
        for (int s = 0; s < dcnt && s < kMaxRiverTiles; ++s) {
            const u16 e = state.players.river[p][s];
            if (e != kEmptyRiver && (e & kRiverGrayBit) == 0U) {
                const int t = static_cast<int>(e & kRiverTileMask);
                const int f = tile_face(t);
                ++pub_cnt[f];
                if (is_red_tile_id(t)) {
                    pub_red[f / 9] = 1;
                }
            }
        }
        for (int s = 0; s < kMaxMelds; ++s) {
            MeldInfo m;
            decode_meld(state, p, s, m);
            for (int ts = 0; !m.empty && ts < 4; ++ts) {
                if (m.present[ts]) {
                    ++pub_cnt[m.face[ts]];
                    if (m.red[ts]) {
                        pub_red[m.face[ts] / 9] = 1;
                    }
                }
            }
        }
    }
    if (priv_out_160 != nullptr) {
        std::memset(priv_out_160, 0, static_cast<std::size_t>(kPrivFeatDimV71) * sizeof(float));
        int all_hand_red = 0;
        for (int p = 0; p < kPlayers; ++p) {
            for (int r = 0; r < 3; ++r) {
                all_hand_red += static_cast<int>(state.players.hand_with_red[p][kTileTypes + r]);
            }
        }
        for (int rel = 1; rel <= 3; ++rel) {
            const int opp = (actor + rel) & 3;
            for (int f = 0; f < kTileTypes; ++f) {
                priv_out_160[(rel - 1) * kTileTypes + f] =
                    static_cast<float>(state.players.hand[opp][f]) * 0.25F;
            }
        }
        for (int f = 0; f < kTileTypes; ++f) {
            int sh = 0;
            for (int p = 0; p < kPlayers; ++p) {
                sh += static_cast<int>(state.players.hand[p][f]);
            }
            priv_out_160[102 + f] =
                static_cast<float>(clamp_int(4 - sh - pub_cnt[f], 0, 4)) * 0.25F;
        }
        for (int rel = 0; rel < kPlayers; ++rel) {
            const int seat = (actor + rel) & 3;
            int uh = 0;
            for (int f = 0; f < kTileTypes; ++f) {
                uh += static_cast<int>(state.players.hand[seat][f]) * ura_mult[f];
            }
            for (int s = 0; s < kMaxMelds; ++s) {
                MeldInfo m;
                decode_meld(state, seat, s, m);
                for (int ts = 0; !m.empty && ts < 4; ++ts) {
                    uh += m.present[ts] ? ura_mult[m.face[ts]] : 0;
                }
            }
            priv_out_160[136 + rel] = fmin_f32(2.0F, static_cast<float>(uh) * 0.125F);
        }
        priv_out_160[140] = fdiv_exact(static_cast<float>(ura_cnt), 5.0F);
        for (int rel = 1; rel <= 3; ++rel) {
            const int opp = (actor + rel) & 3;
            const int base = 141 + (rel - 1) * 6;
            const int opp_reds = static_cast<int>(state.players.hand_with_red[opp][34]) +
                static_cast<int>(state.players.hand_with_red[opp][35]) +
                static_cast<int>(state.players.hand_with_red[opp][36]);
            int opp_dora = 0;
            bool tenpai = false;
            int live_waits = 0;
            int deal_in = 0;
            for (int f = 0; f < kTileTypes; ++f) {
                opp_dora += static_cast<int>(state.players.hand[opp][f]) * dora_mult[f];
                if (opp_cw[opp][f]) {
                    tenpai = true;
                    live_waits += 4 -
                        clamp_int(static_cast<int>(state.players.hand[actor][f]) + pub_cnt[f],
                                  0,
                                  4);
                    deal_in += static_cast<int>(state.players.hand[actor][f]);
                }
            }
            priv_out_160[base + 0] = fdiv_exact(static_cast<float>(opp_reds), 3.0F);
            priv_out_160[base + 1] = fmin_f32(2.0F, static_cast<float>(opp_dora) * 0.125F);
            priv_out_160[base + 2] = tenpai ? 1.0F : 0.0F;
            priv_out_160[base + 3] =
                fmin_f32(1.5F, static_cast<float>(live_waits) * (1.0F / 16.0F));
            priv_out_160[base + 4] = is_furiten(state.players, opp) ? 1.0F : 0.0F;
            priv_out_160[base + 5] = fdiv_exact(static_cast<float>(deal_in), 14.0F);
        }
        priv_out_160[159] = fdiv_exact(
            static_cast<float>(
                clamp_int(3 - all_hand_red - pub_red[0] - pub_red[1] - pub_red[2], 0, 3)
            ),
            3.0F
        );
    }
    if (belief_out != nullptr) {
        for (int f = 0; f < kTileTypes; ++f) {
            const int seen =
                clamp_int(static_cast<int>(state.players.hand[actor][f]) + pub_cnt[f], 0, 4);
            if (seen >= 4) {
                belief_out->b1_owner[f] = 255U;
            } else {
                const int c1 = static_cast<int>(state.players.hand[(actor + 1) & 3][f]);
                const int c2 = static_cast<int>(state.players.hand[(actor + 2) & 3][f]);
                const int c3 = static_cast<int>(state.players.hand[(actor + 3) & 3][f]);
                if (c1 == 0 && c2 == 0 && c3 == 0) {
                    belief_out->b1_owner[f] = 0U;
                } else {
                    u8 best = 1U;
                    int bc = c1;
                    if (c2 > bc) {
                        best = 2U;
                        bc = c2;
                    }
                    if (c3 > bc) {
                        best = 3U;
                    }
                    belief_out->b1_owner[f] = best;
                }
            }
        }
        for (int rel = 1; rel <= 3; ++rel) {
            const int opp = (actor + rel) & 3;
            u64 wmask = 0ULL;
            for (int f = 0; f < kTileTypes; ++f) {
                if (opp_cw[opp][f]) {
                    wmask |= 1ULL << static_cast<u32>(f);
                }
            }
            belief_out->b2b_waits[rel - 1] = wmask;
            belief_out->b2a_tenpai[rel - 1] = wmask != 0ULL ? 1U : 0U;
        }
    }
}

inline void extract_priv_features_v71(
    const State& state,
    float* priv_out_160,
    const Tables* tables_opt = nullptr
) noexcept {
    extract_priv_and_belief_v71(state, priv_out_160, nullptr, tables_opt);
}

inline void extract_belief_targets_v71(
    const State& state,
    BeliefTargetsV71& out,
    const Tables* tables_opt = nullptr
) noexcept {
    extract_priv_and_belief_v71(state, nullptr, &out, tables_opt);
}

MAHCU_HD inline void encode_b3_target_v71(
    int delta_pts,
    bool actor_won,
    bool actor_dealt_in,
    bool any_won,
    float& out_delta,
    u8& out_outcome
) noexcept {
    out_delta = v71_detail::clampf(
        v71_detail::fdiv_exact(static_cast<float>(delta_pts), 24000.0F),
        -1.0F,
        1.0F
    );
    out_outcome = actor_won ? 0U : (actor_dealt_in ? 1U : (any_won ? 2U : 3U));
}

struct CompactArchiveViews;
struct PacketV71DenseViews;
struct PrivBeliefV71Views;

namespace fast {
struct DeviceBatch;
}

namespace cuda_detail {

void launch_packet_v71_shanten_fast(
    const fast::DeviceBatch& batch,
    Tables tables,
    ShantenOutV71* out,
    const u8* public_view_mask,
    void* stream
);

void launch_packet_v71_shanten_state(
    const State* states,
    int games,
    Tables tables,
    ShantenOutV71* out,
    const u8* public_view_mask,
    void* stream
);

void launch_packet_v71_core_compact_fast(
    const fast::DeviceBatch& batch,
    const ShantenOutV71* shanten_in,
    const CompactArchiveViews& archive,
    const RuleConfig& rules,
    const u8* public_view_mask,
    void* stream
);

void launch_packet_v71_core_dense_fast(
    const fast::DeviceBatch& batch,
    const ShantenOutV71* shanten_in,
    const PacketV71DenseViews& views,
    const RuleConfig& rules,
    void* stream
);

void launch_packet_v71_core_dense_state(
    const State* states,
    int games,
    const ShantenOutV71* shanten_in,
    const PacketV71DenseViews& views,
    const RuleConfig& rules,
    void* stream
);

void launch_extract_v71_priv_and_belief_fast(
    const fast::DeviceBatch& batch,
    Tables tables,
    const PrivBeliefV71Views& views,
    void* stream
);

void launch_extract_v71_priv_and_belief_state(
    const State* states,
    int games,
    Tables tables,
    const PrivBeliefV71Views& views,
    void* stream
);

}  // namespace cuda_detail

}  // namespace mahcu
