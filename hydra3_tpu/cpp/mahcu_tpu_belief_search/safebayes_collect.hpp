#pragma once

#include "live_wall_le3.hpp"

namespace hydra3::tpu_host {

struct SafeBayesRiichiBatchResult {
    int G = 0;
    int K = 0;
    int n_items = 0;
    int wire_version = kWireVersionV72;
    int max_events = kMaxEventsV72;
    AlignedSlab<u16> tok_pad128_u16;  // [n_items, 39, 128]
    AlignedSlab<u32> events_u32;  // [n_items, max_events]
    AlignedSlab<i32> event_lens;  // [n_items]
    AlignedSlab<i8> desc_bk;  // [n_items, 32, 16]
    AlignedSlab<i32> legal_counts;  // [n_items]
    AlignedSlab<u16> tok_ext_u16;  // [n_items, 39, 16] if wire_has_tok_ext else empty
    AlignedSlab<u16> cand_feat_u16;  // [n_items, 32, 16] if wire_has_cand_feat else empty
    AlignedSlab<i32> item_g;  // [n_items]
    AlignedSlab<i32> item_k;  // [n_items]
    AlignedSlab<i32> target_c_idx;  // [n_items] (-1 if invalid or not found)
    AlignedSlab<u8> has_riichi_mask;  // [G] bitmask over rel_o in {1,2,3} (bit rel_o-1)
    AlignedSlab<float> post_tR_furiten_pen;  // [G, K]
};

namespace safebayes_detail {

struct ActivePair {
    int g = 0;
    int rel_o = 0;  // 1, 2, or 3
    int opp = 0;  // absolute seat (hero + rel_o) & 3
    bool is_last_disc = false;  // true iff valid == kSnapLastDiscard (non-Riichi t_last -> t)
    bool is_after_call = false;  // true iff post-Pon/Chi discard (last_draw == -1, kuikae)
    RiichiSnapSlot snap{};
    std::array<u32, kMaxEventsV73> events{};
    int ev_len = 0;
    u64 own_disc_mask_at_tR = 0ULL;
    u64 post_tR_genb = 0ULL;
};

struct GameGenbInfo {
    u64 cur_genb[3] = {};
    int cur_rmask = 0;
};

inline void collect_safebayes_pairs(
    const State* roots,
    int G,
    const u8* snaps_bytes,
    bool include_last_disc,
    int last_disc_min_turn,
    bool is_v73,
    const RuleConfig& rules,
    SafeBayesRiichiBatchResult& out,
    std::vector<ActivePair>& pairs,
    std::vector<GameGenbInfo>& game_genb
) {
    constexpr std::size_t kSlotBytes = sizeof(RiichiSnapSlot);
    constexpr std::size_t kValidOff = offsetof(RiichiSnapSlot, valid);
    static_assert(sizeof(PublicEventV72) == sizeof(u32), "PublicEventV72 must be 4 bytes");

    // Step 1 + Step 2: collect active (g, rel_o) pairs and precompute events +
    // masks once per pair.
    for (int g = 0; g < G; ++g) {
        const auto gu = static_cast<std::size_t>(g);
        const State& cur_root = roots[g];
        if (cur_root.terminated) {
            continue;
        }
        const int hero = static_cast<int>(cur_root.current_player) & 3;
        bool computed_genb = false;

        for (int rel_o = 1; rel_o <= 3; ++rel_o) {
            const int opp = (hero + rel_o) & 3;
            const std::size_t slot_off = (gu * 4U + static_cast<std::size_t>(opp)) * kSlotBytes;
            const u8 slot_valid = snaps_bytes[slot_off + kValidOff];
            const bool is_opp_riichi =
                cur_root.players.riichi[opp] || cur_root.players.riichi_declared[opp];

            bool use_riichi_snap = false;
            bool use_last_disc_snap = false;
            if (is_opp_riichi) {
                if (slot_valid == hydra3::tpu::kSnapRiichi) {
                    use_riichi_snap = true;
                }
            } else if (include_last_disc && slot_valid == hydra3::tpu::kSnapLastDiscard) {
                use_last_disc_snap = true;
            }
            if (!use_riichi_snap && !use_last_disc_snap) {
                continue;
            }

            RiichiSnapSlot snap{};
            std::memcpy(&snap, snaps_bytes + slot_off, kSlotBytes);
            if (snap.state.players.meld_counts[opp] != cur_root.players.meld_counts[opp]) {
                continue;
            }
            if (use_last_disc_snap) {
                if (snap.state.players.n_kan[opp] != cur_root.players.n_kan[opp]) {
                    continue;
                }
                const int mc_cur = static_cast<int>(cur_root.players.meld_counts[opp]);
                const int dc_cur = static_cast<int>(cur_root.players.discard_counts[opp]);
                const bool is_tg = (snap.is_tsumogiri != 0U);
                const bool pass_threat = (mc_cur >= 2) || (mc_cur == 1 && !is_tg) ||
                    (mc_cur == 0 && !is_tg && dc_cur >= last_disc_min_turn);
                if (!pass_threat) {
                    continue;
                }
            }

            if (!computed_genb) {
                int unseen_tmp[37] = {};
                int zone_tmp[4] = {};
                belief_detail::collect_public_unseen(
                    cur_root,
                    rules,
                    hero,
                    unseen_tmp,
                    zone_tmp,
                    game_genb[gu].cur_genb,
                    game_genb[gu].cur_rmask
                );
                computed_genb = true;
            }
            out.has_riichi_mask.ptr[gu] = static_cast<u8>(
                out.has_riichi_mask.ptr[gu] |
                static_cast<u8>(1U << static_cast<unsigned int>(rel_o - 1))
            );

            ActivePair pair{};
            pair.g = g;
            pair.rel_o = rel_o;
            pair.opp = opp;
            pair.is_last_disc = use_last_disc_snap;
            if (use_last_disc_snap) {
                bool after_call = ((snap.pad & hydra3::tpu::kSnapFlagAfterCall) != 0U);
                if (!after_call && snap.is_tsumogiri == 0U && snap.state.round.last_draw < 0 &&
                    snap.state.round.round_step > 0 && !snap.state.round.history_overflow) {
                    const int last_ix = std::min<int>(
                                            static_cast<int>(snap.state.round.round_step),
                                            kActionHistoryLength
                                        ) -
                        1;
                    const int last_pl =
                        static_cast<int>(snap.state.round.action_history[0][last_ix]);
                    const int last_act =
                        static_cast<int>(snap.state.round.action_history[1][last_ix]) & 0x7F;
                    if (last_pl == opp &&
                        (last_act == kActionPon || last_act == kActionPonRed ||
                         is_chi_action(last_act))) {
                        after_call = true;
                    }
                }
                pair.is_after_call = after_call;
            }
            pair.snap = snap;
            pair.snap.state.current_player = static_cast<i8>(opp);

            if (is_v73) {
                PublicEventV72 ev_tmp[kMaxEventsV73];
                pair.ev_len = encode_public_events_v73(pair.snap.state, ev_tmp);
                if (pair.ev_len > 0) {
                    std::memcpy(
                        pair.events.data(),
                        ev_tmp,
                        static_cast<std::size_t>(pair.ev_len) * sizeof(u32)
                    );
                }
            } else {
                PublicEventV72 ev_tmp[kMaxEventsV72];
                pair.ev_len = encode_public_events_v72(pair.snap.state, ev_tmp);
                if (pair.ev_len > 0) {
                    std::memcpy(
                        pair.events.data(),
                        ev_tmp,
                        static_cast<std::size_t>(pair.ev_len) * sizeof(u32)
                    );
                }
            }

            u64 own_disc = 0ULL;
            const int dc_tR = std::min<int>(
                static_cast<int>(pair.snap.state.players.discard_counts[opp]),
                kMaxRiverTiles
            );
            for (int i = 0; i < dc_tR; ++i) {
                const u16 e = pair.snap.state.players.river[opp][i];
                if (e != kEmptyRiver) {
                    const int t = static_cast<int>(e & kRiverTileMask);
                    if (t >= 0 && t < kTileTypesWithRed) {
                        own_disc |= 1ULL << static_cast<u32>(to_tile_type(t));
                    }
                }
            }
            belief_detail::for_each_river_overflow_discard(
                pair.snap.state,
                opp,
                [&](int t, bool /*claimed*/) {
                    if (t >= 0 && t < kTileTypesWithRed) {
                        own_disc |= 1ULL << static_cast<u32>(to_tile_type(t));
                    }
                }
            );
            pair.own_disc_mask_at_tR = own_disc;
            if (!pair.is_last_disc) {
                const u64 decl_bit = (pair.snap.d_tile37 < mahcu::kTileTypesWithRed)
                    ? (1ULL << static_cast<u32>(
                           mahcu::to_tile_type(static_cast<int>(pair.snap.d_tile37))
                       ))
                    : 0ULL;
                pair.post_tR_genb = game_genb[gu].cur_genb[rel_o - 1] & ~(own_disc | decl_bit);
            } else {
                pair.post_tR_genb = 0ULL;
            }
            pairs.push_back(std::move(pair));
        }
    }
}

}  // namespace safebayes_detail

}  // namespace hydra3::tpu_host
