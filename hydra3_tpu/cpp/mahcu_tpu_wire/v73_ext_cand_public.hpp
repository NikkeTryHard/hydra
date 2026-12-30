#pragma once

#include "v73_ext_cand_work.hpp"

namespace hydra3::tpu_host {

HYDRA3_TPU_ALWAYS_INLINE bool EncodeV73ExtAndCandFeatWork::stage1() noexcept {
    using namespace token_wire_detail;
    using namespace v71_detail;
    if (out_tok_ext_39x16 != nullptr) {
        std::memset(
            out_tok_ext_39x16,
            0,
            static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
        );
    }
    if (out_cand_feat_32x16 != nullptr) {
        std::memset(
            out_cand_feat_32x16,
            0,
            static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
        );
    }
    if (out_tok_ext_39x16 == nullptr && out_cand_feat_32x16 == nullptr) {
        return false;
    }
    do_cand = (desc_bk_32x16 != nullptr && legal_count > 0 && tables.valid());
    if (out_tok_ext_39x16 == nullptr && !do_cand) {
        return false;
    }

    actor = clamp_int(static_cast<int>(state.current_player), 0, kPlayers - 1);
    dealer = clamp_int(static_cast<int>(state.round.dealer), 0, kPlayers - 1);
    round_idx = static_cast<int>(state.round.round);
    round_wind = (round_idx / 4) % 4;
    rlim = static_cast<int>(state.round.round_limit);
    actor_sw = static_cast<int>(state.round.seat_wind[actor]) & 3;
    actor_mc = clamp_int(static_cast<int>(state.players.meld_counts[actor]), 0, kMaxMelds);
    actor_concealed = (state.players.is_hand_concealed[actor] != 0);
    actor_riichi = (state.players.riichi[actor] != 0);
    active = (state.terminated == 0 && state.truncated == 0);
    target = static_cast<int>(state.round.target);
    wall_rem = clamp_int(
        static_cast<int>(state.round.next_deck_ix) - static_cast<int>(state.round.last_deck_ix) + 1,
        0,
        70
    );
    const int next_draw_seat = (target >= 0 && state.round.last_player >= 0)
        ? ((static_cast<int>(state.round.last_player) + 1) & 3)
        : ((actor + 1) & 3);
    hero_draws_left = (wall_rem + 3 - ((actor - next_draw_seat) & 3)) / 4;
    const int n_dora =
        clamp_int(1 + static_cast<int>(state.round.n_kan_doras), 1, kMaxDoraIndicators);
    const int rstep = clamp_int(static_cast<int>(state.round.round_step), 0, kActionHistoryLength);

    use_shared = (v73_shared_opt != nullptr) && v73_shared_opt->valid &&
        (v73_shared_opt->public_view == public_view) && (v73_shared_opt->actor == actor);
    use_shared_seen = use_shared && v73_shared_opt->seen_exact;

    // 1..3. Strictly public visible tile counts, omote dora, action history, rivers & melds.
    // Reuses V72SharedForV73 when called right after encode_actor_tokens_v72_fast, or runs a
    // single fused river+meld pass when called standalone.

    u64 passed_mask[3] = {0ULL, 0ULL, 0ULL};
    u64 post_riichi_disc[kPlayers] = {0ULL, 0ULL, 0ULL, 0ULL};

    int first_pr_slot[kPlayers] = {999, 999, 999, 999};

    if (use_shared) {
        std::memcpy(passed_mask, v73_shared_opt->passed_mask, sizeof(passed_mask));
        std::memcpy(post_riichi_disc, v73_shared_opt->post_riichi_disc, sizeof(post_riichi_disc));
        std::memcpy(pc_tsumo_streak, v73_shared_opt->pc_tsumo_streak, sizeof(pc_tsumo_streak));
        std::memcpy(first_pr_slot, v73_shared_opt->first_pr_slot, sizeof(first_pr_slot));
        std::memcpy(own_disc_mask, v73_shared_opt->own_disc_mask, sizeof(own_disc_mask));
        std::memcpy(riichi_disc_slot, v73_shared_opt->riichi_disc_slot, sizeof(riichi_disc_slot));
        std::memcpy(suit_disc_cnt, v73_shared_opt->suit_disc_cnt, sizeof(suit_disc_cnt));
        std::memcpy(
            seat_post_riichi_push,
            v73_shared_opt->seat_post_riichi_push,
            sizeof(seat_post_riichi_push)
        );
        std::memcpy(open_mc, v73_shared_opt->open_mc, sizeof(open_mc));
        std::memcpy(genbutsu_full, v73_shared_opt->genbutsu_full, sizeof(genbutsu_full));
        std::memcpy(sl_opp, v73_shared_opt->sl_opp, sizeof(sl_opp));
        std::memcpy(order, v73_shared_opt->order, sizeof(order));
        hero_rank = v73_shared_opt->hero_rank;
        dora_mask = v73_shared_opt->dora_mask;
        std::memcpy(omote_dora, v73_shared_opt->omote_dora, sizeof(omote_dora));
        if (use_shared_seen) {
            std::memcpy(seen, v73_shared_opt->seen, sizeof(seen));
            pub_red_mask = v73_shared_opt->pub_red_mask;
        }
    }

    if (!use_shared) {
        for (int d = 0; d < n_dora; ++d) {
            const int di = static_cast<int>(state.round.dora_indicators[d]);
            if (di >= 0 && di < kTileTypesWithRed) {
                const int dif = to_tile_type(di);
                ++seen[dif];
                if (rules.use_red_fives && is_red_tile(di) && dif < 27) {
                    pub_red_mask |= 1U << static_cast<u32>(dif / 9);
                }
                const int df = v72_detail::dora_next_face(dif);
                dora_mask |= 1ULL << static_cast<u32>(df);
                ++omote_dora[df];
            }
        }

        int r_idx[kPlayers] = {
            static_cast<int>(state.players.discard_counts[0]),
            static_cast<int>(state.players.discard_counts[1]),
            static_cast<int>(state.players.discard_counts[2]),
            static_cast<int>(state.players.discard_counts[3])
        };
        u32 passed_done = 0U;
        u64 seen_discs = 0ULL;
        u8 seen_call_bwd[kPlayers] = {0U, 0U, 0U, 0U};
        u8 streak_done[kPlayers] = {0U, 0U, 0U, 0U};
        bool found_hist_riichi = false;

        const bool claim_disc_win =
            (target >= 0 && !state.round.kan_declared && state.round.last_player >= 0 &&
             state.round.last_player < kPlayers);
        const int claim_last_p = claim_disc_win ? static_cast<int>(state.round.last_player) : -1;
        const int claim_dist_actor = claim_disc_win ? ((actor - claim_last_p) & 3) : 0;

        for (int stp = rstep - 1; stp >= 0; --stp) {
            const int a = static_cast<int>(state.round.action_history[0][stp]);
            if (a < 0 || a >= kPlayers) {
                continue;
            }
            const int act = static_cast<int>(state.round.action_history[1][stp]) & 0x7F;
            const int tg = static_cast<int>(state.round.action_history[2][stp]);
            const bool is_disc = (act >= 0 && act < kTileTypesWithRed) || act == kActionTsumogiri;
            const bool is_call =
                (act >= kActionPon && act <= kActionChiRRed) || is_self_kan_action(act);
            if (is_disc) {
                int tile = -1;
                bool is_tsumo = (tg == 1 || act == kActionTsumogiri);
                if (r_idx[a] > 0) {
                    --r_idx[a];
                    if (r_idx[a] < kMaxRiverTiles) {
                        const u16 rv = state.players.river[a][r_idx[a]];
                        tile = river_tile(rv);
                        if (tile >= 0) {
                            is_tsumo = river_is_tsumogiri(rv);
                        }
                    }
                }
                if (tile < 0 && act >= 0 && act < kTileTypesWithRed) {
                    tile = act;
                }
                const bool is_live_claim_disc =
                    claim_disc_win && (stp == rstep - 1) && (a == claim_last_p);
                if (a != actor) {
                    const int o_a = (a - actor + 3) & 3;
                    passed_done |= 1U << static_cast<u32>(o_a);
                }
                if (tile >= 0 && tile < kTileTypesWithRed) {
                    const int face = to_tile_type(tile);
                    const u64 fbit = 1ULL << static_cast<u32>(face);
                    for (int o = 0; o < 3; ++o) {
                        if (((passed_done >> static_cast<u32>(o)) & 1U) == 0U) {
                            if (is_live_claim_disc) {
                                const int op = (actor + 1 + o) & 3;
                                const int dist_op = (op - claim_last_p) & 3;
                                if (dist_op > 0 && dist_op < claim_dist_actor) {
                                    passed_mask[o] |= fbit;
                                }
                            } else {
                                passed_mask[o] |= fbit;
                            }
                        }
                    }
                    if (!is_live_claim_disc) {
                        seen_discs |= fbit;
                    }
                    if (seen_call_bwd[a] == 0U) {
                        if (is_tsumo) {
                            if (streak_done[a] == 0U) {
                                ++pc_tsumo_streak[a];
                            }
                        } else {
                            streak_done[a] = 1U;
                        }
                    }
                }
            } else if (is_call) {
                if (a != actor) {
                    const int o_a = (a - actor + 3) & 3;
                    passed_done |= 1U << static_cast<u32>(o_a);
                }
                seen_call_bwd[a] = 1U;
                streak_done[a] = 1U;
            } else if (act == kActionRiichi) {
                if (post_riichi_disc[a] == 0ULL) {
                    post_riichi_disc[a] = seen_discs;
                }
                found_hist_riichi = true;
                for (int q = 0; q < kPlayers; ++q) {
                    first_pr_slot[q] = r_idx[q] + ((q == a) ? 1 : 0);
                }
            }
        }

        if (!found_hist_riichi) {
            int best_rt = 999;
            int best_off = kPlayers;
            for (int off = 0; off < kPlayers; ++off) {
                const int p = (dealer + off) % kPlayers;
                const int dc = static_cast<int>(state.players.discard_counts[p]);
                for (int s = 0; s < dc && s < kMaxRiverTiles; ++s) {
                    if (river_is_riichi(state.players.river[p][s])) {
                        if (s < best_rt) {
                            best_rt = s;
                            best_off = off;
                        }
                        break;
                    }
                }
            }
            if (best_rt < 999) {
                for (int off = 0; off < kPlayers; ++off) {
                    const int p = (dealer + off) % kPlayers;
                    first_pr_slot[p] = (off > best_off) ? best_rt : (best_rt + 1);
                }
            }
        }

        // Single fused pass over all 4 players' rivers & melds for seen, pub_red_mask,
        // own_disc_mask, suit_disc_cnt, riichi_disc_slot, seat_post_riichi_push, and open_mc.
        for (int p = 0; p < kPlayers; ++p) {
            const int mc = static_cast<int>(state.players.meld_counts[p]);
            for (int m = 0; m < mc && m < kMaxMelds; ++m) {
                const u16 mw = state.players.melds[p][m];
                if (meld_is_empty(mw)) {
                    continue;
                }
                if (!meld_is_closed_kan(mw)) {
                    ++open_mc[p];
                }
                const int tf = meld_target_type(mw);
                if (meld_is_chi(mw)) {
                    const int lo = clamp_int(tf - chi_index(meld_action(mw)), 0, 31);
                    ++seen[lo];
                    ++seen[lo + 1];
                    ++seen[lo + 2];
                } else if (tf >= 0 && tf < kTileTypes) {
                    seen[tf] += meld_is_kan(mw) ? 4 : 3;
                }
                if (rules.use_red_fives && meld_contains_red(mw) && tf >= 0 && tf < 27) {
                    pub_red_mask |= 1U << static_cast<u32>(tf / 9);
                }
            }
            if (open_mc[p] == 0) {
                pc_tsumo_streak[p] = 0;
            }
            const int dc = static_cast<int>(state.players.discard_counts[p]);
            for (int s = 0; s < dc && s < kMaxRiverTiles; ++s) {
                const u16 rv = state.players.river[p][s];
                const int tile = river_tile(rv);
                if (tile < 0) {
                    continue;
                }
                const int f = to_tile_type(tile);
                if (rv != kEmptyRiver && !river_is_called_away(rv) && tile < kTileTypesWithRed) {
                    ++seen[f];
                    if (rules.use_red_fives && is_red_tile(tile) && f < 27) {
                        pub_red_mask |= 1U << static_cast<u32>(f / 9);
                    }
                }
                own_disc_mask[p] |= 1ULL << static_cast<u32>(f);
                ++suit_disc_cnt[p][f < 27 ? (f / 9) : 3];
                if (river_is_riichi(rv)) {
                    riichi_disc_slot[p] = s;
                }
                if (s >= first_pr_slot[p] && !river_is_tsumogiri(rv)) {
                    ++seat_post_riichi_push[p];
                }
            }
        }
        if (!public_view) {
            for (int f = 0; f < kTileTypes; ++f) {
                seen[f] += static_cast<int>(state.players.hand[actor][f]);
            }
        }
        for (int o = 0; o < 3; ++o) {
            const int op = (actor + 1 + o) & 3;
            genbutsu_full[o] = own_disc_mask[op] |
                (state.players.riichi[op] ? post_riichi_disc[op] : 0ULL) | passed_mask[o];
            sl_opp[o] = v72_detail::compute_score_ladder(
                state.round.score,
                state.round.init_wind,
                dealer,
                static_cast<int>(state.round.kyotaku),
                static_cast<int>(state.round.honba),
                actor,
                op
            );
        }
        rank_order(state.round, order);
        hero_rank = v72_detail::seat_rank_exact(state.round.score, state.round.init_wind, actor);
    } else if (!use_shared_seen) {
        for (int d = 0; d < n_dora; ++d) {
            const int di = static_cast<int>(state.round.dora_indicators[d]);
            if (di >= 0 && di < kTileTypesWithRed) {
                const int dif = to_tile_type(di);
                ++seen[dif];
                if (rules.use_red_fives && is_red_tile(di) && dif < 27) {
                    pub_red_mask |= 1U << static_cast<u32>(dif / 9);
                }
            }
        }
        for (int p = 0; p < kPlayers; ++p) {
            const int dc = static_cast<int>(state.players.discard_counts[p]);
            for (int s = 0; s < dc && s < kMaxRiverTiles; ++s) {
                const u16 rv = state.players.river[p][s];
                if (rv != kEmptyRiver && !river_is_called_away(rv)) {
                    const int t = river_tile(rv);
                    if (t >= 0 && t < kTileTypesWithRed) {
                        const int f = to_tile_type(t);
                        ++seen[f];
                        if (rules.use_red_fives && is_red_tile(t) && f < 27) {
                            pub_red_mask |= 1U << static_cast<u32>(f / 9);
                        }
                    }
                }
            }
            const int mc = static_cast<int>(state.players.meld_counts[p]);
            for (int m = 0; m < mc && m < kMaxMelds; ++m) {
                const u16 mw = state.players.melds[p][m];
                if (meld_is_empty(mw)) {
                    continue;
                }
                const int tf = meld_target_type(mw);
                if (meld_is_chi(mw)) {
                    const int lo = clamp_int(tf - chi_index(meld_action(mw)), 0, 31);
                    ++seen[lo];
                    ++seen[lo + 1];
                    ++seen[lo + 2];
                } else if (tf >= 0 && tf < kTileTypes) {
                    seen[tf] += meld_is_kan(mw) ? 4 : 3;
                }
                if (rules.use_red_fives && meld_contains_red(mw) && tf >= 0 && tf < 27) {
                    pub_red_mask |= 1U << static_cast<u32>(tf / 9);
                }
            }
        }
        if (!public_view) {
            for (int f = 0; f < kTileTypes; ++f) {
                seen[f] += static_cast<int>(state.players.hand[actor][f]);
            }
        }
    }

    for (int f = 0; f < kTileTypes; ++f) {
        seen[f] = clamp_int(seen[f], 0, 4);
        live_or_unseen[f] = clamp_int(4 - seen[f], 0, 4);
        unseen_total += live_or_unseen[f];
    }

    // Forward pass over action_history to count per-seat post-open-call tedashi discards
    // ONLY when at least one player has opened a meld (skipped on ~60% of turns!).

    if ((open_mc[0] | open_mc[1] | open_mc[2] | open_mc[3]) != 0) {
        u8 seat_opened_fwd[kPlayers] = {};
        for (int stp = 0; stp < rstep; ++stp) {
            const int a = static_cast<int>(state.round.action_history[0][stp]);
            if (a < 0 || a >= kPlayers) {
                continue;
            }
            const int act = static_cast<int>(state.round.action_history[1][stp]) & 0x7F;
            const int tg = static_cast<int>(state.round.action_history[2][stp]);
            if (act >= kActionPon && act <= kActionChiRRed) {
                seat_opened_fwd[a] = 1U;
            } else if (
                seat_opened_fwd[a] != 0U && ((act >= 0 && act < kTileTypesWithRed) && tg != 1)
            ) {
                ++seat_post_call_ted[a];
            }
        }
    }

    if (!public_view && active) {
        for (int f = 0; f < kTileTypes; ++f) {
            if (state.players.hand[actor][f] > 0) {
                hero_held_mask |= 1ULL << static_cast<u32>(f);
            }
        }
    }

    return true;
}

}  // namespace hydra3::tpu_host
