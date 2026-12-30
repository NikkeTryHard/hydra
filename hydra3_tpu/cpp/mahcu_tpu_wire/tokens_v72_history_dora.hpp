#pragma once

#include "tokens_v72_work.hpp"

namespace hydra3::tpu_host {

HYDRA3_TPU_ALWAYS_INLINE void EncodeActorTokensV72Work::stage2() noexcept {
    using namespace token_wire_detail;
    using namespace v71_detail;
    int opp_first_slot[3][kTileTypes];
    int opp_post_riichi_ted[3][kTileTypes] = {};
    int opp_post_riichi_tsumo[3][kTileTypes] = {};
    u8 opp_disc_red5[3][kTileTypes] = {};
    u8 opp_post_call_disc[3][kTileTypes] = {};
    int opp_riichi_decl_face[3] = {-1, -1, -1};
    int uncalled_pon_cnt[3][kTileTypes] = {};
    int uncalled_chi_cnt[3][kTileTypes] = {};
    float uncalled_recency[3][kTileTypes] = {};

    for (int r = 0; r < 3; ++r) {
        for (int f = 0; f < kTileTypes; ++f) {
            opp_first_slot[r][f] = -1;
        }
    }

    dealer = static_cast<int>(state.round.dealer);
    rstep = clamp_int(static_cast<int>(state.round.round_step), 0, kActionHistoryLength);

    int r_idx[kPlayers] = {
        static_cast<int>(state.players.discard_counts[0]),
        static_cast<int>(state.players.discard_counts[1]),
        static_cast<int>(state.players.discard_counts[2]),
        static_cast<int>(state.players.discard_counts[3])
    };
    u32 passed_done = 0U;

    u64 seen_discs = 0ULL;

    u8 seen_call[kPlayers] = {0U, 0U, 0U, 0U};
    u8 streak_done[kPlayers] = {0U, 0U, 0U, 0U};

    bool found_hist_riichi = false;

    const bool claim_disc_win =
        (state.round.target >= 0 && !state.round.kan_declared && state.round.last_player >= 0 &&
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
                if (seen_call[a] == 0U) {
                    if (is_tsumo) {
                        if (streak_done[a] == 0U) {
                            ++pc_tsumo_streak[a];
                        }
                    } else {
                        streak_done[a] = 1U;
                        has_pf_ted[a] = 1U;
                        pf_ted_mask[a] |= fbit;
                    }
                }
            }
        } else if (is_call) {
            if (a != actor) {
                const int o_a = (a - actor + 3) & 3;
                passed_done |= 1U << static_cast<u32>(o_a);
            }
            seen_call[a] = 1U;
            streak_done[a] = 1U;
        } else if (act == kActionRiichi) {
            if (riichi_step[a] < 0) {
                riichi_step[a] = stp;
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

    int seat_tsumo_streak[kPlayers] = {};
    int seat_post_call_streak[kPlayers] = {};

    int seat_red5_disc_cnt[kPlayers] = {};

    for (int rel = 0; rel < kPlayers; ++rel) {
        const int p = (actor + rel) & 3;
        const int dc = static_cast<int>(state.players.discard_counts[p]);
        const int mc = static_cast<int>(state.players.meld_counts[p]);
        for (int m = 0; m < mc && m < kMaxMelds; ++m) {
            const u16 mw = state.players.melds[p][m];
            if (!meld_is_empty(mw) && !meld_is_closed_kan(mw)) {
                ++open_mc[p];
            }
        }
        const bool opp_soto_threat = (rel >= 1) && (state.players.riichi[p] || open_mc[p] >= 2);
        int last_ted = -1;
        for (int s = 0; s < dc && s < kMaxRiverTiles; ++s) {
            const u16 rv = state.players.river[p][s];
            const int tile = river_tile(rv);
            if (tile < 0) {
                continue;
            }
            const int f = to_tile_type(tile);
            const bool tsumo = river_is_tsumogiri(rv);
            const bool rii = river_is_riichi(rv);
            const bool red = is_red_tile(tile);
            const bool called = river_is_called_away(rv);
            if (!tsumo) {
                last_ted = s;
            }
            if (red) {
                ++seat_red5_disc_cnt[p];
            }
            if (s >= first_pr_slot[p] && !tsumo) {
                ++seat_post_riichi_push[p];
            }
            if (rel >= 1) {
                const int o = rel - 1;
                ++opp_disc_cnt[o][f];
                if (opp_first_slot[o][f] < 0) {
                    opp_first_slot[o][f] = s;
                }
                if (s >= first_pr_slot[p]) {
                    if (tsumo) {
                        ++opp_post_riichi_tsumo[o][f];
                    } else {
                        ++opp_post_riichi_ted[o][f];
                    }
                }
                if (red) {
                    opp_disc_red5[o][f] = 1U;
                }
                if (rii) {
                    opp_riichi_decl_face[o] = f;
                }
                if (mc > 0 && s + 4 >= dc) {
                    opp_post_call_disc[o][f] = 1U;
                }
                if (opp_soto_threat && s < 6 && f < 27) {
                    const int rd = f % 9;
                    const int base = f - rd;
                    if (rd == 2 || rd == 3) {
                        for (int rr = 0; rr < rd; ++rr) {
                            early_soto_mask |= 1ULL << static_cast<u32>(base + rr);
                        }
                    } else if (rd == 5 || rd == 6) {
                        for (int rr = rd + 1; rr <= 8; ++rr) {
                            early_soto_mask |= 1ULL << static_cast<u32>(base + rr);
                        }
                    }
                }
            }
            if (!called) {
                const float rec = clampf(1.0F - static_cast<float>(dc - 1 - s) / 18.0F, 0.0F, 1.0F);
                const int shimo = (p + 1) & 3;
                for (int orel = 1; orel < kPlayers; ++orel) {
                    const int op = (actor + orel) & 3;
                    if (op == p || state.players.riichi[op]) {
                        continue;
                    }
                    ++uncalled_pon_cnt[orel - 1][f];
                    if (rec > uncalled_recency[orel - 1][f]) {
                        uncalled_recency[orel - 1][f] = rec;
                    }
                    if (op == shimo && f < 27) {
                        ++uncalled_chi_cnt[orel - 1][f];
                    }
                }
            }
        }
        seat_tsumo_streak[p] = (last_ted < 0) ? dc : (dc - 1 - last_ted);
        seat_post_call_streak[p] = (mc > 0) ? seat_tsumo_streak[p] : 0;
    }

    for (int f = 0; f < kTileTypes; ++f) {
        for (int o = 0; o < 3; ++o) {
            put(f, 64 + o, static_cast<float>(opp_disc_cnt[o][f]) * 0.25F);
            const int fs = opp_first_slot[o][f];
            put(f,
                67 + o,
                fs >= 0 ? clampf(1.0F - static_cast<float>(fs) / 18.0F, 0.0F, 1.0F) : 0.0F);
            put(f,
                70 + 2 * o,
                clampf(static_cast<float>(opp_post_riichi_ted[o][f]) * 0.25F, 0.0F, 1.0F));
            put(f,
                71 + 2 * o,
                clampf(static_cast<float>(opp_post_riichi_tsumo[o][f]) * 0.25F, 0.0F, 1.0F));
            put(f, 76 + o, opp_disc_red5[o][f] != 0U ? 1.0F : 0.0F);
            const float exp_cnt = clampf(
                static_cast<float>(uncalled_pon_cnt[o][f] + uncalled_chi_cnt[o][f]) * 0.25F,
                0.0F,
                1.0F
            );
            put(f, 79 + 2 * o, exp_cnt);
            put(f, 80 + 2 * o, uncalled_recency[o][f]);
            const int rf = opp_riichi_decl_face[o];
            float is_outer = 0.0F, is_matagi = 0.0F;
            if (rf >= 0 && rf < 27 && f < 27 && (rf / 9) == (f / 9)) {
                const int rr = rf % 9;
                const int fr = f % 9;
                const int diff = fr - rr;
                if ((rr <= 4 && fr < rr) || (rr >= 4 && fr > rr)) {
                    is_outer = 1.0F;
                }
                if (diff == -2 || diff == -1 || diff == 1 || diff == 2) {
                    is_matagi = 1.0F;
                }
            }
            put(f, 85 + 2 * o, is_outer);
            put(f, 86 + 2 * o, is_matagi);
            put(f, 91 + o, opp_post_call_disc[o][f] != 0U ? 1.0F : 0.0F);
        }
        put(f,
            94,
            (opp_post_call_disc[0][f] | opp_post_call_disc[1][f] | opp_post_call_disc[2][f])
                ? 1.0F
                : 0.0F);
        put(f, 95, v72_detail::is_green_face(f) ? 1.0F : 0.0F);
    }

    for (int rel = 0; rel < kPlayers; ++rel) {
        const int row = kTileTypes + rel;
        const int p = (actor + rel) % kPlayers;
        const float ts_norm = clampf(static_cast<float>(seat_tsumo_streak[p]) / 18.0F, 0.0F, 1.0F);
        const float pc_norm =
            clampf(static_cast<float>(seat_post_call_streak[p]) / 18.0F, 0.0F, 1.0F);
        put(row, 61, ts_norm);
        put(row, 62, pc_norm);
        put(row, 63, clampf(static_cast<float>(seat_post_riichi_push[p]) / 6.0F, 0.0F, 1.0F));
        put(row, 64, clampf(static_cast<float>(seat_red5_disc_cnt[p]) / 3.0F, 0.0F, 1.0F));

        const int mc = static_cast<int>(state.players.meld_counts[p]);
        int yakuhai_melds = 0;
        bool tanyao_possible = true;
        int suit_mask = 0;
        const int p_sw = static_cast<int>(state.round.seat_wind[p]);
        for (int m = 0; m < kMaxMelds; ++m) {
            const int c0 = 65 + m * 6;
            if (m >= mc || meld_is_empty(state.players.melds[p][m])) {
                continue;
            }
            const u16 mw = state.players.melds[p][m];
            const int tf = meld_target_type(mw);
            const float kind_v = meld_is_chi(mw)
                ? 0.25F
                : (meld_is_pon(mw) ? 0.50F : (meld_is_closed_kan(mw) ? 0.75F : 1.0F));
            const int suit = (tf < 27) ? (tf / 9) : 3;
            const int rank = (tf < 27) ? (tf % 9) : (tf - 27);
            const bool has_red = meld_contains_red(mw);
            const int src = meld_src(mw);
            const bool out_m = meld_has_outside(mw);
            put(row, c0 + 0, kind_v);
            put(row, c0 + 1, static_cast<float>(suit) / 3.0F);
            put(row, c0 + 2, static_cast<float>(rank) / 8.0F);
            put(row, c0 + 3, has_red ? 1.0F : 0.0F);
            put(row, c0 + 4, static_cast<float>(src) / 3.0F);
            put(row, c0 + 5, out_m ? 1.0F : 0.0F);
            if (out_m) {
                tanyao_possible = false;
            }
            if (suit < 3) {
                suit_mask |= (1 << suit);
            }
            if (tf >= 31 || (tf >= 27 && ((tf - 27) == round_wind || (tf - 27) == p_sw))) {
                ++yakuhai_melds;
            }
        }
        put(row, 89, clampf(static_cast<float>(yakuhai_melds) * 0.25F, 0.0F, 1.0F));
        put(row, 90, (mc > 0 && tanyao_possible) ? 1.0F : 0.0F);
        const int n_suits =
            ((suit_mask & 1) != 0) + ((suit_mask & 2) != 0) + ((suit_mask & 4) != 0);
        put(row, 91, (mc > 0 && n_suits == 1) ? 1.0F : 0.0F);
        put(row,
            92,
            (mc > 0 && n_suits == 1 && yakuhai_melds == 0 && !tanyao_possible) ? 1.0F : 0.0F);
        put(row, 93, clampf(static_cast<float>(mc) * 0.25F, 0.0F, 1.0F));
        put(row, 94, state.players.riichi[p] ? 1.0F : 0.0F);
        put(row, 95, state.players.is_hand_concealed[p] ? 1.0F : 0.0F);
    }

    float rv12[kRuleVector12Width];
    float rv5[kRuleVectorExt5Width];
    encode_rule_vector_12(rules, meta.rule_meta, rv12);
    encode_rule_vector_ext5(rules, rv5);
    for (int i = 0; i < kRuleVector12Width; ++i) {
        put(38, 64 + i, rv12[i]);
    }
    for (int i = 0; i < kRuleVectorExt5Width; ++i) {
        put(38, 76 + i, rv5[i]);
    }
    const int lid = clamp_int(meta.lambda_id, 0, kLambdaChoicesV72 - 1);
    for (int i = 0; i < kLambdaChoicesV72; ++i) {
        put(38, 81 + i, (i == lid) ? 1.0F : 0.0F);
    }
    put(38, 86, clampf(meta.lambda_val / 12.0F, 0.0F, 1.5F));
    put(38, 87, meta.rule_meta.era_year_norm);
    put(38, 88, meta.rule_meta.lobby_skill_tier);
    wall_rem = clamp_int(
        static_cast<int>(state.round.next_deck_ix) - static_cast<int>(state.round.last_deck_ix) + 1,
        0,
        70
    );
    put(38, 89, static_cast<float>(wall_rem) / 70.0F);
    put(38, 90, clampf(static_cast<float>(state.round.kyotaku) / 8.0F, 0.0F, 1.0F));

    // Bit-exact mirror of mahcu::encode_actor_tokens_v72 cols 96..111.
    n_dora = clamp_int(1 + static_cast<int>(state.round.n_kan_doras), 1, kMaxDoraIndicators);

    bf_sh0 = float_to_bfloat16_bits(1.0F);
    bf_sh1 = float_to_bfloat16_bits(fdiv_exact(6.0F, 7.0F));
    for (int f = 0; f < kTileTypes; ++f) {
        const u16* r71 = out_bf16 + static_cast<std::size_t>(f) * kTpuTokenWidthV72;
        seen[f] = static_cast<int>(v72_detail::bf16_bits_to_float(r71[4]) * 4.0F + 0.5F);
        if (r71[16] != 0U || r71[18] == bf_sh0) {
            hero_is_tenpai_now = true;
        }
    }

    for (int d = 0; d < n_dora; ++d) {
        const int di = static_cast<int>(state.round.dora_indicators[d]);
        if (di >= 0 && di < kTileTypesWithRed) {
            const int df = v72_detail::dora_next_face(to_tile_type(di));
            dora_mask |= 1ULL << static_cast<u32>(df);
            ++omote_dora_n[df];
        }
    }
}

}  // namespace hydra3::tpu_host
