#pragma once

#include "tokens_v72_work.hpp"

namespace hydra3::tpu_host {

HYDRA3_TPU_ALWAYS_INLINE void EncodeActorTokensV72Work::stage4() noexcept {
    using namespace token_wire_detail;
    using namespace v71_detail;
    if (!public_view && ctx.active) {
        if (want_v8_opp_danger) {
            encode_v8_ext16_reversibility(
                state,
                actor,
                opp_danger,
                active_threat_mask,
                out_v8_ext_bf16
            );
        }
        const bool can_tsumo = (state.legal_action_mask[kActionTsumo] != 0U);
        const bool can_ron = (state.legal_action_mask[kActionRon] != 0U);
        const AgariCertRuleParams cert_rules = agari_cert_rules_from_rule_config(
            rules,
            static_cast<int>(state.round.round_limit),
            kTargetScore * 100
        );

        int live_or_unseen[kTileTypes];
        int unseen_total = 0;
        for (int f = 0; f < kTileTypes; ++f) {
            const int lv = clamp_int(4 - seen[f], 0, 4);
            live_or_unseen[f] = lv;
            unseen_total += lv;
        }

        // Ryukyoku tenpai-vs-noten placement swing (Match[38] 118..125, Seat[35..37] 112..114).
        {
            RyukyokuV72In ry_in{};
            for (int p = 0; p < kPlayers; ++p) {
                ry_in.scores_pts[p] = static_cast<std::int32_t>(state.round.score[p]) * 100;
                ry_in.init_wind[p] = static_cast<std::uint8_t>(state.round.init_wind[p] & 3);
            }
            ry_in.actor = actor;
            ry_in.dealer = dealer;
            ry_in.round_num = round_idx;
            ry_in.cert_rules = cert_rules;
            const RyukyokuV72Out ry = compute_v72_ryukyoku_swing(ry_in);
            if (v73_shared_opt != nullptr) {
                v73_shared_opt->ryukyoku = ry;
                v73_shared_opt->has_ryukyoku = true;
            }
            put(38, 118, ry.match38_118_tenpai_1v3_gain);
            put(38, 119, ry.match38_119_tenpai_2v2_gain);
            put(38, 120, ry.match38_120_tenpai_3v1_gain);
            put(38, 121, ry.match38_121_noten_1v3_loss);
            put(38, 122, ry.match38_122_noten_2v2_loss);
            put(38, 123, ry.match38_123_noten_3v1_loss);
            put(38, 124, ry.match38_124_noten_ends_4th);
            put(38, 125, ry.match38_125_noten_locks_1st_ends);
            put(35, 112, ry.opp0_noten_drops_below_hero);
            put(35, 113, ry.opp0_tenpai_passes_hero);
            put(35, 114, ry.opp0_is_dealer_renchan_risk);
            put(36, 112, ry.opp1_noten_drops_below_hero);
            put(36, 113, ry.opp1_tenpai_passes_hero);
            put(36, 114, ry.opp1_is_dealer_renchan_risk);
            put(37, 112, ry.opp2_noten_drops_below_hero);
            put(37, 113, ry.opp2_tenpai_passes_hero);
            put(37, 114, ry.opp2_is_dealer_renchan_risk);
        }

        if (can_ron || can_tsumo) {
            int hero_full[kTileTypes];
            for (int f = 0; f < kTileTypes; ++f) {
                hero_full[f] = static_cast<int>(state.players.hand[actor][f]);
            }
            v72_detail::v72_add_melds_face34(state.players.melds[actor], actor_mc, hero_full);
            const int win_face =
                (target >= 0 && target < kTileTypesWithRed) ? to_tile_type(target) : -1;
            if (!can_tsumo && win_face >= 0 && win_face < kTileTypes) {
                ++hero_full[win_face];
            }

            i8 state_ind[kMaxDoraIndicators];
            i8 state_ura[kMaxDoraIndicators];
            dora_indicators_for_state(state, state_ind, state_ura);
            const bool actor_rii = (state.players.riichi[actor] != 0);
            int num_omote_dora = 0;
            int obs_ura_k = 0;
            for (int d = 0; d < kMaxDoraIndicators; ++d) {
                const int di = static_cast<int>(state_ind[d]);
                if (di >= 0 && di < kTileTypesWithRed) {
                    ++num_omote_dora;
                    if (actor_rii && rules.enable_ura_dora) {
                        const int ui = static_cast<int>(state_ura[d]);
                        if (ui >= 0 && ui < kTileTypesWithRed) {
                            const int df = v72_detail::dora_next_face(to_tile_type(ui));
                            obs_ura_k += hero_full[df];
                        }
                    }
                }
            }

            const bool pure_first_turn =
                is_uninterrupted_first_turn(state, state.round.next_deck_ix);

            OfferedWinV72In ow_in{};
            for (int p = 0; p < kPlayers; ++p) {
                ow_in.scores_pts[p] = static_cast<std::int32_t>(state.round.score[p]) * 100;
                ow_in.init_wind[p] = static_cast<std::uint8_t>(state.round.init_wind[p] & 3);
            }
            ow_in.actor = actor;
            ow_in.dealer = dealer;
            ow_in.round_num = round_idx;
            ow_in.honba = static_cast<int>(state.round.honba);
            ow_in.kyotaku = static_cast<int>(state.round.kyotaku);
            ow_in.live_wall = wall_rem;
            ow_in.can_ron = can_ron;
            ow_in.can_tsumo = can_tsumo;
            ow_in.ron_target_seat = static_cast<int>(state.round.last_player);
            ow_in.fan_raw = static_cast<int>(state.players.fan[actor][kWinCurrentTile]);
            ow_in.fu_raw = static_cast<int>(state.players.fu[actor][kWinCurrentTile]);
            ow_in.obs_ura_k = obs_ura_k;
            ow_in.actor_riichi = actor_rii;
            ow_in.actor_ippatsu = (state.players.ippatsu[actor] != 0);
            ow_in.actor_double_riichi = (state.players.double_riichi[actor] != 0);
            ow_in.after_kan = (state.round.can_after_kan != 0);
            ow_in.robbing_kan = (state.round.kan_declared != 0);
            ow_in.is_haitei = (state.round.is_haitei != 0);
            ow_in.pure_first_turn = pure_first_turn;
            ow_in.pao_active =
                v72_detail::v72_pao_active_from_melds(state.players.melds[actor], actor_mc, rules);
            ow_in.num_ura_slots = rules.enable_ura_dora ? num_omote_dora : 0;
            ow_in.cert_rules = cert_rules;

            const OfferedWinV72Out ow =
                compute_v72_offered_win_features(ow_in, live_or_unseen, hero_full);
            if (v73_shared_opt != nullptr && dora_match_v73) {
                v73_shared_opt->offered_win = ow;
                v73_shared_opt->has_offered_win = true;
            }
            put(34, 112, ow.seat34_112_han_norm);
            put(34, 113, ow.seat34_113_pts_norm);
            put(34, 114, ow.seat34_114_post_rank);
            put(34, 115, ow.seat34_115_rank_gain);
            put(38, 112, ow.match38_112_ends_game);
            put(38, 113, ow.match38_113_escapes_4th);
            put(38, 114, ow.match38_114_is_cert_bottom);
            put(38, 115, ow.match38_115_wins_1st);
            put(38, 116, ow.match38_116_still_4th_ends);
        }

        u64 tenpai_disc_mask = 0ULL;
        u64 own_wait_mask = 0ULL;
        if (state.players.riichi[actor] == 0 && tables.valid()) {
            for (int f = 0; f < kTileTypes; ++f) {
                const u16* r71 = out_bf16 + static_cast<std::size_t>(f) * kTpuTokenWidthV72;
                if (r71[23] != 0U) {
                    tenpai_disc_mask |= 1ULL << static_cast<u32>(f);
                }
                if (r71[16] != 0U) {
                    own_wait_mask |= 1ULL << static_cast<u32>(f);
                }
            }
        }
        const bool need_dama = (tenpai_disc_mask != 0ULL) || (own_wait_mask != 0ULL);

        const bool can_pon = (state.legal_action_mask[kActionPon] != 0U);
        const bool can_pon_red = (state.legal_action_mask[kActionPonRed] != 0U);
        const bool can_chi_l = (state.legal_action_mask[kActionChiL] != 0U);
        const bool can_chi_l_red = (state.legal_action_mask[kActionChiLRed] != 0U);
        const bool can_chi_m = (state.legal_action_mask[kActionChiM] != 0U);
        const bool can_chi_m_red = (state.legal_action_mask[kActionChiMRed] != 0U);
        const bool can_chi_r = (state.legal_action_mask[kActionChiR] != 0U);
        const bool can_chi_r_red = (state.legal_action_mask[kActionChiRRed] != 0U);
        const bool any_claim = can_pon || can_pon_red || can_chi_l || can_chi_l_red || can_chi_m ||
            can_chi_m_red || can_chi_r || can_chi_r_red;
        const bool need_claim = any_claim && target >= 0 && target < kTileTypesWithRed &&
            actor_mc < kMaxMelds && tables.valid();

        if (need_dama || need_claim) {
            i8 omote_dora[kTileTypes] = {};
            for (int d = 0; d < kMaxDoraIndicators; ++d) {
                const int di = static_cast<int>(state.round.dora_indicators[d]);
                if (di >= 0 && di < kTileTypesWithRed) {
                    ++omote_dora[v72_detail::dora_next_face(to_tile_type(di))];
                }
            }
            i8 h37[kTileTypesWithRed];
            for (int f = 0; f < kTileTypesWithRed; ++f) {
                h37[f] = state.players.hand_with_red[actor][f];
            }
            const bool actor_concealed = (state.players.is_hand_concealed[actor] != 0);
            const int sw_actor = actor_sw & 3;

            if (need_dama) {
                DamaScoreCtxV72 sctx{};
                for (int p = 0; p < kPlayers; ++p) {
                    sctx.scores_pts[p] = static_cast<std::int32_t>(state.round.score[p]) * 100;
                    sctx.init_wind[p] = static_cast<std::uint8_t>(state.round.init_wind[p] & 3);
                }
                sctx.actor = actor;
                sctx.dealer = dealer;
                sctx.round_num = round_idx;
                sctx.honba = static_cast<int>(state.round.honba);
                sctx.kyotaku = static_cast<int>(state.round.kyotaku);
                sctx.live_wall = wall_rem;
                sctx.unseen_total = unseen_total;
                sctx.cert_rules = cert_rules;

                auto emit_dama_row = [&](int row_idx, const DamaWaitV72Out& dw) {
                    put(row_idx, 112, dw.dama_yaku_live_frac);
                    put(row_idx, 113, dw.dama_han_live_avg);
                    put(row_idx, 114, dw.riichi_han_live_avg);
                    put(row_idx, 115, dw.dama_ron_avg_rank_gain);
                    put(row_idx, 116, dw.dama_tsumo_avg_rank_gain);
                    put(row_idx, 117, dw.riichi_minus_dama_rank_gain);
                    put(row_idx, 118, dw.dama_win_ends_game_frac);
                    put(row_idx, 119, dw.dama_win_still_4th_ends_frac);
                    put(row_idx, 120, dw.riichi_stick_rank_risk);
                    put(row_idx, 121, dw.hit_within_1_draw);
                    put(row_idx, 122, dw.hit_within_3_draws);
                    if (out_v8_ext_bf16 != nullptr) {
                        v8_put_ext_bf16(out_v8_ext_bf16, row_idx, 0, dw.eff_ron_rank_gain_rel[0]);
                        v8_put_ext_bf16(out_v8_ext_bf16, row_idx, 1, dw.eff_ron_rank_gain_rel[1]);
                        v8_put_ext_bf16(out_v8_ext_bf16, row_idx, 2, dw.eff_ron_rank_gain_rel[2]);
                    }
                };

                float best_dama_han = 0.0F;
                if (tenpai_disc_mask != 0ULL) {
                    const bool fuse_v73 = (v73_shared_opt != nullptr) &&
                        (out_v8_ext_bf16 == nullptr) && dora_match_v73 && actor_concealed &&
                        (state.players.riichi[actor] == 0);
                    int n_opp_threat_v73 = 0;
                    if (fuse_v73) {
                        for (int o = 0; o < 3; ++o) {
                            const int op = (actor + 1 + o) & 3;
                            if (state.players.riichi[op] || open_mc[op] >= 2) {
                                ++n_opp_threat_v73;
                            }
                        }
                    }
                    u64 rem = tenpai_disc_mask;
                    while (rem != 0ULL) {
                        const int d = std::countr_zero(rem);
                        rem &= (rem - 1ULL);
                        const int rm_idx = (is_five_type(d) && h37[d] <= 0) ? to_red(d) : d;
                        if (h37[rm_idx] <= 0) {
                            continue;
                        }
                        h37[rm_idx] = static_cast<i8>(h37[rm_idx] - 1);
                        const u64 wm = v72_detail::v72_wait_mask_13(tables, h37, actor_mc);
                        DamaWaitV72Out dw{};
                        if (fuse_v73) {
                            const bool fur_d =
                                (((sh.disc_tenpai_furiten_mask >> static_cast<u32>(d)) & 1ULL) !=
                                 0ULL);
                            DamaRiichiEvV73Out ev_v73{};
                            v73_fast::compute_v72_and_v73_dama_for_waits(
                                tables,
                                h37,
                                state.players.melds[actor],
                                actor_mc,
                                true,
                                wm,
                                live_or_unseen,
                                round_wind,
                                sw_actor,
                                omote_dora,
                                rules.use_red_fives,
                                rules.enable_single_double_yakuman,
                                sctx,
                                hero_draws_left,
                                fur_d,
                                n_opp_threat_v73,
                                dw,
                                ev_v73
                            );
                            v73_shared_opt->tenpai_ev_mask |= 1ULL << static_cast<u32>(d);
                            v73_shared_opt->tenpai_ev_rm_idx[d] = static_cast<u8>(rm_idx);
                            v73_shared_opt->tenpai_wm[d] = wm;
                            v73_shared_opt->tenpai_ev[d] = ev_v73;
                        } else {
                            dw = compute_v72_dama_yaku_for_waits(
                                tables,
                                h37,
                                state.players.melds[actor],
                                actor_mc,
                                actor_concealed,
                                wm,
                                live_or_unseen,
                                round_wind,
                                sw_actor,
                                omote_dora,
                                rules.use_red_fives,
                                rules.enable_single_double_yakuman,
                                &sctx
                            );
                        }
                        h37[rm_idx] = static_cast<i8>(h37[rm_idx] + 1);
                        emit_dama_row(d, dw);
                        if (dw.dama_han_live_avg > best_dama_han) {
                            best_dama_han = dw.dama_han_live_avg;
                        }
                    }
                } else {
                    u64 rem = own_wait_mask;
                    while (rem != 0ULL) {
                        const int w = __builtin_ctzll(rem);
                        rem &= (rem - 1ULL);
                        const DamaWaitV72Out dw = compute_v72_dama_yaku_for_waits(
                            tables,
                            h37,
                            state.players.melds[actor],
                            actor_mc,
                            actor_concealed,
                            1ULL << static_cast<u32>(w),
                            live_or_unseen,
                            round_wind,
                            sw_actor,
                            omote_dora,
                            rules.use_red_fives,
                            rules.enable_single_double_yakuman,
                            &sctx,
                            true
                        );
                        emit_dama_row(w, dw);
                        if (dw.dama_han_live_avg > best_dama_han) {
                            best_dama_han = dw.dama_han_live_avg;
                        }
                    }
                }
                put(38, 117, best_dama_han);
            }

            if (need_claim) {
                ClaimLookaheadV72In cl_in{};
                cl_in.actor = actor;
                cl_in.last_player = static_cast<int>(state.round.last_player);
                cl_in.target = target;
                cl_in.actor_mc = actor_mc;
                cl_in.round_wind = round_wind;
                cl_in.seat_wind = sw_actor;
                cl_in.use_red_fives = rules.use_red_fives;
                cl_in.single_double_yakuman = rules.enable_single_double_yakuman;
                cl_in.can_pon = can_pon;
                cl_in.can_pon_red = can_pon_red;
                cl_in.can_chi_l = can_chi_l;
                cl_in.can_chi_l_red = can_chi_l_red;
                cl_in.can_chi_m = can_chi_m;
                cl_in.can_chi_m_red = can_chi_m_red;
                cl_in.can_chi_r = can_chi_r;
                cl_in.can_chi_r_red = can_chi_r_red;

                u16 cl_melds[kMaxMelds];
                u8 cl_tile_uke[kTileTypes];
                const ClaimLookaheadV72Out cl = compute_v72_claim_lookahead(
                    tables,
                    cl_in,
                    h37,
                    state.players.melds[actor],
                    cl_melds,
                    live_or_unseen,
                    omote_dora,
                    cl_tile_uke,
                    (out_v8_ext_bf16 != nullptr) ? tile_danger34 : nullptr
                );
                put(34, 116, cl.slot0.shanten_gain);
                put(34, 117, cl.slot0.best_ukeire_norm);
                put(34, 118, cl.slot0.yaku_ready);
                put(34, 119, cl.slot1.shanten_gain);
                put(34, 120, cl.slot1.best_ukeire_norm);
                put(34, 121, cl.slot1.yaku_ready);
                put(34, 122, cl.slot2.shanten_gain);
                put(34, 123, cl.slot2.best_ukeire_norm);
                put(34, 124, cl.slot2.yaku_ready);
                put(34, 125, cl.slot3.shanten_gain);
                put(34, 126, cl.slot3.best_ukeire_norm);
                put(34, 127, cl.slot3.yaku_ready);
                if (out_v8_ext_bf16 != nullptr) {
                    for (int s = 0; s < 4; ++s) {
                        v8_put_ext_bf16(out_v8_ext_bf16, 34, s, cl.slot_opt_safety[s]);
                        v8_put_ext_bf16(out_v8_ext_bf16, 34, 4 + s, cl.slot_min_exit_risk[s]);
                    }
                    for (int ci = 0; ci < 3; ++ci) {
                        u64 sm = cl.slot_best_mask[1 + ci];
                        while (sm != 0ULL) {
                            const int f = std::countr_zero(sm);
                            sm &= (sm - 1ULL);
                            if (f < kTileTypes) {
                                v8_put_ext_bf16(out_v8_ext_bf16, f, 13 + ci, 1.0F);
                            }
                        }
                    }
                }
                u64 pm = cl.best_pon_mask;
                while (pm != 0ULL) {
                    const int f = std::countr_zero(pm);
                    pm &= (pm - 1ULL);
                    if (f < kTileTypes) {
                        put(f, 123, 1.0F);
                    }
                }
                u64 cm = cl.best_chi_mask;
                while (cm != 0ULL) {
                    const int f = std::countr_zero(cm);
                    cm &= (cm - 1ULL);
                    if (f < kTileTypes) {
                        put(f, 124, 1.0F);
                    }
                }
                for (int f = 0; f < kTileTypes; ++f) {
                    if (cl_tile_uke[f] > 0U) {
                        put(f,
                            125,
                            v72_clamp_f32(
                                static_cast<float>(cl_tile_uke[f]) * (1.0F / 32.0F),
                                0.0F,
                                2.0F
                            ));
                    }
                }
            }
        }
    }
}

}  // namespace hydra3::tpu_host
