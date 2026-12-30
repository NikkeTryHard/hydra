#pragma once
#include "meta_encoder.hpp"

namespace hydra3::tpu_host {

namespace tok_packed_detail {

inline void encode_stage2b_ryukyoku_and_win(
    const State& state,
    const RuleConfig& rules,
    int actor,
    int wall_rem,
    const AgariCertRuleParams& cert_rules,
    const int live_or_unseen[kTileTypes],
    bool dora_match_v73,
    u16* meta_u16,
    V72SharedForV73* v73_shared_opt
) noexcept {
    const int dealer = static_cast<int>(state.round.dealer);
    const int round_idx = static_cast<int>(state.round.round);
    const int actor_mc = static_cast<int>(state.players.meld_counts[actor]);
    const int target = static_cast<int>(state.round.target);
    u16* const m38 = meta_u16 + 4 * kTpuTokenWidthV72;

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
    m38[118] = bf16(ry.match38_118_tenpai_1v3_gain);
    m38[119] = bf16(ry.match38_119_tenpai_2v2_gain);
    m38[120] = bf16(ry.match38_120_tenpai_3v1_gain);
    m38[121] = bf16(ry.match38_121_noten_1v3_loss);
    m38[122] = bf16(ry.match38_122_noten_2v2_loss);
    m38[123] = bf16(ry.match38_123_noten_3v1_loss);
    m38[124] = bf16(ry.match38_124_noten_ends_4th);
    m38[125] = bf16(ry.match38_125_noten_locks_1st_ends);
    const float opp_ry[3][3] = {
        {ry.opp0_noten_drops_below_hero,
         ry.opp0_tenpai_passes_hero,
         ry.opp0_is_dealer_renchan_risk},
        {ry.opp1_noten_drops_below_hero,
         ry.opp1_tenpai_passes_hero,
         ry.opp1_is_dealer_renchan_risk},
        {ry.opp2_noten_drops_below_hero,
         ry.opp2_tenpai_passes_hero,
         ry.opp2_is_dealer_renchan_risk},
    };
    for (int o = 0; o < 3; ++o) {
        u16* const ro = meta_u16 + static_cast<std::size_t>(o + 1) * kTpuTokenWidthV72;
        ro[112] = bf16(opp_ry[o][0]);
        ro[113] = bf16(opp_ry[o][1]);
        ro[114] = bf16(opp_ry[o][2]);
    }

    const bool can_tsumo = (state.legal_action_mask[kActionTsumo] != 0U);
    const bool can_ron = (state.legal_action_mask[kActionRon] != 0U);
    if (!can_ron && !can_tsumo) {
        return;
    }
    int hero_full[kTileTypes];
    for (int f = 0; f < kTileTypes; ++f) {
        hero_full[f] = static_cast<int>(state.players.hand[actor][f]);
    }
    v72_detail::v72_add_melds_face34(state.players.melds[actor], actor_mc, hero_full);
    const int win_face = (target >= 0 && target < kTileTypesWithRed) ? to_tile_type(target) : -1;
    if (!can_tsumo && win_face >= 0 && win_face < kTileTypes) {
        ++hero_full[win_face];
    }
    i8 state_ind[kMaxDoraIndicators];
    i8 state_ura[kMaxDoraIndicators];
    dora_indicators_for_state(state, state_ind, state_ura);
    const bool actor_rii = (state.players.riichi[actor] != 0);
    int num_omote = 0;
    int obs_ura_k = 0;
    for (int d = 0; d < kMaxDoraIndicators; ++d) {
        const int di = static_cast<int>(state_ind[d]);
        if (di >= 0 && di < kTileTypesWithRed) {
            ++num_omote;
            if (actor_rii && rules.enable_ura_dora) {
                const int ui = static_cast<int>(state_ura[d]);
                if (ui >= 0 && ui < kTileTypesWithRed) {
                    obs_ura_k += hero_full[v72_detail::dora_next_face(to_tile_type(ui))];
                }
            }
        }
    }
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
    ow_in.pure_first_turn = is_uninterrupted_first_turn(state, state.round.next_deck_ix);
    ow_in.pao_active =
        v72_detail::v72_pao_active_from_melds(state.players.melds[actor], actor_mc, rules);
    ow_in.num_ura_slots = rules.enable_ura_dora ? num_omote : 0;
    ow_in.cert_rules = cert_rules;
    const OfferedWinV72Out ow = compute_v72_offered_win_features(ow_in, live_or_unseen, hero_full);
    if (v73_shared_opt != nullptr && dora_match_v73) {
        v73_shared_opt->offered_win = ow;
        v73_shared_opt->has_offered_win = true;
    }
    meta_u16[112] = bf16(ow.seat34_112_han_norm);
    meta_u16[113] = bf16(ow.seat34_113_pts_norm);
    meta_u16[114] = bf16(ow.seat34_114_post_rank);
    meta_u16[115] = bf16(ow.seat34_115_rank_gain);
    m38[112] = bf16(ow.match38_112_ends_game);
    m38[113] = bf16(ow.match38_113_escapes_4th);
    m38[114] = bf16(ow.match38_114_is_cert_bottom);
    m38[115] = bf16(ow.match38_115_wins_1st);
    m38[116] = bf16(ow.match38_116_still_4th_ends);
}

inline void encode_stage2b_dama_and_claim(
    const Tables& tables,
    const State& state,
    const RuleConfig& rules,
    const v71_detail::ContextV71& ctx,
    const ShantenOutV71& sh,
    const RiverHistPacked& rh,
    const TilePassOut& tpo,
    const int live_or_unseen[kTileTypes],
    int unseen_total,
    int wall_rem,
    int hero_draws_left,
    bool dora_match_v73,
    const AgariCertRuleParams& cert_rules,
    u32* out_tok_tile_u32,
    u16* meta_u16,
    V72SharedForV73* v73_shared_opt,
    u16* out_v8_ext_bf16
) noexcept {
    const int actor = ctx.actor;
    const int round_idx = static_cast<int>(state.round.round);
    const int round_wind = (round_idx / 4) % 4;
    const int sw_actor = static_cast<int>(state.round.seat_wind[actor]) & 3;
    const int actor_mc = static_cast<int>(state.players.meld_counts[actor]);
    const int target = static_cast<int>(state.round.target);
    const u64 tenpai_disc_mask =
        (state.players.riichi[actor] == 0 && tables.valid()) ? tpo.tenpai_disc_mask : 0ULL;
    const u64 own_wait_mask =
        (state.players.riichi[actor] == 0 && tables.valid()) ? tpo.own_wait_mask : 0ULL;
    const bool need_dama = (tenpai_disc_mask != 0ULL) || (own_wait_mask != 0ULL);
    const bool can_pon = (state.legal_action_mask[kActionPon] != 0U);
    const bool can_pon_red = (state.legal_action_mask[kActionPonRed] != 0U);
    const bool can_chi_l = (state.legal_action_mask[kActionChiL] != 0U);
    const bool can_chi_l_red = (state.legal_action_mask[kActionChiLRed] != 0U);
    const bool can_chi_m = (state.legal_action_mask[kActionChiM] != 0U);
    const bool can_chi_m_red = (state.legal_action_mask[kActionChiMRed] != 0U);
    const bool can_chi_r = (state.legal_action_mask[kActionChiR] != 0U);
    const bool can_chi_r_red = (state.legal_action_mask[kActionChiRRed] != 0U);
    const bool need_claim = (can_pon || can_pon_red || can_chi_l || can_chi_l_red || can_chi_m ||
                             can_chi_m_red || can_chi_r || can_chi_r_red) &&
        target >= 0 && target < kTileTypesWithRed && actor_mc < kMaxMelds && tables.valid();
    if (!need_dama && !need_claim) {
        return;
    }

    i8 omote_dora[kTileTypes] = {};
    for (int d = 0; d < kMaxDoraIndicators; ++d) {
        const int di = static_cast<int>(state.round.dora_indicators[d]);
        if (di >= 0 && di < kTileTypesWithRed) {
            ++omote_dora[v72_detail::dora_next_face(to_tile_type(di))];
        }
    }
    i8 h37[kTileTypesWithRed];
    std::memcpy(h37, state.players.hand_with_red[actor], sizeof(h37));
    const bool actor_conc = (state.players.is_hand_concealed[actor] != 0);
    u32* const s2 = out_tok_tile_u32 + kTokTileS2Offset;

    if (need_dama) {
        DamaScoreCtxV72 sctx{};
        for (int p = 0; p < kPlayers; ++p) {
            sctx.scores_pts[p] = static_cast<std::int32_t>(state.round.score[p]) * 100;
            sctx.init_wind[p] = static_cast<std::uint8_t>(state.round.init_wind[p] & 3);
        }
        sctx.actor = actor;
        sctx.dealer = static_cast<int>(state.round.dealer);
        sctx.round_num = round_idx;
        sctx.honba = static_cast<int>(state.round.honba);
        sctx.kyotaku = static_cast<int>(state.round.kyotaku);
        sctx.live_wall = wall_rem;
        sctx.unseen_total = unseen_total;
        sctx.cert_rules = cert_rules;

        int dama_slots = 0;
        auto emit_dama = [&](int row_idx, const DamaWaitV72Out& dw) noexcept {
            const u16 c112 = bf16(dw.dama_yaku_live_frac);
            const u32 c120 = static_cast<u32>(
                clamp_int(static_cast<int>(dw.riichi_stick_rank_risk * 3.0F + 0.5F), 0, 3)
            );
            out_tok_tile_u32[tok_tile_word_index(5, row_idx)] |= c120 << 30U;
            if (dama_slots < kTokDamaMaxSlots) {
                const int k = dama_slots++;
                const auto pack2 = [](float lo, float hi) noexcept -> u32 {
                    return static_cast<u32>(bf16(lo)) | (static_cast<u32>(bf16(hi)) << 16U);
                };
                s2[kTokTileS2DamaOff + 0 * kTokTileS2DamaStride + k] =
                    static_cast<u32>(c112) | (static_cast<u32>(bf16(dw.dama_han_live_avg)) << 16U);
                s2[kTokTileS2DamaOff + 1 * kTokTileS2DamaStride + k] =
                    pack2(dw.riichi_han_live_avg, dw.dama_ron_avg_rank_gain);
                s2[kTokTileS2DamaOff + 2 * kTokTileS2DamaStride + k] =
                    pack2(dw.dama_tsumo_avg_rank_gain, dw.riichi_minus_dama_rank_gain);
                s2[kTokTileS2DamaOff + 3 * kTokTileS2DamaStride + k] =
                    pack2(dw.dama_win_ends_game_frac, dw.dama_win_still_4th_ends_frac);
                s2[kTokTileS2DamaOff + 4 * kTokTileS2DamaStride + k] =
                    pack2(dw.hit_within_1_draw, dw.hit_within_3_draws);
                const int id_w = kTokTileS2DamaRowIdsOff + (k >> 2);
                const u32 id_sh = static_cast<u32>((k & 3) * 8);
                s2[id_w] = (s2[id_w] & ~(0xFFU << id_sh)) | (static_cast<u32>(row_idx) << id_sh);
            }
            s2[kTokTileS2Col112Off + (row_idx >> 1)] |= static_cast<u32>(c112)
                << ((row_idx & 1) != 0 ? 16U : 0U);
            if (out_v8_ext_bf16 != nullptr) {
                v8_put_ext_bf16(out_v8_ext_bf16, row_idx, 0, dw.eff_ron_rank_gain_rel[0]);
                v8_put_ext_bf16(out_v8_ext_bf16, row_idx, 1, dw.eff_ron_rank_gain_rel[1]);
                v8_put_ext_bf16(out_v8_ext_bf16, row_idx, 2, dw.eff_ron_rank_gain_rel[2]);
            }
        };

        float best_dama_han = 0.0F;
        if (tenpai_disc_mask != 0ULL) {
            const bool fuse_v73 = (v73_shared_opt != nullptr) && (out_v8_ext_bf16 == nullptr) &&
                dora_match_v73 && actor_conc && (state.players.riichi[actor] == 0);
            const int n_th = fuse_v73 ? std::popcount(rh.active_threat_mask) : 0;
            for (u64 rem = tenpai_disc_mask; rem != 0ULL; rem &= rem - 1ULL) {
                const int d = std::countr_zero(rem);
                const int rm_idx = (is_five_type(d) && h37[d] <= 0) ? to_red(d) : d;
                if (h37[rm_idx] <= 0) {
                    continue;
                }
                h37[rm_idx] = static_cast<i8>(h37[rm_idx] - 1);
                const u64 wm = v72_detail::v72_wait_mask_13(tables, h37, actor_mc);
                DamaWaitV72Out dw{};
                if (fuse_v73) {
                    const bool fur_d =
                        ((sh.disc_tenpai_furiten_mask >> static_cast<u32>(d)) & 1ULL) != 0ULL;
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
                        n_th,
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
                        actor_conc,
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
                emit_dama(d, dw);
                best_dama_han = std::max(best_dama_han, dw.dama_han_live_avg);
            }
        } else {
            for (u64 rem = own_wait_mask; rem != 0ULL; rem &= rem - 1ULL) {
                const int w = std::countr_zero(rem);
                const DamaWaitV72Out dw = compute_v72_dama_yaku_for_waits(
                    tables,
                    h37,
                    state.players.melds[actor],
                    actor_mc,
                    actor_conc,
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
                emit_dama(w, dw);
                best_dama_han = std::max(best_dama_han, dw.dama_han_live_avg);
            }
        }
        meta_u16[4 * kTpuTokenWidthV72 + 117] = bf16(best_dama_han);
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
            (out_v8_ext_bf16 != nullptr) ? tpo.tile_danger34 : nullptr
        );
        const ClaimSlotV72Out slots[4] = {cl.slot0, cl.slot1, cl.slot2, cl.slot3};
        for (int s = 0; s < 4; ++s) {
            meta_u16[116 + s * 3 + 0] = bf16(slots[s].shanten_gain);
            meta_u16[116 + s * 3 + 1] = bf16(slots[s].best_ukeire_norm);
            meta_u16[116 + s * 3 + 2] = bf16(slots[s].yaku_ready);
        }
        if (out_v8_ext_bf16 != nullptr) {
            for (int s = 0; s < 4; ++s) {
                v8_put_ext_bf16(out_v8_ext_bf16, 34, s, cl.slot_opt_safety[s]);
                v8_put_ext_bf16(out_v8_ext_bf16, 34, 4 + s, cl.slot_min_exit_risk[s]);
            }
            for (int ci = 0; ci < 3; ++ci) {
                for (u64 sm = cl.slot_best_mask[1 + ci]; sm != 0ULL; sm &= sm - 1ULL) {
                    const int f = std::countr_zero(sm);
                    if (f < kTileTypes) {
                        v8_put_ext_bf16(out_v8_ext_bf16, f, 13 + ci, 1.0F);
                    }
                }
            }
        }
        for (u64 pm = cl.best_pon_mask; pm != 0ULL; pm &= pm - 1ULL) {
            const int f = std::countr_zero(pm);
            if (f < kTileTypes) {
                out_tok_tile_u32[tok_tile_word_index(2, f)] |= 1U << 13U;
            }
        }
        for (u64 cm = cl.best_chi_mask; cm != 0ULL; cm &= cm - 1ULL) {
            const int f = std::countr_zero(cm);
            if (f < kTileTypes) {
                out_tok_tile_u32[tok_tile_word_index(2, f)] |= 1U << 14U;
            }
        }
        for (int f = 0; f < kTileTypes; ++f) {
            if (cl_tile_uke[f] > 0U) {
                const u32 u7 = static_cast<u32>(clamp_int(static_cast<int>(cl_tile_uke[f]), 0, 64));
                out_tok_tile_u32[tok_tile_word_index(7, f)] |= u7 << 24U;
            }
        }
    }
}

}  // namespace tok_packed_detail

}  // namespace hydra3::tpu_host
