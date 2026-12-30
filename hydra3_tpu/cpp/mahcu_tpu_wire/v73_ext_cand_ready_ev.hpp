#pragma once

#include "v73_ext_cand_work.hpp"

namespace hydra3::tpu_host {

HYDRA3_TPU_ALWAYS_INLINE void EncodeV73ExtAndCandFeatWork::stage3() noexcept {
    using namespace token_wire_detail;
    using namespace v71_detail;
    cf_ctx.riichi_legal = (state.legal_action_mask[kActionRiichi] != 0U);
    cf_ctx.use_red_fives = rules.use_red_fives;
    cf_ctx.single_double_yakuman = rules.enable_single_double_yakuman;
    cf_ctx.base_sh = is_discard_node ? static_cast<int>(sh.min_d_sh) : static_cast<int>(sh.full_sh);
    cf_ctx.base_uk = static_cast<int>(sh.max_best_ukeire);
    cf_ctx.target = target;
    cf_ctx.last_player = static_cast<int>(state.round.last_player);
    cf_ctx.last_draw = static_cast<int>(state.round.last_draw);
    cf_ctx.hero_draws_left = hero_draws_left;
    cf_ctx.n_opp_threat = n_opp_threat;
    cf_ctx.own_river_mask = own_disc_mask[actor];
    cf_ctx.riichi_tenpai_mask = sh.riichi_tenpai_mask;

    if (use_shared && v73_shared_opt->has_ryukyoku) {
        cf_ctx.ryukyoku = v73_shared_opt->ryukyoku;
    } else {
        RyukyokuV72In ry_in{};
        for (int p = 0; p < kPlayers; ++p) {
            ry_in.scores_pts[p] = cf_ctx.sctx.scores_pts[p];
            ry_in.init_wind[p] = cf_ctx.sctx.init_wind[p];
        }
        ry_in.actor = actor;
        ry_in.dealer = dealer;
        ry_in.round_num = round_idx;
        ry_in.cert_rules = cert_rules;
        cf_ctx.ryukyoku = compute_v72_ryukyoku_swing(ry_in);
    }

    const bool can_tsumo = (state.legal_action_mask[kActionTsumo] != 0U);
    const bool can_ron = (state.legal_action_mask[kActionRon] != 0U);
    if (can_ron || can_tsumo) {
        if (use_shared_seen && v73_shared_opt->has_offered_win) {
            cf_ctx.offered_win = v73_shared_opt->offered_win;
        } else {
            int hero_full[kTileTypes];
            for (int f = 0; f < kTileTypes; ++f) {
                hero_full[f] = static_cast<int>(state.players.hand[actor][f]);
            }
            v72_detail::v72_add_melds_face34(cur_melds, actor_mc, hero_full);
            const int win_face =
                (target >= 0 && target < kTileTypesWithRed) ? to_tile_type(target) : -1;
            if (!can_tsumo && win_face >= 0 && win_face < kTileTypes) {
                ++hero_full[win_face];
            }
            i8 state_ind[kMaxDoraIndicators];
            i8 state_ura[kMaxDoraIndicators];
            dora_indicators_for_state(state, state_ind, state_ura);
            int num_omote_dora = 0;
            int obs_ura_k = 0;
            for (int d = 0; d < kMaxDoraIndicators; ++d) {
                const int di = static_cast<int>(state_ind[d]);
                if (di >= 0 && di < kTileTypesWithRed) {
                    ++num_omote_dora;
                    if (actor_riichi && rules.enable_ura_dora) {
                        const int ui = static_cast<int>(state_ura[d]);
                        if (ui >= 0 && ui < kTileTypesWithRed) {
                            obs_ura_k += hero_full[v72_detail::dora_next_face(to_tile_type(ui))];
                        }
                    }
                }
            }
            OfferedWinV72In ow_in{};
            for (int p = 0; p < kPlayers; ++p) {
                ow_in.scores_pts[p] = cf_ctx.sctx.scores_pts[p];
                ow_in.init_wind[p] = cf_ctx.sctx.init_wind[p];
            }
            ow_in.actor = actor;
            ow_in.dealer = dealer;
            ow_in.round_num = round_idx;
            ow_in.honba = cf_ctx.sctx.honba;
            ow_in.kyotaku = cf_ctx.sctx.kyotaku;
            ow_in.live_wall = wall_rem;
            ow_in.can_ron = can_ron;
            ow_in.can_tsumo = can_tsumo;
            ow_in.ron_target_seat = static_cast<int>(state.round.last_player);
            ow_in.fan_raw = static_cast<int>(state.players.fan[actor][kWinCurrentTile]);
            ow_in.fu_raw = static_cast<int>(state.players.fu[actor][kWinCurrentTile]);
            ow_in.obs_ura_k = obs_ura_k;
            ow_in.actor_riichi = actor_riichi;
            ow_in.actor_ippatsu = (state.players.ippatsu[actor] != 0);
            ow_in.actor_double_riichi = (state.players.double_riichi[actor] != 0);
            ow_in.after_kan = (state.round.can_after_kan != 0);
            ow_in.robbing_kan = (state.round.kan_declared != 0);
            ow_in.is_haitei = (state.round.is_haitei != 0);
            ow_in.pure_first_turn = is_uninterrupted_first_turn(state, state.round.next_deck_ix);
            ow_in.pao_active = v72_detail::v72_pao_active_from_melds(cur_melds, actor_mc, rules);
            ow_in.num_ura_slots = rules.enable_ura_dora ? num_omote_dora : 0;
            ow_in.cert_rules = cert_rules;
            cf_ctx.offered_win = compute_v72_offered_win_features(ow_in, live_or_unseen, hero_full);
        }
    }

    // 8 & 9. Hand-private post-discard yaku readiness, Dama/Riichi EV, and 16-col cand_feat.
    YakuDist16V73 post_disc_dist[kTileTypes];
    v73_fast::CandFeatFastPrecomp cf_pre{};
    cf_pre.hero = actor & 3;
    cf_pre.dlr = dealer & 3;
    cf_pre.hero_is_dlr = (cf_pre.hero == cf_pre.dlr);
    cf_pre.iw_pack = agari_pack_init_wind(cf_ctx.sctx.init_wind);
    cf_pre.pre_rank = agari_compute_rank(
        cf_ctx.sctx.scores_pts[0],
        cf_ctx.sctx.scores_pts[1],
        cf_ctx.sctx.scores_pts[2],
        cf_ctx.sctx.scores_pts[3],
        cf_pre.iw_pack,
        cf_pre.hero
    );
    cf_pre.kiriage = cf_ctx.sctx.cert_rules.kiriage_mangan;
    cf_pre.kyo_pts = static_cast<std::int32_t>(cf_ctx.sctx.kyotaku) * 1000;
    cf_pre.honba_ron = static_cast<std::int32_t>(cf_ctx.sctx.honba) * 300;
    cf_pre.can_rii_eventually =
        (cf_ctx.sctx.live_wall >= kMinLiveDrawsForRiichi &&
         cf_ctx.sctx.scores_pts[cf_pre.hero] >= 1000);
    cf_pre.hero_dora = hero_dora;
    cf_pre.hero_aka = hero_aka;
    cf_pre.hero_yd_ctx = &hero_yd_ctx;
    cf_pre.post_disc_dist = post_disc_dist;

    auto run_sections_8_and_9 = [&](DamaRiichiEvV73Out* ev_cache_37) noexcept {
        cf_pre.disc_ev_by_t37 = ev_cache_37;

        bool has_tenpai_ev = false;
        float best_tenpai_ev = -2.0F;
        float min_tenpai_ev = 2.0F;

        if (is_discard_node) {
            auto d4 = [](int dist) noexcept -> float {
                return clampf(static_cast<float>(4 - dist) * 0.25F, 0.0F, 1.0F);
            };
            u64 hm = hero_held_mask;
            while (hm != 0ULL) {
                const int f = std::countr_zero(hm);
                hm &= hm - 1ULL;
                const int rm_idx = (is_five_type(f) && h37[f] <= 0) ? to_red(f) : f;
                if (h37[rm_idx] <= 0) {
                    continue;
                }

                YakuDist16V73 yd = v73_fast::eval_yaku_dist_after_remove(hero_yd_ctx, f);
                if (tables.valid()) {
                    h37[rm_idx] = static_cast<i8>(h37[rm_idx] - 1);
                    clamp_yaku_dist_to_shanten_v73(
                        yd,
                        tables,
                        h37,
                        cur_melds,
                        actor_mc,
                        std::max(0, static_cast<int>(sh.d_min[f]))
                    );
                    h37[rm_idx] = static_cast<i8>(h37[rm_idx] + 1);
                }
                post_disc_dist[f] = yd;
                cf_pre.post_disc_valid_mask |= 1ULL << static_cast<u32>(f);

                const int d_hon =
                    std::min(static_cast<int>(yd.honitsu), static_cast<int>(yd.chinitsu));
                const int d_ss =
                    std::min(static_cast<int>(yd.sanshoku), static_cast<int>(yd.ittsu));
                const int d_ch = std::min(
                    static_cast<int>(yd.chanta),
                    std::min(static_cast<int>(yd.junchan), static_cast<int>(yd.honroutou))
                );
                const int d_pf =
                    std::min(static_cast<int>(yd.pinfu), static_cast<int>(yd.iipeikou));
                const int post_dora_f = std::max(0, hero_dora - static_cast<int>(omote_dora[f]));
                const int post_aka_f =
                    std::max(0, hero_aka - ((rules.use_red_fives && is_red_tile(rm_idx)) ? 1 : 0));
                const int est_h_f =
                    post_dora_f + post_aka_f + best_likely_yaku_han_v73(yd, actor_concealed);

                put_ext(f, 7, d4(static_cast<int>(yd.tanyao)));
                put_ext(f, 8, d4(d_hon));
                put_ext(f, 9, d4(static_cast<int>(yd.toitoi)));
                put_ext(f, 10, d4(d_ss));
                put_ext(f, 11, d4(d_ch));
                put_ext(f, 12, actor_concealed ? d4(d_pf) : 0.0F);
                put_ext(f, 13, open_yaku_readiness_v73(yd));
                put_ext(f, 14, clampf(static_cast<float>(est_h_f) * 0.125F, 0.0F, 1.5F));

                if (actor_concealed && !actor_riichi && tables.valid() &&
                    ((sh.riichi_tenpai_mask >> static_cast<u32>(f)) & 1ULL) != 0ULL) {
                    const u64 f_bit = 1ULL << static_cast<u32>(f);
                    u64 wm = 0ULL;
                    DamaRiichiEvV73Out ev{};
                    if (use_shared_seen && ((v73_shared_opt->tenpai_ev_mask & f_bit) != 0ULL) &&
                        v73_shared_opt->tenpai_ev_rm_idx[f] == static_cast<u8>(rm_idx)) {
                        wm = v73_shared_opt->tenpai_wm[f];
                        ev = v73_shared_opt->tenpai_ev[f];
                    } else {
                        h37[rm_idx] = static_cast<i8>(h37[rm_idx] - 1);
                        wm = v72_detail::v72_wait_mask_13(tables, h37, actor_mc);
                        const bool fur_d = (((sh.disc_tenpai_furiten_mask >> static_cast<u32>(f)) &
                                             1ULL) != 0ULL) ||
                            cf_ctx.permanent_pass_furiten;
                        ev = compute_v73_dama_riichi_ev(
                            tables,
                            h37,
                            cur_melds,
                            actor_mc,
                            true,
                            wm,
                            live_or_unseen,
                            round_wind,
                            actor_sw,
                            omote_dora,
                            rules.use_red_fives,
                            rules.enable_single_double_yakuman,
                            cf_ctx.sctx,
                            hero_draws_left,
                            fur_d,
                            n_opp_threat
                        );
                        h37[rm_idx] = static_cast<i8>(h37[rm_idx] + 1);
                    }
                    cf_pre.disc_wm_by_face[f] = wm;
                    cf_pre.disc_wm_valid_mask |= f_bit;
                    if (ev_cache_37 != nullptr) {
                        ev_cache_37[rm_idx] = ev;
                        cf_pre.disc_ev_valid_mask |= 1ULL << static_cast<u32>(rm_idx);
                    }
                    put_ext(f, 0, ev.delta_ev_rii_minus_dama);
                    put_ext(f, 1, ev.p_win_d);
                    put_ext(f, 2, ev.p_win_r);
                    if (!has_tenpai_ev || ev.delta_ev_rii_minus_dama > best_tenpai_ev) {
                        best_tenpai_ev = ev.delta_ev_rii_minus_dama;
                    }
                    if (!has_tenpai_ev || ev.delta_ev_rii_minus_dama < min_tenpai_ev) {
                        min_tenpai_ev = ev.delta_ev_rii_minus_dama;
                    }
                    has_tenpai_ev = true;
                }
            }
            if (has_tenpai_ev) {
                put_ext(38, 0, best_tenpai_ev);
                put_ext(38, 1, (min_tenpai_ev < -0.02F) ? 1.0F : 0.0F);
            }
        }

        if (desc_bk_32x16 != nullptr && legal_count > 0 && tables.valid()) {
            const int lc_lim = std::min(legal_count, 32);
            u16 melds_scratch[kMaxMelds];
            float best_claim_exp_by_disc[kTileTypes] = {};
            float best_claim_exp = 0.0F;
            float best_claim_han = 0.0F;
            float best_claim_da = 0.0F;
            bool any_claim_seen = false;

            for (int k = 0; k < lc_lim; ++k) {
                const i8* row = desc_bk_32x16 + static_cast<std::size_t>(k) * 16U;
                const int act_id = static_cast<int>(static_cast<u8>(row[0]));
                const int d_kind = static_cast<int>(row[1]);
                const int d_pri = static_cast<int>(row[3]);
                const int d_red = static_cast<int>(row[4]);

                const CandFeatV73Out cfo = v73_fast::compute_v73_cand_feat_fast(
                    tables,
                    cf_ctx,
                    cf_pre,
                    act_id,
                    d_kind,
                    d_pri,
                    d_red,
                    h37,
                    cur_melds,
                    melds_scratch,
                    live_or_unseen,
                    omote_dora,
                    max_danger_1meld,
                    sh
                );

                if (out_cand_feat_32x16 != nullptr) {
                    put_cf(k, 0, cfo.c0_shanten);
                    put_cf(k, 1, cfo.c1_d_sh);
                    put_cf(k, 2, cfo.c2_ukeire);
                    put_cf(k, 3, cfo.c3_d_uk);
                    put_cf(k, 4, cfo.c4_yaku_ready_all);
                    put_cf(k, 5, cfo.c5_han_min);
                    put_cf(k, 6, cfo.c6_dora);
                    put_cf(k, 7, cfo.c7_aka);
                    put_cf(k, 8, cfo.c8_exp_win_pts);
                    put_cf(k, 9, cfo.c9_waits);
                    put_cf(k, 10, cfo.c10_furiten);
                    put_cf(k, 11, cfo.c11_best_disc_safety);
                    put_cf(k, 12, cfo.c12_menzen_kept);
                    put_cf(k, 13, cfo.c13_reversal_tier);
                    put_cf(k, 14, cfo.c14_red5_call);
                    put_cf(k, 15, cfo.c15_signed_dama_vs_rii_ev);
                }

                const bool is_claim_call =
                    (act_id == kActionPon || act_id == kActionPonRed || act_id == kActionOpenKan ||
                     is_chi_action(act_id));
                if (is_claim_call) {
                    any_claim_seen = true;
                    if (cfo.c8_exp_win_pts > best_claim_exp) {
                        best_claim_exp = cfo.c8_exp_win_pts;
                    }
                    if (cfo.c5_han_min > best_claim_han) {
                        best_claim_han = cfo.c5_han_min;
                    }
                    const float da = clampf(
                        static_cast<float>(cfo.post_omote_dora + cfo.post_aka_cnt) * 0.125F,
                        0.0F,
                        2.0F
                    );
                    if (da > best_claim_da) {
                        best_claim_da = da;
                    }
                    u64 bm = cfo.best_disc_mask;
                    while (bm != 0ULL) {
                        const int bd = std::countr_zero(bm);
                        bm &= (bm - 1ULL);
                        if (bd < kTileTypes && cfo.c8_exp_win_pts > best_claim_exp_by_disc[bd]) {
                            best_claim_exp_by_disc[bd] = cfo.c8_exp_win_pts;
                        }
                    }
                }
            }
            if (any_claim_seen) {
                for (int f = 0; f < kTileTypes; ++f) {
                    if (best_claim_exp_by_disc[f] > 0.0F) {
                        put_ext(f, 15, best_claim_exp_by_disc[f]);
                    }
                }
                put_ext(38, 6, best_claim_exp);
                put_ext(38, 7, best_claim_han);
                put_ext(38, 8, best_claim_da);
            }
        }
    };

    if (is_discard_node && sh.min_d_sh <= 0) {
        DamaRiichiEvV73Out disc_ev_buf[kTileTypesWithRed];
        run_sections_8_and_9(disc_ev_buf);
    } else {
        run_sections_8_and_9(nullptr);
    }
}

}  // namespace hydra3::tpu_host
