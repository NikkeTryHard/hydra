#include "v73_wire_ext_cpu_ref_builder.hpp"

void V73CpuRefBuilder::compute_active_and_candidates() {
    const mahcu::TableSet& ts = *tables_;
    const mahcu::State& st = *st_;
    const mahcu::RuleConfig& rules = *rules_;
    const mahcu::V72EncodeMeta& meta = *meta_;
    const bool enable_s3 = enable_s3_;
    auto& ref_tok72 = *ref_tok72_;
    auto& ref_cf_dense = *ref_cf_dense_;
    auto& ref_ropp = *ref_ropp_;
    auto& ref_rtile = *ref_rtile_;
    auto& ref_desc_dense = *ref_desc_dense_;

    if (active) {
        mahcu::i8 h37[37];
        std::memcpy(h37, st.players.hand_with_red[actor], sizeof(h37));
        const mahcu::u16* cur_melds = st.players.melds[actor];
        const bool is_disc = (target < 0 && !st.round.kan_declared);
        const auto ms_h = mahcu::v73_detail::summarize_melds_v73(
            cur_melds,
            actor_mc,
            round_wind,
            actor_sw,
            omote_dora,
            rules.use_red_fives
        );
        const int hero_dora =
            mahcu::v73_detail::count_hand_omote_dora(h37, omote_dora) + ms_h.meld_omote_dora;
        const int hero_aka =
            mahcu::v73_detail::count_hand_aka(h37, rules.use_red_fives) + ms_h.meld_aka;
        mahcu::YakuDist16V73 hero_yd = mahcu::compute_yaku_dist16_v73(
            h37,
            cur_melds,
            actor_mc,
            actor_conc,
            live_cnt,
            round_wind,
            actor_sw
        );
        const int bsh = is_disc ? static_cast<int>(sh.min_d_sh) : static_cast<int>(sh.full_sh);
        mahcu::clamp_yaku_dist_to_shanten_v73(
            hero_yd,
            ts.view,
            h37,
            cur_melds,
            actor_mc,
            bsh > 0 ? bsh : 0
        );
        put_ext(34, 0, d6(hero_yd.yakuhai));
        put_ext(34, 1, d6(hero_yd.tanyao));
        put_ext(34, 2, d6(hero_yd.pinfu));
        put_ext(34, 3, d6(hero_yd.iipeikou));
        put_ext(34, 4, d6(hero_yd.toitoi));
        put_ext(34, 5, d6(hero_yd.sanankou));
        put_ext(34, 6, d6(hero_yd.sanshoku));
        put_ext(34, 7, d6(hero_yd.ittsu));
        put_ext(34, 8, d6(hero_yd.chanta));
        put_ext(34, 9, d6(hero_yd.junchan));
        put_ext(34, 10, d6(hero_yd.honroutou));
        put_ext(34, 11, d6(hero_yd.honitsu));
        put_ext(34, 12, d6(hero_yd.chinitsu));
        put_ext(34, 13, d6(hero_yd.chiitoi));
        put_ext(34, 14, d6(hero_yd.shousangen));
        put_ext(34, 15, d6(hero_yd.kokushi_yakuman));
        put_ext(38, 4, std::min(2.0F, static_cast<float>(hero_dora + hero_aka) * 0.125F));
        put_ext(38, 5, mahcu::open_yaku_readiness_v73(hero_yd));

        mahcu::CandFeatV73Ctx cf_ctx{};
        const auto cert_rules =
            mahcu::agari_cert_rules_from_rule_config(rules, rlim, mahcu::kTargetScore * 100);
        for (int p = 0; p < 4; ++p) {
            cf_ctx.sctx.scores_pts[p] = static_cast<std::int32_t>(st.round.score[p]) * 100;
            cf_ctx.sctx.init_wind[p] = static_cast<std::uint8_t>(st.round.init_wind[p] & 3);
        }
        cf_ctx.sctx.actor = actor;
        cf_ctx.sctx.dealer = dealer;
        cf_ctx.sctx.round_num = round_idx;
        cf_ctx.sctx.honba = static_cast<int>(st.round.honba);
        cf_ctx.sctx.kyotaku = static_cast<int>(st.round.kyotaku);
        cf_ctx.sctx.live_wall = wall_rem;
        cf_ctx.sctx.unseen_total = unseen_total;
        cf_ctx.sctx.cert_rules = cert_rules;
        cf_ctx.round_wind = round_wind;
        cf_ctx.seat_wind = actor_sw;
        cf_ctx.actor_mc = actor_mc;
        cf_ctx.actor_concealed = actor_conc;
        cf_ctx.actor_riichi = actor_rii;
        cf_ctx.permanent_pass_furiten = (st.players.furiten_by_pass[actor] != 0 && actor_rii);
        cf_ctx.riichi_legal = (st.legal_action_mask[mahcu::kActionRiichi] != 0U);
        cf_ctx.use_red_fives = rules.use_red_fives;
        cf_ctx.single_double_yakuman = rules.enable_single_double_yakuman;
        cf_ctx.base_sh = bsh;
        cf_ctx.base_uk = static_cast<int>(sh.max_best_ukeire);
        cf_ctx.target = target;
        cf_ctx.last_player = static_cast<int>(st.round.last_player);
        cf_ctx.last_draw = static_cast<int>(st.round.last_draw);
        cf_ctx.hero_draws_left = hero_draws_left;
        cf_ctx.n_opp_threat = n_opp_threat;
        cf_ctx.own_river_mask = own_disc_mask[actor];
        cf_ctx.riichi_tenpai_mask = sh.riichi_tenpai_mask;
        mahcu::RyukyokuV72In ry_in{};
        for (int p = 0; p < 4; ++p) {
            ry_in.scores_pts[p] = cf_ctx.sctx.scores_pts[p];
            ry_in.init_wind[p] = cf_ctx.sctx.init_wind[p];
        }
        ry_in.actor = actor;
        ry_in.dealer = dealer;
        ry_in.round_num = round_idx;
        ry_in.cert_rules = cert_rules;
        cf_ctx.ryukyoku = mahcu::compute_v72_ryukyoku_swing(ry_in);

        const bool can_tsumo = (st.legal_action_mask[mahcu::kActionTsumo] != 0U);
        const bool can_ron = (st.legal_action_mask[mahcu::kActionRon] != 0U);
        if (can_ron || can_tsumo) {
            int hero_full[34];
            for (int f = 0; f < 34; ++f) {
                hero_full[f] = static_cast<int>(st.players.hand[actor][f]);
            }
            mahcu::v72_detail::v72_add_melds_face34(cur_melds, actor_mc, hero_full);
            const int win_face = (target >= 0 && target < mahcu::kTileTypesWithRed)
                ? mahcu::to_tile_type(target)
                : -1;
            if (!can_tsumo && win_face >= 0 && win_face < 34) {
                ++hero_full[win_face];
            }
            int num_omote_dora = 0;
            int obs_ura_k = 0;
            for (int d = 0; d < mahcu::kMaxDoraIndicators; ++d) {
                const int di = static_cast<int>(st.round.dora_indicators[d]);
                if (di >= 0 && di < mahcu::kTileTypesWithRed) {
                    ++num_omote_dora;
                    if (actor_rii && rules.enable_ura_dora) {
                        const int ui = static_cast<int>(st.round.ura_dora_indicators[d]);
                        if (ui >= 0 && ui < mahcu::kTileTypesWithRed) {
                            obs_ura_k += hero_full[mahcu::v72_detail::dora_next_face(
                                mahcu::to_tile_type(ui)
                            )];
                        }
                    }
                }
            }
            int tot_melds = 0;
            for (int p = 0; p < 4; ++p) {
                tot_melds += static_cast<int>(st.players.meld_counts[p]);
            }
            mahcu::OfferedWinV72In ow_in{};
            for (int p = 0; p < 4; ++p) {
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
            ow_in.ron_target_seat = static_cast<int>(st.round.last_player);
            ow_in.fan_raw = static_cast<int>(st.players.fan[actor][mahcu::kWinCurrentTile]);
            ow_in.fu_raw = static_cast<int>(st.players.fu[actor][mahcu::kWinCurrentTile]);
            ow_in.obs_ura_k = obs_ura_k;
            ow_in.actor_riichi = actor_rii;
            ow_in.actor_ippatsu = (st.players.ippatsu[actor] != 0);
            ow_in.actor_double_riichi = (st.players.double_riichi[actor] != 0);
            ow_in.after_kan = (st.round.can_after_kan != 0);
            ow_in.robbing_kan = (st.round.kan_declared != 0);
            ow_in.is_haitei = (st.round.is_haitei != 0);
            ow_in.pure_first_turn =
                ((mahcu::kFirstDrawIndex - static_cast<int>(st.round.next_deck_ix)) <= 4) &&
                (tot_melds == 0);
            ow_in.pao_active =
                mahcu::v72_detail::v72_pao_active_from_melds(cur_melds, actor_mc, rules);
            ow_in.num_ura_slots = rules.enable_ura_dora ? num_omote_dora : 0;
            ow_in.cert_rules = cert_rules;
            cf_ctx.offered_win =
                mahcu::compute_v72_offered_win_features(ow_in, live_cnt, hero_full);
        }

        if (!is_disc && target >= 0 && target < mahcu::kTileTypesWithRed) {
            const int tf = mahcu::to_tile_type(target);
            if (mahcu::stage2b_detail::h37_face_cnt(h37, tf) < 4) {
                h37[target] = static_cast<mahcu::i8>(h37[target] + 1);
                mahcu::YakuDist16V73 yd_t = mahcu::compute_yaku_dist16_v73(
                    h37,
                    cur_melds,
                    actor_mc,
                    actor_conc,
                    live_cnt,
                    round_wind,
                    actor_sw
                );
                mahcu::clamp_yaku_dist_to_shanten_v73(yd_t, ts.view, h37, cur_melds, actor_mc, -1);
                h37[target] = static_cast<mahcu::i8>(h37[target] - 1);
                const int d_hon =
                    std::min(static_cast<int>(yd_t.honitsu), static_cast<int>(yd_t.chinitsu));
                const int d_ss =
                    std::min(static_cast<int>(yd_t.sanshoku), static_cast<int>(yd_t.ittsu));
                const int d_ch = std::min(
                    static_cast<int>(yd_t.chanta),
                    std::min(static_cast<int>(yd_t.junchan), static_cast<int>(yd_t.honroutou))
                );
                const int d_pf =
                    std::min(static_cast<int>(yd_t.pinfu), static_cast<int>(yd_t.iipeikou));
                const int est_h = hero_dora + static_cast<int>(omote_dora[tf]) + hero_aka +
                    ((rules.use_red_fives && mahcu::is_red_tile(target)) ? 1 : 0) +
                    mahcu::best_likely_yaku_han_v73(yd_t, actor_conc);
                put_ext(tf, 7, d4(static_cast<int>(yd_t.tanyao)));
                put_ext(tf, 8, d4(d_hon));
                put_ext(tf, 9, d4(static_cast<int>(yd_t.toitoi)));
                put_ext(tf, 10, d4(d_ss));
                put_ext(tf, 11, d4(d_ch));
                put_ext(tf, 12, actor_conc ? d4(d_pf) : 0.0F);
                put_ext(tf, 13, mahcu::open_yaku_readiness_v73(yd_t));
                put_ext(tf, 14, std::min(1.5F, static_cast<float>(est_h) * 0.125F));
            }
        } else if (is_disc) {
            bool has_ev = false;
            float best_ev = -2.0F;
            float min_ev = 2.0F;
            for (int f = 0; f < 34; ++f) {
                if (st.players.hand[actor][f] <= 0) {
                    continue;
                }
                const int rm_idx = (mahcu::is_five_type(f) && h37[f] <= 0) ? mahcu::to_red(f) : f;
                if (h37[rm_idx] <= 0) {
                    continue;
                }
                h37[rm_idx] = static_cast<mahcu::i8>(h37[rm_idx] - 1);
                mahcu::YakuDist16V73 yd = mahcu::compute_yaku_dist16_v73(
                    h37,
                    cur_melds,
                    actor_mc,
                    actor_conc,
                    live_cnt,
                    round_wind,
                    actor_sw
                );
                const int psh = static_cast<int>(sh.d_min[f]);
                mahcu::clamp_yaku_dist_to_shanten_v73(
                    yd,
                    ts.view,
                    h37,
                    cur_melds,
                    actor_mc,
                    psh > 0 ? psh : 0
                );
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
                const int est_h = std::max(0, hero_dora - static_cast<int>(omote_dora[f])) +
                    std::max(0,
                             hero_aka -
                                 ((rules.use_red_fives && mahcu::is_red_tile(rm_idx)) ? 1 : 0)) +
                    mahcu::best_likely_yaku_han_v73(yd, actor_conc);
                put_ext(f, 7, d4(static_cast<int>(yd.tanyao)));
                put_ext(f, 8, d4(d_hon));
                put_ext(f, 9, d4(static_cast<int>(yd.toitoi)));
                put_ext(f, 10, d4(d_ss));
                put_ext(f, 11, d4(d_ch));
                put_ext(f, 12, actor_conc ? d4(d_pf) : 0.0F);
                put_ext(f, 13, mahcu::open_yaku_readiness_v73(yd));
                put_ext(f, 14, std::min(1.5F, static_cast<float>(est_h) * 0.125F));
                if (actor_conc && !actor_rii &&
                    ((sh.riichi_tenpai_mask >> static_cast<mahcu::u32>(f)) & 1ULL) != 0ULL) {
                    const mahcu::u64 wm =
                        mahcu::v72_detail::v72_wait_mask_13(ts.view, h37, actor_mc);
                    const bool fur_d =
                        (((sh.disc_tenpai_furiten_mask >> static_cast<mahcu::u32>(f)) & 1ULL) !=
                         0ULL);
                    const auto ev = mahcu::compute_v73_dama_riichi_ev(
                        ts.view,
                        h37,
                        cur_melds,
                        actor_mc,
                        true,
                        wm,
                        live_cnt,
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
                    put_ext(f, 0, ev.delta_ev_rii_minus_dama);
                    put_ext(f, 1, ev.p_win_d);
                    put_ext(f, 2, ev.p_win_r);
                    best_ev = has_ev ? std::max(best_ev, ev.delta_ev_rii_minus_dama)
                                     : ev.delta_ev_rii_minus_dama;
                    min_ev = has_ev ? std::min(min_ev, ev.delta_ev_rii_minus_dama)
                                    : ev.delta_ev_rii_minus_dama;
                    has_ev = true;
                }
                h37[rm_idx] = static_cast<mahcu::i8>(h37[rm_idx] + 1);
            }
            if (has_ev) {
                put_ext(38, 0, best_ev);
                put_ext(38, 1, (min_ev < -0.02F) ? 1.0F : 0.0F);
            }
        }

        mahcu::u16 m_scr[4];
        float best_ce_by_d[34] = {};
        float best_ce = 0.0F;
        float best_ch = 0.0F;
        float best_cda = 0.0F;
        bool any_cl = false;
        for (int act = 0; act < mahcu::kNumActionsV71; ++act) {
            const mahcu::i8* row = ref_desc_dense.data() + static_cast<std::size_t>(act) * 16U;
            if (row[0] < 0) {
                continue;
            }
            const auto cfo = mahcu::compute_v73_cand_feat_for_action(
                ts.view,
                cf_ctx,
                static_cast<int>(row[0]),
                static_cast<int>(row[1]),
                static_cast<int>(row[3]),
                static_cast<int>(row[4]),
                h37,
                cur_melds,
                m_scr,
                live_cnt,
                omote_dora,
                max_d1_arr,
                sh,
                nullptr,
                nullptr,
                nullptr
            );
            mahcu::u16* dst_c = ref_cf_dense.data() + static_cast<std::size_t>(act) * 16U;
            dst_c[0] = f_to_bf(cfo.c0_shanten);
            dst_c[1] = f_to_bf(cfo.c1_d_sh);
            dst_c[2] = f_to_bf(cfo.c2_ukeire);
            dst_c[3] = f_to_bf(cfo.c3_d_uk);
            dst_c[4] = f_to_bf(cfo.c4_yaku_ready_all);
            dst_c[5] = f_to_bf(cfo.c5_han_min);
            dst_c[6] = f_to_bf(cfo.c6_dora);
            dst_c[7] = f_to_bf(cfo.c7_aka);
            dst_c[8] = f_to_bf(cfo.c8_exp_win_pts);
            dst_c[9] = f_to_bf(cfo.c9_waits);
            dst_c[10] = f_to_bf(cfo.c10_furiten);
            dst_c[11] = f_to_bf(cfo.c11_best_disc_safety);
            dst_c[12] = f_to_bf(cfo.c12_menzen_kept);
            dst_c[13] = f_to_bf(cfo.c13_reversal_tier);
            dst_c[14] = f_to_bf(cfo.c14_red5_call);
            dst_c[15] = f_to_bf(cfo.c15_signed_dama_vs_rii_ev);
            if (act == mahcu::kActionPon || act == mahcu::kActionPonRed ||
                act == mahcu::kActionOpenKan || mahcu::is_chi_action(act)) {
                any_cl = true;
                best_ce = std::max(best_ce, cfo.c8_exp_win_pts);
                best_ch = std::max(best_ch, cfo.c5_han_min);
                best_cda = std::max(
                    best_cda,
                    std::min(
                        2.0F,
                        static_cast<float>(cfo.post_omote_dora + cfo.post_aka_cnt) * 0.125F
                    )
                );
                mahcu::u64 bm = cfo.best_disc_mask;
                while (bm != 0ULL) {
                    const int bd = mahcu::stage2b_detail::ctz64(bm);
                    bm &= (bm - 1ULL);
                    if (bd >= 0 && bd < 34) {
                        best_ce_by_d[bd] = std::max(best_ce_by_d[bd], cfo.c8_exp_win_pts);
                    }
                }
            }
        }
        if (any_cl) {
            for (int f = 0; f < 34; ++f) {
                if (best_ce_by_d[f] > 0.0F) {
                    put_ext(f, 15, best_ce_by_d[f]);
                }
            }
            put_ext(38, 6, best_ce);
            put_ext(38, 7, best_ch);
            put_ext(38, 8, best_cda);
        }
    }

    // ReadingTarget CPU reference decoded directly from encode_priv_tokens_v72 cols 128..143.
    std::vector<mahcu::u16> ref_priv(mahcu::kPrivTokenFloatsV72, 0U);
    mahcu::encode_priv_tokens_v72(ts.view, st, rules, meta, ref_priv.data());
    constexpr int kP = mahcu::kTokenWidthV72;
    for (int o = 0; o < 3; ++o) {
        const int r = 35 + o;
        const auto base = static_cast<std::size_t>(r * mahcu::kPrivTokenWidthV72 + kP);
        const float sh_f = bf_to_f(ref_priv[base + 0U]);
        const int sh_c = mahcu::clamp_int(static_cast<int>(std::rint(sh_f * 7.0F)), 0, 3);
        ref_ropp[static_cast<std::size_t>(o * 8 + 0)] =
            (bf_to_f(ref_priv[base + 2U]) > 0.5F) ? 1.0F : 0.0F;
        ref_ropp[static_cast<std::size_t>(o * 8 + 1 + sh_c)] = 1.0F;
        ref_ropp[static_cast<std::size_t>(o * 8 + 5)] =
            (bf_to_f(ref_priv[base + 10U]) > 0.5F) ? 1.0F : 0.0F;
        ref_ropp[static_cast<std::size_t>(o * 8 + 6)] = bf_to_f(ref_priv[base + 11U]);
        ref_ropp[static_cast<std::size_t>(o * 8 + 7)] = bf_to_f(ref_priv[base + 12U]);
    }
    for (int f = 0; f < 34; ++f) {
        const auto base = static_cast<std::size_t>(f * mahcu::kPrivTokenWidthV72 + kP);
        ref_rtile[static_cast<std::size_t>(f * 3 + 0)] = bf_to_f(ref_priv[base + 12U]);
        ref_rtile[static_cast<std::size_t>(f * 3 + 1)] =
            (bf_to_f(ref_priv[base + 13U]) > 0.5F) ? 1.0F : 0.0F;
        ref_rtile[static_cast<std::size_t>(f * 3 + 2)] =
            (bf_to_f(ref_priv[base + 14U]) > 0.5F) ? 1.0F : 0.0F;
    }

    if (enable_s3) {
        for (int f = 0; f < 27; ++f) {
            ref_tok72[static_cast<std::size_t>(f * mahcu::kTokenWidthV72 + 95)] = 0U;
        }
        for (int rel = 0; rel < 4; ++rel) {
            mahcu::u16* r =
                ref_tok72.data() + static_cast<std::size_t>((34 + rel) * mahcu::kTokenWidthV72);
            float vals[3] = {bf_to_f(r[45]), bf_to_f(r[46]), bf_to_f(r[47])};
            std::sort(vals, vals + 3);
            r[45] = f_to_bf(vals[0]);
            r[46] = f_to_bf(vals[1]);
            r[47] = f_to_bf(vals[2]);
            for (int m = 0; m < 4; ++m) {
                if (bf_to_f(r[65 + m * 6]) > 0.0F) {
                    const int s_idx = mahcu::clamp_int(
                        static_cast<int>(std::rint(bf_to_f(r[66 + m * 6]) * 3.0F)),
                        0,
                        3
                    );
                    if (s_idx < 3) {
                        r[66 + m * 6] = 0x3F00U;
                    }
                }
            }
        }
    }
}
