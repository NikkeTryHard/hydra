
#pragma once

namespace mahcu {

MAHCU_HD MAHCU_STAGE2B_INLINE OfferedWinV72Out compute_v72_offered_win_features(
    const OfferedWinV72In& in,
    const int unseen_face34[34],
    const int hero_full_face34[34]
) noexcept {
    OfferedWinV72Out out{};
    if (!in.can_ron && !in.can_tsumo) {
        return out;
    }
    const int hero = in.actor & 3;
    const int dlr = in.dealer & 3;
    const bool is_tsumo = in.can_tsumo;
    if (!is_tsumo &&
        (in.ron_target_seat < 0 || in.ron_target_seat >= 4 || in.ron_target_seat == hero)) {
        return out;
    }

    const bool hand_yakuman = (in.fu_raw == 0 && in.fan_raw > 0);
    const bool is_yakuman = hand_yakuman || (is_tsumo && in.pure_first_turn);
    if (!is_yakuman && in.fu_raw <= 0) {
        return out;
    }
    int fan_pre_ura = in.fan_raw;
    if (hand_yakuman) {
        fan_pre_ura += (is_tsumo && in.pure_first_turn) ? 1 : 0;
    } else if (is_tsumo && in.pure_first_turn) {
        fan_pre_ura = 1;
    } else {
        if (in.actor_riichi && in.obs_ura_k > 0) {
            fan_pre_ura -= in.obs_ura_k;
        }
        const int ip = (in.actor_ippatsu && in.actor_riichi) ? 1 : 0;
        const int dr = in.actor_double_riichi ? 1 : 0;
        if (is_tsumo) {
            const int rk = in.after_kan ? 1 : 0;
            const int ht = (in.is_haitei && !in.after_kan) ? 1 : 0;
            fan_pre_ura += rk + ip + dr + ht;
        } else {
            const int ck = in.robbing_kan ? 1 : 0;
            const int ht = (in.is_haitei && !in.robbing_kan) ? 1 : 0;
            fan_pre_ura += ip + dr + ck + ht;
        }
        if (fan_pre_ura < 1) {
            fan_pre_ura = 1;
        }
    }
    const int eff_fu = is_yakuman ? 0 : in.fu_raw;
    const int bp = is_yakuman ? (8000 * fan_pre_ura)
                              : yaku_score(fan_pre_ura, eff_fu, in.cert_rules.kiriage_mangan);

    const std::uint32_t iw_pack = agari_pack_init_wind(in.init_wind);
    const int pre_rank = agari_compute_rank(
        in.scores_pts[0],
        in.scores_pts[1],
        in.scores_pts[2],
        in.scores_pts[3],
        iw_pack,
        hero
    );

    std::int32_t s0 = in.scores_pts[0];
    std::int32_t s1 = in.scores_pts[1];
    std::int32_t s2 = in.scores_pts[2];
    std::int32_t s3 = in.scores_pts[3];
    const std::int32_t kyo_pts = static_cast<std::int32_t>(in.kyotaku) * 1000;
    const bool hero_is_dlr = (hero == dlr);
    std::int32_t hero_gain = 0;

    if (is_tsumo) {
        const std::int32_t honba_t = static_cast<std::int32_t>(in.honba) * 100;
        hero_gain = kyo_pts;
        for (int p = 0; p < 4; ++p) {
            if (p == hero) {
                continue;
            }
            const int mult = (hero_is_dlr || p == dlr) ? 2 : 1;
            const std::int32_t pay = agari_ceil100(bp * mult) + honba_t;
            if (p == 0) {
                s0 -= pay;
            } else if (p == 1) {
                s1 -= pay;
            } else if (p == 2) {
                s2 -= pay;
            } else {
                s3 -= pay;
            }
            hero_gain += pay;
        }
    } else {
        const std::int32_t honba_r = static_cast<std::int32_t>(in.honba) * 300;
        const int ron_mult = hero_is_dlr ? 6 : 4;
        const std::int32_t pay = agari_ceil100(bp * ron_mult) + honba_r;
        const int tgt = in.ron_target_seat;
        if (tgt == 0) {
            s0 -= pay;
        } else if (tgt == 1) {
            s1 -= pay;
        } else if (tgt == 2) {
            s2 -= pay;
        } else {
            s3 -= pay;
        }
        hero_gain = pay + kyo_pts;
    }

    if (hero == 0) {
        s0 += hero_gain;
    } else if (hero == 1) {
        s1 += hero_gain;
    } else if (hero == 2) {
        s2 += hero_gain;
    } else {
        s3 += hero_gain;
    }

    const int post_rank = agari_compute_rank(s0, s1, s2, s3, iw_pack, hero);
    const bool ends_game =
        agari_game_ends(s0, s1, s2, s3, iw_pack, dlr, in.round_num, hero_is_dlr, in.cert_rules);
    const bool escapes_4th = (pre_rank == 3 && post_rank < 3);
    // Tenhou Houou allows Double-Ron, so CertTop (`wins_1st`) stays conservative on Rons.
    // `still_4th_ends` stays active on non-Pao Rons so Oorasu suicide-Ron masking and RL
    // win-mask exemption do not go dead under `RuleConfig::tenhou_houou()`.
    const bool still_4th_ends = (ends_game && post_rank == 3 && !in.pao_active);
    const bool wins_1st =
        (ends_game && post_rank == 0 && !in.pao_active &&
         (is_tsumo || !in.cert_rules.allow_double_ron));

    bool is_cert_bottom = false;
    if (is_tsumo && in.live_wall > 0 && !in.pao_active && pre_rank == 3) {
        const std::uint32_t ura_mask = (unseen_face34 != nullptr && hero_full_face34 != nullptr)
            ? agari_reachable_ura_mask(
                  unseen_face34,
                  hero_full_face34,
                  in.actor_riichi,
                  in.num_ura_slots
              )
            : 1U;
        AgariCertInput ci{};
        for (int p = 0; p < 4; ++p) {
            ci.scores[p] = in.scores_pts[p];
            ci.init_wind[p] = in.init_wind[p];
        }
        ci.hero_seat = hero;
        ci.dealer = dlr;
        ci.round_num = in.round_num;
        ci.honba = in.honba;
        ci.kyotaku = in.kyotaku;
        ci.live_wall = in.live_wall;
        ci.is_tsumo = true;
        ci.ron_target_seat = -1;
        ci.base_han = fan_pre_ura;
        ci.base_fu = eff_fu;
        ci.is_yakuman = is_yakuman;
        ci.reachable_ura_mask = ura_mask;
        ci.pao_active = false;
        is_cert_bottom = (agari_certify_win(ci, in.cert_rules) == AgariCert::CertBottom);
    }

    out.seat34_112_han_norm =
        is_yakuman ? 1.5F : v72_clamp_f32(static_cast<float>(fan_pre_ura) * 0.125F, 0.0F, 1.5F);
    out.seat34_113_pts_norm =
        v72_clamp_f32(static_cast<float>(hero_gain) * (1.0F / 16000.0F), 0.0F, 3.0F);
    out.seat34_114_post_rank = static_cast<float>(post_rank) * (1.0F / 3.0F);
    out.seat34_115_rank_gain =
        v72_clamp_f32(static_cast<float>(pre_rank - post_rank) * (1.0F / 3.0F), -1.0F, 1.0F);
    out.match38_112_ends_game = ends_game ? 1.0F : 0.0F;
    out.match38_113_escapes_4th = escapes_4th ? 1.0F : 0.0F;
    out.match38_114_is_cert_bottom = is_cert_bottom ? 1.0F : 0.0F;
    out.match38_115_wins_1st = wins_1st ? 1.0F : 0.0F;
    out.match38_116_still_4th_ends = still_4th_ends ? 1.0F : 0.0F;
    return out;
}

MAHCU_HD MAHCU_STAGE2B_INLINE DamaWaitV72Out compute_v72_dama_yaku_for_waits(
    const Tables& tables,
    const i8 hand37_13[kTileTypesWithRed],
    const u16* melds,
    int meld_count,
    bool is_concealed,
    u64 wait_mask_34,
    const int* live_cnt,
    int round_wind,
    int seat_wind,
    const i8 omote_dora[kTileTypes],
    bool use_red_fives,
    bool single_double_yakuman,
    const DamaScoreCtxV72* sctx = nullptr,
    bool unit_yaku_weight = false
) noexcept {
    DamaWaitV72Out out{};
    if (wait_mask_34 == 0ULL) {
        return out;
    }

    float sum_lw_all = 0.0F;
    float sum_lw_draw = 0.0F;
    float sum_lw_yaku = 0.0F;
    float sum_dama_han_w = 0.0F;
    float sum_riichi_han_w = 0.0F;
    float sum_d_ron_gain = 0.0F;
    float sum_d_tsumo_gain = 0.0F;
    float sum_rii_diff = 0.0F;
    float sum_d_ends = 0.0F;
    float sum_d_still_4th = 0.0F;
    int sum_dama_num0 = 0;
    int sum_dama_num1 = 0;
    int sum_dama_num2 = 0;
    int sum_eff_num0 = 0;
    int sum_eff_num1 = 0;
    int sum_eff_num2 = 0;

    const bool do_score = (sctx != nullptr);
    const int hero = do_score ? (sctx->actor & 3) : 0;
    const int dlr = do_score ? (sctx->dealer & 3) : 0;
    const bool hero_is_dlr = (hero == dlr);
    const std::uint32_t iw_pack = do_score ? agari_pack_init_wind(sctx->init_wind) : 0U;
    const std::int32_t b0 = do_score ? sctx->scores_pts[0] : 0;
    const std::int32_t b1 = do_score ? sctx->scores_pts[1] : 0;
    const std::int32_t b2 = do_score ? sctx->scores_pts[2] : 0;
    const std::int32_t b3 = do_score ? sctx->scores_pts[3] : 0;
    const int pre_rank = do_score ? agari_compute_rank(b0, b1, b2, b3, iw_pack, hero) : 0;
    const std::int32_t kyo_pts = do_score ? (static_cast<std::int32_t>(sctx->kyotaku) * 1000) : 0;
    const std::int32_t honba_ron = do_score ? (static_cast<std::int32_t>(sctx->honba) * 300) : 0;
    const std::int32_t honba_tsumo = do_score ? (static_cast<std::int32_t>(sctx->honba) * 100) : 0;
    const std::int32_t r0 = b0 - ((hero == 0) ? 1000 : 0);
    const std::int32_t r1 = b1 - ((hero == 1) ? 1000 : 0);
    const std::int32_t r2 = b2 - ((hero == 2) ? 1000 : 0);
    const std::int32_t r3 = b3 - ((hero == 3) ? 1000 : 0);
    const std::int32_t r_kyo_pts = kyo_pts + 1000;
    const int rank_after_dep =
        (do_score && is_concealed) ? agari_compute_rank(r0, r1, r2, r3, iw_pack, hero) : pre_rank;
    const bool kiriage = do_score && sctx->cert_rules.kiriage_mangan;

    u64 rem = wait_mask_34 & ((1ULL << 34U) - 1ULL);
    while (rem != 0ULL) {
        const int w = stage2b_detail::ctz64(rem);
        rem &= (rem - 1ULL);
        const int raw_lw_i = (live_cnt != nullptr) ? live_cnt[w] : 1;
        const int lw_i = unit_yaku_weight ? 1 : raw_lw_i;
        if (lw_i <= 0) {
            continue;
        }
        const float lw = static_cast<float>(lw_i);
        const int draw_lw_i = (raw_lw_i > 0) ? raw_lw_i : 0;
        sum_lw_draw = stage2b_detail::fadd_rn(sum_lw_draw, static_cast<float>(draw_lw_i));
        const YakuValue yv = yaku_evaluate(
            tables,
            hand37_13,
            melds,
            meld_count,
            w,
            false,
            true,
            round_wind,
            seat_wind,
            omote_dora,
            use_red_fives,
            nullptr,
            single_double_yakuman
        );
        const bool is_yk = yv.has_yaku && (yv.fu == 0);
        sum_lw_all = stage2b_detail::fadd_rn(sum_lw_all, lw);
        if (yv.has_yaku) {
            const float d_han = is_yk ? 13.0F : static_cast<float>(yv.fan);
            sum_lw_yaku = stage2b_detail::fadd_rn(sum_lw_yaku, lw);
            sum_dama_han_w =
                stage2b_detail::fadd_rn(sum_dama_han_w, stage2b_detail::fmul_rn(lw, d_han));
        }
        if (is_concealed) {
            const float r_han =
                is_yk ? 13.0F : stage2b_detail::fadd_rn(1.0F, static_cast<float>(yv.fan));
            sum_riichi_han_w =
                stage2b_detail::fadd_rn(sum_riichi_han_w, stage2b_detail::fmul_rn(lw, r_han));
        }

        if (do_score) {
            const bool dama_ron_valid = yv.has_yaku;
            const bool dama_tsumo_valid = yv.has_yaku || is_concealed;
            const int safe_fu = is_yk ? 0 : ((yv.fu >= 20) ? yv.fu : 20);

            float d_ron_gain = 0.0F;
            int d_d0 = 0;
            int d_d1 = 0;
            int d_d2 = 0;
            if (dama_ron_valid) {
                const int dr_bp = is_yk ? (8000 * yv.fan) : yaku_score(yv.fan, safe_fu, kiriage);
                d_ron_gain = stage2b_detail::ron_rank_delta_per_opp(
                    b0,
                    b1,
                    b2,
                    b3,
                    iw_pack,
                    hero,
                    hero_is_dlr,
                    pre_rank,
                    dr_bp,
                    honba_ron,
                    kyo_pts,
                    d_d0,
                    d_d1,
                    d_d2
                );
            }

            float d_tsumo_gain = 0.0F;
            bool d_ends = false;
            bool d_still_4th = false;
            if (dama_tsumo_valid) {
                const int t_han = is_yk ? yv.fan : (yv.fan + (is_concealed ? 1 : 0));
                const int t_fu = is_yk ? 0 : ((is_concealed && yv.fu == 30) ? 20 : safe_fu);
                const int dt_bp = is_yk ? (8000 * t_han) : yaku_score(t_han, t_fu, kiriage);
                stage2b_detail::tsumo_eval(
                    b0,
                    b1,
                    b2,
                    b3,
                    iw_pack,
                    hero,
                    dlr,
                    sctx->round_num,
                    pre_rank,
                    dt_bp,
                    honba_tsumo,
                    kyo_pts,
                    sctx->cert_rules,
                    d_tsumo_gain,
                    d_ends,
                    d_still_4th
                );
            }

            sum_d_ron_gain =
                stage2b_detail::fadd_rn(sum_d_ron_gain, stage2b_detail::fmul_rn(lw, d_ron_gain));
            sum_d_tsumo_gain = stage2b_detail::fadd_rn(
                sum_d_tsumo_gain,
                stage2b_detail::fmul_rn(lw, d_tsumo_gain)
            );
            if (d_ends) {
                sum_d_ends = stage2b_detail::fadd_rn(sum_d_ends, lw);
            }
            if (d_still_4th) {
                sum_d_still_4th = stage2b_detail::fadd_rn(sum_d_still_4th, lw);
            }

            int r_d0 = 0;
            int r_d1 = 0;
            int r_d2 = 0;
            if (is_concealed) {
                const int rr_han = is_yk ? yv.fan : (yv.fan + 1);
                const int rr_bp = is_yk ? (8000 * rr_han) : yaku_score(rr_han, safe_fu, kiriage);
                const float r_ron_gain = stage2b_detail::ron_rank_delta_per_opp(
                    r0,
                    r1,
                    r2,
                    r3,
                    iw_pack,
                    hero,
                    hero_is_dlr,
                    pre_rank,
                    rr_bp,
                    honba_ron,
                    r_kyo_pts,
                    r_d0,
                    r_d1,
                    r_d2
                );
                const int rt_han = is_yk ? yv.fan : (yv.fan + 2);
                const int rt_fu = is_yk ? 0 : ((yv.fu == 30) ? 20 : safe_fu);
                const int rt_bp = is_yk ? (8000 * rt_han) : yaku_score(rt_han, rt_fu, kiriage);
                float r_tsumo_gain = 0.0F;
                bool r_ends_unused = false;
                bool r_4th_unused = false;
                stage2b_detail::tsumo_eval(
                    r0,
                    r1,
                    r2,
                    r3,
                    iw_pack,
                    hero,
                    dlr,
                    sctx->round_num,
                    pre_rank,
                    rt_bp,
                    honba_tsumo,
                    r_kyo_pts,
                    sctx->cert_rules,
                    r_tsumo_gain,
                    r_ends_unused,
                    r_4th_unused
                );
                const float d_avg = stage2b_detail::fmul_rn(
                    0.5F,
                    stage2b_detail::fadd_rn(d_ron_gain, d_tsumo_gain)
                );
                const float r_avg = stage2b_detail::fmul_rn(
                    0.5F,
                    stage2b_detail::fadd_rn(r_ron_gain, r_tsumo_gain)
                );
                sum_rii_diff = stage2b_detail::fadd_rn(
                    sum_rii_diff,
                    stage2b_detail::fmul_rn(lw, stage2b_detail::fsub_rn(r_avg, d_avg))
                );
            }
            sum_dama_num0 += lw_i * d_d0;
            sum_dama_num1 += lw_i * d_d1;
            sum_dama_num2 += lw_i * d_d2;
            const int eff_d0 = dama_ron_valid ? d_d0 : (is_concealed ? r_d0 : 0);
            const int eff_d1 = dama_ron_valid ? d_d1 : (is_concealed ? r_d1 : 0);
            const int eff_d2 = dama_ron_valid ? d_d2 : (is_concealed ? r_d2 : 0);
            sum_eff_num0 += lw_i * eff_d0;
            sum_eff_num1 += lw_i * eff_d1;
            sum_eff_num2 += lw_i * eff_d2;
        }
    }

    if (sum_lw_all > 0.0F) {
        out.dama_yaku_live_frac =
            v72_clamp_f32(stage2b_detail::fdiv_rn(sum_lw_yaku, sum_lw_all), 0.0F, 1.0F);
        if (sum_lw_yaku > 0.0F) {
            out.dama_han_live_avg = v72_clamp_f32(
                stage2b_detail::fmul_rn(
                    stage2b_detail::fdiv_rn(sum_dama_han_w, sum_lw_yaku),
                    0.125F
                ),
                0.0F,
                1.5F
            );
        }
        if (is_concealed) {
            out.riichi_han_live_avg = v72_clamp_f32(
                stage2b_detail::fmul_rn(
                    stage2b_detail::fdiv_rn(sum_riichi_han_w, sum_lw_all),
                    0.125F
                ),
                0.0F,
                1.5F
            );
        }
        if (do_score) {
            out.dama_ron_avg_rank_gain =
                v72_clamp_f32(stage2b_detail::fdiv_rn(sum_d_ron_gain, sum_lw_all), -1.0F, 1.0F);
            const float denom_rel = stage2b_detail::fmul_rn(3.0F, sum_lw_all);
            out.dama_ron_rank_gain_rel[0] = v72_clamp_f32(
                stage2b_detail::fdiv_rn(static_cast<float>(sum_dama_num0), denom_rel),
                -1.0F,
                1.0F
            );
            out.dama_ron_rank_gain_rel[1] = v72_clamp_f32(
                stage2b_detail::fdiv_rn(static_cast<float>(sum_dama_num1), denom_rel),
                -1.0F,
                1.0F
            );
            out.dama_ron_rank_gain_rel[2] = v72_clamp_f32(
                stage2b_detail::fdiv_rn(static_cast<float>(sum_dama_num2), denom_rel),
                -1.0F,
                1.0F
            );
            out.eff_ron_rank_gain_rel[0] = v72_clamp_f32(
                stage2b_detail::fdiv_rn(static_cast<float>(sum_eff_num0), denom_rel),
                -1.0F,
                1.0F
            );
            out.eff_ron_rank_gain_rel[1] = v72_clamp_f32(
                stage2b_detail::fdiv_rn(static_cast<float>(sum_eff_num1), denom_rel),
                -1.0F,
                1.0F
            );
            out.eff_ron_rank_gain_rel[2] = v72_clamp_f32(
                stage2b_detail::fdiv_rn(static_cast<float>(sum_eff_num2), denom_rel),
                -1.0F,
                1.0F
            );
            out.dama_tsumo_avg_rank_gain =
                v72_clamp_f32(stage2b_detail::fdiv_rn(sum_d_tsumo_gain, sum_lw_all), -1.0F, 1.0F);
            if (is_concealed) {
                out.riichi_minus_dama_rank_gain =
                    v72_clamp_f32(stage2b_detail::fdiv_rn(sum_rii_diff, sum_lw_all), -1.0F, 1.0F);
                out.riichi_stick_rank_risk = v72_clamp_f32(
                    stage2b_detail::fdiv_rn(static_cast<float>(rank_after_dep - pre_rank), 3.0F),
                    0.0F,
                    1.0F
                );
            }
            out.dama_win_ends_game_frac =
                v72_clamp_f32(stage2b_detail::fdiv_rn(sum_d_ends, sum_lw_all), 0.0F, 1.0F);
            out.dama_win_still_4th_ends_frac =
                v72_clamp_f32(stage2b_detail::fdiv_rn(sum_d_still_4th, sum_lw_all), 0.0F, 1.0F);
            if (sctx->live_wall > 0 && sum_lw_draw > 0.0F) {
                const int denom_u = (sctx->unseen_total > 1) ? sctx->unseen_total : 1;
                const float p1 = v72_clamp_f32(
                    stage2b_detail::fdiv_rn(sum_lw_draw, static_cast<float>(denom_u)),
                    0.0F,
                    1.0F
                );
                out.hit_within_1_draw = p1;
                const int k_draws = clamp_int((sctx->live_wall + 3) / 4, 1, 3);
                const float q = v72_clamp_f32(stage2b_detail::fsub_rn(1.0F, p1), 0.0F, 1.0F);
                float qk = q;
                if (k_draws == 2) {
                    qk = stage2b_detail::fmul_rn(q, q);
                } else if (k_draws >= 3) {
                    qk = stage2b_detail::fmul_rn(stage2b_detail::fmul_rn(q, q), q);
                }
                out.hit_within_3_draws =
                    v72_clamp_f32(stage2b_detail::fsub_rn(1.0F, qk), 0.0F, 1.0F);
            }
        }
    }
    return out;
}

}  // namespace mahcu
