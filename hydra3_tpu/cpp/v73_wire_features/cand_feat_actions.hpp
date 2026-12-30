#pragma once

#include "cand_feat_work.hpp"

namespace hydra3::tpu_host::v73_fast {

HYDRA3_TPU_ALWAYS_INLINE bool ComputeV73CandFeatWork::stage1() noexcept {
    // 1. Ron / Tsumo
    if (action_id == kActionRon || action_id == kActionTsumo ||
        desc_kind == token_wire_detail::kKindRon || desc_kind == token_wire_detail::kKindTsumo) {
        int post_dora = pre.hero_dora;
        int post_aka = pre.hero_aka;
        if (action_id == kActionRon && ctx.target >= 0 && ctx.target < kTileTypesWithRed) {
            post_dora += static_cast<int>(omote_dora[to_tile_type(ctx.target)]);
            if (ctx.use_red_fives && is_red_tile(ctx.target)) {
                ++post_aka;
            }
        }
        out.post_omote_dora = post_dora;
        out.post_aka_cnt = post_aka;
        out.c0_shanten = 8.0F / 7.0F;
        out.c1_d_sh = v72_clamp_f32(static_cast<float>(ctx.base_sh + 1) * 0.5F, -1.0F, 1.5F);
        out.c4_yaku_ready_all = 1.0F;
        out.c5_han_min = ctx.offered_win.seat34_112_han_norm;
        out.c6_dora = v72_clamp_f32(static_cast<float>(post_dora) * 0.125F, 0.0F, 1.5F);
        out.c7_aka = v72_clamp_f32(static_cast<float>(post_aka) * (1.0F / 3.0F), 0.0F, 1.0F);
        out.c8_exp_win_pts = ctx.offered_win.seat34_113_pts_norm;
        out.c11_best_disc_safety = 1.0F;
        out.c12_menzen_kept = ctx.actor_concealed ? 1.0F : 0.0F;
        if (ctx.offered_win.match38_114_is_cert_bottom > 0.5F) {
            out.c13_reversal_tier = -1.0F;
        } else if (ctx.offered_win.match38_115_wins_1st > 0.5F) {
            out.c13_reversal_tier = 1.0F;
        } else {
            out.c13_reversal_tier = ctx.offered_win.seat34_115_rank_gain;
        }
        return false;
    }

    // 2. Kyuushu
    if (action_id == kActionKyuushu || desc_kind == token_wire_detail::kKindAbortNineTerminals) {
        out.c0_shanten = v72_clamp_f32(
            stage2b_detail::fdiv_rn(static_cast<float>(7 - ctx.base_sh), 7.0F),
            0.0F,
            8.0F / 7.0F
        );
        out.c11_best_disc_safety = 1.0F;
        out.c12_menzen_kept = 1.0F;
        return false;
    }

    // 3. Pass
    if (action_id == kActionPass || desc_kind == token_wire_detail::kKindPass) {
        const int post_dora = pre.hero_dora;
        const int post_aka = pre.hero_aka;
        out.post_omote_dora = post_dora;
        out.post_aka_cnt = post_aka;

        const int post_sh = ctx.base_sh;
        const int post_uk = ctx.base_uk;
        out.c0_shanten = v72_clamp_f32(
            stage2b_detail::fdiv_rn(static_cast<float>(7 - post_sh), 7.0F),
            0.0F,
            8.0F / 7.0F
        );
        out.c2_ukeire = v72_clamp_f32(static_cast<float>(post_uk) * (1.0F / 32.0F), 0.0F, 2.0F);
        out.c6_dora = v72_clamp_f32(static_cast<float>(post_dora) * 0.125F, 0.0F, 1.5F);
        out.c7_aka = v72_clamp_f32(static_cast<float>(post_aka) * (1.0F / 3.0F), 0.0F, 1.0F);
        out.c11_best_disc_safety = 1.0F;
        out.c12_menzen_kept = ctx.actor_concealed ? 1.0F : 0.0F;

        if (post_sh <= 0) {
            const u64 wm = v72_detail::v72_wait_mask_13(tables, hand37_scratch, ctx.actor_mc);
            const bool is_fur = ((wm & ctx.own_river_mask) != 0ULL) || ctx.permanent_pass_furiten;
            const DamaRiichiEvV73Out ev = compute_v73_dama_riichi_ev(
                tables,
                hand37_scratch,
                cur_melds,
                ctx.actor_mc,
                ctx.actor_concealed,
                wm,
                live_cnt,
                ctx.round_wind,
                ctx.seat_wind,
                omote_dora,
                ctx.use_red_fives,
                ctx.single_double_yakuman,
                ctx.sctx,
                ctx.hero_draws_left,
                is_fur,
                ctx.n_opp_threat
            );
            out.c4_yaku_ready_all = ctx.actor_riichi ? 1.0F : ev.dama_yaku_live_frac;
            out.c5_han_min = ctx.actor_riichi ? ev.riichi_han_live_avg : ev.dama_han_live_avg;
            const float epts = ctx.actor_riichi ? ev.riichi_exp_win_pts : ev.dama_exp_win_pts;
            out.c8_exp_win_pts = v72_clamp_f32(epts * (1.0F / 16000.0F), 0.0F, 3.0F);
            out.c9_waits = v72_clamp_f32(
                static_cast<float>(std::popcount(wm & ((1ULL << 34U) - 1ULL))) * (1.0F / 9.0F),
                0.0F,
                1.0F
            );
            out.c10_furiten = is_fur ? 1.0F : 0.0F;
            out.c13_reversal_tier = (ctx.sctx.live_wall <= 12)
                ? ctx.ryukyoku.match38_119_tenpai_2v2_gain
                : (ctx.actor_riichi ? ev.riichi_ron_rank_gain : ev.dama_ron_rank_gain);
        } else {
            YakuDist16V73 yd = (pre.hero_yd_ctx != nullptr) ? pre.hero_yd_ctx->base_yd
                                                            : compute_yaku_dist16_v73(
                                                                  hand37_scratch,
                                                                  cur_melds,
                                                                  ctx.actor_mc,
                                                                  ctx.actor_concealed,
                                                                  live_cnt,
                                                                  ctx.round_wind,
                                                                  ctx.seat_wind
                                                              );
            clamp_yaku_dist_to_shanten_v73(
                yd,
                tables,
                hand37_scratch,
                cur_melds,
                ctx.actor_mc,
                post_sh
            );
            const float yr = ctx.actor_concealed ? v73_detail::max_f32(
                                                       menzen_yaku_readiness_v73(yd),
                                                       can_rii_eventually ? 0.5F : 0.0F
                                                   )
                                                 : open_yaku_readiness_v73(yd);
            out.c4_yaku_ready_all = yr;
            int est_bp = 0;
            if (yr > 0.0F) {
                const int ly = best_likely_yaku_han_v73(yd, ctx.actor_concealed);
                const int est_han = (ly > 0 ? ly : 1) + post_dora + post_aka;
                out.c5_han_min = v72_clamp_f32(static_cast<float>(est_han) * 0.125F, 0.0F, 1.5F);
                est_bp = yaku_score(est_han, 30, kiriage);
                const float epts = static_cast<float>(v73_detail::win_pts_from_bp(
                    est_bp,
                    hero_is_dlr,
                    ctx.sctx.honba,
                    ctx.sctx.kyotaku
                ));
                out.c8_exp_win_pts = v72_clamp_f32(epts * (1.0F / 16000.0F), 0.0F, 3.0F);
            }
            out.c13_reversal_tier = (ctx.sctx.live_wall <= 12)
                ? ctx.ryukyoku.match38_122_noten_2v2_loss
                : est_rank_swing(est_bp, false);
        }
        return false;
    }

    // 4. Discard / Tsumogiri / RiichiDiscard
    const bool is_rii_act =
        is_fused_riichi_action(action_id) || desc_kind == token_wire_detail::kKindRiichiDiscard;
    const bool is_disc_act = is_discard_action(action_id) || action_id == kActionTsumogiri ||
        is_rii_act || desc_kind == token_wire_detail::kKindDiscard ||
        desc_kind == token_wire_detail::kKindTsumogiri;
    if (is_disc_act) {
        int t37 = -1;
        if (is_discard_action(action_id)) {
            t37 = action_id;
        } else if (action_id == kActionTsumogiri) {
            t37 = ctx.last_draw;
        } else if (is_fused_riichi_action(action_id)) {
            const int d_act = fused_riichi_discard_action(action_id);
            t37 = (d_act == kActionTsumogiri) ? ctx.last_draw : d_act;
        } else if (desc_pri_face >= 0 && desc_pri_face < kTileTypes) {
            t37 = (desc_pri_red != 0 && is_five_type(desc_pri_face)) ? to_red(desc_pri_face)
                                                                     : desc_pri_face;
        }
        const int df = (t37 >= 0 && t37 < kTileTypesWithRed) ? to_tile_type(t37)
                                                             : clamp_int(desc_pri_face, 0, 33);
        const bool disc_red = (t37 >= kTileTypes && t37 < kTileTypesWithRed) || (desc_pri_red != 0);

        const int post_dora =
            v73_detail::max_i32(0, pre.hero_dora - static_cast<int>(omote_dora[df]));
        const int post_aka =
            v73_detail::max_i32(0, pre.hero_aka - ((ctx.use_red_fives && disc_red) ? 1 : 0));
        out.post_omote_dora = post_dora;
        out.post_aka_cnt = post_aka;
        out.best_disc_face = df;
        out.best_disc_mask = (df >= 0 && df < kTileTypes) ? (1ULL << static_cast<u32>(df)) : 0ULL;

        const int post_sh = static_cast<int>(sh.d_min[df]);
        const int post_uk = static_cast<int>(sh.ukeire_live[df]);
        out.c0_shanten = v72_clamp_f32(
            stage2b_detail::fdiv_rn(static_cast<float>(7 - post_sh), 7.0F),
            0.0F,
            8.0F / 7.0F
        );
        out.c1_d_sh = v72_clamp_f32(static_cast<float>(ctx.base_sh - post_sh) * 0.5F, -1.0F, 1.5F);
        out.c2_ukeire = v72_clamp_f32(static_cast<float>(post_uk) * (1.0F / 32.0F), 0.0F, 2.0F);
        out.c3_d_uk =
            v72_clamp_f32(static_cast<float>(post_uk - ctx.base_uk) * (1.0F / 32.0F), -2.0F, 2.0F);
        out.c6_dora = v72_clamp_f32(static_cast<float>(post_dora) * 0.125F, 0.0F, 1.5F);
        out.c7_aka = v72_clamp_f32(static_cast<float>(post_aka) * (1.0F / 3.0F), 0.0F, 1.0F);
        out.c11_best_disc_safety = safety_of(df);
        out.c12_menzen_kept = ctx.actor_concealed ? 1.0F : 0.0F;
        out.c14_red5_call = disc_red ? -1.0F : 0.0F;

        if (post_sh <= 0) {
            const bool fur_d =
                (((sh.disc_tenpai_furiten_mask >> static_cast<u32>(df)) & 1ULL) != 0ULL) ||
                ctx.permanent_pass_furiten;
            const int rm_idx = (t37 >= 0 && t37 < kTileTypesWithRed && hand37_scratch[t37] > 0)
                ? t37
                : ((is_five_type(df) && hand37_scratch[df] <= 0) ? to_red(df) : df);
            const bool can_rm =
                (rm_idx >= 0 && rm_idx < kTileTypesWithRed && hand37_scratch[rm_idx] > 0);
            DamaRiichiEvV73Out ev{};
            u64 wm = 0ULL;
            if (can_rm) {
                const u64 df_bit = 1ULL << static_cast<u32>(df);
                const u64 rm_bit = 1ULL << static_cast<u32>(rm_idx);
                const bool have_wm = (pre.disc_wm_valid_mask & df_bit) != 0ULL;
                const bool have_ev =
                    (pre.disc_ev_by_t37 != nullptr) && ((pre.disc_ev_valid_mask & rm_bit) != 0ULL);
                if (have_wm && have_ev) {
                    wm = pre.disc_wm_by_face[df];
                    ev = pre.disc_ev_by_t37[rm_idx];
                } else {
                    hand37_scratch[rm_idx] = static_cast<i8>(hand37_scratch[rm_idx] - 1);
                    if (have_wm) {
                        wm = pre.disc_wm_by_face[df];
                    } else {
                        wm = v72_detail::v72_wait_mask_13(tables, hand37_scratch, ctx.actor_mc);
                        pre.disc_wm_by_face[df] = wm;
                        pre.disc_wm_valid_mask |= df_bit;
                    }
                    if (have_ev) {
                        ev = pre.disc_ev_by_t37[rm_idx];
                    } else {
                        ev = compute_v73_dama_riichi_ev(
                            tables,
                            hand37_scratch,
                            cur_melds,
                            ctx.actor_mc,
                            ctx.actor_concealed,
                            wm,
                            live_cnt,
                            ctx.round_wind,
                            ctx.seat_wind,
                            omote_dora,
                            ctx.use_red_fives,
                            ctx.single_double_yakuman,
                            ctx.sctx,
                            ctx.hero_draws_left,
                            fur_d,
                            ctx.n_opp_threat
                        );
                        if (pre.disc_ev_by_t37 != nullptr) {
                            pre.disc_ev_by_t37[rm_idx] = ev;
                            pre.disc_ev_valid_mask |= rm_bit;
                        }
                    }
                    hand37_scratch[rm_idx] = static_cast<i8>(hand37_scratch[rm_idx] + 1);
                }
            }
            const bool eff_rii = is_rii_act || ctx.actor_riichi;
            out.c4_yaku_ready_all = eff_rii ? 1.0F : ev.dama_yaku_live_frac;
            out.c5_han_min = eff_rii ? ev.riichi_han_live_avg : ev.dama_han_live_avg;
            if (eff_rii && out.c5_han_min <= 0.0F) {
                out.c5_han_min = v72_clamp_f32(
                    static_cast<float>(1 + post_dora + post_aka) * 0.125F,
                    0.0F,
                    1.5F
                );
            }
            const float epts = eff_rii ? ev.riichi_exp_win_pts : ev.dama_exp_win_pts;
            out.c8_exp_win_pts = v72_clamp_f32(epts * (1.0F / 16000.0F), 0.0F, 3.0F);
            out.c9_waits = v72_clamp_f32(
                static_cast<float>(std::popcount(wm & ((1ULL << 34U) - 1ULL))) * (1.0F / 9.0F),
                0.0F,
                1.0F
            );
            out.c10_furiten = fur_d ? 1.0F : 0.0F;
            out.c13_reversal_tier = (ctx.sctx.live_wall <= 12)
                ? ctx.ryukyoku.match38_119_tenpai_2v2_gain
                : (eff_rii ? ev.riichi_ron_rank_gain : ev.dama_ron_rank_gain);
            if (is_rii_act) {
                out.c15_signed_dama_vs_rii_ev = ev.delta_ev_rii_minus_dama;
            } else if (
                ctx.actor_concealed && !ctx.actor_riichi && ctx.riichi_legal &&
                ((ctx.riichi_tenpai_mask >> static_cast<u32>(df)) & 1ULL) != 0ULL
            ) {
                out.c15_signed_dama_vs_rii_ev = -ev.delta_ev_rii_minus_dama;
            }
        } else {
            YakuDist16V73 yd{};
            if (pre.post_disc_dist != nullptr &&
                ((pre.post_disc_valid_mask >> static_cast<u32>(df)) & 1ULL) != 0ULL) {
                yd = pre.post_disc_dist[df];
            } else {
                const int rm_idx = (t37 >= 0 && t37 < kTileTypesWithRed && hand37_scratch[t37] > 0)
                    ? t37
                    : ((is_five_type(df) && hand37_scratch[df] <= 0) ? to_red(df) : df);
                if (rm_idx >= 0 && rm_idx < kTileTypesWithRed && hand37_scratch[rm_idx] > 0) {
                    hand37_scratch[rm_idx] = static_cast<i8>(hand37_scratch[rm_idx] - 1);
                    if (pre.hero_yd_ctx != nullptr) {
                        yd = eval_yaku_dist_after_remove(*pre.hero_yd_ctx, df);
                    } else {
                        yd = compute_yaku_dist16_v73(
                            hand37_scratch,
                            cur_melds,
                            ctx.actor_mc,
                            ctx.actor_concealed,
                            live_cnt,
                            ctx.round_wind,
                            ctx.seat_wind
                        );
                    }
                    clamp_yaku_dist_to_shanten_v73(
                        yd,
                        tables,
                        hand37_scratch,
                        cur_melds,
                        ctx.actor_mc,
                        post_sh
                    );
                    hand37_scratch[rm_idx] = static_cast<i8>(hand37_scratch[rm_idx] + 1);
                }
            }
            const float yr = ctx.actor_concealed ? v73_detail::max_f32(
                                                       menzen_yaku_readiness_v73(yd),
                                                       can_rii_eventually ? 0.5F : 0.0F
                                                   )
                                                 : open_yaku_readiness_v73(yd);
            out.c4_yaku_ready_all = yr;
            int est_bp = 0;
            if (yr > 0.0F) {
                const int ly = best_likely_yaku_han_v73(yd, ctx.actor_concealed);
                const int est_han = (ly > 0 ? ly : 1) + post_dora + post_aka;
                out.c5_han_min = v72_clamp_f32(static_cast<float>(est_han) * 0.125F, 0.0F, 1.5F);
                est_bp = yaku_score(est_han, 30, kiriage);
                const float epts = static_cast<float>(v73_detail::win_pts_from_bp(
                    est_bp,
                    hero_is_dlr,
                    ctx.sctx.honba,
                    ctx.sctx.kyotaku
                ));
                out.c8_exp_win_pts = v72_clamp_f32(epts * (1.0F / 16000.0F), 0.0F, 3.0F);
            }
            out.c13_reversal_tier = (ctx.sctx.live_wall <= 12)
                ? ctx.ryukyoku.match38_122_noten_2v2_loss
                : est_rank_swing(est_bp, false);
        }
        return false;
    }

    // 5. Pon / PonRed / Chi-L/M/R / Chi-L/M/R-Red / Daiminkan / Ankan / Kakan
    is_pon = (action_id == kActionPon || action_id == kActionPonRed);
    is_chi = is_chi_action(action_id);
    is_open_kan = (action_id == kActionOpenKan);
    const bool is_self_kan = is_self_kan_action(action_id);
    if (!is_pon && !is_chi && !is_open_kan && !is_self_kan) {
        return false;
    }

    for (int m = 0; m < kMaxMelds; ++m) {
        melds_scratch[m] = (m < ctx.actor_mc) ? cur_melds[m] : kEmptyMeld;
    }

    return true;
}

}  // namespace hydra3::tpu_host::v73_fast
