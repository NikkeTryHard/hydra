#pragma once

#include "mahcu/wire_v73/cand_feat_context.hpp"

namespace mahcu {

MAHCU_HD MAHCU_V73_INLINE CandFeatV73Out
eval_cand_feat_discard(const CandFeatEvalContext& ec) noexcept {
    using namespace token_wire_detail;

    const CandFeatV73Ctx& ctx = *ec.ctx;
    const Tables& tables = *ec.tables;
    const int* live_cnt = ec.live_cnt;
    const i8* omote_dora = ec.omote_dora;
    i8* hand37_scratch = ec.hand37_scratch;
    const u16* cur_melds = ec.cur_melds;
    const ShantenOutV71& sh = *ec.sh;
    const DamaRiichiEvV73Out* disc_ev_by_face = ec.disc_ev_by_face;
    const YakuDist16V73* post_disc_dist_by_face = ec.post_disc_dist_by_face;
    const u8* post_disc_dist_valid = ec.post_disc_dist_valid;
    const bool can_rii_eventually = ec.can_rii_eventually;
    const bool kiriage = ec.kiriage;
    const bool hero_is_dlr = ec.hero_is_dlr;
    const int action_id = ec.action_id;
    const int desc_kind = ec.desc_kind;
    const int desc_pri_face = ec.desc_pri_face;
    const int desc_pri_red = ec.desc_pri_red;
    auto safety_of = [&](int df) noexcept -> float {
        return cand_feat_safety_of(ec, df);
    };
    auto est_rank_swing = [&](int bp, bool pay_riichi_stick) noexcept -> float {
        return cand_feat_est_rank_swing(ec, bp, pay_riichi_stick);
    };

    CandFeatV73Out out{};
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

        const auto ms = v73_detail::summarize_melds_v73(
            cur_melds,
            ctx.actor_mc,
            ctx.round_wind,
            ctx.seat_wind,
            omote_dora,
            ctx.use_red_fives
        );
        const int base_dora =
            v73_detail::count_hand_omote_dora(hand37_scratch, omote_dora) + ms.meld_omote_dora;
        const int base_aka =
            v73_detail::count_hand_aka(hand37_scratch, ctx.use_red_fives) + ms.meld_aka;
        const int post_dora = v73_detail::max_i32(0, base_dora - static_cast<int>(omote_dora[df]));
        const int post_aka =
            v73_detail::max_i32(0, base_aka - ((ctx.use_red_fives && disc_red) ? 1 : 0));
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

        const bool is_tenpai_d = (post_sh <= 0);
        if (is_tenpai_d) {
            const bool fur_d =
                (((sh.disc_tenpai_furiten_mask >> static_cast<u32>(df)) & 1ULL) != 0ULL) ||
                ctx.permanent_pass_furiten;
            // Remove exact tile t37 if discarding red vs black differs from black-first precompute.
            const int rm_idx = (t37 >= 0 && t37 < kTileTypesWithRed && hand37_scratch[t37] > 0)
                ? t37
                : ((is_five_type(df) && hand37_scratch[df] <= 0) ? to_red(df) : df);
            const bool can_rm =
                (rm_idx >= 0 && rm_idx < kTileTypesWithRed && hand37_scratch[rm_idx] > 0);
            DamaRiichiEvV73Out ev{};
            u64 wm = 0ULL;
            if (can_rm) {
                hand37_scratch[rm_idx] = static_cast<i8>(hand37_scratch[rm_idx] - 1);
                wm = v72_detail::v72_wait_mask_13(tables, hand37_scratch, ctx.actor_mc);
                const bool use_cached = (disc_ev_by_face != nullptr) && ctx.actor_concealed &&
                    !disc_red && !ctx.actor_riichi &&
                    (((ctx.riichi_tenpai_mask >> static_cast<u32>(df)) & 1ULL) != 0ULL);
                if (use_cached) {
                    ev = disc_ev_by_face[df];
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
                }
                hand37_scratch[rm_idx] = static_cast<i8>(hand37_scratch[rm_idx] + 1);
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
                static_cast<float>(v72_detail::popcnt64_v72(wm & ((1ULL << 34U) - 1ULL))) *
                    (1.0F / 9.0F),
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
            const int rm_idx = (t37 >= 0 && t37 < kTileTypesWithRed && hand37_scratch[t37] > 0)
                ? t37
                : ((is_five_type(df) && hand37_scratch[df] <= 0) ? to_red(df) : df);
            if (post_disc_dist_by_face != nullptr && post_disc_dist_valid != nullptr &&
                post_disc_dist_valid[df] != 0U) {
                yd = post_disc_dist_by_face[df];
                if (rm_idx >= 0 && rm_idx < kTileTypesWithRed && hand37_scratch[rm_idx] > 0) {
                    hand37_scratch[rm_idx] = static_cast<i8>(hand37_scratch[rm_idx] - 1);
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
            } else if (rm_idx >= 0 && rm_idx < kTileTypesWithRed && hand37_scratch[rm_idx] > 0) {
                hand37_scratch[rm_idx] = static_cast<i8>(hand37_scratch[rm_idx] - 1);
                yd = compute_yaku_dist16_v73(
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
                hand37_scratch[rm_idx] = static_cast<i8>(hand37_scratch[rm_idx] + 1);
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
        return out;
    }
    return out;
}

}  // namespace mahcu
