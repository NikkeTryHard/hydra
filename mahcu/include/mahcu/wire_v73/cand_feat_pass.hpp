#pragma once

#include "mahcu/wire_v73/cand_feat_context.hpp"

namespace mahcu {

MAHCU_HD MAHCU_V73_INLINE CandFeatV73Out
eval_cand_feat_pass(const CandFeatEvalContext& ec) noexcept {
    const CandFeatV73Ctx& ctx = *ec.ctx;
    const Tables& tables = *ec.tables;
    const int* live_cnt = ec.live_cnt;
    const i8* omote_dora = ec.omote_dora;
    i8* hand37_scratch = ec.hand37_scratch;
    const u16* cur_melds = ec.cur_melds;
    const bool can_rii_eventually = ec.can_rii_eventually;
    const bool kiriage = ec.kiriage;
    const bool hero_is_dlr = ec.hero_is_dlr;
    auto est_rank_swing = [&](int bp, bool pay_riichi_stick) noexcept -> float {
        return cand_feat_est_rank_swing(ec, bp, pay_riichi_stick);
    };

    CandFeatV73Out out{};
    const auto ms = v73_detail::summarize_melds_v73(
        cur_melds,
        ctx.actor_mc,
        ctx.round_wind,
        ctx.seat_wind,
        omote_dora,
        ctx.use_red_fives
    );
    const int post_dora =
        v73_detail::count_hand_omote_dora(hand37_scratch, omote_dora) + ms.meld_omote_dora;
    const int post_aka =
        v73_detail::count_hand_aka(hand37_scratch, ctx.use_red_fives) + ms.meld_aka;
    out.post_omote_dora = post_dora;
    out.post_aka_cnt = post_aka;

    const int post_sh = ctx.base_sh;
    const int post_uk = ctx.base_uk;
    out.c0_shanten = v72_clamp_f32(
        stage2b_detail::fdiv_rn(static_cast<float>(7 - post_sh), 7.0F),
        0.0F,
        8.0F / 7.0F
    );
    out.c1_d_sh = 0.0F;
    out.c2_ukeire = v72_clamp_f32(static_cast<float>(post_uk) * (1.0F / 32.0F), 0.0F, 2.0F);
    out.c3_d_uk = 0.0F;
    out.c6_dora = v72_clamp_f32(static_cast<float>(post_dora) * 0.125F, 0.0F, 1.5F);
    out.c7_aka = v72_clamp_f32(static_cast<float>(post_aka) * (1.0F / 3.0F), 0.0F, 1.0F);
    out.c11_best_disc_safety = 1.0F;
    out.c12_menzen_kept = ctx.actor_concealed ? 1.0F : 0.0F;

    int est_bp = 0;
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
            static_cast<float>(v72_detail::popcnt64_v72(wm & ((1ULL << 34U) - 1ULL))) *
                (1.0F / 9.0F),
            0.0F,
            1.0F
        );
        out.c10_furiten = is_fur ? 1.0F : 0.0F;
        out.c13_reversal_tier = (ctx.sctx.live_wall <= 12)
            ? ctx.ryukyoku.match38_119_tenpai_2v2_gain
            : (ctx.actor_riichi ? ev.riichi_ron_rank_gain : ev.dama_ron_rank_gain);
    } else {
        YakuDist16V73 yd = compute_yaku_dist16_v73(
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
        const float yr = ctx.actor_concealed
            ? v73_detail::max_f32(menzen_yaku_readiness_v73(yd), can_rii_eventually ? 0.5F : 0.0F)
            : open_yaku_readiness_v73(yd);
        out.c4_yaku_ready_all = yr;
        if (yr > 0.0F) {
            const int ly = best_likely_yaku_han_v73(yd, ctx.actor_concealed);
            const int est_han = (ly > 0 ? ly : 1) + post_dora + post_aka;
            out.c5_han_min = v72_clamp_f32(static_cast<float>(est_han) * 0.125F, 0.0F, 1.5F);
            est_bp = yaku_score(est_han, 30, kiriage);
            const float epts = static_cast<float>(
                v73_detail::win_pts_from_bp(est_bp, hero_is_dlr, ctx.sctx.honba, ctx.sctx.kyotaku)
            );
            out.c8_exp_win_pts = v72_clamp_f32(epts * (1.0F / 16000.0F), 0.0F, 3.0F);
        }
        out.c13_reversal_tier = (ctx.sctx.live_wall <= 12) ? ctx.ryukyoku.match38_122_noten_2v2_loss
                                                           : est_rank_swing(est_bp, false);
    }
    return out;
}

}  // namespace mahcu
