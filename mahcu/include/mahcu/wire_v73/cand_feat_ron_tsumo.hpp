#pragma once

#include "mahcu/wire_v73/cand_feat_context.hpp"

namespace mahcu {

MAHCU_HD MAHCU_V73_INLINE CandFeatV73Out
eval_cand_feat_ron_tsumo(const CandFeatEvalContext& ec) noexcept {
    const CandFeatV73Ctx& ctx = *ec.ctx;
    const i8* omote_dora = ec.omote_dora;
    i8* hand37_scratch = ec.hand37_scratch;
    const u16* cur_melds = ec.cur_melds;

    CandFeatV73Out out{};
    const auto ms = v73_detail::summarize_melds_v73(
        cur_melds,
        ctx.actor_mc,
        ctx.round_wind,
        ctx.seat_wind,
        omote_dora,
        ctx.use_red_fives
    );
    int post_dora =
        v73_detail::count_hand_omote_dora(hand37_scratch, omote_dora) + ms.meld_omote_dora;
    int post_aka = v73_detail::count_hand_aka(hand37_scratch, ctx.use_red_fives) + ms.meld_aka;
    if (ec.action_id == kActionRon && ctx.target >= 0 && ctx.target < kTileTypesWithRed) {
        post_dora += static_cast<int>(omote_dora[to_tile_type(ctx.target)]);
        if (ctx.use_red_fives && is_red_tile(ctx.target)) {
            ++post_aka;
        }
    }
    out.post_omote_dora = post_dora;
    out.post_aka_cnt = post_aka;
    out.c0_shanten = 8.0F / 7.0F;
    out.c1_d_sh = v72_clamp_f32(static_cast<float>(ctx.base_sh + 1) * 0.5F, -1.0F, 1.5F);
    out.c2_ukeire = 0.0F;
    out.c3_d_uk = 0.0F;
    out.c4_yaku_ready_all = 1.0F;
    out.c5_han_min = ctx.offered_win.seat34_112_han_norm;
    out.c6_dora = v72_clamp_f32(static_cast<float>(post_dora) * 0.125F, 0.0F, 1.5F);
    out.c7_aka = v72_clamp_f32(static_cast<float>(post_aka) * (1.0F / 3.0F), 0.0F, 1.0F);
    out.c8_exp_win_pts = ctx.offered_win.seat34_113_pts_norm;
    out.c9_waits = 0.0F;
    out.c10_furiten = 0.0F;
    out.c11_best_disc_safety = 1.0F;
    out.c12_menzen_kept = ctx.actor_concealed ? 1.0F : 0.0F;
    if (ctx.offered_win.match38_114_is_cert_bottom > 0.5F) {
        out.c13_reversal_tier = -1.0F;
    } else if (ctx.offered_win.match38_115_wins_1st > 0.5F) {
        out.c13_reversal_tier = 1.0F;
    } else {
        out.c13_reversal_tier = ctx.offered_win.seat34_115_rank_gain;
    }
    out.c14_red5_call = 0.0F;
    out.c15_signed_dama_vs_rii_ev = 0.0F;
    return out;
}

}  // namespace mahcu
