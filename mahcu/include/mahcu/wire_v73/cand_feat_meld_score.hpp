#pragma once

#include "mahcu/wire_v73/cand_feat_meld_state.hpp"

namespace mahcu {

MAHCU_HD MAHCU_V73_INLINE void cand_feat_meld_score(
    const CandFeatEvalContext& ec,
    const CandFeatMeldState& st,
    CandFeatV73Out& out
) noexcept {
    const CandFeatV73Ctx& ctx = *ec.ctx;
    const Tables& tables = *ec.tables;
    const int* live_cnt = ec.live_cnt;
    const i8* omote_dora = ec.omote_dora;
    i8* hand37_scratch = st.hand37_scratch;
    const u16* cur_melds = st.cur_melds;
    u16* melds_scratch = st.melds_scratch;
    const int rm1 = st.rm1;
    const int cnt1 = st.cnt1;
    const int rm2 = st.rm2;
    const int cnt2 = st.cnt2;
    const int post_mc = st.post_mc;
    const bool post_conc = st.post_conc;
    const bool needs_discard = st.needs_discard;
    const bool is_red_call = st.is_red_call;
    const int kan_disc_danger_face = st.kan_disc_danger_face;
    const int post_sh = st.post_sh;
    const int post_uk = st.post_uk;
    const int best_d = st.best_d;
    const int best_d_rm = st.best_d_rm;
    const u64 best_mask = st.best_mask;
    const int tie_cnt = st.tie_cnt;
    const bool can_rii_eventually = ec.can_rii_eventually;
    const bool kiriage = ec.kiriage;
    const bool hero_is_dlr = ec.hero_is_dlr;
    auto safety_of = [&](int df) noexcept -> float {
        return cand_feat_safety_of(ec, df);
    };
    auto est_rank_swing = [&](int bp, bool pay_riichi_stick) noexcept -> float {
        return cand_feat_est_rank_swing(ec, bp, pay_riichi_stick);
    };

    // Score the exact post-action 13-equivalent hand (averaging over all tied best_mask discards).
    if (post_sh < 99) {
        const auto ms_post = v73_detail::summarize_melds_v73(
            melds_scratch,
            post_mc,
            ctx.round_wind,
            ctx.seat_wind,
            omote_dora,
            ctx.use_red_fives
        );
        const int call_dora =
            v73_detail::count_hand_omote_dora(hand37_scratch, omote_dora) + ms_post.meld_omote_dora;
        const int call_aka =
            v73_detail::count_hand_aka(hand37_scratch, ctx.use_red_fives) + ms_post.meld_aka;
        const int post_dora = call_dora -
            ((needs_discard && best_d >= 0 && best_d < kTileTypes)
                 ? static_cast<int>(omote_dora[best_d])
                 : 0);
        const int post_aka =
            call_aka - ((needs_discard && ctx.use_red_fives && best_d_rm >= kTileTypes) ? 1 : 0);
        out.post_omote_dora = post_dora;
        out.post_aka_cnt = post_aka;
        out.best_disc_face = best_d;
        out.best_disc_mask = best_mask;

        out.c0_shanten = v72_clamp_f32(
            stage2b_detail::fdiv_rn(static_cast<float>(7 - post_sh), 7.0F),
            0.0F,
            8.0F / 7.0F
        );
        out.c1_d_sh = v72_clamp_f32(static_cast<float>(ctx.base_sh - post_sh) * 0.5F, -1.0F, 1.5F);
        out.c2_ukeire = v72_clamp_f32(static_cast<float>(post_uk) * (1.0F / 32.0F), 0.0F, 2.0F);
        out.c3_d_uk =
            v72_clamp_f32(static_cast<float>(post_uk - ctx.base_uk) * (1.0F / 32.0F), -2.0F, 2.0F);
        out.c6_dora = s3_avg_dora_c6(post_dora, 1);
        out.c7_aka = s3_avg_aka_c7(post_aka, 1);
        out.c11_best_disc_safety =
            needs_discard ? safety_of(best_d) : safety_of(kan_disc_danger_face);
        out.c12_menzen_kept = post_conc ? 1.0F : 0.0F;
        out.c14_red5_call = is_red_call ? 1.0F : 0.0F;

        if (post_sh <= 0) {
            if (needs_discard && tie_cnt > 1) {
                CallTieAvgAccV73 acc{};
                u64 bm = best_mask;
                while (bm != 0ULL) {
                    const int d = stage2b_detail::ctz64(bm);
                    bm &= (bm - 1ULL);
                    const int d_rm = (is_five_type(d) && hand37_scratch[d] <= 0) ? to_red(d) : d;
                    if (hand37_scratch[d_rm] <= 0) {
                        continue;
                    }
                    hand37_scratch[d_rm] = static_cast<i8>(hand37_scratch[d_rm] - 1);
                    const u64 wm = stage2b_detail::open_wait_mask_13(tables, hand37_scratch);
                    const u64 river_after = ctx.own_river_mask | (1ULL << static_cast<u32>(d));
                    const bool is_fur = ((wm & river_after) != 0ULL) || ctx.permanent_pass_furiten;
                    const DamaRiichiEvV73Out ev = compute_v73_dama_riichi_ev(
                        tables,
                        hand37_scratch,
                        melds_scratch,
                        post_mc,
                        false,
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
                    hand37_scratch[d_rm] = static_cast<i8>(hand37_scratch[d_rm] + 1);
                    const int pd = call_dora - static_cast<int>(omote_dora[d]);
                    const int pa = call_aka - ((ctx.use_red_fives && d_rm >= kTileTypes) ? 1 : 0);
                    const float c8_d =
                        v72_clamp_f32(ev.dama_exp_win_pts * (1.0F / 16000.0F), 0.0F, 3.0F);
                    const float c9_d = v72_clamp_f32(
                        static_cast<float>(v72_detail::popcnt64_v72(wm & ((1ULL << 34U) - 1ULL))) *
                            (1.0F / 9.0F),
                        0.0F,
                        1.0F
                    );
                    const float c13_d = (ctx.sctx.live_wall <= 12)
                        ? ctx.ryukyoku.match38_119_tenpai_2v2_gain
                        : ev.dama_ron_rank_gain;
                    acc.add(
                        pd,
                        pa,
                        ev.dama_yaku_live_frac,
                        ev.dama_han_live_avg,
                        c8_d,
                        c9_d,
                        is_fur,
                        c13_d
                    );
                }
                acc.finalize(
                    out.c4_yaku_ready_all,
                    out.c5_han_min,
                    out.c6_dora,
                    out.c7_aka,
                    out.c8_exp_win_pts,
                    out.c9_waits,
                    out.c10_furiten,
                    out.c13_reversal_tier
                );
            } else if (!needs_discard || best_d_rm >= 0) {
                if (needs_discard) {
                    hand37_scratch[best_d_rm] = static_cast<i8>(hand37_scratch[best_d_rm] - 1);
                }
                const u64 wm = stage2b_detail::open_wait_mask_13(tables, hand37_scratch);
                const u64 river_after = ctx.own_river_mask |
                    ((best_d >= 0 && best_d < kTileTypes) ? (1ULL << static_cast<u32>(best_d))
                                                          : 0ULL);
                const bool is_fur = ((wm & river_after) != 0ULL) || ctx.permanent_pass_furiten;
                const DamaRiichiEvV73Out ev = compute_v73_dama_riichi_ev(
                    tables,
                    hand37_scratch,
                    melds_scratch,
                    post_mc,
                    post_conc,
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
                if (needs_discard) {
                    hand37_scratch[best_d_rm] = static_cast<i8>(hand37_scratch[best_d_rm] + 1);
                }
                const bool eff_rii = post_conc && ctx.actor_riichi;
                out.c4_yaku_ready_all = eff_rii ? 1.0F : ev.dama_yaku_live_frac;
                out.c5_han_min = eff_rii ? ev.riichi_han_live_avg : ev.dama_han_live_avg;
                const float epts = eff_rii ? ev.riichi_exp_win_pts : ev.dama_exp_win_pts;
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
                    : (eff_rii ? ev.riichi_ron_rank_gain : ev.dama_ron_rank_gain);
            }
        } else {
            if (needs_discard && tie_cnt > 1) {
                int sum_dora = 0;
                int sum_aka = 0;
                u64 bm = best_mask;
                while (bm != 0ULL) {
                    const int d = stage2b_detail::ctz64(bm);
                    bm &= (bm - 1ULL);
                    const int d_rm = (is_five_type(d) && hand37_scratch[d] <= 0) ? to_red(d) : d;
                    sum_dora += call_dora - static_cast<int>(omote_dora[d]);
                    sum_aka += call_aka - ((ctx.use_red_fives && d_rm >= kTileTypes) ? 1 : 0);
                }
                out.c6_dora = s3_avg_dora_c6(sum_dora, tie_cnt);
                out.c7_aka = s3_avg_aka_c7(sum_aka, tie_cnt);
            }
            if (needs_discard && best_d_rm >= 0) {
                hand37_scratch[best_d_rm] = static_cast<i8>(hand37_scratch[best_d_rm] - 1);
            }
            YakuDist16V73 yd = compute_yaku_dist16_v73(
                hand37_scratch,
                melds_scratch,
                post_mc,
                post_conc,
                live_cnt,
                ctx.round_wind,
                ctx.seat_wind
            );
            clamp_yaku_dist_to_shanten_v73(
                yd,
                tables,
                hand37_scratch,
                melds_scratch,
                post_mc,
                post_sh
            );
            if (needs_discard && best_d_rm >= 0) {
                hand37_scratch[best_d_rm] = static_cast<i8>(hand37_scratch[best_d_rm] + 1);
            }
            const float yr = post_conc ? v73_detail::max_f32(
                                             menzen_yaku_readiness_v73(yd),
                                             can_rii_eventually ? 0.5F : 0.0F
                                         )
                                       : open_yaku_readiness_v73(yd);
            out.c4_yaku_ready_all = yr;
            int est_bp = 0;
            if (yr > 0.0F) {
                const int ly = best_likely_yaku_han_v73(yd, post_conc);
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
    }

    // Restore scratch buffers in place.
    hand37_scratch[rm1] = static_cast<i8>(hand37_scratch[rm1] + cnt1);
    if (cnt2 > 0) {
        hand37_scratch[rm2] = static_cast<i8>(hand37_scratch[rm2] + cnt2);
    }
    for (int m = 0; m < kMaxMelds; ++m) {
        melds_scratch[m] = (m < ctx.actor_mc) ? cur_melds[m] : kEmptyMeld;
    }
}

}  // namespace mahcu
