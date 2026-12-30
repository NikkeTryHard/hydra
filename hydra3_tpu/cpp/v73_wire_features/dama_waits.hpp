#pragma once
#include "eval_yaku_remove.hpp"

namespace hydra3::tpu_host::v73_fast {

using namespace mahcu;

// Fused bit-exact evaluator computing BOTH DamaWaitV72Out (v7.2 cols 112..122) AND
// DamaRiichiEvV73Out (v7.3 signed EV) from ONE yaku_evaluate + ONE rank/tsumo eval per wait tile.
inline void compute_v72_and_v73_dama_for_waits(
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
    const DamaScoreCtxV72& sctx,
    int hero_draws_left,
    bool is_furiten_after,
    int n_opp_threat,
    DamaWaitV72Out& out_v72,
    DamaRiichiEvV73Out& out_v73
) noexcept {
    out_v72 = DamaWaitV72Out{};
    out_v73 = DamaRiichiEvV73Out{};
    if (wait_mask_34 == 0ULL) {
        return;
    }

    const int hero = sctx.actor & 3;
    const int dlr = sctx.dealer & 3;
    const bool hero_is_dlr = (hero == dlr);
    const std::uint32_t iw_pack = agari_pack_init_wind(sctx.init_wind);
    const std::int32_t b0 = sctx.scores_pts[0];
    const std::int32_t b1 = sctx.scores_pts[1];
    const std::int32_t b2 = sctx.scores_pts[2];
    const std::int32_t b3 = sctx.scores_pts[3];
    const int pre_rank = agari_compute_rank(b0, b1, b2, b3, iw_pack, hero);
    const std::int32_t kyo_pts = static_cast<std::int32_t>(sctx.kyotaku) * 1000;
    const std::int32_t honba_ron = static_cast<std::int32_t>(sctx.honba) * 300;
    const std::int32_t honba_tsumo = static_cast<std::int32_t>(sctx.honba) * 100;
    const std::int32_t r0 = b0 - ((hero == 0) ? 1000 : 0);
    const std::int32_t r1 = b1 - ((hero == 1) ? 1000 : 0);
    const std::int32_t r2 = b2 - ((hero == 2) ? 1000 : 0);
    const std::int32_t r3 = b3 - ((hero == 3) ? 1000 : 0);
    const std::int32_t r_kyo_pts = kyo_pts + 1000;
    const int rank_after_dep =
        is_concealed ? agari_compute_rank(r0, r1, r2, r3, iw_pack, hero) : pre_rank;
    const bool kiriage = sctx.cert_rules.kiriage_mangan;

    auto u_win = [](float g_rk, float pts) noexcept -> float {
        const float p_norm =
            v72_clamp_f32(stage2b_detail::fmul_rn(pts, 1.0F / 16000.0F), 0.0F, 2.0F);
        return stage2b_detail::fadd_rn(
            stage2b_detail::fmul_rn(0.65F, g_rk),
            stage2b_detail::fmul_rn(0.35F, p_norm)
        );
    };

    float sum_lw_all = 0.0F;
    float sum_lw_draw = 0.0F;
    float sum_lw_yaku = 0.0F;
    int live_waits_total = 0;
    float sum_dama_han_w = 0.0F;
    float sum_riichi_han_w = 0.0F;
    float sum_d_ron_gain = 0.0F;
    float sum_d_tsumo_gain = 0.0F;
    float sum_rii_diff = 0.0F;
    float sum_d_ends = 0.0F;
    float sum_d_still_4th = 0.0F;

    float sum_dama_ron_pts = 0.0F;
    float sum_rii_ron_pts = 0.0F;
    float sum_r_ron_rk = 0.0F;
    float sum_u_tsumo_d = 0.0F;
    float sum_u_ron_d = 0.0F;
    float sum_u_tsumo_r = 0.0F;
    float sum_u_ron_r = 0.0F;

    u64 rem = wait_mask_34 & ((1ULL << 34U) - 1ULL);
    while (rem != 0ULL) {
        const int w = std::countr_zero(rem);
        rem &= (rem - 1ULL);
        const int raw_lw_i = (live_cnt != nullptr) ? clamp_int(live_cnt[w], 0, 4) : 1;
        live_waits_total += raw_lw_i;
        if (raw_lw_i <= 0) {
            continue;
        }
        const float lw = static_cast<float>(raw_lw_i);
        sum_lw_draw = stage2b_detail::fadd_rn(sum_lw_draw, lw);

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
        const int safe_fu = is_yk ? 0 : ((yv.fu >= 20) ? yv.fu : 20);
        sum_lw_all = stage2b_detail::fadd_rn(sum_lw_all, lw);

        float d_ron_gain = 0.0F;
        if (yv.has_yaku) {
            const float d_han = is_yk ? 13.0F : static_cast<float>(yv.fan);
            sum_lw_yaku = stage2b_detail::fadd_rn(sum_lw_yaku, lw);
            sum_dama_han_w =
                stage2b_detail::fadd_rn(sum_dama_han_w, stage2b_detail::fmul_rn(lw, d_han));

            const int dr_bp = is_yk ? (8000 * yv.fan) : yaku_score(yv.fan, safe_fu, kiriage);
            d_ron_gain = stage2b_detail::ron_avg_rank_gain(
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
                kyo_pts
            );
            const float dr_pts = static_cast<float>(
                v73_detail::win_pts_from_bp(dr_bp, hero_is_dlr, sctx.honba, sctx.kyotaku)
            );
            sum_dama_ron_pts =
                stage2b_detail::fadd_rn(sum_dama_ron_pts, stage2b_detail::fmul_rn(lw, dr_pts));
            sum_u_ron_d = stage2b_detail::fadd_rn(
                sum_u_ron_d,
                stage2b_detail::fmul_rn(lw, u_win(d_ron_gain, dr_pts))
            );
        }
        sum_d_ron_gain =
            stage2b_detail::fadd_rn(sum_d_ron_gain, stage2b_detail::fmul_rn(lw, d_ron_gain));

        float d_tsumo_gain = 0.0F;
        bool d_ends = false;
        bool d_still_4th = false;
        if (yv.has_yaku || is_concealed) {
            const int dt_han = is_yk ? yv.fan : (yv.fan + (is_concealed ? 1 : 0));
            const int dt_fu = is_yk ? 0 : ((is_concealed && yv.fu == 30) ? 20 : safe_fu);
            const int dt_bp = is_yk ? (8000 * dt_han) : yaku_score(dt_han, dt_fu, kiriage);
            stage2b_detail::tsumo_eval(
                b0,
                b1,
                b2,
                b3,
                iw_pack,
                hero,
                dlr,
                sctx.round_num,
                pre_rank,
                dt_bp,
                honba_tsumo,
                kyo_pts,
                sctx.cert_rules,
                d_tsumo_gain,
                d_ends,
                d_still_4th
            );
            const float dt_pts = static_cast<float>(
                v73_detail::tsumo_pts_from_bp(dt_bp, hero_is_dlr, sctx.honba, sctx.kyotaku)
            );
            sum_u_tsumo_d = stage2b_detail::fadd_rn(
                sum_u_tsumo_d,
                stage2b_detail::fmul_rn(lw, u_win(d_tsumo_gain, dt_pts))
            );
        }
        sum_d_tsumo_gain =
            stage2b_detail::fadd_rn(sum_d_tsumo_gain, stage2b_detail::fmul_rn(lw, d_tsumo_gain));
        if (d_ends) {
            sum_d_ends = stage2b_detail::fadd_rn(sum_d_ends, lw);
        }
        if (d_still_4th) {
            sum_d_still_4th = stage2b_detail::fadd_rn(sum_d_still_4th, lw);
        }

        if (is_concealed) {
            const int rr_han = is_yk ? yv.fan : (yv.fan + 1);
            const float r_han_f = is_yk ? 13.0F : static_cast<float>(rr_han);
            sum_riichi_han_w =
                stage2b_detail::fadd_rn(sum_riichi_han_w, stage2b_detail::fmul_rn(lw, r_han_f));

            const int rr_bp = is_yk ? (8000 * rr_han) : yaku_score(rr_han, safe_fu, kiriage);
            const float rr_rk = stage2b_detail::ron_avg_rank_gain(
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
                r_kyo_pts
            );
            const float rr_pts = static_cast<float>(
                v73_detail::win_pts_from_bp(rr_bp, hero_is_dlr, sctx.honba, sctx.kyotaku)
            );
            sum_rii_ron_pts =
                stage2b_detail::fadd_rn(sum_rii_ron_pts, stage2b_detail::fmul_rn(lw, rr_pts));
            sum_r_ron_rk =
                stage2b_detail::fadd_rn(sum_r_ron_rk, stage2b_detail::fmul_rn(lw, rr_rk));
            sum_u_ron_r = stage2b_detail::fadd_rn(
                sum_u_ron_r,
                stage2b_detail::fmul_rn(lw, u_win(rr_rk, rr_pts))
            );

            const int rt_han = is_yk ? yv.fan : (yv.fan + 2);
            const int rt_fu = is_yk ? 0 : ((yv.fu == 30) ? 20 : safe_fu);
            const int rt_bp = is_yk ? (8000 * rt_han) : yaku_score(rt_han, rt_fu, kiriage);
            float rt_rk = 0.0F;
            bool r_e = false;
            bool r_4 = false;
            stage2b_detail::tsumo_eval(
                r0,
                r1,
                r2,
                r3,
                iw_pack,
                hero,
                dlr,
                sctx.round_num,
                pre_rank,
                rt_bp,
                honba_tsumo,
                r_kyo_pts,
                sctx.cert_rules,
                rt_rk,
                r_e,
                r_4
            );
            const float rt_pts = static_cast<float>(
                v73_detail::tsumo_pts_from_bp(rt_bp, hero_is_dlr, sctx.honba, sctx.kyotaku)
            );
            sum_u_tsumo_r = stage2b_detail::fadd_rn(
                sum_u_tsumo_r,
                stage2b_detail::fmul_rn(lw, u_win(rt_rk, rt_pts))
            );

            const float d_avg =
                stage2b_detail::fmul_rn(0.5F, stage2b_detail::fadd_rn(d_ron_gain, d_tsumo_gain));
            const float r_avg =
                stage2b_detail::fmul_rn(0.5F, stage2b_detail::fadd_rn(rr_rk, rt_rk));
            sum_rii_diff = stage2b_detail::fadd_rn(
                sum_rii_diff,
                stage2b_detail::fmul_rn(lw, stage2b_detail::fsub_rn(r_avg, d_avg))
            );
        }
    }

    out_v73.live_waits_total = live_waits_total;
    if (sum_lw_all > 0.0F) {
        const float dama_frac =
            v72_clamp_f32(stage2b_detail::fdiv_rn(sum_lw_yaku, sum_lw_all), 0.0F, 1.0F);
        out_v72.dama_yaku_live_frac = dama_frac;
        out_v73.dama_yaku_live_frac = dama_frac;

        if (sum_lw_yaku > 0.0F) {
            const float dama_han = v72_clamp_f32(
                stage2b_detail::fmul_rn(
                    stage2b_detail::fdiv_rn(sum_dama_han_w, sum_lw_yaku),
                    0.125F
                ),
                0.0F,
                1.5F
            );
            out_v72.dama_han_live_avg = dama_han;
            out_v73.dama_han_live_avg = dama_han;
        }
        const float d_ron_rk =
            v72_clamp_f32(stage2b_detail::fdiv_rn(sum_d_ron_gain, sum_lw_all), -1.0F, 1.0F);
        out_v72.dama_ron_avg_rank_gain = d_ron_rk;
        out_v73.dama_ron_rank_gain = d_ron_rk;
        out_v72.dama_tsumo_avg_rank_gain =
            v72_clamp_f32(stage2b_detail::fdiv_rn(sum_d_tsumo_gain, sum_lw_all), -1.0F, 1.0F);
        out_v72.dama_win_ends_game_frac =
            v72_clamp_f32(stage2b_detail::fdiv_rn(sum_d_ends, sum_lw_all), 0.0F, 1.0F);
        out_v72.dama_win_still_4th_ends_frac =
            v72_clamp_f32(stage2b_detail::fdiv_rn(sum_d_still_4th, sum_lw_all), 0.0F, 1.0F);

        out_v73.dama_exp_win_pts = stage2b_detail::fdiv_rn(sum_dama_ron_pts, sum_lw_all);

        if (is_concealed) {
            const float r_han = v72_clamp_f32(
                stage2b_detail::fmul_rn(
                    stage2b_detail::fdiv_rn(sum_riichi_han_w, sum_lw_all),
                    0.125F
                ),
                0.0F,
                1.5F
            );
            out_v72.riichi_han_live_avg = r_han;
            out_v73.riichi_han_live_avg = r_han;
            out_v72.riichi_minus_dama_rank_gain =
                v72_clamp_f32(stage2b_detail::fdiv_rn(sum_rii_diff, sum_lw_all), -1.0F, 1.0F);
            out_v72.riichi_stick_rank_risk = v72_clamp_f32(
                stage2b_detail::fdiv_rn(static_cast<float>(rank_after_dep - pre_rank), 3.0F),
                0.0F,
                1.0F
            );
            out_v73.riichi_exp_win_pts = stage2b_detail::fdiv_rn(sum_rii_ron_pts, sum_lw_all);
            out_v73.riichi_ron_rank_gain =
                v72_clamp_f32(stage2b_detail::fdiv_rn(sum_r_ron_rk, sum_lw_all), -1.0F, 1.0F);
        }

        if (sctx.live_wall > 0 && sum_lw_draw > 0.0F) {
            const int denom_u = (sctx.unseen_total > 1) ? sctx.unseen_total : 1;
            const float p1_v72 = v72_clamp_f32(
                stage2b_detail::fdiv_rn(sum_lw_draw, static_cast<float>(denom_u)),
                0.0F,
                1.0F
            );
            out_v72.hit_within_1_draw = p1_v72;
            const int k_draws = clamp_int((sctx.live_wall + 3) / 4, 1, 3);
            const float q = v72_clamp_f32(stage2b_detail::fsub_rn(1.0F, p1_v72), 0.0F, 1.0F);
            float qk = q;
            if (k_draws == 2) {
                qk = stage2b_detail::fmul_rn(q, q);
            } else if (k_draws >= 3) {
                qk = stage2b_detail::fmul_rn(stage2b_detail::fmul_rn(q, q), q);
            }
            out_v72.hit_within_3_draws =
                v72_clamp_f32(stage2b_detail::fsub_rn(1.0F, qk), 0.0F, 1.0F);
        }

        const int u_tot = sctx.unseen_total > 1 ? sctx.unseen_total : 1;
        const int dh = hero_draws_left > 1 ? hero_draws_left : 1;
        const float p1 = v72_clamp_f32(
            stage2b_detail::fdiv_rn(
                static_cast<float>(live_waits_total),
                static_cast<float>(u_tot)
            ),
            0.0F,
            1.0F
        );
        const float p_tsumo =
            v72_clamp_f32(1.0F - v73_detail::pow_f32_int(1.0F - p1, dh), 0.0F, 1.0F);
        const float p_ron_d = is_furiten_after
            ? 0.0F
            : v72_clamp_f32(
                  (1.0F - p_tsumo) * out_v73.dama_yaku_live_frac *
                      (1.0F - v73_detail::pow_f32_int(1.0F - 0.45F * p1, 3 * dh)),
                  0.0F,
                  1.0F
              );
        const float p_ron_r = is_furiten_after
            ? 0.0F
            : v72_clamp_f32(
                  (1.0F - p_tsumo) * (1.0F - v73_detail::pow_f32_int(1.0F - 0.20F * p1, 3 * dh)),
                  0.0F,
                  1.0F
              );
        const float p_win_d = v72_clamp_f32(p_tsumo + p_ron_d, 0.0F, 1.0F);
        const float p_win_r = v72_clamp_f32(p_tsumo + p_ron_r, 0.0F, 1.0F);

        out_v73.p_tsumo = p_tsumo;
        out_v73.p_ron_d = p_ron_d;
        out_v73.p_ron_r = p_ron_r;
        out_v73.p_win_d = p_win_d;
        out_v73.p_win_r = p_win_r;

        const float u_ts_d = stage2b_detail::fdiv_rn(sum_u_tsumo_d, sum_lw_all);
        const float u_rn_d =
            (sum_lw_yaku > 0.0F) ? stage2b_detail::fdiv_rn(sum_u_ron_d, sum_lw_yaku) : 0.0F;
        out_v73.ev_dama = p_tsumo * u_ts_d + p_ron_d * u_rn_d;

        if (is_concealed) {
            const float u_ts_r = stage2b_detail::fdiv_rn(sum_u_tsumo_r, sum_lw_all);
            const float u_rn_r = stage2b_detail::fdiv_rn(sum_u_ron_r, sum_lw_all);
            const float stick_rk_pen =
                stage2b_detail::fdiv_rn(static_cast<float>(rank_after_dep - pre_rank), 3.0F);
            const float c_stick = 0.65F * stick_rk_pen + 0.35F * (1000.0F / 16000.0F) +
                ((pre_rank == 0 && sctx.round_num >= 6) ? 0.08F : 0.0F);
            const float c_lock = 0.12F * static_cast<float>(n_opp_threat > 0 ? 1 : 0) *
                (0.5F + ((pre_rank <= 1) ? 0.5F : 0.0F));
            out_v73.ev_rii =
                p_tsumo * u_ts_r + p_ron_r * u_rn_r - (1.0F - p_win_r) * (c_stick + c_lock);
            out_v73.delta_ev_rii_minus_dama =
                v72_clamp_f32(out_v73.ev_rii - out_v73.ev_dama, -1.0F, 1.0F);
        }
    }
}

}  // namespace hydra3::tpu_host::v73_fast
