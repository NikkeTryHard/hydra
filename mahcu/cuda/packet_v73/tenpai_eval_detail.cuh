// Shared per-slot tenpai dama/riichi EV evaluation helper and block bound.
#pragma once

#include "cand_helpers_detail.cuh"
#include "cand_types_detail.cuh"
#include "common_detail.cuh"

namespace mahcu::cuda_detail {

// 2-pass bit-exact equivalent of compute_v73_dama_riichi_ev:
//   Pass A evaluates yaku_evaluate into slot.wait_yv[0..n_eval-1] with zero scoring accumulators
//   live (keeps peak regs ~82 vs ~120+, guaranteeing STACK: 0 under 128-reg launch bounds).
//   Pass B scores slot.wait_yv[0..n_eval-1] with zero yaku_evaluate live and overwrites slot.res.
template <typename ScratchT>
__device__ __forceinline__ void eval_tenpai_slot_v73(
    const PacketV73Config& cfg,
    const ScratchT& ws,
    const i8* lh,
    const u16* melds,
    int mc,
    bool is_concealed,
    u64 wait_mask_34,
    bool is_fur,
    EvSlotV73& slot
) noexcept {
    u64 rem = wait_mask_34 & ((1ULL << 34U) - 1ULL);
    const u8 n_waits = static_cast<u8>(__popcll(static_cast<unsigned long long>(rem)));
    int live_waits_total = 0;
    int n_eval = 0;

    // Pass A: yaku_evaluate only (zero scoring registers live across yaku_evaluate).
#pragma unroll 1
    while (rem != 0ULL) {
        const int w = __ffsll(static_cast<long long>(rem)) - 1;
        rem &= (rem - 1ULL);
        const int raw_lw_i = clamp_int(ws.live_or_unseen[w], 0, 4);
        live_waits_total += raw_lw_i;
        if (raw_lw_i <= 0) {
            continue;
        }
        const YakuValue yv = yaku_evaluate(
            cfg.tables,
            lh,
            melds,
            mc,
            w,
            false,
            true,
            ws.round_wind,
            ws.actor_sw,
            ws.omote_dora,
            cfg.rules.use_red_fives,
            nullptr,
            cfg.rules.enable_single_double_yakuman
        );
        if (n_eval < 14) {
            const u32 fu_u = static_cast<u32>(clamp_int(yv.fu, 0, 255));
            const u32 fan_u = static_cast<u32>(clamp_int(yv.fan, 0, 255));
            const u32 hy_u = yv.has_yaku ? (1U << 16U) : 0U;
            const u32 lw_u = static_cast<u32>(raw_lw_i & 7) << 17U;
            slot.wait_yv[n_eval] = fu_u | (fan_u << 8U) | hy_u | lw_u;
            ++n_eval;
        }
    }

    // Pass B: score buffered wait results (yaku_evaluate is completely dead here).
    TenpaiResV73 out{};
    out.live_waits_total = static_cast<u16>(live_waits_total);
    out.n_waits = n_waits;
    out.is_fur = is_fur ? 1U : 0U;

    if (n_eval > 0) {
        const DamaScoreCtxV72& sctx = ws.sctx;
        const int hero = sctx.actor & 3;
        const int dlr = sctx.dealer & 3;
        const bool hero_is_dlr = (hero == dlr);
        const std::uint32_t iw_pack = ws.iw_pack;
        const std::int32_t b0 = sctx.scores_pts[0];
        const std::int32_t b1 = sctx.scores_pts[1];
        const std::int32_t b2 = sctx.scores_pts[2];
        const std::int32_t b3 = sctx.scores_pts[3];
        const int pre_rank = ws.pre_rank;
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
        float sum_lw_yaku = 0.0F;
        float sum_dama_han_w = 0.0F;
        float sum_riichi_han_w = 0.0F;
        float sum_dama_ron_pts = 0.0F;
        float sum_rii_ron_pts = 0.0F;
        float sum_d_ron_rk = 0.0F;
        float sum_r_ron_rk = 0.0F;
        float sum_u_tsumo_d = 0.0F;
        float sum_u_ron_d = 0.0F;
        float sum_u_tsumo_r = 0.0F;
        float sum_u_ron_r = 0.0F;

#pragma unroll 1
        for (int wi = 0; wi < n_eval; ++wi) {
            const u32 packed = slot.wait_yv[wi];
            const int fu = static_cast<int>(packed & 0xFFU);
            const int fan = static_cast<int>((packed >> 8U) & 0xFFU);
            const bool has_yaku = ((packed >> 16U) & 1U) != 0U;
            const float lw = static_cast<float>((packed >> 17U) & 7U);
            const bool is_yk = has_yaku && (fu == 0);
            const int safe_fu = is_yk ? 0 : ((fu >= 20) ? fu : 20);
            sum_lw_all = stage2b_detail::fadd_rn(sum_lw_all, lw);

            if (has_yaku) {
                const float d_han = is_yk ? 13.0F : static_cast<float>(fan);
                sum_lw_yaku = stage2b_detail::fadd_rn(sum_lw_yaku, lw);
                sum_dama_han_w =
                    stage2b_detail::fadd_rn(sum_dama_han_w, stage2b_detail::fmul_rn(lw, d_han));

                const int dr_bp = is_yk ? (8000 * fan) : yaku_score(fan, safe_fu, kiriage);
                const float dr_rk = stage2b_detail::ron_avg_rank_gain(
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
                sum_d_ron_rk =
                    stage2b_detail::fadd_rn(sum_d_ron_rk, stage2b_detail::fmul_rn(lw, dr_rk));
                if (is_concealed) {
                    sum_u_ron_d = stage2b_detail::fadd_rn(
                        sum_u_ron_d,
                        stage2b_detail::fmul_rn(lw, u_win(dr_rk, dr_pts))
                    );
                }
            }

            if (is_concealed) {
                const int dt_han = is_yk ? fan : (fan + 1);
                const int dt_fu = is_yk ? 0 : ((fu == 30) ? 20 : safe_fu);
                const int dt_bp = is_yk ? (8000 * dt_han) : yaku_score(dt_han, dt_fu, kiriage);
                float dt_rk = 0.0F;
                bool d_e = false;
                bool d_4 = false;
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
                    dt_rk,
                    d_e,
                    d_4
                );
                const float dt_pts = static_cast<float>(
                    v73_detail::tsumo_pts_from_bp(dt_bp, hero_is_dlr, sctx.honba, sctx.kyotaku)
                );
                sum_u_tsumo_d = stage2b_detail::fadd_rn(
                    sum_u_tsumo_d,
                    stage2b_detail::fmul_rn(lw, u_win(dt_rk, dt_pts))
                );

                const int rr_han = is_yk ? fan : (fan + 1);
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

                const int rt_han = is_yk ? fan : (fan + 2);
                const int rt_fu = is_yk ? 0 : ((fu == 30) ? 20 : safe_fu);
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
            out.dama_exp_win_pts = stage2b_detail::fdiv_rn(sum_dama_ron_pts, sum_lw_all);
            out.dama_ron_rank_gain =
                v72_clamp_f32(stage2b_detail::fdiv_rn(sum_d_ron_rk, sum_lw_all), -1.0F, 1.0F);

            if (is_concealed) {
                out.riichi_han_live_avg = v72_clamp_f32(
                    stage2b_detail::fmul_rn(
                        stage2b_detail::fdiv_rn(sum_riichi_han_w, sum_lw_all),
                        0.125F
                    ),
                    0.0F,
                    1.5F
                );
                out.riichi_exp_win_pts = stage2b_detail::fdiv_rn(sum_rii_ron_pts, sum_lw_all);
                out.riichi_ron_rank_gain =
                    v72_clamp_f32(stage2b_detail::fdiv_rn(sum_r_ron_rk, sum_lw_all), -1.0F, 1.0F);

                const int u_tot = sctx.unseen_total > 1 ? sctx.unseen_total : 1;
                const int dh = ws.hero_draws_left > 1 ? ws.hero_draws_left : 1;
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
                const float p_ron_d = is_fur
                    ? 0.0F
                    : v72_clamp_f32(
                          (1.0F - p_tsumo) * out.dama_yaku_live_frac *
                              (1.0F - v73_detail::pow_f32_int(1.0F - 0.45F * p1, 3 * dh)),
                          0.0F,
                          1.0F
                      );
                const float p_ron_r = is_fur
                    ? 0.0F
                    : v72_clamp_f32(
                          (1.0F - p_tsumo) *
                              (1.0F - v73_detail::pow_f32_int(1.0F - 0.20F * p1, 3 * dh)),
                          0.0F,
                          1.0F
                      );
                const float p_win_r = v72_clamp_f32(p_tsumo + p_ron_r, 0.0F, 1.0F);
                const float u_ts_d = stage2b_detail::fdiv_rn(sum_u_tsumo_d, sum_lw_all);
                const float u_rn_d =
                    (sum_lw_yaku > 0.0F) ? stage2b_detail::fdiv_rn(sum_u_ron_d, sum_lw_yaku) : 0.0F;
                const float ev_dama = p_tsumo * u_ts_d + p_ron_d * u_rn_d;
                const float u_ts_r = stage2b_detail::fdiv_rn(sum_u_tsumo_r, sum_lw_all);
                const float u_rn_r = stage2b_detail::fdiv_rn(sum_u_ron_r, sum_lw_all);
                const float stick_rk_pen =
                    stage2b_detail::fdiv_rn(static_cast<float>(rank_after_dep - pre_rank), 3.0F);
                const float c_stick = 0.65F * stick_rk_pen + 0.35F * (1000.0F / 16000.0F) +
                    ((pre_rank == 0 && sctx.round_num >= 6) ? 0.08F : 0.0F);
                const float c_lock = 0.12F * static_cast<float>(ws.n_opp_threat > 0 ? 1 : 0) *
                    (0.5F + ((pre_rank <= 1) ? 0.5F : 0.0F));
                const float ev_rii =
                    p_tsumo * u_ts_r + p_ron_r * u_rn_r - (1.0F - p_win_r) * (c_stick + c_lock);
                out.delta_ev_rii_minus_dama = v72_clamp_f32(ev_rii - ev_dama, -1.0F, 1.0F);
            }
        }
    }
    slot.res = out;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
constexpr int kV73CandMinBlocks = 2;  // CUDA 13.5 sm_120a avoids 24-40B stack spill -> STACK: 0
#else
constexpr int kV73CandMinBlocks = 4;  // sm_90a GH200 keeps 125 regs, 4 CTAs/SM (unchanged)
#endif

}  // namespace mahcu::cuda_detail
