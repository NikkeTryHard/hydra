#pragma once

namespace mahcu {

MAHCU_HD MAHCU_STAGE2B_INLINE RyukyokuV72Out
compute_v72_ryukyoku_swing(const RyukyokuV72In& in) noexcept {
    RyukyokuV72Out out{};
    const int hero = in.actor & 3;
    const int dlr = in.dealer & 3;
    const bool hero_is_dlr = (hero == dlr);
    const std::uint32_t iw_pack = agari_pack_init_wind(in.init_wind);
    const std::int32_t s0 = in.scores_pts[0];
    const std::int32_t s1 = in.scores_pts[1];
    const std::int32_t s2 = in.scores_pts[2];
    const std::int32_t s3 = in.scores_pts[3];
    const int pre_rank = agari_compute_rank(s0, s1, s2, s3, iw_pack, hero);

    // 1. Hero alone tenpai (+3000) vs 3 opps noten (-1000).
    {
        const int rk = agari_compute_rank(
            s0 + ((hero == 0) ? 3000 : -1000),
            s1 + ((hero == 1) ? 3000 : -1000),
            s2 + ((hero == 2) ? 3000 : -1000),
            s3 + ((hero == 3) ? 3000 : -1000),
            iw_pack,
            hero
        );
        out.match38_118_tenpai_1v3_gain = v72_clamp_f32(
            stage2b_detail::fdiv_rn(static_cast<float>(pre_rank - rk), 3.0F),
            -1.0F,
            1.0F
        );
    }

    // 2..5. Average over the 3 opponents for 2v2 / 3v1 tenpai and 1v3 / 2v2 noten.
    int sum_tp_2v2 = 0;
    int sum_tp_3v1 = 0;
    int sum_nt_1v3 = 0;
    int sum_nt_2v2 = 0;
#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
    for (int op = 0; op < 4; ++op) {
        if (op == hero) {
            continue;
        }
        // Tenpai 2v2: hero + op get +1500, other 2 get -1500.
        const int rk_t2 = agari_compute_rank(
            s0 + ((0 == hero || 0 == op) ? 1500 : -1500),
            s1 + ((1 == hero || 1 == op) ? 1500 : -1500),
            s2 + ((2 == hero || 2 == op) ? 1500 : -1500),
            s3 + ((3 == hero || 3 == op) ? 1500 : -1500),
            iw_pack,
            hero
        );
        sum_tp_2v2 += (pre_rank - rk_t2);

        // Tenpai 3v1: op alone noten (-3000), hero + other 2 get +1000.
        const int rk_t3 = agari_compute_rank(
            s0 + ((0 == op) ? -3000 : 1000),
            s1 + ((1 == op) ? -3000 : 1000),
            s2 + ((2 == op) ? -3000 : 1000),
            s3 + ((3 == op) ? -3000 : 1000),
            iw_pack,
            hero
        );
        sum_tp_3v1 += (pre_rank - rk_t3);

        // Noten 1v3: op alone tenpai (+3000), hero + other 2 get -1000.
        const int rk_n1 = agari_compute_rank(
            s0 + ((0 == op) ? 3000 : -1000),
            s1 + ((1 == op) ? 3000 : -1000),
            s2 + ((2 == op) ? 3000 : -1000),
            s3 + ((3 == op) ? 3000 : -1000),
            iw_pack,
            hero
        );
        sum_nt_1v3 += (pre_rank - rk_n1);

        // Noten 2v2: hero + op get -1500, other 2 get +1500.
        const int rk_n2 = agari_compute_rank(
            s0 + ((0 == hero || 0 == op) ? -1500 : 1500),
            s1 + ((1 == hero || 1 == op) ? -1500 : 1500),
            s2 + ((2 == hero || 2 == op) ? -1500 : 1500),
            s3 + ((3 == hero || 3 == op) ? -1500 : 1500),
            iw_pack,
            hero
        );
        sum_nt_2v2 += (pre_rank - rk_n2);
    }
    out.match38_119_tenpai_2v2_gain =
        v72_clamp_f32(stage2b_detail::fdiv_rn(static_cast<float>(sum_tp_2v2), 9.0F), -1.0F, 1.0F);
    out.match38_120_tenpai_3v1_gain =
        v72_clamp_f32(stage2b_detail::fdiv_rn(static_cast<float>(sum_tp_3v1), 9.0F), -1.0F, 1.0F);
    out.match38_121_noten_1v3_loss =
        v72_clamp_f32(stage2b_detail::fdiv_rn(static_cast<float>(sum_nt_1v3), 9.0F), -1.0F, 1.0F);
    out.match38_122_noten_2v2_loss =
        v72_clamp_f32(stage2b_detail::fdiv_rn(static_cast<float>(sum_nt_2v2), 9.0F), -1.0F, 1.0F);

    // 6..8. Hero alone noten (-3000) vs 3 opps tenpai (+1000).
    const std::int32_t n3_0 = s0 + ((hero == 0) ? -3000 : 1000);
    const std::int32_t n3_1 = s1 + ((hero == 1) ? -3000 : 1000);
    const std::int32_t n3_2 = s2 + ((hero == 2) ? -3000 : 1000);
    const std::int32_t n3_3 = s3 + ((hero == 3) ? -3000 : 1000);
    const int rk_n3 = agari_compute_rank(n3_0, n3_1, n3_2, n3_3, iw_pack, hero);
    out.match38_123_noten_3v1_loss = v72_clamp_f32(
        stage2b_detail::fdiv_rn(static_cast<float>(pre_rank - rk_n3), 3.0F),
        -1.0F,
        1.0F
    );
    const bool ends_n3_dc = agari_game_ends(
        n3_0,
        n3_1,
        n3_2,
        n3_3,
        iw_pack,
        dlr,
        in.round_num,
        !hero_is_dlr,
        in.cert_rules
    );
    out.match38_124_noten_ends_4th = (ends_n3_dc && rk_n3 == 3) ? 1.0F : 0.0F;
    const bool ends_n3_nodc =
        agari_game_ends(n3_0, n3_1, n3_2, n3_3, iw_pack, dlr, in.round_num, false, in.cert_rules);
    out.match38_125_noten_locks_1st_ends = (ends_n3_nodc && rk_n3 == 0) ? 1.0F : 0.0F;

    // Per-opponent Ryukyoku head-to-head swing & dealer renchan risk.
    const std::int32_t s_h = (hero == 0) ? s0 : ((hero == 1) ? s1 : ((hero == 2) ? s2 : s3));
    const std::uint32_t w_h = (iw_pack >> static_cast<std::uint32_t>(hero * 8)) & 3U;
    auto eval_opp = [&](int opp, float& out_drops, float& out_passes, float& out_renchan) noexcept {
        const std::int32_t s_o = (opp == 0) ? s0 : ((opp == 1) ? s1 : ((opp == 2) ? s2 : s3));
        const std::uint32_t w_o = (iw_pack >> static_cast<std::uint32_t>(opp * 8)) & 3U;
        const bool hero_ahead_before = (s_h > s_o) || (s_h == s_o && w_h < w_o);
        const std::int32_t s_h_tp = s_h + 3000;
        const std::int32_t s_o_nt = s_o - 1000;
        const bool hero_ahead_after = (s_h_tp > s_o_nt) || (s_h_tp == s_o_nt && w_h < w_o);
        const std::int32_t s_h_nt = s_h - 1000;
        const std::int32_t s_o_tp = s_o + 3000;
        const bool opp_ahead_after = (s_o_tp > s_h_nt) || (s_o_tp == s_h_nt && w_o < w_h);
        out_drops = (!hero_ahead_before && hero_ahead_after) ? 1.0F : 0.0F;
        out_passes = (hero_ahead_before && opp_ahead_after) ? 1.0F : 0.0F;
        out_renchan = (opp == dlr && in.round_num >= in.cert_rules.round_limit) ? 1.0F : 0.0F;
    };
    eval_opp(
        (hero + 1) & 3,
        out.opp0_noten_drops_below_hero,
        out.opp0_tenpai_passes_hero,
        out.opp0_is_dealer_renchan_risk
    );
    eval_opp(
        (hero + 2) & 3,
        out.opp1_noten_drops_below_hero,
        out.opp1_tenpai_passes_hero,
        out.opp1_is_dealer_renchan_risk
    );
    eval_opp(
        (hero + 3) & 3,
        out.opp2_noten_drops_below_hero,
        out.opp2_tenpai_passes_hero,
        out.opp2_is_dealer_renchan_risk
    );
    return out;
}

}  // namespace mahcu
