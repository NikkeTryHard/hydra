#pragma once
#include "config.hpp"

namespace hydra3::v8_joint_dfa {

// Evaluates exact Defensive MIS weights (log_w_base = log(gamma(H*)/r_0(H*)) and
// log_w_mis = log_w_base - log(lam_0 + lam_1 * 1_E/p_E + lam_2 * 1_V/p_V)) on an arbitrary
// 3-seat physical hand h_opp34[3][34] (plus optional red_cnt[3][3] for 0m/0p/0s) under the
// EXACT post-relaxation ScarcityPlan and DefensiveMisBatchSummary prepared in `ws`.
// Leaves `out.valid = false`, `out.log_w_base = 0.0`, `out.log_w_mis = 0.0` if infeasible.
inline bool eval_3seat_defensive_mis_world(
    const UnifiedTenpaiDfa& fast_dfa,
    const MarkedGenbutsuAutomaton& marked_aut,
    const Joint3SeatSpec& spec,
    const DefensiveMisConfig& cfg,
    const DefensiveMisBatchSummary& summary,
    const u8 h_opp34[kOpponents][kTileFaces],
    const u8 red_cnt[kOpponents][3],
    DefensiveMisWorkspace& ws,
    DefensiveMisWorldEval& out
) {
    out = DefensiveMisWorldEval{};
    const ScarcityPlan& plan = ws.scarcity_plan;
    if (!summary.ok || !plan.valid || h_opp34 == nullptr || !detail::is_valid_supply(spec.supply) ||
        plan.supply != spec.supply || !std::isfinite(summary.log_a0_c)) {
        return false;
    }

    const auto u0 = static_cast<std::size_t>(plan.order[0]);
    const auto u1 = static_cast<std::size_t>(plan.order[1]);
    const auto u2 = static_cast<std::size_t>(plan.order[2]);

    std::array<u8, kTileFaces> r1{};
    std::array<u8, kTileFaces> r2{};
    double log_phi1_h0 = 0.0;
    double log_phi2_h0 = 0.0;
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        const u8 c = spec.supply[fi];
        const u8 h0 = h_opp34[u0][f];
        const u8 h1 = h_opp34[u1][f];
        const u8 h2 = h_opp34[u2][f];
        if (static_cast<int>(h0) + static_cast<int>(h1) + static_cast<int>(h2) >
            static_cast<int>(c)) {
            return false;
        }
        r1[fi] = static_cast<u8>(c - h0);
        r2[fi] = static_cast<u8>(r1[fi] - h1);
        if (h0 > 0U) {
            log_phi1_h0 += static_cast<double>(h0) * plan.log_p1[fi];
            log_phi2_h0 += static_cast<double>(h0) * plan.log_p2[fi];
        }
    }
    double log_phi2_h01 = log_phi2_h0;
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        const u8 h1 = h_opp34[u1][f];
        if (h1 > 0U) {
            log_phi2_h01 += static_cast<double>(h1) * plan.log_p2[fi];
        }
    }

    u8 h37_u0[37]{};
    std::memcpy(h37_u0, h_opp34[u0], kTileFaces);
    if (red_cnt == nullptr && summary.lam[2] > 0.0 && summary.eff_red_mask3 != 0U) {
        return false;
    }
    if (red_cnt != nullptr) {
        for (int m = 0; m < 3; ++m) {
            const int f = 4 + m * 9;
            const int eff_red_bit =
                (((summary.eff_red_mask3 >> static_cast<unsigned>(m)) & 1U) != 0U) ? 1 : 0;
            int sum_red = 0;
            int sum_plain = 0;
            for (int s = 0; s < kOpponents; ++s) {
                if (red_cnt[s][m] > h_opp34[s][f]) {
                    return false;
                }
                sum_red += static_cast<int>(red_cnt[s][m]);
                sum_plain += static_cast<int>(h_opp34[s][f]) - static_cast<int>(red_cnt[s][m]);
            }
            if (sum_red > eff_red_bit ||
                sum_plain >
                    static_cast<int>(spec.supply[static_cast<std::size_t>(f)]) - eff_red_bit) {
                return false;
            }
        }
        for (int m = 0; m < 3; ++m) {
            const int f = 4 + m * 9;
            const u8 rc = red_cnt[u0][m];
            h37_u0[f] = static_cast<u8>(h37_u0[f] - rc);
            h37_u0[34 + m] = rc;
        }
    }

    const double lq0 = plan.seat0_ws.eval_log_q(h_opp34[u0]);
    if (!std::isfinite(lq0)) {
        return false;
    }
    if (!ws.joint_ws.seat(1).prepare_with_root_cache(
            fast_dfa,
            marked_aut,
            plan.seat1_tilted,
            r1.data(),
            true,
            ws.seat1_root_cache
        )) {
        return false;
    }
    const double lq1 = ws.joint_ws.seat(1).eval_log_q(h_opp34[u1]);
    if (!std::isfinite(lq1)) {
        return false;
    }
    const double log_a1_r1 = ws.joint_ws.seat(1).log_z_total();

    if (!ws.joint_ws.seat(2).prepare_with_root_cache(
            fast_dfa,
            marked_aut,
            plan.seat2_orig,
            r2.data(),
            true,
            ws.seat2_root_cache
        )) {
        return false;
    }
    const double lq2 = ws.joint_ws.seat(2).eval_log_q(h_opp34[u2]);
    if (!std::isfinite(lq2)) {
        return false;
    }
    const double log_z2_r2 = ws.joint_ws.seat(2).log_z_total();

    const SeatSpec& s0_tilted = plan.seat0_tilted;
    const u64 g_mask = summary.eff_g_mask;
    const u64 req_eff = summary.req_eff;
    const bool in_e = (req_eff != 0ULL) &&
        HalfSuitGenbutsuWitness::global().accepts(
            h_opp34[u0],
            s0_tilted.rc_o,
            g_mask,
            s0_tilted.allow_chiitoi,
            s0_tilted.allow_kokushi
        ) &&
        !HalfSuitGenbutsuWitness::global().accepts(
            h_opp34[u0],
            s0_tilted.rc_o,
            g_mask | req_eff,
            s0_tilted.allow_chiitoi,
            s0_tilted.allow_kokushi
        );
    const bool in_v =
        in_e && (dora_count_37(h37_u0, cfg.dora_mult34, cfg.d_meld, summary.eff_red_mask3) >= 3);

    const double log_r_suffix = (log_a1_r1 - log_phi1_h0) + (log_z2_r2 - log_phi2_h01);
    const double log_w_base = summary.log_a0_c + log_r_suffix;
    const double ratio = summary.lam[0] +
        ((in_e && summary.lam[1] > 0.0 && summary.p_e > 0.0) ? (summary.lam[1] / summary.p_e)
                                                             : 0.0) +
        ((in_v && summary.lam[2] > 0.0 && summary.p_v > 0.0) ? (summary.lam[2] / summary.p_v)
                                                             : 0.0);
    if (!(ratio > 0.0) || !std::isfinite(ratio) || !std::isfinite(log_w_base)) {
        return false;
    }
    const double log_w_mis = log_w_base - std::log(ratio);
    if (!std::isfinite(log_w_mis)) {
        return false;
    }

    out.log_w_base = log_w_base;
    out.log_w_mis = log_w_mis;
    out.ratio_rmix_over_r0 = ratio;
    out.in_e = in_e;
    out.in_v = in_v;
    out.valid = true;
    return true;
}

}  // namespace hydra3::v8_joint_dfa
