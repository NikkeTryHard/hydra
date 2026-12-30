#include <algorithm>
#include <cmath>
#include <cstdint>

#include "hydra3/v72/v72_eval.hpp"
#include "hydra3/v72/v72_eval_stats.hpp"
#include "v72_eval_stats_internal.hpp"

namespace hydra3::v72 {

using namespace eval_stats_detail;

void populate_eval_combat_telemetry(const EvalCombatCounts& c, V72EvalSummary& out) noexcept {
    out.combat_kyokus = c.kyokus;
    out.combat_wins = c.wins;
    out.combat_tsumos = c.tsumos;
    out.combat_dealins = c.dealins;
    out.combat_riichis = c.riichis;
    out.combat_calls = c.calls;
    out.combat_dama_wins = c.dama_wins;
    out.combat_oorasu_4th_wins = c.oorasu_4th_wins;
    out.combat_cert_bottom_wins = c.cert_bottom_wins;
    out.combat_s1_2nd_count = c.s1_2nd_count;
    out.combat_s1_2nd_to_4th_count = c.s1_2nd_to_4th_count;
    out.combat_s4_4th_count = c.s4_4th_count;
    out.combat_s4_4th_escape_count = c.s4_4th_escape_count;
    auto safe_div = [](std::uint64_t num, std::uint64_t den) noexcept -> double {
        return (den > 0ULL) ? (static_cast<double>(num) / static_cast<double>(den)) : 0.0;
    };
    // Per-kyoku rates (denominator = candidate kyokus participated in):
    //   win_rate    = (tsumo + ron) / kyokus
    //   tsumo_rate  = tsumo / kyokus
    //   dealin_rate = houjuu / kyokus
    //   riichi_rate = accepted-riichi kyokus / kyokus (Tenhou riichi rate, per-kyoku)
    //   call_rate   = open-hand (fuuro) kyokus / kyokus (Tenhou call rate, per-kyoku)
    out.win_rate = safe_div(c.wins, c.kyokus);
    out.tsumo_rate = safe_div(c.tsumos, c.kyokus);
    out.dealin_rate = safe_div(c.dealins, c.kyokus);
    out.riichi_rate = safe_div(c.riichis, c.kyokus);
    out.call_rate = safe_div(c.calls, c.kyokus);
    out.dama_rate = safe_div(c.dama_wins, c.wins);
    out.avg_win_pts = safe_div(c.win_pts_sum, c.wins);
    out.avg_dealin_pts = safe_div(c.dealin_pts_sum, c.dealins);
    out.cert_bottom_win_share = safe_div(c.cert_bottom_wins, c.oorasu_4th_wins);
    out.s1_2nd_to_4th_rate = safe_div(c.s1_2nd_to_4th_count, c.s1_2nd_count);
    out.s4_4th_escape_rate = safe_div(c.s4_4th_escape_count, c.s4_4th_count);
}

double student_t_crit95(double df) noexcept {
    if (!(df > 0.0) || !std::isfinite(df) || df > 1.0e6) {
        return kZ95;
    }
    if (std::abs(df - 1.0) < 1.0e-12) {
        return 12.706204736432095;
    }
    double lo = kZ95;
    double hi = (df >= 1.0) ? 12.706205 : 1000.0;
    while (student_t_two_sided_tail(hi, df) > 0.05 && hi < 1.0e8) {
        hi *= 2.0;
    }
    // Cornish-Fisher initial guess clamped strictly inside (lo, hi).
    const double z = kZ95;
    const double z2 = z * z;
    const double inv_df = 1.0 / df;
    const double g1 = (z2 + 1.0) * z * 0.25;
    const double g2 = ((5.0 * z2 + 16.0) * z2 + 3.0) * z / 96.0;
    const double g3 = (((3.0 * z2 + 19.0) * z2 + 17.0) * z2 - 15.0) * z / 384.0;
    double t = z + inv_df * (g1 + inv_df * (g2 + inv_df * g3));
    if (std::isnan(t) || t <= lo || t >= hi) {
        t = 0.5 * (lo + hi);
    }
    for (int iter = 0; iter < 24; ++iter) {
        const double f = student_t_two_sided_tail(t, df) - 0.05;
        if (std::abs(f) < 1.0e-12) {
            break;
        }
        if (f > 0.0) {
            lo = t;
        } else {
            hi = t;
        }
        const double deriv = -2.0 * student_t_pdf(t, df);
        double next_t = 0.5 * (lo + hi);
        if (std::abs(deriv) > 1.0e-15) {
            const double cand = t - f / deriv;
            if (cand > lo && cand < hi) {
                next_t = cand;
            }
        }
        const double step = std::abs(next_t - t);
        t = next_t;
        if (step < 1.0e-11) {
            break;
        }
    }
    return t;
}

double asymp_cs95_multiplier(double n_quads) noexcept {
    if (!(n_quads > 1.0) || !std::isfinite(n_quads)) {
        return kZ95;
    }
    // Waudby-Smith et al. (2024) closed-form Robbins normal-mixture boundary at alpha = 0.05,
    // optimal rho^2 tuned for Q_opt = 256 quads: (-2*ln(alpha) + ln(-2*ln(alpha) + 1)) / Q_opt.
    constexpr double kAlpha = 0.05;
    constexpr double kQOpt = 256.0;
    const double neg2_log_a = -2.0 * std::log(kAlpha);
    const double rho_sq = (neg2_log_a + std::log1p(neg2_log_a)) / kQOpt;
    const double q_rho2 = n_quads * rho_sq;
    const double m_cs =
        std::sqrt(2.0 * (1.0 + 1.0 / q_rho2) * std::log(std::sqrt(q_rho2 + 1.0) / kAlpha));
    return std::max(m_cs, student_t_crit95(n_quads - 1.0));
}

}  // namespace hydra3::v72
