#include "hydra3/v72/v72_eval_stats.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <print>
#include <vector>

#include "hydra3/v72/v72_eval.hpp"
#include "v72_eval_stats_internal.hpp"

namespace hydra3::v72 {
namespace {

using namespace eval_stats_detail;

void compute_mean_and_cov4(
    const std::vector<std::array<double, 4>>& rates,
    double p_mean[4],
    double cov_mean[4][4]
) noexcept {
    for (int i = 0; i < 4; ++i) {
        p_mean[i] = 0.0;
        for (int j = 0; j < 4; ++j) {
            cov_mean[i][j] = 0.0;
        }
    }
    const Sz nq_sz = rates.size();
    if (nq_sz == 0U) {
        return;
    }
    const auto nq = static_cast<double>(nq_sz);
    for (const auto& r : rates) {
        for (int i = 0; i < 4; ++i) {
            p_mean[i] += r[static_cast<Sz>(i)];
        }
    }
    for (int i = 0; i < 4; ++i) {
        p_mean[i] /= nq;
    }
    if (nq_sz > 1U) {
        const double inv = 1.0 / ((nq - 1.0) * nq);
        for (const auto& r : rates) {
            double d[4];
            for (int i = 0; i < 4; ++i) {
                d[i] = r[static_cast<Sz>(i)] - p_mean[i];
            }
            for (int i = 0; i < 4; ++i) {
                for (int j = 0; j < 4; ++j) {
                    cov_mean[i][j] += d[i] * d[j];
                }
            }
        }
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                cov_mean[i][j] *= inv;
            }
        }
    }
}

double welch_df_for_weights(
    const double w[4],
    const double cov1[4][4],
    double df1,
    const double cov3[4][4],
    double df3
) noexcept {
    const double v1 = quad_form_4(w, cov1);
    const double v3 = quad_form_4(w, cov3);
    const double denom =
        ((df1 > 0.0) ? ((v1 * v1) / df1) : 0.0) + ((df3 > 0.0) ? ((v3 * v3) / df3) : 0.0);
    if (denom <= 1.0e-30) {
        return std::max(1.0, df1 + df3);
    }
    const double sum_v = v1 + v3;
    return std::max(1.0, (sum_v * sum_v) / denom);
}

void populate_metrics_from_mean_cov(
    const double p_mean[4],
    const double cov_mean[4][4],
    double df_pl,
    double df_7d,
    double df_9d,
    double df_mr,
    double n_quads_cs,
    const std::vector<std::array<double, 4>>& quantile_rates,
    double mean_score,
    double uma_lambda,
    EvalMetricsBlock& out
) {
    const Sz nq_sz = quantile_rates.size();
    out.quads_completed = static_cast<int>(nq_sz);
    out.games_completed = static_cast<int>(nq_sz) * 4;
    out.mean_score = mean_score;
    if (nq_sz == 0U) {
        return;
    }
    for (int i = 0; i < 4; ++i) {
        out.rank_rates[i] = p_mean[i];
    }

    const double pt_uma_w[4] = {90.0, 45.0, 0.0, -15.0 * uma_lambda};
    out.mean_rank = dot4_arr(kMrW, p_mean);
    out.mean_rank_se = std::sqrt(quad_form_4(kMrW, cov_mean));
    out.mean_pt = dot4_arr(pt_uma_w, p_mean);
    out.mean_pt_se = std::sqrt(quad_form_4(pt_uma_w, cov_mean));
    out.pt_7d = dot4_arr(kPt7dW, p_mean);
    out.pt_7d_se = std::sqrt(quad_form_4(kPt7dW, cov_mean));
    out.pt_9d = dot4_arr(kPt9dW, p_mean);
    out.pt_9d_rel = out.pt_9d + 7.5;
    out.pt_9d_se = std::sqrt(quad_form_4(kPt9dW, cov_mean));
    out.arena_pl_norm = dot4_arr(kPlNormW, p_mean);
    out.arena_pl_norm_se = std::sqrt(quad_form_4(kPlNormW, cov_mean));
    out.arena_pl_raw = dot4_arr(kPlRawW, p_mean);
    out.arena_pl_raw_se = std::sqrt(quad_form_4(kPlRawW, cov_mean));

    // Exact Student-t 95% CIs (replacing asymptotic 1.96) + Anytime-Valid AsympCS on PL120.
    const double t_pl = student_t_crit95(df_pl);
    const double t_7d = student_t_crit95(df_7d);
    const double t_9d = student_t_crit95(df_9d);
    const double t_mr = student_t_crit95(df_mr);
    out.arena_pl_raw_ci95_lo = out.arena_pl_raw - t_pl * out.arena_pl_raw_se;
    out.arena_pl_raw_ci95_hi = out.arena_pl_raw + t_pl * out.arena_pl_raw_se;
    const double m_cs = std::max(asymp_cs95_multiplier(n_quads_cs), t_pl);
    out.arena_pl120_cs95_lo = 120.0 * (out.arena_pl_raw - m_cs * out.arena_pl_raw_se);
    out.arena_pl120_cs95_hi = 120.0 * (out.arena_pl_raw + m_cs * out.arena_pl_raw_se);
    out.pt_7d_ci95_lo = out.pt_7d - t_7d * out.pt_7d_se;
    out.pt_7d_ci95_hi = out.pt_7d + t_7d * out.pt_7d_se;
    out.pt_9d_rel_ci95_lo = out.pt_9d_rel - t_9d * out.pt_9d_se;
    out.pt_9d_rel_ci95_hi = out.pt_9d_rel + t_9d * out.pt_9d_se;
    out.mean_rank_ci95_lo = out.mean_rank - t_mr * out.mean_rank_se;
    out.mean_rank_ci95_hi = out.mean_rank + t_mr * out.mean_rank_se;

    auto quad_quantiles = [&](const double w[4], double& q05_out, double& q95_out) {
        std::vector<double> vals(nq_sz);
        for (Sz i = 0U; i < nq_sz; ++i) {
            vals[i] = w[0] * quantile_rates[i][0] + w[1] * quantile_rates[i][1] +
                w[2] * quantile_rates[i][2] + w[3] * quantile_rates[i][3];
        }
        std::ranges::sort(vals);
        const Sz i05 = std::min(
            nq_sz - 1U,
            static_cast<Sz>(std::floor(0.05 * static_cast<double>(nq_sz - 1U)))
        );
        const Sz i95 = std::min(
            nq_sz - 1U,
            static_cast<Sz>(std::ceil(0.95 * static_cast<double>(nq_sz - 1U)))
        );
        q05_out = vals[i05];
        q95_out = vals[i95];
    };
    quad_quantiles(kPlRawW, out.arena_pl_raw_p05, out.arena_pl_raw_p95);
    quad_quantiles(kPt7dW, out.pt_7d_p05, out.pt_7d_p95);
    quad_quantiles(kMrW, out.mean_rank_p05, out.mean_rank_p95);

    // Official Tenhou Stable Dan & Delta-Method SE:
    //   d_Houou   = (6*p1 + 3*p2) / p4 - 2  (parity 7.0)
    //   d_Tokujou = (5*p1 + 2*p2) / p4 - 2  (parity 5.0)
    if (p_mean[3] > 1.0e-9) {
        const double inv_p4 = 1.0 / p_mean[3];
        out.stable_dan_houou = (6.0 * p_mean[0] + 3.0 * p_mean[1]) * inv_p4 - 2.0;
        const double gh[4] =
            {6.0 * inv_p4, 3.0 * inv_p4, 0.0, -(out.stable_dan_houou + 2.0) * inv_p4};
        out.stable_dan_houou_se = std::sqrt(quad_form_4(gh, cov_mean));

        out.stable_dan_tokujou = (5.0 * p_mean[0] + 2.0 * p_mean[1]) * inv_p4 - 2.0;
        const double gt[4] =
            {5.0 * inv_p4, 2.0 * inv_p4, 0.0, -(out.stable_dan_tokujou + 2.0) * inv_p4};
        out.stable_dan_tokujou_se = std::sqrt(quad_form_4(gt, cov_mean));
    } else {
        out.stable_dan_houou = 0.0;
        out.stable_dan_houou_se = 0.0;
        out.stable_dan_tokujou = 0.0;
        out.stable_dan_tokujou_se = 0.0;
    }
}

void compute_metrics_from_rates(
    const std::vector<std::array<double, 4>>& rates,
    double mean_score,
    double uma_lambda,
    EvalMetricsBlock& out
) {
    double p_mean[4] = {};
    double cov_mean[4][4] = {};
    compute_mean_and_cov4(rates, p_mean, cov_mean);
    const auto nq = static_cast<double>(rates.size());
    const double df = std::max(0.0, nq - 1.0);
    populate_metrics_from_mean_cov(
        p_mean,
        cov_mean,
        df,
        df,
        df,
        df,
        nq,
        rates,
        mean_score,
        uma_lambda,
        out
    );
}

void compute_pl_oof_ss(
    const std::vector<std::array<double, 4>>& raw_rates,
    const std::vector<std::array<double, 4>>& adj_rates,
    double& sst_out,
    double& sse_out
) noexcept {
    sst_out = 0.0;
    sse_out = 0.0;
    const Sz nq = std::min(raw_rates.size(), adj_rates.size());
    if (nq < 2U) {
        return;
    }
    double raw_sum = 0.0;
    for (Sz i = 0U; i < nq; ++i) {
        raw_sum += dot4_arr(kPlRawW, raw_rates[i].data());
    }
    const double raw_mean = raw_sum / static_cast<double>(nq);
    for (Sz i = 0U; i < nq; ++i) {
        const double dr = dot4_arr(kPlRawW, raw_rates[i].data()) - raw_mean;
        const double da = dot4_arr(kPlRawW, adj_rates[i].data()) - raw_mean;
        sst_out += dr * dr;
        sse_out += da * da;
    }
}

}  // namespace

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

EvalMetricsBlock summarize_eval_quads_with_diag(
    const std::vector<QuadEvalRecord>& quads,
    double uma_lambda,
    bool use_aivat,
    std::vector<std::array<double, 4>>* adjusted_quad_rates_out,
    EvalAivatFitDiag* aivat_diag_out
) {
    EvalMetricsBlock out{};
    if (aivat_diag_out != nullptr) {
        *aivat_diag_out = EvalAivatFitDiag{};
    }
    const Sz nq = quads.size();
    if (nq == 0U) {
        if (adjusted_quad_rates_out != nullptr) {
            adjusted_quad_rates_out->clear();
        }
        return out;
    }

    std::vector<std::array<double, 4>> raw_rates(nq);
    double score_sum = 0.0;
    for (Sz i = 0U; i < nq; ++i) {
        for (int r = 0; r < 4; ++r) {
            raw_rates[i][static_cast<Sz>(r)] = quads[i].p[r];
        }
        score_sum += quads[i].mean_score;
    }
    const double mean_score = score_sum / static_cast<double>(nq);

    EvalMetricsBlock raw{};
    compute_metrics_from_rates(raw_rates, mean_score, uma_lambda, raw);
    out = raw;
    out.raw_mean_rank = raw.mean_rank;
    out.raw_mean_rank_se = raw.mean_rank_se;
    out.raw_pt_7d = raw.pt_7d;
    out.raw_pt_7d_se = raw.pt_7d_se;
    out.raw_arena_pl_raw = raw.arena_pl_raw;
    out.raw_arena_pl_raw_se = raw.arena_pl_raw_se;

    // Zero-Bias Omnibus Audit across all 20 AIVAT channels (always computed when use_aivat).
    if (use_aivat) {
        compute_zero_bias_diagnostics(quads, out);
    }

    // Require at least 64 independent quads per direction (Frontier Round-2 threshold) so
    // small-N ridge AIVAT never overfits; below 64 fall back cleanly to raw.
    constexpr Sz kAivatMinQuadsPerDir = 64U;
    if (!use_aivat || nq < kAivatMinQuadsPerDir || out.aivat_active_channels == 0) {
        if (adjusted_quad_rates_out != nullptr) {
            *adjusted_quad_rates_out = std::move(raw_rates);
        }
        return out;
    }

    // Omnibus Hotelling T^2 circuit breaker: massive bias violation -> safe fallback to raw.
    if (out.aivat_hotelling_p < kHotellingBiasFailP) {
        std::println(
            stderr,
            "[eval-v72 WARN] AIVAT Hotelling T^2 bias guard tripped (T2={:.2f}, p={:.3e} < {:.1e}, "
            "max|z|={:.2f} on ch={}); falling back to raw!",
            out.aivat_hotelling_t2,
            out.aivat_hotelling_p,
            kHotellingBiasFailP,
            out.aivat_max_abs_z,
            out.aivat_worst_channel
        );
        if (adjusted_quad_rates_out != nullptr) {
            *adjusted_quad_rates_out = std::move(raw_rates);
        }
        return out;
    }

    // K=8 cross-fitted simplex-preserving zero-intercept ridge (K=4 if 16 <= Q < 32).
    const int k_folds = (nq >= 32U) ? 8 : ((nq >= 16U) ? 4 : 2);
    const auto kf_sz = static_cast<Sz>(k_folds);
    std::vector<std::array<double, 4>> adj_rates = raw_rates;
    std::vector<Sz> train_idx;
    std::vector<int> cols;
    std::vector<double> invs;
    std::vector<double> beta;
    train_idx.reserve(nq);
    double lambda_sum = 0.0;
    int lambda_cnt = 0;
    for (int f = 0; f < k_folds; ++f) {
        const auto f_sz = static_cast<Sz>(f);
        train_idx.clear();
        for (Sz i = 0U; i < nq; ++i) {
            if ((i % kf_sz) != f_sz) {
                train_idx.push_back(i);
            }
        }
        const double fold_lambda = fit_fold_ridge_with_lambda(quads, train_idx, cols, invs, beta);
        if (beta.empty()) {
            if (adjusted_quad_rates_out != nullptr) {
                *adjusted_quad_rates_out = std::move(raw_rates);
            }
            return out;
        }
        if (fold_lambda >= 0.0) {
            lambda_sum += fold_lambda;
            ++lambda_cnt;
        }
        const Sz k = cols.size();
        for (Sz i = static_cast<Sz>(f); i < nq; i += static_cast<Sz>(k_folds)) {
            for (Sz j = 0U; j < k; ++j) {
                const double xj = quads[i].cv[cols[j]] * invs[j];
                for (int r = 0; r < 4; ++r) {
                    adj_rates[i][static_cast<Sz>(r)] -= xj * beta[j * 4U + static_cast<Sz>(r)];
                }
            }
        }
    }

    EvalMetricsBlock adj{};
    compute_metrics_from_rates(adj_rates, mean_score, uma_lambda, adj);
    adj.aivat_applied = true;
    adj.aivat_k_folds = k_folds;
    adj.aivat_active_channels = out.aivat_active_channels;
    adj.aivat_worst_channel = out.aivat_worst_channel;
    adj.aivat_max_abs_z = out.aivat_max_abs_z;
    for (int c = 0; c < kC; ++c) {
        adj.aivat_channel_z[c] = out.aivat_channel_z[c];
    }
    adj.aivat_hotelling_t2 = out.aivat_hotelling_t2;
    adj.aivat_hotelling_p = out.aivat_hotelling_p;

    double delta_mean = 0.0;
    double delta_var_mean = 0.0;
    compute_pl_delta_stats(adj_rates, raw_rates, delta_mean, delta_var_mean);
    const double delta_se = std::sqrt(std::max(0.0, delta_var_mean));
    adj.aivat_hausman_z = (delta_se > 1.0e-12) ? (delta_mean / delta_se) : 0.0;

    adj.raw_mean_rank = raw.mean_rank;
    adj.raw_mean_rank_se = raw.mean_rank_se;
    adj.raw_pt_7d = raw.pt_7d;
    adj.raw_pt_7d_se = raw.pt_7d_se;
    adj.raw_arena_pl_raw = raw.arena_pl_raw;
    adj.raw_arena_pl_raw_se = raw.arena_pl_raw_se;
    if (adj.arena_pl_raw_se > 1.0e-12 && raw.arena_pl_raw_se > 1.0e-12) {
        const double ratio = raw.arena_pl_raw_se / adj.arena_pl_raw_se;
        adj.aivat_vr_factor = ratio * ratio;
    } else {
        adj.aivat_vr_factor = 1.0;
    }

    if (aivat_diag_out != nullptr) {
        double sst = 0.0;
        double sse = 0.0;
        compute_pl_oof_ss(raw_rates, adj_rates, sst, sse);
        aivat_diag_out->oof_r2 = (sst > 1.0e-18) ? (1.0 - sse / sst) : 0.0;
        aivat_diag_out->best_lambda =
            (lambda_cnt > 0) ? (lambda_sum / static_cast<double>(lambda_cnt)) : -1.0;
    }
    if (adjusted_quad_rates_out != nullptr) {
        *adjusted_quad_rates_out = std::move(adj_rates);
    }
    return adj;
}

EvalMetricsBlock summarize_eval_quads(
    const std::vector<QuadEvalRecord>& quads,
    double uma_lambda,
    bool use_aivat,
    std::vector<std::array<double, 4>>* adjusted_quad_rates_out
) {
    return summarize_eval_quads_with_diag(
        quads,
        uma_lambda,
        use_aivat,
        adjusted_quad_rates_out,
        nullptr
    );
}

EvalMetricsBlock combine_bidirectional_quads_with_diag(
    const std::vector<QuadEvalRecord>& quads_1v3,
    const std::vector<QuadEvalRecord>& quads_3v1_opp,
    double uma_lambda,
    bool use_aivat,
    EvalMetricsBlock* out_1v3,
    EvalMetricsBlock* out_3v1_opp,
    std::vector<std::array<double, 4>>* adjusted_net_rates_out,
    std::vector<std::array<double, 4>>* raw_net_rates_out,
    bool indep_directions,
    EvalAivatFitDiag* net_diag_out,
    EvalAivatFitDiag* d1_diag_out,
    EvalAivatFitDiag* d3_diag_out
) {
    std::vector<std::array<double, 4>> adj_1v3;
    std::vector<std::array<double, 4>> adj_3v1;
    EvalAivatFitDiag d1_diag{};
    EvalAivatFitDiag d3_diag{};
    const EvalMetricsBlock s1 =
        summarize_eval_quads_with_diag(quads_1v3, uma_lambda, use_aivat, &adj_1v3, &d1_diag);
    const EvalMetricsBlock s3 =
        summarize_eval_quads_with_diag(quads_3v1_opp, uma_lambda, use_aivat, &adj_3v1, &d3_diag);
    if (out_1v3 != nullptr) {
        *out_1v3 = s1;
    }
    if (out_3v1_opp != nullptr) {
        *out_3v1_opp = s3;
    }
    if (d1_diag_out != nullptr) {
        *d1_diag_out = d1_diag;
    }
    if (d3_diag_out != nullptr) {
        *d3_diag_out = d3_diag;
    }

    const Sz n1 = quads_1v3.size();
    const Sz n3 = quads_3v1_opp.size();
    std::vector<std::array<double, 4>> raw_1v3(n1);
    std::vector<std::array<double, 4>> raw_3v1(n3);
    for (Sz i = 0U; i < n1; ++i) {
        for (int r = 0; r < 4; ++r) {
            raw_1v3[i][static_cast<Sz>(r)] = quads_1v3[i].p[r];
        }
    }
    for (Sz i = 0U; i < n3; ++i) {
        for (int r = 0; r < 4; ++r) {
            raw_3v1[i][static_cast<Sz>(r)] = quads_3v1_opp[i].p[r];
        }
    }

    // Circuit breaker: if either direction tripped Hotelling T^2 bias guard, force raw net fallback.
    const double min_hotelling_p = std::min(s1.aivat_hotelling_p, s3.aivat_hotelling_p);
    const bool bias_tripped = use_aivat && (min_hotelling_p < kHotellingBiasFailP);
    if (bias_tripped) {
        adj_1v3 = raw_1v3;
        adj_3v1 = raw_3v1;
    }

    const Sz nq = std::min(adj_1v3.size(), adj_3v1.size());
    std::vector<std::array<double, 4>> raw_sym(nq);
    std::vector<std::array<double, 4>> adj_sym(nq);
    double score_sym_sum = 0.0;
    for (Sz i = 0U; i < nq; ++i) {
        for (int r = 0; r < 4; ++r) {
            raw_sym[i][static_cast<Sz>(r)] =
                0.25 + 0.5 * (raw_1v3[i][static_cast<Sz>(r)] - raw_3v1[i][static_cast<Sz>(r)]);
            adj_sym[i][static_cast<Sz>(r)] =
                0.25 + 0.5 * (adj_1v3[i][static_cast<Sz>(r)] - adj_3v1[i][static_cast<Sz>(r)]);
        }
        score_sym_sum += 25000.0 + 0.5 * (quads_1v3[i].mean_score - quads_3v1_opp[i].mean_score);
    }
    const double mean_score = (nq > 0U) ? (score_sym_sum / static_cast<double>(nq)) : 25000.0;

    EvalMetricsBlock raw_net{};
    EvalMetricsBlock net{};
    if (indep_directions && n1 > 0U && n3 > 0U) {
        auto summarize_indep_pair = [&](const std::vector<std::array<double, 4>>& r1,
                                        const std::vector<std::array<double, 4>>& r3,
                                        const std::vector<std::array<double, 4>>& q_rates,
                                        EvalMetricsBlock& dst) {
            double m1[4] = {};
            double m3[4] = {};
            double m_net[4] = {};
            double c1[4][4] = {};
            double c3[4][4] = {};
            double c_net[4][4] = {};
            compute_mean_and_cov4(r1, m1, c1);
            compute_mean_and_cov4(r3, m3, c3);
            for (int i = 0; i < 4; ++i) {
                m_net[i] = 0.25 + 0.5 * (m1[i] - m3[i]);
                for (int j = 0; j < 4; ++j) {
                    c_net[i][j] = 0.25 * (c1[i][j] + c3[i][j]);
                }
            }
            const double df1 = std::max(0.0, static_cast<double>(r1.size()) - 1.0);
            const double df3 = std::max(0.0, static_cast<double>(r3.size()) - 1.0);
            populate_metrics_from_mean_cov(
                m_net,
                c_net,
                welch_df_for_weights(kPlRawW, c1, df1, c3, df3),
                welch_df_for_weights(kPt7dW, c1, df1, c3, df3),
                welch_df_for_weights(kPt9dW, c1, df1, c3, df3),
                welch_df_for_weights(kMrW, c1, df1, c3, df3),
                static_cast<double>(nq),
                q_rates,
                mean_score,
                uma_lambda,
                dst
            );
        };
        summarize_indep_pair(raw_1v3, raw_3v1, raw_sym, raw_net);
        summarize_indep_pair(adj_1v3, adj_3v1, adj_sym, net);
    } else {
        compute_metrics_from_rates(raw_sym, mean_score, uma_lambda, raw_net);
        compute_metrics_from_rates(adj_sym, mean_score, uma_lambda, net);
    }

    // Total physical games played across both 1v3 and 3v1 directions
    net.quads_completed = s1.quads_completed + s3.quads_completed;
    net.games_completed = s1.games_completed + s3.games_completed;
    net.aivat_applied = (!bias_tripped) && (s1.aivat_applied || s3.aivat_applied);
    net.aivat_k_folds = net.aivat_applied ? std::max(s1.aivat_k_folds, s3.aivat_k_folds) : 0;
    net.aivat_active_channels = std::max(s1.aivat_active_channels, s3.aivat_active_channels);
    if (s1.aivat_max_abs_z >= s3.aivat_max_abs_z) {
        net.aivat_max_abs_z = s1.aivat_max_abs_z;
        net.aivat_worst_channel = s1.aivat_worst_channel;
    } else {
        net.aivat_max_abs_z = s3.aivat_max_abs_z;
        net.aivat_worst_channel = s3.aivat_worst_channel;
    }
    for (int c = 0; c < kC; ++c) {
        net.aivat_channel_z[c] =
            (std::abs(s1.aivat_channel_z[c]) >= std::abs(s3.aivat_channel_z[c]))
            ? s1.aivat_channel_z[c]
            : s3.aivat_channel_z[c];
    }
    net.aivat_hotelling_p = min_hotelling_p;
    net.aivat_hotelling_t2 = (s1.aivat_hotelling_p <= s3.aivat_hotelling_p) ? s1.aivat_hotelling_t2
                                                                            : s3.aivat_hotelling_t2;
    if (net.aivat_applied) {
        if (indep_directions) {
            double dm1 = 0.0;
            double dv1 = 0.0;
            double dm3 = 0.0;
            double dv3 = 0.0;
            compute_pl_delta_stats(adj_1v3, raw_1v3, dm1, dv1);
            compute_pl_delta_stats(adj_3v1, raw_3v1, dm3, dv3);
            const double d_mean = 0.5 * (dm1 - dm3);
            const double d_se = 0.5 * std::sqrt(std::max(0.0, dv1 + dv3));
            net.aivat_hausman_z = (d_se > 1.0e-12) ? (d_mean / d_se) : 0.0;
        } else {
            double d_mean = 0.0;
            double d_var = 0.0;
            compute_pl_delta_stats(adj_sym, raw_sym, d_mean, d_var);
            const double d_se = std::sqrt(std::max(0.0, d_var));
            net.aivat_hausman_z = (d_se > 1.0e-12) ? (d_mean / d_se) : 0.0;
        }
    } else {
        net.aivat_hausman_z = 0.0;
    }

    net.raw_mean_rank = raw_net.mean_rank;
    net.raw_mean_rank_se = raw_net.mean_rank_se;
    net.raw_pt_7d = raw_net.pt_7d;
    net.raw_pt_7d_se = raw_net.pt_7d_se;
    net.raw_arena_pl_raw = raw_net.arena_pl_raw;
    net.raw_arena_pl_raw_se = raw_net.arena_pl_raw_se;
    if (net.arena_pl_raw_se > 1.0e-12 && raw_net.arena_pl_raw_se > 1.0e-12) {
        const double ratio = raw_net.arena_pl_raw_se / net.arena_pl_raw_se;
        net.aivat_vr_factor = ratio * ratio;
    } else {
        net.aivat_vr_factor = 1.0;
    }

    if (net_diag_out != nullptr) {
        EvalAivatFitDiag nd{};
        if (net.aivat_applied) {
            if (d1_diag.best_lambda >= 0.0 && d3_diag.best_lambda >= 0.0) {
                nd.best_lambda = 0.5 * (d1_diag.best_lambda + d3_diag.best_lambda);
            } else if (d1_diag.best_lambda >= 0.0) {
                nd.best_lambda = d1_diag.best_lambda;
            } else if (d3_diag.best_lambda >= 0.0) {
                nd.best_lambda = d3_diag.best_lambda;
            }
            if (indep_directions) {
                double sst1 = 0.0;
                double sse1 = 0.0;
                double sst3 = 0.0;
                double sse3 = 0.0;
                compute_pl_oof_ss(raw_1v3, adj_1v3, sst1, sse1);
                compute_pl_oof_ss(raw_3v1, adj_3v1, sst3, sse3);
                const double sst = sst1 + sst3;
                nd.oof_r2 = (sst > 1.0e-18) ? (1.0 - (sse1 + sse3) / sst) : 0.0;
            } else {
                double sst = 0.0;
                double sse = 0.0;
                compute_pl_oof_ss(raw_sym, adj_sym, sst, sse);
                nd.oof_r2 = (sst > 1.0e-18) ? (1.0 - sse / sst) : 0.0;
            }
        }
        *net_diag_out = nd;
    }

    if (adjusted_net_rates_out != nullptr) {
        *adjusted_net_rates_out = std::move(adj_sym);
    }
    if (raw_net_rates_out != nullptr) {
        *raw_net_rates_out = std::move(raw_sym);
    }
    return net;
}

EvalMetricsBlock combine_bidirectional_quads(
    const std::vector<QuadEvalRecord>& quads_1v3,
    const std::vector<QuadEvalRecord>& quads_3v1_opp,
    double uma_lambda,
    bool use_aivat,
    EvalMetricsBlock* out_1v3,
    EvalMetricsBlock* out_3v1_opp,
    std::vector<std::array<double, 4>>* adjusted_net_rates_out,
    std::vector<std::array<double, 4>>* raw_net_rates_out,
    bool indep_directions
) {
    return combine_bidirectional_quads_with_diag(
        quads_1v3,
        quads_3v1_opp,
        uma_lambda,
        use_aivat,
        out_1v3,
        out_3v1_opp,
        adjusted_net_rates_out,
        raw_net_rates_out,
        indep_directions,
        nullptr,
        nullptr,
        nullptr
    );
}

}  // namespace hydra3::v72
