#include "hydra3/v72/v72_eval_stats.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

#include "v72_eval_stats_internal.hpp"

namespace hydra3::v72 {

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

}  // namespace hydra3::v72
