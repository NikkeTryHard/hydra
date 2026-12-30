#pragma once

#include <array>
#include <cstddef>
#include <vector>

#include "hydra3/v72/v72_eval_stats.hpp"

namespace hydra3::v72::eval_stats_detail {

using Sz = std::size_t;

inline constexpr int kC = mahcu::kAivatChannels;
inline constexpr double kZ95 = 1.9599639845400542;
inline constexpr double kHotellingBiasFailP = 1.0e-4;
inline constexpr double kPlNormW[4] = {1.0, 0.6, 0.0, -1.2};
inline constexpr double kPlRawW[4] = {0.75, 5.0 / 12.0, -1.0 / 12.0, -13.0 / 12.0};
inline constexpr double kMrW[4] = {1.0, 2.0, 3.0, 4.0};
inline constexpr double kPt7dW[4] = {90.0, 45.0, 0.0, -135.0};
inline constexpr double kPt9dW[4] = {90.0, 45.0, 0.0, -165.0};

inline double dot4_arr(const double w[4], const double p[4]) noexcept {
    return w[0] * p[0] + w[1] * p[1] + w[2] * p[2] + w[3] * p[3];
}

inline double quad_form_4(const double g[4], const double cov[4][4]) noexcept {
    double acc = 0.0;
    for (int i = 0; i < 4; ++i) {
        double row = 0.0;
        for (int j = 0; j < 4; ++j) {
            row += cov[i][j] * g[j];
        }
        acc += g[i] * row;
    }
    return (acc > 0.0) ? acc : 0.0;
}

double reg_incomplete_beta(double x, double a, double b) noexcept;
double student_t_two_sided_tail(double t, double df) noexcept;
double student_t_pdf(double t, double df) noexcept;

void fit_fold_ridge(
    const std::vector<QuadEvalRecord>& quads,
    const std::vector<Sz>& train_idx,
    std::vector<int>& active_cols,
    std::vector<double>& col_inv_std,
    std::vector<double>& beta_kx4
);

void compute_zero_bias_diagnostics(const std::vector<QuadEvalRecord>& quads, EvalMetricsBlock& out);

void compute_pl_delta_stats(
    const std::vector<std::array<double, 4>>& adj_rates,
    const std::vector<std::array<double, 4>>& raw_rates,
    double& mean_out,
    double& var_mean_out
) noexcept;

}  // namespace hydra3::v72::eval_stats_detail

namespace hydra3::v72 {

void compute_mean_and_cov4(
    const std::vector<std::array<double, 4>>& rates,
    double p_mean[4],
    double cov_mean[4][4]
) noexcept;

double welch_df_for_weights(
    const double w[4],
    const double cov1[4][4],
    double df1,
    const double cov3[4][4],
    double df3
) noexcept;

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
);

void compute_metrics_from_rates(
    const std::vector<std::array<double, 4>>& rates,
    double mean_score,
    double uma_lambda,
    EvalMetricsBlock& out
);

void compute_pl_oof_ss(
    const std::vector<std::array<double, 4>>& raw_rates,
    const std::vector<std::array<double, 4>>& adj_rates,
    double& sst_out,
    double& sse_out
) noexcept;

}  // namespace hydra3::v72
