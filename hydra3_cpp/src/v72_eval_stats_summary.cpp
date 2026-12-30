#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <print>
#include <utility>
#include <vector>

#include "hydra3/v72/v72_eval.hpp"
#include "hydra3/v72/v72_eval_stats.hpp"
#include "v72_eval_stats_internal.hpp"

namespace hydra3::v72 {

using namespace eval_stats_detail;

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
