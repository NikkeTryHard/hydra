#include "hydra3/v72/v72_eval_stats.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

namespace hydra3::v72 {
namespace {

using Sz = std::size_t;
constexpr int kC = mahcu::kAivatChannels;
constexpr double kPlNormW[4] = {1.0, 0.6, 0.0, -1.2};
constexpr double kPlRawW[4] = {0.75, 5.0 / 12.0, -1.0 / 12.0, -13.0 / 12.0};
constexpr double kMrW[4] = {1.0, 2.0, 3.0, 4.0};
constexpr double kPt7dW[4] = {90.0, 45.0, 0.0, -135.0};
constexpr double kPt9dW[4] = {90.0, 45.0, 0.0, -165.0};

double quad_form_4(const double g[4], const double cov[4][4]) noexcept {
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

void compute_metrics_from_rates(
    const std::vector<std::array<double, 4>>& rates,
    double mean_score,
    double uma_lambda,
    EvalMetricsBlock& out
) {
    const Sz nq_sz = rates.size();
    out.quads_completed = static_cast<int>(nq_sz);
    out.games_completed = static_cast<int>(nq_sz) * 4;
    out.mean_score = mean_score;
    if (nq_sz == 0U) {
        return;
    }
    const auto nq = static_cast<double>(nq_sz);
    double p_mean[4] = {0.0, 0.0, 0.0, 0.0};
    for (const auto& r : rates) {
        for (int i = 0; i < 4; ++i) {
            p_mean[i] += r[static_cast<Sz>(i)];
        }
    }
    for (int i = 0; i < 4; ++i) {
        p_mean[i] /= nq;
        out.rank_rates[i] = p_mean[i];
    }

    double cov_mean[4][4] = {};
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

    const double pt_uma_w[4] = {90.0, 45.0, 0.0, -15.0 * uma_lambda};
    auto dot4 = [&](const double w[4]) -> double {
        return w[0] * p_mean[0] + w[1] * p_mean[1] + w[2] * p_mean[2] + w[3] * p_mean[3];
    };
    out.mean_rank = dot4(kMrW);
    out.mean_rank_se = std::sqrt(quad_form_4(kMrW, cov_mean));
    out.mean_pt = dot4(pt_uma_w);
    out.mean_pt_se = std::sqrt(quad_form_4(pt_uma_w, cov_mean));
    out.pt_7d = dot4(kPt7dW);
    out.pt_7d_se = std::sqrt(quad_form_4(kPt7dW, cov_mean));
    out.pt_9d = dot4(kPt9dW);
    out.pt_9d_rel = out.pt_9d + 7.5;
    out.pt_9d_se = std::sqrt(quad_form_4(kPt9dW, cov_mean));
    out.arena_pl_norm = dot4(kPlNormW);
    out.arena_pl_norm_se = std::sqrt(quad_form_4(kPlNormW, cov_mean));
    out.arena_pl_raw = dot4(kPlRawW);
    out.arena_pl_raw_se = std::sqrt(quad_form_4(kPlRawW, cov_mean));

    constexpr double kZ95 = 1.959963984540054;
    out.arena_pl_raw_ci95_lo = out.arena_pl_raw - kZ95 * out.arena_pl_raw_se;
    out.arena_pl_raw_ci95_hi = out.arena_pl_raw + kZ95 * out.arena_pl_raw_se;
    out.pt_7d_ci95_lo = out.pt_7d - kZ95 * out.pt_7d_se;
    out.pt_7d_ci95_hi = out.pt_7d + kZ95 * out.pt_7d_se;
    out.pt_9d_rel_ci95_lo = out.pt_9d_rel - kZ95 * out.pt_9d_se;
    out.pt_9d_rel_ci95_hi = out.pt_9d_rel + kZ95 * out.pt_9d_se;
    out.mean_rank_ci95_lo = out.mean_rank - kZ95 * out.mean_rank_se;
    out.mean_rank_ci95_hi = out.mean_rank + kZ95 * out.mean_rank_se;

    auto quad_quantiles = [&](const double w[4], double& q05_out, double& q95_out) {
        std::vector<double> vals(nq_sz);
        for (Sz i = 0U; i < nq_sz; ++i) {
            vals[i] =
                w[0] * rates[i][0] + w[1] * rates[i][1] + w[2] * rates[i][2] + w[3] * rates[i][3];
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

// Cholesky solve for small SPD system A * B = RHS (k x k SPD, 4 RHS columns).
bool solve_spd_4rhs(int k, std::vector<double>& a, std::vector<double>& rhs) {
    const Sz ks = static_cast<Sz>(k);
    for (int i = 0; i < k; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = a[static_cast<Sz>(i) * ks + static_cast<Sz>(j)];
            for (int t = 0; t < j; ++t) {
                s -= a[static_cast<Sz>(i) * ks + static_cast<Sz>(t)] *
                    a[static_cast<Sz>(j) * ks + static_cast<Sz>(t)];
            }
            if (i == j) {
                if (s <= 1.0e-12) {
                    return false;
                }
                a[static_cast<Sz>(i) * ks + static_cast<Sz>(i)] = std::sqrt(s);
            } else {
                a[static_cast<Sz>(i) * ks + static_cast<Sz>(j)] =
                    s / a[static_cast<Sz>(j) * ks + static_cast<Sz>(j)];
            }
        }
    }
    for (int col = 0; col < 4; ++col) {
        for (int i = 0; i < k; ++i) {
            double s = rhs[static_cast<Sz>(i) * 4U + static_cast<Sz>(col)];
            for (int t = 0; t < i; ++t) {
                s -= a[static_cast<Sz>(i) * ks + static_cast<Sz>(t)] *
                    rhs[static_cast<Sz>(t) * 4U + static_cast<Sz>(col)];
            }
            rhs[static_cast<Sz>(i) * 4U + static_cast<Sz>(col)] =
                s / a[static_cast<Sz>(i) * ks + static_cast<Sz>(i)];
        }
        for (int i = k - 1; i >= 0; --i) {
            double s = rhs[static_cast<Sz>(i) * 4U + static_cast<Sz>(col)];
            for (int t = i + 1; t < k; ++t) {
                s -= a[static_cast<Sz>(t) * ks + static_cast<Sz>(i)] *
                    rhs[static_cast<Sz>(t) * 4U + static_cast<Sz>(col)];
            }
            rhs[static_cast<Sz>(i) * 4U + static_cast<Sz>(col)] =
                s / a[static_cast<Sz>(i) * ks + static_cast<Sz>(i)];
        }
    }
    return true;
}

// Fit zero-intercept simplex-preserving ridge on training fold indices.
// Because Y_c = Y - mean(Y) sums to 0 across the 4 ranks for every row and alpha is shared
// across all 4 ranks, sum_{r=0..3} beta[j][r] == 0 identically (machine precision).
// Crucially, X is NOT mean-shifted on the held-out fold, preserving exact E[X_test] = 0!
void fit_fold_ridge(
    const std::vector<QuadEvalRecord>& quads,
    const std::vector<Sz>& train_idx,
    std::vector<int>& active_cols,
    std::vector<double>& col_inv_std,
    std::vector<double>& beta_kx4
) {
    active_cols.clear();
    col_inv_std.clear();
    beta_kx4.clear();
    const Sz n_tr = train_idx.size();
    if (n_tr < 8U) {
        return;
    }

    const double inv_n = 1.0 / static_cast<double>(n_tr);
    double y_mean[4] = {0.0, 0.0, 0.0, 0.0};
    for (const Sz idx : train_idx) {
        for (int r = 0; r < 4; ++r) {
            y_mean[r] += quads[idx].p[r];
        }
    }
    for (int r = 0; r < 4; ++r) {
        y_mean[r] *= inv_n;
    }

    for (int c = 0; c < kC; ++c) {
        double m2 = 0.0;
        for (const Sz idx : train_idx) {
            const double v = quads[idx].cv[c];
            m2 += v * v;
        }
        const double rms = std::sqrt(m2 * inv_n);
        if (rms > 1.0e-9) {
            active_cols.push_back(c);
            col_inv_std.push_back(1.0 / rms);
        }
    }
    const int k = static_cast<int>(active_cols.size());
    if (k == 0) {
        return;
    }
    const Sz ks = static_cast<Sz>(k);
    std::vector<double> xtx(ks * ks, 0.0);
    std::vector<double> xty(ks * 4U, 0.0);
    std::vector<double> xrow(ks, 0.0);
    for (const Sz idx : train_idx) {
        for (int i = 0; i < k; ++i) {
            xrow[static_cast<Sz>(i)] =
                quads[idx].cv[active_cols[static_cast<Sz>(i)]] * col_inv_std[static_cast<Sz>(i)];
        }
        for (int i = 0; i < k; ++i) {
            const double xi = xrow[static_cast<Sz>(i)];
            for (int j = 0; j <= i; ++j) {
                xtx[static_cast<Sz>(i) * ks + static_cast<Sz>(j)] += xi * xrow[static_cast<Sz>(j)];
            }
            for (int r = 0; r < 4; ++r) {
                xty[static_cast<Sz>(i) * 4U + static_cast<Sz>(r)] +=
                    xi * (quads[idx].p[r] - y_mean[r]);
            }
        }
    }
    for (int i = 0; i < k; ++i) {
        for (int j = i + 1; j < k; ++j) {
            xtx[static_cast<Sz>(i) * ks + static_cast<Sz>(j)] =
                xtx[static_cast<Sz>(j) * ks + static_cast<Sz>(i)];
        }
    }

    // Select shared ridge penalty via inner 2-subfold CV on training fold ONLY (zero leakage!).
    static constexpr double kAlphas[7] = {1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0};
    double best_alpha = 30.0;
    double best_loss = 1.0e300;
    if (n_tr >= 16U) {
        std::vector<double> xtx0(ks * ks, 0.0);
        std::vector<double> xtx1(ks * ks, 0.0);
        std::vector<double> xty0(ks * 4U, 0.0);
        std::vector<double> xty1(ks * 4U, 0.0);
        for (Sz t = 0U; t < n_tr; ++t) {
            const Sz idx = train_idx[t];
            auto& ax = ((t & 1U) == 0U) ? xtx0 : xtx1;
            auto& ay = ((t & 1U) == 0U) ? xty0 : xty1;
            for (int i = 0; i < k; ++i) {
                xrow[static_cast<Sz>(i)] = quads[idx].cv[active_cols[static_cast<Sz>(i)]] *
                    col_inv_std[static_cast<Sz>(i)];
            }
            for (int i = 0; i < k; ++i) {
                const double xi = xrow[static_cast<Sz>(i)];
                for (int j = 0; j < k; ++j) {
                    ax[static_cast<Sz>(i) * ks + static_cast<Sz>(j)] +=
                        xi * xrow[static_cast<Sz>(j)];
                }
                for (int r = 0; r < 4; ++r) {
                    ay[static_cast<Sz>(i) * 4U + static_cast<Sz>(r)] +=
                        xi * (quads[idx].p[r] - y_mean[r]);
                }
            }
        }
        for (const double alpha : kAlphas) {
            std::vector<double> a0 = xtx0;
            std::vector<double> b0 = xty0;
            std::vector<double> a1 = xtx1;
            std::vector<double> b1 = xty1;
            for (int i = 0; i < k; ++i) {
                a0[static_cast<Sz>(i) * ks + static_cast<Sz>(i)] += alpha * 0.5;
                a1[static_cast<Sz>(i) * ks + static_cast<Sz>(i)] += alpha * 0.5;
            }
            if (!solve_spd_4rhs(k, a0, b0) || !solve_spd_4rhs(k, a1, b1)) {
                continue;
            }
            double sse = 0.0;
            for (Sz t = 0U; t < n_tr; ++t) {
                const Sz idx = train_idx[t];
                const auto& b = ((t & 1U) == 0U) ? b1 : b0;
                double pred_pl = 0.0;
                for (int i = 0; i < k; ++i) {
                    const double xi = quads[idx].cv[active_cols[static_cast<Sz>(i)]] *
                        col_inv_std[static_cast<Sz>(i)];
                    for (int r = 0; r < 4; ++r) {
                        pred_pl +=
                            kPlRawW[r] * xi * b[static_cast<Sz>(i) * 4U + static_cast<Sz>(r)];
                    }
                }
                double obs_pl = 0.0;
                for (int r = 0; r < 4; ++r) {
                    obs_pl += kPlRawW[r] * (quads[idx].p[r] - y_mean[r]);
                }
                const double err = obs_pl - pred_pl;
                sse += err * err;
            }
            if (sse < best_loss) {
                best_loss = sse;
                best_alpha = alpha;
            }
        }
    }

    std::vector<double> a_final = xtx;
    beta_kx4 = xty;
    for (int i = 0; i < k; ++i) {
        a_final[static_cast<Sz>(i) * ks + static_cast<Sz>(i)] += best_alpha;
    }
    if (!solve_spd_4rhs(k, a_final, beta_kx4)) {
        beta_kx4.clear();
    }
}

}  // namespace

EvalMetricsBlock summarize_eval_quads(
    const std::vector<QuadEvalRecord>& quads,
    double uma_lambda,
    bool use_aivat,
    std::vector<std::array<double, 4>>* adjusted_quad_rates_out
) {
    EvalMetricsBlock out{};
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

    // Zero-Bias Audit across all 20 AIVAT channels (always computed when use_aivat is true).
    if (use_aivat && nq >= 4U) {
        const auto dn = static_cast<double>(nq);
        for (int c = 0; c < kC; ++c) {
            double s = 0.0;
            for (const auto& q : quads) {
                s += q.cv[c];
            }
            const double m = s / dn;
            double v = 0.0;
            for (const auto& q : quads) {
                const double d = q.cv[c] - m;
                v += d * d;
            }
            const double se = std::sqrt(v / ((dn - 1.0) * dn));
            if (se > 1.0e-9) {
                ++out.aivat_active_channels;
                const double z = m / se;
                out.aivat_channel_z[c] = z;
                const double az = std::abs(z);
                if (az > out.aivat_max_abs_z) {
                    out.aivat_max_abs_z = az;
                    out.aivat_worst_channel = c;
                }
            }
        }
    }

    // Require at least 64 independent quads per direction (32 per cross-fit fold for <=20 ridge
    // channels) so small-N ridge AIVAT never overfits and inflates variance; below 64 use raw.
    constexpr Sz kAivatMinQuadsPerDir = 64U;
    if (!use_aivat || nq < kAivatMinQuadsPerDir || out.aivat_active_channels == 0) {
        if (adjusted_quad_rates_out != nullptr) {
            *adjusted_quad_rates_out = std::move(raw_rates);
        }
        return out;
    }

    // 2-fold odd/even cross-fitted simplex-preserving ridge AIVAT
    std::vector<Sz> even_idx;
    std::vector<Sz> odd_idx;
    even_idx.reserve((nq + 1U) / 2U);
    odd_idx.reserve(nq / 2U);
    for (Sz i = 0U; i < nq; ++i) {
        if ((i & 1U) == 0U) {
            even_idx.push_back(i);
        } else {
            odd_idx.push_back(i);
        }
    }

    std::vector<int> cols_e;
    std::vector<int> cols_o;
    std::vector<double> invs_e;
    std::vector<double> invs_o;
    std::vector<double> beta_e;
    std::vector<double> beta_o;
    fit_fold_ridge(quads, even_idx, cols_e, invs_e, beta_e);
    fit_fold_ridge(quads, odd_idx, cols_o, invs_o, beta_o);
    if (beta_e.empty() || beta_o.empty()) {
        if (adjusted_quad_rates_out != nullptr) {
            *adjusted_quad_rates_out = std::move(raw_rates);
        }
        return out;
    }

    std::vector<std::array<double, 4>> adj_rates = raw_rates;
    for (Sz i = 0U; i < nq; ++i) {
        const bool is_even = ((i & 1U) == 0U);
        // Apply opposite fold's beta strictly out-of-fold!
        const auto& cols = is_even ? cols_o : cols_e;
        const auto& invs = is_even ? invs_o : invs_e;
        const auto& beta = is_even ? beta_o : beta_e;
        const Sz k = cols.size();
        for (Sz j = 0U; j < k; ++j) {
            const double xj = quads[i].cv[cols[j]] * invs[j];
            for (int r = 0; r < 4; ++r) {
                adj_rates[i][static_cast<Sz>(r)] -= xj * beta[j * 4U + static_cast<Sz>(r)];
            }
        }
    }

    EvalMetricsBlock adj{};
    compute_metrics_from_rates(adj_rates, mean_score, uma_lambda, adj);
    adj.aivat_applied = true;
    adj.aivat_active_channels = out.aivat_active_channels;
    adj.aivat_worst_channel = out.aivat_worst_channel;
    adj.aivat_max_abs_z = out.aivat_max_abs_z;
    for (int c = 0; c < kC; ++c) {
        adj.aivat_channel_z[c] = out.aivat_channel_z[c];
    }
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

    if (adjusted_quad_rates_out != nullptr) {
        *adjusted_quad_rates_out = std::move(adj_rates);
    }
    return adj;
}

EvalMetricsBlock combine_bidirectional_quads(
    const std::vector<QuadEvalRecord>& quads_1v3,
    const std::vector<QuadEvalRecord>& quads_3v1_opp,
    double uma_lambda,
    bool use_aivat,
    EvalMetricsBlock* out_1v3,
    EvalMetricsBlock* out_3v1_opp,
    std::vector<std::array<double, 4>>* adjusted_net_rates_out,
    std::vector<std::array<double, 4>>* raw_net_rates_out
) {
    std::vector<std::array<double, 4>> adj_1v3;
    std::vector<std::array<double, 4>> adj_3v1;
    const EvalMetricsBlock s1 = summarize_eval_quads(quads_1v3, uma_lambda, use_aivat, &adj_1v3);
    const EvalMetricsBlock s3 =
        summarize_eval_quads(quads_3v1_opp, uma_lambda, use_aivat, &adj_3v1);
    if (out_1v3 != nullptr) {
        *out_1v3 = s1;
    }
    if (out_3v1_opp != nullptr) {
        *out_3v1_opp = s3;
    }

    const Sz nq = std::min(adj_1v3.size(), adj_3v1.size());
    std::vector<std::array<double, 4>> raw_sym(nq);
    std::vector<std::array<double, 4>> adj_sym(nq);
    double score_sym_sum = 0.0;
    for (Sz i = 0U; i < nq; ++i) {
        for (int r = 0; r < 4; ++r) {
            raw_sym[i][static_cast<Sz>(r)] =
                0.25 + 0.5 * (quads_1v3[i].p[r] - quads_3v1_opp[i].p[r]);
            adj_sym[i][static_cast<Sz>(r)] =
                0.25 + 0.5 * (adj_1v3[i][static_cast<Sz>(r)] - adj_3v1[i][static_cast<Sz>(r)]);
        }
        score_sym_sum += 25000.0 + 0.5 * (quads_1v3[i].mean_score - quads_3v1_opp[i].mean_score);
    }
    const double mean_score = (nq > 0U) ? (score_sym_sum / static_cast<double>(nq)) : 25000.0;

    EvalMetricsBlock raw_net{};
    compute_metrics_from_rates(raw_sym, mean_score, uma_lambda, raw_net);
    EvalMetricsBlock net{};
    compute_metrics_from_rates(adj_sym, mean_score, uma_lambda, net);
    if (adjusted_net_rates_out != nullptr) {
        *adjusted_net_rates_out = std::move(adj_sym);
    }
    if (raw_net_rates_out != nullptr) {
        *raw_net_rates_out = std::move(raw_sym);
    }
    // Total physical games played across both 1v3 and 3v1 directions
    net.quads_completed = s1.quads_completed + s3.quads_completed;
    net.games_completed = s1.games_completed + s3.games_completed;
    net.aivat_applied = s1.aivat_applied || s3.aivat_applied;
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
    return net;
}

}  // namespace hydra3::v72
