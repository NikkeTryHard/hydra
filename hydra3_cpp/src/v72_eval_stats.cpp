#include "hydra3/v72/v72_eval_stats.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <numbers>
#include <numeric>
#include <print>
#include <vector>

namespace hydra3::v72 {
namespace {

using Sz = std::size_t;
constexpr int kC = mahcu::kAivatChannels;
constexpr double kZ95 = 1.9599639845400542;
constexpr double kHotellingBiasFailP = 1.0e-4;
constexpr double kPlNormW[4] = {1.0, 0.6, 0.0, -1.2};
constexpr double kPlRawW[4] = {0.75, 5.0 / 12.0, -1.0 / 12.0, -13.0 / 12.0};
constexpr double kMrW[4] = {1.0, 2.0, 3.0, 4.0};
constexpr double kPt7dW[4] = {90.0, 45.0, 0.0, -135.0};
constexpr double kPt9dW[4] = {90.0, 45.0, 0.0, -165.0};

double dot4_arr(const double w[4], const double p[4]) noexcept {
    return w[0] * p[0] + w[1] * p[1] + w[2] * p[2] + w[3] * p[3];
}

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

// Regularized incomplete beta function I_x(a, b) via modified Lentz continued fraction.
// Exact to < 1e-11 across all a > 0, b > 0, x in [0, 1]; powers both exact Student-t and F p-values.
double betacf(double a, double b, double x) noexcept {
    constexpr double kTiny = 1.0e-30;
    const double qab = a + b;
    const double qap = a + 1.0;
    const double qam = a - 1.0;
    double c = 1.0;
    double d = 1.0 - qab * x / qap;
    if (std::abs(d) < kTiny) {
        d = kTiny;
    }
    d = 1.0 / d;
    double h = d;
    for (int m = 1; m <= 200; ++m) {
        const auto dm = static_cast<double>(m);
        const double m2 = 2.0 * dm;
        double aa = dm * (b - dm) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if (std::abs(d) < kTiny) {
            d = kTiny;
        }
        c = 1.0 + aa / c;
        if (std::abs(c) < kTiny) {
            c = kTiny;
        }
        d = 1.0 / d;
        h *= d * c;
        aa = -(a + dm) * (qab + dm) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if (std::abs(d) < kTiny) {
            d = kTiny;
        }
        c = 1.0 + aa / c;
        if (std::abs(c) < kTiny) {
            c = kTiny;
        }
        d = 1.0 / d;
        const double del = d * c;
        h *= del;
        if (std::abs(del - 1.0) < 3.0e-12) {
            break;
        }
    }
    return h;
}

double reg_incomplete_beta(double x, double a, double b) noexcept {
    if (x <= 0.0) {
        return 0.0;
    }
    if (x >= 1.0) {
        return 1.0;
    }
    const double log_bt = std::lgamma(a + b) - std::lgamma(a) - std::lgamma(b) + a * std::log(x) +
        b * std::log(1.0 - x);
    const double bt = std::exp(log_bt);
    double val = 0.0;
    if (x < (a + 1.0) / (a + b + 2.0)) {
        val = bt * betacf(a, b, x) / a;
    } else {
        val = 1.0 - bt * betacf(b, a, 1.0 - x) / b;
    }
    return std::clamp(val, 0.0, 1.0);
}

double student_t_two_sided_tail(double t, double df) noexcept {
    if (t <= 0.0) {
        return 1.0;
    }
    const double x = df / (df + t * t);
    return reg_incomplete_beta(x, 0.5 * df, 0.5);
}

double student_t_pdf(double t, double df) noexcept {
    const double log_c = std::lgamma(0.5 * (df + 1.0)) - std::lgamma(0.5 * df) -
        0.5 * std::log(df * std::numbers::pi);
    return std::exp(log_c - 0.5 * (df + 1.0) * std::log1p((t * t) / df));
}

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

// In-place Cholesky factorization A = L L^T (lower triangle overwritten with L).
bool cholesky_factor(int k, std::vector<double>& a) noexcept {
    const auto ks = static_cast<Sz>(k);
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
    return true;
}

// Solve (L L^T) X = RHS in place, where RHS is row-major [k, nrhs].
void cholesky_solve(
    int k,
    const std::vector<double>& l,
    int nrhs,
    std::vector<double>& rhs
) noexcept {
    const auto ks = static_cast<Sz>(k);
    const auto nc = static_cast<Sz>(nrhs);
    for (int col = 0; col < nrhs; ++col) {
        const auto c = static_cast<Sz>(col);
        for (int i = 0; i < k; ++i) {
            double s = rhs[static_cast<Sz>(i) * nc + c];
            for (int t = 0; t < i; ++t) {
                s -= l[static_cast<Sz>(i) * ks + static_cast<Sz>(t)] *
                    rhs[static_cast<Sz>(t) * nc + c];
            }
            rhs[static_cast<Sz>(i) * nc + c] = s / l[static_cast<Sz>(i) * ks + static_cast<Sz>(i)];
        }
        for (int i = k - 1; i >= 0; --i) {
            double s = rhs[static_cast<Sz>(i) * nc + c];
            for (int t = i + 1; t < k; ++t) {
                s -= l[static_cast<Sz>(t) * ks + static_cast<Sz>(i)] *
                    rhs[static_cast<Sz>(t) * nc + c];
            }
            rhs[static_cast<Sz>(i) * nc + c] = s / l[static_cast<Sz>(i) * ks + static_cast<Sz>(i)];
        }
    }
}

bool solve_spd(int k, std::vector<double>& a, int nrhs, std::vector<double>& rhs) noexcept {
    if (!cholesky_factor(k, a)) {
        return false;
    }
    cholesky_solve(k, a, nrhs, rhs);
    return true;
}

// Fit zero-intercept simplex-preserving ridge on training fold indices.
// Because Y_c = Y - mean(Y) sums to 0 across the 4 ranks for every row and lambda is shared
// across all 4 ranks, sum_{r=0..3} beta[j][r] == 0 identically (machine precision).
// Crucially, X is NOT mean-shifted on the held-out fold, preserving exact E[X_test] = 0!
// Lambda is chosen strictly inside train_idx via exact Sherman-Morrison Leave-One-Out PRESS
// over a dimensionless trace-scaled grid (including zero-weight null fallback on pure noise).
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

    const auto dn_tr = static_cast<double>(n_tr);
    const double inv_n = 1.0 / dn_tr;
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
    const auto ks = static_cast<Sz>(k);
    std::vector<double> xtx(ks * ks, 0.0);
    std::vector<double> xty(ks * 4U, 0.0);
    std::vector<double> x_mat(n_tr * ks, 0.0);
    std::vector<double> y_pl(n_tr, 0.0);
    double sse_null = 0.0;
    for (Sz t = 0U; t < n_tr; ++t) {
        const Sz idx = train_idx[t];
        double* xrow = x_mat.data() + t * ks;
        for (int i = 0; i < k; ++i) {
            xrow[i] =
                quads[idx].cv[active_cols[static_cast<Sz>(i)]] * col_inv_std[static_cast<Sz>(i)];
        }
        double yc[4];
        for (int r = 0; r < 4; ++r) {
            yc[r] = quads[idx].p[r] - y_mean[r];
        }
        const double y_i = dot4_arr(kPlRawW, yc);
        y_pl[t] = y_i;
        sse_null += y_i * y_i;
        for (int i = 0; i < k; ++i) {
            const double xi = xrow[i];
            for (int j = 0; j <= i; ++j) {
                xtx[static_cast<Sz>(i) * ks + static_cast<Sz>(j)] += xi * xrow[j];
            }
            for (int r = 0; r < 4; ++r) {
                xty[static_cast<Sz>(i) * 4U + static_cast<Sz>(r)] += xi * yc[r];
            }
        }
    }
    for (int i = 0; i < k; ++i) {
        for (int j = i + 1; j < k; ++j) {
            xtx[static_cast<Sz>(i) * ks + static_cast<Sz>(j)] =
                xtx[static_cast<Sz>(j) * ks + static_cast<Sz>(i)];
        }
    }

    // Exact Sherman-Morrison Leave-One-Out PRESS over trace-scaled ridge grid (zero leakage!).
    // Diagonal of X^T X equals n_tr for every RMS-normalized column, so lambda = gamma * n_tr.
    static constexpr double kGammas[10] =
        {0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0};
    double best_lambda = -1.0;
    double best_press = sse_null;
    std::vector<double> a_work(ks * ks);
    std::vector<double> inv_a(ks * ks);
    std::vector<double> b_work(ks * 4U);
    std::vector<double> b_pl(ks);

    for (const double gamma : kGammas) {
        const double lambda = gamma * dn_tr;
        a_work = xtx;
        for (int i = 0; i < k; ++i) {
            a_work[static_cast<Sz>(i) * ks + static_cast<Sz>(i)] += lambda;
        }
        if (!cholesky_factor(k, a_work)) {
            continue;
        }
        b_work = xty;
        cholesky_solve(k, a_work, 4, b_work);
        for (int i = 0; i < k; ++i) {
            b_pl[static_cast<Sz>(i)] = dot4_arr(kPlRawW, b_work.data() + static_cast<Sz>(i) * 4U);
        }
        std::ranges::fill(inv_a, 0.0);
        for (int i = 0; i < k; ++i) {
            inv_a[static_cast<Sz>(i) * ks + static_cast<Sz>(i)] = 1.0;
        }
        cholesky_solve(k, a_work, k, inv_a);

        double press = 0.0;
        bool valid = true;
        for (Sz t = 0U; t < n_tr; ++t) {
            const double* xrow = x_mat.data() + t * ks;
            double pred = 0.0;
            double hii = 0.0;
            for (int i = 0; i < k; ++i) {
                const double xi = xrow[i];
                pred += xi * b_pl[static_cast<Sz>(i)];
                double row_h = 0.0;
                const double* inv_row = inv_a.data() + static_cast<Sz>(i) * ks;
                for (int j = 0; j < k; ++j) {
                    row_h += inv_row[j] * xrow[j];
                }
                hii += xi * row_h;
            }
            const double denom = 1.0 - hii;
            if (denom <= 1.0e-3) {
                valid = false;
                break;
            }
            const double loo_err = (y_pl[t] - pred) / denom;
            press += loo_err * loo_err;
        }
        if (valid && press < best_press) {
            best_press = press;
            best_lambda = lambda;
        }
    }

    if (best_lambda < 0.0) {
        // Pure-noise regime: zero beta guarantees zero variance inflation and exact zero bias.
        beta_kx4.assign(ks * 4U, 0.0);
        return;
    }

    a_work = xtx;
    beta_kx4 = xty;
    for (int i = 0; i < k; ++i) {
        a_work[static_cast<Sz>(i) * ks + static_cast<Sz>(i)] += best_lambda;
    }
    if (!solve_spd(k, a_work, 4, beta_kx4)) {
        beta_kx4.clear();
    }
}

void compute_zero_bias_diagnostics(
    const std::vector<QuadEvalRecord>& quads,
    EvalMetricsBlock& out
) {
    const Sz nq = quads.size();
    if (nq < 4U) {
        return;
    }
    const auto dn = static_cast<double>(nq);
    std::vector<int> act_cols;
    std::vector<double> means;
    std::vector<double> stds;
    act_cols.reserve(static_cast<Sz>(kC));
    means.reserve(static_cast<Sz>(kC));
    stds.reserve(static_cast<Sz>(kC));

    for (int c = 0; c < kC; ++c) {
        const double s = std::accumulate(
            quads.begin(),
            quads.end(),
            0.0,
            [c](double acc, const QuadEvalRecord& q) {
                return acc + q.cv[c];
            }
        );
        const double m = s / dn;
        double ss = 0.0;
        for (const auto& q : quads) {
            const double d = q.cv[c] - m;
            ss += d * d;
        }
        const double sd = std::sqrt(ss / (dn - 1.0));
        const double se = sd / std::sqrt(dn);
        // Require sd > 1e-5 so analytically-zero FP32 cancellation dust (~1e-7 on greedy 4-seat
        // identical mirrors where sum_{hero} E[rank] == 10.0 identically) is never treated as a
        // statistical signal with exploded mean/SE.
        if (sd > 1.0e-5 && se > 1.0e-7) {
            ++out.aivat_active_channels;
            const double z = m / se;
            out.aivat_channel_z[c] = z;
            const double az = std::abs(z);
            if (az > out.aivat_max_abs_z) {
                out.aivat_max_abs_z = az;
                out.aivat_worst_channel = c;
            }
            act_cols.push_back(c);
            means.push_back(m);
            stds.push_back(sd);
        }
    }

    // Scale-invariant Hotelling T^2 omnibus zero-mean test on standardized active channels.
    // Diagonal regularization (1e-4 on unit-diagonal correlation matrix) prevents singular
    // explosions on collinear ura/tsumo sub-channels while staying conservative against false trips.
    const int p = static_cast<int>(act_cols.size());
    if (p > 0 && static_cast<int>(nq) >= p + 2) {
        const auto ps = static_cast<Sz>(p);
        std::vector<double> corr(ps * ps, 0.0);
        std::vector<double> inv_sd(ps);
        for (int a = 0; a < p; ++a) {
            inv_sd[static_cast<Sz>(a)] = 1.0 / stds[static_cast<Sz>(a)];
        }
        std::vector<double> zrow(ps);
        for (const auto& q : quads) {
            for (int a = 0; a < p; ++a) {
                const auto sa = static_cast<Sz>(a);
                zrow[sa] = (q.cv[act_cols[sa]] - means[sa]) * inv_sd[sa];
            }
            for (int a = 0; a < p; ++a) {
                const double za = zrow[static_cast<Sz>(a)];
                for (int b = 0; b <= a; ++b) {
                    corr[static_cast<Sz>(a) * ps + static_cast<Sz>(b)] +=
                        za * zrow[static_cast<Sz>(b)];
                }
            }
        }
        const double inv_df = 1.0 / (dn - 1.0);
        for (int a = 0; a < p; ++a) {
            for (int b = 0; b <= a; ++b) {
                const double val = corr[static_cast<Sz>(a) * ps + static_cast<Sz>(b)] * inv_df;
                corr[static_cast<Sz>(a) * ps + static_cast<Sz>(b)] = val;
                corr[static_cast<Sz>(b) * ps + static_cast<Sz>(a)] = val;
            }
            corr[static_cast<Sz>(a) * ps + static_cast<Sz>(a)] += 1.0e-4;
        }
        std::vector<double> v(ps);
        for (int a = 0; a < p; ++a) {
            v[static_cast<Sz>(a)] = means[static_cast<Sz>(a)] * inv_sd[static_cast<Sz>(a)];
        }
        std::vector<double> w = v;
        if (solve_spd(p, corr, 1, w)) {
            double quad_v = 0.0;
            for (int a = 0; a < p; ++a) {
                quad_v += v[static_cast<Sz>(a)] * w[static_cast<Sz>(a)];
            }
            const double t2 = std::max(0.0, dn * quad_v);
            out.aivat_hotelling_t2 = t2;
            const auto d1 = static_cast<double>(p);
            const double d2 = dn - d1;
            const double f_stat = (d2 / (d1 * (dn - 1.0))) * t2;
            if (f_stat > 0.0) {
                out.aivat_hotelling_p =
                    reg_incomplete_beta(d2 / (d2 + d1 * f_stat), 0.5 * d2, 0.5 * d1);
            } else {
                out.aivat_hotelling_p = 1.0;
            }
        }
    }
}

void compute_pl_delta_stats(
    const std::vector<std::array<double, 4>>& adj_rates,
    const std::vector<std::array<double, 4>>& raw_rates,
    double& mean_out,
    double& var_mean_out
) noexcept {
    mean_out = 0.0;
    var_mean_out = 0.0;
    const Sz nq = std::min(adj_rates.size(), raw_rates.size());
    if (nq == 0U) {
        return;
    }
    const auto dn = static_cast<double>(nq);
    std::vector<double> delta(nq);
    double sum = 0.0;
    for (Sz i = 0U; i < nq; ++i) {
        delta[i] = dot4_arr(kPlRawW, adj_rates[i].data()) - dot4_arr(kPlRawW, raw_rates[i].data());
        sum += delta[i];
    }
    mean_out = sum / dn;
    if (nq > 1U) {
        double ss = 0.0;
        for (Sz i = 0U; i < nq; ++i) {
            const double d = delta[i] - mean_out;
            ss += d * d;
        }
        var_mean_out = ss / ((dn - 1.0) * dn);
    }
}

}  // namespace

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
    for (int f = 0; f < k_folds; ++f) {
        const auto f_sz = static_cast<Sz>(f);
        train_idx.clear();
        for (Sz i = 0U; i < nq; ++i) {
            if ((i % kf_sz) != f_sz) {
                train_idx.push_back(i);
            }
        }
        fit_fold_ridge(quads, train_idx, cols, invs, beta);
        if (beta.empty()) {
            if (adjusted_quad_rates_out != nullptr) {
                *adjusted_quad_rates_out = std::move(raw_rates);
            }
            return out;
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
    std::vector<std::array<double, 4>>* raw_net_rates_out,
    bool indep_directions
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

    if (adjusted_net_rates_out != nullptr) {
        *adjusted_net_rates_out = std::move(adj_sym);
    }
    if (raw_net_rates_out != nullptr) {
        *raw_net_rates_out = std::move(raw_sym);
    }
    return net;
}

}  // namespace hydra3::v72
