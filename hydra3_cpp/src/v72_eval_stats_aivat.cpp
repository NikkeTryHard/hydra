#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <numeric>
#include <vector>

#include "hydra3/v72/v72_eval.hpp"
#include "v72_eval_stats_internal.hpp"

namespace hydra3::v72::eval_stats_detail {
namespace {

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

}  // namespace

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

// Fit zero-intercept simplex-preserving ridge on training fold indices.
// Because Y_c = Y - mean(Y) sums to 0 across the 4 ranks for every row and lambda is shared
// across all 4 ranks, sum_{r=0..3} beta[j][r] == 0 identically (machine precision).
// Crucially, X is NOT mean-shifted on the held-out fold, preserving exact E[X_test] = 0!
// Lambda is chosen strictly inside train_idx via exact Sherman-Morrison Leave-One-Out PRESS
// over a dimensionless trace-scaled grid (including zero-weight null fallback on pure noise).
double fit_fold_ridge_with_lambda(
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
        return -1.0;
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
        return -1.0;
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
        return -1.0;
    }

    a_work = xtx;
    beta_kx4 = xty;
    for (int i = 0; i < k; ++i) {
        a_work[static_cast<Sz>(i) * ks + static_cast<Sz>(i)] += best_lambda;
    }
    if (!solve_spd(k, a_work, 4, beta_kx4)) {
        beta_kx4.clear();
        return -1.0;
    }
    return best_lambda;
}

void fit_fold_ridge(
    const std::vector<QuadEvalRecord>& quads,
    const std::vector<Sz>& train_idx,
    std::vector<int>& active_cols,
    std::vector<double>& col_inv_std,
    std::vector<double>& beta_kx4
) {
    (void)fit_fold_ridge_with_lambda(quads, train_idx, active_cols, col_inv_std, beta_kx4);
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

}  // namespace hydra3::v72::eval_stats_detail
