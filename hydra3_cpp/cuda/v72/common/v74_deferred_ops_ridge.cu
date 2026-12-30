#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "hydra3/v72/v72_rng.hpp"
#include "hydra3/v72/v74_deferred_ops.hpp"

namespace hydra3::v72 {
namespace {
using Sz = std::size_t;
using U32 = std::uint32_t;
using U64 = std::uint64_t;

int solve_corr_ridge_fp64(
    const double* g_mat,
    const double* b_vec,
    double count,
    int dim,
    const Vr3AivatOosRidgeArgs& a,
    double min_cnt,
    double* w_out
) {
    std::fill_n(w_out, dim, 0.0);
    if (!std::isfinite(count) || count < min_cnt) {
        return 0;
    }
    int act[kV74MaxRidgeChannels]{};
    double diag_s[kV74MaxRidgeChannels]{};
    int m = 0;
    const Sz ds = static_cast<Sz>(dim);
    for (int f = 0; f < dim; ++f) {
        const double aff = g_mat[static_cast<Sz>(f) * ds + static_cast<Sz>(f)];
        if (std::isfinite(aff) && aff > 1.0e-12) {
            act[m] = f;
            diag_s[m] = std::sqrt(aff);
            ++m;
        }
    }
    if (m == 0) {
        return 0;
    }
    const Sz ms = static_cast<Sz>(m);
    std::vector<double> r_mat(ms * ms, 0.0);
    std::vector<double> l_mat(ms * ms, 0.0);
    std::vector<double> bn(ms, 0.0);
    const double base_ridge = std::max(a.corr_ridge, 1.0e-9);
    for (int i = 0; i < m; ++i) {
        const Sz fi = static_cast<Sz>(act[i]);
        bn[static_cast<Sz>(i)] = std::isfinite(b_vec[fi]) ? (b_vec[fi] / diag_s[i]) : 0.0;
        for (int j = 0; j < m; ++j) {
            const Sz fj = static_cast<Sz>(act[j]);
            const double aij = g_mat[fi * ds + fj];
            const double aji = g_mat[fj * ds + fi];
            const double sym =
                0.5 * ((std::isfinite(aij) ? aij : 0.0) + (std::isfinite(aji) ? aji : 0.0));
            r_mat[static_cast<Sz>(i) * ms + static_cast<Sz>(j)] =
                (i == j) ? (1.0 + base_ridge) : (sym / (diag_s[i] * diag_s[j]));
        }
    }
    bool chol_ok = false;
    for (int attempt = 0; attempt < 3 && !chol_ok; ++attempt) {
        if (attempt > 0) {
            const double bump = (attempt == 1) ? 1.0e-2 : 1.0e-1;
            for (int i = 0; i < m; ++i) {
                r_mat[static_cast<Sz>(i) * ms + static_cast<Sz>(i)] += bump;
            }
        }
        chol_ok = true;
        for (int i = 0; i < m && chol_ok; ++i) {
            for (int j = 0; j <= i; ++j) {
                double s = r_mat[static_cast<Sz>(i) * ms + static_cast<Sz>(j)];
                for (int k = 0; k < j; ++k) {
                    s -= l_mat[static_cast<Sz>(i) * ms + static_cast<Sz>(k)] *
                        l_mat[static_cast<Sz>(j) * ms + static_cast<Sz>(k)];
                }
                if (i == j) {
                    if (!(s > 1.0e-15) || !std::isfinite(s)) {
                        chol_ok = false;
                        break;
                    }
                    l_mat[static_cast<Sz>(i) * ms + static_cast<Sz>(j)] = std::sqrt(s);
                } else {
                    l_mat[static_cast<Sz>(i) * ms + static_cast<Sz>(j)] =
                        s / l_mat[static_cast<Sz>(j) * ms + static_cast<Sz>(j)];
                }
            }
        }
    }
    if (!chol_ok) {
        return 0;
    }
    std::vector<double> z(ms, 0.0);
    std::vector<double> y(ms, 0.0);
    for (int i = 0; i < m; ++i) {
        double s = bn[static_cast<Sz>(i)];
        for (int k = 0; k < i; ++k) {
            s -= l_mat[static_cast<Sz>(i) * ms + static_cast<Sz>(k)] * z[static_cast<Sz>(k)];
        }
        z[static_cast<Sz>(i)] = s / l_mat[static_cast<Sz>(i) * ms + static_cast<Sz>(i)];
    }
    for (int i = m - 1; i >= 0; --i) {
        double s = z[static_cast<Sz>(i)];
        for (int k = i + 1; k < m; ++k) {
            s -= l_mat[static_cast<Sz>(k) * ms + static_cast<Sz>(i)] * y[static_cast<Sz>(k)];
        }
        y[static_cast<Sz>(i)] = s / l_mat[static_cast<Sz>(i) * ms + static_cast<Sz>(i)];
    }
    const double cap = static_cast<double>(a.max_abs_w > 0.0F ? a.max_abs_w : 4.0F);
    for (int i = 0; i < m; ++i) {
        const int col = act[i];
        double wi = y[static_cast<Sz>(i)] / diag_s[i];
        if (!std::isfinite(wi)) {
            wi = 0.0;
        } else if (a.opp_col_begin >= 0 && col >= a.opp_col_begin && col < a.opp_col_end) {
            wi = std::clamp(wi, 0.0, 1.0);
        } else {
            wi = std::clamp(wi, -cap, cap);
        }
        w_out[col] = wi;
    }
    return m;
}

void eval_oos_fold_cov_var(
    const double* w,
    const double* g_k,
    const double* b_k,
    double n_k,
    const double* x_sum_k,
    const double* y_sum_k,
    int dim,
    double& cov_acc,
    double& var_acc
) {
    if (!std::isfinite(n_k) || n_k <= 1.0e-9) {
        return;
    }
    const Sz ds = static_cast<Sz>(dim);
    double w_dot_b = 0.0;
    double w_g_w = 0.0;
    for (int i = 0; i < dim; ++i) {
        const double wi = w[i];
        if (wi == 0.0) {
            continue;
        }
        w_dot_b += wi * b_k[i];
        double rv = 0.0;
        const double* row = g_k + static_cast<Sz>(i) * ds;
        for (int j = 0; j < dim; ++j) {
            rv += row[j] * w[j];
        }
        w_g_w += wi * rv;
    }
    double cov_k = -w_dot_b;
    double var_k = w_g_w;
    if (x_sum_k != nullptr && y_sum_k != nullptr) {
        double wx = 0.0;
        for (int i = 0; i < dim; ++i) {
            wx += w[i] * x_sum_k[i];
        }
        const double mc = wx / n_k;
        const double my = (*y_sum_k) / n_k;
        cov_k -= n_k * my * mc;
        var_k -= n_k * mc * mc;
    }
    if (std::isfinite(cov_k) && std::isfinite(var_k)) {
        cov_acc += cov_k;
        var_acc += std::max(0.0, var_k);
    }
}

void build_sample_fold_grams(
    const Vr3AivatOosRidgeArgs& a,
    int k_folds,
    std::vector<double>& xtx,
    std::vector<double>& xty,
    std::vector<double>& cnt,
    std::vector<double>& x_sum,
    std::vector<double>& y_sum
) {
    const Sz ds = static_cast<Sz>(a.num_channels);
    const Sz cc = ds * ds;
    const Sz ks = static_cast<Sz>(k_folds);
    const Sz ns = static_cast<Sz>(a.num_samples);
    xtx.assign(ks * cc, 0.0);
    xty.assign(ks * ds, 0.0);
    cnt.assign(ks, 0.0);
    x_sum.assign(ks * ds, 0.0);
    y_sum.assign(ks, 0.0);
    for (Sz n = 0U; n < ns; ++n) {
        const double w =
            (a.sample_weights != nullptr) ? static_cast<double>(a.sample_weights[n]) : 1.0;
        const double yv = static_cast<double>(a.samples_y[n]);
        if (!std::isfinite(w) || !(w > 0.0) || !std::isfinite(yv)) {
            continue;
        }
        const float* xrow = a.samples_x + n * ds;
        bool ok = true;
        for (int i = 0; i < a.num_channels; ++i) {
            if (!std::isfinite(xrow[i])) {
                ok = false;
                break;
            }
        }
        if (!ok) {
            continue;
        }
        const Sz f = (n * ks) / ns;
        double* gk = xtx.data() + f * cc;
        double* bk = xty.data() + f * ds;
        double* xsk = x_sum.data() + f * ds;
        cnt[f] += w;
        y_sum[f] += w * yv;
        for (int i = 0; i < a.num_channels; ++i) {
            const double wxi = w * static_cast<double>(xrow[i]);
            xsk[i] += wxi;
            bk[i] += wxi * (-yv);
            double* row = gk + static_cast<Sz>(i) * ds;
            for (int j = 0; j < a.num_channels; ++j) {
                row[j] += wxi * static_cast<double>(xrow[j]);
            }
        }
    }
}

}  // namespace

Vr3AivatOosRidgeResult solve_v74_aivat_oos_ridge_host(const Vr3AivatOosRidgeArgs& a) {
    Vr3AivatOosRidgeResult res{};
    const int dim = a.num_channels;
    if (dim <= 0 || dim > kV74MaxRidgeChannels) {
        return res;
    }
    if (a.w_out != nullptr) {
        std::fill_n(a.w_out, dim, 0.0F);
    }
    if (a.w_raw_out != nullptr) {
        std::fill_n(a.w_raw_out, dim, 0.0F);
    }

    const Sz ds = static_cast<Sz>(dim);
    const Sz cc = ds * ds;
    int k_folds = 0;
    std::vector<double> o_xtx;
    std::vector<double> o_xty;
    std::vector<double> o_cnt;
    std::vector<double> o_xs;
    std::vector<double> o_ys;
    const double* f_xtx = a.fold_xtx;
    const double* f_xty = a.fold_xty;
    const double* f_cnt = a.fold_cnt;
    const double* f_xs = a.fold_x_sum;
    const double* f_ys = a.fold_y_sum;

    if (a.num_samples > 0 && a.samples_x != nullptr && a.samples_y != nullptr) {
        k_folds = std::max(1, std::min(a.num_folds > 0 ? a.num_folds : 4, a.num_samples));
        build_sample_fold_grams(a, k_folds, o_xtx, o_xty, o_cnt, o_xs, o_ys);
        f_xtx = o_xtx.data();
        f_xty = o_xty.data();
        f_cnt = o_cnt.data();
        f_xs = o_xs.data();
        f_ys = o_ys.data();
    } else if (f_xtx != nullptr && f_xty != nullptr && f_cnt != nullptr && a.num_folds >= 1) {
        k_folds = a.num_folds;
    } else {
        return res;
    }

    std::vector<double> g_tot(cc, 0.0);
    std::vector<double> b_tot(ds, 0.0);
    double n_tot = 0.0;
    for (int f = 0; f < k_folds; ++f) {
        const Sz fs = static_cast<Sz>(f);
        if (!std::isfinite(f_cnt[fs]) || f_cnt[fs] < 0.0) {
            continue;
        }
        n_tot += f_cnt[fs];
        for (Sz p = 0U; p < cc; ++p) {
            g_tot[p] += f_xtx[fs * cc + p];
        }
        for (Sz c = 0U; c < ds; ++c) {
            b_tot[c] += f_xty[fs * ds + c];
        }
    }

    std::vector<double> w_full(ds, 0.0);
    const double min_cnt = std::max(a.min_count, 1.0);
    res.active_channels =
        solve_corr_ridge_fp64(g_tot.data(), b_tot.data(), n_tot, dim, a, min_cnt, w_full.data());
    if (a.imag_deal_col >= 0 && a.imag_deal_col < dim && a.init_imag_deal_w != 0.0F) {
        const Sz ic = static_cast<Sz>(a.imag_deal_col);
        if (g_tot[ic * ds + ic] <= 1.0e-12) {
            w_full[ic] = static_cast<double>(a.init_imag_deal_w);
        }
    }

    double cov_oos = 0.0;
    double var_oos = 0.0;
    if (k_folds >= 2) {
        std::vector<double> g_tr(cc, 0.0);
        std::vector<double> b_tr(ds, 0.0);
        std::vector<double> w_fold(ds, 0.0);
        const double ratio = static_cast<double>(k_folds - 1) / static_cast<double>(k_folds);
        const double fold_min = std::max(2.0, min_cnt * ratio);
        for (int f = 0; f < k_folds; ++f) {
            const Sz fs = static_cast<Sz>(f);
            for (Sz p = 0U; p < cc; ++p) {
                g_tr[p] = g_tot[p] - f_xtx[fs * cc + p];
            }
            for (Sz c = 0U; c < ds; ++c) {
                b_tr[c] = b_tot[c] - f_xty[fs * ds + c];
            }
            if (solve_corr_ridge_fp64(
                    g_tr.data(),
                    b_tr.data(),
                    n_tot - f_cnt[fs],
                    dim,
                    a,
                    fold_min,
                    w_fold.data()
                ) > 0) {
                eval_oos_fold_cov_var(
                    w_fold.data(),
                    f_xtx + fs * cc,
                    f_xty + fs * ds,
                    f_cnt[fs],
                    (f_xs != nullptr) ? (f_xs + fs * ds) : nullptr,
                    (f_ys != nullptr) ? (f_ys + fs) : nullptr,
                    dim,
                    cov_oos,
                    var_oos
                );
            }
        }
        const bool ok_oos = var_oos > 1.0e-12 && std::isfinite(cov_oos) && std::isfinite(var_oos);
        res.gamma_oos =
            ok_oos ? static_cast<float>(std::clamp(-cov_oos / (var_oos + 1.0e-8), 0.0, 1.0)) : 0.0F;
    } else if (a.w_lag_prev != nullptr) {
        std::vector<double> w_prev(ds, 0.0);
        for (int c = 0; c < dim; ++c) {
            w_prev[static_cast<Sz>(c)] =
                std::isfinite(a.w_lag_prev[c]) ? static_cast<double>(a.w_lag_prev[c]) : 0.0;
        }
        eval_oos_fold_cov_var(
            w_prev.data(),
            f_xtx,
            f_xty,
            f_cnt[0],
            f_xs,
            f_ys,
            dim,
            cov_oos,
            var_oos
        );
        const bool ok_oos = var_oos > 1.0e-12 && std::isfinite(cov_oos) && std::isfinite(var_oos);
        res.gamma_oos =
            ok_oos ? static_cast<float>(std::clamp(-cov_oos / (var_oos + 1.0e-8), 0.0, 1.0)) : 0.0F;
    } else {
        res.gamma_oos = (res.active_channels > 0) ? 1.0F : 0.0F;
    }
    res.cov_oos = cov_oos;
    res.var_oos = var_oos;

    const double scale = a.apply_shrinkage ? static_cast<double>(res.gamma_oos) : 1.0;
    double l2_sq = 0.0;
    for (int c = 0; c < dim; ++c) {
        const double raw_w = w_full[static_cast<Sz>(c)];
        const double out_w = scale * raw_w;
        if (a.w_raw_out != nullptr) {
            a.w_raw_out[c] = static_cast<float>(raw_w);
        }
        if (a.w_out != nullptr) {
            a.w_out[c] = static_cast<float>(out_w);
        }
        l2_sq += out_w * out_w;
    }
    res.w_l2 = static_cast<float>(std::sqrt(l2_sq));
    return res;
}

}  // namespace hydra3::v72
