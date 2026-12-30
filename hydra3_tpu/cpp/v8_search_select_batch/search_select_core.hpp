#pragma once

namespace hydra3::tpu::v8 {
namespace sel_detail {

struct SelectWorkspace {
    std::vector<std::int32_t> surv;
    std::vector<int> order;
    std::vector<double> p_w, max_qe, lp_eff, q_bar, scores, pi_prior, pi_work, q_tilde, leak,
        q_opps_s, d_tmp, diff_tmp, w_sh_tmp;
    std::vector<std::uint8_t> adm;

    void reserve_for(int m_max, int k_tot) {
        const auto mu = static_cast<std::size_t>(std::max(1, m_max));
        const auto ku = static_cast<std::size_t>(std::max(1, k_tot));
        surv.resize(mu);
        order.resize(mu);
        adm.resize(mu);
        for (auto* v : {&lp_eff, &q_bar, &scores, &pi_prior, &pi_work, &q_tilde, &leak, &d_tmp}) {
            v->resize(mu);
        }
        q_opps_s.resize(3U * mu);
        for (auto* v : {&p_w, &max_qe, &diff_tmp, &w_sh_tmp}) {
            v->resize(ku);
        }
    }
};

struct RootCtx {
    int g = 0, m_s = 0, ku = 0, inc_pos = 0, best_m = 0;
    bool have_opps = false;
    double mp_tau = 0.0, mp_leak = 0.0, mg_tau = -1.0, eps = 0.0;
};

struct AntiGridlockPick {
    int chosen_m = 0;
    double kl_div = 0.0, chosen_leakage = 0.0;
    std::uint8_t margin_blocked = 0U, stoch_flipped = 0U;
};

inline int argmax_f64(const double* a, int n) noexcept {
    int best = 0;
    for (int j = 1; j < n; ++j) {
        best = (a[j] > a[best]) ? j : best;
    }
    return best;
}

inline int extract_valid_survivors(
    const SearchSelectBatchView& in,
    int g,
    std::int32_t* out_s
) noexcept {
    const int m_max = in.M_max;
    const int raw_cnt = (in.surv_cnt != nullptr) ? std::clamp(in.surv_cnt[g], 0, m_max) : m_max;
    int m_s = 0;
    if (in.surv_in != nullptr) {
        const std::int32_t* row =
            in.surv_in + static_cast<std::size_t>(g) * static_cast<std::size_t>(m_max);
        for (int j = 0; j < raw_cnt; ++j) {
            if (row[j] >= 0 && row[j] < m_max) {
                out_s[m_s++] = row[j];
            }
        }
    } else {
        for (int j = 0; j < raw_cnt; ++j) {
            out_s[m_s++] = j;
        }
    }
    return m_s;
}

inline void apply_prior_kl_floor(
    const double* lp_row,
    const std::int32_t* s,
    int m_s,
    double floor_val,
    double* lp_eff
) noexcept {
    const bool clamp_it = std::isfinite(floor_val) && floor_val < 0.0;
    double lp_max = -std::numeric_limits<double>::infinity();
    for (int j = 0; clamp_it && j < m_s; ++j) {
        lp_max = std::max(lp_max, lp_row[s[j]]);
    }
    for (int j = 0; j < m_s; ++j) {
        lp_eff[j] = clamp_it ? std::max(lp_row[s[j]] - lp_max, floor_val) : lp_row[s[j]];
    }
}

inline void softmax_strict_pos(const double* lp, int n, double* out) noexcept {
    double mx = lp[0], s_ex = 0.0, tot = 0.0;
    for (int j = 1; j < n; ++j) {
        mx = std::max(mx, lp[j]);
    }
    for (int j = 0; j < n; ++j) {
        out[j] = std::exp(std::max(lp[j] - mx, -700.0));
        s_ex += out[j];
    }
    for (int j = 0; j < n; ++j) {
        out[j] /= s_ex;
        tot += out[j];
    }
    if (tot != 1.0 && tot > 0.0) {
        for (int j = 0; j < n; ++j) {
            out[j] /= tot;
        }
    }
}

// Deterministic 53-bit uniform draw in [0, 1) from SplitMix64(root_seed), matching inverse-CDF
// `min(searchsorted(cdf, u, side="right"), last_pos)`.
inline int sample_categorical_seed(const double* pi, int n, std::uint64_t root_seed) noexcept {
    int last = -1;
    for (int j = 0; j < n; ++j) {
        last = (pi[j] > 0.0) ? j : last;
    }
    if (last <= 0) {
        return std::max(0, last);
    }
    const double u_r =
        static_cast<double>(splitmix64_select(root_seed) >> 11U) * (1.0 / 9007199254740992.0);
    double cdf = 0.0;
    for (int j = 0; j < last; ++j) {
        cdf += pi[j];
        if (u_r < cdf) {
            return j;
        }
    }
    return last;
}

inline double bregman_kl(const double* p_s, const double* pi_s, const double* d_s, int n) noexcept {
    static constexpr double kKlC[12] = {
        12.0 / 6227020800.0,
        11.0 / 479001600.0,
        10.0 / 39916800.0,
        9.0 / 3628800.0,
        8.0 / 362880.0,
        7.0 / 40320.0,
        6.0 / 5040.0,
        5.0 / 720.0,
        4.0 / 120.0,
        3.0 / 24.0,
        2.0 / 6.0,
        1.0 / 2.0
    };
    double total = 0.0;
    for (int j = 0; j < n; ++j) {
        const double d = d_s[j];
        if (std::isfinite(d) && std::abs(d) < 0.25) {
            double acc = 0.0;
            for (const double c : kKlC) {
                acc = acc * d + c;
            }
            total += p_s[j] * (d * d) * acc;
        } else if (std::isfinite(d) && pi_s[j] > 0.0) {
            total += std::max(0.0, pi_s[j] * (d - 1.0) + p_s[j]);
        } else {
            total += p_s[j];
        }
    }
    return std::max(0.0, total);
}

inline double kl_direct(const double* pi, const double* p0, int n) noexcept {
    double total = 0.0;
    for (int j = 0; j < n; ++j) {
        total += (pi[j] > 0.0) ? (pi[j] * (std::log(pi[j]) - std::log(p0[j]))) : 0.0;
    }
    return std::max(0.0, total);
}

// Exact FP64 twin of `safe_adapt_mp_pikl.py::_eval_tilt` + `_solve_kl_tilt` (unconstrained).
inline double eval_pikl_tilt(
    const double* p_s,
    const double* u_s,
    int n,
    double mp_tau,
    double* pi_out,
    double* d_tmp
) noexcept {
    static constexpr double kExpm1C[11] = {
        1.0 / 479001600.0,
        1.0 / 39916800.0,
        1.0 / 3628800.0,
        1.0 / 362880.0,
        1.0 / 40320.0,
        1.0 / 5040.0,
        1.0 / 720.0,
        1.0 / 120.0,
        1.0 / 24.0,
        1.0 / 6.0,
        1.0 / 2.0
    };
    if (n <= 1) {
        if (n == 1) {
            pi_out[0] = p_s[0];
        }
        return 0.0;
    }
    double u_max = u_s[0], u_min = u_s[0], abs_max = std::abs(u_s[0]);
    for (int j = 1; j < n; ++j) {
        u_max = std::max(u_max, u_s[j]);
        u_min = std::min(u_min, u_s[j]);
        abs_max = std::max(abs_max, std::abs(u_s[j]));
    }
    if (u_max == u_min) {
        std::copy_n(p_s, n, pi_out);
        return 0.0;
    }
    const double span = u_max - u_min;
    const bool sp_ok = std::isfinite(span) && span > 0.0;
    const double r_span = sp_ok ? span : abs_max;
    double vs_max = -std::numeric_limits<double>::infinity(), v_min = 0.0;
    for (int j = 0; j < n; ++j) {
        d_tmp[j] = sp_ok ? ((u_s[j] - u_max) / r_span) : (u_s[j] / r_span);
        vs_max = std::max(vs_max, d_tmp[j]);
    }
    for (int j = 0; j < n; ++j) {
        d_tmp[j] = std::min(0.0, d_tmp[j] - vs_max);
        v_min = std::min(v_min, d_tmp[j]);
    }
    const double alpha = r_span / mp_tau;
    if (alpha == 0.0 || v_min == 0.0) {
        std::copy_n(p_s, n, pi_out);
        return 0.0;
    }
    if (std::isfinite(alpha) && alpha * (-v_min) < 0.5) {
        double mean_v = 0.0, mean_vc = 0.0, sum_px = 0.0, sum_phx = 0.0, pr_sum = 0.0;
        for (int j = 0; j < n; ++j) {
            mean_v += p_s[j] * d_tmp[j];
        }
        for (int j = 0; j < n; ++j) {
            d_tmp[j] -= mean_v;
            mean_vc += p_s[j] * d_tmp[j];
        }
        for (int j = 0; j < n; ++j) {
            const double x = alpha * (d_tmp[j] - mean_vc);
            d_tmp[j] = x;
            sum_px += p_s[j] * x;
            double hx = std::max(0.0, std::expm1(x) - x);
            if (std::abs(x) < 0.25) {
                double acc = 0.0;
                for (const double c : kExpm1C) {
                    acc = acc * x + c;
                }
                hx = (x * x) * acc;
            }
            sum_phx += p_s[j] * hx;
        }
        const double log_z = std::log1p(sum_phx + sum_px);
        for (int j = 0; j < n; ++j) {
            d_tmp[j] -= log_z;
            pi_out[j] = p_s[j] * (1.0 + std::expm1(d_tmp[j]));
            pr_sum += pi_out[j];
        }
        if (!(pr_sum > 0.0)) {
            std::copy_n(p_s, n, pi_out);
            return 0.0;
        }
        for (int j = 0; j < n; ++j) {
            pi_out[j] /= pr_sum;
        }
        return bregman_kl(p_s, pi_out, d_tmp, n);
    }
    double lu_m = -std::numeric_limits<double>::infinity(), se = 0.0;
    for (int j = 0; j < n; ++j) {
        d_tmp[j] = std::isinf(alpha)
            ? ((d_tmp[j] == 0.0) ? 0.0 : -std::numeric_limits<double>::infinity())
            : (alpha * d_tmp[j]);
        pi_out[j] = std::log(p_s[j]) + d_tmp[j];
        lu_m = std::max(lu_m, pi_out[j]);
    }
    for (int j = 0; j < n; ++j) {
        const double lu_s = pi_out[j] - lu_m;
        pi_out[j] = (lu_s > -745.0) ? std::exp(lu_s) : 0.0;
        se += pi_out[j];
    }
    if (!(se > 0.0)) {
        std::copy_n(p_s, n, pi_out);
        return 0.0;
    }
    const double shift = lu_m + std::log(se);
    for (int j = 0; j < n; ++j) {
        pi_out[j] /= se;
        d_tmp[j] =
            std::isfinite(d_tmp[j]) ? (d_tmp[j] - shift) : -std::numeric_limits<double>::infinity();
    }
    return bregman_kl(p_s, pi_out, d_tmp, n);
}

inline double opp_leak_at(
    const double* q_opps_s,
    std::size_t mu,
    int j,
    int inc,
    bool sum_mode
) noexcept {
    if (j == inc) {
        return 0.0;
    }
    const double d0 = std::max(0.0, q_opps_s[j] - q_opps_s[inc]);
    const double d1 = std::max(0.0, q_opps_s[mu + j] - q_opps_s[mu + inc]);
    const double d2 = std::max(0.0, q_opps_s[2U * mu + j] - q_opps_s[2U * mu + inc]);
    return sum_mode ? (d0 + d1 + d2) : std::max({d0, d1, d2});
}

inline int mix_ggse_and_pick(
    const SearchSelectBatchView& in,
    const RootCtx& c,
    int det_idx,
    SelectWorkspace& ws
) noexcept {
    const double* pp = ws.pi_prior.data();
    double *pw = ws.pi_work.data(), tot = 0.0;
    for (int j = 0; j < c.m_s; ++j) {
        pw[j] = c.eps * pp[j] + ((j == det_idx) ? (1.0 - c.eps) : 0.0);
        tot += pw[j];
    }
    if (tot != 1.0 && tot > 0.0) {
        for (int j = 0; j < c.m_s; ++j) {
            pw[j] /= tot;
        }
    }
    return (in.root_seeds != nullptr) ? sample_categorical_seed(pw, c.m_s, in.root_seeds[c.g])
                                      : argmax_f64(pw, c.m_s);
}

inline void compute_q_bar_scores_and_jensen(
    const SearchSelectBatchView& in,
    const RootCtx& c,
    double tau,
    bool do_jensen,
    SelectWorkspace& ws,
    double& jensen_out
) noexcept {
    const auto gu = static_cast<std::size_t>(c.g), mu = static_cast<std::size_t>(in.M_max),
               ktu = static_cast<std::size_t>(in.K_tot);
    const bool has_cv = (in.cv_mean != nullptr && in.cv_worlds != nullptr);
    const double *q_g = in.q_acc + gu * mu * ktu, *pw = ws.p_w.data();
    const double* cvm_g = has_cv ? (in.cv_mean + gu * mu) : nullptr;
    const double* cvw_g = has_cv ? (in.cv_worlds + gu * mu * ktu) : nullptr;
    double* mqe = ws.max_qe.data();
    if (do_jensen) {
        std::fill_n(mqe, c.ku, -std::numeric_limits<double>::infinity());
    }
    double max_qb = -std::numeric_limits<double>::infinity();
    for (int j = 0; j < c.m_s; ++j) {
        const auto pos = static_cast<std::size_t>(ws.surv[static_cast<std::size_t>(j)]);
        const double* qr = q_g + pos * ktu;
        double acc = 0.0;
        if (has_cv) {
            const double cm = cvm_g[pos], *cr = cvw_g + pos * ktu;
            for (int k = 0; k < c.ku; ++k) {
                const double r = qr[k] - cr[k];
                acc += r * pw[k];
                if (do_jensen) {
                    mqe[k] = std::max(mqe[k], cm + r);
                }
            }
            acc += cm;
        } else {
            for (int k = 0; k < c.ku; ++k) {
                acc += qr[k] * pw[k];
                if (do_jensen) {
                    mqe[k] = std::max(mqe[k], qr[k]);
                }
            }
        }
        ws.q_bar[static_cast<std::size_t>(j)] = acc;
        ws.scores[static_cast<std::size_t>(j)] = acc + tau * ws.lp_eff[static_cast<std::size_t>(j)];
        max_qb = std::max(max_qb, acc);
    }
    if (do_jensen) {
        double e_max = 0.0;
        for (int k = 0; k < c.ku; ++k) {
            e_max += pw[k] * mqe[k];
        }
        jensen_out = std::max(0.0, e_max - max_qb);
    }
}

inline void compute_q_opps_weighted(
    const SearchSelectBatchView& in,
    const RootCtx& c,
    SelectWorkspace& ws
) noexcept {
    const auto gu = static_cast<std::size_t>(c.g), mu = static_cast<std::size_t>(in.M_max),
               ktu = static_cast<std::size_t>(in.K_tot);
    const double *qo_g = in.q_opps_acc + gu * 3U * mu * ktu, *pw = ws.p_w.data();
    for (std::size_t o = 0U; o < 3U; ++o) {
        double* dst_o = ws.q_opps_s.data() + o * mu;
        for (int j = 0; j < c.m_s; ++j) {
            const double* row = qo_g +
                (o * mu + static_cast<std::size_t>(ws.surv[static_cast<std::size_t>(j)])) * ktu;
            double acc = 0.0;
            for (int k = 0; k < c.ku; ++k) {
                acc += row[k] * pw[k];
            }
            dst_o[j] = acc;
        }
    }
}

inline double compute_paired_crn_se_vs_prior(
    const SearchSelectBatchView& in,
    int g,
    int best_g,
    int ku,
    SelectWorkspace& ws
) noexcept {
    if (best_g <= 0 || ku < 2) {
        return 0.0;
    }
    const auto gu = static_cast<std::size_t>(g), mu = static_cast<std::size_t>(in.M_max),
               ktu = static_cast<std::size_t>(in.K_tot);
    const double* q_b = in.q_acc + (gu * mu + static_cast<std::size_t>(best_g)) * ktu;
    const double *q_0 = in.q_acc + gu * mu * ktu, *w_g = in.weights + gu * ktu;
    const bool has_cv = (in.cv_mean != nullptr && in.cv_worlds != nullptr);
    const double* cw_b =
        has_cv ? (in.cv_worlds + (gu * mu + static_cast<std::size_t>(best_g)) * ktu) : nullptr;
    const double* cw_0 = has_cv ? (in.cv_worlds + gu * mu * ktu) : nullptr;
    double *dt = ws.diff_tmp.data(), *wt = ws.w_sh_tmp.data(), w_sum = 0.0;
    int n_sh = 0;
    for (int k = 0; k < ku; ++k) {
        if (std::isfinite(q_b[k]) && std::isfinite(q_0[k])) {
            dt[n_sh] = has_cv ? ((q_b[k] - cw_b[k]) - (q_0[k] - cw_0[k])) : (q_b[k] - q_0[k]);
            wt[n_sh++] = w_g[k];
            w_sum += w_g[k];
        }
    }
    if (n_sh < 2) {
        return 0.0;
    }
    const bool unif = !(w_sum > 0.0);
    const double inv_s = unif ? (1.0 / static_cast<double>(n_sh)) : (1.0 / w_sum);
    double sum_p2 = 0.0, mu_d = 0.0, var = 0.0;
    for (int i = 0; i < n_sh; ++i) {
        wt[i] = unif ? inv_s : (wt[i] * inv_s);
        sum_p2 += wt[i] * wt[i];
        mu_d += wt[i] * dt[i];
    }
    const double n_eff = 1.0 / std::max(sum_p2, 1.0e-30);
    if (n_eff <= 1.0 + 1.0e-9) {
        return 0.0;
    }
    for (int i = 0; i < n_sh; ++i) {
        const double dv = dt[i] - mu_d;
        var += wt[i] * dv * dv;
    }
    return std::sqrt(std::max(0.0, var / std::max(n_eff - 1.0, 1.0e-12)));
}
}  // namespace sel_detail
}  // namespace hydra3::tpu::v8
