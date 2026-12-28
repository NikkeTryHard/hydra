#pragma once
// Standalone C++23 multi-threaded batched FP64 Stage-1 Sequential Halving & Final
// Anti-Gridlock (`god_eq` / `mp_pikl` / `margin_gate` / `ggse`) action selector for Hydra3 v8.
// Matches `search_v8_tpu.py`, `safe_adapt_mp_pikl.py`, and `grpd_sysrs_margin.py` to <= 1e-12
// with zero per-root heap allocations and bit-for-bit 1T == MT determinism.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <thread>
#include <vector>

namespace hydra3::tpu::v8 {

struct SearchSelectConfig {
    double tau = 0.025, prior_kl_floor = 0.0, mp_pikl_tau = 0.0, mp_pikl_leak_weight = 0.0,
           margin_gate_tau_m = -1.0, ggse_eps = 0.0;
    int keep_k = 2;
    bool mp_pikl_deterministic = false, pin_incumbent = false;
};

struct SearchSelectBatchView {
    const double *log_pi = nullptr, *q_acc = nullptr, *q_opps_acc = nullptr, *weights = nullptr,
                 *cv_mean = nullptr, *cv_worlds = nullptr;
    const std::int32_t *surv_in = nullptr, *surv_cnt = nullptr, *k_used = nullptr;
    const std::uint64_t* root_seeds = nullptr;
    int G = 0, M_max = 0, K_tot = 0;
};

struct SearchFinalSelectOut {
    std::int32_t* chosen_cand_pos = nullptr;
    double *ess_ratio = nullptr, *jensen_gap = nullptr, *crn_se = nullptr, *kl_div = nullptr,
           *chosen_leakage = nullptr;
    std::uint8_t *margin_blocked = nullptr, *stoch_flipped = nullptr;
};

inline std::uint64_t splitmix64_select(std::uint64_t x) noexcept {
    std::uint64_t z = x + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31U);
}

// Bit-exact C++ twin of search_v8_tpu.py::derive_anti_gridlock_root_seed.
inline std::uint64_t derive_anti_gridlock_root_seed_u64(
    std::uint64_t base_seed,
    std::uint64_t root_copy_id,
    std::int32_t hero_seat,
    std::uint64_t root_step = 0ULL
) noexcept {
    std::uint64_t h = splitmix64_select(base_seed);
    h = splitmix64_select(h ^ root_copy_id);
    h = splitmix64_select(h ^ (static_cast<std::uint64_t>(hero_seat & 3) * 0x9E3779B97F4A7C15ULL));
    return splitmix64_select(h ^ root_step);
}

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

template <typename RootFn>
inline void parallel_for_select(int G, int M_max, int K_tot, int num_threads, RootFn&& root_fn) {
    if (G <= 0) {
        return;
    }
    const unsigned hw_raw = std::thread::hardware_concurrency();
    const int hw_cap = std::max(1, std::min<int>(hw_raw > 0U ? static_cast<int>(hw_raw) : 1, 32));
    const int eff = std::min(
        G,
        std::max(1, (num_threads <= 0) ? std::min(hw_cap, 18) : std::min(num_threads, hw_cap))
    );
    if (eff <= 1) {
        SelectWorkspace ws;
        ws.reserve_for(M_max, K_tot);
        for (int g = 0; g < G; ++g) {
            root_fn(g, ws);
        }
        return;
    }
    std::atomic<int> next{0};
    const int ch = std::clamp(G / (eff * 4), 1, 8);
    auto worker = [&]() noexcept {
        SelectWorkspace ws;
        ws.reserve_for(M_max, K_tot);
        for (int lo = next.fetch_add(ch, std::memory_order_relaxed); lo < G;
             lo = next.fetch_add(ch, std::memory_order_relaxed)) {
            for (int g = lo, hi = std::min(lo + ch, G); g < hi; ++g) {
                root_fn(g, ws);
            }
        }
    };
    std::vector<std::thread> ths;
    ths.reserve(static_cast<std::size_t>(eff - 1));
    for (int t = 1; t < eff; ++t) {
        try {
            ths.emplace_back(worker);
        } catch (...) {
            break;
        }
    }
    worker();
    for (std::thread& th : ths) {
        th.join();
    }
}

inline void run_halving_root(
    const SearchSelectBatchView& in,
    const SearchSelectConfig& cfg,
    int g,
    std::int32_t* surv_out,
    std::int32_t* surv_out_cnt,
    SelectWorkspace& ws
) noexcept {
    const auto gu = static_cast<std::size_t>(g), mu = static_cast<std::size_t>(in.M_max),
               ktu = static_cast<std::size_t>(in.K_tot);
    std::int32_t* dst = surv_out + gu * mu;
    std::fill_n(dst, mu, std::int32_t{-1});
    const int m_s = extract_valid_survivors(in, g, ws.surv.data()), keep = std::max(1, cfg.keep_k);
    const int ku = (in.k_used != nullptr) ? std::clamp(in.k_used[gu], 0, in.K_tot) : in.K_tot;
    if (m_s <= 0) {
        if (surv_out_cnt != nullptr) {
            surv_out_cnt[gu] = 0;
        }
        return;
    }
    const std::int32_t* sv = ws.surv.data();
    const bool has_zero = std::find(sv, sv + m_s, std::int32_t{0}) != (sv + m_s);
    if (m_s <= keep || ku <= 0) {
        const int take = std::min(m_s, keep);
        std::copy_n(sv, take, dst);
        if (cfg.pin_incumbent && has_zero &&
            std::find(dst, dst + take, std::int32_t{0}) == (dst + take)) {
            dst[take - 1] = 0;
        }
        std::sort(dst, dst + take);
        if (surv_out_cnt != nullptr) {
            surv_out_cnt[gu] = take;
        }
        return;
    }
    const double* wg = in.weights + gu * ktu;
    double *pw = ws.p_w.data(), w_sum = 0.0;
    for (int k = 0; k < ku; ++k) {
        pw[k] = (std::isfinite(wg[k]) && wg[k] > 0.0) ? wg[k] : 0.0;
        w_sum += pw[k];
    }
    for (int k = 0; k < ku; ++k) {
        pw[k] = (w_sum > 0.0) ? (pw[k] / w_sum) : (1.0 / static_cast<double>(ku));
    }
    RootCtx c{g, m_s, ku, 0, 0, false, 0.0, 0.0, -1.0, 0.0};
    const double tau = (std::isfinite(cfg.tau) && cfg.tau >= 0.0) ? cfg.tau : 0.0;
    apply_prior_kl_floor(in.log_pi + gu * mu, sv, m_s, cfg.prior_kl_floor, ws.lp_eff.data());
    double j_unused = 0.0;
    compute_q_bar_scores_and_jensen(in, c, tau, false, ws, j_unused);
    const double mp_leak = (std::isfinite(cfg.mp_pikl_leak_weight) && cfg.mp_pikl_leak_weight > 0.0)
        ? cfg.mp_pikl_leak_weight
        : 0.0;
    const double mg_tau = (std::isfinite(cfg.margin_gate_tau_m) && cfg.margin_gate_tau_m >= 0.0)
        ? cfg.margin_gate_tau_m
        : -1.0;
    bool use_adm = false;
    if (in.q_opps_acc != nullptr && (mp_leak > 0.0 || mg_tau >= 0.0)) {
        compute_q_opps_weighted(in, c, ws);
        const int inc = has_zero ? static_cast<int>(std::find(sv, sv + m_s, 0) - sv) : 0;
        use_adm = (mg_tau >= 0.0);
        for (int j = 0; j < m_s; ++j) {
            const double lk = opp_leak_at(ws.q_opps_s.data(), mu, j, inc, use_adm);
            if (use_adm) {
                ws.adm[static_cast<std::size_t>(j)] = (lk <= mg_tau) ? 1U : 0U;
            } else {
                ws.scores[static_cast<std::size_t>(j)] -= mp_leak * lk;
            }
        }
    }
    int* ord = ws.order.data();
    const double* sc = ws.scores.data();
    const std::uint8_t* adm = ws.adm.data();
    for (int j = 0; j < m_s; ++j) {
        ord[j] = j;
    }
    std::sort(ord, ord + m_s, [&](int a, int b) noexcept {
        if (use_adm && adm[a] != adm[b]) {
            return adm[a] > adm[b];
        }
        const bool na = std::isnan(sc[a]);
        const bool nb = std::isnan(sc[b]);
        if (na != nb) {
            return !na;
        }
        if (!na && sc[a] != sc[b]) {
            return sc[a] > sc[b];
        }
        return a < b;
    });
    for (int t = 0; t < keep; ++t) {
        dst[t] = sv[ord[t]];
    }
    if (cfg.pin_incumbent && has_zero &&
        std::find(dst, dst + keep, std::int32_t{0}) == (dst + keep)) {
        dst[keep - 1] = 0;
    }
    std::sort(dst, dst + keep);
    if (surv_out_cnt != nullptr) {
        surv_out_cnt[gu] = keep;
    }
}

inline AntiGridlockPick apply_mp_pikl_final(
    const SearchSelectBatchView& in,
    const SearchSelectConfig& cfg,
    const RootCtx& c,
    SelectWorkspace& ws
) noexcept {
    const auto mu = static_cast<std::size_t>(in.M_max);
    const double *pp = ws.pi_prior.data(), *qb = ws.q_bar.data();
    double *pw = ws.pi_work.data(), *qt = ws.q_tilde.data(), *lk = ws.leak.data(),
           *dt = ws.d_tmp.data();
    double q_max = -std::numeric_limits<double>::infinity(),
           q_min = std::numeric_limits<double>::infinity();
    for (int j = 0; j < c.m_s; ++j) {
        lk[j] = c.have_opps ? opp_leak_at(ws.q_opps_s.data(), mu, j, c.inc_pos, false) : 0.0;
        qt[j] = qb[j] - ((c.mp_leak > 0.0 && lk[j] > 0.0) ? (c.mp_leak * lk[j]) : 0.0);
        q_max = std::max(q_max, qt[j]);
        q_min = std::min(q_min, qt[j]);
    }
    double kl_tilt = 0.0;
    bool has_kl = false;
    if (q_max == q_min) {
        std::copy_n(pp, c.m_s, pw);
        has_kl = true;
    } else if (q_max - qt[c.inc_pos] > 0.0) {
        kl_tilt = eval_pikl_tilt(pp, qt, c.m_s, c.mp_tau, pw, dt);
        has_kl = true;
    } else {
        for (int j = 0; j < c.m_s; ++j) {
            dt[j] = std::log(pp[j]) + std::max((qt[j] - q_max) / c.mp_tau, -700.0);
        }
        softmax_strict_pos(dt, c.m_s, pw);
    }
    if (c.eps > 0.0) {
        double tot = 0.0;
        for (int j = 0; j < c.m_s; ++j) {
            pw[j] = (1.0 - c.eps) * pw[j] + c.eps * pp[j];
            tot += pw[j];
        }
        if (tot != 1.0 && tot > 0.0) {
            for (int j = 0; j < c.m_s; ++j) {
                pw[j] /= tot;
            }
        }
        has_kl = false;
    }
    const double kl_out = has_kl ? kl_tilt : kl_direct(pw, pp, c.m_s);
    const int det = argmax_f64(pw, c.m_s);
    const int cm = (!cfg.mp_pikl_deterministic && in.root_seeds != nullptr)
        ? sample_categorical_seed(pw, c.m_s, in.root_seeds[c.g])
        : det;
    return {cm, kl_out, lk[cm], 0U, static_cast<std::uint8_t>(cm != det ? 1U : 0U)};
}

inline AntiGridlockPick apply_margin_gate_final(
    const SearchSelectBatchView& in,
    const RootCtx& c,
    SelectWorkspace& ws
) noexcept {
    const auto mu = static_cast<std::size_t>(in.M_max);
    const double* sc = ws.scores.data();
    double *mh = ws.leak.data(), best_sc = -std::numeric_limits<double>::infinity();
    int a_cert = c.inc_pos;
    for (int j = 0; j < c.m_s; ++j) {
        mh[j] = c.have_opps ? opp_leak_at(ws.q_opps_s.data(), mu, j, c.inc_pos, true) : 0.0;
        if (mh[j] <= c.mg_tau && sc[j] > best_sc) {
            best_sc = sc[j];
            a_cert = j;
        }
    }
    a_cert = (sc[a_cert] <= sc[c.inc_pos]) ? c.inc_pos : a_cert;
    const std::uint8_t blk = (mh[c.best_m] > c.mg_tau) ? 1U : 0U;
    const int cm = (c.eps > 0.0) ? mix_ggse_and_pick(in, c, a_cert, ws) : a_cert;
    return {cm, 0.0, mh[cm], blk, static_cast<std::uint8_t>(cm != a_cert ? 1U : 0U)};
}

inline void write_final_row(
    SearchFinalSelectOut& out,
    std::size_t gu,
    std::int32_t pos,
    double ess_r,
    double jensen,
    double se,
    const AntiGridlockPick& ag
) noexcept {
    auto put = [gu](auto* p, auto v) noexcept {
        if (p != nullptr) {
            p[gu] = v;
        }
    };
    put(out.chosen_cand_pos, pos);
    put(out.ess_ratio, ess_r);
    put(out.jensen_gap, jensen);
    put(out.crn_se, se);
    put(out.kl_div, ag.kl_div);
    put(out.chosen_leakage, ag.chosen_leakage);
    put(out.margin_blocked, ag.margin_blocked);
    put(out.stoch_flipped, ag.stoch_flipped);
}

inline void run_final_root(
    const SearchSelectBatchView& in,
    const SearchSelectConfig& cfg,
    int g,
    SearchFinalSelectOut& out,
    SelectWorkspace& ws
) noexcept {
    const auto gu = static_cast<std::size_t>(g), mu = static_cast<std::size_t>(in.M_max),
               ktu = static_cast<std::size_t>(in.K_tot);
    const int m_s = extract_valid_survivors(in, g, ws.surv.data());
    const int ku = (in.k_used != nullptr) ? std::clamp(in.k_used[gu], 0, in.K_tot) : in.K_tot;
    if (m_s <= 0 || ku <= 0) {
        write_final_row(out, gu, -1, 0.0, 0.0, 0.0, {});
        return;
    }
    const double* wg = in.weights + gu * ktu;
    double *pw = ws.p_w.data(), w_sum = 0.0, sum_p2 = 0.0;
    for (int k = 0; k < ku; ++k) {
        if (!std::isfinite(wg[k]) || wg[k] < 0.0) {
            write_final_row(out, gu, -1, 0.0, 0.0, 0.0, {});
            return;
        }
        w_sum += wg[k];
    }
    if (!(w_sum > 0.0)) {
        write_final_row(out, gu, -1, 0.0, 0.0, 0.0, {});
        return;
    }
    for (int k = 0; k < ku; ++k) {
        pw[k] = wg[k] / w_sum;
        sum_p2 += pw[k] * pw[k];
    }
    const double ess_r = std::min(1.0, (1.0 / std::max(sum_p2, 1.0e-30)) / static_cast<double>(ku));
    const double tau = (std::isfinite(cfg.tau) && cfg.tau >= 0.0) ? cfg.tau : 0.0;
    const double mp_tau =
        (std::isfinite(cfg.mp_pikl_tau) && cfg.mp_pikl_tau > 0.0) ? cfg.mp_pikl_tau : 0.0;
    const double mp_leak =
        (mp_tau > 0.0 && std::isfinite(cfg.mp_pikl_leak_weight) && cfg.mp_pikl_leak_weight > 0.0)
        ? cfg.mp_pikl_leak_weight
        : 0.0;
    const double mg_tau =
        (mp_tau == 0.0 && std::isfinite(cfg.margin_gate_tau_m) && cfg.margin_gate_tau_m >= 0.0)
        ? cfg.margin_gate_tau_m
        : -1.0;
    const double eps = std::isfinite(cfg.ggse_eps) ? std::clamp(cfg.ggse_eps, 0.0, 1.0) : 0.0;
    RootCtx c{
        g,
        m_s,
        ku,
        0,
        0,
        (in.q_opps_acc != nullptr) && (mp_leak > 0.0 || mg_tau >= 0.0),
        mp_tau,
        mp_leak,
        mg_tau,
        eps
    };
    apply_prior_kl_floor(
        in.log_pi + gu * mu,
        ws.surv.data(),
        m_s,
        cfg.prior_kl_floor,
        ws.lp_eff.data()
    );
    double jensen = 0.0;
    compute_q_bar_scores_and_jensen(in, c, tau, true, ws, jensen);
    for (int j = 0; j < m_s; ++j) {
        const auto ju = static_cast<std::size_t>(j);
        if (!std::isfinite(ws.lp_eff[ju]) || !std::isfinite(ws.q_bar[ju]) ||
            !std::isfinite(ws.scores[ju])) {
            write_final_row(out, gu, -1, 0.0, 0.0, 0.0, {});
            return;
        }
    }
    if (!std::isfinite(jensen)) {
        write_final_row(out, gu, -1, 0.0, 0.0, 0.0, {});
        return;
    }
    c.best_m = argmax_f64(ws.scores.data(), m_s);
    AntiGridlockPick ag{c.best_m, 0.0, 0.0, 0U, 0U};
    if (mp_tau > 0.0 || mg_tau >= 0.0 || eps > 0.0) {
        softmax_strict_pos(ws.lp_eff.data(), m_s, ws.pi_prior.data());
        const std::int32_t* sv = ws.surv.data();
        const auto* it0 = std::find(sv, sv + m_s, std::int32_t{0});
        c.inc_pos =
            (it0 != sv + m_s) ? static_cast<int>(it0 - sv) : argmax_f64(ws.pi_prior.data(), m_s);
        if (c.have_opps) {
            compute_q_opps_weighted(in, c, ws);
            for (std::size_t o = 0U; o < 3U; ++o) {
                for (int j = 0; j < m_s; ++j) {
                    if (!std::isfinite(ws.q_opps_s[o * mu + static_cast<std::size_t>(j)])) {
                        write_final_row(out, gu, -1, 0.0, 0.0, 0.0, {});
                        return;
                    }
                }
            }
        }
        if (mp_tau > 0.0) {
            ag = apply_mp_pikl_final(in, cfg, c, ws);
        } else if (mg_tau >= 0.0) {
            ag = apply_margin_gate_final(in, c, ws);
        } else {
            const int cm = mix_ggse_and_pick(in, c, c.best_m, ws);
            ag = {cm, 0.0, 0.0, 0U, static_cast<std::uint8_t>(cm != c.best_m ? 1U : 0U)};
        }
    }
    const std::int32_t pos = ws.surv[static_cast<std::size_t>(ag.chosen_m)];
    const double se =
        (out.crn_se != nullptr) ? compute_paired_crn_se_vs_prior(in, g, pos, ku, ws) : 0.0;
    write_final_row(out, gu, pos, ess_r, jensen, se, ag);
}

}  // namespace sel_detail

inline void select_halving_survivors_batch_f64(
    const SearchSelectBatchView& in,
    const SearchSelectConfig& cfg,
    std::int32_t* surv_out,
    std::int32_t* surv_out_cnt,
    int num_threads = 0
) {
    if (in.G <= 0 || in.M_max <= 0 || surv_out == nullptr) {
        return;
    }
    if (in.K_tot <= 0 || in.log_pi == nullptr || in.q_acc == nullptr || in.weights == nullptr) {
        std::fill_n(
            surv_out,
            static_cast<std::size_t>(in.G) * static_cast<std::size_t>(in.M_max),
            std::int32_t{-1}
        );
        if (surv_out_cnt != nullptr) {
            std::fill_n(surv_out_cnt, static_cast<std::size_t>(in.G), std::int32_t{0});
        }
        return;
    }
    sel_detail::parallel_for_select(
        in.G,
        in.M_max,
        in.K_tot,
        num_threads,
        [&](int g, sel_detail::SelectWorkspace& ws) noexcept {
            sel_detail::run_halving_root(in, cfg, g, surv_out, surv_out_cnt, ws);
        }
    );
}

inline void select_final_actions_batch_f64(
    const SearchSelectBatchView& in,
    const SearchSelectConfig& cfg,
    SearchFinalSelectOut& out,
    int num_threads = 0
) {
    if (in.G <= 0) {
        return;
    }
    if (in.M_max <= 0 || in.K_tot <= 0 || in.log_pi == nullptr || in.q_acc == nullptr ||
        in.weights == nullptr) {
        for (int g = 0; g < in.G; ++g) {
            sel_detail::write_final_row(out, static_cast<std::size_t>(g), -1, 0.0, 0.0, 0.0, {});
        }
        return;
    }
    sel_detail::parallel_for_select(
        in.G,
        in.M_max,
        in.K_tot,
        num_threads,
        [&](int g, sel_detail::SelectWorkspace& ws) noexcept {
            sel_detail::run_final_root(in, cfg, g, out, ws);
        }
    );
}

}  // namespace hydra3::tpu::v8
