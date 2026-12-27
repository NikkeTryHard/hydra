#pragma once
// Standalone C++23 AVX-512 header for M-D (4-D Ron / 7-D Ron+Tenpai, M <= 8)
// Bernoulli-Deviance Trust-Region Expectation Propagation (EP).
// Exact parity (<= 1e-12) with Python `hydra3_v8/diag_s7_replica_and_dr.py`
// (`bernoulli_deviance_trust_region_ep`, `_kl_along_ray`, `_bernoulli_kl`) and
// Lean 4 #165/#166 (`V8Wave112BernoulliEPAndThreatAlloc.lean`):
//   Primal: min_{p in Delta} KL(p || p_0) + sum_d tau_d D_Bern((p^T phi)_d || q_d)
//   Dual:   min_{lam} log(sum_k p_0[k] exp(+lam^T phi_k))
//           + sum_d tau_d (log(1 - q_d) + log(1 + exp(logit(q_d) - lam_d / tau_d)))
//   Tilt:   delta_lw[k] = +sum_d lam_eff[d] * phi[d][k],  lam_eff = ray_scale * lam*.
// Feature layout: `phi` is constraint-major `[M, K]` row-major (`phi[d * k_worlds + k]`),
// which is the transpose of Python's `[K, M]` `phi_ron`, so every per-constraint inner loop
// streams contiguously over worlds `k in [0, K)` for AVX-512 vectorization.
// Zero deps beyond C++23 STL, truly `noexcept`, zero heap allocations for K <= 512 (64-byte
// aligned `std::nothrow` RAII fallback for K > 512), and zero mutable global state.

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <utility>

namespace hydra3::v8_bep {

inline constexpr int kMaxConstraints = 8;
inline constexpr int kStackMaxWorlds = 512;
inline constexpr double kDefaultQEps = 1.0e-12;

#if defined(__GNUC__) || defined(__clang__)
#define HYDRA3_BEP_RESTRICT __restrict__
#else
#define HYDRA3_BEP_RESTRICT
#endif

struct BernoulliEpConfig {
    double eta_ess = 0.70;
    int max_iter = 40;
    double tol = 1.0e-12;
};

struct BernoulliEpOneResult {
    std::array<double, kMaxConstraints> lam{};
    std::array<double, kMaxConstraints> lam_eff{};
    std::array<double, kMaxConstraints> mu_prior{};
    std::array<double, kMaxConstraints> mu_tilde{};
    double duality_gap = 0.0;
    double kl_unconstrained = 0.0;
    double kl_div = 0.0;
    double ess_before = 0.0;
    double ess_after = 0.0;
    double ess_ratio = 0.0;
    double ray_scale = 1.0;
    double grad_norm = 0.0;
    int n_valid = 0;
    int n_active = 0;
    int iters = 0;
    bool trust_region_active = false;
    bool converged = false;
};

// Batch view over `n_roots` independent roots.
// Layout: `p_prior` `[G, K]`, `phi` `[G, m_stride, K]` (transposed vs Python `[K, M]`),
// `q_target` `[G, m_stride]`, `tau` `[G, m_stride]` (or `[m_stride]` if `!tau_per_root`,
// or `nullptr` to broadcast `tau_scalar`), `delta_lw` / `p_tilde` `[G, K]`.
template <typename PhiT>
    requires(std::same_as<PhiT, double> || std::same_as<PhiT, std::uint8_t>)
struct BernoulliEpBatchView {
    const double* p_prior = nullptr;
    const PhiT* phi = nullptr;
    const double* q_target = nullptr;
    const double* tau = nullptr;
    const int* m_per_root = nullptr;
    double* delta_lw = nullptr;
    double* p_tilde = nullptr;
    BernoulliEpOneResult* results = nullptr;
    int n_roots = 0;
    int k_worlds = 0;
    int m_stride = 0;
    double tau_scalar = 0.0;
    bool tau_per_root = true;
};

// Per-slice batch summary.
// `n_roots_solved` counts every root processed in `[lo, hi)` (both converged and failed);
// verify `n_converged == n_roots_solved` to confirm zero validation/convergence failures.
struct BernoulliEpBatchSummary {
    int n_roots_solved = 0;
    int n_converged = 0;
    int n_tr_active = 0;
    double kl_sum = 0.0;
    double ess_ratio_sum = 0.0;
    double max_duality_gap = 0.0;
};

namespace detail {

using Vec8 = std::array<double, kMaxConstraints>;
using Mat8 = std::array<Vec8, kMaxConstraints>;

template <typename T>
struct AlignedBuf {
    T* ptr = nullptr;

    AlignedBuf() noexcept = default;

    ~AlignedBuf() noexcept {
        if (ptr != nullptr) {
            ::operator delete[](ptr, std::align_val_t{64});
        }
    }

    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;

    bool alloc(std::size_t count) noexcept {
        if (count == 0) {
            return true;
        }
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            return false;
        }
        void* raw = ::operator new[](count * sizeof(T), std::align_val_t{64}, std::nothrow);
        if (raw == nullptr) {
            return false;
        }
        ptr = static_cast<T*>(raw);
        return true;
    }
};

struct DualCtx {
    const double *HYDRA3_BEP_RESTRICT log_p = nullptr, *HYDRA3_BEP_RESTRICT phi_a = nullptr;
    std::size_t stride = 0, nv = 0, na = 0;
    Vec8 tau{}, inv_tau{}, log_1m{}, logit_q{};
};

struct DualState {
    double val = 0.0;
    Vec8 grad{}, mu{}, q{}, one_m_q{};
};

template <typename PhiT>
inline double phi_unit(PhiT v) noexcept {
    if constexpr (std::same_as<PhiT, std::uint8_t>) {
        return v != 0U ? 1.0 : 0.0;
    } else {
        return std::clamp(v, 0.0, 1.0);
    }
}

inline void stable_sigmoid(double x, double& sig, double& one_m) noexcept {
    const double z = std::exp(-std::abs(x)), inv = 1.0 / (1.0 + z);
    sig = (x >= 0.0) ? inv : (z * inv);
    one_m = (x >= 0.0) ? (z * inv) : inv;
}

inline double bernoulli_kl(double mu, double q) noexcept {
    const double c = std::clamp(mu, 0.0, 1.0);
    double t = (c > 0.0) ? (c * std::log(c / q)) : 0.0;
    if (c < 1.0) {
        t += (1.0 - c) * std::log((1.0 - c) / (1.0 - q));
    }
    return t > 0.0 ? t : 0.0;
}

inline double softmax_logz(double* HYDRA3_BEP_RESTRICT p, std::size_t nv) noexcept {
    if (nv == 0) {
        return 0.0;
    }
    double z_max = p[0], s_ex = 0.0;
    for (std::size_t i = 1; i < nv; ++i) {
        z_max = std::max(z_max, p[i]);
    }
    for (std::size_t i = 0; i < nv; ++i) {
        p[i] = std::exp(std::max(p[i] - z_max, -745.0));
        s_ex += p[i];
    }
    const double s_safe = std::max(s_ex, 1.0e-300), inv_s = 1.0 / s_safe;
    for (std::size_t i = 0; i < nv; ++i) {
        p[i] *= inv_s;
    }
    return z_max + std::log(s_safe);
}

// Stack-allocated M x M Cholesky Newton step with scale-relative ridge fallback.
inline double solve_spd_step(const Mat8& h, const Vec8& g, std::size_t n, Vec8& step) noexcept {
    double h_scale = 1.0;
    for (std::size_t i = 0; i < n; ++i) {
        if (std::isfinite(h[i][i])) {
            h_scale = std::max(h_scale, h[i][i]);
        }
    }
    for (double r_rel : {0.0, 1.0e-12, 1.0e-9, 1.0e-6, 1.0e-3}) {
        Mat8 l{};
        const double ridge = r_rel * h_scale;
        const double piv_floor = 1.0e-28 * (h_scale + ridge);
        bool ok = true;
        for (std::size_t i = 0; i < n && ok; ++i) {
            for (std::size_t j = 0; j <= i; ++j) {
                double s = h[i][j] + ((i == j) ? ridge : 0.0);
                for (std::size_t k = 0; k < j; ++k) {
                    s -= l[i][k] * l[j][k];
                }
                if (i == j) {
                    ok = std::isfinite(s) && (s > piv_floor);
                    l[i][i] = ok ? std::sqrt(s) : 1.0;
                } else {
                    l[i][j] = s / l[j][j];
                }
            }
        }
        if (!ok) {
            continue;
        }
        Vec8 y{};
        for (std::size_t i = 0; i < n; ++i) {
            double s = g[i];
            for (std::size_t k = 0; k < i; ++k) {
                s -= l[i][k] * y[k];
            }
            y[i] = s / l[i][i];
        }
        double slope = 0.0;
        for (std::size_t i = n; i-- > 0;) {
            double s = y[i];
            for (std::size_t k = i + 1; k < n; ++k) {
                s -= l[k][i] * step[k];
            }
            step[i] = s / l[i][i];
            ok = ok && std::isfinite(step[i]);
            slope += g[i] * step[i];
        }
        if (ok && std::isfinite(slope) && slope > 0.0) {
            return slope;
        }
    }
    double slope = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        step[i] = g[i];
        slope += g[i] * g[i];
    }
    return slope;
}

inline void kl_along_ray(
    const double* HYDRA3_BEP_RESTRICT log_p,
    const double* HYDRA3_BEP_RESTRICT scores,
    std::size_t nv,
    double scale,
    double* HYDRA3_BEP_RESTRICT p_out,
    double& kl_out,
    double& dkl_out
) noexcept {
    for (std::size_t i = 0; i < nv; ++i) {
        p_out[i] = log_p[i] + scale * scores[i];
    }
    const double log_z = softmax_logz(p_out, nv);
    double mean_g = 0.0, var_g = 0.0;
    for (std::size_t i = 0; i < nv; ++i) {
        mean_g += p_out[i] * scores[i];
    }
    kl_out = std::max(0.0, scale * mean_g - log_z);
    for (std::size_t i = 0; i < nv; ++i) {
        const double c = scores[i] - mean_g;
        var_g += p_out[i] * c * c;
    }
    dkl_out = scale * std::max(0.0, var_g);
}

inline double eval_dual_vg(
    const DualCtx& c,
    const Vec8& lam,
    double* HYDRA3_BEP_RESTRICT p_out,
    DualState& st
) noexcept {
    std::memcpy(p_out, c.log_p, c.nv * sizeof(double));
    for (std::size_t a = 0; a < c.na; ++a) {
        const double* HYDRA3_BEP_RESTRICT row = c.phi_a + a * c.stride;
        for (std::size_t i = 0; i < c.nv; ++i) {
            p_out[i] += lam[a] * row[i];
        }
    }
    double val = softmax_logz(p_out, c.nv), g2 = 0.0;
    for (std::size_t a = 0; a < c.na; ++a) {
        const double* HYDRA3_BEP_RESTRICT row = c.phi_a + a * c.stride;
        double mu = 0.0;
        for (std::size_t i = 0; i < c.nv; ++i) {
            mu += p_out[i] * row[i];
        }
        st.mu[a] = mu;
        const double arg = c.logit_q[a] - lam[a] * c.inv_tau[a];
        stable_sigmoid(arg, st.q[a], st.one_m_q[a]);
        const double sp =
            (arg > 0.0) ? (arg + std::log1p(std::exp(-arg))) : std::log1p(std::exp(arg));
        val += c.tau[a] * (c.log_1m[a] + sp);
        st.grad[a] = mu - st.q[a];
        g2 += st.grad[a] * st.grad[a];
    }
    st.val = val;
    return std::sqrt(g2);
}

inline void eval_hessian(
    const DualCtx& c,
    const double* HYDRA3_BEP_RESTRICT p_cur,
    const DualState& st,
    double* HYDRA3_BEP_RESTRICT w_diff,
    Mat8& h
) noexcept {
    for (std::size_t a = 0; a < c.na; ++a) {
        const double* HYDRA3_BEP_RESTRICT ra = c.phi_a + a * c.stride;
        for (std::size_t i = 0; i < c.nv; ++i) {
            w_diff[i] = p_cur[i] * (ra[i] - st.mu[a]);
        }
        for (std::size_t b = 0; b <= a; ++b) {
            const double* HYDRA3_BEP_RESTRICT rb = c.phi_a + b * c.stride;
            double cov = 0.0;
            for (std::size_t i = 0; i < c.nv; ++i) {
                cov += w_diff[i] * (rb[i] - st.mu[b]);
            }
            if (a == b) {
                cov = std::max(0.0, cov) + st.q[a] * st.one_m_q[a] * c.inv_tau[a];
            }
            h[a][b] = h[b][a] = cov;
        }
    }
}

}  // namespace detail

// Solve M-D Bernoulli-deviance trust-region EP for a single root.
// `phi` layout is constraint-major `[m_constraints, k_worlds]` (`phi[d * k_worlds + k]`).
template <typename PhiT>
    requires(std::same_as<PhiT, double> || std::same_as<PhiT, std::uint8_t>)
inline BernoulliEpOneResult solve_bernoulli_ep_one(
    const double* p_prior,
    const PhiT* phi,
    int k_worlds,
    int m_constraints,
    const double* q_target,
    const double* tau,
    double eta_ess,
    double* delta_lw,
    int max_iter = 40,
    double tol = 1.0e-12,
    double* p_tilde_out = nullptr
) noexcept {
    BernoulliEpOneResult res{};
    auto fail = [&]() noexcept {
        if (delta_lw != nullptr && k_worlds > 0) {
            std::fill_n(delta_lw, k_worlds, 0.0);
        }
        if (p_tilde_out != nullptr && k_worlds > 0) {
            std::fill_n(p_tilde_out, k_worlds, 0.0);
        }
        return res;
    };
    if (p_prior == nullptr || k_worlds <= 0 || m_constraints < 0 ||
        m_constraints > kMaxConstraints || max_iter < 1 || tol <= 0.0 || !std::isfinite(tol) ||
        std::isnan(eta_ess) || eta_ess < 0.0 ||
        (m_constraints > 0 && (phi == nullptr || q_target == nullptr || tau == nullptr))) {
        return fail();
    }
    const auto kw = static_cast<std::size_t>(k_worlds),
               mc = static_cast<std::size_t>(m_constraints);
    detail::Vec8 q_clip{}, tau_arr{};
    for (std::size_t d = 0; d < mc; ++d) {
        if (!std::isfinite(q_target[d]) || q_target[d] < 0.0 || q_target[d] > 1.0 ||
            !std::isfinite(tau[d]) || tau[d] < 0.0) {
            return fail();
        }
        q_clip[d] = std::clamp(q_target[d], kDefaultQEps, 1.0 - kDefaultQEps);
        tau_arr[d] = tau[d];
    }

    const bool use_stack = (k_worlds <= kStackMaxWorlds);
    alignas(64) double stack_mem[(6 + kMaxConstraints) * kStackMaxWorlds];
    std::size_t stack_idx[kStackMaxWorlds];
    detail::AlignedBuf<double> heap_mem;
    detail::AlignedBuf<std::size_t> heap_idx;
    if (!use_stack) {
        const std::size_t alloc_stride = (kw + 7U) & ~std::size_t{7U};
        if (!heap_mem.alloc((6U + mc) * alloc_stride) || !heap_idx.alloc(kw)) {
            return fail();
        }
    }
    double* const base = use_stack ? stack_mem : heap_mem.ptr;
    std::size_t* const vidx = use_stack ? stack_idx : heap_idx.ptr;

    // Max-scaled normalization handles subnormal (~1e-320) and overflowing (~1e308) priors.
    double max_p = 0.0;
    for (std::size_t k = 0; k < kw; ++k) {
        const double pk = p_prior[k];
        if (!std::isfinite(pk) || pk < 0.0) {
            return fail();
        }
        if (pk > max_p) {
            max_p = pk;
        }
    }
    if (!(max_p > 0.0)) {
        return fail();
    }
    std::size_t nv = 0;
    double sum_scaled = 0.0;
    for (std::size_t k = 0; k < kw; ++k) {
        if (p_prior[k] > 0.0) {
            const double ps = p_prior[k] / max_p;
            if (ps > 0.0) {
                vidx[nv] = k;
                base[nv] = ps;
                sum_scaled += ps;
                ++nv;
            }
        }
    }
    if (nv == 0 || !(sum_scaled > 0.0) || !std::isfinite(sum_scaled)) {
        return fail();
    }
    const double inv_ss = 1.0 / sum_scaled;
    std::size_t nv_kept = 0;
    for (std::size_t i = 0; i < nv; ++i) {
        const double pi = base[i] * inv_ss;
        if (pi > 0.0) {
            vidx[nv_kept] = vidx[i];
            base[nv_kept] = pi;
            ++nv_kept;
        }
    }
    nv = nv_kept;
    if (nv == 0) {
        return fail();
    }

    const bool all_valid = (nv == kw);
    const std::size_t vs = (nv + 7U) & ~std::size_t{7U};
    double *p_v = base, *log_p = p_v + vs, *p_best = log_p + vs, *p_trial = p_best + vs;
    double *scores = p_trial + vs, *w_diff = scores + vs, *phi_a = w_diff + vs;

    double s2_before = 0.0;
    for (std::size_t i = 0; i < nv; ++i) {
        p_best[i] = p_v[i];
        log_p[i] = std::log(p_v[i]);
        s2_before += p_v[i] * p_v[i];
    }
    res.n_valid = static_cast<int>(nv);
    res.ess_before = 1.0 / std::max(s2_before, 1.0e-30);

    detail::DualCtx ctx{log_p, phi_a, vs, nv, 0, {}, {}, {}, {}};
    std::array<std::size_t, kMaxConstraints> act_cols{};
    double const_primal = 0.0;
    for (std::size_t d = 0; d < mc; ++d) {
        const PhiT* row = phi + d * kw;
        if constexpr (std::same_as<PhiT, double>) {
            for (std::size_t k = 0; k < kw; ++k) {
                const double raw = row[k];
                if (!std::isfinite(raw) || raw < -1.0e-12 || raw > 1.0 + 1.0e-12) {
                    return fail();
                }
            }
        }
        double* dst = phi_a + ctx.na * vs;
        double mu0 = 0.0, var0 = 0.0;
        for (std::size_t i = 0; i < nv; ++i) {
            dst[i] = detail::phi_unit(row[all_valid ? i : vidx[i]]);
            mu0 += p_v[i] * dst[i];
        }
        for (std::size_t i = 0; i < nv; ++i) {
            const double diff = dst[i] - mu0;
            var0 += p_v[i] * diff * diff;
        }
        res.mu_prior[d] = res.mu_tilde[d] = mu0;
        const double inv_t = (tau_arr[d] > 0.0) ? (1.0 / tau_arr[d]) : 0.0;
        if (tau_arr[d] > 0.0 && std::isfinite(inv_t) && var0 > 1.0e-15) {
            const std::size_t a = ctx.na++;
            act_cols[a] = d;
            ctx.tau[a] = tau_arr[d];
            ctx.inv_tau[a] = inv_t;
            ctx.log_1m[a] = std::log(1.0 - q_clip[d]);
            ctx.logit_q[a] = std::log(q_clip[d]) - ctx.log_1m[a];
        } else if (tau_arr[d] > 0.0) {
            const_primal += tau_arr[d] * detail::bernoulli_kl(mu0, q_clip[d]);
        }
    }

    res.n_active = static_cast<int>(ctx.na);
    detail::Vec8 lam_a{};
    detail::DualState st{};
    double gnorm = 0.0;
    bool converged = true;
    int iters = 0;
    if (ctx.na > 0) {
        detail::DualState cst{};
        detail::Mat8 h_mat{};
        detail::Vec8 step{}, cand{};
        gnorm = detail::eval_dual_vg(ctx, lam_a, p_best, st);
        for (int it = 1; it <= max_iter && gnorm > tol; ++it) {
            iters = it;
            detail::eval_hessian(ctx, p_best, st, w_diff, h_mat);
            const double slope = detail::solve_spd_step(h_mat, st.grad, ctx.na, step);
            double lr = 1.0;
            bool accepted = false;
            for (int ls = 0; ls < 40; ++ls, lr *= 0.5) {
                bool ok = true;
                for (std::size_t a = 0; a < ctx.na; ++a) {
                    cand[a] = lam_a[a] - lr * step[a];
                    ok = ok && std::isfinite(cand[a]);
                }
                if (!ok) {
                    continue;
                }
                const double cgn = detail::eval_dual_vg(ctx, cand, p_trial, cst);
                const bool armijo = std::isfinite(cst.val) &&
                    (cst.val <= st.val - 1.0e-4 * lr * std::max(slope, 0.0) ||
                     (gnorm <= 1.0e-7 && cgn < 0.5 * gnorm &&
                      cst.val <= st.val + 1.0e-14 * (1.0 + std::abs(st.val))));
                if (armijo) {
                    lam_a = cand;
                    st = cst;
                    gnorm = cgn;
                    std::swap(p_best, p_trial);
                    accepted = true;
                    break;
                }
            }
            if (!accepted) {
                break;
            }
        }
        converged = (gnorm <= tol);
        for (std::size_t a = 0; a < ctx.na; ++a) {
            res.lam[act_cols[a]] = lam_a[a];
        }
    }

    double kl_uncon = 0.0, primal_obj = const_primal;
    if (ctx.na > 0) {
        std::fill_n(scores, nv, 0.0);
        for (std::size_t a = 0; a < ctx.na; ++a) {
            const double* row = phi_a + a * vs;
            for (std::size_t i = 0; i < nv; ++i) {
                scores[i] += lam_a[a] * row[i];
            }
        }
        double dk = 0.0;
        detail::kl_along_ray(log_p, scores, nv, 1.0, p_best, kl_uncon, dk);
        primal_obj += kl_uncon;
        for (std::size_t a = 0; a < ctx.na; ++a) {
            const double* row = phi_a + a * vs;
            double mu_a = 0.0;
            for (std::size_t i = 0; i < nv; ++i) {
                mu_a += p_best[i] * row[i];
            }
            primal_obj += ctx.tau[a] * detail::bernoulli_kl(mu_a, q_clip[act_cols[a]]);
        }
    }

    bool tr_active = false;
    double tr_scale = 1.0, kl_div = kl_uncon;
    if (ctx.na > 0 && std::isfinite(eta_ess) && kl_uncon > eta_ess) {
        tr_active = true;
        if (eta_ess <= 0.0) {
            tr_scale = kl_div = 0.0;
            std::memcpy(p_best, p_v, nv * sizeof(double));
        } else {
            constexpr int kMaxRayIters = 72;
            constexpr double kEps = std::numeric_limits<double>::epsilon();
            const double err_tol = 1.0e-13 * std::max(1.0e-12, eta_ess);
            double lo = 0.0, hi = 1.0, s_eval = 0.0;
            double s_cur = std::clamp(
                std::sqrt(eta_ess / std::max(kl_uncon, 1.0e-30)),
                1.0e-12,
                1.0 - 1.0e-12
            );
            for (int bi = 0; bi < kMaxRayIters; ++bi) {
                s_eval = s_cur;
                double kv = 0.0, dkv = 0.0;
                detail::kl_along_ray(log_p, scores, nv, s_cur, p_best, kv, dkv);
                const double err = kv - eta_ess;
                (err > 0.0 ? hi : lo) = s_cur;
                kl_div = kv;
                if ((err <= 0.0 && -err <= err_tol) ||
                    (hi - lo) <= 4.0 * kEps * std::max(1.0e-12, hi)) {
                    break;
                }
                if (err > 0.0 && err <= err_tol && dkv > 1.0e-18) {
                    const double nudge =
                        std::max(2.0 * (err / dkv), 8.0 * kEps * std::max(1.0e-12, s_cur));
                    const double sn = s_cur - nudge;
                    s_cur = (sn > lo && sn < hi) ? sn : (0.5 * (lo + hi));
                } else if (bi < 16 && dkv > 1.0e-18) {
                    const double sn = s_cur - err / dkv;
                    s_cur = (sn > lo && sn < hi) ? sn : (0.5 * (lo + hi));
                } else {
                    s_cur = 0.5 * (lo + hi);
                }
            }
            if (kl_div > eta_ess) {
                s_eval = lo;
                double dk = 0.0;
                detail::kl_along_ray(log_p, scores, nv, s_eval, p_best, kl_div, dk);
            }
            tr_scale = s_eval;
        }
    }

    if (ctx.na > 0) {
        for (std::size_t d = 0; d < mc; ++d) {
            const PhiT* row = phi + d * kw;
            double mu = 0.0;
            for (std::size_t i = 0; i < nv; ++i) {
                mu += p_best[i] * detail::phi_unit(row[all_valid ? i : vidx[i]]);
            }
            res.mu_tilde[d] = mu;
        }
        for (std::size_t a = 0; a < ctx.na; ++a) {
            res.lam_eff[act_cols[a]] = tr_scale * res.lam[act_cols[a]];
        }
    }
    if (delta_lw != nullptr) {
        std::fill_n(delta_lw, kw, 0.0);
        if (ctx.na > 0 && tr_scale > 0.0) {
            for (std::size_t a = 0; a < ctx.na; ++a) {
                const std::size_t d = act_cols[a];
                const PhiT* row = phi + d * kw;
                for (std::size_t k = 0; k < kw; ++k) {
                    delta_lw[k] += res.lam_eff[d] * detail::phi_unit(row[k]);
                }
            }
        }
    }
    if (p_tilde_out != nullptr) {
        std::fill_n(p_tilde_out, kw, 0.0);
        for (std::size_t i = 0; i < nv; ++i) {
            p_tilde_out[vidx[i]] = p_best[i];
        }
    }

    double s2_after = 0.0;
    for (std::size_t i = 0; i < nv; ++i) {
        s2_after += p_best[i] * p_best[i];
    }
    res.duality_gap = std::abs(primal_obj + (st.val - const_primal));
    res.kl_unconstrained = kl_uncon;
    res.kl_div = kl_div;
    res.ess_after = 1.0 / std::max(s2_after, 1.0e-30);
    res.ess_ratio = res.ess_after / static_cast<double>(nv);
    res.ray_scale = tr_scale;
    res.grad_norm = gnorm;
    res.iters = iters;
    res.trust_region_active = tr_active;
    res.converged = converged;
    return res;
}

// Root-parallel slice solver over [g_begin, g_end) with zero shared mutable state.
template <typename PhiT>
    requires(std::same_as<PhiT, double> || std::same_as<PhiT, std::uint8_t>)
inline BernoulliEpBatchSummary solve_bernoulli_ep_batch(
    const BernoulliEpBatchView<PhiT>& b,
    const BernoulliEpConfig& cfg,
    int g_begin,
    int g_end
) noexcept {
    BernoulliEpBatchSummary s{};
    if (b.n_roots <= 0 || b.k_worlds <= 0) {
        return s;
    }
    const int lo = std::max(0, g_begin);
    const int hi = std::min(b.n_roots, g_end);
    if (lo >= hi) {
        return s;
    }
    const auto ku = static_cast<std::size_t>(b.k_worlds);
    auto zero_root = [&](int g) noexcept {
        const auto gu = static_cast<std::size_t>(g);
        if (b.delta_lw != nullptr) {
            std::fill_n(b.delta_lw + gu * ku, ku, 0.0);
        }
        if (b.p_tilde != nullptr) {
            std::fill_n(b.p_tilde + gu * ku, ku, 0.0);
        }
        if (b.results != nullptr) {
            b.results[g] = BernoulliEpOneResult{};
        }
    };
    if (b.m_stride < 0 || b.m_stride > kMaxConstraints) {
        for (int g = lo; g < hi; ++g) {
            zero_root(g);
            ++s.n_roots_solved;
        }
        return s;
    }
    const bool tau_scalar_bad =
        (b.tau == nullptr) && (!std::isfinite(b.tau_scalar) || b.tau_scalar < 0.0);
    detail::Vec8 tau_buf{};
    if (b.tau == nullptr && !tau_scalar_bad) {
        std::fill_n(tau_buf.data(), b.m_stride, b.tau_scalar);
    }
    const auto mu = static_cast<std::size_t>(b.m_stride);
    for (int g = lo; g < hi; ++g) {
        const auto gu = static_cast<std::size_t>(g);
        const int mg = (b.m_per_root != nullptr) ? b.m_per_root[g] : b.m_stride;
        if (tau_scalar_bad || mg < 0 || mg > b.m_stride) {
            zero_root(g);
            ++s.n_roots_solved;
            continue;
        }
        const double* pg = (b.p_prior != nullptr) ? (b.p_prior + gu * ku) : nullptr;
        const PhiT* phig = (b.phi != nullptr) ? (b.phi + gu * mu * ku) : nullptr;
        const double* qg = (b.q_target != nullptr) ? (b.q_target + gu * mu) : nullptr;
        const double* tg =
            (b.tau == nullptr) ? tau_buf.data() : (b.tau_per_root ? (b.tau + gu * mu) : b.tau);
        double* dlwg = (b.delta_lw != nullptr) ? (b.delta_lw + gu * ku) : nullptr;
        double* ptg = (b.p_tilde != nullptr) ? (b.p_tilde + gu * ku) : nullptr;
        const auto r = solve_bernoulli_ep_one(
            pg,
            phig,
            b.k_worlds,
            mg,
            qg,
            tg,
            cfg.eta_ess,
            dlwg,
            cfg.max_iter,
            cfg.tol,
            ptg
        );
        if (b.results != nullptr) {
            b.results[g] = r;
        }
        ++s.n_roots_solved;
        s.n_converged += r.converged ? 1 : 0;
        s.n_tr_active += r.trust_region_active ? 1 : 0;
        s.kl_sum += r.kl_div;
        s.ess_ratio_sum += r.ess_ratio;
        if (std::isnan(r.duality_gap) || r.duality_gap > s.max_duality_gap) {
            s.max_duality_gap = r.duality_gap;
        }
    }
    return s;
}

template <typename PhiT>
    requires(std::same_as<PhiT, double> || std::same_as<PhiT, std::uint8_t>)
inline BernoulliEpBatchSummary solve_bernoulli_ep_batch(
    const BernoulliEpBatchView<PhiT>& b,
    const BernoulliEpConfig& cfg = {}
) noexcept {
    return solve_bernoulli_ep_batch(b, cfg, 0, b.n_roots);
}

#undef HYDRA3_BEP_RESTRICT

}  // namespace hydra3::v8_bep
