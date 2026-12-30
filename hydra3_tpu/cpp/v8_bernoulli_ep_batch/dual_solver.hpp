#pragma once
#include "config.hpp"

namespace hydra3::v8_bep {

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

}  // namespace hydra3::v8_bep
