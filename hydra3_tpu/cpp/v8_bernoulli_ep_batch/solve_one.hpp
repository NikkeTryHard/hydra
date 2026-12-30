#pragma once
#include "dual_solver.hpp"

namespace hydra3::v8_bep {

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

}  // namespace hydra3::v8_bep
