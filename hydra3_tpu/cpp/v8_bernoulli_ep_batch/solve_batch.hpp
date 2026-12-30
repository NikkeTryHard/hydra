#pragma once
#include "solve_one.hpp"

namespace hydra3::v8_bep {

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

}  // namespace hydra3::v8_bep
