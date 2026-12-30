#pragma once

#include "nb_common.hpp"
#include "nb_views.hpp"
#include "nb_work_pool_cache.hpp"
#include "v8_bernoulli_ep_batch.hpp"

namespace hydra3::tpu_nb {

struct BernoulliEpBatchOutputs {
    double* delta_lw = nullptr;
    double* lam_eff = nullptr;
    double* kl_div = nullptr;
    double* ess_ratio = nullptr;
    std::uint8_t* tr_active = nullptr;
    std::uint8_t* converged = nullptr;
};

template <typename PhiT>
void run_bernoulli_ep_batch_typed(
    const hydra3::v8_bep::BernoulliEpBatchView<PhiT>& base_view,
    const hydra3::v8_bep::BernoulliEpConfig& cfg,
    int pool_threads,
    const BernoulliEpBatchOutputs& out_ptrs
) {
    const int G = base_view.n_roots;
    const int K = base_view.k_worlds;
    if (G <= 0 || K <= 0) {
        return;
    }
    const auto gu = static_cast<std::size_t>(G);
    const auto mu = static_cast<std::size_t>(base_view.m_stride);
    std::vector<hydra3::v8_bep::BernoulliEpOneResult> results(gu);

    hydra3::v8_bep::BernoulliEpBatchView<PhiT> view = base_view;
    view.delta_lw = out_ptrs.delta_lw;
    view.p_tilde = nullptr;
    view.results = results.data();

    auto worker = [&](int lo, int hi) noexcept {
        (void)hydra3::v8_bep::solve_bernoulli_ep_batch(view, cfg, lo, hi);
        for (int g = lo; g < hi; ++g) {
            const auto g_idx = static_cast<std::size_t>(g);
            const auto& r = results[g_idx];
            if (mu > 0U) {
                double* lam_dst = out_ptrs.lam_eff + g_idx * mu;
                for (std::size_t d = 0U; d < mu; ++d) {
                    lam_dst[d] = r.lam_eff[d];
                }
            }
            out_ptrs.kl_div[g_idx] = r.kl_div;
            out_ptrs.ess_ratio[g_idx] = r.ess_ratio;
            out_ptrs.tr_active[g_idx] = r.trust_region_active ? 1U : 0U;
            out_ptrs.converged[g_idx] = r.converged ? 1U : 0U;
        }
    };

    nb::gil_scoped_release release;
    if (G >= 16 && pool_threads > 1) {
        JointDfaPoolLease lease(pool_threads);
        const int eff_threads = std::min(pool_threads, G);
        const std::size_t raw_chunk = gu / (static_cast<std::size_t>(eff_threads) * 4U);
        const int chunk = static_cast<int>(std::clamp<std::size_t>(raw_chunk, 1U, 4U));
        lease.pool->parallel_for_dynamic(G, chunk, worker);
    } else {
        worker(0, G);
    }
}

inline nb::dict bernoulli_ep_batch_py(
    nb::ndarray<const double, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu> p_prior_f64,
    nb::ndarray<nb::ro, nb::shape<-1, -1, -1>, nb::c_contig, nb::device::cpu> phi_u8_or_f64,
    nb::ndarray<const double, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu> q_target_f64,
    nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> m_per_root_i32,
    double tau_scalar,
    double eta_ess,
    int max_iter,
    double tol,
    int num_threads
) {
    static_assert(std::same_as<int, std::int32_t>, "int must match int32_t");
    constexpr auto kMaxInt = static_cast<std::size_t>(std::numeric_limits<int>::max());
    const std::size_t gu = p_prior_f64.shape(0);
    const std::size_t ku = p_prior_f64.shape(1);
    const std::size_t mu = phi_u8_or_f64.shape(1);
    if (gu > kMaxInt || ku > kMaxInt || mu > kMaxInt) {
        throw std::invalid_argument("bernoulli_ep_batch: tensor dimension exceeds int range");
    }
    if (phi_u8_or_f64.shape(0) != gu || phi_u8_or_f64.shape(2) != ku) {
        throw std::invalid_argument(
            "bernoulli_ep_batch: phi_u8_or_f64 must have shape (G, M_stride, K)"
        );
    }
    if (mu > static_cast<std::size_t>(hydra3::v8_bep::kMaxConstraints)) {
        throw std::invalid_argument("bernoulli_ep_batch: M_stride must satisfy 0 <= M_stride <= 8");
    }
    const int G = static_cast<int>(gu);
    const int K = static_cast<int>(ku);
    const int M_stride = static_cast<int>(mu);
    if (q_target_f64.shape(0) != gu || q_target_f64.shape(1) != mu) {
        throw std::invalid_argument(
            "bernoulli_ep_batch: q_target_f64 must have shape (G, M_stride)"
        );
    }
    if (m_per_root_i32.shape(0) != gu) {
        throw std::invalid_argument("bernoulli_ep_batch: m_per_root_i32 length must equal G");
    }
    if (!std::isfinite(tau_scalar) || tau_scalar <= 0.0) {
        throw std::invalid_argument("bernoulli_ep_batch: tau_scalar must be finite and > 0");
    }
    if (std::isnan(eta_ess) || eta_ess < 0.0) {
        throw std::invalid_argument("bernoulli_ep_batch: eta_ess must be >= 0 or +inf");
    }
    if (max_iter < 1) {
        throw std::invalid_argument("bernoulli_ep_batch: max_iter must be >= 1");
    }
    if (!std::isfinite(tol) || tol <= 0.0) {
        throw std::invalid_argument("bernoulli_ep_batch: tol must be finite and > 0");
    }
    if (num_threads < 0) {
        throw std::invalid_argument("bernoulli_ep_batch: num_threads must be >= 0");
    }

    static_assert(sizeof(bool) == 1U, "bool must be 1 byte");
    const auto phi_dt = phi_u8_or_f64.dtype();
    const bool phi_scalar_lane = (phi_dt.lanes == 1U);
    const bool phi_is_u8 = phi_scalar_lane && (phi_dt.bits == 8U) &&
        (phi_dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::UInt) ||
         phi_dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Bool));
    const bool phi_is_f64 = phi_scalar_lane && (phi_dt.bits == 64U) &&
        (phi_dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Float));
    if (!phi_is_u8 && !phi_is_f64) {
        throw std::invalid_argument(
            "bernoulli_ep_batch: phi_u8_or_f64 must have scalar uint8, bool, or float64 dtype"
        );
    }

    const int* m_ptr = m_per_root_i32.data();
    for (int g = 0; g < G; ++g) {
        if (m_ptr[g] < 0 || m_ptr[g] > M_stride) {
            throw std::invalid_argument(
                "bernoulli_ep_batch: m_per_root_i32 entries must satisfy 0 <= m <= M_stride"
            );
        }
    }

    const unsigned hw_raw = std::thread::hardware_concurrency();
    const int hw_cap = (hw_raw > 0U)
        ? static_cast<int>(
              std::min<unsigned>(hw_raw, static_cast<unsigned>(std::numeric_limits<int>::max()))
          )
        : 1;
    const int pool_threads =
        (num_threads == 0) ? std::min(hw_cap, 18) : std::min(num_threads, hw_cap);

    auto delta_lw_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu * ku));
    auto lam_eff_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu * mu));
    auto kl_div_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu));
    auto ess_ratio_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu));
    auto tr_active_buf = std::make_unique<std::uint8_t[]>(std::max<std::size_t>(1U, gu));
    auto converged_buf = std::make_unique<std::uint8_t[]>(std::max<std::size_t>(1U, gu));

    const BernoulliEpBatchOutputs out_ptrs{
        delta_lw_buf.get(),
        lam_eff_buf.get(),
        kl_div_buf.get(),
        ess_ratio_buf.get(),
        tr_active_buf.get(),
        converged_buf.get(),
    };
    const hydra3::v8_bep::BernoulliEpConfig cfg{eta_ess, max_iter, tol};

    if (phi_is_u8) {
        hydra3::v8_bep::BernoulliEpBatchView<std::uint8_t> view{};
        view.p_prior = p_prior_f64.data();
        view.phi =
            (M_stride > 0) ? static_cast<const std::uint8_t*>(phi_u8_or_f64.data()) : nullptr;
        view.q_target = (M_stride > 0) ? q_target_f64.data() : nullptr;
        view.tau = nullptr;
        view.m_per_root = m_ptr;
        view.n_roots = G;
        view.k_worlds = K;
        view.m_stride = M_stride;
        view.tau_scalar = tau_scalar;
        view.tau_per_root = false;
        run_bernoulli_ep_batch_typed(view, cfg, pool_threads, out_ptrs);
    } else {
        hydra3::v8_bep::BernoulliEpBatchView<double> view{};
        view.p_prior = p_prior_f64.data();
        view.phi = (M_stride > 0) ? static_cast<const double*>(phi_u8_or_f64.data()) : nullptr;
        view.q_target = (M_stride > 0) ? q_target_f64.data() : nullptr;
        view.tau = nullptr;
        view.m_per_root = m_ptr;
        view.n_roots = G;
        view.k_worlds = K;
        view.m_stride = M_stride;
        view.tau_scalar = tau_scalar;
        view.tau_per_root = false;
        run_bernoulli_ep_batch_typed(view, cfg, pool_threads, out_ptrs);
    }

    nb::dict out;
    out["delta_lw_f64"] = wrap_owned_nd(delta_lw_buf, {gu, ku});
    out["lam_eff_f64"] = wrap_owned_nd(lam_eff_buf, {gu, mu});
    out["kl_div_f64"] = wrap_owned_nd(kl_div_buf, {gu});
    out["ess_ratio_f64"] = wrap_owned_nd(ess_ratio_buf, {gu});
    out["tr_active_u8"] = wrap_owned_nd(tr_active_buf, {gu});
    out["converged_u8"] = wrap_owned_nd(converged_buf, {gu});
    return out;
}

}  // namespace hydra3::tpu_nb
