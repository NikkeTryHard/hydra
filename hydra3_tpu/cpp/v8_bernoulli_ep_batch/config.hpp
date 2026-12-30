#pragma once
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

#if defined(__GNUC__) || defined(__clang__)
#define HYDRA3_BEP_RESTRICT __restrict__
#else
#define HYDRA3_BEP_RESTRICT
#endif

namespace hydra3::v8_bep {

inline constexpr int kMaxConstraints = 8;
inline constexpr int kStackMaxWorlds = 512;
inline constexpr double kDefaultQEps = 1.0e-12;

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

}  // namespace hydra3::v8_bep
