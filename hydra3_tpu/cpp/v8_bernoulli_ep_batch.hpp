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

// clang-format off
#include "v8_bernoulli_ep_batch/config.hpp"
#include "v8_bernoulli_ep_batch/dual_solver.hpp"
#include "v8_bernoulli_ep_batch/solve_one.hpp"
#include "v8_bernoulli_ep_batch/solve_batch.hpp"
// clang-format on

#undef HYDRA3_BEP_RESTRICT
