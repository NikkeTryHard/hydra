#pragma once

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <random>
#include <vector>

#include "hydra3/arena.hpp"

namespace hydra3::test_gc {

extern int g_failures;
inline constexpr double kStepH = 1e-5;
inline constexpr double kGradTol = 1e-6;

inline std::vector<float> make_rand(
    std::mt19937_64& rng,
    std::size_t n,
    float lo = -0.8f,
    float hi = 0.8f
) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> out(n);
    for (float& v : out) {
        v = dist(rng);
    }
    return out;
}

template <typename T>
inline void h2d(T* dst, const std::vector<T>& src) {
    if (!src.empty()) {
        hydra3::cuda_check(
            cudaMemcpy(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice),
            "gradcheck h2d"
        );
    }
}

template <typename T>
inline std::vector<T> d2h(const T* src, std::size_t n) {
    std::vector<T> out(n);
    if (n > 0U) {
        hydra3::cuda_check(
            cudaMemcpy(out.data(), src, n * sizeof(T), cudaMemcpyDeviceToHost),
            "gradcheck d2h"
        );
    }
    return out;
}

inline double exact_gelu_f64(double x) {
    return 0.5 * x * (1.0 + std::erf(x * 0.7071067811865475244));
}

inline bool check_grad_vec_tol(
    const char* name,
    const std::vector<float>& got,
    const std::vector<double>& ref,
    const std::vector<std::size_t>& indices,
    double tol
) {
    double max_err = 0.0;
    double max_ratio = 0.0;
    std::size_t worst_idx = 0U;
    double worst_got = 0.0;
    double worst_ref = 0.0;
    for (std::size_t k = 0; k < indices.size(); ++k) {
        const std::size_t idx = indices[k];
        const double g = static_cast<double>(got[idx]);
        const double r = ref[k];
        const double err = std::fabs(g - r);
        const double denom = 1.0 + std::fabs(r);
        const double ratio = err / denom;
        if (ratio > max_ratio || !std::isfinite(err)) {
            max_ratio = std::isfinite(err) ? ratio : 1e9;
            max_err = err;
            worst_idx = idx;
            worst_got = g;
            worst_ref = r;
        }
    }
    const bool ok = (max_ratio <= tol);
    std::printf(
        "  [%s] %-26s checked=%zu max_err=%.2e max_rel=%.2e (idx=%zu got=%.7f fd=%.7f)\n",
        ok ? "PASS" : "FAIL",
        name,
        indices.size(),
        max_err,
        max_ratio,
        worst_idx,
        worst_got,
        worst_ref
    );
    if (!ok) {
        ++g_failures;
    }
    return ok;
}

inline bool check_grad_vec(
    const char* name,
    const std::vector<float>& got,
    const std::vector<double>& ref,
    const std::vector<std::size_t>& indices
) {
    return check_grad_vec_tol(name, got, ref, indices, kGradTol);
}

inline std::vector<std::size_t> all_indices(std::size_t n) {
    std::vector<std::size_t> idx(n);
    for (std::size_t i = 0; i < n; ++i) {
        idx[i] = i;
    }
    return idx;
}

inline std::vector<std::size_t> sample_indices(
    std::size_t n,
    std::size_t count,
    std::mt19937_64& rng
) {
    if (n <= count) {
        return all_indices(n);
    }
    std::vector<std::size_t> out;
    out.reserve(count);
    std::uniform_int_distribution<std::size_t> dist(0U, n - 1U);
    for (std::size_t i = 0; i < count; ++i) {
        out.push_back(dist(rng));
    }
    return out;
}

void test_ln_bwd(std::mt19937_64& rng);
void test_cat2_ln_bwd(std::mt19937_64& rng);
void test_gather_pair_ln_bwd(std::mt19937_64& rng);
void test_elementwise_and_small_bwd(std::mt19937_64& rng);
void test_attn_bwd(std::mt19937_64& rng);
void test_fused_desc_edit_bwd(std::mt19937_64& rng, bool is_edit);
void test_ppo_bc_loss_bwd(std::mt19937_64& rng, bool bc_mode, bool train_value_in_bc = false);
void run_v7_gradchecks(std::mt19937_64& rng);

}  // namespace hydra3::test_gc
