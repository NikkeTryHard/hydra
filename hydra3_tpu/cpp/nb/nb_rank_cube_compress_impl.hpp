#pragma once

#include "nb_common.hpp"
#include "nb_parse_common.hpp"
#include "nb_rank_cube_helpers.hpp"
#include "nb_views.hpp"
#include "nb_work_pool_cache.hpp"
#include "v8_rank_cube_batch.hpp"

namespace hydra3::tpu_nb {

inline nb::dict rank_cube_compress_batch_py(
    nb::ndarray<const double, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu> p_in_f64,
    nb::ndarray<const double, nb::shape<-1, -1, -1>, nb::c_contig, nb::device::cpu> phi_in_f64,
    const std::optional<RankCubeMaskNd>& valid_mask_opt,
    const std::optional<RankCubeMaskNd>& rare_mask_opt,
    std::int32_t k_target,
    bool rank_cap_mode,
    std::int32_t prefix_k,
    double tol,
    std::uint64_t seed,
    std::int32_t num_threads,
    const nb::object& root_seeds_u64
) {
    static_assert(std::same_as<int, std::int32_t>, "int must match int32_t");
    constexpr auto kMaxInt = static_cast<std::size_t>(std::numeric_limits<int>::max());
    const std::size_t gu = p_in_f64.shape(0);
    const std::size_t ku = p_in_f64.shape(1);
    const std::size_t du = phi_in_f64.shape(2);
    if (gu > kMaxInt) {
        throw std::invalid_argument("rank_cube_compress_batch: G exceeds int32 range");
    }
    if (phi_in_f64.shape(0) != gu || phi_in_f64.shape(1) != ku) {
        throw std::invalid_argument(
            "rank_cube_compress_batch: phi_in_f64 must have shape (G, K, D)"
        );
    }
    if (ku > static_cast<std::size_t>(hydra3::tpu::v8::kMaxRankCubeWorlds)) {
        throw std::invalid_argument("rank_cube_compress_batch: K must satisfy 0 <= K <= 256");
    }
    if (du > static_cast<std::size_t>(hydra3::tpu::v8::kMaxRankCubeFeatures)) {
        throw std::invalid_argument("rank_cube_compress_batch: D must satisfy 0 <= D <= 31");
    }
    if (k_target < 1 || k_target > hydra3::tpu::v8::kMaxRankCubeTarget) {
        throw std::invalid_argument(
            "rank_cube_compress_batch: k_target must satisfy 1 <= k_target <= 128"
        );
    }
    if (prefix_k < 1) {
        throw std::invalid_argument("rank_cube_compress_batch: prefix_k must be >= 1");
    }
    if (!std::isfinite(tol) || tol <= 0.0) {
        throw std::invalid_argument("rank_cube_compress_batch: tol must be finite and > 0");
    }
    if (num_threads < 0) {
        throw std::invalid_argument("rank_cube_compress_batch: num_threads must be >= 0");
    }

    const std::uint8_t* valid_ptr = parse_rank_cube_mask(valid_mask_opt, gu, ku, "valid_mask");
    const std::uint8_t* rare_ptr = parse_rank_cube_mask(rare_mask_opt, gu, ku, "rare_mask");
    nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> h_rseeds;
    const std::uint64_t* root_seeds_ptr =
        parse_opt_root_seeds_u64(root_seeds_u64, gu, "rank_cube_compress_batch", h_rseeds);

    const std::int32_t G = static_cast<std::int32_t>(gu);
    const std::int32_t K = static_cast<std::int32_t>(ku);
    const std::int32_t D = static_cast<std::int32_t>(du);
    const auto ktu = static_cast<std::size_t>(k_target);

    auto out_idx_buf = std::make_unique<std::int32_t[]>(std::max<std::size_t>(1U, gu * ktu));
    auto out_w_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu * ktu));
    auto out_err_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu));
    auto out_rank_buf = std::make_unique<std::int32_t[]>(std::max<std::size_t>(1U, gu));

    if (G > 0 && K > 0) {
        hydra3::tpu::v8::RankCubeBatchView view{};
        view.p_in = p_in_f64.data();
        view.phi_in = (D > 0) ? phi_in_f64.data() : nullptr;
        view.valid_mask = valid_ptr;
        view.rare_mask = rare_ptr;
        view.G = G;
        view.K = K;
        view.D = D;
        view.k_target = k_target;
        view.prefix_k = prefix_k;
        view.rank_cap_mode = rank_cap_mode;
        view.tol = tol;
        view.seed = seed;
        view.out_idx = out_idx_buf.get();
        view.out_effective_rank = out_rank_buf.get();
        view.out_w = out_w_buf.get();
        view.out_max_moment_err = out_err_buf.get();
        view.root_seeds = root_seeds_ptr;

        const unsigned hw_raw = std::thread::hardware_concurrency();
        const int hw_cap = (hw_raw > 0U)
            ? static_cast<int>(
                  std::min<unsigned>(hw_raw, static_cast<unsigned>(std::numeric_limits<int>::max()))
              )
            : 1;
        const int pool_threads =
            (num_threads == 0) ? std::min(hw_cap, 18) : std::min(num_threads, hw_cap);
        const int eff_threads = std::min(pool_threads, static_cast<int>(G));

        nb::gil_scoped_release release;
        if (eff_threads <= 1 || G < 8) {
            hydra3::tpu::v8::compress_rank_cube_slice(view, 0, G);
        } else {
            JointDfaPoolLease lease(pool_threads);
            const std::size_t raw_chunk = gu / (static_cast<std::size_t>(eff_threads) * 4U);
            const int chunk = static_cast<int>(std::clamp<std::size_t>(raw_chunk, 1U, 4U));
            lease.pool->parallel_for_dynamic(G, chunk, [&view](int lo, int hi) noexcept {
                hydra3::tpu::v8::compress_rank_cube_slice(view, lo, hi);
            });
        }
    }

    nb::dict out;
    out["indices"] = wrap_owned_nd(out_idx_buf, {gu, ktu});
    out["weights"] = wrap_owned_nd(out_w_buf, {gu, ktu});
    out["max_moment_err"] = wrap_owned_nd(out_err_buf, {gu});
    out["effective_rank"] = wrap_owned_nd(out_rank_buf, {gu});
    return out;
}

}  // namespace hydra3::tpu_nb
