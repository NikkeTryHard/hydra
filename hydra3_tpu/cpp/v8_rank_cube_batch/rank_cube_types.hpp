#pragma once

namespace hydra3::tpu::v8 {

inline constexpr std::int32_t kMaxRankCubeWorlds = 256, kMaxRankCubeFeatures = 31;
inline constexpr std::int32_t kMaxRankCubeRows = kMaxRankCubeFeatures + 1, kMaxRankCubeTarget = 128;

#if defined(__GNUC__) || defined(__clang__)
#define HYDRA3_RC_RESTRICT __restrict__
#else
#define HYDRA3_RC_RESTRICT
#endif

struct RankCubeBatchView {
    const double *p_in = nullptr, *phi_in = nullptr;
    const std::uint8_t *valid_mask = nullptr, *rare_mask = nullptr;
    std::int32_t G = 0, K = 0, D = 0, k_target = 0, prefix_k = 16;
    bool rank_cap_mode = true;
    double tol = 1.0e-12;
    std::uint64_t seed = 0ULL;
    std::int32_t *out_idx = nullptr, *out_effective_rank = nullptr;
    double *out_w = nullptr, *out_max_moment_err = nullptr;
    const std::uint64_t* root_seeds = nullptr;
};
}  // namespace hydra3::tpu::v8
