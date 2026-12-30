#pragma once

#include <array>
#include <cstddef>

namespace hydra3::v71::detail {

// Hopper-only finer batch tiers eliminate padding waste on Stage-2 RL self-play
// (164 -> 168), PFSP sub-cohorts (23 -> 24), and intermediate rollout widths (257..384 -> 384).
inline constexpr std::array<int, 18U> kH100RolloutBatchTiers = {
    1,
    2,
    4,
    8,
    16,
    24,
    32,
    48,
    64,
    96,
    128,
    168,
    192,
    256,
    384,
    512,
    768,
    1024,
};

[[nodiscard]] constexpr int h100_rollout_tier_for_batch(int batch) noexcept {
    if (batch <= 0) {
        return -1;
    }
    for (std::size_t i = 0U; i < kH100RolloutBatchTiers.size(); ++i) {
        if (batch <= kH100RolloutBatchTiers[i]) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

[[nodiscard]] constexpr int h100_rollout_bucket_batch(int tier) noexcept {
    if (tier < 0 || tier >= static_cast<int>(kH100RolloutBatchTiers.size())) {
        return 0;
    }
    return kH100RolloutBatchTiers[static_cast<std::size_t>(tier)];
}

[[nodiscard]] constexpr int h100_round_batch(int batch) noexcept {
    for (const int t : kH100RolloutBatchTiers) {
        if (batch <= t) {
            return t;
        }
    }
    return batch;
}

}  // namespace hydra3::v71::detail
