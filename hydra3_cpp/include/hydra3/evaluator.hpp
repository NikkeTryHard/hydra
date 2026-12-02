#pragma once

#include "hydra3/model.hpp"

#include "mahcu/tables.hpp"

#include <array>
#include <cstdint>
#include <utility>
#include <vector>

namespace hydra3 {

struct EvalResult {
    int wall_blocks = 0;
    int completed_hanchan = 0;
    double candidate_mean_rank = 0.0;
    std::array<double, 4> rank_by_focal_seat{};
    std::array<int, 4> placements_first_to_fourth{};
    double rank_delta = 0.0; // (4 * mean_rank - 10) / 3; negative means candidate is stronger
    bool has_ci = false;
    double ci_low = 0.0;
    double ci_high = 0.0;
    double elapsed_ms = 0.0;
};

// Exact RNG-free bootstrap 95% CI for mean block contrast over the 13-atom rank-sum
// lattice S in {4..16} (contrast = (S - 10) / 3). Uses exact DP for n <= 256 and
// exact double-precision radix-2 FFT convolution power for n > 256.
[[nodiscard]] std::pair<double, double> exact_contrast_ci_95(const std::vector<int> &rank_sums);

// GPU-native paired duplicate-wall evaluation: runs 4 rotated seats per wall block
// using per-lane wall seeds (`derive_seed(seed, "eval/wall", block_idx)`) and static
// focal-seat routing (`seat == (lane & 3)`).
EvalResult evaluate_paired_gpu(const mahcu::Tables &tables, const PolicyParams &candidate,
                               const PolicyParams &reference, PolicyRunner &runner, int blocks,
                               std::uint64_t seed, int cohort_blocks = 128);

} // namespace hydra3
