#pragma once

#include <array>
#include <cstdint>
#include <utility>
#include <vector>

#include "hydra3/model.hpp"
#include "mahcu/tables.hpp"

namespace hydra3 {

struct EvalResult {
    double candidate_mean_rank = 0.0;
    double rank_delta = 0.0;  // (4 * mean_rank - 10) / 3; negative means candidate is stronger
    double ci_low = 0.0;
    double ci_high = 0.0;
    double d_star_phoenix = 0.0;
    double d_star_ci_low = 0.0;
    double d_star_ci_high = 0.0;
    double delta_pt_7d = 0.0;
    double delta_pt_9d = 0.0;
    double delta_pt_10d = 0.0;
    double pt10_ci_low = 0.0;
    double pt10_ci_high = 0.0;
    double elapsed_ms = 0.0;
    std::array<double, 4> rank_by_focal_seat{};
    int wall_blocks = 0;
    int completed_hanchan = 0;
    int p4_zero_replicates = 0;
    std::array<int, 4> placements_first_to_fourth{};
    bool has_ci = false;
    bool has_d_star = false;
    bool has_d_star_ci = false;
    bool has_pt10_ci = false;
    bool has_combat = false;
    double cand_mean_score = 0.0;
    double ref_mean_score = 0.0;
    double cand_bust_rate = 0.0;
    double ref_bust_rate = 0.0;
    double cand_ron_per_game = 0.0;
    double ref_ron_per_game = 0.0;
    double cand_tsumo_per_game = 0.0;
    double ref_tsumo_per_game = 0.0;
    double cand_houjuu_per_game = 0.0;
    double ref_houjuu_per_game = 0.0;
    double cand_riichi_rate = 0.0;
    double ref_riichi_rate = 0.0;
    double cand_call_rate = 0.0;
    double ref_call_rate = 0.0;
    double cand_tedashi_frac = 0.0;
    double ref_tedashi_frac = 0.0;
};

// Compute Tenhou Phoenix Stable Rank D* = (6*p1 + 3*p2)/p4 - 2, rank-pt rates
// for 7d/9d/10d Phoenix rooms, and 2000-draw seeded wall-block bootstrap 95% CIs.
void populate_phoenix_metrics(
    EvalResult& res,
    const std::vector<std::array<int, 4>>& block_placements,
    std::uint64_t seed
);

// Exact bootstrap 95% confidence interval for the mean block contrast, with no
// random sampling. The rank-sum lattice has 13 atoms, S in {4..16}, and the
// contrast is (S - 10) / 3. Up to 256 blocks it uses exact dynamic programming;
// beyond that it uses an exact double-precision radix-2 FFT convolution power.
[[nodiscard]] std::pair<double, double> exact_contrast_ci_95(const std::vector<int>& rank_sums);

// Paired duplicate-wall evaluation on the GPU. Each wall block runs four rotated
// seats, using per-lane wall seeds from derive_seed(seed, "eval/wall", block_idx)
// and fixed focal-seat routing, where the seat is the lane number modulo four.
EvalResult evaluate_paired_gpu(
    const mahcu::Tables& tables,
    const PolicyParams& candidate,
    const PolicyParams& reference,
    PolicyRunner& runner,
    int blocks,
    std::uint64_t seed,
    int cohort_blocks = 128
);

}  // namespace hydra3
