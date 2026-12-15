#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "mahcu/aivat.hpp"
#include "mahcu/wall.hpp"

namespace hydra3::v72 {

// Derive the 4-rotation duplicate-deal quad seed for a given (base_seed, quad_1based, direction).
// When indep_dir_seeds == true (default, ADR-V72-038), dir_3v1_opp uses an independent 64-bit salt
// so 1v3 and 3v1_opp never suffer the legacy negative-correlation variance inflation bug.
// dir_1v3 preserves the exact 0xE7A172D1ULL salt for anchor compatibility across seed 81000/91000.
inline std::uint64_t eval_quad_seed(
    std::uint64_t base_seed,
    int quad_1based,
    bool swap_seats,
    bool indep_dir_seeds = true
) noexcept {
    const std::uint64_t dir_salt =
        (indep_dir_seeds && swap_seats) ? 0x3F1B72D19E3779B9ULL : 0x00000000E7A172D1ULL;
    return mahcu::lane_seed(mahcu::mix_u64(base_seed ^ dir_salt), quad_1based);
}

struct QuadEvalRecord {
    double p[4] = {0.25, 0.25, 0.25, 0.25};  // hero finish rates in 4-seat CRN quad (sum == 1)
    double mean_score = 25000.0;
    double cv[mahcu::kAivatChannels] = {};  // quad-mean exact zero-mean AIVAT channels
};

struct EvalMetricsBlock {
    int quads_completed = 0;
    int games_completed = 0;
    double mean_rank = 2.5;
    double mean_rank_se = 0.0;
    double mean_pt = 0.0;
    double mean_pt_se = 0.0;
    double pt_7d = 0.0;
    double pt_7d_se = 0.0;
    double pt_9d = -7.5;
    double pt_9d_rel = 0.0;
    double pt_9d_se = 0.0;
    double stable_dan_houou = 7.0;
    double stable_dan_houou_se = 0.0;
    double stable_dan_tokujou = 5.0;
    double stable_dan_tokujou_se = 0.0;
    double arena_pl_norm = 0.1;
    double arena_pl_norm_se = 0.0;
    double arena_pl_raw = 0.0;
    double arena_pl_raw_se = 0.0;
    double mean_score = 25000.0;
    double rank_rates[4] = {0.25, 0.25, 0.25, 0.25};

    // Exact Student-t 95% CIs, Anytime-Valid AsympCS 95% bounds (PL120), & quad p05/p95 tails
    double arena_pl_raw_ci95_lo = 0.0;
    double arena_pl_raw_ci95_hi = 0.0;
    double arena_pl120_cs95_lo = 0.0;
    double arena_pl120_cs95_hi = 0.0;
    double arena_pl_raw_p05 = 0.0;
    double arena_pl_raw_p95 = 0.0;
    double pt_7d_ci95_lo = 0.0;
    double pt_7d_ci95_hi = 0.0;
    double pt_7d_p05 = 0.0;
    double pt_7d_p95 = 0.0;
    double pt_9d_rel_ci95_lo = 0.0;
    double pt_9d_rel_ci95_hi = 0.0;
    double mean_rank_ci95_lo = 2.5;
    double mean_rank_ci95_hi = 2.5;
    double mean_rank_p05 = 2.5;
    double mean_rank_p95 = 2.5;

    // Raw pre-AIVAT baselines + zero-bias omnibus diagnostics (Hotelling T^2 + Hausman drift)
    bool aivat_applied = false;
    int aivat_k_folds = 0;
    int aivat_active_channels = 0;
    int aivat_worst_channel = -1;
    double aivat_max_abs_z = 0.0;
    double aivat_channel_z[mahcu::kAivatChannels] = {};
    double aivat_hotelling_t2 = 0.0;
    double aivat_hotelling_p = 1.0;
    double aivat_hausman_z = 0.0;
    double aivat_vr_factor = 1.0;
    double raw_mean_rank = 2.5;
    double raw_mean_rank_se = 0.0;
    double raw_pt_7d = 0.0;
    double raw_pt_7d_se = 0.0;
    double raw_arena_pl_raw = 0.0;
    double raw_arena_pl_raw_se = 0.0;
};

// Exact two-sided 95% Student-t critical value for real degrees of freedom df >= 1.
double student_t_crit95(double df) noexcept;

// Anytime-valid 95% Asymptotic Confidence Sequence multiplier (Waudby-Smith et al. Robbins mixture,
// tuned for Q_opt = 256 quads).
double asymp_cs95_multiplier(double n_quads) noexcept;

// Summarize a single direction (1v3 or 3v1) using exact 4x4 paired-quad covariance,
// exact Student-t CIs, Anytime-Valid AsympCS, Delta-Method Stable Dan SEs,
// Hotelling T^2 omnibus zero-mean guard, and K=8 cross-fitted simplex-preserving ridge AIVAT.
EvalMetricsBlock summarize_eval_quads(
    const std::vector<QuadEvalRecord>& quads,
    double uma_lambda,
    bool use_aivat,
    std::vector<std::array<double, 4>>* adjusted_quad_rates_out = nullptr
);

// Combine 1v3 (cand in 1 seat) and 3v1 (opp in 1 seat) quads into an exact symmetric net summary
// (where parity = 0 pt_7d / 0 pt_9d_rel / 2.5000 MR / 7.00d).
// When indep_directions == true (default, ADR-V72-038), bidirectional covariance uses the exact
// independent two-sample formula 0.25 * (Cov(mean_1v3) + Cov(mean_3v1_opp)) with Welch-Satterthwaite
// degrees of freedom; when false (legacy coupled seeds), uses paired per-quad difference covariance.
EvalMetricsBlock combine_bidirectional_quads(
    const std::vector<QuadEvalRecord>& quads_1v3,
    const std::vector<QuadEvalRecord>& quads_3v1_opp,
    double uma_lambda,
    bool use_aivat,
    EvalMetricsBlock* out_1v3 = nullptr,
    EvalMetricsBlock* out_3v1_opp = nullptr,
    std::vector<std::array<double, 4>>* adjusted_net_rates_out = nullptr,
    std::vector<std::array<double, 4>>* raw_net_rates_out = nullptr,
    bool indep_directions = true
);

}  // namespace hydra3::v72
