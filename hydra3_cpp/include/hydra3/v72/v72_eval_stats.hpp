#pragma once

#include <array>
#include <vector>

#include "mahcu/aivat.hpp"

namespace hydra3::v72 {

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

    // 95% Confidence Intervals & quad-level distribution p05/p95 tails
    double arena_pl_raw_ci95_lo = 0.0;
    double arena_pl_raw_ci95_hi = 0.0;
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

    // Raw pre-AIVAT baselines + zero-bias diagnostics
    bool aivat_applied = false;
    int aivat_active_channels = 0;
    int aivat_worst_channel = -1;
    double aivat_max_abs_z = 0.0;
    double aivat_channel_z[mahcu::kAivatChannels] = {};
    double aivat_vr_factor = 1.0;
    double raw_mean_rank = 2.5;
    double raw_mean_rank_se = 0.0;
    double raw_pt_7d = 0.0;
    double raw_pt_7d_se = 0.0;
    double raw_arena_pl_raw = 0.0;
    double raw_arena_pl_raw_se = 0.0;
};

// Summarize a single direction (1v3 or 3v1) using exact 4x4 paired-quad covariance,
// Delta-Method Stable Dan SEs, and optional 2-fold odd/even simplex-preserving AIVAT.
EvalMetricsBlock summarize_eval_quads(
    const std::vector<QuadEvalRecord>& quads,
    double uma_lambda,
    bool use_aivat,
    std::vector<std::array<double, 4>>* adjusted_quad_rates_out = nullptr
);

// Combine paired 1v3 (cand in 1 seat) and 3v1 (opp in 1 seat) quads on identical seeds into
// an exact symmetric net summary (where parity = 0 pt_7d / 0 pt_9d_rel / 2.5000 MR / 7.00d).
EvalMetricsBlock combine_bidirectional_quads(
    const std::vector<QuadEvalRecord>& quads_1v3,
    const std::vector<QuadEvalRecord>& quads_3v1_opp,
    double uma_lambda,
    bool use_aivat,
    EvalMetricsBlock* out_1v3 = nullptr,
    EvalMetricsBlock* out_3v1_opp = nullptr,
    std::vector<std::array<double, 4>>* adjusted_net_rates_out = nullptr,
    std::vector<std::array<double, 4>>* raw_net_rates_out = nullptr
);

}  // namespace hydra3::v72
