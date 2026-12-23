#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "hydra3/v72/v72_config.hpp"
#include "hydra3/v72/v72_eval_stats.hpp"

namespace hydra3::v72 {

struct V72EvalConfig {
    std::string cand_ckpt;  // v7.2 or v7.1 safetensors (or "__synthetic__")
    std::string opp_ckpt;  // v7.1, v7.2, mortal0308, or epsilon760 ckpt (or "__synthetic__")
    std::string cand_type = "v72";  // "v72", "v71", "mortal0308", "epsilon760"
    std::string cand_arch = "54m";  // "14m"|"mvp"|"18m"|"21m"|"27m"|"54m"|"fast12m"
    std::string opp_type = "v71";  // "v71", "v72", "mortal0308", "epsilon760"
    std::string opp_arch =
        "54m";  // when opp_type == "v72": "14m"|"mvp"|"18m"|"21m"|"27m"|"54m"|"fast12m"
    std::string assets_dir = "mahcu/assets";
    int games = 256;  // total games (rounded up to multiple of 4 for symmetric CRN quads)
    int batch_games = 256;  // parallel GPU games per wave (multiple of 4)
    float uma_lambda = 8.5F;  // Tenhou Houou 90/45/0/-(15*lambda) -> -127.5 at 8.5 (-135 at 9.0)
    float cand_temp = 0.0F;  // 0.0 => greedy
    float opp_temp = 0.0F;
    bool cand_fp32 = false;  // when cand_type == "v71"/"mortal0308"/"epsilon760", force FP32
    bool opp_fp32 = false;  // when opp_type == "v71"/"mortal0308"/"epsilon760", force FP32
    std::string cand_prec = "auto";  // "auto", "fp32", "tf32", "bf16" (ext adapters)
    std::string opp_prec = "auto";  // "auto", "fp32", "tf32", "bf16" (ext adapters)
    bool use_aivat = false;  // enable baked-in MahCu GPU Factorization-A Tier-0++ AIVAT
    bool bidirectional =
        false;  // run symmetric 1v3 + 3v1 net edge (with independent direction seeds by default)
    bool indep_dir_seeds =
        true;  // salt 3v1_opp independently of 1v3 to prevent negative-correlation VR inflation
    std::string json_out;  // optional path to write structured JSON eval summary
    // Optional Rung 1..4 test-time search for candidate (0 => pure 0-ply batched eval)
    int search_rung = 0;  // 0=0-ply, 1=B1+PrivQ, 2=BNet+PrivQ, 3=+DealIn/Oorasu, 4=+FastHalving
    std::string cand_privq_ckpt;  // PrivQCritic checkpoint (or "__synthetic__")
    std::string cand_privq_arch = "auto";  // "auto" or explicit PrivQCritic preset
    std::string cand_bnet_ckpt;  // B-Net v7.2 checkpoint (or "__synthetic__")
    std::string cand_fast_ckpt;  // v7.2-Fast checkpoint (or "__synthetic__")
    std::string cand_fast_arch =
        "auto";  // "auto" (reuses 14m actor if same ckpt) or "fast12m"|"14m"
    int search_worlds = 256;
    int search_depth = 4;
    float search_tau = 0.25F;
    float search_oorasu_tau =
        -1.0F;  // <0 => inherit search_tau; 0 => exact argmax; >0 => explicit Oorasu tau
    bool search_sparta_guard = false;
    float search_sparta_z = 2.0F;
    V72UtilityMode utility_mode = V72UtilityMode::TenhouUma;
    bool dist_q_rank4 = false;
    int search_screen_worlds = 0;
    int search_confirm_worlds = 0;
    bool search_policy_portfolio = false;
    bool search_ataraxos_core = false;
    bool search_rollout_to_kyoku_end = false;
    bool search_bayes_reweight = false;
    float search_bayes_ess_floor = 0.45F;
    bool privq_factorization_a = false;
    bool enable_agari_certified = true;
    bool enable_agari_certified_0ply =
        false;  // opt-in RC-7 certified agari clamp on 0-ply eval (default false -> raw exact)
    bool dual_agari_report =
        false;  // run raw then +AgariOrder.CERTIFIED on same seed/models and emit delta
    bool continuous_refill =
        true;  // refill finished game slots with queued quads (kills wave-tail straggler drain)
    bool auto_batch_games =
        false;  // when true (CLI default without --batch-games), pick GPU-optimal batch (2048 GH200)
    std::uint64_t seed = 72500ULL;
};

struct EvalAivatFitDiag {
    double oof_r2 = 0.0;  // Out-of-fold R^2 on arena_pl_raw: 1 - SSE_oof / SST_raw
    double best_lambda = -1.0;  // Mean LOO-PRESS selected ridge lambda (-1.0 if null/unapplied)
};

struct EvalCombatCounts {
    std::uint64_t kyokus = 0ULL;
    std::uint64_t wins = 0ULL;
    std::uint64_t tsumos = 0ULL;
    std::uint64_t dealins = 0ULL;
    std::uint64_t riichis = 0ULL;
    std::uint64_t calls = 0ULL;
    std::uint64_t dama_wins = 0ULL;
    std::uint64_t win_pts_sum = 0ULL;
    std::uint64_t dealin_pts_sum = 0ULL;
    std::uint64_t oorasu_4th_wins = 0ULL;
    std::uint64_t cert_bottom_wins = 0ULL;
    std::uint64_t s1_2nd_count = 0ULL;
    std::uint64_t s1_2nd_to_4th_count = 0ULL;
    std::uint64_t s4_4th_count = 0ULL;
    std::uint64_t s4_4th_escape_count = 0ULL;
};

struct V72EvalSummary {
    int games_completed = 0;
    int quads_completed = 0;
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
    double arena_pl_norm = 0.1;  // mean of {+1.0, +0.6, 0.0, -1.2} (RiichiDev Plackett-Luce)
    double arena_pl_norm_se = 0.0;
    double arena_pl_raw = 0.0;  // mean of {3/4, 5/12, -1/12, -13/12}
    double arena_pl_raw_se = 0.0;
    double mean_score = 25000.0;
    double rank_rates[4] = {0.25, 0.25, 0.25, 0.25};
    double games_per_sec = 0.0;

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

    // AIVAT & bidirectional details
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
    double aivat_oof_r2 = 0.0;
    double aivat_best_lambda = -1.0;
    EvalAivatFitDiag dir_1v3_aivat_diag{};
    EvalAivatFitDiag dir_3v1_aivat_diag{};
    double wall_sec = 0.0;
    double raw_mean_rank = 2.5;
    double raw_mean_rank_se = 0.0;
    double raw_pt_7d = 0.0;
    double raw_pt_7d_se = 0.0;
    double raw_arena_pl_raw = 0.0;
    double raw_arena_pl_raw_se = 0.0;
    bool bidirectional = false;
    EvalMetricsBlock dir_1v3{};
    EvalMetricsBlock dir_3v1_opp{};

    // Stage 5 Rung-1..4 search forensic telemetry (populated when search_rung > 0)
    std::uint64_t search_calls = 0ULL;
    std::uint64_t search_overrides = 0ULL;
    std::uint64_t search_voi_skips = 0ULL;
    std::uint64_t search_oorasu_calls = 0ULL;
    std::uint64_t search_stratified_calls = 0ULL;
    std::uint64_t search_cont_policy_counts[3] = {0ULL, 0ULL, 0ULL};
    double search_override_rate = 0.0;
    double search_voi_skip_rate = 0.0;
    double search_oorasu_rate = 0.0;
    double search_stratified_rate = 0.0;
    double search_cont_policy_fracs[3] = {0.0, 0.0, 0.0};
    double search_ms_mean = 0.0;
    double search_ms_p95 = 0.0;
    double search_ms_max = 0.0;
    double search_confirm_eb_mean = 0.0;
    double search_sparta_z_mean = 0.0;

    // Combat & Oorasu playstyle telemetry (accumulated across all candidate seats)
    std::uint64_t combat_kyokus = 0ULL;
    std::uint64_t combat_wins = 0ULL;
    std::uint64_t combat_tsumos = 0ULL;
    std::uint64_t combat_dealins = 0ULL;
    std::uint64_t combat_riichis = 0ULL;
    std::uint64_t combat_calls = 0ULL;
    std::uint64_t combat_dama_wins = 0ULL;
    std::uint64_t combat_oorasu_4th_wins = 0ULL;
    std::uint64_t combat_cert_bottom_wins = 0ULL;
    std::uint64_t combat_s1_2nd_count = 0ULL;
    std::uint64_t combat_s1_2nd_to_4th_count = 0ULL;
    std::uint64_t combat_s4_4th_count = 0ULL;
    std::uint64_t combat_s4_4th_escape_count = 0ULL;
    double win_rate = 0.0;  // (tsumo + ron) / kyokus
    double tsumo_rate = 0.0;  // tsumo / kyokus
    double dealin_rate = 0.0;  // houjuu / kyokus
    double riichi_rate = 0.0;  // accepted riichi / kyokus
    double call_rate = 0.0;  // open meld (fuuro) / kyokus
    double dama_rate = 0.0;  // non-riichi menzen wins / total wins
    double avg_win_pts = 0.0;  // mean hand+honba pts gained on candidate wins
    double avg_dealin_pts = 0.0;  // mean pts lost on candidate deal-ins
    double cert_bottom_win_share = 0.0;  // Oorasu 4th wins ending in 4th / Oorasu 4th wins
    double s1_2nd_to_4th_rate = 0.0;  // P(final 4th | entered South-1 in 2nd place)
    double s4_4th_escape_rate = 0.0;  // P(final 1st..3rd | entered South-4 in 4th place)
    // Optional dual raw vs +AgariOrder.CERTIFIED 0-ply telemetry (populated when dual_agari_report)
    bool dual_agari_reported = false;
    double agari_cert_0ply_aivat_pl120 = 0.0;
    double agari_cert_0ply_delta_pl120 = 0.0;
    double agari_cert_0ply_cb_share = 0.0;

    // Per-duplicate-deal-group PL120 (90*p1 + 50*p2 - 10*p3 - 130*p4) for exact paired
    // difference SE & 95% CI across matching-seed comparisons (e.g. Rung-0 vs Rung-4 or A vs B).
    std::vector<double> quad_pl120_net;
    std::vector<double> quad_raw_pl120_net;
};

void populate_eval_combat_telemetry(const EvalCombatCounts& c, V72EvalSummary& out) noexcept;

EvalMetricsBlock summarize_eval_quads_with_diag(
    const std::vector<QuadEvalRecord>& quads,
    double uma_lambda,
    bool use_aivat,
    std::vector<std::array<double, 4>>* adjusted_quad_rates_out = nullptr,
    EvalAivatFitDiag* aivat_diag_out = nullptr
);

EvalMetricsBlock combine_bidirectional_quads_with_diag(
    const std::vector<QuadEvalRecord>& quads_1v3,
    const std::vector<QuadEvalRecord>& quads_3v1_opp,
    double uma_lambda,
    bool use_aivat,
    EvalMetricsBlock* out_1v3 = nullptr,
    EvalMetricsBlock* out_3v1_opp = nullptr,
    std::vector<std::array<double, 4>>* adjusted_net_rates_out = nullptr,
    std::vector<std::array<double, 4>>* raw_net_rates_out = nullptr,
    bool indep_directions = true,
    EvalAivatFitDiag* net_diag_out = nullptr,
    EvalAivatFitDiag* d1_diag_out = nullptr,
    EvalAivatFitDiag* d3_diag_out = nullptr
);

namespace eval_stats_detail {

double fit_fold_ridge_with_lambda(
    const std::vector<QuadEvalRecord>& quads,
    const std::vector<std::size_t>& train_idx,
    std::vector<int>& active_cols,
    std::vector<double>& col_inv_std,
    std::vector<double>& beta_kx4
);

}  // namespace eval_stats_detail

V72EvalSummary run_v72_paired_eval(const V72EvalConfig& cfg);

// Bounded single-refill + AIVAT-reset GPU smoke exercising v72_eval_prepare_refill_kernel
// and aivat_reset_kernel in <1s under uncapped compute-sanitizer racecheck/initcheck/synccheck.
void run_v72_eval_refill_aivat_sanitizer_smoke(const std::string& assets_dir, std::uint64_t seed);

int cmd_eval_v72(const std::vector<std::string>& args);

}  // namespace hydra3::v72
