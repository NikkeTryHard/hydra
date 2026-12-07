#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "hydra3/evaluator.hpp"
#include "hydra3/kernels.cuh"
#include "hydra3/trainer.hpp"

namespace hydra3::cli {

struct AnchorLogpCache;
struct BcEvalResult;

enum class CliPrecision : std::uint8_t {
    Fp32 = 0,
    Tf32 = 1,
    Bf16Sr = 2,
    Bf16 = 3,
    Fp8 = 4,
};

[[nodiscard]] CliPrecision parse_precision_mode(std::string_view val);
[[nodiscard]] const char* cli_precision_name(CliPrecision p) noexcept;

struct PpoOptions {
    std::filesystem::path init_path;
    std::filesystem::path out_path;
    std::filesystem::path best_out;
    std::filesystem::path record_path;
    std::filesystem::path anchor_ckpt;
    std::filesystem::path league_dir;
    std::filesystem::path chord_bc_dir;
    std::filesystem::path chord_manifest;
    std::filesystem::path val_bc_dir;
    std::filesystem::path val_bc_manifest;
    std::string tables_dir = "mahcu/assets";
    std::string chord_dirs_csv;
    std::string val_bc_dirs_csv;
    std::uint64_t seed = 1ULL;
    std::size_t chord_decisions = 8192U;
    std::size_t val_bc_decisions = 65536U;
    int games = 1024;
    int generations = 1;
    int epochs = 1;
    int minibatch = 1024;
    int grad_accum = 1;
    int crn_group = 1;
    int critic_warmup_gens = 0;
    int snapshot_every = 0;
    int save_every = 1;
    int league_rotate_every = 1;
    int chord_workers = 4;
    int eval_every = 0;
    int eval_blocks = 64;
    int eval_cohort = 64;
    int val_bc_every = 0;
    int val_bc_workers = 8;
    float lr = 3e-4F;
    float min_lr = 0.0F;
    float critic_warmup_lr = 0.0F;
    float ppo_clip = 0.2F;
    float value_coef = 0.5F;
    float entropy_coef = 0.01F;
    float chord_value_coef = 0.5F;
    float beta2 = 0.999F;
    float weight_decay = 1e-2F;
    float max_grad_norm = 1.0F;
    float ppo_lambda = 12.0F;
    float gae_lambda = 1.0F;
    float gamma = 1.0F;
    float actor_keep_frac = 1.0F;
    float kl_coef = 0.0F;
    float kl_min_coef = 0.0F;
    float kl_loss_coef = 0.0F;
    float kl_loss_min_coef = 0.0F;
    hydra3::AnchorKlMode kl_loss_mode = hydra3::AnchorKlMode::Reverse;
    float enc_lr_scale = 1.0F;
    float anchor_wd = 0.0F;
    float league_frac = 0.0F;
    float league_anchor_prob = 0.30F;
    float lambda_min = 9.0F;
    float lambda_max = 14.0F;
    float lambda_ema = 0.1F;
    float chord_coef = 0.0F;
    float chord_min_coef = 0.0F;
    std::uint32_t warmup_steps = 0U;
    std::uint32_t total_steps = 0U;
    bool adv_norm = false;
    bool easyppo_norm = false;
    bool critic_detach_enc = false;
    bool opp_greedy = false;
    bool league_opp_fp8 = false;
    bool dinkelbach_adaptive = false;
    bool chord_parabolic = true;
    bool chord_tenhou_00a9_only = false;
    bool val_bc_tenhou_00a9_only = false;
    bool reset_opt = false;
    bool eval_at_start = false;
    bool use_fp8 = false;
    bool telemetry = false;
    bool verbose = false;
    std::string run_id;
    std::uint32_t phase_idx = 0U;
    std::vector<std::string> raw_argv;
    std::string precision_str = "bf16";
    std::uint64_t eval_seed_val = 0ULL;
    int eval_audit_blocks = 0;
    std::filesystem::path eval_prev_best;
    std::string eval_ladder;
};

struct PpoStartProvenance {
    std::string init_ckpt_sha256;
    std::string anchor_ckpt_sha256;
    std::string gpu_name;
    int cuda_runtime = 0;
    int cuda_driver = 0;
};

struct ManifestHeaderInfo {
    bool valid = false;
    int version = 0;
    std::size_t total_files = 0U;
    std::size_t skipped = 0U;
    std::size_t dupes = 0U;
    std::size_t val_count = 0U;
    std::size_t train_count = 0U;
    std::string filter_sig;
};

struct PpoPhaseTimings {
    double sp_rollout_ms = 0.0;
    double league_rollout_ms = 0.0;
    double anchor_kl_ms = 0.0;
    double adv_ms = 0.0;
    double diag_ms = 0.0;
    double ppo_learn_ms = 0.0;
    double chord_ms = 0.0;
    double checkpoint_ms = 0.0;
    double eval_ms = 0.0;
    double total_ms = 0.0;
};

struct Fp8DiagMetrics {
    bool valid = false;
    double e4m3_scale_min = 0.0;
    double e4m3_scale_max = 0.0;
    double e4m3_sat_ratio_max = 0.0;
    int e4m3_sat_slots = 0;
    int e4m3_active_slots = 0;
    double e5m2_scale_min = 0.0;
    double e5m2_scale_max = 0.0;
    double e5m2_sat_ratio_max = 0.0;
    int e5m2_active_slots = 0;
    double rollout_scale_rel_diff_max = 0.0;
    int nonfinite_slots = 0;
};

struct PpoGenMetrics {
    double sum_pol = 0.0;
    double sum_ent = 0.0;
    double sum_kl = 0.0;
    double sum_clip = 0.0;
    double sum_clip_hi = 0.0;
    double sum_clip_lo = 0.0;
    double ratio_min = 0.0;
    double ratio_max = 0.0;
    double sum_val = 0.0;
    std::uint64_t total_actor_rows = 0U;
    std::uint64_t total_val_rows = 0U;
    double eff_lr = 0.0;
    double grad_norm = 0.0;
    double grad_norm_mean = 0.0;
    double grad_norm_max = 0.0;
    double grad_clip_frac = 0.0;
    double grad_norm_enc_mean = 0.0;
    double grad_norm_actor_mean = 0.0;
    double grad_norm_critic_mean = 0.0;
    double ep0_init_kl = 0.0;
    double ep0_approx_kl = 0.0;
    double ep1_approx_kl = 0.0;
    double ep0_clip_frac = 0.0;
    double ep1_clip_frac = 0.0;
    double critic_ev = 0.0;
    double adv_mean = 0.0;
    double adv_std = 0.0;
    double critic_weight_min = 1.0;
    double critic_weight_max = 1.0;
    std::uint64_t actor_total = 0U;
    std::uint64_t actor_kept = 0U;
    double actor_kept_frac = 1.0;
    double anchor_kl = 0.0;
    double sum_exact_kl = 0.0;
    double sum_exact_kl_gt01 = 0.0;
    double sum_exact_kl_gt05 = 0.0;
    double max_exact_kl = 0.0;
    double league_d_star = 0.0;
    double league_delta_pt_10d = 0.0;
    double league_delta_pt_7d = 0.0;
    double league_mean_rank = 0.0;
    double chord_ce = -1.0;
    double chord_value_loss = 0.0;
    double chord_grad_norm = 0.0;
    double sp_adv_mean = 0.0;
    double sp_adv_std = 0.0;
    double lg_adv_mean = 0.0;
    double lg_adv_std = 0.0;
    double sp_critic_bias = 0.0;
    double lg_critic_bias = 0.0;
    std::string league_opp;
    Fp8DiagMetrics fp8_diag{};
    hydra3::kernels::PpoRolloutDiagStats diag{};
    std::uint32_t opt_step = 0U;
    float cur_kl_coef = 0.0F;
    float cur_kl_loss_coef = 0.0F;
    float cur_chord_coef = 0.0F;
    int sp_games = 0;
    int lg_games = 0;
    int league_turns = 0;
    std::uint32_t league_decisions = 0U;
    std::uint32_t chord_skips = 0U;
    int total_updates = 0;
    std::uint32_t total_skips = 0U;
    float effective_lambda = 12.0F;
    std::array<int, 4> league_placements{0, 0, 0, 0};
    bool has_ratio_bounds = false;
    bool has_ep0_stats = false;
    bool has_ep1_stats = false;
    bool saved_ckpt = false;
    bool has_exact_anchor_kl = false;
    bool critic_only = false;
    bool has_adv_stats = false;
    bool has_regime_stats = false;
    bool has_anchor_kl = false;
    bool has_league = false;
    bool has_league_dstar = false;
    bool has_diag = false;
};

struct PpoAdvStageArgs {
    const hydra3::PolicyParams* anchor_params = nullptr;
    AnchorLogpCache* anchor_cache = nullptr;
    const std::uint8_t* h_legal_count = nullptr;
    double* h_pinned_adv_scratch = nullptr;
    int total_games = 0;
    int sp_games = 0;
    int lg_games = 0;
    int n_dec = 0;
    int critic_classes = 1;
    int crn_group = 1;
    int critic_warmup_gens = 0;
    float cur_lambda = 12.0F;
    float cur_kl = 0.0F;
    float cur_kl_loss = 0.0F;
    float gamma = 1.0F;
    float gae_lambda = 1.0F;
    float actor_keep_frac = 1.0F;
    bool critic_only = false;
    bool adv_norm = false;
    bool easyppo_norm = false;
};

[[nodiscard]] PpoOptions parse_ppo_options(const std::vector<std::string>& args);
[[nodiscard]] double compute_effective_lr(
    const hydra3::OptimizerConfig& opt_cfg,
    std::uint32_t step
) noexcept;

[[nodiscard]] std::string format_ppo_start_json(
    const PpoOptions& opt,
    const hydra3::OptimizerConfig& opt_cfg,
    std::uint64_t start_gen,
    std::uint32_t start_opt_step,
    std::size_t trainable_params,
    const PpoStartProvenance& prov = {}
);

void print_ppo_start_json(
    const PpoOptions& opt,
    const hydra3::OptimizerConfig& opt_cfg,
    std::uint64_t start_gen,
    std::uint32_t start_opt_step,
    std::size_t trainable_params,
    const PpoStartProvenance& prov = {}
);

[[nodiscard]] ManifestHeaderInfo read_manifest_header(const std::filesystem::path& path);
[[nodiscard]] bool validate_manifest_filter_sig(
    const ManifestHeaderInfo& hdr,
    std::string_view expected_filter_sig
) noexcept;
[[nodiscard]] std::size_t read_manifest_val_count(const std::filesystem::path& path);

void print_ppo_generation_json(
    std::uint64_t generation,
    const std::filesystem::path& out_path,
    int games,
    int epochs,
    int n_dec,
    const PpoGenMetrics& m,
    bool telemetry,
    const PpoPhaseTimings& timings
);

void print_ppo_anchor_eval_json(
    std::uint64_t generation,
    std::uint32_t opt_step,
    const std::filesystem::path& opp_path,
    const hydra3::EvalResult& res,
    bool is_best,
    double best_delta_pt_10d
);

void print_ppo_val_bc_json(
    std::uint64_t generation,
    std::uint32_t opt_step,
    const BcEvalResult& ev
);

[[nodiscard]] int compute_league_games(int total_games, float league_frac) noexcept;

}  // namespace hydra3::cli
