#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/evaluator.hpp"
#include "hydra3/io_corpus.hpp"
#include "hydra3/kernels.cuh"
#include "hydra3/model.hpp"
#include "hydra3/trainer.hpp"
#include "mahcu/tables_io.hpp"

struct H3BcManifest;

namespace hydra3::cli {

using Clock = std::chrono::steady_clock;

[[nodiscard]] double elapsed_ms(Clock::time_point t0, Clock::time_point t1) noexcept;
[[nodiscard]] std::int64_t unix_epoch_seconds() noexcept;

void fast_shuffle_u32(std::uint32_t* data, std::size_t n, std::uint64_t seed) noexcept;
[[nodiscard]] std::string json_escape(std::string_view s);
[[nodiscard]] std::vector<std::string> expand_args(std::span<char*> raw_args);

[[nodiscard]] std::string_view require_arg(
    const std::vector<std::string>& args,
    std::size_t& idx,
    const char* flag
);
[[nodiscard]] int parse_pos_int(std::string_view val, const char* flag);
[[nodiscard]] std::uint64_t parse_u64(std::string_view val, const char* flag);
[[nodiscard]] float parse_pos_float(std::string_view val, const char* flag);
[[nodiscard]] float parse_nonneg_float(std::string_view val, const char* flag);
[[nodiscard]] bool parse_precision_fp8(std::string_view val);
[[nodiscard]] hydra3::AnchorKlMode parse_kl_loss_mode(std::string_view val);
[[nodiscard]] const char* anchor_kl_mode_name(hydra3::AnchorKlMode mode) noexcept;

[[nodiscard]] std::filesystem::path generation_record_path(
    const std::filesystem::path& base,
    std::uint64_t generation,
    int total_generations
);
[[nodiscard]] std::size_t read_manifest_val_count(const std::filesystem::path& path);
[[nodiscard]] mahcu::TableSet load_mahcu_tables(const std::string& tables_dir);

[[nodiscard]] float cosine_decay_scalar(
    float hi,
    float lo,
    std::uint64_t gen,
    std::uint64_t total_gens
) noexcept;
void fill_generation_seeds(
    std::vector<std::uint64_t>& lane_seeds,
    std::uint64_t gen_seed,
    const char* tag,
    int crn_group
);

struct RolloutArchiveBuffers {
    hydra3::GpuArena arena;
    hydra3::kernels::EpisodeAppendViews ep{};
    hydra3::kernels::ArchiveGatherSrc gather{};
    hydra3::H3CorpGpuViews corp{};
    float* d_target = nullptr;
    std::int32_t* d_scores4 = nullptr;
    std::uint8_t* d_ranks4 = nullptr;
    std::uint32_t* d_cursors = nullptr;
    std::int32_t* d_prev_dec = nullptr;
    std::int32_t* d_traj_head = nullptr;
    float* d_adv = nullptr;
    float* d_actor_weight = nullptr;
    float* d_critic_weight = nullptr;
    float* d_anchor_logp = nullptr;
    __half* d_anchor_cand_logp = nullptr;
    float* d_traj_critic_w = nullptr;
    double* d_adv_stats = nullptr;
    std::uint32_t cap_dec = 0U;
    std::uint32_t cap_act = 0U;
    int num_games = 0;

    RolloutArchiveBuffers(
        int games,
        std::uint32_t cap_dec_in,
        std::uint32_t cap_act_in,
        bool pack_tokens = true
    );
    void reset_cursors_async(cudaStream_t stream) const;
};

template <typename T>
class PinnedBuffer {
public:
    explicit PinnedBuffer(std::size_t count) : count_(count) {
        if (count_ > 0U) {
            hydra3::cuda_check(
                cudaHostAlloc(
                    reinterpret_cast<void**>(&ptr_),
                    count_ * sizeof(T),
                    cudaHostAllocDefault
                ),
                "PinnedBuffer cudaHostAlloc"
            );
        }
    }

    ~PinnedBuffer() {
        if (ptr_ != nullptr) {
            (void)cudaFreeHost(ptr_);
            ptr_ = nullptr;
        }
    }

    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;
    PinnedBuffer(PinnedBuffer&&) = delete;
    PinnedBuffer& operator=(PinnedBuffer&&) = delete;

    [[nodiscard]] T* data() const noexcept {
        return ptr_;
    }

    [[nodiscard]] std::size_t size() const noexcept {
        return count_;
    }

private:
    T* ptr_ = nullptr;
    std::size_t count_ = 0U;
};

struct BcEvalResult {
    double ce_loss = 0.0;
    double top1_acc = 0.0;
    double top3_acc = 0.0;
    double entropy = 0.0;
    double discard_ce = 0.0;
    double discard_top1 = 0.0;
    double discard_top3 = 0.0;
    double call_ce = 0.0;
    double call_top1 = 0.0;
    double call_prec = 0.0;
    double call_rec = 0.0;
    double call_f1 = 0.0;
    double riichi_ce = 0.0;
    double riichi_top1 = 0.0;
    double riichi_prec = 0.0;
    double riichi_rec = 0.0;
    double riichi_f1 = 0.0;
    double value_loss = 0.0;
    double value_brier = 0.0;
    double value_top1 = 0.0;
    std::array<double, 4> value_p_mean{};
    double mean_conf = 0.0;
    double logit_std = 0.0;
    double logit_range = 0.0;
    double elapsed_ms = 0.0;
    std::uint64_t decisions = 0U;
    std::uint64_t trainable = 0U;
    std::uint64_t discard_n = 0U;
    std::uint64_t call_n = 0U;
    std::uint64_t riichi_n = 0U;
};

struct BcRunStats {
    double sum_ce = 0.0;
    double sum_ent = 0.0;
    double sum_val = 0.0;
    double win_ce_sum = 0.0;
    double win_ent_sum = 0.0;
    double win_val_sum = 0.0;
    double win_train_ms = 0.0;
    double last_grad_norm = 0.0;
    double best_val_ce = 1e30;
    std::uint64_t total_decisions = 0U;
    std::uint64_t total_trainable = 0U;
    std::uint64_t win_decisions = 0U;
    std::uint64_t win_trainable = 0U;
    std::size_t chunks_done = 0U;
    std::size_t resume_chunk_offset = 0U;
    std::size_t train_games_total = 0U;
    std::string bc_state_json;
    BcEvalResult last_val{};
    int total_updates = 0;
    std::uint32_t opt_step = 0U;
    std::uint32_t total_skips = 0U;
    std::uint32_t win_skips = 0U;
    bool has_val = false;
};

struct BcEvalHook {
    std::filesystem::path out_path;
    std::filesystem::path best_out_path;
    std::filesystem::path snapshot_dir;
    std::size_t val_decisions = 0U;
    std::size_t eval_every_chunks = 0U;
    std::size_t save_every_chunks = 0U;
    std::size_t snapshot_every_chunks = 0U;
    std::size_t num_workers = 0U;
    std::uint64_t seed = 1ULL;
    std::uint64_t base_updates = 0U;
    std::size_t last_next_game = 0U;
    std::size_t last_next_dec = 0U;
    int minibatch = 1024;
    bool has_val_split = false;
    bool force_eval = false;
    bool eval_only_now = false;
};

struct BcOptions {
    std::filesystem::path source_path;
    std::filesystem::path init_path;
    std::filesystem::path out_path;
    std::filesystem::path best_out_path;
    std::filesystem::path snapshot_dir;
    std::filesystem::path manifest_path;
    std::string dirs_csv;
    std::string val_dirs_csv;
    std::uint64_t seed = 1ULL;
    std::size_t chunk_decisions = 65536U;
    std::size_t num_workers = 0U;
    std::size_t start_game = 0U;
    std::size_t start_decision = 0U;
    std::size_t val_games = 0U;
    std::size_t val_decisions = 0U;
    std::size_t eval_every_chunks = 0U;
    std::size_t save_every_chunks = 0U;
    std::size_t snapshot_every_chunks = 0U;
    std::size_t max_chunks = 0U;
    int epochs = 1;
    int minibatch = 1024;
    int grad_accum = 1;
    float lr = 3e-4F;
    float min_lr = 0.0F;
    float value_coef = 0.5F;
    std::uint32_t warmup_steps = 0U;
    std::uint32_t total_steps = 0U;
    bool start_game_set = false;
    bool start_decision_set = false;
    bool resume = false;
    bool reset_best = false;
    bool eval_at_start = false;
    bool tenhou_00a9_only = false;
    bool use_fp8 = false;
    bool telemetry = false;
    bool verbose = false;
};

[[nodiscard]] BcOptions parse_bc_options(const std::vector<std::string>& args);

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
};

[[nodiscard]] PpoOptions parse_ppo_options(const std::vector<std::string>& args);
[[nodiscard]] double compute_effective_lr(
    const hydra3::OptimizerConfig& opt_cfg,
    std::uint32_t step
) noexcept;

// Persistent GPU/pinned-host cache for fast graphed MJAI validation (`src/bc_eval.cpp`).
class BcValCache {
public:
    BcValCache();
    ~BcValCache();

    BcValCache(const BcValCache&) = delete;
    BcValCache& operator=(const BcValCache&) = delete;
    BcValCache(BcValCache&&) = delete;
    BcValCache& operator=(BcValCache&&) = delete;

    struct Impl;

    [[nodiscard]] Impl& impl() noexcept {
        return *impl_;
    }

private:
    std::unique_ptr<Impl> impl_;
};

// Evaluates `params` (forward only) on up to `max_decisions` validation decisions
// from an indexed MJAI manifest (`use_val = 1`). Implemented in `src/bc_eval.cpp`.
BcEvalResult run_bc_validation_mjai(
    const H3BcManifest* manifest,
    const hydra3::PolicyParams& params,
    hydra3::PolicyRunner& runner,
    int minibatch,
    std::size_t max_decisions,
    std::size_t num_workers,
    std::uint64_t seed,
    cudaStream_t stream,
    BcValCache* cache = nullptr
);

void maybe_eval_and_save_bc_mjai(
    const H3BcManifest* manifest,
    const BcEvalHook& hook,
    hydra3::PolicyParams& params,
    hydra3::PolicyOptimState& optim,
    hydra3::PolicyRunner& val_runner,
    const hydra3::OptimizerConfig& opt_cfg,
    cudaStream_t stream,
    BcRunStats& stats
);

// Manages a directory of historical Hydra-Omega snapshots + optional `bc_anchor.safetensors`
// for 100% from-scratch 1v3 league training. Implemented in `src/ppo_league.cpp`.
class LeaguePool {
public:
    explicit LeaguePool(
        std::filesystem::path dir,
        const hydra3::PolicyParams* pinned_anchor = nullptr,
        float anchor_prob = 0.30F
    );
    ~LeaguePool();

    LeaguePool(const LeaguePool&) = delete;
    LeaguePool& operator=(const LeaguePool&) = delete;
    LeaguePool(LeaguePool&&) = delete;
    LeaguePool& operator=(LeaguePool&&) = delete;

    void rescan();
    [[nodiscard]] bool empty() const noexcept;
    [[nodiscard]] const hydra3::PolicyParams* pick_opponent(
        std::uint64_t seed,
        std::string& chosen_name_out,
        std::uint64_t rotation_idx = 0ULL
    );

private:
    std::filesystem::path dir_;
    std::filesystem::path anchor_path_;
    const hydra3::PolicyParams* pinned_anchor_ = nullptr;
    std::vector<std::filesystem::path> snapshots_;
    std::filesystem::path cached_path_;
    std::unique_ptr<hydra3::PolicyParams> cached_params_;
    float anchor_prob_ = 0.30F;
    bool has_anchor_ = false;
};

struct AnchorLogpCache {
    int chunk_b = 1024;
    int cand_cap = 16384;
    std::array<int, 3> cand_tiers{8704, 11264, 16384};

    hydra3::GpuArena scratch;
    std::unique_ptr<hydra3::PolicyForwardWorkspace> ws_anchor;
    std::unique_ptr<PinnedBuffer<std::uint32_t>> h_idx;
    std::vector<std::pair<int, cudaGraphExec_t>> fwd_graphs;
    const void* cap_params = nullptr;
    const void* cap_tok = nullptr;
    int cap_dec = 0;
    bool cap_fp8 = false;
    bool d_idx_iota_ready = false;
    bool anchor_scales_frozen = false;

    AnchorLogpCache();
    ~AnchorLogpCache();

    AnchorLogpCache(const AnchorLogpCache&) = delete;
    AnchorLogpCache& operator=(const AnchorLogpCache&) = delete;
    AnchorLogpCache(AnchorLogpCache&&) = delete;
    AnchorLogpCache& operator=(AnchorLogpCache&&) = delete;

    void destroy_graphs() noexcept;
};

// Computes frozen anchor log-probabilities over the collected rollout archive.
void compute_archive_anchor_logp(
    const hydra3::PolicyParams& anchor_params,
    hydra3::PolicyRunner& runner,
    const hydra3::kernels::ArchiveGatherSrc& gather,
    const std::uint8_t* h_legal_count,
    int n_dec,
    float* d_anchor_logp_out,
    cudaStream_t stream,
    AnchorLogpCache* cache = nullptr,
    __half* d_anchor_cand_logp_out = nullptr
);

struct ChordStepStats {
    double ce = -1.0;
    double value_loss = 0.0;
    int updates = 0;
    std::uint32_t skips = 0U;
    float last_grad_norm = 0.0F;
    std::uint32_t opt_step = 0U;
    double eff_lr = 0.0;
    bool ran = false;
};

// Stateful double-buffered CHORD parabolic human-BC regularizer executed alongside RL
// updates using only clean human Tenhou logs (100% from scratch, zero Mortal).
class ChordBcRunner {
public:
    ChordBcRunner(
        const std::filesystem::path& source_dir,
        const std::string& dirs_csv,
        bool tenhou_00a9_only,
        std::size_t step_decisions,
        int minibatch,
        float lr,
        float value_coef,
        bool use_fp8,
        std::uint64_t seed,
        const hydra3::ModelConfig& cfg,
        const std::filesystem::path& manifest_path = {},
        int num_workers = 4
    );
    ~ChordBcRunner();

    ChordBcRunner(const ChordBcRunner&) = delete;
    ChordBcRunner& operator=(const ChordBcRunner&) = delete;
    ChordBcRunner(ChordBcRunner&&) = delete;
    ChordBcRunner& operator=(ChordBcRunner&&) = delete;

    // Runs one CHORD parabolic BC step with isolated optimizer state, frozen trainer
    // FP8 scales, and effective LR `compute_effective_lr(base_opt_cfg, ppo_opt_step) * chord_coef`.
    ChordStepStats run_step(
        hydra3::PolicyParams& params,
        std::uint32_t ppo_opt_step,
        hydra3::PolicyTrainer& trainer,
        hydra3::GraphedMinibatchTrainer& mb_trainer,
        const hydra3::OptimizerConfig& base_opt_cfg,
        float chord_coef,
        cudaStream_t stream,
        bool chord_parabolic = true,
        bool detach_critic_encoder = false,
        float ppo_lambda = 12.0F
    );

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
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
    bool has_ratio_bounds = false;
    double sum_val = 0.0;
    std::uint64_t total_actor_rows = 0U;
    std::uint64_t total_val_rows = 0U;
    std::uint32_t opt_step = 0U;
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
    bool has_ep0_stats = false;
    bool has_ep1_stats = false;
    float cur_kl_coef = 0.0F;
    float cur_kl_loss_coef = 0.0F;
    float cur_chord_coef = 0.0F;
    int sp_games = 0;
    int lg_games = 0;
    bool saved_ckpt = false;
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
    bool has_exact_anchor_kl = false;
    double league_d_star = 0.0;
    double league_delta_pt_10d = 0.0;
    double league_delta_pt_7d = 0.0;
    double league_mean_rank = 0.0;
    std::array<int, 4> league_placements{0, 0, 0, 0};
    int league_turns = 0;
    std::uint32_t league_decisions = 0U;
    double chord_ce = -1.0;
    double chord_value_loss = 0.0;
    double chord_grad_norm = 0.0;
    std::uint32_t chord_skips = 0U;
    std::string league_opp;
    int total_updates = 0;
    std::uint32_t total_skips = 0U;
    float effective_lambda = 12.0F;
    bool critic_only = false;
    bool has_adv_stats = false;
    bool has_regime_stats = false;
    double sp_adv_mean = 0.0;
    double sp_adv_std = 0.0;
    double lg_adv_mean = 0.0;
    double lg_adv_std = 0.0;
    double sp_critic_bias = 0.0;
    double lg_critic_bias = 0.0;
    bool has_anchor_kl = false;
    bool has_league = false;
    bool has_league_dstar = false;
    hydra3::kernels::PpoRolloutDiagStats diag{};
    bool has_diag = false;
    Fp8DiagMetrics fp8_diag{};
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

void prepare_ppo_adv_stage(
    const PpoAdvStageArgs& cfg,
    hydra3::PolicyRunner& runner,
    RolloutArchiveBuffers& arch,
    cudaStream_t stream,
    PpoGenMetrics& m,
    PpoPhaseTimings& timings
);

void print_ppo_start_json(
    const PpoOptions& opt,
    const hydra3::OptimizerConfig& opt_cfg,
    std::uint64_t start_gen,
    std::uint32_t start_opt_step,
    std::size_t trainable_params
);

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

// Tracks per-module weight drift relative to Stage 1 anchor and window-to-window cosines.
class PpoWeightDiagTracker {
public:
    PpoWeightDiagTracker(
        const hydra3::PolicyParams& init_params,
        const hydra3::PolicyParams& anchor_params,
        cudaStream_t stream
    );
    ~PpoWeightDiagTracker();

    PpoWeightDiagTracker(const PpoWeightDiagTracker&) = delete;
    PpoWeightDiagTracker& operator=(const PpoWeightDiagTracker&) = delete;

    void report(
        const hydra3::PolicyParams& params,
        std::uint64_t done_gens,
        std::uint32_t opt_step,
        cudaStream_t stream
    );

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

void record_ppo_generation(
    const std::filesystem::path& record_path,
    std::uint64_t generation,
    int total_generations,
    int games,
    const std::vector<std::uint64_t>& lane_seeds,
    mahcu::CudaBatch& batch,
    const RolloutArchiveBuffers& arch,
    std::uint64_t total_decisions,
    std::uint64_t total_candidates,
    cudaStream_t train_stream
);

[[nodiscard]] Fp8DiagMetrics collect_fp8_diag(
    const hydra3::kernels::Fp8DelayedScaleState& trainer_sc,
    const hydra3::kernels::Fp8DelayedScaleState* rollout_sc,
    cudaStream_t stream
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

#ifdef HYDRA3_HAS_BC_RUST
struct PpoValManifestDeleter {
    void operator()(H3BcManifest* m) const noexcept;
};

using PpoValManifestPtr = std::unique_ptr<H3BcManifest, PpoValManifestDeleter>;
[[nodiscard]] PpoValManifestPtr open_ppo_val_manifest(const PpoOptions& opt);
#endif

void print_usage();
int cmd_init(const std::vector<std::string>& args);
int cmd_eval(const std::vector<std::string>& args);
int cmd_ppo(const std::vector<std::string>& args);
int cmd_bc(const std::vector<std::string>& args);
int cmd_bench(const std::vector<std::string>& args);

}  // namespace hydra3::cli
