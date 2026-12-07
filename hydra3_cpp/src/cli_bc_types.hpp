#pragma once

#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "hydra3/model.hpp"
#include "hydra3/trainer.hpp"

struct H3BcManifest;

namespace hydra3::cli {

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

}  // namespace hydra3::cli
