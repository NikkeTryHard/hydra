#pragma once

#include <cuda_runtime.h>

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
#include "hydra3/io_corpus.hpp"
#include "hydra3/kernels.cuh"
#include "hydra3/model.hpp"
#include "hydra3/trainer.hpp"
#include "mahcu/tables_io.hpp"

struct H3BcManifest;

namespace hydra3::cli {

using Clock = std::chrono::steady_clock;

[[nodiscard]] double elapsed_ms(Clock::time_point t0, Clock::time_point t1) noexcept;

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

[[nodiscard]] std::filesystem::path generation_record_path(
    const std::filesystem::path& base,
    std::uint64_t generation,
    int total_generations
);
[[nodiscard]] mahcu::TableSet load_mahcu_tables(const std::string& tables_dir);

[[nodiscard]] float cosine_decay_scalar(float hi, float lo, int gi, int generations) noexcept;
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
    double entropy = 0.0;
    double value_loss = 0.0;
    double value_brier = 0.0;
    double elapsed_ms = 0.0;
    std::uint64_t decisions = 0U;
    std::uint64_t trainable = 0U;
};

struct BcRunStats {
    double sum_ce = 0.0;
    double sum_ent = 0.0;
    double sum_val = 0.0;
    double best_val_ce = 1e30;
    std::uint64_t total_decisions = 0U;
    std::uint64_t total_trainable = 0U;
    std::size_t chunks_done = 0U;
    std::string bc_state_json;
    BcEvalResult last_val{};
    int total_updates = 0;
    std::uint32_t total_skips = 0U;
    bool has_val = false;
};

struct BcEvalHook {
    std::filesystem::path out_path;
    std::filesystem::path best_out_path;
    std::size_t val_decisions = 0U;
    std::size_t eval_every_chunks = 0U;
    std::size_t save_every_chunks = 0U;
    std::size_t num_workers = 0U;
    std::uint64_t seed = 1ULL;
    std::uint64_t base_updates = 0U;
    std::size_t last_next_game = 0U;
    std::size_t last_next_dec = 0U;
    int minibatch = 1024;
    bool has_val_split = false;
    bool force_eval = false;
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
    cudaStream_t stream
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
    explicit LeaguePool(std::filesystem::path dir);
    ~LeaguePool();

    LeaguePool(const LeaguePool&) = delete;
    LeaguePool& operator=(const LeaguePool&) = delete;
    LeaguePool(LeaguePool&&) = delete;
    LeaguePool& operator=(LeaguePool&&) = delete;

    void rescan();
    [[nodiscard]] bool empty() const noexcept;
    [[nodiscard]] const hydra3::PolicyParams* pick_opponent(
        std::uint64_t seed,
        std::string& chosen_name_out
    );

private:
    std::filesystem::path dir_;
    std::filesystem::path anchor_path_;
    std::vector<std::filesystem::path> snapshots_;
    std::filesystem::path cached_path_;
    std::unique_ptr<hydra3::PolicyParams> cached_params_;
    bool has_anchor_ = false;
};

struct AnchorLogpCache {
    static constexpr int kChunkB = 256;
    static constexpr int kCandCap = kChunkB * hydra3::kMaxActions;

    hydra3::GpuArena scratch;
    std::unique_ptr<hydra3::PolicyForwardWorkspace> ws_anchor;
    std::unique_ptr<PinnedBuffer<std::uint32_t>> h_idx;
    std::vector<std::pair<int, cudaGraphExec_t>> fwd_graphs;
    const void* cap_params = nullptr;
    const void* cap_tok = nullptr;
    int cap_dec = 0;
    bool cap_fp8 = false;

    AnchorLogpCache() = default;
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
    AnchorLogpCache* cache = nullptr
);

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
        const hydra3::ModelConfig& cfg
    );
    ~ChordBcRunner();

    ChordBcRunner(const ChordBcRunner&) = delete;
    ChordBcRunner& operator=(const ChordBcRunner&) = delete;
    ChordBcRunner(ChordBcRunner&&) = delete;
    ChordBcRunner& operator=(ChordBcRunner&&) = delete;

    // Runs one CHORD parabolic BC step with effective LR `base_lr * chord_coef`.
    // Returns mean human CE on actor rows (or -1.0 if not active).
    double run_step(
        hydra3::PolicyParams& params,
        hydra3::PolicyOptimState& optim,
        hydra3::PolicyTrainer& trainer,
        hydra3::GraphedMinibatchTrainer& mb_trainer,
        const hydra3::OptimizerConfig& base_opt_cfg,
        float chord_coef,
        cudaStream_t stream
    );

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

struct PpoGenMetrics {
    double sum_pol = 0.0;
    double sum_ent = 0.0;
    double sum_kl = 0.0;
    double sum_clip = 0.0;
    double sum_val = 0.0;
    std::uint64_t total_actor_rows = 0U;
    std::uint64_t total_val_rows = 0U;
    double critic_ev = 0.0;
    double actor_kept_frac = 1.0;
    double anchor_kl = 0.0;
    double league_d_star = 0.0;
    double league_delta_pt_10d = 0.0;
    double chord_ce = -1.0;
    std::string league_opp;
    int total_updates = 0;
    std::uint32_t total_skips = 0U;
    float effective_lambda = 12.0F;
    bool critic_only = false;
    bool has_adv_stats = false;
    bool has_anchor_kl = false;
    bool has_league = false;
    bool has_league_dstar = false;
};

struct PpoAdvStageArgs {
    const hydra3::PolicyParams* anchor_params = nullptr;
    AnchorLogpCache* anchor_cache = nullptr;
    const std::uint8_t* h_legal_count = nullptr;
    int total_games = 0;
    int sp_games = 0;
    int lg_games = 0;
    int n_dec = 0;
    int critic_classes = 1;
    int crn_group = 1;
    int critic_warmup_gens = 0;
    float cur_lambda = 12.0F;
    float cur_kl = 0.0F;
    float gamma = 1.0F;
    float gae_lambda = 1.0F;
    float actor_keep_frac = 1.0F;
    bool adv_norm = false;
    bool easyppo_norm = false;
};

void prepare_ppo_adv_stage(
    const PpoAdvStageArgs& cfg,
    hydra3::PolicyRunner& runner,
    RolloutArchiveBuffers& arch,
    cudaStream_t stream,
    PpoGenMetrics& m
);

void print_ppo_generation_json(
    std::uint64_t generation,
    const std::filesystem::path& out_path,
    int games,
    int epochs,
    int n_dec,
    const PpoGenMetrics& m,
    bool telemetry,
    Clock::time_point t_gen0,
    Clock::time_point t_roll1,
    Clock::time_point t_learn0,
    Clock::time_point t_learn1,
    Clock::time_point t_save0,
    Clock::time_point t_save1
);

void print_usage();
int cmd_init(const std::vector<std::string>& args);
int cmd_eval(const std::vector<std::string>& args);
int cmd_ppo(const std::vector<std::string>& args);
int cmd_bc(const std::vector<std::string>& args);
int cmd_bench(const std::vector<std::string>& args);

}  // namespace hydra3::cli
