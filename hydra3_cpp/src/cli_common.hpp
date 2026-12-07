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
#include <utility>
#include <vector>

#include "cli_bc_types.hpp"
#include "cli_ppo_types.hpp"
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
                    cudaHostAllocPortable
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

// Manages a directory of historical Hydra-Omega snapshots + optional `bc_anchor.safetensors`
// for 100% from-scratch 1v3 league training. Implemented in `src/ppo_diag.cpp`.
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

void prepare_ppo_adv_stage(
    const PpoAdvStageArgs& cfg,
    hydra3::PolicyRunner& runner,
    RolloutArchiveBuffers& arch,
    cudaStream_t stream,
    PpoGenMetrics& m,
    PpoPhaseTimings& timings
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
    PpoWeightDiagTracker(PpoWeightDiagTracker&&) = delete;
    PpoWeightDiagTracker& operator=(PpoWeightDiagTracker&&) = delete;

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
int cmd_mjai_serve(const std::vector<std::string>& args);
int cmd_version();

}  // namespace hydra3::cli
