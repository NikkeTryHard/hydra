#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <string_view>

#include "hydra3/config.hpp"
#include "hydra3/model.hpp"
#include "hydra3/trainer.hpp"

namespace hydra3 {

inline constexpr std::string_view kCheckpointFormatV2 = "hydra3.policy.v2";
inline constexpr std::string_view kCheckpointUtilityV1 = "tenhou_4p_hanchan_centered_placement_v1";

struct CheckpointMeta {
    ModelConfig config{};
    std::uint64_t updates = 0U;
    bool has_optimizer = false;
    OptimizerConfig opt_cfg{};
    std::uint32_t opt_step = 0U;
    bool has_rng = false;
    std::uint64_t rng_seed = 0U;
    bool has_ppo_lambda = false;
    float ppo_lambda = 12.0F;
    bool has_ppo_best_eval_pt10 = false;
    double ppo_best_eval_pt10 = -1e30;
    std::string bc_state_json;
    std::string provenance_json;
    std::string lineage_json;
    std::string run_id;
    std::uint32_t phase_idx = 0U;
    std::string parent_ckpt_path;
    std::string parent_ckpt_sha256;
    std::string anchor_ckpt_sha256;
    std::string cli_argv_json;
    std::string arch_version = "v7";
    std::string precision = "fp32";
};

struct BcStateJson {
    std::size_t next_game_cursor = 0U;
    std::size_t next_decision_offset = 0U;
    double best_val_ce = 1e30;
    std::size_t chunks_done = 0U;
    bool has_best_val_ce = false;
};

[[nodiscard]] BcStateJson parse_bc_state_json(std::string_view json);
[[nodiscard]] std::string format_bc_state_json(const BcStateJson& state);

// Pure host metadata helpers (zero CUDA API calls; safe for CPU ASan targets).
[[nodiscard]] std::map<std::string, std::string> build_checkpoint_metadata_map(
    const ModelConfig& cfg,
    std::size_t total_numel,
    bool save_opt,
    std::uint32_t step,
    const CheckpointMeta& meta
);

[[nodiscard]] CheckpointMeta parse_checkpoint_metadata_map(
    const std::map<std::string, std::string>& md,
    const std::filesystem::path& path_for_err = {}
);

[[nodiscard]] std::string append_resume_lineage_json(
    std::string_view prev_lineage_json,
    std::uint32_t phase_idx,
    std::uint64_t updates,
    std::string_view parent_sha256
);

// Seeded initialization that matches PyTorch's distributions: Kaiming uniform for
// Linear weights and biases, standard normal for embeddings, zeros for the null
// and match vectors, and ones or zeros for LayerNorm.
void init_policy_seeded(PolicyParams& params, std::uint64_t seed, cudaStream_t stream = nullptr);

// Parse and strictly validate hydra3.policy.v2 metadata from a safetensors checkpoint.
[[nodiscard]] CheckpointMeta read_checkpoint_meta(const std::filesystem::path& path);

// Crash-safe atomic safetensors v2 save: the weights, plus the optional opt.m.* and
// opt.v.* optimizer moments.
void save_checkpoint_v2(
    const std::filesystem::path& path,
    const PolicyParams& params,
    const PolicyOptimState* optim,
    const CheckpointMeta& meta,
    cudaStream_t stream = nullptr
);

// Load weights (and optional optimizer moments + step) into an existing PolicyParams.
void load_checkpoint_v2(
    const std::filesystem::path& path,
    PolicyParams& params,
    PolicyOptimState* optim,
    CheckpointMeta* meta_out = nullptr,
    cudaStream_t stream = nullptr
);

// Read checkpoint metadata, construct matching PolicyParams, and load weights on GPU.
[[nodiscard]] std::unique_ptr<PolicyParams> load_checkpoint_v2_new(
    const std::filesystem::path& path,
    CheckpointMeta* meta_out = nullptr,
    cudaStream_t stream = nullptr
);

// Asynchronous checkpoint & snapshot writer backed by persistent pinned host buffers,
// a dedicated non-blocking D2H copy stream, and a background I/O thread. When both
// `out_path` and `snap_path` are non-empty, weights are copied D2H once and reused.
class AsyncCheckpointWriter {
public:
    AsyncCheckpointWriter();
    ~AsyncCheckpointWriter();

    AsyncCheckpointWriter(const AsyncCheckpointWriter&) = delete;
    AsyncCheckpointWriter& operator=(const AsyncCheckpointWriter&) = delete;
    AsyncCheckpointWriter(AsyncCheckpointWriter&&) = delete;
    AsyncCheckpointWriter& operator=(AsyncCheckpointWriter&&) = delete;

    void enqueue_save(
        const std::filesystem::path& out_path,
        const std::filesystem::path& snap_path,
        const PolicyParams& params,
        const PolicyOptimState* optim,
        const CheckpointMeta& meta,
        cudaStream_t src_stream = nullptr
    );

    void wait_for_copy(cudaStream_t dst_stream) const;
    [[nodiscard]] bool is_idle() const noexcept;
    void wait();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace hydra3
