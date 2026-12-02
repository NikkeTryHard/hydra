#pragma once

#include "hydra3/config.hpp"
#include "hydra3/model.hpp"
#include "hydra3/trainer.hpp"

#include <cuda_runtime_api.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

namespace hydra3 {

inline constexpr std::string_view kCheckpointFormatV2 = "hydra3.policy.v2";
inline constexpr std::string_view kCheckpointUtilityV1 =
        "tenhou_4p_hanchan_centered_placement_v1";

struct CheckpointMeta {
    ModelConfig config{};
    std::uint64_t updates = 0U;
    bool has_optimizer = false;
    OptimizerConfig opt_cfg{};
    std::uint32_t opt_step = 0U;
    bool has_rng = false;
    std::uint64_t rng_seed = 0U;
    std::string bc_state_json;
};

// Seeded PyTorch-distribution weight initialization (Kaiming uniform Linear weight/bias,
// standard normal Embeddings, zeros for null/match vectors, ones/zeros for LayerNorm).
void init_policy_seeded(PolicyParams &params, std::uint64_t seed, cudaStream_t stream = nullptr);

// Parse and strictly validate hydra3.policy.v2 metadata from a safetensors checkpoint.
[[nodiscard]] CheckpointMeta read_checkpoint_meta(const std::filesystem::path &path);

// Crash-safe atomic safetensors v2 save (weights + optional opt.m.* / opt.v.* moments).
void save_checkpoint_v2(const std::filesystem::path &path, const PolicyParams &params,
                        const PolicyOptimState *optim, const CheckpointMeta &meta,
                        cudaStream_t stream = nullptr);

// Load weights (and optional optimizer moments + step) into an existing PolicyParams.
void load_checkpoint_v2(const std::filesystem::path &path, PolicyParams &params,
                        PolicyOptimState *optim, CheckpointMeta *meta_out = nullptr,
                        cudaStream_t stream = nullptr);

// Read checkpoint metadata, construct matching PolicyParams, and load weights on GPU.
[[nodiscard]] std::unique_ptr<PolicyParams>
load_checkpoint_v2_new(const std::filesystem::path &path, CheckpointMeta *meta_out = nullptr,
                       cudaStream_t stream = nullptr);

} // namespace hydra3
