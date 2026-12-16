#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <string_view>

#include "hydra3/v71/config.hpp"

namespace hydra3::v71 {

class V71PolicyParams;
class V71OptimState;
struct V71OptimConfig;

inline constexpr std::string_view kCheckpointFormatV71 = "hydra3.policy.v71";
inline constexpr std::string_view kArchVersionV71 = "v7.1";

struct V71BcStateJson {
    std::size_t epoch = 0U;
    std::size_t chunk_idx = 0U;
    std::size_t next_game_cursor = 0U;
    std::size_t next_decision_offset = 0U;
    std::uint64_t decisions_seen = 0U;
    double best_val_ce = 1e30;
    bool has_best_val_ce = false;
};

struct V71CheckpointMeta {
    V71ModelConfig config{};
    std::uint64_t updates = 0U;
    std::uint32_t opt_step = 0U;
    bool has_optimizer = false;
    bool has_rng = false;
    std::uint64_t rng_seed = 1ULL;
    std::string bc_state_json;
    std::string provenance_json;
    std::string lineage_json;
    std::string run_id;
    std::uint32_t phase_idx = 0U;
    std::string parent_ckpt_path;
    std::string parent_ckpt_sha256;
    std::string anchor_ckpt_sha256;
    std::string cli_argv_json;
    std::string arch_version = "v7.1";
    std::string precision = "fp32";
    std::string soup_sources_json;
};

// Pure-host helpers (zero CUDA API calls; safe for hydra3_host & ASan CPU tests).
[[nodiscard]] bool v71_model_configs_match(
    const V71ModelConfig& a,
    const V71ModelConfig& b
) noexcept;

[[nodiscard]] V71BcStateJson parse_v71_bc_state_json(std::string_view json);
[[nodiscard]] std::string format_v71_bc_state_json(const V71BcStateJson& state);

[[nodiscard]] std::map<std::string, std::string> build_v71_checkpoint_metadata_map(
    const V71ModelConfig& cfg,
    std::size_t total_numel,
    bool save_opt,
    std::uint32_t step,
    const V71CheckpointMeta& meta
);

[[nodiscard]] V71CheckpointMeta parse_v71_checkpoint_metadata_map(
    const std::map<std::string, std::string>& md,
    const std::filesystem::path& path_for_err = {}
);

[[nodiscard]] bool is_v71_checkpoint(const std::filesystem::path& path);
[[nodiscard]] V71CheckpointMeta read_v71_checkpoint_meta(const std::filesystem::path& path);

// Crash-safe atomic FP32 .safetensors save/load for V71PolicyParams (+ optional V71OptimState).
void save_v71_checkpoint(
    const std::filesystem::path& path,
    const V71PolicyParams& params,
    const V71OptimState* optim,
    const V71CheckpointMeta& meta,
    cudaStream_t stream = nullptr
);

void load_v71_checkpoint(
    const std::filesystem::path& path,
    V71PolicyParams& params,
    V71OptimState* optim,
    V71CheckpointMeta* meta_out = nullptr,
    cudaStream_t stream = nullptr,
    bool require_optimizer = false
);

[[nodiscard]] std::unique_ptr<V71PolicyParams> load_v71_checkpoint_new(
    const std::filesystem::path& path,
    PrecisionMode precision = PrecisionMode::Fp32,
    V71CheckpointMeta* meta_out = nullptr,
    cudaStream_t stream = nullptr
);

}  // namespace hydra3::v71
