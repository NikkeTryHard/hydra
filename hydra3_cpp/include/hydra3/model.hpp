#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/config.hpp"
#include "hydra3/cublas_ctx.hpp"
#include "hydra3/io_safetensors.hpp"
#include "hydra3/kernels.cuh"
#include "mahcu/cuda_batch.hpp"

namespace hydra3 {

struct ParamSpec {
    std::string name;
    std::vector<std::size_t> shape;
    std::size_t numel = 0U;
    std::size_t offset_elems =
        0U;  // Multiple of 8 elements (>= 16B aligned in BF16 and 32B in FP32)
};

// Direct index table for fast parameter pointer lookup without string hashing.
struct PolicyParamIds {
    int features_w = -1, features_b = -1;
    int role_suit = -1, role_rank = -1, role_honor = -1, role_seat = -1, role_match = -1;
    int norm_in_w = -1, norm_in_b = -1;

    struct BlockIds {
        int norm_attn_w = -1, norm_attn_b = -1;
        int qkv_w = -1, qkv_b = -1;
        int attn_out_w = -1, attn_out_b = -1;
        int norm_ff_w = -1, norm_ff_b = -1;
        int ff0_w = -1, ff0_b = -1;
        int ff2_w = -1, ff2_b = -1;
    };

    std::vector<BlockIds> blocks;

    int norm_out_w = -1, norm_out_b = -1;

    int desc_kind = -1, desc_null_seat = -1, desc_null_tile = -1;
    int desc_p0_w = -1, desc_p0_b = -1;
    int desc_p2_w = -1, desc_p2_b = -1;

    int edit0_w = -1, edit0_b = -1;
    int edit2_w = -1, edit2_b = -1;
    int fuse_ln_w = -1, fuse_ln_b = -1;
    int fuse1_w = -1, fuse1_b = -1;
    int fuse3_w = -1, fuse3_b = -1;

    int score_ln_w = -1, score_ln_b = -1;
    int score1_w = -1, score1_b = -1;
    int score3_w = -1, score3_b = -1;

    int critic_ln_w = -1, critic_ln_b = -1;
    int critic1_w = -1, critic1_b = -1;
    int critic3_w = -1, critic3_b = -1;
};

// Owns the flat, 16-byte-aligned FP32 master parameters, the BF16 compute copies,
// and the packed derived scorer views.
class PolicyParams {
public:
    explicit PolicyParams(const ModelConfig& cfg);

    [[nodiscard]] const ModelConfig& config() const noexcept {
        return cfg_;
    }

    [[nodiscard]] const std::vector<ParamSpec>& specs() const noexcept {
        return specs_;
    }

    [[nodiscard]] const PolicyParamIds& ids() const noexcept {
        return ids_;
    }

    [[nodiscard]] std::size_t total_numel() const noexcept {
        return total_numel_;
    }

    [[nodiscard]] std::size_t padded_numel() const noexcept {
        return padded_numel_;
    }

    // Load FP32 parameters from a safetensors file, using a prefix such as "w." for
    // fixtures or an empty prefix for a v2 checkpoint. The parameters are uploaded
    // to the GPU, converted to BF16, and the derived role and scorer weights are packed.
    void load_safetensors(
        const SafeTensorsFile& file,
        std::string_view prefix = "",
        cudaStream_t stream = nullptr
    );

    // Synchronize BF16 compute weights and packed derived views from FP32 master weights.
    void sync_bf16_and_derived(cudaStream_t stream = nullptr);

    // Refresh the FP32 packed derived views from the FP32 master weights, for parity
    // checks and gradient checks.
    void sync_fp32_derived(cudaStream_t stream = nullptr);

    [[nodiscard]] float* fp32_base() const noexcept {
        return fp32_base_;
    }

    [[nodiscard]] __nv_bfloat16* bf16_base() const noexcept {
        return bf16_base_;
    }

    [[nodiscard]] float* fp32(int id) const noexcept {
        return fp32_base_ + specs_[static_cast<std::size_t>(id)].offset_elems;
    }

    [[nodiscard]] __nv_bfloat16* bf16(int id) const noexcept {
        return bf16_base_ + specs_[static_cast<std::size_t>(id)].offset_elems;
    }

    [[nodiscard]] const __nv_bfloat16* role_table_bf16() const noexcept {
        return role_table_bf16_;
    }

    [[nodiscard]] const float* role_table_fp32() const noexcept {
        return role_table_fp32_;
    }

    [[nodiscard]] const kernels::PackedScorerWeightsBf16& packed_bf16() const noexcept {
        return packed_bf16_;
    }

    [[nodiscard]] const kernels::PackedScorerWeightsFp32& packed_fp32() const noexcept {
        return packed_fp32_;
    }

private:
    int add_param(std::string name, std::vector<std::size_t> shape);

    ModelConfig cfg_;
    std::vector<ParamSpec> specs_;
    PolicyParamIds ids_;
    std::size_t total_numel_ = 0U;
    std::size_t padded_numel_ = 0U;

    GpuArena arena_;
    float* fp32_base_ = nullptr;
    __nv_bfloat16* bf16_base_ = nullptr;
    __nv_bfloat16* role_table_bf16_ = nullptr;
    float* role_table_fp32_ = nullptr;
    kernels::PackedScorerWeightsBf16 packed_bf16_{};
    kernels::PackedScorerWeightsFp32 packed_fp32_{};
};

// Optional host-downloaded layer outputs for layer-by-layer parity verification.
struct ForwardDebugCapture {
    std::vector<float> x_in;
    std::vector<std::vector<float>> block_out;
    std::vector<float> encoded;
    std::vector<float> public_out;
    std::vector<float> private_out;
    std::vector<float> fused_out;
};

// Single-arena inference workspace for BF16 or FP32 forward passes.
class PolicyForwardWorkspace {
public:
    PolicyForwardWorkspace(
        const ModelConfig& cfg,
        int max_batch,
        int max_cand_rows,
        bool enable_fp32 = false
    );

    [[nodiscard]] int max_batch() const noexcept {
        return max_batch_;
    }

    [[nodiscard]] int max_cand_rows() const noexcept {
        return max_cand_rows_;
    }

    [[nodiscard]] std::size_t bf16_arena_bytes() const noexcept {
        return bf16_arena_.bytes();
    }

    // BF16 activation buffers
    __nv_bfloat16* x_a = nullptr;  // [B*39, D]
    __nv_bfloat16* x_b = nullptr;  // [B*39, D]
    __nv_bfloat16* ln_buf = nullptr;  // [B*39, D]
    __nv_bfloat16* qkv = nullptr;  // [B*39, 3*D]
    __nv_bfloat16* attn_o = nullptr;  // [B*39, D]
    __nv_bfloat16* ff_h1 = nullptr;  // [B*39, F]
    __nv_bfloat16* encoded = nullptr;  // [B*39, D]
    __nv_bfloat16* tiles_in = nullptr;  // [B*34, D]
    __nv_bfloat16* seats_in = nullptr;  // [B*4, D]
    __nv_bfloat16* global_in = nullptr;  // [B, 2*D]
    __nv_bfloat16* tile_all = nullptr;  // [B*34, 3*D (or 2*D)]
    __nv_bfloat16* seat_proj = nullptr;  // [B*4, D]
    __nv_bfloat16* global_term = nullptr;  // [B, D]
    __nv_bfloat16* desc_hid = nullptr;  // [N, D]
    __nv_bfloat16* delta_hid = nullptr;  // [N, D]
    __nv_bfloat16* pub_out = nullptr;  // [N, D]
    __nv_bfloat16* priv_out = nullptr;  // [N, D]
    __nv_bfloat16* fuse_ln = nullptr;  // [N, 2*D]
    __nv_bfloat16* fuse_h1 = nullptr;  // [N, D]
    __nv_bfloat16* fuse_out = nullptr;  // [N, D]
    __nv_bfloat16* score_ln = nullptr;  // [N, D]
    __nv_bfloat16* score_h1 = nullptr;  // [N, D]
    __nv_bfloat16* critic_ln = nullptr;  // [B, 2*D]
    __nv_bfloat16* critic_h1 = nullptr;  // [B, D]

    // Optional FP32 activation buffers, allocated only when enable_fp32 is true.
    float* fx_a = nullptr;
    float* fx_b = nullptr;
    float* fln_buf = nullptr;
    float* fqkv = nullptr;
    float* fattn_o = nullptr;
    float* fff_h1 = nullptr;
    float* fencoded = nullptr;
    float* ftiles_in = nullptr;
    float* fseats_in = nullptr;
    float* fglobal_in = nullptr;
    float* ftile_all = nullptr;
    float* fseat_proj = nullptr;
    float* fglobal_term = nullptr;
    float* fdesc_hid = nullptr;
    float* fdelta_hid = nullptr;
    float* fpub_out = nullptr;
    float* fpriv_out = nullptr;
    float* ffuse_ln = nullptr;
    float* ffuse_h1 = nullptr;
    float* ffuse_out = nullptr;
    float* fscore_ln = nullptr;
    float* fscore_h1 = nullptr;
    float* fcritic_ln = nullptr;
    float* fcritic_h1 = nullptr;

private:
    int max_batch_ = 0;
    int max_cand_rows_ = 0;
    GpuArena bf16_arena_;
    GpuArena fp32_arena_;
};

// Stateless forward executor that uses cached cuBLASLt plans and custom pure-CUDA
// kernels.
class PolicyRunner {
public:
    explicit PolicyRunner(
        std::size_t cublas_ws_bytes = 32U * 1024U * 1024U,
        bool allow_inplace_reduction = false
    )
        : cublas_(cublas_ws_bytes, allow_inplace_reduction) {}

    // Pre-probe all cuBLASLt plans for fixed (batch, cand_rows) outside CUDA Graph capture.
    void prepare_bf16(
        const ModelConfig& cfg,
        int batch,
        int cand_rows,
        cudaStream_t stream = nullptr
    );

    void forward_ragged_bf16(
        const PolicyParams& params,
        PolicyForwardWorkspace& ws,
        const __nv_bfloat16* tokens_bf16,
        const std::int8_t* desc_i8,
        const std::uint32_t* offsets,
        const std::uint8_t* legal_count,
        int batch,
        int cand_rows,
        float* out_logits_f32,
        float* out_values_f32,
        cudaStream_t stream,
        ForwardDebugCapture* debug = nullptr
    );

    void forward_ragged_fp32(
        const PolicyParams& params,
        PolicyForwardWorkspace& ws,
        const float* tokens_fp32,
        const std::int8_t* desc_i8,
        const std::uint32_t* offsets,
        const std::uint8_t* legal_count,
        int batch,
        int cand_rows,
        float* out_logits_f32,
        float* out_values_f32,
        cudaStream_t stream,
        ForwardDebugCapture* debug = nullptr
    );

    [[nodiscard]] CublasLtContext& cublas() noexcept {
        return cublas_;
    }

private:
    CublasLtContext cublas_;
};

// Fixed-address per-turn staging buffer and multi-tier CUDA Graphs for self-play
// collection.
class GraphedRolloutCollector {
public:
    GraphedRolloutCollector(const ModelConfig& cfg, int games, int max_turn_acts_per_game = 16);
    ~GraphedRolloutCollector();

    GraphedRolloutCollector(const GraphedRolloutCollector&) = delete;
    GraphedRolloutCollector& operator=(const GraphedRolloutCollector&) = delete;

    struct RolloutStats {
        std::uint64_t total_decisions = 0U;
        std::uint64_t total_candidates = 0U;
        int turns_executed = 0;
        double elapsed_ms = 0.0;
    };

    // Run a full cohort of `games` hanchan from current reset state of `batch` to completion
    // using captured CUDA Graphs (full / half / quarter tail compaction) replayed in 32-turn
    // chunks with zero per-turn host sync.
    RolloutStats collect_cohort(
        mahcu::CudaBatch& batch,
        const PolicyParams& params,
        PolicyRunner& runner,
        std::uint64_t rng_seed,
        bool greedy,
        const kernels::EpisodeAppendViews* archive = nullptr
    );

private:
    void destroy_graph() noexcept;

    // Eight tiers. Tier 0 covers full initialization, with G games and room for 16
    // actions per game while the opening turns stay synchronized. Tier 1 covers the
    // steady state, with about 10.5 actions per game. The remaining tiers shrink the
    // game count to seven eighths, three quarters, one half, one quarter, one eighth,
    // and one sixteenth of G.
    static constexpr int kGraphTiers = 8;

    ModelConfig cfg_;
    int games_ = 0;
    int max_turn_acts_per_game_ = 16;
    int max_turn_acts_ = 0;
    PolicyForwardWorkspace ws_;
    GpuArena stage_arena_;

    mahcu::CompactArchiveViews turn_arch_{};
    kernels::TurnStageViews turn_src_{};
    float* turn_logits_ = nullptr;
    float* turn_values_ = nullptr;
    std::uint8_t* turn_chosen_ = nullptr;
    float* turn_old_logp_ = nullptr;
    float* turn_old_value_ = nullptr;
    std::uint32_t* d_step_counter_ = nullptr;
    std::uint64_t* d_rng_seed_ = nullptr;

    // Cached tiered graphs keyed by (batch_ptr, params_base, archive_tokens, greedy).
    // The RNG seed lives in device memory at d_rng_seed_, so changing the seed never
    // forces the graphs to be recaptured.
    cudaGraphExec_t graph_exec_[kGraphTiers]{
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr
    };
    int tier_games_[kGraphTiers]{0, 0, 0, 0, 0, 0, 0, 0};
    int tier_acts_[kGraphTiers]{0, 0, 0, 0, 0, 0, 0, 0};
    const void* cap_batch_ = nullptr;
    const void* cap_params_ = nullptr;
    const void* cap_archive_ = nullptr;
    bool cap_greedy_ = false;
};

}  // namespace hydra3
