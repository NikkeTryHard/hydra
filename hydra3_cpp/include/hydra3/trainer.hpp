#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/config.hpp"
#include "hydra3/cublas_ctx.hpp"
#include "hydra3/kernels.cuh"
#include "hydra3/model.hpp"

namespace hydra3 {

struct OptimizerConfig {
    float lr = 3e-4f;
    float beta1 = 0.9f;
    float beta2 = 0.999f;
    float eps = 1e-8f;
    float weight_decay = 1e-2f;
    float max_grad_norm = 1.0f;
};

struct PpoConfig {
    float clip = 0.2f;
    float value_coef = 0.5f;
    float entropy_coef = 0.01f;
    bool bc_mode = false;
};

struct TrainStepMetrics {
    float loss = 0.0f;
    float policy_sum = 0.0f;
    float entropy_sum = 0.0f;
    float value_sum = 0.0f;
    float kl_sum = 0.0f;
    float clip_hits = 0.0f;
};

// Owns FP32 gradients, AdamW first/second moments, step counter, and non-finite counters
// aligned 1-to-1 with PolicyParams' flat 16B-aligned padded parameter arena.
class PolicyOptimState {
public:
    explicit PolicyOptimState(const PolicyParams& params);

    void zero_grads_async(cudaStream_t stream) const;
    void reset_optimizer_async(cudaStream_t stream) const;

    [[nodiscard]] float* grad_base() const noexcept {
        return grad_base_;
    }

    [[nodiscard]] float* m_base() const noexcept {
        return m_base_;
    }

    [[nodiscard]] float* v_base() const noexcept {
        return v_base_;
    }

    [[nodiscard]] float* grad(const PolicyParams& params, int id) const noexcept {
        return grad_base_ + params.specs()[static_cast<std::size_t>(id)].offset_elems;
    }

    [[nodiscard]] float* d_sum_sq() const noexcept {
        return d_sum_sq_;
    }

    [[nodiscard]] std::uint32_t* d_step_nonfinite() const noexcept {
        return d_step_nonfinite_;
    }

    [[nodiscard]] std::uint32_t* d_epoch_nonfinite() const noexcept {
        return d_epoch_nonfinite_;
    }

    [[nodiscard]] std::uint32_t* d_step_t() const noexcept {
        return d_step_t_;
    }

    [[nodiscard]] std::size_t padded_numel() const noexcept {
        return padded_numel_;
    }

    [[nodiscard]] std::size_t arena_bytes() const noexcept {
        return arena_.bytes();
    }

    [[nodiscard]] std::uint32_t download_step(cudaStream_t stream = nullptr) const;
    [[nodiscard]] std::uint32_t download_epoch_nonfinite(cudaStream_t stream = nullptr) const;
    void reset_epoch_nonfinite_async(cudaStream_t stream = nullptr) const;

private:
    std::size_t padded_numel_ = 0U;
    GpuArena arena_;
    float* grad_base_ = nullptr;
    float* m_base_ = nullptr;
    float* v_base_ = nullptr;
    float* d_sum_sq_ = nullptr;
    std::uint32_t* d_step_nonfinite_ = nullptr;
    std::uint32_t* d_epoch_nonfinite_ = nullptr;
    std::uint32_t* d_step_t_ = nullptr;
};

// Single-arena training workspace that recomputes QKV and H1. It stays at or below
// 300 MiB at B = 1024 and N_cap = 12288.
class PolicyTrainWorkspace {
public:
    PolicyTrainWorkspace(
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

    // BF16 saved activations and shared scratch. Exact lifetime aliasing keeps the
    // arena at or below 300 MiB.
    std::vector<__nv_bfloat16*> x_in_blk;
    std::vector<__nv_bfloat16*> x_mid_blk;
    std::vector<__nv_bfloat16*> attn_o;
    std::vector<__nv_bfloat16*>
        qkv_saved;  // non-null for the top min(depth, 2) layers, which skip the QKV recompute
    __nv_bfloat16* x_final = nullptr;
    __nv_bfloat16* encoded = nullptr;
    __nv_bfloat16* d_encoded = nullptr;  // aliases encoded in place after the critic backward pass

    __nv_bfloat16* desc_pre = nullptr;
    __nv_bfloat16* desc_hid = nullptr;
    __nv_bfloat16* delta_hid = nullptr;
    __nv_bfloat16* pub_out = nullptr;
    __nv_bfloat16* priv_out = nullptr;
    __nv_bfloat16* fuse_ln = nullptr;
    __nv_bfloat16* fuse_h1_pre = nullptr;
    __nv_bfloat16* fuse_h1 = nullptr;
    __nv_bfloat16* fuse_out = nullptr;
    __nv_bfloat16* score_ln = nullptr;
    __nv_bfloat16* score_h1_pre = nullptr;
    __nv_bfloat16* score_h1 = nullptr;
    __nv_bfloat16* critic_ln = nullptr;
    __nv_bfloat16* critic_h1_pre = nullptr;
    __nv_bfloat16* critic_h1 = nullptr;

    __nv_bfloat16* tile_all_buf =
        nullptr;  // [B*(34*tile_cols + 4*W + W)] live during scorer fwd+bwd
    __nv_bfloat16* d_tile_all_buf = nullptr;  // aliases dead pub_out..score_h1 during scorer bwd
    __nv_bfloat16* buf_3d_fwd =
        nullptr;  // aliases stage_pool AFTER x_final+encoded during encoder fwd
    __nv_bfloat16* buf_3d_a =
        nullptr;  // aliases stage_pool during encoder bwd (after norm_out bwd)
    __nv_bfloat16* buf_3d_b = nullptr;  // aliases stage_pool during encoder bwd
    __nv_bfloat16* d_res = nullptr;  // [max(B*40, 2*N), W]
    __nv_bfloat16* d_branch = nullptr;  // [max(B*40, 2*N), W]
    __nv_bfloat16* d_aux = nullptr;  // [max(B*39, 2*N), W]
    __nv_bfloat16* d_bgrad_bf16 =
        nullptr;  // [max(F, 3*W)] scratch for cuBLASLt DGELU_BGRAD bias out

    // FP32 statistics and loss metrics, shared by the BF16 and FP32 modes.
    float *norm_in_mean = nullptr, *norm_in_rstd = nullptr;
    float *norm_out_mean = nullptr, *norm_out_rstd = nullptr;
    std::vector<float*> ln_attn_mean, ln_attn_rstd;
    std::vector<float*> ln_ff_mean, ln_ff_rstd;
    std::vector<float*> attn_lse;
    float *fuse_mean = nullptr, *fuse_rstd = nullptr;
    float *score_mean = nullptr, *score_rstd = nullptr;
    float *critic_mean = nullptr, *critic_rstd = nullptr;
    float *logits_f32 = nullptr, *values_f32 = nullptr;
    float *d_logits_f32 = nullptr, *d_values_f32 = nullptr;
    float* d_metrics6 = nullptr;
    std::uint32_t* d_actor_rows = nullptr;
    kernels::PackedScorerGradsF32 shared_grads{};
    std::byte* shared_grads_raw = nullptr;
    std::size_t shared_grads_bytes = 0U;

    // Optional FP32 activation buffers, allocated only when enable_fp32 is true.
    float* fx_pre_in = nullptr;
    std::vector<float*> fx_in_blk;
    std::vector<float*> fx_mid_blk;
    std::vector<float*> fattn_o;
    float* fx_final = nullptr;
    float* fencoded = nullptr;
    float* fd_encoded = nullptr;

    float* fdesc_pre = nullptr;
    float* fdesc_hid = nullptr;
    float* fdelta_hid = nullptr;
    float* fpub_out = nullptr;
    float* fpriv_out = nullptr;
    float* ffuse_ln = nullptr;
    float* ffuse_h1_pre = nullptr;
    float* ffuse_h1 = nullptr;
    float* ffuse_out = nullptr;
    float* fscore_ln = nullptr;
    float* fscore_h1_pre = nullptr;
    float* fscore_h1 = nullptr;
    float* fcritic_ln = nullptr;
    float* fcritic_h1_pre = nullptr;
    float* fcritic_h1 = nullptr;

    float* fbuf_3d_a = nullptr;
    float* fbuf_3d_b = nullptr;
    float* fd_res = nullptr;
    float* fd_branch = nullptr;
    float* fd_aux = nullptr;

private:
    int max_batch_ = 0;
    int max_cand_rows_ = 0;
    GpuArena bf16_arena_;
    GpuArena fp32_arena_;
};

// Runs the forward pass, the PPO or behaviour-cloning loss, the recompute
// backward pass, and the two-kernel gradient norm and AdamW step.
class PolicyTrainer {
public:
    explicit PolicyTrainer(std::size_t cublas_ws_bytes = 32U * 1024U * 1024U)
        : cublas_(cublas_ws_bytes, true) {}

    // Probe every forward and backward cuBLASLt plan for the fixed (batch, cand_rows)
    // shape before graph capture.
    void prepare_bf16(
        const ModelConfig& cfg,
        int batch,
        int cand_rows,
        cudaStream_t stream = nullptr
    );

    // Run the BF16 forward pass, the PPO or behaviour-cloning loss, and the full
    // backward pass into optim.grad_base().
    void forward_backward_bf16(
        const PolicyParams& params,
        PolicyOptimState& optim,
        PolicyTrainWorkspace& ws,
        const __nv_bfloat16* tokens_bf16,
        const std::int8_t* desc_i8,
        const std::uint32_t* offsets,
        const std::uint8_t* legal_count,
        const std::uint8_t* chosen_idx,
        const float* target,
        const float* old_logp,
        const float* old_value,
        int batch,
        int cand_rows,
        const PpoConfig& ppo_cfg,
        cudaStream_t stream
    );

    // Run the exact FP32 forward pass, the PPO or behaviour-cloning loss, and the
    // full backward pass into optim.grad_base().
    void forward_backward_fp32(
        const PolicyParams& params,
        PolicyOptimState& optim,
        PolicyTrainWorkspace& ws,
        const float* tokens_fp32,
        const std::int8_t* desc_i8,
        const std::uint32_t* offsets,
        const std::uint8_t* legal_count,
        const std::uint8_t* chosen_idx,
        const float* target,
        const float* old_logp,
        const float* old_value,
        int batch,
        int cand_rows,
        const PpoConfig& ppo_cfg,
        cudaStream_t stream
    );

    // Two-kernel zero-sync gradient norm and vectorized AdamW, followed by the BF16
    // and derived weight refresh.
    void step_optimizer_bf16(
        PolicyParams& params,
        PolicyOptimState& optim,
        const OptimizerConfig& opt_cfg,
        cudaStream_t stream
    );

    void step_optimizer_fp32(
        PolicyParams& params,
        PolicyOptimState& optim,
        const OptimizerConfig& opt_cfg,
        cudaStream_t stream
    );

    [[nodiscard]] static TrainStepMetrics download_metrics(
        const PolicyTrainWorkspace& ws,
        cudaStream_t stream = nullptr
    );

    [[nodiscard]] CublasLtContext& cublas() noexcept {
        return cublas_;
    }

private:
    CublasLtContext cublas_;
};

// Minibatch PPO and behaviour-cloning trainer with three graphed candidate buckets:
// fast (8,320), mid (8,960), and full (12,288). Each CUDA Graph captures the whole
// minibatch update: gather, forward, loss, backward, gradient norm, AdamW, and pack.
// The graphs replay across an entire epoch with no per-minibatch host
// synchronisation, and a trailing slice smaller than batch_size, or one larger than
// cand_cap, falls back to the eager path.
class GraphedMinibatchTrainer {
public:
    GraphedMinibatchTrainer(const ModelConfig& cfg, int batch_size = 1024, int cand_cap = 12288);
    ~GraphedMinibatchTrainer();

    GraphedMinibatchTrainer(const GraphedMinibatchTrainer&) = delete;
    GraphedMinibatchTrainer& operator=(const GraphedMinibatchTrainer&) = delete;

    struct EpochStats {
        int minibatches = 0;
        std::uint64_t decisions_processed = 0U;
        std::uint64_t trainable_decisions = 0U;
        std::uint32_t nonfinite_skips = 0U;
        double policy_loss = 0.0;
        double value_loss = 0.0;
        double entropy = 0.0;
        double approx_kl = 0.0;
        double clip_fraction = 0.0;
        double elapsed_ms = 0.0;
        double dec_per_sec = 0.0;
    };

    // Run one full epoch over total_decisions items, shuffled by the host permutation
    // perm, whose length must be at least total_decisions. When h_legal_count is
    // provided, each minibatch is routed on the host to the tightest tier graph
    // (tier0, tier1, or tier2), with no GPU synchronisation.
    EpochStats run_epoch_bf16(
        PolicyParams& params,
        PolicyOptimState& optim,
        PolicyTrainer& trainer,
        const kernels::ArchiveGatherSrc& archive,
        const std::uint32_t* h_perm,
        int total_decisions,
        const PpoConfig& ppo_cfg,
        const OptimizerConfig& opt_cfg,
        cudaStream_t stream,
        const std::uint8_t* h_legal_count = nullptr,
        bool include_tail = false
    );

    [[nodiscard]] std::size_t workspace_bytes() const noexcept {
        return ws_.bf16_arena_bytes();
    }

private:
    void destroy_graphs() noexcept;
    void ensure_perm_capacity(std::size_t count);

    static constexpr int kTiers = 3;

    ModelConfig cfg_;
    int batch_size_ = 1024;
    int cand_cap_ = 12288;
    std::array<int, kTiers> tier_caps_{8320, 8960, 12288};
    PolicyTrainWorkspace ws_;
    GpuArena mb_arena_;

    std::uint32_t* d_mb_cursor_ =
        nullptr;  // 1 u32 incremented in-graph (zero inter-graph D2D copy!)
    kernels::MinibatchDst mb_dst_{};
    float* d_epoch_metrics6_ = nullptr;
    std::uint64_t* d_epoch_actor_rows_ = nullptr;

    std::uint32_t* d_perm_ = nullptr;
    std::size_t d_perm_cap_ = 0U;

    cudaStream_t own_stream_ = nullptr;
    std::array<cudaGraphExec_t, kTiers> graphs_{nullptr, nullptr, nullptr};
    const void* cap_params_ = nullptr;
    const void* cap_archive_ = nullptr;
    const void* cap_perm_ = nullptr;
    float cap_lr_ = -1.0f;
    bool cap_bc_ = false;
};

}  // namespace hydra3
