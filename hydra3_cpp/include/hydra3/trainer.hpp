#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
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
#include "hydra3/slot_layout.hpp"

namespace hydra3 {

struct OptimizerConfig {
    float lr = 3e-4f;
    float beta1 = 0.9f;
    float beta2 = 0.999f;
    float eps = 1e-8f;
    float weight_decay = 1e-2f;
    float max_grad_norm = 1.0f;
    float min_lr = 0.0f;
    std::uint32_t warmup_steps = 0U;
    std::uint32_t total_steps = 0U;  // 0 => constant lr (legacy behavior)
    int grad_accum = 1;
    float enc_lr_scale = 1.0f;
    float anchor_wd = 0.0f;
    const float* d_anchor_fp32 = nullptr;
    bool selective_wd = true;
};

enum class AnchorKlMode : std::uint8_t {
    Reverse = 0U,
    Forward = 1U,
    Symmetric = 2U,
};

struct PpoConfig {
    float clip = 0.2f;
    float value_coef = 0.5f;
    float entropy_coef = 0.01f;
    bool bc_mode = false;
    bool train_value_in_bc = false;
    bool critic_only = false;  // Frozen-actor critic warmup (Three Regimes O2O, 2510.01460)
    bool chord_parabolic = false;  // CHORD parabolic 4*p*(1-p) BC weighting (2508.11408)
    float ppo_lambda = 12.0F;
    float anchor_kl_coef = 0.0F;  // Direct analytic anchor KL loss coefficient
    bool detach_critic_encoder = false;  // Stop critic backward at encoder output
    AnchorKlMode anchor_kl_mode = AnchorKlMode::Reverse;

    [[nodiscard]] bool run_critic() const noexcept {
        return critic_only || !bc_mode || (train_value_in_bc && value_coef > 0.0f);
    }
};

struct TrainStepMetrics {
    float loss = 0.0f;
    float policy_sum = 0.0f;
    float entropy_sum = 0.0f;
    float value_sum = 0.0f;
    float kl_sum = 0.0f;
    float clip_hits = 0.0f;
    float clip_hi_hits = 0.0f;
    float clip_lo_hits = 0.0f;
    float ratio_max = 0.0f;
    float ratio_min = 0.0f;
};

// Owns FP32 gradients, AdamW first/second moments, step counter, and non-finite counters
// aligned 1-to-1 with PolicyParams' flat 16B-aligned padded parameter arena.
class PolicyOptimState {
public:
    explicit PolicyOptimState(const PolicyParams& params);

    void zero_grads_async(cudaStream_t stream) const;
    void zero_grads_range_async(std::size_t start_elem, cudaStream_t stream) const;
    void zero_non_enc_dw_grads_async(const PolicyParams& params, cudaStream_t stream) const;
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

    [[nodiscard]] float* d_sum_sq_parts() const noexcept {
        return d_sum_sq_parts_;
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

    [[nodiscard]] const std::uint32_t* wd_mask() const noexcept {
        return d_wd_mask_;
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
    GpuArena wd_mask_arena_;
    float* grad_base_ = nullptr;
    float* m_base_ = nullptr;
    float* v_base_ = nullptr;
    float* d_sum_sq_ = nullptr;
    float* d_sum_sq_parts_ = nullptr;
    std::uint32_t* d_step_nonfinite_ = nullptr;
    std::uint32_t* d_epoch_nonfinite_ = nullptr;
    std::uint32_t* d_step_t_ = nullptr;
    std::uint32_t* d_wd_mask_ = nullptr;
};

// Single-arena training workspace that saves all encoder activations across
// forward and backward passes with no recomputation.
class PolicyTrainWorkspace {
public:
    PolicyTrainWorkspace(
        const ModelConfig& cfg,
        int max_batch,
        int max_cand_rows,
        bool enable_fp32 = false,
        bool enable_fp8 = false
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

    // BF16 saved activations and shared scratch. Stage buffers alias across
    // non-overlapping scorer and encoder backward phases.
    __nv_bfloat16* x_pre_in = nullptr;
    std::vector<__nv_bfloat16*> x_in_blk;
    std::vector<__nv_bfloat16*> x_mid_blk;
    std::vector<__nv_bfloat16*> ln_attn_out;
    std::vector<__nv_bfloat16*> ln_ff_out;
    std::vector<__nv_bfloat16*> attn_o;
    std::vector<__nv_bfloat16*> qkv_saved;
    std::vector<__nv_bfloat16*> ff0_pre;
    std::vector<__nv_bfloat16*> ff0_act;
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
    __nv_bfloat16* buf_3d_a =
        nullptr;  // aliases stage_pool during encoder bwd (after norm_out bwd)
    __nv_bfloat16* d_res = nullptr;  // [max(B*40, 2*N), W]
    __nv_bfloat16* d_branch = nullptr;  // [max(B*40, 2*N), W]
    __nv_bfloat16* d_aux = nullptr;  // [max(B*39, 2*N), W]
    __nv_bfloat16* d_bgrad_bf16 =
        nullptr;  // [max(F, 3*W)] scratch for cuBLASLt DGELU_BGRAD bias out
    float* ln_bwd_partial = nullptr;  // [3 * kLnBwdMaxPartialBlocks * 128] L2 partial reductions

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
    float* d_exact_kl_sum = nullptr;
    std::uint32_t* d_actor_rows = nullptr;
    kernels::PackedScorerGradsF32 shared_grads{};
    std::byte* shared_grads_raw = nullptr;
    std::size_t shared_grads_bytes = 0U;

    // Optional FP8 saved activations and gradient scratch, allocated when
    // enable_fp8 is true. The four per-layer E4M3 buffers alias ln_attn_out,
    // ln_ff_out, attn_o, and ff0_act.
    std::vector<std::uint8_t*> ln_attn_fp8;
    std::vector<std::uint8_t*> qkv_fp8;
    std::vector<std::uint8_t*> ln_ff_fp8;
    std::vector<std::uint8_t*> attn_o_fp8;
    std::vector<std::uint8_t*> ff0_act_fp8;
    std::vector<std::int8_t*> ff0_pre_i8;
    __nv_bfloat16* ff0_pre_scratch =
        nullptr;  // L2-hot [B/2 * 39, F] aliasing ff0_pre[0] upper half
    std::uint8_t* tiles_in_fp8 = nullptr;
    std::uint8_t* fp8_grad_a = nullptr;
    std::uint8_t* fp8_grad_res = nullptr;
    std::uint8_t* fp8_grad_a_g4_alt =
        nullptr;  // G4 ping-pong slot 1 (only when enable_fp8 && is_g4)
    std::uint8_t* fp8_grad_res_g4_alt =
        nullptr;  // G4 ping-pong slot 1 (only when enable_fp8 && is_g4)
    float* fp8_chunk_amax = nullptr;  // 1-float scratch for chunked FP8 AMAX_D_POINTER
    bool fp8_only_acts = false;  // True when ln_attn_out/ln_ff_out/ff0_act are 1B FP8-sized
    bool overwrite_enc_dw_on_c0 = false;  // True during MB0 capture to use beta=0 on encoder dW
    CublasLtContext* cublas_aux_ptr = nullptr;  // Optional 2nd handle for concurrent aux dW
    const float* d_anchor_kl_coef_ptr = nullptr;  // Dynamic device scalar set during graph capture
    kernels::Fp8DelayedScaleState fp8_scales{};

    // v7 G1 gate & Block AttnRes state/scratch (allocated only when enabled in cfg).
    std::vector<float*> attn_gate_probs;  // L x [B*39, H]
    float* attn_gate_dz = nullptr;  // [B*39, H]
    std::array<__nv_bfloat16*, 5> res_summaries{};  // [B*39, W] each
    std::vector<__nv_bfloat16*> res_partial;  // L x [B*39, W] (tail aliases res_summaries[s+1])
    std::vector<float*> res_alpha;  // (L+1) x [B*39, 5]
    std::vector<float*> res_rms_inv;  // (L+1) x [B*39, 5]
    std::array<float*, 5> d_res_summaries{};  // [B*39, W] FP32
    float* d_res_partial = nullptr;  // [B*39, W] FP32
    std::array<__nv_bfloat16*, 5> d_res_summaries_bf16{};  // [B*39, W] BF16
    __nv_bfloat16* d_lnff_tmp = nullptr;  // [B*39, W] BF16

    // G4 Wave 6 deferred AttnRes scratch (0 bytes unless is_g4 && fp8 && W=512 D=8 seg=2).
    __nv_bfloat16* attnres_g4_dh_final = nullptr;
    float* attnres_g4_dr_final = nullptr;
    float* attnres_g4_c_final = nullptr;
    std::array<__nv_bfloat16*, 3> attnres_g4_dh_ch{};
    std::array<float*, 3> attnres_g4_dr_ch{};
    std::array<float*, 3> attnres_g4_c_ch{};
    std::size_t attnres_g4_ch_rows = 0U;
    bool g4_defer_attnres_active = false;

    // Contiguous hot recurring backward buffers for hardware L2 persistence pinning.
    void* l2_persist_base = nullptr;
    std::size_t l2_persist_bytes = 0U;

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
    std::array<float*, 5> fres_summaries{};
    std::vector<float*> fres_partial;
    float* fd_lnff_tmp = nullptr;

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
    explicit PolicyTrainer(std::size_t cublas_ws_bytes = 32U * 1024U * 1024U, bool use_fp8 = false);
    ~PolicyTrainer();

    PolicyTrainer(const PolicyTrainer&) = delete;
    PolicyTrainer& operator=(const PolicyTrainer&) = delete;
    PolicyTrainer(PolicyTrainer&&) = delete;
    PolicyTrainer& operator=(PolicyTrainer&&) = delete;

    [[nodiscard]] bool use_fp8() const noexcept {
        return use_fp8_;
    }

    void set_use_fp8(bool enabled) noexcept {
        use_fp8_ = enabled;
    }

    // Probe every forward and backward cuBLASLt plan for the fixed (batch, cand_rows)
    // shape before graph capture. When `bc_mode` is true, critic-only plans are skipped.
    void prepare_bf16(
        const ModelConfig& cfg,
        int batch,
        int cand_rows,
        cudaStream_t stream = nullptr,
        bool bc_mode = false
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
        cudaStream_t stream,
        const float* precomputed_adv = nullptr,
        const float* actor_weight = nullptr,
        const float* critic_weight = nullptr,
        bool zero_grads = true,
        const __half* anchor_cand_logp = nullptr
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
        cudaStream_t stream,
        const float* precomputed_adv = nullptr,
        const float* actor_weight = nullptr,
        const float* critic_weight = nullptr,
        const __half* anchor_cand_logp = nullptr
    );

    // Two-kernel zero-sync gradient norm and vectorized AdamW, followed by the BF16
    // and derived weight refresh.
    void step_optimizer_bf16(
        PolicyParams& params,
        PolicyOptimState& optim,
        const OptimizerConfig& opt_cfg,
        cudaStream_t stream,
        bool critic_only = false,
        float grad_scale_override = 0.0f,
        const float* d_opt_dyn = nullptr,
        float* d_epoch_grad_stats = nullptr
    );

    void step_optimizer_fp32(
        PolicyParams& params,
        PolicyOptimState& optim,
        const OptimizerConfig& opt_cfg,
        cudaStream_t stream,
        bool critic_only = false,
        float grad_scale_override = 0.0f
    );

    [[nodiscard]] static TrainStepMetrics download_metrics(
        const PolicyTrainWorkspace& ws,
        cudaStream_t stream = nullptr
    );

    [[nodiscard]] CublasLtContext& cublas() noexcept {
        return cublas_;
    }

    [[nodiscard]] CublasLtContext& cublas_aux() noexcept {
        return cublas_aux_;
    }

private:
    void forward_bf16_impl(
        const PolicyParams& params,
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
        cudaStream_t stream,
        const float* precomputed_adv = nullptr,
        const float* actor_weight = nullptr,
        const float* critic_weight = nullptr,
        const __half* anchor_cand_logp = nullptr
    );

    void backward_bf16_impl(
        const PolicyParams& params,
        PolicyOptimState& optim,
        PolicyTrainWorkspace& ws,
        const __nv_bfloat16* tokens_bf16,
        const std::int8_t* desc_i8,
        const std::uint32_t* offsets,
        const std::uint8_t* legal_count,
        int batch,
        int cand_rows,
        const PpoConfig& ppo_cfg,
        cudaStream_t stream,
        bool zero_grads = true
    );

    void forward_fp32_impl(
        const PolicyParams& params,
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
        cudaStream_t stream,
        const float* precomputed_adv = nullptr,
        const float* actor_weight = nullptr,
        const float* critic_weight = nullptr,
        const __half* anchor_cand_logp = nullptr
    );

    void backward_fp32_impl(
        const PolicyParams& params,
        PolicyOptimState& optim,
        PolicyTrainWorkspace& ws,
        const float* tokens_fp32,
        const std::int8_t* desc_i8,
        const std::uint32_t* offsets,
        const std::uint8_t* legal_count,
        int batch,
        int cand_rows,
        const PpoConfig& ppo_cfg,
        cudaStream_t stream
    );

    CublasLtContext cublas_;
    CublasLtContext cublas_aux_;
    bool use_fp8_ = false;
    cudaStream_t aux_stream_ = nullptr;
    cudaEvent_t ev_fork_ = nullptr;
    cudaEvent_t ev_join_ = nullptr;
    cudaEvent_t ev_res_done_g4_[2]{nullptr, nullptr};
    cudaEvent_t ev_a_done_g4_[2]{nullptr, nullptr};
    cudaEvent_t ev_dz_done_g4_ = nullptr;
};

// Minibatch PPO and behaviour-cloning trainer with three graphed candidate buckets:
// fast (8,320), mid (8,960), and full (12,288). Each CUDA Graph captures the whole
// minibatch update: gather, forward, loss, backward, gradient norm, AdamW, and pack.
// The graphs replay across an entire epoch with no per-minibatch host
// synchronisation, and a trailing slice smaller than batch_size, or one larger than
// cand_cap, falls back to the eager path.
class GraphedMinibatchTrainer {
public:
    explicit GraphedMinibatchTrainer(
        const ModelConfig& cfg,
        int batch_size = 1024,
        int cand_cap = 12288,
        bool enable_fp8 = false
    );
    ~GraphedMinibatchTrainer();

    GraphedMinibatchTrainer(const GraphedMinibatchTrainer&) = delete;
    GraphedMinibatchTrainer& operator=(const GraphedMinibatchTrainer&) = delete;
    GraphedMinibatchTrainer(GraphedMinibatchTrainer&&) = delete;
    GraphedMinibatchTrainer& operator=(GraphedMinibatchTrainer&&) = delete;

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
        double clip_hi_fraction = 0.0;
        double clip_lo_fraction = 0.0;
        double ratio_min = 0.0;
        double ratio_max = 0.0;
        double elapsed_ms = 0.0;
        double dec_per_sec = 0.0;
        float last_grad_norm = 0.0f;
        double grad_norm_mean = 0.0;
        double grad_norm_max = 0.0;
        double grad_clip_frac = 0.0;
        double grad_norm_enc_mean = 0.0;
        double grad_norm_actor_mean = 0.0;
        double grad_norm_critic_mean = 0.0;
        double first_mb_kl = 0.0;
        double exact_anchor_kl = 0.0;
        double exact_anchor_kl_gt01 = 0.0;
        double exact_anchor_kl_gt05 = 0.0;
        double exact_anchor_kl_max = 0.0;
        std::uint32_t opt_step = 0U;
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

    [[nodiscard]] const kernels::Fp8DelayedScaleState& fp8_scales() const noexcept {
        return ws_.fp8_scales;
    }

    struct EpochSummaryBuf {
        float metrics6[slot_idx(LossMetricSlot::Count)]{};
        // [sum_norm, max_norm, clip_hits, finite_steps, enc, actor, critic]
        float grad_stats7[slot_idx(EpochGradStatSlot::Total)]{};
        float first_mb_kl2[2]{};  // [kl_sum, actor_rows]
        float exact_kl_stats4[slot_idx(ExactKlStatSlot::Count)]{};
        float last_sum_sq = 0.0f;
        std::uint32_t nonfinite = 0U;
        std::uint32_t opt_step = 0U;
        std::uint64_t actor_rows = 0U;
    };

private:
    void destroy_graphs() noexcept;
    void destroy_slot(int slot_idx) noexcept;
    void ensure_perm_capacity(std::size_t count);

    static constexpr int kTiers = 3;
    static constexpr int kArchiveSlots = 2;

    struct EpochPinnedHost {
        EpochSummaryBuf summary{};
        float opt_dyn_full[3]{};  // [lr, min_lr, grad_scale]
        std::uint32_t total_decisions = 0U;
        float anchor_kl_coef = 0.0f;
        float opt_dyn_tail[3]{};
    };

    struct ArchiveGraphSlot {
        std::array<cudaGraphExec_t, kTiers> graphs{nullptr, nullptr, nullptr};
        std::array<cudaGraphExec_t, kTiers> acc_graphs{nullptr, nullptr, nullptr};
        cudaGraphExec_t opt_graph = nullptr;
        kernels::ArchiveGatherSrc cap_arch{};
        std::uint32_t cap_warmup = 0U;
        std::uint32_t cap_total_steps = 0U;
        int cap_grad_accum = 1;
        bool cap_bc = false;
        bool cap_run_critic = false;
        bool cap_critic_only = false;
        bool cap_chord = false;
        bool cap_has_adv = false;
        float cap_lambda = 0.0F;
        float cap_clip = 0.2f;
        float cap_value_coef = 0.5f;
        float cap_entropy_coef = 0.01f;
        float cap_beta1 = 0.9f;
        float cap_beta2 = 0.999f;
        float cap_eps = 1e-8f;
        float cap_weight_decay = 1e-2f;
        float cap_max_grad_norm = 1.0f;
        bool cap_detach_critic_enc = false;
        const void* cap_optim_grad = nullptr;
        const void* cap_optim_m = nullptr;
        const void* cap_optim_v = nullptr;
        float cap_enc_lr_scale = 1.0f;
        float cap_anchor_wd = 0.0f;
        const float* cap_anchor_fp32 = nullptr;
        bool cap_selective_wd = true;
        AnchorKlMode cap_anchor_kl_mode = AnchorKlMode::Reverse;
    };

    ModelConfig cfg_;
    int batch_size_ = 1024;
    int cand_cap_ = 12288;
    std::array<int, kTiers> tier_caps_{8320, 8960, 12288};
    PolicyTrainWorkspace ws_;
    GpuArena mb_arena_;

    std::byte* d_epoch_zero_base_ = nullptr;
    std::size_t epoch_zero_bytes_ = 0U;
    std::uint32_t* d_mb_cursor_ =
        nullptr;  // 1 u32 incremented in-graph (zero inter-graph D2D copy!)
    kernels::MinibatchDst mb_dst_{};
    float* d_epoch_metrics6_ = nullptr;
    float* d_epoch_grad_stats_ = nullptr;
    float* d_epoch_first_mb_ = nullptr;
    float* d_epoch_exact_kl_ = nullptr;
    std::uint64_t* d_epoch_actor_rows_ = nullptr;
    float* d_opt_dyn_ =
        nullptr;  // Contiguous [lr, min_lr, grad_scale] + d_total_decisions_ + d_anchor_kl_coef_
    std::uint32_t* d_total_decisions_ = nullptr;
    float* d_anchor_kl_coef_ = nullptr;
    EpochSummaryBuf* d_epoch_summary_ = nullptr;
    EpochPinnedHost* h_pinned_ = nullptr;

    std::uint32_t* d_perm_ = nullptr;
    std::size_t d_perm_cap_ = 0U;

    cudaStream_t own_stream_ = nullptr;
    std::array<ArchiveGraphSlot, kArchiveSlots> graph_slots_{};
    int next_evict_slot_ = 0;
    const void* cap_params_ = nullptr;
    const void* cap_trainer_ = nullptr;
    const void* cap_perm_ = nullptr;
    bool cap_fp8_ = false;
};

}  // namespace hydra3
