#pragma once

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>

#include "hydra3/v71/kernel_views.cuh"
#include "hydra3/v71/kernels.cuh"

namespace hydra3::v71::kernels {

// Hopper (sm_90 / sm_90a, e.g. H100 PCIe 114-SM / 50 MiB L2 / 228 KiB SMEM)
// isolated fast-path launchers. Each returns true if the Hopper kernel handled
// the launch, or false to fall through to the untouched G4 / RTX 5070 kernel.
// Never overwrite tuned RTX 5070 or RTX PRO 6000 G4 kernels for Hopper changes.

// ============================================================================
// Deep Kernel 1: Fused QK-RMSNorm + FlashAttn-G1 (T=39, H=8, HD=64)
// ============================================================================
struct AttnG1FusedQkConfig {
    int batch = 0;
    int seq_len = 39;
    int heads = 8;
    int head_dim = 64;
    float scale = 0.125F;
    float rms_eps = 1.0e-6F;
    bool compute_health = false;
};

struct AttnG1FusedQkFwdViews {
    const __nv_bfloat16* qgkv_bf16 = nullptr;  // [BT, 4W] (Q | G | K | V)
    const float* q_gamma = nullptr;  // [H, 64] FP32
    const float* k_gamma = nullptr;  // [H, 64] FP32
    __nv_bfloat16* out_gated_bf16 = nullptr;  // [BT, W]
    __nv_bfloat16* attn_raw_bf16_out = nullptr;  // [BT, W]
    float* lse_out = nullptr;  // [B, H, 39]
    float* q_rstd_out = nullptr;  // [BT, H]
    float* k_rstd_out = nullptr;  // [BT, H]
    float* g1_head_stats = nullptr;  // optional [H, 4]
};

struct AttnG1FusedQkBwdViews {
    const __nv_bfloat16* qgkv_bf16 = nullptr;  // [BT, 4W]
    const __nv_bfloat16* attn_raw_bf16 = nullptr;  // [BT, W]
    const __nv_bfloat16* d_out_gated_bf16 = nullptr;  // [BT, W]
    const float* q_gamma = nullptr;  // [H, 64]
    const float* k_gamma = nullptr;  // [H, 64]
    const float* q_rstd = nullptr;  // [BT, H]
    const float* k_rstd = nullptr;  // [BT, H]
    const float* lse = nullptr;  // [B, H, 39]
    __nv_bfloat16* dqgkv_bf16_out = nullptr;  // [BT, 4W] (writes dQ, dG, dK, dV)
    float* dq_gamma_out = nullptr;  // [H, 64] FP32
    float* dk_gamma_out = nullptr;  // [H, 64] FP32
    std::uint32_t* work_ctr = nullptr;  // Wave H6 optional [2*H] self-resetting dynamic work ctr
};

[[nodiscard]] bool try_launch_v71_attn_g1_fused_qk_fwd_h100(
    const AttnG1FusedQkConfig& cfg,
    const AttnG1FusedQkFwdViews& v,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_attn_g1_fused_qk_bwd_h100(
    const AttnG1FusedQkConfig& cfg,
    const AttnG1FusedQkBwdViews& v,
    cudaStream_t stream
);

// ============================================================================
// Core Hopper Norm / GELU / QK-Norm / PMA4 / AttnRes / Attn-G1 / Optimizer
// ============================================================================
[[nodiscard]] bool try_launch_v71_rmsnorm_fwd_bf16_h100(
    const RmsNormConfig& cfg,
    const RmsNormBf16G4FwdViews& v,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_rmsnorm_bwd_bf16_h100(
    const RmsNormConfig& cfg,
    const RmsNormBf16G4BwdViews& v,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_gelu_erff_fwd_bf16_h100(
    const GeluErffConfig& cfg,
    const GeluBf16G4Views& v,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_gelu_erff_bwd_bf16_h100(
    const GeluErffConfig& cfg,
    const GeluBf16G4Views& v,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_qk_rmsnorm_fwd_bf16_h100(
    const QkRmsNormConfig& cfg,
    const QkRmsNormBf16G4FwdViews& v,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_qk_rmsnorm_bwd_bf16_h100(
    const QkRmsNormConfig& cfg,
    const QkRmsNormBf16G4BwdViews& v,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_pma4_fwd_h100(
    const Pma4Config& cfg,
    const Pma4FwdViews& v,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_pma4_bwd_h100(
    const Pma4Config& cfg,
    const Pma4BwdViews& v,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_attnres_rmsnorm_fwd_bf16_h100(
    const SublayerAttnResConfig& cfg,
    const AttnResRmsNormBf16G4FwdViews& v,
    int l2_pin,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_attnres_pull_postnorm_bwd_bf16_h100(
    const SublayerAttnResConfig& cfg,
    const AttnResPullPostNormBf16G4BwdViews& v,
    int total_q,
    int l2_pin,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_attnres_dq_bf16_h100(
    const SublayerAttnResConfig& cfg,
    const AttnResDqBf16G4Views& v,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_attn_g1_fwd_tc_h100(
    const AttnG1Config& cfg,
    const AttnG1TcG4FwdViews& v,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_attn_g1_bwd_tc_h100(
    const AttnG1Config& cfg,
    const AttnG1TcG4BwdViews& v,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_grad_norm_sq_h100(
    const float* grad_f32,
    std::size_t total_numel,
    float* d_norm_sq_out,
    std::uint32_t* d_nonfinite_out,
    cudaStream_t stream,
    float grad_scale = 1.0F
);

[[nodiscard]] bool try_launch_v71_cautious_adamw_step_h100(
    const CautiousAdamWConfig& cfg,
    const CautiousAdamWViews& v,
    float bc1_inv,
    float bc2_inv,
    cudaStream_t stream
);

// ============================================================================
// Deep Kernel 4: Dual-Matrix SimBaV2 Projection (PDL) & Vectorized Tail Kernels
// ============================================================================
struct SimBaV2DualProjConfig {
    int rows = 512;
    int cols = 512;
    float eps = 1.0e-6F;
};

struct SimBaV2DualProjViews {
    float* w1_f32 = nullptr;
    __nv_bfloat16* w1_bf16 = nullptr;
    const float* g1_f32 = nullptr;
    float* w2_f32 = nullptr;
    __nv_bfloat16* w2_bf16 = nullptr;
    const float* g2_f32 = nullptr;
    const std::uint32_t* nonfinite_flag = nullptr;
};

[[nodiscard]] bool try_launch_v71_simbav2_weight_l2_proj_dual_h100(
    const SimBaV2DualProjConfig& cfg,
    const SimBaV2DualProjViews& v,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_scorer_edit_gather_fwd_h100(
    const ScorerEditV71Config& cfg,
    const ScorerEditV71FwdViews& v,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_scorer_edit_gather_bwd_h100(
    const ScorerEditV71Config& cfg,
    const ScorerEditV71BwdViews& v,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_bc_gather_payload_h100(
    const BcV71GatherConfig& cfg,
    const BcV71GatherViews& v,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_roles_bwd_accum_h100(
    const float* d_stem,
    float* d_roles,
    int batch,
    int seq_len,
    int width,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_bias_bwd_accum_h100(
    const float* dy,
    float* dbias,
    int rows,
    int cols,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_roles_and_bias_bwd_accum_bf16_h100(
    const __nv_bfloat16* d_stem_bf16,
    float* d_roles,
    float* d_bias,
    int batch,
    int seq_len,
    int width,
    cudaStream_t stream
);

// ============================================================================
// Wave H5 Hopper Vectorized Slice / Roles & Active-Row Critic Compaction Kernels
// ============================================================================
[[nodiscard]] bool try_launch_v71_gather_token_slice_h100(
    const float* enc_h,
    float* out,
    int batch,
    int start_tok,
    int count,
    int width,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_scatter_add_token_slice_h100(
    const float* d_slice,
    float* d_enc_h,
    int batch,
    int start_tok,
    int count,
    int width,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_add_roles_f32_h100(
    float* x,
    const float* roles,
    int batch,
    int seq_len,
    int width,
    cudaStream_t stream
);

struct CriticCompactEncViews {
    const float* enc_src = nullptr;  // [batch, seq_len, width]
    const std::uint16_t* active_idx = nullptr;  // [crit_cap], 0xFFFFU = pad
    float* enc_compact = nullptr;  // [crit_cap, seq_len, width]
    int batch = 0;
    int crit_cap = 0;
    int seq_len = 39;
    int width = 512;
};

struct CriticCompactScatterViews {
    const float* d_enc_compact = nullptr;  // [crit_cap, seq_len, width]
    const std::uint16_t* active_idx = nullptr;  // [crit_cap], 0xFFFFU = pad
    float* d_enc_dst = nullptr;  // [batch, seq_len, width] (+=)
    int batch = 0;
    int crit_cap = 0;
    int seq_len = 39;
    int width = 512;
};

[[nodiscard]] bool try_launch_v71_critic_compact_gather_h100(
    const CriticCompactEncViews& v,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_critic_compact_scatter_h100(
    const CriticCompactScatterViews& v,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_critic_compact_scatter_val4_h100(
    const float* val4_compact,
    const std::uint16_t* active_idx,
    float* val4_full,
    int crit_cap,
    int batch,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_critic_compact_gather_dval4_h100(
    const float* d_val4_full,
    const std::uint16_t* active_idx,
    float* d_val4_compact,
    int crit_cap,
    int batch,
    cudaStream_t stream
);

// ============================================================================
// Wave H6 Hopper Head/Tail Fast-Path Kernels (Belief, SoftCap, Stem/Scorer Fusion)
// ============================================================================
struct StemRolesNormH100Views {
    float* stem_pre = nullptr;  // [B*T, W] updated in-place: stem_pre += roles[t]
    const float* roles = nullptr;  // [T, W]
    const float* norm_gamma = nullptr;  // [W]
    __nv_bfloat16* v_bank0_bf16 = nullptr;  // [B*T, W] output of post-norm
    float* stem_rstd = nullptr;  // [B*T]
    int batch = 0;
    int seq_len = 39;
    int width = 512;
    float rms_eps = 1.0e-6F;
};

struct ScorerAddNormH100Views {
    float* dst_in_out = nullptr;  // [rows, W]: dst_in_out += add_in
    const float* add_in = nullptr;  // [rows, W]
    const float* norm_gamma = nullptr;  // [W]
    float* y_f32_out = nullptr;  // optional [rows, W]
    __nv_bfloat16* y_bf16_out = nullptr;  // optional [rows, W]
    float* rstd_out = nullptr;  // [rows]
    int rows = 0;
    int width = 512;
    float rms_eps = 1.0e-6F;
};

[[nodiscard]] bool try_launch_v71_belief_bilinear_fwd_h100(
    const BeliefV71Config& cfg,
    const BeliefV71FwdViews& v,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_belief_bilinear_bwd_h100(
    const BeliefV71Config& cfg,
    const BeliefV71BwdViews& v,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_scorer_dot_softcap_bwd_h100(
    const SoftCapConfig& cfg,
    const SoftCapBwdViews& v,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_stem_roles_rmsnorm_fwd_h100(
    const StemRolesNormH100Views& v,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_scorer_add_rmsnorm_fwd_h100(
    const ScorerAddNormH100Views& v,
    cudaStream_t stream
);

}  // namespace hydra3::v71::kernels

namespace hydra3::v71 {

// ============================================================================
// Hopper Split-Stage CUDA Graph Runner (Tail-Weighted 8-Bucket Overlapped DDP)
// ============================================================================
inline constexpr std::size_t kMaxDdpSplitStages = 8U;

struct V71DdpBucketSpan {
    std::size_t off_elems = 0U;
    std::size_t numel = 0U;
};

struct V71DdpStagePlan {
    int num_stages = 0;  // 8 for depth=8; 3 for depth=2; 2 for depth=1
    std::array<V71EncBwdRange, kMaxDdpSplitStages - 1U> enc_ranges{};  // stages 1 .. num_stages-1
    std::array<std::array<V71DdpBucketSpan, 2>, kMaxDdpSplitStages> buckets{};
    std::array<int, kMaxDdpSplitStages> bucket_spans{};  // 1 for 0..n-2, 2 for final stage
};

[[nodiscard]] V71DdpStagePlan make_v71_ddp_stage_plan(const V71PolicyParams& params);

class V71BcGraphRunnerH100 {
public:
    V71BcGraphRunnerH100();
    ~V71BcGraphRunnerH100();
    V71BcGraphRunnerH100(const V71BcGraphRunnerH100&) = delete;
    V71BcGraphRunnerH100& operator=(const V71BcGraphRunnerH100&) = delete;
    V71BcGraphRunnerH100(V71BcGraphRunnerH100&&) = delete;
    V71BcGraphRunnerH100& operator=(V71BcGraphRunnerH100&&) = delete;

    // Unified single-graph execution with tighter Hopper [8B, 10B, 12B, 16B] buckets,
    // zero-sync async label_smoothing update, and dead-forward-head gating.
    void run_microbatch(const V71BcGraphMicroArgs& args, cudaStream_t stream);

    // Multi-stage split-graph execution for overlapped bucketed DDP AllReduce.
    // Records stage_evs[k] on `stream` immediately after stage k finishes (including
    // internal aux_stream join), for k = 0 .. plan.num_stages - 1.
    void run_microbatch_split(
        const V71BcGraphMicroArgs& args,
        const V71DdpStagePlan& plan,
        const cudaEvent_t* stage_evs,
        cudaStream_t stream
    );

    void invalidate();
    void reset_scorer_zeroed() noexcept;
    [[nodiscard]] std::uint64_t graph_replays() const noexcept;
    [[nodiscard]] std::uint64_t eager_fallbacks() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace hydra3::v71
