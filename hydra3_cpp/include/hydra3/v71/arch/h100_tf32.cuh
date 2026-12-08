#pragma once

#include <cuda_runtime.h>

#include "hydra3/v71/kernel_views.cuh"
#include "hydra3/v71/kernels.cuh"

namespace hydra3::v71::kernels {

// Hopper (sm_90 / sm_90a) isolated pure-FP32 / TF32 Tensor Core fast-path launchers for
// PrecisionMode::Tf32 (Stage-2 RL canonical precision). Each launcher is invoked ONLY when
// (dev_prof.is_h100 && prec == PrecisionMode::Tf32) and returns false to fall through cleanly.
// Never changes math, workspace layout, dispatch, or performance for Fp32, Bf16Sr, Generic,
// or BlackwellG4.

// ============================================================================
// TF32 Tensor Core G1 FlashAttention (T=39, HD=64, pure FP32 I/O)
// ============================================================================
struct AttnG1FusedQkTf32Config {
    int batch = 0;
    int seq_len = 0;
    int heads = 0;
    int head_dim = 0;
    float rms_eps = 1.0e-6F;
    bool compute_health = false;
};

struct AttnG1FusedQkTf32FwdViews {
    const float* qgkv = nullptr;  // [B*39, 4*W]
    const float* q_gamma = nullptr;  // [W]
    const float* k_gamma = nullptr;  // [W]
    float* out_gated = nullptr;  // [B*39, W]
    float* lse_out = nullptr;  // optional [B, H, 39]
    float* attn_raw_out = nullptr;  // optional [B*39, W]
    float* q_rstd_out = nullptr;  // optional [B*39, H]
    float* k_rstd_out = nullptr;  // optional [B*39, H]
    float* g1_head_stats = nullptr;  // optional [H, 4]
};

struct AttnG1FusedQkTf32BwdViews {
    const float* qgkv = nullptr;  // [B*39, 4*W]
    const float* q_gamma = nullptr;  // [W]
    const float* k_gamma = nullptr;  // [W]
    const float* q_rstd = nullptr;  // optional [B*39, H]
    const float* k_rstd = nullptr;  // optional [B*39, H]
    const float* attn_raw = nullptr;  // [B*39, W]
    const float* lse = nullptr;  // [B, H, 39]
    const float* dout_gated = nullptr;  // [B*39, W]
    float* dqgkv = nullptr;  // [B*39, 4*W]
    float* dq_gamma = nullptr;  // optional [W] (+=)
    float* dk_gamma = nullptr;  // optional [W] (+=)
};

struct AttnG1FusedQkFp32FwdViews {
    const float* qgkv = nullptr;  // [B*39, 4*W]
    const float* q_gamma = nullptr;  // [W]
    const float* k_gamma = nullptr;  // [W]
    float* out_gated = nullptr;  // [B*39, W]
    float* q_norm_out = nullptr;  // optional [B*39, W]
    float* k_norm_out = nullptr;  // optional [B*39, W]
    float* lse_out = nullptr;  // optional [B, H, 39]
    float* attn_raw_out = nullptr;  // optional [B*39, W]
    float* q_rstd_out = nullptr;  // optional [B*39, H]
    float* k_rstd_out = nullptr;  // optional [B*39, H]
    float* g1_head_stats = nullptr;  // optional [H, 4]
};

[[nodiscard]] bool try_launch_v71_attn_g1_fused_qk_fwd_fp32_h100(
    const AttnG1FusedQkTf32Config& cfg,
    const AttnG1FusedQkFp32FwdViews& v,
    cudaStream_t stream
);

struct H100Fp32GemmArgs {
    int m = 0;
    int n = 0;
    int k = 0;
    const float* a = nullptr;  // [M, K] row-major FP32
    const float* b = nullptr;  // [N, K] row-major FP32 (transposed)
    const float* bias = nullptr;  // optional [N] FP32
    float* c = nullptr;  // [M, N] row-major FP32
    float* pre_out = nullptr;  // optional [M, N] FP32 pre-GELU output
};

[[nodiscard]] bool try_launch_v71_sgemm_tn_fp32_h100(
    const H100Fp32GemmArgs& args,
    bool apply_gelu,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_attn_g1_fused_qk_fwd_tf32_h100(
    const AttnG1FusedQkTf32Config& cfg,
    const AttnG1FusedQkTf32FwdViews& v,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_attn_g1_fused_qk_bwd_tf32_h100(
    const AttnG1FusedQkTf32Config& cfg,
    const AttnG1FusedQkTf32BwdViews& v,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_attn_g1_fwd_tf32_h100(
    const AttnG1Config& cfg,
    const AttnG1FwdViews& v,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_attn_g1_bwd_tf32_h100(
    const AttnG1Config& cfg,
    const AttnG1BwdViews& v,
    cudaStream_t stream
);

// ============================================================================
// Vectorized Hopper FP32 RMSNorm / GELU / QK-RMSNorm
// ============================================================================
[[nodiscard]] bool try_launch_v71_rmsnorm_fwd_f32_h100(
    const RmsNormConfig& cfg,
    const RmsNormFwdViews& v,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_gelu_erff_fwd_f32_h100(
    const GeluErffConfig& cfg,
    const GeluErffViews& v,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_qk_rmsnorm_fwd_f32_h100(
    const QkRmsNormConfig& cfg,
    const QkRmsNormFwdViews& v,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_qk_rmsnorm_bwd_f32_h100(
    const QkRmsNormConfig& cfg,
    const QkRmsNormBwdViews& v,
    cudaStream_t stream
);

// ============================================================================
// Fused Hopper FP32 AttnRes + Pre/Post-Norm RMSNorm + Zero-Atomic dQ Flush
// ============================================================================
struct AttnResRmsNormF32H100Views {
    const float* v_bank = nullptr;  // [num_sources, rows, width]
    const float* query = nullptr;  // [width]
    const float* norm_gamma = nullptr;  // [width]
    float* x_in_out = nullptr;  // optional [rows, width]
    float* ln_out = nullptr;  // [rows, width]
    float* ln_rstd_out = nullptr;  // optional [rows]
    float* alpha_out = nullptr;  // optional [rows, total_q] or [num_sources, rows]
    float* rstd_out = nullptr;  // optional [rows, total_q]
    bool alpha_src_major = false;
};

struct AttnResPullPostNormF32H100Views {
    const float* v_bank = nullptr;  // [total_q, rows, width]
    const float* queries = nullptr;  // [total_q, width]
    const float* dy_sub_bank = nullptr;  // [total_q, rows, width]
    const float* alpha_bank = nullptr;  // [total_q, total_q, rows] when alpha_src_major
    const float* mean_da_bank = nullptr;  // [total_q, rows]
    const float* x_post = nullptr;  // [rows, width]
    const float* gamma_post = nullptr;  // [width]
    const float* rstd_post = nullptr;  // optional [rows]
    float* dx_post_out = nullptr;  // [rows, width]
    float* dgamma_post = nullptr;  // optional [width] (+=)
    float* coeff_out = nullptr;  // [ndq, rows] FP32
    int src_index = 0;
    bool alpha_src_major = true;
};

struct AttnResDqF32H100Views {
    const float* coeff_f32 = nullptr;  // [num_dq, rows]
    const float* v_src_f32 = nullptr;  // [rows, width]
    float* dq_out = nullptr;  // [num_dq, width] (+=)
    int num_dq = 0;
};

[[nodiscard]] bool try_launch_v71_attnres_rmsnorm_fwd_f32_h100(
    const SublayerAttnResConfig& cfg,
    const AttnResRmsNormF32H100Views& v,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_attnres_pull_postnorm_bwd_f32_h100(
    const SublayerAttnResConfig& cfg,
    const AttnResPullPostNormF32H100Views& v,
    int total_q,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_attnres_dq_f32_h100(
    const SublayerAttnResConfig& cfg,
    const AttnResDqF32H100Views& v,
    cudaStream_t stream
);

}  // namespace hydra3::v71::kernels
