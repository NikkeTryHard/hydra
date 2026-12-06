#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace hydra3::kernels {

template <typename T>
struct AttnResPtrs {
    const T* ptr[5]{};
};

struct AttnResGradPtrs {
    float* ptr[5]{};
};

// G1 Head-Specific Post-SDPA Sigmoid Gate (arXiv:2505.06708):
//   g[m, h] = sigmoid(dot(x_in[m, :], w_gate[h, :]) + b_gate[h])
//   y[m, h, k] = attn_o_pre[m, h, k] * g[m, h]
// `attn_o_out` and `attn_o_fp8_out` are independently optional; `attn_o_out == attn_o_pre`
// is safe in-place when `gate_probs_out` / `attn_o_pre` are not needed afterward.
void launch_g1_attn_gate_fwd_bf16(
    const __nv_bfloat16* attn_o_pre,
    const __nv_bfloat16* x_in,
    const __nv_bfloat16* w_gate,
    const __nv_bfloat16* b_gate,
    __nv_bfloat16* attn_o_out,
    float* gate_probs_out,
    std::uint8_t* attn_o_fp8_out,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    int rows,
    int width,
    int heads,
    cudaStream_t stream
);

void launch_g1_attn_gate_fwd_fp32(
    const float* attn_o_pre,
    const float* x_in,
    const float* w_gate,
    const float* b_gate,
    float* attn_o_out,
    float* gate_probs_out,
    int rows,
    int width,
    int heads,
    cudaStream_t stream
);

// Recompute post-gate `attn_o_out[m, h, k] = attn_o_pre[m, h, k] * gate_probs[m, h]`
// for non-FP8 training backward without keeping an extra [B*S, W] buffer per layer.
void launch_g1_apply_gate_bf16(
    const __nv_bfloat16* attn_o_pre,
    const float* gate_probs,
    __nv_bfloat16* attn_o_out,
    int rows,
    int width,
    int heads,
    cudaStream_t stream
);

void launch_g1_apply_gate_fp32(
    const float* attn_o_pre,
    const float* gate_probs,
    float* attn_o_out,
    int rows,
    int width,
    int heads,
    cudaStream_t stream
);

// Backward pass through G1 elementwise scaling and sigmoid:
//   d_attn_o_pre_out = g * d_y   (safe in-place when d_attn_o_pre_out == d_y)
//   d_z[m, h] = sum_{k in h}(d_y * attn_o_pre) * g * (1 - g)
//   d_b_gate_f32[h] += sum_m d_z[m, h]
void launch_g1_attn_gate_bwd_bf16(
    const __nv_bfloat16* d_y,
    const __nv_bfloat16* attn_o_pre,
    const float* gate_probs,
    __nv_bfloat16* d_attn_o_pre_out,
    float* d_z_out,
    float* d_b_gate_f32,
    int rows,
    int width,
    int heads,
    cudaStream_t stream
);

void launch_g1_attn_gate_bwd_fp32(
    const float* d_y,
    const float* attn_o_pre,
    const float* gate_probs,
    float* d_attn_o_pre_out,
    float* d_z_out,
    float* d_b_gate_f32,
    int rows,
    int width,
    int heads,
    cudaStream_t stream
);

void launch_g1_gate_proj_dw_bf16(
    const float* d_z,
    const __nv_bfloat16* x_in,
    float* d_w_gate_f32,
    int rows,
    int width,
    int heads,
    cudaStream_t stream
);

void launch_ln_bwd_attnres_normff_bf16(
    const __nv_bfloat16* dy,
    const __nv_bfloat16* x,
    const __nv_bfloat16* gamma,
    const float* mean,
    const float* rstd,
    __nv_bfloat16* d_ln_out,
    const __nv_bfloat16* dual_res_in,
    __nv_bfloat16* dual_res_out,
    float* dgamma_f32,
    float* dbeta_f32,
    float* dx_bias_grad_f32,
    std::uint8_t* dx_fp8_e5m2,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    int rows,
    int width,
    cudaStream_t stream,
    float* partial_buf = nullptr
);

bool try_launch_ln_bwd_bf16_fused_gate_dx(
    const __nv_bfloat16* dy,
    const __nv_bfloat16* x,
    const __nv_bfloat16* gamma,
    const float* mean,
    const float* rstd,
    const float* gate_dz,
    const __nv_bfloat16* w_gate,
    __nv_bfloat16* dx_inout,
    float* dgamma_f32,
    float* dbeta_f32,
    int rows,
    int width,
    int heads,
    cudaStream_t stream
);

// Backward pass through G1 gate projection:
//   d_x_in_inout += d_z @ w_gate
//   d_w_gate_f32 += d_z^T @ x_in
void launch_g1_gate_proj_bwd_bf16(
    const float* d_z,
    const __nv_bfloat16* x_in,
    const __nv_bfloat16* w_gate,
    __nv_bfloat16* d_x_in_inout,
    float* d_w_gate_f32,
    int rows,
    int width,
    int heads,
    cudaStream_t stream
);

void launch_g1_gate_proj_bwd_fp32(
    const float* d_z,
    const float* x_in,
    const float* w_gate,
    float* d_x_in_inout,
    float* d_w_gate_f32,
    int rows,
    int width,
    int heads,
    cudaStream_t stream
);

// Block AttnRes (arXiv:2603.15031), 1 <= num_sources <= 5.
struct AttnResGradBf16Ptrs {
    __nv_bfloat16* ptr[5]{};
};

void launch_block_attnres_fwd_bf16(
    AttnResPtrs<__nv_bfloat16> sources,
    int num_sources,
    const __nv_bfloat16* query,
    __nv_bfloat16* out,
    float* alpha_out,
    float* rms_inv_out,
    int rows,
    int width,
    cudaStream_t stream
);

void launch_block_attnres_fwd_ln_bf16(
    AttnResPtrs<__nv_bfloat16> sources,
    int num_sources,
    const __nv_bfloat16* query,
    __nv_bfloat16* res_out,
    float* alpha_out,
    float* rms_inv_out,
    const __nv_bfloat16* ln_gamma,
    const __nv_bfloat16* ln_beta,
    __nv_bfloat16* ln_out,
    std::uint8_t* ln_fp8_out,
    float* ln_mean_out,
    float* ln_rstd_out,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    int rows,
    int width,
    cudaStream_t stream,
    const __nv_bfloat16* g1_w_gate = nullptr,
    const __nv_bfloat16* g1_b_gate = nullptr,
    float* g1_gate_probs_out = nullptr,
    int g1_heads = 0
);

// Fused block delta accumulation + Block AttnRes + LayerNorm for steady-state
// layer transitions (`delta_dst` aliases `sources.ptr[num_sources - 1]`, or
// `delta_dst == nullptr` skips writing the delta while using it as source kN-1).
// Delta modes:
//   x_in != nullptr && x_mid != nullptr: partial_in + (x_mid - x_in) + ff2_out + ff2_bias
//   x_in != nullptr && x_mid == nullptr: partial_in + x_in + ff2_out + ff2_bias
//   x_in == nullptr && x_mid == nullptr: partial_in + ff2_out + ff2_bias
void launch_block_attnres_delta_fwd_ln_bf16(
    AttnResPtrs<__nv_bfloat16> sources,
    int num_sources,
    const __nv_bfloat16* partial_in,
    const __nv_bfloat16* x_in,
    const __nv_bfloat16* x_mid,
    const __nv_bfloat16* ff2_out,
    const __nv_bfloat16* ff2_bias,
    __nv_bfloat16* delta_dst,
    const __nv_bfloat16* query,
    __nv_bfloat16* res_out,
    float* alpha_out,
    float* rms_inv_out,
    const __nv_bfloat16* ln_gamma,
    const __nv_bfloat16* ln_beta,
    __nv_bfloat16* ln_out,
    std::uint8_t* ln_fp8_out,
    float* ln_mean_out,
    float* ln_rstd_out,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    int rows,
    int width,
    cudaStream_t stream,
    const __nv_bfloat16* g1_w_gate = nullptr,
    const __nv_bfloat16* g1_b_gate = nullptr,
    float* g1_gate_probs_out = nullptr,
    int g1_heads = 0
);

// Fused add_role + norm_in + Block AttnRes (kN = 1) + layer-0 norm_attn
// (+ optional FP8 E4M3 and optional G1 gate probabilities).
void launch_add_role_ln_attnres1_fwd_bf16(
    const __nv_bfloat16* x_proj,
    const __nv_bfloat16* role_table,
    const __nv_bfloat16* norm_in_gamma,
    const __nv_bfloat16* norm_in_beta,
    __nv_bfloat16* x_pre_out,
    __nv_bfloat16* res_out,
    __nv_bfloat16* x_in0_out,
    float* norm_in_mean_out,
    float* norm_in_rstd_out,
    float* alpha_out,
    float* rms_inv_out,
    const __nv_bfloat16* ln_gamma,
    const __nv_bfloat16* ln_beta,
    __nv_bfloat16* ln_out,
    std::uint8_t* ln_fp8_out,
    float* ln_mean_out,
    float* ln_rstd_out,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    int batch,
    int seq_len,
    int width,
    cudaStream_t stream,
    const __nv_bfloat16* g1_w_gate = nullptr,
    const __nv_bfloat16* g1_b_gate = nullptr,
    float* g1_gate_probs_out = nullptr,
    int g1_heads = 0
);

void launch_block_attnres_fwd_fp32(
    AttnResPtrs<float> sources,
    int num_sources,
    const float* query,
    float* out,
    float* alpha_out,
    float* rms_inv_out,
    int rows,
    int width,
    cudaStream_t stream
);

void launch_block_attnres_bwd_bf16(
    const __nv_bfloat16* d_out,
    AttnResPtrs<__nv_bfloat16> sources,
    int num_sources,
    const __nv_bfloat16* query,
    const float* alpha,
    const float* rms_inv,
    AttnResGradPtrs d_sources_f32,
    float* d_query_f32,
    int rows,
    int width,
    cudaStream_t stream
);

void launch_block_attnres_bwd_bf16(
    const __nv_bfloat16* d_out,
    AttnResPtrs<__nv_bfloat16> sources,
    int num_sources,
    const __nv_bfloat16* query,
    const float* alpha,
    const float* rms_inv,
    AttnResGradBf16Ptrs d_sources_bf16,
    float* d_query_f32,
    int rows,
    int width,
    bool overwrite,
    cudaStream_t stream,
    std::uint8_t* next_fp8_e5m2 = nullptr,
    float* next_bgrad_f32 = nullptr,
    const float* next_d_inv_scale = nullptr,
    std::uint32_t* next_d_amax_cur = nullptr
);

// Fused LayerNorm backward (+ optional d_res_in + optional G1 gate_dx) + Block
// AttnRes backward (+ optional next_fp8_e5m2 & next_bgrad_f32 on source kN-1).
// Recomputes x = bf16(sum_k alpha_k * sources[k]) on the fly.
void launch_ln_bwd_attnres_bwd_bf16(
    const __nv_bfloat16* dy_ln,
    const __nv_bfloat16* d_res_in,
    const __nv_bfloat16* ln_gamma,
    const float* ln_mean,
    const float* ln_rstd,
    float* d_ln_gamma_f32,
    float* d_ln_beta_f32,
    const float* gate_dz,
    const __nv_bfloat16* w_gate,
    int heads,
    AttnResPtrs<__nv_bfloat16> sources,
    int num_sources,
    const __nv_bfloat16* query,
    const float* alpha,
    const float* rms_inv,
    AttnResGradBf16Ptrs d_sources_bf16,
    float* d_query_f32,
    int rows,
    int width,
    bool overwrite,
    cudaStream_t stream,
    std::uint8_t* next_fp8_e5m2 = nullptr,
    float* next_bgrad_f32 = nullptr,
    const float* next_d_inv_scale = nullptr,
    std::uint32_t* next_d_amax_cur = nullptr
);

// Fused norm_out LayerNorm backward + final Block AttnRes backward (overwrite=true)
// + optional top-layer FP8 E5M2 & ff2 bias-grad emission from d_sources_bf16[num_sources-1].
void launch_ln_bwd_norm_out_final_attnres_bwd_bf16(
    const __nv_bfloat16* d_encoded,
    const __nv_bfloat16* norm_out_gamma,
    const float* norm_out_mean,
    const float* norm_out_rstd,
    float* d_norm_out_gamma_f32,
    float* d_norm_out_beta_f32,
    AttnResPtrs<__nv_bfloat16> sources,
    int num_sources,
    const __nv_bfloat16* query,
    const float* alpha,
    const float* rms_inv,
    AttnResGradBf16Ptrs d_sources_bf16,
    float* d_query_f32,
    int rows,
    int width,
    cudaStream_t stream,
    std::uint8_t* next_fp8_e5m2 = nullptr,
    float* next_bgrad_f32 = nullptr,
    const float* next_d_inv_scale = nullptr,
    std::uint32_t* next_d_amax_cur = nullptr
);

void launch_block_attnres_bwd_fp32(
    const float* d_out,
    AttnResPtrs<float> sources,
    int num_sources,
    const float* query,
    const float* alpha,
    const float* rms_inv,
    AttnResGradPtrs d_sources_f32,
    float* d_query_f32,
    int rows,
    int width,
    cudaStream_t stream
);

// partial_out = (partial_in ? partial_in : 0) + (x_mid - x_in) + ff2_out + (ff2_bias ? ff2_bias : 0)
void launch_accum_block_delta_bf16(
    const __nv_bfloat16* partial_in,
    const __nv_bfloat16* x_in,
    const __nv_bfloat16* x_mid,
    const __nv_bfloat16* ff2_out,
    const __nv_bfloat16* ff2_bias,
    __nv_bfloat16* partial_out,
    int rows,
    int width,
    cudaStream_t stream
);

void launch_accum_block_delta_fp32(
    const float* partial_in,
    const float* x_in,
    const float* x_mid,
    const float* ff2_out,
    const float* ff2_bias,
    float* partial_out,
    int rows,
    int width,
    cudaStream_t stream
);

// Small residual / precision plumbing helpers for Block AttnRes backward.
void launch_bf16_add_inplace(
    __nv_bfloat16* dst_inout,
    const __nv_bfloat16* src,
    std::size_t numel,
    cudaStream_t stream
);

void launch_f32_add_inplace(
    float* dst_inout,
    const float* src,
    std::size_t numel,
    cudaStream_t stream
);

void launch_f32_to_bf16_and_opt_fp8_e5m2(
    const float* src_f32,
    __nv_bfloat16* dst_bf16,
    std::uint8_t* dst_fp8_e5m2,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    std::size_t numel,
    cudaStream_t stream
);

void launch_bf16_to_fp8_e5m2_bgrad(
    const __nv_bfloat16* src_bf16,
    std::uint8_t* dst_fp8_e5m2,
    float* db_f32,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    int rows,
    int width,
    cudaStream_t stream
);

// Multi-class critic output projection (C in {1, 4}):
//   out_f32[b, c] = dot(h1[b, :], w[c, :]) + (b_w ? b_w[c] : 0)
void launch_critic_head_c_fwd_bf16(
    const __nv_bfloat16* h1,
    const __nv_bfloat16* w,
    const __nv_bfloat16* b_w,
    float* out_f32,
    int batch,
    int width,
    int classes,
    cudaStream_t stream
);

void launch_critic_head_c_fwd_fp32(
    const float* h1,
    const float* w,
    const float* b_w,
    float* out_f32,
    int batch,
    int width,
    int classes,
    cudaStream_t stream
);

void launch_critic_head_c_bwd_bf16(
    const float* d_out_f32,
    const __nv_bfloat16* h1,
    const __nv_bfloat16* w,
    __nv_bfloat16* d_h1,
    float* d_w_f32,
    float* d_b_f32,
    int batch,
    int width,
    int classes,
    cudaStream_t stream
);

void launch_critic_head_c_bwd_fp32(
    const float* d_out_f32,
    const float* h1,
    const float* w,
    float* d_h1,
    float* d_w_f32,
    float* d_b_f32,
    int batch,
    int width,
    int classes,
    cudaStream_t stream
);

}  // namespace hydra3::kernels
