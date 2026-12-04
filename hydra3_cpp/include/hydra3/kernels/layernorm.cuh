#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace hydra3::kernels {

// LayerNorm, residual, concat, and elementwise backward kernels.

void prepare_embed_ln_kernels() noexcept;

void launch_embed_ln_bf16_to_fp8_e4m3(
    const __nv_bfloat16* tokens_bf16,
    const __nv_bfloat16* features_w,
    const __nv_bfloat16* features_b,
    const __nv_bfloat16* role_table,
    const __nv_bfloat16* norm_in_w,
    const __nv_bfloat16* norm_in_b,
    const __nv_bfloat16* norm_attn_w,
    const __nv_bfloat16* norm_attn_b,
    __nv_bfloat16* x_pre_out,
    __nv_bfloat16* x_in0_out,
    float* norm_in_mean,
    float* norm_in_rstd,
    std::uint8_t* ln_attn_fp8_out,
    float* ln_attn_mean,
    float* ln_attn_rstd,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    int rows,
    cudaStream_t stream
);

void launch_embed_ln_bf16(
    const __nv_bfloat16* tokens_bf16,
    const __nv_bfloat16* features_w,
    const __nv_bfloat16* features_b,
    const __nv_bfloat16* role_table,
    const __nv_bfloat16* norm_in_w,
    const __nv_bfloat16* norm_in_b,
    const __nv_bfloat16* norm_attn_w,
    const __nv_bfloat16* norm_attn_b,
    __nv_bfloat16* x_pre_out,
    __nv_bfloat16* x_in0_out,
    float* norm_in_mean,
    float* norm_in_rstd,
    __nv_bfloat16* ln_attn_bf16_out,
    float* ln_attn_mean,
    float* ln_attn_rstd,
    int rows,
    cudaStream_t stream
);

void launch_add_role_ln_fwd_bf16(
    const __nv_bfloat16* x_proj,
    const __nv_bfloat16* role_table,
    const __nv_bfloat16* gamma,
    const __nv_bfloat16* beta,
    __nv_bfloat16* x_pre_out,
    __nv_bfloat16* y_out,
    float* mean_out,
    float* rstd_out,
    int batch,
    int seq_len,
    int width,
    cudaStream_t stream
);

void launch_ln_fwd_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* gamma,
    const __nv_bfloat16* beta,
    __nv_bfloat16* y,
    float* mean_out,
    float* rstd_out,
    int rows,
    int width,
    cudaStream_t stream
);

void launch_ln_fwd_bf16_to_fp8_e4m3(
    const __nv_bfloat16* x,
    const __nv_bfloat16* gamma,
    const __nv_bfloat16* beta,
    std::uint8_t* y_fp8,
    float* mean_out,
    float* rstd_out,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    int rows,
    int width,
    cudaStream_t stream
);

void launch_add_ln_fwd_bf16(
    const __nv_bfloat16* res,
    const __nv_bfloat16* branch,
    __nv_bfloat16* res_out,
    const __nv_bfloat16* gamma,
    const __nv_bfloat16* beta,
    __nv_bfloat16* ln_out,
    float* mean_out,
    float* rstd_out,
    int rows,
    int width,
    cudaStream_t stream,
    const __nv_bfloat16* branch_bias = nullptr
);

void launch_add_ln_fwd_bf16_to_fp8_e4m3(
    const __nv_bfloat16* res,
    const __nv_bfloat16* branch,
    __nv_bfloat16* res_out,
    const __nv_bfloat16* gamma,
    const __nv_bfloat16* beta,
    std::uint8_t* ln_out_fp8,
    float* mean_out,
    float* rstd_out,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    int rows,
    int width,
    cudaStream_t stream,
    const __nv_bfloat16* branch_bias = nullptr
);

void launch_cat2_ln_fwd_bf16(
    const __nv_bfloat16* left,
    const __nv_bfloat16* right,
    const __nv_bfloat16* gamma,
    const __nv_bfloat16* beta,
    __nv_bfloat16* y,
    float* mean_out,
    float* rstd_out,
    int rows,
    int half_width,
    cudaStream_t stream
);

void launch_cat2_ln_fwd_bf16_to_fp8_e4m3(
    const __nv_bfloat16* left,
    const __nv_bfloat16* right,
    const __nv_bfloat16* gamma,
    const __nv_bfloat16* beta,
    std::uint8_t* y_fp8,
    float* mean_out,
    float* rstd_out,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    int rows,
    int half_width,
    cudaStream_t stream
);

void launch_gather_pair_bf16(
    const __nv_bfloat16* encoded,
    __nv_bfloat16* pair_out,
    int batch,
    int seq_len,
    int idx0,
    int idx1,
    int width,
    cudaStream_t stream
);

void launch_gather_pair_ln_fwd_bf16(
    const __nv_bfloat16* encoded,
    const __nv_bfloat16* gamma,
    const __nv_bfloat16* beta,
    __nv_bfloat16* y,
    float* mean_out,
    float* rstd_out,
    int batch,
    int seq_len,
    int idx0,
    int idx1,
    int width,
    cudaStream_t stream
);

// Exact FP32 counterparts for parity & finite-difference gradcheck.
void launch_add_role_ln_fwd_fp32(
    const float* x_proj,
    const float* role_table,
    const float* gamma,
    const float* beta,
    float* x_pre_out,
    float* y_out,
    float* mean_out,
    float* rstd_out,
    int batch,
    int seq_len,
    int width,
    cudaStream_t stream
);

void launch_ln_fwd_fp32(
    const float* x,
    const float* gamma,
    const float* beta,
    float* y,
    float* mean_out,
    float* rstd_out,
    int rows,
    int width,
    cudaStream_t stream
);

void launch_add_ln_fwd_fp32(
    const float* res,
    const float* branch,
    float* res_out,
    const float* gamma,
    const float* beta,
    float* ln_out,
    float* mean_out,
    float* rstd_out,
    int rows,
    int width,
    cudaStream_t stream
);

void launch_cat2_ln_fwd_fp32(
    const float* left,
    const float* right,
    const float* gamma,
    const float* beta,
    float* y,
    float* mean_out,
    float* rstd_out,
    int rows,
    int half_width,
    cudaStream_t stream
);

void launch_gather_pair_fp32(
    const float* encoded,
    float* pair_out,
    int batch,
    int seq_len,
    int idx0,
    int idx1,
    int width,
    cudaStream_t stream
);

void launch_gather_pair_ln_fwd_fp32(
    const float* encoded,
    const float* gamma,
    const float* beta,
    float* y,
    float* mean_out,
    float* rstd_out,
    int batch,
    int seq_len,
    int idx0,
    int idx1,
    int width,
    cudaStream_t stream
);

void launch_fp32_to_bf16(const float* src, __nv_bfloat16* dst, std::size_t n, cudaStream_t stream);
void launch_bf16_to_fp32(const __nv_bfloat16* src, float* dst, std::size_t n, cudaStream_t stream);
void launch_bf16_add_to_fp32(
    const __nv_bfloat16* src,
    float* dst,
    std::size_t n,
    cudaStream_t stream
);

// Warp-per-row dot product: [M, D] times [D], plus the first bias element,
// written as float[M]. Used for score.3 and critic.3 to avoid an N=1 cuBLASLt call.
void launch_dot1_bias_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    const __nv_bfloat16* bias,
    float* out_f32,
    int rows,
    int width,
    cudaStream_t stream
);

void launch_dot1_bias_fp32(
    const float* x,
    const float* w,
    const float* bias,
    float* out_f32,
    int rows,
    int width,
    cudaStream_t stream
);

// LayerNorm backward with a block-wide reduction: each CTA handles 32 rows, so
// every column needs one atomic add. The kernel stays spill-free.
// When add_dx is true it accumulates into dx; otherwise it overwrites dx.
// When dx_bias_grad_f32 is not null, it also adds the column sums of dx into
// that buffer without touching DRAM again.
constexpr int kLnBwdMaxPartialBlocks = 384;

void launch_ln_bwd_bf16(
    const __nv_bfloat16* dy,
    const __nv_bfloat16* x,
    const __nv_bfloat16* gamma,
    const float* mean,
    const float* rstd,
    __nv_bfloat16* dx,
    float* dgamma_f32,
    float* dbeta_f32,
    int rows,
    int width,
    bool add_dx,
    cudaStream_t stream,
    float* dx_bias_grad_f32 = nullptr,
    std::uint8_t* dx_fp8_e5m2 = nullptr,
    const float* d_inv_scale = nullptr,
    std::uint32_t* d_amax_cur = nullptr,
    float* partial_buf = nullptr
);

void launch_ln_bwd_fp32(
    const float* dy,
    const float* x,
    const float* gamma,
    const float* mean,
    const float* rstd,
    float* dx,
    float* dgamma_f32,
    float* dbeta_f32,
    int rows,
    int width,
    bool add_dx,
    cudaStream_t stream
);

// Backward pass for a LayerNorm over the concatenation of left and right. It
// splits dx directly into d_left and d_right.
void launch_cat2_ln_bwd_bf16(
    const __nv_bfloat16* dy,
    const __nv_bfloat16* left,
    const __nv_bfloat16* right,
    const __nv_bfloat16* gamma,
    const float* mean,
    const float* rstd,
    __nv_bfloat16* d_left,
    __nv_bfloat16* d_right,
    float* dgamma_f32,
    float* dbeta_f32,
    int rows,
    int half_width,
    cudaStream_t stream,
    float* d_right_bias_grad_f32 = nullptr,
    std::uint8_t* d_left_fp8_e5m2 = nullptr,
    const float* left_inv_scale = nullptr,
    std::uint32_t* left_amax_cur = nullptr,
    std::uint8_t* d_right_fp8_e5m2 = nullptr,
    const float* right_inv_scale = nullptr,
    std::uint32_t* right_amax_cur = nullptr
);

void launch_cat2_ln_bwd_fp32(
    const float* dy,
    const float* left,
    const float* right,
    const float* gamma,
    const float* mean,
    const float* rstd,
    float* d_left,
    float* d_right,
    float* dgamma_f32,
    float* dbeta_f32,
    int rows,
    int half_width,
    cudaStream_t stream
);

// Backward pass for a LayerNorm over the concatenation of encoded[:, idx0] and
// encoded[:, idx1]. It accumulates into d_encoded.
void launch_gather_pair_ln_bwd_bf16(
    const __nv_bfloat16* dy,
    const __nv_bfloat16* encoded,
    const __nv_bfloat16* gamma,
    const float* mean,
    const float* rstd,
    __nv_bfloat16* d_encoded,
    float* dgamma_f32,
    float* dbeta_f32,
    int batch,
    int seq_len,
    int idx0,
    int idx1,
    int width,
    bool add_to_d_encoded,
    cudaStream_t stream
);

void launch_gather_pair_ln_bwd_fp32(
    const float* dy,
    const float* encoded,
    const float* gamma,
    const float* mean,
    const float* rstd,
    float* d_encoded,
    float* dgamma_f32,
    float* dbeta_f32,
    int batch,
    int seq_len,
    int idx0,
    int idx1,
    int width,
    bool add_to_d_encoded,
    cudaStream_t stream
);

// Reduce d_x_pre[B, 39, D] over the batch into the suit [3, D], rank [9, D],
// honor [7, D], seat [4, D], and match [D] gradients.
void launch_role_table_bwd_bf16(
    const __nv_bfloat16* d_x_pre,
    float* d_suit,
    float* d_rank,
    float* d_honor,
    float* d_seat,
    float* d_match,
    int batch,
    int width,
    cudaStream_t stream
);

void launch_role_table_bwd_fp32(
    const float* d_x_pre,
    float* d_suit,
    float* d_rank,
    float* d_honor,
    float* d_seat,
    float* d_match,
    int batch,
    int width,
    cudaStream_t stream
);

// Fused dGELU with the exact erf formula and a block-reduced bias gradient.
void launch_dgelu_bgrad_bf16(
    const __nv_bfloat16* dy,
    const __nv_bfloat16* pre_gelu,
    __nv_bfloat16* dz,
    float* dbias_f32,
    int rows,
    int width,
    cudaStream_t stream
);

void launch_dgelu_bgrad_bf16_to_fp8_e5m2(
    const __nv_bfloat16* dy,
    const __nv_bfloat16* pre_gelu,
    std::uint8_t* dz_fp8,
    float* dbias_f32,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    int rows,
    int width,
    cudaStream_t stream
);

// Fast int8-compressed pre_gelu (step 0.05 in [-6.35, +6.35]) -> exact erf dGELU
// SMEM LUT + vectorized uint4/uint2 FP8 E5M2 output.
void launch_dgelu_bgrad_i8_to_fp8_e5m2(
    const __nv_bfloat16* dy,
    const std::int8_t* pre_gelu_i8,
    std::uint8_t* dz_fp8,
    float* dbias_f32,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    int rows,
    int width,
    cudaStream_t stream
);

void launch_dgelu_bgrad_fp32(
    const float* dy,
    const float* pre_gelu,
    float* dz,
    float* dbias_f32,
    int rows,
    int width,
    cudaStream_t stream
);

// Block-reduced bias gradient for plain Linear + bias layers.
void launch_bias_grad_bf16(
    const __nv_bfloat16* dy,
    float* dbias_f32,
    int rows,
    int width,
    cudaStream_t stream
);

void launch_bias_grad_fp32(
    const float* dy,
    float* dbias_f32,
    int rows,
    int width,
    cudaStream_t stream
);

// Backward pass for dot1_bias. Given y[m] = dot(x[m], w) + b[0], it produces
// dx[m, d], dw_f32[d], and db_f32[0].
void launch_dot1_bias_bwd_bf16(
    const float* dy_f32,
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* dx,
    float* dw_f32,
    float* db_f32,
    int rows,
    int width,
    cudaStream_t stream
);

void launch_dot1_bias_bwd_fp32(
    const float* dy_f32,
    const float* x,
    const float* w,
    float* dx,
    float* dw_f32,
    float* db_f32,
    int rows,
    int width,
    cudaStream_t stream
);

}  // namespace hydra3::kernels
