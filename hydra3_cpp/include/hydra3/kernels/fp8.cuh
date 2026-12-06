#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

#include "hydra3/slot_layout.hpp"

namespace hydra3::kernels {

// FP8 quantization, delayed scaling, and Blackwell sm_120a fused MXFP8 GEMMs.

struct Fp8WeightBatch {
    static constexpr int kMaxMats = 256;
    const __nv_bfloat16* src[kMaxMats]{};
    std::uint8_t* dst[kMaxMats]{};
    std::uint8_t* dst_t[kMaxMats]{};
    float* scale[kMaxMats]{};
    std::size_t numel[kMaxMats]{};
    int rows[kMaxMats]{};
    int cols[kMaxMats]{};
    int count = 0;
};

void launch_quantize_fp8_weights_e4m3(const Fp8WeightBatch& batch, cudaStream_t stream);

void launch_quantize_bf16_to_fp8_e4m3_dynamic(
    const __nv_bfloat16* src,
    std::uint8_t* dst_e4m3,
    std::uint32_t* d_amax_u32,
    float* d_scale_out,
    std::size_t numel,
    cudaStream_t stream
);

void launch_quantize_bf16_to_fp8_e5m2_dynamic(
    const __nv_bfloat16* src,
    std::uint8_t* dst_e5m2,
    std::uint32_t* d_amax_u32,
    float* d_scale_out,
    std::size_t numel,
    cudaStream_t stream
);

void launch_gelu_bf16_to_fp8_e4m3_dynamic(
    const __nv_bfloat16* pre_gelu,
    std::uint8_t* dst_e4m3,
    std::uint32_t* d_amax_u32,
    float* d_scale_out,
    std::size_t numel,
    cudaStream_t stream
);

constexpr int kFp8AmaxHistLen = 16;

// See hydra3/slot_layout.hpp for exact Fp8FwdSlot/Fp8BwdSlot indices (0..5*L+4 E4M3, 5*L+5..9*L+5 E5M2).
struct Fp8DelayedScaleState {
    float* scale = nullptr;  // [total_slots]
    float* inv_scale = nullptr;  // [total_slots]
    std::uint32_t* amax_cur = nullptr;  // [total_slots]
    float* amax_hist = nullptr;  // [total_slots * kFp8AmaxHistLen]
    std::uint32_t* hist_cursor = nullptr;  // [1]
    int num_e4m3 = 0;
    int total_slots = 0;
    std::uint32_t* freeze_flag = nullptr;  // [1] optional; nonzero freezes scale updates
};

void launch_fp8_init_delayed_scales(const Fp8DelayedScaleState& st, cudaStream_t stream);
void launch_fp8_update_delayed_scales(const Fp8DelayedScaleState& st, cudaStream_t stream);
void launch_copy_fp8_e4m3_scales(
    const Fp8DelayedScaleState& src,
    const Fp8DelayedScaleState& dst,
    bool freeze_dst,
    cudaStream_t stream
);

void launch_gelu_bf16_to_fp8_e4m3_delayed(
    const __nv_bfloat16* pre_gelu,
    std::uint8_t* dst_e4m3,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    std::size_t numel,
    cudaStream_t stream,
    std::int8_t* pre_i8_out = nullptr
);

void launch_quantize_bf16_to_fp8_e4m3_delayed(
    const __nv_bfloat16* src,
    std::uint8_t* dst_e4m3,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    std::size_t numel,
    cudaStream_t stream
);

void launch_quantize_bf16_to_fp8_e5m2_delayed(
    const __nv_bfloat16* src,
    std::uint8_t* dst_e5m2,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    std::size_t numel,
    cudaStream_t stream
);

bool mxfp8_fused_gemm_available() noexcept;
void prepare_mxfp8_gemm_kernels() noexcept;

void launch_mxfp8_qkv_fwd_fp8(
    const std::uint8_t* x_fp8,
    const float* d_scale_x,
    const std::uint8_t* w_fp8,
    const float* d_scale_w,
    const __nv_bfloat16* bias,
    std::uint8_t* out_fp8,
    const float* d_inv_scale_out,
    std::uint32_t* d_amax_out,
    int rows,
    cudaStream_t stream
);

void launch_mxfp8_ff0_fwd_gelu_fp8(
    const std::uint8_t* x_fp8,
    const float* d_scale_x,
    const std::uint8_t* w_fp8,
    const float* d_scale_w,
    const __nv_bfloat16* bias,
    std::uint8_t* out_fp8,
    std::int8_t* pre_i8_out,
    const float* d_inv_scale_out,
    std::uint32_t* d_amax_out,
    int rows,
    int ff,
    cudaStream_t stream
);

void launch_mxfp8_ff1_dx_dgelu_bgrad_e5m2(
    const std::uint8_t* dy_e5m2,
    const float* d_scale_dy,
    const std::uint8_t* wt_e4m3,
    const float* d_scale_w,
    const std::int8_t* pre_i8_in,
    std::uint8_t* dz_e5m2,
    float* dbias_f32,
    const float* d_inv_scale_out,
    std::uint32_t* d_amax_out,
    int rows,
    int ff,
    cudaStream_t stream
);

void launch_mxfp8_attn_o_fwd_add_ln_fp8(
    const std::uint8_t* x_fp8,
    const float* d_scale_x,
    const std::uint8_t* w_fp8,
    const float* d_scale_w,
    const __nv_bfloat16* bias,
    const __nv_bfloat16* res_in,
    __nv_bfloat16* res_out,
    const __nv_bfloat16* gamma,
    const __nv_bfloat16* beta,
    std::uint8_t* out_fp8,
    float* mean_out,
    float* rstd_out,
    const float* d_inv_scale_out,
    std::uint32_t* d_amax_out,
    int rows,
    cudaStream_t stream
);

void launch_mxfp8_ff2_fwd_add_ln_fp8(
    const std::uint8_t* x_fp8,
    const float* d_scale_x,
    const std::uint8_t* w_fp8,
    const float* d_scale_w,
    const __nv_bfloat16* bias,
    const __nv_bfloat16* res_in,
    __nv_bfloat16* res_out,
    const __nv_bfloat16* gamma,
    const __nv_bfloat16* beta,
    std::uint8_t* out_fp8,
    float* mean_out,
    float* rstd_out,
    const float* d_inv_scale_out,
    std::uint32_t* d_amax_out,
    int rows,
    cudaStream_t stream
);

void launch_mxfp8_ff2_fwd_add_ln_bf16(
    const std::uint8_t* x_fp8,
    const float* d_scale_x,
    const std::uint8_t* w_fp8,
    const float* d_scale_w,
    const __nv_bfloat16* bias,
    const __nv_bfloat16* res_in,
    __nv_bfloat16* res_out,
    const __nv_bfloat16* gamma,
    const __nv_bfloat16* beta,
    __nv_bfloat16* out_bf16,
    float* mean_out,
    float* rstd_out,
    int rows,
    cudaStream_t stream
);

void launch_mxfp8_k384_dx_ln_bwd(
    const std::uint8_t* dy_e5m2,
    const float* d_scale_dy,
    const std::uint8_t* wt_e4m3,
    const float* d_scale_w,
    const __nv_bfloat16* x_in,
    const __nv_bfloat16* gamma,
    const float* mean_in,
    const float* rstd_in,
    __nv_bfloat16* d_res,
    float* dgamma_f32,
    float* dbeta_f32,
    float* dbias_prev_f32,
    std::uint8_t* dx_fp8_out,
    const float* d_inv_scale_out,
    std::uint32_t* d_amax_out,
    int rows,
    cudaStream_t stream
);

void launch_mxfp8_k128_dx_bf16(
    const std::uint8_t* dy_e5m2,
    const float* d_scale_dy,
    const std::uint8_t* wt_e4m3,
    const float* d_scale_w,
    __nv_bfloat16* dx_bf16,
    int rows,
    cudaStream_t stream
);

void launch_mxfp8_k128_fwd_bf16(
    const std::uint8_t* x_e4m3,
    const float* d_scale_x,
    const std::uint8_t* w_e4m3,
    const float* d_scale_w,
    __nv_bfloat16* out_bf16,
    int rows,
    int out_cols,
    cudaStream_t stream
);

void launch_mxfp8_k384_dx_bf16(
    const std::uint8_t* dy_e5m2,
    const float* d_scale_dy,
    const std::uint8_t* wt_e4m3,
    const float* d_scale_w,
    __nv_bfloat16* dx_bf16,
    int rows,
    cudaStream_t stream
);

void launch_mxfp8_dw_fp32(
    const std::uint8_t* dy_e5m2,
    const float* d_scale_dy,
    const std::uint8_t* x_e4m3,
    const float* d_scale_x,
    float* dw_f32,
    int rows,
    int out_dim,
    int in_dim,
    bool accumulate,
    cudaStream_t stream
);

}  // namespace hydra3::kernels
