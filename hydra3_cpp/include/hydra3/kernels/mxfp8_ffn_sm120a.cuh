#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstdint>

namespace hydra3::kernels {

// Blackwell GeForce sm_120a warp-specialized (288T = 1 TMA + 8 MMA warps)
// fused FFN kernels using full-rate QMMA.SF.16832.F32 (unit UE8M0 0x7F scales).

// Returns true on compute capability 12.x devices where sm_120a kernels run.
[[nodiscard]] bool sm120a_ffn_fused_available() noexcept;

// Returns true when the device and matrix dimensions satisfy sm_120a TMA/MMA
// alignment requirements (rows > 0, width >= 64 && width % 64 == 0,
// ff >= 128 && ff % 128 == 0).
[[nodiscard]] bool sm120a_ffn_fused_supported(int rows, int width, int ff) noexcept;

// Configures dynamic SMEM opt-in attributes once on the host. Safe to call
// before CUDA Graph capture.
void prepare_mxfp8_ffn_sm120a_kernels() noexcept;

// Fused FF0 forward:
//   pre        = (x_fp8 * (*d_scale_x)) @ (w_fp8 * (*d_scale_w))^T + bias
//   out_fp8    = e4m3(gelu(pre) * (*d_inv_scale_out))
//   pre_i8_out = int8_rn(clamp(pre * 20.0f, -127.0f, 127.0f))  [if non-null]
//   d_amax_out = atomicMax(|gelu(pre)|)                        [if non-null]
//
// Row-major layouts (16-byte aligned pointers):
//   x_fp8:      [rows, width] FP8 E4M3
//   w_fp8:      [ff, width]   FP8 E4M3 (matches fb.ff0_w)
//   bias:       [ff]          BF16 (optional; nullptr treats bias as 0)
//   out_fp8:    [rows, ff]    FP8 E4M3
//   pre_i8_out: [rows, ff]    int8 (non-null for train, nullptr for infer/akl)
void launch_mxfp8_ff0_fwd_gelu_fp8_sm120a(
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
    int width,
    int ff,
    cudaStream_t stream
);

// Fused FF2 backward dX + dGELU(pre_i8 LUT) + bias grad + FP8 E5M2 quant:
//   dx         = (dy_e5m2 * (*d_scale_dy)) @ (w_e4m3 * (*d_scale_w))
//   dz         = dx * dgelu_lut(pre_i8_in)
//   dz_e5m2    = e5m2(dz * (*d_inv_scale_out))
//   dbias_f32 += sum_rows(dz)                                  [if non-null]
//   d_amax_out = atomicMax(|dz|)                               [if non-null]
//
// Row-major layouts (16-byte aligned pointers; zero weight-transpose via
// ldmatrix.m16n16.x2.trans.b8 directly on fb.ff2_w):
//   dy_e5m2:   [rows, width] FP8 E5M2 (matches fp8_grad_res_c)
//   w_e4m3:    [width, ff]   FP8 E4M3 (matches fb.ff2_w directly)
//   pre_i8_in: [rows, ff]    int8     (matches ws.ff0_pre_i8[lu])
//   dz_e5m2:   [rows, ff]    FP8 E5M2 (matches ws.fp8_grad_a)
//   dbias_f32: [ff]          FP32     (optional; accumulated via atomicAdd)
void launch_mxfp8_ff2_dx_dgelu_bgrad_e5m2_sm120a(
    const std::uint8_t* dy_e5m2,
    const float* d_scale_dy,
    const std::uint8_t* w_e4m3,
    const float* d_scale_w,
    const std::int8_t* pre_i8_in,
    std::uint8_t* dz_e5m2,
    float* dbias_f32,
    const float* d_inv_scale_out,
    std::uint32_t* d_amax_out,
    int rows,
    int width,
    int ff,
    cudaStream_t stream
);

}  // namespace hydra3::kernels
