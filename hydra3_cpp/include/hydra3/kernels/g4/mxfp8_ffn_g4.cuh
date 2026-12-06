#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace hydra3::kernels {

struct Mxfp8FfnDxG4Params {
    const std::uint8_t* dy_e5m2;
    const float* d_scale_dy;
    const std::uint8_t* w_e4m3_t;  // pre-transposed [ff, width] = [N, K]
    const float* d_scale_w;
    const std::int8_t* pre_i8;
    std::uint8_t* out_e5m2;
    float* dbias_f32;
    const float* d_inv_scale_out;
    std::uint32_t* d_amax_out;
    int m;
    int k;  // width
    int n;  // ff
};

void launch_mxfp8_ff2_dx_dgelu_bgrad_e5m2_sm120a_g4(
    const Mxfp8FfnDxG4Params& p,
    cudaStream_t stream
);

struct Mxfp8FfnFwdG4Params {
    const std::uint8_t* x_fp8;
    const float* d_scale_x;
    const std::uint8_t* w_fp8;
    const float* d_scale_w;
    const __nv_bfloat16* bias;
    std::uint8_t* out_fp8;
    std::int8_t* pre_i8_out;
    const float* d_inv_scale_out;
    std::uint32_t* d_amax_out;
    int m;
    int k;  // width
    int n;  // ff
};

void launch_mxfp8_ff0_fwd_gelu_fp8_sm120a_g4(const Mxfp8FfnFwdG4Params& p, cudaStream_t stream);

}  // namespace hydra3::kernels
