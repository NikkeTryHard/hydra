#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace hydra3::kernels {

struct Mxfp8DwG4Params {
    const std::uint8_t* dy_e5m2;
    const float* d_scale_dy;
    const std::uint8_t* x_e4m3;
    const float* d_scale_x;
    float* dw_f32;
    int rows;
    int out_dim;
    int in_dim;
    bool accumulate;
};

[[nodiscard]] bool mxfp8_dw_g4_available() noexcept;

[[nodiscard]] bool mxfp8_dw_g4_supported(
    int rows,
    int out_dim,
    int in_dim,
    const void* dy_e5m2,
    const void* x_e4m3,
    const void* dw_f32
) noexcept;

void prepare_mxfp8_dw_g4_kernels() noexcept;

void launch_mxfp8_dw_fp32_g4(const Mxfp8DwG4Params& p, cudaStream_t stream);

}  // namespace hydra3::kernels
