#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace hydra3::kernels {

struct Mxfp8GemmG4Params {
    const void* a;
    const void* b;
    const float* d_scale_a;
    const float* d_scale_b;
    const __nv_bfloat16* bias;
    void* out;
    const float* d_inv_scale_out;
    std::uint32_t* d_amax_out;
    int m;
    int n;
    int k;
    bool a_is_e5m2;
    bool fp8_out;
};

[[nodiscard]] bool mxfp8_gemm_g4_supported(const Mxfp8GemmG4Params& p) noexcept;

void launch_mxfp8_gemm_g4(const Mxfp8GemmG4Params& p, cudaStream_t stream);

}  // namespace hydra3::kernels
