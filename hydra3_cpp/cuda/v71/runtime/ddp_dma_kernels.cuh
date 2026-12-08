#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>

namespace hydra3::v71::ddp_detail {

// In-place FP32 vector accumulation (`dst[i] += src[i]`) for Zero-SM Copy-Engine DMA
// Ring AllReduce. Uses 128-bit float4 loads/stores when both pointers are 16-byte aligned
// and falls back to scalar grid-stride otherwise; handles arbitrary numel >= 1.
void launch_v71_ddp_add_f32_inplace(
    float* dst,
    const float* src,
    std::size_t numel,
    cudaStream_t stream
);

}  // namespace hydra3::v71::ddp_detail
