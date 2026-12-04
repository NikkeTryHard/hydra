#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <vector>

#include "hydra3/arena.hpp"

namespace hydra3::detail {

inline void download_bf16_as_f32(
    const __nv_bfloat16* dev,
    std::size_t n,
    std::vector<float>& dst,
    cudaStream_t stream
) {
    std::vector<__nv_bfloat16> tmp(n);
    cuda_check(
        cudaMemcpyAsync(tmp.data(), dev, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream),
        "download_bf16_as_f32 memcpy"
    );
    cuda_check(cudaStreamSynchronize(stream), "download_bf16_as_f32 sync");
    dst.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        dst[i] = __bfloat162float(tmp[i]);
    }
}

inline void download_f32(
    const float* dev,
    std::size_t n,
    std::vector<float>& dst,
    cudaStream_t stream
) {
    dst.resize(n);
    cuda_check(
        cudaMemcpyAsync(dst.data(), dev, n * sizeof(float), cudaMemcpyDeviceToHost, stream),
        "download_f32 memcpy"
    );
    cuda_check(cudaStreamSynchronize(stream), "download_f32 sync");
}

}  // namespace hydra3::detail
