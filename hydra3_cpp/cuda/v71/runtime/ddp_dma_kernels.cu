#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "hydra3/arena.hpp"
#include "v71/runtime/ddp_dma_kernels.cuh"

namespace hydra3::v71::ddp_detail {

namespace {

__global__ __launch_bounds__(256) void v71_ddp_add_f32_inplace_vec4_kernel(
    float* __restrict__ dst,
    const float* __restrict__ src,
    std::size_t numel
) {
    const std::size_t n4 = numel >> 2U;
    auto* const dst4 = reinterpret_cast<float4*>(dst);
    const auto* const src4 = reinterpret_cast<const float4*>(src);
    const std::size_t tid =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    const std::size_t stride =
        static_cast<std::size_t>(blockDim.x) * static_cast<std::size_t>(gridDim.x);
    for (std::size_t i = tid; i < n4; i += stride) {
        float4 a = dst4[i];
        const float4 b = src4[i];
        a.x += b.x;
        a.y += b.y;
        a.z += b.z;
        a.w += b.w;
        dst4[i] = a;
    }
    const std::size_t tail_base = n4 << 2U;
    if (tail_base + tid < numel) {
        dst[tail_base + tid] += src[tail_base + tid];
    }
}

__global__ __launch_bounds__(256) void v71_ddp_add_f32_inplace_scalar_kernel(
    float* __restrict__ dst,
    const float* __restrict__ src,
    std::size_t numel
) {
    const std::size_t tid =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    const std::size_t stride =
        static_cast<std::size_t>(blockDim.x) * static_cast<std::size_t>(gridDim.x);
    for (std::size_t i = tid; i < numel; i += stride) {
        dst[i] += src[i];
    }
}

}  // namespace

void launch_v71_ddp_add_f32_inplace(
    float* dst,
    const float* src,
    std::size_t numel,
    cudaStream_t stream
) {
    if (numel == 0U || dst == nullptr || src == nullptr) {
        return;
    }
    constexpr unsigned int kThreads = 256U;
    constexpr unsigned int kMaxBlocks = 228U;
    const auto align_mask =
        (reinterpret_cast<std::uintptr_t>(dst) | reinterpret_cast<std::uintptr_t>(src)) &
        std::uintptr_t{15U};
    if (align_mask == 0U) {
        const std::size_t n4 = numel >> 2U;
        const std::size_t need = std::max<std::size_t>(1U, (n4 + kThreads - 1U) / kThreads);
        const auto blocks = static_cast<unsigned int>(std::min<std::size_t>(need, kMaxBlocks));
        v71_ddp_add_f32_inplace_vec4_kernel<<<blocks, kThreads, 0U, stream>>>(dst, src, numel);
    } else {
        const std::size_t need = std::max<std::size_t>(1U, (numel + kThreads - 1U) / kThreads);
        const auto blocks = static_cast<unsigned int>(std::min<std::size_t>(need, kMaxBlocks));
        v71_ddp_add_f32_inplace_scalar_kernel<<<blocks, kThreads, 0U, stream>>>(dst, src, numel);
    }
    cuda_check(cudaGetLastError(), "v71_ddp_add_f32_inplace launch");
}

}  // namespace hydra3::v71::ddp_detail
