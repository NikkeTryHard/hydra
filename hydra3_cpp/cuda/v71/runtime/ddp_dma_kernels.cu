#include <cuda_runtime.h>

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string_view>

#include "hydra3/arena.hpp"
#include "v71/runtime/ddp_dma_kernels.cuh"

namespace hydra3::v71::ddp_detail {

namespace {

[[nodiscard]] unsigned int resolve_dma_add_max_blocks() noexcept {
    static const unsigned int kCached = []() noexcept -> unsigned int {
        constexpr unsigned int kDefaultBlocks = 64U;
        const char* const raw = std::getenv("HYDRA3_DMA_ADD_BLOCKS");
        if (raw == nullptr || raw[0] == '\0') {
            return kDefaultBlocks;
        }
        unsigned int val = kDefaultBlocks;
        const std::string_view sv(raw);
        const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), val);
        if (ec != std::errc{} || ptr != (sv.data() + sv.size()) || val == 0U) {
            return kDefaultBlocks;
        }
        return std::clamp(val, 1U, 228U);
    }();
    return kCached;
}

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

__global__ __launch_bounds__(256) void v71_adamw_momentum_snr_accum_kernel(
    const float* __restrict__ m,
    const float* __restrict__ v,
    std::size_t numel,
    double* __restrict__ out_sum2
) {
    const std::size_t tid =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    const std::size_t stride =
        static_cast<std::size_t>(blockDim.x) * static_cast<std::size_t>(gridDim.x);
    double s0 = 0.0;
    double s1 = 0.0;
    for (std::size_t i = tid; i < numel; i += stride) {
        const float mi = m[i];
        const float vi = v[i];
        if (isfinite(mi) && isfinite(vi)) {
            const auto dm = static_cast<double>(mi);
            const auto dv = static_cast<double>(vi);
            s0 += dm * dm;
            s1 += (dv > 0.0) ? dv : 0.0;
        }
    }
    constexpr unsigned int kMask = 0xFFFFFFFFU;
    for (int offset = 16; offset > 0; offset >>= 1) {
        s0 += __shfl_down_sync(kMask, s0, offset);
        s1 += __shfl_down_sync(kMask, s1, offset);
    }
    __shared__ double sm0[8];
    __shared__ double sm1[8];
    const unsigned int lane = threadIdx.x & 31U;
    const unsigned int warp = threadIdx.x >> 5U;
    if (lane == 0U) {
        sm0[warp] = s0;
        sm1[warp] = s1;
    }
    __syncthreads();
    if (warp == 0U) {
        double b0 = (lane < 8U) ? sm0[lane] : 0.0;
        double b1 = (lane < 8U) ? sm1[lane] : 0.0;
        for (int offset = 4; offset > 0; offset >>= 1) {
            b0 += __shfl_down_sync(kMask, b0, offset);
            b1 += __shfl_down_sync(kMask, b1, offset);
        }
        if (lane == 0U) {
            atomicAdd(&out_sum2[0], b0);
            atomicAdd(&out_sum2[1], b1);
        }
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
    const unsigned int max_blocks = resolve_dma_add_max_blocks();
    const auto align_mask =
        (reinterpret_cast<std::uintptr_t>(dst) | reinterpret_cast<std::uintptr_t>(src)) &
        std::uintptr_t{15U};
    if (align_mask == 0U) {
        const std::size_t n4 = numel >> 2U;
        const std::size_t need = std::max<std::size_t>(1U, (n4 + kThreads - 1U) / kThreads);
        const auto blocks = static_cast<unsigned int>(std::min<std::size_t>(need, max_blocks));
        v71_ddp_add_f32_inplace_vec4_kernel<<<blocks, kThreads, 0U, stream>>>(dst, src, numel);
    } else {
        const std::size_t need = std::max<std::size_t>(1U, (numel + kThreads - 1U) / kThreads);
        const auto blocks = static_cast<unsigned int>(std::min<std::size_t>(need, max_blocks));
        v71_ddp_add_f32_inplace_scalar_kernel<<<blocks, kThreads, 0U, stream>>>(dst, src, numel);
    }
    cuda_check(cudaGetLastError(), "v71_ddp_add_f32_inplace launch");
}

void launch_v71_adamw_momentum_snr_accum(
    const float* m,
    const float* v,
    std::size_t numel,
    double* out_sum2,
    cudaStream_t stream
) {
    if (numel == 0U || m == nullptr || v == nullptr || out_sum2 == nullptr) {
        return;
    }
    constexpr unsigned int kThreads = 256U;
    constexpr unsigned int kMaxBlocks = 256U;
    const std::size_t need = std::max<std::size_t>(1U, (numel + 1023U) / 1024U);
    const auto blocks = static_cast<unsigned int>(std::min<std::size_t>(need, kMaxBlocks));
    v71_adamw_momentum_snr_accum_kernel<<<blocks, kThreads, 0U, stream>>>(m, v, numel, out_sum2);
    cuda_check(cudaGetLastError(), "v71_adamw_momentum_snr_accum launch");
}

}  // namespace hydra3::v71::ddp_detail
