#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/device_profile.hpp"
#include "hydra3/seed.hpp"
#include "hydra3/v71/arch/h100_opt.cuh"
#include "hydra3/v71/kernels.cuh"
#include "hydra3/v71/model.hpp"

namespace hydra3::v71 {

namespace detail {

namespace {

constexpr int kRoleBwdThreads = 256;
constexpr unsigned int kMaxScaleBlocks = 1024U;

__global__ void __launch_bounds__(kRoleBwdThreads, 4) v71_roles_bwd_accum_kernel(
    const float* __restrict__ d_stem,
    float* __restrict__ d_roles,
    int batch,
    int seq_len,
    int width
) {
    const std::size_t sw = static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(width);
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    if (idx >= sw) {
        return;
    }
    float acc = 0.0F;
    for (int b = 0; b < batch; ++b) {
        acc += d_stem[static_cast<std::size_t>(b) * sw + idx];
    }
    d_roles[idx] += acc;
}

__global__ void __launch_bounds__(kRoleBwdThreads, 4) v71_bias_bwd_accum_kernel(
    const float* __restrict__ dy,
    float* __restrict__ dbias,
    int rows,
    int cols
) {
    const int col = static_cast<int>(blockIdx.x) * kRoleBwdThreads + static_cast<int>(threadIdx.x);
    if (col >= cols) {
        return;
    }
    const auto cols_sz = static_cast<std::size_t>(cols);
    const auto col_sz = static_cast<std::size_t>(col);
    float acc = 0.0F;
    for (int r = static_cast<int>(blockIdx.y); r < rows; r += static_cast<int>(gridDim.y)) {
        acc += dy[static_cast<std::size_t>(r) * cols_sz + col_sz];
    }
    if (acc != 0.0F) {
        atomicAdd(dbias + col, acc);
    }
}

__global__ void __launch_bounds__(
    kRoleBwdThreads,
    4
) v71_scale_f32_kernel(float* __restrict__ data, std::size_t numel, float scale) {
    const std::size_t tid =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
    for (std::size_t i = tid; i < numel; i += stride) {
        data[i] *= scale;
    }
}

}  // namespace

void v71_bias_bwd_accum(const float* dy, float* dbias, int rows, int cols, cudaStream_t s) {
    if (rows <= 0 || cols <= 0 || dy == nullptr || dbias == nullptr) {
        return;
    }
    if (hydra3::query_device_profile().arch_tier == hydra3::GpuArchTier::HopperH100 &&
        kernels::try_launch_v71_bias_bwd_accum_h100(dy, dbias, rows, cols, s)) {
        return;
    }
    const dim3 grid(
        static_cast<unsigned int>((cols + kRoleBwdThreads - 1) / kRoleBwdThreads),
        static_cast<unsigned int>(std::min(rows, 64))
    );
    v71_bias_bwd_accum_kernel<<<grid, kRoleBwdThreads, 0U, s>>>(dy, dbias, rows, cols);
}

void v71_scale_f32_inplace(float* data, std::size_t numel, float scale, cudaStream_t s) {
    if (data == nullptr || numel == 0U || scale == 1.0F) {
        return;
    }
    const std::size_t need = (numel + static_cast<std::size_t>(kRoleBwdThreads) - 1U) /
        static_cast<std::size_t>(kRoleBwdThreads);
    const unsigned int grid =
        static_cast<unsigned int>(std::min<std::size_t>(need, kMaxScaleBlocks));
    v71_scale_f32_kernel<<<grid, kRoleBwdThreads, 0U, s>>>(data, numel, scale);
}

void v71_roles_bwd_accum(
    const float* d_stem,
    float* d_roles,
    int batch,
    int seq_len,
    int width,
    cudaStream_t s
) {
    if (batch <= 0 || seq_len <= 0 || width <= 0) {
        return;
    }
    if (hydra3::query_device_profile().arch_tier == hydra3::GpuArchTier::HopperH100 &&
        kernels::try_launch_v71_roles_bwd_accum_h100(d_stem, d_roles, batch, seq_len, width, s)) {
        return;
    }
    const std::size_t sw = static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(width);
    const unsigned int blocks = static_cast<unsigned int>(
        (sw + static_cast<std::size_t>(kRoleBwdThreads) - 1U) /
        static_cast<std::size_t>(kRoleBwdThreads)
    );
    v71_roles_bwd_accum_kernel<<<blocks, kRoleBwdThreads, 0U, s>>>(
        d_stem,
        d_roles,
        batch,
        seq_len,
        width
    );
}

}  // namespace detail

}  // namespace hydra3::v71
