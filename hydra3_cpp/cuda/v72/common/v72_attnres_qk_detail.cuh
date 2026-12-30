#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "hydra3/v72/v72_attnres_qk.hpp"

namespace hydra3::v72::attnres_qk_detail {

using Bf16 = __nv_bfloat16;
using Sz = std::size_t;
using U32 = std::uint32_t;

constexpr U32 kFullMask = 0xFFFFFFFFU;
constexpr int kHeadDim = 64;
constexpr int kQkBwdRowSplits = 64;
constexpr int kArWarps = 4;
constexpr int kArThreads = kArWarps * 32;
constexpr int kMaxChunksPerLane = 4;  // 4 * 32 * 8 = 1024 max width

__device__ __forceinline__ float2 u32_to_f2(U32 u) noexcept {
    __nv_bfloat162 b;
    *reinterpret_cast<U32*>(&b) = u;
    return __bfloat1622float2(b);
}

__device__ __forceinline__ U32 f2_to_u32(float a, float b) noexcept {
    const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const U32*>(&h);
}

__device__ __forceinline__ float subwarp8_sum(float v) noexcept {
    const U32 mask = 0xFFU << (static_cast<unsigned int>(threadIdx.x) & 24U);
    v += __shfl_xor_sync(mask, v, 4);
    v += __shfl_xor_sync(mask, v, 2);
    v += __shfl_xor_sync(mask, v, 1);
    return v;
}

__device__ __forceinline__ float warp_sum(float v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

__device__ __forceinline__ float sum_sq_u4(uint4 u) noexcept {
    const float2 f0 = u32_to_f2(u.x);
    const float2 f1 = u32_to_f2(u.y);
    const float2 f2 = u32_to_f2(u.z);
    const float2 f3 = u32_to_f2(u.w);
    return f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y + f2.x * f2.x + f2.y * f2.y +
        f3.x * f3.x + f3.y * f3.y;
}

__device__ __forceinline__ float dot_u4(uint4 a, uint4 b) noexcept {
    const float2 a0 = u32_to_f2(a.x);
    const float2 a1 = u32_to_f2(a.y);
    const float2 a2 = u32_to_f2(a.z);
    const float2 a3 = u32_to_f2(a.w);
    const float2 b0 = u32_to_f2(b.x);
    const float2 b1 = u32_to_f2(b.y);
    const float2 b2 = u32_to_f2(b.z);
    const float2 b3 = u32_to_f2(b.w);
    return a0.x * b0.x + a0.y * b0.y + a1.x * b1.x + a1.y * b1.y + a2.x * b2.x + a2.y * b2.y +
        a3.x * b3.x + a3.y * b3.y;
}

__device__ __forceinline__ uint4 scale_mul_u4(uint4 x, uint4 g, float s) noexcept {
    const float2 x0 = u32_to_f2(x.x);
    const float2 x1 = u32_to_f2(x.y);
    const float2 x2 = u32_to_f2(x.z);
    const float2 x3 = u32_to_f2(x.w);
    const float2 g0 = u32_to_f2(g.x);
    const float2 g1 = u32_to_f2(g.y);
    const float2 g2 = u32_to_f2(g.z);
    const float2 g3 = u32_to_f2(g.w);
    return make_uint4(
        f2_to_u32(x0.x * s * g0.x, x0.y * s * g0.y),
        f2_to_u32(x1.x * s * g1.x, x1.y * s * g1.y),
        f2_to_u32(x2.x * s * g2.x, x2.y * s * g2.y),
        f2_to_u32(x3.x * s * g3.x, x3.y * s * g3.y)
    );
}

inline void check_cuda(cudaError_t err, const char* tag) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(tag) + ": " + cudaGetErrorString(err));
    }
}

}  // namespace hydra3::v72::attnres_qk_detail
