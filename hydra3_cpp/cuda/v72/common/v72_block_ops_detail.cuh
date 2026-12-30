#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "hydra3/v72/v72_block_ops.hpp"

namespace hydra3::v72::block_ops_detail {

constexpr unsigned int kFullMask = 0xFFFFFFFFU;
constexpr int kWarpsPerBlk = 8;
constexpr int kBlkThreads = kWarpsPerBlk * 32;
constexpr int kMaxWidth = 1024;

__device__ __forceinline__ float warp_sum(float v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(kFullMask, v, off));
    }
    return v;
}

__device__ __forceinline__ float sigmoidf_fast(float x) noexcept {
    return __frcp_rn(1.0F + __expf(-x));
}

__device__ __forceinline__ std::uint32_t swiglu_fwd_pair(
    std::uint32_t pg,
    std::uint32_t pu
) noexcept {
    const float2 g = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pg));
    const float2 u = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pu));
    const __nv_bfloat162 y =
        __floats2bfloat162_rn(g.x * sigmoidf_fast(g.x) * u.x, g.y * sigmoidf_fast(g.y) * u.y);
    return *reinterpret_cast<const std::uint32_t*>(&y);
}

__device__ __forceinline__ void swiglu_bwd_pair(
    std::uint32_t pg,
    std::uint32_t pu,
    std::uint32_t pdy,
    std::uint32_t& dg_out,
    std::uint32_t& du_out
) noexcept {
    const float2 g = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pg));
    const float2 u = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pu));
    const float2 dy = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pdy));
    const float s0 = sigmoidf_fast(g.x);
    const float s1 = sigmoidf_fast(g.y);
    const float dsilu0 = s0 * (1.0F + g.x * (1.0F - s0));
    const float dsilu1 = s1 * (1.0F + g.y * (1.0F - s1));
    const __nv_bfloat162 dg = __floats2bfloat162_rn(dy.x * u.x * dsilu0, dy.y * u.y * dsilu1);
    const __nv_bfloat162 du = __floats2bfloat162_rn(dy.x * g.x * s0, dy.y * g.y * s1);
    dg_out = *reinterpret_cast<const std::uint32_t*>(&dg);
    du_out = *reinterpret_cast<const std::uint32_t*>(&du);
}

__device__ __forceinline__ std::uint32_t add2_bf16(std::uint32_t a, std::uint32_t b) noexcept {
    const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a));
    const float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b));
    const __nv_bfloat162 o = __floats2bfloat162_rn(fa.x + fb.x, fa.y + fb.y);
    return *reinterpret_cast<const std::uint32_t*>(&o);
}

__device__ __forceinline__ std::uint32_t add3_bf16(
    std::uint32_t a,
    std::uint32_t b,
    std::uint32_t c
) noexcept {
    const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a));
    const float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b));
    const float2 fc = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&c));
    const __nv_bfloat162 o = __floats2bfloat162_rn(fa.x + fb.x + fc.x, fa.y + fb.y + fc.y);
    return *reinterpret_cast<const std::uint32_t*>(&o);
}

inline void check_cuda(cudaError_t err, const char* tag) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(tag) + ": " + cudaGetErrorString(err));
    }
}

}  // namespace hydra3::v72::block_ops_detail
