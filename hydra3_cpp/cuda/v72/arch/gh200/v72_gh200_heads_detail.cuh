#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "hydra3/v72/arch/gh200_opt.hpp"
#include "v72/arch/gh200/detail/gh200_ptx.cuh"

namespace hydra3::v72::gh200 {

using Bf16 = __nv_bfloat16;
using Sz = std::size_t;
using U32 = std::uint32_t;

}  // namespace hydra3::v72::gh200

namespace hydra3::v72::gh200::heads_detail {

constexpr U32 kFullMask = 0xFFFFFFFFU;
constexpr int kPmaWarps = 4;
constexpr int kPmaThreads = kPmaWarps * 32;
constexpr int kPmaMaxChunks = 2;  // 2 * 32 * 8 = 512 max width
constexpr int kPmaMaxSeq = 64;

__device__ __forceinline__ float2 u32_to_f2(U32 u) noexcept {
    __nv_bfloat162 b;
    *reinterpret_cast<U32*>(&b) = u;
    return __bfloat1622float2(b);
}

__device__ __forceinline__ U32 f2_to_u32(float a, float b) noexcept {
    const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const U32*>(&h);
}

__device__ __forceinline__ float warp_sum(float v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

__device__ __forceinline__ float half_warp_sum(float v) noexcept {
    const U32 mask = ((threadIdx.x & 16U) == 0U) ? 0x0000FFFFU : 0xFFFF0000U;
    v += __shfl_xor_sync(mask, v, 8);
    v += __shfl_xor_sync(mask, v, 4);
    v += __shfl_xor_sync(mask, v, 2);
    v += __shfl_xor_sync(mask, v, 1);
    return v;
}

__device__ __forceinline__ float dot_u4_bf16(uint4 a, uint4 b) noexcept {
    const float2 a0 = u32_to_f2(a.x);
    const float2 a1 = u32_to_f2(a.y);
    const float2 a2 = u32_to_f2(a.z);
    const float2 a3 = u32_to_f2(a.w);
    const float2 b0 = u32_to_f2(b.x);
    const float2 b1 = u32_to_f2(b.y);
    const float2 b2 = u32_to_f2(b.z);
    const float2 b3 = u32_to_f2(b.w);
    return fmaf(
        a0.x,
        b0.x,
        fmaf(
            a0.y,
            b0.y,
            fmaf(
                a1.x,
                b1.x,
                fmaf(a1.y, b1.y, fmaf(a2.x, b2.x, fmaf(a2.y, b2.y, fmaf(a3.x, b3.x, a3.y * b3.y))))
            )
        )
    );
}

// 2A-256. Single-Read Bank-Conflict-Free Exact W=256 PMA-4 Backward (GH200)
//         16 lanes x 2 uint4 = 256 exact -> 0% dead lanes, 25.25 KiB SMEM -> 6+ CTAs/SM, STACK: 0!
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
constexpr int kPmaBwdW256MinBlocks = 6;
#else
constexpr int kPmaBwdW256MinBlocks = 3;
#endif

}  // namespace hydra3::v72::gh200::heads_detail
