#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "v72/common/event_gru_detail.cuh"

namespace hydra3::v72::sm120::egru_detail {

using Sz = std::size_t;
using U32 = std::uint32_t;

inline constexpr int k3 = 3 * hydra3::v72::detail::kDim;  // 384
inline constexpr int kRecWarps = 16;
inline constexpr int kRecThreads = kRecWarps * 32;  // 512

__device__ __forceinline__ U32 pack_bf16x2_sm120(float a, float b) noexcept {
    const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const U32*>(&h);
}

__device__ __forceinline__ void mma_m16n8k16_bf16_sm120(
    float& d0,
    float& d1,
    float& d2,
    float& d3,
    U32 a0,
    U32 a1,
    U32 a2,
    U32 a3,
    U32 b0,
    U32 b1
) noexcept {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

}  // namespace hydra3::v72::sm120::egru_detail
