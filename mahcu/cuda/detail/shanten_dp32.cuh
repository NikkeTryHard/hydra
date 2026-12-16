// Shared header-only 6-bit packed 32-bit shanten DP helpers (STACK: 0).
//
// Five 6-bit DP costs (0..63) are packed into two scalar u32 words so callers
// (`packet_v71_shanten.cu`, `packet_v72.cu`) avoid local arrays and keep zero
// stack spills under nvcc/ptxas without requiring -rdc=true.
#pragma once

#include "mahcu/common.hpp"

namespace mahcu::cuda_detail {

struct ShDp32 {
    u32 w0;
    u32 w1;
};

__device__ __forceinline__ ShDp32 unpack_dp32(u32 packed) noexcept {
    u32 w0 = 0U;
    u32 s0 = 0U;
    u32 s1 = (packed >> 8U) & 3U;
    u32 w1 = s1;
#pragma unroll
    for (int s = 1; s <= 4; ++s) {
        s0 += (packed >> static_cast<u32>((s - 1) * 2)) & 3U;
        s1 += (packed >> static_cast<u32>((4 + s) * 2)) & 3U;
        w0 |= s0 << static_cast<u32>(s * 6);
        w1 |= s1 << static_cast<u32>(s * 6);
    }
    return ShDp32{w0, w1};
}

__device__ __forceinline__ ShDp32 merge_dp32(ShDp32 a, ShDp32 b) noexcept {
    u32 o0 = 0U;
    u32 o1 = 0U;
#pragma unroll
    for (int s = 0; s <= 4; ++s) {
        u32 best0 = 63U;
        u32 best1 = 63U;
#pragma unroll
        for (int k = 0; k <= s; ++k) {
            const u32 sa = static_cast<u32>((s - k) * 6);
            const u32 sb = static_cast<u32>(k * 6);
            const u32 a0 = (a.w0 >> sa) & 0x3FU;
            const u32 a1 = (a.w1 >> sa) & 0x3FU;
            const u32 b0 = (b.w0 >> sb) & 0x3FU;
            const u32 b1 = (b.w1 >> sb) & 0x3FU;
            const u32 c0 = a0 + b0;
            best0 = c0 < best0 ? c0 : best0;
            const u32 c1a = a1 + b0;
            const u32 c1b = a0 + b1;
            const u32 c1 = c1a < c1b ? c1a : c1b;
            best1 = c1 < best1 ? c1 : best1;
        }
        o0 |= best0 << static_cast<u32>(s * 6);
        o1 |= best1 << static_cast<u32>(s * 6);
    }
    return ShDp32{o0, o1};
}

template <int kTarget>
__device__ __forceinline__ int combine_fixed32(ShDp32 a, ShDp32 b) noexcept {
    u32 best = 63U;
#pragma unroll
    for (int k = 0; k <= kTarget; ++k) {
        const u32 sa = static_cast<u32>((kTarget - k) * 6);
        const u32 sb = static_cast<u32>(k * 6);
        const u32 a0 = (a.w0 >> sa) & 0x3FU;
        const u32 a1 = (a.w1 >> sa) & 0x3FU;
        const u32 b0 = (b.w0 >> sb) & 0x3FU;
        const u32 b1 = (b.w1 >> sb) & 0x3FU;
        const u32 c1a = a1 + b0;
        const u32 c1b = a0 + b1;
        const u32 c1 = c1a < c1b ? c1a : c1b;
        best = c1 < best ? c1 : best;
    }
    return static_cast<int>(best);
}

__device__ __forceinline__ int combine_at_t32(ShDp32 a, ShDp32 b, int t) noexcept {
    switch (t) {
        case 0:
            return combine_fixed32<0>(a, b);
        case 1:
            return combine_fixed32<1>(a, b);
        case 2:
            return combine_fixed32<2>(a, b);
        case 3:
            return combine_fixed32<3>(a, b);
        default:
            return combine_fixed32<4>(a, b);
    }
}

__device__ __forceinline__ int combine_dp32(ShDp32 a, ShDp32 b, int tsets) noexcept {
    u32 best = 63U;
    for (int k = 0; k <= tsets; ++k) {
        const u32 sa = static_cast<u32>((tsets - k) * 6);
        const u32 sb = static_cast<u32>(k * 6);
        const u32 a0 = (a.w0 >> sa) & 0x3FU;
        const u32 a1 = (a.w1 >> sa) & 0x3FU;
        const u32 b0 = (b.w0 >> sb) & 0x3FU;
        const u32 b1 = (b.w1 >> sb) & 0x3FU;
        const u32 c = (a1 + b0) < (a0 + b1) ? (a1 + b0) : (a0 + b1);
        best = c < best ? c : best;
    }
    return static_cast<int>(best);
}

}  // namespace mahcu::cuda_detail
