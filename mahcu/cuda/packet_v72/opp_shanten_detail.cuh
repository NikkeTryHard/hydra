// Shared compact shanten-DP helpers for the v7.2 privileged wire kernel.
#pragma once

#include "common_detail.cuh"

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
            const u32 c1 = (a1 + b0) < (a0 + b1) ? (a1 + b0) : (a0 + b1);
            best1 = c1 < best1 ? c1 : best1;
        }
        o0 |= best0 << static_cast<u32>(s * 6);
        o1 |= best1 << static_cast<u32>(s * 6);
    }
    return ShDp32{o0, o1};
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

__device__ __forceinline__ int pow5_dev(int e) noexcept {
    int r = 1;
    for (int i = e; i < 8; ++i) {
        r *= 5;
    }
    return r;
}

__device__ __forceinline__ int opp_shanten_dev(
    const Tables& tables,
    const u8 hand[kTileTypes],
    int meld_count
) noexcept {
    int c0 = 0;
    int c1 = 0;
    int c2 = 0;
    int c3 = static_cast<int>(kSuitCodeCount);
    int pairs = 0;
    int kinds = 0;
    int opairs = 0;
    int okinds = 0;
    for (int f = 0; f < kTileTypes; ++f) {
        const int c = static_cast<int>(hand[f]);
        if (f < 9) {
            c0 += c * pow5_dev(f);
        } else if (f < 18) {
            c1 += c * pow5_dev(f - 9);
        } else if (f < 27) {
            c2 += c * pow5_dev(f - 18);
        } else {
            c3 += c * pow5_dev(f - 27 + 2);
        }
        pairs += (c >= 2) ? 1 : 0;
        kinds += (c > 0) ? 1 : 0;
        if (f == 0 || f == 8 || f == 9 || f == 17 || f == 18 || f == 26 || f >= 27) {
            opairs += (c >= 2) ? 1 : 0;
            okinds += (c > 0) ? 1 : 0;
        }
    }
    const ShDp32 d0 = unpack_dp32(__ldg(&tables.shanten[c0]));
    const ShDp32 d1 = unpack_dp32(__ldg(&tables.shanten[c1]));
    const ShDp32 d2 = unpack_dp32(__ldg(&tables.shanten[c2]));
    const ShDp32 d3 = unpack_dp32(__ldg(&tables.shanten[c3]));
    const ShDp32 m01 = merge_dp32(d0, d1);
    const ShDp32 m23 = merge_dp32(d2, d3);
    const int tsets = clamp_int(4 - meld_count, 0, 4);
    const int dn = combine_dp32(m01, m23, tsets) - 1;
    const int mk = 7 - kinds;
    const int dp = (meld_count == 0) ? (7 - pairs + (mk > 0 ? mk : 0) - 1) : 14;
    const int dor = (meld_count == 0) ? (14 - okinds - (opairs > 0 ? 1 : 0) - 1) : 14;
    const int b1 = (dn < dp) ? dn : dp;
    return (dor < b1) ? dor : b1;
}

}  // namespace mahcu::cuda_detail
