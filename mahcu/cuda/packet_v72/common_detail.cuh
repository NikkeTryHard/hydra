// Shared v7.2 warp geometry, bf16 packing, and stage-2B bit helpers.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "../fast_state.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/packet_v72.hpp"
#include "mahcu/river.hpp"
#include "mahcu/s3_tiebreak.hpp"
#include "mahcu/swar_hand.hpp"
#include "mahcu/tables.hpp"
#include "mahcu/token_wire_v71.hpp"
#include "mahcu/unseen_pool.hpp"
#include "mahcu/v72_wire_features_v2.hpp"

namespace mahcu::cuda_detail {

constexpr int kV72WarpsPerBlock = 8;
constexpr unsigned int kV72BlockThreads = static_cast<unsigned int>(kV72WarpsPerBlock * 32);
constexpr int kV72Stage2BWarps = 4;
constexpr unsigned int kV72Stage2BThreads = static_cast<unsigned int>(kV72Stage2BWarps * 32);
constexpr unsigned int kV72FullWarpMask = 0xFFFFFFFFU;
constexpr int kV72Stage2BIntStride = 35;  // gcd(35, 32) = 1 -> zero SMEM bank conflicts
constexpr int kV72Stage2BHandStride = 40;
constexpr int kV72Stage2BDoraStride = 36;

__device__ __forceinline__ int stage2b_clamp_i32(int v, int lo, int hi) noexcept {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

// Branchless O(1) bit-select: returns the bit index (0..63) of the `k`-th set bit in `mask`
// (0-indexed; requires 0 <= k < popcll(mask)). Compacts <=14 active faces (including Hatsu=32,
// Chun=33) into 1 single 32-lane parallel warp wave with zero 2nd-wave stragglers.
__device__ __forceinline__ int stage2b_select_bit64(u64 mask, int k) noexcept {
    int rem = k;
    int bit = 0;
    const u32 lo32 = static_cast<u32>(mask);
    int c = __popc(lo32);
    u32 m32 = lo32;
    if (rem >= c) {
        rem -= c;
        bit += 32;
        m32 = static_cast<u32>(mask >> 32U);
    }
    c = __popc(m32 & 0xFFFFU);
    if (rem >= c) {
        rem -= c;
        bit += 16;
        m32 >>= 16U;
    }
    c = __popc(m32 & 0xFFU);
    if (rem >= c) {
        rem -= c;
        bit += 8;
        m32 >>= 8U;
    }
    c = __popc(m32 & 0xFU);
    if (rem >= c) {
        rem -= c;
        bit += 4;
        m32 >>= 4U;
    }
    c = __popc(m32 & 0x3U);
    if (rem >= c) {
        rem -= c;
        bit += 2;
        m32 >>= 2U;
    }
    if (rem >= static_cast<int>(m32 & 1U)) {
        bit += 1;
    }
    return bit;
}

__device__ __forceinline__ u16 f2bf(float v) noexcept {
    return __bfloat16_as_ushort(__float2bfloat16_rn(v));
}

__device__ __forceinline__ float clamp01(float x) noexcept {
    return fminf(1.0F, fmaxf(0.0F, x));
}

__device__ __forceinline__ u32 pack2(u16 lo, u16 hi) noexcept {
    return static_cast<u32>(lo) | (static_cast<u32>(hi) << 16U);
}

}  // namespace mahcu::cuda_detail
