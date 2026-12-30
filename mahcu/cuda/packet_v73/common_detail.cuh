// Shared v7.3 geometry, bf16 helpers, and history loading helpers.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "../detail/shanten_dp32.cuh"
#include "../fast_state.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/packet_v72.hpp"
#include "mahcu/packet_v73.hpp"
#include "mahcu/river.hpp"
#include "mahcu/s3_tiebreak.hpp"
#include "mahcu/swar_hand.hpp"
#include "mahcu/token_wire_v71.hpp"
#include "mahcu/unseen_pool.hpp"
#include "mahcu/v72_wire_features_v2.hpp"
#include "mahcu/v73_wire_features.hpp"

namespace mahcu::cuda_detail {

constexpr int kV73LightWarps = 8;
constexpr unsigned int kV73LightThreads = static_cast<unsigned int>(kV73LightWarps * 32);
constexpr int kV73HeavyWarps = 4;
constexpr unsigned int kV73HeavyThreads = static_cast<unsigned int>(kV73HeavyWarps * 32);
constexpr unsigned int kFullWarpMask = 0xFFFFFFFFU;

constexpr int kV73TokExtFloats = kTokenCountV72 * kV73TokExtCols;  // 39 * 16 = 624
constexpr int kV73TokExtU4 = kV73TokExtFloats / 8;  // 78
constexpr u16 kBf16Half = 0x3F00U;  // exact 0.5F in BF16

__device__ __forceinline__ u16 f2bf(float v) noexcept {
    return __bfloat16_as_ushort(__float2bfloat16_rn(v));
}

__device__ __forceinline__ float clamp01(float x) noexcept {
    return fminf(1.0F, fmaxf(0.0F, x));
}

__device__ __forceinline__ float clampf_v73(float x, float lo, float hi) noexcept {
    return fminf(hi, fmaxf(lo, x));
}

__device__ __forceinline__ u32 pack2(u16 lo, u16 hi) noexcept {
    return static_cast<u32>(lo) | (static_cast<u32>(hi) << 16U);
}

__device__ __forceinline__ int min_i32_dev(int a, int b) noexcept {
    return (a < b) ? a : b;
}

__device__ __forceinline__ int max_i32_dev(int a, int b) noexcept {
    return (a > b) ? a : b;
}

__device__ __forceinline__ int pow5_dev(int e) noexcept {
    int r = 1;
    for (int i = e; i < 8; ++i) {
        r *= 5;
    }
    return r;
}

__device__ __forceinline__ int complement_pair_idx_v73(int g0, int g1) noexcept {
    const int a = (g0 < g1) ? g0 : g1;
    const int b = (g0 < g1) ? g1 : g0;
    const int p = (a == 0) ? (b - 1) : ((a == 1) ? (b + 1) : 5);
    return 5 - p;
}

__device__ __forceinline__ int opp_shanten_v73_dev(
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
        if (is_orphan_tile(f)) {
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

__device__ __forceinline__ float snap_tile_danger_bf16(u16 bf_bits) noexcept {
    const float v = v72_detail::bf16_bits_to_float(bf_bits);
    if (v > 0.10F && v < 0.20F) {
        return 0.15F;
    }
    return v;
}

__device__ __forceinline__ float d4_norm(int dist) noexcept {
    return clamp01(static_cast<float>(4 - dist) * 0.25F);
}

__device__ __forceinline__ float d6_norm(u8 dist) noexcept {
    return clamp01(__fdiv_rn(static_cast<float>(6 - static_cast<int>(dist)), 6.0F));
}

template <bool kFromFast>
__device__ __forceinline__ void load_hist_entry_v73(
    const fast::DeviceBatch& batch,
    const State* states,
    int game,
    int stp,
    int& a_out,
    int& act_out,
    int& tg_out
) noexcept {
    if constexpr (kFromFast) {
        (void)states;
        const u16 w = batch.history[fast::aosoa_idx(game, kActionHistoryLength, stp)];
        a_out = static_cast<int>((w >> 9U) & 3U);
        act_out = static_cast<int>(w & 0x7FU);
        tg_out = static_cast<int>((w >> 7U) & 3U) - 1;
    } else {
        (void)batch;
        const State& st = states[game];
        a_out = static_cast<int>(st.round.action_history[0][stp]);
        act_out = static_cast<int>(st.round.action_history[1][stp]) & 0x7F;
        tg_out = static_cast<int>(st.round.action_history[2][stp]);
    }
}

struct ShTmpV73 {
    u32 s_minus[kTileTypes];
    u32 s_plus[kTileTypes];
    ShDp32 pair_dp[6];
    ShDp32 other_dp[4];
    ShDp32 d_other_dp[3];
    int base_code[4];
    u32 packed_sh[4];
    u8 hand34[kTileTypes];
};

}  // namespace mahcu::cuda_detail
