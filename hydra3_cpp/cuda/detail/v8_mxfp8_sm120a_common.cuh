#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "hydra3/kernels/v8_arch_dispatch.cuh"
#include "hydra3/kernels/v8_ffn_moe.cuh"

#if defined(__CUDACC__)
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#define HYDRA3_V8_SM120_HD __host__ __device__
#else
#define HYDRA3_V8_SM120_HD
#endif

namespace hydra3::kernels::v8::detail {

inline constexpr float kV8E4m3Max = 448.0f;
inline constexpr float kV8InvE4m3Max = 1.0f / 448.0f;
inline constexpr float kV8E5m2Max = 57344.0f;
inline constexpr float kV8InvE5m2Max = 1.0f / 57344.0f;
inline constexpr unsigned int kV8FullWarpMask = 0xFFFFFFFFU;

// Blackwell sm_120a MXFP8 tile geometry (all <= 99 KiB = 101,376 B CTA SMEM):
//   Config A (128x128x64): stage = 8192 (A) + 8192 (B) + 256 (SFA) + 256 (SFB) = 16,896 B
//     4-stage + 128 B mbar = 67,712 B (66.125 KiB; >=32 KiB L1 headroom)
//     5-stage + 128 B mbar = 84,608 B (82.625 KiB; 16.375 KiB headroom below 99 KiB)
//   Config B (64x128x64):  stage = 4096 (A) + 8192 (B) + 128 (SFA) + 256 (SFB) = 12,672 B
//     3-stage + 128 B mbar = 38,144 B (37.25 KiB; 2 CTAs/SM = 33.3% occ on sm_120a)
inline constexpr int kSm120TileM = 128;
inline constexpr int kSm120SmallTileM = 64;
inline constexpr int kSm120TileN = 128;
inline constexpr int kSm120TileK = 64;
inline constexpr int kSm120StageBytesA128 = kSm120TileM * kSm120TileK;
inline constexpr int kSm120StageBytesA64 = kSm120SmallTileM * kSm120TileK;
inline constexpr int kSm120StageBytesB = kSm120TileN * kSm120TileK;
inline constexpr int kSm120StageSfA128 = kSm120TileM * 2;
inline constexpr int kSm120StageSfA64 = kSm120SmallTileM * 2;
inline constexpr int kSm120StageSfB = kSm120TileN * 2;
inline constexpr int kSm120MbarPadBytes = 128;
inline constexpr int kSm120StageTotal128 =
    kSm120StageBytesA128 + kSm120StageBytesB + kSm120StageSfA128 + kSm120StageSfB;
inline constexpr int kSm120StageTotal64 =
    kSm120StageBytesA64 + kSm120StageBytesB + kSm120StageSfA64 + kSm120StageSfB;
inline constexpr int kSm120SmemBytes4s = 4 * kSm120StageTotal128 + kSm120MbarPadBytes;
inline constexpr int kSm120SmemBytes5s = 5 * kSm120StageTotal128 + kSm120MbarPadBytes;
inline constexpr int kSm120SmemBytesSmall3s = 3 * kSm120StageTotal64 + kSm120MbarPadBytes;

static_assert(kSm120SmemBytes4s == 67712);
static_assert(kSm120SmemBytes5s == 84608);
static_assert(kSm120SmemBytesSmall3s == 38144);
static_assert(kSm120SmemBytes5s <= kV8Sm120aMaxCtaSmemBytes);

// Portable IEEE-754 exact ceil-power-of-2 UE8M0 encoder clamped strictly to
// [kV8Ue8m0Min=1, kV8Ue8m0Max=253] ([2^-126, 2^+126]). Zero blocks emit 127
// (2^0 = 1.0f), NEVER 0x00 or 0xFF, guaranteeing branchless cross-arch parity.
[[nodiscard]] inline std::uint8_t ue8m0_encode_from_amax_cpu(float amax, float fp8_max) noexcept {
    if (!(amax > 0.0f) || !(fp8_max > 0.0f)) {
        return kV8Ue8m0One;
    }
    const float scaled = amax / fp8_max;
    std::uint32_t bits = 0U;
    std::memcpy(&bits, &scaled, sizeof(bits));
    const std::uint32_t exp_field = (bits >> 23U) & 0xFFU;
    if (exp_field == 0xFFU) {
        return kV8Ue8m0Max;
    }
    if (exp_field == 0U) {
        return kV8Ue8m0Min;
    }
    std::uint32_t e = exp_field;
    if ((bits & 0x007FFFFFU) != 0U) {
        ++e;
    }
    if (e < static_cast<std::uint32_t>(kV8Ue8m0Min)) {
        return kV8Ue8m0Min;
    }
    if (e > static_cast<std::uint32_t>(kV8Ue8m0Max)) {
        return kV8Ue8m0Max;
    }
    return static_cast<std::uint8_t>(e);
}

[[nodiscard]] inline float ue8m0_decode_f32_cpu(std::uint8_t e) noexcept {
    const std::uint32_t bits = static_cast<std::uint32_t>(e) << 23U;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

[[nodiscard]] inline float ue8m0_inv_decode_f32_cpu(std::uint8_t e) noexcept {
    const std::uint32_t clamped = (e < kV8Ue8m0Min) ? static_cast<std::uint32_t>(kV8Ue8m0Min)
        : (e > kV8Ue8m0Max)                         ? static_cast<std::uint32_t>(kV8Ue8m0Max)
                                                    : static_cast<std::uint32_t>(e);
    const std::uint32_t inv_bits = (254U - clamped) << 23U;
    float out = 0.0f;
    std::memcpy(&out, &inv_bits, sizeof(out));
    return out;
}

[[nodiscard]] HYDRA3_V8_SM120_HD constexpr std::uint32_t pack_ue8m0_1x128_broadcast(
    std::uint8_t e
) noexcept {
    return static_cast<std::uint32_t>(e) * 0x01010101U;
}

// CUTLASS SM120 SFALayout / SFBLayout exact lane-to-row/col bijections:
//   lane = 4*g + t (g = lane>>2 in [0..7], t = lane&3 in [0..3])
//   SFALayout: tidA = t>>1 (0..1 -> M-tile 0..1), row_in_m16 = g + (t&1)*8 -> [0..31]
//   SFBLayout: tidB = t    (0..3 -> N-tile 0..3), col_in_n8  = g           -> [0..31]
[[nodiscard]] HYDRA3_V8_SM120_HD constexpr int sfa_lane_m_row(int lane) noexcept {
    const int g = lane >> 2;
    const int t = lane & 3;
    return ((t >> 1) * 16) + ((t & 1) * 8) + g;
}

[[nodiscard]] HYDRA3_V8_SM120_HD constexpr int sfb_lane_n_col(int lane) noexcept {
    const int g = lane >> 2;
    const int t = lane & 3;
    return (t * 8) + g;
}

[[nodiscard]] HYDRA3_V8_SM120_HD constexpr int compute_swizzle_64b_chunk(
    int row,
    int chunk16
) noexcept {
    return chunk16 ^ ((row >> 1) & 3);
}

[[nodiscard]] HYDRA3_V8_SM120_HD constexpr int compute_swizzle_128b_chunk(
    int row,
    int chunk16
) noexcept {
    return chunk16 ^ (row & 7);
}

// Whole-BK=64 Split-K partitioning (NEVER slices inside a 32-element MXFP8 block).
HYDRA3_V8_SM120_HD inline void compute_splitk_bk64_range(
    int m_pad,
    int split_k,
    int split_idx,
    int& kt_start,
    int& kt_end
) noexcept {
    const int safe_split_k = (split_k > 0) ? split_k : 1;
    const int total_bk_tiles = (m_pad + kSm120TileK - 1) / kSm120TileK;
    const int tiles_per_split = (total_bk_tiles + safe_split_k - 1) / safe_split_k;
    const int start = split_idx * tiles_per_split;
    const int end = start + tiles_per_split;
    kt_start = (start < total_bk_tiles) ? start : total_bk_tiles;
    kt_end = (end < total_bk_tiles) ? end : total_bk_tiles;
}

[[nodiscard]] HYDRA3_V8_SM120_HD constexpr int compute_quant_dual_padded_rows(
    int rows,
    bool transpose_col_out,
    bool parity_1x128 = false
) noexcept {
    return ceil_align_int(rows, (transpose_col_out || parity_1x128) ? 128 : 64);
}

[[nodiscard]] HYDRA3_V8_SM120_HD constexpr std::size_t sfb_1x128_scale_index(
    int gn,
    int kt,
    int n,
    int k,
    bool is_dx
) noexcept {
    return is_dx ? (static_cast<std::size_t>(kt >> 1) * static_cast<std::size_t>(n >> 7) +
                    static_cast<std::size_t>(gn >> 7))
                 : (static_cast<std::size_t>(gn >> 7) * static_cast<std::size_t>(k >> 7) +
                    static_cast<std::size_t>(kt >> 1));
}

// 1D Persistent Group-M Swizzled Tile Scheduler (eliminates 188-SM wave stranding).
HYDRA3_V8_SM120_HD inline void compute_persistent_swizzled_tile(
    int tile_idx,
    int m_tiles,
    int n_tiles,
    int group_m,
    int& mt,
    int& nt
) noexcept {
    const int g = (group_m > 0) ? group_m : 1;
    const int tiles_per_group = g * n_tiles;
    const int group_id = tile_idx / tiles_per_group;
    const int first_m = group_id * g;
    const int rem_m = m_tiles - first_m;
    const int group_rows = (rem_m < g) ? rem_m : g;
    const int in_group = tile_idx - group_id * tiles_per_group;
    nt = in_group / group_rows;
    mt = first_m + (in_group - nt * group_rows);
}

#if defined(__CUDACC__)

__device__ __forceinline__ std::uint8_t ue8m0_from_amax_dev(float amax, float inv_fp8_max) {
    if (!(amax > 0.0f)) {
        return kV8Ue8m0One;
    }
    const float scaled = amax * inv_fp8_max;
#if HYDRA3_V8_SM120A
    std::uint16_t packed = 0U;
    asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %1;\n" : "=h"(packed) : "f"(scaled));
    const std::uint32_t e = static_cast<std::uint32_t>(packed & 0xFFU);
    if (e < static_cast<std::uint32_t>(kV8Ue8m0Min)) {
        return kV8Ue8m0Min;
    }
    if (e > static_cast<std::uint32_t>(kV8Ue8m0Max)) {
        return kV8Ue8m0Max;
    }
    return static_cast<std::uint8_t>(e);
#else
    const std::uint32_t bits = __float_as_uint(scaled);
    const std::uint32_t exp_field = (bits >> 23U) & 0xFFU;
    if (exp_field == 0xFFU) {
        return kV8Ue8m0Max;
    }
    if (exp_field == 0U) {
        return kV8Ue8m0Min;
    }
    std::uint32_t e = exp_field + (((bits & 0x007FFFFFU) != 0U) ? 1U : 0U);
    if (e < static_cast<std::uint32_t>(kV8Ue8m0Min)) {
        return kV8Ue8m0Min;
    }
    if (e > static_cast<std::uint32_t>(kV8Ue8m0Max)) {
        return kV8Ue8m0Max;
    }
    return static_cast<std::uint8_t>(e);
#endif
}

__device__ __forceinline__ float ue8m0_inv_decode_f32_dev(std::uint8_t e) {
    const std::uint32_t inv_bits = (254U - static_cast<std::uint32_t>(e)) << 23U;
    return __uint_as_float(inv_bits);
}

__device__ __forceinline__ std::uint16_t f32x2_to_e4m3x2_dev(float a, float b) {
    std::uint16_t out = 0U;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(out) : "f"(a), "f"(b));
    return out;
}

__device__ __forceinline__ std::uint16_t f32x2_to_e5m2x2_dev(float a, float b) {
    std::uint16_t out = 0U;
    asm("cvt.rn.satfinite.e5m2x2.f32 %0, %2, %1;\n" : "=h"(out) : "f"(a), "f"(b));
    return out;
}

template <V8Fp8ElemType kElem>
__device__ __forceinline__ std::uint16_t pack_fp8x2_dev(float a, float b) {
    if constexpr (kElem == V8Fp8ElemType::E4M3) {
        return f32x2_to_e4m3x2_dev(a, b);
    } else {
        return f32x2_to_e5m2x2_dev(a, b);
    }
}

template <V8Fp8ElemType kElem>
__device__ __forceinline__ std::uint8_t pack_fp8x1_dev(float a) {
    return static_cast<std::uint8_t>(pack_fp8x2_dev<kElem>(a, 0.0f) & 0xFFU);
}

template <V8Fp8ElemType kElem>
__device__ __forceinline__ void store_fp8x8_dev(
    std::uint8_t* dst,
    float inv_scale,
    const float v[8]
) {
    const std::uint16_t p0 = pack_fp8x2_dev<kElem>(v[0] * inv_scale, v[1] * inv_scale);
    const std::uint16_t p1 = pack_fp8x2_dev<kElem>(v[2] * inv_scale, v[3] * inv_scale);
    const std::uint16_t p2 = pack_fp8x2_dev<kElem>(v[4] * inv_scale, v[5] * inv_scale);
    const std::uint16_t p3 = pack_fp8x2_dev<kElem>(v[6] * inv_scale, v[7] * inv_scale);
    const auto lo = static_cast<std::uint32_t>(p0) | (static_cast<std::uint32_t>(p1) << 16U);
    const auto hi = static_cast<std::uint32_t>(p2) | (static_cast<std::uint32_t>(p3) << 16U);
    *reinterpret_cast<uint2*>(dst) = make_uint2(lo, hi);
}

template <V8Fp8ElemType kElem>
__device__ __forceinline__ void store_fp8x4_dev(
    std::uint8_t* dst,
    float inv_scale,
    const float f[4]
) {
    const std::uint16_t p0 = pack_fp8x2_dev<kElem>(f[0] * inv_scale, f[1] * inv_scale);
    const std::uint16_t p1 = pack_fp8x2_dev<kElem>(f[2] * inv_scale, f[3] * inv_scale);
    *reinterpret_cast<std::uint32_t*>(dst) =
        static_cast<std::uint32_t>(p0) | (static_cast<std::uint32_t>(p1) << 16U);
}

__device__ __forceinline__ void load_bf16x4_floats(const __nv_bfloat16* ptr, float out[4]) {
    const uint2 raw = *reinterpret_cast<const uint2*>(ptr);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    out[0] = f0.x;
    out[1] = f0.y;
    out[2] = f1.x;
    out[3] = f1.y;
}

__device__ __forceinline__ void load_bf16x8_floats(const __nv_bfloat16* ptr, float out[8]) {
    const uint4 raw = *reinterpret_cast<const uint4*>(ptr);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
    out[0] = f0.x;
    out[1] = f0.y;
    out[2] = f1.x;
    out[3] = f1.y;
    out[4] = f2.x;
    out[5] = f2.y;
    out[6] = f3.x;
    out[7] = f3.y;
}

__device__ __forceinline__ void store_bf16x8_floats(__nv_bfloat16* ptr, const float v[8]) {
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(v[0], v[1]);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(v[2], v[3]);
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(v[4], v[5]);
    const __nv_bfloat162 b3 = __floats2bfloat162_rn(v[6], v[7]);
    uint4 raw{};
    raw.x = *reinterpret_cast<const unsigned int*>(&b0);
    raw.y = *reinterpret_cast<const unsigned int*>(&b1);
    raw.z = *reinterpret_cast<const unsigned int*>(&b2);
    raw.w = *reinterpret_cast<const unsigned int*>(&b3);
    *reinterpret_cast<uint4*>(ptr) = raw;
}

__device__ __forceinline__ float fast_sigmoid_f32_dev(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kV8FullWarpMask, v, off);
    }
    return v;
}

__device__ __forceinline__ float quad_max_f32(float v) {
    v = fmaxf(v, __shfl_xor_sync(kV8FullWarpMask, v, 1));
    v = fmaxf(v, __shfl_xor_sync(kV8FullWarpMask, v, 2));
    return v;
}

__device__ __forceinline__ float halfwarp_max_f32(float v) {
    v = fmaxf(v, __shfl_xor_sync(kV8FullWarpMask, v, 1));
    v = fmaxf(v, __shfl_xor_sync(kV8FullWarpMask, v, 2));
    v = fmaxf(v, __shfl_xor_sync(kV8FullWarpMask, v, 4));
    v = fmaxf(v, __shfl_xor_sync(kV8FullWarpMask, v, 8));
    return v;
}

template <V8Fp8ElemType kElem, int kScaleBlk>
__device__ __forceinline__ void quant_row_vec8_dev(
    const __nv_bfloat16* __restrict__ src,
    std::uint8_t* __restrict__ dst_fp8,
    std::uint8_t* __restrict__ dst_ue8m0,
    int rows,
    int cols
) {
    constexpr float kInvMax = (kElem == V8Fp8ElemType::E4M3) ? kV8InvE4m3Max : kV8InvE5m2Max;
    const int vecs_per_row = cols >> 3;
    const std::size_t total_vecs =
        static_cast<std::size_t>(rows) * static_cast<std::size_t>(vecs_per_row);
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * 256U + static_cast<std::size_t>(threadIdx.x);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const bool valid = (idx < total_vecs);
    float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float local_max = 0.0f;
    int row = 0;
    int col = 0;
    if (valid) {
        row = static_cast<int>(idx / static_cast<std::size_t>(vecs_per_row));
        col = static_cast<int>(
                  idx - static_cast<std::size_t>(row) * static_cast<std::size_t>(vecs_per_row)
              ) *
            8;
        load_bf16x8_floats(
            src + static_cast<std::size_t>(row) * static_cast<std::size_t>(cols) +
                static_cast<std::size_t>(col),
            v
        );
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            local_max = fmaxf(local_max, fabsf(v[i]));
        }
    }
    const float blk_max = (kScaleBlk == 32) ? quad_max_f32(local_max) : halfwarp_max_f32(local_max);
    const std::uint8_t ue8m0 = ue8m0_from_amax_dev(blk_max, kInvMax);
    const float inv_s = ue8m0_inv_decode_f32_dev(ue8m0);
    if (valid) {
        const std::size_t off = static_cast<std::size_t>(row) * static_cast<std::size_t>(cols) +
            static_cast<std::size_t>(col);
        store_fp8x8_dev<kElem>(dst_fp8 + off, inv_s, v);
        const bool is_ldr = (kScaleBlk == 32) ? ((lane & 3) == 0) : ((lane & 15) == 0);
        if (is_ldr) {
            const int nb = cols / kScaleBlk;
            dst_ue8m0
                [static_cast<std::size_t>(row) * static_cast<std::size_t>(nb) +
                 static_cast<std::size_t>(col / kScaleBlk)] = ue8m0;
        }
    }
}

template <V8Fp8ElemType kElem, int kRowBlk>
__device__ __forceinline__ void emit_dual_row_fp8_x4_dev(
    const QuantDualViews& v,
    const float f[4],
    int rg,
    int rows,
    int cols,
    int col_idx,
    int lane
) {
    if (v.row_fp8 == nullptr) {
        return;
    }
    constexpr float kInvMax = (kElem == V8Fp8ElemType::E4M3) ? kV8InvE4m3Max : kV8InvE5m2Max;
    float rmax = fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3])));
    rmax = fmaxf(rmax, __shfl_xor_sync(kV8FullWarpMask, rmax, 1));
    rmax = fmaxf(rmax, __shfl_xor_sync(kV8FullWarpMask, rmax, 2));
    rmax = fmaxf(rmax, __shfl_xor_sync(kV8FullWarpMask, rmax, 4));
    if constexpr (kRowBlk == 128) {
        rmax = fmaxf(rmax, __shfl_xor_sync(kV8FullWarpMask, rmax, 8));
        rmax = fmaxf(rmax, __shfl_xor_sync(kV8FullWarpMask, rmax, 16));
    }
    const std::uint8_t ue = ue8m0_from_amax_dev(rmax, kInvMax);
    const float inv_s = ue8m0_inv_decode_f32_dev(ue);
    if (rg < rows) {
        const std::size_t off = static_cast<std::size_t>(rg) * static_cast<std::size_t>(cols) +
            static_cast<std::size_t>(col_idx);
        store_fp8x4_dev<kElem>(v.row_fp8 + off, inv_s, f);
        const bool is_ldr = (kRowBlk == 32) ? ((lane & 7) == 0) : (lane == 0);
        if (is_ldr && v.row_sf != nullptr) {
            const int nb = cols / kRowBlk;
            v.row_sf
                [static_cast<std::size_t>(rg) * static_cast<std::size_t>(nb) +
                 static_cast<std::size_t>(col_idx / kRowBlk)] = ue;
        }
    }
}

__device__ __forceinline__ void transpose_fp8_128x128_cta_dev(
    const std::uint8_t* __restrict__ w_nk,
    std::uint8_t* __restrict__ wt_kn,
    int n,
    int k
) {
    __shared__ alignas(16) std::uint8_t s_tile[128][136];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_base = static_cast<int>(blockIdx.x) * 128;
    const int k_base = static_cast<int>(blockIdx.y) * 128;

    for (int i = 0; i < 16; ++i) {
        const int nl = warp * 16 + i;
        const int kl = lane * 4;
        *reinterpret_cast<std::uint32_t*>(&s_tile[nl][kl]) =
            *reinterpret_cast<const std::uint32_t*>(
                w_nk + static_cast<std::size_t>(n_base + nl) * static_cast<std::size_t>(k) +
                static_cast<std::size_t>(k_base + kl)
            );
    }
    __syncthreads();

    for (int i = 0; i < 16; ++i) {
        const int kl = warp * 16 + i;
        const int nl = lane * 4;
        const std::uint32_t packed = static_cast<std::uint32_t>(s_tile[nl + 0][kl]) |
            (static_cast<std::uint32_t>(s_tile[nl + 1][kl]) << 8U) |
            (static_cast<std::uint32_t>(s_tile[nl + 2][kl]) << 16U) |
            (static_cast<std::uint32_t>(s_tile[nl + 3][kl]) << 24U);
        *reinterpret_cast<std::uint32_t*>(
            wt_kn + static_cast<std::size_t>(k_base + kl) * static_cast<std::size_t>(n) +
            static_cast<std::size_t>(n_base + nl)
        ) = packed;
    }
}

__device__ __forceinline__ void pdl_wait_dev() {
#if HYDRA3_V8_HAS_PDL
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch_dependents_dev() {
#if HYDRA3_V8_HAS_PDL
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

#if HYDRA3_V8_SM120A

__device__ __forceinline__ bool elect_one_sync_cta() {
    std::uint32_t elected = 0U;
    asm volatile(
        "{\n\t"
        ".reg .pred p_out;\n\t"
        "elect.sync _|p_out, 0xFFFFFFFF;\n\t"
        "selp.b32 %0, 1, 0, p_out;\n\t"
        "}\n"
        : "=r"(elected)
    );
    return elected != 0U;
}

__device__ __forceinline__ void mbarrier_init_cta(std::uint32_t mbar_smem, std::uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                 :
                 : "r"(mbar_smem), "r"(count)
                 : "memory");
}

__device__ __forceinline__ void mbarrier_inval_cta(std::uint32_t mbar_smem) {
    asm volatile("mbarrier.inval.shared::cta.b64 [%0];\n" : : "r"(mbar_smem) : "memory");
}

__device__ __forceinline__ void mbarrier_arrive_expect_tx_cta(
    std::uint32_t mbar_smem,
    std::uint32_t tx_bytes
) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
                 :
                 : "r"(mbar_smem), "r"(tx_bytes)
                 : "memory");
}

__device__ __forceinline__ void mbarrier_wait_parity_cta(
    std::uint32_t mbar_smem,
    std::uint32_t phase
) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "V8_WAIT_%=:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t"
        "@!p bra V8_WAIT_%=;\n\t"
        "}\n"
        :
        : "r"(mbar_smem), "r"(phase)
        : "memory"
    );
}

__device__ __forceinline__ void fence_proxy_async_cta() {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}

__device__ __forceinline__ void prefetch_tensormap_cta(const CUtensorMap* desc) {
    asm volatile("prefetch.tensormap [%0];\n" : : "l"(desc) : "memory");
}

__device__ __forceinline__ void tma_load_2d_cta(
    std::uint32_t smem_dst,
    const CUtensorMap* tensor_map,
    std::int32_t coord0,
    std::int32_t coord1,
    std::uint32_t mbar_smem
) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];\n"
        :
        : "r"(smem_dst), "l"(tensor_map), "r"(coord0), "r"(coord1), "r"(mbar_smem)
        : "memory"
    );
}

__device__ __forceinline__ void ldmatrix_x4_cta(
    std::uint32_t& r0,
    std::uint32_t& r1,
    std::uint32_t& r2,
    std::uint32_t& r3,
    std::uint32_t smem_addr
) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared::cta.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(smem_addr));
}

__device__ __forceinline__ void ldmatrix_m16n16_x2_trans_b8_cta(
    std::uint32_t& r0,
    std::uint32_t& r1,
    std::uint32_t& r2,
    std::uint32_t& r3,
    std::uint32_t smem_addr
) {
    asm volatile("ldmatrix.sync.aligned.m16n16.x2.trans.shared::cta.b8 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(smem_addr));
}

__device__ __forceinline__ void stmatrix_x4_cta(
    std::uint32_t smem_addr,
    std::uint32_t r0,
    std::uint32_t r1,
    std::uint32_t r2,
    std::uint32_t r3
) {
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1, %2, %3, %4};\n"
                 :
                 : "r"(smem_addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
                 : "memory");
}

__device__ __forceinline__ void red_global_add_v2_f32_dev(float* ptr, float x, float y) {
    asm volatile("red.global.v2.f32.add [%0], {%1, %2};\n" : : "l"(ptr), "f"(x), "f"(y) : "memory");
}

template <V8Fp8ElemType kA, V8Fp8ElemType kB, int kBidA, int kTidA, int kBidB, int kTidB>
__device__ __forceinline__ void mma_mxfp8_m16n8k32(
    float& d0,
    float& d1,
    float& d2,
    float& d3,
    std::uint32_t a0,
    std::uint32_t a1,
    std::uint32_t a2,
    std::uint32_t a3,
    std::uint32_t b0,
    std::uint32_t b1,
    std::uint32_t sfa,
    std::uint32_t sfb
) {
    static_assert(kBidA >= 0 && kBidA <= 3 && kTidA >= 0 && kTidA <= 1);
    static_assert(kBidB >= 0 && kBidB <= 3 && kTidB >= 0 && kTidB <= 3);
    constexpr std::uint16_t kBA = static_cast<std::uint16_t>(kBidA);
    constexpr std::uint16_t kTA = static_cast<std::uint16_t>(kTidA);
    constexpr std::uint16_t kBB = static_cast<std::uint16_t>(kBidB);
    constexpr std::uint16_t kTB = static_cast<std::uint16_t>(kTidB);
    if constexpr (kA == V8Fp8ElemType::E4M3 && kB == V8Fp8ElemType::E4M3) {
        asm volatile(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col."
            "f32.e4m3.e4m3.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
            "{%10}, {%11, %12}, {%13}, {%14, %15};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0),
              "r"(a1),
              "r"(a2),
              "r"(a3),
              "r"(b0),
              "r"(b1),
              "r"(sfa),
              "h"(kBA),
              "h"(kTA),
              "r"(sfb),
              "h"(kBB),
              "h"(kTB)
        );
    } else if constexpr (kA == V8Fp8ElemType::E5M2 && kB == V8Fp8ElemType::E4M3) {
        asm volatile(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col."
            "f32.e5m2.e4m3.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
            "{%10}, {%11, %12}, {%13}, {%14, %15};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0),
              "r"(a1),
              "r"(a2),
              "r"(a3),
              "r"(b0),
              "r"(b1),
              "r"(sfa),
              "h"(kBA),
              "h"(kTA),
              "r"(sfb),
              "h"(kBB),
              "h"(kTB)
        );
    } else {
        asm volatile(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col."
            "f32.e4m3.e5m2.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
            "{%10}, {%11, %12}, {%13}, {%14, %15};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0),
              "r"(a1),
              "r"(a2),
              "r"(a3),
              "r"(b0),
              "r"(b1),
              "r"(sfa),
              "h"(kBA),
              "h"(kTA),
              "r"(sfb),
              "h"(kBB),
              "h"(kTB)
        );
    }
}

#endif  // HYDRA3_V8_SM120A

inline bool sm120a_stream_is_capturing(cudaStream_t stream) noexcept {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(stream, &status) == cudaSuccess &&
        status != cudaStreamCaptureStatusNone;
}

inline bool encode_tma_2d_u8_sm120a(
    CUtensorMap& map,
    const void* gmem_ptr,
    std::uint64_t dim_inner,
    std::uint64_t dim_outer,
    std::uint32_t box_inner,
    std::uint32_t box_outer,
    CUtensorMapSwizzle swizzle
) noexcept {
    if ((reinterpret_cast<std::uintptr_t>(gmem_ptr) & 15U) != 0U || (dim_inner & 15U) != 0U ||
        dim_inner == 0U || dim_outer == 0U) {
        return false;
    }
    const cuuint64_t global_dims[2] = {dim_inner, dim_outer};
    const cuuint64_t global_strides[1] = {dim_inner};
    const cuuint32_t box_dims[2] = {box_inner, box_outer};
    const cuuint32_t elem_strides[2] = {1U, 1U};
    return cuTensorMapEncodeTiled(
               &map,
               CU_TENSOR_MAP_DATA_TYPE_UINT8,
               2U,
               const_cast<void*>(gmem_ptr),
               global_dims,
               global_strides,
               box_dims,
               elem_strides,
               CU_TENSOR_MAP_INTERLEAVE_NONE,
               swizzle,
               CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
           ) == CUDA_SUCCESS;
}

#endif  // defined(__CUDACC__)

}  // namespace hydra3::kernels::v8::detail
