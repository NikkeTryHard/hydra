#pragma once

// Lossless bit-exact packing of one 39 x 48 BF16 MahJax actor token block
// (1,872 u16 = 3,744 B = 234 uint4) into 816 B (51 uint4, 4.59x compression).
//
// Both pack and unpack stage through 4,560 B of block-local shared memory so
// all global loads/stores are 100% 16-byte coalesced and tile-copy bitpacking
// runs without warp divergence.
//
// 16-byte-aligned 816 B layout:
//   [  0..543] copy_records : 34 x 4 x u32 (bit 0 present, 1..3 origin, 4..6 owner,
//                7..9 source, 10 red, 11 drawn, 12..15 kind, 16..23 exp, 24..31 call)
//   [544..623] tile_hdr     : 34 u16 + 4 seat20 u16 + 2 zero-pad u16 (0..2 hand_count,
//                3 own_red, 4 is_drawn_face, 5 drawn_red, 6..8 pub_cnt, 9 pub_red,
//                10..14 dora[0..4], 15 riichi_tile_present; [34..37] seat[0..3][20])
//   [624..783] tail_lo      : rows 34..38 cols 0..15 raw BF16 (10 uint4)
//   [784..815] seat_hi      : rows 34..37 cols 16..19 raw BF16 (4 uint2)

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace hydra3::kernels::detail {

inline constexpr std::size_t kUnpackedTokenCols = 48U;
inline constexpr std::size_t kUnpackedTokenElems = 39U * kUnpackedTokenCols;
inline constexpr std::size_t kUnpackedTokenUint4s = (kUnpackedTokenElems * 2U) / sizeof(uint4);

inline constexpr std::size_t kPackedCopyRecordsOffset = 0U;
inline constexpr std::size_t kPackedTileHdrOffset = 544U;
inline constexpr std::size_t kPackedTailLoOffset = 624U;
inline constexpr std::size_t kPackedSeatHiOffset = 784U;
inline constexpr std::size_t kPackedTokenBytes = 816U;
inline constexpr std::size_t kPackedTokenUint4s = kPackedTokenBytes / sizeof(uint4);

static_assert(kPackedTileHdrOffset == 34U * 4U * sizeof(std::uint32_t));
static_assert(kPackedTailLoOffset == kPackedTileHdrOffset + 40U * sizeof(std::uint16_t));
static_assert(kPackedSeatHiOffset == kPackedTailLoOffset + 10U * sizeof(uint4));
static_assert(kPackedTokenBytes == kPackedSeatHiOffset + 4U * sizeof(uint2));
static_assert(
    kPackedTokenBytes % 16U == 0U && kPackedTokenUint4s == 51U && kUnpackedTokenUint4s == 234U
);

namespace token_pack_impl {

inline constexpr float kHistScale = 201.0f;
inline constexpr float kInv201 = 1.0f / 201.0f;
inline constexpr std::uint16_t kBf16Zero = 0x0000U;
inline constexpr std::uint16_t kBf16One = 0x3F80U;

__device__ __forceinline__ std::uint32_t rd_bit(std::uint16_t bits) {
    return (static_cast<std::uint32_t>(bits) & 0x7FFFU) != 0U ? 1U : 0U;
}

// Fast exact decode of non-negative BF16 small integers in [0..15] without float math.
__device__ __forceinline__ std::uint32_t rd_small_int(std::uint16_t bits, std::uint32_t max_val) {
    const std::uint32_t exp = (static_cast<std::uint32_t>(bits) >> 7U) & 0xFFU;
    if (exp < 127U) {
        return 0U;
    }
    if (exp > 134U) {
        return max_val;
    }
    const std::uint32_t shift = 134U - exp;
    const std::uint32_t val = ((static_cast<std::uint32_t>(bits) & 0x7FU) | 0x80U) >> shift;
    return val > max_val ? max_val : val;
}

__device__ __forceinline__ std::uint32_t rd_hist(std::uint16_t bits) {
    if ((static_cast<std::uint32_t>(bits) & 0x7FFFU) == 0U) {
        return 0U;
    }
    const int v = __float2int_rn(__bfloat162float(__ushort_as_bfloat16(bits)) * kHistScale);
    return static_cast<std::uint32_t>(v < 0 ? 0 : (v > 255 ? 255 : v));
}

__device__ __forceinline__ std::uint16_t b1(std::uint32_t bit) {
    return bit != 0U ? kBf16One : kBf16Zero;
}

// Exact BF16 bit pattern for integer val in [0..15] with zero FP conversions.
__device__ __forceinline__ std::uint16_t u4(std::uint32_t val) {
    static constexpr std::uint16_t kLut[16] = {
        0x0000U,
        0x3F80U,
        0x4000U,
        0x4040U,
        0x4080U,
        0x40A0U,
        0x40C0U,
        0x40E0U,
        0x4100U,
        0x4110U,
        0x4120U,
        0x4130U,
        0x4140U,
        0x4150U,
        0x4160U,
        0x4170U
    };
    return kLut[val & 15U];
}

__device__ __forceinline__ std::uint16_t h8(std::uint32_t k) {
    return k > 0U ? __bfloat16_as_ushort(__float2bfloat16_rn(static_cast<float>(k) * kInv201))
                  : kBf16Zero;
}

__device__ __forceinline__ std::uint32_t pack_copy_record(const std::uint16_t* r) {
    return rd_bit(r[0]) | (rd_small_int(r[1], 7U) << 1U) | (rd_small_int(r[2], 7U) << 4U) |
        (rd_small_int(r[3], 7U) << 7U) | (rd_bit(r[6]) << 10U) | (rd_bit(r[7]) << 11U) |
        (rd_small_int(r[8], 15U) << 12U) | (rd_hist(r[4]) << 16U) | (rd_hist(r[5]) << 24U);
}

__device__ __forceinline__ std::uint16_t pack_tile_hdr(const std::uint16_t* r) {
    const std::uint32_t h = rd_small_int(r[0], 7U) | (rd_bit(r[1]) << 3U) | (rd_bit(r[2]) << 4U) |
        (rd_bit(r[3]) << 5U) | (rd_small_int(r[4], 7U) << 6U) | (rd_bit(r[5]) << 9U) |
        (rd_bit(r[6]) << 10U) | (rd_bit(r[7]) << 11U) | (rd_bit(r[8]) << 12U) |
        (rd_bit(r[9]) << 13U) | (rd_bit(r[10]) << 14U) | (rd_bit(r[47]) << 15U);
    return static_cast<std::uint16_t>(h);
}

}  // namespace token_pack_impl

// CTA-cooperative lossless pack: 39 x 48 BF16 -> 816 B (both 16-byte aligned).
// Must be entered uniformly by all threads in the CTA.
__device__ __forceinline__ void pack_token_block_bf16_to_816b(
    const std::uint16_t* __restrict__ src_bf16_1872,
    std::uint8_t* __restrict__ dst_816b
) {
    __shared__ alignas(16) std::uint16_t s_tok[kUnpackedTokenElems];
    __shared__ alignas(16) std::uint8_t s_pack[kPackedTokenBytes];

    const auto* src_q = reinterpret_cast<const uint4*>(src_bf16_1872);
    auto* s_tok_q = reinterpret_cast<uint4*>(s_tok);
    for (std::uint32_t t = threadIdx.x; t < kUnpackedTokenUint4s; t += blockDim.x) {
        s_tok_q[t] = src_q[t];
    }
    __syncthreads();

    for (std::uint32_t t = threadIdx.x; t < 190U; t += blockDim.x) {
        if (t < 136U) {
            const std::size_t off = static_cast<std::size_t>(t >> 2U) * 48U + 11U +
                static_cast<std::size_t>(t & 3U) * 9U;
            reinterpret_cast<std::uint32_t*>(s_pack + kPackedCopyRecordsOffset)[t] =
                token_pack_impl::pack_copy_record(s_tok + off);
        } else if (t < 176U) {
            const std::uint32_t h = t - 136U;
            std::uint16_t val = 0U;
            if (h < 34U) {
                val = token_pack_impl::pack_tile_hdr(s_tok + static_cast<std::size_t>(h) * 48U);
            } else if (h < 38U) {
                val = s_tok[(34U + static_cast<std::size_t>(h - 34U)) * 48U + 20U];
            }
            reinterpret_cast<std::uint16_t*>(s_pack + kPackedTileHdrOffset)[h] = val;
        } else if (t < 186U) {
            const std::uint32_t i = t - 176U;
            const auto* rq = reinterpret_cast<const uint4*>(
                s_tok + (34U + static_cast<std::size_t>(i >> 1U)) * 48U
            );
            reinterpret_cast<uint4*>(s_pack + kPackedTailLoOffset)[i] = rq[i & 1U];
        } else {
            const std::size_t s = static_cast<std::size_t>(t - 186U);
            const auto* hi = reinterpret_cast<const uint2*>(s_tok + (34U + s) * 48U + 16U);
            reinterpret_cast<uint2*>(s_pack + kPackedSeatHiOffset)[s] = *hi;
        }
    }
    __syncthreads();

    const auto* s_pack_q = reinterpret_cast<const uint4*>(s_pack);
    auto* dst_q = reinterpret_cast<uint4*>(dst_816b);
    for (std::uint32_t t = threadIdx.x; t < kPackedTokenUint4s; t += blockDim.x) {
        dst_q[t] = s_pack_q[t];
    }
}

// CTA-cooperative lossless unpack: 816 B -> 39 x 48 BF16 (both 16-byte aligned).
// Must be entered uniformly by all threads in the CTA.
__device__ __forceinline__ void unpack_token_block_816b_to_bf16(
    const std::uint8_t* __restrict__ src_816b,
    std::uint16_t* __restrict__ dst_bf16_1872
) {
    using token_pack_impl::b1;
    using token_pack_impl::h8;
    using token_pack_impl::kBf16Zero;
    using token_pack_impl::u4;

    __shared__ alignas(16) std::uint8_t s_pack[kPackedTokenBytes];
    __shared__ alignas(16) std::uint16_t s_tok[kUnpackedTokenElems];

    const auto* src_q = reinterpret_cast<const uint4*>(src_816b);
    auto* s_pack_q = reinterpret_cast<uint4*>(s_pack);
    for (std::uint32_t t = threadIdx.x; t < kPackedTokenUint4s; t += blockDim.x) {
        s_pack_q[t] = src_q[t];
    }
    __syncthreads();

    auto* s_tok_q = reinterpret_cast<uint4*>(s_tok);
    for (std::uint32_t t = threadIdx.x; t < 200U; t += blockDim.x) {
        if (t < 136U) {
            const std::uint32_t w =
                reinterpret_cast<const std::uint32_t*>(s_pack + kPackedCopyRecordsOffset)[t];
            std::uint16_t* dst = s_tok + static_cast<std::size_t>(t >> 2U) * 48U + 11U +
                static_cast<std::size_t>(t & 3U) * 9U;
            dst[0] = b1(w & 1U);
            dst[1] = u4((w >> 1U) & 7U);
            dst[2] = u4((w >> 4U) & 7U);
            dst[3] = u4((w >> 7U) & 7U);
            dst[4] = h8((w >> 16U) & 0xFFU);
            dst[5] = h8((w >> 24U) & 0xFFU);
            dst[6] = b1((w >> 10U) & 1U);
            dst[7] = b1((w >> 11U) & 1U);
            dst[8] = u4((w >> 12U) & 0xFU);
        } else if (t < 170U) {
            const std::uint32_t row = t - 136U;
            const std::uint32_t h = static_cast<std::uint32_t>(
                reinterpret_cast<const std::uint16_t*>(s_pack + kPackedTileHdrOffset)[row]
            );
            std::uint16_t* dst = s_tok + static_cast<std::size_t>(row) * 48U;
            dst[0] = u4(h & 7U);
            dst[1] = b1((h >> 3U) & 1U);
            dst[2] = b1((h >> 4U) & 1U);
            dst[3] = b1((h >> 5U) & 1U);
            dst[4] = u4((h >> 6U) & 7U);
            dst[5] = b1((h >> 9U) & 1U);
            dst[6] = b1((h >> 10U) & 1U);
            dst[7] = b1((h >> 11U) & 1U);
            dst[8] = b1((h >> 12U) & 1U);
            dst[9] = b1((h >> 13U) & 1U);
            dst[10] = b1((h >> 14U) & 1U);
            dst[47] = b1((h >> 15U) & 1U);
        } else if (t < 180U) {
            const std::uint32_t i = t - 170U;
            const std::uint32_t row = 34U + (i >> 1U);
            const std::uint32_t chunk = i & 1U;
            s_tok_q[row * 6U + chunk] =
                reinterpret_cast<const uint4*>(s_pack + kPackedTailLoOffset)[i];
        } else if (t < 184U) {
            const std::uint32_t s = t - 180U;
            const uint2 hi = reinterpret_cast<const uint2*>(s_pack + kPackedSeatHiOffset)[s];
            const std::uint16_t seat20 =
                reinterpret_cast<const std::uint16_t*>(s_pack + kPackedTileHdrOffset)[34U + s];
            s_tok_q[(34U + s) * 6U + 2U] =
                make_uint4(hi.x, hi.y, static_cast<std::uint32_t>(seat20), 0U);
        } else if (t < 196U) {
            const std::uint32_t k = t - 184U;
            const std::uint32_t s = k / 3U;
            const std::uint32_t chunk = 3U + (k - s * 3U);
            s_tok_q[(34U + s) * 6U + chunk] = make_uint4(0U, 0U, 0U, 0U);
        } else {
            const std::uint32_t chunk = 2U + (t - 196U);
            s_tok_q[38U * 6U + chunk] = make_uint4(0U, 0U, 0U, 0U);
        }
    }
    __syncthreads();

    auto* dst_q = reinterpret_cast<uint4*>(dst_bf16_1872);
    for (std::uint32_t t = threadIdx.x; t < kUnpackedTokenUint4s; t += blockDim.x) {
        dst_q[t] = s_tok_q[t];
    }
}

}  // namespace hydra3::kernels::detail
