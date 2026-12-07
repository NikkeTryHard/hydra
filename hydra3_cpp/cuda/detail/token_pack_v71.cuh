#pragma once

// Lossless bit-exact packing of one Hydra3 v7.1 [39, 64] BF16 token block
// (2,496 u16 = 4,992 B = 312 uint4) into 2,080 B (130 uint4, 16-byte aligned,
// 2.40x lossless compression):
//   - Tile rows 0..33 discrete columns (47 cols: 35 binary + 12 small discrete,
//     with col 5 exact complement of col 4) packed into 1 u64/row (272 B).
//   - Tile rows 0..33 continuous/LUT columns (17 cols) stored raw u16 (1,156 B
//     + 12 B zero pad = 1,168 B).
//   - Seat rows 34..37 + Match row 38 stored raw u16 (5 x 64 x 2 = 640 B).
//
// Also exports explicit guards rejecting the legacy 816 B / 1104 B packers
// whenever `token_width != 48`.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

namespace hydra3::kernels::detail {

inline constexpr std::size_t kTokenRowsV71 = 39U;
inline constexpr std::size_t kTileRowsV71 = 34U;
inline constexpr std::size_t kUnpackedTokenColsV71 = 64U;
inline constexpr std::size_t kUnpackedTokenElemsV71 = kTokenRowsV71 * kUnpackedTokenColsV71;
inline constexpr std::size_t kUnpackedTokenBytesV71 =
    kUnpackedTokenElemsV71 * sizeof(std::uint16_t);
inline constexpr std::size_t kUnpackedTokenUint4sV71 = kUnpackedTokenBytesV71 / 16U;

inline constexpr std::size_t kTileRawColsV71 = 17U;
inline constexpr std::size_t kPackedV71TileBitsOffset = 0U;
inline constexpr std::size_t kPackedV71TileRawOffset = 272U;
inline constexpr std::size_t kPackedV71TailRawOffset = 1440U;
inline constexpr std::size_t kPackedTokenBytesV71 = 2080U;
inline constexpr std::size_t kPackedTokenUint4sV71 = kPackedTokenBytesV71 / 16U;

static_assert(kUnpackedTokenElemsV71 == 2496U && kUnpackedTokenBytesV71 == 4992U);
static_assert(kUnpackedTokenUint4sV71 == 312U);
static_assert(kPackedV71TileRawOffset == kTileRowsV71 * sizeof(std::uint64_t));
static_assert(kPackedV71TailRawOffset == kPackedV71TileRawOffset + 1168U);
static_assert(kPackedTokenBytesV71 == kPackedV71TailRawOffset + 5U * 64U * sizeof(std::uint16_t));
static_assert(kPackedTokenBytesV71 % 16U == 0U && kPackedTokenUint4sV71 == 130U);

// Guardrails rejecting legacy 48-col 816 B / 1104 B packers on v7.1 [39, 64] tokens.
[[nodiscard]] constexpr bool can_use_legacy_816b_packer(int token_width) noexcept {
    return token_width == 48;
}

inline void reject_legacy_816b_packer_for_width(int token_width) {
    if (!can_use_legacy_816b_packer(token_width)) {
        throw std::invalid_argument(
            "legacy 816B/1104B token packer only supports token_width == 48; got " +
            std::to_string(token_width) + " (use token_pack_v71.cuh 2080B packer for v7.1 width 64)"
        );
    }
}

inline void require_v71_token_width(int token_width) {
    if (token_width != static_cast<int>(kUnpackedTokenColsV71)) {
        throw std::invalid_argument(
            "v7.1 2080B token packer requires token_width == 64; got " + std::to_string(token_width)
        );
    }
}

namespace token_pack_v71_impl {

#if defined(__CUDACC__)
#define H3_PACK_V71_HD __host__ __device__ __forceinline__
#else
#define H3_PACK_V71_HD inline
#endif

H3_PACK_V71_HD std::uint64_t dec_bin(std::uint16_t b) noexcept {
    return (static_cast<std::uint32_t>(b) & 0x7FFFU) != 0U ? 1ULL : 0ULL;
}

H3_PACK_V71_HD std::uint16_t enc_bin(std::uint64_t v) noexcept {
    return (v & 1ULL) != 0ULL ? 0x3F80U : 0x0000U;
}

H3_PACK_V71_HD std::uint64_t dec_raw04(std::uint16_t b) noexcept {
    return b == 0x4080U
        ? 4ULL
        : (b == 0x4040U ? 3ULL : (b == 0x4000U ? 2ULL : (b == 0x3F80U ? 1ULL : 0ULL)));
}

H3_PACK_V71_HD std::uint16_t enc_raw04(std::uint64_t v) noexcept {
    const std::uint32_t k = static_cast<std::uint32_t>(v & 7ULL);
    return k == 4U ? 0x4080U : (k == 3U ? 0x4040U : (k == 2U ? 0x4000U : (k == 1U ? 0x3F80U : 0U)));
}

H3_PACK_V71_HD std::uint64_t dec_qtr04(std::uint16_t b) noexcept {
    return b == 0x3F80U
        ? 4ULL
        : (b == 0x3F40U ? 3ULL : (b == 0x3F00U ? 2ULL : (b == 0x3E80U ? 1ULL : 0ULL)));
}

H3_PACK_V71_HD std::uint16_t enc_qtr04(std::uint64_t v) noexcept {
    const std::uint32_t k = static_cast<std::uint32_t>(v & 7ULL);
    return k == 4U ? 0x3F80U : (k == 3U ? 0x3F40U : (k == 2U ? 0x3F00U : (k == 1U ? 0x3E80U : 0U)));
}

H3_PACK_V71_HD std::uint64_t dec_half02(std::uint16_t b) noexcept {
    return b == 0x3F80U ? 2ULL : (b == 0x3F00U ? 1ULL : 0ULL);
}

H3_PACK_V71_HD std::uint16_t enc_half02(std::uint64_t v) noexcept {
    const std::uint32_t k = static_cast<std::uint32_t>(v & 3ULL);
    return k == 2U ? 0x3F80U : (k == 1U ? 0x3F00U : 0U);
}

// Packs 47 discrete Tile cols (35 binary + 12 small discrete) into 1 u64 with
// compile-time immediate offsets (zero host-constexpr array reads on device).
H3_PACK_V71_HD std::uint64_t pack_tile_bits(const std::uint16_t* r) noexcept {
    return (dec_bin(r[1]) << 0U) | (dec_bin(r[2]) << 1U) | (dec_bin(r[3]) << 2U) |
        (dec_bin(r[6]) << 3U) | (dec_bin(r[10]) << 4U) | (dec_bin(r[11]) << 5U) |
        (dec_bin(r[12]) << 6U) | (dec_bin(r[13]) << 7U) | (dec_bin(r[14]) << 8U) |
        (dec_bin(r[15]) << 9U) | (dec_bin(r[16]) << 10U) | (dec_bin(r[17]) << 11U) |
        (dec_bin(r[22]) << 12U) | (dec_bin(r[23]) << 13U) | (dec_bin(r[26]) << 14U) |
        (dec_bin(r[27]) << 15U) | (dec_bin(r[28]) << 16U) | (dec_bin(r[32]) << 17U) |
        (dec_bin(r[33]) << 18U) | (dec_bin(r[34]) << 19U) | (dec_bin(r[38]) << 20U) |
        (dec_bin(r[39]) << 21U) | (dec_bin(r[40]) << 22U) | (dec_bin(r[44]) << 23U) |
        (dec_bin(r[45]) << 24U) | (dec_bin(r[50]) << 25U) | (dec_bin(r[51]) << 26U) |
        (dec_bin(r[52]) << 27U) | (dec_bin(r[53]) << 28U) | (dec_bin(r[54]) << 29U) |
        (dec_bin(r[55]) << 30U) | (dec_bin(r[56]) << 31U) | (dec_bin(r[57]) << 32U) |
        (dec_bin(r[58]) << 33U) | (dec_bin(r[59]) << 34U) | (dec_raw04(r[0]) << 35U) |
        (dec_qtr04(r[4]) << 38U) | (dec_qtr04(r[8]) << 41U) | (dec_half02(r[9]) << 44U) |
        (dec_half02(r[29]) << 46U) | (dec_half02(r[35]) << 48U) | (dec_half02(r[41]) << 50U) |
        (dec_qtr04(r[46]) << 52U) | (dec_qtr04(r[47]) << 55U) | (dec_qtr04(r[48]) << 58U) |
        (dec_qtr04(r[49]) << 61U);
}

H3_PACK_V71_HD void pack_tile_raw17(const std::uint16_t* r, std::uint16_t* out17) noexcept {
    out17[0] = r[7];
    out17[1] = r[18];
    out17[2] = r[19];
    out17[3] = r[20];
    out17[4] = r[21];
    out17[5] = r[24];
    out17[6] = r[25];
    out17[7] = r[30];
    out17[8] = r[31];
    out17[9] = r[36];
    out17[10] = r[37];
    out17[11] = r[42];
    out17[12] = r[43];
    out17[13] = r[60];
    out17[14] = r[61];
    out17[15] = r[62];
    out17[16] = r[63];
}

H3_PACK_V71_HD void unpack_tile_row(
    std::uint64_t b,
    const std::uint16_t* raw17,
    std::uint16_t* r
) noexcept {
    const std::uint64_t seen = (b >> 38U) & 7ULL;
    r[0] = enc_raw04(b >> 35U);
    r[1] = enc_bin(b >> 0U);
    r[2] = enc_bin(b >> 1U);
    r[3] = enc_bin(b >> 2U);
    r[4] = enc_qtr04(seen);
    r[5] = enc_qtr04(seen <= 4ULL ? (4ULL - seen) : 0ULL);
    r[6] = enc_bin(b >> 3U);
    r[7] = raw17[0];
    r[8] = enc_qtr04(b >> 41U);
    r[9] = enc_half02(b >> 44U);
    r[10] = enc_bin(b >> 4U);
    r[11] = enc_bin(b >> 5U);
    r[12] = enc_bin(b >> 6U);
    r[13] = enc_bin(b >> 7U);
    r[14] = enc_bin(b >> 8U);
    r[15] = enc_bin(b >> 9U);
    r[16] = enc_bin(b >> 10U);
    r[17] = enc_bin(b >> 11U);
    r[18] = raw17[1];
    r[19] = raw17[2];
    r[20] = raw17[3];
    r[21] = raw17[4];
    r[22] = enc_bin(b >> 12U);
    r[23] = enc_bin(b >> 13U);
    r[24] = raw17[5];
    r[25] = raw17[6];
    r[26] = enc_bin(b >> 14U);
    r[27] = enc_bin(b >> 15U);
    r[28] = enc_bin(b >> 16U);
    r[29] = enc_half02(b >> 46U);
    r[30] = raw17[7];
    r[31] = raw17[8];
    r[32] = enc_bin(b >> 17U);
    r[33] = enc_bin(b >> 18U);
    r[34] = enc_bin(b >> 19U);
    r[35] = enc_half02(b >> 48U);
    r[36] = raw17[9];
    r[37] = raw17[10];
    r[38] = enc_bin(b >> 20U);
    r[39] = enc_bin(b >> 21U);
    r[40] = enc_bin(b >> 22U);
    r[41] = enc_half02(b >> 50U);
    r[42] = raw17[11];
    r[43] = raw17[12];
    r[44] = enc_bin(b >> 23U);
    r[45] = enc_bin(b >> 24U);
    r[46] = enc_qtr04(b >> 52U);
    r[47] = enc_qtr04(b >> 55U);
    r[48] = enc_qtr04(b >> 58U);
    r[49] = enc_qtr04(b >> 61U);
    r[50] = enc_bin(b >> 25U);
    r[51] = enc_bin(b >> 26U);
    r[52] = enc_bin(b >> 27U);
    r[53] = enc_bin(b >> 28U);
    r[54] = enc_bin(b >> 29U);
    r[55] = enc_bin(b >> 30U);
    r[56] = enc_bin(b >> 31U);
    r[57] = enc_bin(b >> 32U);
    r[58] = enc_bin(b >> 33U);
    r[59] = enc_bin(b >> 34U);
    r[60] = raw17[13];
    r[61] = raw17[14];
    r[62] = raw17[15];
    r[63] = raw17[16];
}

#undef H3_PACK_V71_HD

}  // namespace token_pack_v71_impl

// Pure host lossless pack: [39, 64] BF16 -> 2,080 B.
inline void pack_token_block_v71_bf16_host(
    const std::uint16_t* src_bf16_2496,
    std::uint8_t* dst_2080b
) noexcept {
    std::memset(dst_2080b, 0, kPackedTokenBytesV71);
    for (std::size_t r = 0U; r < kTileRowsV71; ++r) {
        const std::uint16_t* row = src_bf16_2496 + r * kUnpackedTokenColsV71;
        const std::uint64_t bits = token_pack_v71_impl::pack_tile_bits(row);
        std::memcpy(dst_2080b + kPackedV71TileBitsOffset + r * sizeof(bits), &bits, sizeof(bits));
        std::uint16_t raw17[kTileRawColsV71];
        token_pack_v71_impl::pack_tile_raw17(row, raw17);
        std::memcpy(
            dst_2080b + kPackedV71TileRawOffset + r * kTileRawColsV71 * sizeof(std::uint16_t),
            raw17,
            sizeof(raw17)
        );
    }
    std::memcpy(
        dst_2080b + kPackedV71TailRawOffset,
        src_bf16_2496 + kTileRowsV71 * kUnpackedTokenColsV71,
        5U * kUnpackedTokenColsV71 * sizeof(std::uint16_t)
    );
}

// Pure host lossless unpack: 2,080 B -> [39, 64] BF16.
inline void unpack_token_block_v71_bf16_host(
    const std::uint8_t* src_2080b,
    std::uint16_t* dst_bf16_2496
) noexcept {
    for (std::size_t r = 0U; r < kTileRowsV71; ++r) {
        std::uint64_t bits = 0ULL;
        std::memcpy(&bits, src_2080b + kPackedV71TileBitsOffset + r * sizeof(bits), sizeof(bits));
        std::uint16_t raw17[kTileRawColsV71];
        std::memcpy(
            raw17,
            src_2080b + kPackedV71TileRawOffset + r * kTileRawColsV71 * sizeof(std::uint16_t),
            sizeof(raw17)
        );
        token_pack_v71_impl::unpack_tile_row(
            bits,
            raw17,
            dst_bf16_2496 + r * kUnpackedTokenColsV71
        );
    }
    std::memcpy(
        dst_bf16_2496 + kTileRowsV71 * kUnpackedTokenColsV71,
        src_2080b + kPackedV71TailRawOffset,
        5U * kUnpackedTokenColsV71 * sizeof(std::uint16_t)
    );
}

#if defined(__CUDACC__)

// CTA-cooperative lossless pack: [39, 64] BF16 -> 2,080 B (both 16-byte aligned).
__device__ __forceinline__ void pack_token_block_v71_bf16(
    const std::uint16_t* __restrict__ src_bf16_2496,
    std::uint8_t* __restrict__ dst_2080b
) {
    __shared__ alignas(16) std::uint16_t s_tok[kUnpackedTokenElemsV71];
    __shared__ alignas(16) std::uint8_t s_pack[kPackedTokenBytesV71];

    const auto* src_q = reinterpret_cast<const uint4*>(src_bf16_2496);
    auto* s_tok_q = reinterpret_cast<uint4*>(s_tok);
    for (std::uint32_t t = threadIdx.x; t < kUnpackedTokenUint4sV71; t += blockDim.x) {
        s_tok_q[t] = src_q[t];
    }
    __syncthreads();

    for (std::uint32_t t = threadIdx.x; t < 80U; t += blockDim.x) {
        if (t < 34U) {
            const std::uint16_t* row = s_tok + static_cast<std::size_t>(t) * kUnpackedTokenColsV71;
            reinterpret_cast<std::uint64_t*>(s_pack + kPackedV71TileBitsOffset)[t] =
                token_pack_v71_impl::pack_tile_bits(row);
            token_pack_v71_impl::pack_tile_raw17(
                row,
                reinterpret_cast<std::uint16_t*>(s_pack + kPackedV71TileRawOffset) +
                    static_cast<std::size_t>(t) * kTileRawColsV71
            );
        } else if (t < 40U) {
            reinterpret_cast<std::uint16_t*>(s_pack + kPackedV71TileRawOffset)[578U + (t - 34U)] =
                0U;
        } else {
            const std::uint32_t q = t - 40U;
            reinterpret_cast<uint4*>(s_pack + kPackedV71TailRawOffset)[q] =
                s_tok_q[kTileRowsV71 * 8U + q];
        }
    }
    __syncthreads();

    const auto* s_pack_q = reinterpret_cast<const uint4*>(s_pack);
    auto* dst_q = reinterpret_cast<uint4*>(dst_2080b);
    for (std::uint32_t t = threadIdx.x; t < kPackedTokenUint4sV71; t += blockDim.x) {
        dst_q[t] = s_pack_q[t];
    }
}

// CTA-cooperative lossless unpack: 2,080 B -> [39, 64] BF16 (both 16-byte aligned).
__device__ __forceinline__ void unpack_token_block_v71_bf16(
    const std::uint8_t* __restrict__ src_2080b,
    std::uint16_t* __restrict__ dst_bf16_2496
) {
    __shared__ alignas(16) std::uint8_t s_pack[kPackedTokenBytesV71];
    __shared__ alignas(16) std::uint16_t s_tok[kUnpackedTokenElemsV71];

    const auto* src_q = reinterpret_cast<const uint4*>(src_2080b);
    auto* s_pack_q = reinterpret_cast<uint4*>(s_pack);
    for (std::uint32_t t = threadIdx.x; t < kPackedTokenUint4sV71; t += blockDim.x) {
        s_pack_q[t] = src_q[t];
    }
    __syncthreads();

    auto* s_tok_q = reinterpret_cast<uint4*>(s_tok);
    for (std::uint32_t t = threadIdx.x; t < 74U; t += blockDim.x) {
        if (t < 34U) {
            const std::uint64_t bits =
                reinterpret_cast<const std::uint64_t*>(s_pack + kPackedV71TileBitsOffset)[t];
            const std::uint16_t* raw17 =
                reinterpret_cast<const std::uint16_t*>(s_pack + kPackedV71TileRawOffset) +
                static_cast<std::size_t>(t) * kTileRawColsV71;
            token_pack_v71_impl::unpack_tile_row(
                bits,
                raw17,
                s_tok + static_cast<std::size_t>(t) * kUnpackedTokenColsV71
            );
        } else {
            const std::uint32_t q = t - 34U;
            s_tok_q[kTileRowsV71 * 8U + q] =
                reinterpret_cast<const uint4*>(s_pack + kPackedV71TailRawOffset)[q];
        }
    }
    __syncthreads();

    auto* dst_q = reinterpret_cast<uint4*>(dst_bf16_2496);
    for (std::uint32_t t = threadIdx.x; t < kUnpackedTokenUint4sV71; t += blockDim.x) {
        dst_q[t] = s_tok_q[t];
    }
}

__global__ inline void pack_tokens_v71_batch_kernel(
    const std::uint16_t* __restrict__ src_bf16,
    std::uint8_t* __restrict__ dst_packed,
    int count
) {
    const int idx = static_cast<int>(blockIdx.x);
    if (idx >= count) {
        return;
    }
    pack_token_block_v71_bf16(
        src_bf16 + static_cast<std::size_t>(idx) * kUnpackedTokenElemsV71,
        dst_packed + static_cast<std::size_t>(idx) * kPackedTokenBytesV71
    );
}

__global__ inline void unpack_tokens_v71_batch_kernel(
    const std::uint8_t* __restrict__ src_packed,
    std::uint16_t* __restrict__ dst_bf16,
    int count
) {
    const int idx = static_cast<int>(blockIdx.x);
    if (idx >= count) {
        return;
    }
    unpack_token_block_v71_bf16(
        src_packed + static_cast<std::size_t>(idx) * kPackedTokenBytesV71,
        dst_bf16 + static_cast<std::size_t>(idx) * kUnpackedTokenElemsV71
    );
}

inline void launch_pack_tokens_v71(
    const std::uint16_t* d_src_bf16,
    std::uint8_t* d_dst_packed,
    int count,
    cudaStream_t stream = nullptr
) {
    if (count <= 0) {
        return;
    }
    pack_tokens_v71_batch_kernel<<<static_cast<unsigned int>(count), 128U, 0, stream>>>(
        d_src_bf16,
        d_dst_packed,
        count
    );
}

inline void launch_unpack_tokens_v71(
    const std::uint8_t* d_src_packed,
    std::uint16_t* d_dst_bf16,
    int count,
    cudaStream_t stream = nullptr
) {
    if (count <= 0) {
        return;
    }
    unpack_tokens_v71_batch_kernel<<<static_cast<unsigned int>(count), 128U, 0, stream>>>(
        d_src_packed,
        d_dst_bf16,
        count
    );
}

#endif  // defined(__CUDACC__)

}  // namespace hydra3::kernels::detail
