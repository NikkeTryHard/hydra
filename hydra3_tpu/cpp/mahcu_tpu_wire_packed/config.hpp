#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "mahcu_tpu_wire.hpp"

namespace hydra3::tpu_host {

inline constexpr int kTokTileU32Words = 384;
inline constexpr int kTokTileS0Offset = 0;
inline constexpr int kTokTileS1Offset = 128;
inline constexpr int kTokTileS2Offset = 256;
inline constexpr int kTokTileS2HiRowsOff = 0;
inline constexpr int kTokTileS2DamaOff = 16;
inline constexpr int kTokTileS2DamaStride = 16;
inline constexpr int kTokTileS2DamaRowIdsOff = 96;
inline constexpr int kTokTileS2InvDuOff = 100;
inline constexpr int kTokTileS2Col112Off = 104;
inline constexpr int kTokDamaMaxSlots = 16;
inline constexpr int kTokMetaRows = 5;
inline constexpr int kTokMetaU16Elems = kTokMetaRows * kTpuTokenWidthV72;
inline constexpr std::size_t kTokPackedLaneBytes =
    static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32) +
    static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16);

static_assert(kTokTileU32Words == 384, "tok_tile_u32 must be 384 u32 words (1,536 B)");
static_assert(kTokMetaU16Elems == 640, "tok_meta_u16 must be 640 u16 elems (1,280 B)");
static_assert(kTokPackedLaneBytes == 2816U, "TokPubPacked lane size must be 2,816 B");

inline constexpr std::array<u8, 32> kTokPackedW1Cols = {
    2,  3,  6,  10, 11, 14, 15, 17, 23, 26, 27, 28, 32, 33, 34, 38,
    39, 40, 44, 45, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 76, 77,
};
inline constexpr std::array<u8, 15> kTokPackedW2FlagCols = {
    78,
    85,
    86,
    87,
    88,
    89,
    90,
    96,
    97,
    98,
    100,
    101,
    102,
    123,
    124,
};

// Exact IEEE-754 F32 factors for binary-exp recency multiply chains (0-ULP vs kRecency*Lut).
inline constexpr std::array<u32, 5> kRecencyTurnExpBits = {
    0x3F5C575CU,
    0x3F3DA643U,
    0x3F0C7EEBU,
    0x3E9A3621U,
    0x3DB9CA56U,
};
inline constexpr std::array<u32, 8> kRecencyStepExpBits = {
    0x3F6C515AU,
    0x3F5A2618U,
    0x3F39E4E7U,
    0x3F06FCA3U,
    0x3E8E5AE8U,
    0x3D9E51F3U,
    0x3BC3D283U,
    0x3815CA61U,
};
inline constexpr std::array<float, 5> kCol108LutF32 = {0.0F, 0.15F, 0.25F, 0.5F, 1.0F};

inline constexpr int tok_tile_word_index(int w, int r) noexcept {
    if (r < 32) {
        return (w < 4) ? (kTokTileS0Offset + w * 32 + r) : (kTokTileS1Offset + (w - 4) * 32 + r);
    }
    return kTokTileS2Offset + kTokTileS2HiRowsOff + w * 2 + (r - 32);
}

inline u16 read_tok_packed_col112_bf16(const u32* tok_tile_u32, int row) noexcept {
    const u32 pair = tok_tile_u32[kTokTileS2Offset + kTokTileS2Col112Off + (row >> 1)];
    return static_cast<u16>((row & 1) != 0 ? (pair >> 16U) : (pair & 0xFFFFU));
}

}  // namespace hydra3::tpu_host
