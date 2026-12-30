#pragma once
#include "tokens_packed.hpp"

namespace hydra3::tpu_host {

// Reference F32 bit-op unpacker matching the Pallas VMEM kernel bit-for-bit.
inline void unpack_actor_tokens_v72_packed_ref(
    const u32* tok_tile_u32,
    const u16* tok_meta_u16,
    u16* out_39x128_u16,
    bool s3_zero_suited_green = false
) noexcept {
    using tok_packed_detail::bf16;
    using tok_packed_detail::bf16_b;
    using tok_packed_detail::unpack_recency_step_f32;
    using tok_packed_detail::unpack_recency_turn_f32;
    using v71_detail::fmin_f32;

    std::memset(out_39x128_u16, 0, static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16));
    std::memcpy(
        out_39x128_u16 + static_cast<std::size_t>(kTileTypes) * kTpuTokenWidthV72,
        tok_meta_u16,
        static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
    );

    const u32* const s2 = tok_tile_u32 + kTokTileS2Offset;
    const float inv_du = std::bit_cast<float>(s2[kTokTileS2InvDuOff]);
    constexpr float kInv7 = 1.0F / 7.0F;
    constexpr float kInv3 = 1.0F / 3.0F;
    constexpr float kInv18 = 1.0F / 18.0F;

    for (int r = 0; r < kTileTypes; ++r) {
        u16* const row = out_39x128_u16 + static_cast<std::size_t>(r) * kTpuTokenWidthV72;
        const u32 w0 = tok_tile_u32[tok_tile_word_index(0, r)];
        const u32 w1 = tok_tile_u32[tok_tile_word_index(1, r)];
        const u32 w2 = tok_tile_u32[tok_tile_word_index(2, r)];
        const u32 w3 = tok_tile_u32[tok_tile_word_index(3, r)];
        const u32 w4 = tok_tile_u32[tok_tile_word_index(4, r)];
        const u32 w5 = tok_tile_u32[tok_tile_word_index(5, r)];
        const u32 w6 = tok_tile_u32[tok_tile_word_index(6, r)];
        const u32 w7 = tok_tile_u32[tok_tile_word_index(7, r)];

        const bool valid = (w0 & 1U) != 0U;
        const u32 seen = (w0 >> 1U) & 7U;
        const u32 uke = (w0 >> 4U) & 0xFFU;
        const u32 c18 = (w0 >> 12U) & 7U;
        const u32 c16 = (w0 >> 15U) & 1U;
        const u32 c22 = (w0 >> 16U) & 1U;
        const u32 c91_93 = (w0 >> 17U) & 7U;

        row[0] = bf16(static_cast<float>((w0 >> 20U) & 7U));
        row[1] = bf16_b(((w0 >> 31U) & 1U) != 0U);
        row[4] = bf16(static_cast<float>(seen) * 0.25F);
        row[5] = valid ? bf16(1.0F - static_cast<float>(seen) * 0.25F) : kBf16Zero;
        row[7] = bf16(static_cast<float>((w0 >> 23U) & 7U) * 0.25F);
        row[8] = bf16(static_cast<float>((w0 >> 26U) & 7U) * 0.25F);
        row[9] = bf16(static_cast<float>((w0 >> 29U) & 3U) * 0.5F);
        row[12] = bf16_b(seen == 4U);
        row[13] = bf16_b(seen == 3U);
        row[16] = bf16_b(c16 != 0U);
        row[18] = bf16(static_cast<float>(c18) * kInv7);
        row[22] = bf16_b(c22 != 0U);
        row[24] = bf16(fmin_f32(1.5F, static_cast<float>(uke) * (1.0F / 32.0F)));
        row[63] = bf16(fmin_f32(1.5F, static_cast<float>(uke) * inv_du));
        row[91] = bf16_b((c91_93 & 1U) != 0U);
        row[92] = bf16_b((c91_93 & 2U) != 0U);
        row[93] = bf16_b((c91_93 & 4U) != 0U);
        row[94] = bf16_b(c91_93 != 0U);
        const bool green = s3_zero_suited_green ? (r == 32) : v72_detail::is_green_face(r);
        row[95] = bf16_b(valid && green);
        const float v104 = (c16 != 0U && seen < 4U)
            ? 1.0F
            : ((uke > 0U && c18 == 7U) ? 1.0F : ((uke > 0U && c18 == 6U) ? 0.5F : 0.0F));
        row[104] = bf16(v104);
        row[105] = row[22];
        row[106] = bf16(fmin_f32(1.0F, static_cast<float>(uke) * (1.0F / 32.0F)));

        for (std::size_t b = 0; b < kTokPackedW1Cols.size(); ++b) {
            row[kTokPackedW1Cols[b]] = bf16_b(((w1 >> static_cast<u32>(b)) & 1U) != 0U);
        }
        for (std::size_t b = 0; b < kTokPackedW2FlagCols.size(); ++b) {
            row[kTokPackedW2FlagCols[b]] = bf16_b(((w2 >> static_cast<u32>(b)) & 1U) != 0U);
        }
        row[19] = bf16(static_cast<float>((w2 >> 15U) & 7U) * kInv7);
        row[20] = bf16(static_cast<float>((w2 >> 18U) & 7U) * kInv7);
        row[21] = bf16(static_cast<float>((w2 >> 21U) & 7U) * kInv7);
        row[25] = bf16(static_cast<float>((w2 >> 24U) & 31U) * (1.0F / 16.0F));
        row[99] = bf16(static_cast<float>((w2 >> 29U) & 7U) * 0.25F);

        row[29] = bf16(static_cast<float>((w3 >> 0U) & 3U) * 0.5F);
        row[35] = bf16(static_cast<float>((w3 >> 2U) & 3U) * 0.5F);
        row[41] = bf16(static_cast<float>((w3 >> 4U) & 3U) * 0.5F);
        row[46] = bf16(static_cast<float>((w3 >> 6U) & 7U) * 0.25F);
        row[47] = bf16(static_cast<float>((w3 >> 9U) & 7U) * 0.25F);
        row[48] = bf16(static_cast<float>((w3 >> 12U) & 7U) * 0.25F);
        row[49] = bf16(static_cast<float>((w3 >> 15U) & 7U) * 0.25F);
        row[64] = bf16(static_cast<float>((w3 >> 18U) & 7U) * 0.25F);
        row[65] = bf16(static_cast<float>((w3 >> 21U) & 7U) * 0.25F);
        row[66] = bf16(static_cast<float>((w3 >> 24U) & 7U) * 0.25F);
        row[103] = bf16(static_cast<float>((w3 >> 27U) & 3U) * kInv3);
        row[107] = bf16(static_cast<float>((w3 >> 29U) & 3U) * 0.5F);

        row[70] = bf16(static_cast<float>((w4 >> 0U) & 7U) * 0.25F);
        row[71] = bf16(static_cast<float>((w4 >> 3U) & 7U) * 0.25F);
        row[72] = bf16(static_cast<float>((w4 >> 6U) & 7U) * 0.25F);
        row[73] = bf16(static_cast<float>((w4 >> 9U) & 7U) * 0.25F);
        row[74] = bf16(static_cast<float>((w4 >> 12U) & 7U) * 0.25F);
        row[75] = bf16(static_cast<float>((w4 >> 15U) & 7U) * 0.25F);
        row[79] = bf16(static_cast<float>((w4 >> 18U) & 7U) * 0.25F);
        row[81] = bf16(static_cast<float>((w4 >> 21U) & 7U) * 0.25F);
        row[83] = bf16(static_cast<float>((w4 >> 24U) & 7U) * 0.25F);
        row[62] = bf16(static_cast<float>((w4 >> 27U) & 31U) * 0.125F);

        row[67] = bf16(static_cast<float>((w5 >> 0U) & 31U) * kInv18);
        row[68] = bf16(static_cast<float>((w5 >> 5U) & 31U) * kInv18);
        row[69] = bf16(static_cast<float>((w5 >> 10U) & 31U) * kInv18);
        row[80] = bf16(static_cast<float>((w5 >> 15U) & 31U) * kInv18);
        row[82] = bf16(static_cast<float>((w5 >> 20U) & 31U) * kInv18);
        row[84] = bf16(static_cast<float>((w5 >> 25U) & 31U) * kInv18);
        row[120] = bf16(static_cast<float>((w5 >> 30U) & 3U) * kInv3);

        row[30] = bf16(unpack_recency_turn_f32((w6 >> 0U) & 63U));
        row[31] = bf16(unpack_recency_turn_f32((w6 >> 6U) & 63U));
        row[36] = bf16(unpack_recency_turn_f32((w6 >> 12U) & 63U));
        row[37] = bf16(unpack_recency_turn_f32((w6 >> 18U) & 63U));
        row[42] = bf16(unpack_recency_turn_f32((w6 >> 24U) & 63U));

        row[43] = bf16(unpack_recency_turn_f32((w7 >> 0U) & 63U));
        row[61] = bf16(unpack_recency_turn_f32((w7 >> 6U) & 63U));
        row[60] = bf16(unpack_recency_step_f32((w7 >> 12U) & 0x1FFU));
        row[108] = bf16(kCol108LutF32[std::min((w7 >> 21U) & 7U, 4U)]);
        row[125] = bf16(static_cast<float>((w7 >> 24U) & 0x7FU) * (1.0F / 32.0F));
    }

    for (int k = 0; k < kTokDamaMaxSlots; ++k) {
        const u32 id_word = s2[kTokTileS2DamaRowIdsOff + (k >> 2)];
        const u32 rid = (id_word >> static_cast<u32>((k & 3) * 8)) & 0xFFU;
        if (rid < static_cast<u32>(kTileTypes)) {
            u16* const drow = out_39x128_u16 + static_cast<std::size_t>(rid) * kTpuTokenWidthV72;
            const u32 d0 = s2[kTokTileS2DamaOff + 0 * kTokTileS2DamaStride + k];
            const u32 d1 = s2[kTokTileS2DamaOff + 1 * kTokTileS2DamaStride + k];
            const u32 d2 = s2[kTokTileS2DamaOff + 2 * kTokTileS2DamaStride + k];
            const u32 d3 = s2[kTokTileS2DamaOff + 3 * kTokTileS2DamaStride + k];
            const u32 d4 = s2[kTokTileS2DamaOff + 4 * kTokTileS2DamaStride + k];
            drow[112] = static_cast<u16>(d0 & 0xFFFFU);
            drow[113] = static_cast<u16>(d0 >> 16U);
            drow[114] = static_cast<u16>(d1 & 0xFFFFU);
            drow[115] = static_cast<u16>(d1 >> 16U);
            drow[116] = static_cast<u16>(d2 & 0xFFFFU);
            drow[117] = static_cast<u16>(d2 >> 16U);
            drow[118] = static_cast<u16>(d3 & 0xFFFFU);
            drow[119] = static_cast<u16>(d3 >> 16U);
            drow[121] = static_cast<u16>(d4 & 0xFFFFU);
            drow[122] = static_cast<u16>(d4 >> 16U);
        }
    }
}

}  // namespace hydra3::tpu_host
