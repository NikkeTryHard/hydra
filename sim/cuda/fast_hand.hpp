// SWAR wait-mask evaluation on bit-packed hands, shared by the hot self-play
// kernel and the warp-cooperative observation encoder.
//
// A hand is four u32 words: three suit words (9 ranks x 3-bit counts in bits
// 0..26, suit tile sum in bits 27..31) and one honor word (7 honors x 3-bit
// counts in bits 0..20; higher bits are ignored here). `fast_can_win_mask`
// returns the 34-bit set of faces that complete a 13-tile (3n+1) hand and is
// bit-for-bit equal to `hand_can_win_all` for every hand that is not a
// thirteen-orphans candidate. Callers must route hands whose three suit words
// hold no rank 2..8 tile through the reference implementation, because the SWAR
// path does not model kokushi waits.
//
// The functions are host/device so the CPU parity harness can fuzz them
// against the reference on arbitrary hands.
#pragma once

#include "fast_state.hpp"

namespace h3sim::fast {

// Shared 37-face bit twiddles. Both the hot self-play kernel and the native
// round-reset kernel need them, so they live here rather than in either TU.
inline constexpr u64 kOrphanBitMask = (1ULL << 0) | (1ULL << 8) | (1ULL << 9) | (1ULL << 17) |
                                      (1ULL << 18) | (1ULL << 26) | (0x7FULL << 27);

H3SIM_HD H3SIM_INLINE int fast_tile_type(int face) {
    return (face >= kTileTypes) ? ((face - kTileTypes) * 9 + 4) : face;
}

H3SIM_HD H3SIM_INLINE int fast_tile_group(int type) {
    // Exact floor(type / 9) for 0 <= type <= 33 on ALU Lite (avoids half-rate IMAD).
    return (type >= 9 ? 1 : 0) + (type >= 18 ? 1 : 0) + (type >= 27 ? 1 : 0);
}

H3SIM_HD H3SIM_INLINE bool fast_is_orphan(int type) {
    return ((kOrphanBitMask >> static_cast<u32>(type)) & 1ULL) != 0ULL;
}

H3SIM_HD H3SIM_INLINE void build_discard_mask37(u32 hm, u32 hp, u32 hs, u32 hz, u32 &d0, u32 &d1) {
    u32 bm = pack9_step3((hm | (hm >> 1U) | (hm >> 2U)) & 0x01249249U);
    u32 bp = pack9_step3((hp | (hp >> 1U) | (hp >> 2U)) & 0x01249249U);
    u32 bs = pack9_step3((hs | (hs >> 1U) | (hs >> 2U)) & 0x01249249U);
    const u32 bz = pack7_step3((hz | (hz >> 1U) | (hz >> 2U)) & 0x00049249U);
    const u32 cm = (((hz >> 21U) & 1U) & ((((hm >> 12U) & 7U) == 1U) ? 1U : 0U)) << 4U;
    const u32 cp = (((hz >> 22U) & 1U) & ((((hp >> 12U) & 7U) == 1U) ? 1U : 0U)) << 4U;
    const u32 cs = (((hz >> 23U) & 1U) & ((((hs >> 12U) & 7U) == 1U) ? 1U : 0U)) << 4U;
    bm &= ~cm;
    bp &= ~cp;
    bs &= ~cs;
    d0 = bm | (bp << 9U) | (bs << 18U) | ((bz & 0x1FU) << 27U);
    d1 = (bz >> 5U) | (((hz >> 21U) & 7U) << 2U);
}

H3SIM_HD H3SIM_INLINE void clear_type_from_mask37(int type, u32 &d0, u32 &d1) {
    d0 &= (type < 32) ? ~(1U << static_cast<u32>(type)) : ~0U;
    const u32 hi_bit = (type >= 32) ? (1U << static_cast<u32>(type - 32)) : 0U;
    const u32 red_bit = (type == 4) ? (1U << 2U)
                                    : ((type == 13) ? (1U << 3U) : ((type == 22) ? (1U << 4U) : 0U));
    d1 &= ~(hi_bit | red_bit);
}

H3SIM_HD H3SIM_INLINE void clear_face_from_mask37(int face, u32 &d0, u32 &d1) {
    d0 &= (face < 32) ? ~(1U << static_cast<u32>(face)) : ~0U;
    d1 &= (face >= 32) ? ~(1U << static_cast<u32>(face - 32)) : ~0U;
}

} // namespace h3sim::fast
