// Shared small helpers for the zero-spill GPU search primitives.
#pragma once

#include <cstdint>

#include "mahcu/common.hpp"
#include "mahcu/meld.hpp"

namespace mahcu::cuda_detail {

constexpr int kSearchBlock = 64;
constexpr int kHand37Stride = 40;

struct alignas(16) InjectHeroWinSmem {
    i8 dora[kSearchBlock][kTileTypes];
    i8 hand37[kSearchBlock][kHand37Stride];
    u16 melds[kSearchBlock][kMaxMelds];
};

__device__ __forceinline__ int suit_of_red5_face(int f) {
    return (f == 4) ? 0 : ((f == 13) ? 1 : ((f == 22) ? 2 : -1));
}

__device__ __forceinline__ u32 pack9_step3_sp(u32 x) {
    u32 b = 0U;
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        b |= ((x >> static_cast<u32>(i * 3)) & 1U) << static_cast<u32>(i);
    }
    return b;
}

__device__ __forceinline__ u32
compute_chi_claims_word(u32 hm, u32 hp, u32 hs, u32 hz, int tgroup, int tidx) {
    // Mirrors fast_sh_hand.hpp `compute_chi_claims` bit-for-bit:
    //   idx=0 (ChiL): bits 4/5; idx=1 (ChiM): bits 6/7; idx=2 (ChiR): bits 8/9;
    //   plus exact kuikae legal-discard check (`chi_has_legal_discard`).
    const u32 suit_w = (tgroup == 0) ? hm : ((tgroup == 1) ? hp : hs);
    const u32 has_red = (hz >> static_cast<u32>(21 + tgroup)) & 1U;
    const u32 other_sum = ((tgroup != 0) ? (hm >> 27U) : 0U) + ((tgroup != 1) ? (hp >> 27U) : 0U) +
        ((tgroup != 2) ? (hs >> 27U) : 0U) + (hz & 0x001FFFFFU);

    u32 mask = 0U;
#pragma unroll 1
    for (int idx = 0; idx < 3; ++idx) {
        const int start = tidx - idx;
        if (start < 0 || start > 6) {
            continue;
        }
        const int r1 = (idx == 0) ? (tidx + 1) : (tidx - 1);
        const int r2 = (idx == 2) ? (tidx - 2) : ((idx == 1) ? (tidx + 1) : (tidx + 2));
        const u32 f1 = (suit_w >> static_cast<u32>(r1 * 3)) & 7U;
        const u32 f2 = (suit_w >> static_cast<u32>(r2 * 3)) & 7U;
        if (f1 == 0U || f2 == 0U) {
            continue;
        }
        const u32 b1 = f1 - ((r1 == 4) ? has_red : 0U);
        const u32 b2 = f2 - ((r2 == 4) ? has_red : 0U);
        const bool blk = (b1 > 0U && b2 > 0U);
        const bool red = (has_red != 0U) && (r1 == 4 || r2 == 4);
        if (!blk && !red) {
            continue;
        }
        bool has_disc = (other_sum != 0U);
        if (!has_disc) {
            u32 w = suit_w;
            for (int off = 0; off < 3; ++off) {
                const int r = start + off;
                if (r != tidx) {
                    w -= (1U << static_cast<u32>(r * 3)) + (1U << 27U);
                }
            }
            u32 bits = pack9_step3_sp((w | (w >> 1U) | (w >> 2U)) & 0x01249249U);
            bits &= ~(1U << static_cast<u32>(tidx));
            if (idx == 0 && tidx != 6) {
                bits &= ~(1U << static_cast<u32>(tidx + 3));
            } else if (idx == 2 && tidx != 2) {
                bits &= ~(1U << static_cast<u32>(tidx - 3));
            }
            has_disc = (bits != 0U);
        }
        if (has_disc) {
            const u32 bit_base = static_cast<u32>(4 + idx * 2);
            mask |= (blk ? (1U << bit_base) : 0U) | (red ? (1U << (bit_base + 1U)) : 0U);
        }
    }
    return mask;
}

}  // namespace mahcu::cuda_detail
