// Transposed shared-memory hand column shared by the hot and yaku kernels.
//
// The 16 packed hand words per game (`4 suits/honors x 4 players`) live in
// `sh_h[16][kShHandThreads]`: for any per-thread player `p` and group `g`,
// thread `t` hits bank `((g*4 + p) * kShHandThreads + t) % 32 == t % 32`, so
// every access is bank-conflict-free even under full warp divergence. Both
// users run one game per thread and never read another thread's column, which
// is why the helpers take the array by reference instead of a pointer.
#pragma once

#include "fast_hand.hpp"

namespace mahcu::fast {

// Threads per block for every kernel that owns one shared hand column each.
inline constexpr int kShHandThreads = 64;

__device__ __forceinline__ u32 sh_folded_count(const u32 sh_h[16][kShHandThreads], int p, int tid,
                                               int type) {
    const int g = fast_tile_group(type);
    const int idx = type - g * 9;
    return (sh_h[g * 4 + p][tid] >> static_cast<u32>(idx * 3)) & 7U;
}

// Red-aware face count: a five's black count (red copy subtracted), and a
// red face's own 0/1 flag.
__device__ __forceinline__ u32 sh_face_count(const u32 sh_h[16][kShHandThreads], int p, int tid,
                                             int face) {
    if (face >= kTileTypes) {
        return (sh_h[12 + p][tid] >> static_cast<u32>(21 + (face - kTileTypes))) & 1U;
    }
    const u32 folded = sh_folded_count(sh_h, p, tid, face);
    if (face == 4 || face == 13 || face == 22) {
        const int s = fast_tile_group(face);
        return folded - ((sh_h[12 + p][tid] >> static_cast<u32>(21 + s)) & 1U);
    }
    return folded;
}

__device__ __forceinline__ void sh_add_face(u32 sh_h[16][kShHandThreads], int p, int tid,
                                            int face, int amount) {
    const int type = fast_tile_type(face);
    const int g = fast_tile_group(type);
    const int idx = type - g * 9;
    const u32 amt = static_cast<u32>(amount);
    const u32 delta = (amt << static_cast<u32>(idx * 3)) + ((g < 3) ? (amt << 27U) : 0U);
    sh_h[g * 4 + p][tid] += delta;
    if (face >= kTileTypes) {
        sh_h[12 + p][tid] |= 1U << static_cast<u32>(21 + (face - kTileTypes));
    }
}

__device__ __forceinline__ void sh_sub_face(u32 sh_h[16][kShHandThreads], int p, int tid,
                                            int face, int amount) {
    const int type = fast_tile_type(face);
    const int g = fast_tile_group(type);
    const int idx = type - g * 9;
    const u32 amt = static_cast<u32>(amount);
    const u32 delta = (amt << static_cast<u32>(idx * 3)) + ((g < 3) ? (amt << 27U) : 0U);
    sh_h[g * 4 + p][tid] -= delta;
    if (face >= kTileTypes) {
        sh_h[12 + p][tid] &= ~(1U << static_cast<u32>(21 + (face - kTileTypes)));
    }
}

// Mirrors mask.hpp `mask_for_chi`: a chi is only offered when the resulting
// hand still has a legal discard after the kuikae restriction.
__device__ __forceinline__ bool chi_has_legal_discard(const u32 sh_h[16][kShHandThreads], int p,
                                                      int tid, int suit, int rank, int idx) {
    const u32 other_sum = ((suit != 0) ? (sh_h[p][tid] >> 27U) : 0U) +
                          ((suit != 1) ? (sh_h[4 + p][tid] >> 27U) : 0U) +
                          ((suit != 2) ? (sh_h[8 + p][tid] >> 27U) : 0U) +
                          (sh_h[12 + p][tid] & 0x001FFFFFU);
    if (other_sum != 0U) {
        return true;
    }
    u32 w = sh_h[suit * 4 + p][tid];
    const int start = rank - idx;
    for (int off = 0; off < 3; ++off) {
        const int r = start + off;
        if (r != rank) {
            w -= (1U << static_cast<u32>(r * 3)) + (1U << 27U);
        }
    }
    u32 bits = pack9_step3((w | (w >> 1U) | (w >> 2U)) & 0x01249249U);
    bits &= ~(1U << static_cast<u32>(rank));
    if (idx == 0 && rank != 6) {
        bits &= ~(1U << static_cast<u32>(rank + 3));
    } else if (idx == 2 && rank != 2) {
        bits &= ~(1U << static_cast<u32>(rank - 3));
    }
    return bits != 0U;
}

// The chi bits a player may claim on `tile`, exactly as `mask_for_chi` yields.
__device__ __forceinline__ u32 compute_chi_claims(const u32 sh_h[16][kShHandThreads], int p,
                                                  int tid, int suit, int rank) {
    const u32 w = sh_h[suit * 4 + p][tid];
    const u32 has_red = (sh_h[12 + p][tid] >> static_cast<u32>(21 + suit)) & 1U;

    u32 mask = 0U;
    #pragma unroll 1
    for (int idx = 0; idx < 3; ++idx) {
        const int start = rank - idx;
        if (start < 0 || start > 6) {
            continue;
        }
        const int r1 = (idx == 0) ? (rank + 1) : (rank - 1);
        const int r2 = (idx == 2) ? (rank - 2) : ((idx == 1) ? (rank + 1) : (rank + 2));
        const u32 f1 = (w >> static_cast<u32>(r1 * 3)) & 7U;
        const u32 f2 = (w >> static_cast<u32>(r2 * 3)) & 7U;
        if (f1 == 0U || f2 == 0U) {
            continue;
        }
        const u32 b1 = f1 - ((r1 == 4) ? has_red : 0U);
        const u32 b2 = f2 - ((r2 == 4) ? has_red : 0U);
        const bool blk = (b1 > 0U && b2 > 0U);
        const bool red = (has_red != 0U) && (r1 == 4 || r2 == 4);
        if ((blk || red) && chi_has_legal_discard(sh_h, p, tid, suit, rank, idx)) {
            const u32 bit_base = static_cast<u32>(4 + idx * 2);
            mask |= (blk ? (1U << bit_base) : 0U) | (red ? (1U << (bit_base + 1U)) : 0U);
        }
    }
    return mask;
}

__device__ __forceinline__ int claim_priority(u32 c) {
    if ((c & kClaimRonBit) != 0U) {
        return 3;
    }
    if ((c & kClaimOpenKanBit) != 0U) {
        return 2;
    }
    if ((c & (kClaimPonBit | kClaimPonRedBit)) != 0U) {
        return 1;
    }
    if ((c & kClaimChiBits) != 0U) {
        return 0;
    }
    return -1;
}

__device__ __forceinline__ bool find_next_meld(u32 claim_lo, u32 claim_hi, int &best_p) {
    int best_prio = -1;
    best_p = 0;
    for (int p = 0; p < 4; ++p) {
        const int pr = claim_priority(get_claim(claim_lo, claim_hi, p));
        if (pr > best_prio) {
            best_prio = pr;
            best_p = p;
        }
    }
    return best_prio >= 0;
}

} // namespace mahcu::fast
