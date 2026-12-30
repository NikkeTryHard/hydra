// Shared yaku-commit layout and device helpers.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "../fast_hand.hpp"
#include "../fast_launch.hpp"
#include "../fast_sh_hand.hpp"
#include "../fast_state.hpp"
#include "mahcu/engine.hpp"
#include "mahcu/evaluate.hpp"

namespace mahcu::fast {

constexpr unsigned int kYakuBlockThreads = kShHandThreads;
// 37 faces plus padding keeps each row 8-byte aligned in shared memory.
constexpr int kHand37Slots = 40;

// Shared footprint: 4 KB of transposed hand words, 4.35 KB of dora rows,
// 2.5 KB of the judged hand and 0.5 KB of melds. 8 blocks fit in the 100 KB
// carveout, giving 16 resident warps per SM.
struct YakuShared {
    u32 h[16][kYakuBlockThreads];
    i8 dora[kYakuBlockThreads][2][kTileTypes];
    i8 hand37[kYakuBlockThreads][kHand37Slots];
    u16 melds[kYakuBlockThreads][kMaxMelds];
};

constexpr int kTsumoBit = kActionTsumo - 64;
// Action-bit space of the env mask (`m2`), i.e. action - 64.
constexpr u32 kEnvRonBit = 1U << (kActionRon - 64);
constexpr u32 kEnvPonKanWord =
    (1U << (kActionPon - 64)) | (1U << (kActionPonRed - 64)) | (1U << (kActionOpenKan - 64));
constexpr u32 kEnvChiWord = (1U << (kActionChiL - 64)) * ((1U << 6U) - 1U);

// Expand the packed count words into the reference 37-face red-aware hand,
// hand_with_red.
__device__ __forceinline__ void expand_hand37(i8* out, u32 hm, u32 hp, u32 hs, u32 hz) {
#pragma unroll
    for (int r = 0; r < 9; ++r) {
        const u32 shift = static_cast<u32>(r * 3);
        out[r] = static_cast<i8>((hm >> shift) & 7U);
        out[9 + r] = static_cast<i8>((hp >> shift) & 7U);
        out[18 + r] = static_cast<i8>((hs >> shift) & 7U);
    }
#pragma unroll
    for (int h = 0; h < 7; ++h) {
        out[27 + h] = static_cast<i8>((hz >> static_cast<u32>(h * 3)) & 7U);
    }
    const i8 red_m = static_cast<i8>((hz >> 21U) & 1U);
    const i8 red_p = static_cast<i8>((hz >> 22U) & 1U);
    const i8 red_s = static_cast<i8>((hz >> 23U) & 1U);
    out[34] = red_m;
    out[35] = red_p;
    out[36] = red_s;
    out[4] = static_cast<i8>(out[4] - red_m);
    out[13] = static_cast<i8>(out[13] - red_p);
    out[22] = static_cast<i8>(out[22] - red_s);
}

// One `judge_hand` call with the hand, melds and dora rows staged in shared
// memory. `dora` points into `sh.dora[tid]` and is already selected for the
// seat's riichi state.
__device__ __forceinline__ YakuValue judge_shared(
    const Tables& tables,
    YakuShared& sh,
    int tid,
    const DeviceBatch& batch,
    int lane,
    int player,
    u32 hm,
    u32 hp,
    u32 hs,
    u32 hz,
    int n_meld,
    int last_tile,
    bool riichi,
    bool is_ron,
    int prevalent_wind,
    int seat_wind,
    const i8* dora,
    bool use_red_fives,
    bool enable_single_double_yakuman
) {
    i8* const hand37 = sh.hand37[tid];
    expand_hand37(hand37, hm, hp, hs, hz);
    u16* const staged = sh.melds[tid];
#pragma unroll
    for (int m = 0; m < kMaxMelds; ++m) {
        // Meld words live one AoSoA field apart, not one element apart.
        staged[m] = batch.melds[aosoa_idx(lane, 16, player * kMaxMelds + m)];
    }
    return yaku_evaluate(
        tables,
        hand37,
        staged,
        n_meld,
        last_tile,
        riichi,
        is_ron,
        prevalent_wind,
        seat_wind,
        dora,
        use_red_fives,
        nullptr,
        enable_single_double_yakuman
    );
}

__device__ __forceinline__ bool cw_has_type(u32 lo, u32 hi2, int type) {
    if (type < 32) {
        return ((lo >> static_cast<u32>(type)) & 1U) != 0U;
    }
    return ((hi2 >> static_cast<u32>(type - 32)) & 1U) != 0U;
}

// Writes one 96-bit legal row in action-bit space. Claim-only rows shift the
// result of get_claim left by 10, because action 74 is bit 10 of the third word.
__device__ __forceinline__ void write_mask_row(
    const DeviceBatch& batch,
    int lane,
    int player,
    u32 m0,
    u32 m1,
    u32 m2
) {
    u32* const row = batch.pmask + aosoa_idx(lane, 12, player * 3);
    row[0] = m0;
    row[32] = m1;
    row[64] = m2;
}

__device__ __forceinline__ int claim_priority_of(u32 c) {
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

// `next_meld_player`: RON, then OPEN_KAN, then PON, then CHI, ties broken by the
// nearest seat after the discarder (the multi-ron rule).
__device__ __forceinline__ int next_meld_with_ron(u32 claim_lo, u32 claim_hi, int discarded) {
    int best_p = 0;
    int best_prio = -1;
#pragma unroll
    for (int p = 0; p < kPlayers; ++p) {
        const int pr = claim_priority_of(get_claim(claim_lo, claim_hi, p));
        if (pr > best_prio) {
            best_prio = pr;
            best_p = p;
        }
    }
    int ron_count = 0;
#pragma unroll
    for (int p = 0; p < kPlayers; ++p) {
        ron_count += ((get_claim(claim_lo, claim_hi, p) & kClaimRonBit) != 0U) ? 1 : 0;
    }
    if (ron_count > 1) {
        int best_distance = 1 << 30;
#pragma unroll
        for (int p = 0; p < kPlayers; ++p) {
            if ((get_claim(claim_lo, claim_hi, p) & kClaimRonBit) == 0U) {
                continue;
            }
            const int distance = (p - discarded + kPlayers) % kPlayers;
            if (distance < best_distance) {
                best_distance = distance;
                best_p = p;
            }
        }
    }
    return best_p;
}

// `claims_open_to`: the subset of a claimant's row it may answer now. RON
// outranks every call; PON/OPEN_KAN wait for another player's RON; CHI also
// waits for PON. A RON row collapses to RON + PASS.
__device__ __forceinline__ u32 open_claims_with_ron(u32 claim_lo, u32 claim_hi, int player) {
    u32 other_ron = 0U;
    u32 other_pon = 0U;
#pragma unroll
    for (int p = 0; p < kPlayers; ++p) {
        if (p == player) {
            continue;
        }
        const u32 row = get_claim(claim_lo, claim_hi, p);
        other_ron |= row & kClaimRonBit;
        other_pon |= row & kClaimPonKanBits;
    }
    u32 out = get_claim(claim_lo, claim_hi, player);
    if (other_ron != 0U) {
        out &= ~kClaimPonKanBits;
    }
    if ((other_ron | other_pon) != 0U) {
        out &= ~kClaimChiBits;
    }
    if ((out & kClaimRonBit) != 0U) {
        out &= kClaimRonBit | kClaimPassBit;
    }
    return out;
}

}  // namespace mahcu::fast
