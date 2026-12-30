// Shared flags and device helpers for the register-resident hot self-play kernel.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "../fast_hand.hpp"
#include "../fast_launch.hpp"
#include "../fast_sh_hand.hpp"
#include "../fast_state.hpp"

namespace mahcu::fast {

constexpr unsigned int kHotBlockThreads = kShHandThreads;
// Packed into the existing `init_flags` kernel argument (zero extra params):
// bit 0 = init_rng, bit 1 = enable_special_abortive_draw, bit 2 = enable_nagashi_mangan,
// bit 3 = per_seat_draw_queues, bit 4 = enable_kan_dora, bit 5 = enable_ura_dora,
// bit 6 = use_red_fives.
constexpr int kHotFlagInitRng = 1 << 0;
constexpr int kHotFlagSpecialAbort = 1 << 1;
constexpr int kHotFlagNagashi = 1 << 2;
inline constexpr u32 kHotFlagPerSeatQueues = 1U << 3U;
constexpr int kHotFlagKanDora = 1 << 4;
constexpr int kHotFlagUraDora = 1 << 5;
constexpr int kHotFlagRedFives = 1 << 6;

int pack_hot_init_flags(bool init_rng, const RuleConfig& rules, bool per_seat_draw_queues = false) {
    return (init_rng ? kHotFlagInitRng : 0) |
        (rules.enable_special_abortive_draw ? kHotFlagSpecialAbort : 0) |
        (rules.enable_nagashi_mangan ? kHotFlagNagashi : 0) |
        (per_seat_draw_queues ? static_cast<int>(kHotFlagPerSeatQueues) : 0) |
        (rules.enable_kan_dora ? kHotFlagKanDora : 0) |
        (rules.enable_ura_dora ? kHotFlagUraDora : 0) |
        (rules.use_red_fives ? kHotFlagRedFives : 0);
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
// Hopper sm_90a reaches 48+ regs right at 20 blocks/SM; 16 blocks/SM gives
// 64 regs/thr with zero local spills (32 warps/SM, 1,824 resident blocks on H100).
constexpr int kHotMinBlocksPerSm = 16;
#else
// Blackwell sm_120a keeps 20 blocks/SM (48 regs/thr, 40 warps/SM, STACK: 0).
constexpr int kHotMinBlocksPerSm = 20;
#endif

// On the hot path (no Ron claims), at most one seat can hold Pon/OpenKan (only
// 3 copies of the discarded tile remain) and find_next_meld dispatches Pon/Kan
// strictly before Chi, so the active claimant's open row is its full claim row.
__device__ __forceinline__ u32 open_claims_no_ron(u32 claim_lo, u32 claim_hi, int player) {
    return get_claim(claim_lo, claim_hi, player);
}

template <bool kPerSeat>
__device__ __forceinline__ int hot_peek_draw_tile(
    const DeviceBatch& batch,
    int lane,
    int next_deck_ix,
    int last_deck_ix,
    u32 flags1,
    int draw_p
) {
    const u8* const dk = batch.deck + deck_idx(lane, 0);
    if constexpr (!kPerSeat) {
        return static_cast<int>(__ldg(dk + next_deck_ix));
    } else {
        const int dealer = static_cast<int>((flags1 >> 10U) & 3U);
        const int ix = peek_seat_draw_ix(dk, dk + kDeckSeatCntOff, dealer, draw_p, last_deck_ix);
        return static_cast<int>(dk[ix]);
    }
}

template <bool kPerSeat>
__device__ __forceinline__ void hot_commit_seat_draw(
    const DeviceBatch& batch,
    int lane,
    int last_deck_ix,
    u32 flags1,
    int draw_p
) {
    if constexpr (kPerSeat) {
        u8* const dk = batch.deck + deck_idx(lane, 0);
        const int dealer = static_cast<int>((flags1 >> 10U) & 3U);
        const int ix = peek_seat_draw_ix(dk, dk + kDeckSeatCntOff, dealer, draw_p, last_deck_ix);
        dk[ix] = kDrawnDeckSentinel;
        dk[kDeckSeatCntOff + draw_p] = static_cast<u8>(dk[kDeckSeatCntOff + draw_p] + 1U);
    }
}

__device__ __forceinline__ void write_pmask_row(
    const DeviceBatch& batch,
    int lane,
    int p,
    u32 m0,
    u32 m1,
    u32 m2
) {
    u32* const row = batch.pmask + aosoa_idx(lane, 12, p * 3);
    row[0] = m0;
    row[32] = m1;
    row[64] = m2;
}

}  // namespace mahcu::fast
