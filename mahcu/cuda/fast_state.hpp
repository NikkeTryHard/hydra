// Compact AoSoA-32 device state and SWAR bit-packed hand helpers for fast
// CUDA self-play.
//
// Layout rationale:
// - The Hot fields live in a warp-interleaved AoSoA-32 layout:
//   [warp][field][lane32]. Every warp load or store is then a single coalesced
//   128-byte cache-line transaction, and adjacent deck, river, and history
//   indices share L1 cache lines.
// - Each player's 37-face hand fits in 4 u32 words: 3 suits (9 ranks x 3-bit
//   folded counts in bits 0..26, suit tile sum in bits 27..31) plus 1 honors
//   word (7 honors x 3-bit counts in bits 0..20, 3 red-five flags in bits
//   21..23, meld_count in bits 24..26, n_kan in bits 27..29).
// - All hot state, 156 bytes per game, stays in registers across a fast-path
//   burst in fast_hot.cu. Rare transitions, about 1.6% of decisions, spill into
//   a compacted cold queue that fast_cold.cu resolves with the exact reference
//   rules.
#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

#include "mahcu/action.hpp"
#include "mahcu/common.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/river.hpp"
#include "mahcu/state.hpp"
#include "mahcu/swar_hand.hpp"
#include "mahcu/tables.hpp"
#include "mahcu/wall.hpp"

namespace mahcu {
struct EngineConfig;
}

namespace mahcu::fast {

// Indices inside the AoSoA-32 hot buffer (`u32 hot[warp][kHotWords][32]`).
enum HotWord : int {
    kHandM0 = 0,
    kHandM1 = 1,
    kHandM2 = 2,
    kHandM3 = 3,
    kHandP0 = 4,
    kHandP1 = 5,
    kHandP2 = 6,
    kHandP3 = 7,
    kHandS0 = 8,
    kHandS1 = 9,
    kHandS2 = 10,
    kHandS3 = 11,
    kHandZ0 = 12,
    kHandZ1 = 13,
    kHandZ2 = 14,
    kHandZ3 = 15,
    kCanWinLo0 = 16,
    kCanWinLo1 = 17,
    kCanWinLo2 = 18,
    kCanWinLo3 = 19,
    kRiverMaskLo0 = 20,
    kRiverMaskLo1 = 21,
    kRiverMaskLo2 = 22,
    kRiverMaskLo3 = 23,
    // bits 0..7: can_win[0..3] bits 32..33 (2b each)
    // bits 8..15: river_mask[0..3] bits 32..33 (2b each)
    // bits 16..23: last_yaku_tile (signed i8, -1 if none)
    // bits 24..31: last_yaku_next_tile (signed i8, -1 if none)
    kHiMasksAndYaku = 24,
    kEnvMask0 = 25,
    kEnvMask1 = 26,
    kEnvMask2 = 27,
    // Packed 11-bit claim masks per player. Bits 0 through 10 map to actions 74
    // through 84:
    // claim_lo: p0 in 0..10, p1 in 16..26
    // claim_hi: p2 in 0..10, p3 in 16..26
    kClaimLo = 28,
    kClaimHi = 29,
    // 8 x 4-bit player flags:
    // 0..3 riichi, 4..7 riichi_declared, 8..11 double_riichi, 12..15 ippatsu,
    // 16..19 furiten_by_discard, 20..23 furiten_by_pass, 24..27 is_hand_concealed,
    // 28..31 has_won
    kFlags0 = 30,
    // 0..3 nagashi, 4..7 pending_winners, 8..9 current_player, 10..11 dealer,
    // 12..14 last_player+1, 15..20 last_draw+1, 21..26 target+1,
    // 27 draw_next, 28 kan_declared, 29 can_after_kan, 30 is_haitei,
    // 31 is_abortive_draw_normal
    kFlags1 = 31,
    // 0..7 next_deck_ix (i8), 8..15 last_deck_ix (i8), 16..23 round_step (u8),
    // 24..26 n_kan_doras (0..4), 27 terminated_round, 28 terminated, 29 truncated,
    // 30 history_overflow, 31 can_robbing_kan
    kRoundPack = 32,
    // 0..4 disc_cnt[0], 5..9 disc_cnt[1], 10..14 disc_cnt[2], 15..19 disc_cnt[3],
    // 20..23 score_ge_10[0..3], 24..27 has_pon[0..3], 28 yaku_stale,
    // 29..31 cold_mode (see ColdMode)
    kDiscAndMeta = 33,
    // 4 x u8 first_river_tile (0xFF if none)
    kFirstRiver = 34,
    kRngLo = 35,
    kRngHi = 36,
    kStepCount = 37,
    kDecDone = 38,
    kColdAction = 39,
    kHotWords = 40,
};

enum ColdMode : u32 {
    kColdNone = 0U,
    kColdFullStep = 1U,
    kColdAdvanceOnly = 2U,
    kColdResetOnly = 3U,
    kColdWallEmpty = 4U,
    kColdKan = 5U,
    // A discard whose hand or next draw needs the yaku judgement; the native
    // `fast_yaku_discard_kernel` commits it, and bounces back to kColdFullStep
    // whenever a claim, riichi or wall condition is outside its envelope.
    kColdYakuDiscard = 6U,
    // A terminated game that still needs a decision: the exact `reset_with_seed`
    // replay runs in the reset kernel, so the next burst steps the new game.
    kColdNewGameReset = 7U,
};

// Cold metadata per game: never read or written by the hot fast-path kernel.
// Explicit 8-byte alignment + exact field offset assertions guarantee fast_reset.cu's
// 21 x u64 word-packed loads/stores via std::memcpy stay aligned and UB-free.
struct alignas(8) ColdMeta {
    i32 score[kPlayers];
    i32 order_points[kPlayers];
    float rewards[kPlayers];
    float pending_rewards[kPlayers];
    i32 honba;
    u32 deal;
    i8 dora_indicators[kMaxDoraIndicators];
    i8 ura_dora_indicators[kMaxDoraIndicators];
    i8 init_wind[kPlayers];
    i8 seat_wind[kPlayers];
    i8 round;
    i8 round_limit;
    i8 kyotaku;
    i8 dummy_count;
    u8 has_yaku[kPlayers][2];
    i32 fan[kPlayers][2];
    i32 fu[kPlayers][2];
};

static_assert(sizeof(ColdMeta) == 168U, "ColdMeta must stay 168 bytes (21 x u64)");
static_assert(alignof(ColdMeta) == 8U, "ColdMeta must stay 8-byte aligned for u64 word I/O");
static_assert(offsetof(ColdMeta, score) == 0U);
static_assert(offsetof(ColdMeta, order_points) == 16U);
static_assert(offsetof(ColdMeta, rewards) == 32U);
static_assert(offsetof(ColdMeta, pending_rewards) == 48U);
static_assert(offsetof(ColdMeta, honba) == 64U);
static_assert(offsetof(ColdMeta, deal) == 68U);
static_assert(offsetof(ColdMeta, dora_indicators) == 72U);
static_assert(offsetof(ColdMeta, ura_dora_indicators) == 77U);
static_assert(offsetof(ColdMeta, init_wind) == 82U);
static_assert(offsetof(ColdMeta, seat_wind) == 86U);
static_assert(offsetof(ColdMeta, round) == 90U);
static_assert(offsetof(ColdMeta, round_limit) == 91U);
static_assert(offsetof(ColdMeta, kyotaku) == 92U);
static_assert(offsetof(ColdMeta, dummy_count) == 93U);
static_assert(offsetof(ColdMeta, has_yaku) == 94U);
static_assert(offsetof(ColdMeta, fan) == 104U);
static_assert(offsetof(ColdMeta, fu) == 136U);

// Device pointer bundle passed by value to hot and cold kernels.
struct DeviceBatch {
    u32* MAHCU_RESTRICT hot;  // [num_warps][kHotWords][32]
    u32* MAHCU_RESTRICT pmask;  // [num_warps][12][32]  (4 players x 3 u32)
    u8* MAHCU_RESTRICT deck;  // [games][kDeckStride] game-major wall
    u16* MAHCU_RESTRICT river;  // [num_warps][96][32]  (4 players x 24)
    u16* MAHCU_RESTRICT history;  // [num_warps][200][32]
    u16* MAHCU_RESTRICT melds;  // [num_warps][16][32]  (4 players x 4)
    ColdMeta* MAHCU_RESTRICT cold;  // [games]
    int* MAHCU_RESTRICT cold_queue;  // [games]
    u32* MAHCU_RESTRICT cold_count;  // [1]
    int* MAHCU_RESTRICT reset_queue;  // [games]
    u32* MAHCU_RESTRICT reset_count;  // [1]
    int* MAHCU_RESTRICT kan_queue;  // [games]
    u32* MAHCU_RESTRICT kan_count;  // [1]
    // Discards bounced to the yaku look-ahead. They live in their own queue so
    // the commit kernel never scans (or skips) unrelated cold entries and so
    // the kernel overlaps the round-reset branch.
    int* MAHCU_RESTRICT yaku_queue;  // [games]
    u32* MAHCU_RESTRICT yaku_count;  // [1]
    u32* MAHCU_RESTRICT unfinished;  // [1]
    u32* MAHCU_RESTRICT next_warp;  // [1] persistent warp work counter
    const u64* MAHCU_RESTRICT
        lane_seeds;  // optional [games] per-lane wall seeds (nullptr -> lane_seed)
    int games;
};

MAHCU_HD MAHCU_INLINE u64 resolve_lane_seed(const DeviceBatch& batch, u64 base_seed, int lane) {
    return (batch.lane_seeds != nullptr) ? batch.lane_seeds[lane] : lane_seed(base_seed, lane);
}

MAHCU_HD MAHCU_INLINE u32 aosoa_idx(int lane, int stride, int field) {
    const u32 warp = static_cast<u32>(lane) >> 5U;
    const u32 l = static_cast<u32>(lane) & 31U;
    return ((warp * static_cast<u32>(stride) + static_cast<u32>(field)) << 5U) | l;
}

// The wall is the one array a single lane rewrites in one go, so it is stored
// game-major instead of warp-interleaved: one game owns a contiguous, 16-byte
// aligned 144-byte run (36 whole u32 words, 5 cache sectors). The hot/kan
// readers still touch one random byte per lane, which costs the same one
// sector it cost in the AoSoA column layout, while a reset that rebuilds a
// whole wall drops from 136 scattered sector stores to 5.
inline constexpr int kDeckStride = 144;
static_assert(kDeckStride >= kPhysicalTiles, "deck stride must hold the whole wall");
static_assert(kDeckStride % 16 == 0, "deck stride must keep 16-byte alignment");

MAHCU_HD MAHCU_INLINE std::size_t deck_idx(int lane, int i) {
    return static_cast<std::size_t>(lane) * static_cast<std::size_t>(kDeckStride) +
        static_cast<std::size_t>(i);
}

// The SWAR hand helpers live in the shared device-safe header so the reference
// hand queries and these kernels use one definition.
using swar::fast_can_win_mask;
using swar::fast_can_win_slow;
using swar::fast_kokushi_candidate;
using swar::fast_prove_not_riichi;
using swar::fast_suit_melds_known;
using swar::ldg_hand_melds;
using swar::ldg_suit_flags;
using swar::mod3_small;
using swar::pack7_step3;
using swar::pack9_step3;
using swar::pack_hand37;
using swar::popcnt32;
using swar::suit_code_from_word;
using swar::table_ldg;
using swar::table_ldg_u8;

MAHCU_HD MAHCU_INLINE int ctz32(u32 x) {
#ifdef __CUDA_ARCH__
    return __ffs(static_cast<int>(x)) - 1;
#else
    return x != 0U ? __builtin_ctz(x) : -1;
#endif
}

MAHCU_HD MAHCU_INLINE int ctz64(u64 x) {
#ifdef __CUDA_ARCH__
    return __ffsll(static_cast<long long>(x)) - 1;
#else
    return x != 0ULL ? __builtin_ctzll(x) : -1;
#endif
}

// Pack action_history entry into u16:
// bits 0..6: history_action (0..86), bits 7..8: tsumogiri+1 (0..2), bits 9..10: player (0..3).
MAHCU_HD MAHCU_INLINE u16 pack_history_entry(int player, int action, int tsumogiri) {
    return static_cast<u16>(
        (static_cast<u32>(player) << 9U) | (static_cast<u32>(tsumogiri + 1) << 7U) |
        static_cast<u32>(action & 0x7F)
    );
}

// Exact bit-for-bit equivalent of choose_self_play_action on a 96-bit mask.
// Selects the winning 32-bit word via branchless ALU-Lite selects so only one
// half-rate ctz32 (BREV+FLO) executes per decision.
MAHCU_HD MAHCU_INLINE int choose_action_bitmask(u32 m0, u32 m1, u32 m2, WallRng& rng) {
    // kActionTsumo = 73 (bit 9 of m2), kActionRon = 74 (bit 10 of m2)
    constexpr u32 kWinBits = (1U << (kActionTsumo - 64)) | (1U << (kActionRon - 64));
    if ((m2 & kWinBits) != 0U) {
        return ((m2 & (1U << (kActionTsumo - 64))) != 0U) ? kActionTsumo : kActionRon;
    }
    const u32 start = rng_below(rng, static_cast<u32>(kMaxActions));
    const u32 a0 = (start < 32U) ? (m0 & (~0U << start)) : 0U;
    const u32 a1 = (start < 32U) ? m1 : ((start < 64U) ? (m1 & (~0U << (start - 32U))) : 0U);
    const u32 a2 = (start < 64U) ? m2 : (m2 & (~0U << (start - 64U)));
    u32 w = m2;
    int base = 64;
    if (m1 != 0U) {
        w = m1;
        base = 32;
    }
    if (m0 != 0U) {
        w = m0;
        base = 0;
    }
    if (a2 != 0U) {
        w = a2;
        base = 64;
    }
    if (a1 != 0U) {
        w = a1;
        base = 32;
    }
    if (a0 != 0U) {
        w = a0;
        base = 0;
    }
    return (w != 0U) ? (base + ctz32(w)) : 0;
}

// Bitmask helpers for the 11-bit four-player claim masks. Actions 74 through 84
// map to bits 0 through 10.
inline constexpr u32 kClaimRonBit = 1U << 0U;  // 74
inline constexpr u32 kClaimPonBit = 1U << 1U;  // 75
inline constexpr u32 kClaimPonRedBit = 1U << 2U;  // 76
inline constexpr u32 kClaimOpenKanBit = 1U << 3U;  // 77
inline constexpr u32 kClaimChiBits = 0x3F0U;  // bits 4..9 = 78..83
inline constexpr u32 kClaimPassBit = 1U << 10U;  // 84
inline constexpr u32 kClaimPonKanBits = kClaimPonBit | kClaimPonRedBit | kClaimOpenKanBit;

MAHCU_HD MAHCU_INLINE u32 get_claim(u32 claim_lo, u32 claim_hi, int p) {
    const u32 w = (p < 2) ? claim_lo : claim_hi;
    return (w >> ((p & 1) * 16)) & 0x7FFU;
}

MAHCU_HD MAHCU_INLINE void set_claim(u32& claim_lo, u32& claim_hi, int p, u32 val) {
    const u32 shift = static_cast<u32>((p & 1) * 16);
    const u32 mask = ~(0x7FFU << shift);
    if (p < 2) {
        claim_lo = (claim_lo & mask) | ((val & 0x7FFU) << shift);
    } else {
        claim_hi = (claim_hi & mask) | ((val & 0x7FFU) << shift);
    }
}

// Native zero-spill round reset: haitei discards, finished games that still owe
// a decision, and terminal game ends; queued by the hot kernel.
void launch_fast_round_reset(
    DeviceBatch batch,
    Tables tables,
    u64 base_seed,
    const EngineConfig& config,
    cudaStream_t stream
);
void launch_fast_kan(DeviceBatch batch, Tables tables, cudaStream_t stream);
// Native commit for the discard decisions the hot kernel bounces to the yaku
// look-ahead; rewrites its own queue entries in place.
void launch_fast_yaku_discard(
    DeviceBatch batch,
    Tables tables,
    const EngineConfig& config,
    cudaStream_t stream
);
void launch_fast_reset(
    DeviceBatch batch,
    u64 base_seed,
    Tables tables,
    const EngineConfig& config,
    cudaStream_t stream
);
// Native zero-spill initial reset; lanes it cannot prove safe are bounced into
// the cold queue and resolved by `launch_fast_reset_fallback`.
void launch_fast_init_reset(
    DeviceBatch batch,
    Tables tables,
    u64 base_seed,
    i8 round_limit,
    cudaStream_t stream
);
void launch_fast_reset_fallback(
    DeviceBatch batch,
    u64 base_seed,
    Tables tables,
    const EngineConfig& config,
    cudaStream_t stream
);
void launch_pack_states(
    const State* states,
    const u32* deals,
    u64 base_seed,
    DeviceBatch batch,
    cudaStream_t stream
);
void launch_unpack_states(
    DeviceBatch batch,
    State* states,
    u32* deals,
    Tables tables,
    const EngineConfig& config,
    cudaStream_t stream
);
void launch_fast_hot_burst(
    DeviceBatch batch,
    Tables tables,
    int target_decisions,
    int burst_limit,
    u64 base_seed,
    bool init_rng,
    cudaStream_t stream
);
void launch_fast_cold_step(
    DeviceBatch batch,
    Tables tables,
    const EngineConfig& config,
    u64 base_seed,
    int target_decisions,
    cudaStream_t stream
);
void launch_fast_drain_stragglers(
    DeviceBatch batch,
    Tables tables,
    const EngineConfig& config,
    u64 base_seed,
    int target_decisions,
    cudaStream_t stream
);
// One externally supplied action per lane, entirely on FastBatch: the hot
// kernel applies legal actions in registers and only rare transitions reach
// the cold kernel, which still applies the same external action afterwards.
void launch_fast_hot_external_step(
    DeviceBatch batch,
    Tables tables,
    const i32* actions,
    cudaStream_t stream
);
void launch_fast_hot_cohort_step(
    DeviceBatch batch,
    Tables tables,
    const i32* actions,
    cudaStream_t stream
);
void launch_fast_cold_external_step(
    DeviceBatch batch,
    Tables tables,
    const EngineConfig& config,
    u64 base_seed,
    const i32* actions,
    cudaStream_t stream
);

}  // namespace mahcu::fast
