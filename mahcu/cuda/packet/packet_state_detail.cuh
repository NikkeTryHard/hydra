// Shared packet scratch layout, KeptState accessors, and candidate helpers.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "mahcu/engine.hpp"
#include "mahcu/token_wire.hpp"
#include "mahcu/wall.hpp"

namespace mahcu::cuda_detail {

constexpr int kPacketWarpsPerBlock = 8;
constexpr unsigned int kPacketBlockThreads = static_cast<unsigned int>(kPacketWarpsPerBlock * 32);
constexpr int kMaxPublicCandidates =
    kPlayers * kMaxRiverTiles + kPlayers * kMaxMelds * 4 + kMaxDoraIndicators;  // 96 + 64 + 5 = 165
constexpr u64 kEmptyTopKey = ~0ULL;
constexpr u64 kSortKeyMask = (1ULL << 39U) - 1ULL;
constexpr int kTokRowU32Stride = 25;  // 24 active u32 (48 u16) + 1 padding u32 for 0 bank conflicts

constexpr u8 kMeldFlagEmpty = 1U << 0U;
constexpr u8 kMeldFlagChi = 1U << 1U;
constexpr u8 kMeldFlagPon = 1U << 2U;
constexpr u8 kMeldFlagOpenKan = 1U << 3U;
constexpr u8 kMeldFlagAnkan = 1U << 4U;
constexpr u8 kMeldFlagKakan = 1U << 5U;
constexpr u8 kMeldFlagContainsRed = 1U << 6U;
constexpr u8 kMeldFlagTargetRed = 1U << 7U;

// Packed booleans held in `KeptState::flags`. Only `kan_declared` and the
// drawn-tile flags are sparse; keeping them in one word keeps `KeptState`
// within 192 B, so the per-warp scratch stays small enough for five blocks
// (40 warps) per SM.
constexpr u8 kKeptActive = 1U << 0U;
constexpr u8 kKeptDiscardNode = 1U << 1U;
constexpr u8 kKeptDrawnPresent = 1U << 2U;
constexpr u8 kKeptDrawnRed = 1U << 3U;
constexpr u8 kKeptKanDeclared = 1U << 4U;
constexpr u8 kKeptOfferedDrawn = 1U << 5U;
constexpr u8 kKeptRoundStart = 1U << 6U;
constexpr u8 kKeptPublicView = 1U << 7U;

struct KeptState {
    u64 top32_33[2][4];
    i32 score[kPlayers];
    i32 honba;
    i32 next_deck_ix;
    u32 legal[3];
    u32 pon_lo;
    u32 pon_hi;
    u32 flags0;
    u8 hand[(kTileTypes + 1) / 2];  // two 4-bit face counts per byte (counts are 0..4)
    u8 red[3];
    i8 dora[kMaxDoraIndicators];
    i8 init_wind[kPlayers];
    i8 seat_wind[kPlayers];
    i8 riichi_decl[kPlayers];
    i8 meld_counts[kPlayers];
    i8 n_kan[kPlayers];
    u8 last_public[kPlayers];
    u8 last_discard[kPlayers];
    u8 last_call[kPlayers];
    u8 last_riichi[kPlayers];
    u8 pub_cnt32_33[2];
    u8 pub_red32_33[2];
    i8 cur;
    i8 dealer;
    i8 last_draw;
    i8 last_player;
    i8 target;
    i8 round;
    i8 kyotaku;
    i8 last_deck_ix;
    u8 flags;  // kKept* bits
    i8 drawn_face;
};

struct Phase1Buf {
    fast::GameView view;

    // `cand` (Phase 0 hot-word staging, Phase 1d/1e candidates) and `hist`
    // (Phase 0 staged history, Phase 1b scan) never hold live data at the same
    // time:
    //   Phase 0 step 1 stages the 40 hot words in `hc.cand`
    //   Phase 0 step 2 reads them out and `__syncthreads()`s (syncwarp for the
    //   StateViewLoader path)
    //   Phase 0 step 3 writes `hc.hist`
    //   Phase 1b reads `hc.hist` and `__syncwarp()`s
    //   Phase 1d writes `hc.cand`, Phase 1e reads `hc.cand`
    // Aliasing them keeps the 400 B history out of the per-warp footprint.
    union {
        u16 hist[kActionHistoryLength];
        u64 cand[kMaxPublicCandidates];
    } hc;

    u8 discard_pos[kPlayers * kMaxRiverTiles];
    u8 creation_pos[kPlayers * kMaxMelds];
    u8 kakan_pos[kPlayers * kMaxMelds];
    u8 meld_call[kPlayers * kMaxMelds];
    u8 meld_called_exp[kPlayers * kMaxMelds];
    u8 meld_source_abs[kPlayers * kMaxMelds];
    u8 meld_called_drawn[kPlayers * kMaxMelds];
    u8 meld_flags[kPlayers * kMaxMelds];
    u8 meld_kind[kPlayers * kMaxMelds];
    u8 meld_count[kPlayers * kMaxMelds];
    i8 meld_target[kPlayers * kMaxMelds];
    i8 meld_low[kPlayers * kMaxMelds];
    i8 meld_chi_idx[kPlayers * kMaxMelds];
    u8 meld_action[kPlayers * kMaxMelds];
};

struct Phase2Buf {
    u32 tok_u32[16][kTokRowU32Stride];
    u32 comp_dec_idx;
    u32 comp_act_off;
    u32 comp_legal_cnt;
};

struct alignas(16) PacketScratch {
    KeptState kept;

    union {
        Phase1Buf p1;
        Phase2Buf p2;
    } buf;
};

static_assert(
    sizeof(Phase1Buf::hc.cand) >= fast::kViewScratchWords * sizeof(u32),
    "hc.cand must be large enough to alias fast loader scratch"
);
static_assert(
    sizeof(Phase1Buf::hc.hist) >= kActionHistoryLength * sizeof(std::uint16_t),
    "hc.hist must hold the full action history"
);
static_assert(sizeof(PacketScratch) % 16 == 0, "PacketScratch must be 16-byte aligned");
// Eight warps per block times 2,160 bytes (the true size) is 17,280 bytes of
// static shared memory per block; the guard below allows headroom up to 2,208
// bytes per warp, or 17,664 bytes. Five blocks (5 x 256 = 1,280 threads, 83.3%
// occupancy of 1,536) need 5 x (17,280 + 1,024 reserve) = 91,520 bytes, within
// the 102,400 bytes available, so the 100 KiB carveout the launchers request
// holds five blocks. The dominant member is the 165-entry candidate array at
// 1,320 bytes. tok_u32 needs only 1,600 bytes because two lanes share each row,
// so the union stays candidate-bound.
// Phase 3 stages one batch of action descriptors in the Phase 1/2 union, which is
// dead by then. buf sits at offset 184 of PacketScratch, eight bytes off a
// 16-byte boundary, so the staging base is bumped by eight bytes to align the
// 128-bit shared accesses. Each action occupies 20 u32 (80 bytes), or five int4
// quads. With a stride of 20 u32, consecutive lanes land on bank groups
// 0,20,8,28,16,4,24,12, so each eight-lane phase covers eight distinct four-bank
// groups on STS.128, and neither the store side nor the load side has a bank
// conflict.
constexpr int kDescQuadsPerAction = 4;
constexpr int kDescStageStrideU32 = 20;
constexpr int kDescStageStrideQuads = kDescStageStrideU32 / 4;
constexpr int kDescActionsPerBatch = 24;  // 24 * 80 B = 1,920 B of the 1,976 B union
constexpr std::size_t kPhase3BufOff = offsetof(PacketScratch, buf);
constexpr std::size_t kPhase3AlignPad = (16U - (kPhase3BufOff & 15U)) & 15U;
static_assert(
    sizeof(PacketScratch) - kPhase3BufOff - kPhase3AlignPad >=
        kDescActionsPerBatch * kDescStageStrideU32 * sizeof(u32),
    "Phase 3 staging must fit inside the Phase 1/2 union"
);

static_assert(sizeof(KeptState) <= 192, "KeptState must stay within 192 bytes");
static_assert(sizeof(PacketScratch) <= 2208, "PacketScratch must stay within 2,208 bytes");
static_assert(
    (kTokenFloats * sizeof(std::uint16_t)) % 16 == 0,
    "Token buffer must be 16-byte aligned for uint4 stores"
);
static_assert(
    (kActionDescriptorInts * sizeof(std::int32_t)) % 16 == 0,
    "Descriptor buffer must be 16-byte aligned for int4 stores"
);

__device__ __forceinline__ u16 f32_to_bf16(float value) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(value));
}

// Pack a public candidate into one u64:
// - bits 58..63: face (0..33)
// - bits 31..38: exposure (0..201)
// - bits 23..30: call (0..200)
// - bits 20..22: origin (3..5)
// - bits 17..19: owner_abs (0..4)
// - bits 14..16: source_abs (0..4)
// - bits 10..13: kind (0..13)
// - bit  9     : drawn (0..1)
// - bit  8     : red (0..1)
// - bits 0..7  : candidate_index (0..164)
// Bits 0..38 match `public_copy_less` lexicographic order identically.
__device__ __forceinline__ u64 pack_public_candidate(
    int face,
    int exposure,
    int call,
    int origin,
    int owner_abs,
    int source_abs,
    int kind,
    bool drawn,
    bool red,
    int cand_index
) {
    return (static_cast<u64>(face) << 58U) | (static_cast<u64>(exposure) << 31U) |
        (static_cast<u64>(call) << 23U) | (static_cast<u64>(origin) << 20U) |
        (static_cast<u64>(owner_abs) << 17U) | (static_cast<u64>(source_abs) << 14U) |
        (static_cast<u64>(kind) << 10U) | (static_cast<u64>(drawn ? 1U : 0U) << 9U) |
        (static_cast<u64>(red ? 1U : 0U) << 8U) | static_cast<u64>(cand_index);
}

__device__ __forceinline__ void insert_top4(u64& t0, u64& t1, u64& t2, u64& t3, u64 key) {
    if (key < t3) {
        t3 = key;
        if (t3 < t2) {
            const u64 tmp = t2;
            t2 = t3;
            t3 = tmp;
        }
        if (t2 < t1) {
            const u64 tmp = t1;
            t1 = t2;
            t2 = tmp;
        }
        if (t1 < t0) {
            const u64 tmp = t0;
            t0 = t1;
            t1 = tmp;
        }
    }
}

__device__ __forceinline__ bool kept_legal(const KeptState& k, int action) {
    return ((k.legal[action >> 5] >> static_cast<u32>(action & 31)) & 1U) != 0U;
}

__device__ __forceinline__ int kept_hand_count(const KeptState& k, int face) {
    return static_cast<int>((k.hand[face >> 1] >> static_cast<u32>((face & 1) * 4)) & 0xFU);
}

__device__ __forceinline__ int kept_own_red(const KeptState& k, int face) {
    if (!token_wire_detail::is_five_face(face)) {
        return 0;
    }
    return static_cast<int>(k.red[face / 9]);
}

__device__ __forceinline__ int kept_own_black(const KeptState& k, int face) {
    if (face < 0 || face >= kTileTypes) {
        return 0;
    }
    return kept_hand_count(k, face) - kept_own_red(k, face);
}

__device__ __forceinline__ u64 pick_top4(int i, u64 t0, u64 t1, u64 t2, u64 t3) {
    const u64 lo = (i == 0) ? t0 : t1;
    const u64 hi = (i == 2) ? t2 : t3;
    return (i & 2) != 0 ? hi : lo;
}

}  // namespace mahcu::cuda_detail
