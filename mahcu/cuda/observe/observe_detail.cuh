// Shared observation-encoder layout, shanten-DP, and loader helpers.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

#include "../fast_hand.hpp"
#include "../game_view.hpp"
#include "../observe.hpp"
#include "mahcu/action.hpp"
#include "mahcu/common.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/observation.hpp"
#include "mahcu/river.hpp"
#include "mahcu/shanten.hpp"
#include "mahcu/tables.hpp"

namespace mahcu::cuda_detail {

constexpr int kWarpsPerBlock = 8;
constexpr unsigned int kObsBlockThreads = static_cast<unsigned int>(kWarpsPerBlock * 32);
// The block-cooperative staging below assigns eight adjacent threads to each
// game: the low three bits of the index select the thread's slot and the upper
// bits select the game. It relies on eight consecutive games occupying eight
// consecutive AoSoA lanes inside one 32-game AoSoA group.
static_assert(kWarpsPerBlock == 8, "block-cooperative staging assumes eight warps per block");
constexpr u64 kOrphanBitMask = (1ULL << 0) | (1ULL << 8) | (1ULL << 9) | (1ULL << 17) |
    (1ULL << 18) | (1ULL << 26) | (0x7FULL << 27);

// A slim snapshot that holds only the fields this encoder reads. River, melds,
// and history are never buffered; they stream straight from FastBatch or State
// into the observation. That keeps the scratch for eight warps under 19,840
// bytes, so five blocks fit per SM.
struct ObsView {
    i32 score[kPlayers];
    i32 honba;
    i32 next_deck_ix;
    u32 legal[3];
    u32 can_win_lo;
    u32 can_win_hi;
    u32 flags0;
    i8 hand[kTileTypes];
    u8 red[3];
    i8 dora[kMaxDoraIndicators];
    i8 seat_wind[kPlayers];
    u8 discard_counts[kPlayers];
    i8 cur;
    i8 last_draw;
    i8 last_player;
    i8 target;
    i8 round;
    i8 round_limit;
    i8 kyotaku;
    i8 last_deck_ix;
    u8 terminated;
    u8 rstep;  // fast buffer only: number of valid history steps
};

// Per-warp Phase 3 scratch. Aliased with the `seen` counters because those are
// dead once Phase 2's dora increments have been flushed into `Observation`.
struct Phase3Scratch {
    u32 packed_sh[4];
    i32 base_code[4];
    u32 hand_words[4];
    u8 other0[4][5];
    u8 other1[4][5];
};

struct alignas(16) WarpScratch {
    ObsView view;
    alignas(16) unsigned char obs_bytes[sizeof(Observation)];

    union {
        u32 seen[kTileTypes];
        Phase3Scratch p3;
    } s;
};

static_assert(
    sizeof(Observation) % 16 == 0,
    "Observation must be 16-byte aligned for uint4 stores"
);
static_assert(
    sizeof(Observation) >= fast::kViewScratchWords * sizeof(u32),
    "obs_bytes must be large enough to alias fast loader scratch"
);
// 8 warps x 2,352 B = 18,816 B + 1,024 B driver reserve = 19,840 B, so five
// blocks (40 warps, 83.3% theoretical occupancy) are resident per SM.
static_assert(sizeof(WarpScratch) <= 2352, "WarpScratch must fit 8 warps x 5 blocks/SM");
static_assert(
    offsetof(Observation, discard_can_win) % 2 == 0,
    "discard_can_win must be 2-byte aligned"
);
static_assert((kTileTypes * kTileTypes) % 2 == 0, "discard_can_win byte size must be even");
static_assert(sizeof(WarpScratch) % 16 == 0, "WarpScratch must be 16-byte aligned");

// Byte layout of `Observation` the single-pass seed depends on. The seed merges
// the zero fill with the `discard_can_win` -1 fill (1,156 B) and, on the fast
// loader path, drops the `action_history` seed entirely (600 B), because the
// prefill/Step 3 pair writes all of its bytes. Both used to be written twice
// through shared memory.
constexpr int kObsBytes = static_cast<int>(sizeof(Observation));
constexpr int kObsU32s = kObsBytes / 4;
constexpr int kDcwByteBegin = static_cast<int>(offsetof(Observation, discard_can_win));
constexpr int kDcwByteEnd = kDcwByteBegin + static_cast<int>(sizeof(Observation::discard_can_win));
constexpr int kAhByteBegin = static_cast<int>(offsetof(Observation, action_history));
constexpr int kAhByteEnd = kAhByteBegin + static_cast<int>(sizeof(Observation::action_history));
constexpr int kAhWordBegin = kAhByteBegin / 4;
constexpr int kAhWordEnd = kAhByteEnd / 4;

// Word indices of the seeded `Observation` regions. `discard_can_win` is only
// 2-byte aligned, so the two words on its edges hold a single -1 sentinel half
// each; every word strictly inside holds two.
constexpr int kDcwWordLo = kDcwByteBegin / 4;
constexpr int kDcwWordHi = (kDcwByteEnd - 1) / 4;
constexpr int kMeldByteBegin = static_cast<int>(offsetof(Observation, melds));
constexpr int kMeldWordBegin = kMeldByteBegin / 4;
constexpr int kMeldWordEnd = (kMeldByteBegin + static_cast<int>(sizeof(Observation::melds))) / 4;
static_assert(kMeldWordEnd == kAhWordBegin, "melds must end where action_history begins");
static_assert(kMeldWordBegin * 4 == kMeldByteBegin, "melds must be 4-byte aligned");
inline constexpr int kAhWords = kAhWordEnd - kAhWordBegin;

// One seeded 4-byte word of `Observation`, byte-for-byte identical to "store 0
// everywhere, then fill `discard_can_win` with -1", but as a single store.
MAHCU_HD constexpr u32 obs_seed_word(int word) {
    if (word < kDcwWordLo || word > kDcwWordHi) {
        return 0U;
    }
    if (word == kDcwWordLo) {
        return 0xFFFF0000U;
    }
    if (word == kDcwWordHi) {
        return 0x0000FFFFU;
    }
    return 0xFFFFFFFFU;
}

// The vector seed below hard-codes these three facts about the layout.
static_assert(kDcwWordLo == 51 && kDcwWordHi == 340, "vector seed boundary words moved");
static_assert(obs_seed_word(kDcwWordLo) == 0xFFFF0000U, "low edge sentinel changed");
static_assert(obs_seed_word(kDcwWordHi) == 0x0000FFFFU, "high edge sentinel changed");
static_assert(kObsU32s == 524 && kAhWordEnd == 503, "vector seed tail range moved");

// Expands one nibble into four bytes holding 0x00/0x01, little-endian. The
// multiplier scatters the four bits onto byte lanes 0..3 and the mask drops the
// partial products, so this is one multiply plus one AND.
MAHCU_HD __forceinline__ u32 spread_nibble(u32 nibble) {
    return (nibble * 0x00204081U) & 0x01010101U;
}

// The single-pass seed is equivalent to the old three-pass version only if
// every word either lies inside `discard_can_win` at a u16 boundary or is plain
// zero, and if `action_history` is u32 aligned so it can be skipped wholesale.
static_assert(kObsBytes % 4 == 0, "Observation must be a whole number of u32 words");
static_assert(kDcwByteEnd <= kAhByteBegin, "discard_can_win must precede action_history");
static_assert(
    kAhByteBegin % 4 == 0 && kAhByteEnd % 4 == 0,
    "action_history must be 4-byte aligned to be skipped by the seed loop"
);
static_assert(
    sizeof(Observation::discard_can_win) % 2 == 0,
    "discard_can_win is filled in whole u16 sentinels"
);

__device__ __forceinline__ void unpack_shanten_row(u32 packed, u8 w0[5], u8 w1[5]) {
    w0[0] = 0U;
    w1[0] = static_cast<u8>((packed >> 8U) & 3U);
#pragma unroll
    for (int s = 1; s <= 4; ++s) {
        w0[s] = static_cast<u8>(w0[s - 1] + ((packed >> static_cast<u32>((s - 1) * 2)) & 3U));
        w1[s] = static_cast<u8>(w1[s - 1] + ((packed >> static_cast<u32>((4 + s) * 2)) & 3U));
    }
}

__device__ __forceinline__ void merge_shanten_dp(
    const u8 a0[5],
    const u8 a1[5],
    const u8 b0[5],
    const u8 b1[5],
    u8 out0[5],
    u8 out1[5]
) {
#pragma unroll
    for (int s = 0; s <= 4; ++s) {
        u32 best0 = 255U;
        u32 best1 = 255U;
#pragma unroll
        for (int k = 0; k <= s; ++k) {
            const u32 c0 = static_cast<u32>(a0[s - k]) + static_cast<u32>(b0[k]);
            if (c0 < best0) {
                best0 = c0;
            }
            const u32 c1a = static_cast<u32>(a1[s - k]) + static_cast<u32>(b0[k]);
            const u32 c1b = static_cast<u32>(a0[s - k]) + static_cast<u32>(b1[k]);
            const u32 c1 = c1a < c1b ? c1a : c1b;
            if (c1 < best1) {
                best1 = c1;
            }
        }
        out0[s] = static_cast<u8>(best0);
        out1[s] = static_cast<u8>(best1);
    }
}

template <int kTarget>
__device__ __forceinline__ int combine_shanten_fixed(
    const u8 a0[5],
    const u8 a1[5],
    const u8 b0[5],
    const u8 b1[5]
) {
    u32 best = 255U;
#pragma unroll
    for (int k = 0; k <= kTarget; ++k) {
        const u32 c1a = static_cast<u32>(a1[kTarget - k]) + static_cast<u32>(b0[k]);
        const u32 c1b = static_cast<u32>(a0[kTarget - k]) + static_cast<u32>(b1[k]);
        const u32 c1 = c1a < c1b ? c1a : c1b;
        if (c1 < best) {
            best = c1;
        }
    }
    return static_cast<int>(best);
}

// The combine index `target_sets` derives from the game's tile count, hence it
// is warp-uniform: only one arm of this switch ever runs, and inside it every
// `a0`/`a1`/`b0`/`b1` index is a compile-time constant. That is what keeps the
// five-state DP rows in registers — with a runtime bound the compiler has to
// build a select tree per access, which was the single largest cost in the
// per-face pass.
__device__ __forceinline__ int combine_shanten_at_T(
    const u8 a0[5],
    const u8 a1[5],
    const u8 b0[5],
    const u8 b1[5],
    int target_sets
) {
    switch (target_sets) {
        case 0:
            return combine_shanten_fixed<0>(a0, a1, b0, b1);
        case 1:
            return combine_shanten_fixed<1>(a0, a1, b0, b1);
        case 2:
            return combine_shanten_fixed<2>(a0, a1, b0, b1);
        case 3:
            return combine_shanten_fixed<3>(a0, a1, b0, b1);
        default:
            return combine_shanten_fixed<4>(a0, a1, b0, b1);
    }
}

__device__ __forceinline__ void extract_obs_fast(
    const u32* hw,
    const fast::ColdMeta& cm,
    ObsView& v,
    int lane
) {
    const u32 flags1 = hw[fast::kFlags1];
    const u32 rpack = hw[fast::kRoundPack];
    const u32 dmeta = hw[fast::kDiscAndMeta];
    const int cur = static_cast<int>((flags1 >> 8U) & 3U);

    for (int f = lane; f < kTileTypes; f += 32) {
        const int grp = f >= 27 ? 3 : f / 9;
        const int idx = f - grp * 9;
        const u32 w = hw[grp * 4 + cur];
        v.hand[f] = static_cast<i8>((w >> static_cast<u32>(idx * 3)) & 7U);
    }
    if (lane < kPlayers) {
        v.score[lane] = cm.score[lane];
        v.seat_wind[lane] = cm.seat_wind[lane];
        v.discard_counts[lane] = static_cast<u8>((dmeta >> static_cast<u32>(lane * 5)) & 0x1FU);
    }
    if (lane < kMaxDoraIndicators) {
        v.dora[lane] = cm.dora_indicators[lane];
    }
    if (lane < 3) {
        const u32 hz = hw[12 + cur];
        v.red[lane] = static_cast<u8>((hz >> static_cast<u32>(21 + lane)) & 1U);
    }
    if (lane == 0) {
        v.legal[0] = hw[fast::kEnvMask0];
        v.legal[1] = hw[fast::kEnvMask1];
        v.legal[2] = hw[fast::kEnvMask2];
        v.can_win_lo = hw[fast::kCanWinLo0 + cur];
        v.can_win_hi = (hw[fast::kHiMasksAndYaku] >> static_cast<u32>(cur * 2)) & 3U;
        v.flags0 = hw[fast::kFlags0];
        v.honba = cm.honba;
        v.next_deck_ix = static_cast<i32>(static_cast<i8>(rpack & 0xFFU));
        v.cur = static_cast<i8>(cur);
        v.last_player = static_cast<i8>(static_cast<int>((flags1 >> 12U) & 7U) - 1);
        v.last_draw = static_cast<i8>(static_cast<int>((flags1 >> 15U) & 0x3FU) - 1);
        v.target = static_cast<i8>(static_cast<int>((flags1 >> 21U) & 0x3FU) - 1);
        v.round = cm.round;
        v.round_limit = cm.round_limit;
        v.kyotaku = cm.kyotaku;
        v.last_deck_ix = static_cast<i8>((rpack >> 8U) & 0xFFU);
        v.terminated = static_cast<u8>((rpack >> 28U) & 1U);
        v.rstep = static_cast<u8>((rpack >> 16U) & 0xFFU);
    }
}

// Seeds every byte of `Observation` — sentinels and struct padding included — in
// a single pass over the staged buffer. `kBlockCoop` is set by the fast loader,
// whose melds, action_history and seen counters are written by the
// block-cooperative Step 1/Step 3 pair, so those ranges are skipped here: only
// nothing-overwritten regions are seeded, which is what lets Step 2 and Step 3
// run without a barrier between them.
template <bool kBlockCoop>
__device__ __forceinline__ void zero_and_seed_obs(Observation& out, u32* seen, int lane) {
    // 16-byte stores: the sentinel block is one contiguous run of 0xFFFFFFFF
    // words, so the whole seed is three vector fills plus the two half-sentinel
    // words on its edges instead of twelve 4-byte fills.
    auto* vec = reinterpret_cast<uint4*>(&out);
    const uint4 zeros = make_uint4(0U, 0U, 0U, 0U);
    const uint4 ones = make_uint4(~0U, ~0U, ~0U, ~0U);
    u32* const words = reinterpret_cast<u32*>(&out);
    if constexpr (kBlockCoop) {
        // Words [0, 52): padding and the two closed faces of `can_win` are
        // zero, and word 51 holds the first half-sentinel in its high half.
        for (int i = lane; i < 13; i += 32) {
            vec[i] = (i == 12) ? make_uint4(0U, 0U, 0U, 0xFFFF0000U) : zeros;
        }
        // Words [52, 340): wholly inside `discard_can_win`.
        for (int i = lane; i < 72; i += 32) {
            reinterpret_cast<uint4*>(words + 52)[i] = ones;
        }
        if (lane == 0) {
            words[340] = 0x0000FFFFU;
        }
        // Words [503, 524): the tail of the observation after `action_history`.
        for (int i = lane; i < kObsU32s - kAhWordEnd; i += 32) {
            words[kAhWordEnd + i] = 0U;
        }
    } else {
        for (int i = lane; i < kObsU32s / 4; i += 32) {
            vec[i] = (i == 12) ? make_uint4(0U, 0U, 0U, 0xFFFF0000U)
                               : ((i == 85) ? make_uint4(0x0000FFFFU, 0U, 0U, 0U)
                                            : ((i >= 13 && i <= 84) ? ones : zeros));
        }
        // The per-warp path has no Step 1, so its counters start here. The
        // concealed hand is added once at the flush for both paths.
        for (int f = lane; f < kTileTypes; f += 32) {
            seen[f] = 0U;
        }
    }
}

// Writes one meld slot into the observation and bumps the seen counters for
// the tiles it claims. Shared by both loaders so the meld rules stay in one place.
__device__ __forceinline__ void emit_meld(
    u16 meld,
    int row,
    int mslot,
    Observation& out,
    u32* seen
) {
    out.melds[0][row][mslot] = static_cast<i8>(meld_action(meld));
    out.melds[1][row][mslot] = static_cast<i8>(meld_target_tile(meld));
    out.melds[2][row][mslot] = static_cast<i8>(meld_src(meld));
    if (!meld_is_empty(meld)) {
        const int target = meld_target_type(meld);
        if (meld_is_chi(meld)) {
            const int low = clamp_int(target - chi_index(meld_action(meld)), 0, 31);
            atomicAdd(&seen[low], 1U);
            atomicAdd(&seen[low + 1], 1U);
            atomicAdd(&seen[low + 2], 1U);
        } else {
            atomicAdd(&seen[target], meld_is_kan(meld) ? 4U : 3U);
        }
    }
}

__device__ __forceinline__ void count_river_entry(u16 entry, u32* seen) {
    const int tile = river_tile(entry);
    if (tile >= 0 && !river_is_called_away(entry)) {
        atomicAdd(&seen[to_tile_type(tile)], 1U);
    }
}

// Source loaders. load_meta reduces the source to the slim ObsView, and the
// stream_* helpers push melds, history, and river straight into the observation,
// accumulating the seen counters with atomics. None of these arrays is ever
// staged in shared memory.

using namespace fast;

__device__ __forceinline__ void load_obs_state(const State& st, ObsView& v, int lane) {
    const int cur = st.current_player;
    const int f1 = lane + 32;
    v.hand[lane] = st.players.hand[cur][lane];
    bool cw1 = false;
    if (f1 < kTileTypes) {
        v.hand[f1] = st.players.hand[cur][f1];
        cw1 = st.players.can_win[cur][f1];
    }
    const u32 cw_lo = __ballot_sync(fast::kFullWarp, st.players.can_win[cur][lane]);
    const u32 cw_hi = __ballot_sync(fast::kFullWarp, cw1);
    const u32 l0 = __ballot_sync(fast::kFullWarp, st.legal_action_mask[lane] != 0);
    const u32 l1 = __ballot_sync(fast::kFullWarp, st.legal_action_mask[32 + lane] != 0);
    const u32 l2 = __ballot_sync(
        fast::kFullWarp,
        lane < kMaxActions - 64 && st.legal_action_mask[64 + lane] != 0
    );
    const bool pl = lane < kPlayers;
    const int p = lane & 3;
    const u32 riichi = __ballot_sync(fast::kFullWarp, pl && st.players.riichi[p]) & 0xFU;
    const u32 declared = __ballot_sync(fast::kFullWarp, pl && st.players.riichi_declared[p]) & 0xFU;
    const u32 dbl = __ballot_sync(fast::kFullWarp, pl && st.players.double_riichi[p]) & 0xFU;
    const u32 ipp = __ballot_sync(fast::kFullWarp, pl && st.players.ippatsu[p]) & 0xFU;
    const u32 fd = __ballot_sync(fast::kFullWarp, pl && st.players.furiten_by_discard[p]) & 0xFU;
    const u32 fp = __ballot_sync(fast::kFullWarp, pl && st.players.furiten_by_pass[p]) & 0xFU;
    const u32 conc = __ballot_sync(fast::kFullWarp, pl && st.players.is_hand_concealed[p]) & 0xFU;
    const u32 won = __ballot_sync(fast::kFullWarp, pl && st.players.has_won[p]) & 0xFU;
    if (pl) {
        v.score[p] = st.round.score[p];
        v.seat_wind[p] = st.round.seat_wind[p];
        v.discard_counts[p] = static_cast<u8>(st.players.discard_counts[p]);
    }
    if (lane < kMaxDoraIndicators) {
        v.dora[lane] = st.round.dora_indicators[lane];
    }
    if (lane < 3) {
        v.red[lane] = static_cast<u8>(st.players.hand_with_red[cur][kTileTypes + lane]);
    }
    if (lane == 0) {
        v.legal[0] = l0;
        v.legal[1] = l1;
        v.legal[2] = l2;
        v.can_win_lo = cw_lo;
        v.can_win_hi = cw_hi & 3U;
        v.flags0 = riichi | (declared << 4U) | (dbl << 8U) | (ipp << 12U) | (fd << 16U) |
            (fp << 20U) | (conc << 24U) | (won << 28U);
        v.honba = st.round.honba;
        v.next_deck_ix = st.round.next_deck_ix;
        v.cur = static_cast<i8>(cur);
        v.last_draw = st.round.last_draw;
        v.last_player = st.round.last_player;
        v.target = st.round.target;
        v.round = st.round.round;
        v.round_limit = st.round.round_limit;
        v.kyotaku = st.round.kyotaku;
        v.last_deck_ix = st.round.last_deck_ix;
        v.terminated = st.terminated ? 1U : 0U;
        v.rstep = 0U;
    }
}

struct StateObsLoader {
    static constexpr bool kBlockCoop = false;
    const State* states;

    __device__ __forceinline__ void load_meta(int game, ObsView& v, u32* /*hw*/, int lane) const {
        load_obs_state(states[game], v, lane);
    }

    __device__ __forceinline__ void stream_melds(
        int game,
        const ObsView& v,
        Observation& out,
        u32* seen,
        int lane
    ) const {
        if (lane < kPlayers * kMaxMelds) {
            const int row = lane >> 2;
            const int mslot = lane & 3;
            const int seat = (static_cast<int>(v.cur) + row) & 3;
            emit_meld(states[game].players.melds[seat][mslot], row, mslot, out, seen);
        }
    }

    __device__ __forceinline__ void stream_hist(
        int game,
        const ObsView& v,
        Observation& out,
        int lane
    ) const {
        const State& st = states[game];
        const int cur = static_cast<int>(v.cur);
        for (int s = lane; s < kActionHistoryLength; s += 32) {
            const int p = static_cast<int>(st.round.action_history[0][s]);
            out.action_history[0][s] =
                (p >= 0) ? static_cast<i8>((p - cur + kPlayers) & 3) : static_cast<i8>(-1);
            out.action_history[1][s] = st.round.action_history[1][s];
            out.action_history[2][s] = st.round.action_history[2][s];
        }
    }

    __device__ __forceinline__ void stream_river(
        int game,
        const ObsView& /*v*/,
        u32* seen,
        int lane
    ) const {
        const State& st = states[game];
        for (int i = lane; i < kPlayers * kMaxRiverTiles; i += 32) {
            count_river_entry(st.players.river[i / kMaxRiverTiles][i % kMaxRiverTiles], seen);
        }
    }
};

struct FastObsLoader {
    static constexpr bool kBlockCoop = true;
    DeviceBatch batch;
};

template <typename Fn>
void configure_cuda_attr_once_per_device(
    std::atomic<std::uint64_t>& dev_mask,
    Fn&& configure
) noexcept {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        return;
    }
    const bool trackable = (dev < 64);
    const std::uint64_t bit =
        trackable ? (std::uint64_t{1} << static_cast<unsigned int>(dev)) : 0ULL;
    if (trackable && (dev_mask.load(std::memory_order_acquire) & bit) != 0ULL) {
        return;
    }
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    const bool swapped = (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess);
    const cudaError_t err = configure();
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
    }
    if (swapped) {
        (void)cudaThreadExchangeStreamCaptureMode(&mode);
    }
    if (trackable) {
        dev_mask.fetch_or(bit, std::memory_order_release);
    }
}

}  // namespace mahcu::cuda_detail
