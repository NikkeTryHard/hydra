// Warp-cooperative observation encoder for both legacy `State` and AoSoA-32
// fast self-play buffers.
//
// Design:
// - One warp (32 lanes) encodes one game in shared memory, then flushes the
//   2,096-byte `Observation` (131 x uint4) to global memory with fully
//   coalesced 16-byte streaming stores.
// - Full-hand and per-discard normal shanten use an O(4 x 5) DP with 3-of-4
//   group precomputation (`other0/other1[4][5]`), so each held face needs only
//   one `tables.shanten` lookup and one 5-iteration combine loop across lanes.
// - Per-discard wait tables (`discard_can_win`) are pruned whenever
//   `min(d_norm, d_pairs, d_orph) > 0` (>90% of held faces) and evaluated in
//   registers via `fast_can_win_mask` + a 3-instruction kokushi wait check
//   otherwise, eliminating all local memory stack spills.
// - `Observation` is seeded in a single pass: the `discard_can_win` sentinels
//   (1,156 B) are written by the zeroing store loop instead of by a second
//   pass, and the fast loader skips the `action_history` seed (600 B) entirely
//   because its prefill/Step 3 pair writes every one of those bytes.
// - The per-face `tables.shanten` rows are prefetched before Phase 3b, so their
//   random L2 latency hides behind the 3-of-4 group DP instead of stalling
//   Phase 3c on the long scoreboard.
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>

#include "fast_hand.hpp"
#include "game_view.hpp"
#include "mahcu/action.hpp"
#include "mahcu/common.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/observation.hpp"
#include "mahcu/river.hpp"
#include "mahcu/shanten.hpp"
#include "mahcu/tables.hpp"
#include "observe.hpp"

namespace mahcu::cuda_detail {
namespace {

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

template <typename Loader>
__global__ __launch_bounds__(kObsBlockThreads, 5) void observe_warp_kernel(
    Loader loader,
    Observation* MAHCU_RESTRICT out_global,
    int games,
    Tables tables
) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int game = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp;

    __shared__ alignas(16) unsigned char raw_smem[kWarpsPerBlock * sizeof(WarpScratch)];
    auto& ws = *reinterpret_cast<WarpScratch*>(
        raw_smem + static_cast<std::size_t>(warp) * sizeof(WarpScratch)
    );
    ObsView& view = ws.view;
    auto& out = *reinterpret_cast<Observation*>(ws.obs_bytes);

    if constexpr (Loader::kBlockCoop) {
        // Block-cooperative AoSoA-32 staging. The eight warps of the block own
        // games `g_base .. g_base + 7`, which sit in eight consecutive AoSoA
        // lanes, so eight adjacent threads over a fixed field word touch 32
        // contiguous bytes instead of eight separate 4-byte stripes. Every
        // access is guarded by `g < games`; no thread leaves before the last
        // `__syncthreads()`, so a tail block keeps all 256 threads alive.
        auto* ws_all = reinterpret_cast<WarpScratch*>(raw_smem);
        const int tid = static_cast<int>(threadIdx.x);
        const int g_base = static_cast<int>(blockIdx.x) * kWarpsPerBlock;

        // Step 1: eight-game coalesced `hot` staging into each warp's obs_bytes,
        // plus the two block-uniform fills Step 3 relies on: the `seen`
        // counters (atomically bumped later) and the `action_history` -1
        // sentinel (Step 3 overwrites the live steps). Both land before the
        // barrier, so no later phase has to order them against Step 3.
        for (int idx = tid; idx < kWarpsPerBlock * fast::kHotWords;
             idx += static_cast<int>(kObsBlockThreads)) {
            const int g_off = idx & 7;
            const int f = idx >> 3;
            const int g = g_base + g_off;
            if (g < games) {
                reinterpret_cast<u32*>(ws_all[g_off].obs_bytes)[f] =
                    loader.batch.hot[fast::aosoa_idx(g, fast::kHotWords, f)];
            }
        }
        for (int idx = tid; idx < kWarpsPerBlock * kAhWords;
             idx += static_cast<int>(kObsBlockThreads)) {
            const int g_off = idx / kAhWords;
            const int w = idx - g_off * kAhWords;
            reinterpret_cast<u32*>(ws_all[g_off].obs_bytes)[kAhWordBegin + w] = 0xFFFFFFFFU;
        }
        for (int idx = tid; idx < kWarpsPerBlock * kTileTypes;
             idx += static_cast<int>(kObsBlockThreads)) {
            const int g_off = idx / kTileTypes;
            ws_all[g_off].s.seen[idx - g_off * kTileTypes] = 0U;
        }
        __syncthreads();

        // Step 2: per-warp view extraction from the staged words, then the
        // single-pass seed of everything Step 3 does not write.
        if (game < games) {
            extract_obs_fast(
                reinterpret_cast<const u32*>(ws.obs_bytes),
                loader.batch.cold[game],
                view,
                lane
            );
            __syncwarp();
            zero_and_seed_obs<Loader::kBlockCoop>(out, ws.s.seen, lane);
            __syncwarp();
        }

        // Step 3: eight-game coalesced meld, river, and history streaming. The
        // per-game scalars come from `batch.hot` again instead of the view:
        // Step 2 zeroes `obs_bytes` and writes `view` concurrently, so reading
        // either here would need a second `__syncthreads()`. These loads hit
        // the line Step 1 already pulled.
        constexpr int kMeldSlots = kPlayers * kMaxMelds;
        constexpr int kRiverSlots = kPlayers * kMaxRiverTiles;
        const u32* MAHCU_RESTRICT hot = loader.batch.hot;
        const int g_off_t = tid & 7;
        const int li = tid >> 3;

        if (li < kMeldSlots) {
            const int g = g_base + g_off_t;
            if (g < games) {
                const u32 cw_word = hot[fast::aosoa_idx(g, fast::kHotWords, fast::kFlags1)];
                const int cur = static_cast<int>((cw_word >> 8U) & 3U);
                WarpScratch& ws_g = ws_all[g_off_t];
                const u16 meld = loader.batch.melds[fast::aosoa_idx(g, kMeldSlots, li)];
                const int seat = li >> 2;
                const int mslot = li & 3;
                const int row = (seat - cur + kPlayers) & 3;
                auto& out_g = *reinterpret_cast<Observation*>(ws_g.obs_bytes);
                emit_meld(meld, row, mslot, out_g, ws_g.s.seen);
            }
        }

        {
            const int g = g_base + g_off_t;
            if (g < games) {
                const u32 dm = hot[fast::aosoa_idx(g, fast::kHotWords, fast::kDiscAndMeta)];
                for (int r_idx = li; r_idx < kRiverSlots; r_idx += 32) {
                    const int p = r_idx / kMaxRiverTiles;
                    const int s = r_idx - p * kMaxRiverTiles;
                    if (s < static_cast<int>((dm >> static_cast<u32>(p * 5)) & 0x1FU)) {
                        const u16 entry =
                            loader.batch.river[fast::aosoa_idx(g, kRiverSlots, r_idx)];
                        count_river_entry(entry, ws_all[g_off_t].s.seen);
                    }
                }
            }
        }

        {
            const int g = g_base + g_off_t;
            if (g < games) {
                const u32 f1 = hot[fast::aosoa_idx(g, fast::kHotWords, fast::kFlags1)];
                const u32 rp = hot[fast::aosoa_idx(g, fast::kHotWords, fast::kRoundPack)];
                const int cur = static_cast<int>((f1 >> 8U) & 3U);
                const int rstep = static_cast<int>((rp >> 16U) & 0xFFU);
                WarpScratch& ws_g = ws_all[g_off_t];
                auto& out_g = *reinterpret_cast<Observation*>(ws_g.obs_bytes);
                for (int step = li; step < rstep; step += 32) {
                    const u16 h =
                        loader.batch.history[fast::aosoa_idx(g, kActionHistoryLength, step)];
                    const int p = static_cast<int>((h >> 9U) & 3U);
                    const int tsumo = static_cast<int>((h >> 7U) & 3U) - 1;
                    out_g.action_history[0][step] = static_cast<i8>((p - cur + kPlayers) & 3);
                    out_g.action_history[1][step] = static_cast<i8>(h & 0x7FU);
                    out_g.action_history[2][step] = static_cast<i8>(tsumo);
                }
            }
        }
        __syncthreads();

        if (game >= games) {
            return;
        }
    } else {
        if (game >= games) {
            return;
        }
        // Phase 0: reduce the source to the slim view. Hot words are staged in
        // `obs_bytes` and consumed before that buffer is zeroed below.
        loader.load_meta(game, view, reinterpret_cast<u32*>(ws.obs_bytes), lane);
        __syncwarp();
        zero_and_seed_obs<Loader::kBlockCoop>(out, ws.s.seen, lane);
        __syncwarp();
    }

    const int cur = static_cast<int>(view.cur);
    const u32 cur_u = static_cast<u32>(cur);
    const bool mask_discard = (view.legal[0] != 0U) || ((view.legal[1] & 0x1FU) != 0U) ||
        ((view.legal[2] & (1U << static_cast<u32>(kActionTsumogiri - 64))) != 0U);
    const bool is_discard_node = (view.terminated == 0U) && mask_discard;

    // Phase 1: direct fields and the discard_shanten sentinels.
    for (int f = lane; f < kTileTypes; f += 32) {
        const i8 hc = view.hand[f];
        out.hand[f] = hc;
        out.can_win[f] = static_cast<u8>(
            f < 32 ? ((view.can_win_lo >> static_cast<u32>(f)) & 1U)
                   : ((view.can_win_hi >> static_cast<u32>(f - 32)) & 1U)
        );
        out.discard_shanten[f][0] = kShantenNotInHand;
        out.discard_shanten[f][1] = kShantenNotInHand;
        out.discard_shanten[f][2] = kShantenNotInHand;
    }

    if (lane < kPlayers) {
        const int seat = (cur + lane) & 3;
        const u32 su = static_cast<u32>(seat);
        out.scores[lane] = view.score[seat];
        out.ippatsu[lane] = static_cast<u8>((view.flags0 >> (12U + su)) & 1U);
        out.riichi[lane] = static_cast<u8>((view.flags0 >> su) & 1U);
        out.is_hand_concealed[lane] = static_cast<u8>((view.flags0 >> (24U + su)) & 1U);
    }

    if (lane < kMaxDoraIndicators) {
        out.dora_indicators[lane] = view.dora[lane];
    }

    if (lane < 3) {
        out.is_red[lane * 9 + 4] = view.red[lane] > 0U ? 1U : 0U;
    }

    if (lane == 0) {
        out.is_discard_node = is_discard_node ? 1U : 0U;
        const bool holds_draw = (view.terminated == 0U) &&
            (is_discard_node ||
             ((view.legal[2] & (1U << static_cast<u32>(kActionTsumo - 64))) != 0U));
        out.last_draw = holds_draw ? view.last_draw : static_cast<i8>(-1);
        const u32 fur_bit = ((view.flags0 >> (16U + cur_u)) | (view.flags0 >> (20U + cur_u))) & 1U;
        out.furiten = static_cast<u8>(fur_bit);
        out.round = view.round;
        out.round_limit = view.round_limit;
        out.honba = view.honba;
        out.kyotaku = view.kyotaku;
        out.prevalent_wind = static_cast<i8>(view.round / kPlayers);
        out.seat_wind = view.seat_wind[cur];
        out.wall_remaining =
            clamp_int(view.next_deck_ix - static_cast<int>(view.last_deck_ix) + 1, 0, 70);
        out.target = view.target;
        out.last_player = view.last_player >= 0
            ? static_cast<i8>((static_cast<int>(view.last_player) - cur + kPlayers) & 3)
            : static_cast<i8>(-1);
    }

    // `discard_can_win` already holds its -1 sentinels from the single-pass
    // seed, so only the faces Phase 3c actually evaluates are written again.
    // The fast path's Phase 0 already fenced its own scratch above and its
    // Phase 2 writes only `seen`, so it needs no second warp fence here.
    if constexpr (!Loader::kBlockCoop) {
        __syncwarp();
    }

    // Phase 2: stream melds, history, and river straight from the source into
    // the observation, accumulating `seen` with atomics on the fly.
    if constexpr (!Loader::kBlockCoop) {
        loader.stream_melds(game, view, out, ws.s.seen, lane);
        loader.stream_hist(game, view, out, lane);
        loader.stream_river(game, view, ws.s.seen, lane);
    }
    if (lane < kMaxDoraIndicators) {
        const int indicator = static_cast<int>(view.dora[lane]);
        if (indicator >= 0) {
            atomicAdd(&ws.s.seen[to_tile_type(indicator)], 1U);
        }
    }

    // Flush tiles_seen now: `ws.s.seen` is aliased with the Phase 3 scratch
    // below, so it must be drained before the first write to `ws.s.p3`. The
    // fast path's counters start at zero (Step 1) and Step 3 adds only melds,
    // river and dora, so the concealed hand is added here instead of being
    // seeded before Step 3 could race it.
    __syncwarp();
    for (int f = lane; f < kTileTypes; f += 32) {
        out.tiles_seen[f] = static_cast<i8>(ws.s.seen[f] + static_cast<u32>(view.hand[f]));
    }
    __syncwarp();

    // Phase 3a: base group codes, SWAR hand words, and packed full-hand stats.
    if (lane < 4) {
        if (lane < 3) {
            int code = 0;
            u32 word = 0U;
            u32 sum = 0U;
            const int base_f = lane * 9;
#pragma unroll
            for (int r = 0; r < 9; ++r) {
                const int c = static_cast<int>(view.hand[base_f + r]);
                code += c * pow5(r);
                word |= static_cast<u32>(c) << static_cast<u32>(r * 3);
                sum += static_cast<u32>(c);
            }
            word |= sum << 27U;
            ws.s.p3.base_code[lane] = code;
            ws.s.p3.hand_words[lane] = word;
            ws.s.p3.packed_sh[lane] =
                fast::table_ldg(tables.shanten + static_cast<std::size_t>(code));
        } else {
            int code = static_cast<int>(kSuitCodeCount);
            u32 word = 0U;
#pragma unroll
            for (int h = 0; h < 7; ++h) {
                const int c = static_cast<int>(view.hand[27 + h]);
                code += c * pow5(h + 2);
                word |= static_cast<u32>(c) << static_cast<u32>(h * 3);
            }
            ws.s.p3.base_code[3] = code;
            ws.s.p3.hand_words[3] = word;
            ws.s.p3.packed_sh[3] = fast::table_ldg(tables.shanten + static_cast<std::size_t>(code));
        }
    }

    u32 stats = 0U;
    auto accum_stats = [&](int f) {
        const int c = static_cast<int>(view.hand[f]);
        u32 s = static_cast<u32>(c);
        if (c >= 2) {
            s += 1U << 5U;
        }
        if (c > 0) {
            s += 1U << 9U;
        }
        if (is_orphan_tile(f)) {
            if (c >= 2) {
                s += 1U << 14U;
            }
            if (c > 0) {
                s += 1U << 18U;
            }
            s += static_cast<u32>(c) << 22U;
        }
        stats += s;
    };
    accum_stats(lane);
    if (lane + 32 < kTileTypes) {
        accum_stats(lane + 32);
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        stats += __shfl_xor_sync(fast::kFullWarp, stats, off);
    }
    const int total_tiles = static_cast<int>(stats & 0x1FU);
    const int base_pairs = static_cast<int>((stats >> 5U) & 0xFU);
    const int base_kinds = static_cast<int>((stats >> 9U) & 0x1FU);
    const int base_orph_pairs = static_cast<int>((stats >> 14U) & 0xFU);
    const int base_orph_kinds = static_cast<int>((stats >> 18U) & 0xFU);
    const int base_orph_sum = static_cast<int>((stats >> 22U) & 0xFU);

    const u32 pres_lo = __ballot_sync(fast::kFullWarp, view.hand[lane] > 0);
    const u32 pres_hi =
        __ballot_sync(fast::kFullWarp, (lane + 32 < kTileTypes) && (view.hand[lane + 32] > 0));
    const u64 present_base = static_cast<u64>(pres_lo) | (static_cast<u64>(pres_hi & 3U) << 32U);

    __syncwarp();

    // Phase 3a1: issue the `tables.shanten` rows Phase 3c consumes *before* the
    // DP below runs. Each load is a random L2 hit (~200 cycles); parking them
    // here lets the three-group merge and the full-hand combine cover that
    // latency instead of leaving Phase 3c stalled on the long scoreboard. The
    // group/rank arithmetic below mirrors Phase 3c exactly.
    u32 pref_sh0 = 0U;
    u32 pref_sh1 = 0U;
    if (view.hand[lane] != 0) {
        const int g0 = (lane >= 27) ? 3 : (lane / 9);
        const int idx0 = lane - g0 * 9;
        const int delta0 = (g0 < 3) ? pow5(idx0) : pow5(idx0 + 2);
        pref_sh0 = fast::table_ldg(
            tables.shanten + static_cast<std::size_t>(ws.s.p3.base_code[g0] - delta0)
        );
    }
    if (lane + 32 < kTileTypes && view.hand[lane + 32] != 0) {
        const int f1 = lane + 32;
        const int g1 = (f1 >= 27) ? 3 : (f1 / 9);
        const int idx1 = f1 - g1 * 9;
        const int delta1 = (g1 < 3) ? pow5(idx1) : pow5(idx1 + 2);
        pref_sh1 = fast::table_ldg(
            tables.shanten + static_cast<std::size_t>(ws.s.p3.base_code[g1] - delta1)
        );
    }

    // Phase 3b: precompute 3-of-4 group DPs in parallel on lanes 0..3, plus full-hand shanten.
    if (lane < 4) {
        const int g = lane;
        u8 a0[5], a1[5], b0[5], b1[5], tmp0[5], tmp1[5], c0[5], c1[5];
        unpack_shanten_row(ws.s.p3.packed_sh[(g + 1) & 3], a0, a1);
        unpack_shanten_row(ws.s.p3.packed_sh[(g + 2) & 3], b0, b1);
        merge_shanten_dp(a0, a1, b0, b1, tmp0, tmp1);
        unpack_shanten_row(ws.s.p3.packed_sh[(g + 3) & 3], c0, c1);
        merge_shanten_dp(tmp0, tmp1, c0, c1, ws.s.p3.other0[g], ws.s.p3.other1[g]);

        if (g == 0) {
            u8 g0_0[5], g0_1[5];
            unpack_shanten_row(ws.s.p3.packed_sh[0], g0_0, g0_1);
            const int target_sets = (total_tiles / 3) < 4 ? (total_tiles / 3) : 4;
            const int full_norm =
                combine_shanten_at_T(ws.s.p3.other0[0], ws.s.p3.other1[0], g0_0, g0_1, target_sets);
            const int missing_k = 7 - base_kinds;
            const int full_pairs = 7 - base_pairs + (missing_k > 0 ? missing_k : 0);
            const int full_orph = 14 - base_orph_kinds - (base_orph_pairs > 0 ? 1 : 0);
            int best = full_norm < full_pairs ? full_norm : full_pairs;
            best = full_orph < best ? full_orph : best;
            out.shanten_count = static_cast<i8>(best - 1);
        }
    }
    __syncwarp();

    // Phase 3c: per-face discard_shanten and discard_can_win across all 34 faces.
    const int after_tiles = total_tiles > 0 ? total_tiles - 1 : 0;
    const int target_sets_after = (after_tiles / 3) < 4 ? (after_tiles / 3) : 4;

    for (int f = lane; f < kTileTypes; f += 32) {
        const int c = static_cast<int>(view.hand[f]);
        if (c == 0) {
            continue;
        }
        const int g = (f >= 27) ? 3 : (f / 9);
        const int idx = f - g * 9;
        // Already issued in Phase 3a1; `pref_sh1` covers the `lane + 32` pass.
        const u32 packed = (f == lane) ? pref_sh0 : pref_sh1;
        u8 w0[5], w1[5];
        unpack_shanten_row(packed, w0, w1);
        const int d_norm =
            combine_shanten_at_T(ws.s.p3.other0[g], ws.s.p3.other1[g], w0, w1, target_sets_after) -
            1;

        const int p_after = base_pairs - (c == 2 ? 1 : 0);
        const int k_after = base_kinds - (c == 1 ? 1 : 0);
        const int mk_after = 7 - k_after;
        const int d_pairs = 7 - p_after + (mk_after > 0 ? mk_after : 0) - 1;

        const bool orph = is_orphan_tile(f);
        const int op_after = base_orph_pairs - ((orph && c == 2) ? 1 : 0);
        const int ok_after = base_orph_kinds - ((orph && c == 1) ? 1 : 0);
        const int d_orph = 14 - ok_after - (op_after > 0 ? 1 : 0) - 1;

        out.discard_shanten[f][0] = static_cast<i8>(d_norm);
        out.discard_shanten[f][1] = static_cast<i8>(d_pairs);
        out.discard_shanten[f][2] = static_cast<i8>(d_orph);

        if (is_discard_node) {
            u64 cw = 0ULL;
            if (d_norm <= 0 || d_pairs <= 0) {
                u32 hm = ws.s.p3.hand_words[0];
                u32 hp = ws.s.p3.hand_words[1];
                u32 hs = ws.s.p3.hand_words[2];
                u32 hz = ws.s.p3.hand_words[3];
                const u32 sub = (1U << static_cast<u32>(idx * 3)) + ((g < 3) ? (1U << 27U) : 0U);
                if (g == 0) {
                    hm -= sub;
                } else if (g == 1) {
                    hp -= sub;
                } else if (g == 2) {
                    hs -= sub;
                } else {
                    hz -= sub;
                }
                cw = fast::fast_can_win_mask(tables, hm, hp, hs, hz);
            }
            if (d_orph <= 0) {
                const int osum_after = base_orph_sum - (orph ? 1 : 0);
                const int omiss_after = 13 - ok_after;
                if (osum_after == 13 && omiss_after <= 1) {
                    if (omiss_after == 0) {
                        cw |= kOrphanBitMask;
                    } else {
                        const u64 present_after = (c == 1)
                            ? (present_base & ~(1ULL << static_cast<u32>(f)))
                            : present_base;
                        cw |= kOrphanBitMask & ~present_after;
                    }
                }
            }
            // `discard_can_win` rows are 34 bytes at face stride 34, so their
            // base byte is 0-mod-4 for odd faces and 2-mod-4 for even ones.
            // One uniform address expression covers both: a single `u16` at
            // `row + head` (bytes 32..33 for odd faces, 0..1 for even) plus
            // eight aligned `u32` stores for the other 32 bytes. That replaces
            // 34 sub-word stores per evaluated face with nine, and the eight
            // in-flight words of the ~14 active lanes land on distinct banks
            // because the 34-byte stride advances 8.5 words at a time.
            const int row_byte = kDcwByteBegin + f * kTileTypes;
            const int head = (f & 1) != 0 ? 32 : 0;
            const int body = (f & 1) != 0 ? 0 : 2;
            u8* const row = reinterpret_cast<u8*>(&out) + row_byte;
            *reinterpret_cast<u16*>(row + head) = static_cast<u16>(
                ((cw >> static_cast<u32>(head)) & 1ULL) |
                (((cw >> static_cast<u32>(head + 1)) & 1ULL) << 8)
            );
            u32* const row_words =
                reinterpret_cast<u32*>(reinterpret_cast<u8*>(&out) + row_byte + body);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                row_words[i] = spread_nibble(
                    static_cast<u32>((cw >> static_cast<u32>(body + 4 * i)) & 0xFULL)
                );
            }
        }
    }

    // Phase 4: coalesced 16-byte streaming writeback.
    __syncwarp();
    const auto* src_v = reinterpret_cast<const uint4*>(ws.obs_bytes);
    auto* dst_v = reinterpret_cast<uint4*>(out_global + game);
    constexpr int kObsVecs = static_cast<int>(sizeof(Observation) / sizeof(uint4));
    for (int i = lane; i < kObsVecs; i += 32) {
        __stcs(&dst_v[i], src_v[i]);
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

}  // namespace

void launch_observe_state(
    const State* states,
    Observation* observations,
    int games,
    Tables tables,
    cudaStream_t stream
) {
    static std::atomic<std::uint64_t> configured_mask{0ULL};
    configure_cuda_attr_once_per_device(configured_mask, []() noexcept {
        return cudaFuncSetAttribute(
            observe_warp_kernel<StateObsLoader>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
    });
    const unsigned int blocks =
        (static_cast<unsigned int>(games) + static_cast<unsigned int>(kWarpsPerBlock) - 1U) /
        static_cast<unsigned int>(kWarpsPerBlock);
    observe_warp_kernel<<<blocks, kObsBlockThreads, 0, stream>>>(
        StateObsLoader{states},
        observations,
        games,
        tables
    );
}

void launch_observe_fast(
    fast::DeviceBatch batch,
    Observation* observations,
    Tables tables,
    cudaStream_t stream
) {
    static std::atomic<std::uint64_t> configured_mask{0ULL};
    configure_cuda_attr_once_per_device(configured_mask, []() noexcept {
        return cudaFuncSetAttribute(
            observe_warp_kernel<FastObsLoader>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
    });
    const unsigned int blocks =
        (static_cast<unsigned int>(batch.games) + static_cast<unsigned int>(kWarpsPerBlock) - 1U) /
        static_cast<unsigned int>(kWarpsPerBlock);
    observe_warp_kernel<<<blocks, kObsBlockThreads, 0, stream>>>(
        FastObsLoader{batch},
        observations,
        batch.games,
        tables
    );
}

}  // namespace mahcu::cuda_detail
