// Zero-spill GPU search primitives over `mahcu::fast::DeviceBatch`:
//   1. `tile_worlds_for_actions`: AoSoA-32 clone of K base worlds x m_actions into [m_actions * K].
//   2. `inject_belief_worlds`: injects K sampled opponent hands + unordered wall bags into lanes
//      [0..K-1], recomputing exact 34-bit wait masks (standard + chiitoitsu + kokushi) and
//      river-based furiten flags with zero host synchronization.
//   3. `compute_analytical_dealin_table`: exact 34-face (+ red-5) immediate deal-in probability and
//      conditional Ron point expectation across K worlds using `mahcu`'s exact zero-spill
//      `yaku_evaluate` + `yaku_score` + `win_score` (STACK: 0).
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>

#include "detail/swar_helpers.cuh"
#include "fast_state.hpp"
#include "mahcu/engine.hpp"
#include "mahcu/search_primitives.hpp"
#include "mahcu/yaku.hpp"
#include "search_primitives_launch.hpp"

namespace mahcu::cuda_detail {
namespace {

constexpr int kSearchBlock = 64;
constexpr int kHand37Stride = 40;

struct TileArgs {
    int src_k = 0;
    int m_actions = 0;
    int src_offset = 0;
    const std::uint64_t* d_world_seeds = nullptr;
    u64* dst_lane_seeds = nullptr;
    bool enable_per_seat_queues = false;
};

struct CopyIndexedPairsArgs {
    const int* d_src_lanes = nullptr;
    int count = 0;
    int dst_offset = 0;
    int dst_stride = 0;
    u64* dst_lane_seeds = nullptr;
    u64 pair_seed_base = 0ULL;
    bool enable_per_seat_queues = false;
};

struct EnablePerSeatArgs {
    int dst_offset = 0;
    int count = 0;
    int pair_stride = 0;
    bool use_red_fives = true;
    bool enable_ura_dora = true;
    bool enable_single_double_yakuman = false;
};

struct InjectArgs {
    BeliefWorldInjectViews v{};
    bool use_red_fives = true;
    bool enable_kan_dora = true;
    bool enable_ura_dora = true;
    bool enable_single_double_yakuman = false;
    bool enable_kokushi_ankan_chankan = true;
    bool allow_double_ron = true;
};

struct alignas(16) InjectHeroWinSmem {
    i8 dora[kSearchBlock][kTileTypes];
    i8 hand37[kSearchBlock][kHand37Stride];
    u16 melds[kSearchBlock][kMaxMelds];
};

struct DealInArgs {
    int hero_seat = 0;
    int num_worlds = 0;
    bool enable_kiriage_mangan = false;
    bool use_red_fives = true;
    bool enable_ura_dora = true;
    bool enable_single_double_yakuman = false;
    bool allow_double_ron = true;
    bool enable_triple_ron_abort = true;
    bool enable_special_abortive_draw = true;
    bool multi_ron_all_honba = false;
    bool oorasu_enabled = false;
    float payoff0 = 1.0F;
    float payoff1 = 0.5F;
    float payoff2 = 0.0F;
    float payoff3 = -1.5F;
    DealInTable34* out = nullptr;
};

struct DealInShared {
    i8 dora[kSearchBlock][2][kTileTypes];
    i8 hand37[kSearchBlock][kHand37Stride];
    u16 melds[kSearchBlock][kMaxMelds];
    u16 opp_pts100[kSearchBlock][3][kTileTypes];
    u16 opp_pts100_red5[kSearchBlock][3][3];
};

// Dedicated 5,248 B SMEM record for extract_v72_b2_wait_danger_kernel
// (4.1x smaller than DealInShared; avoids allocating unused deal-in point tables).
struct alignas(16) B2WaitDangerShared {
    i8 dora0[kSearchBlock][kTileTypes];
    i8 hand37[kSearchBlock][kHand37Stride];
    u16 melds[kSearchBlock][kMaxMelds];
};

struct DealInScores4 {
    i32 s0 = 0;
    i32 s1 = 0;
    i32 s2 = 0;
    i32 s3 = 0;
};

__device__ __forceinline__ i32 di_get_s4(DealInScores4 s, int idx) noexcept {
    return (idx == 0) ? s.s0 : ((idx == 1) ? s.s1 : ((idx == 2) ? s.s2 : s.s3));
}

__device__ __forceinline__ void di_add_s4(DealInScores4& s, int idx, i32 dv) noexcept {
    if (idx == 0) {
        s.s0 += dv;
    } else if (idx == 1) {
        s.s1 += dv;
    } else if (idx == 2) {
        s.s2 += dv;
    } else {
        s.s3 += dv;
    }
}

__device__ __forceinline__ int di_get_iw4(u32 iw_pack, int idx) noexcept {
    return static_cast<int>((iw_pack >> static_cast<u32>((idx & 3) * 8)) & 3U);
}

__device__ __forceinline__ int di_compute_rank_s4(
    DealInScores4 sc,
    u32 iw_pack,
    int target
) noexcept {
    const i32 st = di_get_s4(sc, target);
    const int wt = di_get_iw4(iw_pack, target);
    int rk = 0;
    if (target != 0 && (sc.s0 > st || (sc.s0 == st && di_get_iw4(iw_pack, 0) < wt))) {
        ++rk;
    }
    if (target != 1 && (sc.s1 > st || (sc.s1 == st && di_get_iw4(iw_pack, 1) < wt))) {
        ++rk;
    }
    if (target != 2 && (sc.s2 > st || (sc.s2 == st && di_get_iw4(iw_pack, 2) < wt))) {
        ++rk;
    }
    if (target != 3 && (sc.s3 > st || (sc.s3 == st && di_get_iw4(iw_pack, 3) < wt))) {
        ++rk;
    }
    return rk;
}

__device__ __forceinline__ bool di_oorasu_game_ends_s4(
    DealInScores4 sc,
    u32 iw_pack,
    int dealer,
    int round_num,
    bool dealer_continues
) noexcept {
    if (sc.s0 < 0 || sc.s1 < 0 || sc.s2 < 0 || sc.s3 < 0) {
        return true;
    }
    if (round_num < 7) {
        return false;
    }
    if (round_num >= 11 && !dealer_continues) {
        return true;
    }
    if (dealer_continues) {
        return (
            di_compute_rank_s4(sc, iw_pack, dealer) == 0 && di_get_s4(sc, dealer) >= kTargetScore
        );
    }
    const i32 mx01 = (sc.s0 > sc.s1) ? sc.s0 : sc.s1;
    const i32 mx23 = (sc.s2 > sc.s3) ? sc.s2 : sc.s3;
    const i32 mx = (mx01 > mx23) ? mx01 : mx23;
    return (mx >= kTargetScore);
}

__device__ __forceinline__ float di_rank_payoff(int rk, const DealInArgs& a) noexcept {
    if (rk <= 0) {
        return a.payoff0;
    }
    if (rk == 1) {
        return a.payoff1;
    }
    if (rk == 2) {
        return a.payoff2;
    }
    return a.payoff3;
}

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

__global__ void __launch_bounds__(
    128,
    4
) tile_worlds_for_actions_kernel(fast::DeviceBatch src, fast::DeviceBatch dst, TileArgs args) {
    const int dst_lane = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (dst_lane >= dst.games || args.src_k <= 0) {
        return;
    }
    const int total = args.src_k * args.m_actions;
    if (dst_lane >= total) {
        // Mark inactive tail lanes cleanly terminated so step_cohort_async / encode never
        // unpack uninitialized or stale zombie game state when m < max_m.
        dst.hot[fast::aosoa_idx(dst_lane, fast::kHotWords, fast::kRoundPack)] = (1U << 28U);
        dst.hot[fast::aosoa_idx(dst_lane, fast::kHotWords, fast::kClaimLo)] = 0U;
        dst.hot[fast::aosoa_idx(dst_lane, fast::kHotWords, fast::kClaimHi)] = 0U;
        dst.hot[fast::aosoa_idx(dst_lane, fast::kHotWords, fast::kEnvMask0)] = 0U;
        dst.hot[fast::aosoa_idx(dst_lane, fast::kHotWords, fast::kEnvMask1)] = 0U;
        dst.hot[fast::aosoa_idx(dst_lane, fast::kHotWords, fast::kEnvMask2)] = 0U;
        dst.hot[fast::aosoa_idx(dst_lane, fast::kHotWords, fast::kColdAction)] = 0U;
        for (int f = 0; f < 12; ++f) {
            dst.pmask[fast::aosoa_idx(dst_lane, 12, f)] = 0U;
        }
        return;
    }
    const int src_lane = args.src_offset + (dst_lane % args.src_k);
    if (src_lane < 0 || src_lane >= src.games) {
        return;
    }
    if (args.d_world_seeds != nullptr && args.dst_lane_seeds != nullptr) {
        args.dst_lane_seeds[dst_lane] = args.d_world_seeds[src_lane];
    }
    if (src.hot == dst.hot && src_lane == dst_lane) {
        return;
    }

    for (int f = 0; f < fast::kHotWords; ++f) {
        dst.hot[fast::aosoa_idx(dst_lane, fast::kHotWords, f)] =
            src.hot[fast::aosoa_idx(src_lane, fast::kHotWords, f)];
    }
    for (int f = 0; f < 12; ++f) {
        dst.pmask[fast::aosoa_idx(dst_lane, 12, f)] = src.pmask[fast::aosoa_idx(src_lane, 12, f)];
    }
    for (int f = 0; f < 96; ++f) {
        dst.river[fast::aosoa_idx(dst_lane, 96, f)] = src.river[fast::aosoa_idx(src_lane, 96, f)];
    }
    for (int f = 0; f < 200; ++f) {
        dst.history[fast::aosoa_idx(dst_lane, 200, f)] =
            src.history[fast::aosoa_idx(src_lane, 200, f)];
    }
    for (int f = 0; f < 16; ++f) {
        dst.melds[fast::aosoa_idx(dst_lane, 16, f)] = src.melds[fast::aosoa_idx(src_lane, 16, f)];
    }
    const u8* const sd = src.deck + static_cast<std::size_t>(src_lane) * fast::kDeckStride;
    u8* const dd = dst.deck + static_cast<std::size_t>(dst_lane) * fast::kDeckStride;
    for (int i = 0; i < fast::kDeckStride; ++i) {
        dd[i] = sd[i];
    }
    if (args.enable_per_seat_queues && dd[kDeckPerSeatFlagOff] == 0U) {
        const u32 rp = dst.hot[fast::aosoa_idx(dst_lane, fast::kHotWords, fast::kRoundPack)];
        const int next_ix = static_cast<int>(static_cast<i8>(rp & 0xFFU));
        if (next_ix >= kDeadWallTiles - 1 && next_ix <= kFirstDrawIndex) {
            for (int ix = next_ix + 1; ix <= kFirstDrawIndex; ++ix) {
                dd[ix] = kDrawnDeckSentinel;
            }
            const int d = kFirstDrawIndex - next_ix;
            const u32 f1 = dst.hot[fast::aosoa_idx(dst_lane, fast::kHotWords, fast::kFlags1)];
            const int dealer = static_cast<int>((f1 >> 10U) & 3U);
            for (int p = 0; p < kPlayers; ++p) {
                const int rel = (p - dealer) & 3;
                dd[kDeckSeatCntOff + p] = static_cast<u8>((d - rel + 3) >> 2);
            }
            dd[kDeckPerSeatFlagOff] = 1U;
        }
    }
    dst.cold[dst_lane] = src.cold[src_lane];
}

__global__ void __launch_bounds__(128, 4) copy_indexed_pairs_kernel(
    fast::DeviceBatch src,
    fast::DeviceBatch dst,
    CopyIndexedPairsArgs args
) {
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= 2 * args.count || args.count <= 0) {
        return;
    }
    const int branch = (idx >= args.count) ? 1 : 0;
    const int i = branch ? (idx - args.count) : idx;
    const int dst_lane = args.dst_offset + (branch ? args.dst_stride : 0) + i;
    if (dst_lane < 0 || dst_lane >= dst.games) {
        return;
    }
    const int src_lane = args.d_src_lanes[i];
    if (src.hot == dst.hot && src_lane == dst_lane) {
        return;
    }
    if (src_lane < 0 || src_lane >= src.games) {
        dst.hot[fast::aosoa_idx(dst_lane, fast::kHotWords, fast::kRoundPack)] = (1U << 28U);
        dst.hot[fast::aosoa_idx(dst_lane, fast::kHotWords, fast::kClaimLo)] = 0U;
        dst.hot[fast::aosoa_idx(dst_lane, fast::kHotWords, fast::kClaimHi)] = 0U;
        dst.hot[fast::aosoa_idx(dst_lane, fast::kHotWords, fast::kEnvMask0)] = 0U;
        dst.hot[fast::aosoa_idx(dst_lane, fast::kHotWords, fast::kEnvMask1)] = 0U;
        dst.hot[fast::aosoa_idx(dst_lane, fast::kHotWords, fast::kEnvMask2)] = 0U;
        dst.hot[fast::aosoa_idx(dst_lane, fast::kHotWords, fast::kColdAction)] = 0U;
        for (int f = 0; f < 12; ++f) {
            dst.pmask[fast::aosoa_idx(dst_lane, 12, f)] = 0U;
        }
        return;
    }
    for (int f = 0; f < fast::kHotWords; ++f) {
        dst.hot[fast::aosoa_idx(dst_lane, fast::kHotWords, f)] =
            src.hot[fast::aosoa_idx(src_lane, fast::kHotWords, f)];
    }
    for (int f = 0; f < 12; ++f) {
        dst.pmask[fast::aosoa_idx(dst_lane, 12, f)] = src.pmask[fast::aosoa_idx(src_lane, 12, f)];
    }
    for (int f = 0; f < 96; ++f) {
        dst.river[fast::aosoa_idx(dst_lane, 96, f)] = src.river[fast::aosoa_idx(src_lane, 96, f)];
    }
    for (int f = 0; f < 200; ++f) {
        dst.history[fast::aosoa_idx(dst_lane, 200, f)] =
            src.history[fast::aosoa_idx(src_lane, 200, f)];
    }
    for (int f = 0; f < 16; ++f) {
        dst.melds[fast::aosoa_idx(dst_lane, 16, f)] = src.melds[fast::aosoa_idx(src_lane, 16, f)];
    }
    const u8* const sd = src.deck + static_cast<std::size_t>(src_lane) * fast::kDeckStride;
    u8* const dd = dst.deck + static_cast<std::size_t>(dst_lane) * fast::kDeckStride;
    for (int j = 0; j < fast::kDeckStride; ++j) {
        dd[j] = sd[j];
    }
    if (args.enable_per_seat_queues && dd[kDeckPerSeatFlagOff] == 0U) {
        const u32 rp = dst.hot[fast::aosoa_idx(dst_lane, fast::kHotWords, fast::kRoundPack)];
        const int next_ix = static_cast<int>(static_cast<i8>(rp & 0xFFU));
        if (next_ix >= kDeadWallTiles - 1 && next_ix <= kFirstDrawIndex) {
            for (int ix = next_ix + 1; ix <= kFirstDrawIndex; ++ix) {
                dd[ix] = kDrawnDeckSentinel;
            }
            const int d = kFirstDrawIndex - next_ix;
            const u32 f1 = dst.hot[fast::aosoa_idx(dst_lane, fast::kHotWords, fast::kFlags1)];
            const int dealer = static_cast<int>((f1 >> 10U) & 3U);
            for (int p = 0; p < kPlayers; ++p) {
                const int rel = (p - dealer) & 3;
                dd[kDeckSeatCntOff + p] = static_cast<u8>((d - rel + 3) >> 2);
            }
            dd[kDeckPerSeatFlagOff] = 1U;
        }
    }
    dst.cold[dst_lane] = src.cold[src_lane];
    if (args.dst_lane_seeds != nullptr) {
        // Assign both branches of fork pair `pair_id = dst_offset + i` the exact same fresh
        // pair-specific continuation seed so cross-kyoku wall shuffles stay strictly paired.
        args.dst_lane_seeds[dst_lane] = lane_seed(args.pair_seed_base, args.dst_offset + i);
    }
}

__global__ void __launch_bounds__(
    kSearchBlock,
    4
) enable_per_seat_queues_kernel(fast::DeviceBatch batch, Tables tables, EnablePerSeatArgs args) {
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = (args.pair_stride > 0) ? (2 * args.count) : args.count;
    if (idx >= total || args.count <= 0) {
        return;
    }
    int lane = args.dst_offset + idx;
    if (args.pair_stride > 0) {
        const int branch = (idx >= args.count) ? 1 : 0;
        const int i = branch ? (idx - args.count) : idx;
        lane = args.dst_offset + (branch ? args.pair_stride : 0) + i;
    }
    if (lane < 0 || lane >= batch.games) {
        return;
    }
    const u32 rp = batch.hot[fast::aosoa_idx(lane, fast::kHotWords, fast::kRoundPack)];
    if (((rp >> 27U) & 3U) != 0U) {
        return;
    }
    u8* const dd = batch.deck + static_cast<std::size_t>(lane) * fast::kDeckStride;
    if (dd[kDeckPerSeatFlagOff] != 0U) {
        return;
    }
    const int next_ix = static_cast<int>(static_cast<i8>(rp & 0xFFU));
    const int last_ix = static_cast<int>(static_cast<i8>((rp >> 8U) & 0xFFU));
    if (next_ix < kDeadWallTiles - 1 || next_ix > kFirstDrawIndex) {
        return;
    }
    for (int ix = next_ix + 1; ix <= kFirstDrawIndex; ++ix) {
        dd[ix] = kDrawnDeckSentinel;
    }
    const int d = kFirstDrawIndex - next_ix;
    const u32 f1 = batch.hot[fast::aosoa_idx(lane, fast::kHotWords, fast::kFlags1)];
    const int dealer = static_cast<int>((f1 >> 10U) & 3U);
    for (int p = 0; p < kPlayers; ++p) {
        const int rel = (p - dealer) & 3;
        dd[kDeckSeatCntOff + p] = static_cast<u8>((d - rel + 3) >> 2);
    }
    dd[kDeckPerSeatFlagOff] = 1U;

    // Refresh cm.{has_yaku,fan,fu}[left_p][1] on 0->1 when claims are pending after a discard
    // and per-seat draw queues shift next_drawer's next draw (`new_next_ix != next_ix`),
    // matching `mahcu_tpu_pool.hpp:enable_per_seat_queues_on_state` with STACK: 0.
    __shared__ InjectHeroWinSmem sh_hw;
    const int tgt = static_cast<int>((f1 >> 21U) & 0x3FU) - 1;
    const bool kan_decl = ((f1 >> 28U) & 1U) != 0U;
    const int last_p = static_cast<int>((f1 >> 12U) & 7U) - 1;
    if (tgt < 0 || tgt >= kTileTypesWithRed || kan_decl || last_p < 0 || last_p >= kPlayers) {
        return;
    }
    const int left_p = (last_p + 1) & 3;
    const int new_next_ix = peek_seat_draw_ix(dd, dd + kDeckSeatCntOff, dealer, left_p, last_ix);
    if (new_next_ix == next_ix) {
        return;
    }
    const int new_next_tile =
        (new_next_ix >= 0 && new_next_ix < kPhysicalTiles) ? static_cast<int>(dd[new_next_ix]) : -1;
    const int new_next_type = (new_next_tile >= 0 && new_next_tile < kTileTypesWithRed)
        ? to_tile_type(new_next_tile)
        : -1;

    u32 hi_word = batch.hot[fast::aosoa_idx(lane, fast::kHotWords, fast::kHiMasksAndYaku)];
    if (((hi_word >> 24U) & 0xFFU) != 0xFFU && new_next_tile >= 0) {
        hi_word = (hi_word & 0x00FFFFFFU) | (static_cast<u32>(new_next_tile & 0xFF) << 24U);
        batch.hot[fast::aosoa_idx(lane, fast::kHotWords, fast::kHiMasksAndYaku)] = hi_word;
    }

    fast::ColdMeta& cm = batch.cold[lane];
    bool left_cw = false;
    if (new_next_type >= 0) {
        const u32 cw_lo =
            batch.hot[fast::aosoa_idx(lane, fast::kHotWords, fast::kCanWinLo0 + left_p)];
        const u32 cw_hi = (hi_word >> static_cast<u32>(left_p * 2)) & 3U;
        left_cw = (new_next_type < 32)
            ? (((cw_lo >> static_cast<u32>(new_next_type)) & 1U) != 0U)
            : (((cw_hi >> static_cast<u32>(new_next_type - 32)) & 1U) != 0U);
    }
    if (!left_cw) {
        cm.has_yaku[left_p][1] = 0U;
        cm.fan[left_p][1] = 0;
        cm.fu[left_p][1] = 0;
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const u32 f0 = batch.hot[fast::aosoa_idx(lane, fast::kHotWords, fast::kFlags0)];
    const bool seat_rii = ((f0 >> static_cast<u32>(left_p)) & 1U) != 0U;
    i8* const dora = sh_hw.dora[tid];
#pragma unroll
    for (int f = 0; f < kTileTypes; ++f) {
        dora[f] = 0;
    }
#pragma unroll
    for (int i = 0; i < kMaxDoraIndicators; ++i) {
        const int ind = static_cast<int>(cm.dora_indicators[i]);
        if (ind >= 0) {
            dora[dora_of_indicator(to_tile_type(ind))] += 1;
        }
        if (seat_rii && args.enable_ura_dora) {
            const int ura = static_cast<int>(cm.ura_dora_indicators[i]);
            if (ura >= 0) {
                dora[dora_of_indicator(to_tile_type(ura))] += 1;
            }
        }
    }
    const u32 hm = batch.hot[fast::aosoa_idx(lane, fast::kHotWords, fast::kHandM0 + left_p)];
    const u32 hp = batch.hot[fast::aosoa_idx(lane, fast::kHotWords, fast::kHandP0 + left_p)];
    const u32 hs = batch.hot[fast::aosoa_idx(lane, fast::kHotWords, fast::kHandS0 + left_p)];
    const u32 hz = batch.hot[fast::aosoa_idx(lane, fast::kHotWords, fast::kHandZ0 + left_p)];
    const int n_meld = static_cast<int>((hz >> 24U) & 7U);
    i8* const h37 = sh_hw.hand37[tid];
    expand_hand37_local(h37, hm, hp, hs, hz);
    u16* const melds = sh_hw.melds[tid];
#pragma unroll
    for (int m = 0; m < kMaxMelds; ++m) {
        melds[m] = batch.melds[fast::aosoa_idx(lane, 16, left_p * kMaxMelds + m)];
    }
    const int prev_wind = static_cast<int>(cm.round) / kPlayers;
    const int seat_wind = static_cast<int>(cm.seat_wind[left_p]);
    const YakuValue yv = yaku_evaluate(
        tables,
        h37,
        melds,
        n_meld,
        new_next_tile,
        seat_rii,
        /*is_ron=*/false,
        prev_wind,
        seat_wind,
        dora,
        args.use_red_fives,
        nullptr,
        args.enable_single_double_yakuman
    );
    cm.has_yaku[left_p][1] = yv.has_yaku ? 1U : 0U;
    cm.fan[left_p][1] = yv.fan;
    cm.fu[left_p][1] = yv.fu;
}

__global__ void __launch_bounds__(
    64,
    4
) inject_belief_worlds_kernel(fast::DeviceBatch batch, Tables tables, InjectArgs args) {
    const int k = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (k >= args.v.num_worlds || k >= batch.games) {
        return;
    }

    const int hero = args.v.hero_seat & 3;
    u32 hi_word = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kHiMasksAndYaku)];
    u32 flags0 = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kFlags0)];
    const u32 flags1 = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kFlags1)];
    u32 cold_act = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kColdAction)];
    const int tgt = static_cast<int>((flags1 >> 21U) & 0x3FU) - 1;
    const bool has_tgt = (tgt >= 0 && tgt < kTileTypesWithRed);
    const bool kan_decl = ((flags1 >> 28U) & 1U) != 0U;
    const int ttype = has_tgt ? to_tile_type(tgt) : -1;
    u32 opp_kokushi_tgt_mask = 0U;

    // 1. Overwrite each opponent's 4 SWAR hand words (preserving meld_count & n_kan in bits 24..29),
    //    recompute exact 34-bit wait mask, sync kColdAction tenpai_bits[opp], sync river-based
    //    furiten_by_discard, and clear leaked ground-truth furiten_by_pass.
#pragma unroll 1
    for (int rel = 1; rel <= 3; ++rel) {
        const int opp = (hero + rel) & 3;
        const std::size_t h_off =
            (static_cast<std::size_t>(k) * 3U + static_cast<std::size_t>(rel - 1)) * 34U;
        const std::size_t a_off =
            (static_cast<std::size_t>(k) * 3U + static_cast<std::size_t>(rel - 1)) * 3U;
        const std::uint8_t* const cnt = args.v.opp_hands_3x34 + h_off;
        const std::uint8_t* const aka = args.v.opp_aka_3x3 + a_off;

        u32 hm = 0U, hp = 0U, hs = 0U, hz = 0U;
        u32 sm = 0U, sp = 0U, ss = 0U;
#pragma unroll
        for (int r = 0; r < 9; ++r) {
            const u32 cm = static_cast<u32>(cnt[r]) & 7U;
            const u32 cp = static_cast<u32>(cnt[9 + r]) & 7U;
            const u32 cs = static_cast<u32>(cnt[18 + r]) & 7U;
            hm |= cm << static_cast<u32>(r * 3);
            hp |= cp << static_cast<u32>(r * 3);
            hs |= cs << static_cast<u32>(r * 3);
            sm += cm;
            sp += cp;
            ss += cs;
        }
        hm |= (sm & 31U) << 27U;
        hp |= (sp & 31U) << 27U;
        hs |= (ss & 31U) << 27U;
#pragma unroll
        for (int h = 0; h < 7; ++h) {
            hz |= (static_cast<u32>(cnt[27 + h]) & 7U) << static_cast<u32>(h * 3);
        }
        const u32 old_hz = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kHandZ0 + opp)];
        const u32 keep_melds = old_hz & (0x3FU << 24U);  // bits 24..26 meld_count, 27..29 n_kan
        const u32 aka_bits = ((static_cast<u32>(aka[0]) & 1U) << 21U) |
            ((static_cast<u32>(aka[1]) & 1U) << 22U) | ((static_cast<u32>(aka[2]) & 1U) << 23U);
        hz |= aka_bits | keep_melds;

        batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kHandM0 + opp)] = hm;
        batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kHandP0 + opp)] = hp;
        batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kHandS0 + opp)] = hs;
        batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kHandZ0 + opp)] = hz;

        u64 cw = swar::fast_can_win_mask(tables, hm, hp, hs, hz);
        const u32 n_meld = (keep_melds >> 24U) & 7U;
        if (n_meld == 0U) {
            const u64 kok_cw = kokushi_wait_mask_swar(hm, hp, hs, hz);
            cw |= kok_cw;
            if (has_tgt && ((kok_cw >> static_cast<u32>(ttype)) & 1ULL) != 0ULL) {
                opp_kokushi_tgt_mask |= 1U << static_cast<u32>(rel - 1);
            }
        }
        batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kCanWinLo0 + opp)] =
            static_cast<u32>(cw & 0xFFFFFFFFULL);
        const u32 cw_hi = static_cast<u32>((cw >> 32U) & 3U);
        hi_word =
            (hi_word & ~(3U << static_cast<u32>(opp * 2))) | (cw_hi << static_cast<u32>(opp * 2));

        // Sync kColdAction tenpai bit (16 + opp) so fast_hot cw_has_bit and Haitei noten/renchan
        // reflect the injected world rather than root's hidden opponent hands.
        if (cw != 0ULL) {
            cold_act |= 1U << static_cast<u32>(16 + opp);
        } else {
            cold_act &= ~(1U << static_cast<u32>(16 + opp));
        }

        // Sync river-based furiten_by_discard (bit 16 + opp), clear hidden non-riichi
        // furiten_by_pass (bit 20 + opp) so ground-truth temporary pass-furiten never leaks,
        // and reconstruct exact public permanent riichi pass-furiten from post-riichi discards!
        const u32 rm_lo = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kRiverMaskLo0 + opp)];
        const u32 rm_hi = (hi_word >> static_cast<u32>(8 + opp * 2)) & 3U;
        const u64 rmask = static_cast<u64>(rm_lo) | (static_cast<u64>(rm_hi) << 32U);
        const bool is_furiten_disc = (cw & rmask) != 0ULL;
        if (is_furiten_disc) {
            flags0 |= 1U << static_cast<u32>(16 + opp);
        } else {
            flags0 &= ~(1U << static_cast<u32>(16 + opp));
        }
        flags0 &= ~(1U << static_cast<u32>(20 + opp));
        const bool opp_riichi_accepted = ((flags0 >> static_cast<u32>(opp)) & 1U) != 0U;
        if (opp_riichi_accepted && cw != 0ULL) {
            const u32 rp_h = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kRoundPack)];
            const int rstep = static_cast<int>((rp_h >> 16U) & 0xFFU);
            int h_lim = (rstep < kActionHistoryLength) ? rstep : kActionHistoryLength;
            // On a live discard claim window (`has_tgt && !kan_decl`), `history[rstep - 1]`
            // ALREADY holds the current unclaimed discard `tgt` (`rules.hpp:1340`). Exclude it
            // so riichi opponents waiting on `tgt` are not permanently self-furitened!
            if (has_tgt && !kan_decl && h_lim > 0) {
                --h_lim;
            }
            bool seen_rii = false;
            u64 post_rii_disc = 0ULL;
            for (int hi = 0; hi < h_lim; ++hi) {
                const u16 ent = batch.history[fast::aosoa_idx(k, 200, hi)];
                const int ep = static_cast<int>((ent >> 9U) & 3U);
                const int ea = static_cast<int>(ent & 0x7FU);
                if (!seen_rii) {
                    if (ep == opp && ea == kActionRiichi) {
                        seen_rii = true;
                    }
                    continue;
                }
                if (ea < kTileTypesWithRed) {
                    post_rii_disc |= 1ULL << static_cast<u32>(to_tile_type(ea));
                }
            }
            if ((cw & post_rii_disc) != 0ULL) {
                flags0 |= 1U << static_cast<u32>(20 + opp);
            }
        }
    }
    // Bug 1A: clear stale lookahead tile indices (bits 16..31 = 0xFFFF => -1, -1) so
    // download_states(materialize_yaku=true) never overwrites the rebuilt Hero/opponent win
    // cache with pre-injection lookahead tiles when yaku_stale = 1.
    hi_word |= 0xFFFF0000U;
    batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kHiMasksAndYaku)] = hi_word;
    batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kFlags0)] = flags0;
    batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kColdAction)] = cold_act;

    // Mark yaku_stale so subsequent rollouts recompute yaku cleanly.
    u32 dm = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kDiscAndMeta)];
    dm |= (1U << 28U);
    batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kDiscAndMeta)] = dm;

    int total_kans = 0;
#pragma unroll
    for (int p = 0; p < kPlayers; ++p) {
        const u32 hz_p = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kHandZ0 + p)];
        total_kans += static_cast<int>((hz_p >> 27U) & 7U);
    }
    if (total_kans > kMaxKansPerRound) {
        total_kans = kMaxKansPerRound;
    }

    // 2. Deterministically shuffle unseen wall bag 1-to-1 into all unseen slots of
    //    deck[0..next_deck_ix] (live wall + un-drawn dead wall + remaining rinshan + ura-dora),
    //    strictly preserving revealed omote dora indicators deck[9 - 2*i] and drawn rinshan
    //    deck[10..10+total_kans-1]. Runs BEFORE claim/win yaku rebuild so BOTH Hero and injected
    //    opponents evaluate strictly against THIS world's sampled ura-dora (zero root leakage).
    if (args.v.wall_bag_34 != nullptr) {
        const u32 rp = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kRoundPack)];
        const int next_ix = static_cast<int>(static_cast<i8>(rp & 0xFFU));
        const int n_kan_doras = static_cast<int>((rp >> 24U) & 7U);
        const int n_ind =
            (n_kan_doras + 1 < kMaxDoraIndicators) ? (n_kan_doras + 1) : kMaxDoraIndicators;
        auto is_skipped = [&](int d) -> bool {
            if ((d & 1) == 1 && d <= kFirstDoraIndicatorIndex &&
                d >= kFirstDoraIndicatorIndex - 2 * (n_ind - 1)) {
                return true;
            }
            return d >= kRinshanIndex && d < kRinshanIndex + total_kans;
        };
        const int skip_cnt = n_ind + total_kans;
        const int unseen_dead = kDeadWallTiles - skip_cnt;
        auto logical_to_deck = [&](int pos) -> int {
            if (pos >= unseen_dead) {
                return pos + skip_cnt;
            }
            int seen = 0;
            for (int d = 0; d < kDeadWallTiles; ++d) {
                if (!is_skipped(d)) {
                    if (seen == pos) {
                        return d;
                    }
                    ++seen;
                }
            }
            return kDeadWallTiles;
        };

        const int max_slots = (next_ix >= kDeadWallTiles - 1 && next_ix < kPhysicalTiles)
            ? ((next_ix + 1) - skip_cnt)
            : 0;
        u8* const deck = batch.deck + static_cast<std::size_t>(k) * fast::kDeckStride;
        const std::uint8_t* const bag = args.v.wall_bag_34 + static_cast<std::size_t>(k) * 34U;
        const std::uint8_t* const waka = (args.v.wall_aka_3 != nullptr)
            ? (args.v.wall_aka_3 + static_cast<std::size_t>(k) * 3U)
            : nullptr;

        int written = 0;
        for (int f = 0; f < kTileTypes && written < max_slots; ++f) {
            const int c = static_cast<int>(bag[f]);
            int aka_c = 0;
            const int s_red = suit_of_red5_face(f);
            if (s_red >= 0 && waka != nullptr && waka[s_red] != 0U && c > 0) {
                aka_c = 1;
            }
            for (int j = 0; j < c && written < max_slots; ++j) {
                const u8 tile = static_cast<u8>((j < aka_c) ? (34 + s_red) : f);
                const int d_idx = logical_to_deck(written);
                if (d_idx <= next_ix && d_idx < kPhysicalTiles) {
                    deck[d_idx] = tile;
                }
                ++written;
            }
        }
        // In-place uniform Fisher-Yates across all `written` unseen wall + dead-wall slots.
        const u64 seed =
            (args.v.world_seeds != nullptr) ? args.v.world_seeds[k] : lane_seed(0x574F524C44ULL, k);
        WallRng rng = wall_rng_init(seed, static_cast<u32>(k));
        for (int idx = written - 1; idx > 0; --idx) {
            const int other = static_cast<int>(rng_below(rng, static_cast<u32>(idx + 1)));
            const int da = logical_to_deck(idx);
            const int db = logical_to_deck(other);
            if (da <= next_ix && db <= next_ix) {
                const u8 tmp = deck[da];
                deck[da] = deck[db];
                deck[db] = tmp;
            }
        }
        // Sync ura_dora_indicators in ColdMeta from shuffled deck[8 - 2*i]; clear unrevealed slots.
        fast::ColdMeta& cm = batch.cold[k];
        for (int i = 0; i < kMaxDoraIndicators; ++i) {
            if (i < n_ind) {
                const int ura_idx = kFirstDoraIndicatorIndex - 1 - 2 * i;
                cm.ura_dora_indicators[i] =
                    (ura_idx >= 0 && ura_idx <= next_ix) ? static_cast<i8>(deck[ura_idx]) : -1;
            } else {
                cm.ura_dora_indicators[i] = -1;
            }
        }
        // Wave C Per-Seat Draw Queues: when enabled on this rollout lane, mark already-drawn
        // upper slots [next_ix+1..83] with kDrawnDeckSentinel and initialize exact bijective
        // per-seat draw cursors matching [14..next_ix].
        if (deck[kDeckPerSeatFlagOff] != 0U && next_ix >= kDeadWallTiles - 1 &&
            next_ix <= kFirstDrawIndex) {
            for (int ix = next_ix + 1; ix <= kFirstDrawIndex; ++ix) {
                deck[ix] = kDrawnDeckSentinel;
            }
            const int d = kFirstDrawIndex - next_ix;
            const u32 f1_w = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kFlags1)];
            const int dealer = static_cast<int>((f1_w >> 10U) & 3U);
            for (int p = 0; p < kPlayers; ++p) {
                const int rel = (p - dealer) & 3;
                deck[kDeckSeatCntOff + p] = static_cast<u8>((d - rel + 3) >> 2);
            }
        }
    }

    // 3. Rebuild Hero's immediate Ron/Tsumo win-scoring cache AND (Bug 1B) on Hero claim/chankan
    //    turns (`tgt >= 0`) clear stale opponent claims/ColdMeta and rebuild injected opponents'
    //    exact Ron (+ Pon/OpenKan/Shimocha Chi) claims strictly from THIS world's hands & sampled
    //    ura-dora using one shared `yaku_evaluate` call site and `sh_hw` SMEM (ZERO extra SMEM,
    //    STACK: 0).
    __shared__ InjectHeroWinSmem sh_hw;
    const int tid = static_cast<int>(threadIdx.x);
    fast::ColdMeta& cm_h = batch.cold[k];
    cm_h.has_yaku[hero][0] = 0U;
    cm_h.has_yaku[hero][1] = 0U;
    cm_h.fan[hero][0] = 0;
    cm_h.fan[hero][1] = 0;
    cm_h.fu[hero][0] = 0;
    cm_h.fu[hero][1] = 0;

    u32 clo = 0U;
    u32 chi = 0U;
    u32 hero_claim = 0U;
    const u32 pending_win_mask = (flags1 >> 4U) & 0xFU;
    if (has_tgt) {
        clo = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kClaimLo)];
        chi = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kClaimHi)];
        hero_claim = fast::get_claim(clo, chi, hero);
#pragma unroll
        for (int rel = 1; rel <= 3; ++rel) {
            const int opp = (hero + rel) & 3;
            if (((pending_win_mask >> static_cast<u32>(opp)) & 1U) != 0U) {
                continue;
            }
            fast::set_claim(clo, chi, opp, 0U);
            batch.pmask[fast::aosoa_idx(k, 12, opp * 3 + 0)] = 0U;
            batch.pmask[fast::aosoa_idx(k, 12, opp * 3 + 1)] = 0U;
            batch.pmask[fast::aosoa_idx(k, 12, opp * 3 + 2)] = 0U;
            cm_h.has_yaku[opp][0] = 0U;
            cm_h.has_yaku[opp][1] = 0U;
            cm_h.fan[opp][0] = 0;
            cm_h.fan[opp][1] = 0;
            cm_h.fu[opp][0] = 0;
            cm_h.fu[opp][1] = 0;
        }
    }

    const u32 em2 = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kEnvMask2)];
    const bool hero_can_tsumo = ((em2 >> static_cast<u32>(kActionTsumo - 64)) & 1U) != 0U;
    const bool hero_can_ron = ((em2 >> static_cast<u32>(kActionRon - 64)) & 1U) != 0U;
    const u32 hero_open_claims = (em2 >> 10U) & 0x7FFU;
    const bool hero_open_pon_kan = (hero_open_claims & fast::kClaimPonKanBits) != 0U;
    const int last_draw = static_cast<int>((flags1 >> 15U) & 0x3FU) - 1;
    const bool post_ron = pending_win_mask != 0U;
    const int last_p = static_cast<int>((flags1 >> 12U) & 7U) - 1;
    const u32 rp_c = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kRoundPack)];
    const int next_ix_c = static_cast<int>(static_cast<i8>(rp_c & 0xFFU));
    const int last_ix_c = static_cast<int>(static_cast<i8>((rp_c >> 8U) & 0xFFU));
    const bool is_haitei_c = (((flags1 >> 30U) & 1U) != 0U) || (next_ix_c < last_ix_c);
    const int left_p = (last_p >= 0 && last_p < kPlayers) ? ((last_p + 1) & 3) : -1;
    const int dist_hero = (last_p >= 0 && last_p < kPlayers) ? ((hero - last_p + 4) & 3) : 0;
    const int tgroup = (ttype >= 0 && ttype < 27) ? (ttype / 9) : 3;
    const int tidx = (tgroup < 3) ? (ttype - tgroup * 9) : (ttype - 27);
    const bool can_opp_claim = has_tgt && last_p >= 0 && last_p < kPlayers;
    const int prev_wind = static_cast<int>(cm_h.round) / kPlayers;

    // Distinguish closed-kan (Ankan) vs added-kan (Kakan) during Chankan windows:
    // ONLY Kokushi Musou may Chankan an Ankan (`rules.hpp:703-710`).
    bool is_ankan_chankan = false;
    if (kan_decl && can_opp_claim) {
        const int l_mc = static_cast<int>(
            (batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kHandZ0 + last_p)] >> 24U) & 7U
        );
        for (int m = 0; m < l_mc && m < kMaxMelds; ++m) {
            const u16 mw = batch.melds[fast::aosoa_idx(k, 16, last_p * kMaxMelds + m)];
            if (!meld_is_empty(mw) && meld_target_type(mw) == ttype && meld_is_closed_kan(mw)) {
                is_ankan_chankan = true;
                break;
            }
        }
    }

#pragma unroll 1
    for (int pass = 0; pass < 5; ++pass) {
        const int seat = (pass < kPlayers) ? ((hero + pass) & 3) : (kan_decl ? last_p : left_p);
        bool do_eval = false;
        bool is_ron = true;
        int win_tile = tgt;
        int extra_kan_doras = 0;
        u32 opp_c = 0U;
        const bool seat_rii = (seat >= 0 && seat < kPlayers)
            ? (((flags0 >> static_cast<u32>(seat)) & 1U) != 0U)
            : false;

        if (pass == 0) {
            if (hero_can_tsumo || hero_can_ron) {
                is_ron = hero_can_ron;
                win_tile = is_ron ? tgt : last_draw;
                do_eval = (win_tile >= 0 && win_tile < kTileTypesWithRed);
            }
        } else if (pass == 4) {
            // Rebuild cm_h.{has_yaku,fan,fu}[seat][1] (kWinNextDraw) from THIS world's shuffled
            // deck and ura-dora using the single shared yaku_evaluate call site (STACK: 0):
            //   - ordinary discard (!kan_decl): left_p's next live-wall draw
            //   - Chankan window (kan_decl):    last_p's dead-wall Rinshan draw + post-pass dora
            if (has_tgt && !kan_decl && !post_ron && left_p >= 0 && next_ix_c >= last_ix_c) {
                const u8* const dk_l = batch.deck + static_cast<std::size_t>(k) * fast::kDeckStride;
                const int dealer_l = static_cast<int>((flags1 >> 10U) & 3U);
                const int draw_ix = (dk_l[kDeckPerSeatFlagOff] != 0U)
                    ? peek_seat_draw_ix(dk_l, dk_l + kDeckSeatCntOff, dealer_l, left_p, last_ix_c)
                    : next_ix_c;
                const int next_tile = (draw_ix >= 0 && draw_ix < kPhysicalTiles)
                    ? static_cast<int>(dk_l[draw_ix])
                    : -1;
                const int next_type = (next_tile >= 0 && next_tile < kTileTypesWithRed)
                    ? to_tile_type(next_tile)
                    : -1;
                if (next_type >= 0) {
                    const u32 cw_lo =
                        batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kCanWinLo0 + left_p)];
                    const u32 cw_hi = (hi_word >> static_cast<u32>(left_p * 2)) & 3U;
                    const bool left_cw = (next_type < 32)
                        ? (((cw_lo >> static_cast<u32>(next_type)) & 1U) != 0U)
                        : (((cw_hi >> static_cast<u32>(next_type - 32)) & 1U) != 0U);
                    if (left_cw) {
                        is_ron = false;
                        win_tile = next_tile;
                        do_eval = true;
                    }
                }
            } else if (
                has_tgt && kan_decl && !post_ron && last_p >= 0 && last_p < kPlayers &&
                total_kans < kMaxKansPerRound
            ) {
                const u8* const dk_l = batch.deck + static_cast<std::size_t>(k) * fast::kDeckStride;
                const int rin_tile = static_cast<int>(dk_l[kRinshanIndex + total_kans]);
                const int rin_type =
                    (rin_tile >= 0 && rin_tile < kTileTypesWithRed) ? to_tile_type(rin_tile) : -1;
                if (rin_type >= 0) {
                    const u32 cw_lo =
                        batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kCanWinLo0 + last_p)];
                    const u32 cw_hi = (hi_word >> static_cast<u32>(last_p * 2)) & 3U;
                    const bool rin_cw = (rin_type < 32)
                        ? (((cw_lo >> static_cast<u32>(rin_type)) & 1U) != 0U)
                        : (((cw_hi >> static_cast<u32>(rin_type - 32)) & 1U) != 0U);
                    if (rin_cw) {
                        is_ron = false;
                        win_tile = rin_tile;
                        do_eval = true;
                        if (args.enable_kan_dora) {
                            const int n_kd = static_cast<int>((rp_c >> 24U) & 7U);
                            extra_kan_doras =
                                ((n_kd < total_kans) ? 1 : 0) + (is_ankan_chankan ? 1 : 0);
                        }
                    }
                }
            }
        } else if (
            can_opp_claim && seat != last_p &&
            (((pending_win_mask >> static_cast<u32>(seat)) & 1U) == 0U)
        ) {
            const int dist_seat = (seat - last_p + 4) & 3;
            const u32 cw_lo =
                batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kCanWinLo0 + seat)];
            const u32 cw_hi = (hi_word >> static_cast<u32>(seat * 2)) & 3U;
            const bool opp_cw = (ttype < 32)
                ? (((cw_lo >> static_cast<u32>(ttype)) & 1U) != 0U)
                : (((cw_hi >> static_cast<u32>(ttype - 32)) & 1U) != 0U);
            const bool opp_fur = (((flags0 >> static_cast<u32>(16 + seat)) |
                                   (flags0 >> static_cast<u32>(20 + seat))) &
                                  1U) != 0U;
            const bool opp_kokushi_tgt =
                ((opp_kokushi_tgt_mask >> static_cast<u32>(pass - 1)) & 1U) != 0U;
            const bool ankan_blocks_ron =
                is_ankan_chankan && (!args.enable_kokushi_ankan_chankan || !opp_kokushi_tgt);
            // Respect claim priority (`mask.hpp:204-295`): an opponent can only still hold an
            // unanswered Ron when Hero is currently at Priority 3 (Ron) AND `seat` follows Hero
            // in counterclockwise order from `last_p`. Earlier seats or lower Hero claim tiers
            // (Pon/OpenKan/Chi) mean `seat`'s Ron opportunity already elapsed.
            const bool opp_ron_still_open =
                hero_can_ron && (dist_seat > dist_hero) && (!post_ron || args.allow_double_ron);
            if (opp_cw && !opp_fur && !ankan_blocks_ron) {
                if (opp_ron_still_open) {
                    do_eval = true;
                    is_ron = true;
                    win_tile = tgt;
                } else {
                    // Seat's Ron window already elapsed without Ronning -> pass-furiten!
                    flags0 |= 1U << static_cast<u32>(20 + seat);
                }
            }
            if (!post_ron && !kan_decl && !is_haitei_c && !seat_rii) {
                const u32 ohm =
                    batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kHandM0 + seat)];
                const u32 ohp =
                    batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kHandP0 + seat)];
                const u32 ohs =
                    batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kHandS0 + seat)];
                const u32 ohz =
                    batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kHandZ0 + seat)];
                // Pon/OpenKan (Priority 2/1) is only still open to an opponent while Hero is at
                // Priority 3 (Ron); once Hero is offered Pon/OpenKan or Chi, opponent Pon/Kan has
                // already elapsed (or is impossible by tile conservation).
                if (hero_can_ron && (hero_claim & fast::kClaimPonKanBits) == 0U) {
                    const u32 grp_w =
                        (tgroup == 0) ? ohm : ((tgroup == 1) ? ohp : ((tgroup == 2) ? ohs : ohz));
                    const u32 folded = (grp_w >> static_cast<u32>(tidx * 3)) & 7U;
                    if (folded >= 2U) {
                        if (tgroup < 3 && tidx == 4) {
                            const u32 hr = (ohz >> static_cast<u32>(21 + tgroup)) & 1U;
                            const u32 blk = folded - hr;
                            if (blk >= 2U) {
                                opp_c |= fast::kClaimPonBit;
                            }
                            if (blk >= 1U && hr != 0U) {
                                opp_c |= fast::kClaimPonRedBit;
                            }
                        } else {
                            opp_c |= fast::kClaimPonBit;
                        }
                        if (total_kans < kMaxKansPerRound && folded == 3U) {
                            opp_c |= fast::kClaimOpenKanBit;
                        }
                    }
                }
                // Shimocha Chi (Priority 0) is only still open when Hero is at Ron or Pon/OpenKan.
                if ((hero_can_ron || hero_open_pon_kan) && seat == left_p && tgroup < 3) {
                    opp_c |= compute_chi_claims_word(ohm, ohp, ohs, ohz, tgroup, tidx);
                }
            }
        }

        if (do_eval) {
            i8* const dora = sh_hw.dora[tid];
#pragma unroll
            for (int f = 0; f < kTileTypes; ++f) {
                dora[f] = 0;
            }
#pragma unroll
            for (int i = 0; i < kMaxDoraIndicators; ++i) {
                const int ind = static_cast<int>(cm_h.dora_indicators[i]);
                if (ind >= 0) {
                    dora[dora_of_indicator(to_tile_type(ind))] += 1;
                }
                if (seat_rii && args.enable_ura_dora) {
                    const int ura = static_cast<int>(cm_h.ura_dora_indicators[i]);
                    if (ura >= 0) {
                        dora[dora_of_indicator(to_tile_type(ura))] += 1;
                    }
                }
            }
            if (extra_kan_doras > 0) {
                const u8* const dk_d = batch.deck + static_cast<std::size_t>(k) * fast::kDeckStride;
                const int n_kd = static_cast<int>((rp_c >> 24U) & 7U);
                for (int step = 1; step <= extra_kan_doras; ++step) {
                    const int dk = n_kd + step;
                    if (dk < kMaxDoraIndicators) {
                        const int kdix = kFirstDoraIndicatorIndex - 2 * dk;
                        if (kdix >= 1 && kdix < kPhysicalTiles) {
                            const int kind = static_cast<int>(dk_d[kdix]);
                            if (kind >= 0 && kind < kTileTypesWithRed) {
                                dora[dora_of_indicator(to_tile_type(kind))] += 1;
                            }
                            if (seat_rii && args.enable_ura_dora) {
                                const int kura = static_cast<int>(dk_d[kdix - 1]);
                                if (kura >= 0 && kura < kTileTypesWithRed) {
                                    dora[dora_of_indicator(to_tile_type(kura))] += 1;
                                }
                            }
                        }
                    }
                }
            }
            const u32 hm = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kHandM0 + seat)];
            const u32 hp = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kHandP0 + seat)];
            const u32 hs = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kHandS0 + seat)];
            const u32 hz = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kHandZ0 + seat)];
            const int n_meld = static_cast<int>((hz >> 24U) & 7U);
            i8* const h37 = sh_hw.hand37[tid];
            expand_hand37_local(h37, hm, hp, hs, hz);
            if (pass == 0 && !is_ron && h37[win_tile] > 0) {
                // Hero's 14-tile Tsumo hand already includes last_draw; yaku_evaluate folds
                // `win_tile` in, matching pre-draw yaku_lookahead.
                h37[win_tile] = static_cast<i8>(h37[win_tile] - 1);
            }
            u16* const melds = sh_hw.melds[tid];
#pragma unroll
            for (int m = 0; m < kMaxMelds; ++m) {
                melds[m] = batch.melds[fast::aosoa_idx(k, 16, seat * kMaxMelds + m)];
            }
            const int seat_wind = static_cast<int>(cm_h.seat_wind[seat]);
            const YakuValue yv = yaku_evaluate(
                tables,
                h37,
                melds,
                n_meld,
                win_tile,
                seat_rii,
                is_ron,
                prev_wind,
                seat_wind,
                dora,
                args.use_red_fives,
                nullptr,
                args.enable_single_double_yakuman
            );
            const int ycol = (pass == 4) ? 1 : 0;
            cm_h.has_yaku[seat][ycol] = yv.has_yaku ? 1U : 0U;
            cm_h.fan[seat][ycol] = yv.fan;
            cm_h.fu[seat][ycol] = yv.fu;
            if (pass > 0 && pass < kPlayers) {
                if (yv.has_yaku || is_haitei_c || kan_decl) {
                    opp_c |= fast::kClaimRonBit;
                } else {
                    // Completed hand without yaku triggers temporary pass-furiten (rules.hpp:414).
                    flags0 |= 1U << static_cast<u32>(20 + seat);
                }
            }
        }

        if (pass > 0 && pass < kPlayers && opp_c != 0U) {
            fast::set_claim(clo, chi, seat, opp_c);
            batch.pmask[fast::aosoa_idx(k, 12, seat * 3 + 2)] = opp_c << 10U;
        }
    }

    if (has_tgt) {
        batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kClaimLo)] = clo;
        batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kClaimHi)] = chi;
        batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kFlags0)] = flags0;
    }
}

__global__ void __launch_bounds__(
    kSearchBlock,
    2
) compute_analytical_dealin_table_kernel(fast::DeviceBatch batch, Tables tables, DealInArgs args) {
    __shared__ DealInShared sh;
    const int tid = static_cast<int>(threadIdx.x);
    const int k = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (k >= args.num_worlds || k >= batch.games) {
        return;
    }

    const int hero = args.hero_seat & 3;
    const fast::ColdMeta& cm = batch.cold[k];
    const u32 f0 = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kFlags0)];
    const u32 f1 = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kFlags1)];
    const u32 hi_word = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kHiMasksAndYaku)];
    const int dealer = static_cast<int>((f1 >> 10U) & 3U);
    const u32 rp_di = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kRoundPack)];
    const int next_ix_di = static_cast<int>(static_cast<i8>(rp_di & 0xFFU));
    const int last_ix_di = static_cast<int>(static_cast<i8>((rp_di >> 8U) & 0xFFU));
    const bool is_haitei = (((f1 >> 30U) & 1U) != 0U) || (next_ix_di < last_ix_di);
    const int prev_wind = static_cast<int>(cm.round) / kPlayers;

    // Build omote (slot 0) and omote+ura (slot 1) dora tables in shared memory.
    i8* const dora0 = sh.dora[tid][0];
    i8* const dora1 = sh.dora[tid][1];
#pragma unroll
    for (int t = 0; t < kTileTypes; ++t) {
        dora0[t] = 0;
        dora1[t] = 0;
    }
#pragma unroll
    for (int i = 0; i < kMaxDoraIndicators; ++i) {
        const int ind = static_cast<int>(cm.dora_indicators[i]);
        if (ind >= 0) {
            dora0[dora_of_indicator(to_tile_type(ind))] += 1;
        }
        const int ura = static_cast<int>(cm.ura_dora_indicators[i]);
        if (ura >= 0 && args.enable_ura_dora) {
            dora1[dora_of_indicator(to_tile_type(ura))] += 1;
        }
    }
#pragma unroll
    for (int t = 0; t < kTileTypes; ++t) {
        dora1[t] = static_cast<i8>(dora1[t] + dora0[t]);
    }

    // Track per-opponent Ron wait masks in 3 registers (ZERO local arrays, ZERO init overhead!).
    u64 opp_ron_mask0 = 0ULL;
    u64 opp_ron_mask1 = 0ULL;
    u64 opp_ron_mask2 = 0ULL;
    u32 joint_tenpai_mask = 0U;
    DealInTable34* const out = args.out;

    // Evaluate each relative opponent (1=shimo, 2=toimen, 3=kami).
#pragma unroll 1
    for (int rel = 1; rel <= 3; ++rel) {
        const int opp = (hero + rel) & 3;
        const u32 cw_lo = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kCanWinLo0 + opp)];
        const u32 cw_hi = (hi_word >> static_cast<u32>(opp * 2)) & 3U;
        u64 cw = static_cast<u64>(cw_lo) | (static_cast<u64>(cw_hi) << 32U);
        if (cw != 0ULL) {
            // Furiten opponents are still legally tenpai at exhaustive draw (Ryukyoku).
            joint_tenpai_mask |= (1U << static_cast<u32>(rel - 1));
        }
        const bool furiten =
            (((f0 >> static_cast<u32>(16 + opp)) | (f0 >> static_cast<u32>(20 + opp))) & 1U) != 0U;
        if (furiten || cw == 0ULL) {
            continue;
        }
        atomicAdd(&out->tenpai_opp_worlds[rel - 1], 1U);

        const u32 hm = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kHandM0 + opp)];
        const u32 hp = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kHandP0 + opp)];
        const u32 hs = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kHandS0 + opp)];
        const u32 hz = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kHandZ0 + opp)];
        const int n_meld = static_cast<int>((hz >> 24U) & 7U);
        const bool rii = ((f0 >> static_cast<u32>(opp)) & 1U) != 0U;
        const bool dbl_rii = ((f0 >> static_cast<u32>(8 + opp)) & 1U) != 0U;
        const bool ippatsu = (((f0 >> static_cast<u32>(12 + opp)) & 1U) != 0U) && rii;
        const int opp_wind = static_cast<int>(cm.seat_wind[opp]);
        const bool opp_is_dlr = (opp == dealer);

        i8* const h37 = sh.hand37[tid];
        expand_hand37_local(h37, hm, hp, hs, hz);
        u16* const melds = sh.melds[tid];
#pragma unroll
        for (int m = 0; m < kMaxMelds; ++m) {
            melds[m] = batch.melds[fast::aosoa_idx(k, 16, opp * kMaxMelds + m)];
        }

        // Loop strictly over active wait bits (typically 1..3 bits!).
        u64 rest = cw;
        while (rest != 0ULL) {
            const int t = __ffsll(static_cast<long long>(rest)) - 1;
            rest &= rest - 1ULL;
            if (t < 0 || t >= kTileTypes) {
                continue;
            }
            const YakuValue yv = yaku_evaluate(
                tables,
                h37,
                melds,
                n_meld,
                t,
                rii,
                /*is_ron=*/true,
                prev_wind,
                opp_wind,
                rii ? dora1 : dora0,
                args.use_red_fives,
                nullptr,
                args.enable_single_double_yakuman
            );
            const bool has_yaku = yv.has_yaku || is_haitei;
            if (!has_yaku) {
                continue;
            }
            const bool is_yak = (yv.has_yaku && yv.fu == 0);
            i32 fan = yv.fan;
            const i32 fu = is_yak ? 0 : ((yv.fu > 0) ? yv.fu : 30);
            if (!is_yak) {
                fan += (ippatsu ? 1 : 0) + (dbl_rii ? 1 : 0) + (is_haitei ? 1 : 0);
            }
            const i32 pts100 =
                win_score(yaku_score(fan, fu, args.enable_kiriage_mangan), opp_is_dlr);
            const float pts = static_cast<float>(pts100 * 100);
            const u64 bit = 1ULL << static_cast<u32>(t);
            if (rel == 1) {
                opp_ron_mask0 |= bit;
            } else if (rel == 2) {
                opp_ron_mask1 |= bit;
            } else {
                opp_ron_mask2 |= bit;
            }
            sh.opp_pts100[tid][rel - 1][t] = static_cast<u16>(pts100);
            atomicAdd(&out->opp_ron_prob[t][rel - 1], 1.0F);
            atomicAdd(&out->opp_ron_pts[t][rel - 1], pts);
            atomicAdd(&out->expected_ron_pts[t], pts);

            const int s_red = suit_of_red5_face(t);
            if (s_red >= 0) {
                const i32 fan_red = is_yak ? fan : (fan + (args.use_red_fives ? 1 : 0));
                const i32 pts100_red =
                    win_score(yaku_score(fan_red, fu, args.enable_kiriage_mangan), opp_is_dlr);
                const float pts_red = static_cast<float>(pts100_red * 100);
                sh.opp_pts100_red5[tid][rel - 1][s_red] = static_cast<u16>(pts100_red);
                atomicAdd(&out->opp_ron_pts_red5[s_red][rel - 1], pts_red);
                atomicAdd(&out->expected_ron_pts_red5[s_red], pts_red);
            }
        }
    }

    const u32 jt_m = joint_tenpai_mask & 7U;
    atomicAdd(&out->joint_tenpai_mask_worlds[jt_m], 1U);

    const DealInScores4 base_sc{cm.score[0], cm.score[1], cm.score[2], cm.score[3]};
    const u32 iw_pack = static_cast<u32>(cm.init_wind[0] & 3) |
        (static_cast<u32>(cm.init_wind[1] & 3) << 8U) |
        (static_cast<u32>(cm.init_wind[2] & 3) << 16U) |
        (static_cast<u32>(cm.init_wind[3] & 3) << 24U);
    const int round_num = static_cast<int>(cm.round);
    const i32 kyo100 = static_cast<i32>(cm.kyotaku) * kRiichiBetScore;
    const i32 honba100 = static_cast<i32>(cm.honba) * kHonbaScore;

    auto eval_world_ron = [&](int t, bool use_red5, int s_red, bool& ends_out, float& tu_out) {
        const u64 bit = 1ULL << static_cast<u32>(t);
        const bool r0 = (opp_ron_mask0 & bit) != 0ULL;
        const bool r1 = (opp_ron_mask1 & bit) != 0ULL;
        const bool r2 = (opp_ron_mask2 & bit) != 0ULL;
        const int n_win = (r0 ? 1 : 0) + (r1 ? 1 : 0) + (r2 ? 1 : 0);
        if (n_win >= 3 && args.allow_double_ron && args.enable_special_abortive_draw &&
            args.enable_triple_ron_abort) {
            // Sanchahou (triple-ron abortive draw): scores unchanged, dealer repeats (non-terminal).
            ends_out = false;
            tu_out = di_rank_payoff(di_compute_rank_s4(base_sc, iw_pack, hero), args);
            return;
        }
        DealInScores4 sc = base_sc;
        bool first_ron = true;
        bool dealer_won = false;
        for (int r = 0; r < 3; ++r) {
            const bool won = (r == 0) ? r0 : ((r == 1) ? r1 : r2);
            if (!won) {
                continue;
            }
            const int opp = (hero + 1 + r) & 3;
            const i32 p100 = static_cast<i32>(
                (use_red5 && s_red >= 0) ? sh.opp_pts100_red5[tid][r][s_red]
                                         : sh.opp_pts100[tid][r][t]
            );
            const i32 hb = (first_ron || args.multi_ron_all_honba) ? honba100 : 0;
            const i32 pay = p100 + hb;
            di_add_s4(sc, hero, -pay);
            di_add_s4(sc, opp, pay + (first_ron ? kyo100 : 0));
            if (opp == dealer) {
                dealer_won = true;
            }
            first_ron = false;
            if (!args.allow_double_ron) {
                break;  // Head-bump: only closest counter-clockwise opponent collects.
            }
        }
        ends_out = di_oorasu_game_ends_s4(sc, iw_pack, dealer, round_num, dealer_won);
        tu_out = di_rank_payoff(di_compute_rank_s4(sc, iw_pack, hero), args);
    };

    // Record P(at least one opponent Rons face t), conditional-Haitei Ron counts,
    // and exact per-world Oorasu terminal/continuation placement utilities!
    u64 hit = opp_ron_mask0 | opp_ron_mask1 | opp_ron_mask2;
    while (hit != 0ULL) {
        const int t = __ffsll(static_cast<long long>(hit)) - 1;
        hit &= hit - 1ULL;
        if (t < 0 || t >= kTileTypes) {
            continue;
        }
        atomicAdd(&out->deal_in_prob[t], 1.0F);
        // Temporarily store Ron-world counts here; finalize_dealin_table_kernel subtracts from
        // joint_tenpai_mask_worlds[m] to produce exact no-Ron conditional counts in O(1)!
        atomicAdd(&out->cond_no_ron_tenpai_mask_worlds[t][jt_m], 1U);
        if (args.oorasu_enabled) {
            bool ends = false;
            float tu = 0.0F;
            eval_world_ron(t, false, -1, ends, tu);
            if (ends) {
                atomicAdd(&out->oorasu_ron_term_util_sum[t], tu);
                atomicAdd(&out->oorasu_ron_term_worlds[t], 1U);
            } else {
                atomicAdd(&out->oorasu_ron_cont_util_sum[t], tu);
                atomicAdd(&out->oorasu_ron_cont_worlds[t], 1U);
            }
            const int s_red = suit_of_red5_face(t);
            if (s_red >= 0) {
                bool ends_r = false;
                float tu_r = 0.0F;
                eval_world_ron(t, true, s_red, ends_r, tu_r);
                if (ends_r) {
                    atomicAdd(&out->oorasu_ron_term_util_sum_red5[s_red], tu_r);
                    atomicAdd(&out->oorasu_ron_term_worlds_red5[s_red], 1U);
                } else {
                    atomicAdd(&out->oorasu_ron_cont_util_sum_red5[s_red], tu_r);
                    atomicAdd(&out->oorasu_ron_cont_worlds_red5[s_red], 1U);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(
    64,
    1
) finalize_dealin_table_kernel(DealInTable34* out, int num_worlds, bool oorasu_enabled) {
    const int t = static_cast<int>(threadIdx.x);
    if (t == 0) {
        out->world_count = static_cast<std::uint32_t>(num_worlds > 0 ? num_worlds : 0);
        out->oorasu_per_world_valid = (oorasu_enabled && num_worlds > 0) ? 1U : 0U;
    }
    if (t >= kTileTypes || num_worlds <= 0) {
        return;
    }
    const float inv_k = 1.0F / static_cast<float>(num_worlds);
    const float any_hits = out->deal_in_prob[t];
    out->deal_in_prob[t] = any_hits * inv_k;
    out->expected_ron_pts[t] = (any_hits > 0.0F) ? (out->expected_ron_pts[t] / any_hits) : 0.0F;
    const int s_red = suit_of_red5_face(t);
    if (s_red >= 0) {
        out->expected_ron_pts_red5[s_red] =
            (any_hits > 0.0F) ? (out->expected_ron_pts_red5[s_red] / any_hits) : 0.0F;
    }
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        const float opp_hits = out->opp_ron_prob[t][r];
        out->opp_ron_prob[t][r] = opp_hits * inv_k;
        out->opp_ron_pts[t][r] = (opp_hits > 0.0F) ? (out->opp_ron_pts[t][r] / opp_hits) : 0.0F;
        if (s_red >= 0) {
            out->opp_ron_pts_red5[s_red][r] =
                (opp_hits > 0.0F) ? (out->opp_ron_pts_red5[s_red][r] / opp_hits) : 0.0F;
        }
    }
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        const std::uint32_t tot_m = out->joint_tenpai_mask_worlds[m];
        const std::uint32_t ron_m = out->cond_no_ron_tenpai_mask_worlds[t][m];
        out->cond_no_ron_tenpai_mask_worlds[t][m] = (tot_m >= ron_m) ? (tot_m - ron_m) : 0U;
    }
}

__global__ void extract_lane_rollout_meta_kernel(
    fast::DeviceBatch batch,
    LaneRolloutMeta* out,
    int num_lanes
) {
    const int g = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (g >= num_lanes || g >= batch.games) {
        return;
    }
    const int w = g >> 5;
    const int l = g & 31;
    const auto hot_w = [&](int word) -> u32 {
        return batch.hot[(static_cast<std::size_t>(w) * fast::kHotWords + word) * 32U + l];
    };
    const u32 f0 = hot_w(fast::kFlags0);
    const u32 f1 = hot_w(fast::kFlags1);
    const u32 rp = hot_w(fast::kRoundPack);
    const fast::ColdMeta& cm = batch.cold[g];
    LaneRolloutMeta m{};
#pragma unroll
    for (int p = 0; p < kPlayers; ++p) {
        m.scores[p] = cm.score[p];
        m.init_wind[p] = static_cast<std::uint8_t>(cm.init_wind[p]);
    }
    m.honba = cm.honba;
    m.round = cm.round;
    m.kyotaku = cm.kyotaku;
    m.current_player = static_cast<std::int8_t>((f1 >> 8U) & 3U);
    m.done = static_cast<std::uint8_t>(((rp >> 28U) & 1U) | (((rp >> 29U) & 1U) << 1U));
    const int next_ix = static_cast<int>(static_cast<std::int8_t>(rp & 0xFFU));
    const int last_ix = static_cast<int>(static_cast<std::int8_t>((rp >> 8U) & 0xFFU));
    const int lw = next_ix - last_ix + 1;
    m.live_wall = static_cast<std::int8_t>((lw < 0) ? 0 : ((lw > 70) ? 70 : lw));
    m.riichi_mask = static_cast<std::uint8_t>(f0 & 0xFU);
    std::uint8_t om = 0U;
#pragma unroll
    for (int p = 0; p < kPlayers; ++p) {
        const u32 nm = (hot_w(fast::kHandZ0 + p) >> 24U) & 7U;
        if (nm >= 1U) {
            om |= static_cast<std::uint8_t>(1U << static_cast<unsigned>(p));
        }
        if (nm >= 2U) {
            om |= static_cast<std::uint8_t>(1U << static_cast<unsigned>(4 + p));
        }
    }
    m.open_meld_mask = om;
    out[g] = m;
}

struct B2WaitDangerArgs {
    int games = 0;
    bool use_red_fives = true;
    bool enable_ura_dora = true;
    bool enable_single_double_yakuman = false;
    u64* wait_u64_out = nullptr;  // optional [games, 3]
    u64* danger_u64_out = nullptr;  // optional [games, 3]
};

// Zero-spill kernel separating structural opponent tenpai waits (`b2_wait_u64`,
// including furiten/yakuless waits needed for exhaustive-draw tenpai/noten) from
// true legal Ron danger (`b2_danger_u64`: !furiten && has legal Ron yaku).
__global__ void __launch_bounds__(
    kSearchBlock,
    4
) extract_v72_b2_wait_danger_kernel(fast::DeviceBatch batch, Tables tables, B2WaitDangerArgs args) {
    const int tid = static_cast<int>(threadIdx.x);
    const int g = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (g >= args.games || g >= batch.games) {
        return;
    }

    __shared__ B2WaitDangerShared sh;

    const u32 f0 = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kFlags0)];
    const u32 f1 = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kFlags1)];
    const u32 rp = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kRoundPack)];
    const u32 hi_word = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHiMasksAndYaku)];
    const fast::ColdMeta& cm = batch.cold[g];
    const int hero = static_cast<int>((f1 >> 8U) & 3U);
    const bool kan_decl = ((f1 >> 28U) & 1U) != 0U;
    const int last_p = static_cast<int>((f1 >> 12U) & 7U) - 1;
    const int prev_wind = static_cast<int>(cm.round) / 4;
    const int nd = static_cast<int>(static_cast<i8>(rp & 0xFFU));
    const int ld = static_cast<int>(static_cast<i8>((rp >> 8U) & 0xFFU));
    const bool is_haitei = (nd < ld);

    i8* const dora0 = sh.dora0[tid];
#pragma unroll
    for (int t = 0; t < kTileTypes; ++t) {
        dora0[t] = 0;
    }
#pragma unroll
    for (int i = 0; i < kMaxDoraIndicators; ++i) {
        const int ind = static_cast<int>(cm.dora_indicators[i]);
        if (ind >= 0) {
            dora0[dora_of_indicator(to_tile_type(ind))] += 1;
        }
    }

#pragma unroll 1
    for (int rel = 1; rel <= 3; ++rel) {
        const int opp = (hero + rel) & 3;
        u64 cw = 0ULL;
        if (kan_decl && opp == last_p) {
            const u32 chm = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandM0 + opp)];
            const u32 chp = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandP0 + opp)];
            const u32 chs = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandS0 + opp)];
            const u32 chz = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandZ0 + opp)];
            cw = swar::fast_can_win_mask(tables, chm, chp, chs, chz);
            if (((chz >> 24U) & 7U) == 0U) {
                cw |= kokushi_wait_mask_swar(chm, chp, chs, chz);
            }
        } else {
            const u32 cw_lo =
                batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kCanWinLo0 + opp)];
            const u32 cw_hi = (hi_word >> static_cast<u32>(opp * 2)) & 3U;
            cw = static_cast<u64>(cw_lo) | (static_cast<u64>(cw_hi) << 32U);
        }
        const std::size_t out_idx =
            static_cast<std::size_t>(g) * 3U + static_cast<std::size_t>(rel - 1);
        if (args.wait_u64_out != nullptr) {
            args.wait_u64_out[out_idx] = cw;
        }
        if (args.danger_u64_out == nullptr) {
            continue;
        }
        const bool furiten =
            (((f0 >> static_cast<u32>(16 + opp)) | (f0 >> static_cast<u32>(20 + opp))) & 1U) != 0U;
        if (furiten || cw == 0ULL) {
            args.danger_u64_out[out_idx] = 0ULL;
            continue;
        }
        const bool rii = ((f0 >> static_cast<u32>(opp)) & 1U) != 0U;
        if (rii || is_haitei) {
            // Riichi and Houtei guarantee a legal Ron yaku on every structural wait bit.
            args.danger_u64_out[out_idx] = cw;
            continue;
        }
        const u32 hm = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandM0 + opp)];
        const u32 hp = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandP0 + opp)];
        const u32 hs = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandS0 + opp)];
        const u32 hz = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandZ0 + opp)];
        const int n_meld = static_cast<int>((hz >> 24U) & 7U);
        const int opp_wind = static_cast<int>(cm.seat_wind[opp]);
        i8* const h37 = sh.hand37[tid];
        expand_hand37_local(h37, hm, hp, hs, hz);
        u16* const melds = sh.melds[tid];
#pragma unroll
        for (int m = 0; m < kMaxMelds; ++m) {
            melds[m] = batch.melds[fast::aosoa_idx(g, 16, opp * kMaxMelds + m)];
        }
        u64 danger_mask = 0ULL;
        u64 rest = cw;
        while (rest != 0ULL) {
            const int t = __ffsll(static_cast<long long>(rest)) - 1;
            rest &= rest - 1ULL;
            if (t < 0 || t >= kTileTypes) {
                continue;
            }
            const YakuValue yv = yaku_evaluate(
                tables,
                h37,
                melds,
                n_meld,
                t,
                false,
                /*is_ron=*/true,
                prev_wind,
                opp_wind,
                dora0,
                args.use_red_fives,
                nullptr,
                args.enable_single_double_yakuman
            );
            if (yv.has_yaku) {
                danger_mask |= (1ULL << static_cast<u32>(t));
            }
        }
        args.danger_u64_out[out_idx] = danger_mask;
    }
}

__global__ void __launch_bounds__(kSearchBlock, 4) extract_v72_b2_wait_danger_state_kernel(
    const State* states,
    Tables tables,
    B2WaitDangerArgs args
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int g = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (g >= args.games) {
        return;
    }

    __shared__ B2WaitDangerShared sh;
    const State& st = states[g];
    const int hero = static_cast<int>(st.current_player) & 3;
    const int prev_wind = static_cast<int>(st.round.round) / 4;
    const bool is_haitei = (st.round.next_deck_ix < st.round.last_deck_ix);
    const bool kan_decl = st.round.kan_declared;
    const int last_p = static_cast<int>(st.round.last_player);

    i8* const dora0 = sh.dora0[tid];
#pragma unroll
    for (int t = 0; t < kTileTypes; ++t) {
        dora0[t] = 0;
    }
#pragma unroll
    for (int i = 0; i < kMaxDoraIndicators; ++i) {
        const int ind = static_cast<int>(st.round.dora_indicators[i]);
        if (ind >= 0) {
            dora0[dora_of_indicator(to_tile_type(ind))] += 1;
        }
    }

#pragma unroll 1
    for (int rel = 1; rel <= 3; ++rel) {
        const int opp = (hero + rel) & 3;
        u64 cw = 0ULL;
        if (kan_decl && opp == last_p) {
            u32 chm = 0U;
            u32 chp = 0U;
            u32 chs = 0U;
            u32 chz = 0U;
            u32 sm = 0U;
            u32 sp = 0U;
            u32 ss = 0U;
            for (int r = 0; r < 9; ++r) {
                const u32 cm_v = static_cast<u32>(st.players.hand[opp][r]);
                const u32 cp_v = static_cast<u32>(st.players.hand[opp][9 + r]);
                const u32 cs_v = static_cast<u32>(st.players.hand[opp][18 + r]);
                chm |= cm_v << static_cast<u32>(r * 3);
                chp |= cp_v << static_cast<u32>(r * 3);
                chs |= cs_v << static_cast<u32>(r * 3);
                sm += cm_v;
                sp += cp_v;
                ss += cs_v;
            }
            for (int h = 0; h < 7; ++h) {
                chz |= static_cast<u32>(st.players.hand[opp][27 + h]) << static_cast<u32>(h * 3);
            }
            chm |= sm << 27U;
            chp |= sp << 27U;
            chs |= ss << 27U;
            cw = swar::fast_can_win_mask(tables, chm, chp, chs, chz);
            if (st.players.meld_counts[opp] == 0) {
                cw |= kokushi_wait_mask_swar(chm, chp, chs, chz);
            }
        } else {
            for (int t = 0; t < kTileTypes; ++t) {
                if (st.players.can_win[opp][t]) {
                    cw |= 1ULL << static_cast<u32>(t);
                }
            }
        }
        const std::size_t out_idx =
            static_cast<std::size_t>(g) * 3U + static_cast<std::size_t>(rel - 1);
        if (args.wait_u64_out != nullptr) {
            args.wait_u64_out[out_idx] = cw;
        }
        if (args.danger_u64_out == nullptr) {
            continue;
        }
        const bool furiten = is_furiten(st.players, opp);
        if (furiten || cw == 0ULL) {
            args.danger_u64_out[out_idx] = 0ULL;
            continue;
        }
        if (st.players.riichi[opp] || is_haitei) {
            args.danger_u64_out[out_idx] = cw;
            continue;
        }
        const int n_meld = static_cast<int>(st.players.meld_counts[opp]);
        const int opp_wind = static_cast<int>(st.round.seat_wind[opp]);
        i8* const h37 = sh.hand37[tid];
        for (int f = 0; f < kTileTypesWithRed; ++f) {
            h37[f] = st.players.hand_with_red[opp][f];
        }
        u16* const melds = sh.melds[tid];
#pragma unroll
        for (int m = 0; m < kMaxMelds; ++m) {
            melds[m] = st.players.melds[opp][m];
        }
        u64 danger_mask = 0ULL;
        u64 rest = cw;
        while (rest != 0ULL) {
            const int t = __ffsll(static_cast<long long>(rest)) - 1;
            rest &= rest - 1ULL;
            if (t < 0 || t >= kTileTypes) {
                continue;
            }
            const YakuValue yv = yaku_evaluate(
                tables,
                h37,
                melds,
                n_meld,
                t,
                false,
                /*is_ron=*/true,
                prev_wind,
                opp_wind,
                dora0,
                args.use_red_fives,
                nullptr,
                args.enable_single_double_yakuman
            );
            if (yv.has_yaku) {
                danger_mask |= (1ULL << static_cast<u32>(t));
            }
        }
        args.danger_u64_out[out_idx] = danger_mask;
    }
}

}  // namespace

void launch_enable_per_seat_queues(
    const fast::DeviceBatch& batch,
    const Tables& tables,
    const RuleConfig& rules,
    int dst_offset,
    int count,
    int pair_stride,
    cudaStream_t stream
) {
    if (count <= 0 || batch.games <= 0) {
        return;
    }
    const int total = (pair_stride > 0) ? (2 * count) : count;
    const unsigned int blocks =
        static_cast<unsigned int>((total + kSearchBlock - 1) / kSearchBlock);
    const EnablePerSeatArgs args{
        dst_offset,
        count,
        pair_stride,
        rules.use_red_fives,
        rules.enable_ura_dora,
        rules.enable_single_double_yakuman
    };
    enable_per_seat_queues_kernel<<<blocks, static_cast<unsigned int>(kSearchBlock), 0U, stream>>>(
        batch,
        tables,
        args
    );
}

void launch_extract_v72_b2_wait_danger_state(
    const State* states,
    int games,
    const Tables& tables,
    const RuleConfig& rules,
    u64* d_wait_u64,
    u64* d_danger_u64,
    cudaStream_t stream
) {
    if (games <= 0 || states == nullptr || (d_wait_u64 == nullptr && d_danger_u64 == nullptr)) {
        return;
    }
    const unsigned int blocks =
        static_cast<unsigned int>((games + kSearchBlock - 1) / kSearchBlock);
    const B2WaitDangerArgs args{
        games,
        rules.use_red_fives,
        rules.enable_ura_dora,
        rules.enable_single_double_yakuman,
        d_wait_u64,
        d_danger_u64
    };
    extract_v72_b2_wait_danger_state_kernel<<<
        blocks,
        static_cast<unsigned int>(kSearchBlock),
        0U,
        stream>>>(states, tables, args);
}

void launch_extract_v72_b2_wait_danger(
    const fast::DeviceBatch& batch,
    const Tables& tables,
    const RuleConfig& rules,
    u64* d_wait_u64,
    u64* d_danger_u64,
    cudaStream_t stream
) {
    if (batch.games <= 0 || (d_wait_u64 == nullptr && d_danger_u64 == nullptr)) {
        return;
    }
    const unsigned int blocks =
        static_cast<unsigned int>((batch.games + kSearchBlock - 1) / kSearchBlock);
    const B2WaitDangerArgs args{
        batch.games,
        rules.use_red_fives,
        rules.enable_ura_dora,
        rules.enable_single_double_yakuman,
        d_wait_u64,
        d_danger_u64
    };
    extract_v72_b2_wait_danger_kernel<<<
        blocks,
        static_cast<unsigned int>(kSearchBlock),
        0U,
        stream>>>(batch, tables, args);
}

void launch_extract_lane_rollout_meta(
    const fast::DeviceBatch& batch,
    LaneRolloutMeta* d_out,
    int num_lanes,
    cudaStream_t stream
) {
    if (num_lanes <= 0 || d_out == nullptr) {
        return;
    }
    const unsigned int blocks = static_cast<unsigned int>((num_lanes + 63) / 64);
    extract_lane_rollout_meta_kernel<<<blocks, 64U, 0U, stream>>>(batch, d_out, num_lanes);
}

void launch_tile_worlds_for_actions(
    const fast::DeviceBatch& src,
    const fast::DeviceBatch& dst,
    int src_k,
    int m_actions,
    cudaStream_t stream,
    int src_offset,
    const std::uint64_t* d_world_seeds,
    u64* dst_lane_seeds,
    bool enable_per_seat_queues
) {
    if (src_k <= 0 || m_actions <= 0 || dst.games <= 0) {
        return;
    }
    // In-place broadcast (`src.hot == dst.hot && src_offset == 0`) is race-free because lanes
    // `[0..src_k)` exit before writing while lanes `[src_k..)` only read `[0..src_k)`. Any
    // non-zero `src_offset` on an aliased batch creates an inter-warp read/write race.
    if (src.hot == dst.hot && src_offset != 0) {
        throw std::invalid_argument(
            "launch_tile_worlds_for_actions: aliased src/dst requires src_offset == 0"
        );
    }
    const unsigned int blocks = static_cast<unsigned int>((dst.games + 127) / 128);
    tile_worlds_for_actions_kernel<<<blocks, 128U, 0U, stream>>>(
        src,
        dst,
        {src_k, m_actions, src_offset, d_world_seeds, dst_lane_seeds, enable_per_seat_queues}
    );
}

void launch_copy_indexed_pairs(
    const fast::DeviceBatch& src,
    const fast::DeviceBatch& dst,
    const int* d_src_lanes,
    int count,
    int dst_offset,
    int dst_stride,
    cudaStream_t stream,
    u64* dst_lane_seeds,
    u64 pair_seed_base,
    bool enable_per_seat_queues
) {
    if (count <= 0 || d_src_lanes == nullptr || dst.games <= 0) {
        return;
    }
    const unsigned int blocks = static_cast<unsigned int>((2 * count + 127) / 128);
    copy_indexed_pairs_kernel<<<blocks, 128U, 0U, stream>>>(
        src,
        dst,
        {d_src_lanes,
         count,
         dst_offset,
         dst_stride,
         dst_lane_seeds,
         pair_seed_base,
         enable_per_seat_queues}
    );
}

void launch_inject_belief_worlds(
    const fast::DeviceBatch& batch,
    const Tables& tables,
    const BeliefWorldInjectViews& views,
    const RuleConfig& rules,
    cudaStream_t stream
) {
    if (views.num_worlds <= 0) {
        return;
    }
    const unsigned int blocks = static_cast<unsigned int>((views.num_worlds + 63) / 64);
    inject_belief_worlds_kernel<<<blocks, 64U, 0U, stream>>>(
        batch,
        tables,
        {views,
         rules.use_red_fives,
         rules.enable_kan_dora,
         rules.enable_ura_dora,
         rules.enable_single_double_yakuman,
         rules.enable_kokushi_ankan_chankan,
         rules.allow_double_ron}
    );
}

void launch_compute_analytical_dealin_table(
    const fast::DeviceBatch& batch,
    const Tables& tables,
    int hero_seat,
    int num_worlds,
    const RuleConfig& rules,
    DealInTable34* d_out,
    cudaStream_t stream,
    const OorasuDealInSpec* oorasu_opt
) {
    if (num_worlds <= 0 || d_out == nullptr) {
        return;
    }
    (void)cudaMemsetAsync(d_out, 0, sizeof(DealInTable34), stream);
    const unsigned int blocks =
        static_cast<unsigned int>((num_worlds + kSearchBlock - 1) / kSearchBlock);
    const bool oo_en = (oorasu_opt != nullptr && oorasu_opt->enabled);
    const DealInArgs args{
        hero_seat,
        num_worlds,
        rules.enable_kiriage_mangan,
        rules.use_red_fives,
        rules.enable_ura_dora,
        rules.enable_single_double_yakuman,
        rules.allow_double_ron,
        rules.enable_triple_ron_abort,
        rules.enable_special_abortive_draw,
        rules.multi_ron_all_honba,
        oo_en,
        oo_en ? oorasu_opt->payoff[0] : 1.0F,
        oo_en ? oorasu_opt->payoff[1] : 0.5F,
        oo_en ? oorasu_opt->payoff[2] : 0.0F,
        oo_en ? oorasu_opt->payoff[3] : -1.5F,
        d_out
    };
    compute_analytical_dealin_table_kernel<<<
        blocks,
        static_cast<unsigned int>(kSearchBlock),
        0U,
        stream>>>(batch, tables, args);
    finalize_dealin_table_kernel<<<1U, 64U, 0U, stream>>>(d_out, num_worlds, oo_en);
}

}  // namespace mahcu::cuda_detail
