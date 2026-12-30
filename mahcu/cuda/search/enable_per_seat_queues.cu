// Per-seat draw-queue enablement kernel and launcher.
#include <cuda_runtime.h>

#include <cstdint>

#include "../detail/swar_helpers.cuh"
#include "../fast_state.hpp"
#include "../search_primitives_launch.hpp"
#include "mahcu/engine.hpp"
#include "primitives_detail.cuh"

namespace mahcu::cuda_detail {
namespace {

struct EnablePerSeatArgs {
    int dst_offset = 0;
    int count = 0;
    int pair_stride = 0;
    bool use_red_fives = true;
    bool enable_ura_dora = true;
    bool enable_single_double_yakuman = false;
};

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

}  // namespace mahcu::cuda_detail
