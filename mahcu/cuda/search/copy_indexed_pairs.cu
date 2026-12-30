// Indexed source-lane pair copy kernel and launcher.
#include <cuda_runtime.h>

#include <cstdint>

#include "../fast_state.hpp"
#include "../search_primitives_launch.hpp"
#include "primitives_detail.cuh"

namespace mahcu::cuda_detail {
namespace {

struct CopyIndexedPairsArgs {
    const int* d_src_lanes = nullptr;
    int count = 0;
    int dst_offset = 0;
    int dst_stride = 0;
    u64* dst_lane_seeds = nullptr;
    u64 pair_seed_base = 0ULL;
    bool enable_per_seat_queues = false;
};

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

}  // namespace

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

}  // namespace mahcu::cuda_detail
