// AoSoA-32 world-tile cloning kernel and launcher.
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>

#include "../fast_state.hpp"
#include "../search_primitives_launch.hpp"
#include "primitives_detail.cuh"

namespace mahcu::cuda_detail {
namespace {

struct TileArgs {
    int src_k = 0;
    int m_actions = 0;
    int src_offset = 0;
    const std::uint64_t* d_world_seeds = nullptr;
    u64* dst_lane_seeds = nullptr;
    bool enable_per_seat_queues = false;
};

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

}  // namespace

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

}  // namespace mahcu::cuda_detail
