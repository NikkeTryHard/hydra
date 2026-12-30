// Per-lane rollout metadata extraction kernel and launcher.
#include <cuda_runtime.h>

#include <cstdint>

#include "../fast_state.hpp"
#include "../search_primitives_launch.hpp"

namespace mahcu::cuda_detail {
namespace {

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

}  // namespace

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

}  // namespace mahcu::cuda_detail
