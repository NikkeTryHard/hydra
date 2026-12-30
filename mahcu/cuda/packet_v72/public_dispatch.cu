// Public v7.2 wire dispatch entry points.
#include <cuda_runtime.h>

#include "common_detail.cuh"
#include "launch_detail.hpp"

namespace mahcu::cuda_detail {

void launch_packet_v72_public_state(
    const State* states,
    const PacketV72Config& cfg,
    const PacketV72PublicViews& views,
    void* stream
) {
    const unsigned int blocks =
        (static_cast<unsigned int>(cfg.games) + kV72WarpsPerBlock - 1U) / kV72WarpsPerBlock;
    if (blocks == 0U) {
        return;
    }
    auto* const s = static_cast<cudaStream_t>(stream);
    launch_v72_wire_extend_public_state(states, cfg, views, blocks, s);
    const unsigned int s2b_blocks =
        (static_cast<unsigned int>(cfg.games) + static_cast<unsigned int>(kV72Stage2BWarps) - 1U) /
        static_cast<unsigned int>(kV72Stage2BWarps);
    launch_v72_tenpai_dama_yaku_state(states, cfg, views, s2b_blocks, s);
}

void launch_packet_v72_public_fast(
    const fast::DeviceBatch& batch,
    const PacketV72Config& cfg,
    const PacketV72PublicViews& views,
    void* stream
) {
    const unsigned int blocks =
        (static_cast<unsigned int>(cfg.games) + kV72WarpsPerBlock - 1U) / kV72WarpsPerBlock;
    if (blocks == 0U) {
        return;
    }
    auto* const s = static_cast<cudaStream_t>(stream);
    launch_v72_wire_extend_public_fast(batch, cfg, views, blocks, s);
    const unsigned int s2b_blocks =
        (static_cast<unsigned int>(cfg.games) + static_cast<unsigned int>(kV72Stage2BWarps) - 1U) /
        static_cast<unsigned int>(kV72Stage2BWarps);
    launch_v72_tenpai_dama_yaku_fast(batch, cfg, views, s2b_blocks, s);
}

}  // namespace mahcu::cuda_detail
