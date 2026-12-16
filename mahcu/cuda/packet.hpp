// Packet-kernel launchers. Kept in a separate translation unit so the large
// token encoder is compiled once and never re-parsed when the rule core or the
// batch host code changes.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "aivat_launch.hpp"
#include "fast_launch.hpp"
#include "fast_state.hpp"
#include "mahcu/common.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/engine.hpp"
#include "mahcu/observation.hpp"
#include "mahcu/state.hpp"
#include "mahcu/tables.hpp"

namespace mahcu::cuda_detail {

// Wire geometry needed by the host allocator. packet.cu static_asserts these
// against the token_wire.hpp definitions so the two cannot drift.
inline constexpr int kTokenFloats = 39 * 48;
inline constexpr int kActionDescriptorInts = 87 * 16;

void launch_packet_state(
    const State* states,
    std::uint16_t* tokens,
    std::int32_t* descriptors,
    int games,
    cudaStream_t stream
);

void launch_packet_state_v8(
    const State* states,
    std::uint16_t* tokens,
    std::int32_t* descriptors,
    MahcuV8Sideband sideband,
    int games,
    cudaStream_t stream
);

void launch_packet_fast(
    fast::DeviceBatch batch,
    std::uint16_t* tokens,
    std::int32_t* descriptors,
    cudaStream_t stream
);

void launch_packet_fast_v8(
    fast::DeviceBatch batch,
    std::uint16_t* tokens,
    std::int32_t* descriptors,
    MahcuV8Sideband sideband,
    cudaStream_t stream
);

void launch_packet_compact_fast(
    fast::DeviceBatch batch,
    CompactArchiveViews archive,
    cudaStream_t stream
);

void launch_packet_compact_fast_v8(
    fast::DeviceBatch batch,
    CompactArchiveViews archive,
    MahcuV8Sideband sideband,
    cudaStream_t stream
);

void launch_self_play_packet(
    State* states,
    u32* deals,
    u64 base_seed,
    int games,
    int decisions,
    int observe_each,
    Observation* observations,
    std::uint16_t* tokens,
    std::int32_t* descriptors,
    Tables tables,
    EngineConfig config,
    unsigned int blocks,
    unsigned int threads,
    cudaStream_t stream
);

}  // namespace mahcu::cuda_detail
