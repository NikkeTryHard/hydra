// Packet-kernel launchers. Kept in a separate translation unit so the large
// token encoder is compiled once and never re-parsed when the rule core or the
// batch host code changes.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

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

namespace mahcu::fast {

// Query the active CUDA device's SM count once per thread/device so grid caps
// scale cleanly from 48-SM RTX 5070 to 114/132-SM H100 and 188-SM RTX PRO 6000.
inline unsigned int query_device_sm_count() {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        return 48U;
    }
    thread_local int cached_device = -1;
    thread_local unsigned int cached_sm_count = 48U;
    if (device == cached_device) {
        return cached_sm_count;
    }
    int sm_count = 0;
    if (cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device) != cudaSuccess ||
        sm_count <= 0) {
        return 48U;
    }
    cached_device = device;
    cached_sm_count = static_cast<unsigned int>(sm_count);
    return cached_sm_count;
}

void launch_fast_kan_with_rules(
    DeviceBatch batch,
    Tables tables,
    const RuleConfig& rules,
    cudaStream_t stream
);

void launch_fast_init_reset_with_rules(
    DeviceBatch batch,
    Tables tables,
    u64 base_seed,
    const EngineConfig& config,
    cudaStream_t stream
);

void launch_fast_epoch_reset_with_rules(
    DeviceBatch batch,
    Tables tables,
    u64 epoch_seed,
    u64 base_seed_fallback,
    bool init_active_seeds,
    u64* lane_seeds_io,
    bool only_done,
    const EngineConfig& config,
    cudaStream_t stream
);

void launch_fast_hot_burst_with_rules(
    DeviceBatch batch,
    Tables tables,
    int target_decisions,
    int burst_limit,
    u64 base_seed,
    bool init_rng,
    const RuleConfig& rules,
    cudaStream_t stream,
    bool per_seat_draw_queues = false
);

void launch_fast_hot_external_step_with_rules(
    DeviceBatch batch,
    Tables tables,
    const i32* actions,
    const RuleConfig& rules,
    cudaStream_t stream,
    bool per_seat_draw_queues = false
);

void launch_fast_hot_cohort_step_with_rules(
    DeviceBatch batch,
    Tables tables,
    const i32* actions,
    const RuleConfig& rules,
    cudaStream_t stream,
    bool per_seat_draw_queues = false
);

}  // namespace mahcu::fast

namespace mahcu::aivat_detail {

void launch_aivat_reset(
    AivatLaneState* d_states,
    const u8* d_hero_seats_opt,
    int games,
    cudaStream_t stream
);

void launch_aivat_observe_post_step(
    fast::DeviceBatch batch,
    Tables tables,
    AivatLaneState* d_states,
    cudaStream_t stream
);

void launch_aivat_pre_action_ura(
    fast::DeviceBatch batch,
    const i32* d_actions,
    AivatLaneState* d_states,
    cudaStream_t stream
);

}  // namespace mahcu::aivat_detail
