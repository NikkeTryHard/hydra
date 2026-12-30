// Cross-TU launcher declarations used by the CudaBatch host implementation.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "../fast_state.hpp"
#include "mahcu/aivat.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/engine.hpp"
#include "mahcu/packet_v73.hpp"
#include "mahcu/search_primitives.hpp"
#include "mahcu/tables.hpp"
#include "mahcu/token_wire_v71.hpp"

namespace mahcu::cuda_detail {

void launch_extract_lane_rollout_meta(
    const fast::DeviceBatch& batch,
    LaneRolloutMeta* d_out,
    int num_lanes,
    cudaStream_t stream
);
void launch_tile_worlds_for_actions(
    const fast::DeviceBatch& src,
    const fast::DeviceBatch& dst,
    int src_k,
    int m_actions,
    cudaStream_t stream,
    int src_offset = 0,
    const std::uint64_t* d_world_seeds = nullptr,
    u64* dst_lane_seeds = nullptr,
    bool enable_per_seat_queues = false
);
void launch_copy_indexed_pairs(
    const fast::DeviceBatch& src,
    const fast::DeviceBatch& dst,
    const int* d_src_lanes,
    int count,
    int dst_offset,
    int dst_stride,
    cudaStream_t stream,
    u64* dst_lane_seeds = nullptr,
    u64 pair_seed_base = 0ULL,
    bool enable_per_seat_queues = false
);
void launch_enable_per_seat_queues(
    const fast::DeviceBatch& batch,
    const Tables& tables,
    const RuleConfig& rules,
    int dst_offset,
    int count,
    int pair_stride,
    cudaStream_t stream
);
void launch_extract_v72_b2_wait_danger(
    const fast::DeviceBatch& batch,
    const Tables& tables,
    const RuleConfig& rules,
    u64* d_wait_u64,
    u64* d_danger_u64,
    cudaStream_t stream
);
void launch_extract_v72_b2_wait_danger_state(
    const State* states,
    int games,
    const Tables& tables,
    const RuleConfig& rules,
    u64* d_wait_u64,
    u64* d_danger_u64,
    cudaStream_t stream
);
void launch_inject_belief_worlds(
    const fast::DeviceBatch& batch,
    const Tables& tables,
    const BeliefWorldInjectViews& views,
    const RuleConfig& rules,
    cudaStream_t stream
);
void launch_compute_analytical_dealin_table(
    const fast::DeviceBatch& batch,
    const Tables& tables,
    int hero_seat,
    int num_worlds,
    const RuleConfig& rules,
    DealInTable34* d_out,
    cudaStream_t stream,
    const OorasuDealInSpec* oorasu_opt
);
void launch_packet_v73_public_fast_ex(
    const fast::DeviceBatch& batch,
    const PacketV73Config& cfg,
    const PacketV73Views& views,
    const ShantenOutV71* shanten_opt,
    const i32* event_lens_opt,
    void* stream
);
void launch_packet_v73_public_state_ex(
    const State* states,
    const PacketV73Config& cfg,
    const PacketV73Views& views,
    const ShantenOutV71* shanten_opt,
    const i32* event_lens_opt,
    void* stream
);

}  // namespace mahcu::cuda_detail

namespace mahcu::aivat_detail {

void launch_aivat_observe_post_step_4seat(
    fast::DeviceBatch batch,
    Tables tables,
    AivatLaneState* d_states_4b,
    int stride,
    cudaStream_t stream
);

}  // namespace mahcu::aivat_detail
