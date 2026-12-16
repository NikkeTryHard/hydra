// Internal CUDA launcher declarations for search/RL world & deal-in primitives.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "fast_state.hpp"
#include "mahcu/common.hpp"
#include "mahcu/search_primitives.hpp"
#include "mahcu/tables.hpp"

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

void launch_extract_v72_b2_wait_danger(
    const fast::DeviceBatch& batch,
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

}  // namespace mahcu::cuda_detail
