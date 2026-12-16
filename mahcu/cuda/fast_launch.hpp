// Fast-path AoSoA-32 CUDA kernel launchers and active-device SM count query.
#pragma once

#include <cuda_runtime.h>

#include "fast_state.hpp"
#include "mahcu/common.hpp"
#include "mahcu/engine.hpp"
#include "mahcu/tables.hpp"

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
