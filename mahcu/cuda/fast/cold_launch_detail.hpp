// Cross-TU dispatcher for the single-lane cold block-wave kernel.
#pragma once

#include <cuda_runtime.h>

#include "../fast_state.hpp"
#include "mahcu/engine.hpp"

namespace mahcu::fast {

void launch_fast_cold_wave(
    DeviceBatch batch,
    Tables tables,
    const EngineConfig& config,
    u64 base_seed,
    int target_decisions,
    unsigned int blocks,
    cudaStream_t stream
);

}  // namespace mahcu::fast
