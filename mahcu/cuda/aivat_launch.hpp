// Internal CUDA launcher declarations for Tier-0++ AIVAT kernels.
#pragma once

#include <cuda_runtime.h>

#include "fast_state.hpp"
#include "mahcu/aivat.hpp"
#include "mahcu/common.hpp"
#include "mahcu/tables.hpp"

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
