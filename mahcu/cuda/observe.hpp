// Warp-cooperative observation encoder launchers.
//
// Two entry points share one warp-cooperative kernel core over `GameView`:
// - `launch_observe_state` reads the legacy AoS `State` buffer.
// - `launch_observe_fast` reads the AoSoA-32 fast self-play buffers directly,
//   skipping the full `State` unpack.
#pragma once

#include "fast_state.hpp"

#include "mahcu/observation.hpp"
#include "mahcu/state.hpp"
#include "mahcu/tables.hpp"

#include <cuda_runtime.h>

namespace mahcu::cuda_detail {

void launch_observe_state(const State *states, Observation *observations, int games, Tables tables,
                          cudaStream_t stream);

void launch_observe_fast(fast::DeviceBatch batch, Observation *observations, Tables tables,
                         cudaStream_t stream);

} // namespace mahcu::cuda_detail
