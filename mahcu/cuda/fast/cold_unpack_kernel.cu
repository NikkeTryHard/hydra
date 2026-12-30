// Cold-path fast-to-State unpack kernel and launcher.
#include <cuda_runtime.h>

#include <cstdint>

#include "../fast_launch.hpp"
#include "../fast_state.hpp"
#include "cold_unpack_state_detail.cuh"
#include "mahcu/engine.hpp"

namespace mahcu::fast {
namespace {

__global__ void unpack_states_kernel(
    DeviceBatch batch,
    State* states,
    u32* deals,
    Tables tables,
    EngineConfig config
) {
    const int lane = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (lane >= batch.games) {
        return;
    }
    u32 deal = 0U;
    State state;
    unpack_fast_to_state(batch, lane, state, deal, tables, config, true);
    states[lane] = state;
    deals[lane] = deal;
}

}  // namespace

void launch_unpack_states(
    DeviceBatch batch,
    State* states,
    u32* deals,
    Tables tables,
    const EngineConfig& config,
    cudaStream_t stream
) {
    const unsigned int blocks =
        (static_cast<unsigned int>(batch.games) + kColdBlockThreads - 1U) / kColdBlockThreads;
    unpack_states_kernel<<<blocks, kColdBlockThreads, 0, stream>>>(
        batch,
        states,
        deals,
        tables,
        config
    );
}

}  // namespace mahcu::fast
