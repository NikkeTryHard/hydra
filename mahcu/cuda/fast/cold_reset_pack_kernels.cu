// Cold-path reset, fallback reset, and State-to-fast pack kernels and launchers.
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>

#include "../fast_launch.hpp"
#include "../fast_state.hpp"
#include "cold_pack_state_detail.cuh"
#include "launch_utils.cuh"
#include "mahcu/engine.hpp"
#include "mahcu/evaluate.hpp"
#include "mahcu/round.hpp"
#include "mahcu/rules.hpp"

namespace mahcu::fast {
namespace {

__global__ void fast_reset_kernel(
    DeviceBatch batch,
    u64 base_seed,
    Tables tables,
    EngineConfig config
) {
    const int lane = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (lane >= batch.games) {
        return;
    }
    const u64 seed = resolve_lane_seed(batch, base_seed, lane);
    u32 deal = 0U;
    State state;
    reset_with_seed(tables, state, seed, deal, config);
    pack_state_to_fast(state, deal, batch, lane, false);
}

// Fallback for the lanes the zero-spill `fast_init_reset_kernel` bounced into
// the cold queue (~0.5%: resets whose reference yaku judgement cannot be
// proven in registers). Rebuilds that game's initial round with the exact
// reference rule code and repacks it; only queued lanes are touched.
__global__ void fast_reset_fallback_kernel(
    DeviceBatch batch,
    u64 base_seed,
    Tables tables,
    EngineConfig config
) {
    const u32 count = *batch.cold_count;
    const u32 chunk = (count + gridDim.x - 1U) / gridDim.x;
    const u32 start = blockIdx.x * chunk;
    const u32 end = (start + chunk < count) ? (start + chunk) : count;
    for (u32 idx = start + static_cast<u32>(threadIdx.x); idx < end; idx += kColdBlockThreads) {
        const int lane = batch.cold_queue[idx];
        const u64 seed = resolve_lane_seed(batch, base_seed, lane);
        u32 deal = 0U;
        WallSlot slot;
        WallRng drng = dealer_rng_init(seed);
        const int dealer = static_cast<int>(rng_below(drng, kPlayers));
        const u32 wall_key = config.crn_round_wall_key ? crn_wall_key(0, 0) : deal;
        prepare_next_wall(tables, config.rules, seed, wall_key, slot);
        ++deal;
        State state;
        reset_with_dealer(tables, state, dealer, slot.round, config);
        pack_state_to_fast(state, deal, batch, lane, false);
    }
}

__global__ void pack_states_kernel(const State* states, const u32* deals, DeviceBatch batch) {
    const int lane = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (lane >= batch.games) {
        return;
    }
    pack_state_to_fast(states[lane], deals[lane], batch, lane, false);
}

}  // namespace

void launch_fast_reset(
    DeviceBatch batch,
    u64 base_seed,
    Tables tables,
    const EngineConfig& config,
    cudaStream_t stream
) {
    static std::atomic<std::uint64_t> configured_mask{0ULL};
    configure_cuda_attr_once_per_device(configured_mask, []() noexcept {
        return cudaFuncSetCacheConfig(fast_reset_kernel, cudaFuncCachePreferL1);
    });
    const unsigned int blocks =
        (static_cast<unsigned int>(batch.games) + kColdBlockThreads - 1U) / kColdBlockThreads;
    fast_reset_kernel<<<blocks, kColdBlockThreads, 0, stream>>>(batch, base_seed, tables, config);
}

void launch_fast_reset_fallback(
    DeviceBatch batch,
    u64 base_seed,
    Tables tables,
    const EngineConfig& config,
    cudaStream_t stream
) {
    static std::atomic<std::uint64_t> configured_mask{0ULL};
    configure_cuda_attr_once_per_device(configured_mask, []() noexcept {
        return cudaFuncSetCacheConfig(fast_reset_fallback_kernel, cudaFuncCachePreferL1);
    });
    // 3 blocks/SM x 64 threads drain the bounce queue with contiguous chunks.
    const unsigned int max_fallback_blocks = 3U * query_device_sm_count();
    const unsigned int games = static_cast<unsigned int>(batch.games);
    const unsigned int blocks = (games < max_fallback_blocks) ? games : max_fallback_blocks;
    if (blocks == 0U) {
        return;
    }
    fast_reset_fallback_kernel<<<blocks, kColdBlockThreads, 0, stream>>>(
        batch,
        base_seed,
        tables,
        config
    );
}

void launch_pack_states(
    const State* states,
    const u32* deals,
    u64 /*base_seed*/,
    DeviceBatch batch,
    cudaStream_t stream
) {
    const unsigned int blocks =
        (static_cast<unsigned int>(batch.games) + kColdBlockThreads - 1U) / kColdBlockThreads;
    pack_states_kernel<<<blocks, kColdBlockThreads, 0, stream>>>(states, deals, batch);
}

}  // namespace mahcu::fast
