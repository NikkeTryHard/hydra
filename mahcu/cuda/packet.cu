// Legacy single-thread-per-game self-play packet driver and its >10-parameter
// launch entry (kept at the historical path for the parameter hygiene exemption).
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>

#include "game_view.hpp"
#include "mahcu/action.hpp"
#include "mahcu/engine.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/observation.hpp"
#include "mahcu/state.hpp"
#include "mahcu/tables.hpp"
#include "mahcu/token_wire.hpp"
#include "mahcu/wall.hpp"
#include "packet.hpp"

namespace mahcu::cuda_detail {

static_assert(kTokenFloats == mahcu::kTokenFloats);
static_assert(kActionDescriptorInts == mahcu::kActionDescriptorInts);

namespace {

__global__ void self_play_packet_kernel(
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
    EngineConfig config
) {
    const int lane = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (lane >= games) {
        return;
    }
    const u64 seed = lane_seed(base_seed, lane);
    u32 deal = deals[lane];
    State state = states[lane];
    WallRng policy{seed ^ 0xC0FFEE123456789ULL};
    for (int decision = 0; decision < decisions; ++decision) {
        if (state.terminated != 0 || state.truncated != 0) {
            reset_with_seed(tables, state, seed, deal, config);
        }
        const int action = choose_self_play_action(state, policy);
        step_with_seed(tables, state, action, seed, deal, config);
        if (observe_each != 0) {
            observe(tables, state, observations[lane]);
        }
        const auto token_offset = static_cast<std::size_t>(lane) * kTokenFloats;
        const auto descriptor_offset = static_cast<std::size_t>(lane) * kActionDescriptorInts;
        encode_actor_tokens_bf16(state, tokens + token_offset);
        encode_action_descriptors(state, descriptors + descriptor_offset);
    }
    states[lane] = state;
    deals[lane] = deal;
}

}  // namespace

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
) {
    self_play_packet_kernel<<<blocks, threads, 0, stream>>>(
        states,
        deals,
        base_seed,
        games,
        decisions,
        observe_each,
        observations,
        tokens,
        descriptors,
        tables,
        config
    );
}

}  // namespace mahcu::cuda_detail
