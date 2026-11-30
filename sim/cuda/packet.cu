// Token/descriptor packet kernels. This is the only CUDA translation unit that
// includes token_wire.hpp; the rule self-play kernel lives in batch.cu.
#include "packet.hpp"

#include "h3sim/engine.hpp"
#include "h3sim/token_wire.hpp"
#include "h3sim/wall.hpp"

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace h3sim::cuda_detail {

static_assert(kTokenFloats == h3sim::kTokenFloats);
static_assert(kActionDescriptorInts == h3sim::kActionDescriptorInts);
namespace {

__global__ void packet_kernel(const State *states, std::uint16_t *tokens,
                              std::int32_t *descriptors, int games) {
    const int lane = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (lane >= games) {
        return;
    }
    encode_actor_tokens_bf16(states[lane],
                             tokens + static_cast<std::size_t>(lane) * kTokenFloats);
    encode_action_descriptors(states[lane],
                              descriptors + static_cast<std::size_t>(lane) * kActionDescriptorInts);
}

__global__ void self_play_packet_kernel(State *states, u32 *deals, u64 base_seed, int games,
                                        int decisions, int observe_each, Observation *observations,
                                        std::uint16_t *tokens, std::int32_t *descriptors,
                                        Tables tables, EngineConfig config) {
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

} // namespace

void launch_packet(const State *states, std::uint16_t *tokens, std::int32_t *descriptors,
                   int games, unsigned int blocks, unsigned int threads, cudaStream_t stream) {
    packet_kernel<<<blocks, threads, 0, stream>>>(states, tokens, descriptors, games);
}

void launch_self_play_packet(State *states, u32 *deals, u64 base_seed, int games, int decisions,
                             int observe_each, Observation *observations,
                             std::uint16_t *tokens, std::int32_t *descriptors, Tables tables,
                             EngineConfig config, unsigned int blocks, unsigned int threads, cudaStream_t stream) {
    self_play_packet_kernel<<<blocks, threads, 0, stream>>>(
            states, deals, base_seed, games, decisions, observe_each, observations, tokens,
            descriptors, tables, config);
}

} // namespace h3sim::cuda_detail
