// Legacy state-machine kernels and CudaBatch reset/self-play/step entry points.
#include <cuda_runtime.h>

#include <cstdint>

#include "../fast_state.hpp"
#include "batch_detail.cuh"
#include "batch_impl.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/engine.hpp"
#include "mahcu/observation.hpp"
#include "mahcu/state.hpp"

namespace mahcu {
namespace {

__global__ void reset_kernel(
    State* states,
    u32* deals,
    u64 base_seed,
    int games,
    Tables tables,
    EngineConfig config
) {
    const int lane = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (lane >= games) {
        return;
    }
    const u64 seed = lane_seed(base_seed, lane);
    u32 deal = 0;
    State state;
    reset_with_seed(tables, state, seed, deal, config);
    states[lane] = state;
    deals[lane] = deal;
}

__global__ void reset_ids_kernel(
    State* states,
    const u8* physical_ids,
    const int* dealers,
    int games,
    Tables tables,
    EngineConfig config
) {
    const int lane = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (lane >= games) {
        return;
    }
    PreparedRound prepared{};
    prepare_round_assets(
        tables,
        config.rules,
        physical_ids + static_cast<std::size_t>(lane) * kPhysicalTiles,
        prepared
    );
    State state;
    reset_with_dealer(tables, state, dealers[lane], prepared, config);
    states[lane] = state;
}

__global__ void step_ids_kernel(
    State* states,
    const i32* actions,
    const u8* next_physical_ids,
    int games,
    Tables tables,
    EngineConfig config
) {
    const int lane = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (lane >= games) {
        return;
    }
    State state = states[lane];
    PreparedRound prepared{};
    prepare_round_assets(
        tables,
        config.rules,
        next_physical_ids + static_cast<std::size_t>(lane) * kPhysicalTiles,
        prepared
    );
    step(tables, state, static_cast<int>(actions[lane]), prepared, config);
    states[lane] = state;
}

// The observation encoder is large enough to inflate the rules-only kernel's
// register and stack footprint even when `observe_each` is zero. Compile it
// out for the rules-only instantiation and keep a separate observing variant.
template <bool kObserve>
__global__ void self_play_kernel(
    State* states,
    u32* deals,
    u64 base_seed,
    int games,
    int decisions,
    Observation* observations,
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
        if constexpr (kObserve) {
            observe(tables, state, observations[lane]);
        }
    }
    states[lane] = state;
    deals[lane] = deal;
}

__global__ void self_play_warp_kernel(
    State* states,
    u32* deals,
    u64 base_seed,
    int games,
    int decisions,
    int observe_each,
    Observation* observations,
    Tables tables,
    EngineConfig config
) {
    const int lane = static_cast<int>(threadIdx.x) % 32;
    const int warp = static_cast<int>(threadIdx.x) / 32;
    const int game = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) / 32) + warp;
    if (game >= games || lane != 0) {
        return;
    }
    const u64 seed = lane_seed(base_seed, game);
    u32 deal = deals[game];
    State state = states[game];
    WallRng policy{seed ^ 0xC0FFEE123456789ULL};
    for (int decision = 0; decision < decisions; ++decision) {
        if (state.terminated != 0 || state.truncated != 0) {
            reset_with_seed(tables, state, seed, deal, config);
        }
        const int action = choose_self_play_action(state, policy);
        step_with_seed(tables, state, action, seed, deal, config);
        if (observe_each != 0) {
            observe(tables, state, observations[game]);
        }
    }
    states[game] = state;
    deals[game] = deal;
}

__global__ void step_kernel(
    State* states,
    const i32* actions,
    u32* deals,
    u64 base_seed,
    int games,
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
    if (state.terminated != 0 || state.truncated != 0) {
        reset_with_seed(tables, state, seed, deal, config);
    }
    const int action = static_cast<int>(actions[lane]);
    step_with_seed(tables, state, action, seed, deal, config);
    states[lane] = state;
    deals[lane] = deal;
}

}  // namespace

void configure_self_play_kernel_cache() noexcept {
    (void)cudaFuncSetCacheConfig(self_play_kernel<false>, cudaFuncCachePreferL1);
    (void)cudaFuncSetCacheConfig(self_play_kernel<true>, cudaFuncCachePreferL1);
}

void CudaBatch::reset() {
    Impl& impl = *impl_;
    impl.has_nonzero_order_points = false;
    if (impl.fast_eligible()) {
        impl.ensure_fast();
        impl.fast_batch.lane_seeds = nullptr;
        check(cudaMemsetAsync(impl.fast_counters, 0, sizeof(u32), impl.stream), "zero cold_count");
        fast::launch_fast_init_reset_with_rules(
            impl.fast_batch,
            impl.tables,
            impl.base_seed,
            impl.config,
            impl.stream
        );
        check(cudaGetLastError(), "fast_init_reset_kernel");
        fast::launch_fast_reset_fallback(
            impl.fast_batch,
            impl.base_seed,
            impl.tables,
            impl.config,
            impl.stream
        );
        check(cudaGetLastError(), "fast_reset_fallback_kernel");
        impl.fast_valid = true;
        impl.fast_dirty = true;
    } else {
        impl.ensure_states();
        reset_kernel<<<impl.blocks(), kThreadsPerBlock, 0, impl.stream>>>(
            impl.states,
            impl.deals,
            impl.base_seed,
            impl.games,
            impl.tables,
            impl.config
        );
        check(cudaGetLastError(), "reset_kernel");
        impl.fast_valid = false;
        impl.fast_dirty = false;
    }
    check(cudaStreamSynchronize(impl.stream), "reset sync");
}

void CudaBatch::self_play(int decisions) {
    Impl& impl = *impl_;
    if (impl.fast_eligible()) {
        impl.run_fast_self_play(decisions);
    } else if (impl.warp_layout) {
        impl.ensure_states_synced();
        impl.ensure_observations();
        self_play_warp_kernel<<<impl.warp_blocks(), kWarpThreads, 0, impl.stream>>>(
            impl.states,
            impl.deals,
            impl.base_seed,
            impl.games,
            decisions,
            0,
            impl.observations,
            impl.tables,
            impl.config
        );
        check(cudaGetLastError(), "self_play_warp_kernel");
        impl.fast_valid = false;
    } else {
        impl.ensure_states_synced();
        self_play_kernel<false><<<impl.blocks(), kThreadsPerBlock, 0, impl.stream>>>(
            impl.states,
            impl.deals,
            impl.base_seed,
            impl.games,
            decisions,
            nullptr,
            impl.tables,
            impl.config
        );
        check(cudaGetLastError(), "self_play_kernel");
        impl.fast_valid = false;
    }
    check(cudaStreamSynchronize(impl.stream), "self-play sync");
}

void CudaBatch::step(const i32* actions) {
    Impl& impl = *impl_;
    if (impl.fast_eligible()) {
        impl.ensure_fast();
        if (!impl.fast_valid) {
            fast::launch_pack_states(
                impl.states,
                impl.deals,
                impl.base_seed,
                impl.fast_batch,
                impl.stream
            );
            check(cudaGetLastError(), "pack_states");
            impl.fast_valid = true;
        }
        check(
            cudaMemcpyAsync(
                impl.device_actions,
                actions,
                static_cast<std::size_t>(impl.games) * sizeof(i32),
                cudaMemcpyHostToDevice,
                impl.stream
            ),
            "copy actions"
        );
        check(
            cudaMemsetAsync(impl.fast_counters, 0, 6U * sizeof(u32), impl.stream),
            "zero counters"
        );
        fast::launch_fast_hot_external_step_with_rules(
            impl.fast_batch,
            impl.tables,
            impl.device_actions,
            impl.config.rules,
            impl.stream,
            impl.config.per_seat_draw_queues
        );
        check(cudaGetLastError(), "fast_hot_external_step_kernel");
        impl.launch_kan_and_reset_concurrent();
        fast::launch_fast_cold_external_step(
            impl.fast_batch,
            impl.tables,
            impl.config,
            impl.base_seed,
            impl.device_actions,
            impl.stream
        );
        check(cudaGetLastError(), "fast_cold_external_step_kernel");
        impl.fast_valid = true;
        impl.fast_dirty = true;
        check(cudaStreamSynchronize(impl.stream), "step sync");
        return;
    }
    impl.ensure_states_synced();
    impl.fast_valid = false;
    check(
        cudaMemcpyAsync(
            impl.device_actions,
            actions,
            static_cast<std::size_t>(impl.games) * sizeof(i32),
            cudaMemcpyHostToDevice,
            impl.stream
        ),
        "copy actions"
    );
    step_kernel<<<impl.blocks(), kThreadsPerBlock, 0, impl.stream>>>(
        impl.states,
        impl.device_actions,
        impl.deals,
        impl.base_seed,
        impl.games,
        impl.tables,
        impl.config
    );
    check(cudaGetLastError(), "step_kernel");
    check(cudaStreamSynchronize(impl.stream), "step sync");
}

void CudaBatch::reset_with_ids(const u8* physical_ids, const int* dealers) {
    Impl& impl = *impl_;
    impl.ensure_states();
    impl.has_nonzero_order_points = false;
    impl.fast_valid = false;
    impl.fast_dirty = false;
    check(
        cudaMemcpyAsync(
            impl.device_ids,
            physical_ids,
            static_cast<std::size_t>(impl.games) * kPhysicalTiles,
            cudaMemcpyHostToDevice,
            impl.stream
        ),
        "copy reset ids"
    );
    int* device_dealers = nullptr;
    check(
        cudaMallocAsync(
            &device_dealers,
            static_cast<std::size_t>(impl.games) * sizeof(int),
            impl.stream
        ),
        "cudaMallocAsync dealers"
    );
    check(
        cudaMemcpyAsync(
            device_dealers,
            dealers,
            static_cast<std::size_t>(impl.games) * sizeof(int),
            cudaMemcpyHostToDevice,
            impl.stream
        ),
        "copy dealers"
    );
    reset_ids_kernel<<<impl.blocks(), kThreadsPerBlock, 0, impl.stream>>>(
        impl.states,
        impl.device_ids,
        device_dealers,
        impl.games,
        impl.tables,
        impl.config
    );
    check(cudaGetLastError(), "reset_ids_kernel");
    check(cudaStreamSynchronize(impl.stream), "reset ids sync");
    check(cudaFreeAsync(device_dealers, impl.stream), "free dealers");
}

void CudaBatch::step_with_ids(const i32* actions, const u8* next_physical_ids) {
    Impl& impl = *impl_;
    impl.ensure_states_synced();
    impl.fast_valid = false;
    check(
        cudaMemcpyAsync(
            impl.device_actions,
            actions,
            static_cast<std::size_t>(impl.games) * sizeof(i32),
            cudaMemcpyHostToDevice,
            impl.stream
        ),
        "copy actions"
    );
    check(
        cudaMemcpyAsync(
            impl.device_ids,
            next_physical_ids,
            static_cast<std::size_t>(impl.games) * kPhysicalTiles,
            cudaMemcpyHostToDevice,
            impl.stream
        ),
        "copy next ids"
    );
    step_ids_kernel<<<impl.blocks(), kThreadsPerBlock, 0, impl.stream>>>(
        impl.states,
        impl.device_actions,
        impl.device_ids,
        impl.games,
        impl.tables,
        impl.config
    );
    check(cudaGetLastError(), "step_ids_kernel");
    check(cudaStreamSynchronize(impl.stream), "step ids sync");
}

double CudaBatch::time_self_play(
    int decisions,
    int warmup,
    int observe_each,
    int packet_each,
    u64* decision_count
) {
    Impl& impl = *impl_;
    reset();
    if (packet_each != 0) {
        impl.ensure_packet();
    }
    if (observe_each != 0 || impl.warp_layout) {
        impl.ensure_observations();
    }
    const bool use_fast = impl.fast_eligible();
    if (!use_fast) {
        impl.ensure_states_synced();
        impl.fast_valid = false;
    }
    const auto launch = [&](int count, int observe, int packet) {
        if (use_fast) {
            if (observe != 0 || packet != 0) {
                impl.run_fast_self_play_per_decision(count, observe != 0, packet != 0);
            } else {
                impl.run_fast_self_play(count);
            }
        } else if (packet != 0) {
            cuda_detail::launch_self_play_packet(
                impl.states,
                impl.deals,
                impl.base_seed,
                impl.games,
                count,
                observe,
                impl.observations,
                impl.token_bits,
                impl.descriptors,
                impl.tables,
                impl.config,
                impl.blocks(),
                kThreadsPerBlock,
                impl.stream
            );
            check(cudaGetLastError(), "self_play_packet_kernel");
        } else if (impl.warp_layout) {
            self_play_warp_kernel<<<impl.warp_blocks(), kWarpThreads, 0, impl.stream>>>(
                impl.states,
                impl.deals,
                impl.base_seed,
                impl.games,
                count,
                observe,
                impl.observations,
                impl.tables,
                impl.config
            );
            check(cudaGetLastError(), "self_play_warp_kernel");
        } else if (observe != 0) {
            self_play_kernel<true><<<impl.blocks(), kThreadsPerBlock, 0, impl.stream>>>(
                impl.states,
                impl.deals,
                impl.base_seed,
                impl.games,
                count,
                impl.observations,
                impl.tables,
                impl.config
            );
            check(cudaGetLastError(), "self_play_observe_kernel");
        } else {
            self_play_kernel<false><<<impl.blocks(), kThreadsPerBlock, 0, impl.stream>>>(
                impl.states,
                impl.deals,
                impl.base_seed,
                impl.games,
                count,
                nullptr,
                impl.tables,
                impl.config
            );
            check(cudaGetLastError(), "self_play_kernel");
        }
    };

    if (warmup > 0) {
        launch(warmup, 0, 0);
        if (use_fast && observe_each != 0) {
            cuda_detail::launch_observe_fast(
                impl.fast_batch,
                impl.observations,
                impl.tables,
                impl.stream
            );
            check(cudaGetLastError(), "observe_fast_warmup");
        }
        if (use_fast && packet_each != 0) {
            cuda_detail::launch_packet_fast(
                impl.fast_batch,
                impl.token_bits,
                impl.descriptors,
                impl.stream
            );
            check(cudaGetLastError(), "packet_fast_warmup");
        }
        check(cudaStreamSynchronize(impl.stream), "warmup sync");
    }

    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    check(cudaEventCreate(&start), "event create");
    check(cudaEventCreate(&stop), "event create");
    check(cudaEventRecord(start, impl.stream), "event record");
    launch(decisions, observe_each, packet_each);
    check(cudaEventRecord(stop, impl.stream), "event record");
    check(cudaEventSynchronize(stop), "event sync");
    float milliseconds = 0.0F;
    check(cudaEventElapsedTime(&milliseconds, start, stop), "event elapsed");
    check(cudaEventDestroy(start), "event destroy");
    check(cudaEventDestroy(stop), "event destroy");
    if (decision_count != nullptr) {
        *decision_count = static_cast<u64>(decisions) * static_cast<u64>(impl.games);
    }
    return static_cast<double>(milliseconds) / 1000.0;
}

}  // namespace mahcu
