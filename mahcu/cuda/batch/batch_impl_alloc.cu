#include <cuda_runtime.h>

#include <cstdint>

#include "../fast_state.hpp"
#include "batch_detail.cuh"
#include "batch_impl.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/engine.hpp"
#include "mahcu/token_wire_v71.hpp"

namespace mahcu {

void CudaBatch::Impl::ensure_states(cudaStream_t init_stream) {
    if (states != nullptr) {
        return;
    }
    cudaStream_t s = (init_stream != nullptr) ? init_stream : stream;
    const std::size_t state_bytes = static_cast<std::size_t>(games) * sizeof(State);
    check(cudaMalloc(&states, state_bytes), "cudaMalloc states");
    check(cudaMemsetAsync(states, 0, state_bytes, s), "cudaMemset states");
    check(cudaMalloc(&deals, static_cast<std::size_t>(games) * sizeof(u32)), "cudaMalloc deals");
    check(
        cudaMalloc(&device_ids, static_cast<std::size_t>(games) * kPhysicalTiles),
        "cudaMalloc ids"
    );
}

void CudaBatch::Impl::ensure_lane_seeds() {
    if (device_lane_seeds != nullptr) {
        return;
    }
    check(
        cudaMalloc(&device_lane_seeds, static_cast<std::size_t>(games) * sizeof(u64)),
        "cudaMalloc lane_seeds"
    );
}

void CudaBatch::Impl::ensure_observations() {
    if (observations != nullptr) {
        return;
    }
    check(
        cudaMalloc(&observations, static_cast<std::size_t>(games) * sizeof(Observation)),
        "cudaMalloc observations"
    );
}

void CudaBatch::Impl::ensure_fast(cudaStream_t init_stream) {
    if (fast_allocated) {
        return;
    }
    cudaStream_t s_init = (init_stream != nullptr) ? init_stream : stream;
    const std::size_t num_warps = (static_cast<std::size_t>(games) + 31U) / 32U;
    const std::size_t padded = num_warps * 32U;
    auto alloc_dev = [](auto& ptr, std::size_t bytes, const char* label) {
        void* raw = nullptr;
        check(cudaMalloc(&raw, bytes), label);
        ptr = static_cast<std::remove_reference_t<decltype(ptr)>>(raw);
    };
    const std::size_t hot_bytes = padded * static_cast<std::size_t>(fast::kHotWords) * sizeof(u32);
    const std::size_t pmask_bytes = padded * 12U * sizeof(u32);
    const std::size_t deck_bytes =
        padded * static_cast<std::size_t>(fast::kDeckStride) * sizeof(u8);
    const std::size_t river_bytes = padded * 96U * sizeof(u16);
    const std::size_t hist_bytes = padded * kActionHistoryLength * sizeof(u16);
    const std::size_t melds_bytes = padded * 16U * sizeof(u16);
    const std::size_t cold_bytes = static_cast<std::size_t>(games) * sizeof(fast::ColdMeta);
    alloc_dev(fast_batch.hot, hot_bytes, "cudaMalloc fast.hot");
    check(cudaMemsetAsync(fast_batch.hot, 0, hot_bytes, s_init), "cudaMemset fast.hot");
    alloc_dev(fast_batch.pmask, pmask_bytes, "cudaMalloc fast.pmask");
    check(cudaMemsetAsync(fast_batch.pmask, 0, pmask_bytes, s_init), "cudaMemset fast.pmask");
    alloc_dev(fast_batch.deck, deck_bytes, "cudaMalloc fast.deck");
    check(cudaMemsetAsync(fast_batch.deck, 0, deck_bytes, s_init), "cudaMemset fast.deck");
    alloc_dev(fast_batch.river, river_bytes, "cudaMalloc fast.river");
    check(cudaMemsetAsync(fast_batch.river, 0, river_bytes, s_init), "cudaMemset fast.river");
    alloc_dev(fast_batch.history, hist_bytes, "cudaMalloc fast.history");
    check(cudaMemsetAsync(fast_batch.history, 0, hist_bytes, s_init), "cudaMemset fast.history");
    alloc_dev(fast_batch.melds, melds_bytes, "cudaMalloc fast.melds");
    check(cudaMemsetAsync(fast_batch.melds, 0, melds_bytes, s_init), "cudaMemset fast.melds");
    alloc_dev(fast_batch.cold, cold_bytes, "cudaMalloc fast.cold");
    check(cudaMemsetAsync(fast_batch.cold, 0, cold_bytes, s_init), "cudaMemset fast.cold");
    alloc_dev(
        fast_batch.cold_queue,
        static_cast<std::size_t>(games) * sizeof(int),
        "cudaMalloc fast.cold_queue"
    );
    alloc_dev(
        fast_batch.reset_queue,
        static_cast<std::size_t>(games) * sizeof(int),
        "cudaMalloc fast.reset_queue"
    );
    alloc_dev(
        fast_batch.kan_queue,
        static_cast<std::size_t>(games) * sizeof(int),
        "cudaMalloc fast.kan_queue"
    );
    alloc_dev(
        fast_batch.yaku_queue,
        static_cast<std::size_t>(games) * sizeof(int),
        "cudaMalloc fast.yaku_queue"
    );
    check(cudaMalloc(&fast_counters, 6U * sizeof(u32)), "cudaMalloc fast_counters");
    check(cudaMallocHost(&h_unfinished, sizeof(u32)), "cudaMallocHost h_unfinished");
    fast_batch.cold_count = fast_counters;
    fast_batch.unfinished = fast_counters + 1;
    fast_batch.next_warp = fast_counters + 2;
    fast_batch.reset_count = fast_counters + 3;
    fast_batch.kan_count = fast_counters + 4;
    fast_batch.yaku_count = fast_counters + 5;
    fast_batch.lane_seeds = nullptr;
    fast_batch.games = games;
    fast_allocated = true;
}

void CudaBatch::Impl::ensure_fast_meta() {
    if (device_legal_masks != nullptr) {
        return;
    }
    check(
        cudaMalloc(
            &device_legal_masks,
            static_cast<std::size_t>(games) * static_cast<std::size_t>(kMaxActions)
        ),
        "cudaMalloc fast legal masks"
    );
    check(
        cudaMalloc(&device_current_players, static_cast<std::size_t>(games) * sizeof(i8)),
        "cudaMalloc fast current players"
    );
    check(
        cudaMalloc(&device_terminated, static_cast<std::size_t>(games) * sizeof(u8)),
        "cudaMalloc fast terminated"
    );
}

void CudaBatch::Impl::ensure_states_synced(cudaStream_t target_stream) {
    cudaStream_t s = (target_stream != nullptr) ? target_stream : stream;
    ensure_states(s);
    if (!fast_dirty) {
        return;
    }
    fast::launch_unpack_states(fast_batch, states, deals, tables, config, s);
    check(cudaGetLastError(), "unpack_states");
    fast_dirty = false;
}

void CudaBatch::Impl::ensure_packet() {
    if (token_bits != nullptr) {
        return;
    }
    check(
        cudaMalloc(
            &token_bits,
            static_cast<std::size_t>(games) * cuda_detail::kTokenFloats * sizeof(std::uint16_t)
        ),
        "cudaMalloc token bits"
    );
    check(
        cudaMalloc(
            &descriptors,
            static_cast<std::size_t>(games) * cuda_detail::kActionDescriptorInts *
                sizeof(std::int32_t)
        ),
        "cudaMalloc descriptors"
    );
}

void CudaBatch::Impl::ensure_shanten_v71() {
    if (device_shanten_v71 != nullptr) {
        return;
    }
    check(
        cudaMalloc(&device_shanten_v71, static_cast<std::size_t>(games) * sizeof(ShantenOutV71)),
        "cudaMalloc device_shanten_v71"
    );
}

}  // namespace mahcu
