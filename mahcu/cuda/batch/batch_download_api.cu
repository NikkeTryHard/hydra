// CudaBatch host observation, state, packet, and timing downloads.
#include <cuda_runtime.h>

#include <cstdint>

#include "batch_detail.cuh"
#include "batch_impl.hpp"

namespace mahcu {

void CudaBatch::observe(Observation* out) {
    Impl& impl = *impl_;
    impl.ensure_observations();
    if (impl.fast_valid) {
        cuda_detail::launch_observe_fast(
            impl.fast_batch,
            impl.observations,
            impl.tables,
            impl.stream
        );
        check(cudaGetLastError(), "observe_fast_kernel");
    } else {
        impl.ensure_states_synced();
        cuda_detail::launch_observe_state(
            impl.states,
            impl.observations,
            impl.games,
            impl.tables,
            impl.stream
        );
        check(cudaGetLastError(), "observe_state_kernel");
    }
    check(
        cudaMemcpyAsync(
            out,
            impl.observations,
            static_cast<std::size_t>(impl.games) * sizeof(Observation),
            cudaMemcpyDeviceToHost,
            impl.stream
        ),
        "copy observations"
    );
    check(cudaStreamSynchronize(impl.stream), "observe sync");
}

void CudaBatch::download_states(State* out) {
    Impl& impl = *impl_;
    impl.ensure_states_synced();
    check(
        cudaMemcpyAsync(
            out,
            impl.states,
            static_cast<std::size_t>(impl.games) * sizeof(State),
            cudaMemcpyDeviceToHost,
            impl.stream
        ),
        "copy states"
    );
    check(cudaStreamSynchronize(impl.stream), "state sync");
}

void CudaBatch::download_states_on_stream(State* out, void* cuda_stream) {
    Impl& impl = *impl_;
    cudaStream_t s =
        (cuda_stream != nullptr) ? static_cast<cudaStream_t>(cuda_stream) : impl.stream;
    impl.ensure_states(s);
    if (impl.fast_valid && impl.fast_dirty) {
        fast::launch_unpack_states(
            impl.fast_batch,
            impl.states,
            impl.deals,
            impl.tables,
            impl.config,
            s
        );
        check(cudaGetLastError(), "unpack_states_on_stream");
        impl.fast_dirty = false;
    }
    check(
        cudaMemcpyAsync(
            out,
            impl.states,
            static_cast<std::size_t>(impl.games) * sizeof(State),
            cudaMemcpyDeviceToHost,
            s
        ),
        "copy states on stream"
    );
    check(cudaStreamSynchronize(s), "state sync on stream");
}

void CudaBatch::download_packet(std::uint16_t* tokens, std::int32_t* descriptors) const {
    const Impl& impl = *impl_;
    check(
        cudaMemcpyAsync(
            tokens,
            impl.token_bits,
            static_cast<std::size_t>(impl.games) * cuda_detail::kTokenFloats *
                sizeof(std::uint16_t),
            cudaMemcpyDeviceToHost,
            impl.stream
        ),
        "copy tokens"
    );
    check(
        cudaMemcpyAsync(
            descriptors,
            impl.descriptors,
            static_cast<std::size_t>(impl.games) * cuda_detail::kActionDescriptorInts *
                sizeof(std::int32_t),
            cudaMemcpyDeviceToHost,
            impl.stream
        ),
        "copy descriptors"
    );
    check(cudaStreamSynchronize(impl.stream), "packet download sync");
}

DeviceViews CudaBatch::device_views() {
    Impl& impl = *impl_;
    if (impl.fast_eligible()) {
        impl.ensure_fast();
    }
    DeviceViews v{};
    v.games = impl.games;
    v.ext_actions = impl.device_actions;
    v.token_bits = impl.token_bits;
    v.descriptors = impl.descriptors;
    v.lane_seeds = impl.device_lane_seeds;
    v.unfinished = impl.fast_allocated ? impl.fast_batch.unfinished : nullptr;
    v.stream = static_cast<void*>(impl.stream);
    return v;
}

void CudaBatch::get_fast_device_handles(void* out_fast_batch, Tables* out_tables) const {
    const Impl& impl = *impl_;
    if (!impl.fast_eligible() || !impl.fast_valid) {
        throw std::runtime_error(
            "get_fast_device_handles requires initialized fast-eligible CudaBatch"
        );
    }
    if (out_fast_batch != nullptr) {
        *static_cast<fast::DeviceBatch*>(out_fast_batch) = impl.fast_batch;
    }
    if (out_tables != nullptr) {
        *out_tables = impl.tables;
    }
}

void CudaBatch::mark_fast_dirty() noexcept {
    if (impl_ != nullptr) {
        impl_->fast_dirty = true;
    }
}

void CudaBatch::synchronize() {
    check(cudaStreamSynchronize(impl_->stream), "CudaBatch::synchronize");
}

}  // namespace mahcu
