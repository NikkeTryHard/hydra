// CudaBatch Tier-0++ AIVAT async entry points.
#include <cuda_runtime.h>

#include <cstdint>

#include "batch_detail.cuh"
#include "batch_impl.hpp"

namespace mahcu {

void CudaBatch::aivat_reset_async(
    AivatLaneState* d_states,
    const u8* d_hero_seats_opt,
    void* cuda_stream
) {
    Impl& impl = *impl_;
    if (d_states == nullptr) {
        throw std::invalid_argument("aivat_reset_async requires non-null d_states");
    }
    cudaStream_t s =
        (cuda_stream != nullptr) ? static_cast<cudaStream_t>(cuda_stream) : impl.stream;
    aivat_detail::launch_aivat_reset(d_states, d_hero_seats_opt, impl.games, s);
    check(cudaGetLastError(), "aivat_reset_kernel");
}

void CudaBatch::aivat_observe_post_step_async(AivatLaneState* d_states, void* cuda_stream) {
    Impl& impl = *impl_;
    if (!impl.fast_eligible() || !impl.fast_valid || d_states == nullptr) {
        throw std::runtime_error(
            "aivat_observe_post_step_async requires initialized fast-eligible CudaBatch"
        );
    }
    cudaStream_t s =
        (cuda_stream != nullptr) ? static_cast<cudaStream_t>(cuda_stream) : impl.stream;
    aivat_detail::launch_aivat_observe_post_step(impl.fast_batch, impl.tables, d_states, s);
    check(cudaGetLastError(), "aivat_observe_post_step_kernel");
}

void CudaBatch::aivat_observe_post_step_4seat_async(
    const AivatPostStep4SeatDesc& desc,
    void* cuda_stream
) {
    Impl& impl = *impl_;
    if (!impl.fast_eligible() || !impl.fast_valid || desc.states_4b == nullptr) {
        throw std::runtime_error(
            "aivat_observe_post_step_4seat_async requires initialized fast-eligible CudaBatch"
        );
    }
    const int eff_stride = (desc.stride > 0) ? desc.stride : impl.games;
    if (eff_stride < impl.games) {
        throw std::invalid_argument(
            "aivat_observe_post_step_4seat_async stride must be >= batch.games()"
        );
    }
    cudaStream_t s =
        (cuda_stream != nullptr) ? static_cast<cudaStream_t>(cuda_stream) : impl.stream;
    aivat_detail::launch_aivat_observe_post_step_4seat(
        impl.fast_batch,
        impl.tables,
        desc.states_4b,
        eff_stride,
        s
    );
    check(cudaGetLastError(), "aivat_observe_post_step_4seat_kernel");
}

void CudaBatch::aivat_pre_action_ura_async(
    const i32* d_actions,
    AivatLaneState* d_states,
    void* cuda_stream
) {
    Impl& impl = *impl_;
    if (!impl.fast_eligible() || !impl.fast_valid || d_actions == nullptr || d_states == nullptr) {
        throw std::runtime_error(
            "aivat_pre_action_ura_async requires initialized fast-eligible CudaBatch"
        );
    }
    cudaStream_t s =
        (cuda_stream != nullptr) ? static_cast<cudaStream_t>(cuda_stream) : impl.stream;
    aivat_detail::launch_aivat_pre_action_ura(impl.fast_batch, d_actions, d_states, s);
    check(cudaGetLastError(), "aivat_pre_action_ura_kernel");
}

}  // namespace mahcu
