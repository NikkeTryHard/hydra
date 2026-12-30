// CudaBatch zero-sync reset and cohort-step stream entry points.
#include <cuda_runtime.h>

#include <cstdint>

#include "batch_detail.cuh"
#include "batch_impl.hpp"

namespace mahcu {

void CudaBatch::reset_with_seeds_async(const u64* d_lane_seeds, void* cuda_stream) {
    Impl& impl = *impl_;
    if (!impl.config_fast_eligible()) {
        throw std::runtime_error("reset_with_seeds_async requires fast-eligible EngineConfig");
    }
    impl.has_nonzero_order_points = false;
    impl.ensure_fast();
    cudaStream_t s =
        (cuda_stream != nullptr) ? static_cast<cudaStream_t>(cuda_stream) : impl.stream;
    impl.fast_batch.lane_seeds = d_lane_seeds;
    check(cudaMemsetAsync(impl.fast_counters, 0, sizeof(u32), s), "zero cold_count");
    fast::launch_fast_init_reset_with_rules(
        impl.fast_batch,
        impl.tables,
        impl.base_seed,
        impl.config,
        s
    );
    check(cudaGetLastError(), "fast_init_reset_kernel");
    fast::launch_fast_reset_fallback(impl.fast_batch, impl.base_seed, impl.tables, impl.config, s);
    check(cudaGetLastError(), "fast_reset_fallback_kernel");
    impl.fast_valid = true;
    impl.fast_dirty = true;
}

void CudaBatch::reset_with_host_seeds(const u64* h_lane_seeds) {
    Impl& impl = *impl_;
    impl.ensure_lane_seeds();
    check(
        cudaMemcpyAsync(
            impl.device_lane_seeds,
            h_lane_seeds,
            static_cast<std::size_t>(impl.games) * sizeof(u64),
            cudaMemcpyHostToDevice,
            impl.stream
        ),
        "copy lane seeds"
    );
    reset_with_seeds_async(impl.device_lane_seeds, impl.stream);
    check(cudaStreamSynchronize(impl.stream), "reset_with_host_seeds sync");
}

void CudaBatch::reset_with_epoch_async(u64 epoch_seed, void* cuda_stream) {
    Impl& impl = *impl_;
    if (!impl.config_fast_eligible()) {
        throw std::runtime_error("reset_with_epoch_async requires fast-eligible CudaBatch");
    }
    impl.has_nonzero_order_points = false;
    cudaStream_t s =
        (cuda_stream != nullptr) ? static_cast<cudaStream_t>(cuda_stream) : impl.stream;
    impl.ensure_fast(s);
    impl.ensure_lane_seeds();
    impl.fast_batch.lane_seeds = impl.device_lane_seeds;
    check(cudaMemsetAsync(impl.fast_counters, 0, sizeof(u32), s), "zero epoch cold_count");
    fast::launch_fast_epoch_reset_with_rules(
        impl.fast_batch,
        impl.tables,
        epoch_seed,
        impl.base_seed,
        false,
        impl.device_lane_seeds,
        false,
        impl.config,
        s
    );
    check(cudaGetLastError(), "fast_epoch_reset_kernel(all)");
    fast::launch_fast_reset_fallback(impl.fast_batch, epoch_seed, impl.tables, impl.config, s);
    check(cudaGetLastError(), "fast_reset_fallback_kernel(epoch)");
    impl.fast_valid = true;
    impl.fast_dirty = true;
}

void CudaBatch::reset_done_lanes_async(u64 epoch_seed, void* cuda_stream) {
    Impl& impl = *impl_;
    if (!impl.fast_eligible() || !impl.fast_valid) {
        throw std::runtime_error(
            "reset_done_lanes_async requires initialized fast-eligible CudaBatch"
        );
    }
    cudaStream_t s =
        (cuda_stream != nullptr) ? static_cast<cudaStream_t>(cuda_stream) : impl.stream;
    const bool init_active = (impl.fast_batch.lane_seeds == nullptr);
    impl.ensure_lane_seeds();
    impl.fast_batch.lane_seeds = impl.device_lane_seeds;
    check(cudaMemsetAsync(impl.fast_counters, 0, sizeof(u32), s), "zero done-reset cold_count");
    fast::launch_fast_epoch_reset_with_rules(
        impl.fast_batch,
        impl.tables,
        epoch_seed,
        impl.base_seed,
        init_active,
        impl.device_lane_seeds,
        true,
        impl.config,
        s
    );
    check(cudaGetLastError(), "fast_epoch_reset_kernel(done)");
    fast::launch_fast_reset_fallback(impl.fast_batch, epoch_seed, impl.tables, impl.config, s);
    check(cudaGetLastError(), "fast_reset_fallback_kernel(done)");
    impl.fast_dirty = true;
}

void CudaBatch::step_cohort_async(const i32* d_actions, void* cuda_stream, bool fused_riichi) {
    Impl& impl = *impl_;
    if (!impl.fast_eligible() || !impl.fast_valid) {
        throw std::runtime_error("step_cohort_async requires initialized fast-eligible CudaBatch");
    }
    cudaStream_t s =
        (cuda_stream != nullptr) ? static_cast<cudaStream_t>(cuda_stream) : impl.stream;
    const i32* act_ptr = (d_actions != nullptr) ? d_actions : impl.device_actions;
    check(cudaMemsetAsync(impl.fast_counters, 0, 6U * sizeof(u32), s), "zero cohort counters");
    fast::launch_fast_hot_cohort_step_with_rules(
        impl.fast_batch,
        impl.tables,
        act_ptr,
        impl.config.rules,
        s,
        impl.config.per_seat_draw_queues
    );
    check(cudaGetLastError(), "fast_hot_cohort_step_kernel");
    impl.launch_kan_and_reset_concurrent(s);
    EngineConfig step_cfg = impl.config;
    step_cfg.fused_riichi = impl.config.fused_riichi || fused_riichi;
    fast::launch_fast_cold_external_step(
        impl.fast_batch,
        impl.tables,
        step_cfg,
        impl.base_seed,
        act_ptr,
        s
    );
    check(cudaGetLastError(), "fast_cold_external_step_kernel");
    impl.fast_dirty = true;
}

}  // namespace mahcu
