// CudaBatch search-world, belief-injection, and RL metadata entry points.
#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

#include "batch_detail.cuh"
#include "batch_impl.hpp"

namespace mahcu {

void CudaBatch::extract_v71_priv_and_belief_async(
    const PrivBeliefV71Views& views,
    void* cuda_stream
) {
    Impl& impl = *impl_;
    cudaStream_t s =
        (cuda_stream != nullptr) ? static_cast<cudaStream_t>(cuda_stream) : impl.stream;
    if (impl.fast_valid) {
        cuda_detail::launch_extract_v71_priv_and_belief_fast(
            impl.fast_batch,
            impl.tables,
            views,
            s
        );
        check(cudaGetLastError(), "extract_v71_priv_and_belief_fast_kernel");
    } else {
        impl.ensure_states_synced(s);
        cuda_detail::launch_extract_v71_priv_and_belief_state(
            impl.states,
            impl.games,
            impl.tables,
            views,
            s
        );
        check(cudaGetLastError(), "extract_v71_priv_and_belief_state_kernel");
    }
}

void CudaBatch::upload_state_broadcast_async(
    const State& host_state,
    int num_lanes,
    void* cuda_stream
) {
    Impl& impl = *impl_;
    if (!impl.config_fast_eligible()) {
        throw std::runtime_error("upload_state_broadcast_async requires fast-eligible CudaBatch");
    }
    if (num_lanes <= 0 || num_lanes > impl.games) {
        throw std::invalid_argument("upload_state_broadcast_async num_lanes out of range");
    }
    cudaStream_t s =
        (cuda_stream != nullptr) ? static_cast<cudaStream_t>(cuda_stream) : impl.stream;
    impl.ensure_states(s);
    if (Impl::state_has_nonzero_order_points(host_state)) {
        // fast_round_reset_kernel::commit_abortive_game_end omits order_points to preserve
        // STACK: 0; route uploads carrying non-zero order_points through the exact State path.
        std::vector<State> host_buf(static_cast<std::size_t>(impl.games), host_state);
        if (num_lanes < impl.games) {
            State term_st{};
            term_st.terminated = true;
            std::fill(host_buf.begin() + num_lanes, host_buf.end(), term_st);
        }
        check(
            cudaMemcpyAsync(
                impl.states,
                host_buf.data(),
                host_buf.size() * sizeof(State),
                cudaMemcpyHostToDevice,
                s
            ),
            "upload_state_broadcast h2d order_points states"
        );
        check(
            cudaMemsetAsync(impl.deals, 0, static_cast<std::size_t>(impl.games) * sizeof(u32), s),
            "upload_state_broadcast zero deals"
        );
        check(cudaStreamSynchronize(s), "upload_state_broadcast order_points sync");
        impl.has_nonzero_order_points = true;
        impl.fast_valid = false;
        impl.fast_dirty = false;
        return;
    }
    impl.has_nonzero_order_points = false;
    impl.ensure_fast(s);
    check(
        cudaMemcpyAsync(impl.states, &host_state, sizeof(State), cudaMemcpyHostToDevice, s),
        "upload_state_broadcast h2d state"
    );
    check(cudaMemsetAsync(impl.deals, 0, sizeof(u32), s), "upload_state_broadcast zero deal");
    fast::DeviceBatch one_lane = impl.fast_batch;
    one_lane.games = 1;
    fast::launch_pack_states(impl.states, impl.deals, impl.base_seed, one_lane, s);
    check(cudaGetLastError(), "upload_state_broadcast pack");
    if (num_lanes > 1 || num_lanes < impl.games) {
        cuda_detail::launch_tile_worlds_for_actions(
            impl.fast_batch,
            impl.fast_batch,
            1,
            num_lanes,
            s
        );
        check(cudaGetLastError(), "upload_state_broadcast tile");
    }
    if (impl.config.per_seat_draw_queues) {
        cuda_detail::launch_enable_per_seat_queues(
            impl.fast_batch,
            impl.tables,
            impl.config.rules,
            0,
            num_lanes,
            0,
            s
        );
        check(cudaGetLastError(), "upload_state_broadcast enable_per_seat_queues");
    }
    impl.fast_valid = true;
    impl.fast_dirty = true;
}

void CudaBatch::upload_states_async(const State* host_states, int num_lanes, void* cuda_stream) {
    Impl& impl = *impl_;
    if (!impl.config_fast_eligible()) {
        throw std::runtime_error("upload_states_async requires fast-eligible CudaBatch");
    }
    if (host_states == nullptr || num_lanes <= 0 || num_lanes > impl.games) {
        throw std::invalid_argument("upload_states_async invalid arguments");
    }
    bool any_order_points = false;
    for (int i = 0; i < num_lanes; ++i) {
        if (Impl::state_has_nonzero_order_points(host_states[i])) {
            any_order_points = true;
            break;
        }
    }
    cudaStream_t s =
        (cuda_stream != nullptr) ? static_cast<cudaStream_t>(cuda_stream) : impl.stream;
    impl.ensure_states(s);
    const std::size_t n_sz = static_cast<std::size_t>(num_lanes);
    check(
        cudaMemcpyAsync(impl.states, host_states, n_sz * sizeof(State), cudaMemcpyHostToDevice, s),
        "upload_states h2d states"
    );
    check(
        cudaMemsetAsync(impl.deals, 0, static_cast<std::size_t>(impl.games) * sizeof(u32), s),
        "upload_states zero deals"
    );
    if (num_lanes < impl.games) {
        State term_st{};
        term_st.terminated = true;
        std::vector<State> tail(static_cast<std::size_t>(impl.games - num_lanes), term_st);
        check(
            cudaMemcpyAsync(
                impl.states + n_sz,
                tail.data(),
                tail.size() * sizeof(State),
                cudaMemcpyHostToDevice,
                s
            ),
            "upload_states h2d tail"
        );
        check(cudaStreamSynchronize(s), "upload_states tail sync");
    }
    if (any_order_points) {
        // fast_round_reset_kernel::commit_abortive_game_end omits order_points to preserve
        // STACK: 0; route uploads carrying non-zero order_points through the exact State path.
        impl.has_nonzero_order_points = true;
        impl.fast_valid = false;
        impl.fast_dirty = false;
        return;
    }
    impl.has_nonzero_order_points = false;
    impl.ensure_fast(s);
    fast::launch_pack_states(impl.states, impl.deals, impl.base_seed, impl.fast_batch, s);
    check(cudaGetLastError(), "upload_states pack");
    if (impl.config.per_seat_draw_queues) {
        cuda_detail::launch_enable_per_seat_queues(
            impl.fast_batch,
            impl.tables,
            impl.config.rules,
            0,
            num_lanes,
            0,
            s
        );
        check(cudaGetLastError(), "upload_states enable_per_seat_queues");
    }
    impl.fast_valid = true;
    impl.fast_dirty = true;
}

void CudaBatch::tile_worlds_from_async(
    const CudaBatch& src,
    int src_k,
    int m_actions,
    void* cuda_stream
) {
    tile_worlds_slice_from_async(src, 0, src_k, m_actions, cuda_stream);
}

void CudaBatch::tile_worlds_slice_from_async(
    const CudaBatch& src,
    int src_offset,
    int src_k,
    int m_actions,
    void* cuda_stream,
    const std::uint64_t* d_world_seeds
) {
    Impl& dst_impl = *impl_;
    const Impl& src_impl = *src.impl_;
    if (!dst_impl.fast_eligible() || !src_impl.fast_eligible() || !src_impl.fast_valid) {
        throw std::runtime_error(
            "tile_worlds_slice_from_async requires initialized fast-eligible batches"
        );
    }
    if (src_offset < 0 || src_k <= 0 || m_actions <= 0 || src_offset + src_k > src_impl.games ||
        src_k * m_actions > dst_impl.games) {
        throw std::invalid_argument("tile_worlds_slice_from_async dimensions out of range");
    }
    cudaStream_t s =
        (cuda_stream != nullptr) ? static_cast<cudaStream_t>(cuda_stream) : dst_impl.stream;
    dst_impl.ensure_fast(s);
    u64* dst_seeds = nullptr;
    if (d_world_seeds != nullptr) {
        dst_impl.ensure_lane_seeds();
        dst_impl.fast_batch.lane_seeds = dst_impl.device_lane_seeds;
        dst_seeds = dst_impl.device_lane_seeds;
    }
    cuda_detail::launch_tile_worlds_for_actions(
        src_impl.fast_batch,
        dst_impl.fast_batch,
        src_k,
        m_actions,
        s,
        src_offset,
        d_world_seeds,
        dst_seeds,
        false
    );
    check(cudaGetLastError(), "tile_worlds_for_actions_kernel");
    if (dst_impl.config.per_seat_draw_queues) {
        cuda_detail::launch_enable_per_seat_queues(
            dst_impl.fast_batch,
            dst_impl.tables,
            dst_impl.config.rules,
            0,
            src_k * m_actions,
            0,
            s
        );
        check(cudaGetLastError(), "tile_worlds enable_per_seat_queues");
    }
    dst_impl.fast_valid = true;
    dst_impl.fast_dirty = true;
}

void CudaBatch::copy_indexed_pairs_from_async(
    const CudaBatch& src,
    const int* d_src_lanes,
    int count,
    int dst_offset,
    int dst_stride,
    void* cuda_stream,
    u64 pair_seed_base
) {
    Impl& dst_impl = *impl_;
    const Impl& src_impl = *src.impl_;
    if (!dst_impl.fast_eligible() || !src_impl.fast_eligible() || !src_impl.fast_valid) {
        throw std::runtime_error(
            "copy_indexed_pairs_from_async requires initialized fast-eligible batches"
        );
    }
    if (d_src_lanes == nullptr || count <= 0 || dst_offset < 0 || dst_stride <= 0 ||
        dst_offset + count > dst_stride || dst_offset + dst_stride + count > dst_impl.games) {
        throw std::invalid_argument("copy_indexed_pairs_from_async dimensions out of range");
    }
    cudaStream_t s =
        (cuda_stream != nullptr) ? static_cast<cudaStream_t>(cuda_stream) : dst_impl.stream;
    dst_impl.ensure_fast(s);
    u64* dst_seeds = nullptr;
    if (pair_seed_base != 0ULL) {
        dst_impl.ensure_lane_seeds();
        dst_impl.fast_batch.lane_seeds = dst_impl.device_lane_seeds;
        dst_seeds = dst_impl.device_lane_seeds;
    }
    cuda_detail::launch_copy_indexed_pairs(
        src_impl.fast_batch,
        dst_impl.fast_batch,
        d_src_lanes,
        count,
        dst_offset,
        dst_stride,
        s,
        dst_seeds,
        pair_seed_base,
        false
    );
    check(cudaGetLastError(), "copy_indexed_pairs_kernel");
    if (dst_impl.config.per_seat_draw_queues) {
        cuda_detail::launch_enable_per_seat_queues(
            dst_impl.fast_batch,
            dst_impl.tables,
            dst_impl.config.rules,
            dst_offset,
            count,
            dst_stride,
            s
        );
        check(cudaGetLastError(), "copy_indexed_pairs enable_per_seat_queues");
    }
    dst_impl.fast_valid = true;
    dst_impl.fast_dirty = true;
}

void CudaBatch::inject_belief_worlds_async(const BeliefWorldInjectViews& views, void* cuda_stream) {
    Impl& impl = *impl_;
    if (!impl.fast_eligible() || !impl.fast_valid) {
        throw std::runtime_error(
            "inject_belief_worlds_async requires initialized fast-eligible CudaBatch"
        );
    }
    if (views.num_worlds <= 0 || views.num_worlds > impl.games) {
        throw std::invalid_argument("inject_belief_worlds_async num_worlds out of range");
    }
    cudaStream_t s =
        (cuda_stream != nullptr) ? static_cast<cudaStream_t>(cuda_stream) : impl.stream;
    cuda_detail::launch_inject_belief_worlds(
        impl.fast_batch,
        impl.tables,
        views,
        impl.config.rules,
        s
    );
    check(cudaGetLastError(), "inject_belief_worlds_kernel");
    impl.fast_dirty = true;
}

void CudaBatch::compute_analytical_dealin_table_async(
    int hero_seat,
    int num_worlds,
    DealInTable34* d_out,
    void* cuda_stream,
    const OorasuDealInSpec* oorasu_opt
) {
    Impl& impl = *impl_;
    if (!impl.fast_eligible() || !impl.fast_valid) {
        throw std::runtime_error(
            "compute_analytical_dealin_table_async requires initialized fast-eligible CudaBatch"
        );
    }
    if (num_worlds <= 0 || num_worlds > impl.games || d_out == nullptr) {
        throw std::invalid_argument("compute_analytical_dealin_table_async invalid arguments");
    }
    cudaStream_t s =
        (cuda_stream != nullptr) ? static_cast<cudaStream_t>(cuda_stream) : impl.stream;
    cuda_detail::launch_compute_analytical_dealin_table(
        impl.fast_batch,
        impl.tables,
        hero_seat,
        num_worlds,
        impl.config.rules,
        d_out,
        s,
        oorasu_opt
    );
    check(cudaGetLastError(), "compute_analytical_dealin_table_kernel");
}

void CudaBatch::extract_lane_rollout_meta_async(
    LaneRolloutMeta* d_out,
    int num_lanes,
    void* cuda_stream
) {
    Impl& impl = *impl_;
    if (!impl.fast_eligible() || !impl.fast_valid) {
        throw std::runtime_error(
            "extract_lane_rollout_meta_async requires initialized fast-eligible CudaBatch"
        );
    }
    if (num_lanes <= 0 || num_lanes > impl.games || d_out == nullptr) {
        throw std::invalid_argument("extract_lane_rollout_meta_async invalid arguments");
    }
    cudaStream_t s =
        (cuda_stream != nullptr) ? static_cast<cudaStream_t>(cuda_stream) : impl.stream;
    cuda_detail::launch_extract_lane_rollout_meta(impl.fast_batch, d_out, num_lanes, s);
    check(cudaGetLastError(), "extract_lane_rollout_meta_kernel");
}

}  // namespace mahcu
