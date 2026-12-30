// CudaBatch packet and compact-archive encoding entry points.
#include <cuda_runtime.h>

#include <cstdint>

#include "batch_detail.cuh"
#include "batch_impl.hpp"

namespace mahcu {

void CudaBatch::encode_packet() {
    Impl& impl = *impl_;
    impl.ensure_packet();
    if (impl.fast_valid) {
        cuda_detail::launch_packet_fast(
            impl.fast_batch,
            impl.token_bits,
            impl.descriptors,
            impl.stream
        );
        check(cudaGetLastError(), "packet_fast_kernel");
    } else {
        impl.ensure_states_synced();
        cuda_detail::launch_packet_state(
            impl.states,
            impl.token_bits,
            impl.descriptors,
            impl.games,
            impl.stream
        );
        check(cudaGetLastError(), "packet_state_kernel");
    }
    check(cudaStreamSynchronize(impl.stream), "packet sync");
}

void CudaBatch::encode_packet_v8(const MahcuV8Sideband& sideband) {
    Impl& impl = *impl_;
    impl.ensure_packet();
    if (impl.fast_valid) {
        cuda_detail::launch_packet_fast_v8(
            impl.fast_batch,
            impl.token_bits,
            impl.descriptors,
            sideband,
            impl.stream
        );
        check(cudaGetLastError(), "packet_fast_v8_kernel");
    } else {
        impl.ensure_states_synced();
        cuda_detail::launch_packet_state_v8(
            impl.states,
            impl.token_bits,
            impl.descriptors,
            sideband,
            impl.games,
            impl.stream
        );
        check(cudaGetLastError(), "packet_state_v8_kernel");
    }
    check(cudaStreamSynchronize(impl.stream), "packet v8 sync");
}

void CudaBatch::encode_packet_compact_async(const CompactArchiveViews& archive, void* cuda_stream) {
    Impl& impl = *impl_;
    if (!impl.fast_eligible() || !impl.fast_valid) {
        throw std::runtime_error(
            "encode_packet_compact_async requires initialized fast-eligible CudaBatch"
        );
    }
    cudaStream_t s =
        (cuda_stream != nullptr) ? static_cast<cudaStream_t>(cuda_stream) : impl.stream;
    if (archive.d_turn_active != nullptr) {
        check(cudaMemsetAsync(archive.d_turn_active, 0, sizeof(u32), s), "zero d_turn_active");
    }
    cuda_detail::launch_packet_compact_fast(impl.fast_batch, archive, s);
    check(cudaGetLastError(), "packet_compact_fast_kernel");
}

void CudaBatch::encode_packet_compact_v8_async(
    const CompactArchiveViews& archive,
    const MahcuV8Sideband& sideband,
    void* cuda_stream
) {
    Impl& impl = *impl_;
    if (!impl.fast_eligible() || !impl.fast_valid) {
        throw std::runtime_error(
            "encode_packet_compact_v8_async requires initialized fast-eligible CudaBatch"
        );
    }
    cudaStream_t s =
        (cuda_stream != nullptr) ? static_cast<cudaStream_t>(cuda_stream) : impl.stream;
    if (archive.d_turn_active != nullptr) {
        check(cudaMemsetAsync(archive.d_turn_active, 0, sizeof(u32), s), "zero d_turn_active");
    }
    cuda_detail::launch_packet_compact_fast_v8(impl.fast_batch, archive, sideband, s);
    check(cudaGetLastError(), "packet_compact_fast_v8_kernel");
}

void CudaBatch::encode_packet_v71_async(
    const CompactArchiveViews& archive,
    void* cuda_stream,
    const std::uint8_t* d_public_view_mask
) {
    Impl& impl = *impl_;
    if (!impl.fast_eligible() || !impl.fast_valid) {
        throw std::runtime_error(
            "encode_packet_v71_async requires initialized fast-eligible CudaBatch"
        );
    }
    impl.ensure_shanten_v71();
    cudaStream_t s =
        (cuda_stream != nullptr) ? static_cast<cudaStream_t>(cuda_stream) : impl.stream;
    if (archive.d_turn_active != nullptr) {
        check(cudaMemsetAsync(archive.d_turn_active, 0, sizeof(u32), s), "zero d_turn_active");
    }
    cuda_detail::launch_packet_v71_shanten_fast(
        impl.fast_batch,
        impl.tables,
        impl.device_shanten_v71,
        d_public_view_mask,
        s
    );
    check(cudaGetLastError(), "packet_v71_shanten_fast_kernel");
    cuda_detail::launch_packet_v71_core_compact_fast(
        impl.fast_batch,
        impl.device_shanten_v71,
        archive,
        impl.config.rules,
        d_public_view_mask,
        s
    );
    check(cudaGetLastError(), "packet_v71_core_compact_fast_kernel");
}

void CudaBatch::encode_packet_v71_dense_async(const PacketV71DenseViews& views, void* cuda_stream) {
    Impl& impl = *impl_;
    impl.ensure_shanten_v71();
    cudaStream_t s =
        (cuda_stream != nullptr) ? static_cast<cudaStream_t>(cuda_stream) : impl.stream;
    if (impl.fast_valid) {
        cuda_detail::launch_packet_v71_shanten_fast(
            impl.fast_batch,
            impl.tables,
            impl.device_shanten_v71,
            views.public_view_mask,
            s
        );
        check(cudaGetLastError(), "packet_v71_shanten_fast_kernel");
        cuda_detail::launch_packet_v71_core_dense_fast(
            impl.fast_batch,
            impl.device_shanten_v71,
            views,
            impl.config.rules,
            s
        );
        check(cudaGetLastError(), "packet_v71_core_dense_fast_kernel");
    } else {
        impl.ensure_states_synced(s);
        cuda_detail::launch_packet_v71_shanten_state(
            impl.states,
            impl.games,
            impl.tables,
            impl.device_shanten_v71,
            views.public_view_mask,
            s
        );
        check(cudaGetLastError(), "packet_v71_shanten_state_kernel");
        cuda_detail::launch_packet_v71_core_dense_state(
            impl.states,
            impl.games,
            impl.device_shanten_v71,
            views,
            impl.config.rules,
            s
        );
        check(cudaGetLastError(), "packet_v71_core_dense_state_kernel");
    }
}

}  // namespace mahcu
