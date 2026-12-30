#pragma once

#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <span>
#include <vector>

#include "hydra3/v71/bc_ddp.hpp"

namespace hydra3::v71::ddp_detail {

// Zero-SM Copy-Engine DMA P2P Ring AllReduce & Broadcast backend.
// Uses hardware PCIe DMA engines (`cudaMemcpyAsync` with `cudaMemcpyDefault` over
// peer-accessible UVA addresses) and a tiny FP32 vector-add kernel so backward-pass
// TensorCore GEMMs keep 100% of SMs without NCCL spin-wait contention.
class DdpDmaBackend {
public:
    static constexpr std::size_t kEventRing = 32U;
    static constexpr std::size_t kPackSlots = 2U;
    static constexpr std::size_t kCoalesceMaxElems = 262144U;  // 1 MiB FP32 multi-span tail

    DdpDmaBackend() = default;
    ~DdpDmaBackend() noexcept;

    DdpDmaBackend(const DdpDmaBackend&) = delete;
    DdpDmaBackend& operator=(const DdpDmaBackend&) = delete;
    DdpDmaBackend(DdpDmaBackend&&) = delete;
    DdpDmaBackend& operator=(DdpDmaBackend&&) = delete;

    // Initializes DMA backend for `device_ids`. When `enable_peer_access` is true, verifies
    // full all-pairs P2P access and returns false cleanly if any link lacks P2P support.
    [[nodiscard]] bool init(std::span<const int> device_ids, bool enable_peer_access);

    void cleanup() noexcept;

    void allreduce_sum_f32(
        std::span<float* const> bufs,
        std::size_t numel,
        std::span<const cudaStream_t> streams
    );

    void allreduce_bucket_sum_f32(
        std::span<float* const> base_bufs,
        std::span<const V71DdpBucketSpec> spans,
        std::span<const cudaStream_t> streams
    );

    void broadcast_bytes(
        std::span<void* const> bufs,
        std::size_t bytes,
        int root,
        std::span<const cudaStream_t> streams
    );

private:
    void ensure_tmp(std::size_t slice_elems);
    void ensure_pack(std::size_t total_elems);

    [[nodiscard]] cudaEvent_t& tx_ev(std::size_t slot, std::size_t rank, std::size_t hop) noexcept {
        return ev_tx[(slot * world_ + rank) * max_tx_hops_ + hop];
    }

    [[nodiscard]] cudaEvent_t& add_ev(
        std::size_t slot,
        std::size_t rank,
        std::size_t hop
    ) noexcept {
        return ev_add[(slot * world_ + rank) * (world_ - 1U) + hop];
    }

    [[nodiscard]] cudaEvent_t& bc_ev(std::size_t slot, std::size_t rank) noexcept {
        return ev_bc[slot * world_ + rank];
    }

    [[nodiscard]] cudaEvent_t& pack_ev(std::size_t slot, std::size_t rank) noexcept {
        return ev_pack[slot * world_ + rank];
    }

    std::vector<int> devs_;
    std::size_t world_ = 0U;
    std::size_t max_tx_hops_ = 0U;
    std::vector<float*> tmp_bufs_;
    std::size_t tmp_cap_ = 0U;
    std::array<std::vector<float*>, kPackSlots> pack_bufs_{};
    std::size_t pack_cap_ = 0U;
    std::array<bool, kPackSlots> pack_slot_used_{};
    std::size_t next_pack_slot_ = 0U;
    std::vector<cudaEvent_t> ev_tx;
    std::vector<cudaEvent_t> ev_add;
    std::vector<cudaEvent_t> ev_bc;
    std::vector<cudaEvent_t> ev_pack;
    bool has_prev_ar_ = false;
    std::size_t prev_ring_ = 0U;
    std::size_t next_ring_ = 0U;
};

[[nodiscard]] bool env_requests_dma_backend() noexcept;

}  // namespace hydra3::v71::ddp_detail
