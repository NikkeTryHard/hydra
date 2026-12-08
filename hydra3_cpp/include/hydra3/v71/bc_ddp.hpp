#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <memory>
#include <span>
#include <string_view>

namespace hydra3::v71 {

// Multi-GPU collective communicator for v7.1 single-node data-parallel training.
// Production multi-GPU runs call `init(device_ids)`, which requires NCCL
// (`HYDRA3_NCCL_LIB` or `libnccl.so.2`) and throws immediately if NCCL cannot
// be loaded or initialized — never silently falling back on multi-GPU clusters.
// Single-GPU unit tests may explicitly call `init_test_host_only(device_ids)`
// to verify multi-rank gradient-averaging math on a 1-GPU workstation.
struct V71DdpBucketSpec {
    std::size_t off_elems = 0U;
    std::size_t numel = 0U;
};

class V71DdpCollective {
public:
    V71DdpCollective();
    ~V71DdpCollective();

    V71DdpCollective(const V71DdpCollective&) = delete;
    V71DdpCollective& operator=(const V71DdpCollective&) = delete;
    V71DdpCollective(V71DdpCollective&&) noexcept;
    V71DdpCollective& operator=(V71DdpCollective&&) noexcept;

    // Production multi-GPU init: requires distinct GPUs and NCCL; hard-fails otherwise.
    // Loads libnccl.so.2 / libnccl.so via LD_LIBRARY_PATH unless `explicit_nccl_lib` is set.
    // When `max_ctas > 0` and ncclCommInitRankConfig is available, bounds NCCL to `max_ctas` CTAs
    // (e.g. max_ctas=2 on 114-SM H100 PCIe to fit inside the 114-112=2 GEMM wave slack).
    void init(
        std::span<const int> device_ids,
        std::string_view explicit_nccl_lib = {},
        int max_ctas = 0
    );

    // Explicit test-only init for single-GPU multi-rank parity unit tests.
    void init_test_host_only(std::span<const int> device_ids);

    // Explicit test-only init for Zero-SM DMA Ring AllReduce & Broadcast on a single GPU.
    void init_test_dma_same_device(std::span<const int> device_ids);

    [[nodiscard]] bool is_initialized() const noexcept;
    [[nodiscard]] bool uses_nccl() const noexcept;
    [[nodiscard]] bool uses_dma() const noexcept;
    [[nodiscard]] int nccl_version() const noexcept;
    [[nodiscard]] const char* backend_name() const noexcept;
    [[nodiscard]] int world_size() const noexcept;
    [[nodiscard]] std::span<const int> device_ids() const noexcept;

    // In-place sum AllReduce of FP32 device buffers across all ranks.
    // In NCCL mode this enqueues asynchronously on each rank's stream.
    void allreduce_sum_f32(
        std::span<float* const> bufs,
        std::size_t numel,
        std::span<const cudaStream_t> streams
    );

    // In-place sum AllReduce of one or more contiguous FP32 spans (offset from each rank's
    // `base_bufs[r]`), grouped inside a single ncclGroupStart/ncclGroupEnd call.
    void allreduce_bucket_sum_f32(
        std::span<float* const> base_bufs,
        std::span<const V71DdpBucketSpec> spans,
        std::span<const cudaStream_t> streams
    );

    // Broadcast raw bytes from `root` to all ranks.
    // In NCCL mode this enqueues asynchronously on each rank's stream.
    void broadcast_bytes(
        std::span<void* const> bufs,
        std::size_t bytes,
        int root,
        std::span<const cudaStream_t> streams
    );

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace hydra3::v71
