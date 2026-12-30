#include <cuda_runtime.h>
#include <dlfcn.h>

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/v71/bc_ddp.hpp"
#include "v71_ddp_collective_internal.hpp"
#include "v71_ddp_dma.hpp"
#include "v71_host_common.hpp"

namespace hydra3::v71 {

using namespace ddp_collective_detail;

struct V71DdpCollective::Impl {
    std::vector<int> devs;
    NcclApi nccl{};
    std::vector<ncclComm_t> comms;
    ddp_detail::DdpDmaBackend dma;
    int nccl_ver = 0;
    bool initialized = false;
    bool use_nccl = false;
    bool use_dma = false;

    std::vector<float*> host_f32_slots;
    std::size_t host_f32_cap = 0U;
    std::byte* host_bcast_buf = nullptr;
    std::size_t host_bcast_cap = 0U;

    Impl() = default;
    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;
    Impl(Impl&&) = delete;
    Impl& operator=(Impl&&) = delete;

    ~Impl() noexcept {
        cleanup();
    }

    void cleanup() noexcept {
        const ScopedCudaDevice dev_guard;
        for (std::size_t r = 0U; r < comms.size(); ++r) {
            if (comms[r] != nullptr && nccl.comm_destroy != nullptr) {
                if (r < devs.size()) {
                    (void)cudaSetDevice(devs[r]);
                }
                (void)nccl.comm_destroy(comms[r]);
                comms[r] = nullptr;
            }
        }
        comms.clear();
        nccl.close();
        dma.cleanup();
        for (float*& p : host_f32_slots) {
            if (p != nullptr) {
                (void)cudaFreeHost(p);
                p = nullptr;
            }
        }
        host_f32_slots.clear();
        host_f32_cap = 0U;
        if (host_bcast_buf != nullptr) {
            (void)cudaFreeHost(host_bcast_buf);
            host_bcast_buf = nullptr;
            host_bcast_cap = 0U;
        }
        devs.clear();
        nccl_ver = 0;
        use_nccl = false;
        use_dma = false;
        initialized = false;
    }

    void ensure_host_f32(std::size_t numel) {
        if (numel <= host_f32_cap && host_f32_slots.size() == devs.size()) {
            return;
        }
        for (float*& p : host_f32_slots) {
            if (p != nullptr) {
                (void)cudaFreeHost(p);
                p = nullptr;
            }
        }
        host_f32_slots.assign(devs.size(), nullptr);
        host_f32_cap = 0U;
        const std::size_t bytes = numel * sizeof(float);
        for (std::size_t r = 0U; r < devs.size(); ++r) {
            cuda_check(
                cudaHostAlloc(
                    reinterpret_cast<void**>(&host_f32_slots[r]),
                    bytes,
                    cudaHostAllocPortable
                ),
                "ddp host allreduce staging alloc"
            );
        }
        host_f32_cap = numel;
    }

    void ensure_host_bcast(std::size_t bytes) {
        if (bytes <= host_bcast_cap && host_bcast_buf != nullptr) {
            return;
        }
        if (host_bcast_buf != nullptr) {
            (void)cudaFreeHost(host_bcast_buf);
            host_bcast_buf = nullptr;
            host_bcast_cap = 0U;
        }
        cuda_check(
            cudaHostAlloc(reinterpret_cast<void**>(&host_bcast_buf), bytes, cudaHostAllocPortable),
            "ddp host broadcast staging alloc"
        );
        host_bcast_cap = bytes;
    }
};

V71DdpCollective::V71DdpCollective() : impl_(std::make_unique<Impl>()) {}

V71DdpCollective::~V71DdpCollective() = default;
V71DdpCollective::V71DdpCollective(V71DdpCollective&&) noexcept = default;
V71DdpCollective& V71DdpCollective::operator=(V71DdpCollective&&) noexcept = default;

void V71DdpCollective::init(
    std::span<const int> device_ids,
    std::string_view explicit_nccl_lib,
    int max_ctas
) {
    impl_->cleanup();
    if (device_ids.size() < 2U) {
        throw std::invalid_argument("V71DdpCollective::init requires >= 2 distinct GPUs");
    }
    if (!all_distinct(device_ids)) {
        throw std::invalid_argument("V71DdpCollective::init requires distinct CUDA device IDs");
    }
    if (ddp_detail::env_requests_dma_backend() && impl_->dma.init(device_ids, true)) {
        impl_->devs.assign(device_ids.begin(), device_ids.end());
        impl_->use_dma = true;
        impl_->use_nccl = false;
        impl_->nccl_ver = 0;
        impl_->initialized = true;
        return;
    }
    const std::string load_err = impl_->nccl.load_or_error(explicit_nccl_lib);
    if (!load_err.empty()) {
        throw std::runtime_error("multi-GPU DDP requires NCCL: " + load_err);
    }

    const ScopedCudaDevice dev_guard;
    impl_->devs.assign(device_ids.begin(), device_ids.end());
    int ver = 0;
    if (impl_->nccl.get_version(&ver) == kNcclSuccess) {
        impl_->nccl_ver = ver;
    }
    impl_->comms.assign(impl_->devs.size(), nullptr);
    const int eff_ctas = resolve_nccl_ctas(max_ctas);
    const ConfigInitStatus cfg_status = try_init_comms_with_config(
        impl_->nccl,
        impl_->nccl_ver,
        impl_->devs,
        eff_ctas,
        impl_->comms
    );
    if (cfg_status == ConfigInitStatus::FailedPartialGroup) {
        impl_->cleanup();
        throw std::runtime_error(
            "multi-GPU DDP requires NCCL: ncclCommInitRankConfig failed mid-group "
            "(aborted partial group without calling ncclGroupEnd)"
        );
    }
    if (cfg_status == ConfigInitStatus::FallbackToInitAll) {
        const int rc = impl_->nccl.comm_init_all(
            impl_->comms.data(),
            static_cast<int>(impl_->devs.size()),
            impl_->devs.data()
        );
        if (rc != kNcclSuccess) {
            const char* const emsg =
                (impl_->nccl.get_error_string != nullptr) ? impl_->nccl.get_error_string(rc) : "";
            const std::string msg = "ncclCommInitAll failed (rc=" + std::to_string(rc) +
                "): " + (emsg != nullptr ? emsg : "unknown");
            impl_->cleanup();
            throw std::runtime_error("multi-GPU DDP requires NCCL: " + msg);
        }
    }
    impl_->use_nccl = true;
    impl_->initialized = true;
}

void V71DdpCollective::init_test_host_only(std::span<const int> device_ids) {
    impl_->cleanup();
    if (device_ids.empty()) {
        throw std::invalid_argument("V71DdpCollective::init_test_host_only requires >= 1 device");
    }
    impl_->devs.assign(device_ids.begin(), device_ids.end());
    impl_->use_nccl = false;
    impl_->use_dma = false;
    impl_->initialized = true;
}

void V71DdpCollective::init_test_dma_same_device(std::span<const int> device_ids) {
    impl_->cleanup();
    if (device_ids.size() < 2U) {
        throw std::invalid_argument(
            "V71DdpCollective::init_test_dma_same_device requires >= 2 ranks"
        );
    }
    if (!impl_->dma.init(device_ids, false)) {
        throw std::runtime_error("V71DdpCollective::init_test_dma_same_device failed");
    }
    impl_->devs.assign(device_ids.begin(), device_ids.end());
    impl_->use_dma = true;
    impl_->use_nccl = false;
    impl_->nccl_ver = 0;
    impl_->initialized = true;
}

bool V71DdpCollective::is_initialized() const noexcept {
    return impl_ && impl_->initialized;
}

bool V71DdpCollective::uses_nccl() const noexcept {
    return impl_ && impl_->use_nccl;
}

bool V71DdpCollective::uses_dma() const noexcept {
    return impl_ && impl_->use_dma;
}

int V71DdpCollective::nccl_version() const noexcept {
    return impl_ ? impl_->nccl_ver : 0;
}

const char* V71DdpCollective::backend_name() const noexcept {
    if (uses_dma()) {
        return "dma_p2p";
    }
    return uses_nccl() ? "nccl" : "test_host";
}

int V71DdpCollective::world_size() const noexcept {
    return impl_ ? static_cast<int>(impl_->devs.size()) : 0;
}

std::span<const int> V71DdpCollective::device_ids() const noexcept {
    if (!impl_) {
        return {};
    }
    return impl_->devs;
}

void V71DdpCollective::allreduce_sum_f32(
    std::span<float* const> bufs,
    std::size_t numel,
    std::span<const cudaStream_t> streams
) {
    if (!impl_ || !impl_->initialized) {
        throw std::logic_error("V71DdpCollective::allreduce_sum_f32 called before init");
    }
    const std::size_t world = impl_->devs.size();
    if (bufs.size() != world || streams.size() != world) {
        throw std::invalid_argument("V71DdpCollective::allreduce_sum_f32 size mismatch");
    }
    if (world <= 1U || numel == 0U) {
        return;
    }

    const ScopedCudaDevice dev_guard;
    if (impl_->use_dma) {
        impl_->dma.allreduce_sum_f32(bufs, numel, streams);
        return;
    }
    if (impl_->use_nccl) {
        nccl_check(impl_->nccl, impl_->nccl.group_start(), "ncclGroupStart(AllReduce)");
        for (std::size_t r = 0U; r < world; ++r) {
            const int rc = impl_->nccl.all_reduce(
                bufs[r],
                bufs[r],
                numel,
                kNcclFloat32,
                kNcclRedSum,
                impl_->comms[r],
                streams[r]
            );
            if (rc != kNcclSuccess) {
                (void)impl_->nccl.group_end();
                nccl_check(impl_->nccl, rc, "ncclAllReduce");
            }
        }
        nccl_check(impl_->nccl, impl_->nccl.group_end(), "ncclGroupEnd(AllReduce)");
        return;
    }

    impl_->ensure_host_f32(numel);
    const std::size_t bytes = numel * sizeof(float);
    for (std::size_t r = 0U; r < world; ++r) {
        cuda_check(cudaSetDevice(impl_->devs[r]), "ddp test ar set dev d2h");
        cuda_check(
            cudaMemcpyAsync(
                impl_->host_f32_slots[r],
                bufs[r],
                bytes,
                cudaMemcpyDeviceToHost,
                streams[r]
            ),
            "ddp test ar d2h"
        );
    }
    for (std::size_t r = 0U; r < world; ++r) {
        cuda_check(cudaSetDevice(impl_->devs[r]), "ddp test ar set dev sync0");
        cuda_check(cudaStreamSynchronize(streams[r]), "ddp test ar sync d2h");
    }
    sum_host_f32_parallel(impl_->host_f32_slots, world, numel);
    for (std::size_t r = 0U; r < world; ++r) {
        cuda_check(cudaSetDevice(impl_->devs[r]), "ddp test ar set dev h2d");
        cuda_check(
            cudaMemcpyAsync(
                bufs[r],
                impl_->host_f32_slots[0],
                bytes,
                cudaMemcpyHostToDevice,
                streams[r]
            ),
            "ddp test ar h2d"
        );
    }
    for (std::size_t r = 0U; r < world; ++r) {
        cuda_check(cudaSetDevice(impl_->devs[r]), "ddp test ar set dev sync1");
        cuda_check(cudaStreamSynchronize(streams[r]), "ddp test ar sync h2d");
    }
}

void V71DdpCollective::allreduce_bucket_sum_f32(
    std::span<float* const> base_bufs,
    std::span<const V71DdpBucketSpec> spans,
    std::span<const cudaStream_t> streams
) {
    if (!impl_ || !impl_->initialized) {
        throw std::logic_error("V71DdpCollective::allreduce_bucket_sum_f32 called before init");
    }
    const std::size_t world = impl_->devs.size();
    if (base_bufs.size() != world || streams.size() != world) {
        throw std::invalid_argument("V71DdpCollective::allreduce_bucket_sum_f32 size mismatch");
    }
    if (world <= 1U || spans.empty()) {
        return;
    }

    if (impl_->use_nccl) {
        bool any_nonzero = false;
        for (const V71DdpBucketSpec& sp : spans) {
            if (sp.numel > 0U) {
                any_nonzero = true;
                break;
            }
        }
        if (!any_nonzero) {
            return;
        }
        const ScopedCudaDevice dev_guard;
        nccl_check(impl_->nccl, impl_->nccl.group_start(), "ncclGroupStart(BucketAllReduce)");
        for (const V71DdpBucketSpec& sp : spans) {
            if (sp.numel == 0U) {
                continue;
            }
            for (std::size_t r = 0U; r < world; ++r) {
                float* const ptr = base_bufs[r] + sp.off_elems;
                const int rc = impl_->nccl.all_reduce(
                    ptr,
                    ptr,
                    sp.numel,
                    kNcclFloat32,
                    kNcclRedSum,
                    impl_->comms[r],
                    streams[r]
                );
                if (rc != kNcclSuccess) {
                    (void)impl_->nccl.group_end();
                    nccl_check(impl_->nccl, rc, "ncclAllReduce(Bucket)");
                }
            }
        }
        nccl_check(impl_->nccl, impl_->nccl.group_end(), "ncclGroupEnd(BucketAllReduce)");
        return;
    }

    if (impl_->use_dma) {
        impl_->dma.allreduce_bucket_sum_f32(base_bufs, spans, streams);
        return;
    }

    std::vector<float*> slice_bufs(world, nullptr);
    for (const V71DdpBucketSpec& sp : spans) {
        if (sp.numel == 0U) {
            continue;
        }
        for (std::size_t r = 0U; r < world; ++r) {
            slice_bufs[r] = base_bufs[r] + sp.off_elems;
        }
        allreduce_sum_f32(slice_bufs, sp.numel, streams);
    }
}

void V71DdpCollective::broadcast_bytes(
    std::span<void* const> bufs,
    std::size_t bytes,
    int root,
    std::span<const cudaStream_t> streams
) {
    if (!impl_ || !impl_->initialized) {
        throw std::logic_error("V71DdpCollective::broadcast_bytes called before init");
    }
    const std::size_t world = impl_->devs.size();
    if (bufs.size() != world || streams.size() != world || root < 0 ||
        std::cmp_greater_equal(root, world)) {
        throw std::invalid_argument("V71DdpCollective::broadcast_bytes invalid args");
    }
    if (world <= 1U || bytes == 0U) {
        return;
    }

    const ScopedCudaDevice dev_guard;
    if (impl_->use_dma) {
        impl_->dma.broadcast_bytes(bufs, bytes, root, streams);
        return;
    }
    if (impl_->use_nccl) {
        nccl_check(impl_->nccl, impl_->nccl.group_start(), "ncclGroupStart(Broadcast)");
        for (std::size_t r = 0U; r < world; ++r) {
            const int rc = impl_->nccl.broadcast(
                bufs[r],
                bufs[r],
                bytes,
                kNcclUint8,
                root,
                impl_->comms[r],
                streams[r]
            );
            if (rc != kNcclSuccess) {
                (void)impl_->nccl.group_end();
                nccl_check(impl_->nccl, rc, "ncclBroadcast");
            }
        }
        nccl_check(impl_->nccl, impl_->nccl.group_end(), "ncclGroupEnd(Broadcast)");
        return;
    }

    impl_->ensure_host_bcast(bytes);
    const auto r0 = static_cast<std::size_t>(root);
    cuda_check(cudaSetDevice(impl_->devs[r0]), "ddp test bcast set dev root");
    cuda_check(
        cudaMemcpyAsync(
            impl_->host_bcast_buf,
            bufs[r0],
            bytes,
            cudaMemcpyDeviceToHost,
            streams[r0]
        ),
        "ddp test bcast d2h"
    );
    cuda_check(cudaStreamSynchronize(streams[r0]), "ddp test bcast sync root");

    for (std::size_t r = 0U; r < world; ++r) {
        if (r == r0) {
            continue;
        }
        cuda_check(cudaSetDevice(impl_->devs[r]), "ddp test bcast set dev dst");
        cuda_check(
            cudaMemcpyAsync(
                bufs[r],
                impl_->host_bcast_buf,
                bytes,
                cudaMemcpyHostToDevice,
                streams[r]
            ),
            "ddp test bcast h2d"
        );
    }
    for (std::size_t r = 0U; r < world; ++r) {
        if (r == r0) {
            continue;
        }
        cuda_check(cudaSetDevice(impl_->devs[r]), "ddp test bcast set dev sync dst");
        cuda_check(cudaStreamSynchronize(streams[r]), "ddp test bcast sync dst");
    }
}

}  // namespace hydra3::v71
