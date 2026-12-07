#include <cuda_runtime.h>
#include <dlfcn.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/v71/bc_ddp.hpp"

namespace hydra3::v71 {

namespace {

// Stable NCCL 2.x C ABI definitions (verified against NCCL 2.29.2 nccl.h).
struct ncclComm;
using ncclComm_t = ncclComm*;

constexpr int kNcclSuccess = 0;
constexpr int kNcclRedSum = 0;
constexpr int kNcclUint8 = 1;
constexpr int kNcclFloat32 = 7;

using FnGetVersion = int (*)(int*);
using FnCommInitAll = int (*)(ncclComm_t*, int, const int*);
using FnCommDestroy = int (*)(ncclComm_t);
using FnGetErrorString = const char* (*)(int);
using FnAllReduce = int (*)(const void*, void*, std::size_t, int, int, ncclComm_t, cudaStream_t);
using FnBroadcast = int (*)(const void*, void*, std::size_t, int, int, ncclComm_t, cudaStream_t);
using FnGroupStart = int (*)();
using FnGroupEnd = int (*)();

struct ScopedCudaDevice {
    int prev = 0;
    bool active = false;

    ScopedCudaDevice() noexcept {
        if (cudaGetDevice(&prev) == cudaSuccess) {
            active = true;
        } else {
            (void)cudaGetLastError();
        }
    }

    ~ScopedCudaDevice() noexcept {
        if (active) {
            (void)cudaSetDevice(prev);
        }
    }

    ScopedCudaDevice(const ScopedCudaDevice&) = delete;
    ScopedCudaDevice& operator=(const ScopedCudaDevice&) = delete;
    ScopedCudaDevice(ScopedCudaDevice&&) = delete;
    ScopedCudaDevice& operator=(ScopedCudaDevice&&) = delete;
};

struct NcclApi {
    void* lib = nullptr;
    FnGetVersion get_version = nullptr;
    FnCommInitAll comm_init_all = nullptr;
    FnCommDestroy comm_destroy = nullptr;
    FnGetErrorString get_error_string = nullptr;
    FnAllReduce all_reduce = nullptr;
    FnBroadcast broadcast = nullptr;
    FnGroupStart group_start = nullptr;
    FnGroupEnd group_end = nullptr;

    template <typename Fn>
    [[nodiscard]] bool load_sym(const char* name, Fn& dst) const noexcept {
        void* const raw = dlsym(lib, name);
        if (raw == nullptr) {
            return false;
        }
        static_assert(sizeof(dst) == sizeof(raw));
        std::byte raw_bytes[sizeof(raw)]{};
        std::memcpy(raw_bytes, static_cast<const void*>(&raw), sizeof(raw));
        std::memcpy(static_cast<void*>(&dst), raw_bytes, sizeof(dst));
        return true;
    }

    [[nodiscard]] std::string load_or_error(std::string_view explicit_lib) {
        std::string explicit_buf(explicit_lib);
        const bool has_explicit = !explicit_buf.empty();
        const char* candidates[2]{
            has_explicit ? explicit_buf.c_str() : "libnccl.so.2",
            has_explicit ? nullptr : "libnccl.so",
        };
        std::string last_err;
        for (const char* path : candidates) {
            if (path == nullptr) {
                continue;
            }
            (void)dlerror();
            lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
            if (lib != nullptr) {
                break;
            }
            const char* const derr = dlerror();
            if (derr != nullptr) {
                if (!last_err.empty()) {
                    last_err += "; ";
                }
                last_err += std::string(path) + ": " + derr;
            }
        }
        if (lib == nullptr) {
            return "failed to load NCCL shared library (" + last_err +
                "); add libnccl.so.2 to LD_LIBRARY_PATH";
        }
        const bool ok = load_sym("ncclGetVersion", get_version) &&
            load_sym("ncclCommInitAll", comm_init_all) &&
            load_sym("ncclCommDestroy", comm_destroy) &&
            load_sym("ncclGetErrorString", get_error_string) &&
            load_sym("ncclAllReduce", all_reduce) && load_sym("ncclBroadcast", broadcast) &&
            load_sym("ncclGroupStart", group_start) && load_sym("ncclGroupEnd", group_end);
        if (!ok) {
            close();
            return "loaded NCCL library is missing required NCCL 2.x symbols";
        }
        return {};
    }

    void close() noexcept {
        if (lib != nullptr) {
            (void)dlclose(lib);
            lib = nullptr;
        }
        get_version = nullptr;
        comm_init_all = nullptr;
        comm_destroy = nullptr;
        get_error_string = nullptr;
        all_reduce = nullptr;
        broadcast = nullptr;
        group_start = nullptr;
        group_end = nullptr;
    }
};

void nccl_check(const NcclApi& api, int rc, const char* what) {
    if (rc != kNcclSuccess) {
        const char* const msg = (api.get_error_string != nullptr) ? api.get_error_string(rc) : "";
        throw std::runtime_error(
            std::string(what) + " failed (nccl rc=" + std::to_string(rc) +
            "): " + (msg != nullptr ? msg : "unknown")
        );
    }
}

[[nodiscard]] bool all_distinct(std::span<const int> ids) noexcept {
    for (std::size_t i = 0U; i < ids.size(); ++i) {
        for (std::size_t j = i + 1U; j < ids.size(); ++j) {
            if (ids[i] == ids[j]) {
                return false;
            }
        }
    }
    return true;
}

void sum_host_f32_parallel(std::vector<float*>& slots, std::size_t world, std::size_t numel) {
    if (world <= 1U || numel == 0U) {
        return;
    }
    constexpr std::size_t kParallelThreshold = 262144U;
    const unsigned int hw = std::max(1U, std::thread::hardware_concurrency());
    const std::size_t n_threads = (numel >= kParallelThreshold)
        ? std::min<std::size_t>(static_cast<std::size_t>(hw), 8U)
        : 1U;
    auto worker = [&](std::size_t begin, std::size_t end) noexcept {
        float* const dst = slots[0];
        for (std::size_t r = 1U; r < world; ++r) {
            const float* const src = slots[r];
            for (std::size_t i = begin; i < end; ++i) {
                dst[i] += src[i];
            }
        }
    };
    if (n_threads <= 1U) {
        worker(0U, numel);
        return;
    }
    std::vector<std::jthread> pool;
    pool.reserve(n_threads - 1U);
    const std::size_t chunk = (numel + n_threads - 1U) / n_threads;
    for (std::size_t t = 1U; t < n_threads; ++t) {
        const std::size_t b = std::min(t * chunk, numel);
        const std::size_t e = std::min(b + chunk, numel);
        if (b < e) {
            pool.emplace_back(worker, b, e);
        }
    }
    worker(0U, std::min(chunk, numel));
}

}  // namespace

struct V71DdpCollective::Impl {
    std::vector<int> devs;
    NcclApi nccl{};
    std::vector<ncclComm_t> comms;
    int nccl_ver = 0;
    bool initialized = false;
    bool use_nccl = false;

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
        for (ncclComm_t& c : comms) {
            if (c != nullptr && nccl.comm_destroy != nullptr) {
                (void)nccl.comm_destroy(c);
                c = nullptr;
            }
        }
        comms.clear();
        nccl.close();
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

void V71DdpCollective::init(std::span<const int> device_ids, std::string_view explicit_nccl_lib) {
    impl_->cleanup();
    if (device_ids.size() < 2U) {
        throw std::invalid_argument("V71DdpCollective::init requires >= 2 distinct GPUs");
    }
    if (!all_distinct(device_ids)) {
        throw std::invalid_argument("V71DdpCollective::init requires distinct CUDA device IDs");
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
    impl_->initialized = true;
}

bool V71DdpCollective::is_initialized() const noexcept {
    return impl_ && impl_->initialized;
}

bool V71DdpCollective::uses_nccl() const noexcept {
    return impl_ && impl_->use_nccl;
}

int V71DdpCollective::nccl_version() const noexcept {
    return impl_ ? impl_->nccl_ver : 0;
}

const char* V71DdpCollective::backend_name() const noexcept {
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

    const ScopedCudaDevice dev_guard;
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

    const ScopedCudaDevice dev_guard;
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
