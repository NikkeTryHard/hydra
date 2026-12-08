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
#include "v71_ddp_dma.hpp"

namespace hydra3::v71 {

namespace {

// Stable NCCL 2.x C ABI definitions (verified against NVIDIA/nccl v2.29.2-1 src/nccl.h.in).
struct ncclComm;
using ncclComm_t = ncclComm*;

constexpr int kNcclSuccess = 0;
constexpr int kNcclRedSum = 0;
constexpr int kNcclUint8 = 1;
constexpr int kNcclFloat32 = 7;

constexpr std::size_t kNcclUniqueIdBytes = 128U;
constexpr unsigned int kNcclApiMagic = 0xCAFEBEEFU;
constexpr int kNcclMinConfigVersion = 21400;
constexpr unsigned int kNcclStructMaxVersion = 22902U;
constexpr int kNcclConfigUndefInt = std::numeric_limits<int>::min();
constexpr const char* kNcclConfigUndefPtr = nullptr;

struct NcclUniqueId {
    char internal[kNcclUniqueIdBytes];
};

static_assert(sizeof(NcclUniqueId) == kNcclUniqueIdBytes);
static_assert(std::is_trivially_copyable_v<NcclUniqueId>);

// Exact C ABI layout of `struct ncclConfig_v22800` (`ncclConfig_t`) in NCCL v2.29.2-1.
struct NcclConfigV229 {
    std::size_t size = sizeof(NcclConfigV229);
    unsigned int magic = kNcclApiMagic;
    unsigned int version = 0U;
    int blocking = kNcclConfigUndefInt;
    int cga_cluster_size = kNcclConfigUndefInt;
    int min_ctas = kNcclConfigUndefInt;
    int max_ctas = kNcclConfigUndefInt;
    const char* net_name = kNcclConfigUndefPtr;
    int split_share = kNcclConfigUndefInt;
    int traffic_class = kNcclConfigUndefInt;
    const char* comm_name = kNcclConfigUndefPtr;
    int collnet_enable = kNcclConfigUndefInt;
    int cta_policy = kNcclConfigUndefInt;
    int shrink_share = kNcclConfigUndefInt;
    int nvls_ctas = kNcclConfigUndefInt;
    int n_channels_per_net_peer = kNcclConfigUndefInt;
    int nvlink_centric_sched = kNcclConfigUndefInt;
    int graph_usage_mode = kNcclConfigUndefInt;
    int num_rma_ctx = kNcclConfigUndefInt;
};

static_assert(sizeof(NcclConfigV229) == 88U);
static_assert(std::is_standard_layout_v<NcclConfigV229>);

using FnGetVersion = int (*)(int*);
using FnGetUniqueId = int (*)(NcclUniqueId*);
using FnCommInitAll = int (*)(ncclComm_t*, int, const int*);
using FnCommInitRankConfig = int (*)(ncclComm_t*, int, NcclUniqueId, int, NcclConfigV229*);
using FnCommDestroy = int (*)(ncclComm_t);
using FnCommAbort = int (*)(ncclComm_t);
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
    FnGetUniqueId get_unique_id = nullptr;
    FnCommInitAll comm_init_all = nullptr;
    FnCommInitRankConfig comm_init_rank_config = nullptr;
    FnCommDestroy comm_destroy = nullptr;
    FnCommAbort comm_abort = nullptr;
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
        // Optional NCCL >= 2.14 symbols for communicator CTA bounding / abort; fall back cleanly.
        (void)load_sym("ncclGetUniqueId", get_unique_id);
        (void)load_sym("ncclCommInitRankConfig", comm_init_rank_config);
        (void)load_sym("ncclCommAbort", comm_abort);
        return {};
    }

    void close() noexcept {
        if (lib != nullptr) {
            (void)dlclose(lib);
            lib = nullptr;
        }
        get_version = nullptr;
        get_unique_id = nullptr;
        comm_init_all = nullptr;
        comm_init_rank_config = nullptr;
        comm_destroy = nullptr;
        comm_abort = nullptr;
        get_error_string = nullptr;
        all_reduce = nullptr;
        broadcast = nullptr;
        group_start = nullptr;
        group_end = nullptr;
    }
};

[[nodiscard]] int resolve_nccl_ctas(int max_ctas) noexcept {
    const char* const env = std::getenv("HYDRA3_NCCL_CTAS");
    if (env == nullptr || env[0] == '\0') {
        return max_ctas;
    }
    const std::string_view sv(env);
    int parsed = 0;
    const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), parsed);
    if (ec == std::errc{} && ptr == (sv.data() + sv.size()) && parsed >= 0) {
        return parsed;
    }
    return max_ctas;
}

enum class ConfigInitStatus : std::uint8_t {
    Succeeded = 0,
    FallbackToInitAll = 1,
    FailedPartialGroup = 2,
};

void abort_or_destroy_comms(
    const NcclApi& api,
    std::span<const int> devs,
    std::vector<ncclComm_t>& comms
) noexcept {
    for (std::size_t r = 0U; r < comms.size(); ++r) {
        if (comms[r] != nullptr) {
            if (r < devs.size()) {
                (void)cudaSetDevice(devs[r]);
            }
            if (api.comm_abort != nullptr) {
                (void)api.comm_abort(comms[r]);
            } else if (api.comm_destroy != nullptr) {
                (void)api.comm_destroy(comms[r]);
            }
            comms[r] = nullptr;
        }
    }
}

[[nodiscard]] ConfigInitStatus try_init_comms_with_config(
    const NcclApi& api,
    int nccl_ver,
    std::span<const int> devs,
    int ctas,
    std::vector<ncclComm_t>& comms
) noexcept {
    if (ctas <= 0 || nccl_ver < kNcclMinConfigVersion || api.get_unique_id == nullptr ||
        api.comm_init_rank_config == nullptr) {
        return ConfigInitStatus::FallbackToInitAll;
    }
    for (const int dev : devs) {
        if (cudaSetDevice(dev) != cudaSuccess) {
            (void)cudaGetLastError();
            return ConfigInitStatus::FallbackToInitAll;
        }
    }
    NcclUniqueId uid{};
    if (api.get_unique_id(&uid) != kNcclSuccess) {
        return ConfigInitStatus::FallbackToInitAll;
    }
    NcclConfigV229 cfg{};
    cfg.version =
        std::min<unsigned int>(static_cast<unsigned int>(nccl_ver), kNcclStructMaxVersion);
    cfg.min_ctas = ctas;
    cfg.max_ctas = ctas;

    if (api.group_start() != kNcclSuccess) {
        return ConfigInitStatus::FallbackToInitAll;
    }
    const int n_ranks = static_cast<int>(devs.size());
    int rank_rc = kNcclSuccess;
    int queued_ranks = 0;
    for (int r = 0; r < n_ranks; ++r) {
        const auto ru = static_cast<std::size_t>(r);
        if (cudaSetDevice(devs[ru]) != cudaSuccess) {
            (void)cudaGetLastError();
            rank_rc = 1;
            break;
        }
        rank_rc = api.comm_init_rank_config(&comms[ru], n_ranks, uid, r, &cfg);
        if (rank_rc != kNcclSuccess) {
            break;
        }
        ++queued_ranks;
    }
    if (rank_rc != kNcclSuccess) {
        // Calling ncclGroupEnd() after queuing 1..n_ranks-1 ranks can hang NCCL bootstrap
        // waiting indefinitely for the missing peers. Only close an empty group (r == 0).
        if (queued_ranks == 0) {
            (void)api.group_end();
            abort_or_destroy_comms(api, devs, comms);
            return ConfigInitStatus::FallbackToInitAll;
        }
        abort_or_destroy_comms(api, devs, comms);
        return ConfigInitStatus::FailedPartialGroup;
    }
    const int end_rc = api.group_end();
    if (end_rc == kNcclSuccess) {
        return ConfigInitStatus::Succeeded;
    }
    abort_or_destroy_comms(api, devs, comms);
    return ConfigInitStatus::FallbackToInitAll;
}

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
