
#pragma once

#include <cuda_runtime.h>
#include <dlfcn.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace hydra3::v71::ddp_collective_detail {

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

enum class ConfigInitStatus : std::uint8_t {
    Succeeded = 0,
    FallbackToInitAll = 1,
    FailedPartialGroup = 2,
};

[[nodiscard]] int resolve_nccl_ctas(int max_ctas) noexcept;

void abort_or_destroy_comms(
    const NcclApi& api,
    std::span<const int> devs,
    std::vector<ncclComm_t>& comms
) noexcept;

[[nodiscard]] ConfigInitStatus try_init_comms_with_config(
    const NcclApi& api,
    int nccl_ver,
    std::span<const int> devs,
    int ctas,
    std::vector<ncclComm_t>& comms
) noexcept;

void nccl_check(const NcclApi& api, int rc, const char* what);

[[nodiscard]] bool all_distinct(std::span<const int> ids) noexcept;

void sum_host_f32_parallel(std::vector<float*>& slots, std::size_t world, std::size_t numel);

}  // namespace hydra3::v71::ddp_collective_detail
