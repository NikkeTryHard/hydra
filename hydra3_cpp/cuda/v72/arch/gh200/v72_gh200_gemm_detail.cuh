#pragma once

#include <cublasLt.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>

#include "hydra3/v72/arch/gh200_opt.hpp"

namespace hydra3::v72::gh200::gemm_detail {

inline void ck_blas(cublasStatus_t st, const char* msg) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(
            std::string(msg) + ": cublasStatus=" + std::to_string(static_cast<int>(st))
        );
    }
}

inline bool lt_autotune_disabled() noexcept {
    static const bool disabled = []() noexcept {
        const char* const env = std::getenv("HYDRA3_DISABLE_LT_AUTOTUNE");
        return env != nullptr && env[0] == '1' && env[1] == '\0';
    }();
    return disabled;
}

struct ScopedCudaEvent {
    cudaEvent_t ev = nullptr;

    ScopedCudaEvent() noexcept = default;

    ~ScopedCudaEvent() {
        if (ev != nullptr) {
            (void)cudaEventDestroy(ev);
        }
    }

    ScopedCudaEvent(const ScopedCudaEvent&) = delete;
    ScopedCudaEvent& operator=(const ScopedCudaEvent&) = delete;

    [[nodiscard]] bool create() noexcept {
        if (cudaEventCreate(&ev) != cudaSuccess) {
            (void)cudaGetLastError();
            ev = nullptr;
            return false;
        }
        return true;
    }
};

struct ScopedDeviceBuf {
    void* ptr = nullptr;
    cudaStream_t stream = nullptr;

    explicit ScopedDeviceBuf(cudaStream_t s = nullptr) noexcept : stream(s) {}

    ~ScopedDeviceBuf() {
        reset();
    }

    ScopedDeviceBuf(const ScopedDeviceBuf&) = delete;
    ScopedDeviceBuf& operator=(const ScopedDeviceBuf&) = delete;

    void reset() noexcept {
        if (ptr != nullptr) {
            (void)cudaStreamSynchronize(stream);
            (void)cudaFree(ptr);
            ptr = nullptr;
        }
    }

    [[nodiscard]] bool alloc(std::size_t bytes) noexcept {
        reset();
        if (cudaMalloc(&ptr, bytes) != cudaSuccess || ptr == nullptr) {
            (void)cudaGetLastError();
            ptr = nullptr;
            return false;
        }
        return true;
    }
};

// Canonical fixed batch/token dimensions for Hydra3 v7.2/v7.3 on GH200:
//   - Backbone chunks: B_chunk * 39 for B_chunk in {64, 128, 256, 512, 1024, 2048} (mult of 2496)
//   - Tile projections: B * 34 for B in {64, 128, 256, 512, 1024, 2048} (mult of 2176)
//   - Fixed power-of-two critic/seat/glob batch dims in [256, 16384] (B=256..4096, B*4 up to 16384)
// Variable ragged candidate shapes (sc_mid, cand_feat) use single-kernel heuristic #0 immediately
// so dynamic TC buckets never trigger cudaMalloc + l2_scrub + EventSync stalls mid-training.
[[nodiscard]] inline bool is_canonical_gh200_batch_dim(int d) noexcept {
    constexpr int kBackboneTokUnit = 64 * 39;  // 2496
    constexpr int kTileTokUnit = 64 * 34;  // 2176
    if (d <= 0) {
        return false;
    }
    if ((d % kBackboneTokUnit) == 0 || (d % kTileTokUnit) == 0) {
        return true;
    }
    return d >= 256 && d <= 16384 && (d & (d - 1)) == 0;
}

struct Gh200DeviceSig {
    std::size_t cublas_ver = 0U;
    int cc_maj = 0;
    int cc_min = 0;
    int sm_count = 0;
};

inline Gh200DeviceSig query_dev_sig(int dev) noexcept {
    Gh200DeviceSig s{};
    s.cublas_ver = cublasLtGetVersion();
    if (cudaDeviceGetAttribute(&s.cc_maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
        (void)cudaGetLastError();
    }
    if (cudaDeviceGetAttribute(&s.cc_min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        (void)cudaGetLastError();
    }
    if (cudaDeviceGetAttribute(&s.sm_count, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
        (void)cudaGetLastError();
    }
    return s;
}

struct Gh200LtKey {
    int m;
    int n;
    int k;
    int lda;
    int ldb;
    int ldc;
    int op_a;
    int op_b;
    int type_c;
    int has_beta;
    int in_place_cd;
    int dev;

    bool operator==(const Gh200LtKey& o) const noexcept {
        return m == o.m && n == o.n && k == o.k && lda == o.lda && ldb == o.ldb && ldc == o.ldc &&
            op_a == o.op_a && op_b == o.op_b && type_c == o.type_c && has_beta == o.has_beta &&
            in_place_cd == o.in_place_cd && dev == o.dev;
    }
};

struct Gh200LtKeyHash {
    std::size_t operator()(const Gh200LtKey& x) const noexcept {
        constexpr std::size_t kMix = static_cast<std::size_t>(0x9E3779B97F4A7C15ULL);
        std::size_t h = static_cast<std::size_t>(x.m) * kMix;
        h ^= static_cast<std::size_t>(x.n) + kMix + (h << 6U) + (h >> 2U);
        h ^= static_cast<std::size_t>(x.k) + kMix + (h << 6U) + (h >> 2U);
        h ^= static_cast<std::size_t>(x.lda) + kMix + (h << 6U) + (h >> 2U);
        h ^= static_cast<std::size_t>(x.ldb) + kMix + (h << 6U) + (h >> 2U);
        h ^= static_cast<std::size_t>(x.ldc) + kMix + (h << 6U) + (h >> 2U);
        h ^= static_cast<std::size_t>(
            (x.op_a << 10) | (x.op_b << 8) | (x.type_c << 6) | (x.has_beta << 5) |
            (x.in_place_cd << 4) | x.dev
        );
        return h;
    }
};

inline std::string make_disk_cache_key(const Gh200DeviceSig& sig, const Gh200LtKey& key) {
    char buf[208];
    (void)std::snprintf(
        buf,
        sizeof(buf),
        "v3 %zu %d %d %d %d %d %d %d %d %d %d %d %d %d %d",
        sig.cublas_ver,
        sig.cc_maj,
        sig.cc_min,
        sig.sm_count,
        key.m,
        key.n,
        key.k,
        key.lda,
        key.ldb,
        key.ldc,
        key.op_a,
        key.op_b,
        key.type_c,
        key.has_beta,
        key.in_place_cd
    );
    return std::string(buf);
}

struct Gh200LtPlan {
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatmulAlgo_t algo{};
    std::size_t algo_ws_bytes = 0U;
    bool has_algo = false;
    bool eligible = false;
    bool autotuned = false;
    int calls = 0;
};

struct Gh200PlanRegistry {
    std::mutex mu;
    std::condition_variable cv;
    std::unordered_map<Gh200LtKey, Gh200LtPlan, Gh200LtKeyHash> plans;
    bool disk_loaded = false;
    std::string disk_path;
    std::unordered_map<std::string, cublasLtMatmulAlgo_t> disk_algos;
    std::unordered_set<std::string> inflight_dkeys;
};

inline Gh200PlanRegistry& registry() {
    // Intentionally immortal to avoid CUDA teardown order issues at process exit.
    static auto* reg = new Gh200PlanRegistry();
    return *reg;
}

constexpr std::uint32_t kRedNone = static_cast<std::uint32_t>(CUBLASLT_REDUCTION_SCHEME_NONE);
constexpr std::uint32_t kRedInplace = static_cast<std::uint32_t>(CUBLASLT_REDUCTION_SCHEME_INPLACE);
constexpr std::uint32_t kRedComputeType =
    static_cast<std::uint32_t>(CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE);
constexpr std::uint32_t kRedOutputType =
    static_cast<std::uint32_t>(CUBLASLT_REDUCTION_SCHEME_OUTPUT_TYPE);
constexpr std::uint32_t kRedMaskAll = static_cast<std::uint32_t>(CUBLASLT_REDUCTION_SCHEME_MASK);

template <typename T>
[[nodiscard]] inline bool get_algo_cfg(
    const cublasLtMatmulAlgo_t& algo,
    cublasLtMatmulAlgoConfigAttributes_t attr,
    T& val
) noexcept {
    std::size_t sz = 0U;
    return cublasLtMatmulAlgoConfigGetAttribute(&algo, attr, &val, sizeof(val), &sz) ==
        CUBLAS_STATUS_SUCCESS;
}

template <typename T>
[[nodiscard]] inline bool set_algo_cfg(
    cublasLtMatmulAlgo_t& algo,
    cublasLtMatmulAlgoConfigAttributes_t attr,
    const T& val
) noexcept {
    return cublasLtMatmulAlgoConfigSetAttribute(&algo, attr, &val, sizeof(val)) ==
        CUBLAS_STATUS_SUCCESS;
}

template <typename T>
[[nodiscard]] inline bool get_algo_cap(
    const cublasLtMatmulAlgo_t& algo,
    cublasLtMatmulAlgoCapAttributes_t attr,
    T& val
) noexcept {
    std::size_t sz = 0U;
    return cublasLtMatmulAlgoCapGetAttribute(&algo, attr, &val, sizeof(val), &sz) ==
        CUBLAS_STATUS_SUCCESS;
}

[[nodiscard]] inline std::uint32_t algo_reduction_scheme(
    const cublasLtMatmulAlgo_t& algo
) noexcept {
    std::uint32_t red_scheme = kRedNone;
    (void)get_algo_cfg(algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, red_scheme);
    return red_scheme;
}

[[nodiscard]] inline bool algo_uses_inplace_reduction(const cublasLtMatmulAlgo_t& algo) noexcept {
    return (algo_reduction_scheme(algo) & kRedInplace) != 0U;
}

[[nodiscard]] inline bool algo_is_two_kernel_splitk(const cublasLtMatmulAlgo_t& algo) noexcept {
    const std::uint32_t red = algo_reduction_scheme(algo);
    return red == kRedComputeType || red == kRedOutputType;
}

[[nodiscard]] inline bool algo_allowed_for_key(
    const cublasLtMatmulAlgo_t& algo,
    int in_place_cd
) noexcept {
    if (algo_uses_inplace_reduction(algo)) {
        return false;
    }
    if (in_place_cd == 0) {
        std::int32_t oop_sup = 0;
        if (!get_algo_cap(algo, CUBLASLT_ALGO_CAP_OUT_OF_PLACE_RESULT_SUPPORT, oop_sup) ||
            oop_sup == 0) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] inline std::size_t align_up_256(std::size_t n) noexcept {
    return (n + std::size_t{255U}) & ~std::size_t{255U};
}

// Flat tiny tie-breaker (2 us) for 2-kernel COMPUTE_TYPE / OUTPUT_TYPE split-K plans:
// empirical cold-L2 GPU event timing already measures total (main + splitKreduce_kernel) runtime
// including partial-buffer memory traffic, so never add a linear workspace penalty that distorts
// Hopper 1x2-cluster split-K plan selection.
[[nodiscard]] inline float two_kernel_splitk_penalty_ms(const cublasLtMatmulAlgo_t& algo) noexcept {
    if (!algo_is_two_kernel_splitk(algo)) {
        return 0.0F;
    }
    constexpr float kTieBreakMs = 0.002F;
    return kTieBreakMs;
}

[[nodiscard]] inline int query_heuristics_filtered(
    cublasLtHandle_t lt_handle,
    const Gh200LtPlan& p,
    std::size_t max_ws,
    std::uint32_t red_mask,
    int max_cands,
    cublasLtMatmulHeuristicResult_t* out
) noexcept {
    cublasLtMatmulPreference_t pref = nullptr;
    if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) {
        return 0;
    }
    (void)cublasLtMatmulPreferenceSetAttribute(
        pref,
        CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
        &max_ws,
        sizeof(max_ws)
    );
    if (red_mask != kRedMaskAll) {
        (void)cublasLtMatmulPreferenceSetAttribute(
            pref,
            CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
            &red_mask,
            sizeof(red_mask)
        );
    }
    int returned = 0;
    const cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(
        lt_handle,
        p.op_desc,
        p.a_desc,
        p.b_desc,
        p.c_desc,
        p.c_desc,
        pref,
        max_cands,
        out,
        &returned
    );
    (void)cublasLtMatmulPreferenceDestroy(pref);
    if (hst != CUBLAS_STATUS_SUCCESS || returned <= 0) {
        return 0;
    }
    return (returned < max_cands) ? returned : max_cands;
}

[[nodiscard]] inline int append_unique_heuristics(
    cublasLtMatmulHeuristicResult_t* dst,
    int dst_count,
    int dst_cap,
    const cublasLtMatmulHeuristicResult_t* src,
    int src_count,
    std::size_t max_ws,
    int in_place_cd
) noexcept {
    for (int s = 0; s < src_count && dst_count < dst_cap; ++s) {
        if (src[s].state != CUBLAS_STATUS_SUCCESS || src[s].workspaceSize > max_ws ||
            !algo_allowed_for_key(src[s].algo, in_place_cd)) {
            continue;
        }
        bool dup = false;
        for (int d = 0; d < dst_count; ++d) {
            if (dst[d].workspaceSize == src[s].workspaceSize &&
                std::memcmp(&dst[d].algo, &src[s].algo, sizeof(cublasLtMatmulAlgo_t)) == 0) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            dst[dst_count++] = src[s];
        }
    }
    return dst_count;
}

struct PosixFlockGuard {
    int fd = -1;

    PosixFlockGuard(const std::string& lock_path, int op) noexcept {
        fd = ::open(lock_path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
        if (fd >= 0) {
            while (::flock(fd, op) != 0) {
                if (errno != EINTR) {
                    (void)::close(fd);
                    fd = -1;
                    break;
                }
            }
        }
    }

    ~PosixFlockGuard() noexcept {
        if (fd >= 0) {
            (void)::flock(fd, LOCK_UN);
            (void)::close(fd);
        }
    }

    PosixFlockGuard(const PosixFlockGuard&) = delete;
    PosixFlockGuard& operator=(const PosixFlockGuard&) = delete;
};

}  // namespace hydra3::v72::gh200::gemm_detail
