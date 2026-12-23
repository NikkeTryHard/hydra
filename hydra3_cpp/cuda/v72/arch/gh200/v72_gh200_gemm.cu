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

namespace hydra3::v72::gh200 {
namespace {

inline void ck_blas(cublasStatus_t st, const char* msg) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(
            std::string(msg) + ": cublasStatus=" + std::to_string(static_cast<int>(st))
        );
    }
}

bool lt_autotune_disabled() noexcept {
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
[[nodiscard]] bool is_canonical_gh200_batch_dim(int d) noexcept {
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

// 64 MiB cached read-modify-write pass to evict GH200's 50 MB L2 before each timed autotune run.
__global__ void __launch_bounds__(
    256,
    4
) v72_gh200_l2_scrub_kernel(uint4* __restrict__ buf, std::size_t n_u4, std::uint32_t salt) {
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * 256U;
    for (std::size_t i =
             static_cast<std::size_t>(blockIdx.x) * 256U + static_cast<std::size_t>(threadIdx.x);
         i < n_u4;
         i += stride) {
        uint4 v = buf[i];
        v.x ^= salt;
        buf[i] = v;
    }
}

struct Gh200DeviceSig {
    std::size_t cublas_ver = 0U;
    int cc_maj = 0;
    int cc_min = 0;
    int sm_count = 0;
};

Gh200DeviceSig query_dev_sig(int dev) noexcept {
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

std::string make_disk_cache_key(const Gh200DeviceSig& sig, const Gh200LtKey& key) {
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

Gh200PlanRegistry& registry() {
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
[[nodiscard]] bool get_algo_cfg(
    const cublasLtMatmulAlgo_t& algo,
    cublasLtMatmulAlgoConfigAttributes_t attr,
    T& val
) noexcept {
    std::size_t sz = 0U;
    return cublasLtMatmulAlgoConfigGetAttribute(&algo, attr, &val, sizeof(val), &sz) ==
        CUBLAS_STATUS_SUCCESS;
}

template <typename T>
[[nodiscard]] bool set_algo_cfg(
    cublasLtMatmulAlgo_t& algo,
    cublasLtMatmulAlgoConfigAttributes_t attr,
    const T& val
) noexcept {
    return cublasLtMatmulAlgoConfigSetAttribute(&algo, attr, &val, sizeof(val)) ==
        CUBLAS_STATUS_SUCCESS;
}

template <typename T>
[[nodiscard]] bool get_algo_cap(
    const cublasLtMatmulAlgo_t& algo,
    cublasLtMatmulAlgoCapAttributes_t attr,
    T& val
) noexcept {
    std::size_t sz = 0U;
    return cublasLtMatmulAlgoCapGetAttribute(&algo, attr, &val, sizeof(val), &sz) ==
        CUBLAS_STATUS_SUCCESS;
}

[[nodiscard]] std::uint32_t algo_reduction_scheme(const cublasLtMatmulAlgo_t& algo) noexcept {
    std::uint32_t red_scheme = kRedNone;
    (void)get_algo_cfg(algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, red_scheme);
    return red_scheme;
}

[[nodiscard]] bool algo_uses_inplace_reduction(const cublasLtMatmulAlgo_t& algo) noexcept {
    return (algo_reduction_scheme(algo) & kRedInplace) != 0U;
}

[[nodiscard]] bool algo_is_two_kernel_splitk(const cublasLtMatmulAlgo_t& algo) noexcept {
    const std::uint32_t red = algo_reduction_scheme(algo);
    return red == kRedComputeType || red == kRedOutputType;
}

[[nodiscard]] bool algo_allowed_for_key(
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

[[nodiscard]] std::size_t align_up_256(std::size_t n) noexcept {
    return (n + std::size_t{255U}) & ~std::size_t{255U};
}

// Flat tiny tie-breaker (2 us) for 2-kernel COMPUTE_TYPE / OUTPUT_TYPE split-K plans:
// empirical cold-L2 GPU event timing already measures total (main + splitKreduce_kernel) runtime
// including partial-buffer memory traffic, so never add a linear workspace penalty that distorts
// Hopper 1x2-cluster split-K plan selection.
[[nodiscard]] float two_kernel_splitk_penalty_ms(const cublasLtMatmulAlgo_t& algo) noexcept {
    if (!algo_is_two_kernel_splitk(algo)) {
        return 0.0F;
    }
    constexpr float kTieBreakMs = 0.002F;
    return kTieBreakMs;
}

[[nodiscard]] int query_heuristics_filtered(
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

[[nodiscard]] int append_unique_heuristics(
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

void ensure_disk_cache_loaded_locked(Gh200PlanRegistry& reg) {
    if (reg.disk_loaded) {
        return;
    }
    reg.disk_loaded = true;
    const char* env_p = std::getenv("HYDRA_GH200_LT_CACHE");
    if (env_p == nullptr || env_p[0] == '\0') {
        return;
    }
    reg.disk_path = env_p;
    const std::filesystem::path lock_path(reg.disk_path + ".lock");
    if (lock_path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(lock_path.parent_path(), ec);
    }
    PosixFlockGuard flock_guard(lock_path.string(), LOCK_SH);
    std::ifstream ifs(reg.disk_path);
    if (!ifs.is_open()) {
        return;
    }
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty() || line[0] == '#') {
            continue;
        }
        std::istringstream iss(line);
        std::string ver;
        Gh200DeviceSig sig{};
        Gh200LtKey k{};
        if (!(iss >> ver >> sig.cublas_ver >> sig.cc_maj >> sig.cc_min >> sig.sm_count >> k.m >>
              k.n >> k.k >> k.lda >> k.ldb >> k.ldc >> k.op_a >> k.op_b >> k.type_c >> k.has_beta >>
              k.in_place_cd) ||
            ver != "v3") {
            continue;
        }
        cublasLtMatmulAlgo_t algo{};
        bool ok = true;
        for (int i = 0; i < 8; ++i) {
            unsigned long long w = 0ULL;
            if (!(iss >> std::hex >> w)) {
                ok = false;
                break;
            }
            algo.data[i] = static_cast<std::uint64_t>(w);
        }
        if (ok) {
            reg.disk_algos[make_disk_cache_key(sig, k)] = algo;
        }
    }
}

void persist_disk_cache_algo_locked(
    Gh200PlanRegistry& reg,
    const Gh200DeviceSig& sig,
    const Gh200LtKey& key,
    const cublasLtMatmulAlgo_t& algo
) {
    ensure_disk_cache_loaded_locked(reg);
    const std::string dkey = make_disk_cache_key(sig, key);
    reg.disk_algos[dkey] = algo;
    if (reg.disk_path.empty()) {
        return;
    }
    std::error_code ec;
    const std::filesystem::path p(reg.disk_path);
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path(), ec);
    }
    PosixFlockGuard flock_guard(reg.disk_path + ".lock", LOCK_EX);
    char hex_buf[256];
    const int n = std::snprintf(
        hex_buf,
        sizeof(hex_buf),
        "%s %016llx %016llx %016llx %016llx %016llx %016llx %016llx %016llx\n",
        dkey.c_str(),
        static_cast<unsigned long long>(algo.data[0]),
        static_cast<unsigned long long>(algo.data[1]),
        static_cast<unsigned long long>(algo.data[2]),
        static_cast<unsigned long long>(algo.data[3]),
        static_cast<unsigned long long>(algo.data[4]),
        static_cast<unsigned long long>(algo.data[5]),
        static_cast<unsigned long long>(algo.data[6]),
        static_cast<unsigned long long>(algo.data[7])
    );
    if (n <= 0 || static_cast<std::size_t>(n) >= sizeof(hex_buf)) {
        return;
    }
    const int fd = ::open(reg.disk_path.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
    if (fd < 0) {
        return;
    }
    const std::size_t total = static_cast<std::size_t>(n);
    std::size_t off = 0U;
    while (off < total) {
        const ssize_t w = ::write(fd, hex_buf + off, total - off);
        if (w < 0) {
            if (errno == EINTR) {
                continue;
            }
            break;
        }
        if (w == 0) {
            break;
        }
        off += static_cast<std::size_t>(w);
    }
    (void)::close(fd);
}

bool try_load_cached_algo(
    cublasLtHandle_t lt_handle,
    std::size_t lt_ws_bytes,
    const Gh200DeviceSig& sig,
    const Gh200LtKey& key,
    Gh200LtPlan& p
) {
    auto& reg = registry();
    cublasLtMatmulAlgo_t cand{};
    bool found = false;
    {
        std::lock_guard<std::mutex> lk(reg.mu);
        ensure_disk_cache_loaded_locked(reg);
        if (!reg.disk_algos.empty()) {
            const auto it = reg.disk_algos.find(make_disk_cache_key(sig, key));
            if (it != reg.disk_algos.end()) {
                cand = it->second;
                found = true;
            }
        }
    }
    if (!found) {
        return false;
    }
    if (!algo_allowed_for_key(cand, key.in_place_cd)) {
        return false;
    }
    cublasLtMatmulHeuristicResult_t chk{};
    const cublasStatus_t st = cublasLtMatmulAlgoCheck(
        lt_handle,
        p.op_desc,
        p.a_desc,
        p.b_desc,
        p.c_desc,
        p.c_desc,
        &cand,
        &chk
    );
    if (st == CUBLAS_STATUS_SUCCESS && chk.state == CUBLAS_STATUS_SUCCESS &&
        chk.workspaceSize <= lt_ws_bytes) {
        p.algo = cand;
        p.algo_ws_bytes = chk.workspaceSize;
        p.has_algo = true;
        p.autotuned = true;
        return true;
    }
    return false;
}

Gh200LtPlan build_heuristic_plan(
    cublasLtHandle_t lt_handle,
    std::size_t lt_ws_bytes,
    const Gh200LtKey& key,
    cublasOperation_t op_a,
    cublasOperation_t op_b,
    cudaDataType_t type_c
) {
    Gh200LtPlan p{};
    ck_blas(cublasLtMatmulDescCreate(&p.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F), "gh200 op");
    ck_blas(
        cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof(op_a)),
        "gh200 ta"
    );
    ck_blas(
        cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_b, sizeof(op_b)),
        "gh200 tb"
    );

    const std::uint64_t a_rows = static_cast<std::uint64_t>(op_a == CUBLAS_OP_N ? key.m : key.k);
    const std::uint64_t a_cols = static_cast<std::uint64_t>(op_a == CUBLAS_OP_N ? key.k : key.m);
    const std::uint64_t b_rows = static_cast<std::uint64_t>(op_b == CUBLAS_OP_N ? key.k : key.n);
    const std::uint64_t b_cols = static_cast<std::uint64_t>(op_b == CUBLAS_OP_N ? key.n : key.k);
    ck_blas(
        cublasLtMatrixLayoutCreate(&p.a_desc, CUDA_R_16BF, a_rows, a_cols, key.lda),
        "gh200 adesc"
    );
    ck_blas(
        cublasLtMatrixLayoutCreate(&p.b_desc, CUDA_R_16BF, b_rows, b_cols, key.ldb),
        "gh200 bdesc"
    );
    ck_blas(
        cublasLtMatrixLayoutCreate(
            &p.c_desc,
            type_c,
            static_cast<std::uint64_t>(key.m),
            static_cast<std::uint64_t>(key.n),
            key.ldc
        ),
        "gh200 cdesc"
    );

    constexpr int kHeurCands = 8;
    cublasLtMatmulHeuristicResult_t res[kHeurCands]{};
    // Query full cuBLASLt Hopper WGMMA heuristics (rejecting INPLACE) so warmup, ragged TC
    // shapes, and HYDRA3_DISABLE_LT_AUTOTUNE=1 pick native Hopper WGMMA kernels without
    // biasing dW toward non-WGMMA / 1x1 plans.
    const int returned =
        query_heuristics_filtered(lt_handle, p, lt_ws_bytes, kRedMaskAll, kHeurCands, res);
    for (int i = 0; i < returned; ++i) {
        if (res[i].state == CUBLAS_STATUS_SUCCESS && res[i].workspaceSize <= lt_ws_bytes &&
            algo_allowed_for_key(res[i].algo, key.in_place_cd)) {
            p.algo = res[i].algo;
            p.algo_ws_bytes = res[i].workspaceSize;
            p.has_algo = true;
            break;
        }
    }

    const std::size_t flops = std::size_t{2U} * static_cast<std::size_t>(key.m) *
        static_cast<std::size_t>(key.n) * static_cast<std::size_t>(key.k);
    const bool is_dw = (op_a == CUBLAS_OP_N && op_b == CUBLAS_OP_T);
    const bool is_fwd_or_dx = (op_b == CUBLAS_OP_N);
    const bool fixed_shape = is_dw
        ? (((key.m % 16) == 0) && (key.n > 0) && is_canonical_gh200_batch_dim(key.k))
        : (is_fwd_or_dx && ((key.m % 16) == 0) && ((key.k % 16) == 0) &&
           is_canonical_gh200_batch_dim(key.n));
    const std::size_t min_flops = is_dw ? (std::size_t{16U} << 20U) : (std::size_t{64U} << 20U);
    const std::size_t a_bytes = static_cast<std::size_t>(key.lda) * a_cols * std::size_t{2U};
    const std::size_t b_bytes = static_cast<std::size_t>(key.ldb) * b_cols * std::size_t{2U};
    const std::size_t c_elem = (type_c == CUDA_R_32F) ? std::size_t{4U} : std::size_t{2U};
    const std::size_t c_bytes =
        static_cast<std::size_t>(key.ldc) * static_cast<std::size_t>(key.n) * c_elem;
    p.eligible = fixed_shape && (flops >= min_flops) &&
        ((a_bytes + b_bytes + c_bytes) <= (std::size_t{1024U} << 20U));
    if (p.eligible) {
        if (lt_autotune_disabled()) {
            p.autotuned = true;
        } else {
            const Gh200DeviceSig sig = query_dev_sig(key.dev);
            (void)try_load_cached_algo(lt_handle, lt_ws_bytes, sig, key, p);
        }
    }
    return p;
}

bool autotune_plan_algo(
    cublasLtHandle_t lt_handle,
    void* lt_ws,
    std::size_t lt_ws_bytes,
    const Gh200LtKey& key,
    cublasOperation_t op_a,
    cublasOperation_t op_b,
    cudaDataType_t type_c,
    float beta,
    cudaStream_t stream,
    Gh200LtPlan& p
) {
    if (lt_autotune_disabled()) {
        p.autotuned = true;
        return true;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return false;
    }
    p.autotuned = true;

    const bool is_dw = (op_a == CUBLAS_OP_N && op_b == CUBLAS_OP_T);
    const Gh200DeviceSig sig = query_dev_sig(key.dev);
    if (try_load_cached_algo(lt_handle, lt_ws_bytes, sig, key, p)) {
        return true;
    }

    // Multi-query Hopper WGMMA candidate discovery (up to 128 deduplicated candidates):
    //   1) Full MASK=0x7 FIRST (guarantees native Hopper WGMMA 2x1/1x2 cluster & split-K plans
    //      like w_qgkv 128x160_2x1 and dW splitK_NTT are never truncated from the pool)
    //   2) Single-kernel NONE w/ workspace (discovers extra Stream-K / persistent WGMMA plans)
    //   3) Zero-workspace NONE (discovers fine-tile Hopper WGMMA hidden behind workspace plans)
    constexpr int kMaxPool = 128;
    cublasLtMatmulHeuristicResult_t pool[kMaxPool]{};
    int pool_n = 0;
    {
        constexpr int kQ1Max = 64;
        cublasLtMatmulHeuristicResult_t tmp[kQ1Max]{};
        const int n1 =
            query_heuristics_filtered(lt_handle, p, lt_ws_bytes, kRedMaskAll, kQ1Max, tmp);
        pool_n =
            append_unique_heuristics(pool, pool_n, kMaxPool, tmp, n1, lt_ws_bytes, key.in_place_cd);
        const int n2 = query_heuristics_filtered(lt_handle, p, lt_ws_bytes, kRedNone, 32, tmp);
        pool_n =
            append_unique_heuristics(pool, pool_n, kMaxPool, tmp, n2, lt_ws_bytes, key.in_place_cd);
        const int n3 = query_heuristics_filtered(lt_handle, p, 0U, kRedNone, 24, tmp);
        pool_n =
            append_unique_heuristics(pool, pool_n, kMaxPool, tmp, n3, lt_ws_bytes, key.in_place_cd);
    }
    if (pool_n <= 0) {
        return true;
    }

    const std::uint64_t a_cols = static_cast<std::uint64_t>(op_a == CUBLAS_OP_N ? key.k : key.m);
    const std::uint64_t b_cols = static_cast<std::uint64_t>(op_b == CUBLAS_OP_N ? key.n : key.k);
    const std::size_t a_bytes = static_cast<std::size_t>(key.lda) * a_cols * std::size_t{2U};
    const std::size_t b_bytes = static_cast<std::size_t>(key.ldb) * b_cols * std::size_t{2U};
    const std::size_t c_elem = (type_c == CUDA_R_32F) ? std::size_t{4U} : std::size_t{2U};
    const std::size_t c_bytes =
        static_cast<std::size_t>(key.ldc) * static_cast<std::size_t>(key.n) * c_elem;
    const bool distinct_cd = (key.in_place_cd == 0) && (beta != 0.0F);
    const std::size_t b_off = align_up_256(a_bytes);
    const std::size_t c_off = align_up_256(b_off + b_bytes);
    const std::size_t d_off = distinct_cd ? align_up_256(c_off + c_bytes) : c_off;
    const std::size_t total_bytes = d_off + c_bytes;

    ScopedDeviceBuf d_buf{stream};
    if (!d_buf.alloc(total_bytes)) {
        return true;
    }
    // 64 MiB L2-eviction scrub buffer (>50 MB GH200 L2) so candidates are scored on true cold L2.
    constexpr std::size_t kScrubBytes = std::size_t{64U} << 20U;
    constexpr std::size_t kScrubU4 = kScrubBytes / sizeof(uint4);
    ScopedDeviceBuf d_scrub{stream};
    if (d_scrub.alloc(kScrubBytes)) {
        (void)cudaMemsetAsync(d_scrub.ptr, 0x5A, kScrubBytes, stream);
    }

    (void)cudaMemsetAsync(d_buf.ptr, 0x3C, c_off, stream);
    (void)cudaMemsetAsync(
        static_cast<std::uint8_t*>(d_buf.ptr) + c_off,
        0,
        total_bytes - c_off,
        stream
    );
    auto* base = static_cast<std::uint8_t*>(d_buf.ptr);
    const void* ta = base;
    const void* tb = base + b_off;
    const void* tc_in = base + c_off;
    void* td_out = base + d_off;

    ScopedCudaEvent e0{};
    ScopedCudaEvent e1{};
    if (!e0.create() || !e1.create()) {
        return true;
    }

    const unsigned int scrub_blocks = static_cast<unsigned int>(std::max(1, sig.sm_count) * 8);
    const float alpha = 1.0F;
    std::uint32_t salt_seq = 1U;

    auto time_cand = [&](const cublasLtMatmulAlgo_t& cand,
                         std::size_t cand_ws,
                         int warm_iters,
                         int timed_iters,
                         float& out_score_ms) -> bool {
        if (cand_ws > lt_ws_bytes || !algo_allowed_for_key(cand, key.in_place_cd)) {
            return false;
        }
        for (int w = 0; w < warm_iters; ++w) {
            if (cublasLtMatmul(
                    lt_handle,
                    p.op_desc,
                    &alpha,
                    ta,
                    p.a_desc,
                    tb,
                    p.b_desc,
                    &beta,
                    tc_in,
                    p.c_desc,
                    td_out,
                    p.c_desc,
                    &cand,
                    lt_ws,
                    lt_ws_bytes,
                    stream
                ) != CUBLAS_STATUS_SUCCESS) {
                (void)cudaStreamSynchronize(stream);
                (void)cudaGetLastError();
                return false;
            }
        }
        (void)cudaStreamSynchronize(stream);
        constexpr int kMaxTimed = 5;
        const int n_it = (timed_iters < kMaxTimed) ? timed_iters : kMaxTimed;
        float samples[kMaxTimed]{};
        for (int it = 0; it < n_it; ++it) {
            if (d_scrub.ptr != nullptr) {
                v72_gh200_l2_scrub_kernel<<<scrub_blocks, 256U, 0U, stream>>>(
                    static_cast<uint4*>(d_scrub.ptr),
                    kScrubU4,
                    salt_seq++
                );
                if (cudaGetLastError() != cudaSuccess) {
                    return false;
                }
            }
            if (cudaEventRecord(e0.ev, stream) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
            if (cublasLtMatmul(
                    lt_handle,
                    p.op_desc,
                    &alpha,
                    ta,
                    p.a_desc,
                    tb,
                    p.b_desc,
                    &beta,
                    tc_in,
                    p.c_desc,
                    td_out,
                    p.c_desc,
                    &cand,
                    lt_ws,
                    lt_ws_bytes,
                    stream
                ) != CUBLAS_STATUS_SUCCESS) {
                (void)cudaStreamSynchronize(stream);
                (void)cudaGetLastError();
                return false;
            }
            if (cudaEventRecord(e1.ev, stream) != cudaSuccess ||
                cudaEventSynchronize(e1.ev) != cudaSuccess ||
                cudaEventElapsedTime(&samples[it], e0.ev, e1.ev) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
        }
        for (int i = 1; i < n_it; ++i) {
            const float key_v = samples[i];
            int j = i - 1;
            while (j >= 0 && samples[j] > key_v) {
                samples[j + 1] = samples[j];
                --j;
            }
            samples[j + 1] = key_v;
        }
        out_score_ms = samples[n_it / 2] + two_kernel_splitk_penalty_ms(cand);
        return true;
    };

    auto check_cand = [&](const cublasLtMatmulAlgo_t& cand,
                          cublasLtMatmulHeuristicResult_t& chk) noexcept -> bool {
        return cublasLtMatmulAlgoCheck(
                   lt_handle,
                   p.op_desc,
                   p.a_desc,
                   p.b_desc,
                   p.c_desc,
                   p.c_desc,
                   &cand,
                   &chk
               ) == CUBLAS_STATUS_SUCCESS &&
            chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= lt_ws_bytes &&
            algo_allowed_for_key(cand, key.in_place_cd);
    };

    struct RankedCand {
        cublasLtMatmulAlgo_t algo{};
        std::size_t ws_bytes = 0U;
        float score_ms = 1.0e30F;
    };

    constexpr int kTopK = 8;
    RankedCand top[kTopK]{};
    int top_n = 0;

    auto record_top = [&](const cublasLtMatmulAlgo_t& cand, std::size_t cand_ws, float score_ms) {
        for (int i = 0; i < top_n; ++i) {
            if (top[i].ws_bytes == cand_ws &&
                std::memcmp(&top[i].algo, &cand, sizeof(cublasLtMatmulAlgo_t)) == 0) {
                if (score_ms < top[i].score_ms) {
                    top[i].score_ms = score_ms;
                }
                while (i > 0 && top[i].score_ms < top[i - 1].score_ms) {
                    std::swap(top[i], top[i - 1]);
                    --i;
                }
                return;
            }
        }
        if (top_n < kTopK) {
            top[top_n++] = RankedCand{cand, cand_ws, score_ms};
            int i = top_n - 1;
            while (i > 0 && top[i].score_ms < top[i - 1].score_ms) {
                std::swap(top[i], top[i - 1]);
                --i;
            }
        } else if (score_ms < top[kTopK - 1].score_ms) {
            top[kTopK - 1] = RankedCand{cand, cand_ws, score_ms};
            int i = kTopK - 1;
            while (i > 0 && top[i].score_ms < top[i - 1].score_ms) {
                std::swap(top[i], top[i - 1]);
                --i;
            }
        }
    };

    // Stage 1: Cold-L2 3-iter screen over all deduplicated heuristic candidates.
    for (int i = 0; i < pool_n; ++i) {
        float sc = 1.0e30F;
        if (time_cand(pool[i].algo, pool[i].workspaceSize, 1, 3, sc)) {
            record_top(pool[i].algo, pool[i].workspaceSize, sc);
        }
    }
    if (top_n <= 0) {
        return true;
    }

    // Stage 2: Tall-K FP32 dW single-kernel NONE (sk=1) + COMPUTE_TYPE split-K sweep on top bases.
    const bool tall_k_dw =
        is_dw && type_c == CUDA_R_32F && key.k >= 4096 && key.m <= 2048 && key.n <= 2048;
    if (tall_k_dw) {
        cublasLtMatmulAlgo_t sk_bases[4]{};
        int n_sk_bases = 0;
        for (int i = 0; i < top_n && n_sk_bases < 4; ++i) {
            std::int32_t sk_sup = 0;
            if (get_algo_cap(top[i].algo, CUBLASLT_ALGO_CAP_SPLITK_SUPPORT, sk_sup) &&
                sk_sup != 0) {
                sk_bases[n_sk_bases++] = top[i].algo;
            }
        }
        constexpr std::int32_t kSplitKGrid[] = {2, 4, 6, 8, 12, 16, 24, 32};
        for (int bi = 0; bi < n_sk_bases; ++bi) {
            const cublasLtMatmulAlgo_t& base_algo = sk_bases[bi];
            std::int32_t base_sk = 1;
            (void)get_algo_cfg(base_algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, base_sk);
            const std::uint32_t base_red = algo_reduction_scheme(base_algo);
            if (base_sk > 1 || base_red != kRedNone) {
                cublasLtMatmulAlgo_t cand = base_algo;
                cublasLtMatmulHeuristicResult_t chk{};
                if (set_algo_cfg(cand, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, std::int32_t{1}) &&
                    set_algo_cfg(cand, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, kRedNone) &&
                    check_cand(cand, chk)) {
                    float sc = 1.0e30F;
                    if (time_cand(cand, chk.workspaceSize, 1, 3, sc)) {
                        record_top(cand, chk.workspaceSize, sc);
                    }
                }
            }
            std::uint32_t rmask = 0U;
            if (get_algo_cap(base_algo, CUBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK, rmask) &&
                (rmask & (kRedComputeType | kRedOutputType)) != 0U) {
                const std::uint32_t sk_red =
                    ((rmask & kRedComputeType) != 0U) ? kRedComputeType : kRedOutputType;
                for (const std::int32_t sk : kSplitKGrid) {
                    if (sk == base_sk && base_red == sk_red) {
                        continue;
                    }
                    cublasLtMatmulAlgo_t cand = base_algo;
                    cublasLtMatmulHeuristicResult_t chk{};
                    if (set_algo_cfg(cand, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, sk) &&
                        set_algo_cfg(cand, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, sk_red) &&
                        check_cand(cand, chk)) {
                        float sc = 1.0e30F;
                        if (time_cand(cand, chk.workspaceSize, 1, 3, sc)) {
                            record_top(cand, chk.workspaceSize, sc);
                        }
                    }
                }
            }
        }
    }

    // Stage 3: Hopper TMA cluster-shape sweep on top 4 finalists + CTA-swizzle probe on leader.
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    {
        constexpr std::uint16_t kClusters[] = {
            static_cast<std::uint16_t>(CUBLASLT_CLUSTER_SHAPE_1x1x1),
            static_cast<std::uint16_t>(CUBLASLT_CLUSTER_SHAPE_2x1x1),
            static_cast<std::uint16_t>(CUBLASLT_CLUSTER_SHAPE_1x2x1),
            static_cast<std::uint16_t>(CUBLASLT_CLUSTER_SHAPE_2x2x1),
            static_cast<std::uint16_t>(CUBLASLT_CLUSTER_SHAPE_4x1x1),
            static_cast<std::uint16_t>(CUBLASLT_CLUSTER_SHAPE_1x4x1),
            static_cast<std::uint16_t>(CUBLASLT_CLUSTER_SHAPE_2x4x1),
            static_cast<std::uint16_t>(CUBLASLT_CLUSTER_SHAPE_4x2x1),
        };
        cublasLtMatmulAlgo_t cl_bases[4]{};
        const int n_cl_bases = (top_n < 4) ? top_n : 4;
        for (int bi = 0; bi < n_cl_bases; ++bi) {
            cl_bases[bi] = top[bi].algo;
        }
        for (int bi = 0; bi < n_cl_bases; ++bi) {
            std::uint16_t orig_cl = 0U;
            (void)get_algo_cfg(cl_bases[bi], CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, orig_cl);
            for (const std::uint16_t cs : kClusters) {
                if (cs == orig_cl) {
                    continue;
                }
                cublasLtMatmulAlgo_t cand = cl_bases[bi];
                cublasLtMatmulHeuristicResult_t chk{};
                if (set_algo_cfg(cand, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, cs) &&
                    check_cand(cand, chk)) {
                    float sc = 1.0e30F;
                    if (time_cand(cand, chk.workspaceSize, 1, 3, sc)) {
                        record_top(cand, chk.workspaceSize, sc);
                    }
                }
            }
        }
    }
#endif
    // Probe supported TMA pipeline stage counts on narrow-K Fwd/dX (e.g. W=256/F=512 K=256..512)
    // where shorter 3-4 stage pipelines can eliminate prologue/epilogue bubbles over default 5-7.
    if (!is_dw && key.k <= 1024) {
        cublasLtMatmulAlgo_t st_bases[2]{};
        const int n_st_bases = (top_n < 2) ? top_n : 2;
        for (int bi = 0; bi < n_st_bases; ++bi) {
            st_bases[bi] = top[bi].algo;
        }
        for (int bi = 0; bi < n_st_bases; ++bi) {
            std::size_t need_bytes = 0U;
            if (cublasLtMatmulAlgoCapGetAttribute(
                    &st_bases[bi],
                    CUBLASLT_ALGO_CAP_STAGES_IDS,
                    nullptr,
                    0U,
                    &need_bytes
                ) != CUBLAS_STATUS_SUCCESS ||
                need_bytes == 0U || (need_bytes % sizeof(std::uint32_t)) != 0U) {
                continue;
            }
            constexpr std::size_t kMaxStagesCap = 32U;
            if (need_bytes > kMaxStagesCap * sizeof(std::uint32_t)) {
                continue;
            }
            std::uint32_t stage_ids[kMaxStagesCap]{};
            std::size_t written = 0U;
            if (cublasLtMatmulAlgoCapGetAttribute(
                    &st_bases[bi],
                    CUBLASLT_ALGO_CAP_STAGES_IDS,
                    stage_ids,
                    need_bytes,
                    &written
                ) != CUBLAS_STATUS_SUCCESS) {
                continue;
            }
            const std::size_t n_stages = written / sizeof(std::uint32_t);
            std::uint32_t orig_st = 0U;
            (void)get_algo_cfg(st_bases[bi], CUBLASLT_ALGO_CONFIG_STAGES_ID, orig_st);
            int tried = 0;
            for (std::size_t si = 0U; si < n_stages && tried < 6; ++si) {
                if (stage_ids[si] == orig_st ||
                    stage_ids[si] == static_cast<std::uint32_t>(CUBLASLT_MATMUL_STAGES_UNDEFINED)) {
                    continue;
                }
                cublasLtMatmulAlgo_t cand = st_bases[bi];
                cublasLtMatmulHeuristicResult_t chk{};
                if (set_algo_cfg(cand, CUBLASLT_ALGO_CONFIG_STAGES_ID, stage_ids[si]) &&
                    check_cand(cand, chk)) {
                    ++tried;
                    float sc = 1.0e30F;
                    if (time_cand(cand, chk.workspaceSize, 1, 3, sc)) {
                        record_top(cand, chk.workspaceSize, sc);
                    }
                }
            }
        }
    }
    {
        cublasLtMatmulAlgo_t sw_bases[2]{};
        const int n_sw_bases = (top_n < 2) ? top_n : 2;
        for (int bi = 0; bi < n_sw_bases; ++bi) {
            sw_bases[bi] = top[bi].algo;
        }
        for (int bi = 0; bi < n_sw_bases; ++bi) {
            std::uint32_t swiz_sup = 0U;
            if (get_algo_cap(sw_bases[bi], CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT, swiz_sup) &&
                swiz_sup != 0U) {
                std::uint32_t orig_swiz = 0U;
                (void)get_algo_cfg(sw_bases[bi], CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, orig_swiz);
                const std::uint32_t flipped = (orig_swiz == 0U) ? 1U : 0U;
                cublasLtMatmulAlgo_t cand = sw_bases[bi];
                cublasLtMatmulHeuristicResult_t chk{};
                if (set_algo_cfg(cand, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, flipped) &&
                    check_cand(cand, chk)) {
                    float sc = 1.0e30F;
                    if (time_cand(cand, chk.workspaceSize, 1, 3, sc)) {
                        record_top(cand, chk.workspaceSize, sc);
                    }
                }
            }
        }
    }

    // Stage 4: Final low-variance 5-iter cold-L2 re-score across top finalists.
    float best_ms = 1.0e30F;
    bool found_winner = false;
    for (int i = 0; i < top_n; ++i) {
        float sc = 1.0e30F;
        if (time_cand(top[i].algo, top[i].ws_bytes, 2, 5, sc) && sc < best_ms) {
            best_ms = sc;
            p.algo = top[i].algo;
            p.algo_ws_bytes = top[i].ws_bytes;
            p.has_algo = true;
            found_winner = true;
        }
    }
    if (found_winner) {
        auto& reg = registry();
        std::lock_guard<std::mutex> lk(reg.mu);
        persist_disk_cache_algo_locked(reg, sig, key, p.algo);
    }
    return true;
}

}  // namespace

void lt_gemm_bf16_gh200(
    const V72ModelWorkspace& ws,
    cublasOperation_t op_a,
    cublasOperation_t op_b,
    int m,
    int n,
    int k,
    const void* a,
    int lda,
    const void* b,
    int ldb,
    const void* c_in,
    void* d_out,
    int ldc,
    cudaDataType_t type_c,
    float beta,
    cudaStream_t stream
) {
    // Isolate secondary stream_dw onto its own cuBLASLt handle + workspace so concurrent
    // dW || dX GEMMs on GH200 never race on ws.cublas_ws.
    const bool use_dw_ctx =
        (ws.gh200_exec.stream_dw != nullptr && stream == ws.gh200_exec.stream_dw &&
         ws.gh200_exec.dw_cublas_lt != nullptr && ws.gh200_exec.dw_cublas_ws != nullptr);
    const cublasLtHandle_t lt_handle = use_dw_ctx ? ws.gh200_exec.dw_cublas_lt : ws.cublas_lt;
    void* const lt_ws = use_dw_ctx ? ws.gh200_exec.dw_cublas_ws : ws.cublas_ws;
    const std::size_t lt_ws_bytes =
        use_dw_ctx ? ws.gh200_exec.dw_cublas_ws_bytes : ws.cublas_ws_bytes;

    // Always query current CUDA device (~15ns TLS read) so single-thread multi-GPU DDP loops
    // across 4x GH200 ranks never alias another rank's device key.
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        dev = 0;
    }
    const int in_place_cd = (c_in == nullptr || c_in == d_out) ? 1 : 0;
    const Gh200LtKey key{
        m,
        n,
        k,
        lda,
        ldb,
        ldc,
        static_cast<int>(op_a),
        static_cast<int>(op_b),
        type_c == CUDA_R_32F ? 1 : 0,
        beta != 0.0F ? 1 : 0,
        in_place_cd,
        dev
    };

    // Fast lock-free thread-local cache stores ONLY settled plans (!eligible || autotuned).
    // Unsettled plans track `calls` in process-global `reg.plans[key]` so ephemeral DDP
    // `run_ranks()` threads advance warmup monotonically and deduplicate cold autotuning.
    thread_local std::unordered_map<Gh200LtKey, Gh200LtPlan, Gh200LtKeyHash> tl_cache;
    Gh200LtPlan plan{};
    const auto tl_it = tl_cache.find(key);
    if (tl_it != tl_cache.end()) {
        plan = tl_it->second;
    } else {
        auto& reg = registry();
        bool need_autotune = false;
        std::string dkey;
        {
            std::unique_lock<std::mutex> lk(reg.mu);
            auto it = reg.plans.find(key);
            if (it == reg.plans.end()) {
                lk.unlock();
                Gh200LtPlan built =
                    build_heuristic_plan(lt_handle, lt_ws_bytes, key, op_a, op_b, type_c);
                lk.lock();
                const auto [ins_it, inserted] = reg.plans.emplace(key, built);
                if (!inserted) {
                    (void)cublasLtMatrixLayoutDestroy(built.c_desc);
                    (void)cublasLtMatrixLayoutDestroy(built.b_desc);
                    (void)cublasLtMatrixLayoutDestroy(built.a_desc);
                    (void)cublasLtMatmulDescDestroy(built.op_desc);
                }
                it = ins_it;
            }
            if (!it->second.eligible || it->second.autotuned) {
                plan = it->second;
                lk.unlock();
                tl_cache.emplace(key, plan);
            } else if (lt_autotune_disabled()) {
                it->second.autotuned = true;
                plan = it->second;
                lk.unlock();
                tl_cache.emplace(key, plan);
            } else {
                const Gh200DeviceSig sig = query_dev_sig(key.dev);
                dkey = make_disk_cache_key(sig, key);
                ensure_disk_cache_loaded_locked(reg);
                if (reg.disk_algos.find(dkey) != reg.disk_algos.end()) {
                    plan = it->second;
                    lk.unlock();
                    if (try_load_cached_algo(lt_handle, lt_ws_bytes, sig, key, plan)) {
                        lk.lock();
                        auto uit = reg.plans.find(key);
                        if (uit != reg.plans.end()) {
                            uit->second.algo = plan.algo;
                            uit->second.algo_ws_bytes = plan.algo_ws_bytes;
                            uit->second.has_algo = plan.has_algo;
                            uit->second.autotuned = true;
                        }
                        lk.unlock();
                        tl_cache.emplace(key, plan);
                    } else {
                        lk.lock();
                        reg.disk_algos.erase(dkey);
                        lk.unlock();
                    }
                } else {
                    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
                    const bool capturing =
                        (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
                         cap != cudaStreamCaptureStatusNone);
                    if (!capturing) {
                        if (it->second.calls < 12) {
                            ++it->second.calls;
                        }
                        if (it->second.calls >= 12) {
                            reg.cv.wait(lk, [&] {
                                return reg.inflight_dkeys.find(dkey) == reg.inflight_dkeys.end();
                            });
                            it = reg.plans.find(key);
                            if (it != reg.plans.end() && it->second.autotuned) {
                                plan = it->second;
                                lk.unlock();
                                tl_cache.emplace(key, plan);
                            } else if (reg.disk_algos.find(dkey) != reg.disk_algos.end()) {
                                plan = it->second;
                                lk.unlock();
                                if (try_load_cached_algo(lt_handle, lt_ws_bytes, sig, key, plan)) {
                                    lk.lock();
                                    auto uit = reg.plans.find(key);
                                    if (uit != reg.plans.end()) {
                                        uit->second.algo = plan.algo;
                                        uit->second.algo_ws_bytes = plan.algo_ws_bytes;
                                        uit->second.has_algo = plan.has_algo;
                                        uit->second.autotuned = true;
                                    }
                                    lk.unlock();
                                    tl_cache.emplace(key, plan);
                                }
                            } else {
                                reg.inflight_dkeys.insert(dkey);
                                plan = it->second;
                                need_autotune = true;
                            }
                        } else {
                            plan = it->second;
                        }
                    } else {
                        plan = it->second;
                    }
                }
            }
        }
        if (need_autotune) {
            struct InflightGuard {
                Gh200PlanRegistry& r;
                const std::string& dk;

                ~InflightGuard() noexcept {
                    {
                        std::lock_guard<std::mutex> lk(r.mu);
                        r.inflight_dkeys.erase(dk);
                    }
                    r.cv.notify_all();
                }
            } inflight_guard{reg, dkey};

            // Drain companion stream_dw / active_stream before cold autotune so dX timing never
            // races live dW GEMMs (or vice versa).
            auto sync_if_not_capturing = [](cudaStream_t s) noexcept {
                if (s == nullptr) {
                    return;
                }
                cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(s, &cs) == cudaSuccess &&
                    cs == cudaStreamCaptureStatusNone) {
                    (void)cudaStreamSynchronize(s);
                }
            };
            sync_if_not_capturing(stream);
            if (ws.gh200_exec.stream_dw != nullptr && ws.gh200_exec.stream_dw != stream) {
                sync_if_not_capturing(ws.gh200_exec.stream_dw);
            }
            if (ws.active_stream != nullptr && ws.active_stream != stream &&
                ws.active_stream != ws.gh200_exec.stream_dw) {
                sync_if_not_capturing(ws.active_stream);
            }

            if (autotune_plan_algo(
                    lt_handle,
                    lt_ws,
                    lt_ws_bytes,
                    key,
                    op_a,
                    op_b,
                    type_c,
                    beta,
                    stream,
                    plan
                )) {
                {
                    std::lock_guard<std::mutex> lk(reg.mu);
                    auto it = reg.plans.find(key);
                    if (it != reg.plans.end()) {
                        it->second.algo = plan.algo;
                        it->second.algo_ws_bytes = plan.algo_ws_bytes;
                        it->second.has_algo = plan.has_algo;
                        it->second.autotuned = true;
                    }
                }
                tl_cache.emplace(key, plan);
            }
        }
    }

    const float alpha = 1.0F;
    const void* c_ptr = (c_in != nullptr) ? c_in : d_out;
    // ARCH-U1: validate cached algo workspace & in-place/out-of-place eligibility before launch.
    const cublasLtMatmulAlgo_t* algo_ptr = (plan.has_algo && plan.algo_ws_bytes <= lt_ws_bytes &&
                                            algo_allowed_for_key(plan.algo, key.in_place_cd))
        ? &plan.algo
        : nullptr;
    const cublasStatus_t mst = cublasLtMatmul(
        lt_handle,
        plan.op_desc,
        &alpha,
        a,
        plan.a_desc,
        b,
        plan.b_desc,
        &beta,
        c_ptr,
        plan.c_desc,
        d_out,
        plan.c_desc,
        algo_ptr,
        lt_ws,
        lt_ws_bytes,
        stream
    );
    ck_blas(mst, "v72 gh200 lt_gemm_bf16");
}

}  // namespace hydra3::v72::gh200
