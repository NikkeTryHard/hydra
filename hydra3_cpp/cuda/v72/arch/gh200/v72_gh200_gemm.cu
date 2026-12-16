#include <cublasLt.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>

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

// Canonical fixed batch/token dimensions for Hydra3 v7.2 on GH200:
//   - Backbone chunks: B_chunk * 39 for B_chunk in {64, 128, 256, 512, 1024, 2048} (mult of 2496)
//   - Tile projections: B * 34 for B in {256, 512, 1024, 2048} (mult of 8704)
//   - Fixed power-of-two critic/seat/glob batch dims in [512, 8192]
// Variable ragged candidate shapes (sc_mid) use cuBLASLt heuristic #0 immediately so dynamic TC
// buckets never trigger cudaMalloc + l2_scrub + EventSync stalls mid-training.
[[nodiscard]] bool is_canonical_gh200_batch_dim(int d) noexcept {
    constexpr int kBackboneTokUnit = 64 * 39;  // 2496
    constexpr int kTileTokUnit = 256 * 34;  // 8704
    if (d <= 0) {
        return false;
    }
    if ((d % kBackboneTokUnit) == 0 || (d % kTileTokUnit) == 0) {
        return true;
    }
    return d >= 512 && d <= 8192 && (d & (d - 1)) == 0;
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
    int dev;

    bool operator==(const Gh200LtKey& o) const noexcept {
        return m == o.m && n == o.n && k == o.k && lda == o.lda && ldb == o.ldb && ldc == o.ldc &&
            op_a == o.op_a && op_b == o.op_b && type_c == o.type_c && has_beta == o.has_beta &&
            dev == o.dev;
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
            (x.op_a << 8) | (x.op_b << 6) | (x.type_c << 4) | (x.has_beta << 3) | x.dev
        );
        return h;
    }
};

std::string make_disk_cache_key(const Gh200DeviceSig& sig, const Gh200LtKey& key) {
    char buf[192];
    (void)std::snprintf(
        buf,
        sizeof(buf),
        "v1 %zu %d %d %d %d %d %d %d %d %d %d %d %d %d",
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
        key.has_beta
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
    std::unordered_map<Gh200LtKey, Gh200LtPlan, Gh200LtKeyHash> plans;
    bool disk_loaded = false;
    std::string disk_path;
    std::unordered_map<std::string, cublasLtMatmulAlgo_t> disk_algos;
};

Gh200PlanRegistry& registry() {
    // Intentionally immortal to avoid CUDA teardown order issues at process exit.
    static auto* reg = new Gh200PlanRegistry();
    return *reg;
}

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
              k.n >> k.k >> k.lda >> k.ldb >> k.ldc >> k.op_a >> k.op_b >> k.type_c >>
              k.has_beta) ||
            ver != "v1") {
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
    if (reg.disk_path.empty()) {
        return;
    }
    const std::string dkey = make_disk_cache_key(sig, key);
    reg.disk_algos[dkey] = algo;
    std::error_code ec;
    const std::filesystem::path p(reg.disk_path);
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path(), ec);
    }
    std::ofstream ofs(reg.disk_path, std::ios::app);
    if (!ofs.is_open()) {
        return;
    }
    char hex_buf[256];
    (void)std::snprintf(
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
    ofs << hex_buf;
    ofs.flush();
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

    cublasLtMatmulPreference_t pref = nullptr;
    ck_blas(cublasLtMatmulPreferenceCreate(&pref), "gh200 pref");
    ck_blas(
        cublasLtMatmulPreferenceSetAttribute(
            pref,
            CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
            &lt_ws_bytes,
            sizeof(lt_ws_bytes)
        ),
        "gh200 pref ws"
    );
    cublasLtMatmulHeuristicResult_t res{};
    int returned = 0;
    const cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(
        lt_handle,
        p.op_desc,
        p.a_desc,
        p.b_desc,
        p.c_desc,
        p.c_desc,
        pref,
        1,
        &res,
        &returned
    );
    (void)cublasLtMatmulPreferenceDestroy(pref);
    if (hst == CUBLAS_STATUS_SUCCESS && returned > 0 && res.state == CUBLAS_STATUS_SUCCESS &&
        res.workspaceSize <= lt_ws_bytes) {
        p.algo = res.algo;
        p.algo_ws_bytes = res.workspaceSize;
        p.has_algo = true;
    }

    const std::size_t flops = std::size_t{2U} * static_cast<std::size_t>(key.m) *
        static_cast<std::size_t>(key.n) * static_cast<std::size_t>(key.k);
    const bool is_dw = (op_a == CUBLAS_OP_N && op_b == CUBLAS_OP_T);
    const bool is_fwd_or_dx = (op_b == CUBLAS_OP_N);
    const bool fixed_shape = is_dw
        ? (((key.m % 16) == 0) && ((key.n % 16) == 0) && is_canonical_gh200_batch_dim(key.k))
        : (is_fwd_or_dx && ((key.m % 16) == 0) && ((key.k % 16) == 0) &&
           is_canonical_gh200_batch_dim(key.n));
    const std::size_t a_bytes = static_cast<std::size_t>(key.lda) * a_cols * std::size_t{2U};
    const std::size_t b_bytes = static_cast<std::size_t>(key.ldb) * b_cols * std::size_t{2U};
    const std::size_t c_elem = (type_c == CUDA_R_32F) ? std::size_t{4U} : std::size_t{2U};
    const std::size_t c_bytes =
        static_cast<std::size_t>(key.ldc) * static_cast<std::size_t>(key.n) * c_elem;
    p.eligible = fixed_shape && (flops >= (std::size_t{64U} << 20U)) &&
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

    const Gh200DeviceSig sig = query_dev_sig(key.dev);
    if (try_load_cached_algo(lt_handle, lt_ws_bytes, sig, key, p)) {
        return true;
    }

    cublasLtMatmulPreference_t pref = nullptr;
    if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) {
        return true;
    }
    (void)cublasLtMatmulPreferenceSetAttribute(
        pref,
        CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
        &lt_ws_bytes,
        sizeof(lt_ws_bytes)
    );
    // Evaluate up to 32 Hopper WGMMA heuristic candidates (cluster shapes, persistent tiles, split-K).
    constexpr int kMaxCands = 32;
    cublasLtMatmulHeuristicResult_t res[kMaxCands]{};
    int returned = 0;
    const cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(
        lt_handle,
        p.op_desc,
        p.a_desc,
        p.b_desc,
        p.c_desc,
        p.c_desc,
        pref,
        kMaxCands,
        res,
        &returned
    );
    (void)cublasLtMatmulPreferenceDestroy(pref);
    if (hst != CUBLAS_STATUS_SUCCESS || returned <= 1) {
        return true;
    }

    const std::uint64_t a_cols = static_cast<std::uint64_t>(op_a == CUBLAS_OP_N ? key.k : key.m);
    const std::uint64_t b_cols = static_cast<std::uint64_t>(op_b == CUBLAS_OP_N ? key.n : key.k);
    const std::size_t a_bytes = static_cast<std::size_t>(key.lda) * a_cols * std::size_t{2U};
    const std::size_t b_bytes = static_cast<std::size_t>(key.ldb) * b_cols * std::size_t{2U};
    const std::size_t c_elem = (type_c == CUDA_R_32F) ? std::size_t{4U} : std::size_t{2U};
    const std::size_t c_bytes =
        static_cast<std::size_t>(key.ldc) * static_cast<std::size_t>(key.n) * c_elem;
    const std::size_t total_bytes = a_bytes + b_bytes + c_bytes;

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

    (void)cudaMemsetAsync(d_buf.ptr, 0x3C, a_bytes + b_bytes, stream);
    (void)cudaMemsetAsync(
        static_cast<std::uint8_t*>(d_buf.ptr) + a_bytes + b_bytes,
        0,
        c_bytes,
        stream
    );
    auto* base = static_cast<std::uint8_t*>(d_buf.ptr);
    const void* ta = base;
    const void* tb = base + a_bytes;
    void* tc = base + a_bytes + b_bytes;

    ScopedCudaEvent e0{};
    ScopedCudaEvent e1{};
    if (!e0.create() || !e1.create()) {
        return true;
    }

    const unsigned int scrub_blocks = static_cast<unsigned int>(std::max(1, sig.sm_count) * 8);
    const float alpha = 1.0F;
    float best_ms = 1.0e30F;
    bool found_winner = false;
    const int n_try = (returned < kMaxCands) ? returned : kMaxCands;
    for (int i = 0; i < n_try; ++i) {
        if (res[i].state != CUBLAS_STATUS_SUCCESS || res[i].workspaceSize > lt_ws_bytes) {
            continue;
        }
        bool warm_ok = true;
        for (int w = 0; w < 2; ++w) {
            if (cublasLtMatmul(
                    lt_handle,
                    p.op_desc,
                    &alpha,
                    ta,
                    p.a_desc,
                    tb,
                    p.b_desc,
                    &beta,
                    tc,
                    p.c_desc,
                    tc,
                    p.c_desc,
                    &res[i].algo,
                    lt_ws,
                    lt_ws_bytes,
                    stream
                ) != CUBLAS_STATUS_SUCCESS) {
                warm_ok = false;
                break;
            }
        }
        if (!warm_ok) {
            continue;
        }
        (void)cudaStreamSynchronize(stream);
        constexpr int kIters = 5;
        float samples[kIters]{};
        bool ok = true;
        for (int it = 0; it < kIters; ++it) {
            if (d_scrub.ptr != nullptr) {
                v72_gh200_l2_scrub_kernel<<<scrub_blocks, 256U, 0U, stream>>>(
                    static_cast<uint4*>(d_scrub.ptr),
                    kScrubU4,
                    static_cast<std::uint32_t>(i * 31 + it + 1)
                );
                if (cudaGetLastError() != cudaSuccess) {
                    ok = false;
                    break;
                }
            }
            if (cudaEventRecord(e0.ev, stream) != cudaSuccess) {
                (void)cudaGetLastError();
                ok = false;
                break;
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
                    tc,
                    p.c_desc,
                    tc,
                    p.c_desc,
                    &res[i].algo,
                    lt_ws,
                    lt_ws_bytes,
                    stream
                ) != CUBLAS_STATUS_SUCCESS) {
                ok = false;
                break;
            }
            if (cudaEventRecord(e1.ev, stream) != cudaSuccess ||
                cudaEventSynchronize(e1.ev) != cudaSuccess ||
                cudaEventElapsedTime(&samples[it], e0.ev, e1.ev) != cudaSuccess) {
                (void)cudaGetLastError();
                ok = false;
                break;
            }
        }
        if (ok) {
            std::sort(samples, samples + kIters);
            const float score_ms = samples[kIters / 2];  // Cold-L2 median
            if (score_ms < best_ms) {
                best_ms = score_ms;
                p.algo = res[i].algo;
                p.algo_ws_bytes = res[i].workspaceSize;
                p.has_algo = true;
                found_winner = true;
            }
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
        dev
    };

    thread_local std::unordered_map<Gh200LtKey, Gh200LtPlan, Gh200LtKeyHash> tl_cache;
    auto tl_it = tl_cache.find(key);
    if (tl_it == tl_cache.end()) {
        auto& reg = registry();
        Gh200LtPlan plan{};
        bool found = false;
        {
            std::lock_guard<std::mutex> lk(reg.mu);
            const auto it = reg.plans.find(key);
            if (it != reg.plans.end()) {
                plan = it->second;
                found = true;
            }
        }
        if (!found) {
            Gh200LtPlan built =
                build_heuristic_plan(lt_handle, lt_ws_bytes, key, op_a, op_b, type_c);
            std::lock_guard<std::mutex> lk(reg.mu);
            const auto [ins_it, inserted] = reg.plans.emplace(key, built);
            plan = ins_it->second;
            if (!inserted) {
                (void)cublasLtMatrixLayoutDestroy(built.c_desc);
                (void)cublasLtMatrixLayoutDestroy(built.b_desc);
                (void)cublasLtMatrixLayoutDestroy(built.a_desc);
                (void)cublasLtMatmulDescDestroy(built.op_desc);
            }
        }
        tl_it = tl_cache.emplace(key, plan).first;
    }
    Gh200LtPlan& plan = tl_it->second;
    if (plan.eligible && !plan.autotuned) {
        if (lt_autotune_disabled()) {
            plan.autotuned = true;
        } else {
            if (plan.calls < 12) {
                ++plan.calls;
            }
            if (plan.calls >= 12) {
                auto& reg = registry();
                bool already = false;
                {
                    std::lock_guard<std::mutex> lk(reg.mu);
                    const auto it = reg.plans.find(key);
                    if (it != reg.plans.end() && it->second.autotuned) {
                        plan.algo = it->second.algo;
                        plan.algo_ws_bytes = it->second.algo_ws_bytes;
                        plan.has_algo = it->second.has_algo;
                        plan.autotuned = true;
                        already = true;
                    }
                }
                if (!already) {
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
                        std::lock_guard<std::mutex> lk(reg.mu);
                        auto it = reg.plans.find(key);
                        if (it != reg.plans.end()) {
                            it->second.algo = plan.algo;
                            it->second.algo_ws_bytes = plan.algo_ws_bytes;
                            it->second.has_algo = plan.has_algo;
                            it->second.autotuned = true;
                        }
                    }
                }
            }
        }
    }

    const float alpha = 1.0F;
    const void* c_ptr = (c_in != nullptr) ? c_in : d_out;
    // ARCH-U1: validate cached algo workspace requirement against active workspace capacity.
    const cublasLtMatmulAlgo_t* algo_ptr =
        (plan.has_algo && plan.algo_ws_bytes <= lt_ws_bytes) ? &plan.algo : nullptr;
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
