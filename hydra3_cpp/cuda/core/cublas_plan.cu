#include <cuda_runtime.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

#include "detail/cublas_internal.hpp"
#include "hydra3/arena.hpp"
#include "hydra3/g4_profile.hpp"

namespace hydra3 {

namespace {

struct ScopedCudaDevice {
    int prev_dev = -1;
    bool restore = false;

    explicit ScopedCudaDevice(int target_dev) noexcept {
        if (target_dev < 0) {
            return;
        }
        int cur = -1;
        if (cudaGetDevice(&cur) == cudaSuccess) {
            if (cur == target_dev) {
                return;
            }
            prev_dev = cur;
        } else {
            (void)cudaGetLastError();
        }
        if (cudaSetDevice(target_dev) == cudaSuccess) {
            restore = (prev_dev >= 0);
        } else {
            (void)cudaGetLastError();
        }
    }

    ~ScopedCudaDevice() noexcept {
        if (restore && prev_dev >= 0) {
            if (cudaSetDevice(prev_dev) != cudaSuccess) {
                (void)cudaGetLastError();
            }
        }
    }

    ScopedCudaDevice(const ScopedCudaDevice&) = delete;
    ScopedCudaDevice& operator=(const ScopedCudaDevice&) = delete;
    ScopedCudaDevice(ScopedCudaDevice&&) = delete;
    ScopedCudaDevice& operator=(ScopedCudaDevice&&) = delete;
};

template <typename Fn>
struct ScopeGuard {
    Fn fn;
    bool active = true;

    explicit ScopeGuard(Fn f) noexcept : fn(std::move(f)) {}

    ~ScopeGuard() {
        if (active) {
            fn();
        }
    }

    ScopeGuard(const ScopeGuard&) = delete;
    ScopeGuard& operator=(const ScopeGuard&) = delete;
};

// Persistent per-Impl probe scratch arena keyed by Impl* and erased in ~Impl().
// Avoids per-GemmKey cudaMalloc/cudaFree stalls during warmup while keeping
// detail/cublas_internal.hpp unchanged.
struct ProbeArenaRegistry {
    std::mutex mu;
    std::unordered_map<const void*, GpuArena> arenas;
};

ProbeArenaRegistry& probe_arena_registry() {
    static ProbeArenaRegistry reg;
    return reg;
}

GpuArena& get_probe_arena(const void* owner) {
    auto& reg = probe_arena_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    return reg.arenas[owner];
}

void release_probe_arena(const void* owner) noexcept {
    auto& reg = probe_arena_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    reg.arenas.erase(owner);
}

[[nodiscard]] constexpr bool epilogue_uses_aux(GemmEpilogue ep) noexcept {
    return ep == GemmEpilogue::GeluAuxBias || ep == GemmEpilogue::DgeluBgrad;
}

void free_cuda_ptr(void*& ptr) noexcept {
    if (ptr != nullptr) {
        (void)cudaFree(ptr);
        ptr = nullptr;
    }
}

template <typename T>
void set_desc_attr(
    cublasLtMatmulDesc_t desc,
    cublasLtMatmulDescAttributes_t attr,
    const T& val,
    const char* what
) {
    detail::cublas_check(cublasLtMatmulDescSetAttribute(desc, attr, &val, sizeof(val)), what);
}

[[nodiscard]] bool build_plan_descriptors(
    const GemmKey& key,
    GemmEpilogue ep_try,
    detail::CachedPlan& out
) {
    if (detail::is_fp32_or_tf32_dtype(key.dtype)) {
        return detail::build_fp32_tf32_descriptors(key, ep_try, out);
    }
    const bool fp8 = detail::is_fp8_dtype(key.dtype);
    const bool fp8_out = detail::is_fp8_out_dtype(key.dtype);
    const bool nvfp4 = detail::is_nvfp4_dtype(key.dtype);
    const cudaDataType_t rm_a_dt = detail::row_major_a_dtype(key.dtype);
    const cudaDataType_t rm_b_dt = detail::row_major_b_dtype(key.dtype);
    const cudaDataType_t out_dt = detail::output_dtype(key.dtype);
    const cudaDataType_t c_bias_dt = fp8_out ? CUDA_R_16BF : out_dt;

    detail::cublas_check(
        cublasLtMatmulDescCreate(&out.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F),
        "cublasLtMatmulDescCreate"
    );

    auto set_d = [&](cublasLtMatmulDescAttributes_t a, const auto& v, const char* w) {
        set_desc_attr(out.op_desc, a, v, w);
    };
    set_d(CUBLASLT_MATMUL_DESC_TRANSA, key.trans_b ? CUBLAS_OP_T : CUBLAS_OP_N, "set TRANSA");
    set_d(CUBLASLT_MATMUL_DESC_TRANSB, key.trans_a ? CUBLAS_OP_T : CUBLAS_OP_N, "set TRANSB");
    if (fp8) {
        set_d(CUBLASLT_MATMUL_DESC_FAST_ACCUM, std::int8_t{0}, "set FAST_ACCUM");
    }
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
    if (nvfp4) {
        constexpr cublasLtMatmulMatrixScale_t kSm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        set_d(CUBLASLT_MATMUL_DESC_A_SCALE_MODE, kSm, "set NVFP4 A_SCALE_MODE");
        set_d(CUBLASLT_MATMUL_DESC_B_SCALE_MODE, kSm, "set NVFP4 B_SCALE_MODE");
    }
#else
    (void)nvfp4;
#endif
    set_d(CUBLASLT_MATMUL_DESC_EPILOGUE, detail::to_cublas_epilogue(ep_try), "set EPILOGUE");
    if (ep_try != GemmEpilogue::Default) {
        set_d(CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, c_bias_dt, "set BIAS_DATA_TYPE");
    }
    if (epilogue_uses_aux(ep_try)) {
        set_d(CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_DATA_TYPE, c_bias_dt, "set AUX_DATA_TYPE");
        set_d(CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD, static_cast<std::int64_t>(key.n), "set AUX_LD");
    }

    // Physical col-major dimensions of row-major B (cuBLASLt A) and row-major A (cuBLASLt B):
    const std::uint64_t a_rows = static_cast<std::uint64_t>(key.trans_b ? key.k : key.n);
    const std::uint64_t a_cols = static_cast<std::uint64_t>(key.trans_b ? key.n : key.k);
    const std::uint64_t b_rows = static_cast<std::uint64_t>(key.trans_a ? key.m : key.k);
    const std::uint64_t b_cols = static_cast<std::uint64_t>(key.trans_a ? key.k : key.m);
    const std::uint64_t d_rows = static_cast<std::uint64_t>(key.n);
    const std::uint64_t d_cols = static_cast<std::uint64_t>(key.m);

    auto make_layout = [](cublasLtMatrixLayout_t* dst,
                          cudaDataType_t dt,
                          std::uint64_t rows,
                          std::uint64_t cols,
                          const char* what) {
        detail::cublas_check(
            cublasLtMatrixLayoutCreate(dst, dt, rows, cols, static_cast<std::int64_t>(rows)),
            what
        );
    };
    make_layout(&out.a_layout, rm_b_dt, a_rows, a_cols, "create a_layout");
    make_layout(&out.b_layout, rm_a_dt, b_rows, b_cols, "create b_layout");
    make_layout(&out.c_layout, c_bias_dt, d_rows, d_cols, "create c_layout");
    make_layout(&out.d_layout, out_dt, d_rows, d_cols, "create d_layout");
    return true;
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
    std::size_t wsz = 0U;
    return cublasLtMatmulAlgoCapGetAttribute(&algo, attr, &val, sizeof(val), &wsz) ==
        CUBLAS_STATUS_SUCCESS;
}

template <typename T>
[[nodiscard]] bool get_algo_cfg(
    const cublasLtMatmulAlgo_t& algo,
    cublasLtMatmulAlgoConfigAttributes_t attr,
    T& val
) noexcept {
    std::size_t wsz = 0U;
    return cublasLtMatmulAlgoConfigGetAttribute(&algo, attr, &val, sizeof(val), &wsz) ==
        CUBLAS_STATUS_SUCCESS;
}

constexpr std::uint32_t kRedNone = static_cast<std::uint32_t>(CUBLASLT_REDUCTION_SCHEME_NONE);
constexpr std::uint32_t kRedInplace = static_cast<std::uint32_t>(CUBLASLT_REDUCTION_SCHEME_INPLACE);
constexpr std::uint32_t kRedComputeType =
    static_cast<std::uint32_t>(CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE);
constexpr std::uint32_t kRedMaskAll = static_cast<std::uint32_t>(CUBLASLT_REDUCTION_SCHEME_MASK);

[[nodiscard]] bool is_tall_k_dw(const GemmKey& key, const DeviceProfile& prof) noexcept {
    return key.trans_a && !key.trans_b && key.k >= prof.cublas_splitk_min_k && key.m <= 2048 &&
        key.n <= 2048;
}

[[nodiscard]] std::uint32_t get_algo_reduction_scheme(const cublasLtMatmulAlgo_t& algo) noexcept {
    std::uint32_t red = kRedNone;
    (void)get_algo_cfg(algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, red);
    return red;
}

template <typename T>
[[nodiscard]] bool parse_env_number(const char* name, T& out) noexcept {
    const char* const env = std::getenv(name);
    if (env == nullptr || env[0] == '\0') {
        return false;
    }
    const std::string_view sv(env);
    T parsed{};
    const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), parsed);
    if (ec != std::errc{} || ptr != (sv.data() + sv.size())) {
        return false;
    }
    out = parsed;
    return true;
}

// Matches the 8 timed launches in cublas_time_probe_candidate (cublas_fp32_plan.cu).
constexpr float kProbeTimedReps = 8.0F;

[[nodiscard]] std::size_t splitk_compute_type_ws_cap(const DeviceProfile& prof) noexcept {
    if (!prof.is_h100) {
        return prof.cublas_splitk_max_ws;
    }
    constexpr std::size_t kUnset = std::numeric_limits<std::size_t>::max();
    static const std::size_t kOverrideBytes = []() noexcept -> std::size_t {
        std::size_t mb = 0U;
        constexpr std::size_t kMiB = std::size_t{1024U} * 1024U;
        if (!parse_env_number("HYDRA3_H100_SPLITK_MAX_WS_MB", mb) ||
            mb > (std::numeric_limits<std::size_t>::max() / kMiB)) {
            return kUnset;
        }
        return mb * kMiB;
    }();
    return (kOverrideBytes != kUnset) ? kOverrideBytes : prof.cublas_splitk_max_ws;
}

[[nodiscard]] float h100_splitk_ws_penalty_gbps() noexcept {
    static const float kGbps = []() noexcept -> float {
        constexpr float kDefaultGbps = 600.0F;
        float parsed = 0.0F;
        if (!parse_env_number("HYDRA3_H100_SPLITK_WS_PENALTY_GBPS", parsed) ||
            !std::isfinite(parsed)) {
            return kDefaultGbps;
        }
        return (parsed > 0.0F) ? parsed : 0.0F;
    }();
    return kGbps;
}

struct ProbeSweepState {
    const detail::CublasProbeInput& in;
    const DeviceProfile& prof;
    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;
    const cublasLtMatmulHeuristicResult_t* results = nullptr;
    int found = 0;
    int best_idx = -1;
    bool reject_streamk = false;
    bool enforce_cap = true;
    float best_score_ms = std::numeric_limits<float>::infinity();
    cublasLtMatmulAlgo_t best_algo{};
    std::size_t best_ws = 0U;

    [[nodiscard]] std::size_t ws_limit(std::uint32_t scheme) const noexcept {
        if (!enforce_cap) {
            return in.max_ws;
        }
        const std::size_t cap = (scheme == kRedComputeType) ? splitk_compute_type_ws_cap(prof) : 0U;
        return (cap > 0U) ? std::min(in.max_ws, cap) : in.max_ws;
    }

    // Hopper concurrent-HBM / L2-eviction cost model for COMPUTE_TYPE split-K workspaces
    // (written by the GEMM and read back by splitKreduce_kernel while main_stream runs).
    [[nodiscard]] float ws_penalty_ms(std::uint32_t scheme, std::size_t ws_bytes) const noexcept {
        if (!prof.is_h100 || ws_bytes == 0U || scheme != kRedComputeType) {
            return 0.0F;
        }
        const float gbps = h100_splitk_ws_penalty_gbps();
        return (gbps > 0.0F)
            ? (kProbeTimedReps * (2.0F * static_cast<float>(ws_bytes)) / (gbps * 1.0e6F))
            : 0.0F;
    }

    [[nodiscard]] bool check_algo(
        const cublasLtMatmulAlgo_t& cand,
        cublasLtMatmulHeuristicResult_t& chk
    ) const noexcept {
        const auto* p = in.plan;
        return cublasLtMatmulAlgoCheck(
                   in.handle,
                   p->op_desc,
                   p->a_layout,
                   p->b_layout,
                   p->c_layout,
                   p->d_layout,
                   &cand,
                   &chk
               ) == CUBLAS_STATUS_SUCCESS &&
            chk.state == CUBLAS_STATUS_SUCCESS;
    }

    [[nodiscard]] bool allowed(
        const cublasLtMatmulHeuristicResult_t& r,
        std::size_t ws_lim
    ) const noexcept {
        return r.state == CUBLAS_STATUS_SUCCESS && r.workspaceSize <= ws_lim &&
            detail::cublas_algo_allowed(r.algo, in.allow_inplace) &&
            !(reject_streamk && detail::cublas_algo_is_streamk(r.algo, r.workspaceSize));
    }

    [[nodiscard]] bool try_score(
        const cublasLtMatmulAlgo_t& cand,
        std::size_t ws_bytes,
        std::uint32_t scheme
    ) {
        float ms = 0.0F;
        if (detail::cublas_time_probe_candidate(in, ev0, ev1, cand, ws_bytes, ms)) {
            const float score_ms = ms + ws_penalty_ms(scheme, ws_bytes);
            if (score_ms < best_score_ms) {
                best_score_ms = score_ms;
                best_algo = cand;
                best_ws = ws_bytes;
                return true;
            }
        }
        return false;
    }

    [[nodiscard]] int build_sweep_indices(int max_lim, int* out) const noexcept {
        const int lim = std::min(found, max_lim);
        int n_sweep = 0;
        for (int i = 0; i < lim; ++i) {
            out[n_sweep++] = i;
        }
        if (best_idx >= lim) {
            out[n_sweep++] = best_idx;
        }
        return n_sweep;
    }
};

void sweep_splitk(ProbeSweepState& st) {
    const DeviceProfile& prof = st.prof;
    const GemmKey& key = *st.in.key;
    if (st.best_idx < 0 || key.k < prof.cublas_splitk_min_k || key.m > 2048 || key.n > 2048) {
        return;
    }
    constexpr std::int32_t kGridDef[] = {2, 3, 4, 6, 8, 12, 16, 24};
    constexpr std::int32_t kGridG4[] =
        {2, 3, 4, 6, 7, 8, 11, 12, 15, 16, 17, 19, 23, 24, 31, 32, 35, 47, 48};
    constexpr std::int32_t kGridH100[] = {2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 19, 24, 28, 32, 38};
    const std::span<const std::int32_t> grid = prof.cublas_use_h100_splitk_grid
        ? std::span<const std::int32_t>(kGridH100)
        : (prof.cublas_use_g4_splitk_grid ? std::span<const std::int32_t>(kGridG4)
                                          : std::span<const std::int32_t>(kGridDef));
    const bool is_f32_dw =
        (key.dtype == GemmDtype::FP8_E5M2_E4M3_FP32 || key.dtype == GemmDtype::BF16_OUT_FP32 ||
         key.dtype == GemmDtype::FP32 || key.dtype == GemmDtype::TF32);
    const bool try_inplace = prof.cublas_probe_inplace_dw && st.in.allow_inplace && is_f32_dw;
    int idx_list[9]{};
    const int n_sweep = st.build_sweep_indices(std::min(prof.cublas_splitk_sweep_lim, 8), idx_list);
    constexpr std::uint32_t kSchemes[2] = {kRedComputeType, kRedInplace};
    for (int si = 0; si < n_sweep; ++si) {
        const auto& base = st.results[idx_list[si]];
        std::int32_t sk_sup = 0;
        if (base.state != CUBLAS_STATUS_SUCCESS ||
            !get_algo_cap(base.algo, CUBLASLT_ALGO_CAP_SPLITK_SUPPORT, sk_sup) || sk_sup == 0) {
            continue;
        }
        std::uint32_t rmask = 0U;
        if (try_inplace) {
            (void)get_algo_cap(base.algo, CUBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK, rmask);
        }
        if (prof.is_h100) {
            // REDUCTION_SCHEME_NONE is 0 (not a bit in ALGO_CAP_REDUCTION_SCHEME_MASK);
            // probe sk=1 with NONE via cublasLtMatmulAlgoCheck for split-K bases.
            std::int32_t base_sk = 1;
            (void)get_algo_cfg(base.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, base_sk);
            if (base_sk > 1 || get_algo_reduction_scheme(base.algo) != kRedNone) {
                cublasLtMatmulAlgo_t cand = base.algo;
                cublasLtMatmulHeuristicResult_t chk{};
                const std::size_t ws_lim = st.ws_limit(kRedNone);
                if (set_algo_cfg(cand, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, std::int32_t{1}) &&
                    set_algo_cfg(cand, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, kRedNone) &&
                    detail::cublas_algo_allowed(cand, st.in.allow_inplace) &&
                    st.check_algo(cand, chk) && chk.workspaceSize <= ws_lim &&
                    !(st.reject_streamk &&
                      detail::cublas_algo_is_streamk(cand, chk.workspaceSize))) {
                    (void)st.try_score(cand, chk.workspaceSize, kRedNone);
                }
            }
        }
        const int n_sch = (try_inplace && ((rmask & kRedInplace) != 0U)) ? 2 : 1;
        for (const std::int32_t sk : grid) {
            for (int ri = 0; ri < n_sch; ++ri) {
                const std::size_t ws_lim = st.ws_limit(kSchemes[ri]);
                cublasLtMatmulAlgo_t cand = base.algo;
                cublasLtMatmulHeuristicResult_t chk{};
                if (!set_algo_cfg(cand, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, sk) ||
                    !set_algo_cfg(cand, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, kSchemes[ri]) ||
                    !detail::cublas_algo_allowed(cand, st.in.allow_inplace) ||
                    !st.check_algo(cand, chk) || chk.workspaceSize > ws_lim) {
                    continue;
                }
                (void)st.try_score(cand, chk.workspaceSize, kSchemes[ri]);
            }
        }
    }
}

void sweep_hopper_clusters(ProbeSweepState& st) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    if (!st.prof.cublas_probe_hopper_clusters || st.best_idx < 0) {
        return;
    }
    // Curated sm_90a cluster shapes (uint16_t REQUIRED by cublasLt.h).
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
    // Probe clusters on the post-splitK winner first, then unique top heuristic bases.
    cublasLtMatmulAlgo_t bases[6]{};
    int n_bases = 0;
    bases[n_bases++] = st.best_algo;
    int idx_list[5]{};
    const int n_sweep = st.build_sweep_indices(4, idx_list);
    for (int si = 0; si < n_sweep; ++si) {
        const auto& base = st.results[idx_list[si]];
        if (!st.allowed(base, st.in.max_ws)) {
            continue;
        }
        bool dup = false;
        for (int bi = 0; bi < n_bases; ++bi) {
            if (std::memcmp(&base.algo, &bases[bi], sizeof(cublasLtMatmulAlgo_t)) == 0) {
                dup = true;
                break;
            }
        }
        if (!dup && n_bases < 6) {
            bases[n_bases++] = base.algo;
        }
    }
    for (int bi = 0; bi < n_bases; ++bi) {
        const cublasLtMatmulAlgo_t& base_algo = bases[bi];
        std::uint16_t orig_cluster = 0U;
        (void)get_algo_cfg(base_algo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, orig_cluster);
        const std::uint32_t base_red = get_algo_reduction_scheme(base_algo);
        const std::size_t ws_lim = st.ws_limit(base_red);
        for (const std::uint16_t cs : kClusters) {
            if (cs == orig_cluster) {
                continue;
            }
            cublasLtMatmulAlgo_t cand = base_algo;
            cublasLtMatmulHeuristicResult_t chk{};
            if (!set_algo_cfg(cand, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, cs) ||
                !st.check_algo(cand, chk) || chk.workspaceSize > ws_lim ||
                (st.reject_streamk && detail::cublas_algo_is_streamk(cand, chk.workspaceSize))) {
                continue;
            }
            (void)st.try_score(cand, chk.workspaceSize, base_red);
        }
    }
#else
    (void)st;
#endif
}

void probe_hopper_cta_swizzle(ProbeSweepState& st) {
    if (!st.prof.is_h100 || st.best_idx < 0) {
        return;
    }
    std::uint32_t swiz_sup = 0U;
    if (!get_algo_cap(st.best_algo, CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT, swiz_sup) ||
        swiz_sup == 0U) {
        return;
    }
    std::uint32_t orig_swiz = 0U;
    (void)get_algo_cfg(st.best_algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, orig_swiz);
    const std::uint32_t flipped_swiz = (orig_swiz == 0U) ? 1U : 0U;
    cublasLtMatmulAlgo_t cand = st.best_algo;
    cublasLtMatmulHeuristicResult_t chk{};
    const std::uint32_t scheme = get_algo_reduction_scheme(cand);
    const std::size_t ws_lim = st.ws_limit(scheme);
    if (!set_algo_cfg(cand, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, flipped_swiz) ||
        !detail::cublas_algo_allowed(cand, st.in.allow_inplace) || !st.check_algo(cand, chk) ||
        chk.workspaceSize > ws_lim ||
        (st.reject_streamk && detail::cublas_algo_is_streamk(cand, chk.workspaceSize))) {
        return;
    }
    (void)st.try_score(cand, chk.workspaceSize, scheme);
}

[[nodiscard]] bool select_candidate(
    const detail::CublasProbeInput& in,
    const cublasLtMatmulHeuristicResult_t* results,
    int found,
    bool reject_streamk,
    cublasLtMatmulAlgo_t& out_algo,
    std::size_t& out_ws
) {
    const DeviceProfile& prof = query_device_profile();
    const bool tall_k_dw = is_tall_k_dw(*in.key, prof);
    // In deterministic mode (allow_inplace == false), forward and dX GEMMs pick the
    // first valid deterministic heuristic so separate Runner and Trainer contexts
    // always choose identical algorithms (ep0_init_kl == 0.0), while tall-K dW GEMMs
    // still sweep deterministic workspace split-K (REDUCTION_SCHEME_COMPUTE_TYPE).
    if (in.fast_probe || (!in.allow_inplace && !tall_k_dw)) {
        return detail::cublas_pick_fast_candidate(
            in,
            results,
            found,
            reject_streamk,
            out_algo,
            out_ws
        );
    }
    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;
    ScopeGuard ev_guard{[&]() noexcept {
        if (ev1 != nullptr) {
            (void)cudaEventDestroy(ev1);
        }
        if (ev0 != nullptr) {
            (void)cudaEventDestroy(ev0);
        }
    }};
    cuda_check(cudaEventCreate(&ev0), "probe event create 0");
    cuda_check(cudaEventCreate(&ev1), "probe event create 1");
    ProbeSweepState st{in, prof, ev0, ev1, results, found, -1, reject_streamk};
    const bool use_ws_cap = (splitk_compute_type_ws_cap(prof) > 0U);
    if (use_ws_cap) {
        bool any_under_cap = false;
        for (int i = 0; i < found; ++i) {
            if (st.allowed(results[i], st.ws_limit(get_algo_reduction_scheme(results[i].algo)))) {
                any_under_cap = true;
                break;
            }
        }
        st.enforce_cap = any_under_cap;
    }
    for (int i = 0; i < found; ++i) {
        const std::uint32_t red =
            (prof.is_h100 || use_ws_cap) ? get_algo_reduction_scheme(results[i].algo) : kRedNone;
        const std::size_t ws_lim = st.ws_limit(red);
        if (st.allowed(results[i], ws_lim) &&
            st.try_score(results[i].algo, results[i].workspaceSize, red)) {
            st.best_idx = i;
        }
    }
    if (st.best_idx < 0) {
        return false;
    }
    sweep_splitk(st);
    sweep_hopper_clusters(st);
    probe_hopper_cta_swizzle(st);
    out_algo = st.best_algo;
    out_ws = st.best_ws;
    return true;
}

[[nodiscard]] int query_plan_heuristics(
    const detail::CublasProbeInput& probe_in,
    cudaDataType_t out_dt,
    cublasLtMatmulHeuristicResult_t* results,
    int max_results
) {
    const DeviceProfile& prof = query_device_profile();
    if (!prof.is_h100 || probe_in.fast_probe || !is_tall_k_dw(*probe_in.key, prof)) {
        const int max_cand = probe_in.fast_probe ? 8 : 64;
        return detail::cublas_query_heuristics(
            probe_in,
            probe_in.max_ws,
            kRedMaskAll,
            std::min(max_cand, max_results),
            results
        );
    }
    // Query A: default reduction mask (0x7) discovers COMPUTE_TYPE split-K & Stream-K.
    int found = detail::cublas_query_heuristics(
        probe_in,
        probe_in.max_ws,
        kRedMaskAll,
        std::min(64, max_results),
        results
    );
    // Query B: zero-workspace NONE discovers fine-tile single-pass (_badd_/_bz_) kernels.
    cublasLtMatmulHeuristicResult_t extra_b[32]{};
    const int found_b = detail::cublas_query_heuristics(probe_in, 0U, kRedNone, 32, extra_b);
    found = detail::cublas_append_unique_heuristics(results, found, max_results, extra_b, found_b);
    // Query C: explicit INPLACE discovery for FP32-output dW when in-place reduction is allowed.
    if (probe_in.allow_inplace && prof.cublas_probe_inplace_dw && out_dt == CUDA_R_32F) {
        cublasLtMatmulHeuristicResult_t extra_c[16]{};
        const std::size_t inplace_ws = std::min(probe_in.max_ws, std::size_t{4U} * 1024U * 1024U);
        const int found_c =
            detail::cublas_query_heuristics(probe_in, inplace_ws, kRedInplace, 16, extra_c);
        found =
            detail::cublas_append_unique_heuristics(results, found, max_results, extra_c, found_c);
    }
    return found;
}

[[nodiscard]] std::string gemm_shape_str(const GemmKey& key) {
    return std::to_string(key.m) + "x" + std::to_string(key.n) + "x" + std::to_string(key.k);
}

}  // namespace

CublasLtContext::Impl::Impl(std::size_t ws_bytes, bool allow_inplace_red)
    : workspace_bytes(ws_bytes), allow_inplace(allow_inplace_red) {
    (void)probe_arena_registry();
    if (cudaGetDevice(&dev_id) != cudaSuccess) {
        (void)cudaGetLastError();
        dev_id = -1;
    }
    detail::cublas_check(cublasLtCreate(&handle), "cublasLtCreate");
    ScopeGuard handle_guard{[this]() noexcept {
        if (handle != nullptr) {
            (void)cublasLtDestroy(handle);
            handle = nullptr;
        }
    }};
    if (workspace_bytes > 0U) {
        cuda_check(cudaMalloc(&workspace, workspace_bytes), "cublasLt workspace cudaMalloc");
    }
    handle_guard.active = false;
}

CublasLtContext::Impl::~Impl() {
    const ScopedCudaDevice dev_guard(dev_id);
    for (auto& [k, p] : plans) {
        p.destroy();
    }
    plans.clear();
    release_probe_arena(this);
    free_cuda_ptr(fp8_transpose_scratch);
    fp8_transpose_bytes = 0U;
    free_cuda_ptr(workspace);
    if (handle != nullptr) {
        (void)cublasLtDestroy(handle);
        handle = nullptr;
    }
}

void CublasLtContext::Impl::ensure_fp8_transpose_scratch(std::size_t need_bytes) {
    if (need_bytes <= fp8_transpose_bytes) {
        return;
    }
    free_cuda_ptr(fp8_transpose_scratch);
    fp8_transpose_bytes = 0U;
    cuda_check(
        cudaMalloc(&fp8_transpose_scratch, need_bytes),
        "cublasLt fp8 transpose scratch cudaMalloc"
    );
    fp8_transpose_bytes = need_bytes;
}

bool CublasLtContext::Impl::build_and_probe_plan(
    const GemmKey& key,
    GemmEpilogue ep_try,
    detail::CachedPlan& out,
    cudaStream_t stream
) {
    out.destroy();
    ScopeGuard plan_guard{[&out]() noexcept {
        out.destroy();
    }};
    const bool fp8 = detail::is_fp8_dtype(key.dtype);
    const bool fp8_out = detail::is_fp8_out_dtype(key.dtype);
    const bool nvfp4 = detail::is_nvfp4_dtype(key.dtype);
    if (nvfp4) {
        if (epilogue_uses_aux(key.epilogue) || epilogue_uses_aux(ep_try)) {
            return false;
        }
#if !defined(CUDART_VERSION) || (CUDART_VERSION < 12080)
        return false;
#else
        if ((key.m % 16) != 0 || (key.n % 32) != 0 || (key.k % 32) != 0 || key.trans_a ||
            !key.trans_b) {
            return false;
        }
        int dev = 0;
        int cc_major = 0;
        if (cudaGetDevice(&dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev) !=
                cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        if (cc_major < 12) {
            return false;
        }
#endif
    }
    if (!build_plan_descriptors(key, ep_try, out)) {
        return false;
    }

    // Allocate/reuse persistent zeroed probe buffers BEFORE heuristic query so
    // D_SCALE_POINTER, AMAX_D_POINTER, and BIAS_POINTER are present when
    // cuBLASLt filters candidate algorithms (required for FP8 D + AMAX_D).
    const cudaDataType_t out_dt = detail::output_dtype(key.dtype);
    const std::size_t m = static_cast<std::size_t>(key.m);
    const std::size_t n = static_cast<std::size_t>(key.n);
    const std::size_t k = static_cast<std::size_t>(key.k);
    const std::size_t rm_a_b =
        nvfp4 ? 0U : detail::dtype_bytes(detail::row_major_a_dtype(key.dtype));
    const std::size_t rm_b_b =
        nvfp4 ? 0U : detail::dtype_bytes(detail::row_major_b_dtype(key.dtype));
    const std::size_t c_elem_b = detail::dtype_bytes(fp8_out ? CUDA_R_16BF : out_dt);
    const std::size_t c_bytes = m * n * c_elem_b;
    const bool has_aux = epilogue_uses_aux(ep_try);

    ArenaPlanner planner;
    const std::size_t off_a =
        planner.reserve<std::byte>(nvfp4 ? ((m * k) / 2U) : (m * k * rm_a_b), 256U);
    const std::size_t off_b =
        planner.reserve<std::byte>(nvfp4 ? ((k * n) / 2U) : (k * n * rm_b_b), 256U);
    const std::size_t off_d =
        planner.reserve<std::byte>(std::max(m * n * detail::dtype_bytes(out_dt), c_bytes), 256U);
    const std::size_t off_bias = planner.reserve<std::byte>(n * c_elem_b, 256U);
    const std::size_t off_aux = has_aux ? planner.reserve<std::byte>(c_bytes, 256U) : 0U;
    const std::size_t off_scales = fp8 ? planner.reserve<float>(4U, 64U) : 0U;
    const std::size_t off_sf_a = nvfp4
        ? planner.reserve<std::uint8_t>(detail::nvfp4_scale_tensor_bytes(key.m, key.k), 256U)
        : 0U;
    const std::size_t off_sf_b = nvfp4
        ? planner.reserve<std::uint8_t>(detail::nvfp4_scale_tensor_bytes(key.n, key.k), 256U)
        : 0U;
    const std::size_t probe_bytes = planner.total_bytes(256U);
    GpuArena& scratch = get_probe_arena(this);
    if (probe_bytes > scratch.bytes()) {
        scratch.allocate(probe_bytes);
    }
    ScopeGuard sync_guard{[stream]() noexcept {
        (void)cudaStreamSynchronize(stream);
    }};
    if (probe_bytes > 0U) {
        cuda_check(cudaMemsetAsync(scratch.raw(), 0, probe_bytes, stream), "zero probe arena");
    }

    void* probe_d = scratch.at<std::byte>(off_d);
    auto set_p = [&](cublasLtMatmulDescAttributes_t a, const auto& v, const char* w) {
        set_desc_attr(out.op_desc, a, v, w);
    };
    if (nvfp4) {
        const auto* sf_a = scratch.at<std::uint8_t>(off_sf_a);
        const auto* sf_b = scratch.at<std::uint8_t>(off_sf_b);
        set_p(CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, sf_b, "probe NVFP4 A_SCALE");
        set_p(CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, sf_a, "probe NVFP4 B_SCALE");
    }
    if (fp8) {
        float* ps = scratch.at<float>(off_scales);
        const float ones[4] = {1.0F, 1.0F, 1.0F, 0.0F};
        cuda_check(
            cudaMemcpyAsync(ps, ones, sizeof(ones), cudaMemcpyHostToDevice, stream),
            "init probe FP8 scales"
        );
        set_p(CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, ps + 1, "probe A_SCALE");
        set_p(CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, ps + 0, "probe B_SCALE");
        if (fp8_out) {
            set_p(CUBLASLT_MATMUL_DESC_D_SCALE_POINTER, ps + 2, "probe D_SCALE");
            set_p(CUBLASLT_MATMUL_DESC_AMAX_D_POINTER, ps + 3, "probe AMAX_D");
        }
    }
    if (ep_try != GemmEpilogue::Default) {
        set_p(CUBLASLT_MATMUL_DESC_BIAS_POINTER, scratch.at<std::byte>(off_bias), "probe BIAS");
    }
    if (has_aux) {
        auto* aux_p = scratch.at<std::byte>(off_aux);
        set_p(CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER, aux_p, "probe AUX");
    }

    const detail::CublasProbeInput probe_in{
        handle,
        &key,
        &out,
        scratch.at<std::byte>(off_a),
        scratch.at<std::byte>(off_b),
        fp8_out ? nullptr : probe_d,
        probe_d,
        workspace,
        workspace_bytes,
        allow_inplace,
        fast_probe,
        stream,
    };
    constexpr int kMaxHeuristics = 112;
    cublasLtMatmulHeuristicResult_t results[kMaxHeuristics]{};
    int found = query_plan_heuristics(probe_in, out_dt, results, kMaxHeuristics);
    bool picked = (found > 0) &&
        select_candidate(probe_in, results, found, !allow_inplace, out.algo, out.workspace_bytes);
    if (!picked && !allow_inplace) {
        const int fallback_cand = fast_probe ? 8 : 64;
        found = detail::cublas_query_heuristics(probe_in, 0U, kRedNone, fallback_cand, results);
        picked = (found > 0) &&
            select_candidate(probe_in, results, found, false, out.algo, out.workspace_bytes);
    }
    if (!picked) {
        return false;
    }
    out.effective_epilogue = ep_try;
    out.split_gelu = false;
    plan_guard.active = false;
    return true;
}

bool CublasLtContext::Impl::try_build_with_fp8_tn_fallback(
    const GemmKey& key,
    GemmEpilogue ep_try,
    detail::CachedPlan& out,
    cudaStream_t stream
) {
    if (build_and_probe_plan(key, ep_try, out, stream)) {
        return true;
    }
    if (!detail::is_fp8_dtype(key.dtype) || (!key.trans_a && key.trans_b)) {
        return false;
    }
    GemmKey tn = key;
    tn.trans_a = false;
    tn.trans_b = true;
    if (!build_and_probe_plan(tn, ep_try, out, stream)) {
        return false;
    }
    ScopeGuard cleanup{[&out]() noexcept {
        out.destroy();
    }};
    out.fp8_tn_transpose_a = key.trans_a;
    out.fp8_tn_transpose_b = !key.trans_b;
    ensure_fp8_transpose_scratch(
        detail::fp8_tn_scratch_bytes(key, out.fp8_tn_transpose_a, out.fp8_tn_transpose_b)
    );
    cleanup.active = false;
    return true;
}

detail::CachedPlan& CublasLtContext::Impl::get_or_prepare(const GemmKey& key, cudaStream_t stream) {
    auto it = plans.find(key);
    if (it != plans.end()) {
        return it->second;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        throw std::runtime_error(
            "CublasLtContext::gemm called with unprepared GemmKey (" + gemm_shape_str(key) +
            ") during CUDA Graph capture"
        );
    }
    detail::CachedPlan plan{};
    ScopeGuard plan_guard{[&plan]() noexcept {
        plan.destroy();
    }};
    // FP32 parity and gradient checks always split the GELU, so they use the
    // exact erff() instead of cuBLASLt's tanh approximation. BF16 uses the
    // fused GELU_BIAS or GELU_AUX_BIAS epilogue unless cuBLASLt rejects it on
    // this shape.
    const bool want_gelu =
        (key.epilogue == GemmEpilogue::GeluBias || key.epilogue == GemmEpilogue::GeluAuxBias);
    if (key.dtype == GemmDtype::TF32 && (want_gelu || key.epilogue == GemmEpilogue::DgeluBgrad)) {
        throw std::invalid_argument(
            "cuBLASLt TF32 forbids fused tanh GELU epilogue; use standalone exact erff GELU"
        );
    }
    if (want_gelu && key.dtype == GemmDtype::FP32) {
        if (!build_and_probe_plan(key, GemmEpilogue::Bias, plan, stream)) {
            throw std::runtime_error("cuBLASLt FP32 BIAS probe failed for " + gemm_shape_str(key));
        }
        plan.split_gelu = true;
    } else if (!try_build_with_fp8_tn_fallback(key, key.epilogue, plan, stream)) {
        if (want_gelu && !detail::is_fp8_out_dtype(key.dtype) &&
            try_build_with_fp8_tn_fallback(key, GemmEpilogue::Bias, plan, stream)) {
            plan.split_gelu = true;
        } else {
            throw std::runtime_error(
                "cuBLASLt found no valid algorithm for " + gemm_shape_str(key)
            );
        }
    }
    auto [ins, inserted] = plans.emplace(key, plan);
    if (inserted) {
        plan_guard.active = false;
    }
    return ins->second;
}

CublasLtContext::CublasLtContext(std::size_t workspace_bytes, bool allow_inplace_reduction)
    : impl_(std::make_unique<Impl>(workspace_bytes, allow_inplace_reduction)) {}

CublasLtContext::~CublasLtContext() = default;
CublasLtContext::CublasLtContext(CublasLtContext&&) noexcept = default;
CublasLtContext& CublasLtContext::operator=(CublasLtContext&&) noexcept = default;

void CublasLtContext::prepare(const GemmKey& key, cudaStream_t stream) {
    (void)impl_->get_or_prepare(key, stream);
}

bool CublasLtContext::try_prepare(const GemmKey& key, cudaStream_t stream) {
    if (impl_->plans.find(key) != impl_->plans.end()) {
        return true;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (cap != cudaStreamCaptureStatusNone) {
        return false;
    }
    detail::CachedPlan plan{};
    ScopeGuard plan_guard{[&plan]() noexcept {
        plan.destroy();
    }};
    if (!impl_->try_build_with_fp8_tn_fallback(key, key.epilogue, plan, stream)) {
        return false;
    }
    auto [ins, inserted] = impl_->plans.emplace(key, plan);
    (void)ins;
    if (inserted) {
        plan_guard.active = false;
    }
    return true;
}

bool CublasLtContext::is_prepared(const GemmKey& key) const noexcept {
    return impl_->plans.find(key) != impl_->plans.end();
}

void CublasLtContext::set_fast_probe(bool fast) noexcept {
    impl_->fast_probe = fast;
}

void CublasLtContext::copy_plan_cache_from(const CublasLtContext& other) {
    if (this == &other || !impl_ || !other.impl_) {
        return;
    }
    const ScopedCudaDevice dev_guard(impl_->dev_id);
    const std::size_t max_ws = impl_->workspace_bytes;
    for (const auto& [key, src] : other.impl_->plans) {
        if (impl_->plans.find(key) != impl_->plans.end()) {
            continue;
        }
        if (src.workspace_bytes > max_ws ||
            !detail::cublas_algo_allowed(src.algo, impl_->allow_inplace) ||
            (!impl_->allow_inplace &&
             detail::cublas_algo_is_streamk(src.algo, src.workspace_bytes))) {
            continue;
        }
        detail::CachedPlan dst{};
        ScopeGuard dst_guard{[&dst]() noexcept {
            dst.destroy();
        }};
        GemmKey eff = key;
        if (src.fp8_tn_transpose_a || src.fp8_tn_transpose_b) {
            eff.trans_a = false;
            eff.trans_b = true;
        }
        if (!build_plan_descriptors(eff, src.effective_epilogue, dst)) {
            continue;
        }
        dst.algo = src.algo;
        dst.workspace_bytes = src.workspace_bytes;
        dst.effective_epilogue = src.effective_epilogue;
        dst.split_gelu = src.split_gelu;
        dst.fp8_tn_transpose_a = src.fp8_tn_transpose_a;
        dst.fp8_tn_transpose_b = src.fp8_tn_transpose_b;
        if (dst.fp8_tn_transpose_a || dst.fp8_tn_transpose_b) {
            impl_->ensure_fp8_transpose_scratch(
                detail::fp8_tn_scratch_bytes(key, dst.fp8_tn_transpose_a, dst.fp8_tn_transpose_b)
            );
        }
        auto [ins, inserted] = impl_->plans.emplace(key, dst);
        (void)ins;
        if (inserted) {
            dst_guard.active = false;
        }
    }
}

std::size_t CublasLtContext::cached_plan_count() const noexcept {
    return impl_->plans.size();
}

void* CublasLtContext::workspace() noexcept {
    return impl_ ? impl_->workspace : nullptr;
}

std::size_t CublasLtContext::workspace_bytes() const noexcept {
    return impl_ ? impl_->workspace_bytes : 0U;
}

}  // namespace hydra3
