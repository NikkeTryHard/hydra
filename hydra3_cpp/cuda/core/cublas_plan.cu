#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "detail/cublas_internal.hpp"
#include "hydra3/arena.hpp"
#include "hydra3/g4_profile.hpp"

namespace hydra3 {

namespace detail {

struct CublasProbeInput {
    cublasLtHandle_t handle = nullptr;
    const GemmKey* key = nullptr;
    const CachedPlan* plan = nullptr;
    const void* probe_a = nullptr;
    const void* probe_b = nullptr;
    const void* probe_c = nullptr;
    void* probe_d = nullptr;
    void* workspace = nullptr;
    std::size_t max_ws = 0U;
    bool allow_inplace = false;
    bool fast_probe = false;
    cudaStream_t stream = nullptr;
};

[[nodiscard]] bool is_fp32_or_tf32_dtype(GemmDtype dt) noexcept;
[[nodiscard]] bool cublas_algo_allowed(
    const cublasLtMatmulAlgo_t& algo,
    bool allow_inplace
) noexcept;
[[nodiscard]] bool cublas_algo_is_streamk(
    const cublasLtMatmulAlgo_t& algo,
    std::size_t ws_bytes
) noexcept;
[[nodiscard]] bool build_fp32_tf32_descriptors(
    const GemmKey& key,
    GemmEpilogue ep_try,
    CachedPlan& out
);
[[nodiscard]] bool cublas_run_probe_once(
    const CublasProbeInput& in,
    const cublasLtMatmulAlgo_t& algo,
    std::size_t ws_bytes
) noexcept;
[[nodiscard]] bool cublas_time_probe_candidate(
    const CublasProbeInput& in,
    cudaEvent_t ev0,
    cudaEvent_t ev1,
    const cublasLtMatmulAlgo_t& algo,
    std::size_t ws_bytes,
    float& out_ms
);
[[nodiscard]] int cublas_query_heuristics(
    const CublasProbeInput& in,
    std::size_t max_ws,
    bool force_no_red,
    int max_cand,
    cublasLtMatmulHeuristicResult_t* results
);
[[nodiscard]] bool cublas_pick_fast_candidate(
    const CublasProbeInput& in,
    const cublasLtMatmulHeuristicResult_t* results,
    int found,
    bool reject_streamk,
    cublasLtMatmulAlgo_t& out_algo,
    std::size_t& out_ws
) noexcept;

}  // namespace detail

namespace {

struct ScopedCudaEvent {
    cudaEvent_t ev = nullptr;
    ScopedCudaEvent() = default;

    ~ScopedCudaEvent() {
        if (ev != nullptr) {
            (void)cudaEventDestroy(ev);
        }
    }

    ScopedCudaEvent(const ScopedCudaEvent&) = delete;
    ScopedCudaEvent& operator=(const ScopedCudaEvent&) = delete;
};

struct ScopedStreamSync {
    cudaStream_t stream = nullptr;

    explicit ScopedStreamSync(cudaStream_t s) noexcept : stream(s) {}

    ~ScopedStreamSync() {
        (void)cudaStreamSynchronize(stream);
    }

    ScopedStreamSync(const ScopedStreamSync&) = delete;
    ScopedStreamSync& operator=(const ScopedStreamSync&) = delete;
};

struct ScopedPlanCleanup {
    detail::CachedPlan* plan = nullptr;

    explicit ScopedPlanCleanup(detail::CachedPlan* p) noexcept : plan(p) {}

    ~ScopedPlanCleanup() {
        if (plan != nullptr) {
            plan->destroy();
        }
    }

    ScopedPlanCleanup(const ScopedPlanCleanup&) = delete;
    ScopedPlanCleanup& operator=(const ScopedPlanCleanup&) = delete;

    void release() noexcept {
        plan = nullptr;
    }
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
    const cublasOperation_t op_a = key.trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    const cublasOperation_t op_b = key.trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
    set_d(CUBLASLT_MATMUL_DESC_TRANSA, op_a, "set TRANSA");
    set_d(CUBLASLT_MATMUL_DESC_TRANSB, op_b, "set TRANSB");
    if (fp8) {
        const std::int8_t fast_accum = 0;
        set_d(CUBLASLT_MATMUL_DESC_FAST_ACCUM, fast_accum, "set FAST_ACCUM");
    }
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
    if (nvfp4) {
        const cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        set_d(CUBLASLT_MATMUL_DESC_A_SCALE_MODE, sm, "set NVFP4 A_SCALE_MODE");
        set_d(CUBLASLT_MATMUL_DESC_B_SCALE_MODE, sm, "set NVFP4 B_SCALE_MODE");
    }
#else
    (void)nvfp4;
#endif
    const cublasLtEpilogue_t ep = detail::to_cublas_epilogue(ep_try);
    set_d(CUBLASLT_MATMUL_DESC_EPILOGUE, ep, "set EPILOGUE");
    if (ep_try != GemmEpilogue::Default) {
        set_d(CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, c_bias_dt, "set BIAS_DATA_TYPE");
    }
    if (ep_try == GemmEpilogue::GeluAuxBias || ep_try == GemmEpilogue::DgeluBgrad) {
        set_d(CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_DATA_TYPE, c_bias_dt, "set AUX_DATA_TYPE");
        const std::int64_t aux_ld = static_cast<std::int64_t>(key.n);
        set_d(CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD, aux_ld, "set AUX_LD");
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

void sweep_splitk(
    const detail::CublasProbeInput& in,
    cudaEvent_t ev0,
    cudaEvent_t ev1,
    const cublasLtMatmulHeuristicResult_t* results,
    int found,
    int best_idx,
    float& best_ms,
    cublasLtMatmulAlgo_t& best_algo,
    std::size_t& best_ws
) {
    const DeviceProfile& prof = query_device_profile();
    const GemmKey& key = *in.key;
    if (best_idx < 0 || key.k < prof.cublas_splitk_min_k || key.m > 2048 || key.n > 2048) {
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
    const bool try_inplace = prof.cublas_probe_inplace_dw && in.allow_inplace && is_f32_dw;
    const int lim = std::min(found, std::min(prof.cublas_splitk_sweep_lim, 8));
    int idx_list[9]{};
    int n_sweep = 0;
    for (int i = 0; i < lim; ++i) {
        idx_list[n_sweep++] = i;
    }
    if (best_idx >= lim) {
        idx_list[n_sweep++] = best_idx;
    }
    constexpr std::uint32_t kInplace =
        static_cast<std::uint32_t>(CUBLASLT_REDUCTION_SCHEME_INPLACE);
    const std::uint32_t schemes[2] = {
        static_cast<std::uint32_t>(CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE),
        kInplace,
    };
    for (int si = 0; si < n_sweep; ++si) {
        const auto& base = results[idx_list[si]];
        std::int32_t sk_sup = 0;
        if (base.state != CUBLAS_STATUS_SUCCESS ||
            !get_algo_cap(base.algo, CUBLASLT_ALGO_CAP_SPLITK_SUPPORT, sk_sup) || sk_sup == 0) {
            continue;
        }
        std::uint32_t rmask = 0U;
        if (try_inplace) {
            (void)get_algo_cap(base.algo, CUBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK, rmask);
        }
        const int n_sch = (try_inplace && ((rmask & kInplace) != 0U)) ? 2 : 1;
        for (const std::int32_t sk : grid) {
            for (int ri = 0; ri < n_sch; ++ri) {
                const std::size_t ws_lim =
                    (schemes[ri] ==
                         static_cast<std::uint32_t>(CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE) &&
                     prof.cublas_splitk_max_ws > 0U)
                    ? std::min(in.max_ws, prof.cublas_splitk_max_ws)
                    : in.max_ws;
                cublasLtMatmulAlgo_t cand = base.algo;
                cublasLtMatmulHeuristicResult_t chk{};
                if (!set_algo_cfg(cand, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, sk) ||
                    !set_algo_cfg(cand, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, schemes[ri]) ||
                    !detail::cublas_algo_allowed(cand, in.allow_inplace) ||
                    cublasLtMatmulAlgoCheck(
                        in.handle,
                        in.plan->op_desc,
                        in.plan->a_layout,
                        in.plan->b_layout,
                        in.plan->c_layout,
                        in.plan->d_layout,
                        &cand,
                        &chk
                    ) != CUBLAS_STATUS_SUCCESS ||
                    chk.state != CUBLAS_STATUS_SUCCESS || chk.workspaceSize > ws_lim) {
                    continue;
                }
                float ms = 0.0F;
                if (detail::cublas_time_probe_candidate(
                        in,
                        ev0,
                        ev1,
                        cand,
                        chk.workspaceSize,
                        ms
                    ) &&
                    ms < best_ms) {
                    best_ms = ms;
                    best_algo = cand;
                    best_ws = chk.workspaceSize;
                }
            }
        }
    }
}

void sweep_hopper_clusters(
    const detail::CublasProbeInput& in,
    cudaEvent_t ev0,
    cudaEvent_t ev1,
    const cublasLtMatmulHeuristicResult_t* results,
    int found,
    int best_idx,
    bool reject_streamk,
    float& best_ms,
    cublasLtMatmulAlgo_t& best_algo,
    std::size_t& best_ws
) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    const DeviceProfile& prof = query_device_profile();
    if (!prof.cublas_probe_hopper_clusters || best_idx < 0) {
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
    };
    const int lim = std::min(found, 4);
    int idx_list[5]{};
    int n_sweep = 0;
    for (int i = 0; i < lim; ++i) {
        idx_list[n_sweep++] = i;
    }
    if (best_idx >= lim) {
        idx_list[n_sweep++] = best_idx;
    }
    for (int si = 0; si < n_sweep; ++si) {
        const auto& base = results[idx_list[si]];
        if (base.state != CUBLAS_STATUS_SUCCESS ||
            !detail::cublas_algo_allowed(base.algo, in.allow_inplace) ||
            (reject_streamk && detail::cublas_algo_is_streamk(base.algo, base.workspaceSize))) {
            continue;
        }
        std::uint16_t orig_cluster = 0U;
        std::size_t wsz = 0U;
        (void)cublasLtMatmulAlgoConfigGetAttribute(
            &base.algo,
            CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID,
            &orig_cluster,
            sizeof(orig_cluster),
            &wsz
        );
        for (const std::uint16_t cs : kClusters) {
            if (cs == orig_cluster) {
                continue;
            }
            cublasLtMatmulAlgo_t cand = base.algo;
            cublasLtMatmulHeuristicResult_t chk{};
            if (!set_algo_cfg(cand, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, cs) ||
                cublasLtMatmulAlgoCheck(
                    in.handle,
                    in.plan->op_desc,
                    in.plan->a_layout,
                    in.plan->b_layout,
                    in.plan->c_layout,
                    in.plan->d_layout,
                    &cand,
                    &chk
                ) != CUBLAS_STATUS_SUCCESS ||
                chk.state != CUBLAS_STATUS_SUCCESS || chk.workspaceSize > in.max_ws ||
                (reject_streamk && detail::cublas_algo_is_streamk(cand, chk.workspaceSize))) {
                continue;
            }
            float ms = 0.0F;
            if (detail::cublas_time_probe_candidate(in, ev0, ev1, cand, chk.workspaceSize, ms) &&
                ms < best_ms) {
                best_ms = ms;
                best_algo = cand;
                best_ws = chk.workspaceSize;
            }
        }
    }
#else
    (void)in;
    (void)ev0;
    (void)ev1;
    (void)results;
    (void)found;
    (void)best_idx;
    (void)reject_streamk;
    (void)best_ms;
    (void)best_algo;
    (void)best_ws;
#endif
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
    const bool tall_k_dw = in.key->trans_a && !in.key->trans_b &&
        in.key->k >= prof.cublas_splitk_min_k && in.key->m <= 2048 && in.key->n <= 2048;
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
    ScopedCudaEvent ev0{};
    ScopedCudaEvent ev1{};
    cuda_check(cudaEventCreate(&ev0.ev), "probe event create 0");
    cuda_check(cudaEventCreate(&ev1.ev), "probe event create 1");
    float best_ms = std::numeric_limits<float>::infinity();
    int best_idx = -1;
    for (int i = 0; i < found; ++i) {
        if (results[i].state != CUBLAS_STATUS_SUCCESS || results[i].workspaceSize > in.max_ws ||
            !detail::cublas_algo_allowed(results[i].algo, in.allow_inplace) ||
            (reject_streamk &&
             detail::cublas_algo_is_streamk(results[i].algo, results[i].workspaceSize))) {
            continue;
        }
        float ms = 0.0F;
        if (detail::cublas_time_probe_candidate(
                in,
                ev0.ev,
                ev1.ev,
                results[i].algo,
                results[i].workspaceSize,
                ms
            ) &&
            ms < best_ms) {
            best_ms = ms;
            best_idx = i;
        }
    }
    if (best_idx < 0) {
        return false;
    }
    out_algo = results[best_idx].algo;
    out_ws = results[best_idx].workspaceSize;
    sweep_hopper_clusters(
        in,
        ev0.ev,
        ev1.ev,
        results,
        found,
        best_idx,
        reject_streamk,
        best_ms,
        out_algo,
        out_ws
    );
    sweep_splitk(in, ev0.ev, ev1.ev, results, found, best_idx, best_ms, out_algo, out_ws);
    return true;
}

}  // namespace

CublasLtContext::Impl::Impl(std::size_t ws_bytes, bool allow_inplace_red)
    : workspace_bytes(ws_bytes), allow_inplace(allow_inplace_red) {
    (void)probe_arena_registry();
    detail::cublas_check(cublasLtCreate(&handle), "cublasLtCreate");
    if (workspace_bytes > 0U) {
        cuda_check(cudaMalloc(&workspace, workspace_bytes), "cublasLt workspace cudaMalloc");
    }
}

CublasLtContext::Impl::~Impl() {
    for (auto& [k, p] : plans) {
        p.destroy();
    }
    plans.clear();
    release_probe_arena(this);
    if (fp8_transpose_scratch != nullptr) {
        (void)cudaFree(fp8_transpose_scratch);
        fp8_transpose_scratch = nullptr;
        fp8_transpose_bytes = 0U;
    }
    if (workspace != nullptr) {
        (void)cudaFree(workspace);
        workspace = nullptr;
    }
    if (handle != nullptr) {
        (void)cublasLtDestroy(handle);
        handle = nullptr;
    }
}

void CublasLtContext::Impl::ensure_fp8_transpose_scratch(std::size_t need_bytes) {
    if (need_bytes <= fp8_transpose_bytes) {
        return;
    }
    if (fp8_transpose_scratch != nullptr) {
        (void)cudaFree(fp8_transpose_scratch);
        fp8_transpose_scratch = nullptr;
        fp8_transpose_bytes = 0U;
    }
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
    ScopedPlanCleanup plan_guard{&out};
    const bool fp8 = detail::is_fp8_dtype(key.dtype);
    const bool fp8_out = detail::is_fp8_out_dtype(key.dtype);
    const bool nvfp4 = detail::is_nvfp4_dtype(key.dtype);
    if (nvfp4) {
        if (key.epilogue == GemmEpilogue::GeluAuxBias || key.epilogue == GemmEpilogue::DgeluBgrad ||
            ep_try == GemmEpilogue::GeluAuxBias || ep_try == GemmEpilogue::DgeluBgrad) {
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
                cudaSuccess ||
            cc_major < 12) {
            return false;
        }
#endif
    }
    const cudaDataType_t rm_a_dt = detail::row_major_a_dtype(key.dtype);
    const cudaDataType_t rm_b_dt = detail::row_major_b_dtype(key.dtype);
    const cudaDataType_t out_dt = detail::output_dtype(key.dtype);
    const cudaDataType_t c_bias_dt = fp8_out ? CUDA_R_16BF : out_dt;
    const std::size_t rm_a_bytes = nvfp4 ? 0U : detail::dtype_bytes(rm_a_dt);
    const std::size_t rm_b_bytes = nvfp4 ? 0U : detail::dtype_bytes(rm_b_dt);
    const std::size_t out_elem_bytes = detail::dtype_bytes(out_dt);
    const std::size_t c_bias_elem_bytes = detail::dtype_bytes(c_bias_dt);

    if (!build_plan_descriptors(key, ep_try, out)) {
        return false;
    }

    // Allocate/reuse persistent zeroed probe buffers BEFORE heuristic query so
    // D_SCALE_POINTER, AMAX_D_POINTER, and BIAS_POINTER are present when
    // cuBLASLt filters candidate algorithms (required for FP8 D + AMAX_D).
    const std::size_t a_bytes = nvfp4
        ? ((static_cast<std::size_t>(key.m) * static_cast<std::size_t>(key.k)) / 2U)
        : (static_cast<std::size_t>(key.m) * static_cast<std::size_t>(key.k) * rm_a_bytes);
    const std::size_t b_bytes = nvfp4
        ? ((static_cast<std::size_t>(key.k) * static_cast<std::size_t>(key.n)) / 2U)
        : (static_cast<std::size_t>(key.k) * static_cast<std::size_t>(key.n) * rm_b_bytes);
    const std::size_t d_bytes =
        static_cast<std::size_t>(key.m) * static_cast<std::size_t>(key.n) * out_elem_bytes;
    const std::size_t c_bytes =
        static_cast<std::size_t>(key.m) * static_cast<std::size_t>(key.n) * c_bias_elem_bytes;
    const std::size_t bias_bytes = static_cast<std::size_t>(key.n) * c_bias_elem_bytes;

    ArenaPlanner planner;
    const std::size_t off_a = planner.reserve<std::byte>(a_bytes, 256U);
    const std::size_t off_b = planner.reserve<std::byte>(b_bytes, 256U);
    const std::size_t off_d = planner.reserve<std::byte>(std::max(d_bytes, c_bytes), 256U);
    const std::size_t off_bias = planner.reserve<std::byte>(bias_bytes, 256U);
    const std::size_t off_aux =
        (ep_try == GemmEpilogue::GeluAuxBias || ep_try == GemmEpilogue::DgeluBgrad)
        ? planner.reserve<std::byte>(c_bytes, 256U)
        : 0U;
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
    ScopedStreamSync scratch_sync_guard(stream);
    if (probe_bytes > 0U) {
        cuda_check(cudaMemsetAsync(scratch.raw(), 0, probe_bytes, stream), "zero probe arena");
    }

    const void* probe_a = scratch.at<std::byte>(off_a);
    const void* probe_b = scratch.at<std::byte>(off_b);
    void* probe_d = scratch.at<std::byte>(off_d);
    const void* probe_bias = scratch.at<std::byte>(off_bias);
    void* probe_aux = (ep_try == GemmEpilogue::GeluAuxBias || ep_try == GemmEpilogue::DgeluBgrad)
        ? scratch.at<std::byte>(off_aux)
        : nullptr;
    auto set_p = [&](cublasLtMatmulDescAttributes_t a, const auto& v, const char* w) {
        set_desc_attr(out.op_desc, a, v, w);
    };
    if (nvfp4) {
        const std::uint8_t* sf_a = scratch.at<std::uint8_t>(off_sf_a);
        const std::uint8_t* sf_b = scratch.at<std::uint8_t>(off_sf_b);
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
        const float* sa_p = ps + 0;
        const float* sb_p = ps + 1;
        set_p(CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, sb_p, "probe A_SCALE");
        set_p(CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, sa_p, "probe B_SCALE");
        if (fp8_out) {
            const float* sd_p = ps + 2;
            float* amax_p = ps + 3;
            set_p(CUBLASLT_MATMUL_DESC_D_SCALE_POINTER, sd_p, "probe D_SCALE");
            set_p(CUBLASLT_MATMUL_DESC_AMAX_D_POINTER, amax_p, "probe AMAX_D");
        }
    }
    if (ep_try != GemmEpilogue::Default) {
        set_p(CUBLASLT_MATMUL_DESC_BIAS_POINTER, probe_bias, "probe BIAS");
    }
    if (ep_try == GemmEpilogue::GeluAuxBias || ep_try == GemmEpilogue::DgeluBgrad) {
        set_p(CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER, probe_aux, "probe AUX");
    }

    const detail::CublasProbeInput probe_in{
        handle,
        &key,
        &out,
        probe_a,
        probe_b,
        fp8_out ? nullptr : probe_d,
        probe_d,
        workspace,
        workspace_bytes,
        allow_inplace,
        fast_probe,
        stream,
    };
    const int max_cand = fast_probe ? 8 : 64;
    cublasLtMatmulHeuristicResult_t results[64]{};
    int found =
        detail::cublas_query_heuristics(probe_in, workspace_bytes, false, max_cand, results);
    bool picked = (found > 0) &&
        select_candidate(probe_in, results, found, !allow_inplace, out.algo, out.workspace_bytes);
    if (!picked && !allow_inplace) {
        found = detail::cublas_query_heuristics(probe_in, 0U, true, max_cand, results);
        picked = (found > 0) &&
            select_candidate(probe_in, results, found, false, out.algo, out.workspace_bytes);
    }
    if (!picked) {
        return false;
    }
    out.effective_epilogue = ep_try;
    out.split_gelu = false;
    plan_guard.release();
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
    ScopedPlanCleanup cleanup{&out};
    out.fp8_tn_transpose_a = key.trans_a;
    out.fp8_tn_transpose_b = !key.trans_b;
    ensure_fp8_transpose_scratch(
        detail::fp8_tn_scratch_bytes(key, out.fp8_tn_transpose_a, out.fp8_tn_transpose_b)
    );
    cleanup.release();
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
            "CublasLtContext::gemm called with unprepared GemmKey (" + std::to_string(key.m) + "x" +
            std::to_string(key.n) + "x" + std::to_string(key.k) + ") during CUDA Graph capture"
        );
    }
    detail::CachedPlan plan{};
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
            throw std::runtime_error(
                "cuBLASLt FP32 BIAS probe failed for " + std::to_string(key.m) + "x" +
                std::to_string(key.n) + "x" + std::to_string(key.k)
            );
        }
        plan.split_gelu = true;
    } else if (!try_build_with_fp8_tn_fallback(key, key.epilogue, plan, stream)) {
        if (want_gelu && !detail::is_fp8_out_dtype(key.dtype) &&
            try_build_with_fp8_tn_fallback(key, GemmEpilogue::Bias, plan, stream)) {
            plan.split_gelu = true;
        } else {
            throw std::runtime_error(
                "cuBLASLt found no valid algorithm for " + std::to_string(key.m) + "x" +
                std::to_string(key.n) + "x" + std::to_string(key.k)
            );
        }
    }
    auto [ins, _] = plans.emplace(key, plan);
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
    detail::CachedPlan plan{};
    if (!impl_->try_build_with_fp8_tn_fallback(key, key.epilogue, plan, stream)) {
        return false;
    }
    impl_->plans.emplace(key, plan);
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
        ScopedPlanCleanup dst_guard{&dst};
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
        impl_->plans.emplace(key, dst);
        dst_guard.release();
    }
}

std::size_t CublasLtContext::cached_plan_count() const noexcept {
    return impl_->plans.size();
}

}  // namespace hydra3
