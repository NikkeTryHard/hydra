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

[[nodiscard]] bool algo_allowed(const cublasLtMatmulAlgo_t& algo, bool allow_inplace) noexcept {
    if (allow_inplace) {
        return true;
    }
    std::int32_t splitk = 1;
    std::size_t written = 0U;
    if (cublasLtMatmulAlgoConfigGetAttribute(
            &algo,
            CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
            &splitk,
            sizeof(splitk),
            &written
        ) == CUBLAS_STATUS_SUCCESS &&
        splitk > 1) {
        return false;
    }
    std::uint32_t red = CUBLASLT_REDUCTION_SCHEME_NONE;
    if (cublasLtMatmulAlgoConfigGetAttribute(
            &algo,
            CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
            &red,
            sizeof(red),
            &written
        ) == CUBLAS_STATUS_SUCCESS &&
        red != CUBLASLT_REDUCTION_SCHEME_NONE) {
        return false;
    }
    return true;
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

void build_plan_descriptors(const GemmKey& key, GemmEpilogue ep_try, detail::CachedPlan& out) {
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

    // cuBLASLt is column-major, so the row-major product op(A) times op(B) is
    // expressed by swapping the operands: cuBLASLt's A is the row-major B,
    // and cuBLASLt's B is the row-major A.
    const cublasOperation_t op_a = key.trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    const cublasOperation_t op_b = key.trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
    set_desc_attr(out.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, op_a, "set TRANSA");
    set_desc_attr(out.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, op_b, "set TRANSB");
    if (fp8) {
        // v8.1 lock (H100 + Blackwell parity): disable 14-bit Hopper WGMMA
        // fast accumulation (saves 64x FP8 KL floor; preserves full FP32).
        const std::int8_t fast_accum = 0;
        set_desc_attr(out.op_desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, fast_accum, "set FAST_ACCUM");
    }
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
    if (nvfp4) {
        const cublasLtMatmulMatrixScale_t scale_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        set_desc_attr(
            out.op_desc,
            CUBLASLT_MATMUL_DESC_A_SCALE_MODE,
            scale_mode,
            "set NVFP4 A_SCALE_MODE"
        );
        set_desc_attr(
            out.op_desc,
            CUBLASLT_MATMUL_DESC_B_SCALE_MODE,
            scale_mode,
            "set NVFP4 B_SCALE_MODE"
        );
    }
#else
    (void)nvfp4;
#endif

    const cublasLtEpilogue_t ep = detail::to_cublas_epilogue(ep_try);
    set_desc_attr(out.op_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, ep, "set EPILOGUE");
    if (ep_try != GemmEpilogue::Default) {
        set_desc_attr(
            out.op_desc,
            CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,
            c_bias_dt,
            "set BIAS_DATA_TYPE"
        );
    }
    if (ep_try == GemmEpilogue::GeluAuxBias || ep_try == GemmEpilogue::DgeluBgrad) {
        set_desc_attr(
            out.op_desc,
            CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_DATA_TYPE,
            c_bias_dt,
            "set AUX_DATA_TYPE"
        );
        const std::int64_t aux_ld = static_cast<std::int64_t>(key.n);
        set_desc_attr(out.op_desc, CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD, aux_ld, "set AUX_LD");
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
}

struct ProbeRunArgs {
    cublasLtHandle_t handle = nullptr;
    const detail::CachedPlan* plan = nullptr;
    const void* probe_a = nullptr;
    const void* probe_b = nullptr;
    const void* probe_c = nullptr;
    void* probe_d = nullptr;
    void* workspace = nullptr;
    cudaStream_t stream = nullptr;
    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;
    float alpha = 1.0f;
    float beta = 0.0f;
};

[[nodiscard]] bool time_probe_candidate(
    const ProbeRunArgs& args,
    const cublasLtMatmulAlgo_t& algo,
    std::size_t ws_bytes,
    float& out_ms
) {
    auto run_once = [&]() -> bool {
        const cublasStatus_t st = cublasLtMatmul(
            args.handle,
            args.plan->op_desc,
            &args.alpha,
            args.probe_b,
            args.plan->a_layout,
            args.probe_a,
            args.plan->b_layout,
            &args.beta,
            args.probe_c,
            args.plan->c_layout,
            args.probe_d,
            args.plan->d_layout,
            &algo,
            args.workspace,
            ws_bytes,
            args.stream
        );
        return st == CUBLAS_STATUS_SUCCESS && cudaGetLastError() == cudaSuccess;
    };
    for (int w = 0; w < 3; ++w) {
        if (!run_once()) {
            (void)cudaStreamSynchronize(args.stream);
            (void)cudaGetLastError();
            return false;
        }
    }
    cuda_check(cudaEventRecord(args.ev0, args.stream), "probe ev0");
    constexpr int kProbeIters = 8;
    for (int r = 0; r < kProbeIters; ++r) {
        if (!run_once()) {
            (void)cudaStreamSynchronize(args.stream);
            (void)cudaGetLastError();
            return false;
        }
    }
    cuda_check(cudaEventRecord(args.ev1, args.stream), "probe ev1");
    if (cudaEventSynchronize(args.ev1) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    cuda_check(cudaEventElapsedTime(&out_ms, args.ev0, args.ev1), "probe elapsed");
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

    build_plan_descriptors(key, ep_try, out);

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
    if (nvfp4) {
        const std::uint8_t* sf_a = scratch.at<std::uint8_t>(off_sf_a);
        const std::uint8_t* sf_b = scratch.at<std::uint8_t>(off_sf_b);
        set_desc_attr(
            out.op_desc,
            CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
            sf_b,
            "set probe NVFP4 A_SCALE_POINTER"
        );
        set_desc_attr(
            out.op_desc,
            CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
            sf_a,
            "set probe NVFP4 B_SCALE_POINTER"
        );
    }
    if (fp8) {
        float* probe_scales = scratch.at<float>(off_scales);
        const float ones[4] = {1.0f, 1.0f, 1.0f, 0.0f};
        cuda_check(
            cudaMemcpyAsync(probe_scales, ones, sizeof(ones), cudaMemcpyHostToDevice, stream),
            "init probe FP8 scales"
        );
        const float* sa_p = probe_scales + 0;
        const float* sb_p = probe_scales + 1;
        set_desc_attr(
            out.op_desc,
            CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
            sb_p,
            "set probe A_SCALE_POINTER"
        );
        set_desc_attr(
            out.op_desc,
            CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
            sa_p,
            "set probe B_SCALE_POINTER"
        );
        if (fp8_out) {
            const float* sd_p = probe_scales + 2;
            float* amax_p = probe_scales + 3;
            set_desc_attr(
                out.op_desc,
                CUBLASLT_MATMUL_DESC_D_SCALE_POINTER,
                sd_p,
                "set probe D_SCALE_POINTER"
            );
            set_desc_attr(
                out.op_desc,
                CUBLASLT_MATMUL_DESC_AMAX_D_POINTER,
                amax_p,
                "set probe AMAX_D_POINTER"
            );
        }
    }

    if (ep_try != GemmEpilogue::Default) {
        set_desc_attr(
            out.op_desc,
            CUBLASLT_MATMUL_DESC_BIAS_POINTER,
            probe_bias,
            "set probe BIAS_POINTER"
        );
    }
    if (ep_try == GemmEpilogue::GeluAuxBias || ep_try == GemmEpilogue::DgeluBgrad) {
        set_desc_attr(
            out.op_desc,
            CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER,
            probe_aux,
            "set probe AUX_POINTER"
        );
    }

    cublasLtMatmulPreference_t pref = nullptr;
    detail::cublas_check(cublasLtMatmulPreferenceCreate(&pref), "create pref");
    // In deterministic mode (allow_inplace is false, as in paired evaluation),
    // both split-K and stream-K are disabled by requesting no workspace and no
    // reduction scheme. Every row in a batch then follows the same K-reduction
    // tree no matter which tile it lands in, so two runs differ by exactly zero.
    const std::size_t max_ws_pref = allow_inplace ? workspace_bytes : 0U;
    detail::cublas_check(
        cublasLtMatmulPreferenceSetAttribute(
            pref,
            CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
            &max_ws_pref,
            sizeof(max_ws_pref)
        ),
        "set max ws"
    );
    if (!allow_inplace) {
        const std::uint32_t red_mask = CUBLASLT_REDUCTION_SCHEME_NONE;
        detail::cublas_check(
            cublasLtMatmulPreferenceSetAttribute(
                pref,
                CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                &red_mask,
                sizeof(red_mask)
            ),
            "set red mask"
        );
    }

    const int max_cand = fast_probe ? 8 : 64;
    cublasLtMatmulHeuristicResult_t results[64]{};
    int found = 0;
    const cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(
        handle,
        out.op_desc,
        out.a_layout,
        out.b_layout,
        out.c_layout,
        out.d_layout,
        pref,
        max_cand,
        results,
        &found
    );
    (void)cublasLtMatmulPreferenceDestroy(pref);
    if (hst != CUBLAS_STATUS_SUCCESS || found <= 0) {
        return false;
    }

    const void* probe_c = fp8_out ? nullptr : probe_d;
    const float alpha = 1.0f;
    const float beta = key.accumulate ? 1.0f : 0.0f;
    int best_idx = -1;
    if (fast_probe || !allow_inplace) {
        for (int i = 0; i < found; ++i) {
            if (results[i].state != CUBLAS_STATUS_SUCCESS ||
                results[i].workspaceSize > max_ws_pref ||
                !algo_allowed(results[i].algo, allow_inplace)) {
                continue;
            }
            const cublasStatus_t st = cublasLtMatmul(
                handle,
                out.op_desc,
                &alpha,
                probe_b,
                out.a_layout,
                probe_a,
                out.b_layout,
                &beta,
                probe_c,
                out.c_layout,
                probe_d,
                out.d_layout,
                &results[i].algo,
                workspace,
                results[i].workspaceSize,
                stream
            );
            const cudaError_t sync_err = cudaStreamSynchronize(stream);
            const cudaError_t last_err = cudaGetLastError();
            if (st == CUBLAS_STATUS_SUCCESS && sync_err == cudaSuccess && last_err == cudaSuccess) {
                best_idx = i;
                break;
            }
        }
    } else {
        ScopedCudaEvent ev0{};
        ScopedCudaEvent ev1{};
        cuda_check(cudaEventCreate(&ev0.ev), "probe event create 0");
        cuda_check(cudaEventCreate(&ev1.ev), "probe event create 1");
        const ProbeRunArgs probe_args{
            handle,
            &out,
            probe_a,
            probe_b,
            probe_c,
            probe_d,
            workspace,
            stream,
            ev0.ev,
            ev1.ev,
            alpha,
            beta,
        };
        float best_ms = std::numeric_limits<float>::infinity();
        for (int i = 0; i < found; ++i) {
            if (results[i].state != CUBLAS_STATUS_SUCCESS ||
                results[i].workspaceSize > max_ws_pref ||
                !algo_allowed(results[i].algo, allow_inplace)) {
                continue;
            }
            float ms = 0.0f;
            if (time_probe_candidate(probe_args, results[i].algo, results[i].workspaceSize, ms) &&
                ms < best_ms) {
                best_ms = ms;
                best_idx = i;
            }
        }
        // For tall-K weight-gradient shapes, cuBLASLt's default heuristic split-K
        // factor can underfill or oversubscribe SMs. Sweep explicit split-K factors
        // on the top heuristic candidates plus the initial probe winner.
        const DeviceProfile& prof = query_device_profile();
        if (best_idx >= 0 && key.k >= prof.cublas_splitk_min_k && key.m <= 2048 && key.n <= 2048) {
            cublasLtMatmulAlgo_t best_algo_override = results[best_idx].algo;
            std::size_t best_ws_override = results[best_idx].workspaceSize;
            bool used_override = false;
            constexpr std::int32_t kSplitKGridDefault[] = {2, 3, 4, 6, 8, 12, 16, 24};
            constexpr std::int32_t kSplitKGridG4[] =
                {2, 3, 4, 6, 7, 8, 11, 12, 15, 16, 17, 19, 23, 24, 31, 32, 35, 47, 48};
            const std::span<const std::int32_t> splitk_grid = prof.cublas_use_g4_splitk_grid
                ? std::span<const std::int32_t>(kSplitKGridG4)
                : std::span<const std::int32_t>(kSplitKGridDefault);
            const bool is_fp32_dw =
                (key.dtype == GemmDtype::FP8_E5M2_E4M3_FP32 ||
                 key.dtype == GemmDtype::BF16_OUT_FP32);
            const bool try_inplace = prof.cublas_probe_inplace_dw && allow_inplace && is_fp32_dw;
            const int sweep_lim = std::min(found, std::min(prof.cublas_splitk_sweep_lim, 8));
            int sweep_indices[9]{};
            int n_sweep = 0;
            for (int i = 0; i < sweep_lim; ++i) {
                sweep_indices[n_sweep++] = i;
            }
            if (best_idx >= sweep_lim) {
                sweep_indices[n_sweep++] = best_idx;
            }
            for (int si = 0; si < n_sweep; ++si) {
                const int i = sweep_indices[si];
                if (results[i].state != CUBLAS_STATUS_SUCCESS) {
                    continue;
                }
                std::int32_t splitk_sup = 0;
                std::size_t wsz = 0U;
                if (cublasLtMatmulAlgoCapGetAttribute(
                        &results[i].algo,
                        CUBLASLT_ALGO_CAP_SPLITK_SUPPORT,
                        &splitk_sup,
                        sizeof(splitk_sup),
                        &wsz
                    ) != CUBLAS_STATUS_SUCCESS ||
                    splitk_sup == 0) {
                    continue;
                }
                std::uint32_t red_cap_mask = 0U;
                if (try_inplace) {
                    std::size_t rsz = 0U;
                    if (cublasLtMatmulAlgoCapGetAttribute(
                            &results[i].algo,
                            CUBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK,
                            &red_cap_mask,
                            sizeof(red_cap_mask),
                            &rsz
                        ) != CUBLAS_STATUS_SUCCESS) {
                        red_cap_mask = 0U;
                    }
                }
                constexpr std::uint32_t kRedInplace =
                    static_cast<std::uint32_t>(CUBLASLT_REDUCTION_SCHEME_INPLACE);
                const std::uint32_t schemes[2] = {
                    static_cast<std::uint32_t>(CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE),
                    kRedInplace,
                };
                const int n_schemes = (try_inplace && ((red_cap_mask & kRedInplace) != 0U)) ? 2 : 1;
                for (std::int32_t sk : splitk_grid) {
                    for (int ri = 0; ri < n_schemes; ++ri) {
                        cublasLtMatmulAlgo_t cand = results[i].algo;
                        const std::uint32_t red_scheme = schemes[ri];
                        if (cublasLtMatmulAlgoConfigSetAttribute(
                                &cand,
                                CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
                                &sk,
                                sizeof(sk)
                            ) != CUBLAS_STATUS_SUCCESS ||
                            cublasLtMatmulAlgoConfigSetAttribute(
                                &cand,
                                CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
                                &red_scheme,
                                sizeof(red_scheme)
                            ) != CUBLAS_STATUS_SUCCESS) {
                            continue;
                        }
                        cublasLtMatmulHeuristicResult_t chk{};
                        if (cublasLtMatmulAlgoCheck(
                                handle,
                                out.op_desc,
                                out.a_layout,
                                out.b_layout,
                                out.c_layout,
                                out.d_layout,
                                &cand,
                                &chk
                            ) != CUBLAS_STATUS_SUCCESS ||
                            chk.state != CUBLAS_STATUS_SUCCESS || chk.workspaceSize > max_ws_pref) {
                            continue;
                        }
                        float ms = 0.0f;
                        if (time_probe_candidate(probe_args, cand, chk.workspaceSize, ms) &&
                            ms < best_ms) {
                            best_ms = ms;
                            best_algo_override = cand;
                            best_ws_override = chk.workspaceSize;
                            used_override = true;
                        }
                    }
                }
            }
            if (used_override) {
                results[best_idx].algo = best_algo_override;
                results[best_idx].workspaceSize = best_ws_override;
            }
        }
    }

    if (best_idx < 0) {
        return false;
    }
    out.algo = results[best_idx].algo;
    out.workspace_bytes = results[best_idx].workspaceSize;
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
    const std::size_t max_ws = impl_->allow_inplace ? impl_->workspace_bytes : 0U;
    for (const auto& [key, src] : other.impl_->plans) {
        if (impl_->plans.find(key) != impl_->plans.end()) {
            continue;
        }
        if (src.workspace_bytes > max_ws || !algo_allowed(src.algo, impl_->allow_inplace)) {
            continue;
        }
        detail::CachedPlan dst{};
        ScopedPlanCleanup dst_guard{&dst};
        GemmKey eff = key;
        if (src.fp8_tn_transpose_a || src.fp8_tn_transpose_b) {
            eff.trans_a = false;
            eff.trans_b = true;
        }
        build_plan_descriptors(eff, src.effective_epilogue, dst);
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
