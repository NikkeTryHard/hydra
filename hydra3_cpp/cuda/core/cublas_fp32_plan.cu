#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "detail/cublas_internal.hpp"
#include "hydra3/arena.hpp"

namespace hydra3::detail {

[[nodiscard]] bool is_fp32_or_tf32_dtype(GemmDtype dt) noexcept {
    return dt == GemmDtype::FP32 || dt == GemmDtype::TF32;
}

[[nodiscard]] cublasComputeType_t cublas_compute_type_for(GemmDtype dt) noexcept {
    return (dt == GemmDtype::TF32) ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
}

[[nodiscard]] bool cublas_algo_allowed(
    const cublasLtMatmulAlgo_t& algo,
    bool allow_inplace
) noexcept {
    if (allow_inplace) {
        return true;
    }
    std::uint32_t red = static_cast<std::uint32_t>(CUBLASLT_REDUCTION_SCHEME_NONE);
    std::size_t written = 0U;
    if (cublasLtMatmulAlgoConfigGetAttribute(
            &algo,
            CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
            &red,
            sizeof(red),
            &written
        ) == CUBLAS_STATUS_SUCCESS &&
        red != static_cast<std::uint32_t>(CUBLASLT_REDUCTION_SCHEME_NONE) &&
        red != static_cast<std::uint32_t>(CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE)) {
        return false;
    }
    return true;
}

[[nodiscard]] bool cublas_algo_is_streamk(
    const cublasLtMatmulAlgo_t& algo,
    std::size_t ws_bytes
) noexcept {
    if (ws_bytes == 0U) {
        return false;
    }
    std::int32_t splitk = 1;
    std::size_t written = 0U;
    return !(
        cublasLtMatmulAlgoConfigGetAttribute(
            &algo,
            CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
            &splitk,
            sizeof(splitk),
            &written
        ) == CUBLAS_STATUS_SUCCESS &&
        splitk > 1
    );
}

namespace {

template <typename T>
void set_attr(
    cublasLtMatmulDesc_t desc,
    cublasLtMatmulDescAttributes_t attr,
    const T& val,
    const char* what
) {
    cublas_check(cublasLtMatmulDescSetAttribute(desc, attr, &val, sizeof(val)), what);
}

void make_f32_layout(
    cublasLtMatrixLayout_t* dst,
    std::uint64_t rows,
    std::uint64_t cols,
    const char* what
) {
    cublas_check(
        cublasLtMatrixLayoutCreate(dst, CUDA_R_32F, rows, cols, static_cast<std::int64_t>(rows)),
        what
    );
}

struct ScopedMatmulPref {
    cublasLtMatmulPreference_t pref = nullptr;

    ScopedMatmulPref() = default;

    ~ScopedMatmulPref() noexcept {
        if (pref != nullptr) {
            (void)cublasLtMatmulPreferenceDestroy(pref);
        }
    }

    ScopedMatmulPref(const ScopedMatmulPref&) = delete;
    ScopedMatmulPref& operator=(const ScopedMatmulPref&) = delete;
    ScopedMatmulPref(ScopedMatmulPref&&) = delete;
    ScopedMatmulPref& operator=(ScopedMatmulPref&&) = delete;
};

}  // namespace

[[nodiscard]] bool build_fp32_tf32_descriptors(
    const GemmKey& key,
    GemmEpilogue ep_try,
    std::int32_t sm_count_target,
    CachedPlan& out
) {
    // v7.1 never uses cuBLASLt's approximate tanh GELU epilogue on FP32/TF32;
    // callers invoke standalone exact erff GELU kernels instead.
    if (ep_try != GemmEpilogue::Default && ep_try != GemmEpilogue::Bias) {
        return false;
    }
    cublas_check(
        cublasLtMatmulDescCreate(&out.op_desc, cublas_compute_type_for(key.dtype), CUDA_R_32F),
        "cublasLtMatmulDescCreate FP32/TF32"
    );
    const cublasOperation_t op_a = key.trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    const cublasOperation_t op_b = key.trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
    set_attr(out.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, op_a, "set FP32/TF32 TRANSA");
    set_attr(out.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, op_b, "set FP32/TF32 TRANSB");
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    if (sm_count_target > 0) {
        set_attr(
            out.op_desc,
            CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET,
            sm_count_target,
            "set FP32/TF32 SM_COUNT_TARGET"
        );
    }
#else
    (void)sm_count_target;
#endif
    set_attr(
        out.op_desc,
        CUBLASLT_MATMUL_DESC_EPILOGUE,
        to_cublas_epilogue(ep_try),
        "set FP32/TF32 EPILOGUE"
    );
    if (ep_try == GemmEpilogue::Bias) {
        const cudaDataType_t bias_dt = CUDA_R_32F;
        set_attr(
            out.op_desc,
            CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,
            bias_dt,
            "set FP32/TF32 BIAS_DATA_TYPE"
        );
    }
    const std::uint64_t a_r = static_cast<std::uint64_t>(key.trans_b ? key.k : key.n);
    const std::uint64_t a_c = static_cast<std::uint64_t>(key.trans_b ? key.n : key.k);
    const std::uint64_t b_r = static_cast<std::uint64_t>(key.trans_a ? key.m : key.k);
    const std::uint64_t b_c = static_cast<std::uint64_t>(key.trans_a ? key.k : key.m);
    const std::uint64_t d_r = static_cast<std::uint64_t>(key.n);
    const std::uint64_t d_c = static_cast<std::uint64_t>(key.m);
    make_f32_layout(&out.a_layout, a_r, a_c, "create FP32/TF32 a_layout");
    make_f32_layout(&out.b_layout, b_r, b_c, "create FP32/TF32 b_layout");
    make_f32_layout(&out.c_layout, d_r, d_c, "create FP32/TF32 c_layout");
    make_f32_layout(&out.d_layout, d_r, d_c, "create FP32/TF32 d_layout");
    return true;
}

[[nodiscard]] bool cublas_run_probe_once(
    const CublasProbeInput& in,
    const cublasLtMatmulAlgo_t& algo,
    std::size_t ws_bytes
) noexcept {
    const float alpha = 1.0F;
    const float beta = in.key->accumulate ? 1.0F : 0.0F;
    const cublasStatus_t st = cublasLtMatmul(
        in.handle,
        in.plan->op_desc,
        &alpha,
        in.probe_b,
        in.plan->a_layout,
        in.probe_a,
        in.plan->b_layout,
        &beta,
        in.probe_c,
        in.plan->c_layout,
        in.probe_d,
        in.plan->d_layout,
        &algo,
        in.workspace,
        ws_bytes,
        in.stream
    );
    return st == CUBLAS_STATUS_SUCCESS && cudaGetLastError() == cudaSuccess;
}

[[nodiscard]] bool cublas_time_probe_candidate(
    const CublasProbeInput& in,
    cudaEvent_t ev0,
    cudaEvent_t ev1,
    const cublasLtMatmulAlgo_t& algo,
    std::size_t ws_bytes,
    float& out_ms
) {
    for (int w = 0; w < 3; ++w) {
        if (!cublas_run_probe_once(in, algo, ws_bytes)) {
            (void)cudaStreamSynchronize(in.stream);
            (void)cudaGetLastError();
            return false;
        }
    }
    cuda_check(cudaEventRecord(ev0, in.stream), "probe ev0");
    for (int r = 0; r < 8; ++r) {
        if (!cublas_run_probe_once(in, algo, ws_bytes)) {
            (void)cudaStreamSynchronize(in.stream);
            (void)cudaGetLastError();
            return false;
        }
    }
    cuda_check(cudaEventRecord(ev1, in.stream), "probe ev1");
    if (cudaEventSynchronize(ev1) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    cuda_check(cudaEventElapsedTime(&out_ms, ev0, ev1), "probe elapsed");
    return true;
}

// red_mask uses cublasLtReductionScheme_t bits: CUBLASLT_REDUCTION_SCHEME_MASK (0x7) keeps
// cuBLASLt's default (all reduction schemes), CUBLASLT_REDUCTION_SCHEME_NONE (0) restricts to
// single-pass non-reduction kernels, and CUBLASLT_REDUCTION_SCHEME_INPLACE (1) queries in-place.
[[nodiscard]] int cublas_query_heuristics(
    const CublasProbeInput& in,
    std::size_t max_ws,
    std::uint32_t red_mask,
    int max_cand,
    cublasLtMatmulHeuristicResult_t* results
) {
    ScopedMatmulPref pref_guard;
    cublas_check(cublasLtMatmulPreferenceCreate(&pref_guard.pref), "create pref");
    cublas_check(
        cublasLtMatmulPreferenceSetAttribute(
            pref_guard.pref,
            CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
            &max_ws,
            sizeof(max_ws)
        ),
        "set max ws"
    );
    if (red_mask != static_cast<std::uint32_t>(CUBLASLT_REDUCTION_SCHEME_MASK)) {
        cublas_check(
            cublasLtMatmulPreferenceSetAttribute(
                pref_guard.pref,
                CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                &red_mask,
                sizeof(red_mask)
            ),
            "set red mask"
        );
    }
    int found = 0;
    const cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(
        in.handle,
        in.plan->op_desc,
        in.plan->a_layout,
        in.plan->b_layout,
        in.plan->c_layout,
        in.plan->d_layout,
        pref_guard.pref,
        max_cand,
        results,
        &found
    );
    return (hst == CUBLAS_STATUS_SUCCESS && found > 0) ? found : 0;
}

[[nodiscard]] int cublas_append_unique_heuristics(
    cublasLtMatmulHeuristicResult_t* dst,
    int dst_count,
    int dst_cap,
    const cublasLtMatmulHeuristicResult_t* src,
    int src_count
) noexcept {
    for (int s = 0; s < src_count && dst_count < dst_cap; ++s) {
        if (src[s].state != CUBLAS_STATUS_SUCCESS) {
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

[[nodiscard]] bool cublas_pick_fast_candidate(
    const CublasProbeInput& in,
    const cublasLtMatmulHeuristicResult_t* results,
    int found,
    bool reject_streamk,
    cublasLtMatmulAlgo_t& out_algo,
    std::size_t& out_ws
) noexcept {
    for (int i = 0; i < found; ++i) {
        if (results[i].state != CUBLAS_STATUS_SUCCESS || results[i].workspaceSize > in.max_ws ||
            !cublas_algo_allowed(results[i].algo, in.allow_inplace) ||
            (reject_streamk && cublas_algo_is_streamk(results[i].algo, results[i].workspaceSize))) {
            continue;
        }
        if (cublas_run_probe_once(in, results[i].algo, results[i].workspaceSize) &&
            cudaStreamSynchronize(in.stream) == cudaSuccess && cudaGetLastError() == cudaSuccess) {
            out_algo = results[i].algo;
            out_ws = results[i].workspaceSize;
            return true;
        }
        (void)cudaGetLastError();
    }
    return false;
}

}  // namespace hydra3::detail
