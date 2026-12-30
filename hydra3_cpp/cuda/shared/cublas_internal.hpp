#pragma once

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

#include "hydra3/cublas_ctx.hpp"

namespace hydra3 {

namespace detail {

inline void cublas_check(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(
            std::string(what) + " failed (cublasStatus_t=" + std::to_string(static_cast<int>(st)) +
            ")"
        );
    }
}

struct GemmKeyHash {
    [[nodiscard]] std::size_t operator()(const GemmKey& k) const noexcept {
        std::size_t h = static_cast<std::size_t>(k.m);
        h = h * 1315423911U ^ static_cast<std::size_t>(k.n);
        h = h * 1315423911U ^ static_cast<std::size_t>(k.k);
        h = h * 1315423911U ^ (static_cast<std::size_t>(k.dtype) << 8U) ^
            (static_cast<std::size_t>(k.epilogue) << 4U) ^ (k.trans_a ? 1U : 0U) ^
            (k.trans_b ? 2U : 0U) ^ (k.accumulate ? 4U : 0U);
        return h;
    }
};

struct PlanCacheKey {
    GemmKey gemm{};
    std::int32_t sm_count_target = 0;

    [[nodiscard]] bool operator==(const PlanCacheKey&) const noexcept = default;
};

struct PlanCacheKeyHash {
    [[nodiscard]] std::size_t operator()(const PlanCacheKey& k) const noexcept {
        return GemmKeyHash{}(k.gemm) * 1315423911U ^ static_cast<std::size_t>(k.sm_count_target);
    }
};

struct CachedPlan {
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_layout = nullptr;  // cuBLASLt operand A = row-major B
    cublasLtMatrixLayout_t b_layout = nullptr;  // cuBLASLt operand B = row-major A
    cublasLtMatrixLayout_t c_layout = nullptr;
    cublasLtMatrixLayout_t d_layout = nullptr;
    cublasLtMatmulAlgo_t algo{};
    std::size_t workspace_bytes = 0U;
    std::int32_t sm_count_target = 0;
    GemmEpilogue effective_epilogue = GemmEpilogue::Default;
    bool split_gelu = false;  // true if GELU runs via standalone exact-erf kernel after BIAS GEMM
    bool fp8_tn_transpose_a = false;
    bool fp8_tn_transpose_b = false;

    void destroy() noexcept {
        if (op_desc != nullptr) {
            (void)cublasLtMatmulDescDestroy(op_desc);
            op_desc = nullptr;
        }
        if (a_layout != nullptr) {
            (void)cublasLtMatrixLayoutDestroy(a_layout);
            a_layout = nullptr;
        }
        if (b_layout != nullptr) {
            (void)cublasLtMatrixLayoutDestroy(b_layout);
            b_layout = nullptr;
        }
        if (c_layout != nullptr) {
            (void)cublasLtMatrixLayoutDestroy(c_layout);
            c_layout = nullptr;
        }
        if (d_layout != nullptr) {
            (void)cublasLtMatrixLayoutDestroy(d_layout);
            d_layout = nullptr;
        }
    }
};

inline bool is_fp8_dtype(GemmDtype dt) noexcept {
    return dt == GemmDtype::FP8_E4M3_BF16 || dt == GemmDtype::FP8_E5M2_E4M3_BF16 ||
        dt == GemmDtype::FP8_E5M2_E4M3_FP32 || dt == GemmDtype::FP8_E4M3_E4M3;
}

inline bool is_fp8_out_dtype(GemmDtype dt) noexcept {
    return dt == GemmDtype::FP8_E4M3_E4M3;
}

inline bool is_nvfp4_dtype(GemmDtype dt) noexcept {
    return dt == GemmDtype::NVFP4_E2M1_BF16;
}

inline std::size_t nvfp4_scale_tensor_bytes(int outer, int inner) noexcept {
    const std::size_t outer_pad = ((static_cast<std::size_t>(outer) + 127U) / 128U) * 128U;
    const std::size_t inner_pad = ((static_cast<std::size_t>(inner) + 63U) / 64U) * 64U;
    return outer_pad * (inner_pad / 16U);
}

inline cudaDataType_t row_major_a_dtype(GemmDtype dt) noexcept {
    switch (dt) {
        case GemmDtype::FP32:
        case GemmDtype::TF32:
            return CUDA_R_32F;
        case GemmDtype::BF16:
        case GemmDtype::BF16_OUT_FP32:
            return CUDA_R_16BF;
        case GemmDtype::FP8_E4M3_BF16:
        case GemmDtype::FP8_E4M3_E4M3:
            return CUDA_R_8F_E4M3;
        case GemmDtype::FP8_E5M2_E4M3_BF16:
        case GemmDtype::FP8_E5M2_E4M3_FP32:
            return CUDA_R_8F_E5M2;
        case GemmDtype::NVFP4_E2M1_BF16:
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
            return CUDA_R_4F_E2M1;
#else
            return CUDA_R_16BF;
#endif
    }
    return CUDA_R_16BF;
}

inline cudaDataType_t row_major_b_dtype(GemmDtype dt) noexcept {
    switch (dt) {
        case GemmDtype::FP32:
        case GemmDtype::TF32:
            return CUDA_R_32F;
        case GemmDtype::BF16:
        case GemmDtype::BF16_OUT_FP32:
            return CUDA_R_16BF;
        case GemmDtype::FP8_E4M3_BF16:
        case GemmDtype::FP8_E4M3_E4M3:
        case GemmDtype::FP8_E5M2_E4M3_BF16:
        case GemmDtype::FP8_E5M2_E4M3_FP32:
            return CUDA_R_8F_E4M3;
        case GemmDtype::NVFP4_E2M1_BF16:
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
            return CUDA_R_4F_E2M1;
#else
            return CUDA_R_16BF;
#endif
    }
    return CUDA_R_16BF;
}

inline cudaDataType_t output_dtype(GemmDtype dt) noexcept {
    switch (dt) {
        case GemmDtype::FP32:
        case GemmDtype::TF32:
        case GemmDtype::BF16_OUT_FP32:
        case GemmDtype::FP8_E5M2_E4M3_FP32:
            return CUDA_R_32F;
        case GemmDtype::BF16:
        case GemmDtype::FP8_E4M3_BF16:
        case GemmDtype::FP8_E5M2_E4M3_BF16:
        case GemmDtype::NVFP4_E2M1_BF16:
            return CUDA_R_16BF;
        case GemmDtype::FP8_E4M3_E4M3:
            return CUDA_R_8F_E4M3;
    }
    return CUDA_R_16BF;
}

inline std::size_t dtype_bytes(cudaDataType_t dt) noexcept {
    if (dt == CUDA_R_32F) {
        return 4U;
    }
    if (dt == CUDA_R_16BF || dt == CUDA_R_16F) {
        return 2U;
    }
    return 1U;
}

inline cublasLtEpilogue_t to_cublas_epilogue(GemmEpilogue ep) {
    switch (ep) {
        case GemmEpilogue::Default:
            return CUBLASLT_EPILOGUE_DEFAULT;
        case GemmEpilogue::Bias:
            return CUBLASLT_EPILOGUE_BIAS;
        case GemmEpilogue::GeluBias:
            return CUBLASLT_EPILOGUE_GELU_BIAS;
        case GemmEpilogue::GeluAuxBias:
            return CUBLASLT_EPILOGUE_GELU_AUX_BIAS;
        case GemmEpilogue::DgeluBgrad:
            return CUBLASLT_EPILOGUE_DGELU_BGRAD;
    }
    return CUBLASLT_EPILOGUE_DEFAULT;
}

inline std::size_t align_up_256(std::size_t n) noexcept {
    return (n + 255U) & ~std::size_t{255U};
}

inline std::size_t fp8_tn_scratch_bytes(const GemmKey& key, bool ta, bool tb) noexcept {
    std::size_t bytes = 0U;
    if (ta) {
        bytes += align_up_256(static_cast<std::size_t>(key.m) * static_cast<std::size_t>(key.k));
    }
    if (tb) {
        bytes += align_up_256(static_cast<std::size_t>(key.k) * static_cast<std::size_t>(key.n));
    }
    return bytes;
}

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
    ScopeGuard(ScopeGuard&&) = delete;
    ScopeGuard& operator=(ScopeGuard&&) = delete;
};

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
    int dev_id = 0;
    GemmEpilogue ep_try = GemmEpilogue::Default;
    std::int32_t sm_count_target = 0;
};

[[nodiscard]] std::int32_t active_h100_cublas_sm_count_target() noexcept;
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
    std::int32_t sm_count_target,
    CachedPlan& out
);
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
    std::uint32_t red_mask,
    int max_cand,
    cublasLtMatmulHeuristicResult_t* results
);
[[nodiscard]] int cublas_append_unique_heuristics(
    cublasLtMatmulHeuristicResult_t* dst,
    int dst_count,
    int dst_cap,
    const cublasLtMatmulHeuristicResult_t* src,
    int src_count
) noexcept;
[[nodiscard]] bool cublas_pick_fast_candidate(
    const CublasProbeInput& in,
    const cublasLtMatmulHeuristicResult_t* results,
    int found,
    bool reject_streamk,
    cublasLtMatmulAlgo_t& out_algo,
    std::size_t& out_ws
) noexcept;
[[nodiscard]] int cublas_query_plan_heuristics(
    const CublasProbeInput& probe_in,
    cudaDataType_t out_dt,
    cublasLtMatmulHeuristicResult_t* results,
    int max_results
);
[[nodiscard]] bool cublas_select_plan_candidate(
    const CublasProbeInput& in,
    const cublasLtMatmulHeuristicResult_t* results,
    int found,
    bool reject_streamk,
    cublasLtMatmulAlgo_t& out_algo,
    std::size_t& out_ws
);

}  // namespace detail

struct CublasLtContext::Impl {
    int dev_id = -1;
    cublasLtHandle_t handle = nullptr;
    void* workspace = nullptr;
    std::size_t workspace_bytes = 0U;
    void* fp8_transpose_scratch = nullptr;
    std::size_t fp8_transpose_bytes = 0U;
    bool allow_inplace = false;
    bool fast_probe = false;
    std::unordered_map<detail::PlanCacheKey, detail::CachedPlan, detail::PlanCacheKeyHash> plans;

    explicit Impl(std::size_t ws_bytes, bool allow_inplace_red);
    ~Impl();

    void ensure_fp8_transpose_scratch(std::size_t need_bytes);
    bool build_and_probe_plan(
        const GemmKey& key,
        GemmEpilogue ep_try,
        std::int32_t sm_count_target,
        detail::CachedPlan& out,
        cudaStream_t stream
    );
    bool try_build_with_fp8_tn_fallback(
        const GemmKey& key,
        GemmEpilogue ep_try,
        std::int32_t sm_count_target,
        detail::CachedPlan& out,
        cudaStream_t stream
    );
    bool try_build_effective_plan(
        const GemmKey& key,
        std::int32_t sm_count_target,
        detail::CachedPlan& out,
        cudaStream_t stream
    );
    detail::CachedPlan& get_or_prepare(const GemmKey& key, cudaStream_t stream);
};

}  // namespace hydra3
