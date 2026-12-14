#pragma once

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "hydra3/v72/arch/gh200_opt.hpp"
#include "hydra3/v72/arch/sm120_opt.hpp"
#include "hydra3/v72/v72_attnres_qk.hpp"
#include "hydra3/v72/v72_model.hpp"

namespace hydra3::v72::detail {

inline void ck_cuda(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
    }
}

inline void ck_blas(cublasStatus_t st, const char* msg) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(
            std::string(msg) + ": cublasStatus=" + std::to_string(static_cast<int>(st))
        );
    }
}

struct LtKey {
    int m, n, k;
    int lda, ldb, ldc;
    int op_a, op_b;
    int type_c;
    int dev;

    bool operator==(const LtKey& o) const noexcept {
        return m == o.m && n == o.n && k == o.k && lda == o.lda && ldb == o.ldb && ldc == o.ldc &&
            op_a == o.op_a && op_b == o.op_b && type_c == o.type_c && dev == o.dev;
    }
};

struct LtKeyHash {
    std::size_t operator()(const LtKey& x) const noexcept {
        constexpr std::size_t kMix = static_cast<std::size_t>(0x9E3779B97F4A7C15ULL);
        std::size_t h = static_cast<std::size_t>(x.m) * kMix;
        h ^= static_cast<std::size_t>(x.n) + kMix + (h << 6U) + (h >> 2U);
        h ^= static_cast<std::size_t>(x.k) + kMix + (h << 6U) + (h >> 2U);
        h ^= static_cast<std::size_t>(x.lda) + kMix + (h << 6U) + (h >> 2U);
        h ^= static_cast<std::size_t>(x.ldb) + kMix + (h << 6U) + (h >> 2U);
        h ^= static_cast<std::size_t>(x.ldc) + kMix + (h << 6U) + (h >> 2U);
        h ^= static_cast<std::size_t>((x.op_a << 5) | (x.op_b << 3) | (x.type_c << 2) | x.dev);
        return h;
    }
};

struct LtPlan {
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool valid = false;
};

struct LtPlanRegistry {
    std::mutex mu;
    std::unordered_map<LtKey, LtPlan, LtKeyHash> plans;
};

inline LtPlanRegistry& lt_plan_registry() {
    // Intentionally immortal to avoid CUDA teardown ordering issues at process exit.
    static auto* reg = new LtPlanRegistry();
    return *reg;
}

// Descriptor- and heuristic-cached cuBLASLt BF16 TensorCore GEMM (32 MiB workspace) -> unlocks
// Hopper sm_90a WGMMA TMA kernels lock-free on GH200/H100 and dispatches sm_120 isolated tuning.
inline void lt_gemm_bf16(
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
    void* c,
    int ldc,
    cudaDataType_t type_c,
    float beta,
    cudaStream_t stream
) {
    if (sm120::v72_use_sm120_opt()) {
        sm120::lt_gemm_bf16_sm120(
            ws,
            op_a,
            op_b,
            m,
            n,
            k,
            a,
            lda,
            b,
            ldb,
            c,
            c,
            ldc,
            type_c,
            beta,
            stream
        );
        return;
    }
    if (gh200::v72_use_gh200_opt()) {
        gh200::lt_gemm_bf16_gh200(
            ws,
            op_a,
            op_b,
            m,
            n,
            k,
            a,
            lda,
            b,
            ldb,
            c,
            c,
            ldc,
            type_c,
            beta,
            stream
        );
        return;
    }

    int dev = 0;
    (void)cudaGetDevice(&dev);
    const LtKey key{
        m,
        n,
        k,
        lda,
        ldb,
        ldc,
        static_cast<int>(op_a),
        static_cast<int>(op_b),
        type_c == CUDA_R_32F ? 1 : 0,
        dev
    };

    thread_local std::unordered_map<LtKey, LtPlan, LtKeyHash> tl_plans;
    LtPlan plan{};
    const auto tl_it = tl_plans.find(key);
    if (tl_it != tl_plans.end()) {
        plan = tl_it->second;
    } else {
        auto& reg = lt_plan_registry();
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
            LtPlan built{};
            ck_blas(
                cublasLtMatmulDescCreate(&built.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F),
                "lt op_desc"
            );
            ck_blas(
                cublasLtMatmulDescSetAttribute(
                    built.op_desc,
                    CUBLASLT_MATMUL_DESC_TRANSA,
                    &op_a,
                    sizeof(op_a)
                ),
                "lt transa"
            );
            ck_blas(
                cublasLtMatmulDescSetAttribute(
                    built.op_desc,
                    CUBLASLT_MATMUL_DESC_TRANSB,
                    &op_b,
                    sizeof(op_b)
                ),
                "lt transb"
            );
            const std::uint64_t a_rows = static_cast<std::uint64_t>(op_a == CUBLAS_OP_N ? m : k);
            const std::uint64_t a_cols = static_cast<std::uint64_t>(op_a == CUBLAS_OP_N ? k : m);
            const std::uint64_t b_rows = static_cast<std::uint64_t>(op_b == CUBLAS_OP_N ? k : n);
            const std::uint64_t b_cols = static_cast<std::uint64_t>(op_b == CUBLAS_OP_N ? n : k);
            ck_blas(
                cublasLtMatrixLayoutCreate(&built.a_desc, CUDA_R_16BF, a_rows, a_cols, lda),
                "lt a_desc"
            );
            ck_blas(
                cublasLtMatrixLayoutCreate(&built.b_desc, CUDA_R_16BF, b_rows, b_cols, ldb),
                "lt b_desc"
            );
            ck_blas(
                cublasLtMatrixLayoutCreate(
                    &built.c_desc,
                    type_c,
                    static_cast<std::uint64_t>(m),
                    static_cast<std::uint64_t>(n),
                    ldc
                ),
                "lt c_desc"
            );
            cublasLtMatmulPreference_t pref = nullptr;
            ck_blas(cublasLtMatmulPreferenceCreate(&pref), "lt pref");
            ck_blas(
                cublasLtMatmulPreferenceSetAttribute(
                    pref,
                    CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                    &ws.cublas_ws_bytes,
                    sizeof(ws.cublas_ws_bytes)
                ),
                "lt pref ws"
            );
            cublasLtMatmulHeuristicResult_t res{};
            int returned = 0;
            const cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
                ws.cublas_lt,
                built.op_desc,
                built.a_desc,
                built.b_desc,
                built.c_desc,
                built.c_desc,
                pref,
                1,
                &res,
                &returned
            );
            (void)cublasLtMatmulPreferenceDestroy(pref);
            if (st == CUBLAS_STATUS_SUCCESS && returned > 0) {
                built.algo = res.algo;
                built.valid = true;
            }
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
        tl_plans.emplace(key, plan);
    }

    const float alpha = 1.0F;
    const cublasStatus_t mst = cublasLtMatmul(
        ws.cublas_lt,
        plan.op_desc,
        &alpha,
        a,
        plan.a_desc,
        b,
        plan.b_desc,
        &beta,
        c,
        plan.c_desc,
        c,
        plan.c_desc,
        plan.valid ? &plan.algo : nullptr,
        ws.cublas_ws,
        ws.cublas_ws_bytes,
        stream
    );
    ck_blas(mst, "v72 lt_gemm_bf16");
}

// Row-major Y[M, N] = X[M, K] @ W[N, K]^T (all BF16, FP32 accumulate).
inline void gemm_fwd_bf16(
    const V72ModelWorkspace& ws,
    int m,
    int n,
    int k,
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    float beta = 0.0F
) {
    lt_gemm_bf16(
        ws,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        n,
        m,
        k,
        w,
        k,
        x,
        k,
        y,
        n,
        CUDA_R_16BF,
        beta,
        ws.active_stream
    );
}

// Row-major Y[M, N] = X[M, K] @ W[N, K]^T + Res[M, N] (sm_120 cuBLASLt fused residual epilogue).
inline void gemm_fwd_bf16_add_res_sm120(
    const V72ModelWorkspace& ws,
    int m,
    int n,
    int k,
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    const __nv_bfloat16* res_in,
    __nv_bfloat16* y_out
) {
    sm120::lt_gemm_bf16_sm120(
        ws,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        n,
        m,
        k,
        w,
        k,
        x,
        k,
        res_in,
        y_out,
        n,
        CUDA_R_16BF,
        1.0F,
        ws.active_stream
    );
}

// Row-major Y[M, N] = X[M, K] @ W[N, K]^T + Res[M, N] (sm_90a GH200 cuBLASLt fused residual).
inline void gemm_fwd_bf16_add_res_gh200(
    const V72ModelWorkspace& ws,
    int m,
    int n,
    int k,
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    const __nv_bfloat16* res_in,
    __nv_bfloat16* y_out
) {
    gh200::lt_gemm_bf16_gh200(
        ws,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        n,
        m,
        k,
        w,
        k,
        x,
        k,
        res_in,
        y_out,
        n,
        CUDA_R_16BF,
        1.0F,
        ws.active_stream
    );
}

// Row-major Y_f32[M, N] = X_bf16[M, K] @ W_bf16[N, K]^T (FP32 output).
inline void gemm_fwd_bf16_to_f32(
    const V72ModelWorkspace& ws,
    int m,
    int n,
    int k,
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    float* y,
    float beta = 0.0F
) {
    lt_gemm_bf16(
        ws,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        n,
        m,
        k,
        w,
        k,
        x,
        k,
        y,
        n,
        CUDA_R_32F,
        beta,
        ws.active_stream
    );
}

// Row-major dX[M, K] = dY[M, N] @ W[N, K] (all BF16).
inline void gemm_dx_bf16(
    const V72ModelWorkspace& ws,
    int m,
    int n,
    int k,
    const __nv_bfloat16* dy,
    const __nv_bfloat16* w,
    __nv_bfloat16* dx,
    float beta = 0.0F
) {
    lt_gemm_bf16(
        ws,
        CUBLAS_OP_N,
        CUBLAS_OP_N,
        k,
        m,
        n,
        w,
        k,
        dy,
        n,
        dx,
        k,
        CUDA_R_16BF,
        beta,
        ws.active_stream
    );
}

// Row-major dW_f32[N, K] += dY_bf16[M, N]^T @ X_bf16[M, K] (FP32 accumulate directly into grad_f32).
inline void gemm_dw_bf16_accum_f32(
    const V72ModelWorkspace& ws,
    int m,
    int n,
    int k,
    const __nv_bfloat16* dy,
    const __nv_bfloat16* x,
    float* dw_f32
) {
    lt_gemm_bf16(
        ws,
        CUBLAS_OP_N,
        CUBLAS_OP_T,
        k,
        n,
        m,
        x,
        k,
        dy,
        n,
        dw_f32,
        k,
        CUDA_R_32F,
        1.0F,
        ws.active_stream
    );
}

// Returns the res_hist slot indices feeding Block AttnRes sublayer `sub` (0..2*D).
inline int attnres_source_slots(int sub, int depth, int out_slots[kV72MaxAttnResSources]) noexcept {
    constexpr int kSubsPerBlk = 2 * kV72LayersPerAttnResBlock;  // 4
    int cnt = 0;
    out_slots[cnt++] = 0;  // stem_norm always slot 0
    if (sub == 2 * depth) {
        for (int s = kSubsPerBlk; s < 2 * depth; s += kSubsPerBlk) {
            if (cnt < kV72MaxAttnResSources) {
                out_slots[cnt++] = s;
            }
        }
        if (cnt < kV72MaxAttnResSources && (2 * depth) > 0) {
            out_slots[cnt++] = 2 * depth;
        }
        return cnt;
    }
    const int blk = sub / kSubsPerBlk;
    for (int k = 1; k <= blk && cnt < kV72MaxAttnResSources; ++k) {
        out_slots[cnt++] = k * kSubsPerBlk;
    }
    if ((sub % kSubsPerBlk) != 0 && cnt < kV72MaxAttnResSources) {
        out_slots[cnt++] = sub;
    }
    return cnt;
}

inline bool is_attnres_block_start(int sub) noexcept {
    constexpr int kSubsPerBlk = 2 * kV72LayersPerAttnResBlock;
    return (sub % kSubsPerBlk) == 0;
}

}  // namespace hydra3::v72::detail
