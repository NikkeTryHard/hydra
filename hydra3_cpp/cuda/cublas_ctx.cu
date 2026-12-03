#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/cublas_ctx.hpp"

namespace hydra3 {

namespace {

void cublas_check(cublasStatus_t st, const char* what) {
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

struct CachedPlan {
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_layout = nullptr;  // cuBLASLt operand A = row-major B
    cublasLtMatrixLayout_t b_layout = nullptr;  // cuBLASLt operand B = row-major A
    cublasLtMatrixLayout_t c_layout = nullptr;
    cublasLtMatrixLayout_t d_layout = nullptr;
    cublasLtMatmulAlgo_t algo{};
    std::size_t workspace_bytes = 0U;
    GemmEpilogue effective_epilogue = GemmEpilogue::Default;
    bool split_gelu = false;  // true if GELU runs via standalone exact-erf kernel after BIAS GEMM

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

__device__ __forceinline__ float exact_gelu_f32(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475244f));
}

__global__ void split_gelu_fp32_kernel(
    float* __restrict__ data,
    float* __restrict__ aux,
    std::size_t n
) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    if (idx < n) {
        const float x = data[idx];
        if (aux != nullptr) {
            aux[idx] = x;
        }
        data[idx] = exact_gelu_f32(x);
    }
}

__global__ void split_gelu_bf16_kernel(
    __nv_bfloat16* __restrict__ data,
    __nv_bfloat16* __restrict__ aux,
    std::size_t n
) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    if (idx < n) {
        const __nv_bfloat16 v = data[idx];
        if (aux != nullptr) {
            aux[idx] = v;
        }
        data[idx] = __float2bfloat16(exact_gelu_f32(__bfloat162float(v)));
    }
}

cublasLtEpilogue_t to_cublas_epilogue(GemmEpilogue ep) {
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

}  // namespace

struct CublasLtContext::Impl {
    cublasLtHandle_t handle = nullptr;
    void* workspace = nullptr;
    std::size_t workspace_bytes = 0U;
    bool allow_inplace = false;
    bool fast_probe = false;
    std::unordered_map<GemmKey, CachedPlan, GemmKeyHash> plans;

    explicit Impl(std::size_t ws_bytes, bool allow_inplace_red)
        : workspace_bytes(ws_bytes), allow_inplace(allow_inplace_red) {
        cublas_check(cublasLtCreate(&handle), "cublasLtCreate");
        if (workspace_bytes > 0U) {
            cuda_check(cudaMalloc(&workspace, workspace_bytes), "cublasLt workspace cudaMalloc");
        }
    }

    ~Impl() {
        for (auto& [k, p] : plans) {
            p.destroy();
        }
        plans.clear();
        if (workspace != nullptr) {
            (void)cudaFree(workspace);
            workspace = nullptr;
        }
        if (handle != nullptr) {
            (void)cublasLtDestroy(handle);
            handle = nullptr;
        }
    }

    bool build_and_probe_plan(
        const GemmKey& key,
        GemmEpilogue ep_try,
        CachedPlan& out,
        cudaStream_t stream
    ) {
        out.destroy();
        const cudaDataType_t in_dt = (key.dtype == GemmDtype::FP32) ? CUDA_R_32F : CUDA_R_16BF;
        const cudaDataType_t out_dt = (key.dtype == GemmDtype::BF16) ? CUDA_R_16BF : CUDA_R_32F;
        const std::size_t in_elem_bytes = (in_dt == CUDA_R_16BF) ? 2U : 4U;
        const std::size_t out_elem_bytes = (out_dt == CUDA_R_16BF) ? 2U : 4U;

        cublas_check(
            cublasLtMatmulDescCreate(&out.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F),
            "cublasLtMatmulDescCreate"
        );

        // cuBLASLt is column-major, so the row-major product op(A) times op(B) is
        // expressed by swapping the operands: cuBLASLt's A is the row-major B,
        // and cuBLASLt's B is the row-major A.
        const cublasOperation_t op_a = key.trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
        const cublasOperation_t op_b = key.trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
        cublas_check(
            cublasLtMatmulDescSetAttribute(
                out.op_desc,
                CUBLASLT_MATMUL_DESC_TRANSA,
                &op_a,
                sizeof(op_a)
            ),
            "set TRANSA"
        );
        cublas_check(
            cublasLtMatmulDescSetAttribute(
                out.op_desc,
                CUBLASLT_MATMUL_DESC_TRANSB,
                &op_b,
                sizeof(op_b)
            ),
            "set TRANSB"
        );

        const cublasLtEpilogue_t ep = to_cublas_epilogue(ep_try);
        cublas_check(
            cublasLtMatmulDescSetAttribute(
                out.op_desc,
                CUBLASLT_MATMUL_DESC_EPILOGUE,
                &ep,
                sizeof(ep)
            ),
            "set EPILOGUE"
        );
        if (ep_try != GemmEpilogue::Default) {
            cublas_check(
                cublasLtMatmulDescSetAttribute(
                    out.op_desc,
                    CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,
                    &out_dt,
                    sizeof(out_dt)
                ),
                "set BIAS_DATA_TYPE"
            );
        }
        if (ep_try == GemmEpilogue::GeluAuxBias || ep_try == GemmEpilogue::DgeluBgrad) {
            cublas_check(
                cublasLtMatmulDescSetAttribute(
                    out.op_desc,
                    CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_DATA_TYPE,
                    &out_dt,
                    sizeof(out_dt)
                ),
                "set AUX_DATA_TYPE"
            );
            const std::int64_t aux_ld = static_cast<std::int64_t>(key.n);
            cublas_check(
                cublasLtMatmulDescSetAttribute(
                    out.op_desc,
                    CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD,
                    &aux_ld,
                    sizeof(aux_ld)
                ),
                "set AUX_LD"
            );
        }

        // Physical col-major dimensions of row-major B (cuBLASLt A) and row-major A (cuBLASLt B):
        const std::uint64_t a_rows = static_cast<std::uint64_t>(key.trans_b ? key.k : key.n);
        const std::uint64_t a_cols = static_cast<std::uint64_t>(key.trans_b ? key.n : key.k);
        const std::uint64_t b_rows = static_cast<std::uint64_t>(key.trans_a ? key.m : key.k);
        const std::uint64_t b_cols = static_cast<std::uint64_t>(key.trans_a ? key.k : key.m);
        const std::uint64_t d_rows = static_cast<std::uint64_t>(key.n);
        const std::uint64_t d_cols = static_cast<std::uint64_t>(key.m);

        cublas_check(
            cublasLtMatrixLayoutCreate(
                &out.a_layout,
                in_dt,
                a_rows,
                a_cols,
                static_cast<std::int64_t>(a_rows)
            ),
            "create a_layout"
        );
        cublas_check(
            cublasLtMatrixLayoutCreate(
                &out.b_layout,
                in_dt,
                b_rows,
                b_cols,
                static_cast<std::int64_t>(b_rows)
            ),
            "create b_layout"
        );
        cublas_check(
            cublasLtMatrixLayoutCreate(
                &out.c_layout,
                out_dt,
                d_rows,
                d_cols,
                static_cast<std::int64_t>(d_rows)
            ),
            "create c_layout"
        );
        cublas_check(
            cublasLtMatrixLayoutCreate(
                &out.d_layout,
                out_dt,
                d_rows,
                d_cols,
                static_cast<std::int64_t>(d_rows)
            ),
            "create d_layout"
        );

        cublasLtMatmulPreference_t pref = nullptr;
        cublas_check(cublasLtMatmulPreferenceCreate(&pref), "create pref");
        // In deterministic mode (allow_inplace is false, as in paired evaluation),
        // both split-K and stream-K are disabled by requesting no workspace and no
        // reduction scheme. Every row in a batch then follows the same K-reduction
        // tree no matter which tile it lands in, so two runs differ by exactly zero.
        const std::size_t max_ws_pref = allow_inplace ? workspace_bytes : 0U;
        cublas_check(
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
            cublas_check(
                cublasLtMatmulPreferenceSetAttribute(
                    pref,
                    CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                    &red_mask,
                    sizeof(red_mask)
                ),
                "set red mask"
            );
        }

        const int max_cand = fast_probe ? 8 : 32;
        cublasLtMatmulHeuristicResult_t results[32]{};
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
            out.destroy();
            return false;
        }

        // Allocate temporary zeroed probe buffers so every heuristic candidate is
        // empirically verified on sm_120 (guards against h[0] INTERNAL_ERROR).
        const std::size_t a_bytes =
            static_cast<std::size_t>(key.m) * static_cast<std::size_t>(key.k) * in_elem_bytes;
        const std::size_t b_bytes =
            static_cast<std::size_t>(key.k) * static_cast<std::size_t>(key.n) * in_elem_bytes;
        const std::size_t d_bytes =
            static_cast<std::size_t>(key.m) * static_cast<std::size_t>(key.n) * out_elem_bytes;
        const std::size_t bias_bytes = static_cast<std::size_t>(key.n) * out_elem_bytes;

        ArenaPlanner planner;
        const std::size_t off_a = planner.reserve<std::byte>(a_bytes, 256U);
        const std::size_t off_b = planner.reserve<std::byte>(b_bytes, 256U);
        const std::size_t off_d = planner.reserve<std::byte>(d_bytes, 256U);
        const std::size_t off_bias = planner.reserve<std::byte>(bias_bytes, 256U);
        const std::size_t off_aux =
            (ep_try == GemmEpilogue::GeluAuxBias || ep_try == GemmEpilogue::DgeluBgrad)
            ? planner.reserve<std::byte>(d_bytes, 256U)
            : 0U;
        GpuArena scratch(planner.total_bytes(256U));
        scratch.zero_async(stream);

        const void* probe_a = scratch.at<std::byte>(off_a);
        const void* probe_b = scratch.at<std::byte>(off_b);
        void* probe_d = scratch.at<std::byte>(off_d);
        const void* probe_bias = scratch.at<std::byte>(off_bias);
        void* probe_aux =
            (ep_try == GemmEpilogue::GeluAuxBias || ep_try == GemmEpilogue::DgeluBgrad)
            ? scratch.at<std::byte>(off_aux)
            : nullptr;

        if (ep_try != GemmEpilogue::Default) {
            cublas_check(
                cublasLtMatmulDescSetAttribute(
                    out.op_desc,
                    CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                    &probe_bias,
                    sizeof(probe_bias)
                ),
                "set probe BIAS_POINTER"
            );
        }
        if (ep_try == GemmEpilogue::GeluAuxBias || ep_try == GemmEpilogue::DgeluBgrad) {
            cublas_check(
                cublasLtMatmulDescSetAttribute(
                    out.op_desc,
                    CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER,
                    &probe_aux,
                    sizeof(probe_aux)
                ),
                "set probe AUX_POINTER"
            );
        }

        const float alpha = 1.0f;
        const float beta = key.accumulate ? 1.0f : 0.0f;
        auto algo_allowed = [&](const cublasLtMatmulAlgo_t& algo) -> bool {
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
        };
        int best_idx = -1;
        if (fast_probe || !allow_inplace) {
            for (int i = 0; i < found; ++i) {
                if (results[i].state != CUBLAS_STATUS_SUCCESS ||
                    results[i].workspaceSize > max_ws_pref || !algo_allowed(results[i].algo)) {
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
                    probe_d,
                    out.c_layout,
                    probe_d,
                    out.d_layout,
                    &results[i].algo,
                    workspace,
                    results[i].workspaceSize,
                    stream
                );
                if (st == CUBLAS_STATUS_SUCCESS && cudaGetLastError() == cudaSuccess) {
                    best_idx = i;
                    break;
                }
            }
            cuda_check(cudaStreamSynchronize(stream), "fast probe sync");
        } else {
            cudaEvent_t ev0 = nullptr;
            cudaEvent_t ev1 = nullptr;
            cuda_check(cudaEventCreate(&ev0), "probe event create 0");
            cuda_check(cudaEventCreate(&ev1), "probe event create 1");
            float best_ms = std::numeric_limits<float>::infinity();
            for (int i = 0; i < found; ++i) {
                if (results[i].state != CUBLAS_STATUS_SUCCESS ||
                    results[i].workspaceSize > max_ws_pref || !algo_allowed(results[i].algo)) {
                    continue;
                }
                // Validate the candidate and warm up the clocks before timing it.
                bool ok = true;
                for (int w = 0; w < 3; ++w) {
                    const cublasStatus_t st = cublasLtMatmul(
                        handle,
                        out.op_desc,
                        &alpha,
                        probe_b,
                        out.a_layout,
                        probe_a,
                        out.b_layout,
                        &beta,
                        probe_d,
                        out.c_layout,
                        probe_d,
                        out.d_layout,
                        &results[i].algo,
                        workspace,
                        results[i].workspaceSize,
                        stream
                    );
                    if (st != CUBLAS_STATUS_SUCCESS || cudaGetLastError() != cudaSuccess) {
                        ok = false;
                        break;
                    }
                }
                if (!ok) {
                    continue;
                }
                cuda_check(cudaEventRecord(ev0, stream), "probe ev0");
                constexpr int kProbeIters = 8;
                for (int r = 0; r < kProbeIters; ++r) {
                    if (cublasLtMatmul(
                            handle,
                            out.op_desc,
                            &alpha,
                            probe_b,
                            out.a_layout,
                            probe_a,
                            out.b_layout,
                            &beta,
                            probe_d,
                            out.c_layout,
                            probe_d,
                            out.d_layout,
                            &results[i].algo,
                            workspace,
                            results[i].workspaceSize,
                            stream
                        ) != CUBLAS_STATUS_SUCCESS) {
                        ok = false;
                        break;
                    }
                }
                cuda_check(cudaEventRecord(ev1, stream), "probe ev1");
                cuda_check(cudaEventSynchronize(ev1), "probe sync");
                if (!ok) {
                    continue;
                }
                float ms = 0.0f;
                cuda_check(cudaEventElapsedTime(&ms, ev0, ev1), "probe elapsed");
                if (ms < best_ms) {
                    best_ms = ms;
                    best_idx = i;
                }
            }
            (void)cudaEventDestroy(ev0);
            (void)cudaEventDestroy(ev1);
        }

        if (best_idx < 0) {
            out.destroy();
            return false;
        }
        out.algo = results[best_idx].algo;
        out.workspace_bytes = results[best_idx].workspaceSize;
        out.effective_epilogue = ep_try;
        out.split_gelu = false;
        return true;
    }

    CachedPlan& get_or_prepare(const GemmKey& key, cudaStream_t stream) {
        auto it = plans.find(key);
        if (it != plans.end()) {
            return it->second;
        }
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
            cap != cudaStreamCaptureStatusNone) {
            throw std::runtime_error(
                "CublasLtContext::gemm called with unprepared GemmKey (" + std::to_string(key.m) +
                "x" + std::to_string(key.n) + "x" + std::to_string(key.k) +
                ") during CUDA Graph capture"
            );
        }
        CachedPlan plan{};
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
        } else if (!build_and_probe_plan(key, key.epilogue, plan, stream)) {
            if (want_gelu && build_and_probe_plan(key, GemmEpilogue::Bias, plan, stream)) {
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
};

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
    CachedPlan plan{};
    if (!impl_->build_and_probe_plan(key, key.epilogue, plan, stream)) {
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

void CublasLtContext::gemm(
    const GemmKey& key,
    const void* a,
    const void* b,
    void* d,
    const void* bias,
    void* aux,
    cudaStream_t stream
) {
    if (key.m <= 0 || key.n <= 0 || key.k <= 0) {
        return;
    }
    CachedPlan& plan = impl_->get_or_prepare(key, stream);

    if (plan.effective_epilogue != GemmEpilogue::Default) {
        if (bias == nullptr) {
            throw std::invalid_argument("CublasLtContext::gemm bias pointer is null");
        }
        cublas_check(
            cublasLtMatmulDescSetAttribute(
                plan.op_desc,
                CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                &bias,
                sizeof(bias)
            ),
            "set runtime BIAS_POINTER"
        );
    }
    if (plan.effective_epilogue == GemmEpilogue::GeluAuxBias ||
        plan.effective_epilogue == GemmEpilogue::DgeluBgrad) {
        if (aux == nullptr) {
            throw std::invalid_argument("CublasLtContext::gemm aux pointer is null");
        }
        cublas_check(
            cublasLtMatmulDescSetAttribute(
                plan.op_desc,
                CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER,
                &aux,
                sizeof(aux)
            ),
            "set runtime AUX_POINTER"
        );
    }

    const float alpha = 1.0f;
    const float beta = key.accumulate ? 1.0f : 0.0f;
    cublas_check(
        cublasLtMatmul(
            impl_->handle,
            plan.op_desc,
            &alpha,
            b,
            plan.a_layout,
            a,
            plan.b_layout,
            &beta,
            d,
            plan.c_layout,
            d,
            plan.d_layout,
            &plan.algo,
            impl_->workspace,
            plan.workspace_bytes,
            stream
        ),
        "cublasLtMatmul"
    );

    if (plan.split_gelu) {
        const std::size_t total = static_cast<std::size_t>(key.m) * static_cast<std::size_t>(key.n);
        constexpr unsigned int kThreads = 256U;
        const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1U) / kThreads);
        if (key.dtype == GemmDtype::FP32) {
            split_gelu_fp32_kernel<<<blocks, kThreads, 0, stream>>>(
                static_cast<float*>(d),
                static_cast<float*>(aux),
                total
            );
        } else {
            split_gelu_bf16_kernel<<<blocks, kThreads, 0, stream>>>(
                static_cast<__nv_bfloat16*>(d),
                static_cast<__nv_bfloat16*>(aux),
                total
            );
        }
    }
}

std::size_t CublasLtContext::cached_plan_count() const noexcept {
    return impl_->plans.size();
}

}  // namespace hydra3
