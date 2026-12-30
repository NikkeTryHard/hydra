#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "hydra3/v72/opt_muon_v72.hpp"
#include "opt_muon_v72_detail.cuh"
#include "opt_muon_v72_lt.cuh"

namespace hydra3::v72 {
using namespace opt_muon_detail;

namespace {

struct MuonLtDeviceCtx {
    cublasLtHandle_t handle = nullptr;
    void* ws = nullptr;
    std::size_t ws_bytes = 0U;
};

struct MuonLtKey {
    int m = 0;
    int n = 0;
    int k = 0;
    int lda = 0;
    int ldb = 0;
    int ldc = 0;
    int batch = 0;
    std::int64_t stride_a = 0;
    std::int64_t stride_b = 0;
    std::int64_t stride_c = 0;
    int op_a = 0;
    int op_b = 0;
    int dtype_id = 0;  // 0 = FP32, 1 = BF16
    int compute_id = 0;  // 0 = 32F, 1 = 32F_FAST_TF32
    int has_beta = 0;
    int c_eq_d = 1;
    int dev = 0;

    bool operator==(const MuonLtKey& o) const noexcept {
        return m == o.m && n == o.n && k == o.k && lda == o.lda && ldb == o.ldb && ldc == o.ldc &&
            batch == o.batch && stride_a == o.stride_a && stride_b == o.stride_b &&
            stride_c == o.stride_c && op_a == o.op_a && op_b == o.op_b && dtype_id == o.dtype_id &&
            compute_id == o.compute_id && has_beta == o.has_beta && c_eq_d == o.c_eq_d &&
            dev == o.dev;
    }
};

struct MuonLtKeyHash {
    std::size_t operator()(const MuonLtKey& x) const noexcept {
        constexpr std::size_t kMix = static_cast<std::size_t>(0x9E3779B97F4A7C15ULL);
        std::size_t h = static_cast<std::size_t>(x.m) * kMix;
        auto mix = [&](std::size_t v) noexcept {
            h ^= v + kMix + (h << 6U) + (h >> 2U);
        };
        mix(static_cast<std::size_t>(x.n));
        mix(static_cast<std::size_t>(x.k));
        mix(static_cast<std::size_t>(x.lda));
        mix(static_cast<std::size_t>(x.ldb));
        mix(static_cast<std::size_t>(x.ldc));
        mix(static_cast<std::size_t>(x.batch));
        mix(static_cast<std::size_t>(x.stride_a));
        mix(static_cast<std::size_t>(x.stride_b));
        mix(static_cast<std::size_t>(x.stride_c));
        mix(static_cast<std::size_t>(
            (x.op_a << 12) | (x.op_b << 10) | (x.dtype_id << 8) | (x.compute_id << 6) |
            (x.has_beta << 5) | (x.c_eq_d << 4) | x.dev
        ));
        return h;
    }
};

struct MuonLtStreamKey {
    int dev = 0;
    std::uintptr_t stream_id = 0U;

    bool operator==(const MuonLtStreamKey& o) const noexcept {
        return dev == o.dev && stream_id == o.stream_id;
    }
};

struct MuonLtStreamKeyHash {
    std::size_t operator()(const MuonLtStreamKey& x) const noexcept {
        constexpr std::size_t kMix = static_cast<std::size_t>(0x9E3779B97F4A7C15ULL);
        return (static_cast<std::size_t>(x.dev) * kMix) ^ (x.stream_id + (x.stream_id >> 7U));
    }
};

struct MuonLtPlan {
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatmulAlgo_t algo{};
    std::size_t algo_ws_bytes = 0U;
    bool has_algo = false;
};

struct MuonLtRegistry {
    std::mutex mu;
    std::unordered_map<int, cublasLtHandle_t> dev_handles;
    std::unordered_map<int, int> dev_ws_count;
    std::unordered_map<MuonLtStreamKey, MuonLtDeviceCtx, MuonLtStreamKeyHash> stream_ctxs;
    std::unordered_map<MuonLtKey, MuonLtPlan, MuonLtKeyHash> plans;
};

MuonLtRegistry& muon_lt_registry() {
    // Intentionally immortal to avoid CUDA teardown order issues at process exit.
    static auto* reg = new MuonLtRegistry();
    return *reg;
}

MuonLtDeviceCtx get_muon_lt_dev_ctx(int dev, cudaStream_t stream) {
    const MuonLtStreamKey skey{dev, reinterpret_cast<std::uintptr_t>(stream)};
    thread_local std::unordered_map<MuonLtStreamKey, MuonLtDeviceCtx, MuonLtStreamKeyHash> tl_ctxs;
    const auto tl_it = tl_ctxs.find(skey);
    if (tl_it != tl_ctxs.end()) {
        return tl_it->second;
    }
    auto& reg = muon_lt_registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    const auto it = reg.stream_ctxs.find(skey);
    if (it != reg.stream_ctxs.end()) {
        tl_ctxs.emplace(skey, it->second);
        return it->second;
    }
    cublasLtHandle_t handle = nullptr;
    const auto hit = reg.dev_handles.find(dev);
    if (hit != reg.dev_handles.end()) {
        handle = hit->second;
    } else {
        check_cublas(cublasLtCreate(&handle), "v72_muon_lt_create");
        reg.dev_handles.emplace(dev, handle);
    }
    MuonLtDeviceCtx ctx{};
    ctx.handle = handle;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const bool capturing =
        (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone);
    constexpr int kMaxStreamWsPerDev = 32;
    int& ws_cnt = reg.dev_ws_count[dev];
    if (!capturing && ws_cnt < kMaxStreamWsPerDev) {
        constexpr std::size_t kMuonLtWsBytes = std::size_t{4U} << 20U;
        if (cudaMalloc(&ctx.ws, kMuonLtWsBytes) == cudaSuccess && ctx.ws != nullptr) {
            ctx.ws_bytes = kMuonLtWsBytes;
            ++ws_cnt;
        } else {
            (void)cudaGetLastError();
            ctx.ws = nullptr;
            ctx.ws_bytes = 0U;
        }
    }
    if (!capturing && ctx.ws != nullptr) {
        reg.stream_ctxs.emplace(skey, ctx);
        tl_ctxs.emplace(skey, ctx);
    }
    return ctx;
}

MuonLtPlan build_muon_lt_plan(
    const MuonLtDeviceCtx& ctx,
    const MuonLtKey& key,
    cublasOperation_t op_a,
    cublasOperation_t op_b,
    cudaDataType_t dtype,
    cublasComputeType_t ct
) {
    MuonLtPlan p{};
    check_cublas(cublasLtMatmulDescCreate(&p.op_desc, ct, CUDA_R_32F), "v72_muon_lt_op");
    check_cublas(
        cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof(op_a)),
        "v72_muon_lt_ta"
    );
    check_cublas(
        cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_b, sizeof(op_b)),
        "v72_muon_lt_tb"
    );

    const std::uint64_t a_rows = static_cast<std::uint64_t>(op_a == CUBLAS_OP_N ? key.m : key.k);
    const std::uint64_t a_cols = static_cast<std::uint64_t>(op_a == CUBLAS_OP_N ? key.k : key.m);
    const std::uint64_t b_rows = static_cast<std::uint64_t>(op_b == CUBLAS_OP_N ? key.k : key.n);
    const std::uint64_t b_cols = static_cast<std::uint64_t>(op_b == CUBLAS_OP_N ? key.n : key.k);
    check_cublas(
        cublasLtMatrixLayoutCreate(&p.a_desc, dtype, a_rows, a_cols, key.lda),
        "v72_muon_lt_adesc"
    );
    check_cublas(
        cublasLtMatrixLayoutCreate(&p.b_desc, dtype, b_rows, b_cols, key.ldb),
        "v72_muon_lt_bdesc"
    );
    check_cublas(
        cublasLtMatrixLayoutCreate(
            &p.c_desc,
            dtype,
            static_cast<std::uint64_t>(key.m),
            static_cast<std::uint64_t>(key.n),
            key.ldc
        ),
        "v72_muon_lt_cdesc"
    );
    if (key.batch > 1) {
        const std::int32_t bc = static_cast<std::int32_t>(key.batch);
        check_cublas(
            cublasLtMatrixLayoutSetAttribute(
                p.a_desc,
                CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                &bc,
                sizeof(bc)
            ),
            "v72_muon_lt_abc"
        );
        check_cublas(
            cublasLtMatrixLayoutSetAttribute(
                p.a_desc,
                CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                &key.stride_a,
                sizeof(key.stride_a)
            ),
            "v72_muon_lt_asa"
        );
        check_cublas(
            cublasLtMatrixLayoutSetAttribute(
                p.b_desc,
                CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                &bc,
                sizeof(bc)
            ),
            "v72_muon_lt_bbc"
        );
        check_cublas(
            cublasLtMatrixLayoutSetAttribute(
                p.b_desc,
                CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                &key.stride_b,
                sizeof(key.stride_b)
            ),
            "v72_muon_lt_bsb"
        );
        check_cublas(
            cublasLtMatrixLayoutSetAttribute(
                p.c_desc,
                CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                &bc,
                sizeof(bc)
            ),
            "v72_muon_lt_cbc"
        );
        check_cublas(
            cublasLtMatrixLayoutSetAttribute(
                p.c_desc,
                CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                &key.stride_c,
                sizeof(key.stride_c)
            ),
            "v72_muon_lt_csc"
        );
    }

    cublasLtMatmulPreference_t pref = nullptr;
    check_cublas(cublasLtMatmulPreferenceCreate(&pref), "v72_muon_lt_pref");
    check_cublas(
        cublasLtMatmulPreferenceSetAttribute(
            pref,
            CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
            &ctx.ws_bytes,
            sizeof(ctx.ws_bytes)
        ),
        "v72_muon_lt_pref_ws"
    );
    cublasLtMatmulHeuristicResult_t res{};
    int returned = 0;
    const cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(
        ctx.handle,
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
        res.workspaceSize <= ctx.ws_bytes) {
        p.algo = res.algo;
        p.algo_ws_bytes = res.workspaceSize;
        p.has_algo = true;
    }
    return p;
}

}  // namespace

void run_muon_lt_gemm(const MuonLtGemmArgs& g) {
    const MuonLtDeviceCtx ctx = get_muon_lt_dev_ctx(g.dev, g.stream);
    const MuonLtKey key{
        g.m,
        g.n,
        g.k,
        g.lda,
        g.ldb,
        g.ldc,
        g.batch,
        g.stride_a,
        g.stride_b,
        g.stride_c,
        static_cast<int>(g.op_a),
        static_cast<int>(g.op_b),
        (g.dtype == CUDA_R_16BF) ? 1 : 0,
        (g.ct == CUBLAS_COMPUTE_32F_FAST_TF32) ? 1 : 0,
        (g.beta != 0.0F) ? 1 : 0,
        (g.c == g.d) ? 1 : 0,
        g.dev
    };

    thread_local std::unordered_map<MuonLtKey, MuonLtPlan, MuonLtKeyHash> tl_plans;
    auto tl_it = tl_plans.find(key);
    if (tl_it == tl_plans.end()) {
        auto& reg = muon_lt_registry();
        MuonLtPlan plan{};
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
            MuonLtPlan built = build_muon_lt_plan(ctx, key, g.op_a, g.op_b, g.dtype, g.ct);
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
        tl_it = tl_plans.emplace(key, plan).first;
    }

    const MuonLtPlan& plan = tl_it->second;
    const cublasLtMatmulAlgo_t* algo_ptr =
        (plan.has_algo && plan.algo_ws_bytes <= ctx.ws_bytes) ? &plan.algo : nullptr;
    cublasStatus_t st = cublasLtMatmul(
        ctx.handle,
        plan.op_desc,
        &g.alpha,
        g.a,
        plan.a_desc,
        g.b,
        plan.b_desc,
        &g.beta,
        g.c,
        plan.c_desc,
        g.d,
        plan.c_desc,
        algo_ptr,
        ctx.ws,
        ctx.ws_bytes,
        g.stream
    );
    if (st != CUBLAS_STATUS_SUCCESS && algo_ptr != nullptr) {
        st = cublasLtMatmul(
            ctx.handle,
            plan.op_desc,
            &g.alpha,
            g.a,
            plan.a_desc,
            g.b,
            plan.b_desc,
            &g.beta,
            g.c,
            plan.c_desc,
            g.d,
            plan.c_desc,
            nullptr,
            ctx.ws,
            ctx.ws_bytes,
            g.stream
        );
    }
    if (st != CUBLAS_STATUS_SUCCESS && g.c != g.d && g.beta != 0.0F) {
        check_cuda(
            cudaMemcpyAsync(g.d, g.c, g.d_bytes, cudaMemcpyDeviceToDevice, g.stream),
            "v72_muon_lt_fallback_copy"
        );
        st = cublasLtMatmul(
            ctx.handle,
            plan.op_desc,
            &g.alpha,
            g.a,
            plan.a_desc,
            g.b,
            plan.b_desc,
            &g.beta,
            g.d,
            plan.c_desc,
            g.d,
            plan.c_desc,
            algo_ptr,
            ctx.ws,
            ctx.ws_bytes,
            g.stream
        );
        if (st != CUBLAS_STATUS_SUCCESS && algo_ptr != nullptr) {
            st = cublasLtMatmul(
                ctx.handle,
                plan.op_desc,
                &g.alpha,
                g.a,
                plan.a_desc,
                g.b,
                plan.b_desc,
                &g.beta,
                g.d,
                plan.c_desc,
                g.d,
                plan.c_desc,
                nullptr,
                ctx.ws,
                ctx.ws_bytes,
                g.stream
            );
        }
    }
    check_cublas(st, g.tag);
}

}  // namespace hydra3::v72
