#pragma once

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "ext/mortal_v4_common.cuh"
#include "mortal_net_common.cuh"
#include "mortal_net_weights.cuh"

namespace hydra3::ext::mortal_detail {

struct GemmTnArgs {
    int m_out;
    int n_rows;
    int k_in;
    const float* w_f32;
    const Bf16* w_bf16;
    const float* a_f32;
    const Bf16* a_bf16;
    float* c_f32;
    cudaStream_t stream;
    bool force_lt_nosplitk = false;
};

struct MortalNetWorkspace {
    static constexpr int kNumBuckets = 14;
    static constexpr int kBuckets[kNumBuckets] =
        {16, 32, 64, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096};
    // Hopper GH200 (132 SMs, 96 GB HBM3, 50 MB L2):
    //   - BF16 chunk_cap=384: x_nlc (13.4 MB) + h_nlc_bf16 (6.7 MB) + col_bf16 (20.1 MB) = 40.1 MB
    //     active activations (< 50 MB L2 with ~10 MB headroom for weights/prefetch).
    //   - FP32/TF32 chunk_cap=256: x_nlc (8.9 MB) + h_nlc (8.9 MB) + col_f32 (26.7 MB) = 44.6 MB
    //     active activations (< 50 MB L2, avoiding the 89.1 MB L2 blowout at B=512).
    static constexpr int kNumHopperBuckets = 10;
    static constexpr int kHopperBuckets[kNumHopperBuckets] =
        {4, 8, 16, 32, 64, 128, 192, 256, 384, 512};

    cublasHandle_t cublas = nullptr;
    cublasLtHandle_t cublas_lt = nullptr;
    void* cublas_ws = nullptr;
    Sz cublas_ws_bytes = 0U;
    int max_b = 0;
    int chunk_cap = 0;
    bool is_hopper = false;
    MortalPrecision prec = MortalPrecision::Bf16;

    float* x_nlc = nullptr;  // [chunk_cap, 34, 256] FP32 residual stream
    float* h_nlc = nullptr;  // [chunk_cap, 34, 256] FP32 (when !Bf16)
    Bf16* h_nlc_bf16 = nullptr;  // [chunk_cap, 34, 256] BF16 (2x less DRAM & TMA/WGMMA!)
    float* col_f32 = nullptr;  // [chunk_cap * 34, 3036] (reused for 768!)
    Bf16* col_bf16 =
        nullptr;  // [chunk_cap * 34, 3040] on Hopper BF16 (3036 non-Hopper); reused for 768!
    float* head_conv_out = nullptr;  // [chunk_cap, 34, 32]
    Bf16* head_conv_bf16 = nullptr;  // [chunk_cap, 1088]
    float* phi = nullptr;  // [chunk_cap, 1024]
    float* raw47 = nullptr;  // [chunk_cap, 47]
    int* d_real_b = nullptr;  // [1] real batch count for padded Hopper CUDA Graphs

    // Non-Hopper (RTX 5070 etc.) bucketed CUDA Graph cache
    const void* g_w_id = nullptr;
    const float* g_obs = nullptr;
    const std::uint8_t* g_mask = nullptr;
    float* g_q46 = nullptr;
    std::int32_t* g_act = nullptr;
    cudaGraphExec_t graph_exec[kNumBuckets]{};

    // Hopper-isolated caches: autotuned cublasLt WGMMA plans + multi-chunk/Pass-2 CUDA Graphs
    std::unordered_map<LtShapeKey, LtPlanEntry, LtShapeKeyHash> lt_plans;
    std::unordered_map<HopperGraphKey, cudaGraphExec_t, HopperGraphKeyHash> hopper_graphs;

    MortalNetWorkspace() = default;
    MortalNetWorkspace(const MortalNetWorkspace&) = delete;
    MortalNetWorkspace& operator=(const MortalNetWorkspace&) = delete;

    void allocate(int max_batch, MortalPrecision p) {
        if (max_batch <= 0 || max_batch > 65535) {
            throw std::invalid_argument(
                "MortalNetWorkspace: max_batch must be in [1, 65535], got " +
                std::to_string(max_batch)
            );
        }
        max_b = max_batch;
        prec = p;
        is_hopper = query_is_hopper_device();
        const int hopper_max_chunk =
            (prec == MortalPrecision::Bf16) ? kHopperMaxChunkBf16 : kHopperMaxChunkF32;
        chunk_cap = is_hopper ? std::min(max_b, hopper_max_chunk) : max_b;

        ck_bl(cublasCreate(&cublas), "mortal cublasCreate");
        // Hopper requires >=32 MiB cuBLAS workspace to unlock all sm_90a WGMMA / Stream-K kernels;
        // non-Hopper GPUs keep their exact 16 MiB workspace untouched.
        cublas_ws_bytes = is_hopper ? (32ULL * 1024ULL * 1024ULL) : (16ULL * 1024ULL * 1024ULL);
        ck(cudaMalloc(&cublas_ws, cublas_ws_bytes), "mortal cublas ws");
        ck(cudaMemset(cublas_ws, 0, cublas_ws_bytes), "mortal cublas ws zero");
        ck_bl(cublasSetWorkspace(cublas, cublas_ws, cublas_ws_bytes), "mortal setWorkspace");
        // Create cublasLt unconditionally so Step-4 FP32 Dueling DQN head uses canonical no-splitK
        // CUBLASLT_REDUCTION_SCHEME_NONE on every GPU (BF16 WGMMA plans stay strictly Hopper-only).
        ck_bl(cublasLtCreate(&cublas_lt), "mortal cublasLtCreate");
        // Allocate d_real_b unconditionally so padded CUDA Graph buckets never read/write OOB
        // on either Hopper or non-Hopper GPUs when B < b_pad.
        ck(cudaMalloc(&d_real_b, sizeof(int)), "mortal d_real_b");
        ck(cudaMemset(d_real_b, 0, sizeof(int)), "mortal zero d_real_b");
        const Sz b = static_cast<Sz>(chunk_cap);
        // Zero-initialize workspace activation buffers once at allocation so Hopper TMA WGMMA
        // stores (cublasLtMatmul -> x_nlc/h_nlc_bf16/head_conv_out/phi) and padded CUDA Graph
        // bucket tails pass compute-sanitizer --tool initcheck with 0 errors and zero step tax.
        auto mal_zero = [](auto*& ptr, Sz n) {
            const Sz bytes = n * sizeof(*ptr);
            ck(cudaMalloc(&ptr, bytes), "mortal ws");
            ck(cudaMemset(ptr, 0, bytes), "mortal ws zero");
        };
        mal_zero(x_nlc, b * kLen * kC);
        if (prec == MortalPrecision::Bf16) {
            const Sz stem_col_k = static_cast<Sz>(is_hopper ? kHopperStemKPad : kStemKRaw);
            mal_zero(h_nlc_bf16, b * kLen * kC);
            mal_zero(col_bf16, b * kLen * stem_col_k);
            mal_zero(head_conv_bf16, b * kFlatDim);
        } else {
            mal_zero(h_nlc, b * kLen * kC);
            mal_zero(col_f32, b * kLen * static_cast<Sz>(kStemKRaw));
        }
        mal_zero(head_conv_out, b * kFlatDim);
        mal_zero(phi, b * kFcDim);
        mal_zero(raw47, b * kDqnOut);
    }

    ~MortalNetWorkspace() {
        for (int i = 0; i < kNumBuckets; ++i) {
            if (graph_exec[i] != nullptr) {
                (void)cudaGraphExecDestroy(graph_exec[i]);
                graph_exec[i] = nullptr;
            }
        }
        for (auto& kv : hopper_graphs) {
            if (kv.second != nullptr) {
                (void)cudaGraphExecDestroy(kv.second);
            }
        }
        hopper_graphs.clear();
        for (auto& kv : lt_plans) {
            if (kv.second.c_desc != nullptr) {
                (void)cublasLtMatrixLayoutDestroy(kv.second.c_desc);
            }
            if (kv.second.b_desc != nullptr) {
                (void)cublasLtMatrixLayoutDestroy(kv.second.b_desc);
            }
            if (kv.second.a_desc != nullptr) {
                (void)cublasLtMatrixLayoutDestroy(kv.second.a_desc);
            }
            if (kv.second.op_desc != nullptr) {
                (void)cublasLtMatmulDescDestroy(kv.second.op_desc);
            }
        }
        lt_plans.clear();
        auto fr = [](auto*& p) {
            if (p != nullptr) {
                (void)cudaFree(p);
                p = nullptr;
            }
        };
        fr(d_real_b);
        fr(x_nlc);
        fr(h_nlc);
        fr(h_nlc_bf16);
        fr(col_f32);
        fr(col_bf16);
        fr(head_conv_out);
        fr(head_conv_bf16);
        fr(phi);
        fr(raw47);
        if (cublas_lt != nullptr) {
            (void)cublasLtDestroy(cublas_lt);
            cublas_lt = nullptr;
        }
        if (cublas != nullptr) {
            (void)cublasDestroy(cublas);
            cublas = nullptr;
        }
        fr(cublas_ws);
    }

    bool try_gemm_lt_bf16(
        int m_out,
        int n_rows,
        int k_in,
        const Bf16* w_bf16,
        const Bf16* a_bf16,
        void* c_out,
        bool out_bf16,
        cudaStream_t stream
    );
    void gemm_tn_bf16_out(
        int m_out,
        int n_rows,
        int k_in,
        const Bf16* w_bf16,
        const Bf16* a_bf16,
        Bf16* c_bf16,
        cudaStream_t stream
    );
    bool try_gemm_lt_f32_nosplitk(
        int m_out,
        int n_rows,
        int k_in,
        const float* w_f32,
        const float* a_f32,
        float* c_f32,
        bool use_tf32,
        bool allow_splitk,
        cudaStream_t stream
    );
    void gemm_tn(const GemmTnArgs& a);
};

}  // namespace hydra3::ext::mortal_detail
