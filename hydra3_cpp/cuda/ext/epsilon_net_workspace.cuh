#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "epsilon_net_types.cuh"
#include "ext/epsilon_prism_net_internal.cuh"

namespace hydra3::ext::epsilon_detail {

struct EpsilonNetWorkspace {
    cublasHandle_t cublas = nullptr;
    int max_b = 0;
    int max_t = 0;
    int max_a = 0;
    EpsilonPrecision prec = EpsilonPrecision::Bf16;

    float* pack_f32 = nullptr;
    Bf16* pack_bf16 = nullptr;
    float* g_out = nullptr;
    float* p_out = nullptr;
    float* t_out = nullptr;
    float* e_out = nullptr;
    float* h0 = nullptr;  // [B, kMaxSeq, 256]
    float* h_norm = nullptr;  // [B, kMaxSeq, 256]
    Bf16* h_norm_bf16 = nullptr;
    float* qkv = nullptr;  // [B, kMaxSeq, 384]
    float* attn_f32 = nullptr;  // [B, kMaxSeq, 128]
    Bf16* attn_bf16 = nullptr;
    float* ffn_mid = nullptr;  // [B, kMaxSeq, 512]
    Bf16* ffn_mid_bf16 = nullptr;
    float* h_fixed = nullptr;  // [B, 39, 256]
    float* states = nullptr;  // [B, 39, 256]
    Bf16* states_bf16 = nullptr;

    float* cand_start = nullptr;  // [max_t, 256]
    float* cand_tile = nullptr;  // [max_t, 256]
    Bf16* cand_tile_bf16 = nullptr;
    float* cand_q = nullptr;  // [max_t, 128]
    float* cand_kv = nullptr;  // [B, 39, 256]
    float* cand_attn = nullptr;  // [max_t, 128]
    Bf16* cand_attn_bf16 = nullptr;
    float* cand_ffn = nullptr;  // [max_t, 512]
    Bf16* cand_ffn_bf16 = nullptr;
    float* cand_z = nullptr;  // [max_t, 256]
    float* B_val = nullptr;  // [max_t]

    float* g_in_f32 = nullptr;  // [max_a, 768]
    Bf16* g_in_bf16 = nullptr;
    float* g_hid = nullptr;  // [max_a, 256]
    float* delta_val = nullptr;  // [max_a]

    std::vector<void*> allocs;

    EpsilonNetWorkspace() = default;
    EpsilonNetWorkspace(const EpsilonNetWorkspace&) = delete;
    EpsilonNetWorkspace& operator=(const EpsilonNetWorkspace&) = delete;

    void track_alloc(void* p) {
        try {
            allocs.push_back(p);
        } catch (...) {
            (void)cudaFree(p);
            throw;
        }
    }

    void allocate(int max_batch, EpsilonPrecision p) {
        max_b = max_batch;
        max_t = max_batch * kMaxTransPerGame;
        max_a = max_batch * kMaxActPerGame;
        prec = p;
        eps_ck_bl(cublasCreate(&cublas), "eps cublasCreate");
        const Sz b = static_cast<Sz>(max_b);
        const Sz mt = static_cast<Sz>(max_t);
        const Sz ma = static_cast<Sz>(max_a);
        const bool bf16 = (prec == EpsilonPrecision::Bf16);
        auto mal = [&](auto*& ptr, Sz n) {
            eps_ck(cudaMalloc(&ptr, n * sizeof(*ptr)), "eps ws malloc");
            track_alloc(ptr);
        };
        const Sz max_pack = std::max<Sz>(
            {b * kProjInG,
             b * 4U * kProjInP,
             b * 34U * kProjInT,
             b * kMaxEv * kProjInE,
             mt * kProjInC}
        );
        if (bf16) {
            mal(pack_bf16, max_pack);
            mal(h_norm_bf16, std::max<Sz>(b * kMaxSeq, mt) * kHidden);
            mal(attn_bf16, b * kMaxSeq * kAttnDim);
            mal(ffn_mid_bf16, b * kMaxSeq * kFfn);
            mal(states_bf16, b * kFixed * kHidden);
            mal(cand_tile_bf16, mt * kHidden);
            mal(cand_attn_bf16, mt * kAttnDim);
            mal(cand_ffn_bf16, mt * kFfn);
        } else {
            mal(pack_f32, max_pack);
        }
        mal(g_in_f32, ma * 768U);
        eps_ck(cudaMemset(g_in_f32, 0, ma * 768U * sizeof(float)), "eps ws zero g_in_f32");
        mal(g_out, b * kHidden);
        mal(p_out, b * 4U * kHidden);
        mal(t_out, b * 34U * kHidden);
        mal(e_out, b * kMaxEv * kHidden);
        mal(h0, b * kMaxSeq * kHidden);
        mal(h_norm, std::max<Sz>(b * kMaxSeq, mt) * kHidden);
        mal(qkv, b * kMaxSeq * 384U);
        mal(attn_f32, b * kMaxSeq * kAttnDim);
        mal(ffn_mid, b * kMaxSeq * kFfn);
        mal(h_fixed, b * kFixed * kHidden);
        mal(states, b * kFixed * kHidden);
        mal(cand_start, mt * kHidden);
        mal(cand_tile, mt * kHidden);
        mal(cand_q, mt * kAttnDim);
        mal(cand_kv, b * kFixed * kHidden);
        mal(cand_attn, mt * kAttnDim);
        mal(cand_ffn, mt * kFfn);
        mal(cand_z, mt * kHidden);
        mal(B_val, mt);
        mal(g_hid, ma * kHidden);
        mal(delta_val, ma);
    }

    ~EpsilonNetWorkspace() {
        for (void* p : allocs) {
            if (p != nullptr)
                (void)cudaFree(p);
        }
        if (cublas != nullptr) {
            (void)cublasDestroy(cublas);
            cublas = nullptr;
        }
    }

    void gemm(
        int m_out,
        int n_rows,
        int k_in,
        const EpsilonNetWeights::LinW& w,
        const float* x_f32,
        const Bf16* x_bf16,
        float* y_f32,
        float beta = 0.0F
    ) {
        if (n_rows <= 0)
            return;
        const float alpha = 1.0F;
        if (prec == EpsilonPrecision::Bf16 && x_bf16 != nullptr && w.bf16 != nullptr) {
            eps_ck_bl(
                cublasGemmEx(
                    cublas,
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    m_out,
                    n_rows,
                    k_in,
                    &alpha,
                    w.bf16,
                    CUDA_R_16BF,
                    k_in,
                    x_bf16,
                    CUDA_R_16BF,
                    k_in,
                    &beta,
                    y_f32,
                    CUDA_R_32F,
                    m_out,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP
                ),
                "eps gemm bf16"
            );
        } else {
            const bool use_tf32 =
                (prec == EpsilonPrecision::Tf32) || (prec == EpsilonPrecision::Bf16);
            const cublasComputeType_t ctype =
                use_tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F_PEDANTIC;
            const cublasGemmAlgo_t algo =
                use_tf32 ? CUBLAS_GEMM_DEFAULT_TENSOR_OP : CUBLAS_GEMM_DEFAULT;
            eps_ck_bl(
                cublasGemmEx(
                    cublas,
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    m_out,
                    n_rows,
                    k_in,
                    &alpha,
                    w.f32,
                    CUDA_R_32F,
                    k_in,
                    x_f32,
                    CUDA_R_32F,
                    k_in,
                    &beta,
                    y_f32,
                    CUDA_R_32F,
                    m_out,
                    ctype,
                    algo
                ),
                "eps gemm f32"
            );
        }
    }
};

}  // namespace hydra3::ext::epsilon_detail
