#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "hydra3/v72/arch/sm120_opt.hpp"
#include "v72/arch/sm120/detail/sm120_event_gru_common.cuh"
#include "v72/common/event_gru_detail.cuh"

namespace hydra3::v72::sm120 {
using namespace hydra3::v72::detail;
using namespace egru_detail;

__global__ void v72_event_gru_rec_bwd_sm120_kernel(
    EventGruConfig cfg,
    EventGruWeights w,
    EventGruGradViews g,
    EventGruWorkspace ws
);
__global__ void v72_event_bias_reduce_bwd_sm120_kernel(
    EventGruConfig cfg,
    const float* __restrict__ bias_acc,
    float* __restrict__ d_gru_bx,
    float* __restrict__ d_gru_bh
);
__global__ void v72_event_conv_bwd_sm120_kernel(
    EventGruConfig cfg,
    EventGruWeights w,
    EventGruGradViews g,
    const float* __restrict__ d_c2_act
);

void launch_v72_event_gru_bwd_sm120(
    cublasHandle_t cublas,
    const EventGruConfig& cfg,
    const EventGruWeights& w,
    const EventGruGradViews& v,
    const EventGruWorkspace& ws,
    cudaStream_t stream
) {
    if (cfg.batch <= 0) {
        return;
    }
    if (cfg.dim != kDim || cfg.conv_k != kConvK || cfg.max_len > kMaxLen) {
        throw std::invalid_argument("event_gru_bwd_sm120 requires dim=128, conv_k=5, max_len<=72");
    }
    check_cublas(cublasSetStream(cublas, stream), "event_gru_bwd_sm120_stream");

    const int m = cfg.batch * cfg.max_len;
    const int m_prev = cfg.batch * (cfg.max_len - 1);
    const Sz bd = static_cast<Sz>(cfg.batch) * kDim;
    const float alpha = 1.0F;
    const float beta_one = 1.0F;
    const float beta_zero = 0.0F;

    if (m_prev > 0) {
        check_cublas(
            cublasGemmEx(
                cublas,
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                kDim,
                m_prev,
                kDim,
                &alpha,
                w.gru_wh + 2 * kDim,
                CUDA_R_32F,
                k3,
                v.cache_h,
                CUDA_R_32F,
                kDim,
                &beta_zero,
                ws.nh_or_dc2 + bd,
                CUDA_R_32F,
                kDim,
                CUBLAS_COMPUTE_32F_FAST_TF32,
                CUBLAS_GEMM_DEFAULT
            ),
            "v72_event_gru_bwd_sm120_nh"
        );
    }

    const unsigned int rec_blocks = static_cast<unsigned int>((cfg.batch + 15) / 16);
    v72_event_gru_rec_bwd_sm120_kernel<<<rec_blocks, kRecThreads, 0U, stream>>>(cfg, w, v, ws);
    check_cuda(cudaGetLastError(), "v72_event_gru_rec_bwd_sm120");

    v72_event_bias_reduce_bwd_sm120_kernel<<<
        static_cast<unsigned int>(4 * kDim),
        256U,
        0U,
        stream>>>(cfg, ws.bias_acc, v.d_gru_bx, v.d_gru_bh);
    check_cuda(cudaGetLastError(), "v72_event_bias_reduce_bwd_sm120");

    check_cublas(
        cublasGemmEx(
            cublas,
            CUBLAS_OP_N,
            CUBLAS_OP_T,
            k3,
            kDim,
            m,
            &alpha,
            ws.x_gates,
            CUDA_R_32F,
            k3,
            ws.c2_act,
            CUDA_R_32F,
            kDim,
            &beta_one,
            v.d_gru_wx,
            CUDA_R_32F,
            k3,
            CUBLAS_COMPUTE_32F_FAST_TF32,
            CUBLAS_GEMM_DEFAULT
        ),
        "v72_event_gru_bwd_sm120_dwx"
    );

    if (m_prev > 0) {
        check_cublas(
            cublasGemmEx(
                cublas,
                CUBLAS_OP_N,
                CUBLAS_OP_T,
                k3,
                kDim,
                m_prev,
                &alpha,
                ws.d_pre_h + static_cast<Sz>(cfg.batch) * k3,
                CUDA_R_32F,
                k3,
                v.cache_h,
                CUDA_R_32F,
                kDim,
                &beta_one,
                v.d_gru_wh,
                CUDA_R_32F,
                k3,
                CUBLAS_COMPUTE_32F_FAST_TF32,
                CUBLAS_GEMM_DEFAULT
            ),
            "v72_event_gru_bwd_sm120_dwh"
        );
    }

    check_cublas(
        cublasGemmEx(
            cublas,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            kDim,
            m,
            k3,
            &alpha,
            w.gru_wx,
            CUDA_R_32F,
            k3,
            ws.x_gates,
            CUDA_R_32F,
            k3,
            &beta_zero,
            ws.nh_or_dc2,
            CUDA_R_32F,
            kDim,
            CUBLAS_COMPUTE_32F_FAST_TF32,
            CUBLAS_GEMM_DEFAULT
        ),
        "v72_event_gru_bwd_sm120_dc2"
    );

    const unsigned int grid_b = static_cast<unsigned int>(cfg.batch);
    v72_event_conv_bwd_sm120_kernel<<<grid_b, kDim, 0U, stream>>>(cfg, w, v, ws.nh_or_dc2);
    check_cuda(cudaGetLastError(), "v72_event_conv_bwd_sm120");
}

}  // namespace hydra3::v72::sm120
