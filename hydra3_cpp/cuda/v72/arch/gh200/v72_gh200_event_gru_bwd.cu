#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "hydra3/v72/arch/gh200_opt.hpp"
#include "v72/arch/gh200/detail/gh200_event_gru_common.cuh"
#include "v72/arch/gh200/detail/gh200_ptx.cuh"
#include "v72/common/event_gru_detail.cuh"
#include "v72_gh200_event_gru_bwd_detail.cuh"

namespace hydra3::v72::gh200 {

__global__ void v72_event_gru_rec_bwd_gh200_kernel(
    EventGruConfig cfg,
    EventGruWeights w,
    EventGruGradViews g,
    EventGruWorkspace ws,
    const Bf16* __restrict__ wh_bf16,
    const std::int32_t* __restrict__ len_perm
);
__global__ void v72_event_bias_reduce_bwd_gh200_kernel(
    int num_rows,
    const float* __restrict__ bias_acc,
    float* __restrict__ d_gru_bx,
    float* __restrict__ d_gru_bh
);
__global__ void v72_event_bwd_prep_bf16_gh200_kernel(EventBwdPrepBf16Args a);
__global__ void v72_event_conv_bwd_gh200_kernel(
    EventGruConfig cfg,
    EventGruWeights w,
    EventGruGradViews g,
    const Bf16* __restrict__ dc2_bf16,
    const std::int32_t* __restrict__ len_perm
);

namespace {

void ensure_event_gru_rec_bwd_smem_gh200(cudaStream_t stream) {
    static std::atomic<std::uint64_t> done_mask{0ULL};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void)cudaGetLastError();
        return;
    }
    const std::uint64_t bit = std::uint64_t{1U} << static_cast<unsigned int>(dev);
    if ((done_mask.load(std::memory_order_relaxed) & bit) != 0ULL) {
        return;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return;
    }
    const cudaError_t e_dyn = cudaFuncSetAttribute(
        v72_event_gru_rec_bwd_gh200_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kBwdDynSmemBytes)
    );
    check_cuda(e_dyn, "v72_event_gru_rec_bwd_gh200_smem");
    if (e_dyn == cudaSuccess) {
        done_mask.fetch_or(bit, std::memory_order_relaxed);
    }
}

}  // namespace

void launch_v72_event_gru_bwd_gh200(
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
    if (cfg.dim != kDim || cfg.conv_k != kConvK || cfg.max_len <= 0 || cfg.max_len > kMaxLen) {
        throw std::invalid_argument(
            "event_gru_bwd_gh200 requires dim=128, conv_k=5, 1<=max_len<=96"
        );
    }
    check_cublas(cublasSetStream(cublas, stream), "event_gru_bwd_gh200_stream");

    const int m = cfg.batch * cfg.max_len;
    const int m_prev = cfg.batch * (cfg.max_len - 1);
    const Sz bd = static_cast<Sz>(cfg.batch) * kDim;
    const Sz md = static_cast<Sz>(m) * kDim;
    const float alpha = 1.0F;
    const float beta_one = 1.0F;
    const float beta_zero = 0.0F;

    const Bf16* c2_bf16 = reinterpret_cast<const Bf16*>(ws.c2_act);
    Bf16* xg_bf16 = reinterpret_cast<Bf16*>(ws.x_gates);
    Bf16* dph_bf16 = reinterpret_cast<Bf16*>(ws.d_pre_h);
    Bf16* nh_bf16 = reinterpret_cast<Bf16*>(ws.nh_or_dc2);
    Bf16* cache_h_bf16 = nh_bf16 + md;

    ScopedStreamBf16 tmp_w{};
    Bf16* wx_bf16 = nullptr;
    Bf16* wh_bf16 = nullptr;
    if (eg_ws_fits_bf16_weights(cfg)) {
        wx_bf16 = xg_bf16 + 3U * md;
        wh_bf16 = dph_bf16 + 3U * md;
    } else {
        tmp_w.alloc(2U * static_cast<Sz>(kDim * k3), stream);
        wx_bf16 = tmp_w.ptr;
        wh_bf16 = tmp_w.ptr + static_cast<Sz>(kDim * k3);
    }

    const Sz ch_elems =
        (m_prev > 0 && v.cache_h != nullptr) ? (static_cast<Sz>(m_prev) * kDim) : 0U;
    const Sz ch16 = ch_elems >> 4U;
    constexpr Sz kW8 = static_cast<Sz>(kDim * k3) >> 3U;
    const Sz max_work = (ch16 > kW8) ? ch16 : kW8;
    const unsigned int need_b = static_cast<unsigned int>((max_work + 255U) / 256U);
    const unsigned int prep_blocks = (need_b < 528U) ? need_b : 528U;
    v72_event_bwd_prep_bf16_gh200_kernel<<<prep_blocks, 256U, 0U, stream>>>(
        {w.gru_wx, w.gru_wh, v.cache_h, wx_bf16, wh_bf16, cache_h_bf16, ch_elems}
    );
    check_cuda(cudaGetLastError(), "v72_event_bwd_prep_bf16_gh200");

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
                wh_bf16 + 2 * kDim,
                CUDA_R_16BF,
                k3,
                cache_h_bf16,
                CUDA_R_16BF,
                kDim,
                &beta_zero,
                nh_bf16 + bd,
                CUDA_R_16BF,
                kDim,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT
            ),
            "v72_event_gru_bwd_gh200_nh_bf16"
        );
    }

    const std::int32_t* len_perm = maybe_sort_event_lens_gh200(cfg, v.event_lens, ws, stream);

    ensure_event_gru_rec_bwd_smem_gh200(stream);
    const unsigned int rec_blocks =
        static_cast<unsigned int>((cfg.batch + kRecGames - 1) / kRecGames);
    v72_event_gru_rec_bwd_gh200_kernel<<<rec_blocks, kRecThreads, kBwdDynSmemBytes, stream>>>(
        cfg,
        w,
        v,
        ws,
        wh_bf16,
        len_perm
    );
    check_cuda(cudaGetLastError(), "v72_event_gru_rec_bwd_gh200");

    v72_event_bias_reduce_bwd_gh200_kernel<<<4U, kDim, 0U, stream>>>(
        static_cast<int>(rec_blocks),
        ws.bias_acc,
        v.d_gru_bx,
        v.d_gru_bh
    );
    check_cuda(cudaGetLastError(), "v72_event_bias_reduce_bwd_gh200");

    check_cublas(
        cublasGemmEx(
            cublas,
            CUBLAS_OP_N,
            CUBLAS_OP_T,
            k3,
            kDim,
            m,
            &alpha,
            xg_bf16,
            CUDA_R_16BF,
            k3,
            c2_bf16,
            CUDA_R_16BF,
            kDim,
            &beta_one,
            v.d_gru_wx,
            CUDA_R_32F,
            k3,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT
        ),
        "v72_event_gru_bwd_gh200_dwx_bf16"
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
                dph_bf16 + static_cast<Sz>(cfg.batch) * k3,
                CUDA_R_16BF,
                k3,
                cache_h_bf16,
                CUDA_R_16BF,
                kDim,
                &beta_one,
                v.d_gru_wh,
                CUDA_R_32F,
                k3,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT
            ),
            "v72_event_gru_bwd_gh200_dwh_bf16"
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
            wx_bf16,
            CUDA_R_16BF,
            k3,
            xg_bf16,
            CUDA_R_16BF,
            k3,
            &beta_zero,
            nh_bf16,
            CUDA_R_16BF,
            kDim,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT
        ),
        "v72_event_gru_bwd_gh200_dc2_bf16"
    );

    const unsigned int need_conv_bwd =
        static_cast<unsigned int>((cfg.batch + kConvBwdGroups - 1) / kConvBwdGroups);
    const unsigned int conv_bwd_blocks = (need_conv_bwd < 264U) ? need_conv_bwd : 264U;
    v72_event_conv_bwd_gh200_kernel<<<conv_bwd_blocks, kConvBwdThreads, 0U, stream>>>(
        cfg,
        w,
        v,
        nh_bf16,
        len_perm
    );
    check_cuda(cudaGetLastError(), "v72_event_conv_bwd_gh200");
}

}  // namespace hydra3::v72::gh200
