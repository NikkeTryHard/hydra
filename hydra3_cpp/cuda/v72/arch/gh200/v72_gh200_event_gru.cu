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
#include "v72_gh200_event_gru_detail.cuh"

namespace hydra3::v72::gh200 {

__global__ void v72_event_conv_fwd_gh200_kernel(
    EventGruConfig cfg,
    EventGruWeights w,
    EventGruFwdViews v,
    EventGruWorkspace ws,
    Bf16* __restrict__ wx_bf16,
    const std::int32_t* __restrict__ len_perm
);
__global__ void v72_event_len_sort_single_cta_gh200_kernel(
    const std::int32_t* __restrict__ event_lens,
    std::int32_t* __restrict__ len_perm,
    int batch,
    int max_len
);
__global__ void v72_event_len_hist_gh200_kernel(
    const std::int32_t* __restrict__ event_lens,
    std::int32_t* __restrict__ len_hist,
    int batch,
    int max_len
);
__global__ void v72_event_len_scan_gh200_kernel(std::int32_t* __restrict__ len_hist);
__global__ void v72_event_len_scatter_gh200_kernel(
    const std::int32_t* __restrict__ event_lens,
    std::int32_t* __restrict__ len_off,
    std::int32_t* __restrict__ len_perm,
    int batch,
    int max_len
);
__global__ void v72_event_gru_rec_fwd_gh200_kernel(
    EventGruConfig cfg,
    EventGruWeights w,
    EventGruFwdViews v,
    EventGruWorkspace ws,
    const std::int32_t* __restrict__ len_perm
);

namespace {

void ensure_event_gru_rec_fwd_smem_gh200(cudaStream_t stream) {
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
        v72_event_gru_rec_fwd_gh200_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kFwdDynSmemBytes)
    );
    check_cuda(e_dyn, "v72_event_gru_rec_fwd_gh200_smem");
    if (e_dyn == cudaSuccess) {
        done_mask.fetch_or(bit, std::memory_order_relaxed);
    }
}

}  // namespace

namespace event_gru_detail {

const std::int32_t* maybe_sort_event_lens_gh200(
    const EventGruConfig& cfg,
    const std::int32_t* event_lens,
    const EventGruWorkspace& ws,
    cudaStream_t stream
) {
    if (event_lens == nullptr || ws.len_perm == nullptr || ws.len_hist == nullptr ||
        cfg.batch <= 0) {
        return nullptr;
    }
    if (cfg.batch <= 8192) {
        v72_event_len_sort_single_cta_gh200_kernel<<<1U, 256U, 0U, stream>>>(
            event_lens,
            ws.len_perm,
            cfg.batch,
            cfg.max_len
        );
        check_cuda(cudaGetLastError(), "v72_event_len_sort_single_cta_gh200");
        return ws.len_perm;
    }
    check_cuda(
        cudaMemsetAsync(ws.len_hist, 0, 128U * sizeof(std::int32_t), stream),
        "v72_event_len_hist_zero"
    );
    const int need = (cfg.batch + 255) / 256;
    const unsigned int blocks = static_cast<unsigned int>((need < 528) ? need : 528);
    v72_event_len_hist_gh200_kernel<<<blocks, 256U, 0U, stream>>>(
        event_lens,
        ws.len_hist,
        cfg.batch,
        cfg.max_len
    );
    v72_event_len_scan_gh200_kernel<<<1U, 128U, 0U, stream>>>(ws.len_hist);
    v72_event_len_scatter_gh200_kernel<<<blocks, 256U, 0U, stream>>>(
        event_lens,
        ws.len_hist,
        ws.len_perm,
        cfg.batch,
        cfg.max_len
    );
    check_cuda(cudaGetLastError(), "v72_event_len_sort_multi_cta_gh200");
    return ws.len_perm;
}

}  // namespace event_gru_detail

using namespace event_gru_detail;

void launch_v72_event_gru_fwd_gh200(
    cublasHandle_t cublas,
    const EventGruConfig& cfg,
    const EventGruWeights& w,
    const EventGruFwdViews& v,
    const EventGruWorkspace& ws,
    cudaStream_t stream
) {
    if (cfg.batch <= 0) {
        return;
    }
    if (cfg.dim != kDim || cfg.conv_k != kConvK || cfg.max_len <= 0 || cfg.max_len > kMaxLen) {
        throw std::invalid_argument(
            "event_gru_fwd_gh200 requires dim=128, conv_k=5, 1<=max_len<=96"
        );
    }
    check_cublas(cublasSetStream(cublas, stream), "event_gru_fwd_gh200_stream");

    const int m = cfg.batch * cfg.max_len;
    const Sz md = static_cast<Sz>(m) * kDim;
    const Bf16* c2_bf16 = reinterpret_cast<const Bf16*>(ws.c2_act);
    Bf16* xg_bf16 = reinterpret_cast<Bf16*>(ws.x_gates);
    ScopedStreamBf16 tmp_w{};
    Bf16* wx_bf16 = nullptr;
    if (eg_ws_fits_bf16_weights(cfg)) {
        wx_bf16 = xg_bf16 + 3U * md;
    } else {
        tmp_w.alloc(static_cast<Sz>(kDim * k3), stream);
        wx_bf16 = tmp_w.ptr;
    }

    const std::int32_t* len_perm = maybe_sort_event_lens_gh200(cfg, v.event_lens, ws, stream);

    const unsigned int need_conv =
        static_cast<unsigned int>((cfg.batch + kConvFwdWarps - 1) / kConvFwdWarps);
    const unsigned int conv_blocks = (need_conv < 528U) ? need_conv : 528U;
    v72_event_conv_fwd_gh200_kernel<<<conv_blocks, kConvFwdThreads, 0U, stream>>>(
        cfg,
        w,
        v,
        ws,
        wx_bf16,
        len_perm
    );
    check_cuda(cudaGetLastError(), "v72_event_conv_fwd_gh200");

    const float alpha = 1.0F;
    const float beta = 0.0F;
    check_cublas(
        cublasGemmEx(
            cublas,
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            k3,
            m,
            kDim,
            &alpha,
            wx_bf16,
            CUDA_R_16BF,
            k3,
            c2_bf16,
            CUDA_R_16BF,
            kDim,
            &beta,
            xg_bf16,
            CUDA_R_16BF,
            k3,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT
        ),
        "v72_event_gru_fwd_gh200_wx_bf16"
    );

    ensure_event_gru_rec_fwd_smem_gh200(stream);
    const unsigned int rec_blocks =
        static_cast<unsigned int>((cfg.batch + kRecGames - 1) / kRecGames);
    v72_event_gru_rec_fwd_gh200_kernel<<<rec_blocks, kRecThreads, kFwdDynSmemBytes, stream>>>(
        cfg,
        w,
        v,
        ws,
        len_perm
    );
    check_cuda(cudaGetLastError(), "v72_event_gru_rec_fwd_gh200");
}

}  // namespace hydra3::v72::gh200
