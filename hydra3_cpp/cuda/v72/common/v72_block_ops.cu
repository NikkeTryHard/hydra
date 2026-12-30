#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "hydra3/v72/v72_block_ops.hpp"
#include "v72_block_ops_detail.cuh"

namespace hydra3::v72 {

using namespace block_ops_detail;

__global__ void v72_rmsnorm_fwd_kernel(RmsNormV72Config cfg, RmsNormV72FwdViews v);
__global__ void v72_rmsnorm_bwd_kernel(RmsNormV72Config cfg, RmsNormV72BwdViews v);
__global__ void v72_swiglu_fwd_f512_kernel(SwiGluV72Config cfg, SwiGluV72Views v);
__global__ void v72_swiglu_bwd_f512_kernel(SwiGluV72Config cfg, SwiGluV72Views v);
__global__ void v72_swiglu_fwd_vec8_kernel(SwiGluV72Config cfg, SwiGluV72Views v);
__global__ void v72_swiglu_bwd_vec8_kernel(SwiGluV72Config cfg, SwiGluV72Views v);
__global__ void v72_swiglu_fwd_kernel(SwiGluV72Config cfg, SwiGluV72Views v);
__global__ void v72_swiglu_bwd_kernel(SwiGluV72Config cfg, SwiGluV72Views v);
__global__ void v72_stem_fuse_add_vec8_kernel(StemFuseV72Config cfg, StemFuseV72Views v);
__global__ void v72_stem_fuse_add_kernel(StemFuseV72Config cfg, StemFuseV72Views v);
__global__ void v72_distill_kl_loss_bwd_kernel(DistillKlV72Config cfg, DistillKlV72Views v);

void launch_v72_rmsnorm_fwd(
    const RmsNormV72Config& cfg,
    const RmsNormV72FwdViews& v,
    cudaStream_t stream
) {
    if (cfg.rows <= 0) {
        return;
    }
    if ((cfg.width & 7) != 0 || cfg.width <= 0 || cfg.width > kMaxWidth) {
        throw std::invalid_argument("v72_rmsnorm_fwd requires width in (0, 1024] multiple of 8");
    }
    const unsigned int blocks =
        static_cast<unsigned int>((cfg.rows + kWarpsPerBlk - 1) / kWarpsPerBlk);
    v72_rmsnorm_fwd_kernel<<<blocks, kBlkThreads, 0U, stream>>>(cfg, v);
    check_cuda(cudaGetLastError(), "v72_rmsnorm_fwd");
}

void launch_v72_rmsnorm_bwd(
    const RmsNormV72Config& cfg,
    const RmsNormV72BwdViews& v,
    cudaStream_t stream
) {
    if (cfg.rows <= 0) {
        return;
    }
    if ((cfg.width & 7) != 0 || cfg.width <= 0 || cfg.width > kMaxWidth) {
        throw std::invalid_argument("v72_rmsnorm_bwd requires width in (0, 1024] multiple of 8");
    }
    const unsigned int blocks =
        static_cast<unsigned int>((cfg.rows + kWarpsPerBlk - 1) / kWarpsPerBlk);
    v72_rmsnorm_bwd_kernel<<<blocks, kBlkThreads, 0U, stream>>>(cfg, v);
    check_cuda(cudaGetLastError(), "v72_rmsnorm_bwd");
}

void launch_v72_swiglu_fwd(
    const SwiGluV72Config& cfg,
    const SwiGluV72Views& v,
    cudaStream_t stream
) {
    if (cfg.rows <= 0) {
        return;
    }
    if ((cfg.ff & 1) != 0 || cfg.ff <= 0) {
        throw std::invalid_argument("v72_swiglu_fwd requires even ff > 0");
    }
    if (cfg.ff == 512) {
        const int need = (cfg.rows + 1) / 2;
        const unsigned int blocks = static_cast<unsigned int>((need < 65535) ? need : 65535);
        v72_swiglu_fwd_f512_kernel<<<blocks, 128U, 0U, stream>>>(cfg, v);
        check_cuda(cudaGetLastError(), "v72_swiglu_fwd_f512");
        return;
    }
    if ((cfg.ff & 7) == 0) {
        const int ff8 = cfg.ff >> 3;
        const unsigned int gx = static_cast<unsigned int>((ff8 + 127) / 128);
        const unsigned int gy = static_cast<unsigned int>((cfg.rows < 65535) ? cfg.rows : 65535);
        v72_swiglu_fwd_vec8_kernel<<<dim3(gx, gy), 128U, 0U, stream>>>(cfg, v);
        check_cuda(cudaGetLastError(), "v72_swiglu_fwd_vec8");
        return;
    }
    const std::size_t n2 =
        static_cast<std::size_t>(cfg.rows) * static_cast<std::size_t>(cfg.ff >> 1);
    const unsigned int blocks =
        static_cast<unsigned int>((n2 + kBlkThreads - 1U) / static_cast<std::size_t>(kBlkThreads));
    v72_swiglu_fwd_kernel<<<blocks, kBlkThreads, 0U, stream>>>(cfg, v);
    check_cuda(cudaGetLastError(), "v72_swiglu_fwd");
}

void launch_v72_swiglu_bwd(
    const SwiGluV72Config& cfg,
    const SwiGluV72Views& v,
    cudaStream_t stream
) {
    if (cfg.rows <= 0) {
        return;
    }
    if ((cfg.ff & 1) != 0 || cfg.ff <= 0) {
        throw std::invalid_argument("v72_swiglu_bwd requires even ff > 0");
    }
    if (cfg.ff == 512) {
        const int need = (cfg.rows + 1) / 2;
        const unsigned int blocks = static_cast<unsigned int>((need < 65535) ? need : 65535);
        v72_swiglu_bwd_f512_kernel<<<blocks, 128U, 0U, stream>>>(cfg, v);
        check_cuda(cudaGetLastError(), "v72_swiglu_bwd_f512");
        return;
    }
    if ((cfg.ff & 7) == 0) {
        const int ff8 = cfg.ff >> 3;
        const unsigned int gx = static_cast<unsigned int>((ff8 + 127) / 128);
        const unsigned int gy = static_cast<unsigned int>((cfg.rows < 65535) ? cfg.rows : 65535);
        v72_swiglu_bwd_vec8_kernel<<<dim3(gx, gy), 128U, 0U, stream>>>(cfg, v);
        check_cuda(cudaGetLastError(), "v72_swiglu_bwd_vec8");
        return;
    }
    const std::size_t n2 =
        static_cast<std::size_t>(cfg.rows) * static_cast<std::size_t>(cfg.ff >> 1);
    const unsigned int blocks =
        static_cast<unsigned int>((n2 + kBlkThreads - 1U) / static_cast<std::size_t>(kBlkThreads));
    v72_swiglu_bwd_kernel<<<blocks, kBlkThreads, 0U, stream>>>(cfg, v);
    check_cuda(cudaGetLastError(), "v72_swiglu_bwd");
}

void launch_v72_stem_fuse_add(
    const StemFuseV72Config& cfg,
    const StemFuseV72Views& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0) {
        return;
    }
    if ((cfg.width & 7) == 0) {
        const std::size_t seq_w8 =
            static_cast<std::size_t>(cfg.seq_len) * static_cast<std::size_t>(cfg.width >> 3);
        const unsigned int gx = static_cast<unsigned int>((seq_w8 + 255U) / 256U);
        const unsigned int gy = static_cast<unsigned int>((cfg.batch < 65535) ? cfg.batch : 65535);
        v72_stem_fuse_add_vec8_kernel<<<dim3(gx, gy), 256U, 0U, stream>>>(cfg, v);
        check_cuda(cudaGetLastError(), "v72_stem_fuse_add_vec8");
        return;
    }
    const std::size_t total2 = static_cast<std::size_t>(cfg.batch) *
        static_cast<std::size_t>(cfg.seq_len) * static_cast<std::size_t>(cfg.width >> 1);
    const unsigned int blocks = static_cast<unsigned int>(
        (total2 + kBlkThreads - 1U) / static_cast<std::size_t>(kBlkThreads)
    );
    v72_stem_fuse_add_kernel<<<blocks, kBlkThreads, 0U, stream>>>(cfg, v);
    check_cuda(cudaGetLastError(), "v72_stem_fuse_add");
}

void launch_v72_distill_kl_loss_bwd(
    const DistillKlV72Config& cfg,
    const DistillKlV72Views& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0) {
        return;
    }
    const unsigned int blocks =
        static_cast<unsigned int>((cfg.batch + kWarpsPerBlk - 1) / kWarpsPerBlk);
    v72_distill_kl_loss_bwd_kernel<<<blocks, kBlkThreads, 0U, stream>>>(cfg, v);
    check_cuda(cudaGetLastError(), "v72_distill_kl_loss_bwd");
}

}  // namespace hydra3::v72
