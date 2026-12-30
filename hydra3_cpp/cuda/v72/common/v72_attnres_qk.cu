#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "hydra3/v72/v72_attnres_qk.hpp"
#include "v72_attnres_qk_detail.cuh"

namespace hydra3::v72 {
using namespace attnres_qk_detail;

__global__ void v72_qk_rmsnorm_fwd_kernel(QkRmsNormV72Config cfg, QkRmsNormV72FwdViews v);
__global__ void v72_qk_rmsnorm_bwd_kernel(QkRmsNormV72Config cfg, QkRmsNormV72BwdViews v);
__global__ void v72_block_attnres_fwd_kernel(BlockAttnResV72Config cfg, BlockAttnResV72FwdViews v);
__global__ void v72_block_attnres_bwd_kernel(BlockAttnResV72Config cfg, BlockAttnResV72BwdViews v);
__global__ void v72_block_attnres_bwd_bf16_kernel(
    BlockAttnResV72Config cfg,
    BlockAttnResV72BwdBf16Views v
);
__global__ void v72_bf16_add_kernel(const Bf16* a, const Bf16* b, Bf16* dst, Sz numel);
__global__ void v72_f32_to_bf16_kernel(const float* src, Bf16* dst, Sz numel);
__global__ void v72_bf16_add_into_f32_kernel(const Bf16* src, float* dst, Sz numel);

void launch_v72_qk_rmsnorm_fwd(
    const QkRmsNormV72Config& cfg,
    const QkRmsNormV72FwdViews& v,
    cudaStream_t stream
) {
    if (cfg.rows <= 0 || cfg.heads <= 0 || cfg.head_dim != kHeadDim || v.qgkv_bf16 == nullptr ||
        v.gamma_q_bf16 == nullptr || v.gamma_k_bf16 == nullptr || v.q_norm_bf16_out == nullptr ||
        v.k_norm_bf16_out == nullptr) {
        throw std::invalid_argument("launch_v72_qk_rmsnorm_fwd: invalid args");
    }
    const Sz total = static_cast<Sz>(cfg.rows) * static_cast<Sz>(2 * cfg.heads);
    const unsigned int blocks = static_cast<unsigned int>((total + 15U) / 16U);
    v72_qk_rmsnorm_fwd_kernel<<<blocks, 128U, 0U, stream>>>(cfg, v);
    check_cuda(cudaGetLastError(), "v72_qk_rmsnorm_fwd");
}

void launch_v72_qk_rmsnorm_bwd(
    const QkRmsNormV72Config& cfg,
    const QkRmsNormV72BwdViews& v,
    cudaStream_t stream
) {
    if (cfg.rows <= 0 || cfg.heads <= 0 || cfg.head_dim != kHeadDim || v.dq_norm_bf16 == nullptr ||
        v.dk_norm_bf16 == nullptr || v.qgkv_bf16 == nullptr || v.gamma_q_bf16 == nullptr ||
        v.gamma_k_bf16 == nullptr || v.rstd_q == nullptr || v.rstd_k == nullptr ||
        v.dqgkv_bf16_io == nullptr) {
        throw std::invalid_argument("launch_v72_qk_rmsnorm_bwd: invalid args");
    }
    const dim3 grid(
        static_cast<unsigned int>(2 * cfg.heads),
        static_cast<unsigned int>(kQkBwdRowSplits)
    );
    v72_qk_rmsnorm_bwd_kernel<<<grid, 128U, 0U, stream>>>(cfg, v);
    check_cuda(cudaGetLastError(), "v72_qk_rmsnorm_bwd");
}

void launch_v72_block_attnres_fwd(
    const BlockAttnResV72Config& cfg,
    const BlockAttnResV72FwdViews& v,
    cudaStream_t stream
) {
    if (cfg.rows <= 0 || cfg.width <= 0 || (cfg.width % 8) != 0 || cfg.width > 1024 ||
        cfg.num_sources <= 0 || cfg.num_sources > kV72MaxAttnResSources ||
        v.query_bf16 == nullptr || v.out_bf16 == nullptr) {
        throw std::invalid_argument("launch_v72_block_attnres_fwd: invalid args");
    }
    for (int s = 0; s < cfg.num_sources; ++s) {
        if (v.sources_bf16[s] == nullptr) {
            throw std::invalid_argument("launch_v72_block_attnres_fwd: null source");
        }
    }
    const unsigned int blocks = static_cast<unsigned int>((cfg.rows + kArWarps - 1) / kArWarps);
    v72_block_attnres_fwd_kernel<<<blocks, static_cast<unsigned int>(kArThreads), 0U, stream>>>(
        cfg,
        v
    );
    check_cuda(cudaGetLastError(), "v72_block_attnres_fwd");
}

void launch_v72_block_attnres_bwd(
    const BlockAttnResV72Config& cfg,
    const BlockAttnResV72BwdViews& v,
    cudaStream_t stream
) {
    if (cfg.rows <= 0 || cfg.width <= 0 || (cfg.width % 8) != 0 || cfg.width > 1024 ||
        cfg.num_sources <= 0 || cfg.num_sources > kV72MaxAttnResSources ||
        v.query_bf16 == nullptr || v.d_out_bf16 == nullptr || v.alpha == nullptr ||
        v.rstd == nullptr) {
        throw std::invalid_argument("launch_v72_block_attnres_bwd: invalid args");
    }
    for (int s = 0; s < cfg.num_sources; ++s) {
        if (v.sources_bf16[s] == nullptr || v.d_sources_f32_io[s] == nullptr) {
            throw std::invalid_argument("launch_v72_block_attnres_bwd: null source/grad");
        }
    }
    const unsigned int max_blocks = 512U;
    const unsigned int need_blocks =
        static_cast<unsigned int>((cfg.rows + kArWarps - 1) / kArWarps);
    const unsigned int blocks = (need_blocks < max_blocks) ? need_blocks : max_blocks;
    v72_block_attnres_bwd_kernel<<<blocks, static_cast<unsigned int>(kArThreads), 0U, stream>>>(
        cfg,
        v
    );
    check_cuda(cudaGetLastError(), "v72_block_attnres_bwd");
}

void launch_v72_block_attnres_bwd_bf16(
    const BlockAttnResV72Config& cfg,
    const BlockAttnResV72BwdBf16Views& v,
    cudaStream_t stream
) {
    if (cfg.rows <= 0 || cfg.width <= 0 || (cfg.width % 8) != 0 || cfg.width > 1024 ||
        cfg.num_sources <= 0 || cfg.num_sources > kV72MaxAttnResSources ||
        v.query_bf16 == nullptr || v.d_out_bf16 == nullptr || v.alpha == nullptr ||
        v.rstd == nullptr) {
        throw std::invalid_argument("launch_v72_block_attnres_bwd_bf16: invalid args");
    }
    for (int s = 0; s < cfg.num_sources; ++s) {
        if (v.sources_bf16[s] == nullptr || v.d_sources_bf16_io[s] == nullptr) {
            throw std::invalid_argument("launch_v72_block_attnres_bwd_bf16: null source/grad");
        }
    }
    const unsigned int max_blocks = 512U;
    const unsigned int need_blocks =
        static_cast<unsigned int>((cfg.rows + kArWarps - 1) / kArWarps);
    const unsigned int blocks = (need_blocks < max_blocks) ? need_blocks : max_blocks;
    v72_block_attnres_bwd_bf16_kernel<<<
        blocks,
        static_cast<unsigned int>(kArThreads),
        0U,
        stream>>>(cfg, v);
    check_cuda(cudaGetLastError(), "v72_block_attnres_bwd_bf16");
}

void launch_v72_bf16_add(
    const Bf16* a_bf16,
    const Bf16* b_bf16,
    Bf16* dst_bf16,
    Sz numel,
    cudaStream_t stream
) {
    if (numel == 0U) {
        return;
    }
    const Sz vecs = (numel + 7U) / 8U;
    const unsigned int blocks = static_cast<unsigned int>((vecs + 255U) / 256U);
    v72_bf16_add_kernel<<<blocks, 256U, 0U, stream>>>(a_bf16, b_bf16, dst_bf16, numel);
    check_cuda(cudaGetLastError(), "v72_bf16_add");
}

void launch_v72_f32_to_bf16(const float* src_f32, Bf16* dst_bf16, Sz numel, cudaStream_t stream) {
    if (numel == 0U) {
        return;
    }
    const Sz vecs = (numel + 7U) / 8U;
    const unsigned int blocks = static_cast<unsigned int>((vecs + 255U) / 256U);
    v72_f32_to_bf16_kernel<<<blocks, 256U, 0U, stream>>>(src_f32, dst_bf16, numel);
    check_cuda(cudaGetLastError(), "v72_f32_to_bf16");
}

void launch_v72_bf16_add_into_f32(
    const Bf16* src_bf16,
    float* dst_f32,
    Sz numel,
    cudaStream_t stream
) {
    if (numel == 0U) {
        return;
    }
    const Sz vecs = (numel + 7U) / 8U;
    const unsigned int blocks = static_cast<unsigned int>((vecs + 255U) / 256U);
    v72_bf16_add_into_f32_kernel<<<blocks, 256U, 0U, stream>>>(src_bf16, dst_f32, numel);
    check_cuda(cudaGetLastError(), "v72_bf16_add_into_f32");
}

}  // namespace hydra3::v72
