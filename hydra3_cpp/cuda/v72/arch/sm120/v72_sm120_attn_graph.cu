#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "detail/attn_common.cuh"
#include "hydra3/v72/arch/sm120_opt.hpp"
#include "shared/attn_math_common.cuh"
#include "v72_sm120_attn_graph_detail.cuh"

namespace hydra3::v72::sm120 {
using namespace attn_graph_detail;
using namespace hydra3::kernels::detail;

__global__ void v72_attn_g1_direct_graph_fwd_sm120_kernel(
    AttnG1GraphConfig cfg,
    AttnG1DirectGraphFwdViews v
);
__global__ void v72_attn_g1_direct_graph_bwd_sm120_kernel(
    AttnG1GraphConfig cfg,
    AttnG1DirectGraphBwdViews v
);

void ensure_smem_carveout_sm120(cudaStream_t s) noexcept {
    static std::atomic<std::uint64_t> done_mask{0ULL};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void)cudaGetLastError();
        return;
    }
    const std::uint64_t bit = std::uint64_t{1U} << static_cast<unsigned int>(dev);
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if ((done_mask.load(std::memory_order_relaxed) & bit) == 0ULL &&
        cudaStreamIsCapturing(s, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusNone) {
        constexpr auto kAttr = cudaFuncAttributePreferredSharedMemoryCarveout;
        (void)cudaFuncSetAttribute(v72_attn_g1_direct_graph_fwd_sm120_kernel, kAttr, 100);
        (void)cudaFuncSetAttribute(v72_attn_g1_direct_graph_bwd_sm120_kernel, kAttr, 100);
        done_mask.fetch_or(bit, std::memory_order_relaxed);
    }
}

void launch_v72_attn_g1_direct_graph_fwd_sm120(
    const AttnG1GraphConfig& cfg,
    const AttnG1DirectGraphFwdViews& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0) {
        return;
    }
    if (cfg.seq_len != kS || cfg.head_dim != kD || cfg.heads <= 0) {
        throw std::invalid_argument("v72_attn_g1_direct_graph_fwd_sm120: invalid config");
    }
    ensure_smem_carveout_sm120(stream);
    const unsigned int blocks = static_cast<unsigned int>(cfg.batch * cfg.heads);
    v72_attn_g1_direct_graph_fwd_sm120_kernel<<<blocks, kThreads, 0U, stream>>>(cfg, v);
}

void launch_v72_attn_g1_direct_graph_bwd_sm120(
    const AttnG1GraphConfig& cfg,
    const AttnG1DirectGraphBwdViews& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0) {
        return;
    }
    if (cfg.seq_len != kS || cfg.head_dim != kD || cfg.heads <= 0) {
        throw std::invalid_argument("v72_attn_g1_direct_graph_bwd_sm120: invalid config");
    }
    ensure_smem_carveout_sm120(stream);
    const unsigned int blocks = static_cast<unsigned int>(cfg.batch * cfg.heads);
    v72_attn_g1_direct_graph_bwd_sm120_kernel<<<blocks, kThreads, 0U, stream>>>(cfg, v);
}

}  // namespace hydra3::v72::sm120

#undef V72_SM120_DEV
