#pragma once

#include "v72_gh200_attn_graph_detail.cuh"

namespace hydra3::v72::gh200::attn_graph_launch_detail {

using FwdKernelFn = void (*)(AttnG1FusedQkGraphConfig, AttnG1FusedQkGraphFwdGh200Views);
using BwdKernelFn = void (*)(AttnG1FusedQkGraphConfig, AttnG1FusedQkGraphBwdGh200Views);

inline bool set_attr(const void* fn, cudaFuncAttribute attr, int val) noexcept {
    if (cudaFuncSetAttribute(fn, attr, val) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return true;
}

inline bool carveout_ready(cudaStream_t stream, const void* const fns[4], bool with_dyn) noexcept {
    static std::atomic<std::uint64_t> done_mask_fwd{0ULL};
    static std::atomic<std::uint64_t> done_mask_bwd{0ULL};
    auto& done_mask = with_dyn ? done_mask_bwd : done_mask_fwd;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void)cudaGetLastError();
        return false;
    }
    const std::uint64_t bit = std::uint64_t{1U} << static_cast<unsigned int>(dev);
    if ((done_mask.load(std::memory_order_relaxed) & bit) != 0ULL) {
        return true;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        return false;
    }
    constexpr auto kCarve = cudaFuncAttributePreferredSharedMemoryCarveout;
    constexpr auto kMaxDyn = cudaFuncAttributeMaxDynamicSharedMemorySize;
    const int kBwdDynBytes = static_cast<int>(sizeof(AttnBwdFusedQkGraphSmem));
    bool ok = true;
    for (int i = 0; i < 4; ++i) {
        if (with_dyn) {
            ok = set_attr(fns[i], kMaxDyn, kBwdDynBytes) && ok;
        }
        ok = set_attr(fns[i], kCarve, 100) && ok;
    }
    if (ok) {
        done_mask.fetch_or(bit, std::memory_order_relaxed);
    }
    return ok;
}

inline cudaError_t launch_fwd_edges_attn_graph(
    int num_edges,
    dim3 grid,
    const AttnG1FusedQkGraphConfig& cfg,
    const AttnG1FusedQkGraphFwdGh200Views& v,
    cudaStream_t stream,
    FwdKernelFn f_false_16,
    FwdKernelFn f_true_16,
    FwdKernelFn f_false_24,
    FwdKernelFn f_true_24
) noexcept {
    const void* fns[4] = {
        reinterpret_cast<const void*>(f_false_16),
        reinterpret_cast<const void*>(f_true_16),
        reinterpret_cast<const void*>(f_false_24),
        reinterpret_cast<const void*>(f_true_24)
    };
    (void)carveout_ready(stream, fns, false);
    const bool directed = (num_edges == kEdgesDirected);
    const bool write_raw = (v.attn_raw_bf16_out != nullptr);
    const FwdKernelFn fn =
        directed ? (write_raw ? f_true_24 : f_false_24) : (write_raw ? f_true_16 : f_false_16);
    return hydra3::kernels::detail::launch_kernel_pdl(
        grid,
        dim3(static_cast<unsigned int>(kThreads)),
        0U,
        stream,
        fn,
        cfg,
        v
    );
}

inline cudaError_t launch_bwd_edges_attn_graph(
    int num_edges,
    dim3 grid,
    const AttnG1FusedQkGraphConfig& cfg,
    const AttnG1FusedQkGraphBwdGh200Views& v,
    cudaStream_t stream,
    BwdKernelFn b_false_16,
    BwdKernelFn b_true_16,
    BwdKernelFn b_false_24,
    BwdKernelFn b_true_24
) noexcept {
    const void* fns[4] = {
        reinterpret_cast<const void*>(b_false_16),
        reinterpret_cast<const void*>(b_true_16),
        reinterpret_cast<const void*>(b_false_24),
        reinterpret_cast<const void*>(b_true_24)
    };
    (void)carveout_ready(stream, fns, true);
    const bool directed = (num_edges == kEdgesDirected);
    const bool recompute = (v.attn_raw_bf16 == nullptr);
    const BwdKernelFn fn =
        directed ? (recompute ? b_true_24 : b_false_24) : (recompute ? b_true_16 : b_false_16);
    return hydra3::kernels::detail::launch_kernel_pdl(
        grid,
        dim3(static_cast<unsigned int>(kThreads)),
        sizeof(AttnBwdFusedQkGraphSmem),
        stream,
        fn,
        cfg,
        v
    );
}

}  // namespace hydra3::v72::gh200::attn_graph_launch_detail

namespace hydra3::v72::gh200 {

cudaError_t launch_v72_attn_g1_fused_qk_graph_fwd_gh200_impl(
    int num_edges,
    dim3 grid,
    const AttnG1FusedQkGraphConfig& cfg,
    const AttnG1FusedQkGraphFwdGh200Views& v,
    cudaStream_t stream
) noexcept;

cudaError_t launch_v72_attn_g1_fused_qk_graph_bwd_gh200_impl(
    int num_edges,
    dim3 grid,
    const AttnG1FusedQkGraphConfig& cfg,
    const AttnG1FusedQkGraphBwdGh200Views& v,
    cudaStream_t stream
) noexcept;

}  // namespace hydra3::v72::gh200
