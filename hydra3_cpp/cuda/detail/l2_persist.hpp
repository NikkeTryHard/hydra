#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <vector>

namespace hydra3::detail {

// Reserve a persisting L2 partition (capped at half of persistingL2CacheMaxSize so
// the majority of L2 stays available for normal activations/weights) and attach an
// AccessPolicyWindow to every kernel node in a captured CUDA Graph before
// instantiation. No-op on devices without persisting L2 support.
inline void apply_l2_persist_window(
    cudaGraph_t graph,
    void* base_ptr,
    std::size_t num_bytes
) noexcept {
    if (graph == nullptr || base_ptr == nullptr || num_bytes == 0U) {
        return;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        return;
    }
    int persist_max = 0;
    int window_max = 0;
    if (cudaDeviceGetAttribute(&persist_max, cudaDevAttrMaxPersistingL2CacheSize, dev) !=
            cudaSuccess ||
        cudaDeviceGetAttribute(&window_max, cudaDevAttrMaxAccessPolicyWindowSize, dev) !=
            cudaSuccess) {
        return;
    }
    if (persist_max <= 0 || window_max <= 0) {
        return;
    }
    const std::size_t persist_bytes =
        std::min(num_bytes, static_cast<std::size_t>(persist_max) / 2U);
    const std::size_t window_bytes = std::min(num_bytes, static_cast<std::size_t>(window_max));
    if (persist_bytes == 0U || window_bytes == 0U) {
        return;
    }

    std::size_t cur_limit = 0U;
    if (cudaDeviceGetLimit(&cur_limit, cudaLimitPersistingL2CacheSize) != cudaSuccess ||
        cur_limit < persist_bytes) {
        (void)cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persist_bytes);
    }

    std::size_t num_nodes = 0U;
    if (cudaGraphGetNodes(graph, nullptr, &num_nodes) != cudaSuccess || num_nodes == 0U) {
        return;
    }
    std::vector<cudaGraphNode_t> nodes(num_nodes);
    if (cudaGraphGetNodes(graph, nodes.data(), &num_nodes) != cudaSuccess) {
        return;
    }

    cudaKernelNodeAttrValue attr{};
    attr.accessPolicyWindow.base_ptr = base_ptr;
    attr.accessPolicyWindow.num_bytes = window_bytes;
    attr.accessPolicyWindow.hitRatio = (window_bytes <= persist_bytes)
        ? 1.0f
        : (static_cast<float>(persist_bytes) / static_cast<float>(window_bytes));
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;

    for (std::size_t i = 0U; i < num_nodes; ++i) {
        cudaGraphNodeType ntype = cudaGraphNodeTypeEmpty;
        if (cudaGraphNodeGetType(nodes[i], &ntype) == cudaSuccess &&
            ntype == cudaGraphNodeTypeKernel) {
            (void)cudaGraphKernelNodeSetAttribute(
                nodes[i],
                cudaKernelNodeAttributeAccessPolicyWindow,
                &attr
            );
        }
    }
}

// Release persisting L2 lines and clear the persisting L2 partition limit so
// subsequent phases (e.g. Anchor KL, League rollout) get full normal L2 capacity.
inline void reset_l2_persist() noexcept {
    (void)cudaCtxResetPersistingL2Cache();
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        return;
    }
    int persist_max = 0;
    if (cudaDeviceGetAttribute(&persist_max, cudaDevAttrMaxPersistingL2CacheSize, dev) ==
            cudaSuccess &&
        persist_max > 0) {
        (void)cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0U);
    }
}

}  // namespace hydra3::detail
