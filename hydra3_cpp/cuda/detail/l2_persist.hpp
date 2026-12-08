#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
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
        (void)cudaGetLastError();
        return;
    }
    int persist_max = 0;
    int window_max = 0;
    if (cudaDeviceGetAttribute(&persist_max, cudaDevAttrMaxPersistingL2CacheSize, dev) !=
            cudaSuccess ||
        cudaDeviceGetAttribute(&window_max, cudaDevAttrMaxAccessPolicyWindowSize, dev) !=
            cudaSuccess) {
        (void)cudaGetLastError();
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
    const cudaError_t get_lim_err = cudaDeviceGetLimit(&cur_limit, cudaLimitPersistingL2CacheSize);
    if (get_lim_err != cudaSuccess) {
        (void)cudaGetLastError();
    }
    if (get_lim_err != cudaSuccess || cur_limit < persist_bytes) {
        if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persist_bytes) != cudaSuccess) {
            (void)cudaGetLastError();
        }
    }

    std::size_t num_nodes = 0U;
    if (cudaGraphGetNodes(graph, nullptr, &num_nodes) != cudaSuccess) {
        (void)cudaGetLastError();
        return;
    }
    if (num_nodes == 0U) {
        return;
    }

    constexpr std::size_t kStackNodes = 64U;
    std::array<cudaGraphNode_t, kStackNodes> stack_nodes{};
    std::vector<cudaGraphNode_t> heap_nodes;
    cudaGraphNode_t* node_buf = stack_nodes.data();
    if (num_nodes > kStackNodes) {
        try {
            heap_nodes.resize(num_nodes);
        } catch (...) {
            return;
        }
        node_buf = heap_nodes.data();
    }
    if (cudaGraphGetNodes(graph, node_buf, &num_nodes) != cudaSuccess) {
        (void)cudaGetLastError();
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
        if (cudaGraphNodeGetType(node_buf[i], &ntype) != cudaSuccess) {
            (void)cudaGetLastError();
            continue;
        }
        if (ntype == cudaGraphNodeTypeKernel) {
            if (cudaGraphKernelNodeSetAttribute(
                    node_buf[i],
                    cudaKernelNodeAttributeAccessPolicyWindow,
                    &attr
                ) != cudaSuccess) {
                (void)cudaGetLastError();
            }
        }
    }
}

// Release persisting L2 lines and clear the persisting L2 partition limit so
// subsequent phases (e.g. Anchor KL, League rollout) get full normal L2 capacity.
inline void reset_l2_persist() noexcept {
    if (cudaCtxResetPersistingL2Cache() != cudaSuccess) {
        (void)cudaGetLastError();
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return;
    }
    int persist_max = 0;
    if (cudaDeviceGetAttribute(&persist_max, cudaDevAttrMaxPersistingL2CacheSize, dev) !=
        cudaSuccess) {
        (void)cudaGetLastError();
        return;
    }
    if (persist_max > 0) {
        if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0U) != cudaSuccess) {
            (void)cudaGetLastError();
        }
    }
}

}  // namespace hydra3::detail
