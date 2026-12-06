#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <utility>

namespace hydra3::kernels::detail {

__device__ __forceinline__ void pdl_trigger() noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_wait() noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

inline bool pdl_supported() noexcept {
    static const bool supported = []() noexcept {
        int dev = 0;
        int major = 0;
        return (cudaGetDevice(&dev) == cudaSuccess) &&
            (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) ==
             cudaSuccess) &&
            (major >= 9);
    }();
    return supported;
}

inline cudaLaunchConfig_t launch_config_pdl(
    dim3 grid,
    dim3 block,
    std::size_t smem,
    cudaStream_t stream,
    cudaLaunchAttribute& attr,
    bool enable_pdl = true
) noexcept {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    if (enable_pdl && pdl_supported()) {
        attr = {};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &attr;
        cfg.numAttrs = 1U;
    }
    return cfg;
}

template <typename... ExpTypes, typename... ActTypes>
inline cudaError_t launch_kernel_pdl(
    dim3 grid,
    dim3 block,
    std::size_t smem,
    cudaStream_t stream,
    void (*kernel)(ExpTypes...),
    ActTypes&&... args
) {
    cudaLaunchAttribute attr{};
    const cudaLaunchConfig_t cfg = launch_config_pdl(grid, block, smem, stream, attr, true);
    return cudaLaunchKernelEx(&cfg, kernel, std::forward<ActTypes>(args)...);
}

template <bool kEnable, typename... ExpTypes, typename... ActTypes>
inline cudaError_t launch_kernel_pdl_if(
    dim3 grid,
    dim3 block,
    std::size_t smem,
    cudaStream_t stream,
    void (*kernel)(ExpTypes...),
    ActTypes&&... args
) {
    cudaLaunchAttribute attr{};
    const cudaLaunchConfig_t cfg = launch_config_pdl(grid, block, smem, stream, attr, kEnable);
    return cudaLaunchKernelEx(&cfg, kernel, std::forward<ActTypes>(args)...);
}

}  // namespace hydra3::kernels::detail
