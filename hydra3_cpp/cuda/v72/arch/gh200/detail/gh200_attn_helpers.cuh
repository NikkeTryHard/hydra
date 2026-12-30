#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "detail/attn_common.cuh"
#include "v72/arch/gh200/detail/gh200_ptx.cuh"

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900) && \
    (defined(__CUDA_ARCH_FEAT_SM90_ALL) ||              \
     (defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH_SPECIFIC__ == 900)))
#define HYDRA3_V72_GH200_HAS_WGMMA 1
#else
#define HYDRA3_V72_GH200_HAS_WGMMA 0
#endif

#include "v72/arch/gh200/detail/gh200_attn_math.cuh"
#if HYDRA3_V72_GH200_HAS_WGMMA
#include "v72/arch/gh200/detail/gh200_attn_wgmma.cuh"
#else  // Non-sm_90a fallback: verified Ampere mma.sync.m16n8k16 path (4-warp safe).
#include "v72/arch/gh200/detail/gh200_attn_mma_sync.cuh"
#endif  // HYDRA3_V72_GH200_HAS_WGMMA
