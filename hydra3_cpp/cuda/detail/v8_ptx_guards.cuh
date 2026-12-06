#pragma once

// Dual-target CUDA 13.5 architecture isolation guards for Hydra-Omega v8.0.
//
// `HYDRA3_V8_SM90A` is strictly == 900 (NEVER >= 900) so Hopper-only wgmma /
// 2x1 cluster multicast never leaks into Blackwell sm_120a translation units.
// `HYDRA3_V8_SM120A` covers [1200, 1300) arch-specific / family-specific passes
// so sm_120a-only mxf8f6f4 / cvt.*.bf16x2 / cvt.ue8m0x2 / ldmatrix.m16n16.b8
// PTX never leaks into sm_90a or portable dual-arch kernels.

#if (defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH_SPECIFIC__ == 900)) || \
    (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && (__CUDA_ARCH_FAMILY_SPECIFIC__ == 900))
#define HYDRA3_V8_SM90A 1
#else
#define HYDRA3_V8_SM90A 0
#endif

#if (defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH_SPECIFIC__ == 1200)) ||              \
    (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && (__CUDA_ARCH_FAMILY_SPECIFIC__ >= 1200) && \
     (__CUDA_ARCH_FAMILY_SPECIFIC__ < 1300))
#define HYDRA3_V8_SM120A 1
#else
#define HYDRA3_V8_SM120A 0
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
#define HYDRA3_V8_HAS_PDL 1
#else
#define HYDRA3_V8_HAS_PDL 0
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
#define HYDRA3_V8_HAS_TMA_CTA 1
#else
#define HYDRA3_V8_HAS_TMA_CTA 0
#endif

#if HYDRA3_V8_SM90A && HYDRA3_V8_SM120A
#error "HYDRA3_V8_SM90A and HYDRA3_V8_SM120A must be mutually exclusive"
#endif
