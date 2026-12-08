#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace hydra3::v71::kernels::h100_ptx {

// Hopper L2 evict-first cache policy descriptor (PTX 7.4+ / sm_80+, 256B prefetch on sm_90a).
// Fraction 1.0 marks 100% of accessed lines evict-first so streaming slices never evict
// L2-pinned v_bank/dy_bank slices or hot GEMM weight tiles.
__device__ __forceinline__ std::uint64_t make_evict_first_policy() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    std::uint64_t pol = 0ULL;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ULL;
#endif
}

// 16B async copy bypassing L1 (.cg), requesting 256B L2 sector prefetch on sm_90a,
// with optional evict-first cache policy. Hardware zero-fills all 16B when ok == false.
template <bool kEvictFirst>
__device__ __forceinline__ void cp_async_cg_16_l2_256b(
    void* smem_dst,
    const void* gmem_src,
    bool ok,
    std::uint64_t evict_pol = 0ULL
) {
    const std::uint32_t s_addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_dst));
    const int src_bytes = ok ? 16 : 0;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    if constexpr (kEvictFirst) {
        asm volatile(
            "cp.async.cg.shared.global.L2::256B.L2::cache_hint [%0], [%1], 16, %2, %3;\n" ::"r"(
                s_addr
            ),
            "l"(gmem_src),
            "r"(src_bytes),
            "l"(evict_pol)
            : "memory"
        );
    } else {
        asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n" ::"r"(s_addr),
                     "l"(gmem_src),
                     "r"(src_bytes)
                     : "memory");
    }
#else
    (void)evict_pol;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s_addr),
                 "l"(gmem_src),
                 "r"(src_bytes)
                 : "memory");
#endif
}

// Hopper vector global FP32 fire-and-forget reductions (no return value -> no readback stall).
// Requires 8B alignment for v2 and 16B alignment for v4.
__device__ __forceinline__ void red_global_add_v2_f32(float* addr, float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("red.global.v2.f32.add [%0], {%1, %2};\n" ::"l"(addr), "f"(a), "f"(b) : "memory");
#else
    atomicAdd(addr, a);
    atomicAdd(addr + 1, b);
#endif
}

__device__ __forceinline__ void red_global_add_v4_f32(
    float* addr,
    float a,
    float b,
    float c,
    float d
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("red.global.v4.f32.add [%0], {%1, %2, %3, %4};\n" ::"l"(addr),
                 "f"(a),
                 "f"(b),
                 "f"(c),
                 "f"(d)
                 : "memory");
#else
    atomicAdd(addr + 0, a);
    atomicAdd(addr + 1, b);
    atomicAdd(addr + 2, c);
    atomicAdd(addr + 3, d);
#endif
}

// Hopper Programmatic Dependent Launch (PDL) barriers (sm_90+ / CUDA 12.0+).
__device__ __forceinline__ void pdl_wait_prior_grid() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

}  // namespace hydra3::v71::kernels::h100_ptx
