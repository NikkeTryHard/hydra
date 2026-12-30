#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "hydra3/v72/arch/gh200_opt.hpp"
#include "v72/arch/gh200/detail/gh200_ptx.cuh"

namespace hydra3::v72::gh200 {

using Bf16 = __nv_bfloat16;
using Sz = std::size_t;
using U32 = std::uint32_t;

}  // namespace hydra3::v72::gh200

namespace hydra3::v72::gh200::block_ops_detail {

namespace ptx = hydra3::v72::gh200::detail;

constexpr U32 kFullMask = 0xFFFFFFFFU;
constexpr int kArWarps = 4;
constexpr int kArThreads = kArWarps * 32;
constexpr int kArHalfWarps = kArThreads / 16;  // 8 rows/CTA for half-warp auxiliary kernels
constexpr int kGh200MaxChunks = 2;  // 2 * 32 * 8 = 512 max width (generic fallback)
constexpr int kGh200MaxSources = 4;  // exact fit for D<=6 (14m/21m/14m_rec ns<=4)

template <int kNumSrc>
constexpr int fwd_w256_bounds_occ() noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
    if constexpr (kNumSrc == 1) {
        return 10;  // <=48 regs -> 10+ CTAs/SM (STACK: 0)
    } else if constexpr (kNumSrc == 2) {
        return 8;  // <=64 regs -> 8-10 CTAs/SM (STACK: 0)
    } else if constexpr (kNumSrc == 3) {
        return 7;  // <=72 regs -> 7-8 CTAs/SM (STACK: 0)
    } else {
        return 6;  // <=80 regs -> 6 CTAs/SM (STACK: 0)
    }
#else
    return (kNumSrc <= 2) ? 6 : 4;
#endif
}

template <int kNumSrc>
constexpr int bwd_w256_bounds_occ() noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
    if constexpr (kNumSrc == 1) {
        return 8;  // <=64 regs -> 32 warps/SM, 4-8 KiB SMEM (STACK: 0)
    } else if constexpr (kNumSrc == 2) {
        return 5;  // <=96 regs -> 20 warps/SM, 4-8 KiB SMEM (STACK: 0)
    } else {
        return 4;  // <=128 regs -> 16 warps/SM, 4-8 KiB SMEM (STACK: 0, 5.3x Little's Law)
    }
#else
    return (kNumSrc <= 2) ? 4 : 3;
#endif
}

template <int kNumSrc>
constexpr int ar_bwd_bf16_w256_bounds_occ() noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
    if constexpr (kNumSrc == 1) {
        return 8;  // <=64 regs -> 32 warps/SM, 4 KiB SMEM
    } else if constexpr (kNumSrc == 2) {
        return 7;  // <=72 regs -> 28 warps/SM, 4 KiB SMEM (STACK: 0)
    } else if constexpr (kNumSrc == 3) {
        return 5;  // <=96 regs -> 20 warps/SM, 4 KiB SMEM (STACK: 0)
    } else {
        return 4;  // <=128 regs -> 16 warps/SM, 4 KiB SMEM (STACK: 0)
    }
#else
    return (kNumSrc <= 2) ? 4 : 3;
#endif
}

constexpr int rmsnorm_bwd_w256_bounds_occ() noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
    return 8;  // <=64 regs -> 32 warps/SM, 4 KiB epilogue-only SMEM (STACK: 0)
#else
    return 8;
#endif
}

template <int kNumSrc>
constexpr int fwd_w384_bounds_occ() noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
    if constexpr (kNumSrc == 1) {
        return 10;  // <=48 regs -> 10+ CTAs/SM
    } else if constexpr (kNumSrc == 2) {
        return 8;  // <=64 regs -> 8-10 CTAs/SM
    } else if constexpr (kNumSrc == 3) {
        return 6;  // <=80 regs -> 6-8 CTAs/SM
    } else {
        return 5;  // <=96 regs -> 5-7 CTAs/SM (0 spill with all 12 upfront LDG.128!)
    }
#else
    return (kNumSrc <= 2) ? 6 : 4;
#endif
}

template <int kNumSrc, bool kHasLoopEmb>
constexpr int bwd_w384_bounds_occ() noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
    if constexpr (kNumSrc == 1) {
        return kHasLoopEmb ? 7 : 8;  // 6-7.5 KiB SMEM -> 8 CTAs/SM (64 regs)
    } else if constexpr (kNumSrc == 2) {
        return kHasLoopEmb ? 6 : 7;  // 24 KiB SMEM -> 7 CTAs/SM (72 regs -> 56 rows/SM)
    } else if constexpr (kNumSrc == 3) {
        return 6;  // 31 KiB SMEM -> 6 CTAs/SM (80 regs -> STACK: 0 on CUDA 12.9 sm_90a)
    } else {
        return kHasLoopEmb ? 5 : 6;  // 36 KiB SMEM -> 6 CTAs/SM (80 regs -> 48 rows/SM)
    }
#else
    return (kNumSrc <= 2) ? 3 : 2;
#endif
}

__device__ __forceinline__ float2 u32_to_f2(U32 u) noexcept {
    __nv_bfloat162 b;
    *reinterpret_cast<U32*>(&b) = u;
    return __bfloat1622float2(b);
}

__device__ __forceinline__ U32 f2_to_u32(float a, float b) noexcept {
    const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const U32*>(&h);
}

__device__ __forceinline__ float warp_sum(float v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

// Warp-converged reduction with lane-0 broadcast so ptxas proves uniformity (Hopper UR
// promotion for row scalars) and guarantees 0-ULP lane-to-lane consistency.
__device__ __forceinline__ float warp_sum_uniform(float v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(kFullMask, v, off);
    }
    return __shfl_sync(kFullMask, v, 0);
}

// L1-bypassing 256B L2-prefetched 128-bit load (sm_90+): keeps L1 clean for broadcast
// weights (gamma/query/loop_emb) and CTA-shared alpha/rstd lines.
__device__ __forceinline__ uint4 ld_global_cg_l2_256b_v4_u32(const void* ptr) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint4 out;
    asm volatile("ld.global.cg.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
                 : "l"(ptr));
    return out;
#else
    return __ldg(reinterpret_cast<const uint4*>(ptr));
#endif
}

// Streaming (evict-first) 128-bit global load for read-once gradients (d_ln_out / skip_src):
// still hits L2 if warm from preceding GEMM, then marks the line evict-first.
__device__ __forceinline__ uint4 ld_global_cs_v4_u32(const void* ptr) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint4 out;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
                 : "l"(ptr));
    return out;
#else
    return __ldcs(reinterpret_cast<const uint4*>(ptr));
#endif
}

// Streaming (evict-first) 128-bit global store for cold earlier block-boundary d_sources:
// avoids evicting d_sources[kNumSrc-1] (consumed by the next GEMM) from GH200's 50 MB L2.
__device__ __forceinline__ void st_global_cs_v4_u32(void* dst, uint4 v) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n" ::"l"(dst),
                 "r"(v.x),
                 "r"(v.y),
                 "r"(v.z),
                 "r"(v.w)
                 : "memory");
#else
    __stcs(reinterpret_cast<uint4*>(dst), v);
#endif
}

__device__ __forceinline__ float half_warp_sum(float v) noexcept {
    const U32 mask = ((threadIdx.x & 16U) == 0U) ? 0x0000FFFFU : 0xFFFF0000U;
    v += __shfl_xor_sync(mask, v, 8);
    v += __shfl_xor_sync(mask, v, 4);
    v += __shfl_xor_sync(mask, v, 2);
    v += __shfl_xor_sync(mask, v, 1);
    return v;
}

// Warp-converged dual 16-lane half-warp sum (XOR 8/4/2/1 never crosses bit 4).
__device__ __forceinline__ float half_warp_sum_full(float v) noexcept {
    v += __shfl_xor_sync(kFullMask, v, 8);
    v += __shfl_xor_sync(kFullMask, v, 4);
    v += __shfl_xor_sync(kFullMask, v, 2);
    v += __shfl_xor_sync(kFullMask, v, 1);
    return v;
}

__device__ __forceinline__ float sum_sq_u4(uint4 u) noexcept {
    const float2 f0 = u32_to_f2(u.x);
    const float2 f1 = u32_to_f2(u.y);
    const float2 f2 = u32_to_f2(u.z);
    const float2 f3 = u32_to_f2(u.w);
    return fmaf(
        f0.x,
        f0.x,
        fmaf(
            f0.y,
            f0.y,
            fmaf(
                f1.x,
                f1.x,
                fmaf(f1.y, f1.y, fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, fmaf(f3.x, f3.x, f3.y * f3.y))))
            )
        )
    );
}

__device__ __forceinline__ float dot_u4(uint4 a, uint4 b) noexcept {
    const float2 a0 = u32_to_f2(a.x);
    const float2 a1 = u32_to_f2(a.y);
    const float2 a2 = u32_to_f2(a.z);
    const float2 a3 = u32_to_f2(a.w);
    const float2 b0 = u32_to_f2(b.x);
    const float2 b1 = u32_to_f2(b.y);
    const float2 b2 = u32_to_f2(b.z);
    const float2 b3 = u32_to_f2(b.w);
    return fmaf(
        a0.x,
        b0.x,
        fmaf(
            a0.y,
            b0.y,
            fmaf(
                a1.x,
                b1.x,
                fmaf(a1.y, b1.y, fmaf(a2.x, b2.x, fmaf(a2.y, b2.y, fmaf(a3.x, b3.x, a3.y * b3.y))))
            )
        )
    );
}

__device__ __forceinline__ U32 rms_scale_pair(U32 xu, U32 gu, float rstd) noexcept {
    const float2 fx = u32_to_f2(xu);
    const float2 fg = u32_to_f2(gu);
    return f2_to_u32(fx.x * rstd * fg.x, fx.y * rstd * fg.y);
}

template <bool kOverwrite>
__device__ __forceinline__ U32 attnres_bwd_pair_t(
    U32 xu,
    U32 du,
    U32 qu,
    U32 cu,
    float a,
    float dz_r,
    float cs,
    float& dq0,
    float& dq1
) noexcept {
    const float2 xf = u32_to_f2(xu);
    const float2 df = u32_to_f2(du);
    const float2 qf = u32_to_f2(qu);
    dq0 = fmaf(dz_r, xf.x, dq0);
    dq1 = fmaf(dz_r, xf.y, dq1);
    float b0 = a * df.x;
    float b1 = a * df.y;
    if constexpr (!kOverwrite) {
        const float2 cf = u32_to_f2(cu);
        b0 = fmaf(a, df.x, cf.x);
        b1 = fmaf(a, df.y, cf.y);
    } else {
        (void)cu;
    }
    const float o0 = fmaf(-cs, xf.x, fmaf(dz_r, qf.x, b0));
    const float o1 = fmaf(-cs, xf.y, fmaf(dz_r, qf.y, b1));
    return f2_to_u32(o0, o1);
}

__device__ __forceinline__ U32 attnres_bwd_pair(
    U32 xu,
    U32 du,
    U32 qu,
    U32 cu,
    float a,
    float dz_r,
    float cs,
    float& dq0,
    float& dq1
) noexcept {
    return attnres_bwd_pair_t<false>(xu, du, qu, cu, a, dz_r, cs, dq0, dq1);
}

__device__ __forceinline__ float rms_bwd_dot_pair(U32 du, U32 xu, U32 gu) noexcept {
    const float2 df = u32_to_f2(du);
    const float2 xf = u32_to_f2(xu);
    const float2 gf = u32_to_f2(gu);
    return fmaf(df.x * gf.x, xf.x, df.y * gf.y * xf.y);
}

__device__ __forceinline__ U32
rms_bwd_out_pair(U32 du, U32 xu, U32 gu, float rstd, float coeff, float& dg0, float& dg1) noexcept {
    const float2 df = u32_to_f2(du);
    const float2 xf = u32_to_f2(xu);
    const float2 gf = u32_to_f2(gu);
    const float dr0 = df.x * rstd;
    const float dr1 = df.y * rstd;
    dg0 = fmaf(dr0, xf.x, dg0);
    dg1 = fmaf(dr1, xf.y, dg1);
    return f2_to_u32(fmaf(-xf.x, coeff, dr0 * gf.x), fmaf(-xf.y, coeff, dr1 * gf.y));
}

struct Float8 {
    float v0 = 0.0F;
    float v1 = 0.0F;
    float v2 = 0.0F;
    float v3 = 0.0F;
    float v4 = 0.0F;
    float v5 = 0.0F;
    float v6 = 0.0F;
    float v7 = 0.0F;
};

__device__ __forceinline__ void f8_set_u4(Float8& o, uint4 x) {
    const float2 f0 = u32_to_f2(x.x);
    const float2 f1 = u32_to_f2(x.y);
    const float2 f2 = u32_to_f2(x.z);
    const float2 f3 = u32_to_f2(x.w);
    o.v0 = f0.x;
    o.v1 = f0.y;
    o.v2 = f1.x;
    o.v3 = f1.y;
    o.v4 = f2.x;
    o.v5 = f2.y;
    o.v6 = f3.x;
    o.v7 = f3.y;
}

__device__ __forceinline__ void f8_add_u4(Float8& o, uint4 x) noexcept {
    const float2 f0 = u32_to_f2(x.x);
    const float2 f1 = u32_to_f2(x.y);
    const float2 f2 = u32_to_f2(x.z);
    const float2 f3 = u32_to_f2(x.w);
    o.v0 += f0.x;
    o.v1 += f0.y;
    o.v2 += f1.x;
    o.v3 += f1.y;
    o.v4 += f2.x;
    o.v5 += f2.y;
    o.v6 += f3.x;
    o.v7 += f3.y;
}

__device__ __forceinline__ float f8_sum_sq(const Float8& o) noexcept {
    return fmaf(
        o.v0,
        o.v0,
        fmaf(
            o.v1,
            o.v1,
            fmaf(
                o.v2,
                o.v2,
                fmaf(o.v3, o.v3, fmaf(o.v4, o.v4, fmaf(o.v5, o.v5, fmaf(o.v6, o.v6, o.v7 * o.v7))))
            )
        )
    );
}

__device__ __forceinline__ void f8_fma_u4(Float8& o, uint4 x, float a) noexcept {
    const float2 f0 = u32_to_f2(x.x);
    const float2 f1 = u32_to_f2(x.y);
    const float2 f2 = u32_to_f2(x.z);
    const float2 f3 = u32_to_f2(x.w);
    o.v0 = fmaf(a, f0.x, o.v0);
    o.v1 = fmaf(a, f0.y, o.v1);
    o.v2 = fmaf(a, f1.x, o.v2);
    o.v3 = fmaf(a, f1.y, o.v3);
    o.v4 = fmaf(a, f2.x, o.v4);
    o.v5 = fmaf(a, f2.y, o.v5);
    o.v6 = fmaf(a, f3.x, o.v6);
    o.v7 = fmaf(a, f3.y, o.v7);
}

}  // namespace hydra3::v72::gh200::block_ops_detail

namespace hydra3::v72::gh200 {

using namespace block_ops_detail;
namespace ptx = hydra3::v72::gh200::detail;

}  // namespace hydra3::v72::gh200
