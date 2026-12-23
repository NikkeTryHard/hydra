#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "hydra3/v72/arch/gh200_opt.hpp"
#include "v72/arch/gh200/detail/gh200_ptx.cuh"

namespace hydra3::v72::gh200 {
namespace {

namespace ptx = hydra3::v72::gh200::detail;
using Bf16 = __nv_bfloat16;
using Sz = std::size_t;
using U32 = std::uint32_t;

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

__device__ __forceinline__ float f8_rms_bwd_dot(uint4 dy4, const Float8& x, uint4 g4) noexcept {
    const float2 d0 = u32_to_f2(dy4.x);
    const float2 d1 = u32_to_f2(dy4.y);
    const float2 d2 = u32_to_f2(dy4.z);
    const float2 d3 = u32_to_f2(dy4.w);
    const float2 gf0 = u32_to_f2(g4.x);
    const float2 gf1 = u32_to_f2(g4.y);
    const float2 gf2 = u32_to_f2(g4.z);
    const float2 gf3 = u32_to_f2(g4.w);
    return fmaf(
        d0.x * gf0.x,
        x.v0,
        fmaf(
            d0.y * gf0.y,
            x.v1,
            fmaf(
                d1.x * gf1.x,
                x.v2,
                fmaf(
                    d1.y * gf1.y,
                    x.v3,
                    fmaf(
                        d2.x * gf2.x,
                        x.v4,
                        fmaf(d2.y * gf2.y, x.v5, fmaf(d3.x * gf3.x, x.v6, (d3.y * gf3.y) * x.v7))
                    )
                )
            )
        )
    );
}

template <bool kAccLoopEmb>
__device__ __forceinline__ U32 f8_rms_bwd_pair(
    U32 dy_u,
    float x0,
    float x1,
    U32 g_u,
    float rstd,
    float coeff,
    bool valid,
    int hw_hi,
    float& dg0,
    float& dg1,
    float* s_dle,
    int col0
) noexcept {
    float o0 = 0.0F;
    float o1 = 0.0F;
    if (valid) {
        const float2 df = u32_to_f2(dy_u);
        const float2 gf = u32_to_f2(g_u);
        const float dr0 = df.x * rstd;
        const float dr1 = df.y * rstd;
        dg0 = fmaf(dr0, x0, dg0);
        dg1 = fmaf(dr1, x1, dg1);
        o0 = fmaf(-x0, coeff, dr0 * gf.x);
        o1 = fmaf(-x1, coeff, dr1 * gf.y);
    }
    if constexpr (kAccLoopEmb) {
        const float s0 = o0 + __shfl_xor_sync(kFullMask, o0, 16);
        const float s1 = o1 + __shfl_xor_sync(kFullMask, o1, 16);
        if (hw_hi == 0) {
            atomicAdd(s_dle + col0, s0);
            atomicAdd(s_dle + col0 + 1, s1);
        }
    }
    return f2_to_u32(o0, o1);
}

__device__ __forceinline__ void f8_store_bf16(const Float8& o, Bf16* dst) noexcept {
    ptx::st_global_v4_u32(
        dst,
        make_uint4(
            f2_to_u32(o.v0, o.v1),
            f2_to_u32(o.v2, o.v3),
            f2_to_u32(o.v4, o.v5),
            f2_to_u32(o.v6, o.v7)
        )
    );
}

__device__ __forceinline__ float u4_rms_bwd_dot(uint4 dy4, uint4 x4, uint4 g4) noexcept {
    return rms_bwd_dot_pair(dy4.x, x4.x, g4.x) + rms_bwd_dot_pair(dy4.y, x4.y, g4.y) +
        rms_bwd_dot_pair(dy4.z, x4.z, g4.z) + rms_bwd_dot_pair(dy4.w, x4.w, g4.w);
}

__device__ __forceinline__ uint4 add_u4_bf16(uint4 a, uint4 b) noexcept {
    const float2 a0 = u32_to_f2(a.x);
    const float2 a1 = u32_to_f2(a.y);
    const float2 a2 = u32_to_f2(a.z);
    const float2 a3 = u32_to_f2(a.w);
    const float2 b0 = u32_to_f2(b.x);
    const float2 b1 = u32_to_f2(b.y);
    const float2 b2 = u32_to_f2(b.z);
    const float2 b3 = u32_to_f2(b.w);
    return make_uint4(
        f2_to_u32(a0.x + b0.x, a0.y + b0.y),
        f2_to_u32(a1.x + b1.x, a1.y + b1.y),
        f2_to_u32(a2.x + b2.x, a2.y + b2.y),
        f2_to_u32(a3.x + b3.x, a3.y + b3.y)
    );
}

template <int kNumSrc>
__device__ __forceinline__ const Bf16* pick_src_fwd(
    const BlockAttnResRmsNormFwdGh200Views& v,
    int s
) noexcept {
    if constexpr (kNumSrc == 1) {
        return v.sources_bf16[0];
    } else if constexpr (kNumSrc == 2) {
        return (s == 0) ? v.sources_bf16[0] : v.sources_bf16[1];
    } else if constexpr (kNumSrc == 3) {
        return (s == 0) ? v.sources_bf16[0] : ((s == 1) ? v.sources_bf16[1] : v.sources_bf16[2]);
    } else {
        return (s == 0)
            ? v.sources_bf16[0]
            : ((s == 1) ? v.sources_bf16[1] : ((s == 2) ? v.sources_bf16[2] : v.sources_bf16[3]));
    }
}

template <int kNumSrc, typename Views>
__device__ __forceinline__ const Bf16* pick_src_bwd(const Views& v, int s) noexcept {
    if constexpr (kNumSrc == 1) {
        return v.sources_bf16[0];
    } else if constexpr (kNumSrc == 2) {
        return (s == 0) ? v.sources_bf16[0] : v.sources_bf16[1];
    } else if constexpr (kNumSrc == 3) {
        return (s == 0) ? v.sources_bf16[0] : ((s == 1) ? v.sources_bf16[1] : v.sources_bf16[2]);
    } else {
        return (s == 0)
            ? v.sources_bf16[0]
            : ((s == 1) ? v.sources_bf16[1] : ((s == 2) ? v.sources_bf16[2] : v.sources_bf16[3]));
    }
}

template <int kNumSrc, typename Views>
__device__ __forceinline__ Bf16* pick_dsrc_bwd(const Views& v, int s) noexcept {
    if constexpr (kNumSrc == 1) {
        return v.d_sources_bf16_io[0];
    } else if constexpr (kNumSrc == 2) {
        return (s == 0) ? v.d_sources_bf16_io[0] : v.d_sources_bf16_io[1];
    } else if constexpr (kNumSrc == 3) {
        return (s == 0) ? v.d_sources_bf16_io[0]
                        : ((s == 1) ? v.d_sources_bf16_io[1] : v.d_sources_bf16_io[2]);
    } else {
        return (s == 0) ? v.d_sources_bf16_io[0]
                        : ((s == 1) ? v.d_sources_bf16_io[1]
                                    : ((s == 2) ? v.d_sources_bf16_io[2] : v.d_sources_bf16_io[3]));
    }
}

// Bank-conflict-free full-warp W=256 epilogue reduction: warp 0 flushes cols 8*vec+[0..3],
// warp 1 flushes cols 8*vec+[4..7] via Hopper fire-and-forget red.global.v4.f32.add.
__device__ __forceinline__ void flush_warp_sred8_v4(
    const float4 (&s_acc)[kArWarps][2][32],
    int tid,
    float* dst_f32
) noexcept {
    if (tid < 64) {
        const int sub = tid >> 5;
        const int vec = tid & 31;
        const float4 a0 = s_acc[0][sub][vec];
        const float4 a1 = s_acc[1][sub][vec];
        const float4 a2 = s_acc[2][sub][vec];
        const float4 a3 = s_acc[3][sub][vec];
        ptx::red_global_add_v4_f32(
            dst_f32 + vec * 8 + sub * 4,
            a0.x + a1.x + a2.x + a3.x,
            a0.y + a1.y + a2.y + a3.y,
            a0.z + a1.z + a2.z + a3.z,
            a0.w + a1.w + a2.w + a3.w
        );
    }
}

// Full-warp W=256 RMSNorm backward output + zero-conflict float4 SMEM accumulation for d_gamma
// (and optional d_loop_emb without SMEM atomics or warp shuffles). Splits low/high pairs to
// cut peak temporary register pressure in half.
template <bool kAccLoopEmb>
__device__ __forceinline__ uint4 f8_rms_bwd_u4_sred(
    uint4 dy,
    const Float8& ar,
    uint4 g,
    float rstd,
    float coeff,
    float4 (&s_dg4)[kArWarps][2][32],
    float4 (&s_dle4)[kAccLoopEmb ? kArWarps : 1][kAccLoopEmb ? 2 : 1][kAccLoopEmb ? 32 : 1],
    int warp,
    int lane
) noexcept {
    auto pair =
        [&](U32 dy_u, float x0, float x1, U32 g_u, float& dg0, float& dg1, float& o0, float& o1)
        -> U32 {
        const float2 df = u32_to_f2(dy_u);
        const float2 gf = u32_to_f2(g_u);
        const float dr0 = df.x * rstd;
        const float dr1 = df.y * rstd;
        dg0 = dr0 * x0;
        dg1 = dr1 * x1;
        o0 = fmaf(-x0, coeff, dr0 * gf.x);
        o1 = fmaf(-x1, coeff, dr1 * gf.y);
        return f2_to_u32(o0, o1);
    };
    float dg0 = 0.0F;
    float dg1 = 0.0F;
    float dg2 = 0.0F;
    float dg3 = 0.0F;
    float o0 = 0.0F;
    float o1 = 0.0F;
    float o2 = 0.0F;
    float o3 = 0.0F;
    const U32 u0 = pair(dy.x, ar.v0, ar.v1, g.x, dg0, dg1, o0, o1);
    const U32 u1 = pair(dy.y, ar.v2, ar.v3, g.y, dg2, dg3, o2, o3);
    {
        float4 a = s_dg4[warp][0][lane];
        a.x += dg0;
        a.y += dg1;
        a.z += dg2;
        a.w += dg3;
        s_dg4[warp][0][lane] = a;
        if constexpr (kAccLoopEmb) {
            float4 le = s_dle4[warp][0][lane];
            le.x += o0;
            le.y += o1;
            le.z += o2;
            le.w += o3;
            s_dle4[warp][0][lane] = le;
        } else {
            (void)s_dle4;
        }
    }
    const U32 u2 = pair(dy.z, ar.v4, ar.v5, g.z, dg0, dg1, o0, o1);
    const U32 u3 = pair(dy.w, ar.v6, ar.v7, g.w, dg2, dg3, o2, o3);
    {
        float4 b = s_dg4[warp][1][lane];
        b.x += dg0;
        b.y += dg1;
        b.z += dg2;
        b.w += dg3;
        s_dg4[warp][1][lane] = b;
        if constexpr (kAccLoopEmb) {
            float4 le = s_dle4[warp][1][lane];
            le.x += o0;
            le.y += o1;
            le.z += o2;
            le.w += o3;
            s_dle4[warp][1][lane] = le;
        }
    }
    return make_uint4(u0, u1, u2, u3);
}

// Bank-conflict-free warp-combined reduction into [warp][slot 0..5][hl 0..15] float4 SMEM.
// Only half-warp 0 touches SMEM (stride-1 float4 -> 0 bank conflicts on LDS.128/STS.128!).
__device__ __forceinline__ void accum_warp_sred8(
    float4 (&s_acc)[kArWarps][6][16],
    int warp,
    int hw_hi,
    int hl,
    int c,
    float v0,
    float v1,
    float v2,
    float v3,
    float v4,
    float v5,
    float v6,
    float v7
) noexcept {
    v0 += __shfl_xor_sync(kFullMask, v0, 16);
    v1 += __shfl_xor_sync(kFullMask, v1, 16);
    v2 += __shfl_xor_sync(kFullMask, v2, 16);
    v3 += __shfl_xor_sync(kFullMask, v3, 16);
    v4 += __shfl_xor_sync(kFullMask, v4, 16);
    v5 += __shfl_xor_sync(kFullMask, v5, 16);
    v6 += __shfl_xor_sync(kFullMask, v6, 16);
    v7 += __shfl_xor_sync(kFullMask, v7, 16);
    if (hw_hi == 0) {
        float4 a = s_acc[warp][c * 2][hl];
        a.x += v0;
        a.y += v1;
        a.z += v2;
        a.w += v3;
        s_acc[warp][c * 2][hl] = a;
        float4 b = s_acc[warp][c * 2 + 1][hl];
        b.x += v4;
        b.y += v5;
        b.z += v6;
        b.w += v7;
        s_acc[warp][c * 2 + 1][hl] = b;
    }
}

__device__ __forceinline__ void flush_sred4_slots_v4(
    const float4 (&s_acc)[kArWarps][6][16],
    int tid,
    float* dst_f32
) noexcept {
    if (tid < 96) {
        const int vec = tid >> 1;  // 0..47 (which 8-BF16 uint4)
        const int sub = tid & 1;  // 0=lo4, 1=hi4
        const int sl = (vec >> 4) * 2 + sub;  // 0..5
        const int hl_e = vec & 15;  // 0..15
        const float4 a0 = s_acc[0][sl][hl_e];
        const float4 a1 = s_acc[1][sl][hl_e];
        const float4 a2 = s_acc[2][sl][hl_e];
        const float4 a3 = s_acc[3][sl][hl_e];
        ptx::red_global_add_v4_f32(
            dst_f32 + tid * 4,
            a0.x + a1.x + a2.x + a3.x,
            a0.y + a1.y + a2.y + a3.y,
            a0.z + a1.z + a2.z + a3.z,
            a0.w + a1.w + a2.w + a3.w
        );
    }
}

__device__ __forceinline__ void f8_store_rms(const Float8& o, uint4 gm, float ln_rstd, Bf16* dst) {
    const float2 g0 = u32_to_f2(gm.x);
    const U32 u0 = f2_to_u32(o.v0 * ln_rstd * g0.x, o.v1 * ln_rstd * g0.y);
    const float2 g1 = u32_to_f2(gm.y);
    const U32 u1 = f2_to_u32(o.v2 * ln_rstd * g1.x, o.v3 * ln_rstd * g1.y);
    const float2 g2 = u32_to_f2(gm.z);
    const U32 u2 = f2_to_u32(o.v4 * ln_rstd * g2.x, o.v5 * ln_rstd * g2.y);
    const float2 g3 = u32_to_f2(gm.w);
    const U32 u3 = f2_to_u32(o.v6 * ln_rstd * g3.x, o.v7 * ln_rstd * g3.y);
    ptx::st_global_v4_u32(dst, make_uint4(u0, u1, u2, u3));
}

__device__ __forceinline__ uint4 attnres_bwd_u4_smem(
    uint4 xv,
    uint4 dhv,
    uint4 qv,
    uint4 cur,
    float a,
    float dz_r,
    float cs,
    float (&s_dq)[kArHalfWarps][8][50],
    int hw,
    int idx
) {
    float dq0 = s_dq[hw][0][idx];
    float dq1 = s_dq[hw][1][idx];
    const U32 u0 = attnres_bwd_pair(xv.x, dhv.x, qv.x, cur.x, a, dz_r, cs, dq0, dq1);
    s_dq[hw][0][idx] = dq0;
    s_dq[hw][1][idx] = dq1;
    float dq2 = s_dq[hw][2][idx];
    float dq3 = s_dq[hw][3][idx];
    const U32 u1 = attnres_bwd_pair(xv.y, dhv.y, qv.y, cur.y, a, dz_r, cs, dq2, dq3);
    s_dq[hw][2][idx] = dq2;
    s_dq[hw][3][idx] = dq3;
    float dq4 = s_dq[hw][4][idx];
    float dq5 = s_dq[hw][5][idx];
    const U32 u2 = attnres_bwd_pair(xv.z, dhv.z, qv.z, cur.z, a, dz_r, cs, dq4, dq5);
    s_dq[hw][4][idx] = dq4;
    s_dq[hw][5][idx] = dq5;
    float dq6 = s_dq[hw][6][idx];
    float dq7 = s_dq[hw][7][idx];
    const U32 u3 = attnres_bwd_pair(xv.w, dhv.w, qv.w, cur.w, a, dz_r, cs, dq6, dq7);
    s_dq[hw][6][idx] = dq6;
    s_dq[hw][7][idx] = dq7;
    return make_uint4(u0, u1, u2, u3);
}

__device__ __forceinline__ uint4 rms_bwd_out_u4_smem(
    uint4 dyv,
    uint4 xv,
    uint4 gv,
    float rstd,
    float coeff,
    float (&s_dg)[kArHalfWarps][8][50],
    int hw,
    int idx
) {
    float dg0 = s_dg[hw][0][idx];
    float dg1 = s_dg[hw][1][idx];
    const U32 u0 = rms_bwd_out_pair(dyv.x, xv.x, gv.x, rstd, coeff, dg0, dg1);
    s_dg[hw][0][idx] = dg0;
    s_dg[hw][1][idx] = dg1;
    float dg2 = s_dg[hw][2][idx];
    float dg3 = s_dg[hw][3][idx];
    const U32 u1 = rms_bwd_out_pair(dyv.y, xv.y, gv.y, rstd, coeff, dg2, dg3);
    s_dg[hw][2][idx] = dg2;
    s_dg[hw][3][idx] = dg3;
    float dg4 = s_dg[hw][4][idx];
    float dg5 = s_dg[hw][5][idx];
    const U32 u2 = rms_bwd_out_pair(dyv.z, xv.z, gv.z, rstd, coeff, dg4, dg5);
    s_dg[hw][4][idx] = dg4;
    s_dg[hw][5][idx] = dg5;
    float dg6 = s_dg[hw][6][idx];
    float dg7 = s_dg[hw][7][idx];
    const U32 u3 = rms_bwd_out_pair(dyv.w, xv.w, gv.w, rstd, coeff, dg6, dg7);
    s_dg[hw][6][idx] = dg6;
    s_dg[hw][7][idx] = dg7;
    return make_uint4(u0, u1, u2, u3);
}

// 1A-256. Half-Warp Pure-128b Zero-SMEM W=256 BlockAttnRes + RMSNorm Fwd (GH200)
//         16 lanes x 2 uint4 = 256 exact (0 dead lanes, 0 B SMEM, 0 barriers, STACK: 0!)
template <int kNumSrc, bool kHasExtras>
__global__ void
__launch_bounds__(kArThreads, fwd_w256_bounds_occ<kNumSrc>()) v72_block_attnres_rmsnorm_fwd_gh200_w256_kernel(
    BlockAttnResV72Config cfg,
    BlockAttnResRmsNormFwdGh200Views v
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int hw = tid >> 4;  // 0..7 (1 half-warp per row)
    const int hl = tid & 15;  // 0..15 (16 lanes x 2 uint4 = 256 exact)
    const int row = static_cast<int>(blockIdx.x) * kArHalfWarps + hw;
    if (row >= cfg.rows) {
        return;
    }

    constexpr float kInv256 = 1.0F / 256.0F;
    const Sz r_off = static_cast<Sz>(row) * 256U;
    const Sz s_off = static_cast<Sz>(row) * static_cast<Sz>(kNumSrc);

    Float8 o0{};
    Float8 o1{};
    float ln_rstd = 0.0F;

    if constexpr (kNumSrc == 1) {
        const auto* sp = reinterpret_cast<const uint4*>(v.sources_bf16[0] + r_off);
        const uint4 x0 = __ldg(sp + hl);
        const uint4 x1 = __ldg(sp + hl + 16);
        const float ss = half_warp_sum(sum_sq_u4(x0) + sum_sq_u4(x1));
        const float rstd = rsqrtf(ss * kInv256 + cfg.eps);
        if (hl == 0) {
            if (v.rstd_out != nullptr) {
                v.rstd_out[s_off] = rstd;
            }
            if (v.alpha_out != nullptr) {
                v.alpha_out[s_off] = 1.0F;
            }
        }
        f8_set_u4(o0, x0);
        f8_set_u4(o1, x1);
        if constexpr (kHasExtras) {
            if (v.loop_emb_opt != nullptr) {
                const auto* lp = reinterpret_cast<const uint4*>(v.loop_emb_opt);
                f8_add_u4(o0, __ldg(lp + hl));
                f8_add_u4(o1, __ldg(lp + hl + 16));
                ln_rstd = rsqrtf(half_warp_sum(f8_sum_sq(o0) + f8_sum_sq(o1)) * kInv256 + cfg.eps);
            } else {
                ln_rstd = rstd;
            }
            if (v.ar_out_opt != nullptr) {
                Bf16* ar_dst = v.ar_out_opt + r_off;
                f8_store_bf16(o0, ar_dst + hl * 8);
                f8_store_bf16(o1, ar_dst + (hl + 16) * 8);
            }
        } else {
            ln_rstd = rstd;
        }
    } else {
        uint4 x0[kNumSrc];
        uint4 x1[kNumSrc];
#pragma unroll
        for (int s = 0; s < kNumSrc; ++s) {
            const auto* sp = reinterpret_cast<const uint4*>(pick_src_fwd<kNumSrc>(v, s) + r_off);
            x0[s] = __ldg(sp + hl);
            x1[s] = __ldg(sp + hl + 16);
        }

        float ss[kNumSrc];
        float dq[kNumSrc];
        const auto* qp = reinterpret_cast<const uint4*>(v.query_bf16);
        {
            const uint4 q0 = __ldg(qp + hl);
#pragma unroll
            for (int s = 0; s < kNumSrc; ++s) {
                ss[s] = sum_sq_u4(x0[s]);
                dq[s] = dot_u4(x0[s], q0);
            }
        }
        {
            const uint4 q1 = __ldg(qp + hl + 16);
#pragma unroll
            for (int s = 0; s < kNumSrc; ++s) {
                ss[s] += sum_sq_u4(x1[s]);
                dq[s] += dot_u4(x1[s], q1);
            }
        }

        float logits[kNumSrc];
#pragma unroll
        for (int s = 0; s < kNumSrc; ++s) {
            const float rstd = rsqrtf(half_warp_sum(ss[s]) * kInv256 + cfg.eps);
            logits[s] = half_warp_sum(dq[s]) * rstd;
            if (hl == 0 && v.rstd_out != nullptr) {
                v.rstd_out[s_off + static_cast<Sz>(s)] = rstd;
            }
        }

        float mx = logits[0];
#pragma unroll
        for (int s = 1; s < kNumSrc; ++s) {
            mx = fmaxf(mx, logits[s]);
        }
        float alpha[kNumSrc];
        float sm = 0.0F;
#pragma unroll
        for (int s = 0; s < kNumSrc; ++s) {
            const float e = __expf(logits[s] - mx);
            alpha[s] = e;
            sm += e;
        }
        const float inv_sm = __frcp_rn(sm);
#pragma unroll
        for (int s = 0; s < kNumSrc; ++s) {
            alpha[s] *= inv_sm;
            if (hl == 0 && v.alpha_out != nullptr) {
                v.alpha_out[s_off + static_cast<Sz>(s)] = alpha[s];
            }
        }

#pragma unroll
        for (int s = 0; s < kNumSrc; ++s) {
            f8_fma_u4(o0, x0[s], alpha[s]);
        }
#pragma unroll
        for (int s = 0; s < kNumSrc; ++s) {
            f8_fma_u4(o1, x1[s], alpha[s]);
        }

        if constexpr (kHasExtras) {
            if (v.loop_emb_opt != nullptr) {
                const auto* lp = reinterpret_cast<const uint4*>(v.loop_emb_opt);
                f8_add_u4(o0, __ldg(lp + hl));
                f8_add_u4(o1, __ldg(lp + hl + 16));
            }
            if (v.ar_out_opt != nullptr) {
                Bf16* ar_dst = v.ar_out_opt + r_off;
                f8_store_bf16(o0, ar_dst + hl * 8);
                f8_store_bf16(o1, ar_dst + (hl + 16) * 8);
            }
        }
        ln_rstd = rsqrtf(half_warp_sum(f8_sum_sq(o0) + f8_sum_sq(o1)) * kInv256 + cfg.eps);
    }

    if (hl == 0 && v.ln_rstd_out != nullptr) {
        v.ln_rstd_out[row] = ln_rstd;
    }

    Bf16* ln_dst = v.ln_out_bf16 + r_off;
    const auto* gp = reinterpret_cast<const uint4*>(v.rms_gamma_bf16);
    f8_store_rms(o0, __ldg(gp + hl), ln_rstd, ln_dst + hl * 8);
    f8_store_rms(o1, __ldg(gp + hl + 16), ln_rstd, ln_dst + (hl + 16) * 8);
}

// 1A. Half-Warp Pure-128b Zero-SMEM W=384 BlockAttnRes + RMSNorm Fwd (GH200)
//     16 lanes x 3 uint4 = 384 exact (100% pure 128-bit coalesced LDG/STG, ZERO uint2 tail!),
//     issues all kNumSrc source loads upfront before reduction for maximum HBM3 MLP,
//     8 rows/CTA, 0 B SMEM, 0 barriers, STACK: 0!
template <int kNumSrc, bool kHasExtras>
__global__ void
__launch_bounds__(kArThreads, fwd_w384_bounds_occ<kNumSrc>()) v72_block_attnres_rmsnorm_fwd_gh200_w384_kernel(
    BlockAttnResV72Config cfg,
    BlockAttnResRmsNormFwdGh200Views v
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int hw = tid >> 4;  // 0..7 (1 half-warp per row)
    const int hl = tid & 15;  // 0..15 (16 lanes x 3 uint4 = 384 exact)
    const int row = static_cast<int>(blockIdx.x) * kArHalfWarps + hw;
    if (row >= cfg.rows) {
        return;
    }

    constexpr float kInv384 = 1.0F / 384.0F;
    const Sz r_off = static_cast<Sz>(row) * 384U;
    const Sz s_off = static_cast<Sz>(row) * static_cast<Sz>(kNumSrc);

    Float8 o0{};
    Float8 o1{};
    Float8 o2{};
    float ln_rstd = 0.0F;

    if constexpr (kNumSrc == 1) {
        const auto* sp = reinterpret_cast<const uint4*>(v.sources_bf16[0] + r_off);
        const uint4 x0 = __ldg(sp + hl);
        const uint4 x1 = __ldg(sp + hl + 16);
        const uint4 x2 = __ldg(sp + hl + 32);
        const float ss = half_warp_sum(sum_sq_u4(x0) + sum_sq_u4(x1) + sum_sq_u4(x2));
        const float rstd = rsqrtf(ss * kInv384 + cfg.eps);
        if (hl == 0) {
            if (v.rstd_out != nullptr) {
                v.rstd_out[s_off] = rstd;
            }
            if (v.alpha_out != nullptr) {
                v.alpha_out[s_off] = 1.0F;
            }
        }
        f8_set_u4(o0, x0);
        f8_set_u4(o1, x1);
        f8_set_u4(o2, x2);
        if constexpr (kHasExtras) {
            if (v.loop_emb_opt != nullptr) {
                const auto* lp = reinterpret_cast<const uint4*>(v.loop_emb_opt);
                f8_add_u4(o0, __ldg(lp + hl));
                f8_add_u4(o1, __ldg(lp + hl + 16));
                f8_add_u4(o2, __ldg(lp + hl + 32));
                ln_rstd = rsqrtf(
                    half_warp_sum(f8_sum_sq(o0) + f8_sum_sq(o1) + f8_sum_sq(o2)) * kInv384 + cfg.eps
                );
            } else {
                ln_rstd = rstd;
            }
            if (v.ar_out_opt != nullptr) {
                Bf16* ar_dst = v.ar_out_opt + r_off;
                f8_store_bf16(o0, ar_dst + hl * 8);
                f8_store_bf16(o1, ar_dst + (hl + 16) * 8);
                f8_store_bf16(o2, ar_dst + (hl + 32) * 8);
            }
        } else {
            ln_rstd = rstd;
        }
    } else {
        // Issue ALL kNumSrc x 3 LDG.128 loads upfront before any reduction/rsqrtf/__expf!
        uint4 x0[kNumSrc];
        uint4 x1[kNumSrc];
        uint4 x2[kNumSrc];
#pragma unroll
        for (int s = 0; s < kNumSrc; ++s) {
            const auto* sp = reinterpret_cast<const uint4*>(pick_src_fwd<kNumSrc>(v, s) + r_off);
            x0[s] = __ldg(sp + hl);
            x1[s] = __ldg(sp + hl + 16);
            x2[s] = __ldg(sp + hl + 32);
        }

        float ss[kNumSrc];
        float dq[kNumSrc];
        const auto* qp = reinterpret_cast<const uint4*>(v.query_bf16);
        {
            const uint4 q0 = __ldg(qp + hl);
#pragma unroll
            for (int s = 0; s < kNumSrc; ++s) {
                ss[s] = sum_sq_u4(x0[s]);
                dq[s] = dot_u4(x0[s], q0);
            }
        }
        {
            const uint4 q1 = __ldg(qp + hl + 16);
#pragma unroll
            for (int s = 0; s < kNumSrc; ++s) {
                ss[s] += sum_sq_u4(x1[s]);
                dq[s] += dot_u4(x1[s], q1);
            }
        }
        {
            const uint4 q2 = __ldg(qp + hl + 32);
#pragma unroll
            for (int s = 0; s < kNumSrc; ++s) {
                ss[s] += sum_sq_u4(x2[s]);
                dq[s] += dot_u4(x2[s], q2);
            }
        }

        float logits[kNumSrc];
#pragma unroll
        for (int s = 0; s < kNumSrc; ++s) {
            const float rstd = rsqrtf(half_warp_sum(ss[s]) * kInv384 + cfg.eps);
            logits[s] = half_warp_sum(dq[s]) * rstd;
            if (hl == 0 && v.rstd_out != nullptr) {
                v.rstd_out[s_off + static_cast<Sz>(s)] = rstd;
            }
        }

        float mx = logits[0];
#pragma unroll
        for (int s = 1; s < kNumSrc; ++s) {
            mx = fmaxf(mx, logits[s]);
        }
        float alpha[kNumSrc];
        float sm = 0.0F;
#pragma unroll
        for (int s = 0; s < kNumSrc; ++s) {
            const float e = __expf(logits[s] - mx);
            alpha[s] = e;
            sm += e;
        }
        const float inv_sm = __frcp_rn(sm);
#pragma unroll
        for (int s = 0; s < kNumSrc; ++s) {
            alpha[s] *= inv_sm;
            if (hl == 0 && v.alpha_out != nullptr) {
                v.alpha_out[s_off + static_cast<Sz>(s)] = alpha[s];
            }
        }

#pragma unroll
        for (int s = 0; s < kNumSrc; ++s) {
            f8_fma_u4(o0, x0[s], alpha[s]);
        }
#pragma unroll
        for (int s = 0; s < kNumSrc; ++s) {
            f8_fma_u4(o1, x1[s], alpha[s]);
        }
#pragma unroll
        for (int s = 0; s < kNumSrc; ++s) {
            f8_fma_u4(o2, x2[s], alpha[s]);
        }

        if constexpr (kHasExtras) {
            if (v.loop_emb_opt != nullptr) {
                const auto* lp = reinterpret_cast<const uint4*>(v.loop_emb_opt);
                f8_add_u4(o0, __ldg(lp + hl));
                f8_add_u4(o1, __ldg(lp + hl + 16));
                f8_add_u4(o2, __ldg(lp + hl + 32));
            }
            if (v.ar_out_opt != nullptr) {
                Bf16* ar_dst = v.ar_out_opt + r_off;
                f8_store_bf16(o0, ar_dst + hl * 8);
                f8_store_bf16(o1, ar_dst + (hl + 16) * 8);
                f8_store_bf16(o2, ar_dst + (hl + 32) * 8);
            }
        }
        ln_rstd = rsqrtf(
            half_warp_sum(f8_sum_sq(o0) + f8_sum_sq(o1) + f8_sum_sq(o2)) * kInv384 + cfg.eps
        );
    }

    if (hl == 0 && v.ln_rstd_out != nullptr) {
        v.ln_rstd_out[row] = ln_rstd;
    }

    Bf16* ln_dst = v.ln_out_bf16 + r_off;
    const auto* gp = reinterpret_cast<const uint4*>(v.rms_gamma_bf16);
    f8_store_rms(o0, __ldg(gp + hl), ln_rstd, ln_dst + hl * 8);
    f8_store_rms(o1, __ldg(gp + hl + 16), ln_rstd, ln_dst + (hl + 16) * 8);
    f8_store_rms(o2, __ldg(gp + hl + 32), ln_rstd, ln_dst + (hl + 32) * 8);
}

// 1B. Generic W<=512 Fused BlockAttnRes + RMSNorm Fwd Fallback (18m/21m)
template <int kNumSrc, int kSmemCols>
__global__ void __launch_bounds__(kArThreads, 6) v72_block_attnres_rmsnorm_fwd_gh200_kernel(
    BlockAttnResV72Config cfg,
    BlockAttnResRmsNormFwdGh200Views v
) {
    __shared__ const Bf16* s_src[kNumSrc];
    __shared__ uint4 s_x[kArWarps][kNumSrc][kSmemCols];
    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < kNumSrc; ++s) {
            s_src[s] = v.sources_bf16[s];
        }
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * kArWarps + warp;
    if (row >= cfg.rows) {
        return;
    }

    const int vecs = cfg.width >> 3;
    const float inv_w = 1.0F / static_cast<float>(cfg.width);
    const Sz r_off = static_cast<Sz>(row) * static_cast<Sz>(cfg.width);
    const Sz s_off = static_cast<Sz>(row) * static_cast<Sz>(kNumSrc);

    uint4 qw[kGh200MaxChunks];
#pragma unroll
    for (int c = 0; c < kGh200MaxChunks; ++c) {
        const int idx = lane + c * 32;
        qw[c] = (idx < vecs) ? *reinterpret_cast<const uint4*>(v.query_bf16 + idx * 8) : uint4{};
    }

    float logits[kNumSrc];
#pragma unroll
    for (int s = 0; s < kNumSrc; ++s) {
        const Bf16* sp = s_src[s] + r_off;
        float ss = 0.0F;
        float dq = 0.0F;
#pragma unroll
        for (int c = 0; c < kGh200MaxChunks; ++c) {
            const int idx = lane + c * 32;
            if (idx < vecs) {
                const uint4 xv = *reinterpret_cast<const uint4*>(sp + idx * 8);
                s_x[warp][s][idx] = xv;
                ss += sum_sq_u4(xv);
                dq += dot_u4(xv, qw[c]);
            }
        }
        ss = warp_sum(ss);
        dq = warp_sum(dq);
        const float rstd = rsqrtf(ss * inv_w + cfg.eps);
        logits[s] = dq * rstd;
        if (lane == 0 && v.rstd_out != nullptr) {
            v.rstd_out[s_off + static_cast<Sz>(s)] = rstd;
        }
    }

    float mx = logits[0];
#pragma unroll
    for (int s = 1; s < kNumSrc; ++s) {
        mx = fmaxf(mx, logits[s]);
    }
    float alpha[kNumSrc];
    float sm = 0.0F;
#pragma unroll
    for (int s = 0; s < kNumSrc; ++s) {
        const float e = __expf(logits[s] - mx);
        alpha[s] = e;
        sm += e;
    }
    const float inv_sm = __frcp_rn(sm);
#pragma unroll
    for (int s = 0; s < kNumSrc; ++s) {
        alpha[s] *= inv_sm;
        if (lane == 0 && v.alpha_out != nullptr) {
            v.alpha_out[s_off + static_cast<Sz>(s)] = alpha[s];
        }
    }

    uint4 h_bf16[kGh200MaxChunks];
    float ss_h = 0.0F;
#pragma unroll
    for (int c = 0; c < kGh200MaxChunks; ++c) {
        const int idx = lane + c * 32;
        if (idx < vecs) {
            float o[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
            for (int s = 0; s < kNumSrc; ++s) {
                const float a = alpha[s];
                const uint4 xv = s_x[warp][s][idx];
                const float2 f0 = u32_to_f2(xv.x);
                const float2 f1 = u32_to_f2(xv.y);
                const float2 f2 = u32_to_f2(xv.z);
                const float2 f3 = u32_to_f2(xv.w);
                o[0] = fmaf(a, f0.x, o[0]);
                o[1] = fmaf(a, f0.y, o[1]);
                o[2] = fmaf(a, f1.x, o[2]);
                o[3] = fmaf(a, f1.y, o[3]);
                o[4] = fmaf(a, f2.x, o[4]);
                o[5] = fmaf(a, f2.y, o[5]);
                o[6] = fmaf(a, f3.x, o[6]);
                o[7] = fmaf(a, f3.y, o[7]);
            }
            if (v.loop_emb_opt != nullptr) {
                const uint4 lv = *reinterpret_cast<const uint4*>(v.loop_emb_opt + idx * 8);
                auto add_l = [](U32 pre_u, U32 lu) -> U32 {
                    const float2 pf = u32_to_f2(pre_u);
                    const float2 lf = u32_to_f2(lu);
                    return f2_to_u32(pf.x + lf.x, pf.y + lf.y);
                };
                h_bf16[c] = make_uint4(
                    add_l(f2_to_u32(o[0], o[1]), lv.x),
                    add_l(f2_to_u32(o[2], o[3]), lv.y),
                    add_l(f2_to_u32(o[4], o[5]), lv.z),
                    add_l(f2_to_u32(o[6], o[7]), lv.w)
                );
            } else {
                h_bf16[c] = make_uint4(
                    f2_to_u32(o[0], o[1]),
                    f2_to_u32(o[2], o[3]),
                    f2_to_u32(o[4], o[5]),
                    f2_to_u32(o[6], o[7])
                );
            }
            if (v.ar_out_opt != nullptr) {
                *reinterpret_cast<uint4*>(v.ar_out_opt + r_off + idx * 8) = h_bf16[c];
            }
            ss_h += sum_sq_u4(h_bf16[c]);
        } else {
            h_bf16[c] = uint4{};
        }
    }

    ss_h = warp_sum(ss_h);
    const float ln_rstd = rsqrtf(ss_h * inv_w + cfg.eps);
    if (lane == 0 && v.ln_rstd_out != nullptr) {
        v.ln_rstd_out[row] = ln_rstd;
    }

    Bf16* ln_dst = v.ln_out_bf16 + r_off;
#pragma unroll
    for (int c = 0; c < kGh200MaxChunks; ++c) {
        const int idx = lane + c * 32;
        if (idx < vecs) {
            const uint4 gm = *reinterpret_cast<const uint4*>(v.rms_gamma_bf16 + idx * 8);
            *reinterpret_cast<uint4*>(ln_dst + idx * 8) = make_uint4(
                rms_scale_pair(h_bf16[c].x, gm.x, ln_rstd),
                rms_scale_pair(h_bf16[c].y, gm.y, ln_rstd),
                rms_scale_pair(h_bf16[c].z, gm.z, ln_rstd),
                rms_scale_pair(h_bf16[c].w, gm.w, ln_rstd)
            );
        }
    }
}

// 2A-256. Full-Warp Zero-SMEM-x W=256 BlockAttnRes BF16 Backward (GH200)
//         32 lanes x 1 uint4 = 256 exact (0 dead lanes, 4 KiB epilogue-only SMEM,
//         parallel upfront LDG.128.CG.L2::256B, streaming .cs stores on s<ns-1, STACK: 0!)
template <int kNumSrc>
__global__ void
__launch_bounds__(kArThreads, ar_bwd_bf16_w256_bounds_occ<kNumSrc>()) v72_block_attnres_bwd_bf16_gh200_w256_kernel(
    BlockAttnResV72Config cfg,
    BlockAttnResV72BwdBf16Views v,
    BlockAttnResBwdGh200Opts opts
) {
    __shared__ float4 s_red[kArWarps][2][32];  // 4 KiB epilogue-only, 0 bank conflicts

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    Float8 dq{};
    constexpr float kInv256 = 1.0F / 256.0F;
    const int total_warps = static_cast<int>(gridDim.x) * kArWarps;
    const int global_warp = static_cast<int>(blockIdx.x) * kArWarps + warp;
    const auto* qp = reinterpret_cast<const uint4*>(v.query_bf16);

#pragma unroll 1
    for (int row = global_warp; row < cfg.rows; row += total_warps) {
        asm volatile("" : "+r"(row));
        const Sz r_off = static_cast<Sz>(row) * 256U;
        const Sz s_off = static_cast<Sz>(row) * static_cast<Sz>(kNumSrc);

        uint4 x[kNumSrc];
#pragma unroll
        for (int s = 0; s < kNumSrc; ++s) {
            const auto* sp = reinterpret_cast<const uint4*>(pick_src_bwd<kNumSrc>(v, s) + r_off);
            x[s] = ld_global_cg_l2_256b_v4_u32(sp + lane);
        }
        const uint4 dh =
            ld_global_cs_v4_u32(reinterpret_cast<const uint4*>(v.d_out_bf16 + r_off) + lane);

        uint4 cur_s[kNumSrc]{};
        if (!opts.overwrite_all) {
#pragma unroll
            for (int s = 0; s < kNumSrc; ++s) {
                const bool use_skip = (s == kNumSrc - 1) && (opts.last_skip_src_opt != nullptr);
                if (use_skip) {
                    cur_s[s] = ld_global_cs_v4_u32(
                        reinterpret_cast<const uint4*>(opts.last_skip_src_opt + r_off) + lane
                    );
                } else {
                    cur_s[s] = ld_global_cg_l2_256b_v4_u32(
                        reinterpret_cast<const uint4*>(pick_dsrc_bwd<kNumSrc>(v, s) + r_off) + lane
                    );
                }
            }
        }

        const uint4 qv = __ldg(qp + lane);
        float da_part[kNumSrc];
        float qd_part[kNumSrc];
#pragma unroll
        for (int s = 0; s < kNumSrc; ++s) {
            da_part[s] = dot_u4(dh, x[s]);
            qd_part[s] = dot_u4(qv, x[s]);
        }

        float a_v[kNumSrc];
        float dalpha[kNumSrc];
        float qdot[kNumSrc];
        float m = 0.0F;
#pragma unroll
        for (int s = 0; s < kNumSrc; ++s) {
            a_v[s] = __ldg(v.alpha + s_off + static_cast<Sz>(s));
            dalpha[s] = warp_sum_uniform(da_part[s]);
            qdot[s] = warp_sum_uniform(qd_part[s]);
            m = fmaf(a_v[s], dalpha[s], m);
        }

#pragma unroll
        for (int s = 0; s < kNumSrc; ++s) {
            const float r = __ldg(v.rstd + s_off + static_cast<Sz>(s));
            const float dz_r = a_v[s] * (dalpha[s] - m) * r;
            const float cs = dz_r * r * r * qdot[s] * kInv256;
            const uint4 cur = opts.overwrite_all ? uint4{} : cur_s[s];
            const U32 u0 =
                attnres_bwd_pair(x[s].x, dh.x, qv.x, cur.x, a_v[s], dz_r, cs, dq.v0, dq.v1);
            const U32 u1 =
                attnres_bwd_pair(x[s].y, dh.y, qv.y, cur.y, a_v[s], dz_r, cs, dq.v2, dq.v3);
            const U32 u2 =
                attnres_bwd_pair(x[s].z, dh.z, qv.z, cur.z, a_v[s], dz_r, cs, dq.v4, dq.v5);
            const U32 u3 =
                attnres_bwd_pair(x[s].w, dh.w, qv.w, cur.w, a_v[s], dz_r, cs, dq.v6, dq.v7);
            Bf16* dst = pick_dsrc_bwd<kNumSrc>(v, s) + r_off + static_cast<Sz>(lane) * 8U;
            const uint4 out_v = make_uint4(u0, u1, u2, u3);
            if (s + 1 < kNumSrc) {
                st_global_cs_v4_u32(dst, out_v);
            } else {
                ptx::st_global_v4_u32(dst, out_v);
            }
        }
    }

    if (v.d_query_f32_io != nullptr) {
        s_red[warp][0][lane] = make_float4(dq.v0, dq.v1, dq.v2, dq.v3);
        s_red[warp][1][lane] = make_float4(dq.v4, dq.v5, dq.v6, dq.v7);
        __syncthreads();
        flush_warp_sred8_v4(s_red, tid, v.d_query_f32_io);
    }
}

// 2A. Exact Half-Warp W=384 BlockAttnRes BF16 Backward (GH200)
//     16 lanes x 3 uint4s = 384 exact -> 0 dead lanes, SMEM-cached s_q[48],
//     8 rows/CTA, fire-and-forget red.global.v4.f32 epilogue, STACK: 0!
template <int kNumSrc>
__global__ void __launch_bounds__(kArThreads, 5) v72_block_attnres_bwd_bf16_gh200_w384_kernel(
    BlockAttnResV72Config cfg,
    BlockAttnResV72BwdBf16Views v,
    BlockAttnResBwdGh200Opts opts
) {
    __shared__ const Bf16* s_src[kNumSrc];
    __shared__ Bf16* s_dsrc[kNumSrc];
    __shared__ uint4 s_q[48];
    __shared__ float s_dalpha[kArHalfWarps][kNumSrc];
    __shared__ float s_qdot[kArHalfWarps][kNumSrc];
    __shared__ uint4 s_x[kArHalfWarps][kNumSrc][48];  // 6..24 KB
    __shared__ float s_dq[kArHalfWarps][8][50];  // 12.8 KB, 0 bank conflicts (400%32==16)

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < kNumSrc) {
        s_src[tid] = v.sources_bf16[tid];
        s_dsrc[tid] = v.d_sources_bf16_io[tid];
    }
    if (tid < 48) {
        s_q[tid] = reinterpret_cast<const uint4*>(v.query_bf16)[tid];
    }
    const int hw = tid >> 4;
    const int hl = tid & 15;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        s_dq[hw][k][hl] = 0.0F;
        s_dq[hw][k][hl + 16] = 0.0F;
        s_dq[hw][k][hl + 32] = 0.0F;
    }
    __syncthreads();

    constexpr float kInv384 = 1.0F / 384.0F;
    const int total_hw = static_cast<int>(gridDim.x) * kArHalfWarps;
    const int global_hw = static_cast<int>(blockIdx.x) * kArHalfWarps + hw;

    for (int row = global_hw; row < cfg.rows; row += total_hw) {
        const Sz r_off = static_cast<Sz>(row) * 384U;
        const Sz s_off = static_cast<Sz>(row) * static_cast<Sz>(kNumSrc);
        const auto* dhp = reinterpret_cast<const uint4*>(v.d_out_bf16 + r_off);

        const uint4 dh0 = dhp[hl];
        const uint4 dh1 = dhp[hl + 16];
        const uint4 dh2 = dhp[hl + 32];

#pragma unroll 1
        for (int s = 0; s < kNumSrc; ++s) {
            const auto* sp = reinterpret_cast<const uint4*>(s_src[s] + r_off);
            const uint4 x0 = sp[hl];
            const uint4 x1 = sp[hl + 16];
            const uint4 x2 = sp[hl + 32];
            if (s + 1 < kNumSrc) {
                const auto* sp_n = reinterpret_cast<const uint4*>(s_src[s + 1] + r_off);
                ptx::prefetch_global_l1(sp_n + hl);
                ptx::prefetch_global_l1(sp_n + hl + 16);
                ptx::prefetch_global_l1(sp_n + hl + 32);
            }
            s_x[hw][s][hl] = x0;
            s_x[hw][s][hl + 16] = x1;
            s_x[hw][s][hl + 32] = x2;
            const float da = half_warp_sum(dot_u4(dh0, x0) + dot_u4(dh1, x1) + dot_u4(dh2, x2));
            const float qd = half_warp_sum(
                dot_u4(s_q[hl], x0) + dot_u4(s_q[hl + 16], x1) + dot_u4(s_q[hl + 32], x2)
            );
            if (hl == 0) {
                s_dalpha[hw][s] = da;
                s_qdot[hw][s] = qd;
            }
        }
        const U32 hw_mask = ((threadIdx.x & 16U) == 0U) ? 0x0000FFFFU : 0xFFFF0000U;
        __syncwarp(hw_mask);

        float m = 0.0F;
#pragma unroll
        for (int s = 0; s < kNumSrc; ++s) {
            m = fmaf(__ldg(v.alpha + s_off + static_cast<Sz>(s)), s_dalpha[hw][s], m);
        }

#pragma unroll 1
        for (int s = 0; s < kNumSrc; ++s) {
            const float a = __ldg(v.alpha + s_off + static_cast<Sz>(s));
            const float r = __ldg(v.rstd + s_off + static_cast<Sz>(s));
            const float dz_r = a * (s_dalpha[hw][s] - m) * r;
            const float cs = dz_r * r * r * s_qdot[hw][s] * kInv384;
            Bf16* dvp = s_dsrc[s] + r_off;
            const bool use_skip =
                (!opts.overwrite_all && (s == kNumSrc - 1) && opts.last_skip_src_opt != nullptr);
            const Bf16* cur_base = use_skip ? (opts.last_skip_src_opt + r_off) : dvp;

            {
                const int idx = hl;
                const int col = idx * 8;
                const uint4 cur =
                    opts.overwrite_all ? uint4{} : *reinterpret_cast<const uint4*>(cur_base + col);
                ptx::st_global_v4_u32(
                    dvp + col,
                    attnres_bwd_u4_smem(
                        s_x[hw][s][idx],
                        dh0,
                        s_q[idx],
                        cur,
                        a,
                        dz_r,
                        cs,
                        s_dq,
                        hw,
                        idx
                    )
                );
            }
            {
                const int idx = hl + 16;
                const int col = idx * 8;
                const uint4 cur =
                    opts.overwrite_all ? uint4{} : *reinterpret_cast<const uint4*>(cur_base + col);
                ptx::st_global_v4_u32(
                    dvp + col,
                    attnres_bwd_u4_smem(
                        s_x[hw][s][idx],
                        dh1,
                        s_q[idx],
                        cur,
                        a,
                        dz_r,
                        cs,
                        s_dq,
                        hw,
                        idx
                    )
                );
            }
            {
                const int idx = hl + 32;
                const int col = idx * 8;
                const uint4 cur =
                    opts.overwrite_all ? uint4{} : *reinterpret_cast<const uint4*>(cur_base + col);
                ptx::st_global_v4_u32(
                    dvp + col,
                    attnres_bwd_u4_smem(
                        s_x[hw][s][idx],
                        dh2,
                        s_q[idx],
                        cur,
                        a,
                        dz_r,
                        cs,
                        s_dq,
                        hw,
                        idx
                    )
                );
            }
        }
    }

    if (v.d_query_f32_io != nullptr) {
        __syncthreads();
        if (tid < 96) {
            const int j0 = tid * 4;
            const int idx = j0 >> 3;
            const int k0 = j0 & 7;
            float t0 = 0.0F;
            float t1 = 0.0F;
            float t2 = 0.0F;
            float t3 = 0.0F;
#pragma unroll
            for (int w = 0; w < kArHalfWarps; ++w) {
                t0 += s_dq[w][k0][idx];
                t1 += s_dq[w][k0 + 1][idx];
                t2 += s_dq[w][k0 + 2][idx];
                t3 += s_dq[w][k0 + 3][idx];
            }
            ptx::red_global_add_v4_f32(v.d_query_f32_io + j0, t0, t1, t2, t3);
        }
    }
}

// 2B. Generic W<=512 BlockAttnRes BF16 Backward Fallback (18m/21m)
template <int kNumSrc, int kSmemCols>
__global__ void __launch_bounds__(kArThreads, 6) v72_block_attnres_bwd_bf16_gh200_kernel(
    BlockAttnResV72Config cfg,
    BlockAttnResV72BwdBf16Views v,
    BlockAttnResBwdGh200Opts opts
) {
    __shared__ const Bf16* s_src[kNumSrc];
    __shared__ Bf16* s_dsrc[kNumSrc];

    union BwdSmem {
        uint4 s_x[kArWarps][kNumSrc][kSmemCols];
        float s_red[kArWarps][8][kSmemCols];
    };

    __shared__ BwdSmem smem;

    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < kNumSrc; ++s) {
            s_src[s] = v.sources_bf16[s];
            s_dsrc[s] = v.d_sources_bf16_io[s];
        }
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int vecs = cfg.width >> 3;
    const float inv_w = 1.0F / static_cast<float>(cfg.width);
    const int total_warps = static_cast<int>(gridDim.x) * kArWarps;
    const int global_warp = static_cast<int>(blockIdx.x) * kArWarps + warp;

    float dq_acc[kGh200MaxChunks][8]{};

    for (int row = global_warp; row < cfg.rows; row += total_warps) {
        const Sz r_off = static_cast<Sz>(row) * static_cast<Sz>(cfg.width);
        const Sz s_off = static_cast<Sz>(row) * static_cast<Sz>(kNumSrc);
        const Bf16* dhp = v.d_out_bf16 + r_off;

        uint4 dh_reg[kGh200MaxChunks];
#pragma unroll
        for (int c = 0; c < kGh200MaxChunks; ++c) {
            const int idx = lane + c * 32;
            dh_reg[c] = (idx < vecs) ? *reinterpret_cast<const uint4*>(dhp + idx * 8) : uint4{};
        }

        float dalpha[kNumSrc];
        float qdot[kNumSrc];
#pragma unroll
        for (int s = 0; s < kNumSrc; ++s) {
            const Bf16* sp = s_src[s] + r_off;
            float da = 0.0F;
            float qd = 0.0F;
#pragma unroll
            for (int c = 0; c < kGh200MaxChunks; ++c) {
                const int idx = lane + c * 32;
                if (idx < vecs) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(sp + idx * 8);
                    const uint4 qv = __ldg(reinterpret_cast<const uint4*>(v.query_bf16 + idx * 8));
                    smem.s_x[warp][s][idx] = xv;
                    da += dot_u4(dh_reg[c], xv);
                    qd += dot_u4(qv, xv);
                }
            }
            dalpha[s] = warp_sum(da);
            qdot[s] = warp_sum(qd);
        }

        float m = 0.0F;
#pragma unroll
        for (int s = 0; s < kNumSrc; ++s) {
            m = fmaf(__ldg(v.alpha + s_off + static_cast<Sz>(s)), dalpha[s], m);
        }

#pragma unroll
        for (int s = 0; s < kNumSrc; ++s) {
            const float a = __ldg(v.alpha + s_off + static_cast<Sz>(s));
            const float r = __ldg(v.rstd + s_off + static_cast<Sz>(s));
            const float dz_r = a * (dalpha[s] - m) * r;
            const float cs = dz_r * r * r * qdot[s] * inv_w;
            Bf16* dvp = s_dsrc[s] + r_off;
            const bool use_skip =
                (!opts.overwrite_all && (s == kNumSrc - 1) && opts.last_skip_src_opt != nullptr);
            const Bf16* cur_base = use_skip ? (opts.last_skip_src_opt + r_off) : dvp;
#pragma unroll
            for (int c = 0; c < kGh200MaxChunks; ++c) {
                const int idx = lane + c * 32;
                if (idx < vecs) {
                    const int col = idx * 8;
                    const uint4 xv = smem.s_x[warp][s][idx];
                    const uint4 qv = __ldg(reinterpret_cast<const uint4*>(v.query_bf16 + col));
                    const uint4 cur = opts.overwrite_all
                        ? uint4{}
                        : *reinterpret_cast<const uint4*>(cur_base + col);
                    *reinterpret_cast<uint4*>(dvp + col) = make_uint4(
                        attnres_bwd_pair(
                            xv.x,
                            dh_reg[c].x,
                            qv.x,
                            cur.x,
                            a,
                            dz_r,
                            cs,
                            dq_acc[c][0],
                            dq_acc[c][1]
                        ),
                        attnres_bwd_pair(
                            xv.y,
                            dh_reg[c].y,
                            qv.y,
                            cur.y,
                            a,
                            dz_r,
                            cs,
                            dq_acc[c][2],
                            dq_acc[c][3]
                        ),
                        attnres_bwd_pair(
                            xv.z,
                            dh_reg[c].z,
                            qv.z,
                            cur.z,
                            a,
                            dz_r,
                            cs,
                            dq_acc[c][4],
                            dq_acc[c][5]
                        ),
                        attnres_bwd_pair(
                            xv.w,
                            dh_reg[c].w,
                            qv.w,
                            cur.w,
                            a,
                            dz_r,
                            cs,
                            dq_acc[c][6],
                            dq_acc[c][7]
                        )
                    );
                }
            }
        }
    }

    if (v.d_query_f32_io != nullptr) {
        __syncthreads();
#pragma unroll
        for (int c = 0; c < kGh200MaxChunks; ++c) {
            const int idx = lane + c * 32;
            if (idx < kSmemCols) {
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    smem.s_red[warp][k][idx] = dq_acc[c][k];
                }
            }
        }
        __syncthreads();
        for (int j = tid; j < cfg.width; j += kArThreads) {
            const int idx = j >> 3;
            const int k = j & 7;
            const float tot = smem.s_red[0][k][idx] + smem.s_red[1][k][idx] +
                smem.s_red[2][k][idx] + smem.s_red[3][k][idx];
            atomicAdd(v.d_query_f32_io + j, tot);
        }
    }
}

// 3A-256. Full-Warp Register-Accumulating W=256 Persistent RMSNorm Backward (GH200)
//         32 lanes x 1 uint4 = 256 exact -> 0 dead lanes, gamma + dg[8] in registers (0 SMEM
//         ops in loop!), normal L1/L2 coalesced loads + next-row L1 prefetch, 64-reg cap
//         (32 warps/SM, cross-iter ILP), 4 KiB epilogue-only SMEM, red.global.v4.f32, STACK: 0!
__global__ void __launch_bounds__(
    kArThreads,
    rmsnorm_bwd_w256_bounds_occ()
) v72_rmsnorm_bwd_gh200_w256_kernel(RmsNormV72Config cfg, RmsNormV72BwdViews v) {
    __shared__ float4 s_red[kArWarps][2][32];  // 4 KiB epilogue-only, 0 bank conflicts

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint4 g = __ldg(reinterpret_cast<const uint4*>(v.gamma) + lane);
    Float8 dg{};
    constexpr float kInv256 = 1.0F / 256.0F;
    const int total_warps = static_cast<int>(gridDim.x) * kArWarps;
    const int global_warp = static_cast<int>(blockIdx.x) * kArWarps + warp;

    for (int row = global_warp; row < cfg.rows; row += total_warps) {
        const Sz off = static_cast<Sz>(row) * 256U;
        const uint4 dy = reinterpret_cast<const uint4*>(v.d_y + off)[lane];
        const uint4 x = __ldg(reinterpret_cast<const uint4*>(v.x_in + off) + lane);
        const float rstd = __ldg(v.rstd + row);

        if (row + total_warps < cfg.rows) {
            const Sz noff = static_cast<Sz>(row + total_warps) * 256U;
            ptx::prefetch_global_l1(reinterpret_cast<const uint4*>(v.d_y + noff) + lane);
            ptx::prefetch_global_l1(reinterpret_cast<const uint4*>(v.x_in + noff) + lane);
        }

        const float dot = u4_rms_bwd_dot(dy, x, g);
        const float coeff = warp_sum_uniform(dot) * (rstd * rstd * rstd) * kInv256;

        const U32 u0 = rms_bwd_out_pair(dy.x, x.x, g.x, rstd, coeff, dg.v0, dg.v1);
        const U32 u1 = rms_bwd_out_pair(dy.y, x.y, g.y, rstd, coeff, dg.v2, dg.v3);
        const U32 u2 = rms_bwd_out_pair(dy.z, x.z, g.z, rstd, coeff, dg.v4, dg.v5);
        const U32 u3 = rms_bwd_out_pair(dy.w, x.w, g.w, rstd, coeff, dg.v6, dg.v7);
        ptx::st_global_v4_u32(
            v.d_x_out + off + static_cast<Sz>(lane) * 8U,
            make_uint4(u0, u1, u2, u3)
        );
    }

    if (v.d_gamma_f32_acc != nullptr) {
        s_red[warp][0][lane] = make_float4(dg.v0, dg.v1, dg.v2, dg.v3);
        s_red[warp][1][lane] = make_float4(dg.v4, dg.v5, dg.v6, dg.v7);
        __syncthreads();
        flush_warp_sred8_v4(s_red, tid, v.d_gamma_f32_acc);
    }
}

// 3A. Exact Half-Warp W=384 Persistent RMSNorm Backward (GH200)
//     16 lanes x 3 uint4s = 384 exact -> 0 dead lanes, SMEM s_g[48], red.v4 epilogue!
__global__ void __launch_bounds__(kArThreads, 5) v72_rmsnorm_bwd_gh200_w384_kernel(
    RmsNormV72Config cfg,
    RmsNormV72BwdViews v
) {
    __shared__ uint4 s_g[48];
    __shared__ float s_red[kArHalfWarps][8][50];  // 12.8 KB, 0 bank conflicts (400%32==16)

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 48) {
        s_g[tid] = reinterpret_cast<const uint4*>(v.gamma)[tid];
    }
    const int hw = tid >> 4;
    const int hl = tid & 15;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        s_red[hw][k][hl] = 0.0F;
        s_red[hw][k][hl + 16] = 0.0F;
        s_red[hw][k][hl + 32] = 0.0F;
    }
    __syncthreads();

    constexpr float kInv384 = 1.0F / 384.0F;
    const int total_hw = static_cast<int>(gridDim.x) * kArHalfWarps;
    const int global_hw = static_cast<int>(blockIdx.x) * kArHalfWarps + hw;

    for (int row = global_hw; row < cfg.rows; row += total_hw) {
        const Sz off = static_cast<Sz>(row) * 384U;
        const auto* dy8 = reinterpret_cast<const uint4*>(v.d_y + off);
        const auto* x8 = reinterpret_cast<const uint4*>(v.x_in + off);
        Bf16* dx_base = v.d_x_out + off;
        const float rstd = v.rstd[row];

        const uint4 dy0 = dy8[hl];
        const uint4 x0 = x8[hl];
        const uint4 dy1 = dy8[hl + 16];
        const uint4 x1 = x8[hl + 16];
        const uint4 dy2 = dy8[hl + 32];
        const uint4 x2 = x8[hl + 32];
        if (row + total_hw < cfg.rows) {
            const Sz noff = static_cast<Sz>(row + total_hw) * 384U;
            const auto* ndy = reinterpret_cast<const uint4*>(v.d_y + noff);
            const auto* nx = reinterpret_cast<const uint4*>(v.x_in + noff);
            ptx::prefetch_global_l1(ndy + hl);
            ptx::prefetch_global_l1(nx + hl);
            ptx::prefetch_global_l1(ndy + hl + 16);
            ptx::prefetch_global_l1(nx + hl + 16);
            ptx::prefetch_global_l1(ndy + hl + 32);
            ptx::prefetch_global_l1(nx + hl + 32);
        }

        float dot = 0.0F;
        {
            const uint4 gv = s_g[hl];
            dot += rms_bwd_dot_pair(dy0.x, x0.x, gv.x) + rms_bwd_dot_pair(dy0.y, x0.y, gv.y) +
                rms_bwd_dot_pair(dy0.z, x0.z, gv.z) + rms_bwd_dot_pair(dy0.w, x0.w, gv.w);
        }
        {
            const uint4 gv = s_g[hl + 16];
            dot += rms_bwd_dot_pair(dy1.x, x1.x, gv.x) + rms_bwd_dot_pair(dy1.y, x1.y, gv.y) +
                rms_bwd_dot_pair(dy1.z, x1.z, gv.z) + rms_bwd_dot_pair(dy1.w, x1.w, gv.w);
        }
        {
            const uint4 gv = s_g[hl + 32];
            dot += rms_bwd_dot_pair(dy2.x, x2.x, gv.x) + rms_bwd_dot_pair(dy2.y, x2.y, gv.y) +
                rms_bwd_dot_pair(dy2.z, x2.z, gv.z) + rms_bwd_dot_pair(dy2.w, x2.w, gv.w);
        }
        const float coeff = half_warp_sum(dot) * (rstd * rstd * rstd) * kInv384;

        ptx::st_global_v4_u32(
            dx_base + hl * 8,
            rms_bwd_out_u4_smem(dy0, x0, s_g[hl], rstd, coeff, s_red, hw, hl)
        );
        ptx::st_global_v4_u32(
            dx_base + (hl + 16) * 8,
            rms_bwd_out_u4_smem(dy1, x1, s_g[hl + 16], rstd, coeff, s_red, hw, hl + 16)
        );
        ptx::st_global_v4_u32(
            dx_base + (hl + 32) * 8,
            rms_bwd_out_u4_smem(dy2, x2, s_g[hl + 32], rstd, coeff, s_red, hw, hl + 32)
        );
    }

    if (v.d_gamma_f32_acc != nullptr) {
        __syncthreads();
        if (tid < 96) {
            const int j0 = tid * 4;
            const int idx = j0 >> 3;
            const int k0 = j0 & 7;
            float t0 = 0.0F;
            float t1 = 0.0F;
            float t2 = 0.0F;
            float t3 = 0.0F;
#pragma unroll
            for (int w = 0; w < kArHalfWarps; ++w) {
                t0 += s_red[w][k0][idx];
                t1 += s_red[w][k0 + 1][idx];
                t2 += s_red[w][k0 + 2][idx];
                t3 += s_red[w][k0 + 3][idx];
            }
            ptx::red_global_add_v4_f32(v.d_gamma_f32_acc + j0, t0, t1, t2, t3);
        }
    }
}

// 3B. Generic W<=512 Persistent RMSNorm Backward Fallback (18m/21m)
__global__ void __launch_bounds__(kArThreads, 7) v72_rmsnorm_bwd_gh200_kernel(
    RmsNormV72Config cfg,
    RmsNormV72BwdViews v
) {
    __shared__ float s_red[kArWarps][8][64];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int vecs = cfg.width >> 3;
    const float inv_w = 1.0F / static_cast<float>(cfg.width);
    const int total_warps = static_cast<int>(gridDim.x) * kArWarps;
    const int global_warp = static_cast<int>(blockIdx.x) * kArWarps + warp;

    float dg_acc[kGh200MaxChunks][8]{};

    for (int row = global_warp; row < cfg.rows; row += total_warps) {
        const Sz off = static_cast<Sz>(row) * static_cast<Sz>(cfg.width);
        const auto* dy8 = reinterpret_cast<const uint4*>(v.d_y + off);
        const auto* x8 = reinterpret_cast<const uint4*>(v.x_in + off);
        auto* dx8 = reinterpret_cast<uint4*>(v.d_x_out + off);
        const float rstd = v.rstd[row];

        uint4 dy_reg[kGh200MaxChunks];
        uint4 x_reg[kGh200MaxChunks];
        float dot = 0.0F;
#pragma unroll
        for (int c = 0; c < kGh200MaxChunks; ++c) {
            const int idx = lane + c * 32;
            if (idx < vecs) {
                dy_reg[c] = dy8[idx];
                x_reg[c] = x8[idx];
                const uint4 gv = __ldg(reinterpret_cast<const uint4*>(v.gamma + idx * 8));
                dot += rms_bwd_dot_pair(dy_reg[c].x, x_reg[c].x, gv.x);
                dot += rms_bwd_dot_pair(dy_reg[c].y, x_reg[c].y, gv.y);
                dot += rms_bwd_dot_pair(dy_reg[c].z, x_reg[c].z, gv.z);
                dot += rms_bwd_dot_pair(dy_reg[c].w, x_reg[c].w, gv.w);
            } else {
                dy_reg[c] = uint4{};
                x_reg[c] = uint4{};
            }
        }
        dot = warp_sum(dot);
        const float coeff = dot * (rstd * rstd * rstd) * inv_w;

#pragma unroll
        for (int c = 0; c < kGh200MaxChunks; ++c) {
            const int idx = lane + c * 32;
            if (idx < vecs) {
                const uint4 gv = __ldg(reinterpret_cast<const uint4*>(v.gamma + idx * 8));
                dx8[idx] = make_uint4(
                    rms_bwd_out_pair(
                        dy_reg[c].x,
                        x_reg[c].x,
                        gv.x,
                        rstd,
                        coeff,
                        dg_acc[c][0],
                        dg_acc[c][1]
                    ),
                    rms_bwd_out_pair(
                        dy_reg[c].y,
                        x_reg[c].y,
                        gv.y,
                        rstd,
                        coeff,
                        dg_acc[c][2],
                        dg_acc[c][3]
                    ),
                    rms_bwd_out_pair(
                        dy_reg[c].z,
                        x_reg[c].z,
                        gv.z,
                        rstd,
                        coeff,
                        dg_acc[c][4],
                        dg_acc[c][5]
                    ),
                    rms_bwd_out_pair(
                        dy_reg[c].w,
                        x_reg[c].w,
                        gv.w,
                        rstd,
                        coeff,
                        dg_acc[c][6],
                        dg_acc[c][7]
                    )
                );
            }
        }
    }

    if (v.d_gamma_f32_acc != nullptr) {
#pragma unroll
        for (int c = 0; c < kGh200MaxChunks; ++c) {
            const int idx = lane + c * 32;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                s_red[warp][k][idx] = dg_acc[c][k];
            }
        }
        __syncthreads();
        for (int j = tid; j < cfg.width; j += kArThreads) {
            const int idx = j >> 3;
            const int k = j & 7;
            const float tot =
                s_red[0][k][idx] + s_red[1][k][idx] + s_red[2][k][idx] + s_red[3][k][idx];
            atomicAdd(v.d_gamma_f32_acc + j, tot);
        }
    }
}

// 4-256. Full-Warp Zero-SMEM-x Parallel-LDG.128 W=256 BlockAttnRes + RMSNorm Backward (GH200)
//        32 lanes x 1 uint4 = 256 exact: eliminates 16 KiB s_x SMEM staging & serial source
//        load+dot loop! Issues all kNumSrc __ldg + d_ln_out upfront in parallel with upfront
//        L1 prefetches on d_sources (0 regs!), loads cur ONE source at a time and computes
//        r/dz_r/cs on-the-fly in the store loop (-22+ regs vs cur_s[4]/r_v/dz_r_v/cs_v),
//        keeps d_res_hist warm in GH200's 50 MB L2 via normal ptx::st_global_v4_u32, uses
//        4 KiB (8 KiB with loop_emb) bank-conflict-free SMEM (192 KiB L1), 8/7/6/5 CTAs/SM
//        (64/72/80/96 regs -> STACK: 0 guaranteed across all 16 template instantiations!).
template <int kNumSrc, bool kHasLoopEmb, bool kOverwriteAll>
__global__ void
__launch_bounds__(kArThreads, bwd_w256_bounds_occ<kNumSrc>()) v72_block_attnres_rmsnorm_bwd_gh200_w256_kernel(
    BlockAttnResV72Config cfg,
    BlockAttnResRmsNormBwdGh200Views v,
    BlockAttnResBwdGh200Opts opts
) {
    __shared__ float4 s_dg4[kArWarps][2][32];  // 4 KiB, 0 bank conflicts (reused to flush dq)
    __shared__ float4 s_dle4[kHasLoopEmb ? kArWarps : 1][kHasLoopEmb ? 2 : 1][kHasLoopEmb ? 32 : 1];

    if constexpr (kOverwriteAll) {
        (void)opts;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float4 z4 = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    s_dg4[warp][0][lane] = z4;
    s_dg4[warp][1][lane] = z4;
    if constexpr (kHasLoopEmb) {
        s_dle4[warp][0][lane] = z4;
        s_dle4[warp][1][lane] = z4;
    } else {
        (void)s_dle4;
    }

    Float8 dq{};
    if constexpr (kNumSrc == 1) {
        (void)dq;
    }

    constexpr float kInv256 = 1.0F / 256.0F;
    const int total_warps = static_cast<int>(gridDim.x) * kArWarps;
    const int global_warp = static_cast<int>(blockIdx.x) * kArWarps + warp;

#pragma unroll 1
    for (int row = global_warp; row < cfg.rows; row += total_warps) {
        asm volatile("" : "+r"(row));
        const Sz r_off = static_cast<Sz>(row) * 256U;

        if constexpr (kNumSrc == 1 && !kHasLoopEmb) {
            const auto* sp = reinterpret_cast<const uint4*>(v.sources_bf16[0] + r_off);
            const auto* dyp = reinterpret_cast<const uint4*>(v.d_ln_out_bf16 + r_off);
            const auto* gp = reinterpret_cast<const uint4*>(v.rms_gamma_bf16);
            Bf16* dvp = v.d_sources_bf16_io[0] + r_off;
            const float ln_rstd = __ldg(v.ln_rstd + row);

            const uint4 x = __ldg(sp + lane);
            const uint4 dy = __ldg(dyp + lane);
            uint4 cur{};
            if constexpr (!kOverwriteAll) {
                const Bf16* cur_base =
                    (opts.last_skip_src_opt != nullptr) ? (opts.last_skip_src_opt + r_off) : dvp;
                cur = reinterpret_cast<const uint4*>(cur_base)[lane];
            } else {
                (void)cur;
            }

            const uint4 g = __ldg(gp + lane);
            const float dot = u4_rms_bwd_dot(dy, x, g);
            const float coeff = warp_sum_uniform(dot) * (ln_rstd * ln_rstd * ln_rstd) * kInv256;

            float dg0 = 0.0F;
            float dg1 = 0.0F;
            float dg2 = 0.0F;
            float dg3 = 0.0F;
            const U32 u0 = rms_bwd_out_pair(dy.x, x.x, g.x, ln_rstd, coeff, dg0, dg1);
            const U32 u1 = rms_bwd_out_pair(dy.y, x.y, g.y, ln_rstd, coeff, dg2, dg3);
            {
                float4 a = s_dg4[warp][0][lane];
                a.x += dg0;
                a.y += dg1;
                a.z += dg2;
                a.w += dg3;
                s_dg4[warp][0][lane] = a;
            }
            dg0 = 0.0F;
            dg1 = 0.0F;
            dg2 = 0.0F;
            dg3 = 0.0F;
            const U32 u2 = rms_bwd_out_pair(dy.z, x.z, g.z, ln_rstd, coeff, dg0, dg1);
            const U32 u3 = rms_bwd_out_pair(dy.w, x.w, g.w, ln_rstd, coeff, dg2, dg3);
            {
                float4 b = s_dg4[warp][1][lane];
                b.x += dg0;
                b.y += dg1;
                b.z += dg2;
                b.w += dg3;
                s_dg4[warp][1][lane] = b;
            }

            const uint4 dh = make_uint4(u0, u1, u2, u3);
            Bf16* dst = dvp + static_cast<Sz>(lane) * 8U;
            if constexpr (kOverwriteAll) {
                ptx::st_global_v4_u32(dst, dh);
            } else {
                ptx::st_global_v4_u32(dst, add_u4_bf16(cur, dh));
            }
        } else if constexpr (kNumSrc == 1) {
            const auto* sp = reinterpret_cast<const uint4*>(v.sources_bf16[0] + r_off);
            const auto* dyp = reinterpret_cast<const uint4*>(v.d_ln_out_bf16 + r_off);
            const auto* gp = reinterpret_cast<const uint4*>(v.rms_gamma_bf16);
            Bf16* dvp = v.d_sources_bf16_io[0] + r_off;
            const float ln_rstd = __ldg(v.ln_rstd + row);

            const uint4 x = __ldg(sp + lane);
            const uint4 dy = __ldg(dyp + lane);
            uint4 cur{};
            if constexpr (!kOverwriteAll) {
                const Bf16* cur_base =
                    (opts.last_skip_src_opt != nullptr) ? (opts.last_skip_src_opt + r_off) : dvp;
                cur = reinterpret_cast<const uint4*>(cur_base)[lane];
            } else {
                (void)cur;
            }

            Float8 ar{};
            f8_set_u4(ar, x);
            if (v.loop_emb_opt != nullptr) {
                f8_add_u4(ar, __ldg(reinterpret_cast<const uint4*>(v.loop_emb_opt) + lane));
            }
            const uint4 g = __ldg(gp + lane);
            const float dot = f8_rms_bwd_dot(dy, ar, g);
            const float coeff = warp_sum_uniform(dot) * (ln_rstd * ln_rstd * ln_rstd) * kInv256;
            const uint4 dh =
                f8_rms_bwd_u4_sred<true>(dy, ar, g, ln_rstd, coeff, s_dg4, s_dle4, warp, lane);
            Bf16* dst = dvp + static_cast<Sz>(lane) * 8U;
            if constexpr (kOverwriteAll) {
                ptx::st_global_v4_u32(dst, dh);
            } else {
                ptx::st_global_v4_u32(dst, add_u4_bf16(cur, dh));
            }
        } else {
            const Sz s_off = static_cast<Sz>(row) * static_cast<Sz>(kNumSrc);
            const auto* dyp = reinterpret_cast<const uint4*>(v.d_ln_out_bf16 + r_off);
            const auto* qp = reinterpret_cast<const uint4*>(v.query_bf16);
            const auto* gp = reinterpret_cast<const uint4*>(v.rms_gamma_bf16);

            // 1. Issue ALL kNumSrc source loads + d_ln_out + row scalars upfront in parallel
            //    using normal __ldg (zero asm volatile load fences) and prefetch d_sources into
            //    L1 upfront (0 regs!) so HBM3e/L2 latency hides behind Phases 2-4.
            uint4 x[kNumSrc];
#pragma unroll
            for (int s = 0; s < kNumSrc; ++s) {
                const auto* sp =
                    reinterpret_cast<const uint4*>(pick_src_bwd<kNumSrc>(v, s) + r_off);
                x[s] = __ldg(sp + lane);
            }
            const uint4 dy = __ldg(dyp + lane);
            float a_v[kNumSrc];
#pragma unroll
            for (int s = 0; s < kNumSrc; ++s) {
                a_v[s] = __ldg(v.alpha + s_off + static_cast<Sz>(s));
            }
            const float ln_rstd = __ldg(v.ln_rstd + row);
            if constexpr (!kOverwriteAll) {
#pragma unroll
                for (int s = 0; s < kNumSrc; ++s) {
                    const bool use_skip = (s == kNumSrc - 1) && (opts.last_skip_src_opt != nullptr);
                    const Bf16* pf_base = use_skip ? (opts.last_skip_src_opt + r_off)
                                                   : (pick_dsrc_bwd<kNumSrc>(v, s) + r_off);
                    ptx::prefetch_global_l1(reinterpret_cast<const uint4*>(pf_base) + lane);
                }
            }

            // 2. Recompute ar in FP32 registers and qdot_s = dot(q, x_s).
            Float8 ar{};
            float qd_part[kNumSrc];
            {
                const uint4 qv = __ldg(qp + lane);
#pragma unroll
                for (int s = 0; s < kNumSrc; ++s) {
                    f8_fma_u4(ar, x[s], a_v[s]);
                    qd_part[s] = dot_u4(qv, x[s]);
                }
            }
            if constexpr (kHasLoopEmb) {
                if (v.loop_emb_opt != nullptr) {
                    f8_add_u4(ar, __ldg(reinterpret_cast<const uint4*>(v.loop_emb_opt) + lane));
                }
            }
            float qdot[kNumSrc];
#pragma unroll
            for (int s = 0; s < kNumSrc; ++s) {
                qdot[s] = warp_sum_uniform(qd_part[s]);
            }

            // 3. Fused Pre-Sublayer RMSNorm Backward (dy arrived during phase 2).
            const uint4 g = __ldg(gp + lane);
            const float dot = f8_rms_bwd_dot(dy, ar, g);
            const float coeff = warp_sum_uniform(dot) * (ln_rstd * ln_rstd * ln_rstd) * kInv256;
            const uint4 dh = f8_rms_bwd_u4_sred<
                kHasLoopEmb>(dy, ar, g, ln_rstd, coeff, s_dg4, s_dle4, warp, lane);

            // 4. AttnRes Backward reductions & warp-uniform m (ar/dy/g are now dead).
            float da_part[kNumSrc];
#pragma unroll
            for (int s = 0; s < kNumSrc; ++s) {
                da_part[s] = dot_u4(dh, x[s]);
            }
            float dalpha[kNumSrc];
            float m = 0.0F;
#pragma unroll
            for (int s = 0; s < kNumSrc; ++s) {
                dalpha[s] = warp_sum_uniform(da_part[s]);
                m = fmaf(a_v[s], dalpha[s], m);
            }

            // 5. Register-accumulated d_query + L2-warm 128-bit stores: load cur ONE source
            //    at a time (warm in L1 from Phase 1 prefetch) and compute r/dz_r/cs on-the-fly
            //    so cur_s[4]/r_v[4]/dz_r_v[4]/cs_v[4] are never held simultaneously (-22+ regs!).
            const uint4 qv = __ldg(qp + lane);
#pragma unroll
            for (int s = 0; s < kNumSrc; ++s) {
                const float r = __ldg(v.rstd_src + s_off + static_cast<Sz>(s));
                const float dz_r = a_v[s] * (dalpha[s] - m) * r;
                const float cs = dz_r * r * r * qdot[s] * kInv256;
                Bf16* dst_row = pick_dsrc_bwd<kNumSrc>(v, s) + r_off;
                uint4 cur{};
                if constexpr (!kOverwriteAll) {
                    const bool use_skip = (s == kNumSrc - 1) && (opts.last_skip_src_opt != nullptr);
                    const Bf16* cur_base = use_skip ? (opts.last_skip_src_opt + r_off) : dst_row;
                    cur = reinterpret_cast<const uint4*>(cur_base)[lane];
                }
                const U32 u0 = attnres_bwd_pair_t<
                    kOverwriteAll>(x[s].x, dh.x, qv.x, cur.x, a_v[s], dz_r, cs, dq.v0, dq.v1);
                const U32 u1 = attnres_bwd_pair_t<
                    kOverwriteAll>(x[s].y, dh.y, qv.y, cur.y, a_v[s], dz_r, cs, dq.v2, dq.v3);
                const U32 u2 = attnres_bwd_pair_t<
                    kOverwriteAll>(x[s].z, dh.z, qv.z, cur.z, a_v[s], dz_r, cs, dq.v4, dq.v5);
                const U32 u3 = attnres_bwd_pair_t<
                    kOverwriteAll>(x[s].w, dh.w, qv.w, cur.w, a_v[s], dz_r, cs, dq.v6, dq.v7);
                ptx::st_global_v4_u32(
                    dst_row + static_cast<Sz>(lane) * 8U,
                    make_uint4(u0, u1, u2, u3)
                );
            }
        }

        if (row + total_warps < cfg.rows) {
            const Sz next_r_off = static_cast<Sz>(row + total_warps) * 256U;
            ptx::prefetch_global_l1(
                reinterpret_cast<const uint4*>(v.sources_bf16[0] + next_r_off) + lane
            );
            ptx::prefetch_global_l1(
                reinterpret_cast<const uint4*>(v.d_ln_out_bf16 + next_r_off) + lane
            );
        }
    }

    __syncthreads();
    if (v.d_rms_gamma_f32_io != nullptr) {
        flush_warp_sred8_v4(s_dg4, tid, v.d_rms_gamma_f32_io);
    }
    if constexpr (kNumSrc > 1) {
        if (v.d_query_f32_io != nullptr) {
            __syncthreads();
            s_dg4[warp][0][lane] = make_float4(dq.v0, dq.v1, dq.v2, dq.v3);
            s_dg4[warp][1][lane] = make_float4(dq.v4, dq.v5, dq.v6, dq.v7);
            __syncthreads();
            flush_warp_sred8_v4(s_dg4, tid, v.d_query_f32_io);
        }
    }
    if constexpr (kHasLoopEmb) {
        if (v.d_loop_emb_f32_io != nullptr) {
            flush_warp_sred8_v4(s_dle4, tid, v.d_loop_emb_f32_io);
        }
    }
}

// 4. Half-Warp Pure-128b Zero-Bank-Conflict BlockAttnRes + RMSNorm (+ optional loop_emb) Backward
//    16 lanes x 3 uint4 = 384 exact (100% pure 128-bit coalesced LDG/STG, ZERO uint2 tail!),
//    warp-combined stride-1 float4 s_dg4/s_dq4[4][6][16] (0 bank conflicts + 16x fewer s_dq4
//    SMEM ops by accumulating dq in regs across kNumSrc!), 8 rows/CTA, 48-64 rows/SM, STACK: 0!
template <int kNumSrc, bool kHasLoopEmb, bool kOverwriteAll>
__global__ void
__launch_bounds__(kArThreads, bwd_w384_bounds_occ<kNumSrc, kHasLoopEmb>()) v72_block_attnres_rmsnorm_bwd_gh200_w384_kernel(
    BlockAttnResV72Config cfg,
    BlockAttnResRmsNormBwdGh200Views v,
    BlockAttnResBwdGh200Opts opts
) {
    __shared__ uint4
        s_x[kNumSrc > 1 ? kArHalfWarps : 1][kNumSrc > 1 ? kNumSrc : 1][kNumSrc > 1 ? 48 : 1];
    __shared__ float4 s_dg4[kArWarps][6][16];
    __shared__ float4 s_dq4[kNumSrc > 1 ? kArWarps : 1][kNumSrc > 1 ? 6 : 1][kNumSrc > 1 ? 16 : 1];
    __shared__ float s_dle[kHasLoopEmb ? 384 : 1];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;  // 0..3
    const int hw = tid >> 4;  // 0..7 (1 half-warp per row)
    const int hw_hi = hw & 1;  // 0 or 1 within warp
    const int hl = tid & 15;  // 0..15

    const float4 z4 = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    if (hw_hi == 0) {
#pragma unroll
        for (int sl = 0; sl < 6; ++sl) {
            s_dg4[warp][sl][hl] = z4;
            if constexpr (kNumSrc > 1) {
                s_dq4[warp][sl][hl] = z4;
            }
        }
    }
    if constexpr (kHasLoopEmb) {
        for (int j = tid; j < 384; j += kArThreads) {
            s_dle[j] = 0.0F;
        }
        __syncthreads();
    }

    constexpr float kInv384 = 1.0F / 384.0F;
    const int total_hw = static_cast<int>(gridDim.x) * kArHalfWarps;
    const int warp_base_row = (static_cast<int>(blockIdx.x) * kArWarps + warp) * 2;

#pragma unroll 1
    for (int warp_row = warp_base_row; warp_row < cfg.rows; warp_row += total_hw) {
        asm volatile("" : "+r"(warp_row));
        const int row = warp_row + hw_hi;
        const bool valid = (row < cfg.rows);
        const Sz r_off = static_cast<Sz>(valid ? row : 0) * 384U;

        uint4 dh0 = uint4{};
        uint4 dh1 = uint4{};
        uint4 dh2 = uint4{};
        float qdot[kNumSrc > 1 ? kNumSrc : 1]{};

        if constexpr (kNumSrc == 1 && !kHasLoopEmb) {
            const auto* sp = reinterpret_cast<const uint4*>(v.sources_bf16[0] + r_off);
            const auto* dyp = reinterpret_cast<const uint4*>(v.d_ln_out_bf16 + r_off);
            const auto* gp = reinterpret_cast<const uint4*>(v.rms_gamma_bf16);
            const float ln_rstd = valid ? __ldg(v.ln_rstd + row) : 0.0F;
            if constexpr (!kOverwriteAll) {
                if (valid) {
                    const Bf16* pf0 = (opts.last_skip_src_opt != nullptr)
                        ? (opts.last_skip_src_opt + r_off)
                        : (v.d_sources_bf16_io[0] + r_off);
                    const auto* pf4 = reinterpret_cast<const uint4*>(pf0);
                    ptx::prefetch_global_l1(pf4 + hl);
                    ptx::prefetch_global_l1(pf4 + hl + 16);
                    ptx::prefetch_global_l1(pf4 + hl + 32);
                }
            }
            const uint4 dy0 = valid ? __ldg(dyp + hl) : uint4{};
            const uint4 dy1 = valid ? __ldg(dyp + hl + 16) : uint4{};
            const uint4 dy2 = valid ? __ldg(dyp + hl + 32) : uint4{};
            const uint4 x0 = valid ? __ldg(sp + hl) : uint4{};
            const uint4 x1 = valid ? __ldg(sp + hl + 16) : uint4{};
            const uint4 x2 = valid ? __ldg(sp + hl + 32) : uint4{};
            const float dot = valid ? (u4_rms_bwd_dot(dy0, x0, __ldg(gp + hl)) +
                                       u4_rms_bwd_dot(dy1, x1, __ldg(gp + hl + 16)) +
                                       u4_rms_bwd_dot(dy2, x2, __ldg(gp + hl + 32)))
                                    : 0.0F;
            const float coeff = half_warp_sum_full(dot) * (ln_rstd * ln_rstd * ln_rstd) * kInv384;

            auto do_rms_ns1 = [&](int c, uint4 dy_c, uint4 x_c) -> uint4 {
                float dg0 = 0.0F;
                float dg1 = 0.0F;
                float dg2 = 0.0F;
                float dg3 = 0.0F;
                float dg4 = 0.0F;
                float dg5 = 0.0F;
                float dg6 = 0.0F;
                float dg7 = 0.0F;
                uint4 out{};
                if (valid) {
                    const uint4 g_c = __ldg(gp + hl + c * 16);
                    const U32 u0 = rms_bwd_out_pair(dy_c.x, x_c.x, g_c.x, ln_rstd, coeff, dg0, dg1);
                    const U32 u1 = rms_bwd_out_pair(dy_c.y, x_c.y, g_c.y, ln_rstd, coeff, dg2, dg3);
                    const U32 u2 = rms_bwd_out_pair(dy_c.z, x_c.z, g_c.z, ln_rstd, coeff, dg4, dg5);
                    const U32 u3 = rms_bwd_out_pair(dy_c.w, x_c.w, g_c.w, ln_rstd, coeff, dg6, dg7);
                    out = make_uint4(u0, u1, u2, u3);
                }
                accum_warp_sred8(s_dg4, warp, hw_hi, hl, c, dg0, dg1, dg2, dg3, dg4, dg5, dg6, dg7);
                return out;
            };
            dh0 = do_rms_ns1(0, dy0, x0);
            dh1 = do_rms_ns1(1, dy1, x1);
            dh2 = do_rms_ns1(2, dy2, x2);
        } else {
            Float8 ar0{};
            Float8 ar1{};
            Float8 ar2{};
            if constexpr (kNumSrc == 1) {
                if (valid) {
                    const auto* sp = reinterpret_cast<const uint4*>(v.sources_bf16[0] + r_off);
                    const uint4 x0 = __ldg(sp + hl);
                    const uint4 x1 = __ldg(sp + hl + 16);
                    const uint4 x2 = __ldg(sp + hl + 32);
                    const auto* dyp_pf = reinterpret_cast<const uint4*>(v.d_ln_out_bf16 + r_off);
                    ptx::prefetch_global_l1(dyp_pf + hl);
                    ptx::prefetch_global_l1(dyp_pf + hl + 16);
                    ptx::prefetch_global_l1(dyp_pf + hl + 32);
                    f8_set_u4(ar0, x0);
                    f8_set_u4(ar1, x1);
                    f8_set_u4(ar2, x2);
                }
            } else {
                const auto* qp = reinterpret_cast<const uint4*>(v.query_bf16);
                float qd_part[kNumSrc];
#pragma unroll
                for (int s = 0; s < kNumSrc; ++s) {
                    if (valid) {
                        const auto* sp =
                            reinterpret_cast<const uint4*>(pick_src_bwd<kNumSrc>(v, s) + r_off);
                        const uint4 x0 = __ldg(sp + hl);
                        const uint4 x1 = __ldg(sp + hl + 16);
                        const uint4 x2 = __ldg(sp + hl + 32);
                        if (s + 1 < kNumSrc) {
                            const auto* sp_n = reinterpret_cast<const uint4*>(
                                pick_src_bwd<kNumSrc>(v, s + 1) + r_off
                            );
                            ptx::prefetch_global_l1(sp_n + hl);
                            ptx::prefetch_global_l1(sp_n + hl + 16);
                            ptx::prefetch_global_l1(sp_n + hl + 32);
                        } else {
                            const auto* dyp_pf =
                                reinterpret_cast<const uint4*>(v.d_ln_out_bf16 + r_off);
                            ptx::prefetch_global_l1(dyp_pf + hl);
                            ptx::prefetch_global_l1(dyp_pf + hl + 16);
                            ptx::prefetch_global_l1(dyp_pf + hl + 32);
                        }
                        s_x[hw][s][hl] = x0;
                        s_x[hw][s][hl + 16] = x1;
                        s_x[hw][s][hl + 32] = x2;
                        const float a = __ldg(
                            v.alpha + static_cast<Sz>(row) * static_cast<Sz>(kNumSrc) +
                            static_cast<Sz>(s)
                        );
                        f8_fma_u4(ar0, x0, a);
                        f8_fma_u4(ar1, x1, a);
                        f8_fma_u4(ar2, x2, a);
                        qd_part[s] = dot_u4(__ldg(qp + hl), x0) + dot_u4(__ldg(qp + hl + 16), x1) +
                            dot_u4(__ldg(qp + hl + 32), x2);
                    } else {
                        qd_part[s] = 0.0F;
                    }
                }
#pragma unroll
                for (int s = 0; s < kNumSrc; ++s) {
                    qdot[s] = half_warp_sum_full(qd_part[s]);
                }
            }
            if constexpr (kHasLoopEmb) {
                if (valid && v.loop_emb_opt != nullptr) {
                    const auto* lp = reinterpret_cast<const uint4*>(v.loop_emb_opt);
                    f8_add_u4(ar0, __ldg(lp + hl));
                    f8_add_u4(ar1, __ldg(lp + hl + 16));
                    f8_add_u4(ar2, __ldg(lp + hl + 32));
                }
            }

            const auto* dyp = reinterpret_cast<const uint4*>(v.d_ln_out_bf16 + r_off);
            const auto* gp = reinterpret_cast<const uint4*>(v.rms_gamma_bf16);
            const float ln_rstd = valid ? __ldg(v.ln_rstd + row) : 0.0F;

            if constexpr (!kOverwriteAll) {
                if (valid) {
                    const Bf16* pf0 = (kNumSrc == 1 && opts.last_skip_src_opt != nullptr)
                        ? (opts.last_skip_src_opt + r_off)
                        : (v.d_sources_bf16_io[0] + r_off);
                    const auto* pf4 = reinterpret_cast<const uint4*>(pf0);
                    ptx::prefetch_global_l1(pf4 + hl);
                    ptx::prefetch_global_l1(pf4 + hl + 16);
                    ptx::prefetch_global_l1(pf4 + hl + 32);
                }
            }

            const uint4 dy0 = valid ? __ldg(dyp + hl) : uint4{};
            const uint4 dy1 = valid ? __ldg(dyp + hl + 16) : uint4{};
            const uint4 dy2 = valid ? __ldg(dyp + hl + 32) : uint4{};
            const float dot = valid ? (f8_rms_bwd_dot(dy0, ar0, __ldg(gp + hl)) +
                                       f8_rms_bwd_dot(dy1, ar1, __ldg(gp + hl + 16)) +
                                       f8_rms_bwd_dot(dy2, ar2, __ldg(gp + hl + 32)))
                                    : 0.0F;
            const float coeff = half_warp_sum_full(dot) * (ln_rstd * ln_rstd * ln_rstd) * kInv384;

            auto do_rms_f8 = [&](int c, uint4 dy_c, const Float8& ar_c) -> uint4 {
                const int idx = hl + c * 16;
                const int col0 = idx * 8;
                const uint4 g_c = valid ? __ldg(gp + idx) : uint4{};
                float dg0 = 0.0F;
                float dg1 = 0.0F;
                float dg2 = 0.0F;
                float dg3 = 0.0F;
                float dg4 = 0.0F;
                float dg5 = 0.0F;
                float dg6 = 0.0F;
                float dg7 = 0.0F;
                const U32 u0 = f8_rms_bwd_pair<kHasLoopEmb>(
                    dy_c.x,
                    ar_c.v0,
                    ar_c.v1,
                    g_c.x,
                    ln_rstd,
                    coeff,
                    valid,
                    hw_hi,
                    dg0,
                    dg1,
                    s_dle,
                    col0
                );
                const U32 u1 = f8_rms_bwd_pair<kHasLoopEmb>(
                    dy_c.y,
                    ar_c.v2,
                    ar_c.v3,
                    g_c.y,
                    ln_rstd,
                    coeff,
                    valid,
                    hw_hi,
                    dg2,
                    dg3,
                    s_dle,
                    col0 + 2
                );
                const U32 u2 = f8_rms_bwd_pair<kHasLoopEmb>(
                    dy_c.z,
                    ar_c.v4,
                    ar_c.v5,
                    g_c.z,
                    ln_rstd,
                    coeff,
                    valid,
                    hw_hi,
                    dg4,
                    dg5,
                    s_dle,
                    col0 + 4
                );
                const U32 u3 = f8_rms_bwd_pair<kHasLoopEmb>(
                    dy_c.w,
                    ar_c.v6,
                    ar_c.v7,
                    g_c.w,
                    ln_rstd,
                    coeff,
                    valid,
                    hw_hi,
                    dg6,
                    dg7,
                    s_dle,
                    col0 + 6
                );
                accum_warp_sred8(s_dg4, warp, hw_hi, hl, c, dg0, dg1, dg2, dg3, dg4, dg5, dg6, dg7);
                return make_uint4(u0, u1, u2, u3);
            };
            dh0 = do_rms_f8(0, dy0, ar0);
            dh1 = do_rms_f8(1, dy1, ar1);
            dh2 = do_rms_f8(2, dy2, ar2);
        }

        if constexpr (kNumSrc == 1) {
            (void)qdot;
            if (valid) {
                Bf16* dvp = v.d_sources_bf16_io[0] + r_off;
                if constexpr (kOverwriteAll) {
                    ptx::st_global_v4_u32(dvp + hl * 8, dh0);
                    ptx::st_global_v4_u32(dvp + (hl + 16) * 8, dh1);
                    ptx::st_global_v4_u32(dvp + (hl + 32) * 8, dh2);
                } else {
                    const Bf16* cur_base = (opts.last_skip_src_opt != nullptr)
                        ? (opts.last_skip_src_opt + r_off)
                        : dvp;
                    const auto* cp = reinterpret_cast<const uint4*>(cur_base);
                    ptx::st_global_v4_u32(dvp + hl * 8, add_u4_bf16(cp[hl], dh0));
                    ptx::st_global_v4_u32(dvp + (hl + 16) * 8, add_u4_bf16(cp[hl + 16], dh1));
                    ptx::st_global_v4_u32(dvp + (hl + 32) * 8, add_u4_bf16(cp[hl + 32], dh2));
                }
            }
            if (row + total_hw < cfg.rows) {
                const auto* nsp = reinterpret_cast<const uint4*>(
                    v.sources_bf16[0] + static_cast<Sz>(row + total_hw) * 384U
                );
                ptx::prefetch_global_l1(nsp + hl);
                ptx::prefetch_global_l1(nsp + hl + 16);
                ptx::prefetch_global_l1(nsp + hl + 32);
            }
        } else {
            const Sz s_off = static_cast<Sz>(valid ? row : 0) * static_cast<Sz>(kNumSrc);
            float da_part[kNumSrc];
#pragma unroll
            for (int s = 0; s < kNumSrc; ++s) {
                da_part[s] = valid
                    ? (dot_u4(dh0, s_x[hw][s][hl]) + dot_u4(dh1, s_x[hw][s][hl + 16]) +
                       dot_u4(dh2, s_x[hw][s][hl + 32]))
                    : 0.0F;
            }
            float dalpha[kNumSrc];
#pragma unroll
            for (int s = 0; s < kNumSrc; ++s) {
                dalpha[s] = half_warp_sum_full(da_part[s]);
            }

            float a_v[kNumSrc];
            float m = 0.0F;
#pragma unroll
            for (int s = 0; s < kNumSrc; ++s) {
                a_v[s] = valid ? __ldg(v.alpha + s_off + static_cast<Sz>(s)) : 0.0F;
                m = fmaf(a_v[s], dalpha[s], m);
            }
            float dz_r_v[kNumSrc];
            float cs_v[kNumSrc];
#pragma unroll
            for (int s = 0; s < kNumSrc; ++s) {
                const float r = valid ? __ldg(v.rstd_src + s_off + static_cast<Sz>(s)) : 0.0F;
                const float dz_r = a_v[s] * (dalpha[s] - m) * r;
                dz_r_v[s] = dz_r;
                cs_v[s] = dz_r * r * r * qdot[s] * kInv384;
            }

            const auto* qp = reinterpret_cast<const uint4*>(v.query_bf16);
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                const int idx = hl + c * 16;
                const int col = idx * 8;
                const uint4 dh_c = (c == 0) ? dh0 : ((c == 1) ? dh1 : dh2);
                const uint4 q_c = valid ? __ldg(qp + idx) : uint4{};

                // Upfront parallel LDG.128 of d_sources[0..kNumSrc-1] for chunk c!
                uint4 cur_s[kNumSrc]{};
                if constexpr (!kOverwriteAll) {
#pragma unroll
                    for (int s = 0; s < kNumSrc; ++s) {
                        if (valid) {
                            const bool use_skip =
                                (s == kNumSrc - 1) && (opts.last_skip_src_opt != nullptr);
                            const Bf16* cur_base = use_skip
                                ? (opts.last_skip_src_opt + r_off)
                                : (pick_dsrc_bwd<kNumSrc>(v, s) + r_off);
                            cur_s[s] = *reinterpret_cast<const uint4*>(cur_base + col);
                            if (c < 2) {
                                ptx::prefetch_global_l1(cur_base + (idx + 16) * 8);
                            }
                        }
                    }
                } else {
                    (void)cur_s;
                }

                float dq0 = 0.0F;
                float dq1 = 0.0F;
                float dq2 = 0.0F;
                float dq3 = 0.0F;
                float dq4 = 0.0F;
                float dq5 = 0.0F;
                float dq6 = 0.0F;
                float dq7 = 0.0F;
#pragma unroll
                for (int s = 0; s < kNumSrc; ++s) {
                    if (valid) {
                        const uint4 x_c = s_x[hw][s][idx];
                        uint4 cur{};
                        if constexpr (!kOverwriteAll) {
                            cur = cur_s[s];
                        }
                        const U32 u0 = attnres_bwd_pair(
                            x_c.x,
                            dh_c.x,
                            q_c.x,
                            cur.x,
                            a_v[s],
                            dz_r_v[s],
                            cs_v[s],
                            dq0,
                            dq1
                        );
                        const U32 u1 = attnres_bwd_pair(
                            x_c.y,
                            dh_c.y,
                            q_c.y,
                            cur.y,
                            a_v[s],
                            dz_r_v[s],
                            cs_v[s],
                            dq2,
                            dq3
                        );
                        const U32 u2 = attnres_bwd_pair(
                            x_c.z,
                            dh_c.z,
                            q_c.z,
                            cur.z,
                            a_v[s],
                            dz_r_v[s],
                            cs_v[s],
                            dq4,
                            dq5
                        );
                        const U32 u3 = attnres_bwd_pair(
                            x_c.w,
                            dh_c.w,
                            q_c.w,
                            cur.w,
                            a_v[s],
                            dz_r_v[s],
                            cs_v[s],
                            dq6,
                            dq7
                        );
                        ptx::st_global_v4_u32(
                            pick_dsrc_bwd<kNumSrc>(v, s) + r_off + col,
                            make_uint4(u0, u1, u2, u3)
                        );
                    }
                }
                accum_warp_sred8(s_dq4, warp, hw_hi, hl, c, dq0, dq1, dq2, dq3, dq4, dq5, dq6, dq7);
            }

            if (row + total_hw < cfg.rows) {
                const auto* nsp = reinterpret_cast<const uint4*>(
                    v.sources_bf16[0] + static_cast<Sz>(row + total_hw) * 384U
                );
                ptx::prefetch_global_l1(nsp + hl);
                ptx::prefetch_global_l1(nsp + hl + 16);
                ptx::prefetch_global_l1(nsp + hl + 32);
            }
        }
    }

    __syncthreads();
    if (v.d_rms_gamma_f32_io != nullptr) {
        flush_sred4_slots_v4(s_dg4, tid, v.d_rms_gamma_f32_io);
    }
    if constexpr (kNumSrc > 1) {
        if (v.d_query_f32_io != nullptr) {
            flush_sred4_slots_v4(s_dq4, tid, v.d_query_f32_io);
        }
    }
    if constexpr (kHasLoopEmb) {
        if (v.d_loop_emb_f32_io != nullptr && tid < 96) {
            const int j0 = tid * 4;
            ptx::red_global_add_v4_f32(
                v.d_loop_emb_f32_io + j0,
                s_dle[j0],
                s_dle[j0 + 1],
                s_dle[j0 + 2],
                s_dle[j0 + 3]
            );
        }
    }
}

// 5A. Fused 1-Pass Stem Fuse-Add (+ optional ext_proj) + RMSNorm Forward (W=256, GH200)
template <bool kHasExt>
__global__ void __launch_bounds__(kArThreads, 8) v72_stem_fuse_rmsnorm_fwd_gh200_w256_kernel(
    StemFuseRmsNormFwdGh200Config cfg,
    StemFuseRmsNormFwdGh200Views v
) {
    __shared__ uint4 s_g[32];
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 32) {
        s_g[tid] = reinterpret_cast<const uint4*>(v.gamma)[tid];
    }
    __syncthreads();

    const int hw = tid >> 4;
    const int hl = tid & 15;
    const int total_rows = cfg.batch * cfg.seq_len;
    const int row = static_cast<int>(blockIdx.x) * kArHalfWarps + hw;
    if (row >= total_rows) {
        return;
    }

    constexpr float kInv256 = 1.0F / 256.0F;
    const int tok = row % cfg.seq_len;
    const Sz r_off = static_cast<Sz>(row) * 256U;
    const Sz t_off = static_cast<Sz>(tok) * 256U;
    const auto* sp = reinterpret_cast<const uint4*>(v.spatial_proj + r_off);
    const auto* rl = reinterpret_cast<const uint4*>(v.role_emb + t_off);

    Float8 p0{};
    Float8 p1{};
    f8_set_u4(p0, sp[hl]);
    f8_set_u4(p1, sp[hl + 16]);
    f8_add_u4(p0, rl[hl]);
    f8_add_u4(p1, rl[hl + 16]);
    if (v.event_proj != nullptr) {
        const auto* ev = reinterpret_cast<const uint4*>(v.event_proj + r_off);
        f8_add_u4(p0, ev[hl]);
        f8_add_u4(p1, ev[hl + 16]);
    }
    if constexpr (kHasExt) {
        const auto* ep = reinterpret_cast<const uint4*>(v.ext_proj + r_off);
        f8_add_u4(p0, ep[hl]);
        f8_add_u4(p1, ep[hl + 16]);
    }

    if (v.stem_pre_out_opt != nullptr) {
        Bf16* dst_pre = v.stem_pre_out_opt + r_off;
        f8_store_bf16(p0, dst_pre + hl * 8);
        f8_store_bf16(p1, dst_pre + (hl + 16) * 8);
    }

    const float ss = half_warp_sum(f8_sum_sq(p0) + f8_sum_sq(p1));
    const float rstd = rsqrtf(ss * kInv256 + cfg.eps);
    if (hl == 0 && v.rstd_out != nullptr) {
        v.rstd_out[row] = rstd;
    }

    Bf16* dst_y = v.y_out + r_off;
    f8_store_rms(p0, s_g[hl], rstd, dst_y + hl * 8);
    f8_store_rms(p1, s_g[hl + 16], rstd, dst_y + (hl + 16) * 8);
}

// 5. Fused 1-Pass Stem Fuse-Add (+ optional ext_proj) + RMSNorm Forward (W=384, GH200)
//    Eliminates stem_pre HBM round-trip (and skips writing stem_pre completely in inference!).
template <bool kHasExt>
__global__ void __launch_bounds__(kArThreads, 6) v72_stem_fuse_rmsnorm_fwd_gh200_w384_kernel(
    StemFuseRmsNormFwdGh200Config cfg,
    StemFuseRmsNormFwdGh200Views v
) {
    __shared__ uint4 s_g[48];
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 48) {
        s_g[tid] = reinterpret_cast<const uint4*>(v.gamma)[tid];
    }
    __syncthreads();

    const int hw = tid >> 4;
    const int hl = tid & 15;
    const int total_rows = cfg.batch * cfg.seq_len;
    const int row = static_cast<int>(blockIdx.x) * kArHalfWarps + hw;
    if (row >= total_rows) {
        return;
    }

    constexpr float kInv384 = 1.0F / 384.0F;
    const int tok = row % cfg.seq_len;
    const Sz r_off = static_cast<Sz>(row) * 384U;
    const Sz t_off = static_cast<Sz>(tok) * 384U;
    const auto* sp = reinterpret_cast<const uint4*>(v.spatial_proj + r_off);
    const auto* rl = reinterpret_cast<const uint4*>(v.role_emb + t_off);

    Float8 p0{};
    Float8 p1{};
    Float8 p2{};
    f8_set_u4(p0, sp[hl]);
    f8_set_u4(p1, sp[hl + 16]);
    f8_set_u4(p2, sp[hl + 32]);
    f8_add_u4(p0, rl[hl]);
    f8_add_u4(p1, rl[hl + 16]);
    f8_add_u4(p2, rl[hl + 32]);
    if (v.event_proj != nullptr) {
        const auto* ev = reinterpret_cast<const uint4*>(v.event_proj + r_off);
        f8_add_u4(p0, ev[hl]);
        f8_add_u4(p1, ev[hl + 16]);
        f8_add_u4(p2, ev[hl + 32]);
    }
    if constexpr (kHasExt) {
        const auto* ep = reinterpret_cast<const uint4*>(v.ext_proj + r_off);
        f8_add_u4(p0, ep[hl]);
        f8_add_u4(p1, ep[hl + 16]);
        f8_add_u4(p2, ep[hl + 32]);
    }

    if (v.stem_pre_out_opt != nullptr) {
        Bf16* dst_pre = v.stem_pre_out_opt + r_off;
        ptx::st_global_v4_u32(
            dst_pre + hl * 8,
            make_uint4(
                f2_to_u32(p0.v0, p0.v1),
                f2_to_u32(p0.v2, p0.v3),
                f2_to_u32(p0.v4, p0.v5),
                f2_to_u32(p0.v6, p0.v7)
            )
        );
        ptx::st_global_v4_u32(
            dst_pre + (hl + 16) * 8,
            make_uint4(
                f2_to_u32(p1.v0, p1.v1),
                f2_to_u32(p1.v2, p1.v3),
                f2_to_u32(p1.v4, p1.v5),
                f2_to_u32(p1.v6, p1.v7)
            )
        );
        ptx::st_global_v4_u32(
            dst_pre + (hl + 32) * 8,
            make_uint4(
                f2_to_u32(p2.v0, p2.v1),
                f2_to_u32(p2.v2, p2.v3),
                f2_to_u32(p2.v4, p2.v5),
                f2_to_u32(p2.v6, p2.v7)
            )
        );
    }

    const float ss = half_warp_sum(f8_sum_sq(p0) + f8_sum_sq(p1) + f8_sum_sq(p2));
    const float rstd = rsqrtf(ss * kInv384 + cfg.eps);
    if (hl == 0 && v.rstd_out != nullptr) {
        v.rstd_out[row] = rstd;
    }

    Bf16* dst_y = v.y_out + r_off;
    f8_store_rms(p0, s_g[hl], rstd, dst_y + hl * 8);
    f8_store_rms(p1, s_g[hl + 16], rstd, dst_y + (hl + 16) * 8);
    f8_store_rms(p2, s_g[hl + 32], rstd, dst_y + (hl + 32) * 8);
}

// 6. Vectorized 128-bit Hopper FP32 -> BF16 Cast (16 floats -> 2x st.global.v4.u32)
__global__ void __launch_bounds__(
    256,
    4
) v72_f32_to_bf16_gh200_kernel(const float* __restrict__ src, Bf16* __restrict__ dst, Sz numel) {
    const Sz n16 = numel >> 4U;
    const Sz stride = static_cast<Sz>(gridDim.x) * 256U;
    for (Sz g = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x); g < n16;
         g += stride) {
        const Sz base = g << 4U;
        const float4 f0 = __ldg(reinterpret_cast<const float4*>(src + base));
        const float4 f1 = __ldg(reinterpret_cast<const float4*>(src + base + 4U));
        const float4 f2 = __ldg(reinterpret_cast<const float4*>(src + base + 8U));
        const float4 f3 = __ldg(reinterpret_cast<const float4*>(src + base + 12U));
        ptx::st_global_v4_u32(
            dst + base,
            make_uint4(
                f2_to_u32(f0.x, f0.y),
                f2_to_u32(f0.z, f0.w),
                f2_to_u32(f1.x, f1.y),
                f2_to_u32(f1.z, f1.w)
            )
        );
        ptx::st_global_v4_u32(
            dst + base + 8U,
            make_uint4(
                f2_to_u32(f2.x, f2.y),
                f2_to_u32(f2.z, f2.w),
                f2_to_u32(f3.x, f3.y),
                f2_to_u32(f3.z, f3.w)
            )
        );
    }
    const Sz tail_start = n16 << 4U;
    const Sz tid_g = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    if (tail_start + tid_g < numel) {
        dst[tail_start + tid_g] = __float2bfloat16(src[tail_start + tid_g]);
    }
}

template <int kNumSrc>
bool set_ar_bwd_carveout_ns(int pct_w384) noexcept {
    constexpr auto kAttr = cudaFuncAttributePreferredSharedMemoryCarveout;
    auto set_ok = [&](const void* fn, int pct) noexcept -> bool {
        if (cudaFuncSetAttribute(fn, kAttr, pct) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        return true;
    };
    bool ok = true;
    ok = set_ok(
             reinterpret_cast<const void*>(
                 v72_block_attnres_rmsnorm_bwd_gh200_w384_kernel<kNumSrc, false, false>
             ),
             pct_w384
         ) &&
        ok;
    ok = set_ok(
             reinterpret_cast<const void*>(
                 v72_block_attnres_rmsnorm_bwd_gh200_w384_kernel<kNumSrc, false, true>
             ),
             pct_w384
         ) &&
        ok;
    ok = set_ok(
             reinterpret_cast<const void*>(
                 v72_block_attnres_rmsnorm_bwd_gh200_w384_kernel<kNumSrc, true, false>
             ),
             pct_w384
         ) &&
        ok;
    ok = set_ok(
             reinterpret_cast<const void*>(
                 v72_block_attnres_rmsnorm_bwd_gh200_w384_kernel<kNumSrc, true, true>
             ),
             pct_w384
         ) &&
        ok;
    // W=256 uses only 4 KiB (8 KiB with loop_emb) SMEM/CTA: cap SMEM carveout at 25%/35%
    // so GH200 keeps 192 KiB / 156 KiB L1 cache for broadcast weights and alpha/rstd lines.
    ok = set_ok(
             reinterpret_cast<const void*>(
                 v72_block_attnres_rmsnorm_bwd_gh200_w256_kernel<kNumSrc, false, false>
             ),
             25
         ) &&
        ok;
    ok = set_ok(
             reinterpret_cast<const void*>(
                 v72_block_attnres_rmsnorm_bwd_gh200_w256_kernel<kNumSrc, false, true>
             ),
             25
         ) &&
        ok;
    ok = set_ok(
             reinterpret_cast<const void*>(
                 v72_block_attnres_rmsnorm_bwd_gh200_w256_kernel<kNumSrc, true, false>
             ),
             35
         ) &&
        ok;
    ok = set_ok(
             reinterpret_cast<const void*>(
                 v72_block_attnres_rmsnorm_bwd_gh200_w256_kernel<kNumSrc, true, true>
             ),
             35
         ) &&
        ok;
    return ok;
}

void ensure_ar_bwd_smem_carveout_gh200(cudaStream_t stream) noexcept {
    static std::atomic<std::uint64_t> done_mask{0ULL};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void)cudaGetLastError();
        return;
    }
    const std::uint64_t bit = std::uint64_t{1U} << static_cast<unsigned int>(dev);
    if ((done_mask.load(std::memory_order_relaxed) & bit) != 0ULL) {
        return;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return;
    }
    // Right-sized Hopper SMEM carveout unlocks 8/7/7/6 CTAs/SM (64/56/56/48 rows/SM!)
    // for ns=1..4 with 0 bank conflicts and pure 128-bit half-warp vectorization.
    bool ok = true;
    ok = set_ar_bwd_carveout_ns<1>(50) && ok;
    ok = set_ar_bwd_carveout_ns<2>(90) && ok;
    ok = set_ar_bwd_carveout_ns<3>(100) && ok;
    ok = set_ar_bwd_carveout_ns<4>(100) && ok;
    if (ok) {
        done_mask.fetch_or(bit, std::memory_order_relaxed);
    }
}

template <int kNumSrc>
void launch_ar_fwd_w256(
    unsigned int blocks,
    bool has_extras,
    const BlockAttnResV72Config& cfg,
    const BlockAttnResRmsNormFwdGh200Views& v,
    cudaStream_t stream
) {
    if (has_extras) {
        v72_block_attnres_rmsnorm_fwd_gh200_w256_kernel<kNumSrc, true>
            <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
    } else {
        v72_block_attnres_rmsnorm_fwd_gh200_w256_kernel<kNumSrc, false>
            <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
    }
    ptx::check_cuda(cudaGetLastError(), "v72_block_attnres_rmsnorm_fwd_gh200_w256");
}

template <int kNumSrc>
void launch_ar_bwd_w256(
    unsigned int blocks,
    bool has_le,
    const BlockAttnResV72Config& cfg,
    const BlockAttnResRmsNormBwdGh200Views& v,
    const BlockAttnResBwdGh200Opts& opts,
    cudaStream_t stream
) {
    if (has_le) {
        if (opts.overwrite_all) {
            v72_block_attnres_rmsnorm_bwd_gh200_w256_kernel<kNumSrc, true, true>
                <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
        } else {
            v72_block_attnres_rmsnorm_bwd_gh200_w256_kernel<kNumSrc, true, false>
                <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
        }
    } else {
        if (opts.overwrite_all) {
            v72_block_attnres_rmsnorm_bwd_gh200_w256_kernel<kNumSrc, false, true>
                <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
        } else {
            v72_block_attnres_rmsnorm_bwd_gh200_w256_kernel<kNumSrc, false, false>
                <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
        }
    }
    ptx::check_cuda(cudaGetLastError(), "v72_block_attnres_rmsnorm_bwd_gh200_w256");
}

template <int kNumSrc>
void launch_ar_fwd_w384(
    unsigned int blocks,
    bool has_extras,
    const BlockAttnResV72Config& cfg,
    const BlockAttnResRmsNormFwdGh200Views& v,
    cudaStream_t stream
) {
    if (has_extras) {
        v72_block_attnres_rmsnorm_fwd_gh200_w384_kernel<kNumSrc, true>
            <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
    } else {
        v72_block_attnres_rmsnorm_fwd_gh200_w384_kernel<kNumSrc, false>
            <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
    }
    ptx::check_cuda(cudaGetLastError(), "v72_block_attnres_rmsnorm_fwd_gh200_w384");
}

template <int kNumSrc>
void launch_ar_bwd_w384(
    unsigned int blocks,
    bool has_le,
    const BlockAttnResV72Config& cfg,
    const BlockAttnResRmsNormBwdGh200Views& v,
    const BlockAttnResBwdGh200Opts& opts,
    cudaStream_t stream
) {
    if (has_le) {
        if (opts.overwrite_all) {
            v72_block_attnres_rmsnorm_bwd_gh200_w384_kernel<kNumSrc, true, true>
                <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
        } else {
            v72_block_attnres_rmsnorm_bwd_gh200_w384_kernel<kNumSrc, true, false>
                <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
        }
    } else {
        if (opts.overwrite_all) {
            v72_block_attnres_rmsnorm_bwd_gh200_w384_kernel<kNumSrc, false, true>
                <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
        } else {
            v72_block_attnres_rmsnorm_bwd_gh200_w384_kernel<kNumSrc, false, false>
                <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
        }
    }
    ptx::check_cuda(cudaGetLastError(), "v72_block_attnres_rmsnorm_bwd_gh200_w384");
}

}  // namespace

bool try_launch_v72_block_attnres_rmsnorm_fwd_gh200(
    const BlockAttnResV72Config& cfg,
    const BlockAttnResRmsNormFwdGh200Views& v,
    cudaStream_t stream
) {
    if (cfg.rows <= 0 || cfg.width <= 0 || (cfg.width % 8) != 0 || cfg.width > 512 ||
        cfg.num_sources <= 0 || cfg.num_sources > kGh200MaxSources || v.query_bf16 == nullptr ||
        v.rms_gamma_bf16 == nullptr || v.ln_out_bf16 == nullptr || !ptx::al16(v.query_bf16) ||
        !ptx::al16(v.rms_gamma_bf16) || !ptx::al16(v.ln_out_bf16) || !ptx::al16(v.ar_out_opt) ||
        !ptx::al16(v.loop_emb_opt)) {
        return false;
    }
    for (int s = 0; s < cfg.num_sources; ++s) {
        if (v.sources_bf16[s] == nullptr || !ptx::al16(v.sources_bf16[s])) {
            return false;
        }
    }
    if (cfg.width == 256) {
        const unsigned int blocks_w256 =
            static_cast<unsigned int>((cfg.rows + kArHalfWarps - 1) / kArHalfWarps);
        const bool has_extras = (v.ar_out_opt != nullptr || v.loop_emb_opt != nullptr);
        switch (cfg.num_sources) {
            case 1:
                launch_ar_fwd_w256<1>(blocks_w256, has_extras, cfg, v, stream);
                return true;
            case 2:
                launch_ar_fwd_w256<2>(blocks_w256, has_extras, cfg, v, stream);
                return true;
            case 3:
                launch_ar_fwd_w256<3>(blocks_w256, has_extras, cfg, v, stream);
                return true;
            case 4:
                launch_ar_fwd_w256<4>(blocks_w256, has_extras, cfg, v, stream);
                return true;
            default:
                return false;
        }
    }
    if (cfg.width == 384) {
        const unsigned int blocks_w384 =
            static_cast<unsigned int>((cfg.rows + kArHalfWarps - 1) / kArHalfWarps);
        const bool has_extras = (v.ar_out_opt != nullptr || v.loop_emb_opt != nullptr);
        switch (cfg.num_sources) {
            case 1:
                launch_ar_fwd_w384<1>(blocks_w384, has_extras, cfg, v, stream);
                return true;
            case 2:
                launch_ar_fwd_w384<2>(blocks_w384, has_extras, cfg, v, stream);
                return true;
            case 3:
                launch_ar_fwd_w384<3>(blocks_w384, has_extras, cfg, v, stream);
                return true;
            case 4:
                launch_ar_fwd_w384<4>(blocks_w384, has_extras, cfg, v, stream);
                return true;
            default:
                return false;
        }
    }
    const unsigned int blocks = static_cast<unsigned int>((cfg.rows + kArWarps - 1) / kArWarps);
    const bool w384 = (cfg.width <= 384);
    switch (cfg.num_sources) {
        case 1:
            if (w384) {
                v72_block_attnres_rmsnorm_fwd_gh200_kernel<1, 48>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
            } else {
                v72_block_attnres_rmsnorm_fwd_gh200_kernel<1, 64>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
            }
            break;
        case 2:
            if (w384) {
                v72_block_attnres_rmsnorm_fwd_gh200_kernel<2, 48>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
            } else {
                v72_block_attnres_rmsnorm_fwd_gh200_kernel<2, 64>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
            }
            break;
        case 3:
            if (w384) {
                v72_block_attnres_rmsnorm_fwd_gh200_kernel<3, 48>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
            } else {
                v72_block_attnres_rmsnorm_fwd_gh200_kernel<3, 64>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
            }
            break;
        case 4:
            if (w384) {
                v72_block_attnres_rmsnorm_fwd_gh200_kernel<4, 48>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
            } else {
                v72_block_attnres_rmsnorm_fwd_gh200_kernel<4, 64>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
            }
            break;
        default:
            return false;
    }
    ptx::check_cuda(cudaGetLastError(), "v72_block_attnres_rmsnorm_fwd_gh200");
    return true;
}

bool try_launch_v72_block_attnres_bwd_bf16_gh200(
    const BlockAttnResV72Config& cfg,
    const BlockAttnResV72BwdBf16Views& v,
    const BlockAttnResBwdGh200Opts& opts,
    cudaStream_t stream
) {
    if (cfg.rows <= 0 || cfg.width <= 0 || (cfg.width % 8) != 0 || cfg.width > 512 ||
        cfg.num_sources <= 0 || cfg.num_sources > kGh200MaxSources || v.query_bf16 == nullptr ||
        v.d_out_bf16 == nullptr || v.alpha == nullptr || v.rstd == nullptr ||
        !ptx::al16(v.query_bf16) || !ptx::al16(v.d_out_bf16) || !ptx::al16(v.d_query_f32_io) ||
        !ptx::al16(opts.last_skip_src_opt)) {
        return false;
    }
    for (int s = 0; s < cfg.num_sources; ++s) {
        if (v.sources_bf16[s] == nullptr || v.d_sources_bf16_io[s] == nullptr ||
            !ptx::al16(v.sources_bf16[s]) || !ptx::al16(v.d_sources_bf16_io[s])) {
            return false;
        }
    }
    const unsigned int sm = static_cast<unsigned int>(ptx::query_cur_sm_count());
    if (cfg.width == 256) {
        const unsigned int need = static_cast<unsigned int>((cfg.rows + kArWarps - 1) / kArWarps);
        const unsigned int per_sm = ptx::query_cur_is_hopper()
            ? ((cfg.num_sources == 1)
                   ? 8U
                   : ((cfg.num_sources == 2) ? 7U : ((cfg.num_sources == 3) ? 5U : 4U)))
            : ((cfg.num_sources <= 2) ? 4U : 3U);
        const unsigned int max_b = sm * per_sm;
        const unsigned int blocks = (need < max_b) ? need : max_b;
        switch (cfg.num_sources) {
            case 1:
                v72_block_attnres_bwd_bf16_gh200_w256_kernel<1>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
                break;
            case 2:
                v72_block_attnres_bwd_bf16_gh200_w256_kernel<2>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
                break;
            case 3:
                v72_block_attnres_bwd_bf16_gh200_w256_kernel<3>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
                break;
            case 4:
                v72_block_attnres_bwd_bf16_gh200_w256_kernel<4>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
                break;
            default:
                return false;
        }
        ptx::check_cuda(cudaGetLastError(), "v72_block_attnres_bwd_bf16_gh200_w256");
        return true;
    }
    if (cfg.width == 384) {
        const unsigned int need =
            static_cast<unsigned int>((cfg.rows + kArHalfWarps - 1) / kArHalfWarps);
        const unsigned int max_b = sm * 5U;
        const unsigned int blocks = (need < max_b) ? need : max_b;
        switch (cfg.num_sources) {
            case 1:
                v72_block_attnres_bwd_bf16_gh200_w384_kernel<1>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
                break;
            case 2:
                v72_block_attnres_bwd_bf16_gh200_w384_kernel<2>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
                break;
            case 3:
                v72_block_attnres_bwd_bf16_gh200_w384_kernel<3>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
                break;
            case 4:
                v72_block_attnres_bwd_bf16_gh200_w384_kernel<4>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
                break;
            default:
                return false;
        }
        ptx::check_cuda(cudaGetLastError(), "v72_block_attnres_bwd_bf16_gh200_w384");
        return true;
    }
    const unsigned int need_blocks =
        static_cast<unsigned int>((cfg.rows + kArWarps - 1) / kArWarps);
    const unsigned int max_blocks = sm * 6U;
    const unsigned int blocks = (need_blocks < max_blocks) ? need_blocks : max_blocks;
    const bool w384 = (cfg.width <= 384);
    switch (cfg.num_sources) {
        case 1:
            if (w384) {
                v72_block_attnres_bwd_bf16_gh200_kernel<1, 48>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
            } else {
                v72_block_attnres_bwd_bf16_gh200_kernel<1, 64>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
            }
            break;
        case 2:
            if (w384) {
                v72_block_attnres_bwd_bf16_gh200_kernel<2, 48>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
            } else {
                v72_block_attnres_bwd_bf16_gh200_kernel<2, 64>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
            }
            break;
        case 3:
            if (w384) {
                v72_block_attnres_bwd_bf16_gh200_kernel<3, 48>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
            } else {
                v72_block_attnres_bwd_bf16_gh200_kernel<3, 64>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
            }
            break;
        case 4:
            if (w384) {
                v72_block_attnres_bwd_bf16_gh200_kernel<4, 48>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
            } else {
                v72_block_attnres_bwd_bf16_gh200_kernel<4, 64>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
            }
            break;
        default:
            return false;
    }
    ptx::check_cuda(cudaGetLastError(), "v72_block_attnres_bwd_bf16_gh200");
    return true;
}

bool try_launch_v72_rmsnorm_bwd_gh200(
    const RmsNormV72Config& cfg,
    const RmsNormV72BwdViews& v,
    cudaStream_t stream
) {
    if (cfg.rows <= 0 || cfg.width <= 0 || (cfg.width % 8) != 0 || cfg.width > 512 ||
        v.d_y == nullptr || v.x_in == nullptr || v.gamma == nullptr || v.rstd == nullptr ||
        v.d_x_out == nullptr || !ptx::al16(v.d_y) || !ptx::al16(v.x_in) || !ptx::al16(v.gamma) ||
        !ptx::al16(v.d_x_out) || !ptx::al16(v.d_gamma_f32_acc)) {
        return false;
    }
    const unsigned int sm = static_cast<unsigned int>(ptx::query_cur_sm_count());
    if (cfg.width == 256) {
        const unsigned int need = static_cast<unsigned int>((cfg.rows + kArWarps - 1) / kArWarps);
        const unsigned int per_sm = 8U;
        const unsigned int max_b = sm * per_sm;
        const unsigned int blocks = (need < max_b) ? need : max_b;
        v72_rmsnorm_bwd_gh200_w256_kernel<<<blocks, kArThreads, 0U, stream>>>(cfg, v);
        ptx::check_cuda(cudaGetLastError(), "v72_rmsnorm_bwd_gh200_w256");
        return true;
    }
    if (cfg.width == 384) {
        const unsigned int need =
            static_cast<unsigned int>((cfg.rows + kArHalfWarps - 1) / kArHalfWarps);
        const unsigned int max_b = sm * 5U;
        const unsigned int blocks = (need < max_b) ? need : max_b;
        v72_rmsnorm_bwd_gh200_w384_kernel<<<blocks, kArThreads, 0U, stream>>>(cfg, v);
        ptx::check_cuda(cudaGetLastError(), "v72_rmsnorm_bwd_gh200_w384");
        return true;
    }
    const unsigned int need_blocks =
        static_cast<unsigned int>((cfg.rows + kArWarps - 1) / kArWarps);
    const unsigned int max_blocks = sm * 7U;
    const unsigned int blocks = (need_blocks < max_blocks) ? need_blocks : max_blocks;
    v72_rmsnorm_bwd_gh200_kernel<<<blocks, kArThreads, 0U, stream>>>(cfg, v);
    ptx::check_cuda(cudaGetLastError(), "v72_rmsnorm_bwd_gh200");
    return true;
}

bool try_launch_v72_block_attnres_rmsnorm_bwd_gh200(
    const BlockAttnResV72Config& cfg,
    const BlockAttnResRmsNormBwdGh200Views& v,
    const BlockAttnResBwdGh200Opts& opts,
    cudaStream_t stream
) {
    if (cfg.rows <= 0 || (cfg.width != 384 && cfg.width != 256) || cfg.num_sources <= 0 ||
        cfg.num_sources > kGh200MaxSources || v.query_bf16 == nullptr ||
        v.rms_gamma_bf16 == nullptr || v.d_ln_out_bf16 == nullptr || v.alpha == nullptr ||
        v.rstd_src == nullptr || v.ln_rstd == nullptr || !ptx::al16(v.query_bf16) ||
        !ptx::al16(v.rms_gamma_bf16) || !ptx::al16(v.d_ln_out_bf16) || !ptx::al16(v.loop_emb_opt) ||
        !ptx::al16(v.d_query_f32_io) || !ptx::al16(v.d_rms_gamma_f32_io) ||
        !ptx::al16(v.d_loop_emb_f32_io) || !ptx::al16(opts.last_skip_src_opt)) {
        return false;
    }
    for (int s = 0; s < cfg.num_sources; ++s) {
        if (v.sources_bf16[s] == nullptr || v.d_sources_bf16_io[s] == nullptr ||
            !ptx::al16(v.sources_bf16[s]) || !ptx::al16(v.d_sources_bf16_io[s])) {
            return false;
        }
    }
    ensure_ar_bwd_smem_carveout_gh200(stream);
    const bool has_le = (v.loop_emb_opt != nullptr || v.d_loop_emb_f32_io != nullptr);
    const unsigned int sm = static_cast<unsigned int>(ptx::query_cur_sm_count());
    const unsigned int need =
        static_cast<unsigned int>((cfg.rows + kArHalfWarps - 1) / kArHalfWarps);
    if (cfg.width == 256) {
        const unsigned int need_w256 =
            static_cast<unsigned int>((cfg.rows + kArWarps - 1) / kArWarps);
        unsigned int per_sm = 3U;
        if (ptx::query_cur_is_hopper()) {
            if (cfg.num_sources == 1) {
                per_sm = 8U;
            } else if (cfg.num_sources == 2) {
                per_sm = 5U;
            } else {
                per_sm = 4U;
            }
        } else {
            per_sm = (cfg.num_sources <= 2) ? 4U : 3U;
        }
        const unsigned int max_b = sm * per_sm;
        const unsigned int blocks = (need_w256 < max_b) ? need_w256 : max_b;
        switch (cfg.num_sources) {
            case 1:
                launch_ar_bwd_w256<1>(blocks, has_le, cfg, v, opts, stream);
                return true;
            case 2:
                launch_ar_bwd_w256<2>(blocks, has_le, cfg, v, opts, stream);
                return true;
            case 3:
                launch_ar_bwd_w256<3>(blocks, has_le, cfg, v, opts, stream);
                return true;
            case 4:
                launch_ar_bwd_w256<4>(blocks, has_le, cfg, v, opts, stream);
                return true;
            default:
                return false;
        }
    }
    unsigned int per_sm = 2U;
    if (ptx::query_cur_is_hopper()) {
        if (cfg.num_sources == 1) {
            per_sm = has_le ? 7U : 8U;
        } else if (cfg.num_sources <= 3) {
            per_sm = has_le ? 6U : 7U;
        } else {
            per_sm = has_le ? 5U : 6U;
        }
    } else {
        per_sm = (cfg.num_sources <= 2) ? 3U : 2U;
    }
    const unsigned int max_b = sm * per_sm;
    const unsigned int blocks = (need < max_b) ? need : max_b;
    switch (cfg.num_sources) {
        case 1:
            launch_ar_bwd_w384<1>(blocks, has_le, cfg, v, opts, stream);
            return true;
        case 2:
            launch_ar_bwd_w384<2>(blocks, has_le, cfg, v, opts, stream);
            return true;
        case 3:
            launch_ar_bwd_w384<3>(blocks, has_le, cfg, v, opts, stream);
            return true;
        case 4:
            launch_ar_bwd_w384<4>(blocks, has_le, cfg, v, opts, stream);
            return true;
        default:
            return false;
    }
}

bool try_launch_v72_stem_fuse_rmsnorm_fwd_gh200(
    const StemFuseRmsNormFwdGh200Config& cfg,
    const StemFuseRmsNormFwdGh200Views& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0 || cfg.seq_len <= 0 || (cfg.width != 384 && cfg.width != 256) ||
        v.spatial_proj == nullptr || v.role_emb == nullptr || v.gamma == nullptr ||
        v.y_out == nullptr || !ptx::al16(v.spatial_proj) || !ptx::al16(v.event_proj) ||
        !ptx::al16(v.role_emb) || !ptx::al16(v.gamma) || !ptx::al16(v.stem_pre_out_opt) ||
        !ptx::al16(v.y_out) || !ptx::al16(v.ext_proj)) {
        return false;
    }
    const int total_rows = cfg.batch * cfg.seq_len;
    const unsigned int blocks =
        static_cast<unsigned int>((total_rows + kArHalfWarps - 1) / kArHalfWarps);
    const bool has_ext = (v.ext_proj != nullptr);
    if (cfg.width == 256) {
        if (has_ext) {
            v72_stem_fuse_rmsnorm_fwd_gh200_w256_kernel<true>
                <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
        } else {
            v72_stem_fuse_rmsnorm_fwd_gh200_w256_kernel<false>
                <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
        }
        ptx::check_cuda(cudaGetLastError(), "v72_stem_fuse_rmsnorm_fwd_gh200_w256");
        return true;
    }
    if (has_ext) {
        v72_stem_fuse_rmsnorm_fwd_gh200_w384_kernel<true>
            <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
    } else {
        v72_stem_fuse_rmsnorm_fwd_gh200_w384_kernel<false>
            <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
    }
    ptx::check_cuda(cudaGetLastError(), "v72_stem_fuse_rmsnorm_fwd_gh200_w384");
    return true;
}

bool try_launch_v72_f32_to_bf16_gh200(
    const float* src_f32,
    __nv_bfloat16* dst_bf16,
    std::size_t numel,
    cudaStream_t stream
) {
    if (numel == 0U) {
        return true;
    }
    if (src_f32 == nullptr || dst_bf16 == nullptr || !ptx::al16(src_f32) || !ptx::al16(dst_bf16)) {
        return false;
    }
    const Sz n16 = (numel + 15U) >> 4U;
    const unsigned int need = static_cast<unsigned int>((n16 + 255U) / 256U);
    const unsigned int max_b = static_cast<unsigned int>(ptx::query_cur_sm_count()) * 16U;
    const unsigned int blocks = (need < max_b) ? need : max_b;
    v72_f32_to_bf16_gh200_kernel<<<blocks, 256U, 0U, stream>>>(src_f32, dst_bf16, numel);
    ptx::check_cuda(cudaGetLastError(), "v72_f32_to_bf16_gh200");
    return true;
}

}  // namespace hydra3::v72::gh200
