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

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
constexpr int kFwdW384BoundsOcc = 10;  // <=48 regs -> 10 CTAs/SM (40 warps/SM = 62.5% OCC)
constexpr int kBwdW384BoundsOccNs1 = 8;  // 64 regs -> 8 CTAs/SM (32 warps/SM = 50.0% OCC)
constexpr int kBwdW384BoundsOcc = 8;  // 64 regs -> 8 CTAs/SM (32 warps/SM = 50.0% OCC)
constexpr int kBwdW384BoundsOccLe = 7;  // 72 regs -> 7 CTAs/SM (28 warps/SM = 43.75% OCC)
#else
constexpr int kFwdW384BoundsOcc = 8;
constexpr int kBwdW384BoundsOccNs1 = 6;
constexpr int kBwdW384BoundsOcc = 6;
constexpr int kBwdW384BoundsOccLe = 6;
#endif

__device__ __forceinline__ void st_global_v2_u32(void* dst, uint2 v) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("st.global.v2.u32 [%0], {%1, %2};\n" ::"l"(dst), "r"(v.x), "r"(v.y) : "memory");
#else
    *reinterpret_cast<uint2*>(dst) = v;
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

__device__ __forceinline__ float half_warp_sum(float v) noexcept {
    const U32 mask = ((threadIdx.x & 16U) == 0U) ? 0x0000FFFFU : 0xFFFF0000U;
    v += __shfl_xor_sync(mask, v, 8);
    v += __shfl_xor_sync(mask, v, 4);
    v += __shfl_xor_sync(mask, v, 2);
    v += __shfl_xor_sync(mask, v, 1);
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

__device__ __forceinline__ float sum_sq_u2(uint2 u) noexcept {
    const float2 f0 = u32_to_f2(u.x);
    const float2 f1 = u32_to_f2(u.y);
    return fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, f1.y * f1.y)));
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

__device__ __forceinline__ float dot_u2(uint2 a, uint2 b) noexcept {
    const float2 a0 = u32_to_f2(a.x);
    const float2 a1 = u32_to_f2(a.y);
    const float2 b0 = u32_to_f2(b.x);
    const float2 b1 = u32_to_f2(b.y);
    return fmaf(a0.x, b0.x, fmaf(a0.y, b0.y, fmaf(a1.x, b1.x, a1.y * b1.y)));
}

__device__ __forceinline__ U32 rms_scale_pair(U32 xu, U32 gu, float rstd) noexcept {
    const float2 fx = u32_to_f2(xu);
    const float2 fg = u32_to_f2(gu);
    return f2_to_u32(fx.x * rstd * fg.x, fx.y * rstd * fg.y);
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
    const float2 xf = u32_to_f2(xu);
    const float2 df = u32_to_f2(du);
    const float2 qf = u32_to_f2(qu);
    const float2 cf = u32_to_f2(cu);
    dq0 = fmaf(dz_r, xf.x, dq0);
    dq1 = fmaf(dz_r, xf.y, dq1);
    const float o0 = fmaf(-cs, xf.x, fmaf(dz_r, qf.x, fmaf(a, df.x, cf.x)));
    const float o1 = fmaf(-cs, xf.y, fmaf(dz_r, qf.y, fmaf(a, df.y, cf.y)));
    return f2_to_u32(o0, o1);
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

struct Float12 {
    float v0 = 0.0F;
    float v1 = 0.0F;
    float v2 = 0.0F;
    float v3 = 0.0F;
    float v4 = 0.0F;
    float v5 = 0.0F;
    float v6 = 0.0F;
    float v7 = 0.0F;
    float v8 = 0.0F;
    float v9 = 0.0F;
    float v10 = 0.0F;
    float v11 = 0.0F;
};

__device__ __forceinline__ void f12_set(Float12& o, uint4 x4, uint2 x2) noexcept {
    const float2 f0 = u32_to_f2(x4.x);
    const float2 f1 = u32_to_f2(x4.y);
    const float2 f2 = u32_to_f2(x4.z);
    const float2 f3 = u32_to_f2(x4.w);
    const float2 f4 = u32_to_f2(x2.x);
    const float2 f5 = u32_to_f2(x2.y);
    o.v0 = f0.x;
    o.v1 = f0.y;
    o.v2 = f1.x;
    o.v3 = f1.y;
    o.v4 = f2.x;
    o.v5 = f2.y;
    o.v6 = f3.x;
    o.v7 = f3.y;
    o.v8 = f4.x;
    o.v9 = f4.y;
    o.v10 = f5.x;
    o.v11 = f5.y;
}

__device__ __forceinline__ void f12_online(
    Float12& o,
    uint4 x4,
    uint2 x2,
    float sa,
    float sv
) noexcept {
    const float2 f0 = u32_to_f2(x4.x);
    const float2 f1 = u32_to_f2(x4.y);
    const float2 f2 = u32_to_f2(x4.z);
    const float2 f3 = u32_to_f2(x4.w);
    const float2 f4 = u32_to_f2(x2.x);
    const float2 f5 = u32_to_f2(x2.y);
    o.v0 = fmaf(sv, f0.x, o.v0 * sa);
    o.v1 = fmaf(sv, f0.y, o.v1 * sa);
    o.v2 = fmaf(sv, f1.x, o.v2 * sa);
    o.v3 = fmaf(sv, f1.y, o.v3 * sa);
    o.v4 = fmaf(sv, f2.x, o.v4 * sa);
    o.v5 = fmaf(sv, f2.y, o.v5 * sa);
    o.v6 = fmaf(sv, f3.x, o.v6 * sa);
    o.v7 = fmaf(sv, f3.y, o.v7 * sa);
    o.v8 = fmaf(sv, f4.x, o.v8 * sa);
    o.v9 = fmaf(sv, f4.y, o.v9 * sa);
    o.v10 = fmaf(sv, f5.x, o.v10 * sa);
    o.v11 = fmaf(sv, f5.y, o.v11 * sa);
}

__device__ __forceinline__ void f12_fma(Float12& o, uint4 x4, uint2 x2, float a) noexcept {
    const float2 f0 = u32_to_f2(x4.x);
    const float2 f1 = u32_to_f2(x4.y);
    const float2 f2 = u32_to_f2(x4.z);
    const float2 f3 = u32_to_f2(x4.w);
    const float2 f4 = u32_to_f2(x2.x);
    const float2 f5 = u32_to_f2(x2.y);
    o.v0 = fmaf(a, f0.x, o.v0);
    o.v1 = fmaf(a, f0.y, o.v1);
    o.v2 = fmaf(a, f1.x, o.v2);
    o.v3 = fmaf(a, f1.y, o.v3);
    o.v4 = fmaf(a, f2.x, o.v4);
    o.v5 = fmaf(a, f2.y, o.v5);
    o.v6 = fmaf(a, f3.x, o.v6);
    o.v7 = fmaf(a, f3.y, o.v7);
    o.v8 = fmaf(a, f4.x, o.v8);
    o.v9 = fmaf(a, f4.y, o.v9);
    o.v10 = fmaf(a, f5.x, o.v10);
    o.v11 = fmaf(a, f5.y, o.v11);
}

__device__ __forceinline__ void f12_add(Float12& o, uint4 x4, uint2 x2) noexcept {
    const float2 f0 = u32_to_f2(x4.x);
    const float2 f1 = u32_to_f2(x4.y);
    const float2 f2 = u32_to_f2(x4.z);
    const float2 f3 = u32_to_f2(x4.w);
    const float2 f4 = u32_to_f2(x2.x);
    const float2 f5 = u32_to_f2(x2.y);
    o.v0 += f0.x;
    o.v1 += f0.y;
    o.v2 += f1.x;
    o.v3 += f1.y;
    o.v4 += f2.x;
    o.v5 += f2.y;
    o.v6 += f3.x;
    o.v7 += f3.y;
    o.v8 += f4.x;
    o.v9 += f4.y;
    o.v10 += f5.x;
    o.v11 += f5.y;
}

__device__ __forceinline__ float f12_sum_sq(const Float12& o) noexcept {
    return fmaf(
        o.v0,
        o.v0,
        fmaf(
            o.v1,
            o.v1,
            fmaf(
                o.v2,
                o.v2,
                fmaf(
                    o.v3,
                    o.v3,
                    fmaf(
                        o.v4,
                        o.v4,
                        fmaf(
                            o.v5,
                            o.v5,
                            fmaf(
                                o.v6,
                                o.v6,
                                fmaf(
                                    o.v7,
                                    o.v7,
                                    fmaf(
                                        o.v8,
                                        o.v8,
                                        fmaf(o.v9, o.v9, fmaf(o.v10, o.v10, o.v11 * o.v11))
                                    )
                                )
                            )
                        )
                    )
                )
            )
        )
    );
}

__device__ __forceinline__ float f12_rms_bwd_dot4(uint4 dy4, const Float12& x, uint4 g4) noexcept {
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

__device__ __forceinline__ float f12_rms_bwd_dot2(uint2 dy2, const Float12& x, uint2 g2) noexcept {
    const float2 d4 = u32_to_f2(dy2.x);
    const float2 d5 = u32_to_f2(dy2.y);
    const float2 gf4 = u32_to_f2(g2.x);
    const float2 gf5 = u32_to_f2(g2.y);
    return fmaf(
        d4.x * gf4.x,
        x.v8,
        fmaf(d4.y * gf4.y, x.v9, fmaf(d5.x * gf5.x, x.v10, (d5.y * gf5.y) * x.v11))
    );
}

template <bool kAccLoopEmb>
__device__ __forceinline__ U32 f12_rms_bwd_pair(
    U32 dy_u,
    float x0,
    float x1,
    U32 g_u,
    float rstd,
    float coeff,
    float& dg0,
    float& dg1,
    float* s_dle,
    int col0
) noexcept {
    const float2 df = u32_to_f2(dy_u);
    const float2 gf = u32_to_f2(g_u);
    const float dr0 = df.x * rstd;
    const float dr1 = df.y * rstd;
    dg0 = fmaf(dr0, x0, dg0);
    dg1 = fmaf(dr1, x1, dg1);
    const float o0 = fmaf(-x0, coeff, dr0 * gf.x);
    const float o1 = fmaf(-x1, coeff, dr1 * gf.y);
    if constexpr (kAccLoopEmb) {
        atomicAdd(s_dle + col0, o0);
        atomicAdd(s_dle + col0 + 1, o1);
    }
    return f2_to_u32(o0, o1);
}

__device__ __forceinline__ float u4_rms_bwd_dot(uint4 dy4, uint4 x4, uint4 g4) noexcept {
    return rms_bwd_dot_pair(dy4.x, x4.x, g4.x) + rms_bwd_dot_pair(dy4.y, x4.y, g4.y) +
        rms_bwd_dot_pair(dy4.z, x4.z, g4.z) + rms_bwd_dot_pair(dy4.w, x4.w, g4.w);
}

__device__ __forceinline__ float u2_rms_bwd_dot(uint2 dy2, uint2 x2, uint2 g2) noexcept {
    return rms_bwd_dot_pair(dy2.x, x2.x, g2.x) + rms_bwd_dot_pair(dy2.y, x2.y, g2.y);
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

__device__ __forceinline__ uint2 add_u2_bf16(uint2 a, uint2 b) noexcept {
    const float2 a0 = u32_to_f2(a.x);
    const float2 a1 = u32_to_f2(a.y);
    const float2 b0 = u32_to_f2(b.x);
    const float2 b1 = u32_to_f2(b.y);
    return make_uint2(f2_to_u32(a0.x + b0.x, a0.y + b0.y), f2_to_u32(a1.x + b1.x, a1.y + b1.y));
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

template <int kNumSrc>
__device__ __forceinline__ const Bf16* pick_src_bwd(
    const BlockAttnResRmsNormBwdGh200Views& v,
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

template <int kNumSrc>
__device__ __forceinline__ Bf16* pick_dsrc_bwd(
    const BlockAttnResRmsNormBwdGh200Views& v,
    int s
) noexcept {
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

__device__ __forceinline__ void flush_sred4_v4(
    const float4 (&s_acc)[kArWarps][96],
    int tid,
    float* dst_f32
) noexcept {
    if (tid < 96) {
        const float4 a0 = s_acc[0][tid];
        const float4 a1 = s_acc[1][tid];
        const float4 a2 = s_acc[2][tid];
        const float4 a3 = s_acc[3][tid];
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

// -----------------------------------------------------------------------------
// 1A. Full-Warp Zero-Barrier W=384 Online-Softmax BlockAttnRes + RMSNorm Fwd (GH200)
//     32 lanes x (uint4 + uint2 = 12 BF16) = 384 exact -> 0 dead lanes, 0 barriers,
//     <=48 regs on Hopper -> 10 CTAs/SM = 40 warps/SM (62.5% OCC), STACK: 0!
// -----------------------------------------------------------------------------
template <int kNumSrc, bool kHasExtras>
__global__ void
__launch_bounds__(kArThreads, kFwdW384BoundsOcc) v72_block_attnres_rmsnorm_fwd_gh200_w384_kernel(
    BlockAttnResV72Config cfg,
    BlockAttnResRmsNormFwdGh200Views v
) {
    __shared__ float s_logits[kNumSrc > 1 ? kArWarps : 1][kNumSrc > 1 ? kNumSrc : 1];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;  // 0..3 (1 full warp per row)
    const int lane = tid & 31;  // 0..31
    const int row = static_cast<int>(blockIdx.x) * kArWarps + warp;
    if (row >= cfg.rows) {
        return;
    }

    constexpr float kInv384 = 1.0F / 384.0F;
    const Sz r_off = static_cast<Sz>(row) * 384U;
    const Sz s_off = static_cast<Sz>(row) * static_cast<Sz>(kNumSrc);

    Float12 o{};
    float ln_rstd = 0.0F;

    if constexpr (kNumSrc == 1) {
        const Bf16* sp = v.sources_bf16[0] + r_off;
        const uint4 x4 = __ldg(reinterpret_cast<const uint4*>(sp) + lane);
        const uint2 x2 = __ldg(reinterpret_cast<const uint2*>(sp + 256) + lane);
        const float ss = warp_sum(sum_sq_u4(x4) + sum_sq_u2(x2));
        const float rstd = rsqrtf(ss * kInv384 + cfg.eps);
        if (lane == 0) {
            if (v.rstd_out != nullptr) {
                v.rstd_out[s_off] = rstd;
            }
            if (v.alpha_out != nullptr) {
                v.alpha_out[s_off] = 1.0F;
            }
        }
        f12_set(o, x4, x2);
        if constexpr (kHasExtras) {
            if (v.loop_emb_opt != nullptr) {
                const uint4 l4 = __ldg(reinterpret_cast<const uint4*>(v.loop_emb_opt) + lane);
                const uint2 l2 = __ldg(reinterpret_cast<const uint2*>(v.loop_emb_opt + 256) + lane);
                f12_add(o, l4, l2);
                ln_rstd = rsqrtf(warp_sum(f12_sum_sq(o)) * kInv384 + cfg.eps);
            } else {
                ln_rstd = rstd;
            }
            if (v.ar_out_opt != nullptr) {
                Bf16* ar_dst = v.ar_out_opt + r_off;
                ptx::st_global_v4_u32(
                    ar_dst + lane * 8,
                    make_uint4(
                        f2_to_u32(o.v0, o.v1),
                        f2_to_u32(o.v2, o.v3),
                        f2_to_u32(o.v4, o.v5),
                        f2_to_u32(o.v6, o.v7)
                    )
                );
                st_global_v2_u32(
                    ar_dst + 256 + lane * 4,
                    make_uint2(f2_to_u32(o.v8, o.v9), f2_to_u32(o.v10, o.v11))
                );
            }
        } else {
            ln_rstd = rstd;
        }
    } else {
        float m_run = -INFINITY;
        float l_run = 1.0F;
#pragma unroll 1
        for (int s = 0; s < kNumSrc; ++s) {
            const Bf16* sp = pick_src_fwd<kNumSrc>(v, s) + r_off;
            const uint4 x4 = __ldg(reinterpret_cast<const uint4*>(sp) + lane);
            const uint2 x2 = __ldg(reinterpret_cast<const uint2*>(sp + 256) + lane);
            if (s + 1 < kNumSrc) {
                const Bf16* sp_n = pick_src_fwd<kNumSrc>(v, s + 1) + r_off;
                ptx::prefetch_global_l1(reinterpret_cast<const uint4*>(sp_n) + lane);
                ptx::prefetch_global_l1(reinterpret_cast<const uint2*>(sp_n + 256) + lane);
            }
            const float ss = warp_sum(sum_sq_u4(x4) + sum_sq_u2(x2));
            const uint4 q4 = __ldg(reinterpret_cast<const uint4*>(v.query_bf16) + lane);
            const uint2 q2 = __ldg(reinterpret_cast<const uint2*>(v.query_bf16 + 256) + lane);
            const float dq = warp_sum(dot_u4(x4, q4) + dot_u2(x2, q2));
            const float rstd = rsqrtf(ss * kInv384 + cfg.eps);
            const float sc = dq * rstd;
            if (lane == 0) {
                s_logits[warp][s] = sc;
                if (v.rstd_out != nullptr) {
                    v.rstd_out[s_off + static_cast<Sz>(s)] = rstd;
                }
            }
            if (s == 0) {
                m_run = sc;
                f12_set(o, x4, x2);
            } else {
                const bool grew = (sc > m_run);
                const float ex = __expf(grew ? (m_run - sc) : (sc - m_run));
                l_run = grew ? fmaf(l_run, ex, 1.0F) : (l_run + ex);
                if (grew) {
                    m_run = sc;
                }
                f12_online(o, x4, x2, grew ? ex : 1.0F, grew ? 1.0F : ex);
            }
        }
        const float inv_l = __frcp_rn(l_run);
        if (lane == 0 && v.alpha_out != nullptr) {
#pragma unroll
            for (int s = 0; s < kNumSrc; ++s) {
                v.alpha_out[s_off + static_cast<Sz>(s)] = __expf(s_logits[warp][s] - m_run) * inv_l;
            }
        }
        o.v0 *= inv_l;
        o.v1 *= inv_l;
        o.v2 *= inv_l;
        o.v3 *= inv_l;
        o.v4 *= inv_l;
        o.v5 *= inv_l;
        o.v6 *= inv_l;
        o.v7 *= inv_l;
        o.v8 *= inv_l;
        o.v9 *= inv_l;
        o.v10 *= inv_l;
        o.v11 *= inv_l;
        if constexpr (kHasExtras) {
            if (v.loop_emb_opt != nullptr) {
                const uint4 l4 = __ldg(reinterpret_cast<const uint4*>(v.loop_emb_opt) + lane);
                const uint2 l2 = __ldg(reinterpret_cast<const uint2*>(v.loop_emb_opt + 256) + lane);
                f12_add(o, l4, l2);
            }
            if (v.ar_out_opt != nullptr) {
                Bf16* ar_dst = v.ar_out_opt + r_off;
                ptx::st_global_v4_u32(
                    ar_dst + lane * 8,
                    make_uint4(
                        f2_to_u32(o.v0, o.v1),
                        f2_to_u32(o.v2, o.v3),
                        f2_to_u32(o.v4, o.v5),
                        f2_to_u32(o.v6, o.v7)
                    )
                );
                st_global_v2_u32(
                    ar_dst + 256 + lane * 4,
                    make_uint2(f2_to_u32(o.v8, o.v9), f2_to_u32(o.v10, o.v11))
                );
            }
        }
        ln_rstd = rsqrtf(warp_sum(f12_sum_sq(o)) * kInv384 + cfg.eps);
    }

    if (lane == 0 && v.ln_rstd_out != nullptr) {
        v.ln_rstd_out[row] = ln_rstd;
    }

    Bf16* ln_dst = v.ln_out_bf16 + r_off;
    {
        const uint4 g4 = __ldg(reinterpret_cast<const uint4*>(v.rms_gamma_bf16) + lane);
        const float2 gf0 = u32_to_f2(g4.x);
        const float2 gf1 = u32_to_f2(g4.y);
        const float2 gf2 = u32_to_f2(g4.z);
        const float2 gf3 = u32_to_f2(g4.w);
        ptx::st_global_v4_u32(
            ln_dst + lane * 8,
            make_uint4(
                f2_to_u32(o.v0 * ln_rstd * gf0.x, o.v1 * ln_rstd * gf0.y),
                f2_to_u32(o.v2 * ln_rstd * gf1.x, o.v3 * ln_rstd * gf1.y),
                f2_to_u32(o.v4 * ln_rstd * gf2.x, o.v5 * ln_rstd * gf2.y),
                f2_to_u32(o.v6 * ln_rstd * gf3.x, o.v7 * ln_rstd * gf3.y)
            )
        );
    }
    {
        const uint2 g2 = __ldg(reinterpret_cast<const uint2*>(v.rms_gamma_bf16 + 256) + lane);
        const float2 gf4 = u32_to_f2(g2.x);
        const float2 gf5 = u32_to_f2(g2.y);
        st_global_v2_u32(
            ln_dst + 256 + lane * 4,
            make_uint2(
                f2_to_u32(o.v8 * ln_rstd * gf4.x, o.v9 * ln_rstd * gf4.y),
                f2_to_u32(o.v10 * ln_rstd * gf5.x, o.v11 * ln_rstd * gf5.y)
            )
        );
    }
}

// -----------------------------------------------------------------------------
// 1B. Generic W<=512 Fused BlockAttnRes + RMSNorm Fwd Fallback (18m/21m)
// -----------------------------------------------------------------------------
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

// -----------------------------------------------------------------------------
// 2A. Exact Half-Warp W=384 BlockAttnRes BF16 Backward (GH200)
//     16 lanes x 3 uint4s = 384 exact -> 0 dead lanes, SMEM-cached s_q[48],
//     8 rows/CTA, fire-and-forget red.global.v4.f32 epilogue, STACK: 0!
// -----------------------------------------------------------------------------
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

// -----------------------------------------------------------------------------
// 2B. Generic W<=512 BlockAttnRes BF16 Backward Fallback (18m/21m)
// -----------------------------------------------------------------------------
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

// -----------------------------------------------------------------------------
// 3A. Exact Half-Warp W=384 Persistent RMSNorm Backward (GH200)
//     16 lanes x 3 uint4s = 384 exact -> 0 dead lanes, SMEM s_g[48], red.v4 epilogue!
// -----------------------------------------------------------------------------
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

// -----------------------------------------------------------------------------
// 3B. Generic W<=512 Persistent RMSNorm Backward Fallback (18m/21m)
// -----------------------------------------------------------------------------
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

// -----------------------------------------------------------------------------
// 4. Full-Warp Zero-ar_out BlockAttnRes + RMSNorm (+ optional loop_emb) Backward (W=384, GH200)
//    32 lanes x (uint4 + uint2 = 12 BF16) = 384 exact -> 64 regs, 25.1 KiB SMEM (ns=4, !le)
//    -> 8 CTAs/SM = 32 warps/SM (50.0% OCC, exact 1-wave launch, parallel c4/c2 loads,
//    full L1 prefetch pipeline, 1 epilogue barrier, STACK: 0)!
// -----------------------------------------------------------------------------
template <int kNumSrc, bool kHasLoopEmb, bool kOverwriteAll>
__global__ void __launch_bounds__(
    kArThreads,
    (kNumSrc == 1) ? kBwdW384BoundsOccNs1 : (kHasLoopEmb ? kBwdW384BoundsOccLe : kBwdW384BoundsOcc)
) v72_block_attnres_rmsnorm_bwd_gh200_w384_kernel(BlockAttnResV72Config cfg, BlockAttnResRmsNormBwdGh200Views v, BlockAttnResBwdGh200Opts opts) {
    __shared__ uint4
        s_x4[kNumSrc > 1 ? kArWarps : 1][kNumSrc > 1 ? kNumSrc : 1][kNumSrc > 1 ? 32 : 1];
    __shared__ uint2
        s_x2[kNumSrc > 1 ? kArWarps : 1][kNumSrc > 1 ? kNumSrc : 1][kNumSrc > 1 ? 32 : 1];
    __shared__ float4 s_dg4[kArWarps][96];
    __shared__ float4 s_dq4[kNumSrc > 1 ? kArWarps : 1][kNumSrc > 1 ? 96 : 1];
    __shared__ float s_dalpha[kNumSrc > 1 ? kArWarps : 1][kNumSrc > 1 ? kNumSrc : 1];
    __shared__ float s_qdot[kNumSrc > 1 ? kArWarps : 1][kNumSrc > 1 ? kNumSrc : 1];
    __shared__ float s_dle[kHasLoopEmb ? 384 : 1];

    const int warp = static_cast<int>(threadIdx.x >> 5U);  // 0..3 (1 full warp per row)
    const int lane = static_cast<int>(threadIdx.x & 31U);  // 0..31

    const float4 z4 = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    s_dg4[warp][lane * 2] = z4;
    s_dg4[warp][lane * 2 + 1] = z4;
    s_dg4[warp][64 + lane] = z4;
    if constexpr (kNumSrc > 1) {
        s_dq4[warp][lane * 2] = z4;
        s_dq4[warp][lane * 2 + 1] = z4;
        s_dq4[warp][64 + lane] = z4;
    }
    if constexpr (kHasLoopEmb) {
        for (int j = static_cast<int>(threadIdx.x); j < 384; j += kArThreads) {
            s_dle[j] = 0.0F;
        }
        __syncthreads();
    }

    constexpr float kInv384 = 1.0F / 384.0F;
    const int total_warps = static_cast<int>(gridDim.x) * kArWarps;
    const int global_warp = static_cast<int>(blockIdx.x) * kArWarps + warp;

#pragma unroll 1
    for (int row = global_warp; row < cfg.rows; row += total_warps) {
        asm volatile("" : "+r"(row));
        const Sz r_off = static_cast<Sz>(row) * 384U;

        uint4 dh4;
        uint2 dh2;
        if constexpr (kNumSrc == 1 && !kHasLoopEmb) {
            const Bf16* sp = v.sources_bf16[0] + r_off;
            const Bf16* dyp = v.d_ln_out_bf16 + r_off;
            const float ln_rstd = __ldg(v.ln_rstd + row);
            if constexpr (!kOverwriteAll) {
                const Bf16* pf0 = (opts.last_skip_src_opt != nullptr)
                    ? (opts.last_skip_src_opt + r_off)
                    : (v.d_sources_bf16_io[0] + r_off);
                ptx::prefetch_global_l1(reinterpret_cast<const uint4*>(pf0) + lane);
                ptx::prefetch_global_l1(reinterpret_cast<const uint2*>(pf0 + 256) + lane);
            }
            float dot = u4_rms_bwd_dot(
                __ldg(reinterpret_cast<const uint4*>(dyp) + lane),
                __ldg(reinterpret_cast<const uint4*>(sp) + lane),
                __ldg(reinterpret_cast<const uint4*>(v.rms_gamma_bf16) + lane)
            );
            dot += u2_rms_bwd_dot(
                __ldg(reinterpret_cast<const uint2*>(dyp + 256) + lane),
                __ldg(reinterpret_cast<const uint2*>(sp + 256) + lane),
                __ldg(reinterpret_cast<const uint2*>(v.rms_gamma_bf16 + 256) + lane)
            );
            const float coeff = warp_sum(dot) * (ln_rstd * ln_rstd * ln_rstd) * kInv384;
            {
                const uint4 dy4 = __ldg(reinterpret_cast<const uint4*>(dyp) + lane);
                const uint4 x4 = __ldg(reinterpret_cast<const uint4*>(sp) + lane);
                const uint4 g4 = __ldg(reinterpret_cast<const uint4*>(v.rms_gamma_bf16) + lane);
                float4 dg_a = s_dg4[warp][lane * 2];
                const U32 u0 = rms_bwd_out_pair(dy4.x, x4.x, g4.x, ln_rstd, coeff, dg_a.x, dg_a.y);
                const U32 u1 = rms_bwd_out_pair(dy4.y, x4.y, g4.y, ln_rstd, coeff, dg_a.z, dg_a.w);
                s_dg4[warp][lane * 2] = dg_a;
                float4 dg_b = s_dg4[warp][lane * 2 + 1];
                const U32 u2 = rms_bwd_out_pair(dy4.z, x4.z, g4.z, ln_rstd, coeff, dg_b.x, dg_b.y);
                const U32 u3 = rms_bwd_out_pair(dy4.w, x4.w, g4.w, ln_rstd, coeff, dg_b.z, dg_b.w);
                s_dg4[warp][lane * 2 + 1] = dg_b;
                dh4 = make_uint4(u0, u1, u2, u3);
            }
            {
                const uint2 dy2 = __ldg(reinterpret_cast<const uint2*>(dyp + 256) + lane);
                const uint2 x2 = __ldg(reinterpret_cast<const uint2*>(sp + 256) + lane);
                const uint2 g2 =
                    __ldg(reinterpret_cast<const uint2*>(v.rms_gamma_bf16 + 256) + lane);
                float4 dg_c = s_dg4[warp][64 + lane];
                const U32 u4 = rms_bwd_out_pair(dy2.x, x2.x, g2.x, ln_rstd, coeff, dg_c.x, dg_c.y);
                const U32 u5 = rms_bwd_out_pair(dy2.y, x2.y, g2.y, ln_rstd, coeff, dg_c.z, dg_c.w);
                s_dg4[warp][64 + lane] = dg_c;
                dh2 = make_uint2(u4, u5);
            }
        } else {
            Float12 ar{};
            if constexpr (kNumSrc == 1) {
                const Bf16* sp = v.sources_bf16[0] + r_off;
                const uint4 x4 = __ldg(reinterpret_cast<const uint4*>(sp) + lane);
                const uint2 x2 = __ldg(reinterpret_cast<const uint2*>(sp + 256) + lane);
                ptx::prefetch_global_l1(
                    reinterpret_cast<const uint4*>(v.d_ln_out_bf16 + r_off) + lane
                );
                ptx::prefetch_global_l1(
                    reinterpret_cast<const uint2*>(v.d_ln_out_bf16 + r_off + 256) + lane
                );
                f12_set(ar, x4, x2);
            } else {
#pragma unroll 1
                for (int s = 0; s < kNumSrc; ++s) {
                    asm volatile("" : "+r"(s));
                    const Bf16* sp = pick_src_bwd<kNumSrc>(v, s) + r_off;
                    const uint4 x4 = __ldg(reinterpret_cast<const uint4*>(sp) + lane);
                    const uint2 x2 = __ldg(reinterpret_cast<const uint2*>(sp + 256) + lane);
                    if (s + 1 < kNumSrc) {
                        const Bf16* sp_n = pick_src_bwd<kNumSrc>(v, s + 1) + r_off;
                        ptx::prefetch_global_l1(reinterpret_cast<const uint4*>(sp_n) + lane);
                        ptx::prefetch_global_l1(reinterpret_cast<const uint2*>(sp_n + 256) + lane);
                    } else {
                        ptx::prefetch_global_l1(
                            reinterpret_cast<const uint4*>(v.d_ln_out_bf16 + r_off) + lane
                        );
                        ptx::prefetch_global_l1(
                            reinterpret_cast<const uint2*>(v.d_ln_out_bf16 + r_off + 256) + lane
                        );
                    }
                    s_x4[warp][s][lane] = x4;
                    s_x2[warp][s][lane] = x2;
                    const float a = __ldg(
                        v.alpha + static_cast<Sz>(row) * static_cast<Sz>(kNumSrc) +
                        static_cast<Sz>(s)
                    );
                    f12_fma(ar, x4, x2, a);
                    const uint4 q4 = __ldg(reinterpret_cast<const uint4*>(v.query_bf16) + lane);
                    const uint2 q2 =
                        __ldg(reinterpret_cast<const uint2*>(v.query_bf16 + 256) + lane);
                    const float qd = warp_sum(dot_u4(q4, x4) + dot_u2(q2, x2));
                    if (lane == 0) {
                        s_qdot[warp][s] = qd;
                    }
                }
            }
            if constexpr (kHasLoopEmb) {
                if (v.loop_emb_opt != nullptr) {
                    const uint4 l4 = __ldg(reinterpret_cast<const uint4*>(v.loop_emb_opt) + lane);
                    const uint2 l2 =
                        __ldg(reinterpret_cast<const uint2*>(v.loop_emb_opt + 256) + lane);
                    f12_add(ar, l4, l2);
                }
            }

            const Bf16* dyp = v.d_ln_out_bf16 + r_off;
            const float ln_rstd = __ldg(v.ln_rstd + row);

            if constexpr (!kOverwriteAll) {
                const Bf16* pf0 = (kNumSrc == 1 && opts.last_skip_src_opt != nullptr)
                    ? (opts.last_skip_src_opt + r_off)
                    : (v.d_sources_bf16_io[0] + r_off);
                ptx::prefetch_global_l1(reinterpret_cast<const uint4*>(pf0) + lane);
                ptx::prefetch_global_l1(reinterpret_cast<const uint2*>(pf0 + 256) + lane);
            }

            float dot = f12_rms_bwd_dot4(
                __ldg(reinterpret_cast<const uint4*>(dyp) + lane),
                ar,
                __ldg(reinterpret_cast<const uint4*>(v.rms_gamma_bf16) + lane)
            );
            dot += f12_rms_bwd_dot2(
                __ldg(reinterpret_cast<const uint2*>(dyp + 256) + lane),
                ar,
                __ldg(reinterpret_cast<const uint2*>(v.rms_gamma_bf16 + 256) + lane)
            );
            const float coeff = warp_sum(dot) * (ln_rstd * ln_rstd * ln_rstd) * kInv384;

            {
                const uint4 dy4 = __ldg(reinterpret_cast<const uint4*>(dyp) + lane);
                const uint4 g4 = __ldg(reinterpret_cast<const uint4*>(v.rms_gamma_bf16) + lane);
                const int c0 = lane * 8;
                float4 dg_a = s_dg4[warp][lane * 2];
                const U32 u0 = f12_rms_bwd_pair<kHasLoopEmb>(
                    dy4.x,
                    ar.v0,
                    ar.v1,
                    g4.x,
                    ln_rstd,
                    coeff,
                    dg_a.x,
                    dg_a.y,
                    s_dle,
                    c0
                );
                const U32 u1 = f12_rms_bwd_pair<kHasLoopEmb>(
                    dy4.y,
                    ar.v2,
                    ar.v3,
                    g4.y,
                    ln_rstd,
                    coeff,
                    dg_a.z,
                    dg_a.w,
                    s_dle,
                    c0 + 2
                );
                s_dg4[warp][lane * 2] = dg_a;

                float4 dg_b = s_dg4[warp][lane * 2 + 1];
                const U32 u2 = f12_rms_bwd_pair<kHasLoopEmb>(
                    dy4.z,
                    ar.v4,
                    ar.v5,
                    g4.z,
                    ln_rstd,
                    coeff,
                    dg_b.x,
                    dg_b.y,
                    s_dle,
                    c0 + 4
                );
                const U32 u3 = f12_rms_bwd_pair<kHasLoopEmb>(
                    dy4.w,
                    ar.v6,
                    ar.v7,
                    g4.w,
                    ln_rstd,
                    coeff,
                    dg_b.z,
                    dg_b.w,
                    s_dle,
                    c0 + 6
                );
                s_dg4[warp][lane * 2 + 1] = dg_b;
                dh4 = make_uint4(u0, u1, u2, u3);
            }
            {
                const uint2 dy2 = __ldg(reinterpret_cast<const uint2*>(dyp + 256) + lane);
                const uint2 g2 =
                    __ldg(reinterpret_cast<const uint2*>(v.rms_gamma_bf16 + 256) + lane);
                const int c1 = 256 + lane * 4;
                float4 dg_c = s_dg4[warp][64 + lane];
                const U32 u4 = f12_rms_bwd_pair<kHasLoopEmb>(
                    dy2.x,
                    ar.v8,
                    ar.v9,
                    g2.x,
                    ln_rstd,
                    coeff,
                    dg_c.x,
                    dg_c.y,
                    s_dle,
                    c1
                );
                const U32 u5 = f12_rms_bwd_pair<kHasLoopEmb>(
                    dy2.y,
                    ar.v10,
                    ar.v11,
                    g2.y,
                    ln_rstd,
                    coeff,
                    dg_c.z,
                    dg_c.w,
                    s_dle,
                    c1 + 2
                );
                s_dg4[warp][64 + lane] = dg_c;
                dh2 = make_uint2(u4, u5);
            }
        }

        if constexpr (kNumSrc == 1) {
            Bf16* dvp = v.d_sources_bf16_io[0] + r_off;
            if constexpr (kOverwriteAll) {
                ptx::st_global_v4_u32(dvp + lane * 8, dh4);
                st_global_v2_u32(dvp + 256 + lane * 4, dh2);
            } else {
                const Bf16* cur_base =
                    (opts.last_skip_src_opt != nullptr) ? (opts.last_skip_src_opt + r_off) : dvp;
                const uint4 c4 = reinterpret_cast<const uint4*>(cur_base)[lane];
                const uint2 c2 = reinterpret_cast<const uint2*>(cur_base + 256)[lane];
                const uint4 out4 = add_u4_bf16(c4, dh4);
                const uint2 out2 = add_u2_bf16(c2, dh2);
                ptx::st_global_v4_u32(dvp + lane * 8, out4);
                st_global_v2_u32(dvp + 256 + lane * 4, out2);
            }
            if (row + total_warps < cfg.rows) {
                const Bf16* nsp = v.sources_bf16[0] + static_cast<Sz>(row + total_warps) * 384U;
                ptx::prefetch_global_l1(reinterpret_cast<const uint4*>(nsp) + lane);
                ptx::prefetch_global_l1(reinterpret_cast<const uint2*>(nsp + 256) + lane);
            }
        } else {
            const Sz s_off = static_cast<Sz>(row) * static_cast<Sz>(kNumSrc);
#pragma unroll 1
            for (int s = 0; s < kNumSrc; ++s) {
                const float da =
                    warp_sum(dot_u4(dh4, s_x4[warp][s][lane]) + dot_u2(dh2, s_x2[warp][s][lane]));
                if (lane == 0) {
                    s_dalpha[warp][s] = da;
                }
            }
            const U32 hw_mask = ((threadIdx.x & 16U) == 0U) ? 0x0000FFFFU : 0xFFFF0000U;
            __syncwarp(hw_mask);

            float m = 0.0F;
#pragma unroll
            for (int s = 0; s < kNumSrc; ++s) {
                m = fmaf(__ldg(v.alpha + s_off + static_cast<Sz>(s)), s_dalpha[warp][s], m);
            }

#pragma unroll 1
            for (int s = 0; s < kNumSrc; ++s) {
                asm volatile("" : "+r"(s));
                const float a = __ldg(v.alpha + s_off + static_cast<Sz>(s));
                const float r = __ldg(v.rstd_src + s_off + static_cast<Sz>(s));
                const float dz_r = a * (s_dalpha[warp][s] - m) * r;
                const float cs = dz_r * r * r * s_qdot[warp][s] * kInv384;
                Bf16* dvp = pick_dsrc_bwd<kNumSrc>(v, s) + r_off;

                uint4 c4 = uint4{};
                uint2 c2 = uint2{};
                if constexpr (!kOverwriteAll) {
                    const bool use_skip = (s == kNumSrc - 1) && (opts.last_skip_src_opt != nullptr);
                    const Bf16* cur_base = use_skip ? (opts.last_skip_src_opt + r_off) : dvp;
                    c4 = reinterpret_cast<const uint4*>(cur_base)[lane];
                    c2 = reinterpret_cast<const uint2*>(cur_base + 256)[lane];
                    if (s + 1 < kNumSrc) {
                        const bool next_skip =
                            (s + 1 == kNumSrc - 1) && (opts.last_skip_src_opt != nullptr);
                        const Bf16* next_cur = next_skip
                            ? (opts.last_skip_src_opt + r_off)
                            : (pick_dsrc_bwd<kNumSrc>(v, s + 1) + r_off);
                        ptx::prefetch_global_l1(reinterpret_cast<const uint4*>(next_cur) + lane);
                        ptx::prefetch_global_l1(
                            reinterpret_cast<const uint2*>(next_cur + 256) + lane
                        );
                    }
                }

                const uint4 x4 = s_x4[warp][s][lane];
                const uint4 q4 = __ldg(reinterpret_cast<const uint4*>(v.query_bf16) + lane);
                float4 dq_a = s_dq4[warp][lane * 2];
                const U32 u0 =
                    attnres_bwd_pair(x4.x, dh4.x, q4.x, c4.x, a, dz_r, cs, dq_a.x, dq_a.y);
                const U32 u1 =
                    attnres_bwd_pair(x4.y, dh4.y, q4.y, c4.y, a, dz_r, cs, dq_a.z, dq_a.w);
                s_dq4[warp][lane * 2] = dq_a;
                float4 dq_b = s_dq4[warp][lane * 2 + 1];
                const U32 u2 =
                    attnres_bwd_pair(x4.z, dh4.z, q4.z, c4.z, a, dz_r, cs, dq_b.x, dq_b.y);
                const U32 u3 =
                    attnres_bwd_pair(x4.w, dh4.w, q4.w, c4.w, a, dz_r, cs, dq_b.z, dq_b.w);
                s_dq4[warp][lane * 2 + 1] = dq_b;

                const uint2 x2 = s_x2[warp][s][lane];
                const uint2 q2 = __ldg(reinterpret_cast<const uint2*>(v.query_bf16 + 256) + lane);
                float4 dq_c = s_dq4[warp][64 + lane];
                const U32 u4 =
                    attnres_bwd_pair(x2.x, dh2.x, q2.x, c2.x, a, dz_r, cs, dq_c.x, dq_c.y);
                const U32 u5 =
                    attnres_bwd_pair(x2.y, dh2.y, q2.y, c2.y, a, dz_r, cs, dq_c.z, dq_c.w);
                s_dq4[warp][64 + lane] = dq_c;

                ptx::st_global_v4_u32(dvp + lane * 8, make_uint4(u0, u1, u2, u3));
                st_global_v2_u32(dvp + 256 + lane * 4, make_uint2(u4, u5));
            }
            if (row + total_warps < cfg.rows) {
                const Bf16* nsp = v.sources_bf16[0] + static_cast<Sz>(row + total_warps) * 384U;
                ptx::prefetch_global_l1(reinterpret_cast<const uint4*>(nsp) + lane);
                ptx::prefetch_global_l1(reinterpret_cast<const uint2*>(nsp + 256) + lane);
            }
        }
    }

    __syncthreads();
    const int tid_e = static_cast<int>(threadIdx.x);
    if (v.d_rms_gamma_f32_io != nullptr) {
        flush_sred4_v4(s_dg4, tid_e, v.d_rms_gamma_f32_io);
    }
    if constexpr (kNumSrc > 1) {
        if (v.d_query_f32_io != nullptr) {
            flush_sred4_v4(s_dq4, tid_e, v.d_query_f32_io);
        }
    }
    if constexpr (kHasLoopEmb) {
        if (v.d_loop_emb_f32_io != nullptr && tid_e < 96) {
            const int j0 = tid_e * 4;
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

// -----------------------------------------------------------------------------
// 5. Fused 1-Pass Stem Fuse-Add + RMSNorm Forward (W=384, GH200)
//    Eliminates stem_pre HBM round-trip (and skips writing stem_pre completely in inference!).
// -----------------------------------------------------------------------------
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

// -----------------------------------------------------------------------------
// 6. Vectorized 128-bit Hopper FP32 -> BF16 Cast (16 floats -> 2x st.global.v4.u32)
// -----------------------------------------------------------------------------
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
void set_ar_bwd_carveout_ns(int pct) noexcept {
    constexpr auto kAttr = cudaFuncAttributePreferredSharedMemoryCarveout;
    (void)cudaFuncSetAttribute(
        v72_block_attnres_rmsnorm_bwd_gh200_w384_kernel<kNumSrc, false, false>,
        kAttr,
        pct
    );
    (void)cudaFuncSetAttribute(
        v72_block_attnres_rmsnorm_bwd_gh200_w384_kernel<kNumSrc, false, true>,
        kAttr,
        pct
    );
    (void)cudaFuncSetAttribute(
        v72_block_attnres_rmsnorm_bwd_gh200_w384_kernel<kNumSrc, true, false>,
        kAttr,
        pct
    );
    (void)cudaFuncSetAttribute(
        v72_block_attnres_rmsnorm_bwd_gh200_w384_kernel<kNumSrc, true, true>,
        kAttr,
        pct
    );
}

void ensure_ar_bwd_smem_carveout_gh200() noexcept {
    static std::atomic<std::uint64_t> done_mask{0ULL};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void)cudaGetLastError();
        return;
    }
    const std::uint64_t bit = std::uint64_t{1U} << static_cast<unsigned int>(dev);
    if ((done_mask.load(std::memory_order_relaxed) & bit) == 0ULL) {
        // Right-sized Hopper SMEM carveout unlocks 8 CTAs/SM (50.0% OCC) for ns=1..4 while
        // preserving maximum L1 cache (156 / 92 / 60 / 28 KiB L1 for ns=1/2/3/4).
        set_ar_bwd_carveout_ns<1>(50);
        set_ar_bwd_carveout_ns<2>(75);
        set_ar_bwd_carveout_ns<3>(90);
        set_ar_bwd_carveout_ns<4>(100);
        done_mask.fetch_or(bit, std::memory_order_relaxed);
    }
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
}

}  // namespace

bool try_launch_v72_block_attnres_rmsnorm_fwd_gh200(
    const BlockAttnResV72Config& cfg,
    const BlockAttnResRmsNormFwdGh200Views& v,
    cudaStream_t stream
) {
    if (cfg.rows <= 0 || cfg.width <= 0 || (cfg.width % 8) != 0 || cfg.width > 512 ||
        cfg.num_sources <= 0 || cfg.num_sources > kGh200MaxSources || v.query_bf16 == nullptr ||
        v.rms_gamma_bf16 == nullptr || v.ln_out_bf16 == nullptr) {
        return false;
    }
    bool srcs_al16 = true;
    for (int s = 0; s < cfg.num_sources; ++s) {
        if (v.sources_bf16[s] == nullptr) {
            return false;
        }
        if (!ptx::al16(v.sources_bf16[s])) {
            srcs_al16 = false;
        }
    }
    if (cfg.width == 384 && srcs_al16 && ptx::al16(v.query_bf16) && ptx::al16(v.rms_gamma_bf16) &&
        ptx::al16(v.ln_out_bf16) && ptx::al16(v.ar_out_opt) && ptx::al16(v.loop_emb_opt)) {
        const unsigned int blocks = static_cast<unsigned int>((cfg.rows + kArWarps - 1) / kArWarps);
        const bool has_extras = (v.ar_out_opt != nullptr || v.loop_emb_opt != nullptr);
        switch (cfg.num_sources) {
            case 1:
                launch_ar_fwd_w384<1>(blocks, has_extras, cfg, v, stream);
                return true;
            case 2:
                launch_ar_fwd_w384<2>(blocks, has_extras, cfg, v, stream);
                return true;
            case 3:
                launch_ar_fwd_w384<3>(blocks, has_extras, cfg, v, stream);
                return true;
            case 4:
                launch_ar_fwd_w384<4>(blocks, has_extras, cfg, v, stream);
                return true;
            default:
                break;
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
            return true;
        case 2:
            if (w384) {
                v72_block_attnres_rmsnorm_fwd_gh200_kernel<2, 48>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
            } else {
                v72_block_attnres_rmsnorm_fwd_gh200_kernel<2, 64>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
            }
            return true;
        case 3:
            if (w384) {
                v72_block_attnres_rmsnorm_fwd_gh200_kernel<3, 48>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
            } else {
                v72_block_attnres_rmsnorm_fwd_gh200_kernel<3, 64>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
            }
            return true;
        case 4:
            if (w384) {
                v72_block_attnres_rmsnorm_fwd_gh200_kernel<4, 48>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
            } else {
                v72_block_attnres_rmsnorm_fwd_gh200_kernel<4, 64>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
            }
            return true;
        default:
            return false;
    }
}

bool try_launch_v72_block_attnres_bwd_bf16_gh200(
    const BlockAttnResV72Config& cfg,
    const BlockAttnResV72BwdBf16Views& v,
    const BlockAttnResBwdGh200Opts& opts,
    cudaStream_t stream
) {
    if (cfg.rows <= 0 || cfg.width <= 0 || (cfg.width % 8) != 0 || cfg.width > 512 ||
        cfg.num_sources <= 0 || cfg.num_sources > kGh200MaxSources || v.query_bf16 == nullptr ||
        v.d_out_bf16 == nullptr || v.alpha == nullptr || v.rstd == nullptr) {
        return false;
    }
    const unsigned int sm = static_cast<unsigned int>(ptx::query_cur_sm_count());
    bool all_src_al16 = true;
    for (int s = 0; s < cfg.num_sources; ++s) {
        if (v.sources_bf16[s] == nullptr || v.d_sources_bf16_io[s] == nullptr ||
            !ptx::al16(v.sources_bf16[s]) || !ptx::al16(v.d_sources_bf16_io[s])) {
            all_src_al16 = false;
            break;
        }
    }
    if (opts.last_skip_src_opt != nullptr && !ptx::al16(opts.last_skip_src_opt)) {
        all_src_al16 = false;
    }
    if (cfg.width == 384 && all_src_al16 && ptx::al16(v.query_bf16) && ptx::al16(v.d_out_bf16) &&
        (v.d_query_f32_io == nullptr || ptx::al16(v.d_query_f32_io))) {
        const unsigned int need =
            static_cast<unsigned int>((cfg.rows + kArHalfWarps - 1) / kArHalfWarps);
        const unsigned int max_b = sm * 5U;
        const unsigned int blocks = (need < max_b) ? need : max_b;
        switch (cfg.num_sources) {
            case 1:
                v72_block_attnres_bwd_bf16_gh200_w384_kernel<1>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
                return true;
            case 2:
                v72_block_attnres_bwd_bf16_gh200_w384_kernel<2>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
                return true;
            case 3:
                v72_block_attnres_bwd_bf16_gh200_w384_kernel<3>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
                return true;
            case 4:
                v72_block_attnres_bwd_bf16_gh200_w384_kernel<4>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
                return true;
            default:
                break;
        }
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
            return true;
        case 2:
            if (w384) {
                v72_block_attnres_bwd_bf16_gh200_kernel<2, 48>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
            } else {
                v72_block_attnres_bwd_bf16_gh200_kernel<2, 64>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
            }
            return true;
        case 3:
            if (w384) {
                v72_block_attnres_bwd_bf16_gh200_kernel<3, 48>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
            } else {
                v72_block_attnres_bwd_bf16_gh200_kernel<3, 64>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
            }
            return true;
        case 4:
            if (w384) {
                v72_block_attnres_bwd_bf16_gh200_kernel<4, 48>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
            } else {
                v72_block_attnres_bwd_bf16_gh200_kernel<4, 64>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
            }
            return true;
        default:
            return false;
    }
}

bool try_launch_v72_rmsnorm_bwd_gh200(
    const RmsNormV72Config& cfg,
    const RmsNormV72BwdViews& v,
    cudaStream_t stream
) {
    if (cfg.rows <= 0 || cfg.width <= 0 || (cfg.width % 8) != 0 || cfg.width > 512 ||
        v.d_y == nullptr || v.x_in == nullptr || v.gamma == nullptr || v.rstd == nullptr ||
        v.d_x_out == nullptr) {
        return false;
    }
    const unsigned int sm = static_cast<unsigned int>(ptx::query_cur_sm_count());
    if (cfg.width == 384 && ptx::al16(v.d_y) && ptx::al16(v.x_in) && ptx::al16(v.gamma) &&
        ptx::al16(v.d_x_out) && ptx::al16(v.d_gamma_f32_acc)) {
        const unsigned int need =
            static_cast<unsigned int>((cfg.rows + kArHalfWarps - 1) / kArHalfWarps);
        const unsigned int max_b = sm * 5U;
        const unsigned int blocks = (need < max_b) ? need : max_b;
        v72_rmsnorm_bwd_gh200_w384_kernel<<<blocks, kArThreads, 0U, stream>>>(cfg, v);
        return true;
    }
    const unsigned int need_blocks =
        static_cast<unsigned int>((cfg.rows + kArWarps - 1) / kArWarps);
    const unsigned int max_blocks = sm * 7U;
    const unsigned int blocks = (need_blocks < max_blocks) ? need_blocks : max_blocks;
    v72_rmsnorm_bwd_gh200_kernel<<<blocks, kArThreads, 0U, stream>>>(cfg, v);
    return true;
}

bool try_launch_v72_block_attnres_rmsnorm_bwd_gh200(
    const BlockAttnResV72Config& cfg,
    const BlockAttnResRmsNormBwdGh200Views& v,
    const BlockAttnResBwdGh200Opts& opts,
    cudaStream_t stream
) {
    if (cfg.rows <= 0 || cfg.width != 384 || cfg.num_sources <= 0 ||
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
    ensure_ar_bwd_smem_carveout_gh200();
    const bool has_le = (v.loop_emb_opt != nullptr || v.d_loop_emb_f32_io != nullptr);
    const unsigned int sm = static_cast<unsigned int>(ptx::query_cur_sm_count());
    const unsigned int need = static_cast<unsigned int>((cfg.rows + kArWarps - 1) / kArWarps);
    const unsigned int per_sm = has_le ? 7U : 8U;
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
    if (cfg.batch <= 0 || cfg.seq_len <= 0 || cfg.width != 384 || v.spatial_proj == nullptr ||
        v.role_emb == nullptr || v.gamma == nullptr || v.y_out == nullptr ||
        !ptx::al16(v.spatial_proj) || !ptx::al16(v.event_proj) || !ptx::al16(v.role_emb) ||
        !ptx::al16(v.gamma) || !ptx::al16(v.stem_pre_out_opt) || !ptx::al16(v.y_out)) {
        return false;
    }
    const int total_rows = cfg.batch * cfg.seq_len;
    const unsigned int blocks =
        static_cast<unsigned int>((total_rows + kArHalfWarps - 1) / kArHalfWarps);
    v72_stem_fuse_rmsnorm_fwd_gh200_w384_kernel<<<blocks, kArThreads, 0U, stream>>>(cfg, v);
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
    return true;
}

}  // namespace hydra3::v72::gh200
