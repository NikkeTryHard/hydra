#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "v71/arch/h100/detail/h100_ptx.cuh"

namespace hydra3::v71::kernels::h100_vec {

inline constexpr unsigned int kVecFullMask = 0xFFFFFFFFU;
inline constexpr float kInvSqrt2 = 0.70710678118654752440F;
inline constexpr float kInvSqrt2Pi = 0.39894228040143267794F;

__host__ __device__ __forceinline__ bool is_al(const void* p, std::uintptr_t mask) noexcept {
    return (p == nullptr) || ((reinterpret_cast<std::uintptr_t>(p) & mask) == 0U);
}

__device__ __forceinline__ uint4 ld_global_cs_u4(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint4 r;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(ptr));
    return r;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint2 ld_global_cs_u2(const uint2* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint2 r;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];\n" : "=r"(r.x), "=r"(r.y) : "l"(ptr));
    return r;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ float4 ld_global_cs_f4(const float4* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    float4 r;
    asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                 : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
                 : "l"(ptr));
    return r;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ void st_global_cs_f4(float4* ptr, float4 val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(ptr),
                 "f"(val.x),
                 "f"(val.y),
                 "f"(val.z),
                 "f"(val.w)
                 : "memory");
#else
    *ptr = val;
#endif
}

__device__ __forceinline__ void st_global_cs_u2(uint2* ptr, uint2 val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};\n" ::"l"(ptr), "r"(val.x), "r"(val.y)
                 : "memory");
#else
    *ptr = val;
#endif
}

__device__ __forceinline__ float2 u2f2(unsigned int a) {
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a));
}

__device__ __forceinline__ unsigned int f2u(float a, float b) {
    const __nv_bfloat162 v = __float22bfloat162_rn(make_float2(a, b));
    return *reinterpret_cast<const unsigned int*>(&v);
}

__device__ __forceinline__ void unpack_u4_f4x2(uint4 u, float4& v0, float4& v1) {
    const float2 a = u2f2(u.x);
    const float2 b = u2f2(u.y);
    const float2 c = u2f2(u.z);
    const float2 d = u2f2(u.w);
    v0 = make_float4(a.x, a.y, b.x, b.y);
    v1 = make_float4(c.x, c.y, d.x, d.y);
}

__device__ __forceinline__ float4 unpack_u2_f4(uint2 u) {
    const float2 a = u2f2(u.x);
    const float2 b = u2f2(u.y);
    return make_float4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ uint4 pack_f4x2_u4(float4 v0, float4 v1) {
    return make_uint4(f2u(v0.x, v0.y), f2u(v0.z, v0.w), f2u(v1.x, v1.y), f2u(v1.z, v1.w));
}

__device__ __forceinline__ float4 f4_mul(float4 a, float4 b) {
    return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
}

template <int kStart>
__device__ __forceinline__ float shfl_sum(float val) {
#pragma unroll
    for (int d = kStart; d > 0; d >>= 1) {
        val += __shfl_xor_sync(kVecFullMask, val, d);
    }
    return val;
}

__device__ __forceinline__ float warp_max_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(kVecFullMask, v, off));
    }
    return v;
}

__device__ __forceinline__ double warp_sum_f64(double v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kVecFullMask, v, off);
    }
    return v;
}

__device__ __forceinline__ std::uint32_t warp_sum_u32(std::uint32_t v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kVecFullMask, v, off);
    }
    return v;
}

__device__ __forceinline__ void atomic_add_nz(float* dst, float val) {
    if (val != 0.0F) {
        atomicAdd(dst, val);
    }
}

__device__ __forceinline__ void red_v4_nz(
    float* dst,
    bool al16,
    float a,
    float b,
    float c,
    float d
) {
    if (a == 0.0F && b == 0.0F && c == 0.0F && d == 0.0F) {
        return;
    }
    if (al16) {
        h100_ptx::red_global_add_v4_f32(dst, a, b, c, d);
    } else {
        atomic_add_nz(dst + 0, a);
        atomic_add_nz(dst + 1, b);
        atomic_add_nz(dst + 2, c);
        atomic_add_nz(dst + 3, d);
    }
}

__device__ __forceinline__ void red_v4_nz(float* dst, float4 v) {
    if (v.x != 0.0F || v.y != 0.0F || v.z != 0.0F || v.w != 0.0F) {
        h100_ptx::red_global_add_v4_f32(dst, v.x, v.y, v.z, v.w);
    }
}

// A&S 7.1.26 erfc(|x|/sqrt(2))/2 sharing e = __expf(-0.5*x*x) with GELU pdf (err <= 1.5e-7).
__device__ __forceinline__ float erfc_half_tail(float ax, float e) {
    const float t = __frcp_rn(fmaf(0.3275911F * kInvSqrt2, ax, 1.0F));
    const float p = fmaf(
        fmaf(fmaf(fmaf(1.061405429F, t, -1.453152027F), t, 1.421413741F), t, -0.284496736F),
        t,
        0.254829592F
    );
    return p * (0.5F * t * e);
}

__device__ __forceinline__ float gelu_f_h100(float x) {
    const float tail = erfc_half_tail(fabsf(x), __expf(-0.5F * x * x));
    return x * ((x >= 0.0F) ? (1.0F - tail) : tail);
}

__device__ __forceinline__ float gelu_b_h100(float x, float dy) {
    const float e = __expf(-0.5F * x * x);
    const float tail = erfc_half_tail(fabsf(x), e);
    const float cdf = (x >= 0.0F) ? (1.0F - tail) : tail;
    return dy * fmaf(x, kInvSqrt2Pi * e, cdf);
}

}  // namespace hydra3::v71::kernels::h100_vec
