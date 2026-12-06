#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include "ln_common.cuh"

namespace hydra3::kernels::detail {

inline bool ptr_aligned32(const void* p) noexcept {
    return p == nullptr || ((reinterpret_cast<std::uintptr_t>(p) & 31U) == 0U);
}

inline bool ptr_aligned16(const void* p) noexcept {
    return p == nullptr || ((reinterpret_cast<std::uintptr_t>(p) & 15U) == 0U);
}

inline bool ptr_aligned8(const void* p) noexcept {
    return p == nullptr || ((reinterpret_cast<std::uintptr_t>(p) & 7U) == 0U);
}

inline bool ptr_aligned_2d(const void* p, int width) noexcept {
    return (width == 512) ? ptr_aligned32(p) : ptr_aligned16(p);
}

inline bool ptr_aligned_fp8(const void* p, int width) noexcept {
    return (width == 512) ? ptr_aligned16(p) : ptr_aligned8(p);
}

inline bool attnres_stream_is_capturing(cudaStream_t stream) noexcept {
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
        cap_status != cudaStreamCaptureStatusNone;
}

inline void set_preferred_smem_carveout(const void* fn, int pct) noexcept {
    (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, pct);
}

inline void validate_attnres_sources(int num_sources, int width) {
    if (num_sources < 1 || num_sources > 5) {
        throw std::invalid_argument("Block AttnRes num_sources must be in [1, 5]");
    }
    if (width <= 0) {
        throw std::invalid_argument("Block AttnRes width must be positive");
    }
}

template <int kI, typename Ptr>
__device__ __forceinline__ Ptr pick_ptr(Ptr p0, Ptr p1, Ptr p2, Ptr p3, Ptr p4) {
    if constexpr (kI == 0) {
        return p0;
    } else if constexpr (kI == 1) {
        return p1;
    } else if constexpr (kI == 2) {
        return p2;
    } else if constexpr (kI == 3) {
        return p3;
    } else {
        return p4;
    }
}

template <int kI, int kN, typename Fn>
__device__ __forceinline__ void unroll_k(Fn&& fn) {
    if constexpr (kI < kN) {
        fn(std::integral_constant<int, kI>{});
        unroll_k<kI + 1, kN>(fn);
    }
}

struct Bf16x16 {
    Bf16x8 lo;
    Bf16x8 hi;
};

__device__ __forceinline__ Bf16x8 unpack_bf16x8(uint4 raw) {
    Bf16x8 out;
    out.v0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
    out.v1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
    out.v2 = *reinterpret_cast<const __nv_bfloat162*>(&raw.z);
    out.v3 = *reinterpret_cast<const __nv_bfloat162*>(&raw.w);
    return out;
}

__device__ __forceinline__ uint4 pack_bf16x8(const Bf16x8& v) {
    return make_uint4(
        *reinterpret_cast<const std::uint32_t*>(&v.v0),
        *reinterpret_cast<const std::uint32_t*>(&v.v1),
        *reinterpret_cast<const std::uint32_t*>(&v.v2),
        *reinterpret_cast<const std::uint32_t*>(&v.v3)
    );
}

__device__ __forceinline__ Bf16x8 load_bf16x8_stream(const __nv_bfloat16* ptr) {
    return unpack_bf16x8(__ldcs(reinterpret_cast<const uint4*>(ptr)));
}

__device__ __forceinline__ void store_bf16x8_stream_raw(__nv_bfloat16* ptr, const Bf16x8& v) {
    __stcs(reinterpret_cast<uint4*>(ptr), pack_bf16x8(v));
}

__device__ __forceinline__ void store_bf16x8_stream(
    __nv_bfloat16* ptr,
    float f0,
    float f1,
    float f2,
    float f3,
    float f4,
    float f5,
    float f6,
    float f7
) {
    Bf16x8 v;
    v.v0 = __floats2bfloat162_rn(f0, f1);
    v.v1 = __floats2bfloat162_rn(f2, f3);
    v.v2 = __floats2bfloat162_rn(f4, f5);
    v.v3 = __floats2bfloat162_rn(f6, f7);
    store_bf16x8_stream_raw(ptr, v);
}

// 32-byte (256-bit) global load/store helpers. Callers MUST guarantee 32-byte
// alignment of `ptr` (e.g., 2D `[rows, 512]` buffers with `col = lane * 16`).
__device__ __forceinline__ Bf16x16 load_bf16x16_evict_last(const __nv_bfloat16* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    std::uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
    asm volatile("ld.global.L2::evict_last.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3), "=r"(r4), "=r"(r5), "=r"(r6), "=r"(r7)
                 : "l"(ptr));
    return Bf16x16{
        unpack_bf16x8(make_uint4(r0, r1, r2, r3)),
        unpack_bf16x8(make_uint4(r4, r5, r6, r7))
    };
#else
    return Bf16x16{load_bf16x8(ptr), load_bf16x8(ptr + 8)};
#endif
}

__device__ __forceinline__ Bf16x16 load_bf16x16_stream(const __nv_bfloat16* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    std::uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
    asm volatile("ld.global.L1::no_allocate.L2::evict_first.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3), "=r"(r4), "=r"(r5), "=r"(r6), "=r"(r7)
                 : "l"(ptr));
    return Bf16x16{
        unpack_bf16x8(make_uint4(r0, r1, r2, r3)),
        unpack_bf16x8(make_uint4(r4, r5, r6, r7))
    };
#else
    return Bf16x16{load_bf16x8_stream(ptr), load_bf16x8_stream(ptr + 8)};
#endif
}

__device__ __forceinline__ void store_bf16x16_stream(__nv_bfloat16* ptr, const Bf16x16& v) {
    const uint4 lo = pack_bf16x8(v.lo);
    const uint4 hi = pack_bf16x8(v.hi);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile("st.global.L1::no_allocate.L2::evict_first.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                 :
                 : "l"(ptr),
                   "r"(lo.x),
                   "r"(lo.y),
                   "r"(lo.z),
                   "r"(lo.w),
                   "r"(hi.x),
                   "r"(hi.y),
                   "r"(hi.z),
                   "r"(hi.w)
                 : "memory");
#else
    __stcs(reinterpret_cast<uint4*>(ptr), lo);
    __stcs(reinterpret_cast<uint4*>(ptr + 8), hi);
#endif
}

__device__ __forceinline__ void store_bf16x16_evict_last(__nv_bfloat16* ptr, const Bf16x16& v) {
    const uint4 lo = pack_bf16x8(v.lo);
    const uint4 hi = pack_bf16x8(v.hi);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile("st.global.L2::evict_last.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                 :
                 : "l"(ptr),
                   "r"(lo.x),
                   "r"(lo.y),
                   "r"(lo.z),
                   "r"(lo.w),
                   "r"(hi.x),
                   "r"(hi.y),
                   "r"(hi.z),
                   "r"(hi.w)
                 : "memory");
#else
    *reinterpret_cast<uint4*>(ptr) = lo;
    *reinterpret_cast<uint4*>(ptr + 8) = hi;
#endif
}

__device__ __forceinline__ void store_fp8x16_evict_last(std::uint8_t* dst, uint2 lo, uint2 hi) {
    __stwb(reinterpret_cast<uint4*>(dst), make_uint4(lo.x, lo.y, hi.x, hi.y));
}

__device__ __forceinline__ uint2 pack_fp8x8_e4m3(
    float inv_scale,
    float a0,
    float a1,
    float a2,
    float a3,
    float a4,
    float a5,
    float a6,
    float a7
) {
    const __nv_fp8x2_e4m3 p0(make_float2(a0 * inv_scale, a1 * inv_scale));
    const __nv_fp8x2_e4m3 p1(make_float2(a2 * inv_scale, a3 * inv_scale));
    const __nv_fp8x2_e4m3 p2(make_float2(a4 * inv_scale, a5 * inv_scale));
    const __nv_fp8x2_e4m3 p3(make_float2(a6 * inv_scale, a7 * inv_scale));
    return make_uint2(
        static_cast<std::uint32_t>(p0.__x) | (static_cast<std::uint32_t>(p1.__x) << 16U),
        static_cast<std::uint32_t>(p2.__x) | (static_cast<std::uint32_t>(p3.__x) << 16U)
    );
}

__device__ __forceinline__ uint2 pack_fp8x8_e5m2(
    float inv_scale,
    float a0,
    float a1,
    float a2,
    float a3,
    float a4,
    float a5,
    float a6,
    float a7
) {
    const __nv_fp8x2_e5m2 p0(make_float2(a0 * inv_scale, a1 * inv_scale));
    const __nv_fp8x2_e5m2 p1(make_float2(a2 * inv_scale, a3 * inv_scale));
    const __nv_fp8x2_e5m2 p2(make_float2(a4 * inv_scale, a5 * inv_scale));
    const __nv_fp8x2_e5m2 p3(make_float2(a6 * inv_scale, a7 * inv_scale));
    return make_uint2(
        static_cast<std::uint32_t>(p0.__x) | (static_cast<std::uint32_t>(p1.__x) << 16U),
        static_cast<std::uint32_t>(p2.__x) | (static_cast<std::uint32_t>(p3.__x) << 16U)
    );
}

__device__ __forceinline__ void store_fp8x8_stream(std::uint8_t* dst, uint2 packed) {
    __stcs(reinterpret_cast<uint2*>(dst), packed);
}

__device__ __forceinline__ void store_fp8x16_stream(std::uint8_t* dst, uint2 lo, uint2 hi) {
    __stcs(reinterpret_cast<uint4*>(dst), make_uint4(lo.x, lo.y, hi.x, hi.y));
}

__device__ __forceinline__ float dot8(const Bf16x8& a, const Bf16x8& b) {
    const float2 a0 = __bfloat1622float2(a.v0), b0 = __bfloat1622float2(b.v0);
    const float2 a1 = __bfloat1622float2(a.v1), b1 = __bfloat1622float2(b.v1);
    const float2 a2 = __bfloat1622float2(a.v2), b2 = __bfloat1622float2(b.v2);
    const float2 a3 = __bfloat1622float2(a.v3), b3 = __bfloat1622float2(b.v3);
    return a0.x * b0.x + a0.y * b0.y + a1.x * b1.x + a1.y * b1.y + a2.x * b2.x + a2.y * b2.y +
        a3.x * b3.x + a3.y * b3.y;
}

__device__ __forceinline__ void bf16x8_to_f8(
    const Bf16x8& v,
    float& r0,
    float& r1,
    float& r2,
    float& r3,
    float& r4,
    float& r5,
    float& r6,
    float& r7
) {
    const float2 f0 = __bfloat1622float2(v.v0);
    const float2 f1 = __bfloat1622float2(v.v1);
    const float2 f2 = __bfloat1622float2(v.v2);
    const float2 f3 = __bfloat1622float2(v.v3);
    r0 = f0.x;
    r1 = f0.y;
    r2 = f1.x;
    r3 = f1.y;
    r4 = f2.x;
    r5 = f2.y;
    r6 = f3.x;
    r7 = f3.y;
}

__device__ __forceinline__ void fma8_from_bf16(
    const Bf16x8& v,
    float a,
    float& r0,
    float& r1,
    float& r2,
    float& r3,
    float& r4,
    float& r5,
    float& r6,
    float& r7
) {
    const float2 f0 = __bfloat1622float2(v.v0);
    const float2 f1 = __bfloat1622float2(v.v1);
    const float2 f2 = __bfloat1622float2(v.v2);
    const float2 f3 = __bfloat1622float2(v.v3);
    r0 = fmaf(a, f0.x, r0);
    r1 = fmaf(a, f0.y, r1);
    r2 = fmaf(a, f1.x, r2);
    r3 = fmaf(a, f1.y, r3);
    r4 = fmaf(a, f2.x, r4);
    r5 = fmaf(a, f2.y, r5);
    r6 = fmaf(a, f3.x, r6);
    r7 = fmaf(a, f3.y, r7);
}

__device__ __forceinline__ Bf16x8 round_f8_to_bf16x8(
    float& r0,
    float& r1,
    float& r2,
    float& r3,
    float& r4,
    float& r5,
    float& r6,
    float& r7
) {
    Bf16x8 b;
    b.v0 = __floats2bfloat162_rn(r0, r1);
    b.v1 = __floats2bfloat162_rn(r2, r3);
    b.v2 = __floats2bfloat162_rn(r4, r5);
    b.v3 = __floats2bfloat162_rn(r6, r7);
    bf16x8_to_f8(b, r0, r1, r2, r3, r4, r5, r6, r7);
    return b;
}

__device__ __forceinline__ void round_bf16_8(
    float& r0,
    float& r1,
    float& r2,
    float& r3,
    float& r4,
    float& r5,
    float& r6,
    float& r7,
    __nv_bfloat16* opt_out
) {
    const Bf16x8 b = round_f8_to_bf16x8(r0, r1, r2, r3, r4, r5, r6, r7);
    if (opt_out != nullptr) {
        store_bf16x8_stream_raw(opt_out, b);
    }
}

__device__ __forceinline__ void compute_ln_8(
    float x0,
    float x1,
    float x2,
    float x3,
    float x4,
    float x5,
    float x6,
    float x7,
    const Bf16x8& gm,
    const Bf16x8& bt,
    float m,
    float rs,
    float& y0,
    float& y1,
    float& y2,
    float& y3,
    float& y4,
    float& y5,
    float& y6,
    float& y7
) {
    const float2 gm0 = __bfloat1622float2(gm.v0), bt0 = __bfloat1622float2(bt.v0);
    const float2 gm1 = __bfloat1622float2(gm.v1), bt1 = __bfloat1622float2(bt.v1);
    const float2 gm2 = __bfloat1622float2(gm.v2), bt2 = __bfloat1622float2(bt.v2);
    const float2 gm3 = __bfloat1622float2(gm.v3), bt3 = __bfloat1622float2(bt.v3);
    y0 = fmaf((x0 - m) * rs, gm0.x, bt0.x);
    y1 = fmaf((x1 - m) * rs, gm0.y, bt0.y);
    y2 = fmaf((x2 - m) * rs, gm1.x, bt1.x);
    y3 = fmaf((x3 - m) * rs, gm1.y, bt1.y);
    y4 = fmaf((x4 - m) * rs, gm2.x, bt2.x);
    y5 = fmaf((x5 - m) * rs, gm2.y, bt2.y);
    y6 = fmaf((x6 - m) * rs, gm3.x, bt3.x);
    y7 = fmaf((x7 - m) * rs, gm3.y, bt3.y);
}

__device__ __forceinline__ float max_abs8(
    float y0,
    float y1,
    float y2,
    float y3,
    float y4,
    float y5,
    float y6,
    float y7
) {
    const float m0 = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
    const float m1 = fmaxf(fmaxf(fabsf(y4), fabsf(y5)), fmaxf(fabsf(y6), fabsf(y7)));
    return fmaxf(m0, m1);
}

template <bool kFp8Out>
__device__ __forceinline__ void emit_ln_8_vecs(
    float x0,
    float x1,
    float x2,
    float x3,
    float x4,
    float x5,
    float x6,
    float x7,
    const Bf16x8& gm,
    const Bf16x8& bt,
    float m,
    float rs,
    __nv_bfloat16* bf16_dst,
    std::uint8_t* fp8_dst,
    float inv_scale,
    float& local_max
) {
    float y0, y1, y2, y3, y4, y5, y6, y7;
    compute_ln_8(x0, x1, x2, x3, x4, x5, x6, x7, gm, bt, m, rs, y0, y1, y2, y3, y4, y5, y6, y7);
    if constexpr (kFp8Out) {
        store_fp8x8_stream(fp8_dst, pack_fp8x8_e4m3(inv_scale, y0, y1, y2, y3, y4, y5, y6, y7));
        local_max = fmaxf(local_max, max_abs8(y0, y1, y2, y3, y4, y5, y6, y7));
    } else {
        store_bf16x8_stream(bf16_dst, y0, y1, y2, y3, y4, y5, y6, y7);
    }
}

template <bool kFp8Out, bool kCacheFp8 = false>
__device__ __forceinline__ void emit_ln_16_vecs(
    float x0,
    float x1,
    float x2,
    float x3,
    float x4,
    float x5,
    float x6,
    float x7,
    float x8,
    float x9,
    float x10,
    float x11,
    float x12,
    float x13,
    float x14,
    float x15,
    const Bf16x8& gm_lo,
    const Bf16x8& bt_lo,
    const Bf16x8& gm_hi,
    const Bf16x8& bt_hi,
    float m,
    float rs,
    __nv_bfloat16* bf16_dst,
    std::uint8_t* fp8_dst,
    float inv_scale,
    float& local_max
) {
    float y0, y1, y2, y3, y4, y5, y6, y7;
    compute_ln_8(
        x0,
        x1,
        x2,
        x3,
        x4,
        x5,
        x6,
        x7,
        gm_lo,
        bt_lo,
        m,
        rs,
        y0,
        y1,
        y2,
        y3,
        y4,
        y5,
        y6,
        y7
    );
    if constexpr (kFp8Out) {
        const uint2 p_lo = pack_fp8x8_e4m3(inv_scale, y0, y1, y2, y3, y4, y5, y6, y7);
        local_max = fmaxf(local_max, max_abs8(y0, y1, y2, y3, y4, y5, y6, y7));
        compute_ln_8(
            x8,
            x9,
            x10,
            x11,
            x12,
            x13,
            x14,
            x15,
            gm_hi,
            bt_hi,
            m,
            rs,
            y0,
            y1,
            y2,
            y3,
            y4,
            y5,
            y6,
            y7
        );
        const uint2 p_hi = pack_fp8x8_e4m3(inv_scale, y0, y1, y2, y3, y4, y5, y6, y7);
        local_max = fmaxf(local_max, max_abs8(y0, y1, y2, y3, y4, y5, y6, y7));
        if constexpr (kCacheFp8) {
            store_fp8x16_evict_last(fp8_dst, p_lo, p_hi);
        } else {
            store_fp8x16_stream(fp8_dst, p_lo, p_hi);
        }
    } else {
        Bf16x16 out;
        out.lo.v0 = __floats2bfloat162_rn(y0, y1);
        out.lo.v1 = __floats2bfloat162_rn(y2, y3);
        out.lo.v2 = __floats2bfloat162_rn(y4, y5);
        out.lo.v3 = __floats2bfloat162_rn(y6, y7);
        compute_ln_8(
            x8,
            x9,
            x10,
            x11,
            x12,
            x13,
            x14,
            x15,
            gm_hi,
            bt_hi,
            m,
            rs,
            y0,
            y1,
            y2,
            y3,
            y4,
            y5,
            y6,
            y7
        );
        out.hi.v0 = __floats2bfloat162_rn(y0, y1);
        out.hi.v1 = __floats2bfloat162_rn(y2, y3);
        out.hi.v2 = __floats2bfloat162_rn(y4, y5);
        out.hi.v3 = __floats2bfloat162_rn(y6, y7);
        store_bf16x16_stream(bf16_dst, out);
    }
}

template <std::size_t kSmemWords>
__device__ __forceinline__ void store_smem_bf16x8(
    std::uint32_t (&arr)[kSmemWords][32U],
    int base_w,
    int lane,
    const Bf16x8& v
) {
    arr[base_w + 0][lane] = *reinterpret_cast<const std::uint32_t*>(&v.v0);
    arr[base_w + 1][lane] = *reinterpret_cast<const std::uint32_t*>(&v.v1);
    arr[base_w + 2][lane] = *reinterpret_cast<const std::uint32_t*>(&v.v2);
    arr[base_w + 3][lane] = *reinterpret_cast<const std::uint32_t*>(&v.v3);
}

template <std::size_t kSmemWords>
__device__ __forceinline__ __nv_bfloat162
load_smem_bf16x2(const std::uint32_t (&arr)[kSmemWords][32U], int w, int lane) {
    const std::uint32_t raw = arr[w][lane];
    return *reinterpret_cast<const __nv_bfloat162*>(&raw);
}

template <std::size_t kSmemWords>
__device__ __forceinline__ Bf16x8
load_smem_bf16x8(const std::uint32_t (&arr)[kSmemWords][32U], int base_w, int lane) {
    const std::uint32_t w0 = arr[base_w + 0][lane];
    const std::uint32_t w1 = arr[base_w + 1][lane];
    const std::uint32_t w2 = arr[base_w + 2][lane];
    const std::uint32_t w3 = arr[base_w + 3][lane];
    Bf16x8 out{};
    out.v0 = *reinterpret_cast<const __nv_bfloat162*>(&w0);
    out.v1 = *reinterpret_cast<const __nv_bfloat162*>(&w1);
    out.v2 = *reinterpret_cast<const __nv_bfloat162*>(&w2);
    out.v3 = *reinterpret_cast<const __nv_bfloat162*>(&w3);
    return out;
}

template <int kWidth>
using LaneBf16Vec = std::conditional_t<kWidth == 512, Bf16x16, Bf16x8>;

template <int kWidth>
__device__ __forceinline__ LaneBf16Vec<kWidth> load_lane_evict_last(const __nv_bfloat16* ptr) {
    if constexpr (kWidth == 512) {
        return load_bf16x16_evict_last(ptr);
    } else {
        return load_bf16x8(ptr);
    }
}

template <int kWidth>
__device__ __forceinline__ LaneBf16Vec<kWidth> load_lane_stream(const __nv_bfloat16* ptr) {
    if constexpr (kWidth == 512) {
        return load_bf16x16_stream(ptr);
    } else {
        return load_bf16x8_stream(ptr);
    }
}

template <int kWidth>
__device__ __forceinline__ void store_lane_evict_last(
    __nv_bfloat16* ptr,
    const LaneBf16Vec<kWidth>& v
) {
    if constexpr (kWidth == 512) {
        store_bf16x16_evict_last(ptr, v);
    } else {
        store_bf16x8_raw(ptr, v.v0, v.v1, v.v2, v.v3);
    }
}

template <int kWidth>
__device__ __forceinline__ void store_lane_stream(
    __nv_bfloat16* ptr,
    const LaneBf16Vec<kWidth>& v
) {
    if constexpr (kWidth == 512) {
        store_bf16x16_stream(ptr, v);
    } else {
        store_bf16x8_stream_raw(ptr, v);
    }
}

template <int kWidth, std::size_t kSmemWords>
__device__ __forceinline__ void score_lane_vec(
    const LaneBf16Vec<kWidth>& v,
    const std::uint32_t (&s_q)[kSmemWords][32U],
    int lane,
    float& sq_sum,
    float& qdot
) {
    if constexpr (kWidth == 512) {
        sq_sum = dot8(v.lo, v.lo) + dot8(v.hi, v.hi);
        qdot =
            dot8(load_smem_bf16x8(s_q, 0, lane), v.lo) + dot8(load_smem_bf16x8(s_q, 4, lane), v.hi);
    } else {
        sq_sum = dot8(v, v);
        qdot = dot8(load_smem_bf16x8(s_q, 0, lane), v);
    }
}

template <int kWidth>
__device__ __forceinline__ void fma_lane_vec(
    const LaneBf16Vec<kWidth>& v,
    float ak,
    float& r0,
    float& r1,
    float& r2,
    float& r3,
    float& r4,
    float& r5,
    float& r6,
    float& r7,
    [[maybe_unused]] float& r8,
    [[maybe_unused]] float& r9,
    [[maybe_unused]] float& r10,
    [[maybe_unused]] float& r11,
    [[maybe_unused]] float& r12,
    [[maybe_unused]] float& r13,
    [[maybe_unused]] float& r14,
    [[maybe_unused]] float& r15
) {
    if constexpr (kWidth == 512) {
        fma8_from_bf16(v.lo, ak, r0, r1, r2, r3, r4, r5, r6, r7);
        fma8_from_bf16(v.hi, ak, r8, r9, r10, r11, r12, r13, r14, r15);
    } else {
        fma8_from_bf16(v, ak, r0, r1, r2, r3, r4, r5, r6, r7);
    }
}

template <int kWidth>
__device__ __forceinline__ void round_bf16_lane(
    float& r0,
    float& r1,
    float& r2,
    float& r3,
    float& r4,
    float& r5,
    float& r6,
    float& r7,
    [[maybe_unused]] float& r8,
    [[maybe_unused]] float& r9,
    [[maybe_unused]] float& r10,
    [[maybe_unused]] float& r11,
    [[maybe_unused]] float& r12,
    [[maybe_unused]] float& r13,
    [[maybe_unused]] float& r14,
    [[maybe_unused]] float& r15,
    __nv_bfloat16* opt_out
) {
    if constexpr (kWidth == 512) {
        Bf16x16 b;
        b.lo = round_f8_to_bf16x8(r0, r1, r2, r3, r4, r5, r6, r7);
        b.hi = round_f8_to_bf16x8(r8, r9, r10, r11, r12, r13, r14, r15);
        if (opt_out != nullptr) {
            store_bf16x16_stream(opt_out, b);
        }
    } else {
        round_bf16_8(r0, r1, r2, r3, r4, r5, r6, r7, opt_out);
    }
}

template <typename T>
__device__ __forceinline__ float load_elem_f32(T v) {
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        return __bfloat162float(v);
    } else {
        return v;
    }
}

template <typename T>
__device__ __forceinline__ T store_elem_t(float v) {
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        return __float2bfloat16(v);
    } else {
        return v;
    }
}

bool try_launch_g1_attn_gate_fwd_bf16_wide(
    const __nv_bfloat16* attn_o_pre,
    const __nv_bfloat16* x_in,
    const __nv_bfloat16* w_gate,
    const __nv_bfloat16* b_gate,
    __nv_bfloat16* attn_o_out,
    float* gate_probs_out,
    std::uint8_t* attn_o_fp8_out,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    int rows,
    int width,
    int heads,
    cudaStream_t stream
);

bool try_launch_g1_attn_gate_bwd_bf16_wide(
    const __nv_bfloat16* d_y,
    const __nv_bfloat16* attn_o_pre,
    const float* gate_probs,
    __nv_bfloat16* d_attn_o_pre_out,
    float* d_z_out,
    float* d_b_gate_f32,
    int rows,
    int width,
    int heads,
    cudaStream_t stream
);

bool try_launch_g1_gate_proj_dx_bf16_wide(
    const float* d_z,
    const __nv_bfloat16* w_gate,
    __nv_bfloat16* d_x_in_inout,
    int rows,
    int width,
    int heads,
    cudaStream_t stream
);

bool try_launch_g1_gate_proj_dw_bf16_wide(
    const float* d_z,
    const __nv_bfloat16* x_in,
    float* d_w_gate_f32,
    int rows,
    int width,
    int heads,
    cudaStream_t stream
);

bool try_launch_accum_block_delta_bf16_wide(
    const __nv_bfloat16* partial_in,
    const __nv_bfloat16* x_in,
    const __nv_bfloat16* x_mid,
    const __nv_bfloat16* ff2_out,
    const __nv_bfloat16* ff2_bias,
    __nv_bfloat16* partial_out,
    int rows,
    int width,
    cudaStream_t stream
);

bool try_launch_bf16_add_inplace_vec8(
    __nv_bfloat16* dst_inout,
    const __nv_bfloat16* src,
    std::size_t numel,
    cudaStream_t stream
);

}  // namespace hydra3::kernels::detail
