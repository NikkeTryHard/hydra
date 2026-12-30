#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "detail/v71_vec4_common.cuh"
#include "v71/arch/h100/detail/h100_ptx.cuh"
#include "v71/arch/h100/detail/h100_vec_helpers.cuh"

namespace hydra3::v71::kernels::h100_attnres {

using namespace detail;
using Bf16 = __nv_bfloat16;
using Sz = std::size_t;
using h100_vec::f4_mul;
using h100_vec::is_al;

inline constexpr int kFastWidth = 512;
inline constexpr int kMaxSources = 32;

// Hopper 8-CTA/SM occupancy bounds for both fwd and bwd (<=64 regs, <=17.0 KiB SMEM -> 50% occ).
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
inline constexpr int kH100ArFwdMinBlocks = 8;
inline constexpr int kH100ArBwdMinBlocks = 8;
#else
inline constexpr int kH100ArFwdMinBlocks = 6;
inline constexpr int kH100ArBwdMinBlocks = 6;
#endif

struct U4x2 {
    uint4 v[2];
};

[[nodiscard]] constexpr __host__ __device__ Sz uz(int x) noexcept {
    return static_cast<Sz>(static_cast<std::uint32_t>(x));
}

template <typename T>
__device__ __forceinline__ T* row_ptr(T* p, Sz off) {
    return (p != nullptr) ? (p + off) : nullptr;
}

__device__ __forceinline__ Sz bank_off(int k, int r, int rows, int w) {
    return (uz(k) * uz(rows) + uz(r)) * uz(w);
}

__device__ __forceinline__ float2 unpack_bf2(unsigned int u) {
    return make_float2(__uint_as_float(u << 16U), __uint_as_float(u & 0xFFFF0000U));
}

__device__ __forceinline__ void pin_f4(float4& v) {
    asm volatile("" : "+f"(v.x), "+f"(v.y), "+f"(v.z), "+f"(v.w));
}

__device__ __forceinline__ float4 unpack_u2_f4(unsigned int lo, unsigned int hi) {
    const float2 a = unpack_bf2(lo);
    const float2 b = unpack_bf2(hi);
    return make_float4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ void unpack_u4_to_f4x2(uint4 u, float4& v0, float4& v1) {
    v0 = unpack_u2_f4(u.x, u.y);
    v1 = unpack_u2_f4(u.z, u.w);
}

template <int kElemOff = 0>
__device__ __forceinline__ float4 ld_ldg_ca_f4(const float4* ptr) {
    float4 v;
    if constexpr (kElemOff == 0) {
        asm volatile("ld.global.ca.v4.f32 {%0,%1,%2,%3}, [%4];"
                     : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                     : "l"(ptr));
    } else {
        asm volatile("ld.global.ca.v4.f32 {%0,%1,%2,%3}, [%4 + %5];"
                     : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                     : "l"(ptr), "n"(kElemOff * 16));
    }
    return v;
}

__device__ __forceinline__ float4 ld_ldg_f4_nocse(const float* base, int i4, int w4) {
    if (base != nullptr && i4 < w4) {
        return ld_ldg_ca_f4<0>(reinterpret_cast<const float4*>(base) + i4);
    }
    return f4_zero();
}

template <bool kWidth512 = false>
__device__ __forceinline__ U4x2 ld_u4_cs(const void* ptr, int lane, int w8) {
    const auto* const p = reinterpret_cast<const uint4*>(ptr);
    U4x2 out;
    if constexpr (kWidth512) {
        (void)w8;
        const uint4* const pl = p + lane;
        asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
            : "=r"(out.v[0].x), "=r"(out.v[0].y), "=r"(out.v[0].z), "=r"(out.v[0].w)
            : "l"(pl));
        asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
            : "=r"(out.v[1].x), "=r"(out.v[1].y), "=r"(out.v[1].z), "=r"(out.v[1].w)
            : "l"(pl + 32));
    } else {
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int i8 = lane + g * 32;
            const bool ok = (i8 < w8);
            out.v[g] = {0U, 0U, 0U, 0U};
            asm("{\n\t.reg .pred p;\n\tsetp.ne.s32 p, %5, 0;\n\t"
                "@p ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n\t}"
                : "+r"(out.v[g].x), "+r"(out.v[g].y), "+r"(out.v[g].z), "+r"(out.v[g].w)
                : "l"(ok ? (p + i8) : p), "r"(ok ? 1 : 0));
        }
    }
    return out;
}

// L1-bypassing (.cg) 256B L2-prefetched vector load: keeps L1 free for queries & post_gamma
// while preserving L2 residency for v_bank[src_k].
template <bool kWidth512 = false>
__device__ __forceinline__ U4x2 ld_u4_cg_l2_256b(const void* ptr, int lane, int w8) {
    const auto* const p = reinterpret_cast<const uint4*>(ptr);
    U4x2 out;
    if constexpr (kWidth512) {
        (void)w8;
        const uint4* const pl = p + lane;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        asm("ld.global.cg.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
            : "=r"(out.v[0].x), "=r"(out.v[0].y), "=r"(out.v[0].z), "=r"(out.v[0].w)
            : "l"(pl));
        asm("ld.global.cg.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
            : "=r"(out.v[1].x), "=r"(out.v[1].y), "=r"(out.v[1].z), "=r"(out.v[1].w)
            : "l"(pl + 32));
#else
        out.v[0] = pl[0];
        out.v[1] = pl[32];
#endif
    } else {
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int i8 = lane + g * 32;
            const bool ok = (i8 < w8);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
            out.v[g] = {0U, 0U, 0U, 0U};
            asm("{\n\t.reg .pred p;\n\tsetp.ne.s32 p, %5, 0;\n\t"
                "@p ld.global.cg.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];\n\t}"
                : "+r"(out.v[g].x), "+r"(out.v[g].y), "+r"(out.v[g].z), "+r"(out.v[g].w)
                : "l"(ok ? (p + i8) : p), "r"(ok ? 1 : 0));
#else
            out.v[g] = ok ? p[i8] : make_uint4(0U, 0U, 0U, 0U);
#endif
        }
    }
    return out;
}

template <bool kWidth512 = false>
__device__ __forceinline__ void ld_bf16_f4(const void* ptr, int ln, int w8, bool cs, float4 d[4]) {
    const U4x2 r = cs ? ld_u4_cs<kWidth512>(ptr, ln, w8) : ld_u4_cg_l2_256b<kWidth512>(ptr, ln, w8);
    unpack_u4_to_f4x2(r.v[0], d[0], d[1]);
    unpack_u4_to_f4x2(r.v[1], d[2], d[3]);
}

__device__ __forceinline__ float4 ld_ldg_g4(const float* base, int i4, int w4) {
    return (base != nullptr && i4 < w4) ? __ldg(reinterpret_cast<const float4*>(base) + i4)
                                        : make_float4(1.0F, 1.0F, 1.0F, 1.0F);
}

__device__ __forceinline__ void cp_async_slice_h100(
    uint4* smem_warp_buf,
    const Bf16* row_bf16,
    int lane,
    int w8,
    bool evict_first
) {
    const auto* p = reinterpret_cast<const uint4*>(row_bf16);
    if (evict_first) {
        const std::uint64_t ev_pol = h100_ptx::make_evict_first_policy();
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int i8 = lane + g * 32;
            const bool ok = (i8 < w8);
            h100_ptx::cp_async_cg_16_l2_256b<true>(
                smem_warp_buf + i8,
                ok ? (p + i8) : p,
                ok,
                ev_pol
            );
        }
    } else {
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int i8 = lane + g * 32;
            const bool ok = (i8 < w8);
            h100_ptx::cp_async_cg_16_l2_256b<false>(smem_warp_buf + i8, ok ? (p + i8) : p, ok);
        }
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <bool kWidth512>
__device__ __forceinline__ void cp_async_slice_addr_h100(
    std::uint32_t s_addr0,
    const uint4* row_u4_or_lane,
    int lane,
    int w8,
    bool evict_first
) {
    if constexpr (kWidth512) {
        (void)lane;
        (void)w8;
        const uint4* const pl = row_u4_or_lane;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        if (evict_first) {
            asm volatile(
                "{\n\t.reg .b64 pol;\n\t"
                "createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\n\t"
                "cp.async.cg.shared.global.L2::256B.L2::cache_hint [%0], [%1], 16, pol;\n\t"
                "cp.async.cg.shared.global.L2::256B.L2::cache_hint [%0 + 512], [%2], 16, pol;\n\t"
                "cp.async.commit_group;\n\t}" ::"r"(s_addr0),
                "l"(pl),
                "l"(pl + 32)
                : "memory"
            );
        } else {
            asm volatile(
                "cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n"
                "cp.async.cg.shared.global.L2::256B [%0 + 512], [%2], 16;\n"
                "cp.async.commit_group;\n" ::"r"(s_addr0),
                "l"(pl),
                "l"(pl + 32)
                : "memory"
            );
        }
#else
        (void)evict_first;
        asm volatile(
            "cp.async.cg.shared.global [%0], [%1], 16;\n"
            "cp.async.cg.shared.global [%0 + 512], [%2], 16;\n"
            "cp.async.commit_group;\n" ::"r"(s_addr0),
            "l"(pl),
            "l"(pl + 32)
            : "memory"
        );
#endif
    } else {
        const uint4* const p = row_u4_or_lane;
        const bool ok0 = (lane < w8);
        const bool ok1 = (lane + 32 < w8);
        const int sb0 = ok0 ? 16 : 0;
        const int sb1 = ok1 ? 16 : 0;
        const uint4* const p0 = ok0 ? (p + lane) : p;
        const uint4* const p1 = ok1 ? (p + lane + 32) : p;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        if (evict_first) {
            asm volatile(
                "{\n\t.reg .b64 pol;\n\t"
                "createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\n\t"
                "cp.async.cg.shared.global.L2::256B.L2::cache_hint [%0], [%1], 16, %2, pol;\n\t"
                "cp.async.cg.shared.global.L2::256B.L2::cache_hint [%0 + 512], [%3], 16, %4, "
                "pol;\n\t"
                "cp.async.commit_group;\n\t}" ::"r"(s_addr0),
                "l"(p0),
                "r"(sb0),
                "l"(p1),
                "r"(sb1)
                : "memory"
            );
        } else {
            asm volatile(
                "cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                "cp.async.cg.shared.global.L2::256B [%0 + 512], [%3], 16, %4;\n"
                "cp.async.commit_group;\n" ::"r"(s_addr0),
                "l"(p0),
                "r"(sb0),
                "l"(p1),
                "r"(sb1)
                : "memory"
            );
        }
#else
        (void)evict_first;
        asm volatile(
            "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
            "cp.async.cg.shared.global [%0 + 512], [%3], 16, %4;\n"
            "cp.async.commit_group;\n" ::"r"(s_addr0),
            "l"(p0),
            "r"(sb0),
            "l"(p1),
            "r"(sb1)
            : "memory"
        );
#endif
    }
}

template <int kByteOff = 0>
__device__ __forceinline__ uint4 ld_shared_u4(std::uint32_t s_addr) {
    uint4 v;
    if constexpr (kByteOff == 0) {
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "r"(s_addr));
    } else {
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4 + %5];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "r"(s_addr), "n"(kByteOff));
    }
    return v;
}

__device__ __forceinline__ uint2 pack_bf4(float4 v) {
    const auto a = __float22bfloat162_rn({v.x, v.y});
    const auto b = __float22bfloat162_rn({v.z, v.w});
    return {*reinterpret_cast<const unsigned int*>(&a), *reinterpret_cast<const unsigned int*>(&b)};
}

__device__ __forceinline__ void st_u4_cs(void* ptr, int i8, uint4 val) {
    auto* p = reinterpret_cast<uint4*>(ptr) + i8;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n"
                 :
                 : "l"(p), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w)
                 : "memory");
#else
    *p = val;
#endif
}

template <bool kStreamBf16 = false>
__device__ __forceinline__ void st_aligned8(float* f, Bf16* b, int i8, float4 v0, float4 v1) {
    if (f != nullptr) {
        const int i4 = i8 * 2;
        reinterpret_cast<float4*>(f)[i4] = v0;
        reinterpret_cast<float4*>(f)[i4 + 1] = v1;
    }
    if (b != nullptr) {
        const uint2 lo = pack_bf4(v0);
        const uint2 hi = pack_bf4(v1);
        const uint4 packed = {lo.x, lo.y, hi.x, hi.y};
        if constexpr (kStreamBf16) {
            st_u4_cs(b, i8, packed);
        } else {
            reinterpret_cast<uint4*>(b)[i8] = packed;
        }
    }
}

__device__ __forceinline__ float4 f4_mul3(float4 x, float s, float4 g) {
    return make_float4(x.x * s * g.x, x.y * s * g.y, x.z * s * g.z, x.w * s * g.w);
}

__device__ __forceinline__ float4 f4_post_dx_premul(float4 dg, float4 x, float rs, float c) {
    return make_float4(
        rs * (dg.x - x.x * c),
        rs * (dg.y - x.y * c),
        rs * (dg.z - x.z * c),
        rs * (dg.w - x.w * c)
    );
}

__device__ __forceinline__ void accum_s_dg(float4& slot, float4 dv_j, float rs, float4 x_j) {
    const float4 acc = slot;
    slot = make_float4(
        fmaf(dv_j.x * rs, x_j.x, acc.x),
        fmaf(dv_j.y * rs, x_j.y, acc.y),
        fmaf(dv_j.z * rs, x_j.z, acc.z),
        fmaf(dv_j.w * rs, x_j.w, acc.w)
    );
}

__device__ __forceinline__ float f4_comp(float4 v, int comp) {
    if (comp == 0) {
        return v.x;
    }
    if (comp == 1) {
        return v.y;
    }
    if (comp == 2) {
        return v.z;
    }
    return v.w;
}

// Flush lane-major float4 s_dg[warp][j][lane] into dgamma_post[0..w-1] with zero SMEM conflicts.
__device__ __forceinline__ void flush_dgamma_post_h100(
    const float4 (&s_dg)[4][4][32],
    float* dgamma_post,
    int tid,
    int w,
    int w4
) {
    if (is_al(dgamma_post, 15U) && ((w & 3) == 0)) {
        const int j = tid >> 5;
        const int ln = tid & 31;
        const int c4 = ((ln + (j >> 1) * 32) << 1) | (j & 1);
        if (c4 < w4) {
            const float4 s0 = s_dg[0][j][ln];
            const float4 s1 = s_dg[1][j][ln];
            const float4 s2 = s_dg[2][j][ln];
            const float4 s3 = s_dg[3][j][ln];
            const float sx = s0.x + s1.x + s2.x + s3.x;
            const float sy = s0.y + s1.y + s2.y + s3.y;
            const float sz = s0.z + s1.z + s2.z + s3.z;
            const float sw = s0.w + s1.w + s2.w + s3.w;
            if (sx != 0.0F || sy != 0.0F || sz != 0.0F || sw != 0.0F) {
                h100_ptx::red_global_add_v4_f32(dgamma_post + uz(c4) * 4U, sx, sy, sz, sw);
            }
        }
    } else {
        for (int c = tid; c < w; c += 128) {
            const int comp = c & 3;
            const int i4 = c >> 2;
            const int j = ((i4 >> 6) << 1) | (i4 & 1);
            const int ln = (i4 >> 1) & 31;
            const float sum = f4_comp(s_dg[0][j][ln], comp) + f4_comp(s_dg[1][j][ln], comp) +
                f4_comp(s_dg[2][j][ln], comp) + f4_comp(s_dg[3][j][ln], comp);
            if (sum != 0.0F) {
                atomicAdd(dgamma_post + c, sum);
            }
        }
    }
}

}  // namespace hydra3::v71::kernels::h100_attnres
