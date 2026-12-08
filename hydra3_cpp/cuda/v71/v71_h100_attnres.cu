#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "detail/v71_h100_ptx.cuh"
#include "detail/v71_vec4_common.cuh"
#include "hydra3/v71/h100_opt.cuh"

namespace hydra3::v71::kernels {

namespace {

using namespace detail;
using Bf16 = __nv_bfloat16;
using Sz = std::size_t;

constexpr int kFastWidth = 512;
constexpr int kMaxSources = 32;

struct U4x2 {
    uint4 v[2];
};

[[nodiscard]] constexpr __host__ __device__ Sz uz(int x) noexcept {
    return static_cast<Sz>(static_cast<std::uint32_t>(x));
}

// Local 32->64 zero-extension preventing cicc from keeping a 64-bit (row, 0) pair live across loops.
__device__ __forceinline__ Sz uz_local(int x) {
    asm volatile("" : "+r"(x));
    return uz(x);
}

[[nodiscard]] inline __host__ __device__ bool is_al(const void* p, std::uintptr_t m) noexcept {
    return (p == nullptr) || ((reinterpret_cast<std::uintptr_t>(p) & m) == 0U);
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

__device__ __forceinline__ float4 f4_mul(float4 a, float4 b) {
    return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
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

// Hopper 8-CTA/SM occupancy bounds for both fwd and bwd (<=64 regs, <=17.0 KiB SMEM -> 50% occ).
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
constexpr int kH100ArFwdMinBlocks = 8;
constexpr int kH100ArBwdMinBlocks = 8;
#else
constexpr int kH100ArFwdMinBlocks = 6;
constexpr int kH100ArBwdMinBlocks = 6;
#endif

// 2-stage cp.async.cg.L2::256B[.L2::cache_hint] Hopper BF16 AttnRes + RMSNorm Forward:
// Lane-major zero-conflict s_q4/s_g4, 2-pass SMEM s_v read for <=56 regs / zero spills,
// streaming x_in_bf16_out when l2_pin==0, optional CTA-coalesced src-major alpha_out[k*r+row].
template <bool kAlphaSrcMajor, bool kWriteRstd>
__global__
__launch_bounds__(128, kH100ArFwdMinBlocks) void v71_attnres_rmsnorm_fwd_bf16_h100_kernel(
    SublayerAttnResConfig cfg,
    AttnResRmsNormBf16G4FwdViews v,
    int l2_pin
) {
    alignas(16) __shared__ uint4 s_v[2][4][64];
    alignas(16) __shared__ float4 s_q4[2][2][32];
    alignas(16) __shared__ float4 s_g4[2][2][32];
    __shared__ float s_score[4][kMaxSources];
    __shared__ float s_rstd[kWriteRstd ? 4 : 1][kWriteRstd ? kMaxSources : 1];

    {
        const int tid = static_cast<int>(threadIdx.x);
        const int w4 = cfg.width >> 2;
        const int i8 = tid >> 1;
        const int sub = tid & 1;
        const int g = i8 >> 5;
        const int ln = i8 & 31;
        s_q4[g][sub][ln] = (v.query != nullptr && tid < w4)
            ? reinterpret_cast<const float4*>(v.query)[tid]
            : f4_zero();
        s_g4[g][sub][ln] = (v.norm_gamma != nullptr && tid < w4)
            ? reinterpret_cast<const float4*>(v.norm_gamma)[tid]
            : make_float4(1.0F, 1.0F, 1.0F, 1.0F);
    }
    __syncthreads();

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;
    const int r = cfg.rows;
    if (row < r) {
        const int w = cfg.width;
        const int w8 = w >> 3;
        const float inv_w = 1.0F / static_cast<float>(w);
        const float inv_sqrt_w = rsqrtf(static_cast<float>(w));

        float4 a[4] = {f4_zero(), f4_zero(), f4_zero(), f4_zero()};
        float m_run = -INFINITY;
        float l_run = 1.0F;

        cp_async_slice_h100(
            s_v[0][warp],
            v.v_bank_bf16 + bank_off(0, row, r, w),
            lane,
            w8,
            0 >= l2_pin
        );
        {
            if (1 < cfg.num_sources) {
                cp_async_slice_h100(
                    s_v[1][warp],
                    v.v_bank_bf16 + bank_off(1, row, r, w),
                    lane,
                    w8,
                    1 >= l2_pin
                );
                asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            }
            float sq0 = 0.0F;
            float qd0 = 0.0F;
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const int i8 = lane + g * 32;
                float4 v0;
                float4 v1;
                unpack_u4_to_f4x2(s_v[0][warp][i8], v0, v1);
                a[g * 2] = v0;
                a[g * 2 + 1] = v1;
                sq0 += dot4_f32(v0, v0) + dot4_f32(v1, v1);
                if (i8 < w8) {
                    qd0 += dot4_f32(s_q4[g][0][lane], v0) + dot4_f32(s_q4[g][1][lane], v1);
                }
            }
            const float rs0 = rsqrtf(warp_sum_f32(sq0) * inv_w + cfg.rms_eps);
            const float sc0 = (warp_sum_f32(qd0) * rs0) * inv_sqrt_w;
            if (lane == 0) {
                if constexpr (kWriteRstd) {
                    s_rstd[warp][0] = rs0;
                }
                s_score[warp][0] = sc0;
            }
            m_run = sc0;
        }

        for (int k = 1; k < cfg.num_sources; ++k) {
            const int cur = k & 1;
            if (k + 1 < cfg.num_sources) {
                cp_async_slice_h100(
                    s_v[cur ^ 1][warp],
                    v.v_bank_bf16 + bank_off(k + 1, row, r, w),
                    lane,
                    w8,
                    (k + 1) >= l2_pin
                );
                asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            }
            const uint4* const v_cur = s_v[cur][warp];
            float sq_k = 0.0F;
            float qd_k = 0.0F;
#pragma unroll 1
            for (int g = 0; g < 2; ++g) {
                const int i8 = lane + g * 32;
                float4 v0;
                float4 v1;
                unpack_u4_to_f4x2(v_cur[i8], v0, v1);
                sq_k += dot4_f32(v0, v0) + dot4_f32(v1, v1);
                if (i8 < w8) {
                    qd_k += dot4_f32(s_q4[g][0][lane], v0) + dot4_f32(s_q4[g][1][lane], v1);
                }
            }
            const float rstd_k = rsqrtf(warp_sum_f32(sq_k) * inv_w + cfg.rms_eps);
            const float score_k = (warp_sum_f32(qd_k) * rstd_k) * inv_sqrt_w;
            const bool grew = (score_k > m_run);
            float ex = 0.0F;
            if (lane == 0) {
                if constexpr (kWriteRstd) {
                    s_rstd[warp][k] = rstd_k;
                }
                s_score[warp][k] = score_k;
                ex = __expf(grew ? (m_run - score_k) : (score_k - m_run));
            }
            ex = __shfl_sync(0xFFFFFFFFU, ex, 0);
            if (grew) {
                l_run = fmaf(l_run, ex, 1.0F);
                m_run = score_k;
            } else {
                l_run += ex;
            }
            const float s_a = grew ? ex : 1.0F;
            const float s_v_mul = grew ? 1.0F : ex;
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const int j = g * 2;
                const int i8 = lane + g * 32;
                float4 v0;
                float4 v1;
                unpack_u4_to_f4x2(v_cur[i8], v0, v1);
                a[j] = f4_fma_s(s_v_mul, v0, f4_scale(a[j], s_a));
                a[j + 1] = f4_fma_s(s_v_mul, v1, f4_scale(a[j + 1], s_a));
            }
        }

        const Sz row_off = uz(row) * uz(w);
        const bool emit_x = (v.x_in_f32_out != nullptr) || (v.x_in_bf16_out != nullptr);
        const bool emit_ln = (v.ln_f32_out != nullptr) || (v.ln_bf16_out != nullptr);
        const bool need_ln = emit_ln || (v.ln_rstd_out != nullptr);
        const bool stream_x = (l2_pin == 0);
        const float inv_l = __frcp_rn(l_run);
        float sq_x = 0.0F;
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int j = g * 2;
            const int i8 = lane + g * 32;
            a[j] = f4_scale(a[j], inv_l);
            a[j + 1] = f4_scale(a[j + 1], inv_l);
            sq_x += dot4_f32(a[j], a[j]) + dot4_f32(a[j + 1], a[j + 1]);
            if (emit_x && i8 < w8) {
                float* const xr = row_ptr(v.x_in_f32_out, row_off);
                Bf16* const xbr = row_ptr(v.x_in_bf16_out, row_off);
                if (stream_x) {
                    st_aligned8<true>(xr, xbr, i8, a[j], a[j + 1]);
                } else {
                    st_aligned8<false>(xr, xbr, i8, a[j], a[j + 1]);
                }
            }
        }
        const float ln_rs = need_ln ? rsqrtf(warp_sum_f32(sq_x) * inv_w + cfg.rms_eps) : 0.0F;
        if (need_ln && lane == 0 && v.ln_rstd_out != nullptr) {
            v.ln_rstd_out[row] = ln_rs;
        }
        if (emit_ln) {
            float* const lr = row_ptr(v.ln_f32_out, row_off);
            Bf16* const lbr = row_ptr(v.ln_bf16_out, row_off);
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const int j = g * 2;
                const int i8 = lane + g * 32;
                if (i8 < w8) {
                    const float4 y0 = f4_mul3(a[j], ln_rs, s_g4[g][0][lane]);
                    const float4 y1 = f4_mul3(a[j + 1], ln_rs, s_g4[g][1][lane]);
                    st_aligned8<false>(lr, lbr, i8, y0, y1);
                }
            }
        }
        __syncwarp();
        if constexpr (kAlphaSrcMajor) {
            if (v.alpha_out != nullptr && lane < cfg.num_sources) {
                s_score[warp][lane] = __expf(s_score[warp][lane] - m_run) * inv_l;
            }
            if constexpr (kWriteRstd) {
                if (v.rstd_out != nullptr && lane < cfg.num_sources) {
                    const Sz a_off = uz(row) * uz(max(cfg.total_queries, cfg.num_sources));
                    v.rstd_out[a_off + uz(lane)] = s_rstd[warp][lane];
                }
            }
        } else {
            if ((v.alpha_out != nullptr || (kWriteRstd && v.rstd_out != nullptr)) &&
                lane < cfg.num_sources) {
                const Sz a_off = uz(row) * uz(max(cfg.total_queries, cfg.num_sources));
                if (v.alpha_out != nullptr) {
                    v.alpha_out[a_off + uz(lane)] = __expf(s_score[warp][lane] - m_run) * inv_l;
                }
                if constexpr (kWriteRstd) {
                    if (v.rstd_out != nullptr) {
                        v.rstd_out[a_off + uz(lane)] = s_rstd[warp][lane];
                    }
                }
            }
        }
    }

    if constexpr (kAlphaSrcMajor) {
        if (v.alpha_out != nullptr) {
            __syncthreads();
            const int tid2 = static_cast<int>(threadIdx.x);
            const int rb2 = static_cast<int>(blockIdx.x) * 4;
            if (tid2 < cfg.num_sources) {
                float* const dst = v.alpha_out + uz(tid2) * uz(r) + uz(rb2);
                if ((rb2 + 3 < r) && is_al(dst, 15U)) {
                    *reinterpret_cast<float4*>(dst) = make_float4(
                        s_score[0][tid2],
                        s_score[1][tid2],
                        s_score[2][tid2],
                        s_score[3][tid2]
                    );
                } else {
                    if (rb2 + 0 < r) {
                        dst[0] = s_score[0][tid2];
                    }
                    if (rb2 + 1 < r) {
                        dst[1] = s_score[1][tid2];
                    }
                    if (rb2 + 2 < r) {
                        dst[2] = s_score[2][tid2];
                    }
                    if (rb2 + 3 < r) {
                        dst[3] = s_score[3][tid2];
                    }
                }
            }
        }
    }
}

// Hopper 8-CTA/SM BF16 AttnRes Pull + Post-Norm RMSNorm Backward:
// Static SMEM only (16,384 B + 1 KiB reserve = 17.0 KiB -> 136 KiB <= 164 KiB, leaving 92 KiB L1
// to pin queries + post_gamma via __ldg). Fuses Pass 2 (dv += a_qk * dy) into the dy pass and
// fuses Pass 3 (dv += coeff * q) into a single __ldg query pass (since coeff is independent of
// qv_k, cutting query L1 loads in half), specializes kWidth512 to eliminate bounds/null checks and
// unroll g=0..1, hoists rsqrtf(w)/r_scale out of the q-loop, overwrites dv *= post_gamma in-place,
// vectorizes s_dg to conflict-free float4 LDS.128/STS.128, and writes coeff_bf16_out directly
// per-lane after the q-loop with zero in-loop BAR.SYNCs.
template <bool kWidth512, bool kAlphaSrcMajor, bool kUseRstdBank, bool kBf16PostX>
__global__
__launch_bounds__(128, kH100ArBwdMinBlocks) void v71_attnres_pull_postnorm_bwd_bf16_h100_kernel(
    SublayerAttnResConfig cfg,
    AttnResPullPostNormBf16G4BwdViews v,
    int total_q,
    int l2_pin
) {
    alignas(16) __shared__ uint4 s_dy[2][4][64];
    alignas(16) __shared__ float4 s_dg[4][4][32];
    static_assert(sizeof(s_dy[0]) == 4096U);

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int r = cfg.rows;
    const int w = kWidth512 ? kFastWidth : cfg.width;
    const int w8 = kWidth512 ? 64 : (w >> 3);
    const int w4 = kWidth512 ? 128 : (w >> 2);

    if (v.dgamma_post != nullptr) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s_dg[warp][j][lane] = f4_zero();
        }
    }

    const int row_stride = static_cast<int>(gridDim.x) * 4;
    for (int row = static_cast<int>(blockIdx.x) * 4 + warp; row < r; row += row_stride) {
        const int src_k = v.src_index;
        const int q0 = (src_k > 0) ? src_k : 1;
        if (total_q > q0) {
            const std::uint32_t s_dy0 =
                static_cast<std::uint32_t>(__cvta_generic_to_shared(&s_dy[0][warp][lane]));
            // Issue dy_bank[q0] cp.async first so its HBM latency overlaps dy_bank[0] + v_bank.
            const uint4* const dy0_u4 =
                reinterpret_cast<const uint4*>(v.dy_bank_bf16 + bank_off(q0, row, r, w)) +
                (kWidth512 ? lane : 0);
            cp_async_slice_addr_h100<kWidth512>(s_dy0, dy0_u4, lane, w8, q0 < (total_q - l2_pin));
        }
        float4 dv[4] = {f4_zero(), f4_zero(), f4_zero(), f4_zero()};
        if (src_k == 0) {
            ld_bf16_f4<kWidth512>(
                v.dy_bank_bf16 + uz(row) * uz(w),
                lane,
                w8,
                0 < (total_q - l2_pin),
                dv
            );
        }
        if (total_q > q0) {
            const int ndq = total_q - q0;
            const float inv_w = kWidth512 ? (1.0F / 512.0F) : __frcp_rn(static_cast<float>(w));
            const float inv_sqrt_w =
                kWidth512 ? 0.044194173824159216F : rsqrtf(static_cast<float>(w));
            const U4x2 vk_raw =
                ld_u4_cg_l2_256b<kWidth512>(v.v_bank_bf16 + bank_off(src_k, row, r, w), lane, w8);
            const uint4 vk0 = vk_raw.v[0];
            const uint4 vk1 = vk_raw.v[1];
            float my_a = 0.0F;
            float my_mda = 0.0F;
            // r_scale = r_k / sqrt(w), so r_scale * r_scale == r_k^2 / w (1 live reg, 0 MUFU in q-loop).
            float my_r_scale = 0.0F;
            if constexpr (!kUseRstdBank) {
                float sq_vk = 0.0F;
                if constexpr (kWidth512) {
                    {
                        float4 v0;
                        float4 v1;
                        unpack_u4_to_f4x2(vk0, v0, v1);
                        sq_vk = dot4_f32(v0, v0) + dot4_f32(v1, v1);
                    }
                    {
                        float4 v0;
                        float4 v1;
                        unpack_u4_to_f4x2(vk1, v0, v1);
                        sq_vk += dot4_f32(v0, v0) + dot4_f32(v1, v1);
                    }
                } else {
#pragma unroll 1
                    for (int g = 0; g < 2; ++g) {
                        const uint4 vg = (g == 0) ? vk0 : vk1;
                        float4 v0;
                        float4 v1;
                        unpack_u4_to_f4x2(vg, v0, v1);
                        sq_vk += dot4_f32(v0, v0) + dot4_f32(v1, v1);
                    }
                }
                const float sq_sum = warp_sum_f32(sq_vk);
                const float r_k = rsqrtf(sq_sum * inv_w + cfg.rms_eps);
                my_r_scale = r_k * inv_sqrt_w;
                // Keep r_scale hoisted out of the q-loop so ptxas never sinks *inv_sqrt_w inside
                // and holds both r_k and r_scale live simultaneously.
                asm volatile("" : "+f"(my_r_scale));
                if (lane < ndq) {
                    const int qi = q0 + lane;
                    const Sz a_idx = kAlphaSrcMajor ? (uz(qi * total_q + src_k) * uz(r) + uz(row))
                                                    : (bank_off(qi, row, r, total_q) + uz(src_k));
                    my_a = __ldg(v.alpha_bank + a_idx);
                    my_mda = __ldg(v.mean_da_bank + uz(qi) * uz(r) + uz(row));
                }
            } else {
                if (lane < ndq) {
                    const int qi = q0 + lane;
                    const Sz a_idx = kAlphaSrcMajor ? (uz(qi * total_q + src_k) * uz(r) + uz(row))
                                                    : (bank_off(qi, row, r, total_q) + uz(src_k));
                    my_a = __ldg(v.alpha_bank + a_idx);
                    my_mda = __ldg(v.mean_da_bank + uz(qi) * uz(r) + uz(row));
                    my_r_scale =
                        __ldg(v.rstd_bank + bank_off(qi, row, r, total_q) + uz(src_k)) * inv_sqrt_w;
                }
            }
            float4 vk_f[4];
            if constexpr (kWidth512) {
                unpack_u4_to_f4x2(vk0, vk_f[0], vk_f[1]);
                // Kill packed vk0/vk1 immediately before the q-loop so cicc never holds both
                // 16-reg vk_f and 8-reg vk0/vk1 across the q-loop (zero unpacks inside q-loop).
                pin_f4(vk_f[0]);
                pin_f4(vk_f[1]);
                unpack_u4_to_f4x2(vk1, vk_f[2], vk_f[3]);
                pin_f4(vk_f[2]);
                pin_f4(vk_f[3]);
            }
            const std::uint32_t s_dy0_lane =
                static_cast<std::uint32_t>(__cvta_generic_to_shared(&s_dy[0][warp][lane]));
            const uint4* dy_u4_ptr = nullptr;
            const float4* q_lane_ptr = nullptr;
            if constexpr (kWidth512) {
                dy_u4_ptr =
                    reinterpret_cast<const uint4*>(v.dy_bank_bf16 + bank_off(q0, row, r, w)) + lane;
                q_lane_ptr =
                    reinterpret_cast<const float4*>(v.queries) + uz(q0) * 128U + uz(lane) * 2U;
            }
            float vk_coeff_sum = 0.0F;
            for (int dq = 0; dq < ndq; ++dq) {
                const std::uint32_t cur_off = static_cast<std::uint32_t>(dq & 1) << 12U;
                const std::uint32_t s_cur_addr = s_dy0_lane + cur_off;
                const std::uint32_t s_nxt_addr = s_dy0_lane + (cur_off ^ 4096U);
                const float a_qk = __shfl_sync(0xFFFFFFFFU, my_a, dq);
                if (dq + 1 < ndq) {
                    const uint4* dy_nxt_u4 = nullptr;
                    if constexpr (kWidth512) {
                        dy_u4_ptr += uz(r) * 64U;
                        dy_nxt_u4 = dy_u4_ptr;
                    } else {
                        dy_nxt_u4 = reinterpret_cast<const uint4*>(
                            v.dy_bank_bf16 + bank_off(q0 + dq + 1, row, r, w)
                        );
                    }
                    cp_async_slice_addr_h100<kWidth512>(
                        s_nxt_addr,
                        dy_nxt_u4,
                        lane,
                        w8,
                        (dq + 1) < (ndq - l2_pin)
                    );
                    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
                } else if (
                    kBf16PostX &&
                    ((v.dgamma_post != nullptr) || (v.dx_f32_out != nullptr) ||
                     (v.dx_bf16_out != nullptr))
                ) {
                    const uint4* const px_u4 =
                        reinterpret_cast<const uint4*>(v.post_x_bf16_in + uz_local(row) * uz(w)) +
                        (kWidth512 ? lane : 0);
                    cp_async_slice_addr_h100<kWidth512>(s_nxt_addr, px_u4, lane, w8, true);
                    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
                } else {
                    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                }
                const float* q_row = kWidth512 ? nullptr : row_ptr(v.queries, uz(q0 + dq) * uz(w));
                const std::uint32_t s_cur_b = s_cur_addr;
                float da_loc = 0.0F;
                // Fused dy pass: da_loc = dot(dy, vk) and dv += a_qk * dy while d is unpacked.
                if constexpr (kWidth512) {
                    {
                        const uint4 d_raw = ld_shared_u4<0>(s_cur_b);
                        const float4 d0 = unpack_u2_f4(d_raw.x, d_raw.y);
                        da_loc += dot4_f32(d0, vk_f[0]);
                        dv[0] = f4_fma_s(a_qk, d0, dv[0]);
                        const float4 d1 = unpack_u2_f4(d_raw.z, d_raw.w);
                        da_loc += dot4_f32(d1, vk_f[1]);
                        dv[1] = f4_fma_s(a_qk, d1, dv[1]);
                    }
                    {
                        const uint4 d_raw = ld_shared_u4<512>(s_cur_b);
                        const float4 d0 = unpack_u2_f4(d_raw.x, d_raw.y);
                        da_loc += dot4_f32(d0, vk_f[2]);
                        dv[2] = f4_fma_s(a_qk, d0, dv[2]);
                        const float4 d1 = unpack_u2_f4(d_raw.z, d_raw.w);
                        da_loc += dot4_f32(d1, vk_f[3]);
                        dv[3] = f4_fma_s(a_qk, d1, dv[3]);
                    }
                } else {
                    const uint4* const dy_cur = s_dy[dq & 1][warp];
#pragma unroll 1
                    for (int g = 0; g < 2; ++g) {
                        const int i8 = lane + g * 32;
                        const uint4 vg = (g == 0) ? vk0 : vk1;
                        const uint4 d_raw = dy_cur[i8];
                        const float4 v0 = unpack_u2_f4(vg.x, vg.y);
                        const float4 d0 = unpack_u2_f4(d_raw.x, d_raw.y);
                        da_loc += dot4_f32(d0, v0);
                        const float4 v1 = unpack_u2_f4(vg.z, vg.w);
                        const float4 d1 = unpack_u2_f4(d_raw.z, d_raw.w);
                        da_loc += dot4_f32(d1, v1);
                        if (g == 0) {
                            dv[0] = f4_fma_s(a_qk, d0, dv[0]);
                            dv[1] = f4_fma_s(a_qk, d1, dv[1]);
                        } else {
                            dv[2] = f4_fma_s(a_qk, d0, dv[2]);
                            dv[3] = f4_fma_s(a_qk, d1, dv[3]);
                        }
                    }
                }
                const float da_k = warp_sum_f32(da_loc);
                const float mda = __shfl_sync(0xFFFFFFFFU, my_mda, dq);
                const float r_scale =
                    kUseRstdBank ? __shfl_sync(0xFFFFFFFFU, my_r_scale, dq) : my_r_scale;
                const float coeff = (a_qk * (da_k - mda)) * r_scale;
                // Lane dq's my_mda is dead after the shuffle above; reuse it to stage coeff.
                if (lane == dq) {
                    my_mda = coeff;
                }
                // Fused single-read query pass: coeff is independent of qv_k, so each q vector is
                // loaded once via __ldg to accumulate both qv_loc = dot(q, vk) and dv += coeff * q.
                float qv_loc = 0.0F;
                if constexpr (kWidth512) {
                    {
                        const float4 q0 = __ldg(q_lane_ptr);
                        const float4 q1 = __ldg(q_lane_ptr + 1);
                        qv_loc += dot4_f32(q0, vk_f[0]) + dot4_f32(q1, vk_f[1]);
                        dv[0] = f4_fma_s(coeff, q0, dv[0]);
                        dv[1] = f4_fma_s(coeff, q1, dv[1]);
                    }
                    asm volatile("bar.warp.sync 0xffffffff;\n" ::: "memory");
                    {
                        const float4 q2 = __ldg(q_lane_ptr + 64);
                        const float4 q3 = __ldg(q_lane_ptr + 65);
                        qv_loc += dot4_f32(q2, vk_f[2]) + dot4_f32(q3, vk_f[3]);
                        dv[2] = f4_fma_s(coeff, q2, dv[2]);
                        dv[3] = f4_fma_s(coeff, q3, dv[3]);
                    }
                    q_lane_ptr += 128;
                } else {
#pragma unroll 1
                    for (int g = 0; g < 2; ++g) {
                        const int i4 = (lane + g * 32) * 2;
                        const uint4 vg = (g == 0) ? vk0 : vk1;
                        const float4 q0 = ld_ldg_f4_nocse(q_row, i4, w4);
                        const float4 q1 = ld_ldg_f4_nocse(q_row, i4 + 1, w4);
                        const float4 v0 = unpack_u2_f4(vg.x, vg.y);
                        const float4 v1 = unpack_u2_f4(vg.z, vg.w);
                        qv_loc += dot4_f32(q0, v0) + dot4_f32(q1, v1);
                        if (g == 0) {
                            dv[0] = f4_fma_s(coeff, q0, dv[0]);
                            dv[1] = f4_fma_s(coeff, q1, dv[1]);
                        } else {
                            dv[2] = f4_fma_s(coeff, q0, dv[2]);
                            dv[3] = f4_fma_s(coeff, q1, dv[3]);
                        }
                    }
                }
                const float qv_k = warp_sum_f32(qv_loc);
                const float srw = (qv_k * r_scale) * r_scale;
                vk_coeff_sum = fmaf(coeff, srw, vk_coeff_sum);
            }
            if (lane < ndq) {
                const Sz row_z = kBf16PostX ? uz_local(row) : uz(row);
                v.coeff_bf16_out[uz(lane) * uz(r) + row_z] = __float2bfloat16_rn(my_mda);
            }
            const float neg_vcs = -vk_coeff_sum;
            if constexpr (kWidth512) {
                dv[0] = f4_fma_s(neg_vcs, vk_f[0], dv[0]);
                dv[1] = f4_fma_s(neg_vcs, vk_f[1], dv[1]);
                dv[2] = f4_fma_s(neg_vcs, vk_f[2], dv[2]);
                dv[3] = f4_fma_s(neg_vcs, vk_f[3], dv[3]);
            } else {
                {
                    float4 v0;
                    float4 v1;
                    unpack_u4_to_f4x2(vk0, v0, v1);
                    dv[0] = f4_fma_s(neg_vcs, v0, dv[0]);
                    dv[1] = f4_fma_s(neg_vcs, v1, dv[1]);
                }
                {
                    float4 v0;
                    float4 v1;
                    unpack_u4_to_f4x2(vk1, v0, v1);
                    dv[2] = f4_fma_s(neg_vcs, v0, dv[2]);
                    dv[3] = f4_fma_s(neg_vcs, v1, dv[3]);
                }
            }
        }
        const bool do_dg = (v.dgamma_post != nullptr);
        const bool dx = (v.dx_f32_out != nullptr) || (v.dx_bf16_out != nullptr);
        if (do_dg || dx) {
            const Sz row_off = (kBf16PostX ? uz_local(row) : uz(row)) * uz(w);
            const float inv_w_post = kWidth512 ? (1.0F / 512.0F) : __frcp_rn(static_cast<float>(w));
            uint4 px0 = make_uint4(0U, 0U, 0U, 0U);
            uint4 px1 = make_uint4(0U, 0U, 0U, 0U);
            if constexpr (kBf16PostX) {
                const int q0_p = (v.src_index > 0) ? v.src_index : 1;
                if (total_q <= q0_p) {
                    const U4x2 px_raw =
                        ld_u4_cg_l2_256b<kWidth512>(v.post_x_bf16_in + row_off, lane, w8);
                    px0 = px_raw.v[0];
                    px1 = px_raw.v[1];
                } else {
                    const std::uint32_t s_px_addr = static_cast<std::uint32_t>(
                        __cvta_generic_to_shared(&s_dy[(total_q - q0_p) & 1][warp][lane])
                    );
                    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                    px0 = ld_shared_u4<0>(s_px_addr);
                    px1 = ld_shared_u4<512>(s_px_addr);
                }
            }
            const float* const px_f32_row = kBf16PostX ? nullptr : (v.post_x_in + row_off);
            const float4* const px_f32_lane = (!kBf16PostX && kWidth512)
                ? (reinterpret_cast<const float4*>(px_f32_row) + uz(lane) * 2U)
                : nullptr;
            float rs = (v.post_rstd != nullptr) ? __ldg(v.post_rstd + row) : 0.0F;
            if (v.post_rstd == nullptr) {
                float xx = 0.0F;
                if constexpr (kBf16PostX) {
                    {
                        float4 x0;
                        float4 x1;
                        unpack_u4_to_f4x2(px0, x0, x1);
                        xx += dot4_f32(x0, x0) + dot4_f32(x1, x1);
                    }
                    {
                        float4 x0;
                        float4 x1;
                        unpack_u4_to_f4x2(px1, x0, x1);
                        xx += dot4_f32(x0, x0) + dot4_f32(x1, x1);
                    }
                } else if constexpr (kWidth512) {
                    const float4 x0 = ld_ldg_ca_f4<0>(px_f32_lane);
                    const float4 x1 = ld_ldg_ca_f4<1>(px_f32_lane);
                    const float4 x2 = ld_ldg_ca_f4<64>(px_f32_lane);
                    const float4 x3 = ld_ldg_ca_f4<65>(px_f32_lane);
                    xx += dot4_f32(x0, x0) + dot4_f32(x1, x1) + dot4_f32(x2, x2) + dot4_f32(x3, x3);
                } else {
#pragma unroll
                    for (int g = 0; g < 2; ++g) {
                        const int i4 = (lane + g * 32) * 2;
                        const float4 x0 = ld_ldg_f4_nocse(px_f32_row, i4, w4);
                        const float4 x1 = ld_ldg_f4_nocse(px_f32_row, i4 + 1, w4);
                        xx += dot4_f32(x0, x0) + dot4_f32(x1, x1);
                    }
                }
                rs = rsqrtf(warp_sum_f32(xx) * inv_w_post + cfg.rms_eps);
            }
            const float4* const pg_lane = kWidth512
                ? (reinterpret_cast<const float4*>(v.post_gamma) + uz(lane) * 2U)
                : nullptr;
            float gx = 0.0F;
            {
                float4 x0;
                float4 x1;
                if constexpr (kBf16PostX) {
                    unpack_u4_to_f4x2(px0, x0, x1);
                } else if constexpr (kWidth512) {
                    x0 = ld_ldg_ca_f4<0>(px_f32_lane);
                    x1 = ld_ldg_ca_f4<1>(px_f32_lane);
                } else {
                    x0 = ld_ldg_f4_nocse(px_f32_row, lane * 2, w4);
                    x1 = ld_ldg_f4_nocse(px_f32_row, lane * 2 + 1, w4);
                }
                if (do_dg && (kWidth512 || lane < w8)) {
                    accum_s_dg(s_dg[warp][0][lane], dv[0], rs, x0);
                    accum_s_dg(s_dg[warp][1][lane], dv[1], rs, x1);
                }
                if (dx) {
                    const float4 g0 = kWidth512 ? ld_ldg_ca_f4<0>(pg_lane)
                                                : ld_ldg_g4(v.post_gamma, lane * 2, w4);
                    const float4 g1 = kWidth512 ? ld_ldg_ca_f4<1>(pg_lane)
                                                : ld_ldg_g4(v.post_gamma, lane * 2 + 1, w4);
                    dv[0] = f4_mul(dv[0], g0);
                    dv[1] = f4_mul(dv[1], g1);
                    gx += dot4_f32(dv[0], x0) + dot4_f32(dv[1], x1);
                }
            }
            {
                float4 x0;
                float4 x1;
                if constexpr (kBf16PostX) {
                    unpack_u4_to_f4x2(px1, x0, x1);
                } else if constexpr (kWidth512) {
                    x0 = ld_ldg_ca_f4<64>(px_f32_lane);
                    x1 = ld_ldg_ca_f4<65>(px_f32_lane);
                } else {
                    x0 = ld_ldg_f4_nocse(px_f32_row, (lane + 32) * 2, w4);
                    x1 = ld_ldg_f4_nocse(px_f32_row, (lane + 32) * 2 + 1, w4);
                }
                if (do_dg && (kWidth512 || (lane + 32) < w8)) {
                    accum_s_dg(s_dg[warp][2][lane], dv[2], rs, x0);
                    accum_s_dg(s_dg[warp][3][lane], dv[3], rs, x1);
                }
                if (dx) {
                    const float4 g0 = kWidth512 ? ld_ldg_ca_f4<64>(pg_lane)
                                                : ld_ldg_g4(v.post_gamma, (lane + 32) * 2, w4);
                    const float4 g1 = kWidth512 ? ld_ldg_ca_f4<65>(pg_lane)
                                                : ld_ldg_g4(v.post_gamma, (lane + 32) * 2 + 1, w4);
                    dv[2] = f4_mul(dv[2], g0);
                    dv[3] = f4_mul(dv[3], g1);
                    gx += dot4_f32(dv[2], x0) + dot4_f32(dv[3], x1);
                }
            }
            if (dx) {
                const float c = (warp_sum_f32(gx) * inv_w_post) * rs * rs;
                if constexpr (!kBf16PostX) {
                    asm volatile("bar.warp.sync 0xffffffff;\n" ::: "memory");
                }
                float* const dx_f32_row = row_ptr(v.dx_f32_out, row_off);
                Bf16* const dx_bf16_row = row_ptr(v.dx_bf16_out, row_off);
                if (kWidth512 || lane < w8) {
                    float4 x0;
                    float4 x1;
                    if constexpr (kBf16PostX) {
                        unpack_u4_to_f4x2(px0, x0, x1);
                    } else if constexpr (kWidth512) {
                        x0 = ld_ldg_ca_f4<0>(px_f32_lane);
                        x1 = ld_ldg_ca_f4<1>(px_f32_lane);
                    } else {
                        x0 = ld_ldg_f4_nocse(px_f32_row, lane * 2, w4);
                        x1 = ld_ldg_f4_nocse(px_f32_row, lane * 2 + 1, w4);
                    }
                    st_aligned8<false>(
                        dx_f32_row,
                        dx_bf16_row,
                        lane,
                        f4_post_dx_premul(dv[0], x0, rs, c),
                        f4_post_dx_premul(dv[1], x1, rs, c)
                    );
                }
                if (kWidth512 || (lane + 32) < w8) {
                    float4 x0;
                    float4 x1;
                    if constexpr (kBf16PostX) {
                        unpack_u4_to_f4x2(px1, x0, x1);
                    } else if constexpr (kWidth512) {
                        x0 = ld_ldg_ca_f4<64>(px_f32_lane);
                        x1 = ld_ldg_ca_f4<65>(px_f32_lane);
                    } else {
                        x0 = ld_ldg_f4_nocse(px_f32_row, (lane + 32) * 2, w4);
                        x1 = ld_ldg_f4_nocse(px_f32_row, (lane + 32) * 2 + 1, w4);
                    }
                    st_aligned8<false>(
                        dx_f32_row,
                        dx_bf16_row,
                        lane + 32,
                        f4_post_dx_premul(dv[2], x0, rs, c),
                        f4_post_dx_premul(dv[3], x1, rs, c)
                    );
                }
            }
        }
    }

    if (v.dgamma_post != nullptr) {
        __syncthreads();
        flush_dgamma_post_h100(s_dg, v.dgamma_post, static_cast<int>(threadIdx.x), w, w4);
    }
}

template <bool kWidth512, bool kAlphaSrcMajor, bool kUseRstdBank>
void dispatch_bwd_h100_px(
    bool bf16_px,
    unsigned int grid,
    const SublayerAttnResConfig& cfg,
    const AttnResPullPostNormBf16G4BwdViews& v,
    int total_q,
    int l2_pin,
    cudaStream_t stream
) {
    if (bf16_px) {
        v71_attnres_pull_postnorm_bwd_bf16_h100_kernel<
            kWidth512,
            kAlphaSrcMajor,
            kUseRstdBank,
            true><<<grid, 128U, 0U, stream>>>(cfg, v, total_q, l2_pin);
    } else {
        v71_attnres_pull_postnorm_bwd_bf16_h100_kernel<
            kWidth512,
            kAlphaSrcMajor,
            kUseRstdBank,
            false><<<grid, 128U, 0U, stream>>>(cfg, v, total_q, l2_pin);
    }
}

template <bool kWidth512>
void dispatch_bwd_h100_mode(
    bool use_rstd,
    bool bf16_px,
    unsigned int grid,
    const SublayerAttnResConfig& cfg,
    const AttnResPullPostNormBf16G4BwdViews& v,
    int total_q,
    int l2_pin,
    cudaStream_t stream
) {
    if (v.alpha_src_major) {
        if (use_rstd) {
            dispatch_bwd_h100_px<kWidth512, true, true>(
                bf16_px,
                grid,
                cfg,
                v,
                total_q,
                l2_pin,
                stream
            );
        } else {
            dispatch_bwd_h100_px<kWidth512, true, false>(
                bf16_px,
                grid,
                cfg,
                v,
                total_q,
                l2_pin,
                stream
            );
        }
    } else {
        if (use_rstd) {
            dispatch_bwd_h100_px<kWidth512, false, true>(
                bf16_px,
                grid,
                cfg,
                v,
                total_q,
                l2_pin,
                stream
            );
        } else {
            dispatch_bwd_h100_px<kWidth512, false, false>(
                bf16_px,
                grid,
                cfg,
                v,
                total_q,
                l2_pin,
                stream
            );
        }
    }
}

}  // namespace

bool try_launch_v71_attnres_rmsnorm_fwd_bf16_h100(
    const SublayerAttnResConfig& cfg,
    const AttnResRmsNormBf16G4FwdViews& v,
    int l2_pin,
    cudaStream_t stream
) {
    const bool ok = (cfg.rows > 0) && (cfg.width > 0) && (cfg.width <= kFastWidth) &&
        ((cfg.width & 7) == 0) && (cfg.num_sources > 0) && (cfg.num_sources <= kMaxSources) &&
        (v.v_bank_bf16 != nullptr) && is_al(v.v_bank_bf16, 15U) && is_al(v.query, 15U) &&
        is_al(v.norm_gamma, 15U) && is_al(v.x_in_f32_out, 15U) && is_al(v.x_in_bf16_out, 15U) &&
        is_al(v.ln_f32_out, 15U) && is_al(v.ln_bf16_out, 15U);
    if (!ok) {
        return false;
    }
    const unsigned int blocks = static_cast<unsigned int>((cfg.rows + 3) / 4);
    const bool write_rstd = (v.rstd_out != nullptr);
    if (v.alpha_src_major) {
        if (write_rstd) {
            v71_attnres_rmsnorm_fwd_bf16_h100_kernel<true, true>
                <<<blocks, 128U, 0U, stream>>>(cfg, v, l2_pin);
        } else {
            v71_attnres_rmsnorm_fwd_bf16_h100_kernel<true, false>
                <<<blocks, 128U, 0U, stream>>>(cfg, v, l2_pin);
        }
    } else {
        if (write_rstd) {
            v71_attnres_rmsnorm_fwd_bf16_h100_kernel<false, true>
                <<<blocks, 128U, 0U, stream>>>(cfg, v, l2_pin);
        } else {
            v71_attnres_rmsnorm_fwd_bf16_h100_kernel<false, false>
                <<<blocks, 128U, 0U, stream>>>(cfg, v, l2_pin);
        }
    }
    return true;
}

bool try_launch_v71_attnres_pull_postnorm_bwd_bf16_h100(
    const SublayerAttnResConfig& cfg,
    const AttnResPullPostNormBf16G4BwdViews& v,
    int total_q,
    int l2_pin,
    cudaStream_t stream
) {
    const bool need_post =
        (v.dx_f32_out != nullptr) || (v.dx_bf16_out != nullptr) || (v.dgamma_post != nullptr);
    const void* px =
        (v.post_x_bf16_in != nullptr) ? static_cast<const void*>(v.post_x_bf16_in) : v.post_x_in;
    const int q0 = (v.src_index > 0) ? v.src_index : 1;
    const int ndq = (total_q > q0) ? (total_q - q0) : 0;
    const bool ok = (cfg.rows > 0) && (cfg.width > 0) && (cfg.width <= kFastWidth) &&
        ((cfg.width & 7) == 0) && (total_q >= 1) && (total_q <= kMaxSources) &&
        (v.src_index >= 0) && (v.src_index < total_q) && (ndq == 0 || v.alpha_bank != nullptr) &&
        (v.mean_da_bank != nullptr) && (v.coeff_bf16_out != nullptr) && (v.dq_bank == nullptr) &&
        (v.v_bank_bf16 != nullptr) && (v.dy_bank_bf16 != nullptr) &&
        (!need_post || (px != nullptr && is_al(px, 15U))) && is_al(v.v_bank_bf16, 15U) &&
        is_al(v.dy_bank_bf16, 15U) && is_al(v.queries, 15U) && is_al(v.post_gamma, 15U) &&
        is_al(v.dx_f32_out, 15U) && is_al(v.dx_bf16_out, 15U);
    if (!ok) {
        return false;
    }
    const int sm = std::max(1, query_cur_bwd_sm_count());
    const int rb = (cfg.rows + 3) / 4;
    const int nb = (v.dgamma_post != nullptr) ? std::min(rb, sm * 8) : rb;
    const unsigned int grid = static_cast<unsigned int>(nb);
    const bool use_rstd = (v.rstd_bank != nullptr);
    const bool bf16_px = need_post && (v.post_x_bf16_in != nullptr);
    const bool w512 = (cfg.width == kFastWidth) && (ndq == 0 || v.queries != nullptr) &&
        (!need_post || v.post_gamma != nullptr);
    if (w512) {
        dispatch_bwd_h100_mode<true>(use_rstd, bf16_px, grid, cfg, v, total_q, l2_pin, stream);
    } else {
        dispatch_bwd_h100_mode<false>(use_rstd, bf16_px, grid, cfg, v, total_q, l2_pin, stream);
    }
    return true;
}

}  // namespace hydra3::v71::kernels
