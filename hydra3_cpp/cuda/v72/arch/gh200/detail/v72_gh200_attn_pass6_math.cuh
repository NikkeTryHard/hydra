#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "v72/arch/gh200/detail/gh200_attn_helpers.cuh"
#include "v72/arch/gh200/detail/gh200_ptx.cuh"

namespace hydra3::v72::gh200::pass6 {

using namespace hydra3::v72::gh200::attn_detail;
namespace ptx = hydra3::v72::gh200::detail;

// Stride 20 (gcd(5, 8) == 1) gives exact 0 bank conflicts for both 32-bit half2 (4 lanes/row)
// and 64-bit float2 (4 lanes/row across 16-lane half-warps) in 39x39 attention matrices.
inline constexpr int kBgPairs = 20;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
inline constexpr int kPass6FwdMinBlocks = 7;
inline constexpr int kPass6BwdMinBlocks = 5;
#else
inline constexpr int kPass6FwdMinBlocks = 4;
inline constexpr int kPass6BwdMinBlocks = 2;
#endif

// Explicit warp-uniform predicates via VOTE.ALL so ptxas proves all 32 lanes converge
// and never emits WARPSYNC.COLLECTIVE cold-clone fallbacks around warp shuffles.
__device__ __forceinline__ bool warp_uniform(bool cond) noexcept {
    return __all_sync(kFullMask, cond) != 0;
}

__device__ __forceinline__ bool warp_lt3() noexcept {
    return warp_uniform((static_cast<int>(threadIdx.x) >> 5) < 3);
}

__device__ __forceinline__ bool warp_lt2() noexcept {
    return warp_uniform((static_cast<int>(threadIdx.x) >> 5) < 2);
}

// 2-cycle BF16x2 -> FP32x2 unpack (SHF.L.U32 + LOP3.LUT, bit-identical to __bfloat1622float2).
__device__ __forceinline__ float2 bf2_to_f2(U32 u) noexcept {
    return make_float2(__uint_as_float(u << 16U), __uint_as_float(u & 0xFFFF0000U));
}

__device__ __forceinline__ float2 h2_to_f2(U32 u) noexcept {
    __half2 h;
    *reinterpret_cast<U32*>(&h) = u;
    return __half22float2(h);
}

__device__ __forceinline__ U32 f2_to_h2(float a, float b) noexcept {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const U32*>(&h);
}

// Single-MUFU Hopper sigmoid: 0.5 + 0.5 * tanh(0.5 * z) (half MUFU ops & latency vs ex2 + rcp).
__device__ __forceinline__ float fast_sigmoid_f32(float z) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    float t = 0.0F;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5F * z));
    return fmaf(0.5F, t, 0.5F);
#else
    return fsig(z);
#endif
}

__device__ __forceinline__ float fast_rsqrtf(float x) noexcept {
    float y = 0.0F;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float fast_log2f(float x) noexcept {
    float y = 0.0F;
    asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// 2-wide Hopper packed tanh(0.5 * g) -> FP32x2 (1x MUFU.TANH.BF16x2 vs 2x MUFU.TANH.F32).
__device__ __forceinline__ float2 fast_tanh_half_bf2_to_f2(U32 g_u) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const __nv_bfloat162 half2 = __float2bfloat162_rn(0.5F);
    const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(&g_u);
    const __nv_bfloat162 hg2 = __hmul2(g2, half2);
    const U32 hg_u = *reinterpret_cast<const U32*>(&hg2);
    U32 th_u = 0U;
    asm("tanh.approx.bf16x2 %0, %1;" : "=r"(th_u) : "r"(hg_u));
    return bf2_to_f2(th_u);
#else
    const float2 gf = bf2_to_f2(g_u);
    float t0 = 0.0F;
    float t1 = 0.0F;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    asm("tanh.approx.f32 %0, %1;" : "=f"(t0) : "f"(0.5F * gf.x));
    asm("tanh.approx.f32 %0, %1;" : "=f"(t1) : "f"(0.5F * gf.y));
#else
    t0 = 2.0F * fsig(gf.x) - 1.0F;
    t1 = 2.0F * fsig(gf.y) - 1.0F;
#endif
    return make_float2(t0, t1);
#endif
}

// 5-instruction Forward gate: pack_bf16x2(o0, o1) * sigmoid_bf2(g) using 1x MUFU.TANH.BF16x2.
__device__ __forceinline__ U32
fast_gate_mul_bf2(float o0, float o1, U32 g_u, U32& raw_out) noexcept {
    const U32 o_u = pack_bf16x2(o0, o1);
    raw_out = o_u;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const __nv_bfloat162 half2 = __float2bfloat162_rn(0.5F);
    const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(&g_u);
    const __nv_bfloat162 hg2 = __hmul2(g2, half2);
    const U32 hg_u = *reinterpret_cast<const U32*>(&hg2);
    U32 th_u = 0U;
    asm("tanh.approx.bf16x2 %0, %1;" : "=r"(th_u) : "r"(hg_u));
    const __nv_bfloat162 th2 = *reinterpret_cast<const __nv_bfloat162*>(&th_u);
    const __nv_bfloat162 sig2 = __hfma2(half2, th2, half2);
    const __nv_bfloat162 o2 = *reinterpret_cast<const __nv_bfloat162*>(&o_u);
    const __nv_bfloat162 out2 = __hmul2(o2, sig2);
    return *reinterpret_cast<const U32*>(&out2);
#else
    const float2 gz = bf2_to_f2(g_u);
    return pack_bf16x2(o0 * fast_sigmoid_f32(gz.x), o1 * fast_sigmoid_f32(gz.y));
#endif
}

// 4-way balanced tree reduction (16-cycle latency vs 32-cycle serial 8-FMA chain).
__device__ __forceinline__ float bf8_sq_fast(uint4 u) noexcept {
    const float2 a = bf2_to_f2(u.x);
    const float2 b = bf2_to_f2(u.y);
    const float2 c = bf2_to_f2(u.z);
    const float2 d = bf2_to_f2(u.w);
    const float s0 = fmaf(a.x, a.x, a.y * a.y);
    const float s1 = fmaf(b.x, b.x, b.y * b.y);
    const float s2 = fmaf(c.x, c.x, c.y * c.y);
    const float s3 = fmaf(d.x, d.x, d.y * d.y);
    return (s0 + s1) + (s2 + s3);
}

__device__ __forceinline__ uint4 scale_bf8_fast(uint4 u, float rs, float4 g0, float4 g1) noexcept {
    const float2 a = bf2_to_f2(u.x);
    const float2 b = bf2_to_f2(u.y);
    const float2 c = bf2_to_f2(u.z);
    const float2 d = bf2_to_f2(u.w);
    return make_uint4(
        pack_bf16x2(a.x * rs * g0.x, a.y * rs * g0.y),
        pack_bf16x2(b.x * rs * g0.z, b.y * rs * g0.w),
        pack_bf16x2(c.x * rs * g1.x, c.y * rs * g1.y),
        pack_bf16x2(d.x * rs * g1.z, d.y * rs * g1.w)
    );
}

__device__ __forceinline__ void st_row_quad(Bf16* dst, Sz off, bool ok, int gc, U32 a[4]) noexcept {
    transpose_4x4_u32_quad(gc, a[0], a[1], a[2], a[3]);
    if (ok) {
        ptx::st_global_v4_u32(dst + off, uint4{a[0], a[1], a[2], a[3]});
    }
}

__device__ __forceinline__ void dg_bf2_fast(
    U32 d,
    U32 rw,
    U32 g,
    U32& dr,
    U32& dg,
    float& acc
) noexcept {
    const float2 th = fast_tanh_half_bf2_to_f2(g);
    const float s0 = fmaf(0.5F, th.x, 0.5F);
    const float s1 = fmaf(0.5F, th.y, 0.5F);
    const float2 df = bf2_to_f2(d);
    const float2 rf = bf2_to_f2(rw);
    const float r0 = df.x * s0;
    const float r1 = df.y * s1;
    const float p0 = r0 * rf.x;
    const float p1 = r1 * rf.y;
    acc += p0 + p1;
    dr = pack_bf16x2(r0, r1);
    dg = pack_bf16x2(p0 * (1.0F - s0), p1 * (1.0F - s1));
}

// 32-bit SMEM-address cp.async helpers (avoids repeated CVTA & cuts temp pointer regs).
__device__ __forceinline__ void cp_async_cg_16_addr_full(
    U32 s_addr,
    const void* gmem_src
) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" ::"r"(s_addr), "l"(gmem_src)
                 : "memory");
#else
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s_addr), "l"(gmem_src)
                 : "memory");
#endif
}

__device__ __forceinline__ void cp_async_cg_16_addr(
    U32 s_addr,
    const void* gmem_src,
    bool ok
) noexcept {
    const int src_bytes = ok ? 16 : 0;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n" ::"r"(s_addr),
                 "l"(gmem_src),
                 "r"(src_bytes)
                 : "memory");
#else
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s_addr),
                 "l"(gmem_src),
                 "r"(src_bytes)
                 : "memory");
#endif
}

// Compile-time 3-step zero-branch cp.async loader for 48x64 or 40x64 B128-swizzled SMEM.
template <int kRows>
__device__ __forceinline__ void cp_async_mat_rows(
    Bf16* dst,
    const Bf16* src,
    Sz base,
    Sz st
) noexcept {
    const int tid = static_cast<int>(threadIdx.x);
    const int r0 = tid >> 3;
    const int c = tid & 7;
    const int sw = swiz_d(r0, c);
    const U32 d0 = static_cast<U32>(__cvta_generic_to_shared(dst)) +
        static_cast<U32>((r0 * kOTiles + sw) * 16);
    const Bf16* s0 = src + base + sz(r0) * st + sz(c * 8);
    const Sz step = sz(16) * st;
    cp_async_cg_16_addr_full(d0, s0);
    cp_async_cg_16_addr_full(d0 + 2048U, s0 + step);
    if constexpr (kRows == 48) {
        const bool ok2 = (r0 < 7);
        cp_async_cg_16_addr(d0 + 4096U, ok2 ? (s0 + 2U * step) : s0, ok2);
    } else if (r0 < 8) {
        const bool ok2 = (r0 < 7);
        cp_async_cg_16_addr(d0 + 4096U, ok2 ? (s0 + 2U * step) : s0, ok2);
    }
}

// All-4-warp, 3-iteration RMSNorm over SMEM rows (0 bank conflicts, 0 dead warp,
// 100% warp-converged shfl_sum on tail rows 32..39 via warp_lt2()).
template <int kRows, bool kHasRs>
__device__ __forceinline__ void norm_smem_4warp_impl(
    const Bf16* src,
    Bf16* dst,
    RstdOut ro,
    const float* s_g,
    float eps
) noexcept {
    const int tid = static_cast<int>(threadIdx.x);
    const int r0 = tid >> 3;
    const int rc = tid & 7;
    const int sw = swiz_d(r0, rc);
    const int soff = r0 * kOTiles + sw;
    const auto* sv = reinterpret_cast<const uint4*>(src) + soff;
    auto* dv = reinterpret_cast<uint4*>(dst) + soff;
    const auto* g4 = reinterpret_cast<const float4*>(s_g);
    const float4 g0 = g4[rc * 2];
    const float4 g1 = g4[rc * 2 + 1];

    auto do_row = [&](int r, int vec_off, bool valid) {
        const uint4 raw = valid ? sv[vec_off] : uint4{};
        float rs = 0.0F;
        if constexpr (kHasRs) {
            rs = valid ? ro.s_rs[r] : 0.0F;
        } else {
            const float sq = shfl_sum<4>(bf8_sq_fast(raw));
            if (valid) {
                rs = fast_rsqrtf(sq * kInvD + eps);
                if (rc == 0) {
                    st_if(ro.s_rs != nullptr, ro.s_rs, sz(r), rs);
                    st_if(
                        ro.g_rs != nullptr,
                        ro.g_rs,
                        (ro.bt + sz(r)) * sz(ro.heads) + sz(ro.h),
                        rs
                    );
                }
            }
        }
        dv[vec_off] = valid ? scale_bf8_fast(raw, rs, g0, g1) : uint4{};
    };

    do_row(r0, 0, true);
    do_row(r0 + 16, 128, true);
    if (warp_lt2()) {
        do_row(r0 + 32, 256, r0 < 7);
    } else if constexpr (kRows == 48) {
        dv[256] = uint4{};
    }
}

template <int kRows>
__device__ __forceinline__ void norm_smem_4warp(
    const Bf16* src,
    Bf16* dst,
    RstdOut ro,
    const float* s_g,
    bool has_rs,
    float eps
) noexcept {
    if (warp_uniform(has_rs)) {
        norm_smem_4warp_impl<kRows, true>(src, dst, ro, s_g, eps);
    } else {
        norm_smem_4warp_impl<kRows, false>(src, dst, ro, s_g, eps);
    }
}

// Forward Schedule-2 K-RMSNorm executed exclusively by Warps 2 (rows 0..11) and 3 (rows 12..38
// + zero row 39). Completely hides K_norm behind Warps 0..1 running prev Gate Epilogue + Q_norm!
__device__ __forceinline__ void norm_smem_k_w23_fwd(
    Bf16* sk,
    RstdOut ro,
    const float* s_g,
    float eps
) noexcept {
    if (warp_lt2()) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int ln = tid & 31;
    const int rg = ln >> 3;
    const int rc = ln & 7;
    auto* v4 = reinterpret_cast<uint4*>(sk);
    const auto* g4 = reinterpret_cast<const float4*>(s_g);
    const float4 g0 = g4[rc * 2];
    const float4 g1 = g4[rc * 2 + 1];

    auto do_block = [&](int base, bool check_valid) {
        const int r = base + rg;
        const int idx = r * kOTiles + swiz_d(r, rc);
        const bool valid = !check_valid || (r < kS);
        const uint4 raw = valid ? v4[idx] : uint4{};
        const float sq = shfl_sum<4>(bf8_sq_fast(raw));
        float rs = 0.0F;
        if (valid) {
            rs = fast_rsqrtf(sq * kInvD + eps);
            if (rc == 0 && ro.g_rs != nullptr) {
                ro.g_rs[(ro.bt + sz(r)) * sz(ro.heads) + sz(ro.h)] = rs;
            }
        }
        v4[idx] = valid ? scale_bf8_fast(raw, rs, g0, g1) : uint4{};
    };

    if (warp_uniform(warp == 2)) {
        do_block(0, false);
        do_block(4, false);
        do_block(8, false);
    } else {
        do_block(12, false);
        do_block(16, false);
        do_block(20, false);
        do_block(24, false);
        do_block(28, false);
        do_block(32, false);
        do_block(36, true);
    }
}

}  // namespace hydra3::v72::gh200::pass6
