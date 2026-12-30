#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "detail/attn_common.cuh"
#include "v72/arch/gh200/detail/gh200_ptx.cuh"

namespace hydra3::v72::gh200::attn_detail {

using namespace hydra3::kernels::detail;
namespace ptx = hydra3::v72::gh200::detail;
using Bf16 = __nv_bfloat16;
using Sz = std::size_t;
using U32 = std::uint32_t;
using U64 = std::uint64_t;

inline constexpr int kS = 39;
inline constexpr int kD = 64;
inline constexpr int kWarps = 4;
inline constexpr int kThreads = kWarps * 32;
inline constexpr int kPad = 48;
inline constexpr int kSmemRows = 40;
inline constexpr int kWgmmaRows = 48;
inline constexpr int kNTiles = (kS + 7) / 8;
inline constexpr int kKSteps = kD / 16;
inline constexpr int kPSteps = kPad / 16;
inline constexpr int kOTiles = kD / 8;
inline constexpr int kEdges = 16;
inline constexpr int kRingSlots = 5;
inline constexpr float kScale = 0.125F;
inline constexpr float kInvD = 1.0F / static_cast<float>(kD);
inline constexpr float kLog2E = 1.4426950408889634074F;
inline constexpr float kLn2 = 0.6931471805599453094F;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
inline constexpr int kFwdMinBlocks = 6;
inline constexpr int kBwdMinBlocks = 4;
#else
inline constexpr int kFwdMinBlocks = 4;
inline constexpr int kBwdMinBlocks = 2;
#endif

using FragA = uint4[kKSteps];
using FragP = uint4[kPSteps];

// 48 x 64 BF16 = 6,144 B = 6 * 1024 B (1024B-aligned for Hopper B128 WGMMA descriptors).
union Bf16Alias {
    Bf16 mat[kWgmmaRows * kD];
    Bf16 pmat[kPad * kPad];
};

struct BatchLayout {
    Sz w;
    Sz qs;
    Sz bt;
    Sz no;
    Sz qo;
    Sz go;
    Sz ko;
    Sz vo;
    Sz lo;
};

struct RstdOut {
    float* s_rs;
    float* g_rs;
    Sz bt;
    int h;
    int heads;
};

struct QkNormBwdArgs {
    Bf16Alias* sb_ds;
    const Bf16* s_raw;
    const float* s_rs;
    const float* s_g;
    Bf16* out;
    int b;
    int h;
    int heads;
    bool do_gamma;
};

__host__ __device__ __forceinline__ constexpr Sz sz(int x) noexcept {
    return static_cast<Sz>(x);
}

template <typename Dst, typename Val>
__device__ __forceinline__ void st_if(bool ok, Dst* base, Sz off, Val val) noexcept {
    if (ok) {
        *reinterpret_cast<Val*>(base + off) = val;
    }
}

__device__ __forceinline__ int swiz_d(int r, int c) noexcept {
    return c ^ (r & 7);
}

__device__ __forceinline__ float fast_rcpf(float x) noexcept {
    float y = 0.0F;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float fsig(float z) noexcept {
    return fast_rcpf(1.0F + fast_exp2f(-z * kLog2E));
}

template <int kStart>
__device__ __forceinline__ float shfl_sum(float x) noexcept {
#pragma unroll
    for (int d = kStart; d > 0; d >>= 1) {
        x += __shfl_xor_sync(kFullMask, x, d);
    }
    return x;
}

__device__ __forceinline__ float2 u2f2(U32 u) noexcept {
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
}

__device__ __forceinline__ BatchLayout make_layout(int b, int h, int heads) noexcept {
    const Sz w = sz(heads) * sz(kD);
    const Sz qs = 4U * w;
    const Sz ho = sz(h) * sz(kD);
    const Sz bt = sz(b) * sz(kS);
    const Sz qb = bt * qs + ho;
    return {w, qs, bt, bt * w + ho, qb, qb + w, qb + 2U * w, qb + 3U * w, sz(b * heads + h) * kS};
}

__device__ __forceinline__ float bf8_sq(uint4 u) noexcept {
    const float2 a = u2f2(u.x);
    const float2 b = u2f2(u.y);
    const float2 c = u2f2(u.z);
    const float2 d = u2f2(u.w);
    return fmaf(
        a.x,
        a.x,
        fmaf(
            a.y,
            a.y,
            fmaf(
                b.x,
                b.x,
                fmaf(b.y, b.y, fmaf(c.x, c.x, fmaf(c.y, c.y, fmaf(d.x, d.x, d.y * d.y))))
            )
        )
    );
}

__device__ __forceinline__ uint4 scale_bf8(uint4 u, float rs, float4 g0, float4 g1) noexcept {
    const float2 a = u2f2(u.x);
    const float2 b = u2f2(u.y);
    const float2 c = u2f2(u.z);
    const float2 d = u2f2(u.w);
    return make_uint4(
        pack_bf16x2(a.x * rs * g0.x, a.y * rs * g0.y),
        pack_bf16x2(b.x * rs * g0.z, b.y * rs * g0.w),
        pack_bf16x2(c.x * rs * g1.x, c.y * rs * g1.y),
        pack_bf16x2(d.x * rs * g1.z, d.y * rs * g1.w)
    );
}

__device__ __forceinline__ void load_gamma_bf16_smem(
    float* s_qg,
    float* s_kg,
    const Bf16* qg,
    const Bf16* kg,
    Sz ho
) noexcept {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < kD) {
        s_qg[tid] = (qg != nullptr) ? __bfloat162float(__ldg(qg + ho + sz(tid))) : 1.0F;
        s_kg[tid] = (kg != nullptr) ? __bfloat162float(__ldg(kg + ho + sz(tid))) : 1.0F;
    }
}

template <int kRows>
__device__ __forceinline__ void load_mat_async_rows(
    Bf16* dst,
    const Bf16* src,
    Sz base,
    Sz st
) noexcept {
    auto* dv = reinterpret_cast<uint4*>(dst);
#pragma unroll
    for (int i = static_cast<int>(threadIdx.x); i < kRows * kOTiles; i += kThreads) {
        const int r = i >> 3;
        const int c = i & 7;
        const bool ok = (r < kS);
        const Sz off = ok ? (base + sz(r) * st + sz(c * 8)) : base;
        ptx::cp_async_cg_16_l2_256b(dv + r * kOTiles + swiz_d(r, c), src + off, ok);
    }
}

__device__ __forceinline__ void prefetch_row_l1(
    const Bf16* base,
    Sz off,
    Sz st,
    int r0,
    int r1,
    int gc
) noexcept {
    const U32 st32 = static_cast<U32>(st);
    const U32 col32 = static_cast<U32>(gc * 16);
    const Bf16* p = base + off;
    if (r0 < kS) {
        ptx::prefetch_global_l1(p + static_cast<U32>(r0) * st32 + col32);
    }
    if (r1 < kS) {
        ptx::prefetch_global_l1(p + static_cast<U32>(r1) * st32 + col32);
    }
}

__device__ __forceinline__ void quad_to_frag_a(
    FragA& a,
    int k0,
    int gc,
    uint4 q0,
    uint4 q1
) noexcept {
    transpose_4x4_u32_quad(gc, q0.x, q0.y, q0.z, q0.w);
    transpose_4x4_u32_quad(gc, q1.x, q1.y, q1.z, q1.w);
    a[k0] = {q0.x, q1.x, q0.y, q1.y};
    a[k0 + 1] = {q0.z, q1.z, q0.w, q1.w};
}

__device__ __forceinline__ void st_quad(
    Bf16* dst,
    Sz o0,
    Sz o1,
    int3 rc,
    U32 a[4],
    U32 b[4]
) noexcept {
    transpose_4x4_u32_quad(rc.z, a[0], a[1], a[2], a[3]);
    transpose_4x4_u32_quad(rc.z, b[0], b[1], b[2], b[3]);
    if (rc.x < kS) {
        ptx::st_global_v4_u32(dst + o0, uint4{a[0], a[1], a[2], a[3]});
    }
    if (rc.y < kS) {
        ptx::st_global_v4_u32(dst + o1, uint4{b[0], b[1], b[2], b[3]});
    }
}

template <int kRows>
__device__ __forceinline__ void load_a_frags_rows(FragA& a, const Bf16* sm) noexcept {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    if (warp < 3) {
        const int r = warp * 16 + (tid & 15);
        const int sr = (r < kRows) ? r : (kRows - 1);
        const int co = (tid & 31) >> 4;
#pragma unroll
        for (int kk = 0; kk < kKSteps; ++kk) {
            const Bf16* p = sm + sr * kD + swiz_d(sr, kk * 2 + co) * 8;
            ldmatrix_x4(a[kk].x, a[kk].y, a[kk].z, a[kk].w, p);
        }
    } else {
#pragma unroll
        for (int kk = 0; kk < kKSteps; ++kk) {
            a[kk] = uint4{};
        }
    }
}

template <int kRows>
__device__ __forceinline__ void store_frag_a_tile_rows(Bf16* sm, int kk, uint4 f) noexcept {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int ln = tid & 31;
    if constexpr (kRows >= 48) {
        if (warp < 3) {
            const int sr = warp * 16 + (ln & 15);
            const int co = ln >> 4;
            Bf16* p = sm + sr * kD + swiz_d(sr, kk * 2 + co) * 8;
            stmatrix_x4(p, f.x, f.y, f.z, f.w);
        }
    } else {
        if (warp < 2) {
            const int sr = warp * 16 + (ln & 15);
            const int co = ln >> 4;
            Bf16* p = sm + sr * kD + swiz_d(sr, kk * 2 + co) * 8;
            stmatrix_x4(p, f.x, f.y, f.z, f.w);
        } else if (warp == 2) {
            const int sr = 32 + (ln & 7);
            const int co = (ln >> 3) & 1;
            Bf16* p = sm + sr * kD + swiz_d(sr, kk * 2 + co) * 8;
            ptx::stmatrix_x2(p, f.x, f.z);
        }
    }
}

template <int kRows, bool kWriteDst, bool kZeroPad>
__device__ __forceinline__ void norm_smem_rows(
    const Bf16* src,
    Bf16* dst,
    RstdOut ro,
    const float* s_g,
    bool has_rs,
    float eps
) noexcept {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int ln = tid & 31;
    const int rg = ln >> 3;
    const int rc = ln & 7;
    const auto* sv = reinterpret_cast<const uint4*>(src);
    auto* dv = reinterpret_cast<uint4*>(dst);
    const float4 z4 = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    const float4 g0 = kWriteDst ? reinterpret_cast<const float4*>(s_g)[rc * 2] : z4;
    const float4 g1 = kWriteDst ? reinterpret_cast<const float4*>(s_g)[rc * 2 + 1] : z4;
    constexpr int kLim = kZeroPad ? kRows : kS;
#pragma unroll 1
    for (int it = 0; it < 4; ++it) {
        if (warp * 16 + it * 4 >= kLim) {
            break;
        }
        const int r = warp * 16 + it * 4 + rg;
        const uint4 raw = (r < kS) ? sv[r * kOTiles + swiz_d(r, rc)] : uint4{};
        float rs = 0.0F;
        if (has_rs) {
            rs = (r < kS) ? ro.s_rs[r] : 0.0F;
        } else {
            const float sq = shfl_sum<4>(bf8_sq(raw));
            if (r < kS) {
                rs = rsqrtf(sq * kInvD + eps);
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
        if constexpr (kWriteDst) {
            if (r < kS) {
                dv[r * kOTiles + swiz_d(r, rc)] = scale_bf8(raw, rs, g0, g1);
            } else if constexpr (kZeroPad) {
                if (r < kRows) {
                    dv[r * kOTiles + swiz_d(r, rc)] = uint4{};
                }
            }
        }
    }
}

__device__ __forceinline__ void load_q_norm_smem(
    FragA& fa,
    const Bf16* s_raw,
    const float* s_rs,
    const float* s_qg
) noexcept {
    const int tid = static_cast<int>(threadIdx.x);
    const int ln = tid & 31;
    const int gc = ln & 3;
    const int r0 = (tid >> 5) * 16 + (ln >> 2);
    const int r1 = r0 + 8;
    const float rs0 = (r0 < kS) ? s_rs[r0] : 0.0F;
    const float rs1 = (r1 < kS) ? s_rs[r1] : 0.0F;
    const auto* rv = reinterpret_cast<const uint4*>(s_raw);
    const auto* g4 = reinterpret_cast<const float4*>(s_qg);
#pragma unroll
    for (int half = 0; half < kD / 32; ++half) {
        const int cb = half * 4 + gc;
        const float4 g0 = g4[cb * 2];
        const float4 g1 = g4[cb * 2 + 1];
        const uint4 q0 =
            (r0 < kS) ? scale_bf8(rv[r0 * kOTiles + swiz_d(r0, cb)], rs0, g0, g1) : uint4{};
        const uint4 q1 =
            (r1 < kS) ? scale_bf8(rv[r1 * kOTiles + swiz_d(r1, cb)], rs1, g0, g1) : uint4{};
        quad_to_frag_a(fa, half * 2, gc, q0, q1);
    }
}

__device__ __forceinline__ void dg_bf2(
    U32 d,
    U32 rw,
    U32 g,
    U32& dr,
    U32& dg,
    float& acc
) noexcept {
    const float2 df = u2f2(d);
    const float2 rf = u2f2(rw);
    const float2 gf = u2f2(g);
    const float s0 = fsig(gf.x);
    const float s1 = fsig(gf.y);
    const float r0 = df.x * s0;
    const float r1 = df.y * s1;
    const float p0 = r0 * rf.x;
    const float p1 = r1 * rf.y;
    acc += p0 + p1;
    dr = pack_bf16x2(r0, r1);
    dg = pack_bf16x2(p0 * (1.0F - s0), p1 * (1.0F - s1));
}

__device__ __forceinline__ U32 lds_u32(U32 smem_addr) noexcept {
    U32 v = 0U;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(smem_addr));
    return v;
}

__device__ __forceinline__ float2 lds_f2(U32 smem_addr) noexcept {
    float2 v{};
    asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(v.x), "=f"(v.y) : "r"(smem_addr));
    return v;
}

}  // namespace hydra3::v72::gh200::attn_detail
