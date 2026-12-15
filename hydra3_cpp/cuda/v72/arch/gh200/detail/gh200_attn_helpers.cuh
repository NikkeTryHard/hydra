#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "detail/attn_common.cuh"
#include "v72/arch/gh200/detail/gh200_ptx.cuh"

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900) && \
    (defined(__CUDA_ARCH_FEAT_SM90_ALL) ||              \
     (defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH_SPECIFIC__ == 900)))
#define HYDRA3_V72_GH200_HAS_WGMMA 1
#else
#define HYDRA3_V72_GH200_HAS_WGMMA 0
#endif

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

#if HYDRA3_V72_GH200_HAS_WGMMA

// Hopper B128 swizzle descriptor high bits (1024B-aligned SMEM base -> base_offset=0, sbo=64):
//   K-major  (Layout_K_SW128_Atom<bf16>):  lbo=1, sbo=64, type=1 (B128) -> 0x4000004000010000ULL
//   MN-major (Layout_MN_SW128_Atom<bf16>): lbo=0, sbo=64, type=1 (B128) -> 0x4000004000000000ULL
inline constexpr U64 kDescHiB128K = 0x4000004000010000ULL;
inline constexpr U64 kDescHiB128MN = 0x4000004000000000ULL;

__device__ __forceinline__ void fence_proxy_async_cta() noexcept {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}

__device__ __forceinline__ void wgmma_fence() noexcept {
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void wgmma_commit_group() noexcept {
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void wgmma_wait_group_0() noexcept {
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
}

template <int kN>
__device__ __forceinline__ void wgmma_fence_f32(float (&acc)[kN]) noexcept {
#pragma unroll
    for (int i = 0; i < kN; ++i) {
        asm volatile("" : "+f"(acc[i])::"memory");
    }
}

template <int kN>
__device__ __forceinline__ void wgmma_fence_u4(uint4 (&a)[kN]) noexcept {
#pragma unroll
    for (int i = 0; i < kN; ++i) {
        asm volatile("" : "+r"(a[i].x), "+r"(a[i].y), "+r"(a[i].z), "+r"(a[i].w)::"memory");
    }
}

__device__ __forceinline__ U64 make_wgmma_desc_k128b(const void* smem_ptr) noexcept {
    const U32 addr = static_cast<U32>(__cvta_generic_to_shared(smem_ptr));
    return kDescHiB128K | static_cast<U64>((addr & 0x3FFFFU) >> 4U);
}

__device__ __forceinline__ U64 make_wgmma_desc_mn128b(const void* smem_ptr) noexcept {
    const U32 addr = static_cast<U32>(__cvta_generic_to_shared(smem_ptr));
    return kDescHiB128MN | static_cast<U64>((addr & 0x3FFFFU) >> 4U);
}

template <int kScaleD>
__device__ __forceinline__ void wgmma_m64n40k16_rs_k_atom(
    float (&d)[20],
    uint4 a,
    U64 desc_b
) noexcept {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, "
        "{%20,%21,%22,%23}, %24, %25, 1, 1, 0;\n"
        : "+f"(d[0]),
          "+f"(d[1]),
          "+f"(d[2]),
          "+f"(d[3]),
          "+f"(d[4]),
          "+f"(d[5]),
          "+f"(d[6]),
          "+f"(d[7]),
          "+f"(d[8]),
          "+f"(d[9]),
          "+f"(d[10]),
          "+f"(d[11]),
          "+f"(d[12]),
          "+f"(d[13]),
          "+f"(d[14]),
          "+f"(d[15]),
          "+f"(d[16]),
          "+f"(d[17]),
          "+f"(d[18]),
          "+f"(d[19])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(desc_b), "n"(kScaleD)
    );
}

template <int kScaleD>
__device__ __forceinline__ void wgmma_m64n64k16_rs_mn_atom(
    float (&d)[32],
    uint4 a,
    U64 desc_b
) noexcept {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
        "{%32,%33,%34,%35}, %36, %37, 1, 1, 1;\n"
        : "+f"(d[0]),
          "+f"(d[1]),
          "+f"(d[2]),
          "+f"(d[3]),
          "+f"(d[4]),
          "+f"(d[5]),
          "+f"(d[6]),
          "+f"(d[7]),
          "+f"(d[8]),
          "+f"(d[9]),
          "+f"(d[10]),
          "+f"(d[11]),
          "+f"(d[12]),
          "+f"(d[13]),
          "+f"(d[14]),
          "+f"(d[15]),
          "+f"(d[16]),
          "+f"(d[17]),
          "+f"(d[18]),
          "+f"(d[19]),
          "+f"(d[20]),
          "+f"(d[21]),
          "+f"(d[22]),
          "+f"(d[23]),
          "+f"(d[24]),
          "+f"(d[25]),
          "+f"(d[26]),
          "+f"(d[27]),
          "+f"(d[28]),
          "+f"(d[29]),
          "+f"(d[30]),
          "+f"(d[31])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(desc_b), "n"(kScaleD)
    );
}

template <int kScaleD>
__device__ __forceinline__ void wgmma_m64n64k16_ss_mn_atom(
    float (&d)[32],
    U64 desc_a,
    U64 desc_b
) noexcept {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
        "%32, %33, %34, 1, 1, 1, 1;\n"
        : "+f"(d[0]),
          "+f"(d[1]),
          "+f"(d[2]),
          "+f"(d[3]),
          "+f"(d[4]),
          "+f"(d[5]),
          "+f"(d[6]),
          "+f"(d[7]),
          "+f"(d[8]),
          "+f"(d[9]),
          "+f"(d[10]),
          "+f"(d[11]),
          "+f"(d[12]),
          "+f"(d[13]),
          "+f"(d[14]),
          "+f"(d[15]),
          "+f"(d[16]),
          "+f"(d[17]),
          "+f"(d[18]),
          "+f"(d[19]),
          "+f"(d[20]),
          "+f"(d[21]),
          "+f"(d[22]),
          "+f"(d[23]),
          "+f"(d[24]),
          "+f"(d[25]),
          "+f"(d[26]),
          "+f"(d[27]),
          "+f"(d[28]),
          "+f"(d[29]),
          "+f"(d[30]),
          "+f"(d[31])
        : "l"(desc_a), "l"(desc_b), "n"(kScaleD)
    );
}

// A[64,64] (regs) @ B[40,64]^T (128B-swizzled SMEM, K-major) -> D[64,40] (20 float regs).
__device__ __forceinline__ void wgmma_nt_64x40(float (&d)[20], FragA& a, const Bf16* sb) noexcept {
    const U64 db = make_wgmma_desc_k128b(sb);
    wgmma_fence_f32(d);
    wgmma_fence_u4(a);
    wgmma_fence();
    wgmma_m64n40k16_rs_k_atom<0>(d, a[0], db + 0ULL);
    wgmma_m64n40k16_rs_k_atom<1>(d, a[1], db + 2ULL);
    wgmma_m64n40k16_rs_k_atom<1>(d, a[2], db + 4ULL);
    wgmma_m64n40k16_rs_k_atom<1>(d, a[3], db + 6ULL);
    wgmma_commit_group();
    wgmma_wait_group_0();
    wgmma_fence_f32(d);
    wgmma_fence_u4(a);
}

// A[64,48] (regs) @ B[48,64] (128B-swizzled SMEM, MN-major) -> D[64,64] (32 float regs).
__device__ __forceinline__ void wgmma_pv_64x64(float (&d)[32], FragP& a, const Bf16* sb) noexcept {
    const U64 db = make_wgmma_desc_mn128b(sb);
    wgmma_fence_f32(d);
    wgmma_fence_u4(a);
    wgmma_fence();
    wgmma_m64n64k16_rs_mn_atom<0>(d, a[0], db + 0ULL);
    wgmma_m64n64k16_rs_mn_atom<1>(d, a[1], db + 128ULL);
    wgmma_m64n64k16_rs_mn_atom<1>(d, a[2], db + 256ULL);
    wgmma_commit_group();
    wgmma_wait_group_0();
    wgmma_fence_f32(d);
    wgmma_fence_u4(a);
}

// A^T[64,48] (A[48,64] SMEM, MN-major) @ B[48,64] (SMEM, MN-major) -> D[64,64] (32 float regs).
__device__ __forceinline__ void wgmma_tn_64x64(
    float (&d)[32],
    const Bf16* sa,
    const Bf16* sb
) noexcept {
    const U64 da = make_wgmma_desc_mn128b(sa);
    const U64 db = make_wgmma_desc_mn128b(sb);
    wgmma_fence_f32(d);
    wgmma_fence();
    wgmma_m64n64k16_ss_mn_atom<0>(d, da + 0ULL, db + 0ULL);
    wgmma_m64n64k16_ss_mn_atom<1>(d, da + 128ULL, db + 128ULL);
    wgmma_m64n64k16_ss_mn_atom<1>(d, da + 256ULL, db + 256ULL);
    wgmma_commit_group();
    wgmma_wait_group_0();
    wgmma_fence_f32(d);
}

// Stores FragP [48,48] into [48,64] B128-swizzled SMEM with cols 48..63 explicitly zeroed.
__device__ __forceinline__ void store_p_48x64(Bf16* sp, const FragP& a) noexcept {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    if (warp < 3) {
        const int sr = warp * 16 + (tid & 15);
        const int co = (tid & 31) >> 4;
#pragma unroll
        for (int kk = 0; kk < kPSteps; ++kk) {
            Bf16* p = sp + sr * kD + swiz_d(sr, kk * 2 + co) * 8;
            stmatrix_x4(p, a[kk].x, a[kk].y, a[kk].z, a[kk].w);
        }
        Bf16* pz = sp + sr * kD + swiz_d(sr, 6 + co) * 8;
        stmatrix_x4(pz, 0U, 0U, 0U, 0U);
    }
}

__device__ __forceinline__ void store_o32_bf16(
    const float (&o)[32],
    Bf16* bdst,
    Sz base,
    Sz st
) noexcept {
    const int tid = static_cast<int>(threadIdx.x);
    const int ln = tid & 31;
    const int gc = ln & 3;
    const int r0 = (tid >> 5) * 16 + (ln >> 2);
    const int r1 = r0 + 8;
    Bf16* dst = bdst + base;
    const U32 st32 = static_cast<U32>(st);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        U32 bf0[4];
        U32 bf1[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int b = (half * 4 + j) * 4;
            bf0[j] = pack_bf16x2(o[b + 0], o[b + 1]);
            bf1[j] = pack_bf16x2(o[b + 2], o[b + 3]);
        }
        const U32 col32 = static_cast<U32>((half * 4 + gc) * 8);
        st_quad(
            dst,
            static_cast<Sz>(static_cast<U32>(r0) * st32 + col32),
            static_cast<Sz>(static_cast<U32>(r1) * st32 + col32),
            make_int3(r0, r1, gc),
            bf0,
            bf1
        );
    }
}

// In-place fused QK-RMSNorm backward directly over WGMMA o[32] (STACK: 0, zero extra dg arrays).
template <bool kIsK>
__device__ __forceinline__ void bwd_qk_norm_from_o32(
    float (&o)[32],
    const QkNormBwdArgs& args,
    float& reg_dg0,
    float& reg_dg1
) noexcept {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int ln = tid & 31;
    const int row_grp = ln >> 2;
    const int gc = ln & 3;
    const int r0 = warp * 16 + row_grp;
    const int r1 = r0 + 8;
    const bool has_r0 = (r0 < kS);
    const bool has_r1 = (r1 < kS);
    const float rs0 = has_r0 ? args.s_rs[r0] : 0.0F;
    const float rs1 = has_r1 ? args.s_rs[r1] : 0.0F;
    const U32 row_base = static_cast<U32>(__cvta_generic_to_shared(args.s_raw)) +
        static_cast<U32>((has_r0 ? r0 : 0) * 128 + gc * 4);
    const U32 g_base =
        static_cast<U32>(__cvta_generic_to_shared(args.s_g)) + static_cast<U32>(gc * 8);

    float dot0 = 0.0F;
    float dot1 = 0.0F;
#pragma unroll
    for (int tj = 0; tj < kOTiles; ++tj) {
        const U32 x_addr = row_base + static_cast<U32>((row_grp ^ tj) << 4);
        const float2 x0 = has_r0 ? u2f2(lds_u32(x_addr)) : make_float2(0.0F, 0.0F);
        const float2 x1 = has_r1 ? u2f2(lds_u32(x_addr + 1024U)) : make_float2(0.0F, 0.0F);
        const float2 gv = lds_f2(g_base + static_cast<U32>(tj * 32));
        const int b = tj * 4;
        const float o0 = o[b + 0];
        const float o1 = o[b + 1];
        const float o2 = o[b + 2];
        const float o3 = o[b + 3];

        const float dg0x = o0 * gv.x;
        const float dg0y = o1 * gv.y;
        const float dg1x = o2 * gv.x;
        const float dg1y = o3 * gv.y;
        o[b + 0] = dg0x;
        o[b + 1] = dg0y;
        o[b + 2] = dg1x;
        o[b + 3] = dg1y;
        dot0 = fmaf(dg0x, x0.x, fmaf(dg0y, x0.y, dot0));
        dot1 = fmaf(dg1x, x1.x, fmaf(dg1y, x1.y, dot1));

        if (args.do_gamma) {
            float g0 = fmaf(rs0, o0 * x0.x, rs1 * o2 * x1.x);
            float g1 = fmaf(rs0, o1 * x0.y, rs1 * o3 * x1.y);
            g0 += __shfl_xor_sync(kFullMask, g0, 4);
            g0 += __shfl_xor_sync(kFullMask, g0, 8);
            g0 += __shfl_xor_sync(kFullMask, g0, 16);
            g1 += __shfl_xor_sync(kFullMask, g1, 4);
            g1 += __shfl_xor_sync(kFullMask, g1, 8);
            g1 += __shfl_xor_sync(kFullMask, g1, 16);
            if (row_grp == tj) {
                reg_dg0 += g0;
                reg_dg1 += g1;
            }
        }
    }

    dot0 = shfl_sum<2>(dot0);
    dot1 = shfl_sum<2>(dot1);
    const float cc0 = (dot0 * kInvD) * rs0 * rs0;
    const float cc1 = (dot1 * kInvD) * rs1 * rs1;

    const BatchLayout hl = make_layout(args.b, args.h, args.heads);
    Bf16* out_base = args.out + (kIsK ? hl.ko : hl.qo);
    const U32 qs32 = static_cast<U32>(hl.qs);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        U32 bf0[4];
        U32 bf1[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int tj = half * 4 + j;
            const U32 x_addr = row_base + static_cast<U32>((row_grp ^ tj) << 4);
            const float2 x0 = has_r0 ? u2f2(lds_u32(x_addr)) : make_float2(0.0F, 0.0F);
            const float2 x1 = has_r1 ? u2f2(lds_u32(x_addr + 1024U)) : make_float2(0.0F, 0.0F);
            const int b = tj * 4;
            bf0[j] =
                pack_bf16x2(fmaf(-cc0, x0.x, o[b + 0]) * rs0, fmaf(-cc0, x0.y, o[b + 1]) * rs0);
            bf1[j] =
                pack_bf16x2(fmaf(-cc1, x1.x, o[b + 2]) * rs1, fmaf(-cc1, x1.y, o[b + 3]) * rs1);
        }
        const U32 col32 = static_cast<U32>((half * 4 + gc) * 8);
        st_quad(
            out_base,
            static_cast<Sz>(static_cast<U32>(r0) * qs32 + col32),
            static_cast<Sz>(static_cast<U32>(r1) * qs32 + col32),
            make_int3(r0, r1, gc),
            bf0,
            bf1
        );
    }
}

#else  // Non-sm_90a fallback: verified Ampere mma.sync.m16n8k16 path (4-warp safe).

__device__ __forceinline__ void load_tr_p(FragP& a, const Bf16* sp) noexcept {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    if (warp < 3) {
        const int ln = tid & 31;
        const int tr_r = ((ln & 16) >> 1) + (ln & 7);
        const int tr_t = warp * 2 + ((ln & 8) >> 3);
#pragma unroll
        for (int kk = 0; kk < kPSteps; ++kk) {
            const int sr = kk * 16 + tr_r;
            const Bf16* p = sp + sr * kPad + (tr_t ^ ((sr >> 2) & 1)) * 8;
            ldmatrix_x4_trans(a[kk].x, a[kk].y, a[kk].z, a[kk].w, p);
        }
    } else {
#pragma unroll
        for (int kk = 0; kk < kPSteps; ++kk) {
            a[kk] = uint4{};
        }
    }
}

__device__ __forceinline__ void store_p(Bf16* sp, const FragP& a) noexcept {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    if (warp < 3) {
        const int r = warp * 16 + (tid & 15);
        const int to = (tid & 31) >> 4;
#pragma unroll
        for (int kk = 0; kk < kPSteps; ++kk) {
            Bf16* p = sp + r * kPad + ((kk * 2 + to) ^ ((r >> 2) & 1)) * 8;
            stmatrix_x4(p, a[kk].x, a[kk].y, a[kk].z, a[kk].w);
        }
    }
}

__device__ __forceinline__ void gemm_nt(float* d, const FragA& a, const Bf16* sb, int t) noexcept {
    const int ln = static_cast<int>(threadIdx.x) & 31;
    const int kr = t * 8 + (ln & 7);
    const int co = (ln >> 3) & 1;
    d[0] = d[1] = d[2] = d[3] = 0.0F;
#pragma unroll
    for (int kk = 0; kk < kKSteps; ++kk) {
        U32 b[2];
        ldmatrix_x2(b[0], b[1], sb + kr * kD + swiz_d(kr, kk * 2 + co) * 8);
        const uint4 ak = a[kk];
        mma_m16n8k16_bf16(d[0], d[1], d[2], d[3], ak.x, ak.y, ak.z, ak.w, b[0], b[1]);
    }
}

__device__ __forceinline__ void gemm_pv(float* d, const FragP& a, const Bf16* sb, int tj) noexcept {
    const int lr = static_cast<int>(threadIdx.x) & 15;
    d[0] = d[1] = d[2] = d[3] = 0.0F;
#pragma unroll
    for (int kk = 0; kk < kPSteps; ++kk) {
        U32 b[2];
        const int br = kk * 16 + lr;
        const int sr = (br < kSmemRows) ? br : (kSmemRows - 1);
        ldmatrix_x2_trans(b[0], b[1], sb + sr * kD + swiz_d(sr, tj) * 8);
        const uint4 ak = a[kk];
        mma_m16n8k16_bf16(d[0], d[1], d[2], d[3], ak.x, ak.y, ak.z, ak.w, b[0], b[1]);
    }
}

__device__ __forceinline__ void mma_store_bf16(
    const Bf16* sb,
    const FragP& a,
    Bf16* bdst,
    Sz base,
    Sz st
) noexcept {
    const int tid = static_cast<int>(threadIdx.x);
    const int ln = tid & 31;
    const int gc = ln & 3;
    const int r0 = (tid >> 5) * 16 + (ln >> 2);
    const int r1 = r0 + 8;
    Bf16* dst = bdst + base;
    const U32 st32 = static_cast<U32>(st);
#pragma unroll 1
    for (int half = 0; half < kOTiles / 4; ++half) {
        U32 bf0[4];
        U32 bf1[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float o[4];
            gemm_pv(o, a, sb, half * 4 + j);
            bf0[j] = pack_bf16x2(o[0], o[1]);
            bf1[j] = pack_bf16x2(o[2], o[3]);
        }
        const U32 col32 = static_cast<U32>((half * 4 + gc) * 8);
        st_quad(
            dst,
            static_cast<Sz>(static_cast<U32>(r0) * st32 + col32),
            static_cast<Sz>(static_cast<U32>(r1) * st32 + col32),
            make_int3(r0, r1, gc),
            bf0,
            bf1
        );
    }
}

template <bool kStoreDs, bool kIsK>
__device__ __forceinline__ void mma_bwd_qk_norm_reg(
    const FragP& a,
    const QkNormBwdArgs& args,
    float& reg_dg0,
    float& reg_dg1
) noexcept {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int ln = tid & 31;
    const int row_grp = ln >> 2;
    const int gc = ln & 3;
    const int r0 = warp * 16 + row_grp;
    const int r1 = r0 + 8;
    const bool has_r0 = (r0 < kS);
    const bool has_r1 = (r1 < kS);
    const float rs0 = has_r0 ? args.s_rs[r0] : 0.0F;
    const float rs1 = has_r1 ? args.s_rs[r1] : 0.0F;
    const U32 row_base = static_cast<U32>(__cvta_generic_to_shared(args.s_raw)) +
        static_cast<U32>((has_r0 ? r0 : 0) * 128 + gc * 4);
    const U32 g_base =
        static_cast<U32>(__cvta_generic_to_shared(args.s_g)) + static_cast<U32>(gc * 8);

    float2 dg_r0[kOTiles];
    float2 dg_r1[kOTiles];
    float dot0 = 0.0F;
    float dot1 = 0.0F;

#pragma unroll
    for (int tj = 0; tj < kOTiles; ++tj) {
        float o[4];
        gemm_pv(o, a, args.sb_ds->mat, tj);
        const U32 x_addr = row_base + static_cast<U32>((row_grp ^ tj) << 4);
        const float2 x0 = has_r0 ? u2f2(lds_u32(x_addr)) : make_float2(0.0F, 0.0F);
        const float2 x1 = has_r1 ? u2f2(lds_u32(x_addr + 1024U)) : make_float2(0.0F, 0.0F);
        const float2 gv = lds_f2(g_base + static_cast<U32>(tj * 32));

        const float2 dg0 = make_float2(o[0] * gv.x, o[1] * gv.y);
        const float2 dg1 = make_float2(o[2] * gv.x, o[3] * gv.y);
        dg_r0[tj] = dg0;
        dg_r1[tj] = dg1;
        dot0 = fmaf(dg0.x, x0.x, fmaf(dg0.y, x0.y, dot0));
        dot1 = fmaf(dg1.x, x1.x, fmaf(dg1.y, x1.y, dot1));

        if (args.do_gamma) {
            float g0 = fmaf(rs0, o[0] * x0.x, rs1 * o[2] * x1.x);
            float g1 = fmaf(rs0, o[1] * x0.y, rs1 * o[3] * x1.y);
            g0 += __shfl_xor_sync(kFullMask, g0, 4);
            g0 += __shfl_xor_sync(kFullMask, g0, 8);
            g0 += __shfl_xor_sync(kFullMask, g0, 16);
            g1 += __shfl_xor_sync(kFullMask, g1, 4);
            g1 += __shfl_xor_sync(kFullMask, g1, 8);
            g1 += __shfl_xor_sync(kFullMask, g1, 16);
            if (row_grp == tj) {
                reg_dg0 += g0;
                reg_dg1 += g1;
            }
        }
    }

    dot0 = shfl_sum<2>(dot0);
    dot1 = shfl_sum<2>(dot1);
    const float cc0 = (dot0 * kInvD) * rs0 * rs0;
    const float cc1 = (dot1 * kInvD) * rs1 * rs1;

    if constexpr (kStoreDs) {
        __syncthreads();
        store_p(args.sb_ds->pmat, a);
    }

    const BatchLayout hl = make_layout(args.b, args.h, args.heads);
    Bf16* out_base = args.out + (kIsK ? hl.ko : hl.qo);
    const U32 qs32 = static_cast<U32>(hl.qs);
#pragma unroll
    for (int half = 0; half < kOTiles / 4; ++half) {
        U32 bf0[4];
        U32 bf1[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int tj = half * 4 + j;
            const U32 x_addr = row_base + static_cast<U32>((row_grp ^ tj) << 4);
            const float2 x0 = has_r0 ? u2f2(lds_u32(x_addr)) : make_float2(0.0F, 0.0F);
            const float2 x1 = has_r1 ? u2f2(lds_u32(x_addr + 1024U)) : make_float2(0.0F, 0.0F);
            const float2 dg0 = dg_r0[tj];
            const float2 dg1 = dg_r1[tj];
            bf0[j] = pack_bf16x2(fmaf(-cc0, x0.x, dg0.x) * rs0, fmaf(-cc0, x0.y, dg0.y) * rs0);
            bf1[j] = pack_bf16x2(fmaf(-cc1, x1.x, dg1.x) * rs1, fmaf(-cc1, x1.y, dg1.y) * rs1);
        }
        const U32 col32 = static_cast<U32>((half * 4 + gc) * 8);
        st_quad(
            out_base,
            static_cast<Sz>(static_cast<U32>(r0) * qs32 + col32),
            static_cast<Sz>(static_cast<U32>(r1) * qs32 + col32),
            make_int3(r0, r1, gc),
            bf0,
            bf1
        );
    }
}

#endif  // HYDRA3_V72_GH200_HAS_WGMMA

}  // namespace hydra3::v72::gh200::attn_detail
