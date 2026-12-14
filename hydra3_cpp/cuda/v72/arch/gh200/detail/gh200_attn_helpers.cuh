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

inline constexpr int kS = 39;
inline constexpr int kD = 64;
inline constexpr int kWarps = 3;
inline constexpr int kThreads = kWarps * 32;
inline constexpr int kPad = 48;
inline constexpr int kSmemRows = 40;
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
inline constexpr int kFwdMinBlocks = 9;
inline constexpr int kBwdMinBlocks = 4;
#else
inline constexpr int kFwdMinBlocks = 4;
inline constexpr int kBwdMinBlocks = 2;
#endif

using FragA = uint4[kKSteps];
using FragP = uint4[kPSteps];

union Bf16Alias {
    Bf16 mat[kSmemRows * kD];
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

__device__ __forceinline__ void load_mat_async(
    Bf16* dst,
    const Bf16* src,
    Sz base,
    Sz st
) noexcept {
    auto* dv = reinterpret_cast<uint4*>(dst);
#pragma unroll 1
    for (int i = static_cast<int>(threadIdx.x); i < kSmemRows * kOTiles; i += kThreads) {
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

__device__ __forceinline__ void load_a_frags(FragA& a, const Bf16* sm) noexcept {
    const int tid = static_cast<int>(threadIdx.x);
    const int r = (tid >> 5) * 16 + (tid & 15);
    const int sr = (r < kSmemRows) ? r : (kSmemRows - 1);
    const int co = (tid & 31) >> 4;
#pragma unroll
    for (int kk = 0; kk < kKSteps; ++kk) {
        const Bf16* p = sm + sr * kD + swiz_d(sr, kk * 2 + co) * 8;
        ldmatrix_x4(a[kk].x, a[kk].y, a[kk].z, a[kk].w, p);
    }
}

__device__ __forceinline__ void store_frag_a_tile(Bf16* sm, int kk, uint4 f) noexcept {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int ln = tid & 31;
    if (warp < 2) {
        const int sr = warp * 16 + (ln & 15);
        const int co = ln >> 4;
        Bf16* p = sm + sr * kD + swiz_d(sr, kk * 2 + co) * 8;
        stmatrix_x4(p, f.x, f.y, f.z, f.w);
    } else {
        const int sr = 32 + (ln & 7);
        const int co = (ln >> 3) & 1;
        Bf16* p = sm + sr * kD + swiz_d(sr, kk * 2 + co) * 8;
        ptx::stmatrix_x2(p, f.x, f.z);
    }
}

__device__ __forceinline__ void load_tr_p(FragP& a, const Bf16* sp) noexcept {
    const int tid = static_cast<int>(threadIdx.x);
    const int ln = tid & 31;
    const int tr_r = ((ln & 16) >> 1) + (ln & 7);
    const int tr_t = (tid >> 5) * 2 + ((ln & 8) >> 3);
#pragma unroll
    for (int kk = 0; kk < kPSteps; ++kk) {
        const int sr = kk * 16 + tr_r;
        const Bf16* p = sp + sr * kPad + (tr_t ^ ((sr >> 2) & 1)) * 8;
        ldmatrix_x4_trans(a[kk].x, a[kk].y, a[kk].z, a[kk].w, p);
    }
}

__device__ __forceinline__ void store_p(Bf16* sp, const FragP& a) noexcept {
    const int tid = static_cast<int>(threadIdx.x);
    const int r = (tid >> 5) * 16 + (tid & 15);
    const int to = (tid & 31) >> 4;
#pragma unroll
    for (int kk = 0; kk < kPSteps; ++kk) {
        Bf16* p = sp + r * kPad + ((kk * 2 + to) ^ ((r >> 2) & 1)) * 8;
        stmatrix_x4(p, a[kk].x, a[kk].y, a[kk].z, a[kk].w);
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

template <bool kWriteDst, bool kZeroPad>
__device__ __forceinline__ void norm_smem(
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
    constexpr int kLim = kZeroPad ? kSmemRows : kS;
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
                if (r < kSmemRows) {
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

// Fused in-register 4-lane quad QK-RMSNorm backward: computes dN = a @ sb, accumulates
// dgamma in 2 persistent registers/thread, and emits coalesced STG.E.128 dQ/dK directly to dqgkv.
template <bool kStoreDs, bool kIsK>
__device__ __forceinline__ void mma_bwd_qk_norm_reg(
    const FragP& a,
    const QkNormBwdArgs& args,
    float& reg_dg0,
    float& reg_dg1
) noexcept {
    const int tid = static_cast<int>(threadIdx.x);
    const int ln = tid & 31;
    const int row_grp = ln >> 2;
    const int gc = ln & 3;
    const bool has_r1 = (tid < 64);
    float rs0 = 0.0F;
    float rs1 = 0.0F;
    U32 row_base = 0U;
    {
        const int r0 = (tid >> 5) * 16 + row_grp;
        rs0 = args.s_rs[r0];
        rs1 = has_r1 ? args.s_rs[r0 + 8] : 0.0F;
        row_base = static_cast<U32>(__cvta_generic_to_shared(args.s_raw)) +
            static_cast<U32>(r0 * 128 + gc * 4);
    }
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
        const U32 raw0 = lds_u32(x_addr);
        const U32 raw1 = has_r1 ? lds_u32(x_addr + 1024U) : 0U;
        const float2 x0 = u2f2(raw0);
        const float2 x1 = u2f2(raw1);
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

    const int r0 = (tid >> 5) * 16 + row_grp;
    const int r1 = r0 + 8;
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
            const U32 raw0 = lds_u32(x_addr);
            const U32 raw1 = has_r1 ? lds_u32(x_addr + 1024U) : 0U;
            const float2 x0 = u2f2(raw0);
            const float2 x1 = u2f2(raw1);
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

}  // namespace hydra3::v72::gh200::attn_detail
