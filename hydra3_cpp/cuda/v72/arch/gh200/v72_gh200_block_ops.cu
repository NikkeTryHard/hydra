#include <cuda_bf16.h>
#include <cuda_runtime.h>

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
constexpr int kArHalfWarps = kArThreads / 16;  // 8 rows/CTA for exact W=384 half-warp path
constexpr int kGh200MaxChunks = 2;  // 2 * 32 * 8 = 512 max width (generic fallback)
constexpr int kGh200MaxSources = 4;  // exact fit for D<=6 (14m/21m/14m_rec ns<=4)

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
    dg0 = fmaf(df.x * xf.x, rstd, dg0);
    dg1 = fmaf(df.y * xf.y, rstd, dg1);
    return f2_to_u32(
        fmaf(-xf.x, coeff, df.x * gf.x * rstd),
        fmaf(-xf.y, coeff, df.y * gf.y * rstd)
    );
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

__device__ __forceinline__ void f8_online_fma(Float8& o, uint4 x, float sa, float sv) {
    const float2 f0 = u32_to_f2(x.x);
    const float2 f1 = u32_to_f2(x.y);
    const float2 f2 = u32_to_f2(x.z);
    const float2 f3 = u32_to_f2(x.w);
    o.v0 = fmaf(sv, f0.x, o.v0 * sa);
    o.v1 = fmaf(sv, f0.y, o.v1 * sa);
    o.v2 = fmaf(sv, f1.x, o.v2 * sa);
    o.v3 = fmaf(sv, f1.y, o.v3 * sa);
    o.v4 = fmaf(sv, f2.x, o.v4 * sa);
    o.v5 = fmaf(sv, f2.y, o.v5 * sa);
    o.v6 = fmaf(sv, f3.x, o.v6 * sa);
    o.v7 = fmaf(sv, f3.y, o.v7 * sa);
}

__device__ __forceinline__ float f8_finish_ar(
    Float8& o,
    float inv_l,
    bool has_le,
    uint4 lv,
    Bf16* ar_dst
) {
    o.v0 *= inv_l;
    o.v1 *= inv_l;
    o.v2 *= inv_l;
    o.v3 *= inv_l;
    o.v4 *= inv_l;
    o.v5 *= inv_l;
    o.v6 *= inv_l;
    o.v7 *= inv_l;
    if (has_le) {
        const float2 l0 = u32_to_f2(lv.x);
        const float2 l1 = u32_to_f2(lv.y);
        const float2 l2 = u32_to_f2(lv.z);
        const float2 l3 = u32_to_f2(lv.w);
        o.v0 += l0.x;
        o.v1 += l0.y;
        o.v2 += l1.x;
        o.v3 += l1.y;
        o.v4 += l2.x;
        o.v5 += l2.y;
        o.v6 += l3.x;
        o.v7 += l3.y;
    }
    if (ar_dst != nullptr) {
        const U32 u0 = f2_to_u32(o.v0, o.v1);
        const U32 u1 = f2_to_u32(o.v2, o.v3);
        const U32 u2 = f2_to_u32(o.v4, o.v5);
        const U32 u3 = f2_to_u32(o.v6, o.v7);
        ptx::st_global_v4_u32(ar_dst, make_uint4(u0, u1, u2, u3));
    }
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
// 1A. Exact Half-Warp W=384 Online-Softmax BlockAttnRes + RMSNorm Fwd (GH200)
//     16 lanes x 3 uint4s = 384 exact -> 0 dead lanes (100% ALU), 6 CTAs/SM,
//     overlapped L1 prefetch of source s+1 across half_warp_sum!
// -----------------------------------------------------------------------------
template <int kNumSrc>
__global__ void __launch_bounds__(kArThreads, 6) v72_block_attnres_rmsnorm_fwd_gh200_w384_kernel(
    BlockAttnResV72Config cfg,
    BlockAttnResRmsNormFwdGh200Views v
) {
    __shared__ const Bf16* s_src[kNumSrc];
    __shared__ uint4 s_q[48];
    __shared__ uint4 s_g[48];
    __shared__ uint4 s_le[48];
    __shared__ float s_logits[kArHalfWarps][kNumSrc];

    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < kNumSrc; ++s) {
            s_src[s] = v.sources_bf16[s];
        }
    }
    if (tid < 48) {
        s_q[tid] = reinterpret_cast<const uint4*>(v.query_bf16)[tid];
        s_g[tid] = reinterpret_cast<const uint4*>(v.rms_gamma_bf16)[tid];
        s_le[tid] = (v.loop_emb_opt != nullptr)
            ? reinterpret_cast<const uint4*>(v.loop_emb_opt)[tid]
            : uint4{};
    }
    __syncthreads();

    const int hw = tid >> 4;  // 0..7
    const int hl = tid & 15;  // 0..15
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
    float m_run = -INFINITY;
    float l_run = 1.0F;

    {
        const auto* sp = reinterpret_cast<const uint4*>(s_src[0] + r_off);
        const uint4 x0 = sp[hl];
        const uint4 x1 = sp[hl + 16];
        const uint4 x2 = sp[hl + 32];
        if constexpr (kNumSrc > 1) {
            const auto* sp_n = reinterpret_cast<const uint4*>(s_src[1] + r_off);
            ptx::prefetch_global_l1(sp_n + hl);
            ptx::prefetch_global_l1(sp_n + hl + 16);
            ptx::prefetch_global_l1(sp_n + hl + 32);
        }
        const float ss = half_warp_sum(sum_sq_u4(x0) + sum_sq_u4(x1) + sum_sq_u4(x2));
        const float dq = half_warp_sum(
            dot_u4(x0, s_q[hl]) + dot_u4(x1, s_q[hl + 16]) + dot_u4(x2, s_q[hl + 32])
        );
        const float rstd = rsqrtf(ss * kInv384 + cfg.eps);
        const float sc = dq * rstd;
        if (hl == 0) {
            s_logits[hw][0] = sc;
            if (v.rstd_out != nullptr) {
                v.rstd_out[s_off] = rstd;
            }
        }
        m_run = sc;
        f8_set_u4(o0, x0);
        f8_set_u4(o1, x1);
        f8_set_u4(o2, x2);
    }

#pragma unroll 1
    for (int s = 1; s < cfg.num_sources; ++s) {
        const auto* sp = reinterpret_cast<const uint4*>(s_src[s] + r_off);
        const uint4 x0 = sp[hl];
        const uint4 x1 = sp[hl + 16];
        const uint4 x2 = sp[hl + 32];
        if (s + 1 < cfg.num_sources) {
            const auto* sp_n = reinterpret_cast<const uint4*>(s_src[s + 1] + r_off);
            ptx::prefetch_global_l1(sp_n + hl);
            ptx::prefetch_global_l1(sp_n + hl + 16);
            ptx::prefetch_global_l1(sp_n + hl + 32);
        }

        const float ss = half_warp_sum(sum_sq_u4(x0) + sum_sq_u4(x1) + sum_sq_u4(x2));
        const float dq = half_warp_sum(
            dot_u4(x0, s_q[hl]) + dot_u4(x1, s_q[hl + 16]) + dot_u4(x2, s_q[hl + 32])
        );
        const float rstd = rsqrtf(ss * kInv384 + cfg.eps);
        const float sc = dq * rstd;
        if (hl == 0) {
            s_logits[hw][s] = sc;
            if (v.rstd_out != nullptr) {
                v.rstd_out[s_off + static_cast<Sz>(s)] = rstd;
            }
        }

        const bool grew = (sc > m_run);
        const float ex = __expf(grew ? (m_run - sc) : (sc - m_run));
        const float sa = grew ? ex : 1.0F;
        const float sv = grew ? 1.0F : ex;
        if (grew) {
            l_run = fmaf(l_run, ex, 1.0F);
            m_run = sc;
        } else {
            l_run += ex;
        }
        f8_online_fma(o0, x0, sa, sv);
        f8_online_fma(o1, x1, sa, sv);
        f8_online_fma(o2, x2, sa, sv);
    }

    const float inv_l = __frcp_rn(l_run);
    if (hl == 0 && v.alpha_out != nullptr) {
#pragma unroll
        for (int s = 0; s < kNumSrc; ++s) {
            v.alpha_out[s_off + static_cast<Sz>(s)] = __expf(s_logits[hw][s] - m_run) * inv_l;
        }
    }

    const bool has_le = (v.loop_emb_opt != nullptr);
    Bf16* ar_base = (v.ar_out_opt != nullptr) ? (v.ar_out_opt + r_off) : nullptr;
    float ss_h = 0.0F;
    ss_h += f8_finish_ar(
        o0,
        inv_l,
        has_le,
        s_le[hl],
        (ar_base != nullptr) ? (ar_base + hl * 8) : nullptr
    );
    ss_h += f8_finish_ar(
        o1,
        inv_l,
        has_le,
        s_le[hl + 16],
        (ar_base != nullptr) ? (ar_base + (hl + 16) * 8) : nullptr
    );
    ss_h += f8_finish_ar(
        o2,
        inv_l,
        has_le,
        s_le[hl + 32],
        (ar_base != nullptr) ? (ar_base + (hl + 32) * 8) : nullptr
    );

    const float ln_rstd = rsqrtf(half_warp_sum(ss_h) * kInv384 + cfg.eps);
    if (hl == 0 && v.ln_rstd_out != nullptr) {
        v.ln_rstd_out[row] = ln_rstd;
    }

    Bf16* ln_dst = v.ln_out_bf16 + r_off;
    f8_store_rms(o0, s_g[hl], ln_rstd, ln_dst + hl * 8);
    f8_store_rms(o1, s_g[hl + 16], ln_rstd, ln_dst + (hl + 16) * 8);
    f8_store_rms(o2, s_g[hl + 32], ln_rstd, ln_dst + (hl + 32) * 8);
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
        __syncwarp();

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
    if (cfg.width == 384 && ptx::al16(v.query_bf16) && ptx::al16(v.rms_gamma_bf16) &&
        ptx::al16(v.ln_out_bf16) && ptx::al16(v.ar_out_opt) && ptx::al16(v.loop_emb_opt)) {
        const unsigned int blocks =
            static_cast<unsigned int>((cfg.rows + kArHalfWarps - 1) / kArHalfWarps);
        switch (cfg.num_sources) {
            case 1:
                v72_block_attnres_rmsnorm_fwd_gh200_w384_kernel<1>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
                return true;
            case 2:
                v72_block_attnres_rmsnorm_fwd_gh200_w384_kernel<2>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
                return true;
            case 3:
                v72_block_attnres_rmsnorm_fwd_gh200_w384_kernel<3>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
                return true;
            case 4:
                v72_block_attnres_rmsnorm_fwd_gh200_w384_kernel<4>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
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
    if (cfg.width == 384 && ptx::al16(v.query_bf16) && ptx::al16(v.d_out_bf16) &&
        ptx::al16(v.d_query_f32_io)) {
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

}  // namespace hydra3::v72::gh200
