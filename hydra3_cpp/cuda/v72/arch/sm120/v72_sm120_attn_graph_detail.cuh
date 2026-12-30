#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "detail/attn_common.cuh"
#include "hydra3/v72/arch/sm120_opt.hpp"
#include "shared/attn_math_common.cuh"

namespace hydra3::v72::sm120::attn_graph_detail {

using namespace hydra3::kernels::detail;
using Bf16 = __nv_bfloat16;
using Sz = std::size_t;
using U32 = std::uint32_t;

#define V72_SM120_DEV __device__ __forceinline__

constexpr int kS = 39;
constexpr int kD = 64;
constexpr int kWarps = 3;
constexpr int kThreads = kWarps * 32;
constexpr int kPad = 48;
constexpr int kSmemRows = 40;
constexpr int kNTiles = (kS + 7) / 8;
constexpr int kKSteps = kD / 16;
constexpr int kPSteps = kPad / 16;
constexpr int kOTiles = kD / 8;
constexpr int kEdges = 16;
constexpr float kScale = 0.125F;
constexpr float kLog2E = 1.4426950408889634074F;

using FragA = uint4[kKSteps];
using FragP = uint4[kPSteps];

struct HeadLayout {
    int h;
    Sz w;
    Sz no;
    Sz go;
    Sz vo;
    Sz lo;
};

union Bf16Alias {
    Bf16 mat[kSmemRows * kD];
    Bf16 pmat[kPad * kPad];
    // Reused after ds_tile (while s_v is dead, before store_p(pa)): 3 * 16 * 16 * 4 = 3,072 B <= 5,120 B!
    float s_db[kWarps][kEdges][16];
};

struct alignas(128) AttnFwdSmemSm120 {
    Bf16 sk[kSmemRows * kD];
    Bf16 sv[kSmemRows * kD];
    float s_bgraph[kEdges];
};

struct alignas(128) AttnBwdSmemSm120 {
    Bf16 sdo[kSmemRows * kD];
    Bf16Alias u_k_ds;
    Bf16Alias u_v_p_q;
    float s_bgraph_l2[kEdges];
};

__host__ __device__ __forceinline__ constexpr Sz sz(int x) noexcept {
    return static_cast<Sz>(x);
}

template <typename Dst, typename Val>
V72_SM120_DEV void st_if(bool ok, Dst* base, Sz off, Val val) noexcept {
    if (ok) {
        *reinterpret_cast<Val*>(base + off) = val;
    }
}

V72_SM120_DEV HeadLayout make_head_layout(int heads) noexcept {
    const int bh = static_cast<int>(blockIdx.x);
    const int b = bh / heads;
    const int h = bh - b * heads;
    const Sz w = sz(heads) * sz(kD);
    const Sz qs = 4U * w;
    const Sz ho = sz(h) * sz(kD);
    const Sz bt = sz(b) * sz(kS);
    return {h, w, bt * w + ho, bt * qs + w + ho, bt * qs + 3U * w + ho, sz(bh) * kS};
}

V72_SM120_DEV float edge_bias_smem(const float* s_bg, bool has_bg, int r, int c) noexcept {
    if (!has_bg || r >= kS || c >= kS) {
        return 0.0F;
    }
    const int e = static_cast<int>(hydra3::kernels::v8::detail::graph_edge_type_39x39(r, c));
    return s_bg[e];
}

V72_SM120_DEV int swiz_d(int r, int c) noexcept {
    return c ^ (r & 7);
}

V72_SM120_DEV float fsig(float z) noexcept {
    return __frcp_rn(1.0F + fast_exp2f(-z * kLog2E));
}

template <int kStart>
V72_SM120_DEV float shfl_sum(float x) noexcept {
#pragma unroll
    for (int d = kStart; d > 0; d >>= 1) {
        x += __shfl_xor_sync(kFullMask, x, d);
    }
    return x;
}

V72_SM120_DEV float2 u2f2(U32 u) noexcept {
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
}

V72_SM120_DEV void load_mat_smem(Bf16* dst, const Bf16* bp, Sz base, Sz st) noexcept {
    auto* dv = reinterpret_cast<uint4*>(dst);
#pragma unroll 1
    for (int i = static_cast<int>(threadIdx.x); i < kSmemRows * kOTiles; i += kThreads) {
        const int r = i >> 3;
        const int c = i & 7;
        const Sz off = base + sz(r) * st + sz(c * 8);
        dv[r * kOTiles + swiz_d(r, c)] =
            (r < kS) ? *reinterpret_cast<const uint4*>(bp + off) : uint4{};
    }
}

V72_SM120_DEV void load_a_global(FragA& a, const Bf16* bp, Sz base, Sz st, int3 rc) noexcept {
#pragma unroll
    for (int half = 0; half < kD / 32; ++half) {
        const Sz qb = base + sz((half * 4 + rc.z) * 8);
        uint4 q0 = (rc.x < kS) ? *reinterpret_cast<const uint4*>(bp + qb + sz(rc.x) * st) : uint4{};
        uint4 q1 = (rc.y < kS) ? *reinterpret_cast<const uint4*>(bp + qb + sz(rc.y) * st) : uint4{};
        transpose_4x4_u32_quad(rc.z, q0.x, q0.y, q0.z, q0.w);
        transpose_4x4_u32_quad(rc.z, q1.x, q1.y, q1.z, q1.w);
        a[half * 2] = {q0.x, q1.x, q0.y, q1.y};
        a[half * 2 + 1] = {q0.z, q1.z, q0.w, q1.w};
    }
}

V72_SM120_DEV void load_a_frags(FragA& a, const Bf16* sm) noexcept {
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

V72_SM120_DEV void load_tr_p(FragP& a, const Bf16* sp) noexcept {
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

V72_SM120_DEV void store_p(Bf16* sp, const FragP& a) noexcept {
    const int tid = static_cast<int>(threadIdx.x);
    const int r = (tid >> 5) * 16 + (tid & 15);
    const int to = (tid & 31) >> 4;
#pragma unroll
    for (int kk = 0; kk < kPSteps; ++kk) {
        Bf16* p = sp + r * kPad + ((kk * 2 + to) ^ ((r >> 2) & 1)) * 8;
        stmatrix_x4(p, a[kk].x, a[kk].y, a[kk].z, a[kk].w);
    }
}

V72_SM120_DEV void gemm_nt(float* d, const FragA& a, const Bf16* sb, int t) noexcept {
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

V72_SM120_DEV void gemm_pv(float* d, const FragP& a, const Bf16* sb, int tj) noexcept {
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

V72_SM120_DEV void mma_store_bf16(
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
#pragma unroll 1
    for (int half = 0; half < kOTiles / 4; ++half) {
        U32 bf0[4];
        U32 bf1[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int tj = half * 4 + j;
            float o[4];
            gemm_pv(o, a, sb, tj);
            bf0[j] = pack_bf16x2(o[0], o[1]);
            bf1[j] = pack_bf16x2(o[2], o[3]);
        }
        transpose_4x4_u32_quad(gc, bf0[0], bf0[1], bf0[2], bf0[3]);
        transpose_4x4_u32_quad(gc, bf1[0], bf1[1], bf1[2], bf1[3]);
        const Sz col = sz((half * 4 + gc) * 8);
        st_if(r0 < kS, bdst, base + sz(r0) * st + col, uint4{bf0[0], bf0[1], bf0[2], bf0[3]});
        st_if(r1 < kS, bdst, base + sz(r1) * st + col, uint4{bf1[0], bf1[1], bf1[2], bf1[3]});
    }
}

V72_SM120_DEV void dg_bf2(U32 d, U32 rw, U32 g, U32& dr, U32& dg, float& acc) noexcept {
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

}  // namespace hydra3::v72::sm120::attn_graph_detail
