#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "detail/attn_common.cuh"
#include "detail/v8_attn_common.cuh"
#include "hydra3/v72/arch/sm120_opt.hpp"

namespace hydra3::v72::sm120 {
namespace {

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

__global__ void __launch_bounds__(kThreads, 5) v72_attn_g1_direct_graph_fwd_sm120_kernel(
    AttnG1GraphConfig cfg,
    AttnG1DirectGraphFwdViews v
) {
    __shared__ AttnFwdSmemSm120 smem;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_col = lane & 3;
    const int q_base_r = warp * 16;
    const int r0 = q_base_r + (lane >> 2);
    const int r1 = r0 + 8;
    const HeadLayout hl = make_head_layout(cfg.heads);
    const Sz qs = 4U * hl.w;
    const bool has_bg = (v.b_graph_bf16 != nullptr);

    if (tid < kEdges) {
        smem.s_bgraph[tid] =
            has_bg ? __bfloat162float(__ldg(v.b_graph_bf16 + sz(hl.h * kEdges + tid))) : 0.0F;
    }
    load_mat_smem(smem.sk, v.k_norm_bf16, hl.no, hl.w);
    load_mat_smem(smem.sv, v.qgkv_bf16, hl.vo, qs);
    FragA qa;
    load_a_global(qa, v.q_norm_bf16, hl.no, hl.w, make_int3(r0, r1, g_col));
    __syncthreads();

    float s[kNTiles][4];
    float mx0 = -INFINITY;
    float mx1 = -INFINITY;
#pragma unroll
    for (int t = 0; t < kNTiles; ++t) {
        gemm_nt(s[t], qa, smem.sk, t);
        const int c0 = t * 8 + g_col * 2;
        const float b0 = edge_bias_smem(smem.s_bgraph, has_bg, r0, c0);
        const float b1 = edge_bias_smem(smem.s_bgraph, has_bg, r0, c0 + 1);
        const float b2 = edge_bias_smem(smem.s_bgraph, has_bg, r1, c0);
        const float b3 = edge_bias_smem(smem.s_bgraph, has_bg, r1, c0 + 1);
        s[t][0] = (c0 < kS) ? (s[t][0] * kScale + b0) : -INFINITY;
        s[t][1] = (c0 + 1 < kS) ? (s[t][1] * kScale + b1) : -INFINITY;
        s[t][2] = (c0 < kS) ? (s[t][2] * kScale + b2) : -INFINITY;
        s[t][3] = (c0 + 1 < kS) ? (s[t][3] * kScale + b3) : -INFINITY;
        mx0 = fmaxf(mx0, fmaxf(s[t][0], s[t][1]));
        mx1 = fmaxf(mx1, fmaxf(s[t][2], s[t][3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(kFullMask, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(kFullMask, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(kFullMask, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(kFullMask, mx1, 2));

    float sum0 = 0.0F;
    float sum1 = 0.0F;
    const float mx0_l2 = mx0 * kLog2E;
    const float mx1_l2 = mx1 * kLog2E;
#pragma unroll
    for (int t = 0; t < kNTiles; ++t) {
        s[t][0] = fast_exp2f(s[t][0] * kLog2E - mx0_l2);
        s[t][1] = fast_exp2f(s[t][1] * kLog2E - mx0_l2);
        s[t][2] = fast_exp2f(s[t][2] * kLog2E - mx1_l2);
        s[t][3] = fast_exp2f(s[t][3] * kLog2E - mx1_l2);
        sum0 += s[t][0] + s[t][1];
        sum1 += s[t][2] + s[t][3];
    }
    sum0 = shfl_sum<2>(sum0);
    sum1 = shfl_sum<2>(sum1);
    if (v.lse_out != nullptr && g_col == 0) {
        st_if(r0 < kS, v.lse_out, hl.lo + sz(r0), mx0 + logf(sum0));
        st_if(r1 < kS, v.lse_out, hl.lo + sz(r1), mx1 + logf(sum1));
    }

    const float inv0 = 1.0F / sum0;
    const float inv1 = 1.0F / sum1;
    FragP pa;
#pragma unroll
    for (int kk = 0; kk < kPSteps; ++kk) {
        const int t0 = kk * 2;
        const int t1 = t0 + 1;
        pa[kk].x = pack_bf16x2(s[t0][0] * inv0, s[t0][1] * inv0);
        pa[kk].y = pack_bf16x2(s[t0][2] * inv1, s[t0][3] * inv1);
        pa[kk].z = (t1 < kNTiles) ? pack_bf16x2(s[t1][0] * inv0, s[t1][1] * inv0) : 0U;
        pa[kk].w = (t1 < kNTiles) ? pack_bf16x2(s[t1][2] * inv1, s[t1][3] * inv1) : 0U;
    }
    __syncthreads();  // Reuse dead smem.sk for coalesced 16B gate loads & output staging!

    // Stage gate G coalesced via 16B uint4 loads into smem.sk (replaces scattered 4B g_off reads!)
    load_mat_smem(smem.sk, v.qgkv_bf16, hl.go, qs);
    __syncthreads();

    auto gate_from_smem = [&](int r, int tj) -> float2 {
        if (r >= kS) {
            return make_float2(0.0F, 0.0F);
        }
        const U32 gp =
            *reinterpret_cast<const U32*>(smem.sk + r * kD + swiz_d(r, tj) * 8 + g_col * 2);
        return u2f2(gp);
    };

#pragma unroll 1
    for (int half = 0; half < kOTiles / 4; ++half) {
        U32 raw0[4];
        U32 raw1[4];
        U32 gtd0[4];
        U32 gtd1[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int tj = half * 4 + j;
            float o[4];
            gemm_pv(o, pa, smem.sv, tj);
            raw0[j] = pack_bf16x2(o[0], o[1]);
            raw1[j] = pack_bf16x2(o[2], o[3]);
            const float2 gz0 = gate_from_smem(r0, tj);
            const float2 gz1 = gate_from_smem(r1, tj);
            gtd0[j] = pack_bf16x2(o[0] * fsig(gz0.x), o[1] * fsig(gz0.y));
            gtd1[j] = pack_bf16x2(o[2] * fsig(gz1.x), o[3] * fsig(gz1.y));
        }
        const Sz col = sz((half * 4 + g_col) * 8);
        if (v.attn_raw_bf16_out != nullptr) {
            transpose_4x4_u32_quad(g_col, raw0[0], raw0[1], raw0[2], raw0[3]);
            transpose_4x4_u32_quad(g_col, raw1[0], raw1[1], raw1[2], raw1[3]);
            st_if(
                r0 < kS,
                v.attn_raw_bf16_out,
                hl.no + sz(r0) * hl.w + col,
                uint4{raw0[0], raw0[1], raw0[2], raw0[3]}
            );
            st_if(
                r1 < kS,
                v.attn_raw_bf16_out,
                hl.no + sz(r1) * hl.w + col,
                uint4{raw1[0], raw1[1], raw1[2], raw1[3]}
            );
        }
        transpose_4x4_u32_quad(g_col, gtd0[0], gtd0[1], gtd0[2], gtd0[3]);
        transpose_4x4_u32_quad(g_col, gtd1[0], gtd1[1], gtd1[2], gtd1[3]);
        st_if(
            r0 < kS,
            v.out_gated_bf16,
            hl.no + sz(r0) * hl.w + col,
            uint4{gtd0[0], gtd0[1], gtd0[2], gtd0[3]}
        );
        st_if(
            r1 < kS,
            v.out_gated_bf16,
            hl.no + sz(r1) * hl.w + col,
            uint4{gtd1[0], gtd1[1], gtd1[2], gtd1[3]}
        );
    }
}

__global__ void __launch_bounds__(kThreads, 6) v72_attn_g1_direct_graph_bwd_sm120_kernel(
    AttnG1GraphConfig cfg,
    AttnG1DirectGraphBwdViews v
) {
    __shared__ AttnBwdSmemSm120 smem;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_col = lane & 3;
    const int r0 = warp * 16 + (lane >> 2);
    const int r1 = r0 + 8;
    const HeadLayout hl = make_head_layout(cfg.heads);
    const bool has_bg = (v.b_graph_bf16 != nullptr);
    const bool want_dbg = (v.d_b_graph_f32_io != nullptr);

    if (tid < kEdges) {
        smem.s_bgraph_l2[tid] = has_bg
            ? (__bfloat162float(__ldg(v.b_graph_bf16 + sz(hl.h * kEdges + tid))) * kLog2E)
            : 0.0F;
    }

    float d_i0 = 0.0F;
    float d_i1 = 0.0F;
    {
        const Sz qs = 4U * hl.w;
        load_mat_smem(smem.u_k_ds.mat, v.k_norm_bf16, hl.no, hl.w);
        load_mat_smem(smem.u_v_p_q.mat, v.qgkv_bf16, hl.vo, qs);

        const int rg = lane >> 3;
        const int rc = lane & 7;
        const Sz rc_col = sz(rc * 8);
        auto* sdo_v = reinterpret_cast<uint4*>(smem.sdo);
#pragma unroll 1
        for (int it = 0; it < 4; ++it) {
            const int r = warp * 16 + it * 4 + rg;
            float acc = 0.0F;
            if (r < kS) {
                const Sz rs = sz(r);
                const Sz n_off = hl.no + rs * hl.w + rc_col;
                const Sz g_off = hl.go + rs * qs + rc_col;
                uint4 dr_u{};
                uint4 dg_u{};
                const uint4 du = *reinterpret_cast<const uint4*>(v.d_out_gated_bf16 + n_off);
                const uint4 ru = *reinterpret_cast<const uint4*>(v.attn_raw_bf16 + n_off);
                const uint4 gu = *reinterpret_cast<const uint4*>(v.qgkv_bf16 + g_off);
                dg_bf2(du.x, ru.x, gu.x, dr_u.x, dg_u.x, acc);
                dg_bf2(du.y, ru.y, gu.y, dr_u.y, dg_u.y, acc);
                dg_bf2(du.z, ru.z, gu.z, dr_u.z, dg_u.z, acc);
                dg_bf2(du.w, ru.w, gu.w, dr_u.w, dg_u.w, acc);
                if (v.dqgkv_gv_bf16_out != nullptr) {
                    *reinterpret_cast<uint4*>(v.dqgkv_gv_bf16_out + g_off) = dg_u;
                }
                sdo_v[r * kOTiles + swiz_d(r, rc)] = dr_u;
            } else if (r < kSmemRows) {
                sdo_v[r * kOTiles + swiz_d(r, rc)] = uint4{};
            }
            acc = shfl_sum<4>(acc);
            const float d_shuf = __shfl_sync(kFullMask, acc, (lane & 12) << 1);
            if (it == (lane >> 4)) {
                d_i0 = d_shuf;
            } else if (it == 2 + (lane >> 4)) {
                d_i1 = d_shuf;
            }
        }
    }

    const float sc_l2 = kScale * kLog2E;
    FragP pa;
    {
        FragA fa;
        load_a_global(fa, v.q_norm_bf16, hl.no, hl.w, make_int3(r0, r1, g_col));
        __syncthreads();

        const float lse0 = (r0 < kS) ? (v.lse[hl.lo + sz(r0)] * kLog2E) : 0.0F;
        const float lse1 = (r1 < kS) ? (v.lse[hl.lo + sz(r1)] * kLog2E) : 0.0F;
        auto p_tile = [&](int t, U32& p0, U32& p1) {
            float s[4];
            gemm_nt(s, fa, smem.u_k_ds.mat, t);
            const int c0 = t * 8 + g_col * 2;
            const float b0 = edge_bias_smem(smem.s_bgraph_l2, has_bg, r0, c0);
            const float b1 = edge_bias_smem(smem.s_bgraph_l2, has_bg, r0, c0 + 1);
            const float b2 = edge_bias_smem(smem.s_bgraph_l2, has_bg, r1, c0);
            const float b3 = edge_bias_smem(smem.s_bgraph_l2, has_bg, r1, c0 + 1);
            const float q0 = (r0 < kS && c0 < kS) ? fast_exp2f(s[0] * sc_l2 + b0 - lse0) : 0.0F;
            const float q1 = (r0 < kS && c0 + 1 < kS) ? fast_exp2f(s[1] * sc_l2 + b1 - lse0) : 0.0F;
            const float q2 = (r1 < kS && c0 < kS) ? fast_exp2f(s[2] * sc_l2 + b2 - lse1) : 0.0F;
            const float q3 = (r1 < kS && c0 + 1 < kS) ? fast_exp2f(s[3] * sc_l2 + b3 - lse1) : 0.0F;
            p0 = pack_bf16x2(q0, q1);
            p1 = pack_bf16x2(q2, q3);
        };
        p_tile(0, pa[0].x, pa[0].y);
        p_tile(1, pa[0].z, pa[0].w);
        p_tile(2, pa[1].x, pa[1].y);
        p_tile(3, pa[1].z, pa[1].w);
        p_tile(4, pa[2].x, pa[2].y);
        pa[2].z = pa[2].w = 0U;
    }

    FragP dsa;
    {
        FragA fa;
        load_a_frags(fa, smem.sdo);
        auto ds_tile = [&](int t, U32 p0, U32 p1, U32& ds0, U32& ds1) {
            float dp[4];
            gemm_nt(dp, fa, smem.u_v_p_q.mat, t);
            const float2 f0 = u2f2(p0);
            const float2 f1 = u2f2(p1);
            const float db0 = f0.x * (dp[0] - d_i0);
            const float db1 = f0.y * (dp[1] - d_i0);
            const float db2 = f1.x * (dp[2] - d_i1);
            const float db3 = f1.y * (dp[3] - d_i1);
            ds0 = pack_bf16x2(db0 * kScale, db1 * kScale);
            ds1 = pack_bf16x2(db2 * kScale, db3 * kScale);
        };
        ds_tile(0, pa[0].x, pa[0].y, dsa[0].x, dsa[0].y);
        ds_tile(1, pa[0].z, pa[0].w, dsa[0].z, dsa[0].w);
        ds_tile(2, pa[1].x, pa[1].y, dsa[1].x, dsa[1].y);
        ds_tile(3, pa[1].z, pa[1].w, dsa[1].z, dsa[1].w);
        ds_tile(4, pa[2].x, pa[2].y, dsa[2].x, dsa[2].y);
        dsa[2].z = dsa[2].w = 0U;
    }

    if (v.dq_norm_bf16_out != nullptr) {
        mma_store_bf16(smem.u_k_ds.mat, dsa, v.dq_norm_bf16_out, hl.no, hl.w);
    }
    __syncthreads();  // All warps done reading u_v_p_q.mat (s_v) and u_k_ds.mat (s_k).
    if (want_dbg) {
        const int half_lane = lane & 15;
        if (lane < 16) {
#pragma unroll
            for (int e = 0; e < kEdges; ++e) {
                smem.u_v_p_q.s_db[warp][e][half_lane] = 0.0F;
            }
        }
        __syncwarp();
        auto acc_cell = [&](int r, int c, float val) {
            if (r < kS && c < kS) {
                const int e =
                    static_cast<int>(hydra3::kernels::v8::detail::graph_edge_type_39x39(r, c));
                smem.u_v_p_q.s_db[warp][e][half_lane] += val;
            }
        };
        auto acc_tile = [&](int t, U32 ds0, U32 ds1) {
            const int c0 = t * 8 + g_col * 2;
            const float2 f0 = u2f2(ds0);
            const float2 f1 = u2f2(ds1);
            acc_cell(r0, c0, f0.x);
            acc_cell(r0, c0 + 1, f0.y);
            acc_cell(r1, c0, f1.x);
            acc_cell(r1, c0 + 1, f1.y);
        };
        if (lane < 16) {
            acc_tile(0, dsa[0].x, dsa[0].y);
            acc_tile(1, dsa[0].z, dsa[0].w);
            acc_tile(2, dsa[1].x, dsa[1].y);
            acc_tile(3, dsa[1].z, dsa[1].w);
            acc_tile(4, dsa[2].x, dsa[2].y);
        }
        __syncwarp();
        if (lane >= 16) {
            acc_tile(0, dsa[0].x, dsa[0].y);
            acc_tile(1, dsa[0].z, dsa[0].w);
            acc_tile(2, dsa[1].x, dsa[1].y);
            acc_tile(3, dsa[1].z, dsa[1].w);
            acc_tile(4, dsa[2].x, dsa[2].y);
        }
        __syncwarp();
#pragma unroll
        for (int e = 0; e < kEdges; ++e) {
            const float val = (lane < 16) ? smem.u_v_p_q.s_db[warp][e][half_lane] : 0.0F;
            const float wsum = shfl_sum<8>(val);
            if (lane == 0) {
                smem.u_v_p_q.s_db[warp][e][0] = wsum;
            }
        }
        __syncthreads();
        if (tid < kEdges) {
            const float sum_e = (smem.u_v_p_q.s_db[0][tid][0] + smem.u_v_p_q.s_db[1][tid][0] +
                                 smem.u_v_p_q.s_db[2][tid][0]) *
                (1.0F / kScale);
            atomicAdd(v.d_b_graph_f32_io + sz(hl.h * kEdges + tid), sum_e);
        }
        __syncthreads();  // Finish reading s_db before store_p(pa) aliases u_v_p_q.
    }

    const bool want_dv = (v.dqgkv_gv_bf16_out != nullptr);
    const bool want_dk = (v.dk_norm_bf16_out != nullptr);
    if (want_dv) {
        store_p(smem.u_v_p_q.pmat, pa);
    }
    if (want_dk) {
        store_p(smem.u_k_ds.pmat, dsa);
    }
    __syncthreads();

    FragP a_tr;
    if (want_dv) {
        load_tr_p(a_tr, smem.u_v_p_q.pmat);
        mma_store_bf16(smem.sdo, a_tr, v.dqgkv_gv_bf16_out, hl.vo, 4U * hl.w);
    }
    if (want_dk) {
        __syncthreads();
        load_mat_smem(smem.u_v_p_q.mat, v.q_norm_bf16, hl.no, hl.w);
        load_tr_p(a_tr, smem.u_k_ds.pmat);
        __syncthreads();
        mma_store_bf16(smem.u_v_p_q.mat, a_tr, v.dk_norm_bf16_out, hl.no, hl.w);
    }
}

#undef V72_SM120_DEV

void ensure_smem_carveout_sm120(cudaStream_t s) noexcept {
    static std::atomic<std::uint64_t> done_mask{0ULL};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void)cudaGetLastError();
        return;
    }
    const std::uint64_t bit = std::uint64_t{1U} << static_cast<unsigned int>(dev);
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if ((done_mask.load(std::memory_order_relaxed) & bit) == 0ULL &&
        cudaStreamIsCapturing(s, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusNone) {
        constexpr auto kAttr = cudaFuncAttributePreferredSharedMemoryCarveout;
        (void)cudaFuncSetAttribute(v72_attn_g1_direct_graph_fwd_sm120_kernel, kAttr, 100);
        (void)cudaFuncSetAttribute(v72_attn_g1_direct_graph_bwd_sm120_kernel, kAttr, 100);
        done_mask.fetch_or(bit, std::memory_order_relaxed);
    }
}

}  // namespace

void launch_v72_attn_g1_direct_graph_fwd_sm120(
    const AttnG1GraphConfig& cfg,
    const AttnG1DirectGraphFwdViews& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0) {
        return;
    }
    if (cfg.seq_len != kS || cfg.head_dim != kD || cfg.heads <= 0) {
        throw std::invalid_argument("v72_attn_g1_direct_graph_fwd_sm120: invalid config");
    }
    ensure_smem_carveout_sm120(stream);
    const unsigned int blocks = static_cast<unsigned int>(cfg.batch * cfg.heads);
    v72_attn_g1_direct_graph_fwd_sm120_kernel<<<blocks, kThreads, 0U, stream>>>(cfg, v);
}

void launch_v72_attn_g1_direct_graph_bwd_sm120(
    const AttnG1GraphConfig& cfg,
    const AttnG1DirectGraphBwdViews& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0) {
        return;
    }
    if (cfg.seq_len != kS || cfg.head_dim != kD || cfg.heads <= 0) {
        throw std::invalid_argument("v72_attn_g1_direct_graph_bwd_sm120: invalid config");
    }
    ensure_smem_carveout_sm120(stream);
    const unsigned int blocks = static_cast<unsigned int>(cfg.batch * cfg.heads);
    v72_attn_g1_direct_graph_bwd_sm120_kernel<<<blocks, kThreads, 0U, stream>>>(cfg, v);
}

}  // namespace hydra3::v72::sm120
