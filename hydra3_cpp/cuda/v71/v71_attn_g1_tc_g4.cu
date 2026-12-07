#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "detail/attn_common.cuh"
#include "detail/v71_vec4_common.cuh"
#include "hydra3/v71/g4_opt.cuh"
#include "hydra3/v71/h100_opt.cuh"

namespace hydra3::v71::kernels {

namespace {

using namespace hydra3::kernels::detail;
using Bf16 = __nv_bfloat16;
using Sz = std::size_t;
using U32 = std::uint32_t;

#define DEV_INL __device__ __forceinline__

constexpr int kS = 39, kD = 64, kWarps = 3, kThreads = kWarps * 32, kPad = 48, kSmemRows = 40;
constexpr int kNTiles = (kS + 7) / 8, kKSteps = kD / 16, kPSteps = kPad / 16, kOTiles = kD / 8;
constexpr float kScale = 0.125F, kLog2E = 1.4426950408889634074F;

using FragA = uint4[kKSteps];
using FragP = uint4[kPSteps];

struct HeadLayout {
    int h;
    Sz w, no, go, vo, lo;
};

union Bf16Alias {
    Bf16 mat[kSmemRows * kD];  // 40 * 64 * 2 = 5,120 B
    Bf16 pmat[kPad * kPad];  // 48 * 48 * 2 = 4,608 B
};

struct alignas(128) AttnFwdSmem {
    Bf16 sk[kSmemRows * kD], sv[kSmemRows * kD];
    float s_health[kWarps][4];
};

// 3 * 5,120 B = 15,360 B (+ 1,024 B CUDA reserved on sm_90+ = 16,384 B -> 6 CTAs/SM on sm_120).
struct alignas(128) AttnBwdSmem {
    Bf16 sdo[kSmemRows * kD];
    Bf16Alias u_k_ds, u_v_p_q;
};

__host__ __device__ __forceinline__ constexpr Sz sz(int x) noexcept {
    return static_cast<Sz>(x);
}

__host__ __device__ __forceinline__ constexpr bool has_view(const void* a, const void* b) noexcept {
    return (a != nullptr) || (b != nullptr);
}

template <typename Dst, typename Val>
DEV_INL void st_if(bool ok, Dst* base, Sz off, Val val) {
    if (ok) {
        *reinterpret_cast<Val*>(base + off) = val;
    }
}

DEV_INL HeadLayout make_head_layout(int heads) {
    const int bh = static_cast<int>(blockIdx.x), b = bh / heads, h = bh - b * heads;
    const Sz w = sz(heads) * sz(kD), qs = 4U * w, ho = sz(h) * sz(kD), bt = sz(b) * sz(kS);
    return {h, w, bt * w + ho, bt * qs + w + ho, bt * qs + 3U * w + ho, sz(bh) * kS};
}

DEV_INL int swiz_d(int r, int c) {
    return c ^ (r & 7);
}

DEV_INL float fsig(float z) {
    return __frcp_rn(1.0F + fast_exp2f(-z * kLog2E));
}

template <int kStart>
DEV_INL float shfl_sum(float x) {
#pragma unroll
    for (int d = kStart; d > 0; d >>= 1) {
        x += __shfl_xor_sync(kFullMask, x, d);
    }
    return x;
}

DEV_INL float2 u2f2(U32 u) {
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
}

DEV_INL uint4 load_x8_bf16(const float* fp, const Bf16* bp, Sz off) {
    if (bp != nullptr) {
        return *reinterpret_cast<const uint4*>(bp + off);
    }
    const float4 a = *reinterpret_cast<const float4*>(fp + off);
    const float4 b = *reinterpret_cast<const float4*>(fp + off + 4);
    const U32 x = pack_bf16x2(a.x, a.y), y = pack_bf16x2(a.z, a.w);
    return {x, y, pack_bf16x2(b.x, b.y), pack_bf16x2(b.z, b.w)};
}

DEV_INL float4 load_f32x4(const float* fp, const Bf16* bp, Sz off) {
    if (bp != nullptr) {
        const uint2 v = *reinterpret_cast<const uint2*>(bp + off);
        const float2 a = u2f2(v.x), b = u2f2(v.y);
        return make_float4(a.x, a.y, b.x, b.y);
    }
    return *reinterpret_cast<const float4*>(fp + off);
}

DEV_INL void load_mat_smem(Bf16* dst, const float* fp, const Bf16* bp, Sz base, Sz st) {
    auto* dv = reinterpret_cast<uint4*>(dst);
#pragma unroll 1
    for (int i = static_cast<int>(threadIdx.x); i < kSmemRows * kOTiles; i += kThreads) {
        const int r = i >> 3, c = i & 7;
        const Sz off = base + sz(r) * st + sz(c * 8);
        dv[r * kOTiles + swiz_d(r, c)] = (r < kS) ? load_x8_bf16(fp, bp, off) : uint4{};
    }
}

DEV_INL void load_a_global(FragA& a, const float* fp, const Bf16* bp, Sz base, Sz st, int3 rc) {
#pragma unroll
    for (int half = 0; half < kD / 32; ++half) {
        const Sz qb = base + sz((half * 4 + rc.z) * 8);
        uint4 q0 = (rc.x < kS) ? load_x8_bf16(fp, bp, qb + sz(rc.x) * st) : uint4{};
        uint4 q1 = (rc.y < kS) ? load_x8_bf16(fp, bp, qb + sz(rc.y) * st) : uint4{};
        transpose_4x4_u32_quad(rc.z, q0.x, q0.y, q0.z, q0.w);
        transpose_4x4_u32_quad(rc.z, q1.x, q1.y, q1.z, q1.w);
        a[half * 2] = {q0.x, q1.x, q0.y, q1.y};
        a[half * 2 + 1] = {q0.z, q1.z, q0.w, q1.w};
    }
}

DEV_INL void load_a_frags(FragA& a, const Bf16* sm) {
    const int tid = static_cast<int>(threadIdx.x), r = (tid >> 5) * 16 + (tid & 15);
    const int sr = (r < kSmemRows) ? r : (kSmemRows - 1), co = (tid & 31) >> 4;
#pragma unroll
    for (int kk = 0; kk < kKSteps; ++kk) {
        const Bf16* p = sm + sr * kD + swiz_d(sr, kk * 2 + co) * 8;
        ldmatrix_x4(a[kk].x, a[kk].y, a[kk].z, a[kk].w, p);
    }
}

DEV_INL void load_tr_p(FragP& a, const Bf16* sp) {
    const int tid = static_cast<int>(threadIdx.x), ln = tid & 31;
    const int tr_r = ((ln & 16) >> 1) + (ln & 7), tr_t = (tid >> 5) * 2 + ((ln & 8) >> 3);
#pragma unroll
    for (int kk = 0; kk < kPSteps; ++kk) {
        const int sr = kk * 16 + tr_r;
        const Bf16* p = sp + sr * kPad + (tr_t ^ ((sr >> 2) & 1)) * 8;
        ldmatrix_x4_trans(a[kk].x, a[kk].y, a[kk].z, a[kk].w, p);
    }
}

DEV_INL void store_p(Bf16* sp, const FragP& a) {
    const int tid = static_cast<int>(threadIdx.x);
    const int r = (tid >> 5) * 16 + (tid & 15), to = (tid & 31) >> 4;
#pragma unroll
    for (int kk = 0; kk < kPSteps; ++kk) {
        Bf16* p = sp + r * kPad + ((kk * 2 + to) ^ ((r >> 2) & 1)) * 8;
        stmatrix_x4(p, a[kk].x, a[kk].y, a[kk].z, a[kk].w);
    }
}

DEV_INL void gemm_nt(float* d, const FragA& a, const Bf16* sb, int t) {
    const int ln = static_cast<int>(threadIdx.x) & 31, kr = t * 8 + (ln & 7), co = (ln >> 3) & 1;
    d[0] = d[1] = d[2] = d[3] = 0.0F;
#pragma unroll
    for (int kk = 0; kk < kKSteps; ++kk) {
        U32 b[2];
        ldmatrix_x2(b[0], b[1], sb + kr * kD + swiz_d(kr, kk * 2 + co) * 8);
        const uint4 ak = a[kk];
        mma_m16n8k16_bf16(d[0], d[1], d[2], d[3], ak.x, ak.y, ak.z, ak.w, b[0], b[1]);
    }
}

DEV_INL void gemm_pv(float* d, const FragP& a, const Bf16* sb, int tj) {
    const int lr = static_cast<int>(threadIdx.x) & 15;
    d[0] = d[1] = d[2] = d[3] = 0.0F;
#pragma unroll
    for (int kk = 0; kk < kPSteps; ++kk) {
        U32 b[2];
        const int br = kk * 16 + lr, sr = (br < kSmemRows) ? br : (kSmemRows - 1);
        ldmatrix_x2_trans(b[0], b[1], sb + sr * kD + swiz_d(sr, tj) * 8);
        const uint4 ak = a[kk];
        mma_m16n8k16_bf16(d[0], d[1], d[2], d[3], ak.x, ak.y, ak.z, ak.w, b[0], b[1]);
    }
}

DEV_INL void mma_store(const Bf16* sb, const FragP& a, float* fdst, Bf16* bdst, Sz base, Sz st) {
    const int tid = static_cast<int>(threadIdx.x), ln = tid & 31, gc = ln & 3;
    const int r0 = (tid >> 5) * 16 + (ln >> 2), r1 = r0 + 8;
#pragma unroll 1
    for (int half = 0; half < kOTiles / 4; ++half) {
        U32 bf0[4], bf1[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int tj = half * 4 + j;
            float o[4];
            gemm_pv(o, a, sb, tj);
            if (fdst != nullptr) {
                const Sz col = sz(tj * 8 + gc * 2);
                st_if(r0 < kS, fdst, base + sz(r0) * st + col, make_float2(o[0], o[1]));
                st_if(r1 < kS, fdst, base + sz(r1) * st + col, make_float2(o[2], o[3]));
            }
            bf0[j] = pack_bf16x2(o[0], o[1]);
            bf1[j] = pack_bf16x2(o[2], o[3]);
        }
        if (bdst != nullptr) {
            transpose_4x4_u32_quad(gc, bf0[0], bf0[1], bf0[2], bf0[3]);
            transpose_4x4_u32_quad(gc, bf1[0], bf1[1], bf1[2], bf1[3]);
            const Sz col = sz((half * 4 + gc) * 8);
            st_if(r0 < kS, bdst, base + sz(r0) * st + col, uint4{bf0[0], bf0[1], bf0[2], bf0[3]});
            st_if(r1 < kS, bdst, base + sz(r1) * st + col, uint4{bf1[0], bf1[1], bf1[2], bf1[3]});
        }
    }
}

DEV_INL float2 dg_f2(float2 d, float2 rw, float2 g, U32& dr, float& acc) {
    const float s0 = fsig(g.x), s1 = fsig(g.y), r0 = d.x * s0, r1 = d.y * s1;
    const float p0 = r0 * rw.x, p1 = r1 * rw.y;
    acc += p0 + p1;
    dr = pack_bf16x2(r0, r1);
    return {p0 * (1.0F - s0), p1 * (1.0F - s1)};
}

DEV_INL void dg_bf2(U32 d, U32 rw, U32 g, U32& dr, U32& dg, float& acc) {
    const float2 o = dg_f2(u2f2(d), u2f2(rw), u2f2(g), dr, acc);
    dg = pack_bf16x2(o.x, o.y);
}

DEV_INL void dg_mixed(const AttnG1TcG4BwdViews& v, Sz no, Sz go, uint4& dr, uint4& dg, float& acc) {
    auto h4 = [&](Sz o_n, Sz o_g, U32& r_lo, U32& r_hi, U32& g_lo, U32& g_hi) {
        const float4 d = load_f32x4(v.d_out_gated, v.d_out_gated_bf16, o_n);
        const float4 r = load_f32x4(v.attn_raw, v.attn_raw_bf16, o_n);
        const float4 g = load_f32x4(v.qgkv, v.qgkv_bf16, o_g);
        const float2 a = dg_f2({d.x, d.y}, {r.x, r.y}, {g.x, g.y}, r_lo, acc);
        const float2 b = dg_f2({d.z, d.w}, {r.z, r.w}, {g.z, g.w}, r_hi, acc);
        st_if(v.dqgkv != nullptr, v.dqgkv, o_g, make_float4(a.x, a.y, b.x, b.y));
        g_lo = pack_bf16x2(a.x, a.y);
        g_hi = pack_bf16x2(b.x, b.y);
    };
    h4(no, go, dr.x, dr.y, dg.x, dg.y);
    h4(no + 4U, go + 4U, dr.z, dr.w, dg.z, dg.w);
}

// Universal SM 80/90/100/120 BF16 Tensor Core G1 FlashAttention forward for (T=39, HD=64).
__global__ __launch_bounds__(
    kThreads,
    4
) void v71_attn_g1_fwd_bf16_tc_g4_kernel(AttnG1Config cfg, AttnG1TcG4FwdViews v, float scale) {
    __shared__ AttnFwdSmem smem;
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int g_col = lane & 3, q_base_r = warp * 16, r0 = q_base_r + (lane >> 2), r1 = r0 + 8;
    const HeadLayout hl = make_head_layout(cfg.heads);
    const Sz qs = 4U * hl.w;

    // 1. Load K and V into swizzled 40x64 SMEM; load Q directly into A-fragments.
    load_mat_smem(smem.sk, v.k_norm, v.k_norm_bf16, hl.no, hl.w);
    load_mat_smem(smem.sv, v.qgkv, v.qgkv_bf16, hl.vo, qs);
    FragA qa;
    load_a_global(qa, v.q_norm, v.q_norm_bf16, hl.no, hl.w, make_int3(r0, r1, g_col));
    __syncthreads();

    // 2. Compute S = Q @ K^T and exact FP32 softmax across each 4-lane quad.
    float s[kNTiles][4], mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int t = 0; t < kNTiles; ++t) {
        gemm_nt(s[t], qa, smem.sk, t);
        const int c0 = t * 8 + g_col * 2;
        s[t][0] = (c0 < kS) ? (s[t][0] * scale) : -INFINITY;
        s[t][1] = (c0 + 1 < kS) ? (s[t][1] * scale) : -INFINITY;
        s[t][2] = (c0 < kS) ? (s[t][2] * scale) : -INFINITY;
        s[t][3] = (c0 + 1 < kS) ? (s[t][3] * scale) : -INFINITY;
        mx0 = fmaxf(mx0, fmaxf(s[t][0], s[t][1]));
        mx1 = fmaxf(mx1, fmaxf(s[t][2], s[t][3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(kFullMask, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(kFullMask, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(kFullMask, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(kFullMask, mx1, 2));

    float sum0 = 0.0F, sum1 = 0.0F;
#pragma unroll
    for (int t = 0; t < kNTiles; ++t) {
        s[t][0] = expf(s[t][0] - mx0);
        s[t][1] = expf(s[t][1] - mx0);
        s[t][2] = expf(s[t][2] - mx1);
        s[t][3] = expf(s[t][3] - mx1);
        sum0 += s[t][0] + s[t][1];
        sum1 += s[t][2] + s[t][3];
    }
    sum0 = shfl_sum<2>(sum0);
    sum1 = shfl_sum<2>(sum1);
    if (v.lse_out != nullptr && g_col == 0) {
        st_if(r0 < kS, v.lse_out, hl.lo + sz(r0), mx0 + logf(sum0));
        st_if(r1 < kS, v.lse_out, hl.lo + sz(r1), mx1 + logf(sum1));
    }

    // 3. Pack normalized P into m16n8k16 A-fragments in registers.
    const float inv0 = 1.0F / sum0, inv1 = 1.0F / sum1;
    FragP pa;
#pragma unroll
    for (int kk = 0; kk < kPSteps; ++kk) {
        const int t0 = kk * 2, t1 = t0 + 1;
        pa[kk].x = pack_bf16x2(s[t0][0] * inv0, s[t0][1] * inv0);
        pa[kk].y = pack_bf16x2(s[t0][2] * inv1, s[t0][3] * inv1);
        pa[kk].z = (t1 < kNTiles) ? pack_bf16x2(s[t1][0] * inv0, s[t1][1] * inv0) : 0U;
        pa[kk].w = (t1 < kNTiles) ? pack_bf16x2(s[t1][2] * inv1, s[t1][3] * inv1) : 0U;
    }
    const bool write_bf16 = (v.out_gated_bf16 != nullptr);
    if (write_bf16) {
        __syncthreads();  // Reuse dead smem.sk for coalesced 16B BF16 output staging.
    }

    // 4. Compute O = P @ V, apply exact FP32 G1 gate, write FP32 outputs, stage optional BF16.
    const bool do_health = cfg.compute_health && (v.g1_head_stats != nullptr);
    float hs[4]{};
    auto apply_row = [&](int r, float o0, float o1, Sz col) -> U32 {
        if (r >= kS) {
            return 0U;
        }
        const Sz rs = sz(r), n_off = hl.no + rs * hl.w + col, g_off = hl.go + rs * qs + col;
        st_if(v.attn_raw_out != nullptr, v.attn_raw_out, n_off, make_float2(o0, o1));
        st_if(v.attn_raw_bf16_out != nullptr, v.attn_raw_bf16_out, n_off, pack_bf16x2(o0, o1));
        const float2 gz = (v.qgkv_bf16 != nullptr)
            ? __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(v.qgkv_bf16 + g_off))
            : *reinterpret_cast<const float2*>(v.qgkv + g_off);
        const float g0 = 1.0F / (1.0F + expf(-gz.x)), g1 = 1.0F / (1.0F + expf(-gz.y));
        const float2 y = make_float2(o0 * g0, o1 * g1);
        st_if(v.out_gated != nullptr, v.out_gated, n_off, y);
        if (do_health) {
            hs[0] += g0 + g1;
            hs[1] = fmaf(g0, g0, fmaf(g1, g1, hs[1]));
            hs[2] += ((g0 < 0.05F) ? 1.0F : 0.0F) + ((g1 < 0.05F) ? 1.0F : 0.0F);
            hs[3] += ((g0 > 0.95F) ? 1.0F : 0.0F) + ((g1 > 0.95F) ? 1.0F : 0.0F);
        }
        return write_bf16 ? pack_bf16x2(y.x, y.y) : 0U;
    };
#pragma unroll
    for (int tj = 0; tj < kOTiles; ++tj) {
        float o[4];
        gemm_pv(o, pa, smem.sv, tj);
        const Sz col = sz(tj * 8 + g_col * 2);
        const U32 bf0 = apply_row(r0, o[0], o[1], col), bf1 = apply_row(r1, o[2], o[3], col);
        st_if(write_bf16 && r0 < kS, smem.sk, sz(r0 * kD + swiz_d(r0, tj) * 8 + g_col * 2), bf0);
        st_if(write_bf16 && r1 < kS, smem.sk, sz(r1 * kD + swiz_d(r1, tj) * 8 + g_col * 2), bf1);
    }
    if (write_bf16) {
        __syncwarp();
        Bf16* dst = v.out_gated_bf16 + hl.no;
#pragma unroll
        for (int idx = lane; idx < 16 * kOTiles; idx += 32) {
            const int r = q_base_r + (idx >> 3), c = idx & 7;
            if (r < kS) {
                *reinterpret_cast<uint4*>(dst + sz(r) * hl.w + sz(c * 8)) =
                    *reinterpret_cast<const uint4*>(smem.sk + r * kD + swiz_d(r, c) * 8);
            }
        }
    }
    if (do_health) {
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            hs[m] = shfl_sum<16>(hs[m]);
            st_if(lane == 0, smem.s_health[warp], sz(m), hs[m]);
        }
        __syncthreads();
        if (tid < 4) {
            const float tot = smem.s_health[0][tid] + smem.s_health[1][tid] + smem.s_health[2][tid];
            if (tot != 0.0F) {
                atomicAdd(v.g1_head_stats + hl.h * 4 + tid, tot);
            }
        }
    }
}

// High-occupancy SM 80/90/100/120 BF16 Tensor Core G1 FlashAttention backward for (T=39, HD=64).
// 16 KiB SMEM (3x 40x64 buffers, register-local D_i) + 80R zero-spill -> 6 CTAs/SM on sm_120.
__global__ __launch_bounds__(
    kThreads,
    6
) void v71_attn_g1_bwd_bf16_tc_g4_kernel(AttnG1Config cfg, AttnG1TcG4BwdViews v, float scale) {
    __shared__ AttnBwdSmem smem;
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int g_col = lane & 3, r0 = warp * 16 + (lane >> 2), r1 = r0 + 8;

    // 1-2. Load K and V into 40x64 SMEM; vectorized warp-local dG + sdo + register D_i (0B s_d).
    float d_i0 = 0.0F, d_i1 = 0.0F;
    {
        const HeadLayout hl = make_head_layout(cfg.heads);
        const Sz qs = 4U * hl.w;
        load_mat_smem(smem.u_k_ds.mat, v.k_norm, v.k_norm_bf16, hl.no, hl.w);
        load_mat_smem(smem.u_v_p_q.mat, v.qgkv, v.qgkv_bf16, hl.vo, qs);

        const int rg = lane >> 3, rc = lane & 7;
        const Sz rc_col = sz(rc * 8);
        auto* sdo_v = reinterpret_cast<uint4*>(smem.sdo);
        const bool pure_bf16 = (v.d_out_gated_bf16 != nullptr) && (v.attn_raw_bf16 != nullptr) &&
            (v.qgkv_bf16 != nullptr) && (v.dqgkv == nullptr) && (v.dqgkv_gv_bf16_out != nullptr);
#pragma unroll 1
        for (int it = 0; it < 4; ++it) {
            const int r = warp * 16 + it * 4 + rg;
            float acc = 0.0F;
            if (r < kS) {
                const Sz rs = sz(r), n_off = hl.no + rs * hl.w + rc_col,
                         g_off = hl.go + rs * qs + rc_col;
                uint4 dr_u{}, dg_u{};
                if (pure_bf16) {
                    const uint4 du = *reinterpret_cast<const uint4*>(v.d_out_gated_bf16 + n_off);
                    const uint4 ru = *reinterpret_cast<const uint4*>(v.attn_raw_bf16 + n_off);
                    const uint4 gu = *reinterpret_cast<const uint4*>(v.qgkv_bf16 + g_off);
                    dg_bf2(du.x, ru.x, gu.x, dr_u.x, dg_u.x, acc);
                    dg_bf2(du.y, ru.y, gu.y, dr_u.y, dg_u.y, acc);
                    dg_bf2(du.z, ru.z, gu.z, dr_u.z, dg_u.z, acc);
                    dg_bf2(du.w, ru.w, gu.w, dr_u.w, dg_u.w, acc);
                    *reinterpret_cast<uint4*>(v.dqgkv_gv_bf16_out + g_off) = dg_u;
                } else {
                    dg_mixed(v, n_off, g_off, dr_u, dg_u, acc);
                    st_if(v.dqgkv_gv_bf16_out != nullptr, v.dqgkv_gv_bf16_out, g_off, dg_u);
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

    // 3. Load Q directly into FragA registers, sync for K/V/sdo, and pack P directly into FragP pa.
    const HeadLayout hl = make_head_layout(cfg.heads);
    FragA fa;
    load_a_global(fa, v.q_norm, v.q_norm_bf16, hl.no, hl.w, make_int3(r0, r1, g_col));
    __syncthreads();  // Barrier 1: sk, sv, sdo ready.

    const float sc_l2 = scale * kLog2E;
    const float lse0 = (r0 < kS) ? (v.lse[hl.lo + sz(r0)] * kLog2E) : 0.0F;
    const float lse1 = (r1 < kS) ? (v.lse[hl.lo + sz(r1)] * kLog2E) : 0.0F;
    FragP pa;
    auto p_tile = [&](int t, U32& p0, U32& p1) {
        float s[4];
        gemm_nt(s, fa, smem.u_k_ds.mat, t);
        const int c0 = t * 8 + g_col * 2;
        const float q0 = (r0 < kS && c0 < kS) ? fast_exp2f(s[0] * sc_l2 - lse0) : 0.0F;
        const float q1 = (r0 < kS && c0 + 1 < kS) ? fast_exp2f(s[1] * sc_l2 - lse0) : 0.0F;
        const float q2 = (r1 < kS && c0 < kS) ? fast_exp2f(s[2] * sc_l2 - lse1) : 0.0F;
        const float q3 = (r1 < kS && c0 + 1 < kS) ? fast_exp2f(s[3] * sc_l2 - lse1) : 0.0F;
        p0 = pack_bf16x2(q0, q1);
        p1 = pack_bf16x2(q2, q3);
    };
    p_tile(0, pa[0].x, pa[0].y);
    p_tile(1, pa[0].z, pa[0].w);
    p_tile(2, pa[1].x, pa[1].y);
    p_tile(3, pa[1].z, pa[1].w);
    p_tile(4, pa[2].x, pa[2].y);
    pa[2].z = pa[2].w = 0U;

    // 4. Compute dP = dO_raw @ V^T tile-by-tile, unpack P from pa, and pack dS into dsa.
    load_a_frags(fa, smem.sdo);
    FragP dsa;
    auto ds_tile = [&](int t, U32 p0, U32 p1, U32& ds0, U32& ds1) {
        float dp[4];
        gemm_nt(dp, fa, smem.u_v_p_q.mat, t);
        const float2 f0 = u2f2(p0), f1 = u2f2(p1);
        ds0 = pack_bf16x2(f0.x * (dp[0] - d_i0) * scale, f0.y * (dp[1] - d_i0) * scale);
        ds1 = pack_bf16x2(f1.x * (dp[2] - d_i1) * scale, f1.y * (dp[3] - d_i1) * scale);
    };
    ds_tile(0, pa[0].x, pa[0].y, dsa[0].x, dsa[0].y);
    ds_tile(1, pa[0].z, pa[0].w, dsa[0].z, dsa[0].w);
    ds_tile(2, pa[1].x, pa[1].y, dsa[1].x, dsa[1].y);
    ds_tile(3, pa[1].z, pa[1].w, dsa[1].z, dsa[1].w);
    ds_tile(4, pa[2].x, pa[2].y, dsa[2].x, dsa[2].y);
    dsa[2].z = dsa[2].w = 0U;

    // 5-6. Compute dQ = dS @ K, then stage P and dS into SMEM for Phase 2 transposed loads.
    if (has_view(v.dq_norm, v.dq_norm_bf16)) {
        mma_store(smem.u_k_ds.mat, dsa, v.dq_norm, v.dq_norm_bf16, hl.no, hl.w);
    }
    __syncthreads();  // Barrier 2: sk and sv reads done; alias buffers with sds and sp.
    const bool want_dv = has_view(v.dqgkv, v.dqgkv_gv_bf16_out),
               want_dk = has_view(v.dk_norm, v.dk_norm_bf16);
    if (want_dv) {
        store_p(smem.u_v_p_q.pmat, pa);
    }
    if (want_dk) {
        store_p(smem.u_k_ds.pmat, dsa);
    }
    __syncthreads();  // Barrier 3: sp and sds ready for Phase 2.

    // 7. Phase 2: compute dV = P^T @ dO_raw, then reload L2-hot Q into u_v_p_q for dK = dS^T @ Q.
    FragP a_tr;
    if (want_dv) {
        load_tr_p(a_tr, smem.u_v_p_q.pmat);
        mma_store(smem.sdo, a_tr, v.dqgkv, v.dqgkv_gv_bf16_out, hl.vo, 4U * hl.w);
    }
    if (want_dk) {
        __syncthreads();  // Barrier 4: sp reads done across CTA.
        load_mat_smem(smem.u_v_p_q.mat, v.q_norm, v.q_norm_bf16, hl.no, hl.w);
        load_tr_p(a_tr, smem.u_k_ds.pmat);
        __syncthreads();  // Barrier 5: sq ready in u_v_p_q.
        mma_store(smem.u_v_p_q.mat, a_tr, v.dk_norm, v.dk_norm_bf16, hl.no, hl.w);
    }
}

#undef DEV_INL

void cast_if(const AttnG1Config& c, const float* src, Bf16* dst, cudaStream_t s) {
    if (dst != nullptr) {
        const Sz n = sz(c.batch) * sz(c.seq_len) * sz(c.heads) * sz(c.head_dim);
        launch_v71_cast_f32_to_bf16(src, dst, n, false, 0ULL, 0U, s);
    }
}

void ensure_smem_carveout(cudaStream_t s) noexcept {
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
        (void)cudaFuncSetAttribute(v71_attn_g1_fwd_bf16_tc_g4_kernel, kAttr, 100);
        (void)cudaFuncSetAttribute(v71_attn_g1_bwd_bf16_tc_g4_kernel, kAttr, 100);
        done_mask.fetch_or(bit, std::memory_order_relaxed);
    }
}

}  // namespace

void launch_v71_attn_g1_fwd_tc_g4(
    const AttnG1Config& c,
    const AttnG1TcG4FwdViews& v,
    cudaStream_t s
) {
    if (c.batch <= 0) {
        return;
    }
    if (c.seq_len != kS || c.head_dim != kD) {
        if (v.q_norm == nullptr || v.k_norm == nullptr || v.qgkv == nullptr ||
            v.out_gated == nullptr ||
            (v.attn_raw_bf16_out != nullptr && v.attn_raw_out == nullptr)) {
            throw std::invalid_argument("v71_attn_g1_fwd_tc_g4: fallback requires FP32 views");
        }
        launch_v71_attn_g1_fwd(
            c,
            {v.q_norm, v.k_norm, v.qgkv, v.out_gated, v.lse_out, v.attn_raw_out, v.g1_head_stats},
            s
        );
        cast_if(c, v.out_gated, v.out_gated_bf16, s);
        cast_if(c, v.attn_raw_out, v.attn_raw_bf16_out, s);
        return;
    }
    if (c.heads <= 0 || !has_view(v.q_norm, v.q_norm_bf16) || !has_view(v.k_norm, v.k_norm_bf16) ||
        !has_view(v.qgkv, v.qgkv_bf16) || !has_view(v.out_gated, v.out_gated_bf16)) {
        throw std::invalid_argument("v71_attn_g1_fwd_tc_g4: invalid heads or null required view");
    }
    if (detail::query_cur_is_hopper() && try_launch_v71_attn_g1_fwd_tc_h100(c, v, s)) {
        return;
    }
    ensure_smem_carveout(s);
    const unsigned int blocks = static_cast<unsigned int>(c.batch * c.heads);
    v71_attn_g1_fwd_bf16_tc_g4_kernel<<<blocks, kThreads, 0, s>>>(c, v, kScale);
}

void launch_v71_attn_g1_bwd_tc_g4(
    const AttnG1Config& c,
    const AttnG1TcG4BwdViews& v,
    cudaStream_t s
) {
    if (c.batch <= 0) {
        return;
    }
    if (c.seq_len != kS || c.head_dim != kD) {
        if (v.q_norm == nullptr || v.k_norm == nullptr || v.qgkv == nullptr ||
            v.attn_raw == nullptr || v.lse == nullptr || v.d_out_gated == nullptr ||
            v.dqgkv_gv_bf16_out != nullptr || (v.dq_norm_bf16 != nullptr && v.dq_norm == nullptr) ||
            (v.dk_norm_bf16 != nullptr && v.dk_norm == nullptr)) {
            throw std::invalid_argument("v71_attn_g1_bwd_tc_g4: fallback requires FP32 views");
        }
        AttnG1BwdViews bv{v.q_norm, v.k_norm, v.qgkv, v.attn_raw, v.lse, v.d_out_gated, v.dq_norm};
        bv.dk_norm = v.dk_norm;
        bv.dqgkv = v.dqgkv;
        launch_v71_attn_g1_bwd(c, bv, s);
        cast_if(c, v.dq_norm, v.dq_norm_bf16, s);
        cast_if(c, v.dk_norm, v.dk_norm_bf16, s);
        return;
    }
    if (c.heads <= 0 || !has_view(v.q_norm, v.q_norm_bf16) || !has_view(v.k_norm, v.k_norm_bf16) ||
        !has_view(v.qgkv, v.qgkv_bf16) || !has_view(v.attn_raw, v.attn_raw_bf16) ||
        v.lse == nullptr || !has_view(v.d_out_gated, v.d_out_gated_bf16) ||
        !has_view(v.dqgkv, v.dqgkv_gv_bf16_out)) {
        throw std::invalid_argument("v71_attn_g1_bwd_tc_g4: invalid heads or null required view");
    }
    if (detail::query_cur_is_hopper() && try_launch_v71_attn_g1_bwd_tc_h100(c, v, s)) {
        return;
    }
    ensure_smem_carveout(s);
    const unsigned int blocks = static_cast<unsigned int>(c.batch * c.heads);
    v71_attn_g1_bwd_bf16_tc_g4_kernel<<<blocks, kThreads, 0, s>>>(c, v, kScale);
}

}  // namespace hydra3::v71::kernels
