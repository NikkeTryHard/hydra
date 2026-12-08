#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>

#include "detail/attn_common.cuh"
#include "detail/v71_h100_ptx.cuh"
#include "detail/v71_vec4_common.cuh"
#include "hydra3/v71/h100_opt.cuh"

namespace hydra3::v71::kernels {

namespace {

using namespace hydra3::kernels::detail;
using namespace detail;
using Bf16 = __nv_bfloat16;
using Sz = std::size_t;
using U32 = std::uint32_t;

#define DEV_INL __device__ __forceinline__

constexpr int kS = 39, kD = 64, kWarps = 3, kThreads = kWarps * 32, kPad = 48, kSmemRows = 40;
constexpr int kNTiles = (kS + 7) / 8, kKSteps = kD / 16, kPSteps = kPad / 16, kOTiles = kD / 8;
constexpr float kInvD = 1.0F / static_cast<float>(kD);
constexpr float kLog2E = 1.4426950408889634074F, kLn2 = 0.69314718055994530942F;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
constexpr int kFwdMinBlocks = 8, kBwdMinBlocks = 8;
#else
constexpr int kFwdMinBlocks = 6, kBwdMinBlocks = 4;
#endif

using FragA = uint4[kKSteps];
using FragP = uint4[kPSteps];

struct BatchLayout {
    Sz w, qs, bt, no, qo, go, ko, vo, lo;
};

union Bf16Alias {
    Bf16 mat[kSmemRows * kD];
    Bf16 pmat[kPad * kPad];
};

// 2-stage inter-batch K/V async staging (20,480 B) + pinned gamma & health (560 B) = 21,040 B.
struct alignas(128) AttnFwdFusedQkSmem {
    Bf16 sk[2][kSmemRows * kD], sv[2][kSmemRows * kD];
    float s_qg[kD], s_kg[kD], s_health[kWarps][4];
};

// Conflict-free 5-slot phase-aliased backward SMEM (27,008 B user -> 28,032 B incl. 1 KiB
// Hopper reserve <= 28,672 B -> full 8 CTAs/SM inside Hopper 228 KiB SMEM):
//   B0 = s_k_raw (pinned for the whole batch)
//   B1..B4 in work union (20,480 B = 4 x 5,120 B):
//     mat:       B1=s_q_raw | B2=u_v_p (V->P) | B3=s_do_qn (dO_raw->Q_norm) | B4=u_kn_ds (K_norm->dS)
//     dq_epilog: B1=keep_q_raw | B2..B3=FP32 s_dnorm (10,240 B) | B4=keep_kn_ds (K_norm -> dS)
//     dk_epilog: B1..B2=FP32 s_dnorm (10,240 B) | B3=keep_qn (Q_norm) | B4=unused
struct alignas(128) AttnBwdFusedQkSmem {
    Bf16 s_k_raw[kSmemRows * kD];

    union {
        struct {
            Bf16 s_q_raw[kSmemRows * kD];
            Bf16Alias u_v_p;
            Bf16 s_do_qn[kSmemRows * kD];
            Bf16Alias u_kn_ds;
        } mat;

        struct {
            Bf16 keep_q_raw[kSmemRows * kD];
            float s_dnorm[kSmemRows * kD];
            Bf16Alias keep_kn_ds;
        } dq_epilog;

        struct {
            float s_dnorm[kSmemRows * kD];
            Bf16 keep_qn[kSmemRows * kD];
            Bf16Alias unused_b4;
        } dk_epilog;
    } work;

    float s_qg[kD], s_kg[kD], s_q_rstd[kSmemRows], s_k_rstd[kSmemRows];
    float s_dqg[kD], s_dkg[kD];
};

static_assert(sizeof(Bf16Alias) == static_cast<Sz>(kSmemRows * kD) * sizeof(Bf16));
static_assert(sizeof(AttnFwdFusedQkSmem) <= 22528U);
static_assert(sizeof(AttnBwdFusedQkSmem) <= 27648U);
static_assert(
    sizeof(AttnBwdFusedQkSmem::work.mat) == 4U * static_cast<Sz>(kSmemRows * kD) * sizeof(Bf16)
);
static_assert(sizeof(AttnBwdFusedQkSmem::work.dq_epilog) == sizeof(AttnBwdFusedQkSmem::work.mat));
static_assert(sizeof(AttnBwdFusedQkSmem::work.dk_epilog) == sizeof(AttnBwdFusedQkSmem::work.mat));

__host__ __device__ __forceinline__ constexpr Sz sz(int x) noexcept {
    return static_cast<Sz>(x);
}

[[nodiscard]] bool al16(const void* p) noexcept {
    return (p == nullptr) || ((reinterpret_cast<std::uintptr_t>(p) & 15U) == 0U);
}

template <typename Dst, typename Val>
DEV_INL void st_if(bool ok, Dst* base, Sz off, Val val) {
    if (ok) {
        *reinterpret_cast<Val*>(base + off) = val;
    }
}

DEV_INL BatchLayout make_layout(int b, int h, int heads) {
    const Sz w = sz(heads) * sz(kD), qs = 4U * w, ho = sz(h) * sz(kD), bt = sz(b) * sz(kS);
    const Sz qb = bt * qs + ho;
    return {w, qs, bt, bt * w + ho, qb, qb + w, qb + 2U * w, qb + 3U * w, sz(b * heads + h) * kS};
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

DEV_INL float4 f4_mul(float4 a, float4 b) {
    return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
}

DEV_INL float4 shfl_f4_xor(float4 v, int m) {
    const float x = __shfl_xor_sync(kFullMask, v.x, m), y = __shfl_xor_sync(kFullMask, v.y, m);
    const float z = __shfl_xor_sync(kFullMask, v.z, m), w = __shfl_xor_sync(kFullMask, v.w, m);
    return make_float4(x, y, z, w);
}

DEV_INL float2 u2f2(U32 u) {
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
}

DEV_INL void unpack_u4(uint4 u, float4& lo, float4& hi) {
    const float2 a = u2f2(u.x), b = u2f2(u.y), c = u2f2(u.z), d = u2f2(u.w);
    lo = make_float4(a.x, a.y, b.x, b.y);
    hi = make_float4(c.x, c.y, d.x, d.y);
}

DEV_INL uint4 pack_u4(float4 lo, float4 hi) {
    const U32 x = pack_bf16x2(lo.x, lo.y), y = pack_bf16x2(lo.z, lo.w);
    return make_uint4(x, y, pack_bf16x2(hi.x, hi.y), pack_bf16x2(hi.z, hi.w));
}

DEV_INL float bf8_sq(uint4 u) {
    float4 a, b;
    unpack_u4(u, a, b);
    return dot4_f32(a, a) + dot4_f32(b, b);
}

DEV_INL uint4 scale_bf8(uint4 u, float rs, float4 g0, float4 g1) {
    float4 a, b;
    unpack_u4(u, a, b);
    return pack_u4(f4_mul(f4_scale(a, rs), g0), f4_mul(f4_scale(b, rs), g1));
}

DEV_INL void load_gamma_smem(float* s_qg, float* s_kg, const float* qg, const float* kg, Sz ho) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < kD / 4) {
        const float4 one = make_float4(1.0F, 1.0F, 1.0F, 1.0F);
        reinterpret_cast<float4*>(s_qg)[tid] =
            (qg != nullptr) ? reinterpret_cast<const float4*>(qg + ho)[tid] : one;
        reinterpret_cast<float4*>(s_kg)[tid] =
            (kg != nullptr) ? reinterpret_cast<const float4*>(kg + ho)[tid] : one;
    }
}

DEV_INL void load_mat_async(Bf16* dst, const Bf16* src, Sz base, Sz st) {
    auto* dv = reinterpret_cast<uint4*>(dst);
#pragma unroll 1
    for (int i = static_cast<int>(threadIdx.x); i < kSmemRows * kOTiles; i += kThreads) {
        const int r = i >> 3, c = i & 7;
        const bool ok = (r < kS);
        const Sz off = ok ? (base + sz(r) * st + sz(c * 8)) : base;
        h100_ptx::cp_async_cg_16_l2_256b<false>(dv + r * kOTiles + swiz_d(r, c), src + off, ok);
    }
}

DEV_INL void quad_to_frag_a(FragA& a, int k0, int gc, uint4 q0, uint4 q1) {
    transpose_4x4_u32_quad(gc, q0.x, q0.y, q0.z, q0.w);
    transpose_4x4_u32_quad(gc, q1.x, q1.y, q1.z, q1.w);
    a[k0] = {q0.x, q1.x, q0.y, q1.y};
    a[k0 + 1] = {q0.z, q1.z, q0.w, q1.w};
}

DEV_INL void st_quad(Bf16* dst, Sz o0, Sz o1, int3 rc, U32 a[4], U32 b[4]) {
    transpose_4x4_u32_quad(rc.z, a[0], a[1], a[2], a[3]);
    transpose_4x4_u32_quad(rc.z, b[0], b[1], b[2], b[3]);
    st_if(rc.x < kS, dst, o0, uint4{a[0], a[1], a[2], a[3]});
    st_if(rc.y < kS, dst, o1, uint4{b[0], b[1], b[2], b[3]});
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

// Writes [39, 64] FP32 MMA output to SMEM in split-half float4 layout
// (f4[rc] = cols rc*8+0..3, f4[8+rc] = cols rc*8+4..7) for conflict-free 8-lane bwd reads.
DEV_INL void mma_store_smem_f32(const Bf16* sb, const FragP& a, float* s_dnorm) {
    const int tid = static_cast<int>(threadIdx.x), ln = tid & 31, gc = ln & 3;
    const int r0 = (tid >> 5) * 16 + (ln >> 2), r1 = r0 + 8;
#pragma unroll 1
    for (int tj = 0; tj < kOTiles; ++tj) {
        float o[4];
        gemm_pv(o, a, sb, tj);
        const int col = ((gc & 2) << 4) + tj * 4 + ((gc & 1) << 1);
        st_if(r0 < kS, s_dnorm, sz(r0 * kD + col), make_float2(o[0], o[1]));
        st_if(r1 < kS, s_dnorm, sz(r1 * kD + col), make_float2(o[2], o[3]));
    }
}

DEV_INL void mma_store_bf16(const Bf16* sb, const FragP& a, Bf16* bdst, Sz base, Sz st) {
    const int tid = static_cast<int>(threadIdx.x), ln = tid & 31, gc = ln & 3;
    const int r0 = (tid >> 5) * 16 + (ln >> 2), r1 = r0 + 8;
#pragma unroll 1
    for (int half = 0; half < kOTiles / 4; ++half) {
        U32 bf0[4], bf1[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float o[4];
            gemm_pv(o, a, sb, half * 4 + j);
            bf0[j] = pack_bf16x2(o[0], o[1]);
            bf1[j] = pack_bf16x2(o[2], o[3]);
        }
        const Sz col = sz((half * 4 + gc) * 8);
        st_quad(bdst, base + sz(r0) * st + col, base + sz(r1) * st + col, {r0, r1, gc}, bf0, bf1);
    }
}

// Loads raw Q from global [BT, 4W], computes 4-lane quad RMSNorm in registers, emits q_rstd_out,
// and quad-transposes normalized BF16 straight into FragA qa (zero SMEM for Q in Forward).
DEV_INL void load_q_norm_global(
    FragA& qa,
    const AttnG1FusedQkFwdViews& v,
    const float* s_qg,
    const BatchLayout& hl,
    int h,
    const AttnG1FusedQkConfig& cfg
) {
    const int tid = static_cast<int>(threadIdx.x), ln = tid & 31, gc = ln & 3;
    const int r0 = (tid >> 5) * 16 + (ln >> 2), r1 = r0 + 8;
    const Sz c0 = sz(gc * 8), c1 = sz((4 + gc) * 8);
    const Sz p0 = hl.qo + sz(r0) * hl.qs, p1 = hl.qo + sz(r1) * hl.qs;
    const uint4 q00 = (r0 < kS) ? *reinterpret_cast<const uint4*>(v.qgkv_bf16 + p0 + c0) : uint4{};
    const uint4 q01 = (r0 < kS) ? *reinterpret_cast<const uint4*>(v.qgkv_bf16 + p0 + c1) : uint4{};
    const uint4 q10 = (r1 < kS) ? *reinterpret_cast<const uint4*>(v.qgkv_bf16 + p1 + c0) : uint4{};
    const uint4 q11 = (r1 < kS) ? *reinterpret_cast<const uint4*>(v.qgkv_bf16 + p1 + c1) : uint4{};

    const float sq0 = shfl_sum<2>(bf8_sq(q00) + bf8_sq(q01));
    const float sq1 = shfl_sum<2>(bf8_sq(q10) + bf8_sq(q11));
    const float rs0 = (r0 < kS) ? rsqrtf(sq0 * kInvD + cfg.rms_eps) : 0.0F;
    const float rs1 = (r1 < kS) ? rsqrtf(sq1 * kInvD + cfg.rms_eps) : 0.0F;
    if (v.q_rstd_out != nullptr && gc == 0) {
        st_if(r0 < kS, v.q_rstd_out, (hl.bt + sz(r0)) * sz(cfg.heads) + sz(h), rs0);
        st_if(r1 < kS, v.q_rstd_out, (hl.bt + sz(r1)) * sz(cfg.heads) + sz(h), rs1);
    }
    const auto* g4 = reinterpret_cast<const float4*>(s_qg);
    {
        const float4 g0 = g4[gc * 2], g1 = g4[gc * 2 + 1];
        quad_to_frag_a(qa, 0, gc, scale_bf8(q00, rs0, g0, g1), scale_bf8(q10, rs1, g0, g1));
    }
    {
        const float4 g0 = g4[(4 + gc) * 2], g1 = g4[(4 + gc) * 2 + 1];
        quad_to_frag_a(qa, 2, gc, scale_bf8(q01, rs0, g0, g1), scale_bf8(q11, rs1, g0, g1));
    }
}

DEV_INL void load_q_norm_smem(FragA& fa, const Bf16* s_raw, const float* s_rs, const float* s_qg) {
    const int tid = static_cast<int>(threadIdx.x), ln = tid & 31, gc = ln & 3;
    const int r0 = (tid >> 5) * 16 + (ln >> 2), r1 = r0 + 8;
    const float rs0 = (r0 < kS) ? s_rs[r0] : 0.0F, rs1 = (r1 < kS) ? s_rs[r1] : 0.0F;
    const auto* rv = reinterpret_cast<const uint4*>(s_raw);
    const auto* g4 = reinterpret_cast<const float4*>(s_qg);
#pragma unroll
    for (int half = 0; half < kD / 32; ++half) {
        const int cb = half * 4 + gc;
        const float4 g0 = g4[cb * 2], g1 = g4[cb * 2 + 1];
        const uint4 q0 =
            (r0 < kS) ? scale_bf8(rv[r0 * kOTiles + swiz_d(r0, cb)], rs0, g0, g1) : uint4{};
        const uint4 q1 =
            (r1 < kS) ? scale_bf8(rv[r1 * kOTiles + swiz_d(r1, cb)], rs1, g0, g1) : uint4{};
        quad_to_frag_a(fa, half * 2, gc, q0, q1);
    }
}

struct RstdOut {
    float* s_rs;
    float* g_rs;
    Sz bt;
    int h, heads;
};

template <bool kWriteDst, bool kZeroPad>
DEV_INL void norm_smem(
    const Bf16* src,
    Bf16* dst,
    RstdOut ro,
    const float* s_g,
    bool has_rs,
    float eps
) {
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, ln = tid & 31;
    const int rg = ln >> 3, rc = ln & 7;
    const auto* sv = reinterpret_cast<const uint4*>(src);
    auto* dv = reinterpret_cast<uint4*>(dst);
    const float4 g0 = kWriteDst ? reinterpret_cast<const float4*>(s_g)[rc * 2] : f4_zero();
    const float4 g1 = kWriteDst ? reinterpret_cast<const float4*>(s_g)[rc * 2 + 1] : f4_zero();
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

DEV_INL void dg_bf2(U32 d, U32 rw, U32 g, U32& dr, U32& dg, float& acc) {
    const float2 fd = u2f2(d), fr = u2f2(rw), fg = u2f2(g);
    const float s0 = fsig(fg.x), s1 = fsig(fg.y), r0 = fd.x * s0, r1 = fd.y * s1;
    const float p0 = r0 * fr.x, p1 = r1 * fr.y;
    acc += p0 + p1;
    dr = pack_bf16x2(r0, r1);
    dg = pack_bf16x2(p0 * (1.0F - s0), p1 * (1.0F - s1));
}

DEV_INL void bwd_gate(
    Bf16* s_do,
    const AttnG1FusedQkBwdViews& v,
    const BatchLayout& hl,
    float& di0,
    float& di1
) {
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, ln = tid & 31;
    const int rg = ln >> 3, rc = ln & 7;
    const Sz rc_col = sz(rc * 8);
    auto* sdo_v = reinterpret_cast<uint4*>(s_do);
#pragma unroll 1
    for (int it = 0; it < 4; ++it) {
        const int r = warp * 16 + it * 4 + rg;
        float acc = 0.0F;
        if (r < kS) {
            const Sz rs = sz(r), no = hl.no + rs * hl.w + rc_col, go = hl.go + rs * hl.qs + rc_col;
            const uint4 du = *reinterpret_cast<const uint4*>(v.d_out_gated_bf16 + no);
            const uint4 ru = *reinterpret_cast<const uint4*>(v.attn_raw_bf16 + no);
            const uint4 gu = *reinterpret_cast<const uint4*>(v.qgkv_bf16 + go);
            uint4 dr_u{}, dg_u{};
            dg_bf2(du.x, ru.x, gu.x, dr_u.x, dg_u.x, acc);
            dg_bf2(du.y, ru.y, gu.y, dr_u.y, dg_u.y, acc);
            dg_bf2(du.z, ru.z, gu.z, dr_u.z, dg_u.z, acc);
            dg_bf2(du.w, ru.w, gu.w, dr_u.w, dg_u.w, acc);
            *reinterpret_cast<uint4*>(v.dqgkv_bf16_out + go) = dg_u;
            sdo_v[r * kOTiles + swiz_d(r, rc)] = dr_u;
        } else if (r < kSmemRows) {
            sdo_v[r * kOTiles + swiz_d(r, rc)] = uint4{};
        }
        acc = shfl_sum<4>(acc);
        const float d_shuf = __shfl_sync(kFullMask, acc, (ln & 12) << 1);
        if (it == (ln >> 4)) {
            di0 = d_shuf;
        } else if (it == 2 + (ln >> 4)) {
            di1 = d_shuf;
        }
    }
}

// DF1b zero-HBM backward gate: recomputes attn_raw = P @ V in registers (4 floats per tile
// to stay spill-free at 80 regs / 8 CTAs/SM on Hopper), writes coalesced dG to dqgkv_bf16_out,
// writes swizzled dO_raw (with row 39 zeroed) to s_do, and accumulates D_i in registers.
DEV_INL void bwd_recompute_gate(
    Bf16* s_do,
    const Bf16* s_v,
    const FragP& pa,
    const AttnG1FusedQkBwdViews& v,
    const BatchLayout& hl,
    float& di0,
    float& di1
) {
    const int tid = static_cast<int>(threadIdx.x), ln = tid & 31, gc = ln & 3;
    const int r0 = (tid >> 5) * 16 + (ln >> 2), r1 = r0 + 8;
    auto* sdo_v = reinterpret_cast<uint4*>(s_do);
    float acc0 = 0.0F, acc1 = 0.0F;

    auto step_pair = [](int r, float o0, float o1, U32& du, U32& gu, float& acc) {
        if (r >= kS) {
            du = 0U;
            gu = 0U;
            return;
        }
        const float2 fd = u2f2(du), fg = u2f2(gu);
        const float s0 = fsig(fg.x), s1 = fsig(fg.y);
        const float dr0 = fd.x * s0, dr1 = fd.y * s1;
        const float p0 = dr0 * o0, p1 = dr1 * o1;
        acc += p0 + p1;
        du = pack_bf16x2(dr0, dr1);
        gu = pack_bf16x2(p0 * (1.0F - s0), p1 * (1.0F - s1));
    };

#pragma unroll 1
    for (int half = 0; half < kOTiles / 4; ++half) {
        const int cb = half * 4 + gc;
        const Sz co = sz(cb * 8);
        const Sz g0_off = hl.go + sz(r0) * hl.qs + co, g1_off = hl.go + sz(r1) * hl.qs + co;
        const uint4 gv0 =
            (r0 < kS) ? *reinterpret_cast<const uint4*>(v.qgkv_bf16 + g0_off) : uint4{};
        const uint4 gv1 =
            (r1 < kS) ? *reinterpret_cast<const uint4*>(v.qgkv_bf16 + g1_off) : uint4{};
        const uint4 dv0 = (r0 < kS)
            ? *reinterpret_cast<const uint4*>(v.d_out_gated_bf16 + hl.no + sz(r0) * hl.w + co)
            : uint4{};
        const uint4 dv1 = (r1 < kS)
            ? *reinterpret_cast<const uint4*>(v.d_out_gated_bf16 + hl.no + sz(r1) * hl.w + co)
            : uint4{};

        U32 g0_u[4] = {gv0.x, gv0.y, gv0.z, gv0.w}, g1_u[4] = {gv1.x, gv1.y, gv1.z, gv1.w};
        U32 d0_u[4] = {dv0.x, dv0.y, dv0.z, dv0.w}, d1_u[4] = {dv1.x, dv1.y, dv1.z, dv1.w};
        transpose_4x4_u32_quad(gc, g0_u[0], g0_u[1], g0_u[2], g0_u[3]);
        transpose_4x4_u32_quad(gc, g1_u[0], g1_u[1], g1_u[2], g1_u[3]);
        transpose_4x4_u32_quad(gc, d0_u[0], d0_u[1], d0_u[2], d0_u[3]);
        transpose_4x4_u32_quad(gc, d1_u[0], d1_u[1], d1_u[2], d1_u[3]);

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float o[4];
            gemm_pv(o, pa, s_v, half * 4 + j);
            step_pair(r0, o[0], o[1], d0_u[j], g0_u[j], acc0);
            step_pair(r1, o[2], o[3], d1_u[j], g1_u[j], acc1);
        }

        st_quad(v.dqgkv_bf16_out, g0_off, g1_off, make_int3(r0, r1, gc), g0_u, g1_u);
        transpose_4x4_u32_quad(gc, d0_u[0], d0_u[1], d0_u[2], d0_u[3]);
        transpose_4x4_u32_quad(gc, d1_u[0], d1_u[1], d1_u[2], d1_u[3]);
        if (r0 < kSmemRows) {
            sdo_v[r0 * kOTiles + swiz_d(r0, cb)] = uint4{d0_u[0], d0_u[1], d0_u[2], d0_u[3]};
        }
        if (r1 < kSmemRows) {
            sdo_v[r1 * kOTiles + swiz_d(r1, cb)] = uint4{d1_u[0], d1_u[1], d1_u[2], d1_u[3]};
        }
    }
    di0 = shfl_sum<2>(acc0);
    di1 = shfl_sum<2>(acc1);
}

// 8-lane QK-RMSNorm backward over exact FP32 s_dnorm + raw SMEM input.
// Accumulates dgamma in registers across rows, then emits one warp reduction + SMEM atomicAdd.
DEV_INL void bwd_qk_norm(
    AttnBwdFusedQkSmem& smem,
    Bf16* out,
    bool do_gamma,
    Sz off,
    Sz qs,
    bool is_k
) {
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, ln = tid & 31;
    const int rg = ln >> 3, rc = ln & 7;
    const auto* xv =
        reinterpret_cast<const uint4*>(is_k ? smem.s_k_raw : smem.work.dq_epilog.keep_q_raw);
    const float* s_dn = is_k ? smem.work.dk_epilog.s_dnorm : smem.work.dq_epilog.s_dnorm;
    const float* s_rs = is_k ? smem.s_k_rstd : smem.s_q_rstd;
    const float* s_g = is_k ? smem.s_kg : smem.s_qg;
    float* sdg = do_gamma ? (is_k ? smem.s_dkg : smem.s_dqg) : nullptr;
    const float4 g0 = reinterpret_cast<const float4*>(s_g)[rc * 2];
    const float4 g1 = reinterpret_cast<const float4*>(s_g)[rc * 2 + 1];
    float4 acc0 = f4_zero(), acc1 = f4_zero();
#pragma unroll 1
    for (int it = 0; it < 4; ++it) {
        if (warp * 16 + it * 4 >= kS) {
            break;
        }
        const int r = warp * 16 + it * 4 + rg;
        float4 x0 = f4_zero(), x1 = f4_zero(), dn0 = f4_zero(), dn1 = f4_zero();
        float rs = 0.0F;
        if (r < kS) {
            unpack_u4(xv[r * kOTiles + swiz_d(r, rc)], x0, x1);
            const auto* dnr = reinterpret_cast<const float4*>(s_dn + r * kD);
            dn0 = dnr[rc];
            dn1 = dnr[8 + rc];
            rs = s_rs[r];
        }
        const float4 dg0 = f4_mul(dn0, g0), dg1 = f4_mul(dn1, g1);
        const float dot_gx = shfl_sum<4>(dot4_f32(dg0, x0) + dot4_f32(dg1, x1));
        if (r < kS) {
            const float cc = (dot_gx * kInvD) * rs * rs;
            const float4 dx0 = f4_scale(f4_fma_s(-cc, x0, dg0), rs);
            const float4 dx1 = f4_scale(f4_fma_s(-cc, x1, dg1), rs);
            *reinterpret_cast<uint4*>(out + off + sz(r) * qs + sz(rc * 8)) = pack_u4(dx0, dx1);
            if (sdg != nullptr) {
                acc0 = f4_fma_s(rs, f4_mul(dn0, x0), acc0);
                acc1 = f4_fma_s(rs, f4_mul(dn1, x1), acc1);
            }
        }
    }
    if (sdg != nullptr) {
        acc0 = f4_add(acc0, shfl_f4_xor(acc0, 8));
        acc0 = f4_add(acc0, shfl_f4_xor(acc0, 16));
        acc1 = f4_add(acc1, shfl_f4_xor(acc1, 8));
        acc1 = f4_add(acc1, shfl_f4_xor(acc1, 16));
        if (rg == 0) {
            const int c0 = rc * 8;
            atomicAdd(sdg + c0 + 0, acc0.x);
            atomicAdd(sdg + c0 + 1, acc0.y);
            atomicAdd(sdg + c0 + 2, acc0.z);
            atomicAdd(sdg + c0 + 3, acc0.w);
            atomicAdd(sdg + c0 + 4, acc1.x);
            atomicAdd(sdg + c0 + 5, acc1.y);
            atomicAdd(sdg + c0 + 6, acc1.z);
            atomicAdd(sdg + c0 + 7, acc1.w);
        }
    }
}

DEV_INL void flush_gamma_v4(float* dst, const float* s_dg) {
    // Use warp-2 upper half-warp (tids 80..95) so ptxas never hoists/CSEs (ho + tid*4) from
    // pre-loop load_gamma_smem (tids 0..15) across the persistent batch loop.
    const int i = static_cast<int>(threadIdx.x) - (kThreads - kD / 4);
    if (dst != nullptr && i >= 0) {
        const Sz ho = sz(static_cast<int>(blockIdx.y)) * sz(kD);
        const float4 t = reinterpret_cast<const float4*>(s_dg)[i];
        h100_ptx::red_global_add_v4_f32(dst + ho + sz(i * 4), t.x, t.y, t.z, t.w);
    }
}

// Persistent Hopper fused QK-RMSNorm + FlashAttn-G1 forward (T=39, HD=64):
// eliminates q_norm/k_norm HBM traffic via in-register Q norm, in-SMEM K norm,
// 2-stage inter-batch cp.async.cg.L2::256B prefetch, and 1-step gemm_pv || fsig pipelining.
// kWriteRaw=false (DF1b hot path) eliminates raw0/raw1 registers, BF16 packing, and HBM writes.
template <bool kWriteRaw>
__global__ __launch_bounds__(kThreads, kFwdMinBlocks) void v71_attn_g1_fused_qk_fwd_h100_kernel(
    AttnG1FusedQkConfig cfg,
    AttnG1FusedQkFwdViews v
) {
    __shared__ AttnFwdFusedQkSmem smem;
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int g_col = lane & 3, r0 = warp * 16 + (lane >> 2), r1 = r0 + 8;
    const int h = static_cast<int>(blockIdx.y), b0 = static_cast<int>(blockIdx.x);
    const int b_stride = static_cast<int>(gridDim.x);

    load_gamma_smem(smem.s_qg, smem.s_kg, v.q_gamma, v.k_gamma, sz(h) * sz(kD));
    if (b0 < cfg.batch) {
        const BatchLayout hl0 = make_layout(b0, h, cfg.heads);
        load_mat_async(smem.sk[0], v.qgkv_bf16, hl0.ko, hl0.qs);
        load_mat_async(smem.sv[0], v.qgkv_bf16, hl0.vo, hl0.qs);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    __syncthreads();

    const float sc_l2 = cfg.scale * kLog2E;
    const bool do_health = cfg.compute_health && (v.g1_head_stats != nullptr);
    float hs[4]{};

    int stg = 0;
    for (int b = b0; b < cfg.batch; b += b_stride, stg ^= 1) {
        const BatchLayout hl = make_layout(b, h, cfg.heads);
        FragA qa;
        load_q_norm_global(qa, v, smem.s_qg, hl, h, cfg);
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();

        Bf16* sk_cur = smem.sk[stg];
        const Bf16* sv_cur = smem.sv[stg];
        const RstdOut kro{nullptr, v.k_rstd_out, hl.bt, h, cfg.heads};
        norm_smem<true, false>(sk_cur, sk_cur, kro, smem.s_kg, false, cfg.rms_eps);
        const int b_nxt = b + b_stride;
        if (b_nxt < cfg.batch) {
            const BatchLayout hn = make_layout(b_nxt, h, cfg.heads);
            load_mat_async(smem.sk[stg ^ 1], v.qgkv_bf16, hn.ko, hn.qs);
            load_mat_async(smem.sv[stg ^ 1], v.qgkv_bf16, hn.vo, hn.qs);
            asm volatile("cp.async.commit_group;\n" ::: "memory");
        }
        __syncthreads();

        float s[kNTiles][4], mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
        for (int t = 0; t < kNTiles; ++t) {
            gemm_nt(s[t], qa, sk_cur, t);
            const int c0 = t * 8 + g_col * 2;
            s[t][0] = (c0 < kS) ? (s[t][0] * sc_l2) : -INFINITY;
            s[t][1] = (c0 + 1 < kS) ? (s[t][1] * sc_l2) : -INFINITY;
            s[t][2] = (c0 < kS) ? (s[t][2] * sc_l2) : -INFINITY;
            s[t][3] = (c0 + 1 < kS) ? (s[t][3] * sc_l2) : -INFINITY;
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
            s[t][0] = fast_exp2f(s[t][0] - mx0);
            s[t][1] = fast_exp2f(s[t][1] - mx0);
            s[t][2] = fast_exp2f(s[t][2] - mx1);
            s[t][3] = fast_exp2f(s[t][3] - mx1);
            sum0 += s[t][0] + s[t][1];
            sum1 += s[t][2] + s[t][3];
        }
        sum0 = shfl_sum<2>(sum0);
        sum1 = shfl_sum<2>(sum1);
        if (v.lse_out != nullptr && g_col == 0) {
            st_if(r0 < kS, v.lse_out, hl.lo + sz(r0), fmaf(mx0, kLn2, logf(sum0)));
            st_if(r1 < kS, v.lse_out, hl.lo + sz(r1), fmaf(mx1, kLn2, logf(sum1)));
        }

        const float inv0 = __frcp_rn(sum0), inv1 = __frcp_rn(sum1);
        FragP pa;
#pragma unroll
        for (int kk = 0; kk < kPSteps; ++kk) {
            const int t0 = kk * 2, t1 = t0 + 1;
            pa[kk].x = pack_bf16x2(s[t0][0] * inv0, s[t0][1] * inv0);
            pa[kk].y = pack_bf16x2(s[t0][2] * inv1, s[t0][3] * inv1);
            pa[kk].z = (t1 < kNTiles) ? pack_bf16x2(s[t1][0] * inv0, s[t1][1] * inv0) : 0U;
            pa[kk].w = (t1 < kNTiles) ? pack_bf16x2(s[t1][2] * inv1, s[t1][3] * inv1) : 0U;
        }

        auto apply_row = [&](int r, float o0, float o1, U32 gp, U32& raw_u) -> U32 {
            if (r >= kS) {
                if constexpr (kWriteRaw) {
                    raw_u = 0U;
                }
                return 0U;
            }
            if constexpr (kWriteRaw) {
                raw_u = pack_bf16x2(o0, o1);
            }
            const float2 gz = u2f2(gp);
            const float g0 = fsig(gz.x), g1 = fsig(gz.y);
            if (do_health) {
                hs[0] += g0 + g1;
                hs[1] = fmaf(g0, g0, fmaf(g1, g1, hs[1]));
                hs[2] += ((g0 < 0.05F) ? 1.0F : 0.0F) + ((g1 < 0.05F) ? 1.0F : 0.0F);
                hs[3] += ((g0 > 0.95F) ? 1.0F : 0.0F) + ((g1 > 0.95F) ? 1.0F : 0.0F);
            }
            return pack_bf16x2(o0 * g0, o1 * g1);
        };

#pragma unroll 1
        for (int half = 0; half < kOTiles / 4; ++half) {
            const Sz co = sz((half * 4 + g_col) * 8);
            const uint4 gv0 = (r0 < kS)
                ? *reinterpret_cast<const uint4*>(v.qgkv_bf16 + hl.go + sz(r0) * hl.qs + co)
                : uint4{};
            const uint4 gv1 = (r1 < kS)
                ? *reinterpret_cast<const uint4*>(v.qgkv_bf16 + hl.go + sz(r1) * hl.qs + co)
                : uint4{};
            U32 g0_u[4] = {gv0.x, gv0.y, gv0.z, gv0.w}, g1_u[4] = {gv1.x, gv1.y, gv1.z, gv1.w};
            transpose_4x4_u32_quad(g_col, g0_u[0], g0_u[1], g0_u[2], g0_u[3]);
            transpose_4x4_u32_quad(g_col, g1_u[0], g1_u[1], g1_u[2], g1_u[3]);

            U32 bf0[4], bf1[4], raw0[4]{}, raw1[4]{};
            float o_cur[4];
            gemm_pv(o_cur, pa, sv_cur, half * 4);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float o_nxt[4];
                if (j < 3) {
                    gemm_pv(o_nxt, pa, sv_cur, half * 4 + j + 1);
                }
                bf0[j] = apply_row(r0, o_cur[0], o_cur[1], g0_u[j], raw0[j]);
                bf1[j] = apply_row(r1, o_cur[2], o_cur[3], g1_u[j], raw1[j]);
                if (j < 3) {
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        o_cur[k] = o_nxt[k];
                    }
                }
            }
            const Sz nr0 = hl.no + sz(r0) * hl.w + co, nr1 = hl.no + sz(r1) * hl.w + co;
            const int3 rc = make_int3(r0, r1, g_col);
            if constexpr (kWriteRaw) {
                st_quad(v.attn_raw_bf16_out, nr0, nr1, rc, raw0, raw1);
            } else {
                (void)raw0;
                (void)raw1;
            }
            st_quad(v.out_gated_bf16, nr0, nr1, rc, bf0, bf1);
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
                atomicAdd(v.g1_head_stats + h * 4 + tid, tot);
            }
        }
    }
}

// Persistent Hopper fused QK-RMSNorm + FlashAttn-G1 backward (T=39, HD=64):
// 5-slot phase-aliased SMEM (28,032 B incl. 1 KiB reserve -> 8 CTAs/SM on Hopper),
// 2-group cp.async (V overlaps QK norm + P), optional DF1b on-the-fly attn_raw = P @ V
// recomputation (kRecomputeAttnRaw=true, zero attn_raw HBM traffic), dV-before-dQ scheduling
// so pa/dsa never stay live across bwd_qk_norm, and one vector red.v4 per CTA.
template <bool kRecomputeAttnRaw>
__global__ __launch_bounds__(kThreads, kBwdMinBlocks) void v71_attn_g1_fused_qk_bwd_h100_kernel(
    AttnG1FusedQkConfig cfg,
    AttnG1FusedQkBwdViews v
) {
    __shared__ AttnBwdFusedQkSmem smem;
    {
        const int tid = static_cast<int>(threadIdx.x);
        const Sz ho = sz(static_cast<int>(blockIdx.y)) * sz(kD);
        load_gamma_smem(smem.s_qg, smem.s_kg, v.q_gamma, v.k_gamma, ho);
        if (tid < kD / 4) {
            reinterpret_cast<float4*>(smem.s_dqg)[tid] = f4_zero();
            reinterpret_cast<float4*>(smem.s_dkg)[tid] = f4_zero();
        }
    }
    __syncthreads();

    for (int b = static_cast<int>(blockIdx.x); b < cfg.batch; b += static_cast<int>(gridDim.x)) {
        const int h = static_cast<int>(blockIdx.y);
        float d_i0 = 0.0F, d_i1 = 0.0F, lse0 = 0.0F, lse1 = 0.0F;
        {
            const int tid = static_cast<int>(threadIdx.x), lane = tid & 31;
            const int r0 = (tid >> 5) * 16 + (lane >> 2), r1 = r0 + 8;
            const BatchLayout hl = make_layout(b, h, cfg.heads);
            // Group 0: K_raw (B0), Q_raw (B1); Group 1: V (B2) overlaps Phase 1a + 1b.
            load_mat_async(smem.s_k_raw, v.qgkv_bf16, hl.ko, hl.qs);
            load_mat_async(smem.work.mat.s_q_raw, v.qgkv_bf16, hl.qo, hl.qs);
            asm volatile("cp.async.commit_group;\n" ::: "memory");
            load_mat_async(smem.work.mat.u_v_p.mat, v.qgkv_bf16, hl.vo, hl.qs);
            asm volatile("cp.async.commit_group;\n" ::: "memory");

            if (tid < kS) {
                const Sz rh = (hl.bt + sz(tid)) * sz(cfg.heads) + sz(h);
                if (v.q_rstd != nullptr) {
                    smem.s_q_rstd[tid] = v.q_rstd[rh];
                }
                if (v.k_rstd != nullptr) {
                    smem.s_k_rstd[tid] = v.k_rstd[rh];
                }
            } else if (tid == kS) {
                smem.s_q_rstd[kS] = 0.0F;
                smem.s_k_rstd[kS] = 0.0F;
            }
            lse0 = (r0 < kS) ? (v.lse[hl.lo + sz(r0)] * kLog2E) : 0.0F;
            lse1 = (r1 < kS) ? (v.lse[hl.lo + sz(r1)] * kLog2E) : 0.0F;
            if constexpr (!kRecomputeAttnRaw) {
                bwd_gate(smem.work.mat.s_do_qn, v, hl, d_i0, d_i1);
            }
        }
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();

        // Phase 1a: normalize K_raw -> K_norm (B4) and Q_raw -> FragA fa.
        const RstdOut kro{smem.s_k_rstd, nullptr, 0U, 0, 1};
        const RstdOut qro{smem.s_q_rstd, nullptr, 0U, 0, 1};
        Bf16* s_kn = smem.work.mat.u_kn_ds.mat;
        Bf16* s_vn = smem.work.mat.u_v_p.mat;
        norm_smem<true, true>(smem.s_k_raw, s_kn, kro, smem.s_kg, v.k_rstd != nullptr, cfg.rms_eps);
        if (v.q_rstd == nullptr) {
            norm_smem<false, false>(
                smem.work.mat.s_q_raw,
                nullptr,
                qro,
                nullptr,
                false,
                cfg.rms_eps
            );
            __syncwarp();
        }
        FragA fa;
        load_q_norm_smem(fa, smem.work.mat.s_q_raw, smem.s_q_rstd, smem.s_qg);
        __syncthreads();

        // Phase 1b: P = exp2(Q_norm @ K_norm^T * scale - lse) -> FragP pa.
        FragP pa{};
        {
            const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, g_col = lane & 3;
            const int r0 = (tid >> 5) * 16 + (lane >> 2), r1 = r0 + 8;
            const float sc_l2 = cfg.scale * kLog2E;
            auto pack_p = [&](int t, const float s[4], U32& p0, U32& p1) {
                const int c0 = t * 8 + g_col * 2;
                const float q0 = (r0 < kS && c0 < kS) ? fast_exp2f(s[0] * sc_l2 - lse0) : 0.0F;
                const float q1 = (r0 < kS && c0 + 1 < kS) ? fast_exp2f(s[1] * sc_l2 - lse0) : 0.0F;
                const float q2 = (r1 < kS && c0 < kS) ? fast_exp2f(s[2] * sc_l2 - lse1) : 0.0F;
                const float q3 = (r1 < kS && c0 + 1 < kS) ? fast_exp2f(s[3] * sc_l2 - lse1) : 0.0F;
                p0 = pack_bf16x2(q0, q1);
                p1 = pack_bf16x2(q2, q3);
            };
            float s_cur[4], s_nxt[4];
            gemm_nt(s_cur, fa, s_kn, 0);
            gemm_nt(s_nxt, fa, s_kn, 1);
            pack_p(0, s_cur, pa[0].x, pa[0].y);
            gemm_nt(s_cur, fa, s_kn, 2);
            pack_p(1, s_nxt, pa[0].z, pa[0].w);
            gemm_nt(s_nxt, fa, s_kn, 3);
            pack_p(2, s_cur, pa[1].x, pa[1].y);
            gemm_nt(s_cur, fa, s_kn, 4);
            pack_p(3, s_nxt, pa[1].z, pa[1].w);
            pack_p(4, s_cur, pa[2].x, pa[2].y);
        }

        // Wait for V (group 1) in B2 before reading V.
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();

        // Phase 1c (DF1b): recompute attn_raw = P @ V -> dG global, D_i regs, dO_raw -> B3.
        if constexpr (kRecomputeAttnRaw) {
            const BatchLayout hl = make_layout(b, h, cfg.heads);
            bwd_recompute_gate(smem.work.mat.s_do_qn, s_vn, pa, v, hl, d_i0, d_i1);
            __syncthreads();
        }

        // Phase 2: dP = dO_raw (B3) @ V^T (B2) -> dS = P * (dP - D_i) * scale -> FragP dsa.
        load_a_frags(fa, smem.work.mat.s_do_qn);
        FragP dsa{};
        {
            const float sc = cfg.scale;
            auto ds_tile = [&](int t, U32 p0, U32 p1, U32& ds0, U32& ds1) {
                float dp[4];
                gemm_nt(dp, fa, s_vn, t);
                const float2 f0 = u2f2(p0), f1 = u2f2(p1);
                ds0 = pack_bf16x2(f0.x * (dp[0] - d_i0) * sc, f0.y * (dp[1] - d_i0) * sc);
                ds1 = pack_bf16x2(f1.x * (dp[2] - d_i1) * sc, f1.y * (dp[3] - d_i1) * sc);
            };
            ds_tile(0, pa[0].x, pa[0].y, dsa[0].x, dsa[0].y);
            ds_tile(1, pa[0].z, pa[0].w, dsa[0].z, dsa[0].w);
            ds_tile(2, pa[1].x, pa[1].y, dsa[1].x, dsa[1].y);
            ds_tile(3, pa[1].z, pa[1].w, dsa[1].z, dsa[1].w);
            ds_tile(4, pa[2].x, pa[2].y, dsa[2].x, dsa[2].y);
        }

        // Phase 3: V (B2) is dead -> stage P into B2 (pa dies!) -> dV = P^T @ dO_raw (B3) -> global.
        __syncthreads();
        store_p(smem.work.mat.u_v_p.pmat, pa);
        __syncthreads();
        FragP a_tr;
        load_tr_p(a_tr, smem.work.mat.u_v_p.pmat);
        {
            const BatchLayout hl = make_layout(b, h, cfg.heads);
            mma_store_bf16(smem.work.mat.s_do_qn, a_tr, v.dqgkv_bf16_out, hl.vo, hl.qs);
        }

        // Phase 4: P (B2) & dO_raw (B3) are dead -> dQ_norm = dS @ K_norm (B4) into FP32 B2..B3,
        // then K_norm (B4) is dead -> store dS into B4 (dsa dies!) and run QK-RMSNorm bwd for dQ.
        __syncthreads();
        mma_store_smem_f32(smem.work.dq_epilog.keep_kn_ds.mat, dsa, smem.work.dq_epilog.s_dnorm);
        __syncthreads();
        store_p(smem.work.dq_epilog.keep_kn_ds.pmat, dsa);
        {
            const BatchLayout hl = make_layout(b, h, cfg.heads);
            bwd_qk_norm(smem, v.dqgkv_bf16_out, v.dq_gamma_out != nullptr, hl.qo, hl.qs, false);
        }

        // Phase 5: load dS^T from B4 & reconstruct Q_norm (B1 -> B3), then dK_norm into FP32 B1..B2
        // -> QK-RMSNorm bwd for dK_raw + s_dkg.
        __syncthreads();
        load_tr_p(a_tr, smem.work.mat.u_kn_ds.pmat);
        norm_smem<true, true>(
            smem.work.mat.s_q_raw,
            smem.work.mat.s_do_qn,
            qro,
            smem.s_qg,
            true,
            cfg.rms_eps
        );
        __syncthreads();
        mma_store_smem_f32(smem.work.dk_epilog.keep_qn, a_tr, smem.work.dk_epilog.s_dnorm);
        __syncthreads();
        {
            const BatchLayout hl = make_layout(b, h, cfg.heads);
            bwd_qk_norm(smem, v.dqgkv_bf16_out, v.dk_gamma_out != nullptr, hl.ko, hl.qs, true);
        }
        __syncthreads();
    }

    flush_gamma_v4(v.dq_gamma_out, smem.s_dqg);
    flush_gamma_v4(v.dk_gamma_out, smem.s_dkg);
}

#undef DEV_INL

void ensure_h100_fused_qk_smem_carveout(cudaStream_t s) noexcept {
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
        (void)cudaFuncSetAttribute(v71_attn_g1_fused_qk_fwd_h100_kernel<false>, kAttr, 100);
        (void)cudaFuncSetAttribute(v71_attn_g1_fused_qk_fwd_h100_kernel<true>, kAttr, 100);
        (void)cudaFuncSetAttribute(v71_attn_g1_fused_qk_bwd_h100_kernel<false>, kAttr, 100);
        (void)cudaFuncSetAttribute(v71_attn_g1_fused_qk_bwd_h100_kernel<true>, kAttr, 100);
        done_mask.fetch_or(bit, std::memory_order_relaxed);
    }
}

dim3 make_persistent_grid(int batch, int heads, int mult) noexcept {
    const int bph = std::min(batch, std::max(1, (detail::query_cur_sm_count() * mult) / heads));
    return dim3(static_cast<unsigned int>(bph), static_cast<unsigned int>(heads));
}

}  // namespace

bool try_launch_v71_attn_g1_fused_qk_fwd_h100(
    const AttnG1FusedQkConfig& cfg,
    const AttnG1FusedQkFwdViews& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0 || cfg.seq_len != kS || cfg.head_dim != kD || cfg.heads <= 0 ||
        v.qgkv_bf16 == nullptr || v.out_gated_bf16 == nullptr || !al16(v.qgkv_bf16) ||
        !al16(v.out_gated_bf16) || !al16(v.attn_raw_bf16_out) || !al16(v.q_gamma) ||
        !al16(v.k_gamma)) {
        return false;
    }
    ensure_h100_fused_qk_smem_carveout(stream);
    const dim3 grid = make_persistent_grid(cfg.batch, cfg.heads, 8);
    if (v.attn_raw_bf16_out != nullptr) {
        v71_attn_g1_fused_qk_fwd_h100_kernel<true><<<grid, kThreads, 0U, stream>>>(cfg, v);
    } else {
        v71_attn_g1_fused_qk_fwd_h100_kernel<false><<<grid, kThreads, 0U, stream>>>(cfg, v);
    }
    return true;
}

bool try_launch_v71_attn_g1_fused_qk_bwd_h100(
    const AttnG1FusedQkConfig& cfg,
    const AttnG1FusedQkBwdViews& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0 || cfg.seq_len != kS || cfg.head_dim != kD || cfg.heads <= 0 ||
        v.qgkv_bf16 == nullptr || v.d_out_gated_bf16 == nullptr || v.lse == nullptr ||
        v.dqgkv_bf16_out == nullptr || !al16(v.qgkv_bf16) || !al16(v.attn_raw_bf16) ||
        !al16(v.d_out_gated_bf16) || !al16(v.dqgkv_bf16_out) || !al16(v.q_gamma) ||
        !al16(v.k_gamma) || !al16(v.dq_gamma_out) || !al16(v.dk_gamma_out)) {
        return false;
    }
    ensure_h100_fused_qk_smem_carveout(stream);
    const dim3 grid = make_persistent_grid(cfg.batch, cfg.heads, 8);
    if (v.attn_raw_bf16 == nullptr) {
        v71_attn_g1_fused_qk_bwd_h100_kernel<true><<<grid, kThreads, 0U, stream>>>(cfg, v);
    } else {
        v71_attn_g1_fused_qk_bwd_h100_kernel<false><<<grid, kThreads, 0U, stream>>>(cfg, v);
    }
    return true;
}

}  // namespace hydra3::v71::kernels
