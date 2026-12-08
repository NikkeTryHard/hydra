#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>

#include "detail/attn_common.cuh"
#include "detail/v71_vec4_common.cuh"
#include "hydra3/v71/arch/h100_opt.cuh"
#include "v71/arch/h100/detail/h100_env.cuh"
#include "v71/arch/h100/detail/h100_ptx.cuh"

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
constexpr int kRingSlots = 5;
constexpr float kInvD = 1.0F / static_cast<float>(kD);
constexpr float kLog2E = 1.4426950408889634074F, kLn2 = 0.69314718055994530942F;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
constexpr int kFwdMinBlocks = 9, kBwdMinBlocks = 6;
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

// 2-stage inter-batch K/V async staging (20,480 B) + pinned gamma & health (560 B) = 21,120 B
// user -> 22,144 B incl. 1 KiB Hopper reserve (9 * 22,144 B = 199,296 B <= 196 KiB).
struct alignas(128) AttnFwdFusedQkSmem {
    Bf16 sk[2][kSmemRows * kD], sv[2][kSmemRows * kD];
    float s_qg[kD], s_kg[kD], s_health[kWarps][4];
};

// Conflict-free 6-slot rotating ring backward SMEM (32,000 B user -> 33,024 B incl. 1 KiB
// Hopper reserve; 6 * 33,024 B = 198,144 B <= 196 KiB -> full 6 CTAs/SM + 60 KiB L1):
//   s_ring[5] (25,600 B): 5 rotating slots per batch with ring_base = (ring_base + 3) % 5:
//     +0 = K_raw | +1 = Q_raw -> Q_norm (in-place end of Phase 4) | +2 = K_norm -> dS
//     +3 = dO_raw -> next K_raw (cp.async end of Phase 3)
//     +4 = P      -> next Q_raw (cp.async end of Phase 3)
//   s_v       ( 5,120 B): fixed V slot -> next V (cp.async end of Phase 3, untouched Ph 4-5)
//   CTA epilogue reuses s_ring[0] as float[2][kWarps][kD] (1,536 B) after batch loop exits.
struct alignas(128) AttnBwdFusedQkSmem {
    union {
        Bf16Alias s_ring[kRingSlots];
        float s_epilog[2][kWarps][kD];
    };

    Bf16Alias s_v;
    float s_qg[kD], s_kg[kD];
    float s_q_rstd[2][kSmemRows], s_k_rstd[2][kSmemRows];
    int s_b_nxt;
};

static_assert(sizeof(Bf16Alias) == static_cast<Sz>(kSmemRows * kD) * sizeof(Bf16));
static_assert(sizeof(AttnFwdFusedQkSmem) <= 22528U);
static_assert(sizeof(AttnBwdFusedQkSmem) <= 32000U);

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

DEV_INL float fast_rcpf(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

DEV_INL float fsig(float z) {
    return fast_rcpf(1.0F + fast_exp2f(-z * kLog2E));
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

// 0-reg L1 sector prefetch: 4 lanes (gc = 0..3) at +gc*16 BF16 (= +gc*32 B) cover all 4x 32B
// sectors of a 128B row in 2 insns/warp (r0 and r1).
DEV_INL void prefetch_row_l1(const Bf16* base, Sz off, Sz st, int r0, int r1, int gc) {
    const U32 st32 = static_cast<U32>(st), col32 = static_cast<U32>(gc * 16);
    const Bf16* p = base + off;
    if (r0 < kS) {
        h100_ptx::prefetch_global_l1(p + static_cast<U32>(r0) * st32 + col32);
    }
    if (r1 < kS) {
        h100_ptx::prefetch_global_l1(p + static_cast<U32>(r1) * st32 + col32);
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
    if (rc.x < kS) {
        h100_ptx::st_global_v4_u32(dst + o0, uint4{a[0], a[1], a[2], a[3]});
    }
    if (rc.y < kS) {
        h100_ptx::st_global_v4_u32(dst + o1, uint4{b[0], b[1], b[2], b[3]});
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

// Warp-level swizzled store of one m16n16 FragA tile into SMEM:
// warps 0..1 write rows 0..31 via stmatrix.x4; warp 2 writes rows 32..39 via stmatrix.x2
// (zero duplicate writes -> racecheck-clean).
DEV_INL void store_frag_a_tile(Bf16* sm, int kk, uint4 f) {
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, ln = tid & 31;
    if (warp < 2) {
        const int sr = warp * 16 + (ln & 15), co = ln >> 4;
        Bf16* p = sm + sr * kD + swiz_d(sr, kk * 2 + co) * 8;
        stmatrix_x4(p, f.x, f.y, f.z, f.w);
    } else {
        const int sr = 32 + (ln & 7), co = (ln >> 3) & 1;
        Bf16* p = sm + sr * kD + swiz_d(sr, kk * 2 + co) * 8;
        h100_ptx::stmatrix_x2(p, f.x, f.z);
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

DEV_INL void mma_store_bf16(const Bf16* sb, const FragP& a, Bf16* bdst, Sz base, Sz st) {
    const int tid = static_cast<int>(threadIdx.x), ln = tid & 31, gc = ln & 3;
    const int r0 = (tid >> 5) * 16 + (ln >> 2), r1 = r0 + 8;
    Bf16* dst = bdst + base;
    const U32 st32 = static_cast<U32>(st);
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
        const U32 col32 = static_cast<U32>((half * 4 + gc) * 8);
        st_quad(
            dst,
            static_cast<Sz>(static_cast<U32>(r0) * st32 + col32),
            static_cast<Sz>(static_cast<U32>(r1) * st32 + col32),
            {r0, r1, gc},
            bf0,
            bf1
        );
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
    const Bf16* q_base = v.qgkv_bf16 + hl.qo;
    const U32 qs32 = static_cast<U32>(hl.qs);
    const U32 c0 = static_cast<U32>(gc * 8), c1 = static_cast<U32>((4 + gc) * 8);
    const U32 p0 = static_cast<U32>(r0) * qs32, p1 = static_cast<U32>(r1) * qs32;
    const uint4 q00 = (r0 < kS) ? *reinterpret_cast<const uint4*>(q_base + p0 + c0) : uint4{};
    const uint4 q01 = (r0 < kS) ? *reinterpret_cast<const uint4*>(q_base + p0 + c1) : uint4{};
    const uint4 q10 = (r1 < kS) ? *reinterpret_cast<const uint4*>(q_base + p1 + c0) : uint4{};
    const uint4 q11 = (r1 < kS) ? *reinterpret_cast<const uint4*>(q_base + p1 + c1) : uint4{};

    const float sq0 = shfl_sum<2>(bf8_sq(q00) + bf8_sq(q01));
    const float sq1 = shfl_sum<2>(bf8_sq(q10) + bf8_sq(q11));
    const float rs0 = (r0 < kS) ? rsqrtf(sq0 * kInvD + cfg.rms_eps) : 0.0F;
    const float rs1 = (r1 < kS) ? rsqrtf(sq1 * kInvD + cfg.rms_eps) : 0.0F;
    if (v.q_rstd_out != nullptr) {
        if (gc == 0) {
            st_if(r0 < kS, v.q_rstd_out, (hl.bt + sz(r0)) * sz(cfg.heads) + sz(h), rs0);
            st_if(r1 < kS, v.q_rstd_out, (hl.bt + sz(r1)) * sz(cfg.heads) + sz(h), rs1);
        }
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
    const U32 rc_col = static_cast<U32>(rc * 8);
    const U32 w32 = static_cast<U32>(hl.w), qs32 = static_cast<U32>(hl.qs);
    const Bf16* do_base = v.d_out_gated_bf16 + hl.no;
    const Bf16* raw_base = v.attn_raw_bf16 + hl.no;
    const Bf16* g_base = v.qgkv_bf16 + hl.go;
    Bf16* dg_base = v.dqgkv_bf16_out + hl.go;
    auto* sdo_v = reinterpret_cast<uint4*>(s_do);
#pragma unroll 1
    for (int it = 0; it < 4; ++it) {
        const int r = warp * 16 + it * 4 + rg;
        float acc = 0.0F;
        if (r < kS) {
            const U32 ru32 = static_cast<U32>(r);
            const U32 no = ru32 * w32 + rc_col, go = ru32 * qs32 + rc_col;
            const uint4 du = *reinterpret_cast<const uint4*>(do_base + no);
            const uint4 ru = *reinterpret_cast<const uint4*>(raw_base + no);
            const uint4 gu = *reinterpret_cast<const uint4*>(g_base + go);
            uint4 dr_u{}, dg_u{};
            dg_bf2(du.x, ru.x, gu.x, dr_u.x, dg_u.x, acc);
            dg_bf2(du.y, ru.y, gu.y, dr_u.y, dg_u.y, acc);
            dg_bf2(du.z, ru.z, gu.z, dr_u.z, dg_u.z, acc);
            dg_bf2(du.w, ru.w, gu.w, dr_u.w, dg_u.w, acc);
            h100_ptx::st_global_v4_u32(dg_base + go, dg_u);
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

// DF1b zero-HBM backward gate: 1-step gemm_pv || fsig pipelined recompute of attn_raw = P @ V,
// coalesced STG.E.128 dG store, direct FragA pass-through for Phase 2 (saves Sync + 4x ldmatrix),
// and racecheck-clean stmatrix.x4 (warps 0..1) / stmatrix.x2 (warp 2) store of dO_raw to s_do.
DEV_INL void bwd_recompute_gate(
    Bf16* s_do,
    FragA& fa,
    const Bf16* s_v,
    const FragP& pa,
    const AttnG1FusedQkBwdViews& v,
    const BatchLayout& hl,
    float& di0,
    float& di1
) {
    const int tid = static_cast<int>(threadIdx.x), ln = tid & 31, gc = ln & 3;
    const int r0 = (tid >> 5) * 16 + (ln >> 2), r1 = r0 + 8;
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

    const Bf16* g_base = v.qgkv_bf16 + hl.go;
    const Bf16* do_base = v.d_out_gated_bf16 + hl.no;
    Bf16* dg_base = v.dqgkv_bf16_out + hl.go;
    const U32 qs32 = static_cast<U32>(hl.qs), w32 = static_cast<U32>(hl.w);
#pragma unroll 1
    for (int half = 0; half < kOTiles / 4; ++half) {
        const U32 co = static_cast<U32>((half * 4 + gc) * 8);
        const U32 g0_off = static_cast<U32>(r0) * qs32 + co;
        const U32 g1_off = static_cast<U32>(r1) * qs32 + co;
        const uint4 gv0 = (r0 < kS) ? *reinterpret_cast<const uint4*>(g_base + g0_off) : uint4{};
        const uint4 gv1 = (r1 < kS) ? *reinterpret_cast<const uint4*>(g_base + g1_off) : uint4{};
        const uint4 dv0 = (r0 < kS)
            ? *reinterpret_cast<const uint4*>(do_base + static_cast<U32>(r0) * w32 + co)
            : uint4{};
        const uint4 dv1 = (r1 < kS)
            ? *reinterpret_cast<const uint4*>(do_base + static_cast<U32>(r1) * w32 + co)
            : uint4{};

        U32 g0_u[4] = {gv0.x, gv0.y, gv0.z, gv0.w}, g1_u[4] = {gv1.x, gv1.y, gv1.z, gv1.w};
        U32 d0_u[4] = {dv0.x, dv0.y, dv0.z, dv0.w}, d1_u[4] = {dv1.x, dv1.y, dv1.z, dv1.w};
        transpose_4x4_u32_quad(gc, g0_u[0], g0_u[1], g0_u[2], g0_u[3]);
        transpose_4x4_u32_quad(gc, g1_u[0], g1_u[1], g1_u[2], g1_u[3]);
        transpose_4x4_u32_quad(gc, d0_u[0], d0_u[1], d0_u[2], d0_u[3]);
        transpose_4x4_u32_quad(gc, d1_u[0], d1_u[1], d1_u[2], d1_u[3]);

        float o_cur[4];
        gemm_pv(o_cur, pa, s_v, half * 4);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float o_nxt[4];
            if (j < 3) {
                gemm_pv(o_nxt, pa, s_v, half * 4 + j + 1);
            }
            step_pair(r0, o_cur[0], o_cur[1], d0_u[j], g0_u[j], acc0);
            step_pair(r1, o_cur[2], o_cur[3], d1_u[j], g1_u[j], acc1);
            if (j < 3) {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    o_cur[k] = o_nxt[k];
                }
            }
        }

        st_quad(
            dg_base,
            static_cast<Sz>(g0_off),
            static_cast<Sz>(g1_off),
            make_int3(r0, r1, gc),
            g0_u,
            g1_u
        );
        const uint4 f0{d0_u[0], d1_u[0], d0_u[1], d1_u[1]};
        const uint4 f1{d0_u[2], d1_u[2], d0_u[3], d1_u[3]};
        if (half == 0) {
            fa[0] = f0;
            fa[1] = f1;
        } else {
            fa[2] = f0;
            fa[3] = f1;
        }
        store_frag_a_tile(s_do, half * 2 + 0, f0);
        store_frag_a_tile(s_do, half * 2 + 1, f1);
    }
    di0 = shfl_sum<2>(acc0);
    di1 = shfl_sum<2>(acc1);
}

struct QkNormBwdArgs {
    Bf16Alias* sb_ds;
    const Bf16* s_raw;
    const float* s_rs;
    const float* s_g;
    Bf16* out;
    int b, h, heads;
    bool do_gamma;
};

// Fused in-register 4-lane quad QK-RMSNorm backward: eliminates 10,240 B FP32 s_dnorm SMEM,
// bank conflicts, and all SMEM atomics. Pass 1 computes dN = a @ sb, caches dg in 32 regs,
// accumulates dot and warp-reduces dgamma (^4, ^8, ^16) into 2 persistent regs/thread (bijection
// row_grp == tj onto all 64 columns: lane ln owns cols 2*ln, 2*ln+1). Pass 2 re-reads swizzled
// s_raw via 0-bank-conflict LDS.U32 and emits coalesced STG.E.128 dX.
// Relies on cp.async zero-fill of row 39 in s_raw and s_rs[39] == 0.0F for zero-branch reads.
DEV_INL U32 lds_u32(U32 smem_addr) {
    U32 v;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(smem_addr));
    return v;
}

DEV_INL float2 lds_f2(U32 smem_addr) {
    float2 v;
    asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(v.x), "=f"(v.y) : "r"(smem_addr));
    return v;
}

template <bool kStoreDs, bool kIsK>
DEV_INL void mma_bwd_qk_norm_reg(
    const FragP& a,
    const QkNormBwdArgs& args,
    float& reg_dg0,
    float& reg_dg1
) {
    const int tid = static_cast<int>(threadIdx.x), ln = tid & 31;
    const int row_grp = ln >> 2, gc = ln & 3;
    const bool has_r1 = (tid < 64);
    float rs0 = 0.0F, rs1 = 0.0F;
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

    float2 dg_r0[kOTiles], dg_r1[kOTiles];
    float dot0 = 0.0F, dot1 = 0.0F;

#pragma unroll
    for (int tj = 0; tj < kOTiles; ++tj) {
        float o[4];
        gemm_pv(o, a, args.sb_ds->mat, tj);
        const U32 x_addr = row_base + static_cast<U32>((row_grp ^ tj) << 4);
        const U32 raw0 = lds_u32(x_addr);
        const U32 raw1 = has_r1 ? lds_u32(x_addr + 1024U) : 0U;
        const float2 x0 = u2f2(raw0), x1 = u2f2(raw1);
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

    const int r0 = (tid >> 5) * 16 + row_grp, r1 = r0 + 8;
    const BatchLayout hl = make_layout(args.b, args.h, args.heads);
    Bf16* out_base = args.out + (kIsK ? hl.ko : hl.qo);
    const U32 qs32 = static_cast<U32>(hl.qs);
#pragma unroll
    for (int half = 0; half < kOTiles / 4; ++half) {
        U32 bf0[4], bf1[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int tj = half * 4 + j;
            const U32 x_addr = row_base + static_cast<U32>((row_grp ^ tj) << 4);
            const U32 raw0 = lds_u32(x_addr);
            const U32 raw1 = has_r1 ? lds_u32(x_addr + 1024U) : 0U;
            const float2 x0 = u2f2(raw0), x1 = u2f2(raw1);
            const float2 dg0 = dg_r0[tj], dg1 = dg_r1[tj];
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

// Persistent Hopper fused QK-RMSNorm + FlashAttn-G1 forward (T=39, HD=64):
// 9 CTAs/SM (REG <= 72, STACK: 0), vector STG.E.128 stores, 0-reg L1 prefetches for G & next Q,
// 2-stage inter-batch cp.async.cg.L2::256B prefetch, and 1-step gemm_pv || fsig pipelining.
template <bool kWriteRaw, bool kComputeHealth>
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
    float hs[4]{};

    int stg = 0;
    for (int b = b0; b < cfg.batch; b += b_stride, stg ^= 1) {
        FragA qa;
        {
            const BatchLayout hl = make_layout(b, h, cfg.heads);
            load_q_norm_global(qa, v, smem.s_qg, hl, h, cfg);
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            __syncthreads();

            Bf16* sk_cur = smem.sk[stg];
            const RstdOut kro{nullptr, v.k_rstd_out, hl.bt, h, cfg.heads};
            norm_smem<true, false>(sk_cur, sk_cur, kro, smem.s_kg, false, cfg.rms_eps);
            if (b + b_stride < cfg.batch) {
                const BatchLayout hn = make_layout(b + b_stride, h, cfg.heads);
                load_mat_async(smem.sk[stg ^ 1], v.qgkv_bf16, hn.ko, hn.qs);
                load_mat_async(smem.sv[stg ^ 1], v.qgkv_bf16, hn.vo, hn.qs);
                asm volatile("cp.async.commit_group;\n" ::: "memory");
            }
            __syncthreads();

            prefetch_row_l1(v.qgkv_bf16, hl.go, hl.qs, r0, r1, g_col);
        }

        FragP pa;
        {
            const Bf16* sk_cur = smem.sk[stg];
            float s[kNTiles][4], mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
            for (int t = 0; t < kNTiles; ++t) {
                gemm_nt(s[t], qa, sk_cur, t);
                s[t][0] *= sc_l2;
                s[t][2] *= sc_l2;
                if (t < kNTiles - 1) {
                    s[t][1] *= sc_l2;
                    s[t][3] *= sc_l2;
                } else {
                    s[t][1] = (g_col < 3) ? (s[t][1] * sc_l2) : -INFINITY;
                    s[t][3] = (g_col < 3) ? (s[t][3] * sc_l2) : -INFINITY;
                }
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
            if (v.lse_out != nullptr) {
                if (g_col == 0) {
                    const Sz lo = sz(b * cfg.heads + h) * sz(kS);
                    st_if(r0 < kS, v.lse_out, lo + sz(r0), fmaf(mx0, kLn2, logf(sum0)));
                    st_if(r1 < kS, v.lse_out, lo + sz(r1), fmaf(mx1, kLn2, logf(sum1)));
                }
            }

            const float inv0 = fast_rcpf(sum0), inv1 = fast_rcpf(sum1);
#pragma unroll
            for (int kk = 0; kk < kPSteps; ++kk) {
                const int t0 = kk * 2, t1 = t0 + 1;
                pa[kk].x = pack_bf16x2(s[t0][0] * inv0, s[t0][1] * inv0);
                pa[kk].y = pack_bf16x2(s[t0][2] * inv1, s[t0][3] * inv1);
                pa[kk].z = (t1 < kNTiles) ? pack_bf16x2(s[t1][0] * inv0, s[t1][1] * inv0) : 0U;
                pa[kk].w = (t1 < kNTiles) ? pack_bf16x2(s[t1][2] * inv1, s[t1][3] * inv1) : 0U;
            }
        }

        {
            const BatchLayout hl = make_layout(b, h, cfg.heads);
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
                if constexpr (kComputeHealth) {
                    hs[0] += g0 + g1;
                    hs[1] = fmaf(g0, g0, fmaf(g1, g1, hs[1]));
                    hs[2] += ((g0 < 0.05F) ? 1.0F : 0.0F) + ((g1 < 0.05F) ? 1.0F : 0.0F);
                    hs[3] += ((g0 > 0.95F) ? 1.0F : 0.0F) + ((g1 > 0.95F) ? 1.0F : 0.0F);
                }
                return pack_bf16x2(o0 * g0, o1 * g1);
            };

            const Bf16* sv_cur = smem.sv[stg];
            const Bf16* g_base = v.qgkv_bf16 + hl.go;
            Bf16* og_base = v.out_gated_bf16 + hl.no;
            Bf16* raw_base = kWriteRaw ? (v.attn_raw_bf16_out + hl.no) : nullptr;
            const U32 qs32 = static_cast<U32>(hl.qs), w32 = static_cast<U32>(hl.w);
#pragma unroll 1
            for (int half = 0; half < kOTiles / 4; ++half) {
                const U32 co = static_cast<U32>((half * 4 + g_col) * 8);
                const uint4 gv0 = (r0 < kS)
                    ? *reinterpret_cast<const uint4*>(g_base + static_cast<U32>(r0) * qs32 + co)
                    : uint4{};
                const uint4 gv1 = (r1 < kS)
                    ? *reinterpret_cast<const uint4*>(g_base + static_cast<U32>(r1) * qs32 + co)
                    : uint4{};
                U32 g0_u[4] = {gv0.x, gv0.y, gv0.z, gv0.w}, g1_u[4] = {gv1.x, gv1.y, gv1.z, gv1.w};
                transpose_4x4_u32_quad(g_col, g0_u[0], g0_u[1], g0_u[2], g0_u[3]);
                transpose_4x4_u32_quad(g_col, g1_u[0], g1_u[1], g1_u[2], g1_u[3]);

                U32 raw0[4], raw1[4];
                if constexpr (kWriteRaw) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float o_cur[4];
                        gemm_pv(o_cur, pa, sv_cur, half * 4 + j);
                        g0_u[j] = apply_row(r0, o_cur[0], o_cur[1], g0_u[j], raw0[j]);
                        g1_u[j] = apply_row(r1, o_cur[2], o_cur[3], g1_u[j], raw1[j]);
                    }
                } else {
                    float o_cur[4];
                    gemm_pv(o_cur, pa, sv_cur, half * 4);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float o_nxt[4];
                        if (j < 3) {
                            gemm_pv(o_nxt, pa, sv_cur, half * 4 + j + 1);
                        }
                        g0_u[j] = apply_row(r0, o_cur[0], o_cur[1], g0_u[j], raw0[j]);
                        g1_u[j] = apply_row(r1, o_cur[2], o_cur[3], g1_u[j], raw1[j]);
                        if (j < 3) {
#pragma unroll
                            for (int k = 0; k < 4; ++k) {
                                o_cur[k] = o_nxt[k];
                            }
                        }
                    }
                }
                const Sz nr0 = static_cast<Sz>(static_cast<U32>(r0) * w32 + co);
                const Sz nr1 = static_cast<Sz>(static_cast<U32>(r1) * w32 + co);
                const int3 rc = make_int3(r0, r1, g_col);
                if constexpr (kWriteRaw) {
                    st_quad(raw_base, nr0, nr1, rc, raw0, raw1);
                } else {
                    (void)raw0;
                    (void)raw1;
                }
                st_quad(og_base, nr0, nr1, rc, g0_u, g1_u);
            }
        }
        if (b + b_stride < cfg.batch) {
            const BatchLayout hn = make_layout(b + b_stride, h, cfg.heads);
            prefetch_row_l1(v.qgkv_bf16, hn.qo, hn.qs, r0, r1, g_col);
        }
    }

    if constexpr (kComputeHealth) {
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
    } else {
        (void)hs;
    }
}

// Persistent Hopper fused QK-RMSNorm + FlashAttn-G1 backward (T=39, HD=64):
// 6-slot rotating ring SMEM (33,024 B incl. 1 KiB reserve -> 6 CTAs/SM + 60 KiB L1 on Hopper),
// full inter-batch cp.async prefetch of K_raw/Q_raw/V(b_nxt) overlapping Phases 4-5,
// in-register 4-lane QK-RMSNorm backward (0 FP32 SMEM, 0 ATOMS), vector STG.E.128 stores,
// 6 __syncthreads()/batch, optional DF1b recompute, and optional CUDA-Graph-safe work-stealing.
template <bool kRecomputeAttnRaw>
__global__ __launch_bounds__(kThreads, kBwdMinBlocks) void v71_attn_g1_fused_qk_bwd_h100_kernel(
    AttnG1FusedQkConfig cfg,
    AttnG1FusedQkBwdViews v
) {
    __shared__ AttnBwdFusedQkSmem smem;
    load_gamma_smem(
        smem.s_qg,
        smem.s_kg,
        v.q_gamma,
        v.k_gamma,
        sz(static_cast<int>(blockIdx.y)) * sz(kD)
    );

    int b = static_cast<int>(blockIdx.x);
    if (v.work_ctr != nullptr) {
        if (threadIdx.x == 0U) {
            smem.s_b_nxt = static_cast<int>(atomicAdd(&v.work_ctr[blockIdx.y], 1U));
        }
        __syncthreads();
        b = smem.s_b_nxt;
    }

    if (b < cfg.batch) {
        const BatchLayout hl0 = make_layout(b, static_cast<int>(blockIdx.y), cfg.heads);
        load_mat_async(smem.s_ring[0].mat, v.qgkv_bf16, hl0.ko, hl0.qs);
        load_mat_async(smem.s_ring[1].mat, v.qgkv_bf16, hl0.qo, hl0.qs);
        load_mat_async(smem.s_v.mat, v.qgkv_bf16, hl0.vo, hl0.qs);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }

    auto ring_ptr = [&](int base, int off) -> Bf16Alias* {
        int idx = base + off;
        if (idx >= kRingSlots) {
            idx -= kRingSlots;
        }
        return &smem.s_ring[idx];
    };

    float reg_dqg0 = 0.0F, reg_dqg1 = 0.0F, reg_dkg0 = 0.0F, reg_dkg1 = 0.0F;
    int ring_base = 0, stg = 0;

    while (b < cfg.batch) {
        const int h = static_cast<int>(blockIdx.y);
        float lse0 = 0.0F, lse1 = 0.0F;
        {
            const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, g_col = lane & 3;
            const int r0 = (tid >> 5) * 16 + (lane >> 2), r1 = r0 + 8;
            const BatchLayout hl = make_layout(b, h, cfg.heads);
            float* s_qrs = smem.s_q_rstd[stg];
            float* s_krs = smem.s_k_rstd[stg];

            // Prefetch G & d_out_gated into L1 ahead of consumption.
            prefetch_row_l1(v.qgkv_bf16, hl.go, hl.qs, r0, r1, g_col);
            prefetch_row_l1(v.d_out_gated_bf16, hl.no, hl.w, r0, r1, g_col);

            if (tid < kS) {
                const Sz rh = (hl.bt + sz(tid)) * sz(cfg.heads) + sz(h);
                if (v.q_rstd != nullptr) {
                    s_qrs[tid] = v.q_rstd[rh];
                }
                if (v.k_rstd != nullptr) {
                    s_krs[tid] = v.k_rstd[rh];
                }
            } else if (tid == kS) {
                s_qrs[kS] = 0.0F;
                s_krs[kS] = 0.0F;
            }
            lse0 = (r0 < kS) ? (v.lse[hl.lo + sz(r0)] * kLog2E) : 0.0F;
            lse1 = (r1 < kS) ? (v.lse[hl.lo + sz(r1)] * kLog2E) : 0.0F;
        }

        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        // Sync #1: K_raw/Q_raw/V(b) landed, rstd[stg] visible, prev batch Phase 5 done with
        // {s_kn_ds, s_do, s_p}.
        __syncthreads();

        // Phase 1a: K_raw -> K_norm (s_kn_ds) and Q_raw -> FragA fa.
        FragA fa;
        {
            const RstdOut kro{smem.s_k_rstd[stg], nullptr, 0U, 0, 1};
            const RstdOut qro{smem.s_q_rstd[stg], nullptr, 0U, 0, 1};
            norm_smem<true, true>(
                ring_ptr(ring_base, 0)->mat,
                ring_ptr(ring_base, 2)->mat,
                kro,
                smem.s_kg,
                v.k_rstd != nullptr,
                cfg.rms_eps
            );
            Bf16* s_q_raw = ring_ptr(ring_base, 1)->mat;
            if (v.q_rstd == nullptr) {
                norm_smem<false, false>(s_q_raw, nullptr, qro, nullptr, false, cfg.rms_eps);
                __syncwarp();
            }
            load_q_norm_smem(fa, s_q_raw, smem.s_q_rstd[stg], smem.s_qg);
        }
        // Sync #2: K_norm visible across warps.
        __syncthreads();

        // Phase 1b: P = exp2(Q_norm @ K_norm^T * scale - lse) -> FragP pa.
        FragP pa{};
        {
            const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, g_col = lane & 3;
            const int r0 = (tid >> 5) * 16 + (lane >> 2), r1 = r0 + 8;
            const Bf16* s_kn = ring_ptr(ring_base, 2)->mat;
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

        // Phase 1c: DF1b recompute (writes s_do via stmatrix + passes fa directly) OR stored-raw
        // bwd_gate -> intra-warp __syncwarp() -> load_a_frags (s_do synced cross-warp at Sync #3).
        float d_i0 = 0.0F, d_i1 = 0.0F;
        {
            const BatchLayout hl = make_layout(b, h, cfg.heads);
            Bf16* s_do = ring_ptr(ring_base, 3)->mat;
            if constexpr (kRecomputeAttnRaw) {
                bwd_recompute_gate(s_do, fa, smem.s_v.mat, pa, v, hl, d_i0, d_i1);
            } else {
                bwd_gate(s_do, v, hl, d_i0, d_i1);
                __syncwarp();
                load_a_frags(fa, s_do);
            }
        }

        // Phase 2: 1-step pipelined dP = dO_raw(fa) @ V^T -> dS = P * (dP - D_i) * scale -> dsa.
        FragP dsa{};
        {
            const float sc = cfg.scale;
            const Bf16* s_v = smem.s_v.mat;
            auto pack_ds = [&](const float dp[4], U32 p0, U32 p1, U32& ds0, U32& ds1) {
                const float2 f0 = u2f2(p0), f1 = u2f2(p1);
                ds0 = pack_bf16x2(f0.x * (dp[0] - d_i0) * sc, f0.y * (dp[1] - d_i0) * sc);
                ds1 = pack_bf16x2(f1.x * (dp[2] - d_i1) * sc, f1.y * (dp[3] - d_i1) * sc);
            };
            float dp_cur[4], dp_nxt[4];
            gemm_nt(dp_cur, fa, s_v, 0);
            gemm_nt(dp_nxt, fa, s_v, 1);
            pack_ds(dp_cur, pa[0].x, pa[0].y, dsa[0].x, dsa[0].y);
            gemm_nt(dp_cur, fa, s_v, 2);
            pack_ds(dp_nxt, pa[0].z, pa[0].w, dsa[0].z, dsa[0].w);
            gemm_nt(dp_nxt, fa, s_v, 3);
            pack_ds(dp_cur, pa[1].x, pa[1].y, dsa[1].x, dsa[1].y);
            gemm_nt(dp_cur, fa, s_v, 4);
            pack_ds(dp_nxt, pa[1].z, pa[1].w, dsa[1].z, dsa[1].w);
            pack_ds(dp_cur, pa[2].x, pa[2].y, dsa[2].x, dsa[2].y);
        }

        // Stage P into untouched s_p slot (pa dies immediately; zero pre-sync needed).
        store_p(ring_ptr(ring_base, 4)->pmat, pa);
        // Sync #3: s_p and s_do visible across warps; all warps done reading s_v.
        __syncthreads();

        // Phase 3: dV = P^T @ dO_raw -> global STG.E.128.
        {
            FragP a_tr;
            load_tr_p(a_tr, ring_ptr(ring_base, 4)->pmat);
            const BatchLayout hl = make_layout(b, h, cfg.heads);
            mma_store_bf16(ring_ptr(ring_base, 3)->mat, a_tr, v.dqgkv_bf16_out, hl.vo, hl.qs);
        }

        if (v.work_ctr != nullptr && threadIdx.x == 0U) {
            smem.s_b_nxt = static_cast<int>(atomicAdd(&v.work_ctr[h], 1U));
        }
        // Sync #4: all warps done reading s_do and s_p; smem.s_b_nxt broadcast visible.
        __syncthreads();

        // Full inter-batch cp.async prefetch of K_raw/Q_raw/V(b_nxt) into dead {s_do, s_p, s_v},
        // overlapping ALL of Phase 4 (dQ) and Phase 5 (dK)!
        {
            const int b_nxt =
                (v.work_ctr != nullptr) ? smem.s_b_nxt : (b + static_cast<int>(gridDim.x));
            if (b_nxt < cfg.batch) {
                const BatchLayout hn = make_layout(b_nxt, h, cfg.heads);
                load_mat_async(ring_ptr(ring_base, 3)->mat, v.qgkv_bf16, hn.ko, hn.qs);
                load_mat_async(ring_ptr(ring_base, 4)->mat, v.qgkv_bf16, hn.qo, hn.qs);
                load_mat_async(smem.s_v.mat, v.qgkv_bf16, hn.vo, hn.qs);
                asm volatile("cp.async.commit_group;\n" ::: "memory");
            }
        }

        // Phase 4: fused in-register dQ = QK-RMSNorm_bwd(dS @ K_norm), Sync #5 + store_p(dS)
        // between Pass 1 and Pass 2 (dsa dies), then in-place Q_raw -> Q_norm in s_q_raw.
        {
            Bf16Alias* s_kn_ds = ring_ptr(ring_base, 2);
            Bf16* s_q_raw = ring_ptr(ring_base, 1)->mat;
            const QkNormBwdArgs dq_args{
                s_kn_ds,
                s_q_raw,
                smem.s_q_rstd[stg],
                smem.s_qg,
                v.dqgkv_bf16_out,
                b,
                h,
                cfg.heads,
                v.dq_gamma_out != nullptr
            };
            mma_bwd_qk_norm_reg<true, false>(dsa, dq_args, reg_dqg0, reg_dqg1);
            __syncwarp();
            const RstdOut qro{smem.s_q_rstd[stg], nullptr, 0U, 0, 1};
            norm_smem<true, true>(s_q_raw, s_q_raw, qro, smem.s_qg, true, cfg.rms_eps);
        }
        // Sync #6: dS (s_kn_ds) and Q_norm (s_q_raw) visible across warps for Phase 5.
        __syncthreads();

        // Phase 5: fused in-register dK = QK-RMSNorm_bwd(dS^T @ Q_norm); zero SMEM writes.
        {
            FragP a_tr;
            load_tr_p(a_tr, ring_ptr(ring_base, 2)->pmat);
            const QkNormBwdArgs dk_args{
                ring_ptr(ring_base, 1),
                ring_ptr(ring_base, 0)->mat,
                smem.s_k_rstd[stg],
                smem.s_kg,
                v.dqgkv_bf16_out,
                b,
                h,
                cfg.heads,
                v.dk_gamma_out != nullptr
            };
            mma_bwd_qk_norm_reg<false, true>(a_tr, dk_args, reg_dkg0, reg_dkg1);
        }

        b = (v.work_ctr != nullptr) ? smem.s_b_nxt : (b + static_cast<int>(gridDim.x));
        ring_base += 3;
        if (ring_base >= kRingSlots) {
            ring_base -= kRingSlots;
        }
        stg ^= 1;
    }

    // CTA Epilogue: reduce per-warp dgamma in dead s_ring[0] -> 1x red.global.v4.f32 per head
    // (warp-2 tids 80..95 + asm barrier prevent ptxas from hoisting ho + i*4 above the loop).
    if (v.dq_gamma_out != nullptr || v.dk_gamma_out != nullptr) {
        const int etid = static_cast<int>(threadIdx.x);
        __syncthreads();
        reinterpret_cast<float2*>(smem.s_epilog[0][etid >> 5])[etid & 31] =
            make_float2(reg_dqg0, reg_dqg1);
        reinterpret_cast<float2*>(smem.s_epilog[1][etid >> 5])[etid & 31] =
            make_float2(reg_dkg0, reg_dkg1);
        __syncthreads();
        int i = etid - (kThreads - kD / 4);
        if (i >= 0) {
            asm volatile("" : "+r"(i));
            const Sz off = sz(static_cast<int>(blockIdx.y)) * sz(kD) + sz(i * 4);
            if (v.dq_gamma_out != nullptr) {
                const float4 w0 = reinterpret_cast<const float4*>(smem.s_epilog[0][0])[i];
                const float4 w1 = reinterpret_cast<const float4*>(smem.s_epilog[0][1])[i];
                const float4 w2 = reinterpret_cast<const float4*>(smem.s_epilog[0][2])[i];
                const float4 tot = f4_add(f4_add(w0, w1), w2);
                h100_ptx::red_global_add_v4_f32(v.dq_gamma_out + off, tot.x, tot.y, tot.z, tot.w);
            }
            if (v.dk_gamma_out != nullptr) {
                const float4 w0 = reinterpret_cast<const float4*>(smem.s_epilog[1][0])[i];
                const float4 w1 = reinterpret_cast<const float4*>(smem.s_epilog[1][1])[i];
                const float4 w2 = reinterpret_cast<const float4*>(smem.s_epilog[1][2])[i];
                const float4 tot = f4_add(f4_add(w0, w1), w2);
                h100_ptx::red_global_add_v4_f32(v.dk_gamma_out + off, tot.x, tot.y, tot.z, tot.w);
            }
        }
    }

    // CUDA-Graph-safe self-reset of per-head dynamic work-stealing counters by last exiting CTA.
    if (v.work_ctr != nullptr) {
        __syncthreads();
        if (threadIdx.x == 0U) {
            const int eh = static_cast<int>(blockIdx.y);
            __threadfence();
            if (atomicAdd(&v.work_ctr[cfg.heads + eh], 1U) == static_cast<U32>(gridDim.x - 1U)) {
                v.work_ctr[eh] = 0U;
                v.work_ctr[cfg.heads + eh] = 0U;
            }
        }
    }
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
        // 80% on Hopper maps to the 196 KiB SMEM / 60 KiB L1 partition (fits both 9-CTA Fwd
        // 199.3 KiB and 6-CTA Bwd 198.1 KiB <= 200.7 KiB while preserving 60 KiB L1 for G/dO).
        const int carveout = detail::query_cur_is_hopper() ? 80 : 100;
        (void)cudaFuncSetAttribute(
            v71_attn_g1_fused_qk_fwd_h100_kernel<false, false>,
            kAttr,
            carveout
        );
        (void)cudaFuncSetAttribute(
            v71_attn_g1_fused_qk_fwd_h100_kernel<false, true>,
            kAttr,
            carveout
        );
        (void)cudaFuncSetAttribute(
            v71_attn_g1_fused_qk_fwd_h100_kernel<true, false>,
            kAttr,
            carveout
        );
        (void)
            cudaFuncSetAttribute(v71_attn_g1_fused_qk_fwd_h100_kernel<true, true>, kAttr, carveout);
        (void)cudaFuncSetAttribute(v71_attn_g1_fused_qk_bwd_h100_kernel<false>, kAttr, carveout);
        (void)cudaFuncSetAttribute(v71_attn_g1_fused_qk_bwd_h100_kernel<true>, kAttr, carveout);
        done_mask.fetch_or(bit, std::memory_order_relaxed);
    }
}

dim3 make_balanced_persistent_grid(int batch, int heads, int occ, int sm_count) noexcept {
    const int eff_sm = std::max(1, sm_count);
    const int max_bph = std::min(batch, std::max(1, (eff_sm * occ) / heads));
    const int iters = (batch + max_bph - 1) / max_bph;
    const int opt_bph = (batch + iters - 1) / iters;
    return dim3(static_cast<unsigned int>(opt_bph), static_cast<unsigned int>(heads));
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
    const int occ = detail::query_cur_is_hopper() ? 9 : 6;
    const dim3 grid =
        make_balanced_persistent_grid(cfg.batch, cfg.heads, occ, detail::query_cur_sm_count());
    const bool write_raw = (v.attn_raw_bf16_out != nullptr);
    const bool health = cfg.compute_health && (v.g1_head_stats != nullptr);
    if (write_raw) {
        if (health) {
            v71_attn_g1_fused_qk_fwd_h100_kernel<true, true>
                <<<grid, kThreads, 0U, stream>>>(cfg, v);
        } else {
            v71_attn_g1_fused_qk_fwd_h100_kernel<true, false>
                <<<grid, kThreads, 0U, stream>>>(cfg, v);
        }
    } else {
        if (health) {
            v71_attn_g1_fused_qk_fwd_h100_kernel<false, true>
                <<<grid, kThreads, 0U, stream>>>(cfg, v);
        } else {
            v71_attn_g1_fused_qk_fwd_h100_kernel<false, false>
                <<<grid, kThreads, 0U, stream>>>(cfg, v);
        }
    }
    return cudaPeekAtLastError() == cudaSuccess;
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
    const int occ = detail::query_cur_is_hopper() ? 6 : 4;
    const dim3 grid =
        make_balanced_persistent_grid(cfg.batch, cfg.heads, occ, detail::query_cur_bwd_sm_count());
    if (v.attn_raw_bf16 == nullptr) {
        v71_attn_g1_fused_qk_bwd_h100_kernel<true><<<grid, kThreads, 0U, stream>>>(cfg, v);
    } else {
        v71_attn_g1_fused_qk_bwd_h100_kernel<false><<<grid, kThreads, 0U, stream>>>(cfg, v);
    }
    return cudaPeekAtLastError() == cudaSuccess;
}

}  // namespace hydra3::v71::kernels
