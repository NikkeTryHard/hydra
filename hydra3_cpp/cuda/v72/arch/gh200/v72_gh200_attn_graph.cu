#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>

#include "detail/pdl.cuh"
#include "hydra3/v72/arch/gh200_opt.hpp"
#include "v72/arch/gh200/detail/gh200_attn_helpers.cuh"
#include "v72/arch/gh200/detail/gh200_ptx.cuh"

namespace hydra3::v72::gh200 {
namespace {

using namespace attn_detail;
namespace ptx = hydra3::v72::gh200::detail;

// Static compile-time 39x39 Mahjong edge-type LUT in Hopper constant cache (1,521 B).
__device__ __constant__ ptx::Gh200EdgeLut39 kGh200EdgeLut = ptx::make_gh200_edge_lut_39();

// 2-stage inter-batch K (40x64 = 5 KiB) & V (48x64 = 6 KiB) async staging + gamma (512 B) +
// bank-conflict-free half2 b_graph*log2(e) table (3,360 B) = 26,624 B (1024B-aligned for
// Hopper B128 WGMMA descriptors -> 6-8 CTAs/SM at 100% Hopper carveout, STACK: 0).
struct alignas(1024) AttnFwdFusedQkGraphSmem {
    Bf16 sk[2][kSmemRows * kD];
    Bf16 sv[2][kWgmmaRows * kD];
    float s_qg[kD];
    float s_kg[kD];
    float s_bgraph_l2[kEdges];
    U32 s_bg_h2[kSmemRows][21];  // 3,360 B, stride 21 -> gcd(21,32)=1 (0 bank conflicts!)
};

static_assert(offsetof(AttnFwdFusedQkGraphSmem, sk) % 1024U == 0U);
static_assert((kSmemRows * kD * sizeof(Bf16)) % 1024U == 0U);
static_assert(offsetof(AttnFwdFusedQkGraphSmem, sv) % 1024U == 0U);
static_assert((kWgmmaRows * kD * sizeof(Bf16)) % 1024U == 0U);
static_assert(sizeof(AttnFwdFusedQkGraphSmem) <= 27648U);

// 5-slot 48x64 rotating ring backward SMEM (30 KiB) + s_v (6 KiB) + bank-conflict-free
// float2 s_ds_sum2 + precomputed half2 b_graph*log2(e) = 48,128 B <= 48 KiB
// -> 4 CTAs/SM (512 threads/SM, 128 regs/thread budget, 40 KiB L1 on Hopper), STACK: 0.
struct alignas(1024) AttnBwdFusedQkGraphSmem {
    union {
        Bf16Alias s_ring[kRingSlots];
        float s_epilog[2][kWarps][kD];
        float s_epilog_db[kWarps][kEdges];
    };

    Bf16Alias s_v;
    float s_qg[kD];
    float s_kg[kD];
    float s_q_rstd[kWgmmaRows];
    float s_k_rstd[kWgmmaRows];
    float s_bgraph_l2[kEdges];
    U32 s_bg_h2[kSmemRows][21];  // 3,360 B precomputed b_graph*log2(e) pairs
    float2 s_ds_sum2[kSmemRows][21];  // 6,720 B vectorized 64-bit dS accum (0 bank conflicts!)
};

static_assert(offsetof(AttnBwdFusedQkGraphSmem, s_ring) % 1024U == 0U);
static_assert(sizeof(Bf16Alias) % 1024U == 0U);
static_assert(offsetof(AttnBwdFusedQkGraphSmem, s_v) % 1024U == 0U);
static_assert(sizeof(AttnBwdFusedQkGraphSmem) <= 49152U);

__device__ __forceinline__ float2 h2_to_f2(U32 u) noexcept {
    __half2 h;
    *reinterpret_cast<U32*>(&h) = u;
    return __half22float2(h);
}

__device__ __forceinline__ U32 f2_to_h2(float a, float b) noexcept {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const U32*>(&h);
}

__device__ __forceinline__ void precompute_bgraph_h2_smem(
    U32 (&s_bg_h2)[kSmemRows][21],
    const float* s_bgraph_l2
) noexcept {
    const int tid = static_cast<int>(threadIdx.x);
    for (int idx = tid; idx < kSmemRows * 20; idx += kThreads) {
        const int r = idx / 20;
        const int p = idx - r * 20;
        const int c0 = p * 2;
        const float b0 = (r < kS && c0 < kS) ? s_bgraph_l2[kGh200EdgeLut.e[r * kS + c0]] : 0.0F;
        const float b1 =
            (r < kS && c0 + 1 < kS) ? s_bgraph_l2[kGh200EdgeLut.e[r * kS + c0 + 1]] : 0.0F;
        s_bg_h2[r][p] = f2_to_h2(b0, b1);
    }
}

__device__ __forceinline__ void load_q_norm_global(
    FragA& qa,
    const AttnG1FusedQkGraphFwdGh200Views& v,
    const float* s_qg,
    const BatchLayout& hl,
    int h,
    const AttnG1FusedQkGraphConfig& cfg
) noexcept {
    const int tid = static_cast<int>(threadIdx.x);
    const int ln = tid & 31;
    const int gc = ln & 3;
    const int r0 = (tid >> 5) * 16 + (ln >> 2);
    const int r1 = r0 + 8;
    const Bf16* q_base = v.qgkv_bf16 + hl.qo;
    const U32 qs32 = static_cast<U32>(hl.qs);
    const U32 c0 = static_cast<U32>(gc * 8);
    const U32 c1 = static_cast<U32>((4 + gc) * 8);
    const U32 p0 = static_cast<U32>(r0) * qs32;
    const U32 p1 = static_cast<U32>(r1) * qs32;
    const uint4 q00 = (r0 < kS) ? *reinterpret_cast<const uint4*>(q_base + p0 + c0) : uint4{};
    const uint4 q01 = (r0 < kS) ? *reinterpret_cast<const uint4*>(q_base + p0 + c1) : uint4{};
    const uint4 q10 = (r1 < kS) ? *reinterpret_cast<const uint4*>(q_base + p1 + c0) : uint4{};
    const uint4 q11 = (r1 < kS) ? *reinterpret_cast<const uint4*>(q_base + p1 + c1) : uint4{};

    const float sq0 = shfl_sum<2>(bf8_sq(q00) + bf8_sq(q01));
    const float sq1 = shfl_sum<2>(bf8_sq(q10) + bf8_sq(q11));
    const float rs0 = (r0 < kS) ? rsqrtf(sq0 * kInvD + cfg.rms_eps) : 0.0F;
    const float rs1 = (r1 < kS) ? rsqrtf(sq1 * kInvD + cfg.rms_eps) : 0.0F;
    if (v.rstd_q_out != nullptr && gc == 0) {
        st_if(r0 < kS, v.rstd_q_out, (hl.bt + sz(r0)) * sz(cfg.heads) + sz(h), rs0);
        st_if(r1 < kS, v.rstd_q_out, (hl.bt + sz(r1)) * sz(cfg.heads) + sz(h), rs1);
    }
    const auto* g4 = reinterpret_cast<const float4*>(s_qg);
    {
        const float4 g0 = g4[gc * 2];
        const float4 g1 = g4[gc * 2 + 1];
        quad_to_frag_a(qa, 0, gc, scale_bf8(q00, rs0, g0, g1), scale_bf8(q10, rs1, g0, g1));
    }
    {
        const float4 g0 = g4[(4 + gc) * 2];
        const float4 g1 = g4[(4 + gc) * 2 + 1];
        quad_to_frag_a(qa, 2, gc, scale_bf8(q01, rs0, g0, g1), scale_bf8(q11, rs1, g0, g1));
    }
}

template <int kRows>
__device__ __forceinline__ void bwd_gate_stored_rows(
    Bf16* s_do,
    const AttnG1FusedQkGraphBwdGh200Views& v,
    const BatchLayout& hl,
    float& di0,
    float& di1
) noexcept {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int ln = tid & 31;
    const int rg = ln >> 3;
    const int rc = ln & 7;
    const U32 rc_col = static_cast<U32>(rc * 8);
    const U32 w32 = static_cast<U32>(hl.w);
    const U32 qs32 = static_cast<U32>(hl.qs);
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
            const U32 no = ru32 * w32 + rc_col;
            const U32 go = ru32 * qs32 + rc_col;
            const uint4 du = *reinterpret_cast<const uint4*>(do_base + no);
            const uint4 ru = *reinterpret_cast<const uint4*>(raw_base + no);
            const uint4 gu = *reinterpret_cast<const uint4*>(g_base + go);
            uint4 dr_u{};
            uint4 dg_u{};
            dg_bf2(du.x, ru.x, gu.x, dr_u.x, dg_u.x, acc);
            dg_bf2(du.y, ru.y, gu.y, dr_u.y, dg_u.y, acc);
            dg_bf2(du.z, ru.z, gu.z, dr_u.z, dg_u.z, acc);
            dg_bf2(du.w, ru.w, gu.w, dr_u.w, dg_u.w, acc);
            ptx::st_global_v4_u32(dg_base + go, dg_u);
            sdo_v[r * kOTiles + swiz_d(r, rc)] = dr_u;
        } else if (r < kRows) {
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

#if HYDRA3_V72_GH200_HAS_WGMMA

__device__ __forceinline__ void bwd_gate_recompute_wgmma(
    Bf16* s_do,
    FragA& fa,
    const float (&o)[32],
    const AttnG1FusedQkGraphBwdGh200Views& v,
    const BatchLayout& hl,
    float& di0,
    float& di1
) noexcept {
    const int tid = static_cast<int>(threadIdx.x);
    const int ln = tid & 31;
    const int gc = ln & 3;
    const int r0 = (tid >> 5) * 16 + (ln >> 2);
    const int r1 = r0 + 8;
    float acc0 = 0.0F;
    float acc1 = 0.0F;

    auto step_pair = [](int r, float o0, float o1, U32& du, U32& gu, float& acc) {
        if (r >= kS) {
            du = 0U;
            gu = 0U;
            return;
        }
        const float2 fd = u2f2(du);
        const float2 fg = u2f2(gu);
        const float s0 = fsig(fg.x);
        const float s1 = fsig(fg.y);
        const float dr0 = fd.x * s0;
        const float dr1 = fd.y * s1;
        const float p0 = dr0 * o0;
        const float p1 = dr1 * o1;
        acc += p0 + p1;
        du = pack_bf16x2(dr0, dr1);
        gu = pack_bf16x2(p0 * (1.0F - s0), p1 * (1.0F - s1));
    };

    const Bf16* g_base = v.qgkv_bf16 + hl.go;
    const Bf16* do_base = v.d_out_gated_bf16 + hl.no;
    Bf16* dg_base = v.dqgkv_bf16_out + hl.go;
    const U32 qs32 = static_cast<U32>(hl.qs);
    const U32 w32 = static_cast<U32>(hl.w);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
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

        U32 g0_u[4] = {gv0.x, gv0.y, gv0.z, gv0.w};
        U32 g1_u[4] = {gv1.x, gv1.y, gv1.z, gv1.w};
        U32 d0_u[4] = {dv0.x, dv0.y, dv0.z, dv0.w};
        U32 d1_u[4] = {dv1.x, dv1.y, dv1.z, dv1.w};
        transpose_4x4_u32_quad(gc, g0_u[0], g0_u[1], g0_u[2], g0_u[3]);
        transpose_4x4_u32_quad(gc, g1_u[0], g1_u[1], g1_u[2], g1_u[3]);
        transpose_4x4_u32_quad(gc, d0_u[0], d0_u[1], d0_u[2], d0_u[3]);
        transpose_4x4_u32_quad(gc, d1_u[0], d1_u[1], d1_u[2], d1_u[3]);

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int b = (half * 4 + j) * 4;
            step_pair(r0, o[b + 0], o[b + 1], d0_u[j], g0_u[j], acc0);
            step_pair(r1, o[b + 2], o[b + 3], d1_u[j], g1_u[j], acc1);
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
        fa[half * 2 + 0] = f0;
        fa[half * 2 + 1] = f1;
        store_frag_a_tile_rows<kWgmmaRows>(s_do, half * 2 + 0, f0);
        store_frag_a_tile_rows<kWgmmaRows>(s_do, half * 2 + 1, f1);
    }
    di0 = shfl_sum<2>(acc0);
    di1 = shfl_sum<2>(acc1);
}

#else

__device__ __forceinline__ void bwd_gate_recompute(
    Bf16* s_do,
    FragA& fa,
    const Bf16* s_v,
    const FragP& pa,
    const AttnG1FusedQkGraphBwdGh200Views& v,
    const BatchLayout& hl,
    float& di0,
    float& di1
) noexcept {
    const int tid = static_cast<int>(threadIdx.x);
    const int ln = tid & 31;
    const int gc = ln & 3;
    const int r0 = (tid >> 5) * 16 + (ln >> 2);
    const int r1 = r0 + 8;
    float acc0 = 0.0F;
    float acc1 = 0.0F;

    auto step_pair = [](int r, float o0, float o1, U32& du, U32& gu, float& acc) {
        if (r >= kS) {
            du = 0U;
            gu = 0U;
            return;
        }
        const float2 fd = u2f2(du);
        const float2 fg = u2f2(gu);
        const float s0 = fsig(fg.x);
        const float s1 = fsig(fg.y);
        const float dr0 = fd.x * s0;
        const float dr1 = fd.y * s1;
        const float p0 = dr0 * o0;
        const float p1 = dr1 * o1;
        acc += p0 + p1;
        du = pack_bf16x2(dr0, dr1);
        gu = pack_bf16x2(p0 * (1.0F - s0), p1 * (1.0F - s1));
    };

    const Bf16* g_base = v.qgkv_bf16 + hl.go;
    const Bf16* do_base = v.d_out_gated_bf16 + hl.no;
    Bf16* dg_base = v.dqgkv_bf16_out + hl.go;
    const U32 qs32 = static_cast<U32>(hl.qs);
    const U32 w32 = static_cast<U32>(hl.w);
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

        U32 g0_u[4] = {gv0.x, gv0.y, gv0.z, gv0.w};
        U32 g1_u[4] = {gv1.x, gv1.y, gv1.z, gv1.w};
        U32 d0_u[4] = {dv0.x, dv0.y, dv0.z, dv0.w};
        U32 d1_u[4] = {dv1.x, dv1.y, dv1.z, dv1.w};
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
        store_frag_a_tile_rows<kSmemRows>(s_do, half * 2 + 0, f0);
        store_frag_a_tile_rows<kSmemRows>(s_do, half * 2 + 1, f1);
    }
    di0 = shfl_sum<2>(acc0);
    di1 = shfl_sum<2>(acc1);
}

#endif  // HYDRA3_V72_GH200_HAS_WGMMA

template <bool kWriteRaw>
__global__ void
__launch_bounds__(kThreads, kFwdMinBlocks) v72_attn_g1_fused_qk_graph_fwd_gh200_kernel(
    AttnG1FusedQkGraphConfig cfg,
    AttnG1FusedQkGraphFwdGh200Views v
) {
    __shared__ AttnFwdFusedQkGraphSmem smem;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_col = lane & 3;
    const int r0 = warp * 16 + (lane >> 2);
    const int r1 = r0 + 8;
    const int r0_safe = (r0 < kS) ? r0 : kS;
    const int r1_safe = (r1 < kS) ? r1 : kS;
    const int h = static_cast<int>(blockIdx.y);
    const int b0 = static_cast<int>(blockIdx.x);
    const int b_stride = static_cast<int>(gridDim.x);

    load_gamma_bf16_smem(smem.s_qg, smem.s_kg, v.gamma_q_bf16, v.gamma_k_bf16, sz(h) * sz(kD));
    if (tid < kEdges) {
        smem.s_bgraph_l2[tid] = (v.b_graph_bf16 != nullptr)
            ? (__bfloat162float(__ldg(v.b_graph_bf16 + sz(h * kEdges + tid))) * kLog2E)
            : 0.0F;
    }
    __syncthreads();
    precompute_bgraph_h2_smem(smem.s_bg_h2, smem.s_bgraph_l2);
    __syncthreads();

    // Overlap weight/LUT prologue with preceding W_qgkv GEMM tail via Hopper PDL.
    pdl_wait();

    if (b0 < cfg.batch) {
        const BatchLayout hl0 = make_layout(b0, h, cfg.heads);
        load_mat_async_rows<kSmemRows>(smem.sk[0], v.qgkv_bf16, hl0.ko, hl0.qs);
        load_mat_async_rows<kWgmmaRows>(smem.sv[0], v.qgkv_bf16, hl0.vo, hl0.qs);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }

    const float sc_l2 = kScale * kLog2E;
    int stg = 0;
    for (int b = b0; b < cfg.batch; b += b_stride, stg ^= 1) {
        FragA qa;
        {
            const BatchLayout hl = make_layout(b, h, cfg.heads);
            load_q_norm_global(qa, v, smem.s_qg, hl, h, cfg);
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            __syncthreads();

            Bf16* sk_cur = smem.sk[stg];
            const RstdOut kro{nullptr, v.rstd_k_out, hl.bt, h, cfg.heads};
            norm_smem_rows<kSmemRows, true, true>(
                sk_cur,
                sk_cur,
                kro,
                smem.s_kg,
                false,
                cfg.rms_eps
            );
            if (b + b_stride < cfg.batch) {
                const BatchLayout hn = make_layout(b + b_stride, h, cfg.heads);
                load_mat_async_rows<kSmemRows>(smem.sk[stg ^ 1], v.qgkv_bf16, hn.ko, hn.qs);
                load_mat_async_rows<kWgmmaRows>(smem.sv[stg ^ 1], v.qgkv_bf16, hn.vo, hn.qs);
                asm volatile("cp.async.commit_group;\n" ::: "memory");
            }
            __syncthreads();
#if HYDRA3_V72_GH200_HAS_WGMMA
            fence_proxy_async_cta();
#endif
            prefetch_row_l1(v.qgkv_bf16, hl.go, hl.qs, r0, r1, g_col);
        }

        FragP pa;
        {
            const Bf16* sk_cur = smem.sk[stg];
#if HYDRA3_V72_GH200_HAS_WGMMA
            float s[20];
            wgmma_nt_64x40(s, qa, sk_cur);
            float mx0 = -INFINITY;
            float mx1 = -INFINITY;
#pragma unroll
            for (int t = 0; t < kNTiles; ++t) {
                const int p_col = t * 4 + g_col;
                const float2 b01 = h2_to_f2(smem.s_bg_h2[r0_safe][p_col]);
                const float2 b23 = h2_to_f2(smem.s_bg_h2[r1_safe][p_col]);
                const int tb = t * 4;
                s[tb + 0] = fmaf(s[tb + 0], sc_l2, b01.x);
                s[tb + 2] = fmaf(s[tb + 2], sc_l2, b23.x);
                if (t < kNTiles - 1) {
                    s[tb + 1] = fmaf(s[tb + 1], sc_l2, b01.y);
                    s[tb + 3] = fmaf(s[tb + 3], sc_l2, b23.y);
                } else {
                    s[tb + 1] = (g_col < 3) ? fmaf(s[tb + 1], sc_l2, b01.y) : -INFINITY;
                    s[tb + 3] = (g_col < 3) ? fmaf(s[tb + 3], sc_l2, b23.y) : -INFINITY;
                }
                mx0 = fmaxf(mx0, fmaxf(s[tb + 0], s[tb + 1]));
                mx1 = fmaxf(mx1, fmaxf(s[tb + 2], s[tb + 3]));
            }
            mx0 = fmaxf(mx0, __shfl_xor_sync(kFullMask, mx0, 1));
            mx0 = fmaxf(mx0, __shfl_xor_sync(kFullMask, mx0, 2));
            mx1 = fmaxf(mx1, __shfl_xor_sync(kFullMask, mx1, 1));
            mx1 = fmaxf(mx1, __shfl_xor_sync(kFullMask, mx1, 2));

            float sum0 = 0.0F;
            float sum1 = 0.0F;
#pragma unroll
            for (int t = 0; t < kNTiles; ++t) {
                const int tb = t * 4;
                s[tb + 0] = fast_exp2f(s[tb + 0] - mx0);
                s[tb + 1] = fast_exp2f(s[tb + 1] - mx0);
                s[tb + 2] = fast_exp2f(s[tb + 2] - mx1);
                s[tb + 3] = fast_exp2f(s[tb + 3] - mx1);
                sum0 += s[tb + 0] + s[tb + 1];
                sum1 += s[tb + 2] + s[tb + 3];
            }
            sum0 = shfl_sum<2>(sum0);
            sum1 = shfl_sum<2>(sum1);
            if (v.lse_out != nullptr && g_col == 0) {
                const Sz lo = sz(b * cfg.heads + h) * sz(kS);
                st_if(r0 < kS, v.lse_out, lo + sz(r0), fmaf(mx0, kLn2, logf(sum0)));
                st_if(r1 < kS, v.lse_out, lo + sz(r1), fmaf(mx1, kLn2, logf(sum1)));
            }

            const float inv0 = (r0 < kS) ? fast_rcpf(sum0) : 0.0F;
            const float inv1 = (r1 < kS) ? fast_rcpf(sum1) : 0.0F;
#pragma unroll
            for (int kk = 0; kk < kPSteps; ++kk) {
                const int t0 = kk * 2;
                const int t1 = t0 + 1;
                pa[kk].x = pack_bf16x2(s[t0 * 4 + 0] * inv0, s[t0 * 4 + 1] * inv0);
                pa[kk].y = pack_bf16x2(s[t0 * 4 + 2] * inv1, s[t0 * 4 + 3] * inv1);
                pa[kk].z =
                    (t1 < kNTiles) ? pack_bf16x2(s[t1 * 4 + 0] * inv0, s[t1 * 4 + 1] * inv0) : 0U;
                pa[kk].w =
                    (t1 < kNTiles) ? pack_bf16x2(s[t1 * 4 + 2] * inv1, s[t1 * 4 + 3] * inv1) : 0U;
            }
#else
            float s[kNTiles][4];
            float mx0 = -INFINITY;
            float mx1 = -INFINITY;
#pragma unroll
            for (int t = 0; t < kNTiles; ++t) {
                gemm_nt(s[t], qa, sk_cur, t);
                const int p_col = t * 4 + g_col;
                const float2 b01 = h2_to_f2(smem.s_bg_h2[r0_safe][p_col]);
                const float2 b23 = h2_to_f2(smem.s_bg_h2[r1_safe][p_col]);
                s[t][0] = fmaf(s[t][0], sc_l2, b01.x);
                s[t][2] = fmaf(s[t][2], sc_l2, b23.x);
                if (t < kNTiles - 1) {
                    s[t][1] = fmaf(s[t][1], sc_l2, b01.y);
                    s[t][3] = fmaf(s[t][3], sc_l2, b23.y);
                } else {
                    s[t][1] = (g_col < 3) ? fmaf(s[t][1], sc_l2, b01.y) : -INFINITY;
                    s[t][3] = (g_col < 3) ? fmaf(s[t][3], sc_l2, b23.y) : -INFINITY;
                }
                mx0 = fmaxf(mx0, fmaxf(s[t][0], s[t][1]));
                mx1 = fmaxf(mx1, fmaxf(s[t][2], s[t][3]));
            }
            mx0 = fmaxf(mx0, __shfl_xor_sync(kFullMask, mx0, 1));
            mx0 = fmaxf(mx0, __shfl_xor_sync(kFullMask, mx0, 2));
            mx1 = fmaxf(mx1, __shfl_xor_sync(kFullMask, mx1, 1));
            mx1 = fmaxf(mx1, __shfl_xor_sync(kFullMask, mx1, 2));

            float sum0 = 0.0F;
            float sum1 = 0.0F;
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
                const Sz lo = sz(b * cfg.heads + h) * sz(kS);
                st_if(r0 < kS, v.lse_out, lo + sz(r0), fmaf(mx0, kLn2, logf(sum0)));
                st_if(r1 < kS, v.lse_out, lo + sz(r1), fmaf(mx1, kLn2, logf(sum1)));
            }

            const float inv0 = (r0 < kS) ? fast_rcpf(sum0) : 0.0F;
            const float inv1 = (r1 < kS) ? fast_rcpf(sum1) : 0.0F;
#pragma unroll
            for (int kk = 0; kk < kPSteps; ++kk) {
                const int t0 = kk * 2;
                const int t1 = t0 + 1;
                pa[kk].x = pack_bf16x2(s[t0][0] * inv0, s[t0][1] * inv0);
                pa[kk].y = pack_bf16x2(s[t0][2] * inv1, s[t0][3] * inv1);
                pa[kk].z = (t1 < kNTiles) ? pack_bf16x2(s[t1][0] * inv0, s[t1][1] * inv0) : 0U;
                pa[kk].w = (t1 < kNTiles) ? pack_bf16x2(s[t1][2] * inv1, s[t1][3] * inv1) : 0U;
            }
#endif
        }

        {
            const BatchLayout hl = make_layout(b, h, cfg.heads);
            auto apply_row = [](int r, float o0, float o1, U32 gp, U32& raw_u) -> U32 {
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
                return pack_bf16x2(o0 * fsig(gz.x), o1 * fsig(gz.y));
            };

            const Bf16* sv_cur = smem.sv[stg];
            const Bf16* g_base = v.qgkv_bf16 + hl.go;
            Bf16* og_base = v.out_gated_bf16 + hl.no;
            Bf16* raw_base = kWriteRaw ? (v.attn_raw_bf16_out + hl.no) : nullptr;
            const U32 qs32 = static_cast<U32>(hl.qs);
            const U32 w32 = static_cast<U32>(hl.w);
#if HYDRA3_V72_GH200_HAS_WGMMA
            float o[32];
            wgmma_pv_64x64(o, pa, sv_cur);
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const U32 co = static_cast<U32>((half * 4 + g_col) * 8);
                const uint4 gv0 = (r0 < kS)
                    ? *reinterpret_cast<const uint4*>(g_base + static_cast<U32>(r0) * qs32 + co)
                    : uint4{};
                const uint4 gv1 = (r1 < kS)
                    ? *reinterpret_cast<const uint4*>(g_base + static_cast<U32>(r1) * qs32 + co)
                    : uint4{};
                U32 g0_u[4] = {gv0.x, gv0.y, gv0.z, gv0.w};
                U32 g1_u[4] = {gv1.x, gv1.y, gv1.z, gv1.w};
                transpose_4x4_u32_quad(g_col, g0_u[0], g0_u[1], g0_u[2], g0_u[3]);
                transpose_4x4_u32_quad(g_col, g1_u[0], g1_u[1], g1_u[2], g1_u[3]);

                U32 raw0[4]{};
                U32 raw1[4]{};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int ob = (half * 4 + j) * 4;
                    g0_u[j] = apply_row(r0, o[ob + 0], o[ob + 1], g0_u[j], raw0[j]);
                    g1_u[j] = apply_row(r1, o[ob + 2], o[ob + 3], g1_u[j], raw1[j]);
                }
                const Sz nr0 = static_cast<Sz>(static_cast<U32>(r0) * w32 + co);
                const Sz nr1 = static_cast<Sz>(static_cast<U32>(r1) * w32 + co);
                const int3 rc = make_int3(r0, r1, g_col);
                if constexpr (kWriteRaw) {
                    st_quad(raw_base, nr0, nr1, rc, raw0, raw1);
                }
                st_quad(og_base, nr0, nr1, rc, g0_u, g1_u);
            }
#else
#pragma unroll 1
            for (int half = 0; half < kOTiles / 4; ++half) {
                const U32 co = static_cast<U32>((half * 4 + g_col) * 8);
                const uint4 gv0 = (r0 < kS)
                    ? *reinterpret_cast<const uint4*>(g_base + static_cast<U32>(r0) * qs32 + co)
                    : uint4{};
                const uint4 gv1 = (r1 < kS)
                    ? *reinterpret_cast<const uint4*>(g_base + static_cast<U32>(r1) * qs32 + co)
                    : uint4{};
                U32 g0_u[4] = {gv0.x, gv0.y, gv0.z, gv0.w};
                U32 g1_u[4] = {gv1.x, gv1.y, gv1.z, gv1.w};
                transpose_4x4_u32_quad(g_col, g0_u[0], g0_u[1], g0_u[2], g0_u[3]);
                transpose_4x4_u32_quad(g_col, g1_u[0], g1_u[1], g1_u[2], g1_u[3]);

                U32 raw0[4]{};
                U32 raw1[4]{};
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
                const Sz nr0 = static_cast<Sz>(static_cast<U32>(r0) * w32 + co);
                const Sz nr1 = static_cast<Sz>(static_cast<U32>(r1) * w32 + co);
                const int3 rc = make_int3(r0, r1, g_col);
                if constexpr (kWriteRaw) {
                    st_quad(raw_base, nr0, nr1, rc, raw0, raw1);
                }
                st_quad(og_base, nr0, nr1, rc, g0_u, g1_u);
            }
#endif
        }
        if (b + b_stride < cfg.batch) {
            const BatchLayout hn = make_layout(b + b_stride, h, cfg.heads);
            prefetch_row_l1(v.qgkv_bf16, hn.qo, hn.qs, r0, r1, g_col);
        }
    }
    pdl_trigger();
}

template <bool kRecomputeAttnRaw>
__global__ void
__launch_bounds__(kThreads, kBwdMinBlocks) v72_attn_g1_fused_qk_graph_bwd_gh200_kernel(
    AttnG1FusedQkGraphConfig cfg,
    AttnG1FusedQkGraphBwdGh200Views v
) {
    __shared__ AttnBwdFusedQkGraphSmem smem;
    const int tid = static_cast<int>(threadIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const bool want_dbg = (v.d_b_graph_f32_io != nullptr);

    load_gamma_bf16_smem(smem.s_qg, smem.s_kg, v.gamma_q_bf16, v.gamma_k_bf16, sz(h) * sz(kD));
    if (tid < kEdges) {
        smem.s_bgraph_l2[tid] = (v.b_graph_bf16 != nullptr)
            ? (__bfloat162float(__ldg(v.b_graph_bf16 + sz(h * kEdges + tid))) * kLog2E)
            : 0.0F;
    }
    if (want_dbg) {
        for (int idx = tid; idx < kSmemRows * 20; idx += kThreads) {
            const int r = idx / 20;
            const int p = idx - r * 20;
            smem.s_ds_sum2[r][p] = make_float2(0.0F, 0.0F);
        }
    }
    __syncthreads();
    precompute_bgraph_h2_smem(smem.s_bg_h2, smem.s_bgraph_l2);
    __syncthreads();

    // Overlap gamma/LUT/s_ds_sum2 prologue with preceding W_o dX GEMM tail via Hopper PDL.
    pdl_wait();

    int b = static_cast<int>(blockIdx.x);
    const int b_stride = static_cast<int>(gridDim.x);
    if (b < cfg.batch) {
        const BatchLayout hl0 = make_layout(b, h, cfg.heads);
        load_mat_async_rows<kWgmmaRows>(smem.s_ring[0].mat, v.qgkv_bf16, hl0.ko, hl0.qs);
        load_mat_async_rows<kWgmmaRows>(smem.s_ring[1].mat, v.qgkv_bf16, hl0.qo, hl0.qs);
        load_mat_async_rows<kWgmmaRows>(smem.s_v.mat, v.qgkv_bf16, hl0.vo, hl0.qs);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }

    auto ring_ptr = [&](int base, int off) -> Bf16Alias* {
        int idx = base + off;
        if (idx >= kRingSlots) {
            idx -= kRingSlots;
        }
        return &smem.s_ring[idx];
    };

    float reg_dqg0 = 0.0F;
    float reg_dqg1 = 0.0F;
    float reg_dkg0 = 0.0F;
    float reg_dkg1 = 0.0F;
    int ring_base = 0;

    while (b < cfg.batch) {
        float lse0 = 0.0F;
        float lse1 = 0.0F;
        {
            const int lane = tid & 31;
            const int g_col = lane & 3;
            const int r0 = (tid >> 5) * 16 + (lane >> 2);
            const int r1 = r0 + 8;
            const BatchLayout hl = make_layout(b, h, cfg.heads);

            prefetch_row_l1(v.qgkv_bf16, hl.go, hl.qs, r0, r1, g_col);
            prefetch_row_l1(v.d_out_gated_bf16, hl.no, hl.w, r0, r1, g_col);

            if (tid < kS) {
                const Sz rh = (hl.bt + sz(tid)) * sz(cfg.heads) + sz(h);
                if (v.rstd_q != nullptr) {
                    smem.s_q_rstd[tid] = v.rstd_q[rh];
                }
                if (v.rstd_k != nullptr) {
                    smem.s_k_rstd[tid] = v.rstd_k[rh];
                }
            } else if (tid < kWgmmaRows) {
                smem.s_q_rstd[tid] = 0.0F;
                smem.s_k_rstd[tid] = 0.0F;
            }
            lse0 = (r0 < kS) ? (v.lse[hl.lo + sz(r0)] * kLog2E) : 0.0F;
            lse1 = (r1 < kS) ? (v.lse[hl.lo + sz(r1)] * kLog2E) : 0.0F;
        }

        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();

        // Phase 1a: K_raw -> K_norm (ring+2, 48x64 zero-padded) and Q_raw -> FragA fa.
        FragA fa;
        {
            const RstdOut kro{smem.s_k_rstd, nullptr, 0U, 0, 1};
            const RstdOut qro{smem.s_q_rstd, nullptr, 0U, 0, 1};
            norm_smem_rows<kWgmmaRows, true, true>(
                ring_ptr(ring_base, 0)->mat,
                ring_ptr(ring_base, 2)->mat,
                kro,
                smem.s_kg,
                v.rstd_k != nullptr,
                cfg.rms_eps
            );
            Bf16* s_q_raw = ring_ptr(ring_base, 1)->mat;
            if (v.rstd_q == nullptr) {
                norm_smem_rows<kWgmmaRows, false, false>(
                    s_q_raw,
                    nullptr,
                    qro,
                    nullptr,
                    false,
                    cfg.rms_eps
                );
                __syncwarp();
            }
            load_q_norm_smem(fa, s_q_raw, smem.s_q_rstd, smem.s_qg);
        }
        __syncthreads();
#if HYDRA3_V72_GH200_HAS_WGMMA
        fence_proxy_async_cta();
#endif

        // Phase 1b: P = exp2(Q_norm @ K_norm^T * scale + b_graph - lse) -> FragP pa.
        FragP pa{};
        {
            const int lane = tid & 31;
            const int g_col = lane & 3;
            const int r0 = (tid >> 5) * 16 + (lane >> 2);
            const int r1 = r0 + 8;
            const Bf16* s_kn = ring_ptr(ring_base, 2)->mat;
            const float sc_l2 = kScale * kLog2E;
            const int r0_safe = (r0 < kS) ? r0 : kS;
            const int r1_safe = (r1 < kS) ? r1 : kS;
            auto pack_p = [&](int t, float s0, float s1, float s2, float s3, U32& p0, U32& p1) {
                const int p_col = t * 4 + g_col;
                const int c0 = t * 8 + g_col * 2;
                const float2 b01 = h2_to_f2(smem.s_bg_h2[r0_safe][p_col]);
                const float2 b23 = h2_to_f2(smem.s_bg_h2[r1_safe][p_col]);
                const float q0 =
                    (r0 < kS && c0 < kS) ? fast_exp2f(fmaf(s0, sc_l2, b01.x) - lse0) : 0.0F;
                const float q1 =
                    (r0 < kS && c0 + 1 < kS) ? fast_exp2f(fmaf(s1, sc_l2, b01.y) - lse0) : 0.0F;
                const float q2 =
                    (r1 < kS && c0 < kS) ? fast_exp2f(fmaf(s2, sc_l2, b23.x) - lse1) : 0.0F;
                const float q3 =
                    (r1 < kS && c0 + 1 < kS) ? fast_exp2f(fmaf(s3, sc_l2, b23.y) - lse1) : 0.0F;
                p0 = pack_bf16x2(q0, q1);
                p1 = pack_bf16x2(q2, q3);
            };
#if HYDRA3_V72_GH200_HAS_WGMMA
            float s[20];
            wgmma_nt_64x40(s, fa, s_kn);
            pack_p(0, s[0], s[1], s[2], s[3], pa[0].x, pa[0].y);
            pack_p(1, s[4], s[5], s[6], s[7], pa[0].z, pa[0].w);
            pack_p(2, s[8], s[9], s[10], s[11], pa[1].x, pa[1].y);
            pack_p(3, s[12], s[13], s[14], s[15], pa[1].z, pa[1].w);
            pack_p(4, s[16], s[17], s[18], s[19], pa[2].x, pa[2].y);
#else
            float s_cur[4];
            float s_nxt[4];
            gemm_nt(s_cur, fa, s_kn, 0);
            gemm_nt(s_nxt, fa, s_kn, 1);
            pack_p(0, s_cur[0], s_cur[1], s_cur[2], s_cur[3], pa[0].x, pa[0].y);
            gemm_nt(s_cur, fa, s_kn, 2);
            pack_p(1, s_nxt[0], s_nxt[1], s_nxt[2], s_nxt[3], pa[0].z, pa[0].w);
            gemm_nt(s_nxt, fa, s_kn, 3);
            pack_p(2, s_cur[0], s_cur[1], s_cur[2], s_cur[3], pa[1].x, pa[1].y);
            gemm_nt(s_cur, fa, s_kn, 4);
            pack_p(3, s_nxt[0], s_nxt[1], s_nxt[2], s_nxt[3], pa[1].z, pa[1].w);
            pack_p(4, s_cur[0], s_cur[1], s_cur[2], s_cur[3], pa[2].x, pa[2].y);
#endif
        }

        // Phase 1c: Gate backward (DF1b single-pass WGMMA recompute or stored attn_raw) -> s_do & d_i.
        float d_i0 = 0.0F;
        float d_i1 = 0.0F;
        {
            const BatchLayout hl = make_layout(b, h, cfg.heads);
            Bf16* s_do = ring_ptr(ring_base, 3)->mat;
            if constexpr (kRecomputeAttnRaw) {
#if HYDRA3_V72_GH200_HAS_WGMMA
                float o[32];
                wgmma_pv_64x64(o, pa, smem.s_v.mat);
                bwd_gate_recompute_wgmma(s_do, fa, o, v, hl, d_i0, d_i1);
#else
                bwd_gate_recompute(s_do, fa, smem.s_v.mat, pa, v, hl, d_i0, d_i1);
#endif
            } else {
                bwd_gate_stored_rows<kWgmmaRows>(s_do, v, hl, d_i0, d_i1);
                __syncwarp();
                load_a_frags_rows<kWgmmaRows>(fa, s_do);
            }
        }

        // Phase 2: dP = dO_raw @ V^T -> dS = P*(dP - D_i)*scale + exact FP32 s_ds_sum2.
        FragP dsa{};
        {
            const int lane = tid & 31;
            const int g_col = lane & 3;
            const int r0 = (tid >> 5) * 16 + (lane >> 2);
            const int r1 = r0 + 8;
            const Bf16* s_v = smem.s_v.mat;
            auto pack_ds = [&](int t,
                               float dp0,
                               float dp1,
                               float dp2,
                               float dp3,
                               U32 p0,
                               U32 p1,
                               U32& ds0,
                               U32& ds1) {
                const float2 f0 = u2f2(p0);
                const float2 f1 = u2f2(p1);
                const float db0 = f0.x * (dp0 - d_i0);
                const float db1 = f0.y * (dp1 - d_i0);
                const float db2 = f1.x * (dp2 - d_i1);
                const float db3 = f1.y * (dp3 - d_i1);
                if (want_dbg) {
                    const int p_col = t * 4 + g_col;
                    if (r0 < kS) {
                        float2 cur = smem.s_ds_sum2[r0][p_col];
                        cur.x += db0;
                        cur.y += db1;
                        smem.s_ds_sum2[r0][p_col] = cur;
                    }
                    if (r1 < kS) {
                        float2 cur = smem.s_ds_sum2[r1][p_col];
                        cur.x += db2;
                        cur.y += db3;
                        smem.s_ds_sum2[r1][p_col] = cur;
                    }
                }
                ds0 = pack_bf16x2(db0 * kScale, db1 * kScale);
                ds1 = pack_bf16x2(db2 * kScale, db3 * kScale);
            };
#if HYDRA3_V72_GH200_HAS_WGMMA
            float dp[20];
            wgmma_nt_64x40(dp, fa, s_v);
            pack_ds(0, dp[0], dp[1], dp[2], dp[3], pa[0].x, pa[0].y, dsa[0].x, dsa[0].y);
            pack_ds(1, dp[4], dp[5], dp[6], dp[7], pa[0].z, pa[0].w, dsa[0].z, dsa[0].w);
            pack_ds(2, dp[8], dp[9], dp[10], dp[11], pa[1].x, pa[1].y, dsa[1].x, dsa[1].y);
            pack_ds(3, dp[12], dp[13], dp[14], dp[15], pa[1].z, pa[1].w, dsa[1].z, dsa[1].w);
            pack_ds(4, dp[16], dp[17], dp[18], dp[19], pa[2].x, pa[2].y, dsa[2].x, dsa[2].y);
#else
            float dp_cur[4];
            float dp_nxt[4];
            gemm_nt(dp_cur, fa, s_v, 0);
            gemm_nt(dp_nxt, fa, s_v, 1);
            pack_ds(
                0,
                dp_cur[0],
                dp_cur[1],
                dp_cur[2],
                dp_cur[3],
                pa[0].x,
                pa[0].y,
                dsa[0].x,
                dsa[0].y
            );
            gemm_nt(dp_cur, fa, s_v, 2);
            pack_ds(
                1,
                dp_nxt[0],
                dp_nxt[1],
                dp_nxt[2],
                dp_nxt[3],
                pa[0].z,
                pa[0].w,
                dsa[0].z,
                dsa[0].w
            );
            gemm_nt(dp_nxt, fa, s_v, 3);
            pack_ds(
                2,
                dp_cur[0],
                dp_cur[1],
                dp_cur[2],
                dp_cur[3],
                pa[1].x,
                pa[1].y,
                dsa[1].x,
                dsa[1].y
            );
            gemm_nt(dp_cur, fa, s_v, 4);
            pack_ds(
                3,
                dp_nxt[0],
                dp_nxt[1],
                dp_nxt[2],
                dp_nxt[3],
                pa[1].z,
                pa[1].w,
                dsa[1].z,
                dsa[1].w
            );
            pack_ds(
                4,
                dp_cur[0],
                dp_cur[1],
                dp_cur[2],
                dp_cur[3],
                pa[2].x,
                pa[2].y,
                dsa[2].x,
                dsa[2].y
            );
#endif
        }

#if HYDRA3_V72_GH200_HAS_WGMMA
        store_p_48x64(ring_ptr(ring_base, 4)->mat, pa);
        __syncthreads();
        fence_proxy_async_cta();

        // Phase 3: dV = P^T @ dO_raw (zero-transpose MN-major WGMMA) -> STG.E.128.
        {
            float dv[32];
            wgmma_tn_64x64(dv, ring_ptr(ring_base, 4)->mat, ring_ptr(ring_base, 3)->mat);
            const BatchLayout hl = make_layout(b, h, cfg.heads);
            store_o32_bf16(dv, v.dqgkv_bf16_out, hl.vo, hl.qs);
        }
#else
        store_p(ring_ptr(ring_base, 4)->pmat, pa);
        __syncthreads();

        // Phase 3: dV = P^T @ dO_raw -> STG.E.128.
        {
            FragP a_tr;
            load_tr_p(a_tr, ring_ptr(ring_base, 4)->pmat);
            const BatchLayout hl = make_layout(b, h, cfg.heads);
            mma_store_bf16(ring_ptr(ring_base, 3)->mat, a_tr, v.dqgkv_bf16_out, hl.vo, hl.qs);
        }
#endif
        __syncthreads();

        // Full inter-batch cp.async prefetch of next K_raw/Q_raw/V overlapping Phases 4 & 5!
        const int b_nxt = b + b_stride;
        if (b_nxt < cfg.batch) {
            const BatchLayout hn = make_layout(b_nxt, h, cfg.heads);
            load_mat_async_rows<kWgmmaRows>(ring_ptr(ring_base, 3)->mat, v.qgkv_bf16, hn.ko, hn.qs);
            load_mat_async_rows<kWgmmaRows>(ring_ptr(ring_base, 4)->mat, v.qgkv_bf16, hn.qo, hn.qs);
            load_mat_async_rows<kWgmmaRows>(smem.s_v.mat, v.qgkv_bf16, hn.vo, hn.qs);
            asm volatile("cp.async.commit_group;\n" ::: "memory");
        }

        // Phase 4: Fused in-register dQ = QK-RMSNorm_bwd(dS @ K_norm), then store dS & Q_raw->Q_norm.
        {
            Bf16Alias* s_kn_ds = ring_ptr(ring_base, 2);
            Bf16* s_q_raw = ring_ptr(ring_base, 1)->mat;
            const QkNormBwdArgs dq_args{
                s_kn_ds,
                s_q_raw,
                smem.s_q_rstd,
                smem.s_qg,
                v.dqgkv_bf16_out,
                b,
                h,
                cfg.heads,
                v.dgamma_q_f32_io != nullptr
            };
#if HYDRA3_V72_GH200_HAS_WGMMA
            float dqn[32];
            wgmma_pv_64x64(dqn, dsa, s_kn_ds->mat);
            bwd_qk_norm_from_o32<false>(dqn, dq_args, reg_dqg0, reg_dqg1);
            __syncthreads();
            store_p_48x64(s_kn_ds->mat, dsa);
            const RstdOut qro{smem.s_q_rstd, nullptr, 0U, 0, 1};
            norm_smem_rows<kWgmmaRows, true, true>(
                s_q_raw,
                s_q_raw,
                qro,
                smem.s_qg,
                true,
                cfg.rms_eps
            );
#else
            mma_bwd_qk_norm_reg<true, false>(dsa, dq_args, reg_dqg0, reg_dqg1);
            __syncwarp();
            const RstdOut qro{smem.s_q_rstd, nullptr, 0U, 0, 1};
            norm_smem_rows<kWgmmaRows, true, true>(
                s_q_raw,
                s_q_raw,
                qro,
                smem.s_qg,
                true,
                cfg.rms_eps
            );
#endif
        }
        __syncthreads();
#if HYDRA3_V72_GH200_HAS_WGMMA
        fence_proxy_async_cta();
#endif

        // Phase 5: Fused in-register dK = QK-RMSNorm_bwd(dS^T @ Q_norm).
        {
            const QkNormBwdArgs dk_args{
                ring_ptr(ring_base, 1),
                ring_ptr(ring_base, 0)->mat,
                smem.s_k_rstd,
                smem.s_kg,
                v.dqgkv_bf16_out,
                b,
                h,
                cfg.heads,
                v.dgamma_k_f32_io != nullptr
            };
#if HYDRA3_V72_GH200_HAS_WGMMA
            float dkn[32];
            wgmma_tn_64x64(dkn, ring_ptr(ring_base, 2)->mat, ring_ptr(ring_base, 1)->mat);
            bwd_qk_norm_from_o32<true>(dkn, dk_args, reg_dkg0, reg_dkg1);
#else
            FragP a_tr;
            load_tr_p(a_tr, ring_ptr(ring_base, 2)->pmat);
            mma_bwd_qk_norm_reg<false, true>(a_tr, dk_args, reg_dkg0, reg_dkg1);
#endif
        }
        // Ensure all warps finish reading single-buffered s_q_rstd/s_k_rstd before next batch!
        __syncthreads();

        b = b_nxt;
        ring_base += 3;
        if (ring_base >= kRingSlots) {
            ring_base -= kRingSlots;
        }
    }

    // All dqgkv_bf16_out writes are complete; release downstream W_qgkv prologue via Hopper PDL!
    pdl_trigger();

    // CTA Epilogue 1: reduce per-warp dgamma -> fire-and-forget red.global.v4.f32.add!
    if (v.dgamma_q_f32_io != nullptr || v.dgamma_k_f32_io != nullptr) {
        reinterpret_cast<float2*>(smem.s_epilog[0][tid >> 5])[tid & 31] =
            make_float2(reg_dqg0, reg_dqg1);
        reinterpret_cast<float2*>(smem.s_epilog[1][tid >> 5])[tid & 31] =
            make_float2(reg_dkg0, reg_dkg1);
        __syncthreads();
        int i = tid - (kThreads - kD / 4);
        if (i >= 0) {
            asm volatile("" : "+r"(i));
            const Sz off = sz(h) * sz(kD) + sz(i * 4);
            if (v.dgamma_q_f32_io != nullptr) {
                const float4 w0 = reinterpret_cast<const float4*>(smem.s_epilog[0][0])[i];
                const float4 w1 = reinterpret_cast<const float4*>(smem.s_epilog[0][1])[i];
                const float4 w2 = reinterpret_cast<const float4*>(smem.s_epilog[0][2])[i];
                const float4 w3 = reinterpret_cast<const float4*>(smem.s_epilog[0][3])[i];
                ptx::red_global_add_v4_f32(
                    v.dgamma_q_f32_io + off,
                    (w0.x + w1.x) + (w2.x + w3.x),
                    (w0.y + w1.y) + (w2.y + w3.y),
                    (w0.z + w1.z) + (w2.z + w3.z),
                    (w0.w + w1.w) + (w2.w + w3.w)
                );
            }
            if (v.dgamma_k_f32_io != nullptr) {
                const float4 w0 = reinterpret_cast<const float4*>(smem.s_epilog[1][0])[i];
                const float4 w1 = reinterpret_cast<const float4*>(smem.s_epilog[1][1])[i];
                const float4 w2 = reinterpret_cast<const float4*>(smem.s_epilog[1][2])[i];
                const float4 w3 = reinterpret_cast<const float4*>(smem.s_epilog[1][3])[i];
                ptx::red_global_add_v4_f32(
                    v.dgamma_k_f32_io + off,
                    (w0.x + w1.x) + (w2.x + w3.x),
                    (w0.y + w1.y) + (w2.y + w3.y),
                    (w0.z + w1.z) + (w2.z + w3.z),
                    (w0.w + w1.w) + (w2.w + w3.w)
                );
            }
        }
        __syncthreads();
    }

    // CTA Epilogue 2: reduce accumulated 39x39 s_ds_sum by edge type ONCE per CTA!
    if (want_dbg) {
        const int warp = tid >> 5;
        const int lane = tid & 31;
        for (int e = 0; e < kEdges; ++e) {
            float acc = 0.0F;
            for (int idx = tid; idx < kS * kS; idx += kThreads) {
                if (kGh200EdgeLut.e[idx] == static_cast<std::uint8_t>(e)) {
                    const int rr = idx / kS;
                    const int cc = idx - rr * kS;
                    const float2 v2 = smem.s_ds_sum2[rr][cc >> 1];
                    acc += ((cc & 1) == 0) ? v2.x : v2.y;
                }
            }
            acc = shfl_sum<16>(acc);
            if (lane == 0) {
                smem.s_epilog_db[warp][e] = acc;
            }
        }
        __syncthreads();
        if (tid < 4) {
            const int e0 = tid * 4;
            const float v0 = (smem.s_epilog_db[0][e0 + 0] + smem.s_epilog_db[1][e0 + 0]) +
                (smem.s_epilog_db[2][e0 + 0] + smem.s_epilog_db[3][e0 + 0]);
            const float v1 = (smem.s_epilog_db[0][e0 + 1] + smem.s_epilog_db[1][e0 + 1]) +
                (smem.s_epilog_db[2][e0 + 1] + smem.s_epilog_db[3][e0 + 1]);
            const float v2 = (smem.s_epilog_db[0][e0 + 2] + smem.s_epilog_db[1][e0 + 2]) +
                (smem.s_epilog_db[2][e0 + 2] + smem.s_epilog_db[3][e0 + 2]);
            const float v3 = (smem.s_epilog_db[0][e0 + 3] + smem.s_epilog_db[1][e0 + 3]) +
                (smem.s_epilog_db[2][e0 + 3] + smem.s_epilog_db[3][e0 + 3]);
            ptx::red_global_add_v4_f32(v.d_b_graph_f32_io + sz(h * kEdges + e0), v0, v1, v2, v3);
        }
    }
}

void ensure_smem_carveout_gh200(cudaStream_t s) noexcept {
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
        // 100% carveout on Hopper (228 KiB SMEM) fits 6-8 CTAs/SM Fwd & 4 CTAs/SM Bwd.
        (void)cudaFuncSetAttribute(v72_attn_g1_fused_qk_graph_fwd_gh200_kernel<false>, kAttr, 100);
        (void)cudaFuncSetAttribute(v72_attn_g1_fused_qk_graph_fwd_gh200_kernel<true>, kAttr, 100);
        (void)cudaFuncSetAttribute(v72_attn_g1_fused_qk_graph_bwd_gh200_kernel<false>, kAttr, 100);
        (void)cudaFuncSetAttribute(v72_attn_g1_fused_qk_graph_bwd_gh200_kernel<true>, kAttr, 100);
        done_mask.fetch_or(bit, std::memory_order_relaxed);
    }
}

}  // namespace

bool try_launch_v72_attn_g1_fused_qk_graph_fwd_gh200(
    const AttnG1FusedQkGraphConfig& cfg,
    const AttnG1FusedQkGraphFwdGh200Views& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0) {
        return true;
    }
    if (cfg.seq_len != kS || cfg.head_dim != kD || cfg.heads <= 0 || v.qgkv_bf16 == nullptr ||
        v.out_gated_bf16 == nullptr || !ptx::al16(v.qgkv_bf16) || !ptx::al16(v.out_gated_bf16) ||
        !ptx::al16(v.attn_raw_bf16_out)) {
        return false;
    }
    ensure_smem_carveout_gh200(stream);
    const int occ = ptx::query_cur_is_hopper() ? 6 : 4;
    const dim3 grid =
        ptx::make_balanced_persistent_grid(cfg.batch, cfg.heads, occ, ptx::query_cur_sm_count());
    const cudaError_t err = (v.attn_raw_bf16_out != nullptr)
        ? launch_kernel_pdl(
              grid,
              dim3(static_cast<unsigned int>(kThreads)),
              0U,
              stream,
              v72_attn_g1_fused_qk_graph_fwd_gh200_kernel<true>,
              cfg,
              v
          )
        : launch_kernel_pdl(
              grid,
              dim3(static_cast<unsigned int>(kThreads)),
              0U,
              stream,
              v72_attn_g1_fused_qk_graph_fwd_gh200_kernel<false>,
              cfg,
              v
          );
    return err == cudaSuccess;
}

bool try_launch_v72_attn_g1_fused_qk_graph_bwd_gh200(
    const AttnG1FusedQkGraphConfig& cfg,
    const AttnG1FusedQkGraphBwdGh200Views& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0) {
        return true;
    }
    if (cfg.seq_len != kS || cfg.head_dim != kD || cfg.heads <= 0 || v.qgkv_bf16 == nullptr ||
        v.d_out_gated_bf16 == nullptr || v.lse == nullptr || v.dqgkv_bf16_out == nullptr ||
        !ptx::al16(v.qgkv_bf16) || !ptx::al16(v.attn_raw_bf16) || !ptx::al16(v.d_out_gated_bf16) ||
        !ptx::al16(v.dqgkv_bf16_out) || !ptx::al16(v.dgamma_q_f32_io) ||
        !ptx::al16(v.dgamma_k_f32_io) || !ptx::al16(v.d_b_graph_f32_io)) {
        return false;
    }
    ensure_smem_carveout_gh200(stream);
    const int occ = ptx::query_cur_is_hopper() ? 4 : 2;
    const dim3 grid =
        ptx::make_balanced_persistent_grid(cfg.batch, cfg.heads, occ, ptx::query_cur_sm_count());
    const cudaError_t err = (v.attn_raw_bf16 == nullptr)
        ? launch_kernel_pdl(
              grid,
              dim3(static_cast<unsigned int>(kThreads)),
              0U,
              stream,
              v72_attn_g1_fused_qk_graph_bwd_gh200_kernel<true>,
              cfg,
              v
          )
        : launch_kernel_pdl(
              grid,
              dim3(static_cast<unsigned int>(kThreads)),
              0U,
              stream,
              v72_attn_g1_fused_qk_graph_bwd_gh200_kernel<false>,
              cfg,
              v
          );
    return err == cudaSuccess;
}

}  // namespace hydra3::v72::gh200
