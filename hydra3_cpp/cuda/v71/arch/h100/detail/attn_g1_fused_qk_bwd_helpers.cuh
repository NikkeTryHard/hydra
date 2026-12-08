#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "hydra3/v71/arch/h100_opt.cuh"
#include "v71/arch/h100/detail/attn_g1_fused_qk_common.cuh"

namespace hydra3::v71::kernels::h100_fused_qk {

// Warp-level swizzled store of one m16n16 FragA tile into SMEM:
// warps 0..1 write rows 0..31 via stmatrix.x4; warp 2 writes rows 32..39 via stmatrix.x2
// (zero duplicate writes -> racecheck-clean).
__device__ __forceinline__ void store_frag_a_tile(Bf16* sm, int kk, uint4 f) {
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

__device__ __forceinline__ void mma_store_bf16(
    const Bf16* sb,
    const FragP& a,
    Bf16* bdst,
    Sz base,
    Sz st
) {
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

__device__ __forceinline__ void load_q_norm_smem(
    FragA& fa,
    const Bf16* s_raw,
    const float* s_rs,
    const float* s_qg
) {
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

__device__ __forceinline__ void bwd_gate(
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
            dg_bf2<true>(du.x, ru.x, gu.x, dr_u.x, dg_u.x, acc);
            dg_bf2<true>(du.y, ru.y, gu.y, dr_u.y, dg_u.y, acc);
            dg_bf2<true>(du.z, ru.z, gu.z, dr_u.z, dg_u.z, acc);
            dg_bf2<true>(du.w, ru.w, gu.w, dr_u.w, dg_u.w, acc);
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
__device__ __forceinline__ void bwd_recompute_gate(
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
        const float s0 = fsig<true>(fg.x), s1 = fsig<true>(fg.y);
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
__device__ __forceinline__ U32 lds_u32(U32 smem_addr) {
    U32 v;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(smem_addr));
    return v;
}

__device__ __forceinline__ float2 lds_f2(U32 smem_addr) {
    float2 v;
    asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(v.x), "=f"(v.y) : "r"(smem_addr));
    return v;
}

template <bool kStoreDs, bool kIsK>
__device__ __forceinline__ void mma_bwd_qk_norm_reg(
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

}  // namespace hydra3::v71::kernels::h100_fused_qk
