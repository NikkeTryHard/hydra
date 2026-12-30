#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "v72/arch/gh200/detail/gh200_attn_math.cuh"
#include "v72/arch/gh200/detail/gh200_ptx.cuh"

namespace hydra3::v72::gh200::attn_detail {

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

}  // namespace hydra3::v72::gh200::attn_detail
