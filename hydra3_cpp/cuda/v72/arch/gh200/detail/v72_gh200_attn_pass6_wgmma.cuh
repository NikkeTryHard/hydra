#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "v72/arch/gh200/detail/gh200_attn_helpers.cuh"
#include "v72/arch/gh200/detail/gh200_ptx.cuh"
#include "v72/arch/gh200/detail/v72_gh200_attn_pass6_math.cuh"

namespace hydra3::v72::gh200::pass6 {

#if HYDRA3_V72_GH200_HAS_WGMMA

__device__ __forceinline__ void wgmma_nt_64x40_issue(
    float (&d)[20],
    FragA& a,
    const Bf16* sb
) noexcept {
    const U64 db = make_wgmma_desc_k128b(sb);
    wgmma_fence_f32(d);
    wgmma_fence_u4(a);
    wgmma_fence();
    wgmma_m64n40k16_rs_k_atom<0>(d, a[0], db + 0ULL);
    wgmma_m64n40k16_rs_k_atom<1>(d, a[1], db + 2ULL);
    wgmma_m64n40k16_rs_k_atom<1>(d, a[2], db + 4ULL);
    wgmma_m64n40k16_rs_k_atom<1>(d, a[3], db + 6ULL);
    wgmma_commit_group();
}

__device__ __forceinline__ void wgmma_nt_64x40_wait(float (&d)[20], FragA& a) noexcept {
    wgmma_wait_group_0();
    wgmma_fence_f32(d);
    wgmma_fence_u4(a);
}

// A[64,64] (128B-swizzled SMEM, K-major) @ B[40,64]^T (128B-swizzled SMEM, K-major) -> D[64,40].
template <int kScaleD>
__device__ __forceinline__ void wgmma_m64n40k16_ss_k_atom(
    float (&d)[20],
    U64 desc_a,
    U64 desc_b
) noexcept {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, "
        "%20, %21, %22, 1, 1, 0, 0;\n"
        : "+f"(d[0]),
          "+f"(d[1]),
          "+f"(d[2]),
          "+f"(d[3]),
          "+f"(d[4]),
          "+f"(d[5]),
          "+f"(d[6]),
          "+f"(d[7]),
          "+f"(d[8]),
          "+f"(d[9]),
          "+f"(d[10]),
          "+f"(d[11]),
          "+f"(d[12]),
          "+f"(d[13]),
          "+f"(d[14]),
          "+f"(d[15]),
          "+f"(d[16]),
          "+f"(d[17]),
          "+f"(d[18]),
          "+f"(d[19])
        : "l"(desc_a), "l"(desc_b), "n"(kScaleD)
    );
}

__device__ __forceinline__ void wgmma_nt_64x40_ss_issue(
    float (&d)[20],
    const Bf16* sa,
    const Bf16* sb
) noexcept {
    const U64 da = make_wgmma_desc_k128b(sa);
    const U64 db = make_wgmma_desc_k128b(sb);
    wgmma_fence_f32(d);
    wgmma_fence();
    wgmma_m64n40k16_ss_k_atom<0>(d, da + 0ULL, db + 0ULL);
    wgmma_m64n40k16_ss_k_atom<1>(d, da + 2ULL, db + 2ULL);
    wgmma_m64n40k16_ss_k_atom<1>(d, da + 4ULL, db + 4ULL);
    wgmma_m64n40k16_ss_k_atom<1>(d, da + 6ULL, db + 6ULL);
    wgmma_commit_group();
}

__device__ __forceinline__ void wgmma_nt_64x40_ss_wait(float (&d)[20]) noexcept {
    wgmma_wait_group_0();
    wgmma_fence_f32(d);
}

__device__ __forceinline__ void wgmma_pv_64x64_issue(
    float (&d)[32],
    FragP& a,
    const Bf16* sb
) noexcept {
    const U64 db = make_wgmma_desc_mn128b(sb);
    wgmma_fence_f32(d);
    wgmma_fence_u4(a);
    wgmma_fence();
    wgmma_m64n64k16_rs_mn_atom<0>(d, a[0], db + 0ULL);
    wgmma_m64n64k16_rs_mn_atom<1>(d, a[1], db + 128ULL);
    wgmma_m64n64k16_rs_mn_atom<1>(d, a[2], db + 256ULL);
    wgmma_commit_group();
}

__device__ __forceinline__ void wgmma_pv_64x64_wait(float (&d)[32], FragP& a) noexcept {
    wgmma_wait_group_0();
    wgmma_fence_f32(d);
    wgmma_fence_u4(a);
}

__device__ __forceinline__ void wgmma_tn_64x64_issue(
    float (&d)[32],
    const Bf16* sa,
    const Bf16* sb
) noexcept {
    const U64 da = make_wgmma_desc_mn128b(sa);
    const U64 db = make_wgmma_desc_mn128b(sb);
    wgmma_fence_f32(d);
    wgmma_fence();
    wgmma_m64n64k16_ss_mn_atom<0>(d, da + 0ULL, db + 0ULL);
    wgmma_m64n64k16_ss_mn_atom<1>(d, da + 128ULL, db + 128ULL);
    wgmma_m64n64k16_ss_mn_atom<1>(d, da + 256ULL, db + 256ULL);
    wgmma_commit_group();
}

__device__ __forceinline__ void wgmma_tn_64x64_wait(float (&d)[32]) noexcept {
    wgmma_wait_group_0();
    wgmma_fence_f32(d);
}

// Warp-uniform-guarded 48x64 stmatrix helpers (prevents ptxas BRA.DIV collective clone).
__device__ __forceinline__ void store_frag_a_tile_48_u(Bf16* sm, int kk, uint4 f) noexcept {
    if (warp_lt3()) {
        const int tid = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int ln = tid & 31;
        const int sr = warp * 16 + (ln & 15);
        const int co = ln >> 4;
        Bf16* p = sm + sr * kD + swiz_d(sr, kk * 2 + co) * 8;
        stmatrix_x4(p, f.x, f.y, f.z, f.w);
    }
}

__device__ __forceinline__ void store_p_48x64_u(Bf16* sp, const FragP& a) noexcept {
    if (warp_lt3()) {
        const int tid = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int sr = warp * 16 + (tid & 15);
        const int co = (tid & 31) >> 4;
#pragma unroll
        for (int kk = 0; kk < kPSteps; ++kk) {
            Bf16* p = sp + sr * kD + swiz_d(sr, kk * 2 + co) * 8;
            stmatrix_x4(p, a[kk].x, a[kk].y, a[kk].z, a[kk].w);
        }
        Bf16* pz = sp + sr * kD + swiz_d(sr, 6 + co) * 8;
        stmatrix_x4(pz, 0U, 0U, 0U, 0U);
    }
}

#endif  // HYDRA3_V72_GH200_HAS_WGMMA

// Warp-specialized store of 64x64 WGMMA accumulator (Warp 3 skipped; Warp 2 skips r1).
__device__ __forceinline__ void store_o32_bf16_opt(
    const float (&o)[32],
    Bf16* bdst,
    Sz base,
    Sz st
) noexcept {
    if (!warp_lt3()) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int ln = tid & 31;
    const int gc = ln & 3;
    const int r0 = warp * 16 + (ln >> 2);
    const int r1 = r0 + 8;
    const bool has_r0 = (r0 < kS);
    Bf16* dst = bdst + base;
    const U32 st32 = static_cast<U32>(st);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const U32 col32 = static_cast<U32>((half * 4 + gc) * 8);
        U32 bf0[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int b = (half * 4 + j) * 4;
            bf0[j] = pack_bf16x2(o[b + 0], o[b + 1]);
        }
        st_row_quad(dst, static_cast<Sz>(static_cast<U32>(r0) * st32 + col32), has_r0, gc, bf0);
        if (warp_lt2()) {
            U32 bf1[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int b = (half * 4 + j) * 4;
                bf1[j] = pack_bf16x2(o[b + 2], o[b + 3]);
            }
            st_row_quad(dst, static_cast<Sz>(static_cast<U32>(r1) * st32 + col32), true, gc, bf1);
        }
    }
}

// Low-register SMEM-backed QK-RMSNorm backward over WGMMA o[32] with 14-SHFL streaming
// reduce-scatter dgamma (4 temp regs peak, 3.4x fewer SHFLs vs 48-SHFL reduction,
// Warp 3 skipped, Warp 2 skips r1, 0 WARPSYNC.COLLECTIVE, STACK: 0!).
__device__ __forceinline__ void bwd_qk_norm_from_o32_smem(
    float (&o)[32],
    const Bf16* s_raw,
    const float* s_rs,
    const float* s_g,
    Bf16* out_base,
    U32 qs32,
    bool do_gamma,
    float2* s_dg
) noexcept {
    if (!warp_lt3()) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int ln = tid & 31;
    const int row_grp = ln >> 2;
    const int gc = ln & 3;
    const int r0 = warp * 16 + row_grp;
    const int r1 = r0 + 8;
    const bool has_r0 = (r0 < kS);
    const bool has_r1 = (warp < 2);
    const float rs0 = has_r0 ? s_rs[r0] : 0.0F;
    const float rs1 = has_r1 ? s_rs[r1] : 0.0F;
    const U32 g_base = static_cast<U32>(__cvta_generic_to_shared(s_g)) + static_cast<U32>(gc * 8);
    const U32 row_base = static_cast<U32>(__cvta_generic_to_shared(s_raw)) +
        static_cast<U32>((has_r0 ? r0 : 0) * 128 + gc * 4);

    float dot0 = 0.0F;
    float dot1 = 0.0F;

    auto proc_tile = [&](int tj, float& gx_out, float& gy_out) {
        const U32 x_addr = row_base + static_cast<U32>((row_grp ^ tj) << 4);
        const float2 x0 = has_r0 ? bf2_to_f2(lds_u32(x_addr)) : make_float2(0.0F, 0.0F);
        const float2 gv = lds_f2(g_base + static_cast<U32>(tj * 32));
        const int b = tj * 4;
        const float or0x = o[b + 0] * rs0;
        const float or0y = o[b + 1] * rs0;
        const float dg0x = or0x * gv.x;
        const float dg0y = or0y * gv.y;
        o[b + 0] = dg0x;
        o[b + 1] = dg0y;
        dot0 = fmaf(dg0x, x0.x, fmaf(dg0y, x0.y, dot0));
        if (has_r1) {
            const float2 x1 = bf2_to_f2(lds_u32(x_addr + 1024U));
            const float or1x = o[b + 2] * rs1;
            const float or1y = o[b + 3] * rs1;
            const float dg1x = or1x * gv.x;
            const float dg1y = or1y * gv.y;
            o[b + 2] = dg1x;
            o[b + 3] = dg1y;
            dot1 = fmaf(dg1x, x1.x, fmaf(dg1y, x1.y, dot1));
            gx_out = fmaf(or0x, x0.x, or1x * x1.x);
            gy_out = fmaf(or0y, x0.y, or1y * x1.y);
        } else {
            gx_out = or0x * x0.x;
            gy_out = or0y * x0.y;
        }
    };

    // Streaming 14-SHFL reduce-scatter (only 4 scalar accumulators live at peak).
    const bool hi4 = (row_grp & 4) != 0;
    const bool hi2 = (row_grp & 2) != 0;
    const bool hi1 = (row_grp & 1) != 0;
    float sx0 = 0.0F;
    float sy0 = 0.0F;
    float sx1 = 0.0F;
    float sy1 = 0.0F;
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        float gxl0 = 0.0F;
        float gyl0 = 0.0F;
        float gxh0 = 0.0F;
        float gyh0 = 0.0F;
        proc_tile(m, gxl0, gyl0);
        proc_tile(m + 4, gxh0, gyh0);
        float rx0 = 0.0F;
        float ry0 = 0.0F;
        if (warp_uniform(do_gamma)) {
            rx0 = (hi4 ? gxh0 : gxl0) + __shfl_xor_sync(kFullMask, hi4 ? gxl0 : gxh0, 16);
            ry0 = (hi4 ? gyh0 : gyl0) + __shfl_xor_sync(kFullMask, hi4 ? gyl0 : gyh0, 16);
        }

        float gxl1 = 0.0F;
        float gyl1 = 0.0F;
        float gxh1 = 0.0F;
        float gyh1 = 0.0F;
        proc_tile(m + 2, gxl1, gyl1);
        proc_tile(m + 6, gxh1, gyh1);
        if (warp_uniform(do_gamma)) {
            const float rx1 =
                (hi4 ? gxh1 : gxl1) + __shfl_xor_sync(kFullMask, hi4 ? gxl1 : gxh1, 16);
            const float ry1 =
                (hi4 ? gyh1 : gyl1) + __shfl_xor_sync(kFullMask, hi4 ? gyl1 : gyh1, 16);
            const float sx = (hi2 ? rx1 : rx0) + __shfl_xor_sync(kFullMask, hi2 ? rx0 : rx1, 8);
            const float sy = (hi2 ? ry1 : ry0) + __shfl_xor_sync(kFullMask, hi2 ? ry0 : ry1, 8);
            if (m == 0) {
                sx0 = sx;
                sy0 = sy;
            } else {
                sx1 = sx;
                sy1 = sy;
            }
        }
        asm volatile("" : "+f"(dot0), "+f"(dot1));
    }

    if (warp_uniform(do_gamma)) {
        const float dg0 = (hi1 ? sx1 : sx0) + __shfl_xor_sync(kFullMask, hi1 ? sx0 : sx1, 4);
        const float dg1 = (hi1 ? sy1 : sy0) + __shfl_xor_sync(kFullMask, hi1 ? sy0 : sy1, 4);
        float2 cur = s_dg[warp * 32 + ln];
        cur.x += dg0;
        cur.y += dg1;
        s_dg[warp * 32 + ln] = cur;
    }

    dot0 = shfl_sum<2>(dot0);
    const float cc0_s = (dot0 * kInvD) * (rs0 * rs0);
    float cc1_s = 0.0F;
    if (warp_lt2()) {
        dot1 = shfl_sum<2>(dot1);
        cc1_s = (dot1 * kInvD) * (rs1 * rs1);
    }

#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const U32 col32 = static_cast<U32>((half * 4 + gc) * 8);
        U32 bf0[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int tj = half * 4 + j;
            const U32 x_addr = row_base + static_cast<U32>((row_grp ^ tj) << 4);
            const float2 x0 = has_r0 ? bf2_to_f2(lds_u32(x_addr)) : make_float2(0.0F, 0.0F);
            const int b = tj * 4;
            bf0[j] = pack_bf16x2(fmaf(-cc0_s, x0.x, o[b + 0]), fmaf(-cc0_s, x0.y, o[b + 1]));
        }
        st_row_quad(
            out_base,
            static_cast<Sz>(static_cast<U32>(r0) * qs32 + col32),
            has_r0,
            gc,
            bf0
        );
        if (warp_lt2()) {
            U32 bf1[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int tj = half * 4 + j;
                const U32 x_addr = row_base + static_cast<U32>((row_grp ^ tj) << 4);
                const float2 x1 = bf2_to_f2(lds_u32(x_addr + 1024U));
                const int b = tj * 4;
                bf1[j] = pack_bf16x2(fmaf(-cc1_s, x1.x, o[b + 2]), fmaf(-cc1_s, x1.y, o[b + 3]));
            }
            st_row_quad(
                out_base,
                static_cast<Sz>(static_cast<U32>(r1) * qs32 + col32),
                true,
                gc,
                bf1
            );
        }
    }
}

}  // namespace hydra3::v72::gh200::pass6
