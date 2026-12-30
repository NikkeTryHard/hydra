#pragma once

#include "v72_gh200_block_ops_f8_detail.cuh"

namespace hydra3::v72::gh200::block_ops_detail {

// Bank-conflict-free warp-combined reduction into [warp][slot 0..5][hl 0..15] float4 SMEM.
// Only half-warp 0 touches SMEM (stride-1 float4 -> 0 bank conflicts on LDS.128/STS.128!).
__device__ __forceinline__ void accum_warp_sred8(
    float4 (&s_acc)[kArWarps][6][16],
    int warp,
    int hw_hi,
    int hl,
    int c,
    float v0,
    float v1,
    float v2,
    float v3,
    float v4,
    float v5,
    float v6,
    float v7
) noexcept {
    v0 += __shfl_xor_sync(kFullMask, v0, 16);
    v1 += __shfl_xor_sync(kFullMask, v1, 16);
    v2 += __shfl_xor_sync(kFullMask, v2, 16);
    v3 += __shfl_xor_sync(kFullMask, v3, 16);
    v4 += __shfl_xor_sync(kFullMask, v4, 16);
    v5 += __shfl_xor_sync(kFullMask, v5, 16);
    v6 += __shfl_xor_sync(kFullMask, v6, 16);
    v7 += __shfl_xor_sync(kFullMask, v7, 16);
    if (hw_hi == 0) {
        float4 a = s_acc[warp][c * 2][hl];
        a.x += v0;
        a.y += v1;
        a.z += v2;
        a.w += v3;
        s_acc[warp][c * 2][hl] = a;
        float4 b = s_acc[warp][c * 2 + 1][hl];
        b.x += v4;
        b.y += v5;
        b.z += v6;
        b.w += v7;
        s_acc[warp][c * 2 + 1][hl] = b;
    }
}

__device__ __forceinline__ void flush_sred4_slots_v4(
    const float4 (&s_acc)[kArWarps][6][16],
    int tid,
    float* dst_f32
) noexcept {
    if (tid < 96) {
        const int vec = tid >> 1;  // 0..47 (which 8-BF16 uint4)
        const int sub = tid & 1;  // 0=lo4, 1=hi4
        const int sl = (vec >> 4) * 2 + sub;  // 0..5
        const int hl_e = vec & 15;  // 0..15
        const float4 a0 = s_acc[0][sl][hl_e];
        const float4 a1 = s_acc[1][sl][hl_e];
        const float4 a2 = s_acc[2][sl][hl_e];
        const float4 a3 = s_acc[3][sl][hl_e];
        ptx::red_global_add_v4_f32(
            dst_f32 + tid * 4,
            a0.x + a1.x + a2.x + a3.x,
            a0.y + a1.y + a2.y + a3.y,
            a0.z + a1.z + a2.z + a3.z,
            a0.w + a1.w + a2.w + a3.w
        );
    }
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

// 1A-256. Half-Warp Pure-128b Zero-SMEM W=256 BlockAttnRes + RMSNorm Fwd (GH200)

}  // namespace hydra3::v72::gh200::block_ops_detail
