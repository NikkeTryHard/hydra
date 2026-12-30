#pragma once

#include "v72_gh200_block_ops_math_detail.cuh"

namespace hydra3::v72::gh200::block_ops_detail {

__device__ __forceinline__ float f8_rms_bwd_dot(uint4 dy4, const Float8& x, uint4 g4) noexcept {
    const float2 d0 = u32_to_f2(dy4.x);
    const float2 d1 = u32_to_f2(dy4.y);
    const float2 d2 = u32_to_f2(dy4.z);
    const float2 d3 = u32_to_f2(dy4.w);
    const float2 gf0 = u32_to_f2(g4.x);
    const float2 gf1 = u32_to_f2(g4.y);
    const float2 gf2 = u32_to_f2(g4.z);
    const float2 gf3 = u32_to_f2(g4.w);
    return fmaf(
        d0.x * gf0.x,
        x.v0,
        fmaf(
            d0.y * gf0.y,
            x.v1,
            fmaf(
                d1.x * gf1.x,
                x.v2,
                fmaf(
                    d1.y * gf1.y,
                    x.v3,
                    fmaf(
                        d2.x * gf2.x,
                        x.v4,
                        fmaf(d2.y * gf2.y, x.v5, fmaf(d3.x * gf3.x, x.v6, (d3.y * gf3.y) * x.v7))
                    )
                )
            )
        )
    );
}

template <bool kAccLoopEmb>
__device__ __forceinline__ U32 f8_rms_bwd_pair(
    U32 dy_u,
    float x0,
    float x1,
    U32 g_u,
    float rstd,
    float coeff,
    bool valid,
    int hw_hi,
    float& dg0,
    float& dg1,
    float* s_dle,
    int col0
) noexcept {
    float o0 = 0.0F;
    float o1 = 0.0F;
    if (valid) {
        const float2 df = u32_to_f2(dy_u);
        const float2 gf = u32_to_f2(g_u);
        const float dr0 = df.x * rstd;
        const float dr1 = df.y * rstd;
        dg0 = fmaf(dr0, x0, dg0);
        dg1 = fmaf(dr1, x1, dg1);
        o0 = fmaf(-x0, coeff, dr0 * gf.x);
        o1 = fmaf(-x1, coeff, dr1 * gf.y);
    }
    if constexpr (kAccLoopEmb) {
        const float s0 = o0 + __shfl_xor_sync(kFullMask, o0, 16);
        const float s1 = o1 + __shfl_xor_sync(kFullMask, o1, 16);
        if (hw_hi == 0) {
            atomicAdd(s_dle + col0, s0);
            atomicAdd(s_dle + col0 + 1, s1);
        }
    }
    return f2_to_u32(o0, o1);
}

__device__ __forceinline__ void f8_store_bf16(const Float8& o, Bf16* dst) noexcept {
    ptx::st_global_v4_u32(
        dst,
        make_uint4(
            f2_to_u32(o.v0, o.v1),
            f2_to_u32(o.v2, o.v3),
            f2_to_u32(o.v4, o.v5),
            f2_to_u32(o.v6, o.v7)
        )
    );
}

__device__ __forceinline__ float u4_rms_bwd_dot(uint4 dy4, uint4 x4, uint4 g4) noexcept {
    return rms_bwd_dot_pair(dy4.x, x4.x, g4.x) + rms_bwd_dot_pair(dy4.y, x4.y, g4.y) +
        rms_bwd_dot_pair(dy4.z, x4.z, g4.z) + rms_bwd_dot_pair(dy4.w, x4.w, g4.w);
}

__device__ __forceinline__ uint4 add_u4_bf16(uint4 a, uint4 b) noexcept {
    const float2 a0 = u32_to_f2(a.x);
    const float2 a1 = u32_to_f2(a.y);
    const float2 a2 = u32_to_f2(a.z);
    const float2 a3 = u32_to_f2(a.w);
    const float2 b0 = u32_to_f2(b.x);
    const float2 b1 = u32_to_f2(b.y);
    const float2 b2 = u32_to_f2(b.z);
    const float2 b3 = u32_to_f2(b.w);
    return make_uint4(
        f2_to_u32(a0.x + b0.x, a0.y + b0.y),
        f2_to_u32(a1.x + b1.x, a1.y + b1.y),
        f2_to_u32(a2.x + b2.x, a2.y + b2.y),
        f2_to_u32(a3.x + b3.x, a3.y + b3.y)
    );
}

template <int kNumSrc>
__device__ __forceinline__ const Bf16* pick_src_fwd(
    const BlockAttnResRmsNormFwdGh200Views& v,
    int s
) noexcept {
    if constexpr (kNumSrc == 1) {
        return v.sources_bf16[0];
    } else if constexpr (kNumSrc == 2) {
        return (s == 0) ? v.sources_bf16[0] : v.sources_bf16[1];
    } else if constexpr (kNumSrc == 3) {
        return (s == 0) ? v.sources_bf16[0] : ((s == 1) ? v.sources_bf16[1] : v.sources_bf16[2]);
    } else {
        return (s == 0)
            ? v.sources_bf16[0]
            : ((s == 1) ? v.sources_bf16[1] : ((s == 2) ? v.sources_bf16[2] : v.sources_bf16[3]));
    }
}

template <int kNumSrc, typename Views>
__device__ __forceinline__ const Bf16* pick_src_bwd(const Views& v, int s) noexcept {
    if constexpr (kNumSrc == 1) {
        return v.sources_bf16[0];
    } else if constexpr (kNumSrc == 2) {
        return (s == 0) ? v.sources_bf16[0] : v.sources_bf16[1];
    } else if constexpr (kNumSrc == 3) {
        return (s == 0) ? v.sources_bf16[0] : ((s == 1) ? v.sources_bf16[1] : v.sources_bf16[2]);
    } else {
        return (s == 0)
            ? v.sources_bf16[0]
            : ((s == 1) ? v.sources_bf16[1] : ((s == 2) ? v.sources_bf16[2] : v.sources_bf16[3]));
    }
}

template <int kNumSrc, typename Views>
__device__ __forceinline__ Bf16* pick_dsrc_bwd(const Views& v, int s) noexcept {
    if constexpr (kNumSrc == 1) {
        return v.d_sources_bf16_io[0];
    } else if constexpr (kNumSrc == 2) {
        return (s == 0) ? v.d_sources_bf16_io[0] : v.d_sources_bf16_io[1];
    } else if constexpr (kNumSrc == 3) {
        return (s == 0) ? v.d_sources_bf16_io[0]
                        : ((s == 1) ? v.d_sources_bf16_io[1] : v.d_sources_bf16_io[2]);
    } else {
        return (s == 0) ? v.d_sources_bf16_io[0]
                        : ((s == 1) ? v.d_sources_bf16_io[1]
                                    : ((s == 2) ? v.d_sources_bf16_io[2] : v.d_sources_bf16_io[3]));
    }
}

// Bank-conflict-free full-warp W=256 epilogue reduction: warp 0 flushes cols 8*vec+[0..3],
// warp 1 flushes cols 8*vec+[4..7] via Hopper fire-and-forget red.global.v4.f32.add.
__device__ __forceinline__ void flush_warp_sred8_v4(
    const float4 (&s_acc)[kArWarps][2][32],
    int tid,
    float* dst_f32
) noexcept {
    if (tid < 64) {
        const int sub = tid >> 5;
        const int vec = tid & 31;
        const float4 a0 = s_acc[0][sub][vec];
        const float4 a1 = s_acc[1][sub][vec];
        const float4 a2 = s_acc[2][sub][vec];
        const float4 a3 = s_acc[3][sub][vec];
        ptx::red_global_add_v4_f32(
            dst_f32 + vec * 8 + sub * 4,
            a0.x + a1.x + a2.x + a3.x,
            a0.y + a1.y + a2.y + a3.y,
            a0.z + a1.z + a2.z + a3.z,
            a0.w + a1.w + a2.w + a3.w
        );
    }
}

// Full-warp W=256 RMSNorm backward output + zero-conflict float4 SMEM accumulation for d_gamma
// (and optional d_loop_emb without SMEM atomics or warp shuffles). Splits low/high pairs to
// cut peak temporary register pressure in half.
template <bool kAccLoopEmb>
__device__ __forceinline__ uint4 f8_rms_bwd_u4_sred(
    uint4 dy,
    const Float8& ar,
    uint4 g,
    float rstd,
    float coeff,
    float4 (&s_dg4)[kArWarps][2][32],
    float4 (&s_dle4)[kAccLoopEmb ? kArWarps : 1][kAccLoopEmb ? 2 : 1][kAccLoopEmb ? 32 : 1],
    int warp,
    int lane
) noexcept {
    auto pair =
        [&](U32 dy_u, float x0, float x1, U32 g_u, float& dg0, float& dg1, float& o0, float& o1)
        -> U32 {
        const float2 df = u32_to_f2(dy_u);
        const float2 gf = u32_to_f2(g_u);
        const float dr0 = df.x * rstd;
        const float dr1 = df.y * rstd;
        dg0 = dr0 * x0;
        dg1 = dr1 * x1;
        o0 = fmaf(-x0, coeff, dr0 * gf.x);
        o1 = fmaf(-x1, coeff, dr1 * gf.y);
        return f2_to_u32(o0, o1);
    };
    float dg0 = 0.0F;
    float dg1 = 0.0F;
    float dg2 = 0.0F;
    float dg3 = 0.0F;
    float o0 = 0.0F;
    float o1 = 0.0F;
    float o2 = 0.0F;
    float o3 = 0.0F;
    const U32 u0 = pair(dy.x, ar.v0, ar.v1, g.x, dg0, dg1, o0, o1);
    const U32 u1 = pair(dy.y, ar.v2, ar.v3, g.y, dg2, dg3, o2, o3);
    {
        float4 a = s_dg4[warp][0][lane];
        a.x += dg0;
        a.y += dg1;
        a.z += dg2;
        a.w += dg3;
        s_dg4[warp][0][lane] = a;
        if constexpr (kAccLoopEmb) {
            float4 le = s_dle4[warp][0][lane];
            le.x += o0;
            le.y += o1;
            le.z += o2;
            le.w += o3;
            s_dle4[warp][0][lane] = le;
        } else {
            (void)s_dle4;
        }
    }
    const U32 u2 = pair(dy.z, ar.v4, ar.v5, g.z, dg0, dg1, o0, o1);
    const U32 u3 = pair(dy.w, ar.v6, ar.v7, g.w, dg2, dg3, o2, o3);
    {
        float4 b = s_dg4[warp][1][lane];
        b.x += dg0;
        b.y += dg1;
        b.z += dg2;
        b.w += dg3;
        s_dg4[warp][1][lane] = b;
        if constexpr (kAccLoopEmb) {
            float4 le = s_dle4[warp][1][lane];
            le.x += o0;
            le.y += o1;
            le.z += o2;
            le.w += o3;
            s_dle4[warp][1][lane] = le;
        }
    }
    return make_uint4(u0, u1, u2, u3);
}

}  // namespace hydra3::v72::gh200::block_ops_detail
