#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "attn_device_math.cuh"
#include "attn_graph_shape.cuh"

namespace hydra3::kernels::v8::detail {

// Loads transposed [48, 48] BF16 matrix tile from swiz_p48 SMEM into A-frags.
__device__ __forceinline__ void v8_load_p48_trans(
    std::uint32_t out[kAttnPSteps][4],
    const __nv_bfloat16* __restrict__ smem_p48,
    int tr_r,
    int tr_t
) {
#pragma unroll
    for (int kk = 0; kk < kAttnPSteps; ++kk) {
        const int sr = kk * 16 + tr_r;
        v8_ldmatrix_x4_trans(
            out[kk][0],
            out[kk][1],
            out[kk][2],
            out[kk][3],
            smem_p48 + sr * kAttnSeqPad + swiz_p48(sr, tr_t) * 8
        );
    }
}

// Accumulates acc[8][4] += a[3][4] @ smem_mat (where smem_mat is 48x64 swiz_d64).
__device__ __forceinline__ void v8_mma_p_times_mat_accum(
    float acc[kAttnOTiles][4],
    const std::uint32_t a[kAttnPSteps][4],
    const __nv_bfloat16* __restrict__ smem_mat,
    int ld_row
) {
#pragma unroll
    for (int tj = 0; tj < kAttnOTiles; ++tj) {
#pragma unroll
        for (int kk = 0; kk < kAttnPSteps; ++kk) {
            std::uint32_t b0 = 0U;
            std::uint32_t b1 = 0U;
            const int r = kk * 16 + ld_row;
            v8_ldmatrix_x2_trans(b0, b1, smem_mat + r * kAttnHeadDim + swiz_d64(r, tj) * 8);
            v8_mma_m16n8k16_bf16(
                acc[tj][0],
                acc[tj][1],
                acc[tj][2],
                acc[tj][3],
                a[kk][0],
                a[kk][1],
                a[kk][2],
                a[kk][3],
                b0,
                b1
            );
        }
    }
}

// Writes or adds 4 unscaled dS elements for tile t into d_b_shared_f32 [B*H, 39, 39].
template <bool kAdd>
__device__ __forceinline__ void v8_write_db_tile(
    float* __restrict__ d_b_shared_f32,
    std::size_t b_base,
    int t,
    int r0,
    int r1,
    int g_col,
    float v0,
    float v1,
    float v2,
    float v3
) {
    if (d_b_shared_f32 == nullptr) {
        return;
    }
    const int c0 = t * 8 + g_col * 2;
    const int c1 = c0 + 1;
    auto put = [&](int r, int c, float val) {
        if (r < kAttnSeqLen && c < kAttnSeqLen) {
            const std::size_t idx = b_base + static_cast<std::size_t>(r * kAttnSeqLen + c);
            if constexpr (kAdd) {
                d_b_shared_f32[idx] += val;
            } else {
                d_b_shared_f32[idx] = val;
            }
        }
    };
    put(r0, c0, v0);
    put(r0, c1, v1);
    put(r1, c0, v2);
    put(r1, c1, v3);
}

// Applies full-FP32 division-free QK-RMSNorm backward (safe at gamma == 0) in
// registers and emits coalesced 16B uint4 STG.128 stores via quad transpose.
__device__ __forceinline__ void v8_apply_qk_rmsnorm_bwd_and_store_quad(
    const float d_norm[kAttnOTiles][4],
    const uint4* __restrict__ qkv_v,
    uint4* __restrict__ dqkv_v,
    const float* __restrict__ s_gamma,
    float* __restrict__ s_dgamma,
    const float* __restrict__ s_rstd,
    int comp_vec_off,
    int h_vec,
    int row_stride_vec,
    int r0,
    int r1,
    int g_row,
    int g_col,
    bool want_dgamma
) {
    const uint4 zero4 = make_uint4(0U, 0U, 0U, 0U);
    std::uint32_t q_r0[kAttnOTiles];
    std::uint32_t q_r1[kAttnOTiles];

#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int vc = comp_vec_off + h_vec + half * 4 + g_col;
        uint4 v0 = (r0 < kAttnSeqLen)
            ? qkv_v
                  [static_cast<std::size_t>(r0) * static_cast<std::size_t>(row_stride_vec) +
                   static_cast<std::size_t>(vc)]
            : zero4;
        uint4 v1 = (r1 < kAttnSeqLen)
            ? qkv_v
                  [static_cast<std::size_t>(r1) * static_cast<std::size_t>(row_stride_vec) +
                   static_cast<std::size_t>(vc)]
            : zero4;
        v8_transpose_4x4_u32_quad(g_col, v0.x, v0.y, v0.z, v0.w);
        v8_transpose_4x4_u32_quad(g_col, v1.x, v1.y, v1.z, v1.w);
        q_r0[half * 4 + 0] = v0.x;
        q_r0[half * 4 + 1] = v0.y;
        q_r0[half * 4 + 2] = v0.z;
        q_r0[half * 4 + 3] = v0.w;
        q_r1[half * 4 + 0] = v1.x;
        q_r1[half * 4 + 1] = v1.y;
        q_r1[half * 4 + 2] = v1.z;
        q_r1[half * 4 + 3] = v1.w;
    }

    const float rstd0 = (r0 < kAttnSeqLen) ? s_rstd[r0] : 0.0f;
    const float rstd1 = (r1 < kAttnSeqLen) ? s_rstd[r1] : 0.0f;
    float dot0 = 0.0f;
    float dot1 = 0.0f;
#pragma unroll
    for (int tj = 0; tj < kAttnOTiles; ++tj) {
        const int d0 = tj * 8 + g_col * 2;
        const int d1 = d0 + 1;
        const float g0 = s_gamma[d0];
        const float g1 = s_gamma[d1];
        const float2 qr0 = v8_unpack_bf16x2(q_r0[tj]);
        const float2 qr1 = v8_unpack_bf16x2(q_r1[tj]);
        dot0 = fmaf(d_norm[tj][0] * g0, qr0.x, dot0);
        dot0 = fmaf(d_norm[tj][1] * g1, qr0.y, dot0);
        dot1 = fmaf(d_norm[tj][2] * g0, qr1.x, dot1);
        dot1 = fmaf(d_norm[tj][3] * g1, qr1.y, dot1);
        if (want_dgamma) {
            float dg0 = 0.0f;
            float dg1 = 0.0f;
            if (r0 < kAttnSeqLen) {
                dg0 = fmaf(d_norm[tj][0], qr0.x * rstd0, dg0);
                dg1 = fmaf(d_norm[tj][1], qr0.y * rstd0, dg1);
            }
            if (r1 < kAttnSeqLen) {
                dg0 = fmaf(d_norm[tj][2], qr1.x * rstd1, dg0);
                dg1 = fmaf(d_norm[tj][3], qr1.y * rstd1, dg1);
            }
            dg0 += __shfl_xor_sync(kAttnFullMask, dg0, 4);
            dg0 += __shfl_xor_sync(kAttnFullMask, dg0, 8);
            dg0 += __shfl_xor_sync(kAttnFullMask, dg0, 16);
            dg1 += __shfl_xor_sync(kAttnFullMask, dg1, 4);
            dg1 += __shfl_xor_sync(kAttnFullMask, dg1, 8);
            dg1 += __shfl_xor_sync(kAttnFullMask, dg1, 16);
            if (g_row == 0) {
                atomicAdd(&s_dgamma[d0], dg0);
                atomicAdd(&s_dgamma[d1], dg1);
            }
        }
    }

    dot0 = v8_quad_sum_f32(dot0);
    dot1 = v8_quad_sum_f32(dot1);
    const float c0 = dot0 * (1.0f / static_cast<float>(kAttnHeadDim)) * (rstd0 * rstd0);
    const float c1 = dot1 * (1.0f / static_cast<float>(kAttnHeadDim)) * (rstd1 * rstd1);

#pragma unroll
    for (int half = 0; half < 2; ++half) {
        std::uint32_t o0_w[4];
        std::uint32_t o1_w[4];
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int tj = half * 4 + sub;
            const int d0 = tj * 8 + g_col * 2;
            const int d1 = d0 + 1;
            const float g0 = s_gamma[d0];
            const float g1 = s_gamma[d1];
            const float2 qr0 = v8_unpack_bf16x2(q_r0[tj]);
            const float2 qr1 = v8_unpack_bf16x2(q_r1[tj]);
            o0_w[sub] = v8_pack_bf16x2(
                rstd0 * (d_norm[tj][0] * g0 - qr0.x * c0),
                rstd0 * (d_norm[tj][1] * g1 - qr0.y * c0)
            );
            o1_w[sub] = v8_pack_bf16x2(
                rstd1 * (d_norm[tj][2] * g0 - qr1.x * c1),
                rstd1 * (d_norm[tj][3] * g1 - qr1.y * c1)
            );
        }
        v8_transpose_4x4_u32_quad(g_col, o0_w[0], o0_w[1], o0_w[2], o0_w[3]);
        v8_transpose_4x4_u32_quad(g_col, o1_w[0], o1_w[1], o1_w[2], o1_w[3]);
        const int vc = comp_vec_off + h_vec + half * 4 + g_col;
        if (r0 < kAttnSeqLen) {
            dqkv_v
                [static_cast<std::size_t>(r0) * static_cast<std::size_t>(row_stride_vec) +
                 static_cast<std::size_t>(vc)] = make_uint4(o0_w[0], o0_w[1], o0_w[2], o0_w[3]);
        }
        if (r1 < kAttnSeqLen) {
            dqkv_v
                [static_cast<std::size_t>(r1) * static_cast<std::size_t>(row_stride_vec) +
                 static_cast<std::size_t>(vc)] = make_uint4(o1_w[0], o1_w[1], o1_w[2], o1_w[3]);
        }
    }
}

// Emits coalesced 16B uint4 STG.128 stores directly from register dV[8][4].
__device__ __forceinline__ void v8_store_dv_quad(
    const float dv[kAttnOTiles][4],
    uint4* __restrict__ dqkv_v,
    int comp_vec_off,
    int h_vec,
    int row_stride_vec,
    int r0,
    int r1,
    int g_col
) {
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        std::uint32_t o0_w[4];
        std::uint32_t o1_w[4];
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int tj = half * 4 + sub;
            o0_w[sub] = v8_pack_bf16x2(dv[tj][0], dv[tj][1]);
            o1_w[sub] = v8_pack_bf16x2(dv[tj][2], dv[tj][3]);
        }
        v8_transpose_4x4_u32_quad(g_col, o0_w[0], o0_w[1], o0_w[2], o0_w[3]);
        v8_transpose_4x4_u32_quad(g_col, o1_w[0], o1_w[1], o1_w[2], o1_w[3]);
        const int vc = comp_vec_off + h_vec + half * 4 + g_col;
        if (r0 < kAttnSeqLen) {
            dqkv_v
                [static_cast<std::size_t>(r0) * static_cast<std::size_t>(row_stride_vec) +
                 static_cast<std::size_t>(vc)] = make_uint4(o0_w[0], o0_w[1], o0_w[2], o0_w[3]);
        }
        if (r1 < kAttnSeqLen) {
            dqkv_v
                [static_cast<std::size_t>(r1) * static_cast<std::size_t>(row_stride_vec) +
                 static_cast<std::size_t>(vc)] = make_uint4(o1_w[0], o1_w[1], o1_w[2], o1_w[3]);
        }
    }
}

}  // namespace hydra3::kernels::v8::detail
