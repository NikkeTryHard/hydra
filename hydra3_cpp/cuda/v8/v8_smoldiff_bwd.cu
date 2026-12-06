#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "detail/v8_attn_common.cuh"
#include "hydra3/kernels/v8_attn.cuh"

namespace hydra3::kernels::v8 {

namespace {

using namespace detail;

constexpr int kBwdThreads = kAttnWarps * 32;  // 96 threads (3 warps, M_pad = 48)

__device__ __forceinline__ void zero_acc_8x4(float acc[kAttnOTiles][4]) {
#pragma unroll
    for (int tj = 0; tj < kAttnOTiles; ++tj) {
        acc[tj][0] = 0.0f;
        acc[tj][1] = 0.0f;
        acc[tj][2] = 0.0f;
        acc[tj][3] = 0.0f;
    }
}

__device__ __forceinline__ void recompute_p_branch(
    const __nv_bfloat16* __restrict__ sq,
    const __nv_bfloat16* __restrict__ sk,
    const __nv_bfloat16* __restrict__ sb,
    float lse0_log2,
    float lse1_log2,
    int q_base_r,
    int lane,
    int r0,
    int r1,
    int g_col,
    float p_reg[kAttnNTiles][4]
) {
    std::uint32_t fa[kAttnKSteps][4];
    const int q_ld_r = q_base_r + (lane & 15);
    const int q_ld_c_off = lane >> 4;
#pragma unroll
    for (int kk = 0; kk < kAttnKSteps; ++kk) {
        const int qc = kk * 2 + q_ld_c_off;
        v8_ldmatrix_x4(
            fa[kk][0],
            fa[kk][1],
            fa[kk][2],
            fa[kk][3],
            sq + q_ld_r * kAttnHeadDim + swiz_d64(q_ld_r, qc) * 8
        );
    }

    const int k_ld_r_off = lane & 7;
    const int k_ld_c_off = (lane >> 3) & 1;
#pragma unroll
    for (int t = 0; t < kAttnNTiles; ++t) {
        float s0 = 0.0f;
        float s1 = 0.0f;
        float s2 = 0.0f;
        float s3 = 0.0f;
        const int kr = t * 8 + k_ld_r_off;
#pragma unroll
        for (int kk = 0; kk < kAttnKSteps; ++kk) {
            std::uint32_t b0 = 0U;
            std::uint32_t b1 = 0U;
            const int kc = kk * 2 + k_ld_c_off;
            v8_ldmatrix_x2(b0, b1, sk + kr * kAttnHeadDim + swiz_d64(kr, kc) * 8);
            v8_mma_m16n8k16_bf16(
                s0,
                s1,
                s2,
                s3,
                fa[kk][0],
                fa[kk][1],
                fa[kk][2],
                fa[kk][3],
                b0,
                b1
            );
        }

        const int c0 = t * 8 + g_col * 2;
        const int c1 = c0 + 1;
        auto prob = [&](int r, int c, float raw, float lse_l2) -> float {
            if (r >= kAttnSeqLen || c >= kAttnSeqLen) {
                return 0.0f;
            }
            const float b = __bfloat162float(sb[r * kAttnSeqPad + c]);
            return v8_fast_exp2f((raw * kAttnInvSqrtD + b) * kAttnLog2e - lse_l2);
        };
        p_reg[t][0] = prob(r0, c0, s0, lse0_log2);
        p_reg[t][1] = prob(r0, c1, s1, lse0_log2);
        p_reg[t][2] = prob(r1, c0, s2, lse1_log2);
        p_reg[t][3] = prob(r1, c1, s3, lse1_log2);
    }
}

// Unified dual-arch portable Graph-SmolDiff-G1 backward kernel (sm_90a + sm_120a).
// Uses mma.sync.m16n8k16 + ldmatrix + stmatrix (3 warps = 96 thr, M_pad = 48):
//   - Single shared dP_raw = dO @ V^T (halves dP GEMMs)
//   - Exact register dot1_raw / dot2_raw identities -> d_lam_g1_24 (zero O1/O2 storage)
//   - Single fused dV = P_eff^T @ dO (halves dV GEMMs)
//   - Full-FP32 division-free QK-RMSNorm backward (safe at gamma == 0) + zero-SMEM STG.128
//   - Phase-locked d_b_shared_f32 = dS1 + dS2 (b_graph owned by v8_smolgen_bias_bwd)
// Exact SMEM: 30,144 B (29.4375 KiB -> 5 CTAs/SM sm_90a, 3 CTAs/SM sm_120a), STACK: 0.
__global__ void __launch_bounds__(
    kBwdThreads,
    3
) v8_graph_smoldiff_g1_bwd_kernel(SmolDiffBwdViews v, int kv_heads, float rms_eps) {
    struct alignas(16) SmolDiffBwdSmem {
        __nv_bfloat16 sq1[kAttnSeqPad * kAttnHeadDim];  // 6,144 B

        union {
            __nv_bfloat16 sk[kAttnSeqPad * kAttnHeadDim];  // 6,144 B
            __nv_bfloat16 sdo[kAttnSeqPad * kAttnHeadDim];  // 6,144 B
        } s1;

        union {
            __nv_bfloat16 sv[kAttnSeqPad * kAttnHeadDim];  // 6,144 B
            __nv_bfloat16 sq2[kAttnSeqPad * kAttnHeadDim];  // 6,144 B
        } s2;

        union {
            __nv_bfloat16 sb[kAttnSeqPad * kAttnSeqPad];  // 4,608 B
            __nv_bfloat16 speff[kAttnSeqPad * kAttnSeqPad];  // 4,608 B
            __nv_bfloat16 sds2[kAttnSeqPad * kAttnSeqPad];  // 4,608 B
        } mat_a;

        __nv_bfloat16 sds1[kAttnSeqPad * kAttnSeqPad];  // 4,608 B
        float rstd[3][kAttnSeqPad];  //   576 B (0:Q1, 1:Q2, 2:K)
        float lam_g1[2][kAttnSeqPad];  //   384 B (0:sig(lam), 1:sig(g1))
        float gamma[3][kAttnHeadDim];  //   768 B
        float dgamma[3][kAttnHeadDim];  //   768 B
    };

    static_assert(sizeof(SmolDiffBwdSmem) == 30144U, "bwd SMEM must stay exact 30,144 B");

    __shared__ __align__(128) SmolDiffBwdSmem smem;

    v8_pdl_wait();

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_row = lane >> 2;
    const int g_col = lane & 3;
    const int bh = static_cast<int>(blockIdx.x);
    const int b = bh / kv_heads;
    const int h = bh - b * kv_heads;

    const int width = kv_heads * kAttnHeadDim;
    const int width_vec = kv_heads * kAttnVecCols;
    const int row_stride_vec = 4 * width_vec;
    const int h_vec = h * kAttnVecCols;
    const uint4 zero4 = make_uint4(0U, 0U, 0U, 0U);

    if (tid < kAttnHeadDim) {
        const std::size_t g_idx = static_cast<std::size_t>(h * kAttnHeadDim + tid);
        smem.gamma[0][tid] = (v.gamma_q1 != nullptr) ? __bfloat162float(v.gamma_q1[g_idx]) : 1.0f;
        smem.gamma[1][tid] = (v.gamma_q2 != nullptr) ? __bfloat162float(v.gamma_q2[g_idx]) : 1.0f;
        smem.gamma[2][tid] = (v.gamma_k != nullptr) ? __bfloat162float(v.gamma_k[g_idx]) : 1.0f;
        smem.dgamma[0][tid] = 0.0f;
        smem.dgamma[1][tid] = 0.0f;
        smem.dgamma[2][tid] = 0.0f;
    }
    if (tid < kAttnSeqPad) {
        if (tid < kAttnSeqLen && v.lam_g1_24 != nullptr) {
            const std::size_t tok = static_cast<std::size_t>(b * kAttnSeqLen + tid) *
                static_cast<std::size_t>(2 * kv_heads);
            smem.lam_g1[0][tid] =
                v8_sigmoid_f32(__bfloat162float(v.lam_g1_24[tok + static_cast<std::size_t>(h)]));
            smem.lam_g1[1][tid] = v8_sigmoid_f32(
                __bfloat162float(v.lam_g1_24[tok + static_cast<std::size_t>(kv_heads + h)])
            );
        } else {
            smem.lam_g1[0][tid] = (tid < kAttnSeqLen) ? 0.5f : 0.0f;
            smem.lam_g1[1][tid] = (tid < kAttnSeqLen) ? 1.0f : 0.0f;
        }
    }

    const std::size_t b_base =
        static_cast<std::size_t>(bh) * static_cast<std::size_t>(kAttnSeqLen * kAttnSeqLen);
    const __nv_bfloat16 zero_bf16 = __float2bfloat16_rn(0.0f);
    for (int idx = tid; idx < kAttnSeqPad * kAttnSeqPad; idx += kBwdThreads) {
        const int r = idx / kAttnSeqPad;
        const int c = idx - r * kAttnSeqPad;
        smem.mat_a.sb[idx] = (r < kAttnSeqLen && c < kAttnSeqLen && v.b_shared != nullptr)
            ? v.b_shared[b_base + static_cast<std::size_t>(r * kAttnSeqLen + c)]
            : zero_bf16;
    }
    __syncthreads();

    const std::size_t qkv_batch_elems = static_cast<std::size_t>(b) *
        static_cast<std::size_t>(kAttnSeqLen) * static_cast<std::size_t>(4 * width);
    const auto* qkv_v = reinterpret_cast<const uint4*>(v.qkv4 + qkv_batch_elems);
    auto* dqkv_v = reinterpret_cast<uint4*>(v.d_qkv4 + qkv_batch_elems);
    const auto* do_v = reinterpret_cast<const uint4*>(v.d_out) +
        static_cast<std::size_t>(b) * static_cast<std::size_t>(kAttnSeqLen) *
            static_cast<std::size_t>(width_vec) +
        static_cast<std::size_t>(h_vec);

    auto* sq1_v = reinterpret_cast<uint4*>(smem.sq1);
    auto* sk_v = reinterpret_cast<uint4*>(smem.s1.sk);
    auto* sv_v = reinterpret_cast<uint4*>(smem.s2.sv);
    const int sub_group = tid >> 3;
    const int lane8 = tid & 7;

    for (int r = sub_group; r < kAttnSeqPad; r += 12) {
        const int dst_i = r * kAttnVecCols + swiz_d64(r, lane8);
        sq1_v[dst_i] = v8_load_and_norm_row_bwd_sub8(
            qkv_v,
            v.rstd_q1,
            smem.gamma[0],
            smem.rstd[0],
            bh,
            r,
            lane8,
            0,
            h_vec,
            row_stride_vec,
            rms_eps
        );
        sk_v[dst_i] = v8_load_and_norm_row_bwd_sub8(
            qkv_v,
            v.rstd_k,
            smem.gamma[2],
            smem.rstd[2],
            bh,
            r,
            lane8,
            2 * width_vec,
            h_vec,
            row_stride_vec,
            rms_eps
        );
        if (r < kAttnSeqLen) {
            const std::size_t row_off =
                static_cast<std::size_t>(r) * static_cast<std::size_t>(row_stride_vec);
            sv_v[dst_i] = qkv_v[row_off + static_cast<std::size_t>(3 * width_vec + h_vec + lane8)];
        } else {
            sv_v[dst_i] = zero4;
        }
    }
    __syncthreads();  // Barrier 1: sq1, s1.sk, s2.sv, mat_a.sb, meta ready

    const int q_base_r = warp * 16;
    const int r0 = q_base_r + g_row;
    const int r1 = r0 + 8;
    const std::size_t lse_base =
        static_cast<std::size_t>(bh) * static_cast<std::size_t>(kAttnSeqLen);
    const float lse1_0 =
        (r0 < kAttnSeqLen) ? (v.lse1[lse_base + static_cast<std::size_t>(r0)] * kAttnLog2e) : 0.0f;
    const float lse1_1 =
        (r1 < kAttnSeqLen) ? (v.lse1[lse_base + static_cast<std::size_t>(r1)] * kAttnLog2e) : 0.0f;
    const float lse2_0 =
        (r0 < kAttnSeqLen) ? (v.lse2[lse_base + static_cast<std::size_t>(r0)] * kAttnLog2e) : 0.0f;
    const float lse2_1 =
        (r1 < kAttnSeqLen) ? (v.lse2[lse_base + static_cast<std::size_t>(r1)] * kAttnLog2e) : 0.0f;

    // Phase 1: Recompute P1, compute shared dP_raw = dO @ V^T, dot1_raw, and dS1.
    float p_reg[kAttnNTiles][4];
    recompute_p_branch(
        smem.sq1,
        smem.s1.sk,
        smem.mat_a.sb,
        lse1_0,
        lse1_1,
        q_base_r,
        lane,
        r0,
        r1,
        g_col,
        p_reg
    );

    std::uint32_t fa[kAttnKSteps][4];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int vc = half * 4 + g_col;
        uint4 dv0 = (r0 < kAttnSeqLen)
            ? do_v
                  [static_cast<std::size_t>(r0) * static_cast<std::size_t>(width_vec) +
                   static_cast<std::size_t>(vc)]
            : zero4;
        uint4 dv1 = (r1 < kAttnSeqLen)
            ? do_v
                  [static_cast<std::size_t>(r1) * static_cast<std::size_t>(width_vec) +
                   static_cast<std::size_t>(vc)]
            : zero4;
        v8_transpose_4x4_u32_quad(g_col, dv0.x, dv0.y, dv0.z, dv0.w);
        v8_transpose_4x4_u32_quad(g_col, dv1.x, dv1.y, dv1.z, dv1.w);
        fa[half * 2 + 0][0] = dv0.x;
        fa[half * 2 + 0][1] = dv1.x;
        fa[half * 2 + 0][2] = dv0.y;
        fa[half * 2 + 0][3] = dv1.y;
        fa[half * 2 + 1][0] = dv0.z;
        fa[half * 2 + 1][1] = dv1.z;
        fa[half * 2 + 1][2] = dv0.w;
        fa[half * 2 + 1][3] = dv1.w;
    }

    float dp_raw[kAttnNTiles][4];
    float dot1_0 = 0.0f;
    float dot1_1 = 0.0f;
    const int k_ld_r_off = lane & 7;
    const int k_ld_c_off = (lane >> 3) & 1;
#pragma unroll
    for (int t = 0; t < kAttnNTiles; ++t) {
        dp_raw[t][0] = 0.0f;
        dp_raw[t][1] = 0.0f;
        dp_raw[t][2] = 0.0f;
        dp_raw[t][3] = 0.0f;
        const int vr = t * 8 + k_ld_r_off;
#pragma unroll
        for (int kk = 0; kk < kAttnKSteps; ++kk) {
            std::uint32_t b0 = 0U;
            std::uint32_t b1 = 0U;
            const int vc = kk * 2 + k_ld_c_off;
            v8_ldmatrix_x2(b0, b1, smem.s2.sv + vr * kAttnHeadDim + swiz_d64(vr, vc) * 8);
            v8_mma_m16n8k16_bf16(
                dp_raw[t][0],
                dp_raw[t][1],
                dp_raw[t][2],
                dp_raw[t][3],
                fa[kk][0],
                fa[kk][1],
                fa[kk][2],
                fa[kk][3],
                b0,
                b1
            );
        }
        dot1_0 = fmaf(p_reg[t][0], dp_raw[t][0], dot1_0);
        dot1_0 = fmaf(p_reg[t][1], dp_raw[t][1], dot1_0);
        dot1_1 = fmaf(p_reg[t][2], dp_raw[t][2], dot1_1);
        dot1_1 = fmaf(p_reg[t][3], dp_raw[t][3], dot1_1);
    }
    dot1_0 = v8_quad_sum_f32(dot1_0);
    dot1_1 = v8_quad_sum_f32(dot1_1);

    const float lam0 = smem.lam_g1[0][r0];
    const float g1_0 = smem.lam_g1[1][r0];
    const float lam1 = smem.lam_g1[0][r1];
    const float g1_1 = smem.lam_g1[1][r1];

    std::uint32_t p1a[kAttnPSteps][4];
    const int st_r = q_base_r + (lane & 15);
    const int st_t_off = lane >> 4;
#pragma unroll
    for (int kk = 0; kk < kAttnPSteps; ++kk) {
        const int t0 = kk * 2;
        const int t1 = kk * 2 + 1;
        const float ds00 = g1_0 * p_reg[t0][0] * (dp_raw[t0][0] - dot1_0);
        const float ds01 = g1_0 * p_reg[t0][1] * (dp_raw[t0][1] - dot1_0);
        const float ds02 = g1_1 * p_reg[t0][2] * (dp_raw[t0][2] - dot1_1);
        const float ds03 = g1_1 * p_reg[t0][3] * (dp_raw[t0][3] - dot1_1);
        v8_write_db_tile<
            false>(v.d_b_shared_f32, b_base, t0, r0, r1, g_col, ds00, ds01, ds02, ds03);
        p1a[kk][0] = v8_pack_bf16x2(p_reg[t0][0], p_reg[t0][1]);
        p1a[kk][1] = v8_pack_bf16x2(p_reg[t0][2], p_reg[t0][3]);
        const std::uint32_t d0 = v8_pack_bf16x2(ds00 * kAttnInvSqrtD, ds01 * kAttnInvSqrtD);
        const std::uint32_t d1 = v8_pack_bf16x2(ds02 * kAttnInvSqrtD, ds03 * kAttnInvSqrtD);
        std::uint32_t d2 = 0U;
        std::uint32_t d3 = 0U;
        if (t1 < kAttnNTiles) {
            const float ds10 = g1_0 * p_reg[t1][0] * (dp_raw[t1][0] - dot1_0);
            const float ds11 = g1_0 * p_reg[t1][1] * (dp_raw[t1][1] - dot1_0);
            const float ds12 = g1_1 * p_reg[t1][2] * (dp_raw[t1][2] - dot1_1);
            const float ds13 = g1_1 * p_reg[t1][3] * (dp_raw[t1][3] - dot1_1);
            v8_write_db_tile<
                false>(v.d_b_shared_f32, b_base, t1, r0, r1, g_col, ds10, ds11, ds12, ds13);
            p1a[kk][2] = v8_pack_bf16x2(p_reg[t1][0], p_reg[t1][1]);
            p1a[kk][3] = v8_pack_bf16x2(p_reg[t1][2], p_reg[t1][3]);
            d2 = v8_pack_bf16x2(ds10 * kAttnInvSqrtD, ds11 * kAttnInvSqrtD);
            d3 = v8_pack_bf16x2(ds12 * kAttnInvSqrtD, ds13 * kAttnInvSqrtD);
        } else {
            p1a[kk][2] = 0U;
            p1a[kk][3] = 0U;
        }
        const int st_t = kk * 2 + st_t_off;
        v8_stmatrix_x4(smem.sds1 + st_r * kAttnSeqPad + swiz_p48(st_r, st_t) * 8, d0, d1, d2, d3);
    }

    __syncthreads();  // Barrier 2: s2.sv dead; load Q2_norm into s2.sq2

    auto* sq2_v = reinterpret_cast<uint4*>(smem.s2.sq2);
    for (int r = sub_group; r < kAttnSeqPad; r += 12) {
        const int dst_i = r * kAttnVecCols + swiz_d64(r, lane8);
        sq2_v[dst_i] = v8_load_and_norm_row_bwd_sub8(
            qkv_v,
            v.rstd_q2,
            smem.gamma[1],
            smem.rstd[1],
            bh,
            r,
            lane8,
            width_vec,
            h_vec,
            row_stride_vec,
            rms_eps
        );
    }
    __syncthreads();  // Barrier 3: s2.sq2 ready

    // Phase 2: Recompute P2, dot2_raw, d_lam_g1_24, dS2, dB_shared += dS2, and P_eff.
    recompute_p_branch(
        smem.s2.sq2,
        smem.s1.sk,
        smem.mat_a.sb,
        lse2_0,
        lse2_1,
        q_base_r,
        lane,
        r0,
        r1,
        g_col,
        p_reg
    );

    float dot2_0 = 0.0f;
    float dot2_1 = 0.0f;
#pragma unroll
    for (int t = 0; t < kAttnNTiles; ++t) {
        dot2_0 = fmaf(p_reg[t][0], dp_raw[t][0], dot2_0);
        dot2_0 = fmaf(p_reg[t][1], dp_raw[t][1], dot2_0);
        dot2_1 = fmaf(p_reg[t][2], dp_raw[t][2], dot2_1);
        dot2_1 = fmaf(p_reg[t][3], dp_raw[t][3], dot2_1);
    }
    dot2_0 = v8_quad_sum_f32(dot2_0);
    dot2_1 = v8_quad_sum_f32(dot2_1);

    if (g_col == 0 && v.d_lam_g1_24 != nullptr) {
        auto write_lam_g1 = [&](int r, float lam, float g1, float d1, float d2) {
            if (r >= kAttnSeqLen) {
                return;
            }
            const std::size_t tok = static_cast<std::size_t>(b * kAttnSeqLen + r) *
                static_cast<std::size_t>(2 * kv_heads);
            v.d_lam_g1_24[tok + static_cast<std::size_t>(h)] =
                __float2bfloat16_rn((-g1 * d2) * lam * (1.0f - lam));
            v.d_lam_g1_24[tok + static_cast<std::size_t>(kv_heads + h)] =
                __float2bfloat16_rn((d1 - lam * d2) * g1 * (1.0f - g1));
        };
        write_lam_g1(r0, lam0, g1_0, dot1_0, dot2_0);
        write_lam_g1(r1, lam1, g1_1, dot1_1, dot2_1);
    }

    std::uint32_t ds2a[kAttnPSteps][4];
    std::uint32_t peffa[kAttnPSteps][4];
#pragma unroll
    for (int kk = 0; kk < kAttnPSteps; ++kk) {
        const int t0 = kk * 2;
        const int t1 = kk * 2 + 1;
        const float ds00 = (-g1_0 * lam0) * p_reg[t0][0] * (dp_raw[t0][0] - dot2_0);
        const float ds01 = (-g1_0 * lam0) * p_reg[t0][1] * (dp_raw[t0][1] - dot2_0);
        const float ds02 = (-g1_1 * lam1) * p_reg[t0][2] * (dp_raw[t0][2] - dot2_1);
        const float ds03 = (-g1_1 * lam1) * p_reg[t0][3] * (dp_raw[t0][3] - dot2_1);
        v8_write_db_tile<true>(v.d_b_shared_f32, b_base, t0, r0, r1, g_col, ds00, ds01, ds02, ds03);
        const float2 p1_0 = v8_unpack_bf16x2(p1a[kk][0]);
        const float2 p1_1 = v8_unpack_bf16x2(p1a[kk][1]);
        peffa[kk][0] = v8_pack_bf16x2(
            g1_0 * (p1_0.x - lam0 * p_reg[t0][0]),
            g1_0 * (p1_0.y - lam0 * p_reg[t0][1])
        );
        peffa[kk][1] = v8_pack_bf16x2(
            g1_1 * (p1_1.x - lam1 * p_reg[t0][2]),
            g1_1 * (p1_1.y - lam1 * p_reg[t0][3])
        );
        ds2a[kk][0] = v8_pack_bf16x2(ds00 * kAttnInvSqrtD, ds01 * kAttnInvSqrtD);
        ds2a[kk][1] = v8_pack_bf16x2(ds02 * kAttnInvSqrtD, ds03 * kAttnInvSqrtD);

        if (t1 < kAttnNTiles) {
            const float ds10 = (-g1_0 * lam0) * p_reg[t1][0] * (dp_raw[t1][0] - dot2_0);
            const float ds11 = (-g1_0 * lam0) * p_reg[t1][1] * (dp_raw[t1][1] - dot2_0);
            const float ds12 = (-g1_1 * lam1) * p_reg[t1][2] * (dp_raw[t1][2] - dot2_1);
            const float ds13 = (-g1_1 * lam1) * p_reg[t1][3] * (dp_raw[t1][3] - dot2_1);
            v8_write_db_tile<
                true>(v.d_b_shared_f32, b_base, t1, r0, r1, g_col, ds10, ds11, ds12, ds13);
            const float2 p1_2 = v8_unpack_bf16x2(p1a[kk][2]);
            const float2 p1_3 = v8_unpack_bf16x2(p1a[kk][3]);
            peffa[kk][2] = v8_pack_bf16x2(
                g1_0 * (p1_2.x - lam0 * p_reg[t1][0]),
                g1_0 * (p1_2.y - lam0 * p_reg[t1][1])
            );
            peffa[kk][3] = v8_pack_bf16x2(
                g1_1 * (p1_3.x - lam1 * p_reg[t1][2]),
                g1_1 * (p1_3.y - lam1 * p_reg[t1][3])
            );
            ds2a[kk][2] = v8_pack_bf16x2(ds10 * kAttnInvSqrtD, ds11 * kAttnInvSqrtD);
            ds2a[kk][3] = v8_pack_bf16x2(ds12 * kAttnInvSqrtD, ds13 * kAttnInvSqrtD);
        } else {
            peffa[kk][2] = 0U;
            peffa[kk][3] = 0U;
            ds2a[kk][2] = 0U;
            ds2a[kk][3] = 0U;
        }
    }

    __syncthreads();  // Barrier 4: mat_a.sb dead; stage P_eff into mat_a.speff

#pragma unroll
    for (int kk = 0; kk < kAttnPSteps; ++kk) {
        const int st_t = kk * 2 + st_t_off;
        v8_stmatrix_x4(
            smem.mat_a.speff + st_r * kAttnSeqPad + swiz_p48(st_r, st_t) * 8,
            peffa[kk][0],
            peffa[kk][1],
            peffa[kk][2],
            peffa[kk][3]
        );
    }

    const int ld_row = lane & 15;
    float acc[kAttnOTiles][4];

    // Phase 2b: dQ1_norm = dS1 @ K_norm (reload dS1 from sds1) -> QK-RMSNorm bwd -> STG.128.
    {
        std::uint32_t ds1_cur[kAttnPSteps][4];
#pragma unroll
        for (int kk = 0; kk < kAttnPSteps; ++kk) {
            const int st_t = kk * 2 + st_t_off;
            v8_ldmatrix_x4(
                ds1_cur[kk][0],
                ds1_cur[kk][1],
                ds1_cur[kk][2],
                ds1_cur[kk][3],
                smem.sds1 + st_r * kAttnSeqPad + swiz_p48(st_r, st_t) * 8
            );
        }
        zero_acc_8x4(acc);
        v8_mma_p_times_mat_accum(acc, ds1_cur, smem.s1.sk, ld_row);
        v8_apply_qk_rmsnorm_bwd_and_store_quad(
            acc,
            qkv_v,
            dqkv_v,
            smem.gamma[0],
            smem.dgamma[0],
            smem.rstd[0],
            0,
            h_vec,
            row_stride_vec,
            r0,
            r1,
            g_row,
            g_col,
            v.d_gamma_q1_f32 != nullptr
        );
    }

    // Phase 2c: dQ2_norm = dS2 @ K_norm -> QK-RMSNorm bwd -> STG.128.
    zero_acc_8x4(acc);
    v8_mma_p_times_mat_accum(acc, ds2a, smem.s1.sk, ld_row);
    v8_apply_qk_rmsnorm_bwd_and_store_quad(
        acc,
        qkv_v,
        dqkv_v,
        smem.gamma[1],
        smem.dgamma[1],
        smem.rstd[1],
        width_vec,
        h_vec,
        row_stride_vec,
        r0,
        r1,
        g_row,
        g_col,
        v.d_gamma_q2_f32 != nullptr
    );

    __syncthreads();  // Barrier 5: s1.sk dead, mat_a.speff ready

    // Phase 3: Load dO into s1.sdo and compute single fused dV = P_eff^T @ dO.
    auto* sdo_v = reinterpret_cast<uint4*>(smem.s1.sdo);
    for (int i = tid; i < kAttnSeqPad * kAttnVecCols; i += kBwdThreads) {
        const int r = i / kAttnVecCols;
        const int c = i & (kAttnVecCols - 1);
        sdo_v[r * kAttnVecCols + swiz_d64(r, c)] = (r < kAttnSeqLen)
            ? do_v
                  [static_cast<std::size_t>(r) * static_cast<std::size_t>(width_vec) +
                   static_cast<std::size_t>(c)]
            : zero4;
    }
    __syncthreads();  // Barrier 6: s1.sdo ready

    const int tr_r = ((lane & 16) >> 1) + (lane & 7);
    const int tr_t = warp * 2 + ((lane & 8) >> 3);
    {
        std::uint32_t pt[kAttnPSteps][4];
        v8_load_p48_trans(pt, smem.mat_a.speff, tr_r, tr_t);
        zero_acc_8x4(acc);
        v8_mma_p_times_mat_accum(acc, pt, smem.s1.sdo, ld_row);
        v8_store_dv_quad(acc, dqkv_v, 3 * width_vec, h_vec, row_stride_vec, r0, r1, g_col);
    }

    __syncthreads();  // Barrier 7: mat_a.speff dead; stage dS2 into mat_a.sds2

#pragma unroll
    for (int kk = 0; kk < kAttnPSteps; ++kk) {
        const int st_t = kk * 2 + st_t_off;
        v8_stmatrix_x4(
            smem.mat_a.sds2 + st_r * kAttnSeqPad + swiz_p48(st_r, st_t) * 8,
            ds2a[kk][0],
            ds2a[kk][1],
            ds2a[kk][2],
            ds2a[kk][3]
        );
    }
    __syncthreads();  // Barrier 8: mat_a.sds2 ready

    // Phase 4: dK_norm = dS1^T @ Q1_norm + dS2^T @ Q2_norm -> QK-RMSNorm bwd -> STG.128.
    {
        std::uint32_t ds_t[kAttnPSteps][4];
        zero_acc_8x4(acc);
        v8_load_p48_trans(ds_t, smem.sds1, tr_r, tr_t);
        v8_mma_p_times_mat_accum(acc, ds_t, smem.sq1, ld_row);
        v8_load_p48_trans(ds_t, smem.mat_a.sds2, tr_r, tr_t);
        v8_mma_p_times_mat_accum(acc, ds_t, smem.s2.sq2, ld_row);
        v8_apply_qk_rmsnorm_bwd_and_store_quad(
            acc,
            qkv_v,
            dqkv_v,
            smem.gamma[2],
            smem.dgamma[2],
            smem.rstd[2],
            2 * width_vec,
            h_vec,
            row_stride_vec,
            r0,
            r1,
            g_row,
            g_col,
            v.d_gamma_k_f32 != nullptr
        );
    }

    __syncthreads();  // Barrier 9: flush smem.dgamma[0..2] via vectorized v2 add

    if (tid < kAttnHeadDim / 2) {
        const int d0 = tid * 2;
        const std::size_t g_off = static_cast<std::size_t>(h * kAttnHeadDim + d0);
        if (v.d_gamma_q1_f32 != nullptr) {
            v8_red_global_add_v2_f32(
                v.d_gamma_q1_f32 + g_off,
                smem.dgamma[0][d0],
                smem.dgamma[0][d0 + 1]
            );
        }
        if (v.d_gamma_q2_f32 != nullptr) {
            v8_red_global_add_v2_f32(
                v.d_gamma_q2_f32 + g_off,
                smem.dgamma[1][d0],
                smem.dgamma[1][d0 + 1]
            );
        }
        if (v.d_gamma_k_f32 != nullptr) {
            v8_red_global_add_v2_f32(
                v.d_gamma_k_f32 + g_off,
                smem.dgamma[2][d0],
                smem.dgamma[2][d0 + 1]
            );
        }
    }

    v8_pdl_launch_dependents();
}

}  // namespace

void launch_v8_graph_smoldiff_g1_bwd(
    const SmolDiffConfig& cfg,
    const SmolDiffBwdViews& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0 || cfg.kv_heads <= 0 || v.qkv4 == nullptr || v.d_out == nullptr ||
        v.lse1 == nullptr || v.lse2 == nullptr || v.d_qkv4 == nullptr) {
        return;
    }
    if (cfg.seq_len != kV8SeqLen || cfg.head_dim != kV8HeadDim) {
        throw std::invalid_argument(
            "v8_graph_smoldiff_g1_bwd requires seq_len=39, head_dim=64 (got S=" +
            std::to_string(cfg.seq_len) + ", D=" + std::to_string(cfg.head_dim) + ")"
        );
    }
    const unsigned int grid = static_cast<unsigned int>(cfg.batch * cfg.kv_heads);
    v8_graph_smoldiff_g1_bwd_kernel<<<grid, kBwdThreads, 0, stream>>>(v, cfg.kv_heads, cfg.rms_eps);
}

}  // namespace hydra3::kernels::v8
