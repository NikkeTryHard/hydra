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

constexpr int kFwdThreads = kAttnWarps * 32;  // 96 threads (3 warps, M_pad = 48)

__device__ __forceinline__ float sum_sq_bf16x8(uint4 v) {
    const float2 f0 = v8_unpack_bf16x2(v.x);
    const float2 f1 = v8_unpack_bf16x2(v.y);
    const float2 f2 = v8_unpack_bf16x2(v.z);
    const float2 f3 = v8_unpack_bf16x2(v.w);
    return f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y + f2.x * f2.x + f2.y * f2.y +
        f3.x * f3.x + f3.y * f3.y;
}

__device__ __forceinline__ uint4 scale_bf16x8_with_gamma(uint4 v, uint4 g, float rstd) {
    const float2 f0 = v8_unpack_bf16x2(v.x);
    const float2 f1 = v8_unpack_bf16x2(v.y);
    const float2 f2 = v8_unpack_bf16x2(v.z);
    const float2 f3 = v8_unpack_bf16x2(v.w);
    const float2 g0 = v8_unpack_bf16x2(g.x);
    const float2 g1 = v8_unpack_bf16x2(g.y);
    const float2 g2 = v8_unpack_bf16x2(g.z);
    const float2 g3 = v8_unpack_bf16x2(g.w);
    return make_uint4(
        v8_pack_bf16x2(f0.x * rstd * g0.x, f0.y * rstd * g0.y),
        v8_pack_bf16x2(f1.x * rstd * g1.x, f1.y * rstd * g1.y),
        v8_pack_bf16x2(f2.x * rstd * g2.x, f2.y * rstd * g2.y),
        v8_pack_bf16x2(f3.x * rstd * g3.x, f3.y * rstd * g3.y)
    );
}

// Loads 16 query rows for this warp, applies inline QK-RMSNorm in registers via
// 2 quad XOR shuffles, saves optional rstd, and transposes into m16n8k16 A-frags.
__device__ __forceinline__ void load_and_norm_q_quad(
    const uint4* __restrict__ qkv_v,
    const __nv_bfloat16* __restrict__ s_gamma,
    float* __restrict__ rstd_out,
    int bh,
    int r0,
    int r1,
    int g_col,
    int comp_vec_off,
    int h_vec,
    int row_stride_vec,
    float rms_eps,
    std::uint32_t qa[kAttnKSteps][4]
) {
    const uint4 zero4 = make_uint4(0U, 0U, 0U, 0U);
    const int vc_lo = comp_vec_off + h_vec + g_col;
    const int vc_hi = comp_vec_off + h_vec + 4 + g_col;

    uint4 qv0_lo = zero4;
    uint4 qv0_hi = zero4;
    if (r0 < kAttnSeqLen) {
        const std::size_t row_off =
            static_cast<std::size_t>(r0) * static_cast<std::size_t>(row_stride_vec);
        qv0_lo = qkv_v[row_off + static_cast<std::size_t>(vc_lo)];
        qv0_hi = qkv_v[row_off + static_cast<std::size_t>(vc_hi)];
    }

    uint4 qv1_lo = zero4;
    uint4 qv1_hi = zero4;
    if (r1 < kAttnSeqLen) {
        const std::size_t row_off =
            static_cast<std::size_t>(r1) * static_cast<std::size_t>(row_stride_vec);
        qv1_lo = qkv_v[row_off + static_cast<std::size_t>(vc_lo)];
        qv1_hi = qkv_v[row_off + static_cast<std::size_t>(vc_hi)];
    }

    const float sq0 = v8_quad_sum_f32(sum_sq_bf16x8(qv0_lo) + sum_sq_bf16x8(qv0_hi));
    const float sq1 = v8_quad_sum_f32(sum_sq_bf16x8(qv1_lo) + sum_sq_bf16x8(qv1_hi));
    const float rstd0 = (r0 < kAttnSeqLen)
        ? rsqrtf(sq0 * (1.0f / static_cast<float>(kAttnHeadDim)) + rms_eps)
        : 0.0f;
    const float rstd1 = (r1 < kAttnSeqLen)
        ? rsqrtf(sq1 * (1.0f / static_cast<float>(kAttnHeadDim)) + rms_eps)
        : 0.0f;

    if (g_col == 0 && rstd_out != nullptr) {
        const std::size_t rstd_base =
            static_cast<std::size_t>(bh) * static_cast<std::size_t>(kAttnSeqLen);
        if (r0 < kAttnSeqLen) {
            rstd_out[rstd_base + static_cast<std::size_t>(r0)] = rstd0;
        }
        if (r1 < kAttnSeqLen) {
            rstd_out[rstd_base + static_cast<std::size_t>(r1)] = rstd1;
        }
    }

    const auto* g_v = reinterpret_cast<const uint4*>(s_gamma);
    const uint4 g_lo = g_v[g_col];
    const uint4 g_hi = g_v[4 + g_col];

    qv0_lo = (r0 < kAttnSeqLen) ? scale_bf16x8_with_gamma(qv0_lo, g_lo, rstd0) : zero4;
    qv0_hi = (r0 < kAttnSeqLen) ? scale_bf16x8_with_gamma(qv0_hi, g_hi, rstd0) : zero4;
    qv1_lo = (r1 < kAttnSeqLen) ? scale_bf16x8_with_gamma(qv1_lo, g_lo, rstd1) : zero4;
    qv1_hi = (r1 < kAttnSeqLen) ? scale_bf16x8_with_gamma(qv1_hi, g_hi, rstd1) : zero4;

    v8_transpose_4x4_u32_quad(g_col, qv0_lo.x, qv0_lo.y, qv0_lo.z, qv0_lo.w);
    v8_transpose_4x4_u32_quad(g_col, qv1_lo.x, qv1_lo.y, qv1_lo.z, qv1_lo.w);
    v8_transpose_4x4_u32_quad(g_col, qv0_hi.x, qv0_hi.y, qv0_hi.z, qv0_hi.w);
    v8_transpose_4x4_u32_quad(g_col, qv1_hi.x, qv1_hi.y, qv1_hi.z, qv1_hi.w);

    qa[0][0] = qv0_lo.x;
    qa[0][1] = qv1_lo.x;
    qa[0][2] = qv0_lo.y;
    qa[0][3] = qv1_lo.y;
    qa[1][0] = qv0_lo.z;
    qa[1][1] = qv1_lo.z;
    qa[1][2] = qv0_lo.w;
    qa[1][3] = qv1_lo.w;
    qa[2][0] = qv0_hi.x;
    qa[2][1] = qv1_hi.x;
    qa[2][2] = qv0_hi.y;
    qa[2][3] = qv1_hi.y;
    qa[3][0] = qv0_hi.z;
    qa[3][1] = qv1_hi.z;
    qa[3][2] = qv0_hi.w;
    qa[3][3] = qv1_hi.w;
}

// Computes S = Q_norm @ K_norm^T, tracks pre-bias S_max_qk (#442/#466 H1), adds
// B_shared, computes in-register quad softmax, and optionally saves LSE.
__device__ __forceinline__ void compute_qk_softmax_branch(
    const std::uint32_t qa[kAttnKSteps][4],
    const __nv_bfloat16* __restrict__ sk,
    const __nv_bfloat16* __restrict__ sb,
    float* __restrict__ lse_out,
    int bh,
    int lane,
    int r0,
    int r1,
    int g_col,
    bool track_s_max_qk,
    float& s_max_qk,
    float p_out[kAttnNTiles][4]
) {
    const int k_ld_r_off = lane & 7;
    const int k_ld_c_off = (lane >> 3) & 1;

    float mx0 = -INFINITY;
    float mx1 = -INFINITY;
#pragma unroll
    for (int t = 0; t < kAttnNTiles; ++t) {
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;
        float acc3 = 0.0f;
        const int kr = t * 8 + k_ld_r_off;
#pragma unroll
        for (int kk = 0; kk < kAttnKSteps; ++kk) {
            std::uint32_t b0 = 0U;
            std::uint32_t b1 = 0U;
            const int kc = kk * 2 + k_ld_c_off;
            v8_ldmatrix_x2(b0, b1, sk + kr * kAttnHeadDim + swiz_d64(kr, kc) * 8);
            v8_mma_m16n8k16_bf16(
                acc0,
                acc1,
                acc2,
                acc3,
                qa[kk][0],
                qa[kk][1],
                qa[kk][2],
                qa[kk][3],
                b0,
                b1
            );
        }

        const int col0 = t * 8 + g_col * 2;
        const int col1 = col0 + 1;
        const float raw0 = acc0 * kAttnInvSqrtD;
        const float raw1 = acc1 * kAttnInvSqrtD;
        const float raw2 = acc2 * kAttnInvSqrtD;
        const float raw3 = acc3 * kAttnInvSqrtD;

        if (track_s_max_qk) {
            if (r0 < kAttnSeqLen && col0 < kAttnSeqLen) {
                s_max_qk = fmaxf(s_max_qk, raw0);
            }
            if (r0 < kAttnSeqLen && col1 < kAttnSeqLen) {
                s_max_qk = fmaxf(s_max_qk, raw1);
            }
            if (r1 < kAttnSeqLen && col0 < kAttnSeqLen) {
                s_max_qk = fmaxf(s_max_qk, raw2);
            }
            if (r1 < kAttnSeqLen && col1 < kAttnSeqLen) {
                s_max_qk = fmaxf(s_max_qk, raw3);
            }
        }

        const float b0_val = (r0 < kAttnSeqLen && col0 < kAttnSeqLen)
            ? __bfloat162float(sb[r0 * kAttnSeqPad + col0])
            : 0.0f;
        const float b1_val = (r0 < kAttnSeqLen && col1 < kAttnSeqLen)
            ? __bfloat162float(sb[r0 * kAttnSeqPad + col1])
            : 0.0f;
        const float b2_val = (r1 < kAttnSeqLen && col0 < kAttnSeqLen)
            ? __bfloat162float(sb[r1 * kAttnSeqPad + col0])
            : 0.0f;
        const float b3_val = (r1 < kAttnSeqLen && col1 < kAttnSeqLen)
            ? __bfloat162float(sb[r1 * kAttnSeqPad + col1])
            : 0.0f;

        p_out[t][0] = (col0 < kAttnSeqLen) ? ((raw0 + b0_val) * kAttnLog2e) : -INFINITY;
        p_out[t][1] = (col1 < kAttnSeqLen) ? ((raw1 + b1_val) * kAttnLog2e) : -INFINITY;
        p_out[t][2] = (col0 < kAttnSeqLen) ? ((raw2 + b2_val) * kAttnLog2e) : -INFINITY;
        p_out[t][3] = (col1 < kAttnSeqLen) ? ((raw3 + b3_val) * kAttnLog2e) : -INFINITY;

        mx0 = fmaxf(mx0, fmaxf(p_out[t][0], p_out[t][1]));
        mx1 = fmaxf(mx1, fmaxf(p_out[t][2], p_out[t][3]));
    }

    mx0 = v8_quad_max_f32(mx0);
    mx1 = v8_quad_max_f32(mx1);

    float sum0 = 0.0f;
    float sum1 = 0.0f;
#pragma unroll
    for (int t = 0; t < kAttnNTiles; ++t) {
        const int col0 = t * 8 + g_col * 2;
        const int col1 = col0 + 1;
        p_out[t][0] = (col0 < kAttnSeqLen) ? v8_fast_exp2f(p_out[t][0] - mx0) : 0.0f;
        p_out[t][1] = (col1 < kAttnSeqLen) ? v8_fast_exp2f(p_out[t][1] - mx0) : 0.0f;
        p_out[t][2] = (col0 < kAttnSeqLen) ? v8_fast_exp2f(p_out[t][2] - mx1) : 0.0f;
        p_out[t][3] = (col1 < kAttnSeqLen) ? v8_fast_exp2f(p_out[t][3] - mx1) : 0.0f;
        sum0 += p_out[t][0] + p_out[t][1];
        sum1 += p_out[t][2] + p_out[t][3];
    }

    sum0 = v8_quad_sum_f32(sum0);
    sum1 = v8_quad_sum_f32(sum1);

    if (lse_out != nullptr && g_col == 0) {
        const std::size_t lse_base =
            static_cast<std::size_t>(bh) * static_cast<std::size_t>(kAttnSeqLen);
        if (r0 < kAttnSeqLen) {
            lse_out[lse_base + static_cast<std::size_t>(r0)] = (mx0 + __log2f(sum0)) * kAttnLn2;
        }
        if (r1 < kAttnSeqLen) {
            lse_out[lse_base + static_cast<std::size_t>(r1)] = (mx1 + __log2f(sum1)) * kAttnLn2;
        }
    }

    const float inv0 = __frcp_rn(sum0);
    const float inv1 = __frcp_rn(sum1);
#pragma unroll
    for (int t = 0; t < kAttnNTiles; ++t) {
        p_out[t][0] *= inv0;
        p_out[t][1] *= inv0;
        p_out[t][2] *= inv1;
        p_out[t][3] *= inv1;
    }
}

// Unified dual-arch portable Graph-SmolDiff-G1 forward kernel (sm_90a + sm_120a).
// Uses mma.sync.m16n8k16 + ldmatrix (3 warps = 96 thr, M_pad = 48):
//   - Fuses QK-RMSNorm on Q1, Q2, K (saving rstd for division-free backward)
//   - Fuses shared B_shared = B_smol + B_graph across Q1/Q2 (phase-locked)
//   - Combines P_eff = sigmoid(g1) * (P1 - sigmoid(lam) * P2) in registers -> 1 P@V GEMM
//   - Tracks pre-bias S_max_qk[h] with fmaxf(0, s_max_qk) clamp (#442/#466 H1)
// Exact SMEM: 17,664 B (17.25 KiB -> 6 CTAs/SM sm_90a, 5 CTAs/SM sm_120a), STACK: 0.
__global__ void __launch_bounds__(kFwdThreads, 5) v8_graph_smoldiff_g1_fwd_kernel(
    SmolDiffFwdViews v,
    int kv_heads,
    float rms_eps,
    bool track_s_max_qk
) {
    struct alignas(128) SmolDiffFwdSmem {
        __nv_bfloat16 sk[kAttnSeqPad * kAttnHeadDim];  // 6,144 B (also out staging)
        __nv_bfloat16 sv[kAttnSeqPad * kAttnHeadDim];  // 6,144 B
        __nv_bfloat16 sb[kAttnSeqPad * kAttnSeqPad];  // 4,608 B
        __nv_bfloat16 s_gamma[3][kAttnHeadDim];  //   384 B (0:Q1, 1:Q2, 2:K)
        float s_lam_g1[2][kAttnSeqPad];  //   384 B (0:sig(lam), 1:sig(g1))
    };

    static_assert(sizeof(SmolDiffFwdSmem) == 17664U, "fwd SMEM must stay exact 17,664 B");

    __shared__ SmolDiffFwdSmem smem;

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

    // 1. Load QK-RMSNorm gammas [H_kv, 64] and sigmoid(lam/g1) [B*39, 2*H_kv].
    if (tid < kAttnHeadDim) {
        const std::size_t g_idx = static_cast<std::size_t>(h * kAttnHeadDim + tid);
        const __nv_bfloat16 one_bf16 = __float2bfloat16_rn(1.0f);
        smem.s_gamma[0][tid] = (v.gamma_q1 != nullptr) ? v.gamma_q1[g_idx] : one_bf16;
        smem.s_gamma[1][tid] = (v.gamma_q2 != nullptr) ? v.gamma_q2[g_idx] : one_bf16;
        smem.s_gamma[2][tid] = (v.gamma_k != nullptr) ? v.gamma_k[g_idx] : one_bf16;
    }
    if (tid < kAttnSeqPad) {
        if (tid < kAttnSeqLen && v.lam_g1_24 != nullptr) {
            const std::size_t tok = static_cast<std::size_t>(b * kAttnSeqLen + tid) *
                static_cast<std::size_t>(2 * kv_heads);
            const float lam_logit =
                __bfloat162float(v.lam_g1_24[tok + static_cast<std::size_t>(h)]);
            const float g1_logit =
                __bfloat162float(v.lam_g1_24[tok + static_cast<std::size_t>(kv_heads + h)]);
            smem.s_lam_g1[0][tid] = v8_sigmoid_f32(lam_logit);
            smem.s_lam_g1[1][tid] = v8_sigmoid_f32(g1_logit);
        } else {
            smem.s_lam_g1[0][tid] = (tid < kAttnSeqLen) ? 0.5f : 0.0f;
            smem.s_lam_g1[1][tid] = (tid < kAttnSeqLen) ? 1.0f : 0.0f;
        }
    }

    // 2. Cooperatively load B_shared [B, H_kv, 39, 39] into sb[48*48].
    const std::size_t b_base =
        static_cast<std::size_t>(bh) * static_cast<std::size_t>(kAttnSeqLen * kAttnSeqLen);
    const __nv_bfloat16 zero_bf16 = __float2bfloat16_rn(0.0f);
    for (int idx = tid; idx < kAttnSeqPad * kAttnSeqPad; idx += kFwdThreads) {
        const int r = idx / kAttnSeqPad;
        const int c = idx - r * kAttnSeqPad;
        if (r < kAttnSeqLen && c < kAttnSeqLen && v.b_shared != nullptr) {
            smem.sb[idx] = v.b_shared[b_base + static_cast<std::size_t>(r * kAttnSeqLen + c)];
        } else {
            smem.sb[idx] = zero_bf16;
        }
    }
    __syncthreads();

    // 3. Load + QK-RMSNorm K into sk and load V into sv (8-lane sub-group/row).
    const std::size_t qkv_batch_elems = static_cast<std::size_t>(b) *
        static_cast<std::size_t>(kAttnSeqLen) * static_cast<std::size_t>(4 * width);
    const auto* qkv_v = reinterpret_cast<const uint4*>(v.qkv4 + qkv_batch_elems);
    auto* sk_v = reinterpret_cast<uint4*>(smem.sk);
    auto* sv_v = reinterpret_cast<uint4*>(smem.sv);

    const int sub_group = tid >> 3;  // 0..11
    const int lane8 = tid & 7;  // 0..7
    const std::size_t rstd_base =
        static_cast<std::size_t>(bh) * static_cast<std::size_t>(kAttnSeqLen);
    for (int r = sub_group; r < kAttnSeqPad; r += 12) {
        const int dst_i = r * kAttnVecCols + swiz_d64(r, lane8);
        if (r < kAttnSeqLen) {
            const std::size_t row_off =
                static_cast<std::size_t>(r) * static_cast<std::size_t>(row_stride_vec);
            const uint4 k_raw =
                qkv_v[row_off + static_cast<std::size_t>(2 * width_vec + h_vec + lane8)];
            const uint4 v_raw =
                qkv_v[row_off + static_cast<std::size_t>(3 * width_vec + h_vec + lane8)];
            float* rstd_ptr = (v.rstd_k_out != nullptr)
                ? &v.rstd_k_out[rstd_base + static_cast<std::size_t>(r)]
                : nullptr;
            uint4 k_norm = zero4;
            v8_norm_row_d64_sub8(k_raw, smem.s_gamma[2], lane8, rms_eps, rstd_ptr, k_norm);
            sk_v[dst_i] = k_norm;
            sv_v[dst_i] = v_raw;
        } else {
            sk_v[dst_i] = zero4;
            sv_v[dst_i] = zero4;
        }
    }
    __syncthreads();

    // 4. Branch 1: Q1_norm -> S1 = Q1_norm @ K_norm^T + B_shared -> P1.
    const int q_base_r = warp * 16;
    const int r0 = q_base_r + g_row;
    const int r1 = r0 + 8;

    std::uint32_t qa[kAttnKSteps][4];
    load_and_norm_q_quad(
        qkv_v,
        smem.s_gamma[0],
        v.rstd_q1_out,
        bh,
        r0,
        r1,
        g_col,
        0,
        h_vec,
        row_stride_vec,
        rms_eps,
        qa
    );

    float s_max_qk = 0.0f;
    float p1[kAttnNTiles][4];
    compute_qk_softmax_branch(
        qa,
        smem.sk,
        smem.sb,
        v.lse1_out,
        bh,
        lane,
        r0,
        r1,
        g_col,
        track_s_max_qk,
        s_max_qk,
        p1
    );

    // 5. Branch 2: Q2_norm (reusing qa regs) -> S2 = Q2_norm @ K_norm^T + B_shared -> P2.
    load_and_norm_q_quad(
        qkv_v,
        smem.s_gamma[1],
        v.rstd_q2_out,
        bh,
        r0,
        r1,
        g_col,
        width_vec,
        h_vec,
        row_stride_vec,
        rms_eps,
        qa
    );

    float p2[kAttnNTiles][4];
    compute_qk_softmax_branch(
        qa,
        smem.sk,
        smem.sb,
        v.lse2_out,
        bh,
        lane,
        r0,
        r1,
        g_col,
        track_s_max_qk,
        s_max_qk,
        p2
    );

    if (track_s_max_qk && v.d_s_max_qk_out != nullptr) {
        s_max_qk = v8_warp_max_f32(s_max_qk);
        if (lane == 0) {
            v8_atomic_max_nonneg_f32(&v.d_s_max_qk_out[h], s_max_qk);
        }
    }

    // 6. Fuse P_eff = g1 * (P1 - lam * P2) into m16n8k16 A-fragments (1 P@V GEMM!).
    const float lam0 = smem.s_lam_g1[0][r0];
    const float g1_0 = smem.s_lam_g1[1][r0];
    const float lam1 = smem.s_lam_g1[0][r1];
    const float g1_1 = smem.s_lam_g1[1][r1];

    std::uint32_t pa[kAttnPSteps][4];
#pragma unroll
    for (int kk = 0; kk < kAttnPSteps; ++kk) {
        const int t0 = kk * 2;
        const int t1 = kk * 2 + 1;
        pa[kk][0] = v8_pack_bf16x2(
            g1_0 * (p1[t0][0] - lam0 * p2[t0][0]),
            g1_0 * (p1[t0][1] - lam0 * p2[t0][1])
        );
        pa[kk][1] = v8_pack_bf16x2(
            g1_1 * (p1[t0][2] - lam1 * p2[t0][2]),
            g1_1 * (p1[t0][3] - lam1 * p2[t0][3])
        );
        if (t1 < kAttnNTiles) {
            pa[kk][2] = v8_pack_bf16x2(
                g1_0 * (p1[t1][0] - lam0 * p2[t1][0]),
                g1_0 * (p1[t1][1] - lam0 * p2[t1][1])
            );
            pa[kk][3] = v8_pack_bf16x2(
                g1_1 * (p1[t1][2] - lam1 * p2[t1][2]),
                g1_1 * (p1[t1][3] - lam1 * p2[t1][3])
            );
        } else {
            pa[kk][2] = 0U;
            pa[kk][3] = 0U;
        }
    }

    // All warps finished reading sk; reuse sk as warp-private output staging.
    __syncthreads();

    // 7. Compute O = P_eff @ V -> stage into dead sk -> coalesced uint4 STG.128.
    const int ld_row = lane & 15;
#pragma unroll
    for (int tj = 0; tj < kAttnOTiles; ++tj) {
        float o0 = 0.0f;
        float o1 = 0.0f;
        float o2 = 0.0f;
        float o3 = 0.0f;
#pragma unroll
        for (int kk = 0; kk < kAttnPSteps; ++kk) {
            std::uint32_t b0 = 0U;
            std::uint32_t b1 = 0U;
            const int vr = kk * 16 + ld_row;
            v8_ldmatrix_x2_trans(b0, b1, smem.sv + vr * kAttnHeadDim + swiz_d64(vr, tj) * 8);
            v8_mma_m16n8k16_bf16(
                o0,
                o1,
                o2,
                o3,
                pa[kk][0],
                pa[kk][1],
                pa[kk][2],
                pa[kk][3],
                b0,
                b1
            );
        }
        *reinterpret_cast<std::uint32_t*>(
            smem.sk + r0 * kAttnHeadDim + swiz_d64(r0, tj) * 8 + g_col * 2
        ) = v8_pack_bf16x2(o0, o1);
        *reinterpret_cast<std::uint32_t*>(
            smem.sk + r1 * kAttnHeadDim + swiz_d64(r1, tj) * 8 + g_col * 2
        ) = v8_pack_bf16x2(o2, o3);
    }

    __syncwarp();
    const std::size_t out_base_off = static_cast<std::size_t>(b) *
            static_cast<std::size_t>(kAttnSeqLen) * static_cast<std::size_t>(width) +
        static_cast<std::size_t>(h * kAttnHeadDim);
    __nv_bfloat16* dst_bf16 = v.out + out_base_off;
#pragma unroll
    for (int idx = lane; idx < 16 * kAttnVecCols; idx += 32) {
        const int r = q_base_r + (idx / kAttnVecCols);
        const int c = idx & (kAttnVecCols - 1);
        if (r < kAttnSeqLen) {
            const uint4 val =
                *reinterpret_cast<const uint4*>(smem.sk + r * kAttnHeadDim + swiz_d64(r, c) * 8);
            *reinterpret_cast<uint4*>(
                dst_bf16 + static_cast<std::size_t>(r) * static_cast<std::size_t>(width) +
                static_cast<std::size_t>(c * 8)
            ) = val;
        }
    }

    v8_pdl_launch_dependents();
}

// Per-head Kimi K2 QK-Clip post-step rescaler (#442 fix):
// Under default QK-RMSNorm (qk_norm_enabled=true), rescales gamma_q1[h],
// gamma_q2[h], and gamma_k[h] directly by eta = min(1, sqrt(tau / max(S_max, tau)))
// because RMSNorm is scale-invariant and cancels W_Q/W_K rescaling identically.
// Optional qk_norm_enabled=false ablation rescales W_Q1/W_Q2/W_K rows in w_qkv.
// SMEM: 0 B, <= 32 regs, STACK: 0 on both sm_90a and sm_120a.
__global__ void __launch_bounds__(64, 16) v8_qk_clip_scale_kernel(QkClipViews v) {
    const int h = static_cast<int>(blockIdx.x);
    if (h >= v.kv_heads || v.d_s_max_qk == nullptr) {
        return;
    }
    const float smax = v.d_s_max_qk[h];
    if (!(smax > v.tau) || v.tau <= 0.0f) {
        return;
    }
    const float eta = sqrtf(v.tau / smax);

    if (v.qk_norm_enabled) {
        const int d = static_cast<int>(threadIdx.x);
        if (d < v.head_dim) {
            const std::size_t idx = static_cast<std::size_t>(h * v.head_dim + d);
            if (v.gamma_q1 != nullptr) {
                v.gamma_q1[idx] = __float2bfloat16_rn(__bfloat162float(v.gamma_q1[idx]) * eta);
            }
            if (v.gamma_q2 != nullptr) {
                v.gamma_q2[idx] = __float2bfloat16_rn(__bfloat162float(v.gamma_q2[idx]) * eta);
            }
            if (v.gamma_k != nullptr) {
                v.gamma_k[idx] = __float2bfloat16_rn(__bfloat162float(v.gamma_k[idx]) * eta);
            }
        }
        return;
    }

    if (v.w_qkv_ablation_opt == nullptr || v.width <= 0) {
        return;
    }
    const int elem = static_cast<int>(blockIdx.y) * 64 + static_cast<int>(threadIdx.x);
    const int head_elems = v.head_dim * v.width;
    if (elem >= head_elems) {
        return;
    }
    const int d = elem / v.width;
    const int col = elem - d * v.width;
    const int row_in_w = h * v.head_dim + d;
    const std::size_t w_stride = static_cast<std::size_t>(v.width);
    const std::size_t comp_rows = static_cast<std::size_t>(v.kv_heads * v.head_dim);
#pragma unroll
    for (int comp = 0; comp < 3; ++comp) {
        const std::size_t idx =
            (static_cast<std::size_t>(comp) * comp_rows + static_cast<std::size_t>(row_in_w)) *
                w_stride +
            static_cast<std::size_t>(col);
        v.w_qkv_ablation_opt[idx] =
            __float2bfloat16_rn(__bfloat162float(v.w_qkv_ablation_opt[idx]) * eta);
    }
}

}  // namespace

void launch_v8_graph_smoldiff_g1_fwd(
    const SmolDiffConfig& cfg,
    const SmolDiffFwdViews& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0 || cfg.kv_heads <= 0 || v.qkv4 == nullptr || v.out == nullptr) {
        return;
    }
    if (cfg.seq_len != kV8SeqLen || cfg.head_dim != kV8HeadDim) {
        throw std::invalid_argument(
            "v8_graph_smoldiff_g1_fwd requires seq_len=39, head_dim=64 (got S=" +
            std::to_string(cfg.seq_len) + ", D=" + std::to_string(cfg.head_dim) + ")"
        );
    }
    const unsigned int grid = static_cast<unsigned int>(cfg.batch * cfg.kv_heads);
    v8_graph_smoldiff_g1_fwd_kernel<<<grid, kFwdThreads, 0, stream>>>(
        v,
        cfg.kv_heads,
        cfg.rms_eps,
        cfg.track_s_max_qk
    );
}

void launch_v8_qk_clip_scale(const QkClipViews& v, cudaStream_t stream) {
    if (v.kv_heads <= 0 || v.head_dim <= 0 || v.d_s_max_qk == nullptr || v.tau <= 0.0f) {
        return;
    }
    if (v.qk_norm_enabled) {
        if (v.head_dim > 64) {
            throw std::invalid_argument("v8_qk_clip_scale requires head_dim <= 64");
        }
        const unsigned int grid = static_cast<unsigned int>(v.kv_heads);
        v8_qk_clip_scale_kernel<<<grid, 64U, 0, stream>>>(v);
        return;
    }
    if (v.w_qkv_ablation_opt == nullptr || v.width <= 0) {
        return;
    }
    const unsigned int y_blocks = static_cast<unsigned int>((v.head_dim * v.width + 63) / 64);
    const dim3 grid(static_cast<unsigned int>(v.kv_heads), y_blocks, 1U);
    v8_qk_clip_scale_kernel<<<grid, 64U, 0, stream>>>(v);
}

}  // namespace hydra3::kernels::v8
