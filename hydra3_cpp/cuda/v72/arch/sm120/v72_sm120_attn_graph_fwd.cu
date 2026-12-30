#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "detail/attn_common.cuh"
#include "hydra3/v72/arch/sm120_opt.hpp"
#include "shared/attn_math_common.cuh"
#include "v72_sm120_attn_graph_detail.cuh"

namespace hydra3::v72::sm120 {
using namespace attn_graph_detail;
using namespace hydra3::kernels::detail;

__global__ void __launch_bounds__(kThreads, 5) v72_attn_g1_direct_graph_fwd_sm120_kernel(
    AttnG1GraphConfig cfg,
    AttnG1DirectGraphFwdViews v
) {
    __shared__ AttnFwdSmemSm120 smem;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_col = lane & 3;
    const int q_base_r = warp * 16;
    const int r0 = q_base_r + (lane >> 2);
    const int r1 = r0 + 8;
    const HeadLayout hl = make_head_layout(cfg.heads);
    const Sz qs = 4U * hl.w;
    const bool has_bg = (v.b_graph_bf16 != nullptr);

    if (tid < kEdges) {
        smem.s_bgraph[tid] =
            has_bg ? __bfloat162float(__ldg(v.b_graph_bf16 + sz(hl.h * kEdges + tid))) : 0.0F;
    }
    load_mat_smem(smem.sk, v.k_norm_bf16, hl.no, hl.w);
    load_mat_smem(smem.sv, v.qgkv_bf16, hl.vo, qs);
    FragA qa;
    load_a_global(qa, v.q_norm_bf16, hl.no, hl.w, make_int3(r0, r1, g_col));
    __syncthreads();

    float s[kNTiles][4];
    float mx0 = -INFINITY;
    float mx1 = -INFINITY;
#pragma unroll
    for (int t = 0; t < kNTiles; ++t) {
        gemm_nt(s[t], qa, smem.sk, t);
        const int c0 = t * 8 + g_col * 2;
        const float b0 = edge_bias_smem(smem.s_bgraph, has_bg, r0, c0);
        const float b1 = edge_bias_smem(smem.s_bgraph, has_bg, r0, c0 + 1);
        const float b2 = edge_bias_smem(smem.s_bgraph, has_bg, r1, c0);
        const float b3 = edge_bias_smem(smem.s_bgraph, has_bg, r1, c0 + 1);
        s[t][0] = (c0 < kS) ? (s[t][0] * kScale + b0) : -INFINITY;
        s[t][1] = (c0 + 1 < kS) ? (s[t][1] * kScale + b1) : -INFINITY;
        s[t][2] = (c0 < kS) ? (s[t][2] * kScale + b2) : -INFINITY;
        s[t][3] = (c0 + 1 < kS) ? (s[t][3] * kScale + b3) : -INFINITY;
        mx0 = fmaxf(mx0, fmaxf(s[t][0], s[t][1]));
        mx1 = fmaxf(mx1, fmaxf(s[t][2], s[t][3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(kFullMask, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(kFullMask, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(kFullMask, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(kFullMask, mx1, 2));

    float sum0 = 0.0F;
    float sum1 = 0.0F;
    const float mx0_l2 = mx0 * kLog2E;
    const float mx1_l2 = mx1 * kLog2E;
#pragma unroll
    for (int t = 0; t < kNTiles; ++t) {
        s[t][0] = fast_exp2f(s[t][0] * kLog2E - mx0_l2);
        s[t][1] = fast_exp2f(s[t][1] * kLog2E - mx0_l2);
        s[t][2] = fast_exp2f(s[t][2] * kLog2E - mx1_l2);
        s[t][3] = fast_exp2f(s[t][3] * kLog2E - mx1_l2);
        sum0 += s[t][0] + s[t][1];
        sum1 += s[t][2] + s[t][3];
    }
    sum0 = shfl_sum<2>(sum0);
    sum1 = shfl_sum<2>(sum1);
    if (v.lse_out != nullptr && g_col == 0) {
        st_if(r0 < kS, v.lse_out, hl.lo + sz(r0), mx0 + logf(sum0));
        st_if(r1 < kS, v.lse_out, hl.lo + sz(r1), mx1 + logf(sum1));
    }

    const float inv0 = 1.0F / sum0;
    const float inv1 = 1.0F / sum1;
    FragP pa;
#pragma unroll
    for (int kk = 0; kk < kPSteps; ++kk) {
        const int t0 = kk * 2;
        const int t1 = t0 + 1;
        pa[kk].x = pack_bf16x2(s[t0][0] * inv0, s[t0][1] * inv0);
        pa[kk].y = pack_bf16x2(s[t0][2] * inv1, s[t0][3] * inv1);
        pa[kk].z = (t1 < kNTiles) ? pack_bf16x2(s[t1][0] * inv0, s[t1][1] * inv0) : 0U;
        pa[kk].w = (t1 < kNTiles) ? pack_bf16x2(s[t1][2] * inv1, s[t1][3] * inv1) : 0U;
    }
    __syncthreads();  // Reuse dead smem.sk for coalesced 16B gate loads & output staging!

    // Stage gate G coalesced via 16B uint4 loads into smem.sk (replaces scattered 4B g_off reads!)
    load_mat_smem(smem.sk, v.qgkv_bf16, hl.go, qs);
    __syncthreads();

    auto gate_from_smem = [&](int r, int tj) -> float2 {
        if (r >= kS) {
            return make_float2(0.0F, 0.0F);
        }
        const U32 gp =
            *reinterpret_cast<const U32*>(smem.sk + r * kD + swiz_d(r, tj) * 8 + g_col * 2);
        return u2f2(gp);
    };

#pragma unroll 1
    for (int half = 0; half < kOTiles / 4; ++half) {
        U32 raw0[4];
        U32 raw1[4];
        U32 gtd0[4];
        U32 gtd1[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int tj = half * 4 + j;
            float o[4];
            gemm_pv(o, pa, smem.sv, tj);
            raw0[j] = pack_bf16x2(o[0], o[1]);
            raw1[j] = pack_bf16x2(o[2], o[3]);
            const float2 gz0 = gate_from_smem(r0, tj);
            const float2 gz1 = gate_from_smem(r1, tj);
            gtd0[j] = pack_bf16x2(o[0] * fsig(gz0.x), o[1] * fsig(gz0.y));
            gtd1[j] = pack_bf16x2(o[2] * fsig(gz1.x), o[3] * fsig(gz1.y));
        }
        const Sz col = sz((half * 4 + g_col) * 8);
        if (v.attn_raw_bf16_out != nullptr) {
            transpose_4x4_u32_quad(g_col, raw0[0], raw0[1], raw0[2], raw0[3]);
            transpose_4x4_u32_quad(g_col, raw1[0], raw1[1], raw1[2], raw1[3]);
            st_if(
                r0 < kS,
                v.attn_raw_bf16_out,
                hl.no + sz(r0) * hl.w + col,
                uint4{raw0[0], raw0[1], raw0[2], raw0[3]}
            );
            st_if(
                r1 < kS,
                v.attn_raw_bf16_out,
                hl.no + sz(r1) * hl.w + col,
                uint4{raw1[0], raw1[1], raw1[2], raw1[3]}
            );
        }
        transpose_4x4_u32_quad(g_col, gtd0[0], gtd0[1], gtd0[2], gtd0[3]);
        transpose_4x4_u32_quad(g_col, gtd1[0], gtd1[1], gtd1[2], gtd1[3]);
        st_if(
            r0 < kS,
            v.out_gated_bf16,
            hl.no + sz(r0) * hl.w + col,
            uint4{gtd0[0], gtd0[1], gtd0[2], gtd0[3]}
        );
        st_if(
            r1 < kS,
            v.out_gated_bf16,
            hl.no + sz(r1) * hl.w + col,
            uint4{gtd1[0], gtd1[1], gtd1[2], gtd1[3]}
        );
    }
}

}  // namespace hydra3::v72::sm120

#undef V72_SM120_DEV
