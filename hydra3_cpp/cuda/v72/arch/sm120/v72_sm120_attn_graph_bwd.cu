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

__global__ void __launch_bounds__(kThreads, 6) v72_attn_g1_direct_graph_bwd_sm120_kernel(
    AttnG1GraphConfig cfg,
    AttnG1DirectGraphBwdViews v
) {
    __shared__ AttnBwdSmemSm120 smem;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_col = lane & 3;
    const int r0 = warp * 16 + (lane >> 2);
    const int r1 = r0 + 8;
    const HeadLayout hl = make_head_layout(cfg.heads);
    const bool has_bg = (v.b_graph_bf16 != nullptr);
    const bool want_dbg = (v.d_b_graph_f32_io != nullptr);

    if (tid < kEdges) {
        smem.s_bgraph_l2[tid] = has_bg
            ? (__bfloat162float(__ldg(v.b_graph_bf16 + sz(hl.h * kEdges + tid))) * kLog2E)
            : 0.0F;
    }

    float d_i0 = 0.0F;
    float d_i1 = 0.0F;
    {
        const Sz qs = 4U * hl.w;
        load_mat_smem(smem.u_k_ds.mat, v.k_norm_bf16, hl.no, hl.w);
        load_mat_smem(smem.u_v_p_q.mat, v.qgkv_bf16, hl.vo, qs);

        const int rg = lane >> 3;
        const int rc = lane & 7;
        const Sz rc_col = sz(rc * 8);
        auto* sdo_v = reinterpret_cast<uint4*>(smem.sdo);
#pragma unroll 1
        for (int it = 0; it < 4; ++it) {
            const int r = warp * 16 + it * 4 + rg;
            float acc = 0.0F;
            if (r < kS) {
                const Sz rs = sz(r);
                const Sz n_off = hl.no + rs * hl.w + rc_col;
                const Sz g_off = hl.go + rs * qs + rc_col;
                uint4 dr_u{};
                uint4 dg_u{};
                const uint4 du = *reinterpret_cast<const uint4*>(v.d_out_gated_bf16 + n_off);
                const uint4 ru = *reinterpret_cast<const uint4*>(v.attn_raw_bf16 + n_off);
                const uint4 gu = *reinterpret_cast<const uint4*>(v.qgkv_bf16 + g_off);
                dg_bf2(du.x, ru.x, gu.x, dr_u.x, dg_u.x, acc);
                dg_bf2(du.y, ru.y, gu.y, dr_u.y, dg_u.y, acc);
                dg_bf2(du.z, ru.z, gu.z, dr_u.z, dg_u.z, acc);
                dg_bf2(du.w, ru.w, gu.w, dr_u.w, dg_u.w, acc);
                if (v.dqgkv_gv_bf16_out != nullptr) {
                    *reinterpret_cast<uint4*>(v.dqgkv_gv_bf16_out + g_off) = dg_u;
                }
                sdo_v[r * kOTiles + swiz_d(r, rc)] = dr_u;
            } else if (r < kSmemRows) {
                sdo_v[r * kOTiles + swiz_d(r, rc)] = uint4{};
            }
            acc = shfl_sum<4>(acc);
            const float d_shuf = __shfl_sync(kFullMask, acc, (lane & 12) << 1);
            if (it == (lane >> 4)) {
                d_i0 = d_shuf;
            } else if (it == 2 + (lane >> 4)) {
                d_i1 = d_shuf;
            }
        }
    }

    const float sc_l2 = kScale * kLog2E;
    FragP pa;
    {
        FragA fa;
        load_a_global(fa, v.q_norm_bf16, hl.no, hl.w, make_int3(r0, r1, g_col));
        __syncthreads();

        const float lse0 = (r0 < kS) ? (v.lse[hl.lo + sz(r0)] * kLog2E) : 0.0F;
        const float lse1 = (r1 < kS) ? (v.lse[hl.lo + sz(r1)] * kLog2E) : 0.0F;
        auto p_tile = [&](int t, U32& p0, U32& p1) {
            float s[4];
            gemm_nt(s, fa, smem.u_k_ds.mat, t);
            const int c0 = t * 8 + g_col * 2;
            const float b0 = edge_bias_smem(smem.s_bgraph_l2, has_bg, r0, c0);
            const float b1 = edge_bias_smem(smem.s_bgraph_l2, has_bg, r0, c0 + 1);
            const float b2 = edge_bias_smem(smem.s_bgraph_l2, has_bg, r1, c0);
            const float b3 = edge_bias_smem(smem.s_bgraph_l2, has_bg, r1, c0 + 1);
            const float q0 = (r0 < kS && c0 < kS) ? fast_exp2f(s[0] * sc_l2 + b0 - lse0) : 0.0F;
            const float q1 = (r0 < kS && c0 + 1 < kS) ? fast_exp2f(s[1] * sc_l2 + b1 - lse0) : 0.0F;
            const float q2 = (r1 < kS && c0 < kS) ? fast_exp2f(s[2] * sc_l2 + b2 - lse1) : 0.0F;
            const float q3 = (r1 < kS && c0 + 1 < kS) ? fast_exp2f(s[3] * sc_l2 + b3 - lse1) : 0.0F;
            p0 = pack_bf16x2(q0, q1);
            p1 = pack_bf16x2(q2, q3);
        };
        p_tile(0, pa[0].x, pa[0].y);
        p_tile(1, pa[0].z, pa[0].w);
        p_tile(2, pa[1].x, pa[1].y);
        p_tile(3, pa[1].z, pa[1].w);
        p_tile(4, pa[2].x, pa[2].y);
        pa[2].z = pa[2].w = 0U;
    }

    FragP dsa;
    {
        FragA fa;
        load_a_frags(fa, smem.sdo);
        auto ds_tile = [&](int t, U32 p0, U32 p1, U32& ds0, U32& ds1) {
            float dp[4];
            gemm_nt(dp, fa, smem.u_v_p_q.mat, t);
            const float2 f0 = u2f2(p0);
            const float2 f1 = u2f2(p1);
            const float db0 = f0.x * (dp[0] - d_i0);
            const float db1 = f0.y * (dp[1] - d_i0);
            const float db2 = f1.x * (dp[2] - d_i1);
            const float db3 = f1.y * (dp[3] - d_i1);
            ds0 = pack_bf16x2(db0 * kScale, db1 * kScale);
            ds1 = pack_bf16x2(db2 * kScale, db3 * kScale);
        };
        ds_tile(0, pa[0].x, pa[0].y, dsa[0].x, dsa[0].y);
        ds_tile(1, pa[0].z, pa[0].w, dsa[0].z, dsa[0].w);
        ds_tile(2, pa[1].x, pa[1].y, dsa[1].x, dsa[1].y);
        ds_tile(3, pa[1].z, pa[1].w, dsa[1].z, dsa[1].w);
        ds_tile(4, pa[2].x, pa[2].y, dsa[2].x, dsa[2].y);
        dsa[2].z = dsa[2].w = 0U;
    }

    if (v.dq_norm_bf16_out != nullptr) {
        mma_store_bf16(smem.u_k_ds.mat, dsa, v.dq_norm_bf16_out, hl.no, hl.w);
    }
    __syncthreads();  // All warps done reading u_v_p_q.mat (s_v) and u_k_ds.mat (s_k).
    if (want_dbg) {
        const int half_lane = lane & 15;
        if (lane < 16) {
#pragma unroll
            for (int e = 0; e < kEdges; ++e) {
                smem.u_v_p_q.s_db[warp][e][half_lane] = 0.0F;
            }
        }
        __syncwarp();
        auto acc_cell = [&](int r, int c, float val) {
            if (r < kS && c < kS) {
                const int e =
                    static_cast<int>(hydra3::kernels::v8::detail::graph_edge_type_39x39(r, c));
                smem.u_v_p_q.s_db[warp][e][half_lane] += val;
            }
        };
        auto acc_tile = [&](int t, U32 ds0, U32 ds1) {
            const int c0 = t * 8 + g_col * 2;
            const float2 f0 = u2f2(ds0);
            const float2 f1 = u2f2(ds1);
            acc_cell(r0, c0, f0.x);
            acc_cell(r0, c0 + 1, f0.y);
            acc_cell(r1, c0, f1.x);
            acc_cell(r1, c0 + 1, f1.y);
        };
        if (lane < 16) {
            acc_tile(0, dsa[0].x, dsa[0].y);
            acc_tile(1, dsa[0].z, dsa[0].w);
            acc_tile(2, dsa[1].x, dsa[1].y);
            acc_tile(3, dsa[1].z, dsa[1].w);
            acc_tile(4, dsa[2].x, dsa[2].y);
        }
        __syncwarp();
        if (lane >= 16) {
            acc_tile(0, dsa[0].x, dsa[0].y);
            acc_tile(1, dsa[0].z, dsa[0].w);
            acc_tile(2, dsa[1].x, dsa[1].y);
            acc_tile(3, dsa[1].z, dsa[1].w);
            acc_tile(4, dsa[2].x, dsa[2].y);
        }
        __syncwarp();
#pragma unroll
        for (int e = 0; e < kEdges; ++e) {
            const float val = (lane < 16) ? smem.u_v_p_q.s_db[warp][e][half_lane] : 0.0F;
            const float wsum = shfl_sum<8>(val);
            if (lane == 0) {
                smem.u_v_p_q.s_db[warp][e][0] = wsum;
            }
        }
        __syncthreads();
        if (tid < kEdges) {
            const float sum_e = (smem.u_v_p_q.s_db[0][tid][0] + smem.u_v_p_q.s_db[1][tid][0] +
                                 smem.u_v_p_q.s_db[2][tid][0]) *
                (1.0F / kScale);
            atomicAdd(v.d_b_graph_f32_io + sz(hl.h * kEdges + tid), sum_e);
        }
        __syncthreads();  // Finish reading s_db before store_p(pa) aliases u_v_p_q.
    }

    const bool want_dv = (v.dqgkv_gv_bf16_out != nullptr);
    const bool want_dk = (v.dk_norm_bf16_out != nullptr);
    if (want_dv) {
        store_p(smem.u_v_p_q.pmat, pa);
    }
    if (want_dk) {
        store_p(smem.u_k_ds.pmat, dsa);
    }
    __syncthreads();

    FragP a_tr;
    if (want_dv) {
        load_tr_p(a_tr, smem.u_v_p_q.pmat);
        mma_store_bf16(smem.sdo, a_tr, v.dqgkv_gv_bf16_out, hl.vo, 4U * hl.w);
    }
    if (want_dk) {
        __syncthreads();
        load_mat_smem(smem.u_v_p_q.mat, v.q_norm_bf16, hl.no, hl.w);
        load_tr_p(a_tr, smem.u_k_ds.pmat);
        __syncthreads();
        mma_store_bf16(smem.u_v_p_q.mat, a_tr, v.dk_norm_bf16_out, hl.no, hl.w);
    }
}

}  // namespace hydra3::v72::sm120

#undef V72_SM120_DEV
