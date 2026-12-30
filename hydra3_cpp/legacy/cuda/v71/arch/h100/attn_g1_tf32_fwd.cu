#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "hydra3/v71/arch/h100_tf32.cuh"
#include "v71/arch/h100/detail/attn_g1_tf32_common.cuh"
#include "v71/arch/h100/detail/h100_vec_helpers.cuh"

namespace hydra3::v71::kernels {

namespace {

using namespace h100_attn_tf32;
using h100_vec::is_al;

// Hopper TF32 Tensor Core G1 FlashAttention Forward (T=39, HD=64, pure FP32 I/O):
//   - 3 warps (96 threads), 22.4 KiB SMEM -> 8 CTAs/SM on H100.
//   - s_k[40][68] (0 bank conflicts on Q@K^T) + s_v[40][72] (0 bank conflicts on P@V).
//   - Register-only softmax P repack (D->A via 4-lane shuffle, 0 SMEM round-trip).
//   - Fused G1 sigmoid gate, optional attn_raw_out, lse_out, and g1_head_stats.
__global__ __launch_bounds__(kThreads, 6) void v71_attn_g1_fwd_tf32_tc_h100_kernel(
    AttnG1Config cfg,
    AttnG1FwdViews v
) {
    alignas(16) __shared__ float s_k[kSmemRows][kStrideK];
    alignas(16) __shared__ float s_v[kSmemRows][kStrideV];
    __shared__ float s_health[kWarps][4];

    const HeadLayout l = make_head_layout(cfg.heads);
    const Sz qs = 4U * l.w;
    load_mat_f32_async<kStrideK>(&s_k[0][0], v.k_norm, l.no, l.w);
    load_mat_f32_async<kStrideV>(&s_v[0][0], v.qgkv, l.vo, qs);
    asm volatile("cp.async.commit_group;\n" ::: "memory");

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int r0 = warp * 16 + g;
    const int r1 = r0 + 8;
    const bool vr0 = (r0 < kS);
    const bool vr1 = (r1 < kS);

    // Load Q fragments into registers overlapped with cp.async K/V HBM fetch.
    U32 qf[kKStepsD][4];
    const Sz q0_row = l.no + sz(r0) * l.w;
    const Sz q1_row = l.no + sz(r1) * l.w;
#pragma unroll
    for (int kk = 0; kk < kKStepsD; ++kk) {
        const Sz c0 = sz(kk * 8 + t);
        const Sz c1 = sz(kk * 8 + t + 4);
        qf[kk][0] = vr0 ? cvt_tf32(__ldg(v.q_norm + q0_row + c0)) : 0U;
        qf[kk][1] = vr1 ? cvt_tf32(__ldg(v.q_norm + q1_row + c0)) : 0U;
        qf[kk][2] = vr0 ? cvt_tf32(__ldg(v.q_norm + q0_row + c1)) : 0U;
        qf[kk][3] = vr1 ? cvt_tf32(__ldg(v.q_norm + q1_row + c1)) : 0U;
    }

    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();

    // 1. S = Q @ K^T * scale across nt = 0..4 (40 cols).
    float sc[kNTiles][4];
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
        sc[nt][0] = 0.0F;
        sc[nt][1] = 0.0F;
        sc[nt][2] = 0.0F;
        sc[nt][3] = 0.0F;
        const int kr = nt * 8 + g;
#pragma unroll
        for (int kk = 0; kk < kKStepsD; ++kk) {
            const U32 b0 = cvt_tf32(s_k[kr][kk * 8 + t]);
            const U32 b1 = cvt_tf32(s_k[kr][kk * 8 + t + 4]);
            mma_m16n8k8_tf32(
                sc[nt][0],
                sc[nt][1],
                sc[nt][2],
                sc[nt][3],
                qf[kk][0],
                qf[kk][1],
                qf[kk][2],
                qf[kk][3],
                b0,
                b1
            );
        }
        const int c_e = nt * 8 + t * 2;
        const int c_o = c_e + 1;
        sc[nt][0] = (c_e < kS) ? (sc[nt][0] * kScale) : -INFINITY;
        sc[nt][1] = (c_o < kS) ? (sc[nt][1] * kScale) : -INFINITY;
        sc[nt][2] = (c_e < kS) ? (sc[nt][2] * kScale) : -INFINITY;
        sc[nt][3] = (c_o < kS) ? (sc[nt][3] * kScale) : -INFINITY;
    }

    // 2. Exact FP32 softmax across the 4 lanes of each row-group (0 SMEM!).
    float m0 = -INFINITY;
    float m1 = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
        m0 = fmaxf(m0, fmaxf(sc[nt][0], sc[nt][1]));
        m1 = fmaxf(m1, fmaxf(sc[nt][2], sc[nt][3]));
    }
    m0 = quad_max_f32(m0);
    m1 = quad_max_f32(m1);

    float l0 = 0.0F;
    float l1 = 0.0F;
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
        const int c_e = nt * 8 + t * 2;
        const int c_o = c_e + 1;
        sc[nt][0] = (c_e < kS) ? expf(sc[nt][0] - m0) : 0.0F;
        sc[nt][1] = (c_o < kS) ? expf(sc[nt][1] - m0) : 0.0F;
        sc[nt][2] = (c_e < kS) ? expf(sc[nt][2] - m1) : 0.0F;
        sc[nt][3] = (c_o < kS) ? expf(sc[nt][3] - m1) : 0.0F;
        l0 += sc[nt][0] + sc[nt][1];
        l1 += sc[nt][2] + sc[nt][3];
    }
    l0 = quad_sum_f32(l0);
    l1 = quad_sum_f32(l1);
    const float inv_l0 = __frcp_rn(l0);
    const float inv_l1 = __frcp_rn(l1);

    if (t == 0 && v.lse_out != nullptr) {
        if (vr0) {
            v.lse_out[l.lo + sz(r0)] = m0 + logf(l0);
        }
        if (vr1) {
            v.lse_out[l.lo + sz(r1)] = m1 + logf(l1);
        }
    }

#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
        sc[nt][0] *= inv_l0;
        sc[nt][1] *= inv_l0;
        sc[nt][2] *= inv_l1;
        sc[nt][3] *= inv_l1;
    }

    // 3. O = P @ V via register-only repack of P (D->A) and 0-conflict s_v[40][72].
    float out[kOTiles][4];
#pragma unroll
    for (int ot = 0; ot < kOTiles; ++ot) {
        out[ot][0] = 0.0F;
        out[ot][1] = 0.0F;
        out[ot][2] = 0.0F;
        out[ot][3] = 0.0F;
    }
#pragma unroll
    for (int kk = 0; kk < kKStepsS; ++kk) {
        U32 a0 = 0U;
        U32 a1 = 0U;
        U32 a2 = 0U;
        U32 a3 = 0U;
        repack_d_to_a_tf32(sc[kk][0], sc[kk][1], sc[kk][2], sc[kk][3], g, t, a0, a1, a2, a3);
        const int vr_lo = kk * 8 + t;
        const int vr_hi = vr_lo + 4;
#pragma unroll
        for (int ot = 0; ot < kOTiles; ++ot) {
            const int vc = ot * 8 + g;
            const U32 b0 = cvt_tf32(s_v[vr_lo][vc]);
            const U32 b1 = cvt_tf32(s_v[vr_hi][vc]);
            mma_m16n8k8_tf32(
                out[ot][0],
                out[ot][1],
                out[ot][2],
                out[ot][3],
                a0,
                a1,
                a2,
                a3,
                b0,
                b1
            );
        }
    }

    // 4. Write optional attn_raw_out and G1-gated out_gated (+ optional health stats).
    const bool do_health = cfg.compute_health && (v.g1_head_stats != nullptr);
    float h_sum = 0.0F;
    float h_sum2 = 0.0F;
    float h_lo = 0.0F;
    float h_hi = 0.0F;
    const Sz g0_row = l.go + sz(r0) * qs;
    const Sz g1_row = l.go + sz(r1) * qs;

    auto emit_pair = [&](bool ok, Sz o_row, Sz g_row, int c, float raw0, float raw1) {
        if (!ok) {
            return;
        }
        if (v.attn_raw_out != nullptr) {
            *reinterpret_cast<float2*>(v.attn_raw_out + o_row + sz(c)) = make_float2(raw0, raw1);
        }
        const float2 gv = __ldg(reinterpret_cast<const float2*>(v.qgkv + g_row + sz(c)));
        const float s0 = fsig_f32(gv.x);
        const float s1 = fsig_f32(gv.y);
        *reinterpret_cast<float2*>(v.out_gated + o_row + sz(c)) = make_float2(raw0 * s0, raw1 * s1);
        if (do_health) {
            h_sum += s0 + s1;
            h_sum2 = fmaf(s0, s0, fmaf(s1, s1, h_sum2));
            h_lo += ((s0 < 0.05F) ? 1.0F : 0.0F) + ((s1 < 0.05F) ? 1.0F : 0.0F);
            h_hi += ((s0 > 0.95F) ? 1.0F : 0.0F) + ((s1 > 0.95F) ? 1.0F : 0.0F);
        }
    };

#pragma unroll
    for (int ot = 0; ot < kOTiles; ++ot) {
        const int c = ot * 8 + t * 2;
        emit_pair(vr0, q0_row, g0_row, c, out[ot][0], out[ot][1]);
        emit_pair(vr1, q1_row, g1_row, c, out[ot][2], out[ot][3]);
    }

    if (do_health) {
        h_sum = warp_sum_f32(h_sum);
        h_sum2 = warp_sum_f32(h_sum2);
        h_lo = warp_sum_f32(h_lo);
        h_hi = warp_sum_f32(h_hi);
        if (lane == 0) {
            s_health[warp][0] = h_sum;
            s_health[warp][1] = h_sum2;
            s_health[warp][2] = h_lo;
            s_health[warp][3] = h_hi;
        }
        __syncthreads();
        if (tid < 4) {
            const float tot = s_health[0][tid] + s_health[1][tid] + s_health[2][tid];
            if (tot != 0.0F) {
                atomicAdd(v.g1_head_stats + l.h * 4 + tid, tot);
            }
        }
    }
}

}  // namespace

bool try_launch_v71_attn_g1_fwd_tf32_h100(
    const AttnG1Config& cfg,
    const AttnG1FwdViews& v,
    cudaStream_t stream
) {
    const bool ok = (cfg.batch > 0) && (cfg.seq_len == kS) && (cfg.heads > 0) &&
        (cfg.head_dim == kD) && (v.q_norm != nullptr) && (v.k_norm != nullptr) &&
        (v.qgkv != nullptr) && (v.out_gated != nullptr) && is_al(v.q_norm, 15U) &&
        is_al(v.k_norm, 15U) && is_al(v.qgkv, 15U) && is_al(v.out_gated, 15U) &&
        is_al(v.attn_raw_out, 7U);
    if (!ok) {
        return false;
    }
    const auto grid = static_cast<unsigned int>(cfg.batch * cfg.heads);
    v71_attn_g1_fwd_tf32_tc_h100_kernel<<<grid, static_cast<unsigned int>(kThreads), 0U, stream>>>(
        cfg,
        v
    );
    return true;
}

}  // namespace hydra3::v71::kernels
