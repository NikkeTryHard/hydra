#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "hydra3/v71/arch/h100_tf32.cuh"
#include "v71/arch/h100/detail/attn_g1_tf32_common.cuh"
#include "v71/arch/h100/detail/h100_env.cuh"
#include "v71/arch/h100/detail/h100_vec_helpers.cuh"

namespace hydra3::v71::kernels {

namespace {

using namespace h100_attn_tf32;
using h100_vec::is_al;

constexpr float kInvD = 1.0F / static_cast<float>(kD);
constexpr int kQuads = kThreads / 4;  // 24 quads

// Persistent Hopper Fused QK-RMSNorm + TF32 Tensor Core G1 FlashAttention Forward (T=39, HD=64):
//   - Pure FP32 I/O directly from/to qgkv [BT, 4W]; zero q_norm / k_norm HBM traffic.
//   - 3 warps (96 threads), 23.4 KiB SMEM -> 6 CTAs/SM on H100 (REG <= 96, STACK: 0).
//   - Q normalized in registers overlapped with cp.async K_raw/V fetch; K normalized in-place
//     in s_k[40][68] (pre-rounded to TF32) via aligned float4 quad reductions.
template <bool kComputeHealth>
__global__ __launch_bounds__(kThreads, 6) void v71_attn_g1_fused_qk_fwd_tf32_h100_kernel(
    AttnG1FusedQkTf32Config cfg,
    AttnG1FusedQkTf32FwdViews v
) {
    alignas(16) __shared__ float s_k[kSmemRows][kStrideK];
    alignas(16) __shared__ float s_v[kSmemRows][kStrideV];
    alignas(16) __shared__ float s_qg[kD];
    alignas(16) __shared__ float s_kg[kD];
    __shared__ float s_health[kWarps][4];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int r0 = warp * 16 + g;
    const int r1 = r0 + 8;

    const int h = static_cast<int>(blockIdx.y);
    const int b0 = static_cast<int>(blockIdx.x);
    const int b_stride = static_cast<int>(gridDim.x);

    if (tid < kD) {
        const Sz ho = sz(h) * sz(kD);
        s_qg[tid] = __ldg(v.q_gamma + ho + sz(tid));
        s_kg[tid] = __ldg(v.k_gamma + ho + sz(tid));
    }
    if constexpr (kComputeHealth) {
        if (tid < kWarps * 4) {
            s_health[tid >> 2][tid & 3] = 0.0F;
        }
    }
    __syncthreads();

    for (int b = b0; b < cfg.batch; b += b_stride) {
        const bool vr0 = (r0 < kS);
        const bool vr1 = (r1 < kS);
        U32 qf[kKStepsD][4];
        {
            const Sz w = sz(cfg.heads) * sz(kD);
            const Sz qs = 4U * w;
            const Sz ho = sz(h) * sz(kD);
            const Sz bt = sz(b) * sz(kS);
            const Sz qo = bt * qs + ho;
            const Sz ko = bt * qs + 2U * w + ho;
            const Sz vo = bt * qs + 3U * w + ho;

            load_mat_f32_async<kStrideK>(&s_k[0][0], v.qgkv, ko, qs);
            load_mat_f32_async<kStrideV>(&s_v[0][0], v.qgkv, vo, qs);
            asm volatile("cp.async.commit_group;\n" ::: "memory");

            // Overlapped with cp.async K/V fetch: load Q_raw into qf (as raw f32 bits),
            // compute 4-lane quad RMSNorm in registers, emit optional q_rstd, convert to TF32.
            const Sz q0_row = qo + sz(r0) * qs;
            const Sz q1_row = qo + sz(r1) * qs;
            float sq0 = 0.0F;
            float sq1 = 0.0F;
#pragma unroll
            for (int kk = 0; kk < kKStepsD; ++kk) {
                const Sz c0 = sz(kk * 8 + t);
                const Sz c1 = sz(kk * 8 + t + 4);
                const float x00 = vr0 ? __ldg(v.qgkv + q0_row + c0) : 0.0F;
                const float x10 = vr1 ? __ldg(v.qgkv + q1_row + c0) : 0.0F;
                const float x01 = vr0 ? __ldg(v.qgkv + q0_row + c1) : 0.0F;
                const float x11 = vr1 ? __ldg(v.qgkv + q1_row + c1) : 0.0F;
                sq0 = fmaf(x00, x00, fmaf(x01, x01, sq0));
                sq1 = fmaf(x10, x10, fmaf(x11, x11, sq1));
                qf[kk][0] = __float_as_uint(x00);
                qf[kk][1] = __float_as_uint(x10);
                qf[kk][2] = __float_as_uint(x01);
                qf[kk][3] = __float_as_uint(x11);
            }
            sq0 = quad_sum_f32(sq0);
            sq1 = quad_sum_f32(sq1);
            const float q_rs0 = vr0 ? rsqrtf(sq0 * kInvD + cfg.rms_eps) : 0.0F;
            const float q_rs1 = vr1 ? rsqrtf(sq1 * kInvD + cfg.rms_eps) : 0.0F;
            if (v.q_rstd_out != nullptr) {
                if (t == 0) {
                    if (vr0) {
                        v.q_rstd_out[(bt + sz(r0)) * sz(cfg.heads) + sz(h)] = q_rs0;
                    }
                    if (vr1) {
                        v.q_rstd_out[(bt + sz(r1)) * sz(cfg.heads) + sz(h)] = q_rs1;
                    }
                }
            }
#pragma unroll
            for (int kk = 0; kk < kKStepsD; ++kk) {
                const int c0 = kk * 8 + t;
                const int c1 = c0 + 4;
                const float g0 = s_qg[c0];
                const float g1 = s_qg[c1];
                qf[kk][0] = vr0 ? cvt_tf32(__uint_as_float(qf[kk][0]) * q_rs0 * g0) : 0U;
                qf[kk][1] = vr1 ? cvt_tf32(__uint_as_float(qf[kk][1]) * q_rs1 * g0) : 0U;
                qf[kk][2] = vr0 ? cvt_tf32(__uint_as_float(qf[kk][2]) * q_rs0 * g1) : 0U;
                qf[kk][3] = vr1 ? cvt_tf32(__uint_as_float(qf[kk][3]) * q_rs1 * g1) : 0U;
            }

            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            __syncthreads();

            // Normalize K_raw -> K_norm in-place inside s_k[0..38][0..63] (24 quads, 16B float4s).
            // Loop to kSmemRows (40 = multiple of 8 quads/warp) so quad_sum_f32 is warp-uniform.
            const int q_id = tid >> 2;
            const int ql = tid & 3;
            const auto* kg4 = reinterpret_cast<const float4*>(s_kg);
#pragma unroll 1
            for (int r = q_id; r < kSmemRows; r += kQuads) {
                float sqk = 0.0F;
#pragma unroll
                for (int blk = 0; blk < 4; ++blk) {
                    const float4 kv = *reinterpret_cast<const float4*>(&s_k[r][blk * 16 + ql * 4]);
                    sqk =
                        fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, fmaf(kv.w, kv.w, sqk))));
                }
                sqk = quad_sum_f32(sqk);
                if (r < kS) {
                    const float k_rs = rsqrtf(sqk * kInvD + cfg.rms_eps);
                    if (v.k_rstd_out != nullptr) {
                        if (ql == 0) {
                            v.k_rstd_out[(bt + sz(r)) * sz(cfg.heads) + sz(h)] = k_rs;
                        }
                    }
#pragma unroll
                    for (int blk = 0; blk < 4; ++blk) {
                        const float4 kv =
                            *reinterpret_cast<const float4*>(&s_k[r][blk * 16 + ql * 4]);
                        const float4 gv = kg4[blk * 4 + ql];
                        *reinterpret_cast<uint4*>(&s_k[r][blk * 16 + ql * 4]) = make_uint4(
                            cvt_tf32(kv.x * k_rs * gv.x),
                            cvt_tf32(kv.y * k_rs * gv.y),
                            cvt_tf32(kv.z * k_rs * gv.z),
                            cvt_tf32(kv.w * k_rs * gv.w)
                        );
                    }
                }
            }
            __syncthreads();
        }

        // 1. S = Q_norm @ K_norm^T * scale across nt = 0..4 (40 cols).
        // kk outer lets qf[kk] die progressively; s_k already holds TF32-rounded bits.
        float sc[kNTiles][4];
#pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
            sc[nt][0] = 0.0F;
            sc[nt][1] = 0.0F;
            sc[nt][2] = 0.0F;
            sc[nt][3] = 0.0F;
        }
#pragma unroll
        for (int kk = 0; kk < kKStepsD; ++kk) {
            const U32 q0 = qf[kk][0];
            const U32 q1 = qf[kk][1];
            const U32 q2 = qf[kk][2];
            const U32 q3 = qf[kk][3];
            const int kc0 = kk * 8 + t;
            const int kc1 = kc0 + 4;
#pragma unroll
            for (int nt = 0; nt < kNTiles; ++nt) {
                const int kr = nt * 8 + g;
                const U32 b0k = __float_as_uint(s_k[kr][kc0]);
                const U32 b1k = __float_as_uint(s_k[kr][kc1]);
                mma_m16n8k8_tf32(
                    sc[nt][0],
                    sc[nt][1],
                    sc[nt][2],
                    sc[nt][3],
                    q0,
                    q1,
                    q2,
                    q3,
                    b0k,
                    b1k
                );
            }
        }
#pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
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

        if (v.lse_out != nullptr) {
            if (t == 0) {
                const Sz lo = sz(b * cfg.heads + h) * sz(kS);
                if (vr0) {
                    v.lse_out[lo + sz(r0)] = m0 + logf(l0);
                }
                if (vr1) {
                    v.lse_out[lo + sz(r1)] = m1 + logf(l1);
                }
            }
        }

#pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
            sc[nt][0] *= inv_l0;
            sc[nt][1] *= inv_l0;
            sc[nt][2] *= inv_l1;
            sc[nt][3] *= inv_l1;
        }

        // 3. Repack softmax P (D->A) once into 20 TF32 fragment regs, then stream O = P @ V
        // one 8-col output tile at a time (4 accum regs instead of 32) overlapped with G1 gate.
        U32 pa[kKStepsS][4];
#pragma unroll
        for (int kk = 0; kk < kKStepsS; ++kk) {
            repack_d_to_a_tf32(
                sc[kk][0],
                sc[kk][1],
                sc[kk][2],
                sc[kk][3],
                g,
                t,
                pa[kk][0],
                pa[kk][1],
                pa[kk][2],
                pa[kk][3]
            );
        }

        // 4. Stream O = P @ V + optional attn_raw_out + G1-gated out_gated (+ health stats).
        {
            const Sz w = sz(cfg.heads) * sz(kD);
            const Sz qs = 4U * w;
            const Sz ho = sz(h) * sz(kD);
            const Sz bt = sz(b) * sz(kS);
            const Sz no = bt * w + ho;
            const Sz go = bt * qs + w + ho;
            const Sz n0_row = no + sz(r0) * w;
            const Sz n1_row = no + sz(r1) * w;
            const Sz g0_row = go + sz(r0) * qs;
            const Sz g1_row = go + sz(r1) * qs;

            float h_sum = 0.0F;
            float h_sum2 = 0.0F;
            float h_lo = 0.0F;
            float h_hi = 0.0F;

            auto emit_pair = [&](bool ok, Sz o_row, Sz g_row, int c, float raw0, float raw1) {
                if (!ok) {
                    return;
                }
                if (v.attn_raw_out != nullptr) {
                    *reinterpret_cast<float2*>(v.attn_raw_out + o_row + sz(c)) =
                        make_float2(raw0, raw1);
                }
                const float2 gv = __ldg(reinterpret_cast<const float2*>(v.qgkv + g_row + sz(c)));
                const float s0 = fsig_f32(gv.x);
                const float s1 = fsig_f32(gv.y);
                *reinterpret_cast<float2*>(v.out_gated + o_row + sz(c)) =
                    make_float2(raw0 * s0, raw1 * s1);
                if constexpr (kComputeHealth) {
                    h_sum += s0 + s1;
                    h_sum2 = fmaf(s0, s0, fmaf(s1, s1, h_sum2));
                    h_lo += ((s0 < 0.05F) ? 1.0F : 0.0F) + ((s1 < 0.05F) ? 1.0F : 0.0F);
                    h_hi += ((s0 > 0.95F) ? 1.0F : 0.0F) + ((s1 > 0.95F) ? 1.0F : 0.0F);
                }
            };

#pragma unroll 1
            for (int ot = 0; ot < kOTiles; ++ot) {
                float o0 = 0.0F;
                float o1 = 0.0F;
                float o2 = 0.0F;
                float o3 = 0.0F;
                const int vc = ot * 8 + g;
#pragma unroll
                for (int kk = 0; kk < kKStepsS; ++kk) {
                    const int vr_lo = kk * 8 + t;
                    const int vr_hi = vr_lo + 4;
                    const U32 b0v = cvt_tf32(s_v[vr_lo][vc]);
                    const U32 b1v = cvt_tf32(s_v[vr_hi][vc]);
                    mma_m16n8k8_tf32(
                        o0,
                        o1,
                        o2,
                        o3,
                        pa[kk][0],
                        pa[kk][1],
                        pa[kk][2],
                        pa[kk][3],
                        b0v,
                        b1v
                    );
                }
                const int c = ot * 8 + t * 2;
                emit_pair(vr0, n0_row, g0_row, c, o0, o1);
                emit_pair(vr1, n1_row, g1_row, c, o2, o3);
            }

            if constexpr (kComputeHealth) {
                h_sum = warp_sum_f32(h_sum);
                h_sum2 = warp_sum_f32(h_sum2);
                h_lo = warp_sum_f32(h_lo);
                h_hi = warp_sum_f32(h_hi);
                if (lane == 0) {
                    s_health[warp][0] += h_sum;
                    s_health[warp][1] += h_sum2;
                    s_health[warp][2] += h_lo;
                    s_health[warp][3] += h_hi;
                }
            }
        }

        if (b + b_stride < cfg.batch) {
            __syncthreads();
        }
    }

    if constexpr (kComputeHealth) {
        __syncthreads();
        if (tid < 4) {
            const float tot = s_health[0][tid] + s_health[1][tid] + s_health[2][tid];
            if (tot != 0.0F) {
                atomicAdd(v.g1_head_stats + h * 4 + tid, tot);
            }
        }
    }
}

}  // namespace

bool try_launch_v71_attn_g1_fused_qk_fwd_tf32_h100(
    const AttnG1FusedQkTf32Config& cfg,
    const AttnG1FusedQkTf32FwdViews& v,
    cudaStream_t stream
) {
    const bool ok = (cfg.batch > 0) && (cfg.seq_len == kS) && (cfg.heads > 0) &&
        (cfg.head_dim == kD) && (v.qgkv != nullptr) && (v.q_gamma != nullptr) &&
        (v.k_gamma != nullptr) && (v.out_gated != nullptr) && is_al(v.qgkv, 15U) &&
        is_al(v.q_gamma, 15U) && is_al(v.k_gamma, 15U) && is_al(v.out_gated, 15U) &&
        is_al(v.attn_raw_out, 7U);
    if (!ok) {
        return false;
    }
    const int max_wave_ctas = std::max(1, detail::query_cur_sm_count() * 6);
    const int b_ctas = std::min(cfg.batch, std::max(1, max_wave_ctas / cfg.heads));
    const dim3 grid(static_cast<unsigned int>(b_ctas), static_cast<unsigned int>(cfg.heads), 1U);
    if (cfg.compute_health && v.g1_head_stats != nullptr) {
        v71_attn_g1_fused_qk_fwd_tf32_h100_kernel<true>
            <<<grid, static_cast<unsigned int>(kThreads), 0U, stream>>>(cfg, v);
    } else {
        v71_attn_g1_fused_qk_fwd_tf32_h100_kernel<false>
            <<<grid, static_cast<unsigned int>(kThreads), 0U, stream>>>(cfg, v);
    }
    return true;
}

}  // namespace hydra3::v71::kernels
