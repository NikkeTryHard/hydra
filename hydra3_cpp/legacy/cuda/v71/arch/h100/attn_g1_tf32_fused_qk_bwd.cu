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

// Reduces a float across the 8 row-groups (g = 0..7) within a warp that share column lane t.
__device__ __forceinline__ float warp_col_sum_f32(float v) noexcept {
    v += __shfl_xor_sync(kFullMask, v, 4);
    v += __shfl_xor_sync(kFullMask, v, 8);
    v += __shfl_xor_sync(kFullMask, v, 16);
    return v;
}

// Persistent Hopper Fused QK-RMSNorm + TF32 Tensor Core G1 FlashAttention Backward (T=39, HD=64):
//   - Pure FP32 I/O: reads qgkv [BT, 4W] directly and writes all 4 slices of dqgkv [BT, 4W]
//     plus dq_gamma / dk_gamma; zero q_norm / k_norm / dq_norm / dk_norm HBM traffic.
//   - 3 warps (96 threads), 38.4 KiB SMEM (< 48 KiB static SMEM -> 5-6 CTAs/SM on H100), STACK: 0.
//   - Zero-atomic per-warp s_dqg/s_dkg accumulation across persistent batches, single CTA atomic.
template <bool kHasRstd>
__global__ __launch_bounds__(kThreads, 5) void v71_attn_g1_fused_qk_bwd_tf32_h100_kernel(
    AttnG1FusedQkTf32Config cfg,
    AttnG1FusedQkTf32BwdViews v
) {
    alignas(16) __shared__ float s_m0[kSmemRows][kStrideV];
    alignas(16) __shared__ float s_m1[kSmemRows][kStrideV];
    alignas(16) __shared__ float s_p[kSmemRows][kStrideP];
    alignas(16) __shared__ float s_ds[kSmemRows][kStrideP];
    __shared__ float s_lse[kSmemRows];
    __shared__ float s_qrs[kSmemRows];
    __shared__ float s_krs[kSmemRows];
    alignas(16) __shared__ float s_qg[kD];
    alignas(16) __shared__ float s_kg[kD];
    __shared__ float s_dqg[kWarps][kD];
    __shared__ float s_dkg[kWarps][kD];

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
    for (int i = tid; i < kWarps * kD; i += kThreads) {
        const int wi = i >> 6;
        const int ci = i & (kD - 1);
        s_dqg[wi][ci] = 0.0F;
        s_dkg[wi][ci] = 0.0F;
    }
    __syncthreads();

    for (int b = b0; b < cfg.batch; b += b_stride) {
        const bool vr0 = (r0 < kS);
        const bool vr1 = (r1 < kS);
        const Sz w = sz(cfg.heads) * sz(kD);
        const Sz qs = 4U * w;
        const Sz ho = sz(h) * sz(kD);
        const Sz bt = sz(b) * sz(kS);
        const Sz qo = bt * qs + ho;
        const Sz go = bt * qs + w + ho;
        const Sz ko = bt * qs + 2U * w + ho;
        const Sz vo = bt * qs + 3U * w + ho;
        const Sz no = bt * w + ho;
        const Sz lo = sz(b * cfg.heads + h) * sz(kS);

        load_mat_f32_async<kStrideV>(&s_m0[0][0], v.qgkv, ko, qs);
        load_mat_f32_async<kStrideV>(&s_m1[0][0], v.qgkv, vo, qs);
        asm volatile("cp.async.commit_group;\n" ::: "memory");

        if (tid < kSmemRows) {
            const bool ok = (tid < kS);
            const Sz rh = (bt + sz(tid)) * sz(cfg.heads) + sz(h);
            s_lse[tid] = ok ? __ldg(v.lse + lo + sz(tid)) : 0.0F;
            if constexpr (kHasRstd) {
                s_qrs[tid] = ok ? __ldg(v.q_rstd + rh) : 0.0F;
                s_krs[tid] = ok ? __ldg(v.k_rstd + rh) : 0.0F;
            }
        }

        // Phase 1a: Load Q_raw into registers overlapped with cp.async, normalize in-place to
        // Q_norm TF32 fragments.
        U32 af[kKStepsD][4];
        const Sz q0_row = qo + sz(r0) * qs;
        const Sz q1_row = qo + sz(r1) * qs;
        const Sz n0_row = no + sz(r0) * w;
        const Sz n1_row = no + sz(r1) * w;
        const Sz g0_row = go + sz(r0) * qs;
        const Sz g1_row = go + sz(r1) * qs;
        float q_rs0 = 0.0F;
        float q_rs1 = 0.0F;
        if constexpr (kHasRstd) {
            q_rs0 = vr0 ? __ldg(v.q_rstd + (bt + sz(r0)) * sz(cfg.heads) + sz(h)) : 0.0F;
            q_rs1 = vr1 ? __ldg(v.q_rstd + (bt + sz(r1)) * sz(cfg.heads) + sz(h)) : 0.0F;
#pragma unroll
            for (int kk = 0; kk < kKStepsD; ++kk) {
                const int c0 = kk * 8 + t;
                const int c1 = c0 + 4;
                const float g0 = s_qg[c0];
                const float g1 = s_qg[c1];
                af[kk][0] = vr0 ? cvt_tf32(__ldg(v.qgkv + q0_row + sz(c0)) * q_rs0 * g0) : 0U;
                af[kk][1] = vr1 ? cvt_tf32(__ldg(v.qgkv + q1_row + sz(c0)) * q_rs1 * g0) : 0U;
                af[kk][2] = vr0 ? cvt_tf32(__ldg(v.qgkv + q0_row + sz(c1)) * q_rs0 * g1) : 0U;
                af[kk][3] = vr1 ? cvt_tf32(__ldg(v.qgkv + q1_row + sz(c1)) * q_rs1 * g1) : 0U;
            }
        } else {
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
                af[kk][0] = __float_as_uint(x00);
                af[kk][1] = __float_as_uint(x10);
                af[kk][2] = __float_as_uint(x01);
                af[kk][3] = __float_as_uint(x11);
            }
            sq0 = quad_sum_f32(sq0);
            sq1 = quad_sum_f32(sq1);
            q_rs0 = vr0 ? rsqrtf(sq0 * kInvD + cfg.rms_eps) : 0.0F;
            q_rs1 = vr1 ? rsqrtf(sq1 * kInvD + cfg.rms_eps) : 0.0F;
            if (t == 0) {
                if (r0 < kSmemRows) {
                    s_qrs[r0] = q_rs0;
                }
                if (r1 < kSmemRows) {
                    s_qrs[r1] = q_rs1;
                }
            }
#pragma unroll
            for (int kk = 0; kk < kKStepsD; ++kk) {
                const int c0 = kk * 8 + t;
                const int c1 = c0 + 4;
                const float g0 = s_qg[c0];
                const float g1 = s_qg[c1];
                af[kk][0] = vr0 ? cvt_tf32(__uint_as_float(af[kk][0]) * q_rs0 * g0) : 0U;
                af[kk][1] = vr1 ? cvt_tf32(__uint_as_float(af[kk][1]) * q_rs1 * g0) : 0U;
                af[kk][2] = vr0 ? cvt_tf32(__uint_as_float(af[kk][2]) * q_rs0 * g1) : 0U;
                af[kk][3] = vr1 ? cvt_tf32(__uint_as_float(af[kk][3]) * q_rs1 * g1) : 0U;
            }
        }

        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();

        // Normalize K_raw -> K_norm (pre-rounded to TF32) in-place inside s_m0[0..38][0..63].
        // Loop to kSmemRows (40 = multiple of 8 quads/warp) so quad_sum_f32 is warp-uniform.
        {
            const int q_id = tid >> 2;
            const int ql = tid & 3;
            const auto* kg4 = reinterpret_cast<const float4*>(s_kg);
#pragma unroll 1
            for (int r = q_id; r < kSmemRows; r += kQuads) {
                float k_rs = 0.0F;
                if constexpr (kHasRstd) {
                    k_rs = (r < kS) ? s_krs[r] : 0.0F;
                } else {
                    float sqk = 0.0F;
#pragma unroll
                    for (int blk = 0; blk < 4; ++blk) {
                        const float4 kv =
                            *reinterpret_cast<const float4*>(&s_m0[r][blk * 16 + ql * 4]);
                        sqk = fmaf(
                            kv.x,
                            kv.x,
                            fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, fmaf(kv.w, kv.w, sqk)))
                        );
                    }
                    sqk = quad_sum_f32(sqk);
                    k_rs = (r < kS) ? rsqrtf(sqk * kInvD + cfg.rms_eps) : 0.0F;
                    if (ql == 0) {
                        s_krs[r] = k_rs;
                    }
                }
                if (r < kS) {
#pragma unroll
                    for (int blk = 0; blk < 4; ++blk) {
                        const float4 kv =
                            *reinterpret_cast<const float4*>(&s_m0[r][blk * 16 + ql * 4]);
                        const float4 gv = kg4[blk * 4 + ql];
                        *reinterpret_cast<uint4*>(&s_m0[r][blk * 16 + ql * 4]) = make_uint4(
                            cvt_tf32(kv.x * k_rs * gv.x),
                            cvt_tf32(kv.y * k_rs * gv.y),
                            cvt_tf32(kv.z * k_rs * gv.z),
                            cvt_tf32(kv.w * k_rs * gv.w)
                        );
                    }
                }
            }
        }
        __syncthreads();

        // Compute P = exp(Q_norm @ K_norm^T * scale - lse) -> s_p (s_m0 holds TF32-rounded K_norm).
        const float lse0 = vr0 ? s_lse[r0] : 0.0F;
        const float lse1 = vr1 ? s_lse[r1] : 0.0F;
#pragma unroll 1
        for (int nt = 0; nt < kNTiles; ++nt) {
            float s0 = 0.0F;
            float s1 = 0.0F;
            float s2 = 0.0F;
            float s3 = 0.0F;
            const int kr = nt * 8 + g;
#pragma unroll
            for (int kk = 0; kk < kKStepsD; ++kk) {
                const U32 b0k = __float_as_uint(s_m0[kr][kk * 8 + t]);
                const U32 b1k = __float_as_uint(s_m0[kr][kk * 8 + t + 4]);
                mma_m16n8k8_tf32(
                    s0,
                    s1,
                    s2,
                    s3,
                    af[kk][0],
                    af[kk][1],
                    af[kk][2],
                    af[kk][3],
                    b0k,
                    b1k
                );
            }
            const int ce = nt * 8 + t * 2;
            const int co = ce + 1;
            if (r0 < kSmemRows) {
                s_p[r0][ce] = (vr0 && ce < kS) ? expf(s0 * kScale - lse0) : 0.0F;
                s_p[r0][co] = (vr0 && co < kS) ? expf(s1 * kScale - lse0) : 0.0F;
            }
            if (r1 < kSmemRows) {
                s_p[r1][ce] = (vr1 && ce < kS) ? expf(s2 * kScale - lse1) : 0.0F;
                s_p[r1][co] = (vr1 && co < kS) ? expf(s3 * kScale - lse1) : 0.0F;
            }
        }

        // Phase 1b: Fuse dG write + D_i reduction + dR fragment build (reusing af[8][4] regs).
        float di0 = 0.0F;
        float di1 = 0.0F;
        auto load_dr_elem = [&](bool ok, Sz n_row, Sz g_row, Sz c, float& di) -> U32 {
            if (!ok) {
                return 0U;
            }
            const float dout = __ldg(v.dout_gated + n_row + c);
            const float raw = __ldg(v.attn_raw + n_row + c);
            const float sig = fsig_f32(__ldg(v.qgkv + g_row + c));
            const float dr = dout * sig;
            v.dqgkv[g_row + c] = dout * raw * sig * (1.0F - sig);
            di = fmaf(dr, raw, di);
            return cvt_tf32(dr);
        };
#pragma unroll
        for (int kk = 0; kk < kKStepsD; ++kk) {
            const Sz c0 = sz(kk * 8 + t);
            const Sz c1 = sz(kk * 8 + t + 4);
            af[kk][0] = load_dr_elem(vr0, n0_row, g0_row, c0, di0);
            af[kk][1] = load_dr_elem(vr1, n1_row, g1_row, c0, di1);
            af[kk][2] = load_dr_elem(vr0, n0_row, g0_row, c1, di0);
            af[kk][3] = load_dr_elem(vr1, n1_row, g1_row, c1, di1);
        }
        di0 = quad_sum_f32(di0);
        di1 = quad_sum_f32(di1);

        // Phase 1c: dP = dR @ V^T, dS = P * (dP - D_i) * scale -> s_ds.
#pragma unroll 1
        for (int nt = 0; nt < kNTiles; ++nt) {
            float dp0 = 0.0F;
            float dp1 = 0.0F;
            float dp2 = 0.0F;
            float dp3 = 0.0F;
            const int vr = nt * 8 + g;
#pragma unroll
            for (int kk = 0; kk < kKStepsD; ++kk) {
                const U32 b0v = cvt_tf32(s_m1[vr][kk * 8 + t]);
                const U32 b1v = cvt_tf32(s_m1[vr][kk * 8 + t + 4]);
                mma_m16n8k8_tf32(
                    dp0,
                    dp1,
                    dp2,
                    dp3,
                    af[kk][0],
                    af[kk][1],
                    af[kk][2],
                    af[kk][3],
                    b0v,
                    b1v
                );
            }
            const int ce = nt * 8 + t * 2;
            const int co = ce + 1;
            if (r0 < kSmemRows) {
                s_ds[r0][ce] = (vr0 && ce < kS) ? (s_p[r0][ce] * (dp0 - di0) * kScale) : 0.0F;
                s_ds[r0][co] = (vr0 && co < kS) ? (s_p[r0][co] * (dp1 - di0) * kScale) : 0.0F;
            }
            if (r1 < kSmemRows) {
                s_ds[r1][ce] = (vr1 && ce < kS) ? (s_p[r1][ce] * (dp2 - di1) * kScale) : 0.0F;
                s_ds[r1][co] = (vr1 && co < kS) ? (s_p[r1][co] * (dp3 - di1) * kScale) : 0.0F;
            }
        }
        __syncwarp();

        // Phase 1d: Fused dQ_norm = dS @ K_norm -> QK-RMSNorm backward -> dqgkv(Q) & s_dqg.
        {
            float dq[kOTiles][4];
#pragma unroll
            for (int ot = 0; ot < kOTiles; ++ot) {
                dq[ot][0] = 0.0F;
                dq[ot][1] = 0.0F;
                dq[ot][2] = 0.0F;
                dq[ot][3] = 0.0F;
            }
            const int sr0 = (r0 < kSmemRows) ? r0 : (kSmemRows - 1);
            const int sr1 = (r1 < kSmemRows) ? r1 : (kSmemRows - 1);
#pragma unroll 1
            for (int kk = 0; kk < kKStepsS; ++kk) {
                const int c0 = kk * 8 + t;
                const int c1 = c0 + 4;
                const U32 a0 = vr0 ? cvt_tf32(s_ds[sr0][c0]) : 0U;
                const U32 a1 = vr1 ? cvt_tf32(s_ds[sr1][c0]) : 0U;
                const U32 a2 = vr0 ? cvt_tf32(s_ds[sr0][c1]) : 0U;
                const U32 a3 = vr1 ? cvt_tf32(s_ds[sr1][c1]) : 0U;
                const int kr_lo = kk * 8 + t;
                const int kr_hi = kr_lo + 4;
#pragma unroll
                for (int ot = 0; ot < kOTiles; ++ot) {
                    const int kc = ot * 8 + g;
                    const U32 b0k = __float_as_uint(s_m0[kr_lo][kc]);
                    const U32 b1k = __float_as_uint(s_m0[kr_hi][kc]);
                    mma_m16n8k8_tf32(
                        dq[ot][0],
                        dq[ot][1],
                        dq[ot][2],
                        dq[ot][3],
                        a0,
                        a1,
                        a2,
                        a3,
                        b0k,
                        b1k
                    );
                }
            }
            float dot0 = 0.0F;
            float dot1 = 0.0F;
#pragma unroll
            for (int ot = 0; ot < kOTiles; ++ot) {
                const int c = ot * 8 + t * 2;
                const float g0 = s_qg[c];
                const float g1 = s_qg[c + 1];
                if (vr0) {
                    const float2 x0 =
                        __ldg(reinterpret_cast<const float2*>(v.qgkv + q0_row + sz(c)));
                    dot0 = fmaf(dq[ot][0] * g0, x0.x, fmaf(dq[ot][1] * g1, x0.y, dot0));
                }
                if (vr1) {
                    const float2 x1 =
                        __ldg(reinterpret_cast<const float2*>(v.qgkv + q1_row + sz(c)));
                    dot1 = fmaf(dq[ot][2] * g0, x1.x, fmaf(dq[ot][3] * g1, x1.y, dot1));
                }
            }
            dot0 = quad_sum_f32(dot0);
            dot1 = quad_sum_f32(dot1);
            const float c0_sc = dot0 * q_rs0 * q_rs0 * q_rs0 * kInvD;
            const float c1_sc = dot1 * q_rs1 * q_rs1 * q_rs1 * kInvD;
#pragma unroll
            for (int ot = 0; ot < kOTiles; ++ot) {
                const int c = ot * 8 + t * 2;
                const float g0 = s_qg[c];
                const float g1 = s_qg[c + 1];
                float dg_e = 0.0F;
                float dg_o = 0.0F;
                if (vr0) {
                    const float2 x0 =
                        __ldg(reinterpret_cast<const float2*>(v.qgkv + q0_row + sz(c)));
                    *reinterpret_cast<float2*>(v.dqgkv + q0_row + sz(c)) = make_float2(
                        fmaf(dq[ot][0] * g0, q_rs0, -x0.x * c0_sc),
                        fmaf(dq[ot][1] * g1, q_rs0, -x0.y * c0_sc)
                    );
                    if (v.dq_gamma != nullptr) {
                        dg_e = fmaf(dq[ot][0], x0.x * q_rs0, dg_e);
                        dg_o = fmaf(dq[ot][1], x0.y * q_rs0, dg_o);
                    }
                }
                if (vr1) {
                    const float2 x1 =
                        __ldg(reinterpret_cast<const float2*>(v.qgkv + q1_row + sz(c)));
                    *reinterpret_cast<float2*>(v.dqgkv + q1_row + sz(c)) = make_float2(
                        fmaf(dq[ot][2] * g0, q_rs1, -x1.x * c1_sc),
                        fmaf(dq[ot][3] * g1, q_rs1, -x1.y * c1_sc)
                    );
                    if (v.dq_gamma != nullptr) {
                        dg_e = fmaf(dq[ot][2], x1.x * q_rs1, dg_e);
                        dg_o = fmaf(dq[ot][3], x1.y * q_rs1, dg_o);
                    }
                }
                if (v.dq_gamma != nullptr) {
                    dg_e = warp_col_sum_f32(dg_e);
                    dg_o = warp_col_sum_f32(dg_o);
                    if (g == 0) {
                        s_dqg[warp][c] += dg_e;
                        s_dqg[warp][c + 1] += dg_o;
                    }
                }
            }
        }

        __syncthreads();

        // Phase 2: Reload s_m0 <- Q_raw (cp.async) and s_m1 <- dR = dout * sigmoid(g).
        load_mat_f32_async<kStrideV>(&s_m0[0][0], v.qgkv, qo, qs);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        {
            constexpr int kChunksPerRow = kD / 4;
            constexpr int kTotalChunks = kSmemRows * kChunksPerRow;
#pragma unroll 1
            for (int i = tid; i < kTotalChunks; i += kThreads) {
                const int r = i >> 4;
                const int c4 = (i & 15) * 4;
                float4 drv = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
                if (r < kS) {
                    const Sz nor = no + sz(r) * w + sz(c4);
                    const Sz gor = go + sz(r) * qs + sz(c4);
                    const float4 dv = __ldg(reinterpret_cast<const float4*>(v.dout_gated + nor));
                    const float4 gv = __ldg(reinterpret_cast<const float4*>(v.qgkv + gor));
                    drv = make_float4(
                        dv.x * fsig_f32(gv.x),
                        dv.y * fsig_f32(gv.y),
                        dv.z * fsig_f32(gv.z),
                        dv.w * fsig_f32(gv.w)
                    );
                }
                *reinterpret_cast<float4*>(&s_m1[r][c4]) = drv;
            }
        }
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();

        // Normalize Q_raw -> Q_norm (pre-rounded to TF32) in-place inside s_m0[0..38][0..63].
        {
            const int q_id = tid >> 2;
            const int ql = tid & 3;
            const auto* qg4 = reinterpret_cast<const float4*>(s_qg);
#pragma unroll 1
            for (int r = q_id; r < kS; r += kQuads) {
                const float q_rs = s_qrs[r];
#pragma unroll
                for (int blk = 0; blk < 4; ++blk) {
                    const float4 qv = *reinterpret_cast<const float4*>(&s_m0[r][blk * 16 + ql * 4]);
                    const float4 gv = qg4[blk * 4 + ql];
                    *reinterpret_cast<uint4*>(&s_m0[r][blk * 16 + ql * 4]) = make_uint4(
                        cvt_tf32(qv.x * q_rs * gv.x),
                        cvt_tf32(qv.y * q_rs * gv.y),
                        cvt_tf32(qv.z * q_rs * gv.z),
                        cvt_tf32(qv.w * q_rs * gv.w)
                    );
                }
            }
        }
        __syncthreads();

        const int sk0 = (r0 < kSmemRows) ? r0 : (kSmemRows - 1);
        const int sk1 = (r1 < kSmemRows) ? r1 : (kSmemRows - 1);

        // Phase 2a: dV = P^T @ dR -> dqgkv(V), streamed one 8-col tile at a time (4 accum regs).
        {
            const Sz v0_row = vo + sz(r0) * qs;
            const Sz v1_row = vo + sz(r1) * qs;
#pragma unroll 1
            for (int ot = 0; ot < kOTiles; ++ot) {
                float dv0 = 0.0F;
                float dv1 = 0.0F;
                float dv2 = 0.0F;
                float dv3 = 0.0F;
                const int dc = ot * 8 + g;
#pragma unroll
                for (int kk = 0; kk < kKStepsS; ++kk) {
                    const int pr_lo = kk * 8 + t;
                    const int pr_hi = pr_lo + 4;
                    const U32 a0 = vr0 ? cvt_tf32(s_p[pr_lo][sk0]) : 0U;
                    const U32 a1 = vr1 ? cvt_tf32(s_p[pr_lo][sk1]) : 0U;
                    const U32 a2 = vr0 ? cvt_tf32(s_p[pr_hi][sk0]) : 0U;
                    const U32 a3 = vr1 ? cvt_tf32(s_p[pr_hi][sk1]) : 0U;
                    const U32 b0r = cvt_tf32(s_m1[pr_lo][dc]);
                    const U32 b1r = cvt_tf32(s_m1[pr_hi][dc]);
                    mma_m16n8k8_tf32(dv0, dv1, dv2, dv3, a0, a1, a2, a3, b0r, b1r);
                }
                const Sz c = sz(ot * 8 + t * 2);
                if (vr0) {
                    *reinterpret_cast<float2*>(v.dqgkv + v0_row + c) = make_float2(dv0, dv1);
                }
                if (vr1) {
                    *reinterpret_cast<float2*>(v.dqgkv + v1_row + c) = make_float2(dv2, dv3);
                }
            }
        }

        // Phase 2b: Fused dK_norm = dS^T @ Q_norm -> QK-RMSNorm backward -> dqgkv(K) & s_dkg.
        {
            float dk[kOTiles][4];
#pragma unroll
            for (int ot = 0; ot < kOTiles; ++ot) {
                dk[ot][0] = 0.0F;
                dk[ot][1] = 0.0F;
                dk[ot][2] = 0.0F;
                dk[ot][3] = 0.0F;
            }
#pragma unroll 1
            for (int kk = 0; kk < kKStepsS; ++kk) {
                const int sr_lo = kk * 8 + t;
                const int sr_hi = sr_lo + 4;
                const U32 a0 = vr0 ? cvt_tf32(s_ds[sr_lo][sk0]) : 0U;
                const U32 a1 = vr1 ? cvt_tf32(s_ds[sr_lo][sk1]) : 0U;
                const U32 a2 = vr0 ? cvt_tf32(s_ds[sr_hi][sk0]) : 0U;
                const U32 a3 = vr1 ? cvt_tf32(s_ds[sr_hi][sk1]) : 0U;
#pragma unroll
                for (int ot = 0; ot < kOTiles; ++ot) {
                    const int qc = ot * 8 + g;
                    const U32 b0q = __float_as_uint(s_m0[sr_lo][qc]);
                    const U32 b1q = __float_as_uint(s_m0[sr_hi][qc]);
                    mma_m16n8k8_tf32(
                        dk[ot][0],
                        dk[ot][1],
                        dk[ot][2],
                        dk[ot][3],
                        a0,
                        a1,
                        a2,
                        a3,
                        b0q,
                        b1q
                    );
                }
            }
            const Sz k0_row = ko + sz(r0) * qs;
            const Sz k1_row = ko + sz(r1) * qs;
            const float k_rs0 = vr0 ? s_krs[r0] : 0.0F;
            const float k_rs1 = vr1 ? s_krs[r1] : 0.0F;
            float dot0 = 0.0F;
            float dot1 = 0.0F;
#pragma unroll
            for (int ot = 0; ot < kOTiles; ++ot) {
                const int c = ot * 8 + t * 2;
                const float g0 = s_kg[c];
                const float g1 = s_kg[c + 1];
                if (vr0) {
                    const float2 x0 =
                        __ldg(reinterpret_cast<const float2*>(v.qgkv + k0_row + sz(c)));
                    dot0 = fmaf(dk[ot][0] * g0, x0.x, fmaf(dk[ot][1] * g1, x0.y, dot0));
                }
                if (vr1) {
                    const float2 x1 =
                        __ldg(reinterpret_cast<const float2*>(v.qgkv + k1_row + sz(c)));
                    dot1 = fmaf(dk[ot][2] * g0, x1.x, fmaf(dk[ot][3] * g1, x1.y, dot1));
                }
            }
            dot0 = quad_sum_f32(dot0);
            dot1 = quad_sum_f32(dot1);
            const float c0_sc = dot0 * k_rs0 * k_rs0 * k_rs0 * kInvD;
            const float c1_sc = dot1 * k_rs1 * k_rs1 * k_rs1 * kInvD;
#pragma unroll
            for (int ot = 0; ot < kOTiles; ++ot) {
                const int c = ot * 8 + t * 2;
                const float g0 = s_kg[c];
                const float g1 = s_kg[c + 1];
                float dg_e = 0.0F;
                float dg_o = 0.0F;
                if (vr0) {
                    const float2 x0 =
                        __ldg(reinterpret_cast<const float2*>(v.qgkv + k0_row + sz(c)));
                    *reinterpret_cast<float2*>(v.dqgkv + k0_row + sz(c)) = make_float2(
                        fmaf(dk[ot][0] * g0, k_rs0, -x0.x * c0_sc),
                        fmaf(dk[ot][1] * g1, k_rs0, -x0.y * c0_sc)
                    );
                    if (v.dk_gamma != nullptr) {
                        dg_e = fmaf(dk[ot][0], x0.x * k_rs0, dg_e);
                        dg_o = fmaf(dk[ot][1], x0.y * k_rs0, dg_o);
                    }
                }
                if (vr1) {
                    const float2 x1 =
                        __ldg(reinterpret_cast<const float2*>(v.qgkv + k1_row + sz(c)));
                    *reinterpret_cast<float2*>(v.dqgkv + k1_row + sz(c)) = make_float2(
                        fmaf(dk[ot][2] * g0, k_rs1, -x1.x * c1_sc),
                        fmaf(dk[ot][3] * g1, k_rs1, -x1.y * c1_sc)
                    );
                    if (v.dk_gamma != nullptr) {
                        dg_e = fmaf(dk[ot][2], x1.x * k_rs1, dg_e);
                        dg_o = fmaf(dk[ot][3], x1.y * k_rs1, dg_o);
                    }
                }
                if (v.dk_gamma != nullptr) {
                    dg_e = warp_col_sum_f32(dg_e);
                    dg_o = warp_col_sum_f32(dg_o);
                    if (g == 0) {
                        s_dkg[warp][c] += dg_e;
                        s_dkg[warp][c + 1] += dg_o;
                    }
                }
            }
        }

        if (b + b_stride < cfg.batch) {
            __syncthreads();
        }
    }

    if (v.dq_gamma != nullptr || v.dk_gamma != nullptr) {
        __syncthreads();
        if (tid < kD) {
            const Sz ho = sz(h) * sz(kD);
            if (v.dq_gamma != nullptr) {
                const float tot = s_dqg[0][tid] + s_dqg[1][tid] + s_dqg[2][tid];
                if (tot != 0.0F) {
                    atomicAdd(v.dq_gamma + ho + sz(tid), tot);
                }
            }
            if (v.dk_gamma != nullptr) {
                const float tot = s_dkg[0][tid] + s_dkg[1][tid] + s_dkg[2][tid];
                if (tot != 0.0F) {
                    atomicAdd(v.dk_gamma + ho + sz(tid), tot);
                }
            }
        }
    }
}

}  // namespace

bool try_launch_v71_attn_g1_fused_qk_bwd_tf32_h100(
    const AttnG1FusedQkTf32Config& cfg,
    const AttnG1FusedQkTf32BwdViews& v,
    cudaStream_t stream
) {
    const bool ok = (cfg.batch > 0) && (cfg.seq_len == kS) && (cfg.heads > 0) &&
        (cfg.head_dim == kD) && (v.qgkv != nullptr) && (v.q_gamma != nullptr) &&
        (v.k_gamma != nullptr) && (v.attn_raw != nullptr) && (v.lse != nullptr) &&
        (v.dout_gated != nullptr) && (v.dqgkv != nullptr) && is_al(v.qgkv, 15U) &&
        is_al(v.q_gamma, 15U) && is_al(v.k_gamma, 15U) && is_al(v.attn_raw, 15U) &&
        is_al(v.dout_gated, 15U) && is_al(v.dqgkv, 15U);
    if (!ok) {
        return false;
    }
    // Launch exactly 1 full resident wave (5 CTAs/SM -> 570 CTAs on 114-SM H100 PCIe ->
    // 71 * 8 = 568 CTAs) so persistent bwd never spills into a 19%-occupied 2nd wave!
    const int max_wave_ctas = std::max(1, detail::query_cur_bwd_sm_count() * 5);
    const int b_ctas = std::min(cfg.batch, std::max(1, max_wave_ctas / cfg.heads));
    const dim3 grid(static_cast<unsigned int>(b_ctas), static_cast<unsigned int>(cfg.heads), 1U);
    if (v.q_rstd != nullptr && v.k_rstd != nullptr) {
        v71_attn_g1_fused_qk_bwd_tf32_h100_kernel<true>
            <<<grid, static_cast<unsigned int>(kThreads), 0U, stream>>>(cfg, v);
    } else {
        v71_attn_g1_fused_qk_bwd_tf32_h100_kernel<false>
            <<<grid, static_cast<unsigned int>(kThreads), 0U, stream>>>(cfg, v);
    }
    return true;
}

}  // namespace hydra3::v71::kernels
