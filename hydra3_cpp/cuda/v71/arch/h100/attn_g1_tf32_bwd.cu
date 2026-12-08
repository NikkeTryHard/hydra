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

// Hopper TF32 Tensor Core G1 FlashAttention Backward (T=39, HD=64, pure FP32 I/O):
//   - 3 warps (96 threads), 36.0 KiB SMEM -> 6 CTAs/SM on H100 (fits 48 KiB static SMEM on sm_120).
//   - Phase 1: Q@K^T -> P -> s_p, fused dG + D_i + dR@V^T -> dS -> s_ds, dQ = dS@K.
//   - Phase 2: reload s_m0 <- Q, s_m1 <- dR; dV = P^T@dR (0 bank conflicts), dK = dS^T@Q (0 bank
//     conflicts).
//   - Register-partitioned phases keep live register count ~52 -> STACK: 0 guaranteed.
__global__ __launch_bounds__(kThreads, 6) void v71_attn_g1_bwd_tf32_tc_h100_kernel(
    AttnG1Config cfg,
    AttnG1BwdViews v
) {
    alignas(16) __shared__ float s_m0[kSmemRows][kStrideV];
    alignas(16) __shared__ float s_m1[kSmemRows][kStrideV];
    alignas(16) __shared__ float s_p[kSmemRows][kStrideP];
    alignas(16) __shared__ float s_ds[kSmemRows][kStrideP];
    __shared__ float s_lse[kSmemRows];

    const HeadLayout l = make_head_layout(cfg.heads);
    const Sz qs = 4U * l.w;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int r0 = warp * 16 + g;
    const int r1 = r0 + 8;
    const bool vr0 = (r0 < kS);
    const bool vr1 = (r1 < kS);

    load_mat_f32_async<kStrideV>(&s_m0[0][0], v.k_norm, l.no, l.w);
    load_mat_f32_async<kStrideV>(&s_m1[0][0], v.qgkv, l.vo, qs);
    asm volatile("cp.async.commit_group;\n" ::: "memory");
    if (tid < kSmemRows) {
        s_lse[tid] = (tid < kS) ? __ldg(v.lse + l.lo + sz(tid)) : 0.0F;
    }

    // Phase 1a: Load Q into regs overlapped with cp.async, compute P = exp(Q@K^T*scale - lse) ->
    // s_p.
    U32 af[kKStepsD][4];
    const Sz n0_row = l.no + sz(r0) * l.w;
    const Sz n1_row = l.no + sz(r1) * l.w;
#pragma unroll
    for (int kk = 0; kk < kKStepsD; ++kk) {
        const Sz c0 = sz(kk * 8 + t);
        const Sz c1 = sz(kk * 8 + t + 4);
        af[kk][0] = vr0 ? cvt_tf32(__ldg(v.q_norm + n0_row + c0)) : 0U;
        af[kk][1] = vr1 ? cvt_tf32(__ldg(v.q_norm + n1_row + c0)) : 0U;
        af[kk][2] = vr0 ? cvt_tf32(__ldg(v.q_norm + n0_row + c1)) : 0U;
        af[kk][3] = vr1 ? cvt_tf32(__ldg(v.q_norm + n1_row + c1)) : 0U;
    }

    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();

    const float lse0 = vr0 ? s_lse[r0] : 0.0F;
    const float lse1 = vr1 ? s_lse[r1] : 0.0F;
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
        float s0 = 0.0F;
        float s1 = 0.0F;
        float s2 = 0.0F;
        float s3 = 0.0F;
        const int kr = nt * 8 + g;
#pragma unroll
        for (int kk = 0; kk < kKStepsD; ++kk) {
            const U32 b0 = cvt_tf32(s_m0[kr][kk * 8 + t]);
            const U32 b1 = cvt_tf32(s_m0[kr][kk * 8 + t + 4]);
            mma_m16n8k8_tf32(s0, s1, s2, s3, af[kk][0], af[kk][1], af[kk][2], af[kk][3], b0, b1);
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

    // Phase 1b: Fuse dG write + D_i reduction + dR fragment build (reusing af[8][4] regs!).
    const Sz g0_row = l.go + sz(r0) * qs;
    const Sz g1_row = l.go + sz(r1) * qs;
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
        if (v.dqgkv != nullptr) {
            v.dqgkv[g_row + c] = dout * raw * sig * (1.0F - sig);
        }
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
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
        float dp0 = 0.0F;
        float dp1 = 0.0F;
        float dp2 = 0.0F;
        float dp3 = 0.0F;
        const int vr = nt * 8 + g;
#pragma unroll
        for (int kk = 0; kk < kKStepsD; ++kk) {
            const U32 b0 = cvt_tf32(s_m1[vr][kk * 8 + t]);
            const U32 b1 = cvt_tf32(s_m1[vr][kk * 8 + t + 4]);
            mma_m16n8k8_tf32(
                dp0,
                dp1,
                dp2,
                dp3,
                af[kk][0],
                af[kk][1],
                af[kk][2],
                af[kk][3],
                b0,
                b1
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

    // Phase 1d: dQ = dS @ K (using K still live in s_m0[40][72], 0 bank conflicts on K).
    if (v.dq_norm != nullptr) {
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
#pragma unroll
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
                const U32 b0 = cvt_tf32(s_m0[kr_lo][kc]);
                const U32 b1 = cvt_tf32(s_m0[kr_hi][kc]);
                mma_m16n8k8_tf32(
                    dq[ot][0],
                    dq[ot][1],
                    dq[ot][2],
                    dq[ot][3],
                    a0,
                    a1,
                    a2,
                    a3,
                    b0,
                    b1
                );
            }
        }
#pragma unroll
        for (int ot = 0; ot < kOTiles; ++ot) {
            const Sz c = sz(ot * 8 + t * 2);
            if (vr0) {
                *reinterpret_cast<float2*>(v.dq_norm + n0_row + c) =
                    make_float2(dq[ot][0], dq[ot][1]);
            }
            if (vr1) {
                *reinterpret_cast<float2*>(v.dq_norm + n1_row + c) =
                    make_float2(dq[ot][2], dq[ot][3]);
            }
        }
    }

    __syncthreads();

    // Phase 2: Reload s_m0 <- Q (cp.async) and s_m1 <- dR = dout * sigmoid(g) (coalesced float4).
    load_mat_f32_async<kStrideV>(&s_m0[0][0], v.q_norm, l.no, l.w);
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
                const Sz no = l.no + sz(r) * l.w + sz(c4);
                const Sz go = l.go + sz(r) * qs + sz(c4);
                const float4 dv = __ldg(reinterpret_cast<const float4*>(v.dout_gated + no));
                const float4 gv = __ldg(reinterpret_cast<const float4*>(v.qgkv + go));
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

    const int sk0 = (r0 < kSmemRows) ? r0 : (kSmemRows - 1);
    const int sk1 = (r1 < kSmemRows) ? r1 : (kSmemRows - 1);

    // Phase 2a: dV = P^T @ dR (0 bank conflicts on both s_p and s_m1).
    if (v.dqgkv != nullptr) {
        float dv[kOTiles][4];
#pragma unroll
        for (int ot = 0; ot < kOTiles; ++ot) {
            dv[ot][0] = 0.0F;
            dv[ot][1] = 0.0F;
            dv[ot][2] = 0.0F;
            dv[ot][3] = 0.0F;
        }
#pragma unroll
        for (int kk = 0; kk < kKStepsS; ++kk) {
            const int pr_lo = kk * 8 + t;
            const int pr_hi = pr_lo + 4;
            const U32 a0 = vr0 ? cvt_tf32(s_p[pr_lo][sk0]) : 0U;
            const U32 a1 = vr1 ? cvt_tf32(s_p[pr_lo][sk1]) : 0U;
            const U32 a2 = vr0 ? cvt_tf32(s_p[pr_hi][sk0]) : 0U;
            const U32 a3 = vr1 ? cvt_tf32(s_p[pr_hi][sk1]) : 0U;
#pragma unroll
            for (int ot = 0; ot < kOTiles; ++ot) {
                const int dc = ot * 8 + g;
                const U32 b0 = cvt_tf32(s_m1[pr_lo][dc]);
                const U32 b1 = cvt_tf32(s_m1[pr_hi][dc]);
                mma_m16n8k8_tf32(
                    dv[ot][0],
                    dv[ot][1],
                    dv[ot][2],
                    dv[ot][3],
                    a0,
                    a1,
                    a2,
                    a3,
                    b0,
                    b1
                );
            }
        }
        const Sz v0_row = l.vo + sz(r0) * qs;
        const Sz v1_row = l.vo + sz(r1) * qs;
#pragma unroll
        for (int ot = 0; ot < kOTiles; ++ot) {
            const Sz c = sz(ot * 8 + t * 2);
            if (vr0) {
                *reinterpret_cast<float2*>(v.dqgkv + v0_row + c) =
                    make_float2(dv[ot][0], dv[ot][1]);
            }
            if (vr1) {
                *reinterpret_cast<float2*>(v.dqgkv + v1_row + c) =
                    make_float2(dv[ot][2], dv[ot][3]);
            }
        }
    }

    // Phase 2b: dK = dS^T @ Q (0 bank conflicts on both s_ds and s_m0).
    if (v.dk_norm != nullptr) {
        float dk[kOTiles][4];
#pragma unroll
        for (int ot = 0; ot < kOTiles; ++ot) {
            dk[ot][0] = 0.0F;
            dk[ot][1] = 0.0F;
            dk[ot][2] = 0.0F;
            dk[ot][3] = 0.0F;
        }
#pragma unroll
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
                const U32 b0 = cvt_tf32(s_m0[sr_lo][qc]);
                const U32 b1 = cvt_tf32(s_m0[sr_hi][qc]);
                mma_m16n8k8_tf32(
                    dk[ot][0],
                    dk[ot][1],
                    dk[ot][2],
                    dk[ot][3],
                    a0,
                    a1,
                    a2,
                    a3,
                    b0,
                    b1
                );
            }
        }
#pragma unroll
        for (int ot = 0; ot < kOTiles; ++ot) {
            const Sz c = sz(ot * 8 + t * 2);
            if (vr0) {
                *reinterpret_cast<float2*>(v.dk_norm + n0_row + c) =
                    make_float2(dk[ot][0], dk[ot][1]);
            }
            if (vr1) {
                *reinterpret_cast<float2*>(v.dk_norm + n1_row + c) =
                    make_float2(dk[ot][2], dk[ot][3]);
            }
        }
    }
}

}  // namespace

bool try_launch_v71_attn_g1_bwd_tf32_h100(
    const AttnG1Config& cfg,
    const AttnG1BwdViews& v,
    cudaStream_t stream
) {
    const bool ok = (cfg.batch > 0) && (cfg.seq_len == kS) && (cfg.heads > 0) &&
        (cfg.head_dim == kD) && (v.q_norm != nullptr) && (v.k_norm != nullptr) &&
        (v.qgkv != nullptr) && (v.attn_raw != nullptr) && (v.lse != nullptr) &&
        (v.dout_gated != nullptr) && is_al(v.q_norm, 15U) && is_al(v.k_norm, 15U) &&
        is_al(v.qgkv, 15U) && is_al(v.attn_raw, 15U) && is_al(v.dout_gated, 15U) &&
        is_al(v.dq_norm, 7U) && is_al(v.dk_norm, 7U) && is_al(v.dqgkv, 7U);
    if (!ok) {
        return false;
    }
    const auto grid = static_cast<unsigned int>(cfg.batch * cfg.heads);
    v71_attn_g1_bwd_tf32_tc_h100_kernel<<<grid, static_cast<unsigned int>(kThreads), 0U, stream>>>(
        cfg,
        v
    );
    return true;
}

}  // namespace hydra3::v71::kernels
