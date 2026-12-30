#include "fwd_common_detail.cuh"

namespace hydra3::v72 {

__device__ __forceinline__ V72PayoffVec
dev_payoff_vec(V72UtilityMode mode, float uma_lambda) noexcept {
    if (mode == V72UtilityMode::ArenaPlackettLuce) {
        return V72PayoffVec{{1.0F, 0.6F, 0.0F, -1.2F}};
    }
    if (mode == V72UtilityMode::MeanRank) {
        return V72PayoffVec{{1.0F, 1.0F / 3.0F, -1.0F / 3.0F, -1.0F}};
    }
    return V72PayoffVec{{1.0F, 0.5F, 0.0F, -(uma_lambda / 6.0F)}};
}

__global__ void __launch_bounds__(256, 4) v72_dist_q_rank4_reprice_per_lane_kernel(
    DistQRepricePerLaneArgs a
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int b = static_cast<int>(blockIdx.x) * 8 + warp;
    if (b >= a.batch) {
        return;
    }
    const int lc = static_cast<int>(a.legal_count[b]);
    if (lc <= 0) {
        return;
    }
    const int off = static_cast<int>(a.offsets[b]);
    const V72PayoffVec pv = dev_payoff_vec(a.u_mode, a.lane_lambda[b]);
    for (int k = lane; k < lc; k += 32) {
        const int c = off + k;
        const float* z = a.q_rk4_logits + static_cast<Sz>(c) * 4U;
        const float z0 = z[0];
        const float z1 = z[1];
        const float z2 = z[2];
        const float z3 = z[3];
        const float mx = fmaxf(fmaxf(z0, z1), fmaxf(z2, z3));
        const float e0 = expf(z0 - mx);
        const float e1 = expf(z1 - mx);
        const float e2 = expf(z2 - mx);
        const float e3 = expf(z3 - mx);
        const float inv = 1.0F / fmaxf(e0 + e1 + e2 + e3, 1.0e-30F);
        a.q_out[c] = (e0 * pv.u[0] + e1 * pv.u[1] + e2 * pv.u[2] + e3 * pv.u[3]) * inv;
    }
}

__global__ void __launch_bounds__(256, 4) v72_dist_q_rank4_reprice_all4_per_lane_kernel(
    DistQRepriceAll4PerLaneArgs a
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int b = static_cast<int>(blockIdx.x) * 8 + warp;
    if (b >= a.batch) {
        return;
    }
    const int lc = static_cast<int>(a.legal_count[b]);
    if (lc <= 0) {
        return;
    }
    const int off = static_cast<int>(a.offsets[b]);
    const V72PayoffVec pv = dev_payoff_vec(a.u_mode, a.lane_lambda[b]);
    for (int k = lane; k < lc; k += 32) {
        const int c = off + k;
        float* dst = a.q4_rel_out + static_cast<Sz>(c) * 4U;
        dst[0] = a.q_act[c];
        const float* zbase = a.q_opp_rk4_logits + static_cast<Sz>(c) * 12U;
#pragma unroll
        for (int opp = 0; opp < 3; ++opp) {
            const float* z = zbase + opp * 4;
            const float z0 = z[0];
            const float z1 = z[1];
            const float z2 = z[2];
            const float z3 = z[3];
            const float mx = fmaxf(fmaxf(z0, z1), fmaxf(z2, z3));
            const float e0 = expf(z0 - mx);
            const float e1 = expf(z1 - mx);
            const float e2 = expf(z2 - mx);
            const float e3 = expf(z3 - mx);
            const float inv = 1.0F / fmaxf(e0 + e1 + e2 + e3, 1.0e-30F);
            dst[1 + opp] = (e0 * pv.u[0] + e1 * pv.u[1] + e2 * pv.u[2] + e3 * pv.u[3]) * inv;
        }
    }
}

// Reprices per-action 4-rank logits [TC, 4] via softmax(z) . payoff.u -> Q_u [TC] (STACK: 0).
__global__ void __launch_bounds__(256, 4) v72_dist_q_rank4_reprice_kernel(
    const float* q_rk4_logits,
    float* q_out,
    int total_cands,
    V72PayoffVec payoff
) {
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (c >= total_cands) {
        return;
    }
    const float* z = q_rk4_logits + static_cast<Sz>(c) * 4U;
    const float z0 = z[0];
    const float z1 = z[1];
    const float z2 = z[2];
    const float z3 = z[3];
    const float mx = fmaxf(fmaxf(z0, z1), fmaxf(z2, z3));
    const float e0 = expf(z0 - mx);
    const float e1 = expf(z1 - mx);
    const float e2 = expf(z2 - mx);
    const float e3 = expf(z3 - mx);
    const float inv = 1.0F / fmaxf(e0 + e1 + e2 + e3, 1.0e-30F);
    q_out[c] = (e0 * payoff.u[0] + e1 * payoff.u[1] + e2 * payoff.u[2] + e3 * payoff.u[3]) * inv;
}

// VR-1C: combines acting-seat Q [TC] and 3-opp rank4 logits [TC, 12] -> [TC, 4] repriced Q_rel.
__global__ void __launch_bounds__(256, 4) v72_dist_q_rank4_reprice_all4_kernel(
    const float* q_act,
    const float* q_opp_rk4_logits,
    float* q4_rel_out,
    int total_cands,
    V72PayoffVec payoff
) {
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (c >= total_cands) {
        return;
    }
    float* dst = q4_rel_out + static_cast<Sz>(c) * 4U;
    dst[0] = q_act[c];
    const float* zbase = q_opp_rk4_logits + static_cast<Sz>(c) * 12U;
#pragma unroll
    for (int opp = 0; opp < 3; ++opp) {
        const float* z = zbase + opp * 4;
        const float z0 = z[0];
        const float z1 = z[1];
        const float z2 = z[2];
        const float z3 = z[3];
        const float mx = fmaxf(fmaxf(z0, z1), fmaxf(z2, z3));
        const float e0 = expf(z0 - mx);
        const float e1 = expf(z1 - mx);
        const float e2 = expf(z2 - mx);
        const float e3 = expf(z3 - mx);
        const float inv = 1.0F / fmaxf(e0 + e1 + e2 + e3, 1.0e-30F);
        dst[1 + opp] =
            (e0 * payoff.u[0] + e1 * payoff.u[1] + e2 * payoff.u[2] + e3 * payoff.u[3]) * inv;
    }
}

__device__ __forceinline__ float b1_dot4(float4 a, float4 b) noexcept {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}

// Builds B1_CD1 [B, 4, 37] logits from seat_p [B, 4, R_b] (opp1, opp2, opp3, glob)
// and tile_p [B, 37, R_b] (34 standard tiles + 3 red5 slots from tiles 4, 13, 22).
// 1 CTA (4 warps = 128 threads) per game: cooperatively caches seat_p[4][128] (2 KiB SMEM) once
// with coalesced float4 loads, holds each lane's 4 seat slices in registers, and streams tile_p
// once with 2-tile unrolled float4 loads across all 37 tiles.
__global__ void __launch_bounds__(128, 6) v72_b1_bilinear_fwd_kernel(
    const float* __restrict__ seat_p,  // [B, 4, 128]
    const float* __restrict__ tile_p,  // [B, 37, 128]
    const float* __restrict__ b1_bias,  // [4, 37]
    float* __restrict__ logits_out,  // [B, 4, 37]
    int batch
) {
    static_assert(
        kV72BeliefRank == 128,
        "v72_b1_bilinear_fwd_kernel requires kV72BeliefRank == 128"
    );
    const int b = static_cast<int>(blockIdx.x);
    if (b >= batch) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    constexpr int kR = kV72BeliefRank;
    constexpr int kR4 = kR / 4;
    const float scale = rsqrtf(static_cast<float>(kR));

    const float4* sp4 = reinterpret_cast<const float4*>(seat_p + static_cast<Sz>(b) * 4U * kR);
    const float4* tp4 = reinterpret_cast<const float4*>(tile_p + static_cast<Sz>(b) * 37U * kR);
    float* out = logits_out + static_cast<Sz>(b) * 148U;

    __shared__ float4 s_sp[4][kR4];
    s_sp[warp][lane] = __ldg(sp4 + warp * kR4 + lane);
    __syncthreads();

    const float4 sp0 = s_sp[0][lane];
    const float4 sp1 = s_sp[1][lane];
    const float4 sp2 = s_sp[2][lane];
    const float4 sp3 = s_sp[3][lane];

#pragma unroll 1
    for (int base = 0; base < 32; base += 8) {
        const int f_a = base + warp;
        const int f_b = base + 4 + warp;
        const float4 t_a = __ldg(tp4 + f_a * kR4 + lane);
        const float4 t_b = __ldg(tp4 + f_b * kR4 + lane);
        float a0 = b1_dot4(sp0, t_a);
        float a1 = b1_dot4(sp1, t_a);
        float a2 = b1_dot4(sp2, t_a);
        float a3 = b1_dot4(sp3, t_a);
        float b0 = b1_dot4(sp0, t_b);
        float b1 = b1_dot4(sp1, t_b);
        float b2 = b1_dot4(sp2, t_b);
        float b3 = b1_dot4(sp3, t_b);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a0 += __shfl_down_sync(0xFFFFFFFFU, a0, off);
            a1 += __shfl_down_sync(0xFFFFFFFFU, a1, off);
            a2 += __shfl_down_sync(0xFFFFFFFFU, a2, off);
            a3 += __shfl_down_sync(0xFFFFFFFFU, a3, off);
            b0 += __shfl_down_sync(0xFFFFFFFFU, b0, off);
            b1 += __shfl_down_sync(0xFFFFFFFFU, b1, off);
            b2 += __shfl_down_sync(0xFFFFFFFFU, b2, off);
            b3 += __shfl_down_sync(0xFFFFFFFFU, b3, off);
        }
        if (lane == 0) {
            out[0 * 37 + f_a] = a0 * scale + __ldg(b1_bias + 0 * 37 + f_a);
            out[1 * 37 + f_a] = a1 * scale + __ldg(b1_bias + 1 * 37 + f_a);
            out[2 * 37 + f_a] = a2 * scale + __ldg(b1_bias + 2 * 37 + f_a);
            out[3 * 37 + f_a] = a3 * scale + __ldg(b1_bias + 3 * 37 + f_a);
            out[0 * 37 + f_b] = b0 * scale + __ldg(b1_bias + 0 * 37 + f_b);
            out[1 * 37 + f_b] = b1 * scale + __ldg(b1_bias + 1 * 37 + f_b);
            out[2 * 37 + f_b] = b2 * scale + __ldg(b1_bias + 2 * 37 + f_b);
            out[3 * 37 + f_b] = b3 * scale + __ldg(b1_bias + 3 * 37 + f_b);
        }
    }

    for (int f = 32 + warp; f < 37; f += 4) {
        const float4 t = __ldg(tp4 + f * kR4 + lane);
        float a0 = b1_dot4(sp0, t);
        float a1 = b1_dot4(sp1, t);
        float a2 = b1_dot4(sp2, t);
        float a3 = b1_dot4(sp3, t);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a0 += __shfl_down_sync(0xFFFFFFFFU, a0, off);
            a1 += __shfl_down_sync(0xFFFFFFFFU, a1, off);
            a2 += __shfl_down_sync(0xFFFFFFFFU, a2, off);
            a3 += __shfl_down_sync(0xFFFFFFFFU, a3, off);
        }
        if (lane == 0) {
            out[0 * 37 + f] = a0 * scale + __ldg(b1_bias + 0 * 37 + f);
            out[1 * 37 + f] = a1 * scale + __ldg(b1_bias + 1 * 37 + f);
            out[2 * 37 + f] = a2 * scale + __ldg(b1_bias + 2 * 37 + f);
            out[3 * 37 + f] = a3 * scale + __ldg(b1_bias + 3 * 37 + f);
        }
    }
}

}  // namespace hydra3::v72
