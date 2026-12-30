#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "hydra3/v72/arch/gh200_opt.hpp"
#include "v72/arch/gh200/detail/gh200_ptx.cuh"
#include "v72_gh200_heads_detail.cuh"

namespace hydra3::v72::gh200 {
using namespace heads_detail;
namespace ptx = hydra3::v72::gh200::detail;

// 1A-256. 1-Read SMEM-Cached Exact W=256 PMA-4 Forward (1 CTA/state, 4 warps = 4 seeds)
//         16 lanes x 2 uint4 = 256 exact on dot product AND 32 lanes x 1 uint4 = 256 exact
//         on weighted sum -> 0% dead lanes on EVERY phase, 20.6 KiB SMEM, STACK: 0!
__global__ void __launch_bounds__(kPmaThreads, 6) v72_pma4_pool_fwd_gh200_w256_kernel(
    Pma4V72Config cfg,
    Pma4V72FwdViews v
) {
    __shared__ uint4 s_enc[40][32];  // 20,480 B (10 CTAs/SM on Hopper 228 KiB, 4 on non-Hopper)
    __shared__ float s_attn[kV72PmaSeeds][40];

    const int b = static_cast<int>(blockIdx.x);
    if (b >= cfg.batch) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;  // 1 warp per seed s = 0..3
    const int lane = tid & 31;
    const int seq = cfg.seq_len;
    const auto* enc_b = reinterpret_cast<const uint4*>(
        v.encoded + static_cast<Sz>(b) * static_cast<Sz>(seq) * 256U
    );

    // Coalesced single DRAM read of entire [seq, 256] state into SMEM (zero div/mod).
    const int total_u4 = seq * 32;
    for (int i = tid; i < total_u4; i += kPmaThreads) {
        s_enc[i >> 5][i & 31] = enc_b[i];
    }
    __syncthreads();

    const int hw = lane >> 4;  // 0..1 (2 tokens at a time per warp)
    const int hl = lane & 15;  // 0..15 (16 lanes x 2 uint4s = 256 exact)
    const auto* seed_p = reinterpret_cast<const uint4*>(v.seeds + static_cast<Sz>(warp) * 256U);
    const uint4 q0 = seed_p[hl];
    const uint4 q1 = seed_p[hl + 16];
    constexpr float kInvSqrt256 = 0.0625F;

    for (int t0 = 0; t0 < seq; t0 += 2) {
        const int t = t0 + hw;
        float dot = 0.0F;
        if (t < seq) {
            dot = dot_u4_bf16(q0, s_enc[t][hl]) + dot_u4_bf16(q1, s_enc[t][hl + 16]);
        }
        dot = half_warp_sum(dot);
        if (t < seq && hl == 0) {
            s_attn[warp][t] = dot * kInvSqrt256;
        }
    }
    __syncwarp();

    float mx = -INFINITY;
    for (int t = lane; t < seq; t += 32) {
        mx = fmaxf(mx, s_attn[warp][t]);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(kFullMask, mx, off));
    }
    float sm = 0.0F;
    for (int t = lane; t < seq; t += 32) {
        const float e = __expf(s_attn[warp][t] - mx);
        s_attn[warp][t] = e;
        sm += e;
    }
    const float inv_sm = __frcp_rn(warp_sum(sm));
    const Sz aoff = (static_cast<Sz>(b) * static_cast<Sz>(kV72PmaSeeds) + static_cast<Sz>(warp)) *
        static_cast<Sz>(seq);
    for (int t = lane; t < seq; t += 32) {
        const float a = s_attn[warp][t] * inv_sm;
        s_attn[warp][t] = a;
        if (v.attn_w_out != nullptr) {
            v.attn_w_out[aoff + static_cast<Sz>(t)] = a;
        }
    }
    __syncwarp();

    // 32 lanes x 1 uint4 = 256 exact -> zero loop, 0% dead lanes, zero second DRAM read!
    Bf16* dst_b = v.pooled_out +
        (static_cast<Sz>(b) * static_cast<Sz>(kV72PmaSeeds) + static_cast<Sz>(warp)) * 256U;
    float o[8]{};
    for (int t = 0; t < seq; ++t) {
        const float a = s_attn[warp][t];
        const uint4 xv = s_enc[t][lane];
        const float2 x0 = u32_to_f2(xv.x);
        const float2 x1 = u32_to_f2(xv.y);
        const float2 x2 = u32_to_f2(xv.z);
        const float2 x3 = u32_to_f2(xv.w);
        o[0] = fmaf(a, x0.x, o[0]);
        o[1] = fmaf(a, x0.y, o[1]);
        o[2] = fmaf(a, x1.x, o[2]);
        o[3] = fmaf(a, x1.y, o[3]);
        o[4] = fmaf(a, x2.x, o[4]);
        o[5] = fmaf(a, x2.y, o[5]);
        o[6] = fmaf(a, x3.x, o[6]);
        o[7] = fmaf(a, x3.y, o[7]);
    }
    const uint4 out_v = make_uint4(
        f2_to_u32(o[0], o[1]),
        f2_to_u32(o[2], o[3]),
        f2_to_u32(o[4], o[5]),
        f2_to_u32(o[6], o[7])
    );
    ptx::st_global_v4_u32(dst_b + lane * 8, out_v);
}

// 1A. 1-Read SMEM-Cached Exact W=384 PMA-4 Forward (1 CTA/state, 4 warps = 4 seeds)
//     Reads encoded[39, 384] ONCE into 30 KB SMEM (half DRAM reads, 4x CTAs/SM vs Pass-1)!
__global__ void __launch_bounds__(kPmaThreads, 5) v72_pma4_pool_fwd_gh200_w384_kernel(
    Pma4V72Config cfg,
    Pma4V72FwdViews v
) {
    __shared__ uint4 s_enc[40][48];  // 30,720 B (fits 7 CTAs/SM on Hopper 228 KiB, 3 on sm_120)
    __shared__ float s_attn[kV72PmaSeeds][40];

    const int b = static_cast<int>(blockIdx.x);
    if (b >= cfg.batch) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;  // 1 warp per seed s = 0..3
    const int lane = tid & 31;
    const int seq = cfg.seq_len;
    const auto* enc_b = reinterpret_cast<const uint4*>(
        v.encoded + static_cast<Sz>(b) * static_cast<Sz>(seq) * 384U
    );

    // Coalesced single DRAM read of entire [seq, 384] state into SMEM!
    const int total_u4 = seq * 48;
    for (int i = tid; i < total_u4; i += kPmaThreads) {
        const int t = i / 48;
        const int c = i - t * 48;
        s_enc[t][c] = enc_b[i];
    }
    __syncthreads();

    const int hw = lane >> 4;  // 0..1 (2 tokens at a time per warp!)
    const int hl = lane & 15;  // 0..15 (16 lanes x 3 uint4s = 384 exact!)
    const auto* seed_p = reinterpret_cast<const uint4*>(v.seeds + static_cast<Sz>(warp) * 384U);
    const uint4 q0 = seed_p[hl];
    const uint4 q1 = seed_p[hl + 16];
    const uint4 q2 = seed_p[hl + 32];
    const float inv_sqrt_w = rsqrtf(384.0F);

    for (int t0 = 0; t0 < seq; t0 += 2) {
        const int t = t0 + hw;
        float dot = 0.0F;
        if (t < seq) {
            dot = dot_u4_bf16(q0, s_enc[t][hl]) + dot_u4_bf16(q1, s_enc[t][hl + 16]) +
                dot_u4_bf16(q2, s_enc[t][hl + 32]);
        }
        dot = half_warp_sum(dot);
        if (t < seq && hl == 0) {
            s_attn[warp][t] = dot * inv_sqrt_w;
        }
    }
    __syncwarp();

    // Warp-parallel softmax over seq <= 40 (lanes 0..31)
    float mx = -INFINITY;
    for (int t = lane; t < seq; t += 32) {
        mx = fmaxf(mx, s_attn[warp][t]);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(kFullMask, mx, off));
    }
    float sm = 0.0F;
    for (int t = lane; t < seq; t += 32) {
        const float e = __expf(s_attn[warp][t] - mx);
        s_attn[warp][t] = e;
        sm += e;
    }
    const float inv_sm = __frcp_rn(warp_sum(sm));
    const Sz aoff = (static_cast<Sz>(b) * static_cast<Sz>(kV72PmaSeeds) + static_cast<Sz>(warp)) *
        static_cast<Sz>(seq);
    for (int t = lane; t < seq; t += 32) {
        const float a = s_attn[warp][t] * inv_sm;
        s_attn[warp][t] = a;
        if (v.attn_w_out != nullptr) {
            v.attn_w_out[aoff + static_cast<Sz>(t)] = a;
        }
    }
    __syncwarp();

    // Weighted sum straight from SMEM s_enc -> zero second DRAM read!
    Bf16* dst_b = v.pooled_out +
        (static_cast<Sz>(b) * static_cast<Sz>(kV72PmaSeeds) + static_cast<Sz>(warp)) * 384U;
    for (int idx = lane; idx < 48; idx += 32) {
        float o[8]{};
        for (int t = 0; t < seq; ++t) {
            const float a = s_attn[warp][t];
            const uint4 xv = s_enc[t][idx];
            const float2 x0 = u32_to_f2(xv.x);
            const float2 x1 = u32_to_f2(xv.y);
            const float2 x2 = u32_to_f2(xv.z);
            const float2 x3 = u32_to_f2(xv.w);
            o[0] = fmaf(a, x0.x, o[0]);
            o[1] = fmaf(a, x0.y, o[1]);
            o[2] = fmaf(a, x1.x, o[2]);
            o[3] = fmaf(a, x1.y, o[3]);
            o[4] = fmaf(a, x2.x, o[4]);
            o[5] = fmaf(a, x2.y, o[5]);
            o[6] = fmaf(a, x3.x, o[6]);
            o[7] = fmaf(a, x3.y, o[7]);
        }
        const uint4 out_v = make_uint4(
            f2_to_u32(o[0], o[1]),
            f2_to_u32(o[2], o[3]),
            f2_to_u32(o[4], o[5]),
            f2_to_u32(o[6], o[7])
        );
        ptx::st_global_v4_u32(dst_b + idx * 8, out_v);
    }
}

// 1B. Generic W<=512 Warp-Per-State PMA-4 Forward Fallback
__global__ void __launch_bounds__(kPmaThreads, 4) v72_pma4_pool_fwd_gh200_kernel(
    Pma4V72Config cfg,
    Pma4V72FwdViews v
) {
    __shared__ float s_attn[kPmaWarps][kV72PmaSeeds][kPmaMaxSeq];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int b = static_cast<int>(blockIdx.x) * kPmaWarps + warp;
    if (b >= cfg.batch) {
        return;
    }

    const int vecs = cfg.width >> 3;
    const Sz w = static_cast<Sz>(cfg.width);
    const float inv_sqrt_w = rsqrtf(static_cast<float>(cfg.width));

    uint4 qv[kV72PmaSeeds][kPmaMaxChunks];
#pragma unroll
    for (int s = 0; s < kV72PmaSeeds; ++s) {
#pragma unroll
        for (int c = 0; c < kPmaMaxChunks; ++c) {
            const int idx = lane + c * 32;
            qv[s][c] = (idx < vecs)
                ? *reinterpret_cast<const uint4*>(v.seeds + static_cast<Sz>(s) * w + idx * 8)
                : uint4{};
        }
    }

    const Bf16* enc_b = v.encoded + static_cast<Sz>(b) * static_cast<Sz>(cfg.seq_len) * w;
    for (int t = 0; t < cfg.seq_len; ++t) {
        uint4 xv[kPmaMaxChunks];
#pragma unroll
        for (int c = 0; c < kPmaMaxChunks; ++c) {
            const int idx = lane + c * 32;
            xv[c] = (idx < vecs)
                ? *reinterpret_cast<const uint4*>(enc_b + static_cast<Sz>(t) * w + idx * 8)
                : uint4{};
        }
#pragma unroll
        for (int s = 0; s < kV72PmaSeeds; ++s) {
            float dot = 0.0F;
#pragma unroll
            for (int c = 0; c < kPmaMaxChunks; ++c) {
                if (lane + c * 32 < vecs) {
                    dot += dot_u4_bf16(qv[s][c], xv[c]);
                }
            }
            dot = warp_sum(dot);
            if (lane == 0) {
                s_attn[warp][s][t] = dot * inv_sqrt_w;
            }
        }
    }
    __syncwarp();

    if (lane < kV72PmaSeeds) {
        const int s = lane;
        float mx = s_attn[warp][s][0];
        for (int t = 1; t < cfg.seq_len; ++t) {
            mx = fmaxf(mx, s_attn[warp][s][t]);
        }
        float sm = 0.0F;
        for (int t = 0; t < cfg.seq_len; ++t) {
            const float e = __expf(s_attn[warp][s][t] - mx);
            s_attn[warp][s][t] = e;
            sm += e;
        }
        const float inv_sm = 1.0F / sm;
        const Sz aoff = (static_cast<Sz>(b) * static_cast<Sz>(kV72PmaSeeds) + static_cast<Sz>(s)) *
            static_cast<Sz>(cfg.seq_len);
        for (int t = 0; t < cfg.seq_len; ++t) {
            const float a = s_attn[warp][s][t] * inv_sm;
            s_attn[warp][s][t] = a;
            if (v.attn_w_out != nullptr) {
                v.attn_w_out[aoff + static_cast<Sz>(t)] = a;
            }
        }
    }
    __syncwarp();

#pragma unroll
    for (int c = 0; c < kPmaMaxChunks; ++c) {
        const int idx = lane + c * 32;
        if (idx >= vecs) {
            continue;
        }
        float o[kV72PmaSeeds][8]{};
        for (int t = 0; t < cfg.seq_len; ++t) {
            const uint4 xv =
                *reinterpret_cast<const uint4*>(enc_b + static_cast<Sz>(t) * w + idx * 8);
            const float2 x0 = u32_to_f2(xv.x);
            const float2 x1 = u32_to_f2(xv.y);
            const float2 x2 = u32_to_f2(xv.z);
            const float2 x3 = u32_to_f2(xv.w);
#pragma unroll
            for (int s = 0; s < kV72PmaSeeds; ++s) {
                const float a = s_attn[warp][s][t];
                o[s][0] = fmaf(a, x0.x, o[s][0]);
                o[s][1] = fmaf(a, x0.y, o[s][1]);
                o[s][2] = fmaf(a, x1.x, o[s][2]);
                o[s][3] = fmaf(a, x1.y, o[s][3]);
                o[s][4] = fmaf(a, x2.x, o[s][4]);
                o[s][5] = fmaf(a, x2.y, o[s][5]);
                o[s][6] = fmaf(a, x3.x, o[s][6]);
                o[s][7] = fmaf(a, x3.y, o[s][7]);
            }
        }
#pragma unroll
        for (int s = 0; s < kV72PmaSeeds; ++s) {
            const Sz out_idx =
                static_cast<Sz>(b) * static_cast<Sz>(kV72PmaSeeds) + static_cast<Sz>(s);
            *reinterpret_cast<uint4*>(v.pooled_out + out_idx * w + idx * 8) = make_uint4(
                f2_to_u32(o[s][0], o[s][1]),
                f2_to_u32(o[s][2], o[s][3]),
                f2_to_u32(o[s][4], o[s][5]),
                f2_to_u32(o[s][6], o[s][7])
            );
        }
    }
}

}  // namespace hydra3::v72::gh200
