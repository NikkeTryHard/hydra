#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "hydra3/v72/arch/sm120_opt.hpp"

namespace hydra3::v72::sm120 {
namespace {

using Bf16 = __nv_bfloat16;
using Sz = std::size_t;
using U32 = std::uint32_t;

constexpr U32 kFullMask = 0xFFFFFFFFU;
constexpr int kPmaWarps = 4;
constexpr int kPmaThreads = kPmaWarps * 32;
constexpr int kPmaMaxChunks = 2;  // 2 * 32 * 8 = 512 max width
constexpr int kPmaMaxSeq = 64;

__device__ __forceinline__ float2 u32_to_f2(U32 u) noexcept {
    __nv_bfloat162 b;
    *reinterpret_cast<U32*>(&b) = u;
    return __bfloat1622float2(b);
}

__device__ __forceinline__ U32 f2_to_u32(float a, float b) noexcept {
    const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const U32*>(&h);
}

__device__ __forceinline__ float warp_sum(float v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

__device__ __forceinline__ float dot_u4_bf16(uint4 a, uint4 b) noexcept {
    const float2 a0 = u32_to_f2(a.x);
    const float2 a1 = u32_to_f2(a.y);
    const float2 a2 = u32_to_f2(a.z);
    const float2 a3 = u32_to_f2(a.w);
    const float2 b0 = u32_to_f2(b.x);
    const float2 b1 = u32_to_f2(b.y);
    const float2 b2 = u32_to_f2(b.z);
    const float2 b3 = u32_to_f2(b.w);
    return fmaf(
        a0.x,
        b0.x,
        fmaf(
            a0.y,
            b0.y,
            fmaf(
                a1.x,
                b1.x,
                fmaf(a1.y, b1.y, fmaf(a2.x, b2.x, fmaf(a2.y, b2.y, fmaf(a3.x, b3.x, a3.y * b3.y))))
            )
        )
    );
}

// 1. Warp-Per-State Barrier-Free PMA-4 Pool Forward (W<=512, seeds==4, seq<=64)
//    Replaces 78 __syncthreads() & 62.5% idle threads with 0 barriers & 100% active warps!
__global__ void __launch_bounds__(kPmaThreads, 4) v72_pma4_pool_fwd_sm120_kernel(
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
        float o[kV72PmaSeeds][8];
#pragma unroll
        for (int s = 0; s < kV72PmaSeeds; ++s) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                o[s][i] = 0.0F;
            }
        }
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

// 2. Warp-Per-State Barrier-Free PMA-4 Pool Backward (W<=512, seeds==4, seq<=64)
//    Zero __syncthreads() inside state loop; 1 final reduction barrier across 4 warps!
__global__ void __launch_bounds__(kPmaThreads, 2) v72_pma4_pool_bwd_sm120_kernel(
    Pma4V72Config cfg,
    Pma4V72BwdViews v
) {
    __shared__ float s_dz[kPmaWarps][kV72PmaSeeds][kPmaMaxSeq];  // 4 KB
    __shared__ float s_dseeds[kPmaWarps][kV72PmaSeeds][8]
                             [64];  // 32 KB, bank = lane -> 0 conflicts!

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int vecs = cfg.width >> 3;
    const Sz w = static_cast<Sz>(cfg.width);
    const float inv_sqrt_w = rsqrtf(static_cast<float>(cfg.width));

#pragma unroll
    for (int s = 0; s < kV72PmaSeeds; ++s) {
#pragma unroll
        for (int c = 0; c < kPmaMaxChunks; ++c) {
            const int idx = lane + c * 32;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                s_dseeds[warp][s][i][idx] = 0.0F;
            }
        }
    }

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

    const int total_warps = static_cast<int>(gridDim.x) * kPmaWarps;
    const int global_warp = static_cast<int>(blockIdx.x) * kPmaWarps + warp;
    for (int b = global_warp; b < cfg.batch; b += total_warps) {
        uint4 dpv[kV72PmaSeeds][kPmaMaxChunks];
#pragma unroll
        for (int s = 0; s < kV72PmaSeeds; ++s) {
            const Sz bs = static_cast<Sz>(b) * static_cast<Sz>(kV72PmaSeeds) + static_cast<Sz>(s);
#pragma unroll
            for (int c = 0; c < kPmaMaxChunks; ++c) {
                const int idx = lane + c * 32;
                dpv[s][c] = (idx < vecs)
                    ? *reinterpret_cast<const uint4*>(v.d_pooled + bs * w + idx * 8)
                    : uint4{};
            }
        }

        const Bf16* enc_b = v.encoded + static_cast<Sz>(b) * static_cast<Sz>(cfg.seq_len) * w;
        const Sz a_base =
            static_cast<Sz>(b) * static_cast<Sz>(kV72PmaSeeds) * static_cast<Sz>(cfg.seq_len);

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
                        dot += dot_u4_bf16(dpv[s][c], xv[c]);
                    }
                }
                dot = warp_sum(dot);
                if (lane == 0) {
                    s_dz[warp][s][t] = dot;
                }
            }
        }
        __syncwarp();

        if (lane < kV72PmaSeeds) {
            const int s = lane;
            const Sz aoff = a_base + static_cast<Sz>(s) * static_cast<Sz>(cfg.seq_len);
            float m = 0.0F;
            for (int t = 0; t < cfg.seq_len; ++t) {
                m = fmaf(v.attn_w[aoff + static_cast<Sz>(t)], s_dz[warp][s][t], m);
            }
            for (int t = 0; t < cfg.seq_len; ++t) {
                s_dz[warp][s][t] =
                    v.attn_w[aoff + static_cast<Sz>(t)] * (s_dz[warp][s][t] - m) * inv_sqrt_w;
            }
        }
        __syncwarp();

        float* denc_b = v.d_encoded_f32_io + static_cast<Sz>(b) * static_cast<Sz>(cfg.seq_len) * w;
        for (int t = 0; t < cfg.seq_len; ++t) {
            float a_t[kV72PmaSeeds];
            float dz_t[kV72PmaSeeds];
#pragma unroll
            for (int s = 0; s < kV72PmaSeeds; ++s) {
                a_t[s] = v.attn_w
                             [a_base + static_cast<Sz>(s) * static_cast<Sz>(cfg.seq_len) +
                              static_cast<Sz>(t)];
                dz_t[s] = s_dz[warp][s][t];
            }
#pragma unroll
            for (int c = 0; c < kPmaMaxChunks; ++c) {
                const int idx = lane + c * 32;
                if (idx >= vecs) {
                    continue;
                }
                const uint4 xv =
                    *reinterpret_cast<const uint4*>(enc_b + static_cast<Sz>(t) * w + idx * 8);
                const float2 x0 = u32_to_f2(xv.x);
                const float2 x1 = u32_to_f2(xv.y);
                const float2 x2 = u32_to_f2(xv.z);
                const float2 x3 = u32_to_f2(xv.w);

                float dx[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
                for (int s = 0; s < kV72PmaSeeds; ++s) {
                    const float a = a_t[s];
                    const float dz = dz_t[s];
                    const float2 d0 = u32_to_f2(dpv[s][c].x);
                    const float2 d1 = u32_to_f2(dpv[s][c].y);
                    const float2 d2 = u32_to_f2(dpv[s][c].z);
                    const float2 d3 = u32_to_f2(dpv[s][c].w);
                    const float2 q0 = u32_to_f2(qv[s][c].x);
                    const float2 q1 = u32_to_f2(qv[s][c].y);
                    const float2 q2 = u32_to_f2(qv[s][c].z);
                    const float2 q3 = u32_to_f2(qv[s][c].w);
                    dx[0] = fmaf(a, d0.x, fmaf(dz, q0.x, dx[0]));
                    dx[1] = fmaf(a, d0.y, fmaf(dz, q0.y, dx[1]));
                    dx[2] = fmaf(a, d1.x, fmaf(dz, q1.x, dx[2]));
                    dx[3] = fmaf(a, d1.y, fmaf(dz, q1.y, dx[3]));
                    dx[4] = fmaf(a, d2.x, fmaf(dz, q2.x, dx[4]));
                    dx[5] = fmaf(a, d2.y, fmaf(dz, q2.y, dx[5]));
                    dx[6] = fmaf(a, d3.x, fmaf(dz, q3.x, dx[6]));
                    dx[7] = fmaf(a, d3.y, fmaf(dz, q3.y, dx[7]));

                    s_dseeds[warp][s][0][idx] = fmaf(dz, x0.x, s_dseeds[warp][s][0][idx]);
                    s_dseeds[warp][s][1][idx] = fmaf(dz, x0.y, s_dseeds[warp][s][1][idx]);
                    s_dseeds[warp][s][2][idx] = fmaf(dz, x1.x, s_dseeds[warp][s][2][idx]);
                    s_dseeds[warp][s][3][idx] = fmaf(dz, x1.y, s_dseeds[warp][s][3][idx]);
                    s_dseeds[warp][s][4][idx] = fmaf(dz, x2.x, s_dseeds[warp][s][4][idx]);
                    s_dseeds[warp][s][5][idx] = fmaf(dz, x2.y, s_dseeds[warp][s][5][idx]);
                    s_dseeds[warp][s][6][idx] = fmaf(dz, x3.x, s_dseeds[warp][s][6][idx]);
                    s_dseeds[warp][s][7][idx] = fmaf(dz, x3.y, s_dseeds[warp][s][7][idx]);
                }

                float* dst = denc_b + static_cast<Sz>(t) * w + idx * 8;
                const float4 v0 = *reinterpret_cast<const float4*>(dst);
                const float4 v1 = *reinterpret_cast<const float4*>(dst + 4);
                *reinterpret_cast<float4*>(dst) =
                    make_float4(v0.x + dx[0], v0.y + dx[1], v0.z + dx[2], v0.w + dx[3]);
                *reinterpret_cast<float4*>(dst + 4) =
                    make_float4(v1.x + dx[4], v1.y + dx[5], v1.z + dx[6], v1.w + dx[7]);
            }
        }
    }

    __syncthreads();
    if (v.d_seeds_f32_io != nullptr) {
        for (int s = 0; s < kV72PmaSeeds; ++s) {
            float* dst_s = v.d_seeds_f32_io + static_cast<Sz>(s) * w;
            for (int j = tid; j < cfg.width; j += kPmaThreads) {
                const int idx = j >> 3;
                const int k = j & 7;
                const float tot = s_dseeds[0][s][k][idx] + s_dseeds[1][s][k][idx] +
                    s_dseeds[2][s][k][idx] + s_dseeds[3][s][k][idx];
                if (tot != 0.0F) {
                    atomicAdd(dst_s + j, tot);
                }
            }
        }
    }
}

bool al16(const void* ptr) noexcept {
    return (reinterpret_cast<std::uintptr_t>(ptr) & std::uintptr_t{15U}) == 0U;
}

}  // namespace

bool try_launch_v72_pma4_pool_fwd_sm120(
    const Pma4V72Config& cfg,
    const Pma4V72FwdViews& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0) {
        return true;
    }
    if (cfg.width <= 0 || cfg.width > 512 || (cfg.width & 7) != 0 || cfg.seeds != kV72PmaSeeds ||
        cfg.seq_len <= 0 || cfg.seq_len > kPmaMaxSeq || v.encoded == nullptr ||
        v.seeds == nullptr || v.pooled_out == nullptr || !al16(v.encoded) || !al16(v.seeds) ||
        !al16(v.pooled_out)) {
        return false;
    }
    const unsigned int blocks = static_cast<unsigned int>((cfg.batch + kPmaWarps - 1) / kPmaWarps);
    v72_pma4_pool_fwd_sm120_kernel<<<blocks, kPmaThreads, 0U, stream>>>(cfg, v);
    return true;
}

bool try_launch_v72_pma4_pool_bwd_sm120(
    const Pma4V72Config& cfg,
    const Pma4V72BwdViews& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0) {
        return true;
    }
    if (cfg.width <= 0 || cfg.width > 512 || (cfg.width & 7) != 0 || cfg.seeds != kV72PmaSeeds ||
        cfg.seq_len <= 0 || cfg.seq_len > kPmaMaxSeq || v.encoded == nullptr ||
        v.seeds == nullptr || v.attn_w == nullptr || v.d_pooled == nullptr ||
        v.d_encoded_f32_io == nullptr || !al16(v.encoded) || !al16(v.seeds) || !al16(v.d_pooled) ||
        !al16(v.d_encoded_f32_io)) {
        return false;
    }
    const int need = (cfg.batch + kPmaWarps - 1) / kPmaWarps;
    const unsigned int blocks = static_cast<unsigned int>((need < 96) ? need : 96);
    v72_pma4_pool_bwd_sm120_kernel<<<blocks, kPmaThreads, 0U, stream>>>(cfg, v);
    return true;
}

}  // namespace hydra3::v72::sm120
