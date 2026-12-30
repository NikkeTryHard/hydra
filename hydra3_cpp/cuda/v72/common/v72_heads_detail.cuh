#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "hydra3/v72/v72_heads.hpp"

namespace hydra3::v72::heads_detail {

using Bf16 = __nv_bfloat16;
using Sz = std::size_t;
using U32 = std::uint32_t;

inline constexpr U32 kFullMask = 0xFFFFFFFFU;
inline constexpr int kMaxSeq = 39;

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

__device__ __forceinline__ void add_u4_to_f8(float acc[8], uint4 u) noexcept {
    const float2 f0 = u32_to_f2(u.x);
    const float2 f1 = u32_to_f2(u.y);
    const float2 f2 = u32_to_f2(u.z);
    const float2 f3 = u32_to_f2(u.w);
    acc[0] += f0.x;
    acc[1] += f0.y;
    acc[2] += f1.x;
    acc[3] += f1.y;
    acc[4] += f2.x;
    acc[5] += f2.y;
    acc[6] += f3.x;
    acc[7] += f3.y;
}

__device__ __forceinline__ void atomic_add_f8(float* dst, const float v[8]) noexcept {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        atomicAdd(dst + i, v[i]);
    }
}

__device__ __forceinline__ void non_atomic_add_f8(float* dst, const float v[8]) noexcept {
    float4 lo = *reinterpret_cast<const float4*>(dst);
    float4 hi = *reinterpret_cast<const float4*>(dst + 4);
    lo.x += v[0];
    lo.y += v[1];
    lo.z += v[2];
    lo.w += v[3];
    hi.x += v[4];
    hi.y += v[5];
    hi.z += v[6];
    hi.w += v[7];
    *reinterpret_cast<float4*>(dst) = lo;
    *reinterpret_cast<float4*>(dst + 4) = hi;
}

// 3. PMA-4 Pooling Forward & Backward (Fused 4-seed per state -> 0 d_enc atomics)

__device__ __forceinline__ float dot_u4_bf16(uint4 a, uint4 b) noexcept {
    const float2 a0 = u32_to_f2(a.x);
    const float2 a1 = u32_to_f2(a.y);
    const float2 a2 = u32_to_f2(a.z);
    const float2 a3 = u32_to_f2(a.w);
    const float2 b0 = u32_to_f2(b.x);
    const float2 b1 = u32_to_f2(b.y);
    const float2 b2 = u32_to_f2(b.z);
    const float2 b3 = u32_to_f2(b.w);
    return a0.x * b0.x + a0.y * b0.y + a1.x * b1.x + a1.y * b1.y + a2.x * b2.x + a2.y * b2.y +
        a3.x * b3.x + a3.y * b3.y;
}

// 5. Losses: 4-Seat Rank CE, Belief BCE, Candidate MSE (for PrivQCritic)

__device__ __forceinline__ void block_atomic_add_f32(float val, float* dst) noexcept {
    __shared__ float s_red[8];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_down_sync(kFullMask, val, off);
    }
    const int tid = static_cast<int>(threadIdx.x);
    if ((tid & 31) == 0) {
        s_red[tid >> 5] = val;
    }
    __syncthreads();
    if (tid == 0) {
        const float tot =
            s_red[0] + s_red[1] + s_red[2] + s_red[3] + s_red[4] + s_red[5] + s_red[6] + s_red[7];
        if (tot != 0.0F) {
            atomicAdd(dst, tot);
        }
    }
}

__device__ __forceinline__ int block_reduce_sum_i32(int val) noexcept {
    __shared__ int s_red[8];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_down_sync(kFullMask, val, off);
    }
    const int tid = static_cast<int>(threadIdx.x);
    if ((tid & 31) == 0) {
        s_red[tid >> 5] = val;
    }
    __syncthreads();
    if (tid == 0) {
        s_red[0] =
            s_red[0] + s_red[1] + s_red[2] + s_red[3] + s_red[4] + s_red[5] + s_red[6] + s_red[7];
    }
    __syncthreads();
    return s_red[0];
}

__device__ __forceinline__ float block_reduce_sum_f32(float val) noexcept {
    __shared__ float s_red[8];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_down_sync(kFullMask, val, off);
    }
    const int tid = static_cast<int>(threadIdx.x);
    if ((tid & 31) == 0) {
        s_red[tid >> 5] = val;
    }
    __syncthreads();
    if (tid == 0) {
        s_red[0] =
            s_red[0] + s_red[1] + s_red[2] + s_red[3] + s_red[4] + s_red[5] + s_red[6] + s_red[7];
    }
    __syncthreads();
    return s_red[0];
}

__device__ __forceinline__ float rank4_ce_eval_item(
    int bs,
    int active_cnt,
    float scale,
    const float* logits,
    const std::uint8_t* targets,
    const float* soft_targets,
    float* dp,
    bool write_dp0_via_u32
) noexcept {
    float q0 = 0.0F;
    float q1 = 0.0F;
    float q2 = 0.0F;
    float q3 = 0.0F;
    bool valid = (active_cnt > 0);
    if (valid) {
        if (soft_targets != nullptr) {
            const float* sp = soft_targets + static_cast<Sz>(bs) * 4U;
            q0 = sp[0];
            q1 = sp[1];
            q2 = sp[2];
            q3 = sp[3];
            const float qsum = q0 + q1 + q2 + q3;
            if (!(qsum > 0.5F)) {
                valid = false;
            } else {
                const float inv_q = 1.0F / qsum;
                q0 *= inv_q;
                q1 *= inv_q;
                q2 *= inv_q;
                q3 *= inv_q;
            }
        } else {
            const int tgt = (targets != nullptr) ? static_cast<int>(targets[bs]) : -1;
            if (tgt < 0 || tgt >= 4) {
                valid = false;
            } else {
                q0 = (tgt == 0) ? 1.0F : 0.0F;
                q1 = (tgt == 1) ? 1.0F : 0.0F;
                q2 = (tgt == 2) ? 1.0F : 0.0F;
                q3 = (tgt == 3) ? 1.0F : 0.0F;
            }
        }
    }
    float g0 = 0.0F;
    float g1 = 0.0F;
    float g2 = 0.0F;
    float g3 = 0.0F;
    float loss = 0.0F;
    if (valid) {
        const float* lp = logits + static_cast<Sz>(bs) * 4U;
        const float l0 = lp[0];
        const float l1 = lp[1];
        const float l2 = lp[2];
        const float l3 = lp[3];
        const float mx = fmaxf(fmaxf(l0, l1), fmaxf(l2, l3));
        const float e0 = expf(l0 - mx);
        const float e1 = expf(l1 - mx);
        const float e2 = expf(l2 - mx);
        const float e3 = expf(l3 - mx);
        const float sm = e0 + e1 + e2 + e3;
        const float inv_sm = 1.0F / sm;
        const float lz = mx + logf(sm);
        g0 = (e0 * inv_sm - q0) * scale;
        g1 = (e1 * inv_sm - q1) * scale;
        g2 = (e2 * inv_sm - q2) * scale;
        g3 = (e3 * inv_sm - q3) * scale;
        loss = -(q0 * (l0 - lz) + q1 * (l1 - lz) + q2 * (l2 - lz) + q3 * (l3 - lz)) * scale;
    }
    if (write_dp0_via_u32) {
        *reinterpret_cast<unsigned int*>(dp) = __float_as_uint(g0);
    } else {
        dp[0] = g0;
    }
    dp[1] = g1;
    dp[2] = g2;
    dp[3] = g3;
    return loss;
}

inline void check_cuda(cudaError_t err, const char* tag) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(tag) + ": " + cudaGetErrorString(err));
    }
}

}  // namespace hydra3::v72::heads_detail

namespace hydra3::v72 {

// Architecture-neutral deterministic multi-CTA loss backward launchers (selected by runtime
// dispatch on large-SM targets so sm_120/sm_80 single-CTA reduction paths remain isolated).
void launch_v72_rank4_ce_loss_bwd_multi_cta(
    const Rank4CeV72Config& cfg,
    const float* logits_f32,
    const std::uint8_t* targets_u8,
    float* d_logits_out,
    float* d_loss_sum_out,
    cudaStream_t stream,
    const float* soft_targets_f32 = nullptr
);

void launch_v72_bce_logits_loss_bwd_multi_cta(
    const BceLogitsV72Config& cfg,
    const float* logits_f32,
    const float* targets_f32,
    float* d_logits_out,
    float* d_loss_sum_out,
    cudaStream_t stream
);

void launch_v72_cand_mse_loss_bwd_multi_cta(
    const CandMseV72Config& cfg,
    const float* q_pred_f32,
    const float* q_target_f32,
    const float* mask_opt,
    float* d_q_pred_out,
    float* d_loss_sum_out,
    cudaStream_t stream
);

}  // namespace hydra3::v72
