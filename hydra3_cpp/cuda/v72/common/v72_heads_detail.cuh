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
