#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "hydra3/kernels/v8_heads_opt.cuh"

namespace hydra3::kernels::v8 {

namespace {

constexpr unsigned int kFullMask = 0xFFFFFFFFU;
constexpr int kOptBlockThreads = 256;
constexpr int kOptWarps = kOptBlockThreads / 32;
constexpr unsigned int kMaxGridBlocks = 256U;

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

}  // namespace

__global__ __launch_bounds__(kOptBlockThreads, 4) void v8_component_gradnorm3_kernel(
    const float* __restrict__ grad_f32,
    std::size_t start_n4,
    std::size_t actor_n4,
    std::size_t critic_n4,
    std::size_t n4,
    float* __restrict__ d_sum_sq4,
    std::uint32_t* __restrict__ d_nonfinite_flag
) {
    __shared__ float s_sum[kOptWarps][3];
    __shared__ std::uint32_t s_bad[kOptWarps];

    const std::size_t tid =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
    const auto* g4 = reinterpret_cast<const float4*>(grad_f32);

    float acc_enc = 0.0f;
    float acc_act = 0.0f;
    float acc_crit = 0.0f;
    std::uint32_t bad = 0U;
    for (std::size_t i = start_n4 + tid; i < n4; i += stride) {
        const float4 v = g4[i];
        const float sq = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        if (!isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) || !isfinite(v.w) || !isfinite(sq)) {
            bad = 1U;
        }
        if (i < actor_n4) {
            acc_enc += sq;
        } else if (i < critic_n4) {
            acc_act += sq;
        } else {
            acc_crit += sq;
        }
    }

    acc_enc = warp_sum_f32(acc_enc);
    acc_act = warp_sum_f32(acc_act);
    acc_crit = warp_sum_f32(acc_crit);
    if (!isfinite(acc_enc) || !isfinite(acc_act) || !isfinite(acc_crit)) {
        bad = 1U;
    }
    const std::uint32_t warp_bad = (__ballot_sync(kFullMask, bad != 0U) != 0U) ? 1U : 0U;

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (lane == 0) {
        s_sum[warp][0] = acc_enc;
        s_sum[warp][1] = acc_act;
        s_sum[warp][2] = acc_crit;
        s_bad[warp] = warp_bad;
    }
    __syncthreads();

    if (threadIdx.x == 0U) {
        float te = 0.0f;
        float ta = 0.0f;
        float tc = 0.0f;
        std::uint32_t any_bad = 0U;
#pragma unroll
        for (int w = 0; w < kOptWarps; ++w) {
            te += s_sum[w][0];
            ta += s_sum[w][1];
            tc += s_sum[w][2];
            any_bad |= s_bad[w];
        }
        const float tot = te + ta + tc;
        if (!isfinite(tot) || !isfinite(te) || !isfinite(ta) || !isfinite(tc)) {
            any_bad = 1U;
        }
        if (tot != 0.0f) {
            const float prev = atomicAdd(&d_sum_sq4[0], tot);
            if (!isfinite(prev + tot)) {
                any_bad = 1U;
            }
        }
        if (te != 0.0f) {
            atomicAdd(&d_sum_sq4[1], te);
        }
        if (ta != 0.0f) {
            atomicAdd(&d_sum_sq4[2], ta);
        }
        if (tc != 0.0f) {
            atomicAdd(&d_sum_sq4[3], tc);
        }
        if (any_bad != 0U && d_nonfinite_flag != nullptr) {
            atomicOr(d_nonfinite_flag, 1U);
        }
    }
}

void launch_v8_component_gradnorm3(
    const float* grad_f32,
    std::size_t start_elem,
    std::size_t actor_elem,
    std::size_t critic_elem,
    std::size_t padded_numel,
    float* d_sum_sq4,
    std::uint32_t* d_nonfinite_flag,
    cudaStream_t stream
) {
    if (padded_numel == 0U || grad_f32 == nullptr || d_sum_sq4 == nullptr) {
        return;
    }
    (void)cudaMemsetAsync(d_sum_sq4, 0, 4U * sizeof(float), stream);
    if (d_nonfinite_flag != nullptr) {
        (void)cudaMemsetAsync(d_nonfinite_flag, 0, sizeof(std::uint32_t), stream);
    }
    const std::size_t n4 = padded_numel / 4U;
    const std::size_t start_n4 = (start_elem / 4U <= n4) ? (start_elem / 4U) : n4;
    const std::size_t actor_n4 = (actor_elem / 4U <= n4) ? (actor_elem / 4U) : n4;
    const std::size_t critic_n4 = (critic_elem / 4U <= n4)
        ? ((critic_elem / 4U >= actor_n4) ? critic_elem / 4U : actor_n4)
        : n4;
    const std::size_t rem_n4 = (n4 > start_n4) ? (n4 - start_n4) : 0U;
    if (rem_n4 == 0U) {
        return;
    }
    const unsigned int blocks = static_cast<unsigned int>(
        (rem_n4 + static_cast<std::size_t>(kOptBlockThreads) - 1U) /
        static_cast<std::size_t>(kOptBlockThreads)
    );
    const unsigned int grid = (blocks < kMaxGridBlocks) ? blocks : kMaxGridBlocks;
    v8_component_gradnorm3_kernel<<<grid, kOptBlockThreads, 0, stream>>>(
        grad_f32,
        start_n4,
        actor_n4,
        critic_n4,
        n4,
        d_sum_sq4,
        d_nonfinite_flag
    );
}

}  // namespace hydra3::kernels::v8
