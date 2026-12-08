#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "detail/v71_vec4_common.cuh"
#include "hydra3/v71/arch/h100_opt.cuh"
#include "v71/arch/h100/detail/h100_vec_helpers.cuh"

namespace hydra3::v71::kernels {

namespace {

using namespace detail;
using namespace h100_vec;
using Sz = std::size_t;

constexpr int kSliceThreads = 128;
constexpr int kTailThreads = 256;

// Hopper active-row critic encoder gather (float4, 0xFFFFU pad rows strictly zeroed).
__global__ __launch_bounds__(kSliceThreads, 8) void v71_critic_compact_gather_h100_kernel(
    CriticCompactEncViews v
) {
    const int i = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int w4 = v.width >> 2;
    const Sz w4_sz = static_cast<Sz>(w4);
    const Sz seq_sz = static_cast<Sz>(v.seq_len);
    const Sz t_sz = static_cast<Sz>(t);
    const unsigned int idx = static_cast<unsigned int>(v.active_idx[i]);
    auto* dst4 =
        reinterpret_cast<float4*>(v.enc_compact) + (static_cast<Sz>(i) * seq_sz + t_sz) * w4_sz;
    if (idx != 0xFFFFU && idx < static_cast<unsigned int>(v.batch)) {
        const auto* src4 = reinterpret_cast<const float4*>(v.enc_src) +
            (static_cast<Sz>(idx) * seq_sz + t_sz) * w4_sz;
        for (int c4 = tid; c4 < w4; c4 += kSliceThreads) {
            dst4[c4] = __ldg(src4 + c4);
        }
    } else {
        const float4 z = f4_zero();
        for (int c4 = tid; c4 < w4; c4 += kSliceThreads) {
            dst4[c4] = z;
        }
    }
}

// Hopper active-row critic encoder grad scatter-add (float4, non-atomic, distinct idx).
__global__ __launch_bounds__(kSliceThreads, 8) void v71_critic_compact_scatter_h100_kernel(
    CriticCompactScatterViews v
) {
    const int i = static_cast<int>(blockIdx.x);
    const unsigned int idx = static_cast<unsigned int>(v.active_idx[i]);
    if (idx == 0xFFFFU || idx >= static_cast<unsigned int>(v.batch)) {
        return;
    }
    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int w4 = v.width >> 2;
    const Sz w4_sz = static_cast<Sz>(w4);
    const Sz seq_sz = static_cast<Sz>(v.seq_len);
    const Sz t_sz = static_cast<Sz>(t);
    const auto* src4 = reinterpret_cast<const float4*>(v.d_enc_compact) +
        (static_cast<Sz>(i) * seq_sz + t_sz) * w4_sz;
    auto* dst4 =
        reinterpret_cast<float4*>(v.d_enc_dst) + (static_cast<Sz>(idx) * seq_sz + t_sz) * w4_sz;
    for (int c4 = tid; c4 < w4; c4 += kSliceThreads) {
        dst4[c4] = f4_add(dst4[c4], __ldg(src4 + c4));
    }
}

// Hopper active-row critic val4 scatter (1 block, float4 per active row).
__global__ __launch_bounds__(kTailThreads, 4) void v71_critic_compact_scatter_val4_h100_kernel(
    const float* __restrict__ val4_compact,
    const std::uint16_t* __restrict__ active_idx,
    float* __restrict__ val4_full,
    int crit_cap,
    int batch
) {
    const auto* src4 = reinterpret_cast<const float4*>(val4_compact);
    auto* dst4 = reinterpret_cast<float4*>(val4_full);
    for (int i = static_cast<int>(threadIdx.x); i < crit_cap; i += kTailThreads) {
        const unsigned int idx = static_cast<unsigned int>(active_idx[i]);
        if (idx != 0xFFFFU && idx < static_cast<unsigned int>(batch)) {
            dst4[idx] = __ldg(src4 + i);
        }
    }
}

// Hopper active-row critic dval4 gather (1 block, float4 per active row, 0xFFFFU -> 0).
__global__ __launch_bounds__(kTailThreads, 4) void v71_critic_compact_gather_dval4_h100_kernel(
    const float* __restrict__ d_val4_full,
    const std::uint16_t* __restrict__ active_idx,
    float* __restrict__ d_val4_compact,
    int crit_cap,
    int batch
) {
    const auto* src4 = reinterpret_cast<const float4*>(d_val4_full);
    auto* dst4 = reinterpret_cast<float4*>(d_val4_compact);
    for (int i = static_cast<int>(threadIdx.x); i < crit_cap; i += kTailThreads) {
        const unsigned int idx = static_cast<unsigned int>(active_idx[i]);
        dst4[i] = (idx != 0xFFFFU && idx < static_cast<unsigned int>(batch)) ? __ldg(src4 + idx)
                                                                             : f4_zero();
    }
}

}  // namespace

bool try_launch_v71_critic_compact_gather_h100(
    const CriticCompactEncViews& v,
    cudaStream_t stream
) {
    const bool ok = (v.batch > 0) && (v.crit_cap > 0) && (v.seq_len > 0) && (v.seq_len <= 65535) &&
        (v.width > 0) && ((v.width & 3) == 0) && (v.enc_src != nullptr) &&
        (v.active_idx != nullptr) && (v.enc_compact != nullptr) && is_al(v.enc_src, 15U) &&
        is_al(v.enc_compact, 15U);
    if (!ok) {
        return false;
    }
    const dim3 grid(static_cast<unsigned int>(v.crit_cap), static_cast<unsigned int>(v.seq_len));
    v71_critic_compact_gather_h100_kernel<<<grid, kSliceThreads, 0U, stream>>>(v);
    return true;
}

bool try_launch_v71_critic_compact_scatter_h100(
    const CriticCompactScatterViews& v,
    cudaStream_t stream
) {
    const bool ok = (v.batch > 0) && (v.crit_cap > 0) && (v.seq_len > 0) && (v.seq_len <= 65535) &&
        (v.width > 0) && ((v.width & 3) == 0) && (v.d_enc_compact != nullptr) &&
        (v.active_idx != nullptr) && (v.d_enc_dst != nullptr) && is_al(v.d_enc_compact, 15U) &&
        is_al(v.d_enc_dst, 15U);
    if (!ok) {
        return false;
    }
    const dim3 grid(static_cast<unsigned int>(v.crit_cap), static_cast<unsigned int>(v.seq_len));
    v71_critic_compact_scatter_h100_kernel<<<grid, kSliceThreads, 0U, stream>>>(v);
    return true;
}

bool try_launch_v71_critic_compact_scatter_val4_h100(
    const float* val4_compact,
    const std::uint16_t* active_idx,
    float* val4_full,
    int crit_cap,
    int batch,
    cudaStream_t stream
) {
    const bool ok = (crit_cap > 0) && (batch > 0) && (val4_compact != nullptr) &&
        (active_idx != nullptr) && (val4_full != nullptr) && is_al(val4_compact, 15U) &&
        is_al(val4_full, 15U);
    if (!ok) {
        return false;
    }
    v71_critic_compact_scatter_val4_h100_kernel<<<1U, kTailThreads, 0U, stream>>>(
        val4_compact,
        active_idx,
        val4_full,
        crit_cap,
        batch
    );
    return true;
}

bool try_launch_v71_critic_compact_gather_dval4_h100(
    const float* d_val4_full,
    const std::uint16_t* active_idx,
    float* d_val4_compact,
    int crit_cap,
    int batch,
    cudaStream_t stream
) {
    const bool ok = (crit_cap > 0) && (batch > 0) && (d_val4_full != nullptr) &&
        (active_idx != nullptr) && (d_val4_compact != nullptr) && is_al(d_val4_full, 15U) &&
        is_al(d_val4_compact, 15U);
    if (!ok) {
        return false;
    }
    v71_critic_compact_gather_dval4_h100_kernel<<<1U, kTailThreads, 0U, stream>>>(
        d_val4_full,
        active_idx,
        d_val4_compact,
        crit_cap,
        batch
    );
    return true;
}

}  // namespace hydra3::v71::kernels
