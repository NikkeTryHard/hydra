#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "hydra3/g4_profile.hpp"

namespace hydra3::v71::kernels::detail {

[[nodiscard]] inline int query_cur_sm_count() noexcept {
    static thread_local int cached_dev = -1;
    static thread_local int cached_sm = 48;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return 48;
    }
    if (dev != cached_dev) {
        int sm = 0;
        if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
            (void)cudaGetLastError();
            return 48;
        }
        if (sm <= 0) {
            return 48;
        }
        cached_sm = sm;
        cached_dev = dev;
    }
    return cached_sm;
}

[[nodiscard]] inline int query_cur_bwd_sm_count() noexcept {
    const int sm = query_cur_sm_count();
    const int res = hydra3::query_h100_ddp_reserved_sms();
    return std::max(1, sm - res);
}

[[nodiscard]] inline std::size_t query_cur_l2_bytes() noexcept {
    static thread_local int cached_dev = -1;
    static thread_local std::size_t cached_l2 = 0U;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0U;
    }
    if (dev != cached_dev) {
        int l2 = 0;
        if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev) != cudaSuccess) {
            (void)cudaGetLastError();
            return 0U;
        }
        cached_l2 = (l2 > 0) ? static_cast<std::size_t>(l2) : 0U;
        cached_dev = dev;
    }
    return cached_l2;
}

[[nodiscard]] inline bool query_cur_is_hopper() noexcept {
    static thread_local int cached_dev = -1;
    static thread_local bool cached_hopper = false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (dev != cached_dev) {
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        cached_hopper = (major == 9);
        cached_dev = dev;
    }
    return cached_hopper;
}

__device__ __forceinline__ bool is_aligned16(const void* p) {
    return (p == nullptr) || ((reinterpret_cast<std::uintptr_t>(p) & 15U) == 0U);
}

__device__ __forceinline__ float4 f4_zero() {
    return make_float4(0.0F, 0.0F, 0.0F, 0.0F);
}

__device__ __forceinline__ float dot4_f32(float4 a, float4 b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}

__device__ __forceinline__ float4 load_f4(const float4* p, int idx, int lim) {
    return (idx < lim) ? p[idx] : f4_zero();
}

__device__ __forceinline__ float4 load_g4(const float4* p, int idx, int lim) {
    return (p != nullptr && idx < lim) ? p[idx] : make_float4(1.0F, 1.0F, 1.0F, 1.0F);
}

__device__ __forceinline__ float warp_sum_f32(float val) {
    val += __shfl_xor_sync(0xFFFFFFFFU, val, 16);
    val += __shfl_xor_sync(0xFFFFFFFFU, val, 8);
    val += __shfl_xor_sync(0xFFFFFFFFU, val, 4);
    val += __shfl_xor_sync(0xFFFFFFFFU, val, 2);
    val += __shfl_xor_sync(0xFFFFFFFFU, val, 1);
    return val;
}

__device__ __forceinline__ float4 f4_add(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

__device__ __forceinline__ float4 f4_scale(float4 a, float s) {
    return make_float4(a.x * s, a.y * s, a.z * s, a.w * s);
}

__device__ __forceinline__ float4 f4_fma_s(float s, float4 a, float4 b) {
    return make_float4(fmaf(s, a.x, b.x), fmaf(s, a.y, b.y), fmaf(s, a.z, b.z), fmaf(s, a.w, b.w));
}

__device__ __forceinline__ float4 f4_attnres_dv(
    float4 dv,
    float a_qk,
    float4 dy,
    float coeff_qk,
    float4 qv,
    float srw_qk,
    float4 vk
) {
    return make_float4(
        fmaf(coeff_qk, qv.x - srw_qk * vk.x, fmaf(a_qk, dy.x, dv.x)),
        fmaf(coeff_qk, qv.y - srw_qk * vk.y, fmaf(a_qk, dy.y, dv.y)),
        fmaf(coeff_qk, qv.z - srw_qk * vk.z, fmaf(a_qk, dy.z, dv.z)),
        fmaf(coeff_qk, qv.w - srw_qk * vk.w, fmaf(a_qk, dy.w, dv.w))
    );
}

__device__ __forceinline__ void flush_f4_smem(float* s_buf, int idx, int w4, float4 v) {
    if (idx < w4) {
        const int b = idx << 2;
        atomicAdd(s_buf + b + 0, v.x);
        atomicAdd(s_buf + b + 1, v.y);
        atomicAdd(s_buf + b + 2, v.z);
        atomicAdd(s_buf + b + 3, v.w);
    }
}

__device__ __forceinline__ void flush_dq4(
    float* s_dq_row,
    float* g_dq_row,
    int idx,
    int w4,
    int smem_w,
    float coeff_qk,
    float4 vk
) {
    if (idx >= w4) {
        return;
    }
    const int base = idx << 2;
    const float d0 = coeff_qk * vk.x;
    const float d1 = coeff_qk * vk.y;
    const float d2 = coeff_qk * vk.z;
    const float d3 = coeff_qk * vk.w;
    if (base + 3 < smem_w) {
        atomicAdd(s_dq_row + base + 0, d0);
        atomicAdd(s_dq_row + base + 1, d1);
        atomicAdd(s_dq_row + base + 2, d2);
        atomicAdd(s_dq_row + base + 3, d3);
    } else {
        atomicAdd((base + 0 < smem_w) ? (s_dq_row + base + 0) : (g_dq_row + base + 0), d0);
        atomicAdd((base + 1 < smem_w) ? (s_dq_row + base + 1) : (g_dq_row + base + 1), d1);
        atomicAdd((base + 2 < smem_w) ? (s_dq_row + base + 2) : (g_dq_row + base + 2), d2);
        atomicAdd((base + 3 < smem_w) ? (s_dq_row + base + 3) : (g_dq_row + base + 3), d3);
    }
}

}  // namespace hydra3::v71::kernels::detail
