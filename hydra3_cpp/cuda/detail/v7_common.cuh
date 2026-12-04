#pragma once

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include "ln_common.cuh"

namespace hydra3::kernels::detail {

inline bool ptr_aligned16(const void* p) noexcept {
    return p == nullptr || ((reinterpret_cast<std::uintptr_t>(p) & 15U) == 0U);
}

inline bool ptr_aligned8(const void* p) noexcept {
    return p == nullptr || ((reinterpret_cast<std::uintptr_t>(p) & 7U) == 0U);
}

inline void validate_attnres_sources(int num_sources, int width) {
    if (num_sources < 1 || num_sources > 5) {
        throw std::invalid_argument("Block AttnRes num_sources must be in [1, 5]");
    }
    if (width <= 0) {
        throw std::invalid_argument("Block AttnRes width must be positive");
    }
}

template <int kI, typename Ptr>
__device__ __forceinline__ Ptr pick_ptr(Ptr p0, Ptr p1, Ptr p2, Ptr p3, Ptr p4) {
    if constexpr (kI == 0) {
        return p0;
    } else if constexpr (kI == 1) {
        return p1;
    } else if constexpr (kI == 2) {
        return p2;
    } else if constexpr (kI == 3) {
        return p3;
    } else {
        return p4;
    }
}

template <int kI, int kN, typename Fn>
__device__ __forceinline__ void unroll_k(Fn&& fn) {
    if constexpr (kI < kN) {
        fn(std::integral_constant<int, kI>{});
        unroll_k<kI + 1, kN>(fn);
    }
}

__device__ __forceinline__ float dot8(const Bf16x8& a, const Bf16x8& b) {
    const float2 a0 = __bfloat1622float2(a.v0), b0 = __bfloat1622float2(b.v0);
    const float2 a1 = __bfloat1622float2(a.v1), b1 = __bfloat1622float2(b.v1);
    const float2 a2 = __bfloat1622float2(a.v2), b2 = __bfloat1622float2(b.v2);
    const float2 a3 = __bfloat1622float2(a.v3), b3 = __bfloat1622float2(b.v3);
    return a0.x * b0.x + a0.y * b0.y + a1.x * b1.x + a1.y * b1.y + a2.x * b2.x + a2.y * b2.y +
        a3.x * b3.x + a3.y * b3.y;
}

template <typename T>
__device__ __forceinline__ float load_elem_f32(T v) {
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        return __bfloat162float(v);
    } else {
        return v;
    }
}

template <typename T>
__device__ __forceinline__ T store_elem_t(float v) {
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        return __float2bfloat16(v);
    } else {
        return v;
    }
}

bool try_launch_g1_attn_gate_fwd_bf16_wide(
    const __nv_bfloat16* attn_o_pre,
    const __nv_bfloat16* x_in,
    const __nv_bfloat16* w_gate,
    const __nv_bfloat16* b_gate,
    __nv_bfloat16* attn_o_out,
    float* gate_probs_out,
    std::uint8_t* attn_o_fp8_out,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    int rows,
    int width,
    int heads,
    cudaStream_t stream
);

bool try_launch_g1_attn_gate_bwd_bf16_wide(
    const __nv_bfloat16* d_y,
    const __nv_bfloat16* attn_o_pre,
    const float* gate_probs,
    __nv_bfloat16* d_attn_o_pre_out,
    float* d_z_out,
    float* d_b_gate_f32,
    int rows,
    int width,
    int heads,
    cudaStream_t stream
);

bool try_launch_g1_gate_proj_dx_bf16_wide(
    const float* d_z,
    const __nv_bfloat16* w_gate,
    __nv_bfloat16* d_x_in_inout,
    int rows,
    int width,
    int heads,
    cudaStream_t stream
);

bool try_launch_g1_gate_proj_dw_bf16_wide(
    const float* d_z,
    const __nv_bfloat16* x_in,
    float* d_w_gate_f32,
    int rows,
    int width,
    int heads,
    cudaStream_t stream
);

bool try_launch_accum_block_delta_bf16_wide(
    const __nv_bfloat16* partial_in,
    const __nv_bfloat16* x_in,
    const __nv_bfloat16* x_mid,
    const __nv_bfloat16* ff2_out,
    const __nv_bfloat16* ff2_bias,
    __nv_bfloat16* partial_out,
    int rows,
    int width,
    cudaStream_t stream
);

bool try_launch_bf16_add_inplace_vec8(
    __nv_bfloat16* dst_inout,
    const __nv_bfloat16* src,
    std::size_t numel,
    cudaStream_t stream
);

}  // namespace hydra3::kernels::detail
