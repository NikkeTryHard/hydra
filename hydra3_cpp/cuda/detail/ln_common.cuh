#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace hydra3::kernels::detail {

inline constexpr float kLnEps = 1e-5f;
inline constexpr unsigned int kFullMask = 0xFFFFFFFFU;
inline constexpr int kLnBlockThreads = 128;  // 4 warps = 4 rows per CTA

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

__device__ __forceinline__ float half_warp_sum(float v, unsigned int mask) {
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v += __shfl_xor_sync(mask, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max_ln(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(kFullMask, v, off));
    }
    return v;
}

__device__ __forceinline__ float half_warp_max(float v, unsigned int mask) {
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(mask, v, off));
    }
    return v;
}

__device__ __forceinline__ void store_fp8x8_e4m3(
    std::uint8_t* dst,
    float inv_scale,
    float a0,
    float a1,
    float a2,
    float a3,
    float a4,
    float a5,
    float a6,
    float a7
) {
    const __nv_fp8x2_e4m3 p0(make_float2(a0 * inv_scale, a1 * inv_scale));
    const __nv_fp8x2_e4m3 p1(make_float2(a2 * inv_scale, a3 * inv_scale));
    const __nv_fp8x2_e4m3 p2(make_float2(a4 * inv_scale, a5 * inv_scale));
    const __nv_fp8x2_e4m3 p3(make_float2(a6 * inv_scale, a7 * inv_scale));
    const std::uint32_t lo =
        static_cast<std::uint32_t>(p0.__x) | (static_cast<std::uint32_t>(p1.__x) << 16U);
    const std::uint32_t hi =
        static_cast<std::uint32_t>(p2.__x) | (static_cast<std::uint32_t>(p3.__x) << 16U);
    *reinterpret_cast<uint2*>(dst) = make_uint2(lo, hi);
}

__device__ __forceinline__ void store_fp8x4_e5m2(
    std::uint8_t* dst,
    float inv_scale,
    float a0,
    float a1,
    float a2,
    float a3
) {
    const __nv_fp8x2_e5m2 p0(make_float2(a0 * inv_scale, a1 * inv_scale));
    const __nv_fp8x2_e5m2 p1(make_float2(a2 * inv_scale, a3 * inv_scale));
    *reinterpret_cast<std::uint32_t*>(dst) =
        static_cast<std::uint32_t>(p0.__x) | (static_cast<std::uint32_t>(p1.__x) << 16U);
}

__device__ __forceinline__ void store_fp8x8_e5m2(
    std::uint8_t* dst,
    float inv_scale,
    float a0,
    float a1,
    float a2,
    float a3,
    float a4,
    float a5,
    float a6,
    float a7
) {
    const __nv_fp8x2_e5m2 p0(make_float2(a0 * inv_scale, a1 * inv_scale));
    const __nv_fp8x2_e5m2 p1(make_float2(a2 * inv_scale, a3 * inv_scale));
    const __nv_fp8x2_e5m2 p2(make_float2(a4 * inv_scale, a5 * inv_scale));
    const __nv_fp8x2_e5m2 p3(make_float2(a6 * inv_scale, a7 * inv_scale));
    const std::uint32_t lo =
        static_cast<std::uint32_t>(p0.__x) | (static_cast<std::uint32_t>(p1.__x) << 16U);
    const std::uint32_t hi =
        static_cast<std::uint32_t>(p2.__x) | (static_cast<std::uint32_t>(p3.__x) << 16U);
    *reinterpret_cast<uint2*>(dst) = make_uint2(lo, hi);
}

struct Bf16x4 {
    __nv_bfloat162 lo;
    __nv_bfloat162 hi;
};

struct Bf16x8 {
    __nv_bfloat162 v0;
    __nv_bfloat162 v1;
    __nv_bfloat162 v2;
    __nv_bfloat162 v3;
};

__device__ __forceinline__ Bf16x4 load_bf16x4(const __nv_bfloat16* ptr) {
    const uint2 raw = *reinterpret_cast<const uint2*>(ptr);
    Bf16x4 out;
    out.lo = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
    out.hi = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
    return out;
}

__device__ __forceinline__ Bf16x8 load_bf16x8(const __nv_bfloat16* ptr) {
    const uint4 raw = *reinterpret_cast<const uint4*>(ptr);
    Bf16x8 out;
    out.v0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
    out.v1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
    out.v2 = *reinterpret_cast<const __nv_bfloat162*>(&raw.z);
    out.v3 = *reinterpret_cast<const __nv_bfloat162*>(&raw.w);
    return out;
}

__device__ __forceinline__ void store_bf16x4(
    __nv_bfloat16* ptr,
    float a,
    float b,
    float c,
    float d
) {
    const __nv_bfloat162 lo = __floats2bfloat162_rn(a, b);
    const __nv_bfloat162 hi = __floats2bfloat162_rn(c, d);
    uint2 raw;
    raw.x = *reinterpret_cast<const unsigned int*>(&lo);
    raw.y = *reinterpret_cast<const unsigned int*>(&hi);
    *reinterpret_cast<uint2*>(ptr) = raw;
}

__device__ __forceinline__ void store_bf16x8_raw(
    __nv_bfloat16* ptr,
    __nv_bfloat162 v0,
    __nv_bfloat162 v1,
    __nv_bfloat162 v2,
    __nv_bfloat162 v3
) {
    uint4 raw;
    raw.x = *reinterpret_cast<const unsigned int*>(&v0);
    raw.y = *reinterpret_cast<const unsigned int*>(&v1);
    raw.z = *reinterpret_cast<const unsigned int*>(&v2);
    raw.w = *reinterpret_cast<const unsigned int*>(&v3);
    *reinterpret_cast<uint4*>(ptr) = raw;
}

__device__ __forceinline__ void store_bf16x8(
    __nv_bfloat16* ptr,
    float f0,
    float f1,
    float f2,
    float f3,
    float f4,
    float f5,
    float f6,
    float f7
) {
    store_bf16x8_raw(
        ptr,
        __floats2bfloat162_rn(f0, f1),
        __floats2bfloat162_rn(f2, f3),
        __floats2bfloat162_rn(f4, f5),
        __floats2bfloat162_rn(f6, f7)
    );
}

__device__ __forceinline__ float exact_dgelu_f32(float z) {
    constexpr float kInvSqrt2 = 0.7071067811865475244f;
    constexpr float kInvSqrt2Pi = 0.39894228040143267794f;
    return 0.5f * (1.0f + erff(z * kInvSqrt2)) + z * kInvSqrt2Pi * expf(-0.5f * z * z);
}

__device__ __forceinline__ float fast_dgelu_bf16_f32(float x) {
    // Derivative of cuBLASLt's tanh-GELU epilogue using single-instruction hardware
    // tanh.approx.f32. Matches the exact erf derivative within 4.2e-4 (18x tighter
    // than 1 BF16 ULP).
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
    const float x2 = x * x;
    const float inner = kSqrt2OverPi * x * (1.0f + kCoeff * x2);
    float th;
    asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(inner));
    const float sech2 = 1.0f - th * th;
    const float d_inner = kSqrt2OverPi * (1.0f + 3.0f * kCoeff * x2);
    return 0.5f * (1.0f + th + x * sech2 * d_inner);
}

template <typename T>
__global__ void gather_pair_kernel(
    const T* __restrict__ encoded,
    T* __restrict__ pair_out,
    int batch,
    int seq_len,
    int idx0,
    int idx1,
    int width
) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    const std::size_t total = static_cast<std::size_t>(batch) * static_cast<std::size_t>(2 * width);
    if (idx >= total) {
        return;
    }
    const int b = static_cast<int>(idx / static_cast<std::size_t>(2 * width));
    const int col =
        static_cast<int>(idx - static_cast<std::size_t>(b) * static_cast<std::size_t>(2 * width));
    const int tok = (col < width) ? idx0 : idx1;
    const int c = (col < width) ? col : (col - width);
    pair_out[idx] = encoded
        [(static_cast<std::size_t>(b) * static_cast<std::size_t>(seq_len) +
          static_cast<std::size_t>(tok)) *
             static_cast<std::size_t>(width) +
         static_cast<std::size_t>(c)];
}

inline unsigned int ln_blocks(int rows) {
    return (static_cast<unsigned int>(rows) + 3U) / 4U;
}

inline unsigned int ln_blocks_8(int rows) {
    return (static_cast<unsigned int>(rows) + 7U) / 8U;
}

void launch_ln_bwd_bf16_d128_2stage(
    const __nv_bfloat16* dy,
    const __nv_bfloat16* x,
    const __nv_bfloat16* gamma,
    const float* mean,
    const float* rstd,
    __nv_bfloat16* dx,
    float* dgamma_f32,
    float* dbeta_f32,
    int rows,
    bool add_dx,
    cudaStream_t stream,
    float* dx_bias_grad_f32,
    std::uint8_t* dx_fp8_e5m2,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    float* partial_buf
);

void launch_ln_fwd_bf16_to_fp8_wide(
    const __nv_bfloat16* x,
    const __nv_bfloat16* gamma,
    const __nv_bfloat16* beta,
    std::uint8_t* y_fp8,
    float* mean_out,
    float* rstd_out,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    int rows,
    int width,
    cudaStream_t stream
);

void launch_add_ln_fwd_bf16_to_fp8_wide(
    const __nv_bfloat16* res,
    const __nv_bfloat16* branch,
    const __nv_bfloat16* branch_bias,
    __nv_bfloat16* res_out,
    const __nv_bfloat16* gamma,
    const __nv_bfloat16* beta,
    std::uint8_t* ln_out_fp8,
    float* mean_out,
    float* rstd_out,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    int rows,
    int width,
    cudaStream_t stream
);

void launch_ln_bwd_bf16_to_fp8_wide(
    const __nv_bfloat16* dy,
    const __nv_bfloat16* x,
    const __nv_bfloat16* gamma,
    const float* mean,
    const float* rstd,
    __nv_bfloat16* dx,
    float* dgamma_f32,
    float* dbeta_f32,
    std::uint8_t* dx_fp8_e5m2,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    int rows,
    int width,
    bool add_dx,
    cudaStream_t stream
);

bool try_launch_ln_bwd_bf16_wide(
    const __nv_bfloat16* dy,
    const __nv_bfloat16* x,
    const __nv_bfloat16* gamma,
    const float* mean,
    const float* rstd,
    __nv_bfloat16* dx,
    float* dgamma_f32,
    float* dbeta_f32,
    int rows,
    int width,
    bool add_dx,
    float* dx_bias_grad_f32,
    cudaStream_t stream
);

}  // namespace hydra3::kernels::detail
