#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <type_traits>

namespace hydra3::kernels::detail {

__device__ __forceinline__ float to_f32(__nv_bfloat16 x) {
    return __bfloat162float(x);
}

__device__ __forceinline__ float to_f32(float x) {
    return x;
}

template <typename T>
__device__ __forceinline__ T from_f32(float x);

template <>
__device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float x) {
    return __float2bfloat16(x);
}

template <>
__device__ __forceinline__ float from_f32<float>(float x) {
    return x;
}

__device__ __forceinline__ int desc_i8_at(uint4 d, int idx) {
    const unsigned int word = (idx < 4) ? d.x : ((idx < 8) ? d.y : ((idx < 12) ? d.z : d.w));
    const unsigned int shift = static_cast<unsigned int>((idx & 3) * 8);
    return static_cast<int>(static_cast<std::int8_t>((word >> shift) & 0xFFU));
}

template <typename T>
__device__ __forceinline__ float gelu_for(float x) {
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        const float inner = kSqrt2OverPi * x * (1.0f + 0.044715f * x * x);
        float th;
        asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(inner));
        return 0.5f * x * (1.0f + th);
    } else {
        return 0.5f * x * (1.0f + erff(x * 0.7071067811865475244f));
    }
}

template <typename T>
__device__ __forceinline__ float dgelu_for(float x) {
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        constexpr float kCoeff = 0.044715f;
        const float x2 = x * x;
        const float inner = kSqrt2OverPi * x * (1.0f + kCoeff * x2);
        float th;
        asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(inner));
        const float sech2 = 1.0f - th * th;
        return 0.5f * (1.0f + th + x * sech2 * kSqrt2OverPi * (1.0f + 3.0f * kCoeff * x2));
    } else {
        constexpr float kInvSqrt2 = 0.7071067811865475244f;
        constexpr float kInvSqrt2Pi = 0.39894228040143267794f;
        return 0.5f * (1.0f + erff(x * kInvSqrt2)) + x * kInvSqrt2Pi * expf(-0.5f * x * x);
    }
}

}  // namespace hydra3::kernels::detail
