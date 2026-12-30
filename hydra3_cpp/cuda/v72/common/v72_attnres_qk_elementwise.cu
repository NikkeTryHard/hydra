#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "hydra3/v72/v72_attnres_qk.hpp"
#include "v72_attnres_qk_detail.cuh"

namespace hydra3::v72 {
using namespace attnres_qk_detail;

// 3. Vectorized BF16/FP32 Elementwise Utilities

__global__ void __launch_bounds__(
    256,
    4
) v72_bf16_add_kernel(const Bf16* a, const Bf16* b, Bf16* dst, Sz numel) {
    const Sz idx = (static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x)) * 8U;
    if (idx + 8U <= numel) {
        const uint4 av = *reinterpret_cast<const uint4*>(a + idx);
        const uint4 bv = *reinterpret_cast<const uint4*>(b + idx);
        const float2 a0 = u32_to_f2(av.x);
        const float2 a1 = u32_to_f2(av.y);
        const float2 a2 = u32_to_f2(av.z);
        const float2 a3 = u32_to_f2(av.w);
        const float2 b0 = u32_to_f2(bv.x);
        const float2 b1 = u32_to_f2(bv.y);
        const float2 b2 = u32_to_f2(bv.z);
        const float2 b3 = u32_to_f2(bv.w);
        *reinterpret_cast<uint4*>(dst + idx) = make_uint4(
            f2_to_u32(a0.x + b0.x, a0.y + b0.y),
            f2_to_u32(a1.x + b1.x, a1.y + b1.y),
            f2_to_u32(a2.x + b2.x, a2.y + b2.y),
            f2_to_u32(a3.x + b3.x, a3.y + b3.y)
        );
    } else {
        for (Sz i = idx; i < numel; ++i) {
            dst[i] = __float2bfloat16(__bfloat162float(a[i]) + __bfloat162float(b[i]));
        }
    }
}

__global__ void __launch_bounds__(
    256,
    4
) v72_f32_to_bf16_kernel(const float* src, Bf16* dst, Sz numel) {
    const Sz idx = (static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x)) * 8U;
    if (idx + 8U <= numel) {
        const float4 lo = *reinterpret_cast<const float4*>(src + idx);
        const float4 hi = *reinterpret_cast<const float4*>(src + idx + 4U);
        *reinterpret_cast<uint4*>(dst + idx) = make_uint4(
            f2_to_u32(lo.x, lo.y),
            f2_to_u32(lo.z, lo.w),
            f2_to_u32(hi.x, hi.y),
            f2_to_u32(hi.z, hi.w)
        );
    } else {
        for (Sz i = idx; i < numel; ++i) {
            dst[i] = __float2bfloat16(src[i]);
        }
    }
}

__global__ void __launch_bounds__(
    256,
    4
) v72_bf16_add_into_f32_kernel(const Bf16* src, float* dst, Sz numel) {
    const Sz idx = (static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x)) * 8U;
    if (idx + 8U <= numel) {
        const uint4 sv = *reinterpret_cast<const uint4*>(src + idx);
        const float2 s0 = u32_to_f2(sv.x);
        const float2 s1 = u32_to_f2(sv.y);
        const float2 s2 = u32_to_f2(sv.z);
        const float2 s3 = u32_to_f2(sv.w);
        float4 lo = *reinterpret_cast<const float4*>(dst + idx);
        float4 hi = *reinterpret_cast<const float4*>(dst + idx + 4U);
        lo.x += s0.x;
        lo.y += s0.y;
        lo.z += s1.x;
        lo.w += s1.y;
        hi.x += s2.x;
        hi.y += s2.y;
        hi.z += s3.x;
        hi.w += s3.y;
        *reinterpret_cast<float4*>(dst + idx) = lo;
        *reinterpret_cast<float4*>(dst + idx + 4U) = hi;
    } else {
        for (Sz i = idx; i < numel; ++i) {
            dst[i] += __bfloat162float(src[i]);
        }
    }
}

}  // namespace hydra3::v72
