#pragma once

#include "bwd_common_detail.cuh"

namespace hydra3::v72 {

__device__ __forceinline__ float dsilu_fast_bwd(float x) noexcept {
    const float s = __frcp_rn(1.0F + __expf(-x));
    return s * fmaf(x, 1.0F - s, 1.0F);
}

__device__ __forceinline__ std::uint32_t pack_f2_bf16_bwd(float a, float b) noexcept {
    const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const std::uint32_t*>(&h);
}

__device__ __forceinline__ uint4 pack_f8_bf16_bwd(const float* src) noexcept {
    const float4 lo = *reinterpret_cast<const float4*>(src);
    const float4 hi = *reinterpret_cast<const float4*>(src + 4);
    return make_uint4(
        pack_f2_bf16_bwd(lo.x, lo.y),
        pack_f2_bf16_bwd(lo.z, lo.w),
        pack_f2_bf16_bwd(hi.x, hi.y),
        pack_f2_bf16_bwd(hi.z, hi.w)
    );
}

__device__ __forceinline__ std::uint64_t warp_or_u64_bwd(std::uint64_t v) noexcept {
    std::uint32_t lo = static_cast<std::uint32_t>(v);
    std::uint32_t hi = static_cast<std::uint32_t>(v >> 32U);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lo |= __shfl_xor_sync(0xFFFFFFFFU, lo, off);
        hi |= __shfl_xor_sync(0xFFFFFFFFU, hi, off);
    }
    return (static_cast<std::uint64_t>(hi) << 32U) | static_cast<std::uint64_t>(lo);
}

template <int kVec>
__device__ __forceinline__ void load_bf16_vec_bwd(const Bf16* src, float* out) noexcept {
    if constexpr (kVec == 8) {
        const uint4 u = __ldg(reinterpret_cast<const uint4*>(src));
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
        out[0] = f0.x;
        out[1] = f0.y;
        out[2] = f1.x;
        out[3] = f1.y;
        out[4] = f2.x;
        out[5] = f2.y;
        out[6] = f3.x;
        out[7] = f3.y;
    } else if constexpr (kVec == 4) {
        const uint2 u = __ldg(reinterpret_cast<const uint2*>(src));
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        out[0] = f0.x;
        out[1] = f0.y;
        out[2] = f1.x;
        out[3] = f1.y;
    } else {
        const std::uint32_t u = __ldg(reinterpret_cast<const std::uint32_t*>(src));
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
        out[0] = f0.x;
        out[1] = f0.y;
    }
}

template <int kVec>
__device__ __forceinline__ void load_bf16_smem_vec_bwd(const Bf16* src, float* out) noexcept {
    if constexpr (kVec == 8) {
        const uint4 u = *reinterpret_cast<const uint4*>(src);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
        out[0] = f0.x;
        out[1] = f0.y;
        out[2] = f1.x;
        out[3] = f1.y;
        out[4] = f2.x;
        out[5] = f2.y;
        out[6] = f3.x;
        out[7] = f3.y;
    } else if constexpr (kVec == 4) {
        const uint2 u = *reinterpret_cast<const uint2*>(src);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        out[0] = f0.x;
        out[1] = f0.y;
        out[2] = f1.x;
        out[3] = f1.y;
    } else {
        const std::uint32_t u = *reinterpret_cast<const std::uint32_t*>(src);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
        out[0] = f0.x;
        out[1] = f0.y;
    }
}

template <int kVec>
__device__ __forceinline__ void store_bf16_vec_bwd(Bf16* dst, const float* in) noexcept {
    if constexpr (kVec == 8) {
        *reinterpret_cast<uint4*>(dst) = make_uint4(
            pack_f2_bf16_bwd(in[0], in[1]),
            pack_f2_bf16_bwd(in[2], in[3]),
            pack_f2_bf16_bwd(in[4], in[5]),
            pack_f2_bf16_bwd(in[6], in[7])
        );
    } else if constexpr (kVec == 4) {
        *reinterpret_cast<uint2*>(dst) =
            make_uint2(pack_f2_bf16_bwd(in[0], in[1]), pack_f2_bf16_bwd(in[2], in[3]));
    } else {
        *reinterpret_cast<std::uint32_t*>(dst) = pack_f2_bf16_bwd(in[0], in[1]);
    }
}

}  // namespace hydra3::v72
