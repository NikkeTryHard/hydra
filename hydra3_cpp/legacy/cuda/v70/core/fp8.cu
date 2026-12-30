#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "hydra3/g4_profile.hpp"
#include "hydra3/kernels.cuh"

namespace hydra3::kernels {

namespace {

constexpr float kFp8E4M3Max = 448.0f;
constexpr float kFp8E5M2Max = 57344.0f;
constexpr float kMinFp8Scale = 1e-12f;
constexpr unsigned int kFullMask = 0xFFFFFFFFU;

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(kFullMask, v, off));
    }
    return v;
}

__device__ __forceinline__ float fast_tanh_fp8(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float fast_gelu_f32(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    const float inner = kSqrt2OverPi * x * (1.0f + 0.044715f * x * x);
    return 0.5f * x * (1.0f + fast_tanh_fp8(inner));
}

__device__ __forceinline__ float2 fast_gelu_pair_bf16x2(float2 x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    const float i0 = kSqrt2OverPi * x.x * (1.0f + 0.044715f * x.x * x.x);
    const float i1 = kSqrt2OverPi * x.y * (1.0f + 0.044715f * x.y * x.y);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const __nv_bfloat162 in2 = __floats2bfloat162_rn(i0, i1);
    const std::uint32_t in_u = *reinterpret_cast<const std::uint32_t*>(&in2);
    std::uint32_t out_u = 0U;
    asm("tanh.approx.bf16x2 %0, %1;" : "=r"(out_u) : "r"(in_u));
    const float2 th = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&out_u));
    return make_float2(0.5f * x.x * (1.0f + th.x), 0.5f * x.y * (1.0f + th.y));
#else
    return make_float2(
        0.5f * x.x * (1.0f + fast_tanh_fp8(i0)),
        0.5f * x.y * (1.0f + fast_tanh_fp8(i1))
    );
#endif
}

struct U32x8 {
    std::uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
};

__device__ __forceinline__ U32x8 load_v8_b32(const void* ptr) {
    U32x8 o;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm("ld.global.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=r"(o.r0),
          "=r"(o.r1),
          "=r"(o.r2),
          "=r"(o.r3),
          "=r"(o.r4),
          "=r"(o.r5),
          "=r"(o.r6),
          "=r"(o.r7)
        : "l"(ptr));
#else
    const uint4 a = reinterpret_cast<const uint4*>(ptr)[0];
    const uint4 b = reinterpret_cast<const uint4*>(ptr)[1];
    o.r0 = a.x;
    o.r1 = a.y;
    o.r2 = a.z;
    o.r3 = a.w;
    o.r4 = b.x;
    o.r5 = b.y;
    o.r6 = b.z;
    o.r7 = b.w;
#endif
    return o;
}

__device__ __forceinline__ void store_cg_v4_b32(void* ptr, uint4 v) {
    asm("st.global.cg.v4.b32 [%0], {%1, %2, %3, %4};"
        :
        : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

__device__ __forceinline__ uint4 load_cs_v4_u32(const void* ptr) {
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ float amax_bf16x8(uint4 v) {
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
    const float m0 = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    const float m1 = fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y)));
    return fmaxf(m0, m1);
}

template <typename Fp8x2T>
__device__ __forceinline__ std::uint32_t pack_fp8x4_pair(float2 a, float2 b, float inv_scale) {
    const Fp8x2T p0(make_float2(a.x * inv_scale, a.y * inv_scale));
    const Fp8x2T p1(make_float2(b.x * inv_scale, b.y * inv_scale));
    return static_cast<std::uint32_t>(p0.__x) | (static_cast<std::uint32_t>(p1.__x) << 16U);
}

template <typename Fp8x2T>
__device__ __forceinline__ uint2 pack_bf16x8_fp8(uint4 raw, float inv_scale) {
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
    return make_uint2(
        pack_fp8x4_pair<Fp8x2T>(f0, f1, inv_scale),
        pack_fp8x4_pair<Fp8x2T>(f2, f3, inv_scale)
    );
}

__device__ __forceinline__ void flush_warp_amax(float local_max, std::uint32_t* d_amax_cur) {
    local_max = warp_max(local_max);
    if ((threadIdx.x & 31U) == 0U && d_amax_cur != nullptr && isfinite(local_max)) {
        const std::uint32_t u = __float_as_uint(local_max);
        if (u > *d_amax_cur) {
            atomicMax(d_amax_cur, u);
        }
    }
}

constexpr std::size_t kWeightChunkElems = 32768U;
constexpr std::size_t kWeightMaxChunks = 64U;

__host__ __device__ __forceinline__ std::size_t weight_mat_chunks(std::size_t n) noexcept {
    const std::size_t c = (n + kWeightChunkElems - 1U) / kWeightChunkElems;
    return (c == 0U) ? 1U : ((c > kWeightMaxChunks) ? kWeightMaxChunks : c);
}

struct Fp8WeightScaleBatch {
    float* scale[Fp8WeightBatch::kMaxMats]{};
    int count = 0;
};

__global__ __launch_bounds__(256) void zero_fp8_weight_amax_kernel(Fp8WeightScaleBatch sb) {
    for (int i = static_cast<int>(threadIdx.x); i < sb.count; i += 256) {
        *reinterpret_cast<std::uint32_t*>(sb.scale[i]) = 0U;
    }
}

// Multi-CTA per-matrix absmax reduction using vectorized 16B loads and a single
// atomicMax per CTA into batch.scale[m] (reused as u32 amax before finalize).
__global__ __launch_bounds__(256) void reduce_fp8_weight_amax_kernel(Fp8WeightBatch batch) {
    const int m_idx = static_cast<int>(blockIdx.x);
    if (m_idx >= batch.count) {
        return;
    }
    const std::size_t n = batch.numel[m_idx];
    const std::size_t m_chunks = weight_mat_chunks(n);
    const std::size_t chunk = static_cast<std::size_t>(blockIdx.y);
    if (chunk >= m_chunks) {
        return;
    }
    const __nv_bfloat16* src = batch.src[m_idx];
    const std::size_t n8 = n / 8U;
    const std::size_t per_c = (n8 + m_chunks - 1U) / m_chunks;
    const std::size_t i0 = chunk * per_c;
    const std::size_t i1 = (i0 + per_c < n8) ? (i0 + per_c) : n8;

    const auto* src_v = reinterpret_cast<const uint4*>(src);
    float local_max = 0.0f;
    for (std::size_t i = i0 + static_cast<std::size_t>(threadIdx.x); i < i1; i += 256U) {
        local_max = fmaxf(local_max, amax_bf16x8(src_v[i]));
    }
    if (chunk + 1U == m_chunks) {
        for (std::size_t i = n8 * 8U + static_cast<std::size_t>(threadIdx.x); i < n; i += 256U) {
            local_max = fmaxf(local_max, fabsf(__bfloat162float(src[i])));
        }
    }
    local_max = warp_max(local_max);
    __shared__ float s_wmax[8];
    if ((threadIdx.x & 31U) == 0U) {
        s_wmax[threadIdx.x >> 5U] = local_max;
    }
    __syncthreads();
    if (threadIdx.x == 0U) {
        float amax = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            amax = fmaxf(amax, s_wmax[w]);
        }
        if (isfinite(amax) && amax > 0.0f) {
            atomicMax(reinterpret_cast<std::uint32_t*>(batch.scale[m_idx]), __float_as_uint(amax));
        }
    }
}

__global__ __launch_bounds__(256) void finalize_fp8_weight_scales_kernel(Fp8WeightScaleBatch sb) {
    for (int i = static_cast<int>(threadIdx.x); i < sb.count; i += 256) {
        const std::uint32_t u = *reinterpret_cast<const std::uint32_t*>(sb.scale[i]);
        const float amax = __uint_as_float(u);
        *sb.scale[i] =
            isfinite(amax) ? fmaxf(amax * (1.0f / kFp8E4M3Max), kMinFp8Scale) : kMinFp8Scale;
    }
}

// Multi-CTA BF16 -> FP8 E4M3 quantization using finalized per-matrix scales.
__global__ __launch_bounds__(256) void quantize_fp8_weights_kernel(Fp8WeightBatch batch) {
    const int m_idx = static_cast<int>(blockIdx.x);
    if (m_idx >= batch.count) {
        return;
    }
    const std::size_t n = batch.numel[m_idx];
    const std::size_t m_chunks = weight_mat_chunks(n);
    const std::size_t chunk = static_cast<std::size_t>(blockIdx.y);
    if (chunk >= m_chunks) {
        return;
    }
    const __nv_bfloat16* src = batch.src[m_idx];
    auto* dst = reinterpret_cast<__nv_fp8_e4m3*>(batch.dst[m_idx]);
    const float inv_scale = 1.0f / (*batch.scale[m_idx]);
    std::uint8_t* dst_t = batch.dst_t[m_idx];
    const auto rows_u = static_cast<std::size_t>(batch.rows[m_idx]);
    const auto cols_u = static_cast<std::size_t>(batch.cols[m_idx]);
    if (dst_t != nullptr && rows_u > 0U && cols_u > 0U && (rows_u % 64U) == 0U &&
        (cols_u % 64U) == 0U) {
        __shared__ std::uint8_t s_tile64[64][65];
        const std::size_t lr0 = static_cast<std::size_t>(threadIdx.x >> 3U);
        const std::size_t lc8 = static_cast<std::size_t>(threadIdx.x & 7U) * 8U;
        const std::size_t num_ct = cols_u / 64U;
        const std::size_t total_tiles = (rows_u / 64U) * num_ct;
        for (std::size_t t = chunk; t < total_tiles; t += m_chunks) {
            const std::size_t rb = (t / num_ct) * 64U;
            const std::size_t cb = (t % num_ct) * 64U;
#pragma unroll
            for (std::size_t p = 0U; p < 2U; ++p) {
                const std::size_t lr = lr0 + p * 32U;
                const std::size_t r = rb + lr;
                const std::size_t c = cb + lc8;
                const uint4 raw = load_cs_v4_u32(src + r * cols_u + c);
                const uint2 pk = pack_bf16x8_fp8<__nv_fp8x2_e4m3>(raw, inv_scale);
                *reinterpret_cast<uint2*>(dst + r * cols_u + c) = pk;
                s_tile64[lr][lc8 + 0U] = static_cast<std::uint8_t>(pk.x & 0xFFU);
                s_tile64[lr][lc8 + 1U] = static_cast<std::uint8_t>((pk.x >> 8U) & 0xFFU);
                s_tile64[lr][lc8 + 2U] = static_cast<std::uint8_t>((pk.x >> 16U) & 0xFFU);
                s_tile64[lr][lc8 + 3U] = static_cast<std::uint8_t>((pk.x >> 24U) & 0xFFU);
                s_tile64[lr][lc8 + 4U] = static_cast<std::uint8_t>(pk.y & 0xFFU);
                s_tile64[lr][lc8 + 5U] = static_cast<std::uint8_t>((pk.y >> 8U) & 0xFFU);
                s_tile64[lr][lc8 + 6U] = static_cast<std::uint8_t>((pk.y >> 16U) & 0xFFU);
                s_tile64[lr][lc8 + 7U] = static_cast<std::uint8_t>((pk.y >> 24U) & 0xFFU);
            }
            __syncthreads();
#pragma unroll
            for (std::size_t p = 0U; p < 2U; ++p) {
                const std::size_t lr = lr0 + p * 32U;
                const std::uint32_t tlo = static_cast<std::uint32_t>(s_tile64[lc8 + 0U][lr]) |
                    (static_cast<std::uint32_t>(s_tile64[lc8 + 1U][lr]) << 8U) |
                    (static_cast<std::uint32_t>(s_tile64[lc8 + 2U][lr]) << 16U) |
                    (static_cast<std::uint32_t>(s_tile64[lc8 + 3U][lr]) << 24U);
                const std::uint32_t thi = static_cast<std::uint32_t>(s_tile64[lc8 + 4U][lr]) |
                    (static_cast<std::uint32_t>(s_tile64[lc8 + 5U][lr]) << 8U) |
                    (static_cast<std::uint32_t>(s_tile64[lc8 + 6U][lr]) << 16U) |
                    (static_cast<std::uint32_t>(s_tile64[lc8 + 7U][lr]) << 24U);
                *reinterpret_cast<uint2*>(dst_t + (cb + lr) * rows_u + (rb + lc8)) =
                    make_uint2(tlo, thi);
            }
            __syncthreads();
        }
        return;
    }
    if (dst_t != nullptr && rows_u > 0U && cols_u > 0U && (rows_u % 32U) == 0U &&
        (cols_u % 32U) == 0U) {
        __shared__ std::uint8_t s_tile[32][33];
        const std::size_t lr = static_cast<std::size_t>(threadIdx.x >> 3U);
        const std::size_t lc4 = static_cast<std::size_t>(threadIdx.x & 7U) * 4U;
        const std::size_t num_ct = cols_u / 32U;
        const std::size_t total_tiles = (rows_u / 32U) * num_ct;
        for (std::size_t t = chunk; t < total_tiles; t += m_chunks) {
            const std::size_t rb = (t / num_ct) * 32U;
            const std::size_t cb = (t % num_ct) * 32U;
            const std::size_t r = rb + lr;
            const std::size_t c = cb + lc4;
            const uint2 raw = *reinterpret_cast<const uint2*>(src + r * cols_u + c);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            const __nv_fp8x2_e4m3 p0(make_float2(f0.x * inv_scale, f0.y * inv_scale));
            const __nv_fp8x2_e4m3 p1(make_float2(f1.x * inv_scale, f1.y * inv_scale));
            const std::uint32_t packed =
                static_cast<std::uint32_t>(p0.__x) | (static_cast<std::uint32_t>(p1.__x) << 16U);
            *reinterpret_cast<std::uint32_t*>(dst + r * cols_u + c) = packed;
            s_tile[lr][lc4 + 0U] = static_cast<std::uint8_t>(packed & 0xFFU);
            s_tile[lr][lc4 + 1U] = static_cast<std::uint8_t>((packed >> 8U) & 0xFFU);
            s_tile[lr][lc4 + 2U] = static_cast<std::uint8_t>((packed >> 16U) & 0xFFU);
            s_tile[lr][lc4 + 3U] = static_cast<std::uint8_t>((packed >> 24U) & 0xFFU);
            __syncthreads();
            const std::uint32_t tpacked = static_cast<std::uint32_t>(s_tile[lc4 + 0U][lr]) |
                (static_cast<std::uint32_t>(s_tile[lc4 + 1U][lr]) << 8U) |
                (static_cast<std::uint32_t>(s_tile[lc4 + 2U][lr]) << 16U) |
                (static_cast<std::uint32_t>(s_tile[lc4 + 3U][lr]) << 24U);
            *reinterpret_cast<std::uint32_t*>(dst_t + (cb + lr) * rows_u + (rb + lc4)) = tpacked;
            __syncthreads();
        }
        return;
    }
    const std::size_t n8 = n / 8U;
    const std::size_t per_c = (n8 + m_chunks - 1U) / m_chunks;
    const std::size_t i0 = chunk * per_c;
    const std::size_t i1 = (i0 + per_c < n8) ? (i0 + per_c) : n8;
    const auto* src_v = reinterpret_cast<const uint4*>(src);
    auto* dst_v = reinterpret_cast<uint2*>(dst);
    for (std::size_t i = i0 + static_cast<std::size_t>(threadIdx.x); i < i1; i += 256U) {
        dst_v[i] = pack_bf16x8_fp8<__nv_fp8x2_e4m3>(load_cs_v4_u32(src_v + i), inv_scale);
    }
    if (chunk + 1U == m_chunks) {
        for (std::size_t i = n8 * 8U + static_cast<std::size_t>(threadIdx.x); i < n; i += 256U) {
            dst[i] = __nv_fp8_e4m3(__bfloat162float(src[i]) * inv_scale);
        }
    }
}

// Grid-stride 16B vectorized absmax reduction over BF16 tensors.
// When kPosOnlyForGelu is true, computes max(0.17f, max_i src[i]) as a tight,
// zero-transcendental upper bound on |GELU(src[i])|.
template <bool kPosOnlyForGelu>
__global__ __launch_bounds__(256) void reduce_amax_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ src,
    std::uint32_t* __restrict__ d_amax_u32,
    std::size_t n8
) {
    const std::size_t tid =
        static_cast<std::size_t>(blockIdx.x) * 256U + static_cast<std::size_t>(threadIdx.x);
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * 256U;
    const auto* src_v = reinterpret_cast<const uint4*>(src);

    float local_max = kPosOnlyForGelu ? 0.17f : 0.0f;
    for (std::size_t i = tid; i < n8; i += stride) {
        const uint4 v = src_v[i];
        if constexpr (kPosOnlyForGelu) {
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
            local_max = fmaxf(local_max, fmaxf(fmaxf(f0.x, f0.y), fmaxf(f1.x, f1.y)));
            local_max = fmaxf(local_max, fmaxf(fmaxf(f2.x, f2.y), fmaxf(f3.x, f3.y)));
        } else {
            local_max = fmaxf(local_max, amax_bf16x8(v));
        }
    }

    local_max = warp_max(local_max);
    __shared__ float s_wmax[8];
    if ((threadIdx.x & 31U) == 0U) {
        s_wmax[threadIdx.x >> 5U] = local_max;
    }
    __syncthreads();
    if (threadIdx.x == 0U) {
        float amax = kPosOnlyForGelu ? 0.17f : 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            amax = fmaxf(amax, s_wmax[w]);
        }
        if (isfinite(amax)) {
            atomicMax(d_amax_u32, __float_as_uint(amax));
        }
    }
}

// Vectorized 16B -> 8B cast from BF16 to FP8 (E4M3 or E5M2) using device amax.
template <bool kIsE5M2>
__global__ __launch_bounds__(256) void bf16_to_fp8_vec8_kernel(
    const __nv_bfloat16* __restrict__ src,
    std::uint8_t* __restrict__ dst,
    const std::uint32_t* __restrict__ d_amax_u32,
    float* __restrict__ d_scale_out,
    std::size_t n8
) {
    constexpr float kMaxVal = kIsE5M2 ? kFp8E5M2Max : kFp8E4M3Max;
    const float amax = __uint_as_float(*d_amax_u32);
    const float scale = fmaxf(amax * (1.0f / kMaxVal), kMinFp8Scale);
    const float inv_scale = 1.0f / scale;
    if (blockIdx.x == 0U && threadIdx.x == 0U) {
        *d_scale_out = scale;
    }

    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * 256U + static_cast<std::size_t>(threadIdx.x);
    if (idx >= n8) {
        return;
    }
    const uint4 v = reinterpret_cast<const uint4*>(src)[idx];
    using Fp8x2T = std::conditional_t<kIsE5M2, __nv_fp8x2_e5m2, __nv_fp8x2_e4m3>;
    reinterpret_cast<uint2*>(dst)[idx] = pack_bf16x8_fp8<Fp8x2T>(v, inv_scale);
}

// Fused GELU(pre_gelu) -> FP8 E4M3 vectorized kernel (never writes BF16 ff0_act).
__global__ __launch_bounds__(256) void gelu_bf16_to_fp8_vec8_kernel(
    const __nv_bfloat16* __restrict__ pre_gelu,
    std::uint8_t* __restrict__ dst_e4m3,
    const std::uint32_t* __restrict__ d_amax_u32,
    float* __restrict__ d_scale_out,
    std::size_t n8
) {
    const float amax = __uint_as_float(*d_amax_u32);
    const float scale = fmaxf(amax * (1.0f / kFp8E4M3Max), kMinFp8Scale);
    const float inv_scale = 1.0f / scale;
    if (blockIdx.x == 0U && threadIdx.x == 0U) {
        *d_scale_out = scale;
    }

    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * 256U + static_cast<std::size_t>(threadIdx.x);
    if (idx >= n8) {
        return;
    }
    const uint4 v = reinterpret_cast<const uint4*>(pre_gelu)[idx];
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
    const float2 g0 = make_float2(fast_gelu_f32(f0.x), fast_gelu_f32(f0.y));
    const float2 g1 = make_float2(fast_gelu_f32(f1.x), fast_gelu_f32(f1.y));
    const float2 g2 = make_float2(fast_gelu_f32(f2.x), fast_gelu_f32(f2.y));
    const float2 g3 = make_float2(fast_gelu_f32(f3.x), fast_gelu_f32(f3.y));
    reinterpret_cast<uint2*>(dst_e4m3)[idx] = make_uint2(
        pack_fp8x4_pair<__nv_fp8x2_e4m3>(g0, g1, inv_scale),
        pack_fp8x4_pair<__nv_fp8x2_e4m3>(g2, g3, inv_scale)
    );
}

__global__ __launch_bounds__(128) void fp8_init_delayed_scales_kernel(Fp8DelayedScaleState st) {
    for (int i = static_cast<int>(threadIdx.x); i < st.total_slots;
         i += static_cast<int>(blockDim.x)) {
        const bool is_e4m3 = (i < st.num_e4m3);
        const float sc = is_e4m3 ? (16.0f / kFp8E4M3Max) : (1.0f / 256.0f);
        st.scale[i] = sc;
        st.inv_scale[i] = 1.0f / sc;
        st.amax_cur[i] = 0U;
        for (int h = 0; h < kFp8AmaxHistLen; ++h) {
            st.amax_hist[i * kFp8AmaxHistLen + h] = 0.0f;
        }
    }
    if (threadIdx.x == 0U) {
        *st.hist_cursor = 0U;
        if (st.freeze_flag != nullptr) {
            *st.freeze_flag = 0U;
        }
    }
}

__global__ __launch_bounds__(128) void fp8_update_delayed_scales_kernel(Fp8DelayedScaleState st) {
    if (st.freeze_flag != nullptr && *st.freeze_flag != 0U) {
        for (int i = static_cast<int>(threadIdx.x); i < st.total_slots;
             i += static_cast<int>(blockDim.x)) {
            st.amax_cur[i] = 0U;
        }
        return;
    }
    const std::uint32_t cur_idx =
        (*st.hist_cursor) & static_cast<std::uint32_t>(kFp8AmaxHistLen - 1);
    for (int i = static_cast<int>(threadIdx.x); i < st.total_slots;
         i += static_cast<int>(blockDim.x)) {
        const bool is_e4m3 = (i < st.num_e4m3);
        const float cur = __uint_as_float(st.amax_cur[i]);
        st.amax_cur[i] = 0U;
        float* hrow = st.amax_hist + i * kFp8AmaxHistLen;
        if (isfinite(cur)) {
            hrow[cur_idx] = cur;
        }
        float amax = 0.0f;
#pragma unroll
        for (int h = 0; h < kFp8AmaxHistLen; ++h) {
            amax = fmaxf(amax, hrow[h]);
        }
        if (isfinite(amax) && amax > 0.0f) {
            const float sc = is_e4m3 ? fmaxf(amax * (1.25f / kFp8E4M3Max), kMinFp8Scale)
                                     : fmaxf(amax * (1.0f / 256.0f), kMinFp8Scale);
            st.scale[i] = sc;
            st.inv_scale[i] = 1.0f / sc;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0U) {
        *st.hist_cursor = (*st.hist_cursor) + 1U;
    }
}

__device__ __forceinline__ std::uint32_t pack_i8x4_pre(float a0, float a1, float a2, float a3) {
    const auto q = [](float x) -> std::uint32_t {
        const int v = __float2int_rn(fminf(fmaxf(x * 20.0f, -127.0f), 127.0f));
        return static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(v)));
    };
    return q(a0) | (q(a1) << 8U) | (q(a2) << 16U) | (q(a3) << 24U);
}

// Persistent 256-bit Blackwell LDG.256 + packed tanh.approx.bf16x2 GELU -> FP8 E4M3.
// Processes 16 BF16 elements per thread per iteration with 16-byte cg/cs writes.
template <bool kSavePreI8>
__global__ __launch_bounds__(256) void gelu_bf16_to_fp8_delayed_vec16_kernel(
    const __nv_bfloat16* __restrict__ pre_gelu,
    std::uint8_t* __restrict__ dst_e4m3,
    std::int8_t* __restrict__ pre_i8_out,
    const float* __restrict__ d_inv_scale,
    std::uint32_t* __restrict__ d_amax_cur,
    std::size_t n16
) {
    const float inv_scale = *d_inv_scale;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * 256U;
    float local_max = 0.0f;
    auto* dst_u4 = reinterpret_cast<uint4*>(dst_e4m3);
    auto* pre_u4 = reinterpret_cast<uint4*>(pre_i8_out);

    for (std::size_t idx =
             static_cast<std::size_t>(blockIdx.x) * 256U + static_cast<std::size_t>(threadIdx.x);
         idx < n16;
         idx += stride) {
        const U32x8 v = load_v8_b32(pre_gelu + idx * 16U);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.r0));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.r1));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.r2));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.r3));
        const float2 f4 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.r4));
        const float2 f5 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.r5));
        const float2 f6 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.r6));
        const float2 f7 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.r7));
        if constexpr (kSavePreI8) {
            const uint4 q = make_uint4(
                pack_i8x4_pre(f0.x, f0.y, f1.x, f1.y),
                pack_i8x4_pre(f2.x, f2.y, f3.x, f3.y),
                pack_i8x4_pre(f4.x, f4.y, f5.x, f5.y),
                pack_i8x4_pre(f6.x, f6.y, f7.x, f7.y)
            );
            __stcs(&pre_u4[idx], q);
        }
        const float2 g0 = fast_gelu_pair_bf16x2(f0);
        const float2 g1 = fast_gelu_pair_bf16x2(f1);
        const float2 g2 = fast_gelu_pair_bf16x2(f2);
        const float2 g3 = fast_gelu_pair_bf16x2(f3);
        const float2 g4 = fast_gelu_pair_bf16x2(f4);
        const float2 g5 = fast_gelu_pair_bf16x2(f5);
        const float2 g6 = fast_gelu_pair_bf16x2(f6);
        const float2 g7 = fast_gelu_pair_bf16x2(f7);
        const float m0 = fmaxf(
            fmaxf(fmaxf(fabsf(g0.x), fabsf(g0.y)), fmaxf(fabsf(g1.x), fabsf(g1.y))),
            fmaxf(fmaxf(fabsf(g2.x), fabsf(g2.y)), fmaxf(fabsf(g3.x), fabsf(g3.y)))
        );
        const float m1 = fmaxf(
            fmaxf(fmaxf(fabsf(g4.x), fabsf(g4.y)), fmaxf(fabsf(g5.x), fabsf(g5.y))),
            fmaxf(fmaxf(fabsf(g6.x), fabsf(g6.y)), fmaxf(fabsf(g7.x), fabsf(g7.y)))
        );
        local_max = fmaxf(local_max, fmaxf(m0, m1));

        const uint4 out4 = make_uint4(
            pack_fp8x4_pair<__nv_fp8x2_e4m3>(g0, g1, inv_scale),
            pack_fp8x4_pair<__nv_fp8x2_e4m3>(g2, g3, inv_scale),
            pack_fp8x4_pair<__nv_fp8x2_e4m3>(g4, g5, inv_scale),
            pack_fp8x4_pair<__nv_fp8x2_e4m3>(g6, g7, inv_scale)
        );
        store_cg_v4_b32(&dst_u4[idx], out4);
    }

    flush_warp_amax(local_max, d_amax_cur);
}

template <bool kSavePreI8>
__global__ __launch_bounds__(256) void gelu_bf16_to_fp8_delayed_vec8_kernel(
    const __nv_bfloat16* __restrict__ pre_gelu,
    std::uint8_t* __restrict__ dst_e4m3,
    std::int8_t* __restrict__ pre_i8_out,
    const float* __restrict__ d_inv_scale,
    std::uint32_t* __restrict__ d_amax_cur,
    std::size_t n8
) {
    const float inv_scale = *d_inv_scale;
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * 256U + static_cast<std::size_t>(threadIdx.x);
    float local_max = 0.0f;
    if (idx < n8) {
        const uint4 v = reinterpret_cast<const uint4*>(pre_gelu)[idx];
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
        if constexpr (kSavePreI8) {
            const std::uint32_t qlo = pack_i8x4_pre(f0.x, f0.y, f1.x, f1.y);
            const std::uint32_t qhi = pack_i8x4_pre(f2.x, f2.y, f3.x, f3.y);
            __stcs(&reinterpret_cast<uint2*>(pre_i8_out)[idx], make_uint2(qlo, qhi));
        }
        const float2 g0 = make_float2(fast_gelu_f32(f0.x), fast_gelu_f32(f0.y));
        const float2 g1 = make_float2(fast_gelu_f32(f1.x), fast_gelu_f32(f1.y));
        const float2 g2 = make_float2(fast_gelu_f32(f2.x), fast_gelu_f32(f2.y));
        const float2 g3 = make_float2(fast_gelu_f32(f3.x), fast_gelu_f32(f3.y));
        local_max = fmaxf(
            fmaxf(fmaxf(fabsf(g0.x), fabsf(g0.y)), fmaxf(fabsf(g1.x), fabsf(g1.y))),
            fmaxf(fmaxf(fabsf(g2.x), fabsf(g2.y)), fmaxf(fabsf(g3.x), fabsf(g3.y)))
        );
        reinterpret_cast<uint2*>(dst_e4m3)[idx] = make_uint2(
            pack_fp8x4_pair<__nv_fp8x2_e4m3>(g0, g1, inv_scale),
            pack_fp8x4_pair<__nv_fp8x2_e4m3>(g2, g3, inv_scale)
        );
    }
    flush_warp_amax(local_max, d_amax_cur);
}

template <typename Fp8x2T>
__device__ __forceinline__ void bf16_to_fp8_delayed_vec16_impl(
    const __nv_bfloat16* __restrict__ src,
    std::uint8_t* __restrict__ dst_fp8,
    const float* __restrict__ d_inv_scale,
    std::uint32_t* __restrict__ d_amax_cur,
    std::size_t n16
) {
    const float inv_scale = *d_inv_scale;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * 256U;
    float local_max = 0.0f;
    auto* dst_u4 = reinterpret_cast<uint4*>(dst_fp8);
    for (std::size_t idx =
             static_cast<std::size_t>(blockIdx.x) * 256U + static_cast<std::size_t>(threadIdx.x);
         idx < n16;
         idx += stride) {
        const U32x8 v = load_v8_b32(src + idx * 16U);
        const uint4 v0 = make_uint4(v.r0, v.r1, v.r2, v.r3);
        const uint4 v1 = make_uint4(v.r4, v.r5, v.r6, v.r7);
        local_max = fmaxf(local_max, fmaxf(amax_bf16x8(v0), amax_bf16x8(v1)));
        const uint2 lo = pack_bf16x8_fp8<Fp8x2T>(v0, inv_scale);
        const uint2 hi = pack_bf16x8_fp8<Fp8x2T>(v1, inv_scale);
        store_cg_v4_b32(&dst_u4[idx], make_uint4(lo.x, lo.y, hi.x, hi.y));
    }
    flush_warp_amax(local_max, d_amax_cur);
}

template <typename Fp8x2T>
__device__ __forceinline__ void bf16_to_fp8_delayed_vec8_impl(
    const __nv_bfloat16* __restrict__ src,
    std::uint8_t* __restrict__ dst_fp8,
    const float* __restrict__ d_inv_scale,
    std::uint32_t* __restrict__ d_amax_cur,
    std::size_t n8
) {
    const float inv_scale = *d_inv_scale;
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * 256U + static_cast<std::size_t>(threadIdx.x);
    float local_max = 0.0f;
    if (idx < n8) {
        const uint4 v = reinterpret_cast<const uint4*>(src)[idx];
        local_max = amax_bf16x8(v);
        reinterpret_cast<uint2*>(dst_fp8)[idx] = pack_bf16x8_fp8<Fp8x2T>(v, inv_scale);
    }
    flush_warp_amax(local_max, d_amax_cur);
}

__global__ __launch_bounds__(256) void bf16_to_fp8_e4m3_delayed_vec16_kernel(
    const __nv_bfloat16* __restrict__ src,
    std::uint8_t* __restrict__ dst_e4m3,
    const float* __restrict__ d_inv_scale,
    std::uint32_t* __restrict__ d_amax_cur,
    std::size_t n16
) {
    bf16_to_fp8_delayed_vec16_impl<__nv_fp8x2_e4m3>(src, dst_e4m3, d_inv_scale, d_amax_cur, n16);
}

__global__ __launch_bounds__(256) void bf16_to_fp8_e4m3_delayed_vec8_kernel(
    const __nv_bfloat16* __restrict__ src,
    std::uint8_t* __restrict__ dst_e4m3,
    const float* __restrict__ d_inv_scale,
    std::uint32_t* __restrict__ d_amax_cur,
    std::size_t n8
) {
    bf16_to_fp8_delayed_vec8_impl<__nv_fp8x2_e4m3>(src, dst_e4m3, d_inv_scale, d_amax_cur, n8);
}

__global__ __launch_bounds__(256) void bf16_to_fp8_e5m2_delayed_vec16_kernel(
    const __nv_bfloat16* __restrict__ src,
    std::uint8_t* __restrict__ dst_e5m2,
    const float* __restrict__ d_inv_scale,
    std::uint32_t* __restrict__ d_amax_cur,
    std::size_t n16
) {
    bf16_to_fp8_delayed_vec16_impl<__nv_fp8x2_e5m2>(src, dst_e5m2, d_inv_scale, d_amax_cur, n16);
}

__global__ __launch_bounds__(256) void bf16_to_fp8_e5m2_delayed_vec8_kernel(
    const __nv_bfloat16* __restrict__ src,
    std::uint8_t* __restrict__ dst_e5m2,
    const float* __restrict__ d_inv_scale,
    std::uint32_t* __restrict__ d_amax_cur,
    std::size_t n8
) {
    bf16_to_fp8_delayed_vec8_impl<__nv_fp8x2_e5m2>(src, dst_e5m2, d_inv_scale, d_amax_cur, n8);
}

unsigned int fp8_cap_blocks(std::size_t need, unsigned int mult) noexcept {
    const std::size_t cap = query_device_profile().sm_grid(mult);
    return static_cast<unsigned int>(need < cap ? need : cap);
}

void require_fp8_vec8_numel(std::size_t numel, const char* fn_name) {
    if ((numel & 7U) != 0U) {
        throw std::invalid_argument(
            std::string(fn_name) + ": numel must be a multiple of 8 for vec8 FP8 quantization"
        );
    }
}

}  // namespace

void launch_quantize_fp8_weights_e4m3(const Fp8WeightBatch& batch, cudaStream_t stream) {
    if (batch.count <= 0) {
        return;
    }
    Fp8WeightScaleBatch sb{};
    sb.count = batch.count;
    std::size_t max_chunks = 1U;
    for (int i = 0; i < batch.count; ++i) {
        sb.scale[i] = batch.scale[i];
        const std::size_t c = weight_mat_chunks(batch.numel[i]);
        if (c > max_chunks) {
            max_chunks = c;
        }
    }
    const dim3 grid(static_cast<unsigned int>(batch.count), static_cast<unsigned int>(max_chunks));
    zero_fp8_weight_amax_kernel<<<1U, 256U, 0, stream>>>(sb);
    reduce_fp8_weight_amax_kernel<<<grid, 256U, 0, stream>>>(batch);
    finalize_fp8_weight_scales_kernel<<<1U, 256U, 0, stream>>>(sb);
    quantize_fp8_weights_kernel<<<grid, 256U, 0, stream>>>(batch);
}

template <bool kIsE5M2>
void launch_bf16_to_fp8_dynamic_impl(
    const __nv_bfloat16* src,
    std::uint8_t* dst,
    std::uint32_t* d_amax_u32,
    float* d_scale_out,
    std::size_t numel,
    cudaStream_t stream
) {
    if (numel == 0U) {
        return;
    }
    require_fp8_vec8_numel(numel, "launch_bf16_to_fp8_dynamic_impl");
    const std::size_t n8 = numel / 8U;
    (void)cudaMemsetAsync(d_amax_u32, 0, sizeof(std::uint32_t), stream);
    const unsigned int red_blocks = fp8_cap_blocks((n8 + 255U) / 256U, 4U);
    reduce_amax_bf16_vec8_kernel<false><<<red_blocks, 256U, 0, stream>>>(src, d_amax_u32, n8);
    const unsigned int cast_blocks = static_cast<unsigned int>((n8 + 255U) / 256U);
    bf16_to_fp8_vec8_kernel<kIsE5M2>
        <<<cast_blocks, 256U, 0, stream>>>(src, dst, d_amax_u32, d_scale_out, n8);
}

void launch_quantize_bf16_to_fp8_e4m3_dynamic(
    const __nv_bfloat16* src,
    std::uint8_t* dst_e4m3,
    std::uint32_t* d_amax_u32,
    float* d_scale_out,
    std::size_t numel,
    cudaStream_t stream
) {
    launch_bf16_to_fp8_dynamic_impl<false>(src, dst_e4m3, d_amax_u32, d_scale_out, numel, stream);
}

void launch_quantize_bf16_to_fp8_e5m2_dynamic(
    const __nv_bfloat16* src,
    std::uint8_t* dst_e5m2,
    std::uint32_t* d_amax_u32,
    float* d_scale_out,
    std::size_t numel,
    cudaStream_t stream
) {
    launch_bf16_to_fp8_dynamic_impl<true>(src, dst_e5m2, d_amax_u32, d_scale_out, numel, stream);
}

void launch_gelu_bf16_to_fp8_e4m3_dynamic(
    const __nv_bfloat16* pre_gelu,
    std::uint8_t* dst_e4m3,
    std::uint32_t* d_amax_u32,
    float* d_scale_out,
    std::size_t numel,
    cudaStream_t stream
) {
    if (numel == 0U) {
        return;
    }
    require_fp8_vec8_numel(numel, "launch_gelu_bf16_to_fp8_e4m3_dynamic");
    const std::size_t n8 = numel / 8U;
    (void)cudaMemsetAsync(d_amax_u32, 0, sizeof(std::uint32_t), stream);
    const unsigned int red_blocks = fp8_cap_blocks((n8 + 255U) / 256U, 4U);
    reduce_amax_bf16_vec8_kernel<true><<<red_blocks, 256U, 0, stream>>>(pre_gelu, d_amax_u32, n8);
    const unsigned int cast_blocks = static_cast<unsigned int>((n8 + 255U) / 256U);
    gelu_bf16_to_fp8_vec8_kernel<<<cast_blocks, 256U, 0, stream>>>(
        pre_gelu,
        dst_e4m3,
        d_amax_u32,
        d_scale_out,
        n8
    );
}

void launch_fp8_init_delayed_scales(const Fp8DelayedScaleState& st, cudaStream_t stream) {
    if (st.total_slots <= 0) {
        return;
    }
    fp8_init_delayed_scales_kernel<<<1U, 128U, 0, stream>>>(st);
}

void launch_fp8_update_delayed_scales(const Fp8DelayedScaleState& st, cudaStream_t stream) {
    if (st.total_slots <= 0) {
        return;
    }
    fp8_update_delayed_scales_kernel<<<1U, 128U, 0, stream>>>(st);
}

void launch_gelu_bf16_to_fp8_e4m3_delayed(
    const __nv_bfloat16* pre_gelu,
    std::uint8_t* dst_e4m3,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    std::size_t numel,
    cudaStream_t stream,
    std::int8_t* pre_i8_out
) {
    if (numel == 0U) {
        return;
    }
    require_fp8_vec8_numel(numel, "launch_gelu_bf16_to_fp8_e4m3_delayed");
    const bool aligned_vec16 = ((numel & 15U) == 0U) &&
        ((reinterpret_cast<std::uintptr_t>(pre_gelu) & 31U) == 0U) &&
        ((reinterpret_cast<std::uintptr_t>(dst_e4m3) & 15U) == 0U) &&
        (pre_i8_out == nullptr || (reinterpret_cast<std::uintptr_t>(pre_i8_out) & 15U) == 0U);
    if (aligned_vec16) {
        const std::size_t n16 = numel / 16U;
        const unsigned int blk = fp8_cap_blocks((n16 + 255U) / 256U, 6U);
        auto* fn = (pre_i8_out != nullptr) ? gelu_bf16_to_fp8_delayed_vec16_kernel<true>
                                           : gelu_bf16_to_fp8_delayed_vec16_kernel<false>;
        fn<<<blk, 256U, 0, stream>>>(pre_gelu, dst_e4m3, pre_i8_out, d_inv_scale, d_amax_cur, n16);
        return;
    }
    const std::size_t n8 = numel / 8U;
    const unsigned int blk = static_cast<unsigned int>((n8 + 255U) / 256U);
    auto* fn = (pre_i8_out != nullptr) ? gelu_bf16_to_fp8_delayed_vec8_kernel<true>
                                       : gelu_bf16_to_fp8_delayed_vec8_kernel<false>;
    fn<<<blk, 256U, 0, stream>>>(pre_gelu, dst_e4m3, pre_i8_out, d_inv_scale, d_amax_cur, n8);
}

template <bool kIsE5M2>
void launch_bf16_to_fp8_delayed_impl(
    const __nv_bfloat16* src,
    std::uint8_t* dst,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    std::size_t numel,
    cudaStream_t stream
) {
    if (numel == 0U) {
        return;
    }
    require_fp8_vec8_numel(numel, "launch_bf16_to_fp8_delayed_impl");
    const bool aligned_vec16 = ((numel & 15U) == 0U) &&
        ((reinterpret_cast<std::uintptr_t>(src) & 31U) == 0U) &&
        ((reinterpret_cast<std::uintptr_t>(dst) & 15U) == 0U);
    if (aligned_vec16) {
        const std::size_t n16 = numel / 16U;
        const unsigned int blk = fp8_cap_blocks((n16 + 255U) / 256U, 6U);
        auto* fn =
            kIsE5M2 ? bf16_to_fp8_e5m2_delayed_vec16_kernel : bf16_to_fp8_e4m3_delayed_vec16_kernel;
        fn<<<blk, 256U, 0, stream>>>(src, dst, d_inv_scale, d_amax_cur, n16);
        return;
    }
    const std::size_t n8 = numel / 8U;
    const unsigned int blk = static_cast<unsigned int>((n8 + 255U) / 256U);
    auto* fn =
        kIsE5M2 ? bf16_to_fp8_e5m2_delayed_vec8_kernel : bf16_to_fp8_e4m3_delayed_vec8_kernel;
    fn<<<blk, 256U, 0, stream>>>(src, dst, d_inv_scale, d_amax_cur, n8);
}

void launch_quantize_bf16_to_fp8_e4m3_delayed(
    const __nv_bfloat16* src,
    std::uint8_t* dst_e4m3,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    std::size_t numel,
    cudaStream_t stream
) {
    launch_bf16_to_fp8_delayed_impl<false>(src, dst_e4m3, d_inv_scale, d_amax_cur, numel, stream);
}

void launch_quantize_bf16_to_fp8_e5m2_delayed(
    const __nv_bfloat16* src,
    std::uint8_t* dst_e5m2,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    std::size_t numel,
    cudaStream_t stream
) {
    launch_bf16_to_fp8_delayed_impl<true>(src, dst_e5m2, d_inv_scale, d_amax_cur, numel, stream);
}

}  // namespace hydra3::kernels
