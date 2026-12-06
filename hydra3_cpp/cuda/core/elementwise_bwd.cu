#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include "detail/ln_common.cuh"
#include "hydra3/g4_profile.hpp"
#include "hydra3/kernels.cuh"

namespace hydra3::kernels {

using namespace detail;

namespace {

// Precomputed 256-entry exact-erf dGELU(qi * 0.05) LUT in L1-cached read-only memory.
// Eliminates per-CTA erff/expf prologue and 32-bank SMEM conflicts on random int8 indices.
__device__ const float kDgeluI8Lut[256] = {
    -3.17872131e-09f, -4.33624144e-09f, -5.90008018e-09f, -8.00728503e-09f, -1.08391444e-08f,
    -1.46347895e-08f, -1.97087516e-08f, -2.64735569e-08f, -3.54687095e-08f, -4.73977511e-08f,
    -6.31754975e-08f, -8.39880505e-08f, -1.11368793e-07f, -1.47294312e-07f, -1.94305069e-07f,
    -2.55656712e-07f, -3.35509158e-07f, -4.39162086e-07f, -5.73347240e-07f, -7.46589979e-07f,
    -9.69654948e-07f, -1.25609350e-06f, -1.62291374e-06f, -2.09139766e-06f, -2.68809412e-06f,
    -3.44602098e-06f, -4.40611519e-06f, -5.61897508e-06f, -7.14694600e-06f, -9.06660706e-06f,
    -1.14717244e-05f, -1.44767442e-05f, -1.82209075e-05f, -2.28730764e-05f, -2.86373709e-05f,
    -3.57597233e-05f, -4.45354648e-05f, -5.53180666e-05f, -6.85291619e-05f, -8.46699809e-05f,
    -1.04334330e-04f, -1.28223244e-04f, -1.57161441e-04f, -1.92115680e-04f, -2.34215136e-04f,
    -2.84773847e-04f, -3.45315288e-04f, -4.17599059e-04f, -5.03649661e-04f, -6.05787218e-04f,
    -7.26659994e-04f, -8.69278421e-04f, -1.03705027e-03f, -1.23381652e-03f, -1.46388727e-03f,
    -1.73207700e-03f, -2.04373836e-03f, -2.40479327e-03f, -2.82176035e-03f, -3.30177719e-03f,
    -3.85261591e-03f, -4.48269039e-03f, -5.20105336e-03f, -6.01738114e-03f, -6.94194431e-03f,
    -7.98556169e-03f, -9.15953586e-03f, -1.04755676e-02f, -1.19456472e-02f, -1.35819211e-02f,
    -1.53965307e-02f, -1.74014236e-02f, -1.96081341e-02f, -2.20275336e-02f, -2.46695502e-02f,
    -2.75428570e-02f, -3.06545320e-02f, -3.40096892e-02f, -3.76110859e-02f, -4.14587075e-02f,
    -4.55493368e-02f, -4.98761113e-02f, -5.44280768e-02f, -5.91897440e-02f, -6.41406567e-02f,
    -6.92549820e-02f, -7.45011310e-02f, -7.98414227e-02f, -8.52318011e-02f, -9.06216173e-02f,
    -9.59534883e-02f, -1.01163243e-01f, -1.06179966e-01f, -1.10926151e-01f, -1.15317969e-01f,
    -1.19265657e-01f, -1.22674044e-01f, -1.25443193e-01f, -1.27469192e-01f, -1.28645062e-01f,
    -1.28861793e-01f, -1.28009500e-01f, -1.25978685e-01f, -1.22661583e-01f, -1.17953596e-01f,
    -1.11754773e-01f, -1.03971334e-01f, -9.45171913e-02f, -8.33154706e-02f, -7.02999773e-02f,
    -5.54165996e-02f, -3.86246101e-02f, -1.98978436e-02f, 7.74278261e-04f,  2.33858989e-02f,
    4.79140770e-02f,  7.43183560e-02f,  1.02540567e-01f,  1.32504875e-01f,  1.64118087e-01f,
    1.97270202e-01f,  2.31835227e-01f,  2.67672233e-01f,  3.04626645e-01f,  3.42531752e-01f,
    3.81210408e-01f,  4.20476908e-01f,  4.60138998e-01f,  5.00000000e-01f,  5.39861002e-01f,
    5.79523092e-01f,  6.18789592e-01f,  6.57468248e-01f,  6.95373355e-01f,  7.32327767e-01f,
    7.68164773e-01f,  8.02729798e-01f,  8.35881913e-01f,  8.67495125e-01f,  8.97459433e-01f,
    9.25681644e-01f,  9.52085923e-01f,  9.76614101e-01f,  9.99225722e-01f,  1.01989784e+00f,
    1.03862461e+00f,  1.05541660e+00f,  1.07029998e+00f,  1.08331547e+00f,  1.09451719e+00f,
    1.10397133e+00f,  1.11175477e+00f,  1.11795360e+00f,  1.12266158e+00f,  1.12597869e+00f,
    1.12800950e+00f,  1.12886179e+00f,  1.12864506e+00f,  1.12746919e+00f,  1.12544319e+00f,
    1.12267404e+00f,  1.11926566e+00f,  1.11531797e+00f,  1.11092615e+00f,  1.10617997e+00f,
    1.10116324e+00f,  1.09595349e+00f,  1.09062162e+00f,  1.08523180e+00f,  1.07984142e+00f,
    1.07450113e+00f,  1.06925498e+00f,  1.06414066e+00f,  1.05918974e+00f,  1.05442808e+00f,
    1.04987611e+00f,  1.04554934e+00f,  1.04145871e+00f,  1.03761109e+00f,  1.03400969e+00f,
    1.03065453e+00f,  1.02754286e+00f,  1.02466955e+00f,  1.02202753e+00f,  1.01960813e+00f,
    1.01740142e+00f,  1.01539653e+00f,  1.01358192e+00f,  1.01194565e+00f,  1.01047557e+00f,
    1.00915954e+00f,  1.00798556e+00f,  1.00694194e+00f,  1.00601738e+00f,  1.00520105e+00f,
    1.00448269e+00f,  1.00385262e+00f,  1.00330178e+00f,  1.00282176e+00f,  1.00240479e+00f,
    1.00204374e+00f,  1.00173208e+00f,  1.00146389e+00f,  1.00123382e+00f,  1.00103705e+00f,
    1.00086928e+00f,  1.00072666e+00f,  1.00060579e+00f,  1.00050365e+00f,  1.00041760e+00f,
    1.00034532e+00f,  1.00028477e+00f,  1.00023422e+00f,  1.00019212e+00f,  1.00015716e+00f,
    1.00012822e+00f,  1.00010433e+00f,  1.00008467e+00f,  1.00006853e+00f,  1.00005532e+00f,
    1.00004454e+00f,  1.00003576e+00f,  1.00002864e+00f,  1.00002287e+00f,  1.00001822e+00f,
    1.00001448e+00f,  1.00001147e+00f,  1.00000907e+00f,  1.00000715e+00f,  1.00000562e+00f,
    1.00000441e+00f,  1.00000345e+00f,  1.00000269e+00f,  1.00000209e+00f,  1.00000162e+00f,
    1.00000126e+00f,  1.00000097e+00f,  1.00000075e+00f,  1.00000057e+00f,  1.00000044e+00f,
    1.00000034e+00f,  1.00000026e+00f,  1.00000019e+00f,  1.00000015e+00f,  1.00000011e+00f,
    1.00000008e+00f,  1.00000006e+00f,  1.00000005e+00f,  1.00000004e+00f,  1.00000003e+00f,
    1.00000002e+00f,  1.00000001e+00f,  1.00000001e+00f,  1.00000001e+00f,  1.00000001e+00f,
    1.00000000e+00f,
};

__global__ void fp32_to_bf16_kernel(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    std::size_t n
) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    if (idx < n) {
        dst[idx] = __float2bfloat16(src[idx]);
    }
}

__global__ void bf16_to_fp32_kernel(
    const __nv_bfloat16* __restrict__ src,
    float* __restrict__ dst,
    std::size_t n
) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    if (idx < n) {
        dst[idx] = __bfloat162float(src[idx]);
    }
}

__global__ void bf16_add_to_fp32_kernel(
    const __nv_bfloat16* __restrict__ src,
    float* __restrict__ dst,
    std::size_t n
) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    if (idx < n) {
        dst[idx] += __bfloat162float(src[idx]);
    }
}

// Vectorized BF16 dGELU with block-reduced bias gradients: eight bytes per
// uint2, 128 columns per block, and 64 rows per CTA.
__global__ __launch_bounds__(128) void dgelu_bgrad_bf16_vec4_kernel(
    const __nv_bfloat16* __restrict__ dy,
    const __nv_bfloat16* __restrict__ pre_gelu,
    __nv_bfloat16* __restrict__ dz,
    float* __restrict__ dbias_f32,
    int rows,
    int width
) {
    constexpr int kRowsPerWarp = 16;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int col_base = static_cast<int>(blockIdx.y) * 128;
    const int col = col_base + lane * 4;
    const int r0 = static_cast<int>(blockIdx.x) * (4 * kRowsPerWarp) + warp * kRowsPerWarp;
    const int r_end = (r0 + kRowsPerWarp < rows) ? (r0 + kRowsPerWarp) : rows;

    float ab0 = 0.0f, ab1 = 0.0f, ab2 = 0.0f, ab3 = 0.0f;
    if (col < width) {
        for (int r = r0; r < r_end; ++r) {
            const std::size_t off = static_cast<std::size_t>(r) * static_cast<std::size_t>(width) +
                static_cast<std::size_t>(col);
            const Bf16x4 yv = load_bf16x4(dy + off);
            const Bf16x4 zv = load_bf16x4(pre_gelu + off);
            const float2 y01 = __bfloat1622float2(yv.lo);
            const float2 y23 = __bfloat1622float2(yv.hi);
            const float2 z01 = __bfloat1622float2(zv.lo);
            const float2 z23 = __bfloat1622float2(zv.hi);
            const float g0 = y01.x * fast_dgelu_bf16_f32(z01.x);
            const float g1 = y01.y * fast_dgelu_bf16_f32(z01.y);
            const float g2 = y23.x * fast_dgelu_bf16_f32(z23.x);
            const float g3 = y23.y * fast_dgelu_bf16_f32(z23.y);
            store_bf16x4(dz + off, g0, g1, g2, g3);
            ab0 += g0;
            ab1 += g1;
            ab2 += g2;
            ab3 += g3;
        }
    }
    if (dbias_f32 != nullptr) {
        __shared__ float sb[4][128];
        sb[warp][lane * 4 + 0] = ab0;
        sb[warp][lane * 4 + 1] = ab1;
        sb[warp][lane * 4 + 2] = ab2;
        sb[warp][lane * 4 + 3] = ab3;
        __syncthreads();
        const int tid = static_cast<int>(threadIdx.x);
        if (col_base + tid < width) {
            atomicAdd(
                &dbias_f32[col_base + tid],
                sb[0][tid] + sb[1][tid] + sb[2][tid] + sb[3][tid]
            );
        }
    }
}

__device__ __forceinline__ Bf16x4 load_bf16x4_cs(const __nv_bfloat16* ptr) {
    uint2 raw;
    asm("ld.global.cs.v2.u32 {%0, %1}, [%2];" : "=r"(raw.x), "=r"(raw.y) : "l"(ptr));
    Bf16x4 out;
    out.lo = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
    out.hi = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
    return out;
}

__device__ __forceinline__ void store_fp8x4_e5m2_cg(
    std::uint8_t* dst,
    float inv_scale,
    float a0,
    float a1,
    float a2,
    float a3
) {
    const __nv_fp8x2_e5m2 p0(make_float2(a0 * inv_scale, a1 * inv_scale));
    const __nv_fp8x2_e5m2 p1(make_float2(a2 * inv_scale, a3 * inv_scale));
    const std::uint32_t packed =
        static_cast<std::uint32_t>(p0.__x) | (static_cast<std::uint32_t>(p1.__x) << 16U);
    asm("st.global.cg.b32 [%0], %1;" : : "l"(dst), "r"(packed));
}

// Coalesced full-warp 8B dy + streaming BF16 pre_gelu -> fast tanh dGELU
// -> 4B FP8 E5M2 output + SMEM-reduced bias gradient and single-CTA amax.
__global__ __launch_bounds__(128) void dgelu_bgrad_bf16_to_fp8_e5m2_vec4_kernel(
    const __nv_bfloat16* __restrict__ dy,
    const __nv_bfloat16* __restrict__ pre_gelu,
    std::uint8_t* __restrict__ dz_fp8,
    float* __restrict__ dbias_f32,
    const float* __restrict__ d_inv_scale,
    std::uint32_t* __restrict__ d_amax_cur,
    int rows,
    int width
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col_base = static_cast<int>(blockIdx.y) * 128;
    const int col = col_base + lane * 4;
    const float inv_scale = *d_inv_scale;

    __shared__ float sb[4][128];
    __shared__ float s_max[4];

    float ab0 = 0.0f, ab1 = 0.0f, ab2 = 0.0f, ab3 = 0.0f;
    float local_max = 0.0f;
    const int stride_rows = static_cast<int>(gridDim.x) * 4;
    if (col < width) {
        for (int r = static_cast<int>(blockIdx.x) * 4 + warp; r < rows; r += stride_rows) {
            const std::size_t off = static_cast<std::size_t>(r) * static_cast<std::size_t>(width) +
                static_cast<std::size_t>(col);
            const Bf16x4 yv = load_bf16x4_cs(dy + off);
            const Bf16x4 zv = load_bf16x4_cs(pre_gelu + off);
            const float2 y01 = __bfloat1622float2(yv.lo);
            const float2 y23 = __bfloat1622float2(yv.hi);
            const float2 z01 = __bfloat1622float2(zv.lo);
            const float2 z23 = __bfloat1622float2(zv.hi);
            const float g0 = y01.x * fast_dgelu_bf16_f32(z01.x);
            const float g1 = y01.y * fast_dgelu_bf16_f32(z01.y);
            const float g2 = y23.x * fast_dgelu_bf16_f32(z23.x);
            const float g3 = y23.y * fast_dgelu_bf16_f32(z23.y);
            local_max =
                fmaxf(local_max, fmaxf(fmaxf(fabsf(g0), fabsf(g1)), fmaxf(fabsf(g2), fabsf(g3))));
            store_fp8x4_e5m2_cg(dz_fp8 + off, inv_scale, g0, g1, g2, g3);
            ab0 += g0;
            ab1 += g1;
            ab2 += g2;
            ab3 += g3;
        }
    }
    if (dbias_f32 != nullptr) {
        sb[warp][lane * 4 + 0] = ab0;
        sb[warp][lane * 4 + 1] = ab1;
        sb[warp][lane * 4 + 2] = ab2;
        sb[warp][lane * 4 + 3] = ab3;
    }
    local_max = warp_max_ln(local_max);
    if (lane == 0) {
        s_max[warp] = local_max;
    }
    __syncthreads();
    if (dbias_f32 != nullptr && col_base + tid < width) {
        const float sum = sb[0][tid] + sb[1][tid] + sb[2][tid] + sb[3][tid];
        if (sum != 0.0f) {
            atomicAdd(&dbias_f32[col_base + tid], sum);
        }
    }
    if (tid == 0 && d_amax_cur != nullptr) {
        const float cta_max = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
        if (isfinite(cta_max)) {
            const std::uint32_t u = __float_as_uint(cta_max);
            if (u > *d_amax_cur) {
                atomicMax(d_amax_cur, u);
            }
        }
    }
}

// Coalesced full-warp 8B dy + streaming int8 pre_gelu -> L1-cached exact-erf LUT
// -> 4B FP8 E5M2 output + SMEM-reduced bias gradient and single-CTA amax.
__global__ __launch_bounds__(128) void dgelu_bgrad_i8_to_fp8_e5m2_vec8_kernel(
    const __nv_bfloat16* __restrict__ dy,
    const std::int8_t* __restrict__ pre_gelu_i8,
    std::uint8_t* __restrict__ dz_fp8,
    float* __restrict__ dbias_f32,
    const float* __restrict__ d_inv_scale,
    std::uint32_t* __restrict__ d_amax_cur,
    int rows,
    int width
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col_base = static_cast<int>(blockIdx.y) * 128;
    const int col = col_base + lane * 4;
    const float inv_scale = *d_inv_scale;

    __shared__ float sb[4][128];
    __shared__ float s_max[4];

    float ab0 = 0.0f, ab1 = 0.0f, ab2 = 0.0f, ab3 = 0.0f;
    float local_max = 0.0f;
    const int stride_rows = static_cast<int>(gridDim.x) * 4;
    if (col < width) {
        auto lut = [&](std::uint32_t word, unsigned int shift) -> float {
            const int qi = static_cast<int>(static_cast<std::int8_t>((word >> shift) & 0xFFU));
            return __ldg(&kDgeluI8Lut[qi + 128]);
        };
        for (int r = static_cast<int>(blockIdx.x) * 4 + warp; r < rows; r += stride_rows) {
            const std::size_t off = static_cast<std::size_t>(r) * static_cast<std::size_t>(width) +
                static_cast<std::size_t>(col);
            const Bf16x4 yv = load_bf16x4_cs(dy + off);
            const std::uint32_t qv =
                __ldcs(reinterpret_cast<const std::uint32_t*>(pre_gelu_i8 + off));
            const float2 y01 = __bfloat1622float2(yv.lo);
            const float2 y23 = __bfloat1622float2(yv.hi);
            const float g0 = y01.x * lut(qv, 0U);
            const float g1 = y01.y * lut(qv, 8U);
            const float g2 = y23.x * lut(qv, 16U);
            const float g3 = y23.y * lut(qv, 24U);
            local_max =
                fmaxf(local_max, fmaxf(fmaxf(fabsf(g0), fabsf(g1)), fmaxf(fabsf(g2), fabsf(g3))));
            store_fp8x4_e5m2_cg(dz_fp8 + off, inv_scale, g0, g1, g2, g3);
            ab0 += g0;
            ab1 += g1;
            ab2 += g2;
            ab3 += g3;
        }
    }
    if (dbias_f32 != nullptr) {
        sb[warp][lane * 4 + 0] = ab0;
        sb[warp][lane * 4 + 1] = ab1;
        sb[warp][lane * 4 + 2] = ab2;
        sb[warp][lane * 4 + 3] = ab3;
    }
    local_max = warp_max_ln(local_max);
    if (lane == 0) {
        s_max[warp] = local_max;
    }
    __syncthreads();
    if (dbias_f32 != nullptr && col_base + tid < width) {
        const float sum = sb[0][tid] + sb[1][tid] + sb[2][tid] + sb[3][tid];
        if (sum != 0.0f) {
            atomicAdd(&dbias_f32[col_base + tid], sum);
        }
    }
    if (tid == 0 && d_amax_cur != nullptr) {
        const float cta_max = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
        if (isfinite(cta_max)) {
            const std::uint32_t u = __float_as_uint(cta_max);
            if (u > *d_amax_cur) {
                atomicMax(d_amax_cur, u);
            }
        }
    }
}

// Vectorized BF16 bias gradient with uint2 loads: eight bytes at a time, 128
// columns per block, and 128 rows per CTA.
__global__ __launch_bounds__(128) void bias_grad_bf16_vec4_kernel(
    const __nv_bfloat16* __restrict__ dy,
    float* __restrict__ dbias_f32,
    int rows,
    int width
) {
    constexpr int kRowsPerWarp = 32;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int col_base = static_cast<int>(blockIdx.y) * 128;
    const int col = col_base + lane * 4;
    const int r0 = static_cast<int>(blockIdx.x) * (4 * kRowsPerWarp) + warp * kRowsPerWarp;
    const int r_end = (r0 + kRowsPerWarp < rows) ? (r0 + kRowsPerWarp) : rows;

    float ab0 = 0.0f, ab1 = 0.0f, ab2 = 0.0f, ab3 = 0.0f;
    if (col < width) {
        for (int r = r0; r < r_end; ++r) {
            const std::size_t off = static_cast<std::size_t>(r) * static_cast<std::size_t>(width) +
                static_cast<std::size_t>(col);
            const Bf16x4 yv = load_bf16x4(dy + off);
            const float2 y01 = __bfloat1622float2(yv.lo);
            const float2 y23 = __bfloat1622float2(yv.hi);
            ab0 += y01.x;
            ab1 += y01.y;
            ab2 += y23.x;
            ab3 += y23.y;
        }
    }
    __shared__ float sb[4][128];
    sb[warp][lane * 4 + 0] = ab0;
    sb[warp][lane * 4 + 1] = ab1;
    sb[warp][lane * 4 + 2] = ab2;
    sb[warp][lane * 4 + 3] = ab3;
    __syncthreads();
    const int tid = static_cast<int>(threadIdx.x);
    if (col_base + tid < width) {
        atomicAdd(&dbias_f32[col_base + tid], sb[0][tid] + sb[1][tid] + sb[2][tid] + sb[3][tid]);
    }
}

// dGELU with the exact erf formula and a block-reduced bias gradient. It replaces
// the broken cuBLASLt DGELU_BGRAD path. The grid is ceil(rows / 32) by
// ceil(width / 128), and each block has 128 threads.
template <typename T>
__global__ __launch_bounds__(128) void dgelu_bgrad_kernel(
    const T* __restrict__ dy,
    const T* __restrict__ pre_gelu,
    T* __restrict__ dz,
    float* __restrict__ dbias_f32,
    int rows,
    int width
) {
    constexpr int kRowsPerCta = 32;
    const int col = static_cast<int>(blockIdx.y) * 128 + static_cast<int>(threadIdx.x);
    const int r0 = static_cast<int>(blockIdx.x) * kRowsPerCta;
    if (col >= width) {
        return;
    }
    float acc_b = 0.0f;
    const int r_end = (r0 + kRowsPerCta < rows) ? (r0 + kRowsPerCta) : rows;
    for (int r = r0; r < r_end; ++r) {
        const std::size_t idx = static_cast<std::size_t>(r) * static_cast<std::size_t>(width) +
            static_cast<std::size_t>(col);
        float yv = 0.0f;
        float zv = 0.0f;
        if constexpr (std::is_same_v<T, __nv_bfloat16>) {
            yv = __bfloat162float(dy[idx]);
            zv = __bfloat162float(pre_gelu[idx]);
        } else {
            yv = dy[idx];
            zv = pre_gelu[idx];
        }
        const float g = yv * exact_dgelu_f32(zv);
        acc_b += g;
        if constexpr (std::is_same_v<T, __nv_bfloat16>) {
            dz[idx] = __float2bfloat16(g);
        } else {
            dz[idx] = g;
        }
    }
    if (dbias_f32 != nullptr) {
        atomicAdd(&dbias_f32[col], acc_b);
    }
}

template <typename T>
__global__ __launch_bounds__(128) void bias_grad_kernel(
    const T* __restrict__ dy,
    float* __restrict__ dbias_f32,
    int rows,
    int width
) {
    constexpr int kRowsPerCta = 64;
    const int col = static_cast<int>(blockIdx.y) * 128 + static_cast<int>(threadIdx.x);
    const int r0 = static_cast<int>(blockIdx.x) * kRowsPerCta;
    if (col >= width) {
        return;
    }
    float acc_b = 0.0f;
    const int r_end = (r0 + kRowsPerCta < rows) ? (r0 + kRowsPerCta) : rows;
    for (int r = r0; r < r_end; ++r) {
        const std::size_t idx = static_cast<std::size_t>(r) * static_cast<std::size_t>(width) +
            static_cast<std::size_t>(col);
        if constexpr (std::is_same_v<T, __nv_bfloat16>) {
            acc_b += __bfloat162float(dy[idx]);
        } else {
            acc_b += dy[idx];
        }
    }
    atomicAdd(&dbias_f32[col], acc_b);
}

}  // namespace

void launch_fp32_to_bf16(const float* src, __nv_bfloat16* dst, std::size_t n, cudaStream_t stream) {
    if (n == 0U) {
        return;
    }
    constexpr unsigned int kThreads = 256U;
    fp32_to_bf16_kernel<<<
        static_cast<unsigned int>((n + kThreads - 1U) / kThreads),
        kThreads,
        0,
        stream>>>(src, dst, n);
}

void launch_bf16_to_fp32(const __nv_bfloat16* src, float* dst, std::size_t n, cudaStream_t stream) {
    if (n == 0U) {
        return;
    }
    constexpr unsigned int kThreads = 256U;
    bf16_to_fp32_kernel<<<
        static_cast<unsigned int>((n + kThreads - 1U) / kThreads),
        kThreads,
        0,
        stream>>>(src, dst, n);
}

void launch_bf16_add_to_fp32(
    const __nv_bfloat16* src,
    float* dst,
    std::size_t n,
    cudaStream_t stream
) {
    if (n == 0U) {
        return;
    }
    constexpr unsigned int kThreads = 256U;
    bf16_add_to_fp32_kernel<<<
        static_cast<unsigned int>((n + kThreads - 1U) / kThreads),
        kThreads,
        0,
        stream>>>(src, dst, n);
}

void launch_dgelu_bgrad_bf16(
    const __nv_bfloat16* dy,
    const __nv_bfloat16* pre_gelu,
    __nv_bfloat16* dz,
    float* dbias_f32,
    int rows,
    int width,
    cudaStream_t stream
) {
    if (rows <= 0 || width <= 0) {
        return;
    }
    if ((width & 3) == 0) {
        const dim3 grid(
            (static_cast<unsigned int>(rows) + 63U) / 64U,
            (static_cast<unsigned int>(width) + 127U) / 128U
        );
        dgelu_bgrad_bf16_vec4_kernel<<<grid, 128, 0, stream>>>(
            dy,
            pre_gelu,
            dz,
            dbias_f32,
            rows,
            width
        );
        return;
    }
    const dim3 grid(
        (static_cast<unsigned int>(rows) + 31U) / 32U,
        (static_cast<unsigned int>(width) + 127U) / 128U
    );
    dgelu_bgrad_kernel<__nv_bfloat16>
        <<<grid, 128, 0, stream>>>(dy, pre_gelu, dz, dbias_f32, rows, width);
}

void launch_dgelu_bgrad_bf16_to_fp8_e5m2(
    const __nv_bfloat16* dy,
    const __nv_bfloat16* pre_gelu,
    std::uint8_t* dz_fp8,
    float* dbias_f32,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    int rows,
    int width,
    cudaStream_t stream
) {
    if (rows <= 0 || width <= 0) {
        return;
    }
    if ((width & 3) != 0) {
        throw std::invalid_argument("launch_dgelu_bgrad_bf16_to_fp8_e5m2 requires width % 4 == 0");
    }
    const unsigned int gy = (static_cast<unsigned int>(width) + 127U) / 128U;
    const unsigned int max_ctas = query_device_profile().sm_grid(6U);
    const unsigned int gx_max = (max_ctas / gy > 0U) ? (max_ctas / gy) : 1U;
    const unsigned int need_x = (static_cast<unsigned int>(rows) + 3U) / 4U;
    const unsigned int gx = (need_x < gx_max) ? need_x : gx_max;
    dgelu_bgrad_bf16_to_fp8_e5m2_vec4_kernel<<<dim3(gx, gy), 128, 0, stream>>>(
        dy,
        pre_gelu,
        dz_fp8,
        dbias_f32,
        d_inv_scale,
        d_amax_cur,
        rows,
        width
    );
}

void launch_dgelu_bgrad_i8_to_fp8_e5m2(
    const __nv_bfloat16* dy,
    const std::int8_t* pre_gelu_i8,
    std::uint8_t* dz_fp8,
    float* dbias_f32,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    int rows,
    int width,
    cudaStream_t stream
) {
    if (rows <= 0 || width <= 0) {
        return;
    }
    if ((width & 3) != 0) {
        throw std::invalid_argument("launch_dgelu_bgrad_i8_to_fp8_e5m2 requires width % 4 == 0");
    }
    const unsigned int gy = (static_cast<unsigned int>(width) + 127U) / 128U;
    const unsigned int max_ctas = query_device_profile().sm_grid(6U);
    const unsigned int gx_max = (max_ctas / gy > 0U) ? (max_ctas / gy) : 1U;
    const unsigned int need_x = (static_cast<unsigned int>(rows) + 3U) / 4U;
    const unsigned int gx = (need_x < gx_max) ? need_x : gx_max;
    dgelu_bgrad_i8_to_fp8_e5m2_vec8_kernel<<<dim3(gx, gy), 128, 0, stream>>>(
        dy,
        pre_gelu_i8,
        dz_fp8,
        dbias_f32,
        d_inv_scale,
        d_amax_cur,
        rows,
        width
    );
}

void launch_dgelu_bgrad_fp32(
    const float* dy,
    const float* pre_gelu,
    float* dz,
    float* dbias_f32,
    int rows,
    int width,
    cudaStream_t stream
) {
    if (rows <= 0 || width <= 0) {
        return;
    }
    const dim3 grid(
        (static_cast<unsigned int>(rows) + 31U) / 32U,
        (static_cast<unsigned int>(width) + 127U) / 128U
    );
    dgelu_bgrad_kernel<float><<<grid, 128, 0, stream>>>(dy, pre_gelu, dz, dbias_f32, rows, width);
}

void launch_bias_grad_bf16(
    const __nv_bfloat16* dy,
    float* dbias_f32,
    int rows,
    int width,
    cudaStream_t stream
) {
    if (rows <= 0 || width <= 0) {
        return;
    }
    if ((width & 3) == 0) {
        const dim3 grid(
            (static_cast<unsigned int>(rows) + 127U) / 128U,
            (static_cast<unsigned int>(width) + 127U) / 128U
        );
        bias_grad_bf16_vec4_kernel<<<grid, 128, 0, stream>>>(dy, dbias_f32, rows, width);
        return;
    }
    const dim3 grid(
        (static_cast<unsigned int>(rows) + 63U) / 64U,
        (static_cast<unsigned int>(width) + 127U) / 128U
    );
    bias_grad_kernel<__nv_bfloat16><<<grid, 128, 0, stream>>>(dy, dbias_f32, rows, width);
}

void launch_bias_grad_fp32(
    const float* dy,
    float* dbias_f32,
    int rows,
    int width,
    cudaStream_t stream
) {
    if (rows <= 0 || width <= 0) {
        return;
    }
    const dim3 grid(
        (static_cast<unsigned int>(rows) + 63U) / 64U,
        (static_cast<unsigned int>(width) + 127U) / 128U
    );
    bias_grad_kernel<float><<<grid, 128, 0, stream>>>(dy, dbias_f32, rows, width);
}

}  // namespace hydra3::kernels
