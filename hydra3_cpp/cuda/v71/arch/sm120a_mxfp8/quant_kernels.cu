#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "hydra3/kernels/v8_arch_dispatch.cuh"
#include "hydra3/v71/arch/sm120a_mxfp8.cuh"

namespace hydra3::v71 {

namespace {

constexpr float kE4m3Max = 448.0F;
constexpr float kInvSqrt2 = 0.70710678118654752440F;
constexpr unsigned int kFullWarpMask = 0xFFFFFFFFU;
constexpr int kQuantBlockThreads = 256;
constexpr int kWarpsPerBlock = kQuantBlockThreads / 32;
constexpr std::size_t kMaxWarpGridBlocks = 1048576U;

__device__ __forceinline__ float warp_sum_f32(float val) {
    val += __shfl_xor_sync(kFullWarpMask, val, 16);
    val += __shfl_xor_sync(kFullWarpMask, val, 8);
    val += __shfl_xor_sync(kFullWarpMask, val, 4);
    val += __shfl_xor_sync(kFullWarpMask, val, 2);
    val += __shfl_xor_sync(kFullWarpMask, val, 1);
    return val;
}

__device__ __forceinline__ float warp_max_f32(float val) {
    val = fmaxf(val, __shfl_xor_sync(kFullWarpMask, val, 16));
    val = fmaxf(val, __shfl_xor_sync(kFullWarpMask, val, 8));
    val = fmaxf(val, __shfl_xor_sync(kFullWarpMask, val, 4));
    val = fmaxf(val, __shfl_xor_sync(kFullWarpMask, val, 2));
    val = fmaxf(val, __shfl_xor_sync(kFullWarpMask, val, 1));
    return val;
}

// Strict-ceil UE8M0 encoder matching v8::detail::ue8m0_encode_from_amax_cpu bit-for-bit:
//   - !(amax > 0.0F) -> kV71Mxfp8Ue8m0ZeroBlock (127, 2^0 = 1.0f)
//   - otherwise strict ceil power-of-2 of (amax / 448.0F) clamped strictly to [1, 253].
__device__ __forceinline__ std::uint8_t encode_ue8m0_strict_ceil_dev(float amax) {
    if (!(amax > 0.0F)) {
        return kV71Mxfp8Ue8m0ZeroBlock;
    }
    const float scaled = amax / kE4m3Max;
#if HYDRA3_V8_SM120A
    std::uint16_t packed = 0U;
    asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %1;\n" : "=h"(packed) : "f"(scaled));
    const std::uint32_t e = static_cast<std::uint32_t>(packed & 0xFFU);
    if (e < static_cast<std::uint32_t>(kV71Mxfp8Ue8m0Min)) {
        return kV71Mxfp8Ue8m0Min;
    }
    if (e > static_cast<std::uint32_t>(kV71Mxfp8Ue8m0Max)) {
        return kV71Mxfp8Ue8m0Max;
    }
    return static_cast<std::uint8_t>(e);
#else
    const std::uint32_t bits = __float_as_uint(scaled);
    const std::uint32_t exp_field = (bits >> 23U) & 0xFFU;
    if (exp_field == 0xFFU) {
        return kV71Mxfp8Ue8m0Max;
    }
    if (exp_field == 0U) {
        return kV71Mxfp8Ue8m0Min;
    }
    const std::uint32_t e = exp_field + (((bits & 0x007FFFFFU) != 0U) ? 1U : 0U);
    if (e < static_cast<std::uint32_t>(kV71Mxfp8Ue8m0Min)) {
        return kV71Mxfp8Ue8m0Min;
    }
    if (e > static_cast<std::uint32_t>(kV71Mxfp8Ue8m0Max)) {
        return kV71Mxfp8Ue8m0Max;
    }
    return static_cast<std::uint8_t>(e);
#endif
}

__device__ __forceinline__ float decode_ue8m0_inv_dev(std::uint8_t ue8m0) {
    const std::uint32_t inv_bits = (254U - static_cast<std::uint32_t>(ue8m0)) << 23U;
    return __uint_as_float(inv_bits);
}

__device__ __forceinline__ std::uint8_t quant_scaled_to_e4m3_dev(float val, float inv_scale) {
    const float clamped = fminf(fmaxf(val * inv_scale, -kE4m3Max), kE4m3Max);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    std::uint16_t packed = 0U;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;\n" : "=h"(packed) : "f"(clamped));
    return static_cast<std::uint8_t>(packed & 0xFFU);
#else
    const std::uint32_t bits = __float_as_uint(clamped);
    const std::uint32_t sign = (bits >> 24U) & 0x80U;
    const std::uint32_t abs_bits = bits & 0x7FFFFFFFU;
    if (abs_bits == 0U) {
        return static_cast<std::uint8_t>(sign);
    }
    const int exp_unbiased = static_cast<int>((abs_bits >> 23U) & 0xFFU) - 127;
    const std::uint32_t mant = abs_bits & 0x007FFFFFU;
    if (exp_unbiased < -10) {
        return static_cast<std::uint8_t>(sign);
    }
    if (exp_unbiased < -6) {
        const std::uint32_t full_m = 0x00800000U | mant;
        const int shift = (-6 - exp_unbiased) + 20;
        const std::uint32_t half = 1U << static_cast<unsigned int>(shift - 1);
        const std::uint32_t rem = full_m & ((1U << static_cast<unsigned int>(shift)) - 1U);
        std::uint32_t q = full_m >> static_cast<unsigned int>(shift);
        if (rem > half || (rem == half && (q & 1U) != 0U)) {
            ++q;
        }
        return static_cast<std::uint8_t>(sign | q);
    }
    std::uint32_t e_biased = static_cast<std::uint32_t>(exp_unbiased + 7);
    std::uint32_t m3 = mant >> 20U;
    const std::uint32_t rem = mant & 0x000FFFFFU;
    if (rem > 0x00080000U || (rem == 0x00080000U && (m3 & 1U) != 0U)) {
        ++m3;
        if (m3 == 8U) {
            m3 = 0U;
            ++e_biased;
        }
    }
    if (e_biased > 15U || (e_biased == 15U && m3 > 6U)) {
        return static_cast<std::uint8_t>(sign | 0x7EU);
    }
    return static_cast<std::uint8_t>(sign | (e_biased << 3U) | m3);
#endif
}

__global__ __launch_bounds__(kQuantBlockThreads, 4) void v71_rmsnorm_quant_ue8m0_1x32_kernel(
    kernels::V71RmsNormQuantConfig cfg,
    kernels::V71RmsNormQuantViews views
) {
    __shared__ float s_warp_sq[kWarpsPerBlock];

    const int row = static_cast<int>(blockIdx.x);
    if (row >= cfg.rows) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int width = cfg.width;
    const int num_blocks = width >> 5;

    const std::size_t row_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(width);
    const float* x_row = views.x_f32 + row_off;

    float sq_sum = 0.0F;
    for (int blk = warp; blk < num_blocks; blk += kWarpsPerBlock) {
        const int col = (blk << 5) + lane;
        const float xv = x_row[col];
        sq_sum = fmaf(xv, xv, sq_sum);
    }
    sq_sum = warp_sum_f32(sq_sum);
    if (lane == 0) {
        s_warp_sq[warp] = sq_sum;
    }
    __syncthreads();

    const float total_sq = s_warp_sq[0] + s_warp_sq[1] + s_warp_sq[2] + s_warp_sq[3] +
        s_warp_sq[4] + s_warp_sq[5] + s_warp_sq[6] + s_warp_sq[7];
    const float inv_w = 1.0F / static_cast<float>(width);
    const float rstd = rsqrtf(total_sq * inv_w + cfg.eps);

    std::uint8_t* out_e4m3_row = views.out_e4m3 + row_off;
    std::uint8_t* out_sf_row =
        views.out_ue8m0 + static_cast<std::size_t>(row) * static_cast<std::size_t>(num_blocks);
    __nv_bfloat16* out_bf16_row =
        (cfg.emit_bf16 && views.out_bf16_opt != nullptr) ? (views.out_bf16_opt + row_off) : nullptr;

    for (int blk = warp; blk < num_blocks; blk += kWarpsPerBlock) {
        const int col = (blk << 5) + lane;
        const float g = (views.gamma_f32 != nullptr) ? views.gamma_f32[col] : 1.0F;
        const float y = x_row[col] * rstd * g;
        if (out_bf16_row != nullptr) {
            out_bf16_row[col] = __float2bfloat16(y);
        }
        const float amax = warp_max_f32(fabsf(y));
        const bool zero_blk = !(amax > 0.0F);
        const std::uint8_t ue8m0 =
            zero_blk ? kV71Mxfp8Ue8m0ZeroBlock : encode_ue8m0_strict_ceil_dev(amax);
        const float inv_scale = decode_ue8m0_inv_dev(ue8m0);
        out_e4m3_row[col] = zero_blk ? 0U : quant_scaled_to_e4m3_dev(y, inv_scale);
        if (lane == 0) {
            out_sf_row[blk] = ue8m0;
        }
    }
}

__global__ __launch_bounds__(kQuantBlockThreads, 4) void v71_gelu_erff_quant_ue8m0_1x32_kernel(
    kernels::V71GeluQuantConfig cfg,
    kernels::V71GeluQuantViews views
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::size_t blks_per_row = static_cast<std::size_t>(cfg.width >> 5);
    const std::size_t total_blks = static_cast<std::size_t>(cfg.rows) * blks_per_row;
    const std::size_t start_gw =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(kWarpsPerBlock) +
        static_cast<std::size_t>(warp);
    const std::size_t stride_gw =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(kWarpsPerBlock);

    for (std::size_t gw = start_gw; gw < total_blks; gw += stride_gw) {
        const std::size_t elem_off = (gw << 5U) + static_cast<std::size_t>(lane);
        float x = __bfloat162float(views.x_bf16[elem_off]);
        if (views.bias_f32_opt != nullptr) {
            const std::size_t blk = gw % blks_per_row;
            const std::size_t col = (blk << 5U) + static_cast<std::size_t>(lane);
            x += views.bias_f32_opt[col];
        }
        const float y = 0.5F * x * (1.0F + erff(x * kInvSqrt2));
        const float amax = warp_max_f32(fabsf(y));
        const bool zero_blk = !(amax > 0.0F);
        const std::uint8_t ue8m0 =
            zero_blk ? kV71Mxfp8Ue8m0ZeroBlock : encode_ue8m0_strict_ceil_dev(amax);
        const float inv_scale = decode_ue8m0_inv_dev(ue8m0);
        views.out_e4m3[elem_off] = zero_blk ? 0U : quant_scaled_to_e4m3_dev(y, inv_scale);
        if (lane == 0) {
            views.out_ue8m0[gw] = ue8m0;
        }
    }
}

__global__ __launch_bounds__(kQuantBlockThreads, 4) void v71_quant_f32_to_ue8m0_1x32_kernel(
    kernels::V71QuantF32ToMxfp8Config cfg,
    kernels::V71QuantF32ToMxfp8Views views
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::size_t blks_per_row = static_cast<std::size_t>(cfg.cols >> 5);
    const std::size_t total_blks = static_cast<std::size_t>(cfg.rows) * blks_per_row;
    const std::size_t start_gw =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(kWarpsPerBlock) +
        static_cast<std::size_t>(warp);
    const std::size_t stride_gw =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(kWarpsPerBlock);

    for (std::size_t gw = start_gw; gw < total_blks; gw += stride_gw) {
        const std::size_t elem_off = (gw << 5U) + static_cast<std::size_t>(lane);
        const float val = views.src_f32[elem_off];
        const float amax = warp_max_f32(fabsf(val));
        const bool zero_blk = !(amax > 0.0F);
        const std::uint8_t ue8m0 =
            zero_blk ? kV71Mxfp8Ue8m0ZeroBlock : encode_ue8m0_strict_ceil_dev(amax);
        const float inv_scale = decode_ue8m0_inv_dev(ue8m0);
        views.dst_e4m3[elem_off] = zero_blk ? 0U : quant_scaled_to_e4m3_dev(val, inv_scale);
        if (lane == 0) {
            views.dst_ue8m0[gw] = ue8m0;
        }
    }
}

[[nodiscard]] unsigned int warp_grid_blocks(std::size_t total_blks) noexcept {
    const std::size_t need = (total_blks + static_cast<std::size_t>(kWarpsPerBlock) - 1U) /
        static_cast<std::size_t>(kWarpsPerBlock);
    return static_cast<unsigned int>(std::min<std::size_t>(need, kMaxWarpGridBlocks));
}

}  // namespace

namespace kernels {

void launch_v71_rmsnorm_quant_ue8m0_1x32(
    const V71RmsNormQuantConfig& cfg,
    const V71RmsNormQuantViews& views,
    cudaStream_t stream
) {
    if (cfg.rows <= 0) {
        return;
    }
    if (cfg.width <= 0 || (cfg.width % kV71Mxfp8BlockSize) != 0 || views.x_f32 == nullptr ||
        views.out_e4m3 == nullptr || views.out_ue8m0 == nullptr ||
        (cfg.emit_bf16 && views.out_bf16_opt == nullptr)) {
        throw std::invalid_argument("launch_v71_rmsnorm_quant_ue8m0_1x32 invalid arguments");
    }
    const auto grid = static_cast<unsigned int>(cfg.rows);
    v71_rmsnorm_quant_ue8m0_1x32_kernel<<<grid, kQuantBlockThreads, 0U, stream>>>(cfg, views);
}

void launch_v71_gelu_erff_quant_ue8m0_1x32(
    const V71GeluQuantConfig& cfg,
    const V71GeluQuantViews& views,
    cudaStream_t stream
) {
    if (cfg.rows <= 0) {
        return;
    }
    if (cfg.width <= 0 || (cfg.width % kV71Mxfp8BlockSize) != 0 || views.x_bf16 == nullptr ||
        views.out_e4m3 == nullptr || views.out_ue8m0 == nullptr) {
        throw std::invalid_argument("launch_v71_gelu_erff_quant_ue8m0_1x32 invalid arguments");
    }
    const std::size_t total_blks =
        static_cast<std::size_t>(cfg.rows) * static_cast<std::size_t>(cfg.width >> 5);
    const unsigned int grid = warp_grid_blocks(total_blks);
    v71_gelu_erff_quant_ue8m0_1x32_kernel<<<grid, kQuantBlockThreads, 0U, stream>>>(cfg, views);
}

void launch_v71_quant_f32_to_ue8m0_1x32(
    const V71QuantF32ToMxfp8Config& cfg,
    const V71QuantF32ToMxfp8Views& views,
    cudaStream_t stream
) {
    if (cfg.rows <= 0) {
        return;
    }
    if (cfg.cols <= 0 || (cfg.cols % kV71Mxfp8BlockSize) != 0 || views.src_f32 == nullptr ||
        views.dst_e4m3 == nullptr || views.dst_ue8m0 == nullptr) {
        throw std::invalid_argument("launch_v71_quant_f32_to_ue8m0_1x32 invalid arguments");
    }
    const std::size_t total_blks =
        static_cast<std::size_t>(cfg.rows) * static_cast<std::size_t>(cfg.cols >> 5);
    const unsigned int grid = warp_grid_blocks(total_blks);
    v71_quant_f32_to_ue8m0_1x32_kernel<<<grid, kQuantBlockThreads, 0U, stream>>>(cfg, views);
}

}  // namespace kernels

}  // namespace hydra3::v71
