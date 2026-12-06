#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "detail/ln_common.cuh"
#include "detail/pdl.cuh"
#include "hydra3/g4_profile.hpp"
#include "hydra3/kernels/g4/v7_ln_g4.cuh"

namespace hydra3::kernels::detail {

namespace {

__global__ __launch_bounds__(kLnBlockThreads) void ln_fwd_bf16_to_fp8_wide_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ beta,
    std::uint8_t* __restrict__ y_fp8,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    const float* __restrict__ d_inv_scale,
    std::uint32_t* __restrict__ d_amax_cur,
    int rows,
    int width
) {
    const int row = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    if (row >= rows) {
        return;
    }
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const std::size_t off = static_cast<std::size_t>(row) * static_cast<std::size_t>(width);
    const __nv_bfloat16* xr = x + off;
    std::uint8_t* yr = y_fp8 + off;

    float sum = 0.0f;
    for (int col = lane * 8; col < width; col += 256) {
        const Bf16x8 xv = load_bf16x8(xr + col);
        const float2 v01 = __bfloat1622float2(xv.v0);
        const float2 v23 = __bfloat1622float2(xv.v1);
        const float2 v45 = __bfloat1622float2(xv.v2);
        const float2 v67 = __bfloat1622float2(xv.v3);
        sum += v01.x + v01.y + v23.x + v23.y + v45.x + v45.y + v67.x + v67.y;
    }
    const float inv_w = 1.0f / static_cast<float>(width);
    const float mean = warp_sum(sum) * inv_w;

    float var_sum = 0.0f;
    for (int col = lane * 8; col < width; col += 256) {
        const Bf16x8 xv = load_bf16x8(xr + col);
        const float2 v01 = __bfloat1622float2(xv.v0);
        const float2 v23 = __bfloat1622float2(xv.v1);
        const float2 v45 = __bfloat1622float2(xv.v2);
        const float2 v67 = __bfloat1622float2(xv.v3);
        const float d0 = v01.x - mean;
        const float d1 = v01.y - mean;
        const float d2 = v23.x - mean;
        const float d3 = v23.y - mean;
        const float d4 = v45.x - mean;
        const float d5 = v45.y - mean;
        const float d6 = v67.x - mean;
        const float d7 = v67.y - mean;
        var_sum += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3 + d4 * d4 + d5 * d5 + d6 * d6 + d7 * d7;
    }
    const float rstd = rsqrtf(warp_sum(var_sum) * inv_w + kLnEps);
    if (lane == 0) {
        if (mean_out != nullptr) {
            mean_out[row] = mean;
        }
        if (rstd_out != nullptr) {
            rstd_out[row] = rstd;
        }
    }

    const float inv_scale = *d_inv_scale;
    float local_max = 0.0f;
    for (int col = lane * 8; col < width; col += 256) {
        const Bf16x8 xv = load_bf16x8(xr + col);
        const Bf16x8 gv = load_bf16x8(gamma + col);
        const Bf16x8 bv = load_bf16x8(beta + col);
        const float2 v01 = __bfloat1622float2(xv.v0);
        const float2 v23 = __bfloat1622float2(xv.v1);
        const float2 v45 = __bfloat1622float2(xv.v2);
        const float2 v67 = __bfloat1622float2(xv.v3);
        const float2 g01 = __bfloat1622float2(gv.v0);
        const float2 g23 = __bfloat1622float2(gv.v1);
        const float2 g45 = __bfloat1622float2(gv.v2);
        const float2 g67 = __bfloat1622float2(gv.v3);
        const float2 b01 = __bfloat1622float2(bv.v0);
        const float2 b23 = __bfloat1622float2(bv.v1);
        const float2 b45 = __bfloat1622float2(bv.v2);
        const float2 b67 = __bfloat1622float2(bv.v3);

        const float y0 = (v01.x - mean) * rstd * g01.x + b01.x;
        const float y1 = (v01.y - mean) * rstd * g01.y + b01.y;
        const float y2 = (v23.x - mean) * rstd * g23.x + b23.x;
        const float y3 = (v23.y - mean) * rstd * g23.y + b23.y;
        const float y4 = (v45.x - mean) * rstd * g45.x + b45.x;
        const float y5 = (v45.y - mean) * rstd * g45.y + b45.y;
        const float y6 = (v67.x - mean) * rstd * g67.x + b67.x;
        const float y7 = (v67.y - mean) * rstd * g67.y + b67.y;

        store_fp8x8_e4m3(yr + col, inv_scale, y0, y1, y2, y3, y4, y5, y6, y7);
        const float m0 = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
        const float m1 = fmaxf(fmaxf(fabsf(y4), fabsf(y5)), fmaxf(fabsf(y6), fabsf(y7)));
        local_max = fmaxf(local_max, fmaxf(m0, m1));
    }
    local_max = warp_max_ln(local_max);
    if (lane == 0 && d_amax_cur != nullptr && isfinite(local_max)) {
        const std::uint32_t u = __float_as_uint(local_max);
        if (u > *d_amax_cur) {
            atomicMax(d_amax_cur, u);
        }
    }
}

// Wave-filled, zero-SMEM fused Add + LayerNorm -> FP8 E4M3 for W=256/512:
// 1 row per warp (4 rows/CTA, blocks = ln_blocks(rows)), keeping the summed
// BF16 chunks in 8 registers (no SMEM, no __syncthreads, no wave-tail cliff).
template <int kWidth>
__global__ __launch_bounds__(kLnBlockThreads) void add_ln_fwd_bf16_to_fp8_w_kernel(
    const __nv_bfloat16* res,
    const __nv_bfloat16* __restrict__ branch,
    const __nv_bfloat16* __restrict__ branch_bias,
    __nv_bfloat16* res_out,
    const __nv_bfloat16* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ beta,
    std::uint8_t* __restrict__ ln_out_fp8,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    const float* __restrict__ d_inv_scale,
    std::uint32_t* __restrict__ d_amax_cur,
    int rows
) {
    static_assert(kWidth == 256 || kWidth == 512, "supported widths");
    constexpr bool kHasCh1 = (kWidth == 512);
    constexpr float kInvW = 1.0f / static_cast<float>(kWidth);

    const int row = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    if (row >= rows) {
        return;
    }
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const std::size_t off = static_cast<std::size_t>(row) * static_cast<std::size_t>(kWidth);
    const int col0 = lane * 8;

    auto sum_chunk = [&](int col) -> Bf16x8 {
        const std::size_t idx = off + static_cast<std::size_t>(col);
        const Bf16x8 rv = load_bf16x8(res + idx);
        Bf16x8 bv = load_bf16x8(branch + idx);
        if (branch_bias != nullptr) {
            const Bf16x8 bbv = load_bf16x8(branch_bias + col);
            bv.v0 = __hadd2(bv.v0, bbv.v0);
            bv.v1 = __hadd2(bv.v1, bbv.v1);
            bv.v2 = __hadd2(bv.v2, bbv.v2);
            bv.v3 = __hadd2(bv.v3, bbv.v3);
        }
        Bf16x8 out;
        out.v0 = __hadd2(rv.v0, bv.v0);
        out.v1 = __hadd2(rv.v1, bv.v1);
        out.v2 = __hadd2(rv.v2, bv.v2);
        out.v3 = __hadd2(rv.v3, bv.v3);
        if (res_out != nullptr) {
            store_bf16x8_raw(res_out + idx, out.v0, out.v1, out.v2, out.v3);
        }
        return out;
    };

    if constexpr (kWidth == 512) {
        pdl_wait();
    }
    const Bf16x8 hv0 = sum_chunk(col0);
    Bf16x8 hv1{};
    float sum = 0.0f;
    {
        const float2 v01 = __bfloat1622float2(hv0.v0);
        const float2 v23 = __bfloat1622float2(hv0.v1);
        const float2 v45 = __bfloat1622float2(hv0.v2);
        const float2 v67 = __bfloat1622float2(hv0.v3);
        sum = v01.x + v01.y + v23.x + v23.y + v45.x + v45.y + v67.x + v67.y;
    }
    if constexpr (kHasCh1) {
        hv1 = sum_chunk(col0 + 256);
        const float2 u01 = __bfloat1622float2(hv1.v0);
        const float2 u23 = __bfloat1622float2(hv1.v1);
        const float2 u45 = __bfloat1622float2(hv1.v2);
        const float2 u67 = __bfloat1622float2(hv1.v3);
        sum += u01.x + u01.y + u23.x + u23.y + u45.x + u45.y + u67.x + u67.y;
    } else {
        (void)hv1;
    }
    const float mean = warp_sum(sum) * kInvW;

    auto var_chunk = [&](const Bf16x8& hv) -> float {
        const float2 v01 = __bfloat1622float2(hv.v0);
        const float2 v23 = __bfloat1622float2(hv.v1);
        const float2 v45 = __bfloat1622float2(hv.v2);
        const float2 v67 = __bfloat1622float2(hv.v3);
        const float d0 = v01.x - mean, d1 = v01.y - mean;
        const float d2 = v23.x - mean, d3 = v23.y - mean;
        const float d4 = v45.x - mean, d5 = v45.y - mean;
        const float d6 = v67.x - mean, d7 = v67.y - mean;
        return d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3 + d4 * d4 + d5 * d5 + d6 * d6 + d7 * d7;
    };
    float var_sum = var_chunk(hv0);
    if constexpr (kHasCh1) {
        var_sum += var_chunk(hv1);
    }
    const float rstd = rsqrtf(warp_sum(var_sum) * kInvW + kLnEps);
    if (lane == 0) {
        if (mean_out != nullptr) {
            mean_out[row] = mean;
        }
        if (rstd_out != nullptr) {
            rstd_out[row] = rstd;
        }
    }

    const float inv_scale = *d_inv_scale;
    float local_max = 0.0f;
    auto emit_chunk = [&](const Bf16x8& hv, int col) {
        const Bf16x8 gv = load_bf16x8(gamma + col);
        const Bf16x8 bv = load_bf16x8(beta + col);
        const float2 v01 = __bfloat1622float2(hv.v0), g01 = __bfloat1622float2(gv.v0),
                     b01 = __bfloat1622float2(bv.v0);
        const float2 v23 = __bfloat1622float2(hv.v1), g23 = __bfloat1622float2(gv.v1),
                     b23 = __bfloat1622float2(bv.v1);
        const float2 v45 = __bfloat1622float2(hv.v2), g45 = __bfloat1622float2(gv.v2),
                     b45 = __bfloat1622float2(bv.v2);
        const float2 v67 = __bfloat1622float2(hv.v3), g67 = __bfloat1622float2(gv.v3),
                     b67 = __bfloat1622float2(bv.v3);
        const float y0 = (v01.x - mean) * rstd * g01.x + b01.x;
        const float y1 = (v01.y - mean) * rstd * g01.y + b01.y;
        const float y2 = (v23.x - mean) * rstd * g23.x + b23.x;
        const float y3 = (v23.y - mean) * rstd * g23.y + b23.y;
        const float y4 = (v45.x - mean) * rstd * g45.x + b45.x;
        const float y5 = (v45.y - mean) * rstd * g45.y + b45.y;
        const float y6 = (v67.x - mean) * rstd * g67.x + b67.x;
        const float y7 = (v67.y - mean) * rstd * g67.y + b67.y;
        store_fp8x8_e4m3(
            ln_out_fp8 + off + static_cast<std::size_t>(col),
            inv_scale,
            y0,
            y1,
            y2,
            y3,
            y4,
            y5,
            y6,
            y7
        );
        const float m0 = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
        const float m1 = fmaxf(fmaxf(fabsf(y4), fabsf(y5)), fmaxf(fabsf(y6), fabsf(y7)));
        local_max = fmaxf(local_max, fmaxf(m0, m1));
    };
    if constexpr (kWidth == 512) {
        pdl_trigger();
    }
    emit_chunk(hv0, col0);
    if constexpr (kHasCh1) {
        emit_chunk(hv1, col0 + 256);
    }

    local_max = warp_max_ln(local_max);
    if (lane == 0 && d_amax_cur != nullptr && isfinite(local_max)) {
        const std::uint32_t u = __float_as_uint(local_max);
        if (u > *d_amax_cur) {
            atomicMax(d_amax_cur, u);
        }
    }
}

__global__ __launch_bounds__(kLnBlockThreads) void add_ln_fwd_bf16_to_fp8_wide_kernel(
    const __nv_bfloat16* res,
    const __nv_bfloat16* __restrict__ branch,
    const __nv_bfloat16* __restrict__ branch_bias,
    __nv_bfloat16* res_out,
    const __nv_bfloat16* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ beta,
    std::uint8_t* __restrict__ ln_out_fp8,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    const float* __restrict__ d_inv_scale,
    std::uint32_t* __restrict__ d_amax_cur,
    int rows,
    int width
) {
    const int row = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    if (row >= rows) {
        return;
    }
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const std::size_t off = static_cast<std::size_t>(row) * static_cast<std::size_t>(width);
    const __nv_bfloat16* rr = res + off;
    const __nv_bfloat16* br = branch + off;
    __nv_bfloat16* ro = (res_out != nullptr) ? (res_out + off) : nullptr;
    std::uint8_t* yo = ln_out_fp8 + off;

    auto load_summed = [&](int col) -> Bf16x8 {
        const Bf16x8 rv = load_bf16x8(rr + col);
        Bf16x8 bv = load_bf16x8(br + col);
        if (branch_bias != nullptr) {
            const Bf16x8 bbv = load_bf16x8(branch_bias + col);
            bv.v0 = __hadd2(bv.v0, bbv.v0);
            bv.v1 = __hadd2(bv.v1, bbv.v1);
            bv.v2 = __hadd2(bv.v2, bbv.v2);
            bv.v3 = __hadd2(bv.v3, bbv.v3);
        }
        Bf16x8 out;
        out.v0 = __hadd2(rv.v0, bv.v0);
        out.v1 = __hadd2(rv.v1, bv.v1);
        out.v2 = __hadd2(rv.v2, bv.v2);
        out.v3 = __hadd2(rv.v3, bv.v3);
        return out;
    };

    float sum = 0.0f;
    for (int col = lane * 8; col < width; col += 256) {
        const Bf16x8 hv = load_summed(col);
        if (ro != nullptr) {
            store_bf16x8_raw(ro + col, hv.v0, hv.v1, hv.v2, hv.v3);
        }
        const float2 v01 = __bfloat1622float2(hv.v0);
        const float2 v23 = __bfloat1622float2(hv.v1);
        const float2 v45 = __bfloat1622float2(hv.v2);
        const float2 v67 = __bfloat1622float2(hv.v3);
        sum += v01.x + v01.y + v23.x + v23.y + v45.x + v45.y + v67.x + v67.y;
    }
    const float inv_w = 1.0f / static_cast<float>(width);
    const float mean = warp_sum(sum) * inv_w;

    float var_sum = 0.0f;
    for (int col = lane * 8; col < width; col += 256) {
        // When res_out aliases res (e.g. in-place residual updates), pass 1 has already
        // overwritten res with the summed tensor, so passes 2 and 3 read from res_out.
        const Bf16x8 hv = (ro != nullptr) ? load_bf16x8(ro + col) : load_summed(col);
        const float2 v01 = __bfloat1622float2(hv.v0);
        const float2 v23 = __bfloat1622float2(hv.v1);
        const float2 v45 = __bfloat1622float2(hv.v2);
        const float2 v67 = __bfloat1622float2(hv.v3);
        const float d0 = v01.x - mean;
        const float d1 = v01.y - mean;
        const float d2 = v23.x - mean;
        const float d3 = v23.y - mean;
        const float d4 = v45.x - mean;
        const float d5 = v45.y - mean;
        const float d6 = v67.x - mean;
        const float d7 = v67.y - mean;
        var_sum += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3 + d4 * d4 + d5 * d5 + d6 * d6 + d7 * d7;
    }
    const float rstd = rsqrtf(warp_sum(var_sum) * inv_w + kLnEps);
    if (lane == 0) {
        if (mean_out != nullptr) {
            mean_out[row] = mean;
        }
        if (rstd_out != nullptr) {
            rstd_out[row] = rstd;
        }
    }

    const float inv_scale = *d_inv_scale;
    float local_max = 0.0f;
    for (int col = lane * 8; col < width; col += 256) {
        const Bf16x8 hv = (ro != nullptr) ? load_bf16x8(ro + col) : load_summed(col);
        const Bf16x8 gv = load_bf16x8(gamma + col);
        const Bf16x8 bv = load_bf16x8(beta + col);
        const float2 v01 = __bfloat1622float2(hv.v0);
        const float2 v23 = __bfloat1622float2(hv.v1);
        const float2 v45 = __bfloat1622float2(hv.v2);
        const float2 v67 = __bfloat1622float2(hv.v3);
        const float2 g01 = __bfloat1622float2(gv.v0);
        const float2 g23 = __bfloat1622float2(gv.v1);
        const float2 g45 = __bfloat1622float2(gv.v2);
        const float2 g67 = __bfloat1622float2(gv.v3);
        const float2 b01 = __bfloat1622float2(bv.v0);
        const float2 b23 = __bfloat1622float2(bv.v1);
        const float2 b45 = __bfloat1622float2(bv.v2);
        const float2 b67 = __bfloat1622float2(bv.v3);

        const float y0 = (v01.x - mean) * rstd * g01.x + b01.x;
        const float y1 = (v01.y - mean) * rstd * g01.y + b01.y;
        const float y2 = (v23.x - mean) * rstd * g23.x + b23.x;
        const float y3 = (v23.y - mean) * rstd * g23.y + b23.y;
        const float y4 = (v45.x - mean) * rstd * g45.x + b45.x;
        const float y5 = (v45.y - mean) * rstd * g45.y + b45.y;
        const float y6 = (v67.x - mean) * rstd * g67.x + b67.x;
        const float y7 = (v67.y - mean) * rstd * g67.y + b67.y;

        store_fp8x8_e4m3(yo + col, inv_scale, y0, y1, y2, y3, y4, y5, y6, y7);
        const float m0 = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
        const float m1 = fmaxf(fmaxf(fabsf(y4), fabsf(y5)), fmaxf(fabsf(y6), fabsf(y7)));
        local_max = fmaxf(local_max, fmaxf(m0, m1));
    }
    local_max = warp_max_ln(local_max);
    if (lane == 0 && d_amax_cur != nullptr && isfinite(local_max)) {
        const std::uint32_t u = __float_as_uint(local_max);
        if (u > *d_amax_cur) {
            atomicMax(d_amax_cur, u);
        }
    }
}

template <bool kAddDx>
__global__ __launch_bounds__(128) void ln_bwd_bf16_to_fp8_wide_kernel(
    const __nv_bfloat16* __restrict__ dy,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gamma,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    __nv_bfloat16* __restrict__ dx,
    float* __restrict__ dgamma_f32,
    float* __restrict__ dbeta_f32,
    std::uint8_t* __restrict__ dx_fp8,
    const float* __restrict__ d_inv_scale,
    std::uint32_t* __restrict__ d_amax_cur,
    int rows,
    int width
) {
    constexpr int kRowsPerWarp = 8;
    constexpr int kMaxSmemCols = 1024;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row_start = static_cast<int>(blockIdx.x) * (4 * kRowsPerWarp) + warp * kRowsPerWarp;
    const float inv_w = 1.0f / static_cast<float>(width);
    const int smem_cols = (width < kMaxSmemCols) ? width : kMaxSmemCols;

    __shared__ float sg[4][kMaxSmemCols];
    __shared__ float sb[4][kMaxSmemCols];
    for (int i = lane; i < smem_cols; i += 32) {
        sg[warp][i] = 0.0f;
        sb[warp][i] = 0.0f;
    }

    const float inv_scale = *d_inv_scale;
    float local_max = 0.0f;

    for (int r_off = 0; r_off < kRowsPerWarp; ++r_off) {
        const int row = row_start + r_off;
        if (row >= rows) {
            break;
        }
        const std::size_t off = static_cast<std::size_t>(row) * static_cast<std::size_t>(width);
        const float m = mean[row];
        const float rs = rstd[row];
        float s1 = 0.0f;
        float s2 = 0.0f;
        for (int col = lane * 8; col < width; col += 256) {
            const Bf16x8 xv = load_bf16x8(x + off + col);
            const Bf16x8 yv = load_bf16x8(dy + off + col);
            const Bf16x8 gv = load_bf16x8(gamma + col);
            const float2 x01 = __bfloat1622float2(xv.v0);
            const float2 x23 = __bfloat1622float2(xv.v1);
            const float2 x45 = __bfloat1622float2(xv.v2);
            const float2 x67 = __bfloat1622float2(xv.v3);
            const float2 y01 = __bfloat1622float2(yv.v0);
            const float2 y23 = __bfloat1622float2(yv.v1);
            const float2 y45 = __bfloat1622float2(yv.v2);
            const float2 y67 = __bfloat1622float2(yv.v3);
            const float2 g01 = __bfloat1622float2(gv.v0);
            const float2 g23 = __bfloat1622float2(gv.v1);
            const float2 g45 = __bfloat1622float2(gv.v2);
            const float2 g67 = __bfloat1622float2(gv.v3);

            const float xh0 = (x01.x - m) * rs;
            const float xh1 = (x01.y - m) * rs;
            const float xh2 = (x23.x - m) * rs;
            const float xh3 = (x23.y - m) * rs;
            const float xh4 = (x45.x - m) * rs;
            const float xh5 = (x45.y - m) * rs;
            const float xh6 = (x67.x - m) * rs;
            const float xh7 = (x67.y - m) * rs;

            const float dg0 = y01.x * g01.x;
            const float dg1 = y01.y * g01.y;
            const float dg2 = y23.x * g23.x;
            const float dg3 = y23.y * g23.y;
            const float dg4 = y45.x * g45.x;
            const float dg5 = y45.y * g45.y;
            const float dg6 = y67.x * g67.x;
            const float dg7 = y67.y * g67.y;

            s1 += dg0 + dg1 + dg2 + dg3 + dg4 + dg5 + dg6 + dg7;
            s2 += dg0 * xh0 + dg1 * xh1 + dg2 * xh2 + dg3 * xh3 + dg4 * xh4 + dg5 * xh5 +
                dg6 * xh6 + dg7 * xh7;

            if (col < kMaxSmemCols) {
                sg[warp][col + 0] += y01.x * xh0;
                sg[warp][col + 1] += y01.y * xh1;
                sg[warp][col + 2] += y23.x * xh2;
                sg[warp][col + 3] += y23.y * xh3;
                sg[warp][col + 4] += y45.x * xh4;
                sg[warp][col + 5] += y45.y * xh5;
                sg[warp][col + 6] += y67.x * xh6;
                sg[warp][col + 7] += y67.y * xh7;
                sb[warp][col + 0] += y01.x;
                sb[warp][col + 1] += y01.y;
                sb[warp][col + 2] += y23.x;
                sb[warp][col + 3] += y23.y;
                sb[warp][col + 4] += y45.x;
                sb[warp][col + 5] += y45.y;
                sb[warp][col + 6] += y67.x;
                sb[warp][col + 7] += y67.y;
            } else {
                atomicAdd(&dgamma_f32[col + 0], y01.x * xh0);
                atomicAdd(&dgamma_f32[col + 1], y01.y * xh1);
                atomicAdd(&dgamma_f32[col + 2], y23.x * xh2);
                atomicAdd(&dgamma_f32[col + 3], y23.y * xh3);
                atomicAdd(&dgamma_f32[col + 4], y45.x * xh4);
                atomicAdd(&dgamma_f32[col + 5], y45.y * xh5);
                atomicAdd(&dgamma_f32[col + 6], y67.x * xh6);
                atomicAdd(&dgamma_f32[col + 7], y67.y * xh7);
                atomicAdd(&dbeta_f32[col + 0], y01.x);
                atomicAdd(&dbeta_f32[col + 1], y01.y);
                atomicAdd(&dbeta_f32[col + 2], y23.x);
                atomicAdd(&dbeta_f32[col + 3], y23.y);
                atomicAdd(&dbeta_f32[col + 4], y45.x);
                atomicAdd(&dbeta_f32[col + 5], y45.y);
                atomicAdd(&dbeta_f32[col + 6], y67.x);
                atomicAdd(&dbeta_f32[col + 7], y67.y);
            }
        }
        s1 = warp_sum(s1) * inv_w;
        s2 = warp_sum(s2) * inv_w;

        for (int col = lane * 8; col < width; col += 256) {
            const Bf16x8 xv = load_bf16x8(x + off + col);
            const Bf16x8 yv = load_bf16x8(dy + off + col);
            const Bf16x8 gv = load_bf16x8(gamma + col);
            const float2 x01 = __bfloat1622float2(xv.v0);
            const float2 x23 = __bfloat1622float2(xv.v1);
            const float2 x45 = __bfloat1622float2(xv.v2);
            const float2 x67 = __bfloat1622float2(xv.v3);
            const float2 y01 = __bfloat1622float2(yv.v0);
            const float2 y23 = __bfloat1622float2(yv.v1);
            const float2 y45 = __bfloat1622float2(yv.v2);
            const float2 y67 = __bfloat1622float2(yv.v3);
            const float2 g01 = __bfloat1622float2(gv.v0);
            const float2 g23 = __bfloat1622float2(gv.v1);
            const float2 g45 = __bfloat1622float2(gv.v2);
            const float2 g67 = __bfloat1622float2(gv.v3);

            float dx0 = rs * (y01.x * g01.x - s1 - ((x01.x - m) * rs) * s2);
            float dx1 = rs * (y01.y * g01.y - s1 - ((x01.y - m) * rs) * s2);
            float dx2 = rs * (y23.x * g23.x - s1 - ((x23.x - m) * rs) * s2);
            float dx3 = rs * (y23.y * g23.y - s1 - ((x23.y - m) * rs) * s2);
            float dx4 = rs * (y45.x * g45.x - s1 - ((x45.x - m) * rs) * s2);
            float dx5 = rs * (y45.y * g45.y - s1 - ((x45.y - m) * rs) * s2);
            float dx6 = rs * (y67.x * g67.x - s1 - ((x67.x - m) * rs) * s2);
            float dx7 = rs * (y67.y * g67.y - s1 - ((x67.y - m) * rs) * s2);

            if constexpr (kAddDx) {
                const Bf16x8 pv = load_bf16x8(dx + off + col);
                const float2 p01 = __bfloat1622float2(pv.v0);
                const float2 p23 = __bfloat1622float2(pv.v1);
                const float2 p45 = __bfloat1622float2(pv.v2);
                const float2 p67 = __bfloat1622float2(pv.v3);
                dx0 += p01.x;
                dx1 += p01.y;
                dx2 += p23.x;
                dx3 += p23.y;
                dx4 += p45.x;
                dx5 += p45.y;
                dx6 += p67.x;
                dx7 += p67.y;
            }
            if (dx != nullptr) {
                store_bf16x8(dx + off + col, dx0, dx1, dx2, dx3, dx4, dx5, dx6, dx7);
            }
            store_fp8x8_e5m2(dx_fp8 + off + col, inv_scale, dx0, dx1, dx2, dx3, dx4, dx5, dx6, dx7);
            const float m0 = fmaxf(fmaxf(fabsf(dx0), fabsf(dx1)), fmaxf(fabsf(dx2), fabsf(dx3)));
            const float m1 = fmaxf(fmaxf(fabsf(dx4), fabsf(dx5)), fmaxf(fabsf(dx6), fabsf(dx7)));
            local_max = fmaxf(local_max, fmaxf(m0, m1));
        }
    }
    local_max = warp_max_ln(local_max);
    if (lane == 0 && d_amax_cur != nullptr && isfinite(local_max)) {
        const std::uint32_t u = __float_as_uint(local_max);
        if (u > *d_amax_cur) {
            atomicMax(d_amax_cur, u);
        }
    }
    __syncthreads();
    for (int i = static_cast<int>(threadIdx.x); i < smem_cols; i += static_cast<int>(blockDim.x)) {
        atomicAdd(&dgamma_f32[i], sg[0][i] + sg[1][i] + sg[2][i] + sg[3][i]);
        atomicAdd(&dbeta_f32[i], sb[0][i] + sb[1][i] + sb[2][i] + sb[3][i]);
    }
}

}  // namespace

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
) {
    ln_fwd_bf16_to_fp8_wide_kernel<<<ln_blocks(rows), kLnBlockThreads, 0, stream>>>(
        x,
        gamma,
        beta,
        y_fp8,
        mean_out,
        rstd_out,
        d_inv_scale,
        d_amax_cur,
        rows,
        width
    );
}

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
) {
    if (rows <= 0 || ln_out_fp8 == nullptr) {
        return;
    }
    if (query_device_profile().is_g4 && width == 512) {
        const AddLnFwdFp8W512G4Params g4_p{
            res,
            branch,
            branch_bias,
            res_out,
            gamma,
            beta,
            ln_out_fp8,
            mean_out,
            rstd_out,
            d_inv_scale,
            d_amax_cur,
            rows
        };
        if (launch_add_ln_fwd_bf16_to_fp8_w512_g4(g4_p, stream)) {
            return;
        }
    }
    auto align16 = [](const void* p) noexcept {
        return p == nullptr || ((reinterpret_cast<std::uintptr_t>(p) & 15U) == 0U);
    };
    const bool align8_fp8 = ((reinterpret_cast<std::uintptr_t>(ln_out_fp8) & 7U) == 0U);
    if ((width == 256 || width == 512) && align16(res) && align16(branch) && align16(branch_bias) &&
        align16(res_out) && align16(gamma) && align16(beta) && align8_fp8) {
        if (width == 512) {
            launch_kernel_pdl(
                ln_blocks(rows),
                static_cast<unsigned int>(kLnBlockThreads),
                0U,
                stream,
                add_ln_fwd_bf16_to_fp8_w_kernel<512>,
                res,
                branch,
                branch_bias,
                res_out,
                gamma,
                beta,
                ln_out_fp8,
                mean_out,
                rstd_out,
                d_inv_scale,
                d_amax_cur,
                rows
            );
        } else {
            add_ln_fwd_bf16_to_fp8_w_kernel<256><<<ln_blocks(rows), kLnBlockThreads, 0U, stream>>>(
                res,
                branch,
                branch_bias,
                res_out,
                gamma,
                beta,
                ln_out_fp8,
                mean_out,
                rstd_out,
                d_inv_scale,
                d_amax_cur,
                rows
            );
        }
        return;
    }
    add_ln_fwd_bf16_to_fp8_wide_kernel<<<ln_blocks(rows), kLnBlockThreads, 0, stream>>>(
        res,
        branch,
        branch_bias,
        res_out,
        gamma,
        beta,
        ln_out_fp8,
        mean_out,
        rstd_out,
        d_inv_scale,
        d_amax_cur,
        rows,
        width
    );
}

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
) {
    const unsigned int blocks = (static_cast<unsigned int>(rows) + 31U) / 32U;
    if (add_dx) {
        ln_bwd_bf16_to_fp8_wide_kernel<true><<<blocks, 128, 0, stream>>>(
            dy,
            x,
            gamma,
            mean,
            rstd,
            dx,
            dgamma_f32,
            dbeta_f32,
            dx_fp8_e5m2,
            d_inv_scale,
            d_amax_cur,
            rows,
            width
        );
    } else {
        ln_bwd_bf16_to_fp8_wide_kernel<false><<<blocks, 128, 0, stream>>>(
            dy,
            x,
            gamma,
            mean,
            rstd,
            dx,
            dgamma_f32,
            dbeta_f32,
            dx_fp8_e5m2,
            d_inv_scale,
            d_amax_cur,
            rows,
            width
        );
    }
}

}  // namespace hydra3::kernels::detail
