#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "detail/ln_common.cuh"
#include "hydra3/kernels.cuh"

namespace hydra3::kernels {

using namespace detail;

namespace {

// Fast specialization for D = 128 using 16 threads per row (8 rows per 128-thread
// CTA), 16-byte uint4 vector loads/stores (8 BF16s per lane), and 4-step half-warp
// butterfly reductions.
__global__ __launch_bounds__(kLnBlockThreads) void ln_fwd_bf16_d128_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ beta,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    int rows
) {
    const int hw = static_cast<int>(threadIdx.x) >> 4;
    const int row = static_cast<int>(blockIdx.x) * 8 + hw;
    if (row >= rows) {
        return;
    }
    const int hlane = static_cast<int>(threadIdx.x) & 15;
    const unsigned int hmask =
        ((static_cast<int>(threadIdx.x) & 16) == 0) ? 0x0000FFFFU : 0xFFFF0000U;
    const int col = hlane * 8;
    const __nv_bfloat16* xr = x + static_cast<std::size_t>(row) * 128U + col;
    __nv_bfloat16* yr = y + static_cast<std::size_t>(row) * 128U + col;

    const Bf16x8 xv = load_bf16x8(xr);
    const float2 f01 = __bfloat1622float2(xv.v0);
    const float2 f23 = __bfloat1622float2(xv.v1);
    const float2 f45 = __bfloat1622float2(xv.v2);
    const float2 f67 = __bfloat1622float2(xv.v3);

    const float mean =
        half_warp_sum(f01.x + f01.y + f23.x + f23.y + f45.x + f45.y + f67.x + f67.y, hmask) *
        (1.0f / 128.0f);
    const float d0 = f01.x - mean;
    const float d1 = f01.y - mean;
    const float d2 = f23.x - mean;
    const float d3 = f23.y - mean;
    const float d4 = f45.x - mean;
    const float d5 = f45.y - mean;
    const float d6 = f67.x - mean;
    const float d7 = f67.y - mean;
    const float var =
        half_warp_sum(
            d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3 + d4 * d4 + d5 * d5 + d6 * d6 + d7 * d7,
            hmask
        ) *
        (1.0f / 128.0f);
    const float rstd = rsqrtf(var + kLnEps);

    if (hlane == 0) {
        if (mean_out != nullptr) {
            mean_out[row] = mean;
        }
        if (rstd_out != nullptr) {
            rstd_out[row] = rstd;
        }
    }

    const Bf16x8 gv = load_bf16x8(gamma + col);
    const Bf16x8 bv = load_bf16x8(beta + col);
    const float2 g01 = __bfloat1622float2(gv.v0);
    const float2 g23 = __bfloat1622float2(gv.v1);
    const float2 g45 = __bfloat1622float2(gv.v2);
    const float2 g67 = __bfloat1622float2(gv.v3);
    const float2 b01 = __bfloat1622float2(bv.v0);
    const float2 b23 = __bfloat1622float2(bv.v1);
    const float2 b45 = __bfloat1622float2(bv.v2);
    const float2 b67 = __bfloat1622float2(bv.v3);

    store_bf16x8(
        yr,
        d0 * rstd * g01.x + b01.x,
        d1 * rstd * g01.y + b01.y,
        d2 * rstd * g23.x + b23.x,
        d3 * rstd * g23.y + b23.y,
        d4 * rstd * g45.x + b45.x,
        d5 * rstd * g45.y + b45.y,
        d6 * rstd * g67.x + b67.x,
        d7 * rstd * g67.y + b67.y
    );
}

__global__ __launch_bounds__(kLnBlockThreads) void ln_fwd_bf16_to_fp8_d128_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ beta,
    std::uint8_t* __restrict__ y_fp8,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    const float* __restrict__ d_inv_scale,
    std::uint32_t* __restrict__ d_amax_cur,
    int rows
) {
    const int hw = static_cast<int>(threadIdx.x) >> 4;
    const int row = static_cast<int>(blockIdx.x) * 8 + hw;
    if (row >= rows) {
        return;
    }
    const int hlane = static_cast<int>(threadIdx.x) & 15;
    const unsigned int hmask =
        ((static_cast<int>(threadIdx.x) & 16) == 0) ? 0x0000FFFFU : 0xFFFF0000U;
    const int col = hlane * 8;
    const std::size_t off = static_cast<std::size_t>(row) * 128U + static_cast<std::size_t>(col);

    const Bf16x8 xv = load_bf16x8(x + off);
    const float2 f01 = __bfloat1622float2(xv.v0);
    const float2 f23 = __bfloat1622float2(xv.v1);
    const float2 f45 = __bfloat1622float2(xv.v2);
    const float2 f67 = __bfloat1622float2(xv.v3);

    const float mean =
        half_warp_sum(f01.x + f01.y + f23.x + f23.y + f45.x + f45.y + f67.x + f67.y, hmask) *
        (1.0f / 128.0f);
    const float d0 = f01.x - mean;
    const float d1 = f01.y - mean;
    const float d2 = f23.x - mean;
    const float d3 = f23.y - mean;
    const float d4 = f45.x - mean;
    const float d5 = f45.y - mean;
    const float d6 = f67.x - mean;
    const float d7 = f67.y - mean;
    const float var =
        half_warp_sum(
            d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3 + d4 * d4 + d5 * d5 + d6 * d6 + d7 * d7,
            hmask
        ) *
        (1.0f / 128.0f);
    const float rstd = rsqrtf(var + kLnEps);

    if (hlane == 0) {
        if (mean_out != nullptr) {
            mean_out[row] = mean;
        }
        if (rstd_out != nullptr) {
            rstd_out[row] = rstd;
        }
    }

    const Bf16x8 gv = load_bf16x8(gamma + col);
    const Bf16x8 bv = load_bf16x8(beta + col);
    const float2 g01 = __bfloat1622float2(gv.v0);
    const float2 g23 = __bfloat1622float2(gv.v1);
    const float2 g45 = __bfloat1622float2(gv.v2);
    const float2 g67 = __bfloat1622float2(gv.v3);
    const float2 b01 = __bfloat1622float2(bv.v0);
    const float2 b23 = __bfloat1622float2(bv.v1);
    const float2 b45 = __bfloat1622float2(bv.v2);
    const float2 b67 = __bfloat1622float2(bv.v3);

    const float y0 = d0 * rstd * g01.x + b01.x;
    const float y1 = d1 * rstd * g01.y + b01.y;
    const float y2 = d2 * rstd * g23.x + b23.x;
    const float y3 = d3 * rstd * g23.y + b23.y;
    const float y4 = d4 * rstd * g45.x + b45.x;
    const float y5 = d5 * rstd * g45.y + b45.y;
    const float y6 = d6 * rstd * g67.x + b67.x;
    const float y7 = d7 * rstd * g67.y + b67.y;

    const float inv_scale = *d_inv_scale;
    store_fp8x8_e4m3(y_fp8 + off, inv_scale, y0, y1, y2, y3, y4, y5, y6, y7);

    float lmax = fmaxf(
        fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))),
        fmaxf(fmaxf(fabsf(y4), fabsf(y5)), fmaxf(fabsf(y6), fabsf(y7)))
    );
    lmax = half_warp_max(lmax, hmask);
    if (hlane == 0 && isfinite(lmax)) {
        const std::uint32_t u = __float_as_uint(lmax);
        if (u > *d_amax_cur) {
            atomicMax(d_amax_cur, u);
        }
    }
}

__global__ __launch_bounds__(kLnBlockThreads) void ln_fwd_bf16_generic_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ beta,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    int rows,
    int width
) {
    const int row = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    if (row >= rows) {
        return;
    }
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const __nv_bfloat16* xr = x + static_cast<std::size_t>(row) * static_cast<std::size_t>(width);
    __nv_bfloat16* yr = y + static_cast<std::size_t>(row) * static_cast<std::size_t>(width);

    float sum = 0.0f;
    for (int i = lane; i < width; i += 32) {
        sum += __bfloat162float(xr[i]);
    }
    const float inv_w = 1.0f / static_cast<float>(width);
    const float mean = warp_sum(sum) * inv_w;

    float var_sum = 0.0f;
    for (int i = lane; i < width; i += 32) {
        const float d = __bfloat162float(xr[i]) - mean;
        var_sum += d * d;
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
    for (int i = lane; i < width; i += 32) {
        const float xn = (__bfloat162float(xr[i]) - mean) * rstd;
        yr[i] = __float2bfloat16(xn * __bfloat162float(gamma[i]) + __bfloat162float(beta[i]));
    }
}

__global__ __launch_bounds__(kLnBlockThreads) void add_ln_fwd_bf16_d128_kernel(
    const __nv_bfloat16* __restrict__ res,
    const __nv_bfloat16* __restrict__ branch,
    const __nv_bfloat16* __restrict__ branch_bias,
    __nv_bfloat16* __restrict__ res_out,
    const __nv_bfloat16* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ beta,
    __nv_bfloat16* __restrict__ ln_out,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    int rows
) {
    const int hw = static_cast<int>(threadIdx.x) >> 4;
    const int row = static_cast<int>(blockIdx.x) * 8 + hw;
    if (row >= rows) {
        return;
    }
    const int hlane = static_cast<int>(threadIdx.x) & 15;
    const unsigned int hmask =
        ((static_cast<int>(threadIdx.x) & 16) == 0) ? 0x0000FFFFU : 0xFFFF0000U;
    const int col = hlane * 8;
    const std::size_t off = static_cast<std::size_t>(row) * 128U + static_cast<std::size_t>(col);

    const Bf16x8 rv = load_bf16x8(res + off);
    Bf16x8 bv_in = load_bf16x8(branch + off);
    if (branch_bias != nullptr) {
        const Bf16x8 bbv = load_bf16x8(branch_bias + col);
        bv_in.v0 = __hadd2(bv_in.v0, bbv.v0);
        bv_in.v1 = __hadd2(bv_in.v1, bbv.v1);
        bv_in.v2 = __hadd2(bv_in.v2, bbv.v2);
        bv_in.v3 = __hadd2(bv_in.v3, bbv.v3);
    }
    const __nv_bfloat162 h0 = __hadd2(rv.v0, bv_in.v0);
    const __nv_bfloat162 h1 = __hadd2(rv.v1, bv_in.v1);
    const __nv_bfloat162 h2 = __hadd2(rv.v2, bv_in.v2);
    const __nv_bfloat162 h3 = __hadd2(rv.v3, bv_in.v3);
    if (res_out != nullptr) {
        store_bf16x8_raw(res_out + off, h0, h1, h2, h3);
    }

    const float2 v01 = __bfloat1622float2(h0);
    const float2 v23 = __bfloat1622float2(h1);
    const float2 v45 = __bfloat1622float2(h2);
    const float2 v67 = __bfloat1622float2(h3);
    const float mean =
        half_warp_sum(v01.x + v01.y + v23.x + v23.y + v45.x + v45.y + v67.x + v67.y, hmask) *
        (1.0f / 128.0f);
    const float d0 = v01.x - mean;
    const float d1 = v01.y - mean;
    const float d2 = v23.x - mean;
    const float d3 = v23.y - mean;
    const float d4 = v45.x - mean;
    const float d5 = v45.y - mean;
    const float d6 = v67.x - mean;
    const float d7 = v67.y - mean;
    const float rstd = rsqrtf(
        half_warp_sum(
            d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3 + d4 * d4 + d5 * d5 + d6 * d6 + d7 * d7,
            hmask
        ) * (1.0f / 128.0f) +
        kLnEps
    );
    if (hlane == 0) {
        if (mean_out != nullptr) {
            mean_out[row] = mean;
        }
        if (rstd_out != nullptr) {
            rstd_out[row] = rstd;
        }
    }
    const Bf16x8 gv = load_bf16x8(gamma + col);
    const Bf16x8 bv = load_bf16x8(beta + col);
    const float2 g01 = __bfloat1622float2(gv.v0);
    const float2 g23 = __bfloat1622float2(gv.v1);
    const float2 g45 = __bfloat1622float2(gv.v2);
    const float2 g67 = __bfloat1622float2(gv.v3);
    const float2 b01 = __bfloat1622float2(bv.v0);
    const float2 b23 = __bfloat1622float2(bv.v1);
    const float2 b45 = __bfloat1622float2(bv.v2);
    const float2 b67 = __bfloat1622float2(bv.v3);
    store_bf16x8(
        ln_out + off,
        d0 * rstd * g01.x + b01.x,
        d1 * rstd * g01.y + b01.y,
        d2 * rstd * g23.x + b23.x,
        d3 * rstd * g23.y + b23.y,
        d4 * rstd * g45.x + b45.x,
        d5 * rstd * g45.y + b45.y,
        d6 * rstd * g67.x + b67.x,
        d7 * rstd * g67.y + b67.y
    );
}

// 16 threads/row (8 BF16/lane via uint4, REG:40, 12 CTAs/SM) add+LN->FP8 kernel.
__global__ __launch_bounds__(kLnBlockThreads) void add_ln_fwd_bf16_to_fp8_d128_kernel(
    const __nv_bfloat16* __restrict__ res,
    const __nv_bfloat16* __restrict__ branch,
    const __nv_bfloat16* __restrict__ branch_bias,
    __nv_bfloat16* __restrict__ res_out,
    const __nv_bfloat16* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ beta,
    std::uint8_t* __restrict__ ln_out_fp8,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    const float* __restrict__ d_inv_scale,
    std::uint32_t* __restrict__ d_amax_cur,
    int rows
) {
    const int hw = static_cast<int>(threadIdx.x) >> 4;
    const int row = static_cast<int>(blockIdx.x) * 8 + hw;
    if (row >= rows) {
        return;
    }
    const int hlane = static_cast<int>(threadIdx.x) & 15;
    const unsigned int hmask =
        ((static_cast<int>(threadIdx.x) & 16) == 0) ? 0x0000FFFFU : 0xFFFF0000U;
    const int col = hlane * 8;
    const std::size_t off = static_cast<std::size_t>(row) * 128U + static_cast<std::size_t>(col);

    const Bf16x8 rv = load_bf16x8(res + off);
    Bf16x8 bv_in = load_bf16x8(branch + off);
    if (branch_bias != nullptr) {
        const Bf16x8 bbv = load_bf16x8(branch_bias + col);
        bv_in.v0 = __hadd2(bv_in.v0, bbv.v0);
        bv_in.v1 = __hadd2(bv_in.v1, bbv.v1);
        bv_in.v2 = __hadd2(bv_in.v2, bbv.v2);
        bv_in.v3 = __hadd2(bv_in.v3, bbv.v3);
    }
    const __nv_bfloat162 h0 = __hadd2(rv.v0, bv_in.v0);
    const __nv_bfloat162 h1 = __hadd2(rv.v1, bv_in.v1);
    const __nv_bfloat162 h2 = __hadd2(rv.v2, bv_in.v2);
    const __nv_bfloat162 h3 = __hadd2(rv.v3, bv_in.v3);
    if (res_out != nullptr) {
        store_bf16x8_raw(res_out + off, h0, h1, h2, h3);
    }

    const float2 v01 = __bfloat1622float2(h0);
    const float2 v23 = __bfloat1622float2(h1);
    const float2 v45 = __bfloat1622float2(h2);
    const float2 v67 = __bfloat1622float2(h3);
    const float mean =
        half_warp_sum(v01.x + v01.y + v23.x + v23.y + v45.x + v45.y + v67.x + v67.y, hmask) *
        (1.0f / 128.0f);
    const float d0 = v01.x - mean;
    const float d1 = v01.y - mean;
    const float d2 = v23.x - mean;
    const float d3 = v23.y - mean;
    const float d4 = v45.x - mean;
    const float d5 = v45.y - mean;
    const float d6 = v67.x - mean;
    const float d7 = v67.y - mean;
    const float rstd = rsqrtf(
        half_warp_sum(
            d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3 + d4 * d4 + d5 * d5 + d6 * d6 + d7 * d7,
            hmask
        ) * (1.0f / 128.0f) +
        kLnEps
    );
    if (hlane == 0) {
        if (mean_out != nullptr) {
            mean_out[row] = mean;
        }
        if (rstd_out != nullptr) {
            rstd_out[row] = rstd;
        }
    }
    const Bf16x8 gv = load_bf16x8(gamma + col);
    const Bf16x8 bv = load_bf16x8(beta + col);
    const float2 g01 = __bfloat1622float2(gv.v0);
    const float2 g23 = __bfloat1622float2(gv.v1);
    const float2 g45 = __bfloat1622float2(gv.v2);
    const float2 g67 = __bfloat1622float2(gv.v3);
    const float2 b01 = __bfloat1622float2(bv.v0);
    const float2 b23 = __bfloat1622float2(bv.v1);
    const float2 b45 = __bfloat1622float2(bv.v2);
    const float2 b67 = __bfloat1622float2(bv.v3);

    const float y0 = d0 * rstd * g01.x + b01.x;
    const float y1 = d1 * rstd * g01.y + b01.y;
    const float y2 = d2 * rstd * g23.x + b23.x;
    const float y3 = d3 * rstd * g23.y + b23.y;
    const float y4 = d4 * rstd * g45.x + b45.x;
    const float y5 = d5 * rstd * g45.y + b45.y;
    const float y6 = d6 * rstd * g67.x + b67.x;
    const float y7 = d7 * rstd * g67.y + b67.y;

    const float inv_scale = *d_inv_scale;
    store_fp8x8_e4m3(ln_out_fp8 + off, inv_scale, y0, y1, y2, y3, y4, y5, y6, y7);

    float lmax = fmaxf(
        fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))),
        fmaxf(fmaxf(fabsf(y4), fabsf(y5)), fmaxf(fabsf(y6), fabsf(y7)))
    );
    lmax = half_warp_max(lmax, hmask);
    if (hlane == 0 && isfinite(lmax)) {
        const std::uint32_t u = __float_as_uint(lmax);
        if (u > *d_amax_cur) {
            atomicMax(d_amax_cur, u);
        }
    }
}

__global__ __launch_bounds__(kLnBlockThreads) void add_ln_fwd_bf16_kernel(
    const __nv_bfloat16* res,
    const __nv_bfloat16* __restrict__ branch,
    const __nv_bfloat16* __restrict__ branch_bias,
    __nv_bfloat16* res_out,
    const __nv_bfloat16* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ beta,
    __nv_bfloat16* __restrict__ ln_out,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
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
    __nv_bfloat16* yo = ln_out + off;

    if (width == 128) {
        const int col = lane * 4;
        const Bf16x4 rv = load_bf16x4(rr + col);
        Bf16x4 bv_in = load_bf16x4(br + col);
        if (branch_bias != nullptr) {
            const Bf16x4 bbv = load_bf16x4(branch_bias + col);
            bv_in.lo = __hadd2(bv_in.lo, bbv.lo);
            bv_in.hi = __hadd2(bv_in.hi, bbv.hi);
        }
        const __nv_bfloat162 h01 = __hadd2(rv.lo, bv_in.lo);
        const __nv_bfloat162 h23 = __hadd2(rv.hi, bv_in.hi);
        if (ro != nullptr) {
            uint2 raw;
            raw.x = *reinterpret_cast<const unsigned int*>(&h01);
            raw.y = *reinterpret_cast<const unsigned int*>(&h23);
            *reinterpret_cast<uint2*>(ro + col) = raw;
        }
        const float2 v01 = __bfloat1622float2(h01);
        const float2 v23 = __bfloat1622float2(h23);
        const float mean = warp_sum(v01.x + v01.y + v23.x + v23.y) * (1.0f / 128.0f);
        const float d0 = v01.x - mean;
        const float d1 = v01.y - mean;
        const float d2 = v23.x - mean;
        const float d3 = v23.y - mean;
        const float rstd =
            rsqrtf(warp_sum(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3) * (1.0f / 128.0f) + kLnEps);
        if (lane == 0) {
            if (mean_out != nullptr) {
                mean_out[row] = mean;
            }
            if (rstd_out != nullptr) {
                rstd_out[row] = rstd;
            }
        }
        const Bf16x4 gv = load_bf16x4(gamma + col);
        const Bf16x4 bv = load_bf16x4(beta + col);
        const float2 g01 = __bfloat1622float2(gv.lo);
        const float2 g23 = __bfloat1622float2(gv.hi);
        const float2 b01 = __bfloat1622float2(bv.lo);
        const float2 b23 = __bfloat1622float2(bv.hi);
        store_bf16x4(
            yo + col,
            d0 * rstd * g01.x + b01.x,
            d1 * rstd * g01.y + b01.y,
            d2 * rstd * g23.x + b23.x,
            d3 * rstd * g23.y + b23.y
        );
        return;
    }

    auto load_sum = [&](int i) -> __nv_bfloat16 {
        const __nv_bfloat16 bval = (branch_bias != nullptr) ? __hadd(br[i], branch_bias[i]) : br[i];
        return __hadd(rr[i], bval);
    };

    float sum = 0.0f;
    for (int i = lane; i < width; i += 32) {
        const __nv_bfloat16 v = load_sum(i);
        if (ro != nullptr) {
            ro[i] = v;
        }
        sum += __bfloat162float(v);
    }
    const float inv_w = 1.0f / static_cast<float>(width);
    const float mean = warp_sum(sum) * inv_w;
    float var_sum = 0.0f;
    for (int i = lane; i < width; i += 32) {
        const __nv_bfloat16 v = (ro != nullptr) ? ro[i] : load_sum(i);
        const float d = __bfloat162float(v) - mean;
        var_sum += d * d;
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
    for (int i = lane; i < width; i += 32) {
        const __nv_bfloat16 v = (ro != nullptr) ? ro[i] : load_sum(i);
        const float xn = (__bfloat162float(v) - mean) * rstd;
        yo[i] = __float2bfloat16(xn * __bfloat162float(gamma[i]) + __bfloat162float(beta[i]));
    }
}

}  // namespace

void launch_ln_fwd_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* gamma,
    const __nv_bfloat16* beta,
    __nv_bfloat16* y,
    float* mean_out,
    float* rstd_out,
    int rows,
    int width,
    cudaStream_t stream
) {
    if (rows <= 0) {
        return;
    }
    if (width == 128) {
        ln_fwd_bf16_d128_kernel<<<ln_blocks_8(rows), kLnBlockThreads, 0, stream>>>(
            x,
            gamma,
            beta,
            y,
            mean_out,
            rstd_out,
            rows
        );
    } else {
        ln_fwd_bf16_generic_kernel<<<ln_blocks(rows), kLnBlockThreads, 0, stream>>>(
            x,
            gamma,
            beta,
            y,
            mean_out,
            rstd_out,
            rows,
            width
        );
    }
}

void launch_ln_fwd_bf16_to_fp8_e4m3(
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
    if (rows <= 0) {
        return;
    }
    if (width == 128) {
        ln_fwd_bf16_to_fp8_d128_kernel<<<ln_blocks_8(rows), kLnBlockThreads, 0, stream>>>(
            x,
            gamma,
            beta,
            y_fp8,
            mean_out,
            rstd_out,
            d_inv_scale,
            d_amax_cur,
            rows
        );
        return;
    }
    if ((width % 8) != 0) {
        throw std::invalid_argument("launch_ln_fwd_bf16_to_fp8_e4m3 requires width % 8 == 0");
    }
    detail::launch_ln_fwd_bf16_to_fp8_wide(
        x,
        gamma,
        beta,
        y_fp8,
        mean_out,
        rstd_out,
        d_inv_scale,
        d_amax_cur,
        rows,
        width,
        stream
    );
}

void launch_add_ln_fwd_bf16(
    const __nv_bfloat16* res,
    const __nv_bfloat16* branch,
    __nv_bfloat16* res_out,
    const __nv_bfloat16* gamma,
    const __nv_bfloat16* beta,
    __nv_bfloat16* ln_out,
    float* mean_out,
    float* rstd_out,
    int rows,
    int width,
    cudaStream_t stream,
    const __nv_bfloat16* branch_bias
) {
    if (rows <= 0) {
        return;
    }
    if (width == 128) {
        add_ln_fwd_bf16_d128_kernel<<<ln_blocks_8(rows), kLnBlockThreads, 0, stream>>>(
            res,
            branch,
            branch_bias,
            res_out,
            gamma,
            beta,
            ln_out,
            mean_out,
            rstd_out,
            rows
        );
        return;
    }
    add_ln_fwd_bf16_kernel<<<ln_blocks(rows), kLnBlockThreads, 0, stream>>>(
        res,
        branch,
        branch_bias,
        res_out,
        gamma,
        beta,
        ln_out,
        mean_out,
        rstd_out,
        rows,
        width
    );
}

void launch_add_ln_fwd_bf16_to_fp8_e4m3(
    const __nv_bfloat16* res,
    const __nv_bfloat16* branch,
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
    cudaStream_t stream,
    const __nv_bfloat16* branch_bias
) {
    if (rows <= 0) {
        return;
    }
    if (width == 128) {
        add_ln_fwd_bf16_to_fp8_d128_kernel<<<ln_blocks_8(rows), kLnBlockThreads, 0, stream>>>(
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
        return;
    }
    if ((width % 8) != 0) {
        throw std::invalid_argument("launch_add_ln_fwd_bf16_to_fp8_e4m3 requires width % 8 == 0");
    }
    detail::launch_add_ln_fwd_bf16_to_fp8_wide(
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
        width,
        stream
    );
}

}  // namespace hydra3::kernels
