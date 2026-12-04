#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "detail/ln_common.cuh"
#include "hydra3/kernels.cuh"

namespace hydra3::kernels {

using namespace detail;

namespace {

__global__ __launch_bounds__(kLnBlockThreads) void add_role_ln_fwd_bf16_d128_kernel(
    const __nv_bfloat16* __restrict__ x_proj,
    const __nv_bfloat16* __restrict__ role_table,
    const __nv_bfloat16* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ beta,
    __nv_bfloat16* __restrict__ x_pre_out,
    __nv_bfloat16* __restrict__ y_out,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    int total_rows,
    int seq_len
) {
    const int hw = static_cast<int>(threadIdx.x) >> 4;
    const int row = static_cast<int>(blockIdx.x) * 8 + hw;
    if (row >= total_rows) {
        return;
    }
    const int hlane = static_cast<int>(threadIdx.x) & 15;
    const unsigned int hmask =
        ((static_cast<int>(threadIdx.x) & 16) == 0) ? 0x0000FFFFU : 0xFFFF0000U;
    const int col = hlane * 8;
    const int s = row % seq_len;
    const __nv_bfloat16* xp = x_proj + static_cast<std::size_t>(row) * 128U + col;
    const __nv_bfloat16* rp = role_table + static_cast<std::size_t>(s) * 128U + col;

    const Bf16x8 xv = load_bf16x8(xp);
    const Bf16x8 rv = load_bf16x8(rp);
    const __nv_bfloat162 h0 = __hadd2(xv.v0, rv.v0);
    const __nv_bfloat162 h1 = __hadd2(xv.v1, rv.v1);
    const __nv_bfloat162 h2 = __hadd2(xv.v2, rv.v2);
    const __nv_bfloat162 h3 = __hadd2(xv.v3, rv.v3);
    if (x_pre_out != nullptr) {
        store_bf16x8_raw(x_pre_out + static_cast<std::size_t>(row) * 128U + col, h0, h1, h2, h3);
    }
    if (y_out == nullptr) {
        return;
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
        y_out + static_cast<std::size_t>(row) * 128U + col,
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

__global__ __launch_bounds__(kLnBlockThreads) void add_role_ln_fwd_bf16_kernel(
    const __nv_bfloat16* __restrict__ x_proj,
    const __nv_bfloat16* __restrict__ role_table,
    const __nv_bfloat16* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ beta,
    __nv_bfloat16* __restrict__ x_pre_out,
    __nv_bfloat16* __restrict__ y_out,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    int total_rows,
    int seq_len,
    int width
) {
    const int row = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    if (row >= total_rows) {
        return;
    }
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int s = row % seq_len;
    const __nv_bfloat16* xp =
        x_proj + static_cast<std::size_t>(row) * static_cast<std::size_t>(width);
    const __nv_bfloat16* rp =
        role_table + static_cast<std::size_t>(s) * static_cast<std::size_t>(width);
    __nv_bfloat16* xpre = (x_pre_out != nullptr)
        ? (x_pre_out + static_cast<std::size_t>(row) * static_cast<std::size_t>(width))
        : nullptr;
    __nv_bfloat16* yr = y_out + static_cast<std::size_t>(row) * static_cast<std::size_t>(width);

    if (width == 128) {
        const int col = lane * 4;
        const Bf16x4 xv = load_bf16x4(xp + col);
        const Bf16x4 rv = load_bf16x4(rp + col);
        const __nv_bfloat162 h01 = __hadd2(xv.lo, rv.lo);
        const __nv_bfloat162 h23 = __hadd2(xv.hi, rv.hi);
        if (xpre != nullptr) {
            uint2 raw;
            raw.x = *reinterpret_cast<const unsigned int*>(&h01);
            raw.y = *reinterpret_cast<const unsigned int*>(&h23);
            *reinterpret_cast<uint2*>(xpre + col) = raw;
        }
        if (y_out == nullptr) {
            return;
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
            yr + col,
            d0 * rstd * g01.x + b01.x,
            d1 * rstd * g01.y + b01.y,
            d2 * rstd * g23.x + b23.x,
            d3 * rstd * g23.y + b23.y
        );
        return;
    }

    float sum = 0.0f;
    for (int i = lane; i < width; i += 32) {
        const __nv_bfloat16 v = __hadd(xp[i], rp[i]);
        if (xpre != nullptr) {
            xpre[i] = v;
        }
        sum += __bfloat162float(v);
    }
    if (y_out == nullptr) {
        return;
    }
    const float inv_w = 1.0f / static_cast<float>(width);
    const float mean = warp_sum(sum) * inv_w;
    float var_sum = 0.0f;
    for (int i = lane; i < width; i += 32) {
        const float d = __bfloat162float(__hadd(xp[i], rp[i])) - mean;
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
        const float xn = (__bfloat162float(__hadd(xp[i], rp[i])) - mean) * rstd;
        yr[i] = __float2bfloat16(xn * __bfloat162float(gamma[i]) + __bfloat162float(beta[i]));
    }
}

__global__ __launch_bounds__(kLnBlockThreads) void cat2_ln_fwd_bf16_to_fp8_d128_kernel(
    const __nv_bfloat16* __restrict__ left,
    const __nv_bfloat16* __restrict__ right,
    const __nv_bfloat16* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ beta,
    std::uint8_t* __restrict__ y_fp8,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    const float* __restrict__ d_inv_scale,
    std::uint32_t* __restrict__ d_amax_cur,
    int rows
) {
    const int row = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    if (row >= rows) {
        return;
    }
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int col = lane * 4;
    const __nv_bfloat16* lr = left + static_cast<std::size_t>(row) * 128U + col;
    const __nv_bfloat16* rr = right + static_cast<std::size_t>(row) * 128U + col;
    std::uint8_t* yr = y_fp8 + static_cast<std::size_t>(row) * 256U + col;

    const Bf16x4 lv = load_bf16x4(lr);
    const Bf16x4 rv = load_bf16x4(rr);
    const float2 l01 = __bfloat1622float2(lv.lo);
    const float2 l23 = __bfloat1622float2(lv.hi);
    const float2 r01 = __bfloat1622float2(rv.lo);
    const float2 r23 = __bfloat1622float2(rv.hi);
    const float mean =
        warp_sum(l01.x + l01.y + l23.x + l23.y + r01.x + r01.y + r23.x + r23.y) * (1.0f / 256.0f);
    const float dl0 = l01.x - mean, dl1 = l01.y - mean, dl2 = l23.x - mean, dl3 = l23.y - mean;
    const float dr0 = r01.x - mean, dr1 = r01.y - mean, dr2 = r23.x - mean, dr3 = r23.y - mean;
    const float var = warp_sum(
                          dl0 * dl0 + dl1 * dl1 + dl2 * dl2 + dl3 * dl3 + dr0 * dr0 + dr1 * dr1 +
                          dr2 * dr2 + dr3 * dr3
                      ) *
        (1.0f / 256.0f);
    const float rstd = rsqrtf(var + kLnEps);
    if (lane == 0) {
        if (mean_out != nullptr) {
            mean_out[row] = mean;
        }
        if (rstd_out != nullptr) {
            rstd_out[row] = rstd;
        }
    }
    const Bf16x4 gl = load_bf16x4(gamma + col);
    const Bf16x4 bl = load_bf16x4(beta + col);
    const float2 gl01 = __bfloat1622float2(gl.lo), gl23 = __bfloat1622float2(gl.hi);
    const float2 bl01 = __bfloat1622float2(bl.lo), bl23 = __bfloat1622float2(bl.hi);
    const float yl0 = dl0 * rstd * gl01.x + bl01.x;
    const float yl1 = dl1 * rstd * gl01.y + bl01.y;
    const float yl2 = dl2 * rstd * gl23.x + bl23.x;
    const float yl3 = dl3 * rstd * gl23.y + bl23.y;

    const Bf16x4 gr = load_bf16x4(gamma + 128 + col);
    const Bf16x4 br = load_bf16x4(beta + 128 + col);
    const float2 gr01 = __bfloat1622float2(gr.lo), gr23 = __bfloat1622float2(gr.hi);
    const float2 br01 = __bfloat1622float2(br.lo), br23 = __bfloat1622float2(br.hi);
    const float yr0 = dr0 * rstd * gr01.x + br01.x;
    const float yr1 = dr1 * rstd * gr01.y + br01.y;
    const float yr2 = dr2 * rstd * gr23.x + br23.x;
    const float yr3 = dr3 * rstd * gr23.y + br23.y;

    const float inv_scale = *d_inv_scale;
    const __nv_fp8x2_e4m3 pl0(make_float2(yl0 * inv_scale, yl1 * inv_scale));
    const __nv_fp8x2_e4m3 pl1(make_float2(yl2 * inv_scale, yl3 * inv_scale));
    *reinterpret_cast<std::uint32_t*>(yr) =
        static_cast<std::uint32_t>(pl0.__x) | (static_cast<std::uint32_t>(pl1.__x) << 16U);
    const __nv_fp8x2_e4m3 pr0(make_float2(yr0 * inv_scale, yr1 * inv_scale));
    const __nv_fp8x2_e4m3 pr1(make_float2(yr2 * inv_scale, yr3 * inv_scale));
    *reinterpret_cast<std::uint32_t*>(yr + 128) =
        static_cast<std::uint32_t>(pr0.__x) | (static_cast<std::uint32_t>(pr1.__x) << 16U);

    float lmax = fmaxf(
        fmaxf(fmaxf(fabsf(yl0), fabsf(yl1)), fmaxf(fabsf(yl2), fabsf(yl3))),
        fmaxf(fmaxf(fabsf(yr0), fabsf(yr1)), fmaxf(fabsf(yr2), fabsf(yr3)))
    );
    lmax = warp_max_ln(lmax);
    if (lane == 0 && isfinite(lmax)) {
        const std::uint32_t u = __float_as_uint(lmax);
        if (u > *d_amax_cur) {
            atomicMax(d_amax_cur, u);
        }
    }
}

__global__ __launch_bounds__(kLnBlockThreads) void cat2_ln_fwd_bf16_kernel(
    const __nv_bfloat16* __restrict__ left,
    const __nv_bfloat16* __restrict__ right,
    const __nv_bfloat16* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ beta,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    int rows,
    int half_width
) {
    const int row = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    if (row >= rows) {
        return;
    }
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const __nv_bfloat16* lr =
        left + static_cast<std::size_t>(row) * static_cast<std::size_t>(half_width);
    const __nv_bfloat16* rr =
        right + static_cast<std::size_t>(row) * static_cast<std::size_t>(half_width);
    __nv_bfloat16* yr =
        y + static_cast<std::size_t>(row) * static_cast<std::size_t>(2 * half_width);

    if (half_width == 128) {
        const int col = lane * 4;
        const Bf16x4 lv = load_bf16x4(lr + col);
        const Bf16x4 rv = load_bf16x4(rr + col);
        const float2 l01 = __bfloat1622float2(lv.lo);
        const float2 l23 = __bfloat1622float2(lv.hi);
        const float2 r01 = __bfloat1622float2(rv.lo);
        const float2 r23 = __bfloat1622float2(rv.hi);
        const float mean = warp_sum(l01.x + l01.y + l23.x + l23.y + r01.x + r01.y + r23.x + r23.y) *
            (1.0f / 256.0f);
        const float dl0 = l01.x - mean, dl1 = l01.y - mean, dl2 = l23.x - mean, dl3 = l23.y - mean;
        const float dr0 = r01.x - mean, dr1 = r01.y - mean, dr2 = r23.x - mean, dr3 = r23.y - mean;
        const float var = warp_sum(
                              dl0 * dl0 + dl1 * dl1 + dl2 * dl2 + dl3 * dl3 + dr0 * dr0 +
                              dr1 * dr1 + dr2 * dr2 + dr3 * dr3
                          ) *
            (1.0f / 256.0f);
        const float rstd = rsqrtf(var + kLnEps);
        if (lane == 0) {
            if (mean_out != nullptr) {
                mean_out[row] = mean;
            }
            if (rstd_out != nullptr) {
                rstd_out[row] = rstd;
            }
        }
        const Bf16x4 gl = load_bf16x4(gamma + col);
        const Bf16x4 bl = load_bf16x4(beta + col);
        const float2 gl01 = __bfloat1622float2(gl.lo), gl23 = __bfloat1622float2(gl.hi);
        const float2 bl01 = __bfloat1622float2(bl.lo), bl23 = __bfloat1622float2(bl.hi);
        store_bf16x4(
            yr + col,
            dl0 * rstd * gl01.x + bl01.x,
            dl1 * rstd * gl01.y + bl01.y,
            dl2 * rstd * gl23.x + bl23.x,
            dl3 * rstd * gl23.y + bl23.y
        );

        const Bf16x4 gr = load_bf16x4(gamma + 128 + col);
        const Bf16x4 br_p = load_bf16x4(beta + 128 + col);
        const float2 gr01 = __bfloat1622float2(gr.lo), gr23 = __bfloat1622float2(gr.hi);
        const float2 br01 = __bfloat1622float2(br_p.lo), br23 = __bfloat1622float2(br_p.hi);
        store_bf16x4(
            yr + 128 + col,
            dr0 * rstd * gr01.x + br01.x,
            dr1 * rstd * gr01.y + br01.y,
            dr2 * rstd * gr23.x + br23.x,
            dr3 * rstd * gr23.y + br23.y
        );
        return;
    }

    float sum = 0.0f;
    for (int i = lane; i < half_width; i += 32) {
        sum += __bfloat162float(lr[i]) + __bfloat162float(rr[i]);
    }
    const float inv_w = 1.0f / static_cast<float>(2 * half_width);
    const float mean = warp_sum(sum) * inv_w;
    float var_sum = 0.0f;
    for (int i = lane; i < half_width; i += 32) {
        const float dl = __bfloat162float(lr[i]) - mean;
        const float dr = __bfloat162float(rr[i]) - mean;
        var_sum += dl * dl + dr * dr;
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
    for (int i = lane; i < half_width; i += 32) {
        const float xl = (__bfloat162float(lr[i]) - mean) * rstd;
        const float xr = (__bfloat162float(rr[i]) - mean) * rstd;
        yr[i] = __float2bfloat16(xl * __bfloat162float(gamma[i]) + __bfloat162float(beta[i]));
        yr[half_width + i] = __float2bfloat16(
            xr * __bfloat162float(gamma[half_width + i]) + __bfloat162float(beta[half_width + i])
        );
    }
}

__global__ void gather_pair_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ encoded,
    __nv_bfloat16* __restrict__ pair_out,
    int batch,
    int seq_len,
    int idx0,
    int idx1,
    int width_vec8
) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    const std::size_t row_vecs = static_cast<std::size_t>(2 * width_vec8);
    const std::size_t total = static_cast<std::size_t>(batch) * row_vecs;
    if (idx >= total) {
        return;
    }
    const int b = static_cast<int>(idx / row_vecs);
    const int col = static_cast<int>(idx - static_cast<std::size_t>(b) * row_vecs);
    const int tok = (col < width_vec8) ? idx0 : idx1;
    const int c = (col < width_vec8) ? col : (col - width_vec8);
    const auto* enc_v = reinterpret_cast<const uint4*>(encoded);
    reinterpret_cast<uint4*>(pair_out)[idx] = enc_v
        [(static_cast<std::size_t>(b) * static_cast<std::size_t>(seq_len) +
          static_cast<std::size_t>(tok)) *
             static_cast<std::size_t>(width_vec8) +
         static_cast<std::size_t>(c)];
}

__global__ __launch_bounds__(kLnBlockThreads) void gather_pair_ln_fwd_bf16_d128_kernel(
    const __nv_bfloat16* __restrict__ encoded,
    const __nv_bfloat16* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ beta,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    int batch,
    int seq_len,
    int idx0,
    int idx1
) {
    const int b = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    if (b >= batch) {
        return;
    }
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int col = lane * 4;
    const std::size_t base = static_cast<std::size_t>(b) * static_cast<std::size_t>(seq_len) * 128U;
    const Bf16x4 lv = load_bf16x4(encoded + base + static_cast<std::size_t>(idx0) * 128U + col);
    const Bf16x4 rv = load_bf16x4(encoded + base + static_cast<std::size_t>(idx1) * 128U + col);
    const float2 l01 = __bfloat1622float2(lv.lo);
    const float2 l23 = __bfloat1622float2(lv.hi);
    const float2 r01 = __bfloat1622float2(rv.lo);
    const float2 r23 = __bfloat1622float2(rv.hi);
    const float mean =
        warp_sum(l01.x + l01.y + l23.x + l23.y + r01.x + r01.y + r23.x + r23.y) * (1.0f / 256.0f);
    const float dl0 = l01.x - mean, dl1 = l01.y - mean, dl2 = l23.x - mean, dl3 = l23.y - mean;
    const float dr0 = r01.x - mean, dr1 = r01.y - mean, dr2 = r23.x - mean, dr3 = r23.y - mean;
    const float var = warp_sum(
                          dl0 * dl0 + dl1 * dl1 + dl2 * dl2 + dl3 * dl3 + dr0 * dr0 + dr1 * dr1 +
                          dr2 * dr2 + dr3 * dr3
                      ) *
        (1.0f / 256.0f);
    const float rstd = rsqrtf(var + kLnEps);
    if (lane == 0) {
        if (mean_out != nullptr) {
            mean_out[b] = mean;
        }
        if (rstd_out != nullptr) {
            rstd_out[b] = rstd;
        }
    }
    __nv_bfloat16* yr = y + static_cast<std::size_t>(b) * 256U;
    const Bf16x4 gl = load_bf16x4(gamma + col);
    const Bf16x4 bl = load_bf16x4(beta + col);
    const float2 gl01 = __bfloat1622float2(gl.lo), gl23 = __bfloat1622float2(gl.hi);
    const float2 bl01 = __bfloat1622float2(bl.lo), bl23 = __bfloat1622float2(bl.hi);
    store_bf16x4(
        yr + col,
        dl0 * rstd * gl01.x + bl01.x,
        dl1 * rstd * gl01.y + bl01.y,
        dl2 * rstd * gl23.x + bl23.x,
        dl3 * rstd * gl23.y + bl23.y
    );
    const Bf16x4 gr = load_bf16x4(gamma + 128 + col);
    const Bf16x4 br = load_bf16x4(beta + 128 + col);
    const float2 gr01 = __bfloat1622float2(gr.lo), gr23 = __bfloat1622float2(gr.hi);
    const float2 br01 = __bfloat1622float2(br.lo), br23 = __bfloat1622float2(br.hi);
    store_bf16x4(
        yr + 128 + col,
        dr0 * rstd * gr01.x + br01.x,
        dr1 * rstd * gr01.y + br01.y,
        dr2 * rstd * gr23.x + br23.x,
        dr3 * rstd * gr23.y + br23.y
    );
}

__global__ __launch_bounds__(kLnBlockThreads) void gather_pair_ln_fwd_bf16_kernel(
    const __nv_bfloat16* __restrict__ encoded,
    const __nv_bfloat16* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ beta,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    int batch,
    int seq_len,
    int idx0,
    int idx1,
    int width
) {
    const int b = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    if (b >= batch) {
        return;
    }
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const std::size_t base = static_cast<std::size_t>(b) * static_cast<std::size_t>(seq_len) *
        static_cast<std::size_t>(width);
    const __nv_bfloat16* lr =
        encoded + base + static_cast<std::size_t>(idx0) * static_cast<std::size_t>(width);
    const __nv_bfloat16* rr =
        encoded + base + static_cast<std::size_t>(idx1) * static_cast<std::size_t>(width);
    __nv_bfloat16* yr = y + static_cast<std::size_t>(b) * static_cast<std::size_t>(2 * width);

    float sum = 0.0f;
    for (int i = lane; i < width; i += 32) {
        sum += __bfloat162float(lr[i]) + __bfloat162float(rr[i]);
    }
    const float inv_w = 1.0f / static_cast<float>(2 * width);
    const float mean = warp_sum(sum) * inv_w;
    float var_sum = 0.0f;
    for (int i = lane; i < width; i += 32) {
        const float dl = __bfloat162float(lr[i]) - mean;
        const float dr = __bfloat162float(rr[i]) - mean;
        var_sum += dl * dl + dr * dr;
    }
    const float rstd = rsqrtf(warp_sum(var_sum) * inv_w + kLnEps);
    if (lane == 0) {
        if (mean_out != nullptr) {
            mean_out[b] = mean;
        }
        if (rstd_out != nullptr) {
            rstd_out[b] = rstd;
        }
    }
    for (int i = lane; i < width; i += 32) {
        const float xl = (__bfloat162float(lr[i]) - mean) * rstd;
        const float xr = (__bfloat162float(rr[i]) - mean) * rstd;
        yr[i] = __float2bfloat16(xl * __bfloat162float(gamma[i]) + __bfloat162float(beta[i]));
        yr[width + i] = __float2bfloat16(
            xr * __bfloat162float(gamma[width + i]) + __bfloat162float(beta[width + i])
        );
    }
}

}  // namespace

void launch_add_role_ln_fwd_bf16(
    const __nv_bfloat16* x_proj,
    const __nv_bfloat16* role_table,
    const __nv_bfloat16* gamma,
    const __nv_bfloat16* beta,
    __nv_bfloat16* x_pre_out,
    __nv_bfloat16* y_out,
    float* mean_out,
    float* rstd_out,
    int batch,
    int seq_len,
    int width,
    cudaStream_t stream
) {
    const int total = batch * seq_len;
    if (total <= 0) {
        return;
    }
    if (width == 128) {
        add_role_ln_fwd_bf16_d128_kernel<<<ln_blocks_8(total), kLnBlockThreads, 0, stream>>>(
            x_proj,
            role_table,
            gamma,
            beta,
            x_pre_out,
            y_out,
            mean_out,
            rstd_out,
            total,
            seq_len
        );
        return;
    }
    add_role_ln_fwd_bf16_kernel<<<ln_blocks(total), kLnBlockThreads, 0, stream>>>(
        x_proj,
        role_table,
        gamma,
        beta,
        x_pre_out,
        y_out,
        mean_out,
        rstd_out,
        total,
        seq_len,
        width
    );
}

void launch_cat2_ln_fwd_bf16(
    const __nv_bfloat16* left,
    const __nv_bfloat16* right,
    const __nv_bfloat16* gamma,
    const __nv_bfloat16* beta,
    __nv_bfloat16* y,
    float* mean_out,
    float* rstd_out,
    int rows,
    int half_width,
    cudaStream_t stream
) {
    if (rows <= 0) {
        return;
    }
    cat2_ln_fwd_bf16_kernel<<<ln_blocks(rows), kLnBlockThreads, 0, stream>>>(
        left,
        right,
        gamma,
        beta,
        y,
        mean_out,
        rstd_out,
        rows,
        half_width
    );
}

void launch_cat2_ln_fwd_bf16_to_fp8_e4m3(
    const __nv_bfloat16* left,
    const __nv_bfloat16* right,
    const __nv_bfloat16* gamma,
    const __nv_bfloat16* beta,
    std::uint8_t* y_fp8,
    float* mean_out,
    float* rstd_out,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    int rows,
    int half_width,
    cudaStream_t stream
) {
    if (rows <= 0 || half_width != 128) {
        return;
    }
    cat2_ln_fwd_bf16_to_fp8_d128_kernel<<<ln_blocks(rows), kLnBlockThreads, 0, stream>>>(
        left,
        right,
        gamma,
        beta,
        y_fp8,
        mean_out,
        rstd_out,
        d_inv_scale,
        d_amax_cur,
        rows
    );
}

void launch_gather_pair_bf16(
    const __nv_bfloat16* encoded,
    __nv_bfloat16* pair_out,
    int batch,
    int seq_len,
    int idx0,
    int idx1,
    int width,
    cudaStream_t stream
) {
    if (batch <= 0 || width <= 0) {
        return;
    }
    constexpr unsigned int kThreads = 256U;
    if ((width & 7) == 0) {
        const int w8 = width / 8;
        const std::size_t total =
            static_cast<std::size_t>(batch) * static_cast<std::size_t>(2 * w8);
        gather_pair_bf16_vec8_kernel<<<
            static_cast<unsigned int>((total + kThreads - 1U) / kThreads),
            kThreads,
            0,
            stream>>>(encoded, pair_out, batch, seq_len, idx0, idx1, w8);
        return;
    }
    const std::size_t total = static_cast<std::size_t>(batch) * static_cast<std::size_t>(2 * width);
    gather_pair_kernel<<<
        static_cast<unsigned int>((total + kThreads - 1U) / kThreads),
        kThreads,
        0,
        stream>>>(encoded, pair_out, batch, seq_len, idx0, idx1, width);
}

void launch_gather_pair_ln_fwd_bf16(
    const __nv_bfloat16* encoded,
    const __nv_bfloat16* gamma,
    const __nv_bfloat16* beta,
    __nv_bfloat16* y,
    float* mean_out,
    float* rstd_out,
    int batch,
    int seq_len,
    int idx0,
    int idx1,
    int width,
    cudaStream_t stream
) {
    if (batch <= 0) {
        return;
    }
    if (width == 128) {
        gather_pair_ln_fwd_bf16_d128_kernel<<<ln_blocks(batch), kLnBlockThreads, 0, stream>>>(
            encoded,
            gamma,
            beta,
            y,
            mean_out,
            rstd_out,
            batch,
            seq_len,
            idx0,
            idx1
        );
        return;
    }
    gather_pair_ln_fwd_bf16_kernel<<<ln_blocks(batch), kLnBlockThreads, 0, stream>>>(
        encoded,
        gamma,
        beta,
        y,
        mean_out,
        rstd_out,
        batch,
        seq_len,
        idx0,
        idx1,
        width
    );
}

}  // namespace hydra3::kernels
