#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "hydra3/kernels.cuh"

namespace hydra3::kernels {

namespace {

constexpr float kLnEps = 1e-5f;
constexpr unsigned int kFullMask = 0xFFFFFFFFU;
constexpr int kLnBlockThreads = 128;  // 4 warps = 4 rows per CTA

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

struct Bf16x4 {
    __nv_bfloat162 lo;
    __nv_bfloat162 hi;
};

__device__ __forceinline__ Bf16x4 load_bf16x4(const __nv_bfloat16* ptr) {
    const uint2 raw = *reinterpret_cast<const uint2*>(ptr);
    Bf16x4 out;
    out.lo = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
    out.hi = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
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

// Fast specialization for D = 128 that reads once with uint2 vectors, moving four
// contiguous BF16 values per lane.
__global__ __launch_bounds__(kLnBlockThreads) void ln_fwd_bf16_d128_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ beta,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    int rows
) {
    const int row = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    if (row >= rows) {
        return;
    }
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int col = lane * 4;
    const __nv_bfloat16* xr = x + static_cast<std::size_t>(row) * 128U + col;
    __nv_bfloat16* yr = y + static_cast<std::size_t>(row) * 128U + col;

    const Bf16x4 xv = load_bf16x4(xr);
    const float2 x01 = __bfloat1622float2(xv.lo);
    const float2 x23 = __bfloat1622float2(xv.hi);

    const float mean = warp_sum(x01.x + x01.y + x23.x + x23.y) * (1.0f / 128.0f);
    const float d0 = x01.x - mean;
    const float d1 = x01.y - mean;
    const float d2 = x23.x - mean;
    const float d3 = x23.y - mean;
    const float var = warp_sum(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3) * (1.0f / 128.0f);
    const float rstd = rsqrtf(var + kLnEps);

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
        yr,
        d0 * rstd * g01.x + b01.x,
        d1 * rstd * g01.y + b01.y,
        d2 * rstd * g23.x + b23.x,
        d3 * rstd * g23.y + b23.y
    );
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

__global__ __launch_bounds__(kLnBlockThreads) void add_ln_fwd_bf16_kernel(
    const __nv_bfloat16* __restrict__ res,
    const __nv_bfloat16* __restrict__ branch,
    const __nv_bfloat16* __restrict__ branch_bias,
    __nv_bfloat16* __restrict__ res_out,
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
    __nv_bfloat16* ro = res_out + off;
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
        {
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

    float sum = 0.0f;
    for (int i = lane; i < width; i += 32) {
        const __nv_bfloat16 bval = (branch_bias != nullptr) ? __hadd(br[i], branch_bias[i]) : br[i];
        const __nv_bfloat16 v = __hadd(rr[i], bval);
        ro[i] = v;
        sum += __bfloat162float(v);
    }
    const float inv_w = 1.0f / static_cast<float>(width);
    const float mean = warp_sum(sum) * inv_w;
    float var_sum = 0.0f;
    for (int i = lane; i < width; i += 32) {
        const float d = __bfloat162float(ro[i]) - mean;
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
        const float xn = (__bfloat162float(ro[i]) - mean) * rstd;
        yo[i] = __float2bfloat16(xn * __bfloat162float(gamma[i]) + __bfloat162float(beta[i]));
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

// Exact FP32 kernels, used for parity checks and finite-difference gradient checks.

__global__ __launch_bounds__(kLnBlockThreads) void ln_fwd_fp32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ y,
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
    const float* xr = x + static_cast<std::size_t>(row) * static_cast<std::size_t>(width);
    float* yr = y + static_cast<std::size_t>(row) * static_cast<std::size_t>(width);
    float sum = 0.0f;
    for (int i = lane; i < width; i += 32) {
        sum += xr[i];
    }
    const float inv_w = 1.0f / static_cast<float>(width);
    const float mean = warp_sum(sum) * inv_w;
    float var_sum = 0.0f;
    for (int i = lane; i < width; i += 32) {
        const float d = xr[i] - mean;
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
        yr[i] = (xr[i] - mean) * rstd * gamma[i] + beta[i];
    }
}

__global__ __launch_bounds__(kLnBlockThreads) void add_role_ln_fwd_fp32_kernel(
    const float* __restrict__ x_proj,
    const float* __restrict__ role_table,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ x_pre_out,
    float* __restrict__ y_out,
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
    const float* xp = x_proj + static_cast<std::size_t>(row) * static_cast<std::size_t>(width);
    const float* rp = role_table + static_cast<std::size_t>(s) * static_cast<std::size_t>(width);
    float* xpre = (x_pre_out != nullptr)
        ? (x_pre_out + static_cast<std::size_t>(row) * static_cast<std::size_t>(width))
        : nullptr;
    float* yr = y_out + static_cast<std::size_t>(row) * static_cast<std::size_t>(width);
    float sum = 0.0f;
    for (int i = lane; i < width; i += 32) {
        const float v = xp[i] + rp[i];
        if (xpre != nullptr) {
            xpre[i] = v;
        }
        sum += v;
    }
    const float inv_w = 1.0f / static_cast<float>(width);
    const float mean = warp_sum(sum) * inv_w;
    float var_sum = 0.0f;
    for (int i = lane; i < width; i += 32) {
        const float d = (xp[i] + rp[i]) - mean;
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
        yr[i] = ((xp[i] + rp[i]) - mean) * rstd * gamma[i] + beta[i];
    }
}

__global__ __launch_bounds__(kLnBlockThreads) void add_ln_fwd_fp32_kernel(
    const float* __restrict__ res,
    const float* __restrict__ branch,
    float* __restrict__ res_out,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ ln_out,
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
    const float* rr = res + off;
    const float* br = branch + off;
    float* ro = res_out + off;
    float* yo = ln_out + off;
    float sum = 0.0f;
    for (int i = lane; i < width; i += 32) {
        const float v = rr[i] + br[i];
        ro[i] = v;
        sum += v;
    }
    const float inv_w = 1.0f / static_cast<float>(width);
    const float mean = warp_sum(sum) * inv_w;
    float var_sum = 0.0f;
    for (int i = lane; i < width; i += 32) {
        const float d = ro[i] - mean;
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
        yo[i] = (ro[i] - mean) * rstd * gamma[i] + beta[i];
    }
}

__global__ __launch_bounds__(kLnBlockThreads) void cat2_ln_fwd_fp32_kernel(
    const float* __restrict__ left,
    const float* __restrict__ right,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ y,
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
    const float* lr = left + static_cast<std::size_t>(row) * static_cast<std::size_t>(half_width);
    const float* rr = right + static_cast<std::size_t>(row) * static_cast<std::size_t>(half_width);
    float* yr = y + static_cast<std::size_t>(row) * static_cast<std::size_t>(2 * half_width);
    float sum = 0.0f;
    for (int i = lane; i < half_width; i += 32) {
        sum += lr[i] + rr[i];
    }
    const float inv_w = 1.0f / static_cast<float>(2 * half_width);
    const float mean = warp_sum(sum) * inv_w;
    float var_sum = 0.0f;
    for (int i = lane; i < half_width; i += 32) {
        const float dl = lr[i] - mean;
        const float dr = rr[i] - mean;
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
        yr[i] = (lr[i] - mean) * rstd * gamma[i] + beta[i];
        yr[half_width + i] = (rr[i] - mean) * rstd * gamma[half_width + i] + beta[half_width + i];
    }
}

__global__ __launch_bounds__(kLnBlockThreads) void gather_pair_ln_fwd_fp32_kernel(
    const float* __restrict__ encoded,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ y,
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
    const float* lr =
        encoded + base + static_cast<std::size_t>(idx0) * static_cast<std::size_t>(width);
    const float* rr =
        encoded + base + static_cast<std::size_t>(idx1) * static_cast<std::size_t>(width);
    float* yr = y + static_cast<std::size_t>(b) * static_cast<std::size_t>(2 * width);
    float sum = 0.0f;
    for (int i = lane; i < width; i += 32) {
        sum += lr[i] + rr[i];
    }
    const float inv_w = 1.0f / static_cast<float>(2 * width);
    const float mean = warp_sum(sum) * inv_w;
    float var_sum = 0.0f;
    for (int i = lane; i < width; i += 32) {
        const float dl = lr[i] - mean;
        const float dr = rr[i] - mean;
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
        yr[i] = (lr[i] - mean) * rstd * gamma[i] + beta[i];
        yr[width + i] = (rr[i] - mean) * rstd * gamma[width + i] + beta[width + i];
    }
}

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

__global__ __launch_bounds__(kLnBlockThreads) void dot1_bias_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ bias,
    float* __restrict__ out_f32,
    int rows,
    int width
) {
    const int row = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    if (row >= rows) {
        return;
    }
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const __nv_bfloat16* xr = x + static_cast<std::size_t>(row) * static_cast<std::size_t>(width);
    float acc = 0.0f;
    for (int i = lane; i < width; i += 32) {
        acc += __bfloat162float(xr[i]) * __bfloat162float(w[i]);
    }
    const float sum = warp_sum(acc);
    if (lane == 0) {
        out_f32[row] = sum + __bfloat162float(bias[0]);
    }
}

__global__ __launch_bounds__(kLnBlockThreads) void dot1_bias_fp32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ out_f32,
    int rows,
    int width
) {
    const int row = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    if (row >= rows) {
        return;
    }
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const float* xr = x + static_cast<std::size_t>(row) * static_cast<std::size_t>(width);
    float acc = 0.0f;
    for (int i = lane; i < width; i += 32) {
        acc += xr[i] * w[i];
    }
    const float sum = warp_sum(acc);
    if (lane == 0) {
        out_f32[row] = sum + bias[0];
    }
}

// Backward kernels with block-wide reductions and no stack spill.

__device__ __forceinline__ float exact_dgelu_f32(float z) {
    constexpr float kInvSqrt2 = 0.7071067811865475244f;
    constexpr float kInvSqrt2Pi = 0.39894228040143267794f;
    return 0.5f * (1.0f + erff(z * kInvSqrt2)) + z * kInvSqrt2Pi * expf(-0.5f * z * z);
}

// Recompute LayerNorm in BF16 from the saved mean and rstd, without a reduction.
// Each thread moves 16 bytes as a uint4, which is eight BF16 values.
__global__ __launch_bounds__(256) void ln_apply_stats_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ beta,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    __nv_bfloat16* __restrict__ y,
    int rows,
    int width_vec8
) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    const std::size_t total = static_cast<std::size_t>(rows) * static_cast<std::size_t>(width_vec8);
    if (idx >= total) {
        return;
    }
    const int row = static_cast<int>(idx / static_cast<std::size_t>(width_vec8));
    const int c8 = static_cast<int>(
        idx - static_cast<std::size_t>(row) * static_cast<std::size_t>(width_vec8)
    );
    const float m = mean[row];
    const float rs = rstd[row];

    const uint4 xv = reinterpret_cast<const uint4*>(x)[idx];
    const uint4 gv = reinterpret_cast<const uint4*>(gamma)[c8];
    const uint4 bv = reinterpret_cast<const uint4*>(beta)[c8];

    auto norm2 = [m, rs](unsigned int xu, unsigned int gu, unsigned int bu) -> unsigned int {
        const float2 fx = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu));
        const float2 fg = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gu));
        const float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bu));
        const __nv_bfloat162 r =
            __floats2bfloat162_rn((fx.x - m) * rs * fg.x + fb.x, (fx.y - m) * rs * fg.y + fb.y);
        return *reinterpret_cast<const unsigned int*>(&r);
    };

    reinterpret_cast<uint4*>(y)[idx] = make_uint4(
        norm2(xv.x, gv.x, bv.x),
        norm2(xv.y, gv.y, bv.y),
        norm2(xv.z, gv.z, bv.z),
        norm2(xv.w, gv.w, bv.w)
    );
}

// Four warps handle eight rows each, so one CTA covers 32 rows and needs a single
// atomic add per column. That is 15 times faster than reducing one row at a time.
// When enabled, it also accumulates the column sums of dx_final into
// dx_bias_grad_f32 without reading DRAM again.
template <bool kAddDx, bool kAccDxBias>
__global__ __launch_bounds__(128) void ln_bwd_bf16_d128_kernel(
    const __nv_bfloat16* __restrict__ dy,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gamma,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    __nv_bfloat16* __restrict__ dx,
    float* __restrict__ dgamma_f32,
    float* __restrict__ dbeta_f32,
    float* __restrict__ dx_bias_grad_f32,
    int rows
) {
    constexpr int kRowsPerWarp = 16;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row_start = static_cast<int>(blockIdx.x) * (4 * kRowsPerWarp) + warp * kRowsPerWarp;
    const int col = lane * 4;

    const Bf16x4 gv = load_bf16x4(gamma + col);
    const float2 g01 = __bfloat1622float2(gv.lo);
    const float2 g23 = __bfloat1622float2(gv.hi);

    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
    float ab0 = 0.0f, ab1 = 0.0f, ab2 = 0.0f, ab3 = 0.0f;
    float adx0 = 0.0f, adx1 = 0.0f, adx2 = 0.0f, adx3 = 0.0f;

    for (int r_off = 0; r_off < kRowsPerWarp; ++r_off) {
        const int row = row_start + r_off;
        if (row >= rows) {
            break;
        }
        const std::size_t off =
            static_cast<std::size_t>(row) * 128U + static_cast<std::size_t>(col);
        const Bf16x4 xv = load_bf16x4(x + off);
        const Bf16x4 dyv = load_bf16x4(dy + off);
        const float2 x01 = __bfloat1622float2(xv.lo);
        const float2 x23 = __bfloat1622float2(xv.hi);
        const float2 y01 = __bfloat1622float2(dyv.lo);
        const float2 y23 = __bfloat1622float2(dyv.hi);

        const float m = mean[row];
        const float rs = rstd[row];
        const float xh0 = (x01.x - m) * rs;
        const float xh1 = (x01.y - m) * rs;
        const float xh2 = (x23.x - m) * rs;
        const float xh3 = (x23.y - m) * rs;

        ag0 += y01.x * xh0;
        ag1 += y01.y * xh1;
        ag2 += y23.x * xh2;
        ag3 += y23.y * xh3;
        ab0 += y01.x;
        ab1 += y01.y;
        ab2 += y23.x;
        ab3 += y23.y;

        const float dg0 = y01.x * g01.x;
        const float dg1 = y01.y * g01.y;
        const float dg2 = y23.x * g23.x;
        const float dg3 = y23.y * g23.y;
        const float s1 = warp_sum(dg0 + dg1 + dg2 + dg3) * (1.0f / 128.0f);
        const float s2 = warp_sum(dg0 * xh0 + dg1 * xh1 + dg2 * xh2 + dg3 * xh3) * (1.0f / 128.0f);

        float dx0 = rs * (dg0 - s1 - xh0 * s2);
        float dx1 = rs * (dg1 - s1 - xh1 * s2);
        float dx2 = rs * (dg2 - s1 - xh2 * s2);
        float dx3 = rs * (dg3 - s1 - xh3 * s2);
        if constexpr (kAddDx) {
            const Bf16x4 prev = load_bf16x4(dx + off);
            const float2 p01 = __bfloat1622float2(prev.lo);
            const float2 p23 = __bfloat1622float2(prev.hi);
            dx0 += p01.x;
            dx1 += p01.y;
            dx2 += p23.x;
            dx3 += p23.y;
        }
        store_bf16x4(dx + off, dx0, dx1, dx2, dx3);
        if constexpr (kAccDxBias) {
            adx0 += dx0;
            adx1 += dx1;
            adx2 += dx2;
            adx3 += dx3;
        }
    }

    __shared__ float sg[4][128];
    __shared__ float sb[4][128];
    __shared__ float sadx[kAccDxBias ? 4 : 1][kAccDxBias ? 128 : 1];
    sg[warp][col + 0] = ag0;
    sg[warp][col + 1] = ag1;
    sg[warp][col + 2] = ag2;
    sg[warp][col + 3] = ag3;
    sb[warp][col + 0] = ab0;
    sb[warp][col + 1] = ab1;
    sb[warp][col + 2] = ab2;
    sb[warp][col + 3] = ab3;
    if constexpr (kAccDxBias) {
        sadx[warp][col + 0] = adx0;
        sadx[warp][col + 1] = adx1;
        sadx[warp][col + 2] = adx2;
        sadx[warp][col + 3] = adx3;
    }
    __syncthreads();

    const int tid = static_cast<int>(threadIdx.x);
    atomicAdd(&dgamma_f32[tid], sg[0][tid] + sg[1][tid] + sg[2][tid] + sg[3][tid]);
    atomicAdd(&dbeta_f32[tid], sb[0][tid] + sb[1][tid] + sb[2][tid] + sb[3][tid]);
    if constexpr (kAccDxBias) {
        atomicAdd(
            &dx_bias_grad_f32[tid],
            sadx[0][tid] + sadx[1][tid] + sadx[2][tid] + sadx[3][tid]
        );
    }
}

template <typename T, bool kAddDx>
__global__ __launch_bounds__(128) void ln_bwd_generic_kernel(
    const T* __restrict__ dy,
    const T* __restrict__ x,
    const T* __restrict__ gamma,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    T* __restrict__ dx,
    float* __restrict__ dgamma_f32,
    float* __restrict__ dbeta_f32,
    int rows,
    int width
) {
    constexpr int kRowsPerWarp = 8;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row_start = static_cast<int>(blockIdx.x) * (4 * kRowsPerWarp) + warp * kRowsPerWarp;
    const float inv_w = 1.0f / static_cast<float>(width);

    auto load_f = [](T v) -> float {
        if constexpr (std::is_same_v<T, __nv_bfloat16>) {
            return __bfloat162float(v);
        } else {
            return v;
        }
    };
    auto store_t = [](float v) -> T {
        if constexpr (std::is_same_v<T, __nv_bfloat16>) {
            return __float2bfloat16(v);
        } else {
            return v;
        }
    };

    // The shared-memory block reduction supports widths up to 512.
    __shared__ float sg[4][512];
    __shared__ float sb[4][512];
    for (int i = lane; i < width; i += 32) {
        sg[warp][i] = 0.0f;
        sb[warp][i] = 0.0f;
    }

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
        for (int i = lane; i < width; i += 32) {
            const float xh = (load_f(x[off + i]) - m) * rs;
            const float yv = load_f(dy[off + i]);
            const float dyg = yv * load_f(gamma[i]);
            s1 += dyg;
            s2 += dyg * xh;
            sg[warp][i] += yv * xh;
            sb[warp][i] += yv;
        }
        s1 = warp_sum(s1) * inv_w;
        s2 = warp_sum(s2) * inv_w;
        for (int i = lane; i < width; i += 32) {
            const float xh = (load_f(x[off + i]) - m) * rs;
            const float dyg = load_f(dy[off + i]) * load_f(gamma[i]);
            float v = rs * (dyg - s1 - xh * s2);
            if constexpr (kAddDx) {
                v += load_f(dx[off + i]);
            }
            dx[off + i] = store_t(v);
        }
    }
    __syncthreads();
    for (int i = static_cast<int>(threadIdx.x); i < width; i += static_cast<int>(blockDim.x)) {
        atomicAdd(&dgamma_f32[i], sg[0][i] + sg[1][i] + sg[2][i] + sg[3][i]);
        atomicAdd(&dbeta_f32[i], sb[0][i] + sb[1][i] + sb[2][i] + sb[3][i]);
    }
}

template <typename T>
__global__ __launch_bounds__(128) void cat2_ln_bwd_kernel(
    const T* __restrict__ dy,
    const T* __restrict__ left,
    const T* __restrict__ right,
    const T* __restrict__ gamma,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    T* __restrict__ d_left,
    T* __restrict__ d_right,
    float* __restrict__ dgamma_f32,
    float* __restrict__ dbeta_f32,
    int rows,
    int half_width
) {
    constexpr int kRowsPerWarp = 8;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row_start = static_cast<int>(blockIdx.x) * (4 * kRowsPerWarp) + warp * kRowsPerWarp;
    const int full_w = 2 * half_width;
    const float inv_w = 1.0f / static_cast<float>(full_w);

    auto load_f = [](T v) -> float {
        if constexpr (std::is_same_v<T, __nv_bfloat16>) {
            return __bfloat162float(v);
        } else {
            return v;
        }
    };
    auto store_t = [](float v) -> T {
        if constexpr (std::is_same_v<T, __nv_bfloat16>) {
            return __float2bfloat16(v);
        } else {
            return v;
        }
    };

    __shared__ float sg[4][512];
    __shared__ float sb[4][512];
    for (int i = lane; i < full_w; i += 32) {
        sg[warp][i] = 0.0f;
        sb[warp][i] = 0.0f;
    }

    for (int r_off = 0; r_off < kRowsPerWarp; ++r_off) {
        const int row = row_start + r_off;
        if (row >= rows) {
            break;
        }
        const std::size_t hoff =
            static_cast<std::size_t>(row) * static_cast<std::size_t>(half_width);
        const std::size_t foff = static_cast<std::size_t>(row) * static_cast<std::size_t>(full_w);
        const float m = mean[row];
        const float rs = rstd[row];
        float s1 = 0.0f;
        float s2 = 0.0f;
        for (int i = lane; i < half_width; i += 32) {
            const float xhl = (load_f(left[hoff + i]) - m) * rs;
            const float xhr = (load_f(right[hoff + i]) - m) * rs;
            const float yl = load_f(dy[foff + i]);
            const float yr = load_f(dy[foff + half_width + i]);
            const float dgl = yl * load_f(gamma[i]);
            const float dgr = yr * load_f(gamma[half_width + i]);
            s1 += dgl + dgr;
            s2 += dgl * xhl + dgr * xhr;
            sg[warp][i] += yl * xhl;
            sb[warp][i] += yl;
            sg[warp][half_width + i] += yr * xhr;
            sb[warp][half_width + i] += yr;
        }
        s1 = warp_sum(s1) * inv_w;
        s2 = warp_sum(s2) * inv_w;
        for (int i = lane; i < half_width; i += 32) {
            const float xhl = (load_f(left[hoff + i]) - m) * rs;
            const float xhr = (load_f(right[hoff + i]) - m) * rs;
            const float dgl = load_f(dy[foff + i]) * load_f(gamma[i]);
            const float dgr = load_f(dy[foff + half_width + i]) * load_f(gamma[half_width + i]);
            d_left[hoff + i] = store_t(rs * (dgl - s1 - xhl * s2));
            d_right[hoff + i] = store_t(rs * (dgr - s1 - xhr * s2));
        }
    }
    __syncthreads();
    for (int i = static_cast<int>(threadIdx.x); i < full_w; i += static_cast<int>(blockDim.x)) {
        atomicAdd(&dgamma_f32[i], sg[0][i] + sg[1][i] + sg[2][i] + sg[3][i]);
        atomicAdd(&dbeta_f32[i], sb[0][i] + sb[1][i] + sb[2][i] + sb[3][i]);
    }
}

template <typename T, bool kAddOut>
__global__ __launch_bounds__(128) void gather_pair_ln_bwd_kernel(
    const T* __restrict__ dy,
    const T* encoded,
    const T* __restrict__ gamma,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    T* d_encoded,
    float* __restrict__ dgamma_f32,
    float* __restrict__ dbeta_f32,
    int batch,
    int seq_len,
    int idx0,
    int idx1,
    int width
) {
    constexpr int kRowsPerWarp = 8;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row_start = static_cast<int>(blockIdx.x) * (4 * kRowsPerWarp) + warp * kRowsPerWarp;
    const int full_w = 2 * width;
    const float inv_w = 1.0f / static_cast<float>(full_w);

    auto load_f = [](T v) -> float {
        if constexpr (std::is_same_v<T, __nv_bfloat16>) {
            return __bfloat162float(v);
        } else {
            return v;
        }
    };
    auto store_t = [](float v) -> T {
        if constexpr (std::is_same_v<T, __nv_bfloat16>) {
            return __float2bfloat16(v);
        } else {
            return v;
        }
    };

    __shared__ float sg[4][512];
    __shared__ float sb[4][512];
    for (int i = lane; i < full_w; i += 32) {
        sg[warp][i] = 0.0f;
        sb[warp][i] = 0.0f;
    }

    for (int r_off = 0; r_off < kRowsPerWarp; ++r_off) {
        const int b = row_start + r_off;
        if (b >= batch) {
            break;
        }
        const std::size_t base = static_cast<std::size_t>(b) * static_cast<std::size_t>(seq_len) *
            static_cast<std::size_t>(width);
        const std::size_t off0 =
            base + static_cast<std::size_t>(idx0) * static_cast<std::size_t>(width);
        const std::size_t off1 =
            base + static_cast<std::size_t>(idx1) * static_cast<std::size_t>(width);
        const std::size_t foff = static_cast<std::size_t>(b) * static_cast<std::size_t>(full_w);
        const float m = mean[b];
        const float rs = rstd[b];
        float s1 = 0.0f;
        float s2 = 0.0f;
        for (int i = lane; i < width; i += 32) {
            const float xh0 = (load_f(encoded[off0 + i]) - m) * rs;
            const float xh1 = (load_f(encoded[off1 + i]) - m) * rs;
            const float y0 = load_f(dy[foff + i]);
            const float y1 = load_f(dy[foff + width + i]);
            const float dg0 = y0 * load_f(gamma[i]);
            const float dg1 = y1 * load_f(gamma[width + i]);
            s1 += dg0 + dg1;
            s2 += dg0 * xh0 + dg1 * xh1;
            sg[warp][i] += y0 * xh0;
            sb[warp][i] += y0;
            sg[warp][width + i] += y1 * xh1;
            sb[warp][width + i] += y1;
        }
        s1 = warp_sum(s1) * inv_w;
        s2 = warp_sum(s2) * inv_w;
        for (int i = lane; i < width; i += 32) {
            const float xh0 = (load_f(encoded[off0 + i]) - m) * rs;
            const float xh1 = (load_f(encoded[off1 + i]) - m) * rs;
            const float dg0 = load_f(dy[foff + i]) * load_f(gamma[i]);
            const float dg1 = load_f(dy[foff + width + i]) * load_f(gamma[width + i]);
            float v0 = rs * (dg0 - s1 - xh0 * s2);
            float v1 = rs * (dg1 - s1 - xh1 * s2);
            if constexpr (kAddOut) {
                v0 += load_f(d_encoded[off0 + i]);
                v1 += load_f(d_encoded[off1 + i]);
            }
            d_encoded[off0 + i] = store_t(v0);
            d_encoded[off1 + i] = store_t(v1);
        }
    }
    __syncthreads();
    for (int i = static_cast<int>(threadIdx.x); i < full_w; i += static_cast<int>(blockDim.x)) {
        atomicAdd(&dgamma_f32[i], sg[0][i] + sg[1][i] + sg[2][i] + sg[3][i]);
        atomicAdd(&dbeta_f32[i], sb[0][i] + sb[1][i] + sb[2][i] + sb[3][i]);
    }
}

// Reduce d_x_pre[B, 39, D] over the batch into the suit [3, D], rank [9, D],
// honor [7, D], seat [4, D], and match [D] gradients. The grid has 39 blocks and
// each block has D threads.
template <typename T>
__global__ __launch_bounds__(256) void role_table_bwd_kernel(
    const T* __restrict__ d_x_pre,
    float* __restrict__ d_suit,
    float* __restrict__ d_rank,
    float* __restrict__ d_honor,
    float* __restrict__ d_seat,
    float* __restrict__ d_match,
    int batch,
    int width
) {
    const int tok = static_cast<int>(blockIdx.x);
    const int col = static_cast<int>(threadIdx.x);
    if (tok >= 39 || col >= width) {
        return;
    }
    float acc = 0.0f;
    for (int b = 0; b < batch; ++b) {
        const std::size_t idx =
            (static_cast<std::size_t>(b) * 39U + static_cast<std::size_t>(tok)) *
                static_cast<std::size_t>(width) +
            static_cast<std::size_t>(col);
        if constexpr (std::is_same_v<T, __nv_bfloat16>) {
            acc += __bfloat162float(d_x_pre[idx]);
        } else {
            acc += d_x_pre[idx];
        }
    }
    if (tok < 27) {
        const int s = tok / 9;
        const int r = tok - s * 9;
        atomicAdd(&d_suit[s * width + col], acc);
        atomicAdd(&d_rank[r * width + col], acc);
    } else if (tok < 34) {
        atomicAdd(&d_honor[(tok - 27) * width + col], acc);
    } else if (tok < 38) {
        atomicAdd(&d_seat[(tok - 34) * width + col], acc);
    } else {
        atomicAdd(&d_match[col], acc);
    }
}

__device__ __forceinline__ float fast_dgelu_bf16_f32(float x) {
    // Derivative of cuBLASLt's tanh-GELU epilogue, using a single hardware __expf
    // call and no erff. It matches the exact erf-based derivative to within
    // 4.2e-4, which is 18 times tighter than one BF16 unit in the last place.
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
    const float x2 = x * x;
    const float inner = kSqrt2OverPi * x * (1.0f + kCoeff * x2);
    // Clamp twice the inner value so __expf never overflows to infinity, which
    // would turn (e - 1) / (e + 1) into NaN.
    const float e = __expf(fminf(fmaxf(2.0f * inner, -30.0f), 30.0f));
    const float th = (e - 1.0f) * __frcp_rn(e + 1.0f);
    const float sech2 = 1.0f - th * th;
    const float d_inner = kSqrt2OverPi * (1.0f + 3.0f * kCoeff * x2);
    return 0.5f * (1.0f + th + x * sech2 * d_inner);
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

// Backward pass for dot1_bias, where y[r] = dot(x[r], w) + b[0]. The grid is
// ceil(rows / 32) by ceil(width / 128), and each block has 128 threads.
template <typename T>
__global__ __launch_bounds__(128) void dot1_bias_bwd_kernel(
    const float* __restrict__ dy_f32,
    const T* __restrict__ x,
    const T* __restrict__ w,
    T* __restrict__ dx,
    float* __restrict__ dw_f32,
    float* __restrict__ db_f32,
    int rows,
    int width
) {
    constexpr int kRowsPerCta = 32;
    const int col = static_cast<int>(blockIdx.y) * 128 + static_cast<int>(threadIdx.x);
    const int r0 = static_cast<int>(blockIdx.x) * kRowsPerCta;
    if (col >= width) {
        return;
    }
    float wv = 0.0f;
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        wv = __bfloat162float(w[col]);
    } else {
        wv = w[col];
    }
    float acc_dw = 0.0f;
    float acc_db = 0.0f;
    const int r_end = (r0 + kRowsPerCta < rows) ? (r0 + kRowsPerCta) : rows;
    for (int r = r0; r < r_end; ++r) {
        const float gy = dy_f32[r];
        const std::size_t idx = static_cast<std::size_t>(r) * static_cast<std::size_t>(width) +
            static_cast<std::size_t>(col);
        float xv = 0.0f;
        if constexpr (std::is_same_v<T, __nv_bfloat16>) {
            xv = __bfloat162float(x[idx]);
            dx[idx] = __float2bfloat16(gy * wv);
        } else {
            xv = x[idx];
            dx[idx] = gy * wv;
        }
        acc_dw += gy * xv;
        if (col == 0) {
            acc_db += gy;
        }
    }
    atomicAdd(&dw_f32[col], acc_dw);
    if (col == 0 && db_f32 != nullptr) {
        atomicAdd(db_f32, acc_db);
    }
}

unsigned int ln_blocks(int rows) {
    return (static_cast<unsigned int>(rows) + 3U) / 4U;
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
        ln_fwd_bf16_d128_kernel<<<ln_blocks(rows), kLnBlockThreads, 0, stream>>>(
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
    const std::size_t total = static_cast<std::size_t>(batch) * static_cast<std::size_t>(2 * width);
    if (total == 0U) {
        return;
    }
    constexpr unsigned int kThreads = 256U;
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

void launch_add_role_ln_fwd_fp32(
    const float* x_proj,
    const float* role_table,
    const float* gamma,
    const float* beta,
    float* x_pre_out,
    float* y_out,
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
    add_role_ln_fwd_fp32_kernel<<<ln_blocks(total), kLnBlockThreads, 0, stream>>>(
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

void launch_ln_fwd_fp32(
    const float* x,
    const float* gamma,
    const float* beta,
    float* y,
    float* mean_out,
    float* rstd_out,
    int rows,
    int width,
    cudaStream_t stream
) {
    if (rows <= 0) {
        return;
    }
    ln_fwd_fp32_kernel<<<ln_blocks(rows), kLnBlockThreads, 0, stream>>>(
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

void launch_add_ln_fwd_fp32(
    const float* res,
    const float* branch,
    float* res_out,
    const float* gamma,
    const float* beta,
    float* ln_out,
    float* mean_out,
    float* rstd_out,
    int rows,
    int width,
    cudaStream_t stream
) {
    if (rows <= 0) {
        return;
    }
    add_ln_fwd_fp32_kernel<<<ln_blocks(rows), kLnBlockThreads, 0, stream>>>(
        res,
        branch,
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

void launch_cat2_ln_fwd_fp32(
    const float* left,
    const float* right,
    const float* gamma,
    const float* beta,
    float* y,
    float* mean_out,
    float* rstd_out,
    int rows,
    int half_width,
    cudaStream_t stream
) {
    if (rows <= 0) {
        return;
    }
    cat2_ln_fwd_fp32_kernel<<<ln_blocks(rows), kLnBlockThreads, 0, stream>>>(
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

void launch_gather_pair_fp32(
    const float* encoded,
    float* pair_out,
    int batch,
    int seq_len,
    int idx0,
    int idx1,
    int width,
    cudaStream_t stream
) {
    const std::size_t total = static_cast<std::size_t>(batch) * static_cast<std::size_t>(2 * width);
    if (total == 0U) {
        return;
    }
    constexpr unsigned int kThreads = 256U;
    gather_pair_kernel<<<
        static_cast<unsigned int>((total + kThreads - 1U) / kThreads),
        kThreads,
        0,
        stream>>>(encoded, pair_out, batch, seq_len, idx0, idx1, width);
}

void launch_gather_pair_ln_fwd_fp32(
    const float* encoded,
    const float* gamma,
    const float* beta,
    float* y,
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
    gather_pair_ln_fwd_fp32_kernel<<<ln_blocks(batch), kLnBlockThreads, 0, stream>>>(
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

void launch_dot1_bias_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    const __nv_bfloat16* bias,
    float* out_f32,
    int rows,
    int width,
    cudaStream_t stream
) {
    if (rows <= 0) {
        return;
    }
    dot1_bias_bf16_kernel<<<ln_blocks(rows), kLnBlockThreads, 0, stream>>>(
        x,
        w,
        bias,
        out_f32,
        rows,
        width
    );
}

void launch_dot1_bias_fp32(
    const float* x,
    const float* w,
    const float* bias,
    float* out_f32,
    int rows,
    int width,
    cudaStream_t stream
) {
    if (rows <= 0) {
        return;
    }
    dot1_bias_fp32_kernel<<<ln_blocks(rows), kLnBlockThreads, 0, stream>>>(
        x,
        w,
        bias,
        out_f32,
        rows,
        width
    );
}

void launch_ln_apply_stats_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* gamma,
    const __nv_bfloat16* beta,
    const float* mean,
    const float* rstd,
    __nv_bfloat16* y,
    int rows,
    int width,
    cudaStream_t stream
) {
    if (rows <= 0 || width <= 0) {
        return;
    }
    if ((width & 7) == 0) {
        const int w8 = width / 8;
        const std::size_t total = static_cast<std::size_t>(rows) * static_cast<std::size_t>(w8);
        constexpr unsigned int kThreads = 256U;
        ln_apply_stats_bf16_vec8_kernel<<<
            static_cast<unsigned int>((total + kThreads - 1U) / kThreads),
            kThreads,
            0,
            stream>>>(x, gamma, beta, mean, rstd, y, rows, w8);
        return;
    }
    launch_ln_fwd_bf16(x, gamma, beta, y, nullptr, nullptr, rows, width, stream);
}

void launch_ln_bwd_bf16(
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
    cudaStream_t stream,
    float* dx_bias_grad_f32
) {
    if (rows <= 0) {
        return;
    }
    const unsigned int blocks = (static_cast<unsigned int>(rows) + 31U) / 32U;
    if (width == 128) {
        const unsigned int g = (static_cast<unsigned int>(rows) + 63U) / 64U;
        if (add_dx) {
            if (dx_bias_grad_f32 != nullptr) {
                ln_bwd_bf16_d128_kernel<true, true><<<g, 128, 0, stream>>>(
                    dy,
                    x,
                    gamma,
                    mean,
                    rstd,
                    dx,
                    dgamma_f32,
                    dbeta_f32,
                    dx_bias_grad_f32,
                    rows
                );
            } else {
                ln_bwd_bf16_d128_kernel<true, false><<<g, 128, 0, stream>>>(
                    dy,
                    x,
                    gamma,
                    mean,
                    rstd,
                    dx,
                    dgamma_f32,
                    dbeta_f32,
                    nullptr,
                    rows
                );
            }
        } else {
            if (dx_bias_grad_f32 != nullptr) {
                ln_bwd_bf16_d128_kernel<false, true><<<g, 128, 0, stream>>>(
                    dy,
                    x,
                    gamma,
                    mean,
                    rstd,
                    dx,
                    dgamma_f32,
                    dbeta_f32,
                    dx_bias_grad_f32,
                    rows
                );
            } else {
                ln_bwd_bf16_d128_kernel<false, false><<<g, 128, 0, stream>>>(
                    dy,
                    x,
                    gamma,
                    mean,
                    rstd,
                    dx,
                    dgamma_f32,
                    dbeta_f32,
                    nullptr,
                    rows
                );
            }
        }
        return;
    }
    if (add_dx) {
        ln_bwd_generic_kernel<__nv_bfloat16, true><<<blocks, 128, 0, stream>>>(
            dy,
            x,
            gamma,
            mean,
            rstd,
            dx,
            dgamma_f32,
            dbeta_f32,
            rows,
            width
        );
    } else {
        ln_bwd_generic_kernel<__nv_bfloat16, false><<<blocks, 128, 0, stream>>>(
            dy,
            x,
            gamma,
            mean,
            rstd,
            dx,
            dgamma_f32,
            dbeta_f32,
            rows,
            width
        );
    }
    if (dx_bias_grad_f32 != nullptr) {
        launch_bias_grad_bf16(dx, dx_bias_grad_f32, rows, width, stream);
    }
}

void launch_ln_bwd_fp32(
    const float* dy,
    const float* x,
    const float* gamma,
    const float* mean,
    const float* rstd,
    float* dx,
    float* dgamma_f32,
    float* dbeta_f32,
    int rows,
    int width,
    bool add_dx,
    cudaStream_t stream
) {
    if (rows <= 0) {
        return;
    }
    const unsigned int blocks = (static_cast<unsigned int>(rows) + 31U) / 32U;
    if (add_dx) {
        ln_bwd_generic_kernel<float, true><<<blocks, 128, 0, stream>>>(
            dy,
            x,
            gamma,
            mean,
            rstd,
            dx,
            dgamma_f32,
            dbeta_f32,
            rows,
            width
        );
    } else {
        ln_bwd_generic_kernel<float, false><<<blocks, 128, 0, stream>>>(
            dy,
            x,
            gamma,
            mean,
            rstd,
            dx,
            dgamma_f32,
            dbeta_f32,
            rows,
            width
        );
    }
}

void launch_cat2_ln_bwd_bf16(
    const __nv_bfloat16* dy,
    const __nv_bfloat16* left,
    const __nv_bfloat16* right,
    const __nv_bfloat16* gamma,
    const float* mean,
    const float* rstd,
    __nv_bfloat16* d_left,
    __nv_bfloat16* d_right,
    float* dgamma_f32,
    float* dbeta_f32,
    int rows,
    int half_width,
    cudaStream_t stream
) {
    if (rows <= 0) {
        return;
    }
    const unsigned int blocks = (static_cast<unsigned int>(rows) + 31U) / 32U;
    cat2_ln_bwd_kernel<__nv_bfloat16><<<blocks, 128, 0, stream>>>(
        dy,
        left,
        right,
        gamma,
        mean,
        rstd,
        d_left,
        d_right,
        dgamma_f32,
        dbeta_f32,
        rows,
        half_width
    );
}

void launch_cat2_ln_bwd_fp32(
    const float* dy,
    const float* left,
    const float* right,
    const float* gamma,
    const float* mean,
    const float* rstd,
    float* d_left,
    float* d_right,
    float* dgamma_f32,
    float* dbeta_f32,
    int rows,
    int half_width,
    cudaStream_t stream
) {
    if (rows <= 0) {
        return;
    }
    const unsigned int blocks = (static_cast<unsigned int>(rows) + 31U) / 32U;
    cat2_ln_bwd_kernel<float><<<blocks, 128, 0, stream>>>(
        dy,
        left,
        right,
        gamma,
        mean,
        rstd,
        d_left,
        d_right,
        dgamma_f32,
        dbeta_f32,
        rows,
        half_width
    );
}

void launch_gather_pair_ln_bwd_bf16(
    const __nv_bfloat16* dy,
    const __nv_bfloat16* encoded,
    const __nv_bfloat16* gamma,
    const float* mean,
    const float* rstd,
    __nv_bfloat16* d_encoded,
    float* dgamma_f32,
    float* dbeta_f32,
    int batch,
    int seq_len,
    int idx0,
    int idx1,
    int width,
    bool add_to_d_encoded,
    cudaStream_t stream
) {
    if (batch <= 0) {
        return;
    }
    const unsigned int blocks = (static_cast<unsigned int>(batch) + 31U) / 32U;
    if (add_to_d_encoded) {
        gather_pair_ln_bwd_kernel<__nv_bfloat16, true><<<blocks, 128, 0, stream>>>(
            dy,
            encoded,
            gamma,
            mean,
            rstd,
            d_encoded,
            dgamma_f32,
            dbeta_f32,
            batch,
            seq_len,
            idx0,
            idx1,
            width
        );
    } else {
        gather_pair_ln_bwd_kernel<__nv_bfloat16, false><<<blocks, 128, 0, stream>>>(
            dy,
            encoded,
            gamma,
            mean,
            rstd,
            d_encoded,
            dgamma_f32,
            dbeta_f32,
            batch,
            seq_len,
            idx0,
            idx1,
            width
        );
    }
}

void launch_gather_pair_ln_bwd_fp32(
    const float* dy,
    const float* encoded,
    const float* gamma,
    const float* mean,
    const float* rstd,
    float* d_encoded,
    float* dgamma_f32,
    float* dbeta_f32,
    int batch,
    int seq_len,
    int idx0,
    int idx1,
    int width,
    bool add_to_d_encoded,
    cudaStream_t stream
) {
    if (batch <= 0) {
        return;
    }
    const unsigned int blocks = (static_cast<unsigned int>(batch) + 31U) / 32U;
    if (add_to_d_encoded) {
        gather_pair_ln_bwd_kernel<float, true><<<blocks, 128, 0, stream>>>(
            dy,
            encoded,
            gamma,
            mean,
            rstd,
            d_encoded,
            dgamma_f32,
            dbeta_f32,
            batch,
            seq_len,
            idx0,
            idx1,
            width
        );
    } else {
        gather_pair_ln_bwd_kernel<float, false><<<blocks, 128, 0, stream>>>(
            dy,
            encoded,
            gamma,
            mean,
            rstd,
            d_encoded,
            dgamma_f32,
            dbeta_f32,
            batch,
            seq_len,
            idx0,
            idx1,
            width
        );
    }
}

void launch_role_table_bwd_bf16(
    const __nv_bfloat16* d_x_pre,
    float* d_suit,
    float* d_rank,
    float* d_honor,
    float* d_seat,
    float* d_match,
    int batch,
    int width,
    cudaStream_t stream
) {
    if (batch <= 0) {
        return;
    }
    role_table_bwd_kernel<__nv_bfloat16><<<39U, static_cast<unsigned int>(width), 0, stream>>>(
        d_x_pre,
        d_suit,
        d_rank,
        d_honor,
        d_seat,
        d_match,
        batch,
        width
    );
}

void launch_role_table_bwd_fp32(
    const float* d_x_pre,
    float* d_suit,
    float* d_rank,
    float* d_honor,
    float* d_seat,
    float* d_match,
    int batch,
    int width,
    cudaStream_t stream
) {
    if (batch <= 0) {
        return;
    }
    role_table_bwd_kernel<float><<<39U, static_cast<unsigned int>(width), 0, stream>>>(
        d_x_pre,
        d_suit,
        d_rank,
        d_honor,
        d_seat,
        d_match,
        batch,
        width
    );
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

void launch_dot1_bias_bwd_bf16(
    const float* dy_f32,
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* dx,
    float* dw_f32,
    float* db_f32,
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
    dot1_bias_bwd_kernel<__nv_bfloat16>
        <<<grid, 128, 0, stream>>>(dy_f32, x, w, dx, dw_f32, db_f32, rows, width);
}

void launch_dot1_bias_bwd_fp32(
    const float* dy_f32,
    const float* x,
    const float* w,
    float* dx,
    float* dw_f32,
    float* db_f32,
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
    dot1_bias_bwd_kernel<float>
        <<<grid, 128, 0, stream>>>(dy_f32, x, w, dx, dw_f32, db_f32, rows, width);
}

}  // namespace hydra3::kernels
