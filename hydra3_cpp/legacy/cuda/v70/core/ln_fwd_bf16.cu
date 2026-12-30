#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "detail/ln_common.cuh"
#include "detail/v7_common.cuh"
#include "hydra3/kernels.cuh"

namespace hydra3::kernels {

using namespace detail;

namespace {

__device__ __forceinline__ Bf16x8 hadd2_bf16x8(const Bf16x8& a, const Bf16x8& b) {
    return {__hadd2(a.v0, b.v0), __hadd2(a.v1, b.v1), __hadd2(a.v2, b.v2), __hadd2(a.v3, b.v3)};
}

__device__ __forceinline__ float sum8_bf16(const Bf16x8& v) {
    const float2 a = __bfloat1622float2(v.v0), b = __bfloat1622float2(v.v1);
    const float2 c = __bfloat1622float2(v.v2), d = __bfloat1622float2(v.v3);
    return a.x + a.y + b.x + b.y + c.x + c.y + d.x + d.y;
}

__device__ __forceinline__ float sqdiff8_bf16(const Bf16x8& v, float m) {
    const float2 a = __bfloat1622float2(v.v0), b = __bfloat1622float2(v.v1);
    const float2 c = __bfloat1622float2(v.v2), d = __bfloat1622float2(v.v3);
    const float d0 = a.x - m, d1 = a.y - m, d2 = b.x - m, d3 = b.y - m;
    const float d4 = c.x - m, d5 = c.y - m, d6 = d.x - m, d7 = d.y - m;
    return d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3 + d4 * d4 + d5 * d5 + d6 * d6 + d7 * d7;
}

__device__ __forceinline__ Bf16x8
norm8_bf16(const Bf16x8& v, const Bf16x8& g, const Bf16x8& b, float m, float rs) {
    auto pair = [&](__nv_bfloat162 x2, __nv_bfloat162 g2, __nv_bfloat162 b2) {
        const float2 xf = __bfloat1622float2(x2), gf = __bfloat1622float2(g2);
        const float2 bf = __bfloat1622float2(b2);
        return __floats2bfloat162_rn((xf.x - m) * rs * gf.x + bf.x, (xf.y - m) * rs * gf.y + bf.y);
    };
    return {
        pair(v.v0, g.v0, b.v0),
        pair(v.v1, g.v1, b.v1),
        pair(v.v2, g.v2, b.v2),
        pair(v.v3, g.v3, b.v3)
    };
}

template <bool kFp8Out>
__device__ __forceinline__ void emit_ln_d128_from_vec(
    const Bf16x8& xv,
    const __nv_bfloat16* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ beta,
    __nv_bfloat16* __restrict__ y_bf16,
    std::uint8_t* __restrict__ y_fp8,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    const float* __restrict__ d_inv_scale,
    std::uint32_t* __restrict__ d_amax_cur,
    int row,
    int col,
    int hlane,
    unsigned int hmask
) {
    const float mean = half_warp_sum(sum8_bf16(xv), hmask) * (1.0f / 128.0f);
    const float rstd =
        rsqrtf(half_warp_sum(sqdiff8_bf16(xv, mean), hmask) * (1.0f / 128.0f) + kLnEps);
    if (hlane == 0) {
        if (mean_out != nullptr) {
            mean_out[row] = mean;
        }
        if (rstd_out != nullptr) {
            rstd_out[row] = rstd;
        }
    }
    const Bf16x8 gv = load_bf16x8(gamma + col), bv = load_bf16x8(beta + col);
    if constexpr (!kFp8Out) {
        const Bf16x8 yv = norm8_bf16(xv, gv, bv, mean, rstd);
        store_bf16x8_raw(y_bf16, yv.v0, yv.v1, yv.v2, yv.v3);
    } else {
        float f0, f1, f2, f3, f4, f5, f6, f7;
        bf16x8_to_f8(xv, f0, f1, f2, f3, f4, f5, f6, f7);
        const float2 g0 = __bfloat1622float2(gv.v0), g1 = __bfloat1622float2(gv.v1);
        const float2 g2 = __bfloat1622float2(gv.v2), g3 = __bfloat1622float2(gv.v3);
        const float2 b0 = __bfloat1622float2(bv.v0), b1 = __bfloat1622float2(bv.v1);
        const float2 b2 = __bfloat1622float2(bv.v2), b3 = __bfloat1622float2(bv.v3);
        const float y0 = (f0 - mean) * rstd * g0.x + b0.x, y1 = (f1 - mean) * rstd * g0.y + b0.y;
        const float y2 = (f2 - mean) * rstd * g1.x + b1.x, y3 = (f3 - mean) * rstd * g1.y + b1.y;
        const float y4 = (f4 - mean) * rstd * g2.x + b2.x, y5 = (f5 - mean) * rstd * g2.y + b2.y;
        const float y6 = (f6 - mean) * rstd * g3.x + b3.x, y7 = (f7 - mean) * rstd * g3.y + b3.y;
        store_fp8x8_e4m3(y_fp8, *d_inv_scale, y0, y1, y2, y3, y4, y5, y6, y7);
        const float lmax = half_warp_max(max_abs8(y0, y1, y2, y3, y4, y5, y6, y7), hmask);
        if (hlane == 0 && d_amax_cur != nullptr && isfinite(lmax)) {
            const std::uint32_t u = __float_as_uint(lmax);
            if (u > *d_amax_cur) {
                atomicMax(d_amax_cur, u);
            }
        }
    }
}

__device__ __forceinline__ void emit_ln_512_from_vec(
    const Bf16x16& xv,
    const __nv_bfloat16* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ beta,
    __nv_bfloat16* __restrict__ y_out,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    int row,
    int col,
    int lane
) {
    const float m = warp_sum(sum8_bf16(xv.lo) + sum8_bf16(xv.hi)) * (1.0f / 512.0f);
    const float rs = rsqrtf(
        warp_sum(sqdiff8_bf16(xv.lo, m) + sqdiff8_bf16(xv.hi, m)) * (1.0f / 512.0f) + kLnEps
    );
    if (lane == 0) {
        if (mean_out != nullptr) {
            mean_out[row] = m;
        }
        if (rstd_out != nullptr) {
            rstd_out[row] = rs;
        }
    }
    store_bf16x16_stream(
        y_out,
        Bf16x16{
            norm8_bf16(xv.lo, load_bf16x8(gamma + col), load_bf16x8(beta + col), m, rs),
            norm8_bf16(xv.hi, load_bf16x8(gamma + col + 8), load_bf16x8(beta + col + 8), m, rs)
        }
    );
}

__global__ __launch_bounds__(kLnBlockThreads) void ln_fwd_bf16_d128_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ beta,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    int rows
) {
    const int row = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 4);
    if (row >= rows) {
        return;
    }
    const int hlane = static_cast<int>(threadIdx.x) & 15, col = hlane * 8;
    const unsigned int hmask =
        ((static_cast<int>(threadIdx.x) & 16) == 0) ? 0x0000FFFFU : 0xFFFF0000U;
    const std::size_t off = static_cast<std::size_t>(row) * 128U + col;
    emit_ln_d128_from_vec<false>(
        load_bf16x8(x + off),
        gamma,
        beta,
        y + off,
        nullptr,
        mean_out,
        rstd_out,
        nullptr,
        nullptr,
        row,
        col,
        hlane,
        hmask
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
    const int row = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 4);
    if (row >= rows) {
        return;
    }
    const int hlane = static_cast<int>(threadIdx.x) & 15, col = hlane * 8;
    const unsigned int hmask =
        ((static_cast<int>(threadIdx.x) & 16) == 0) ? 0x0000FFFFU : 0xFFFF0000U;
    const std::size_t off = static_cast<std::size_t>(row) * 128U + col;
    emit_ln_d128_from_vec<true>(
        load_bf16x8(x + off),
        gamma,
        beta,
        nullptr,
        y_fp8 + off,
        mean_out,
        rstd_out,
        d_inv_scale,
        d_amax_cur,
        row,
        col,
        hlane,
        hmask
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
    const float inv_w = 1.0f / static_cast<float>(width), mean = warp_sum(sum) * inv_w;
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
    const int row = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 4);
    if (row >= rows) {
        return;
    }
    const int hlane = static_cast<int>(threadIdx.x) & 15, col = hlane * 8;
    const unsigned int hmask =
        ((static_cast<int>(threadIdx.x) & 16) == 0) ? 0x0000FFFFU : 0xFFFF0000U;
    const std::size_t off = static_cast<std::size_t>(row) * 128U + col;
    Bf16x8 bv_in = load_bf16x8(branch + off);
    if (branch_bias != nullptr) {
        bv_in = hadd2_bf16x8(bv_in, load_bf16x8(branch_bias + col));
    }
    const Bf16x8 hv = hadd2_bf16x8(load_bf16x8(res + off), bv_in);
    if (res_out != nullptr) {
        store_bf16x8_raw(res_out + off, hv.v0, hv.v1, hv.v2, hv.v3);
    }
    emit_ln_d128_from_vec<false>(
        hv,
        gamma,
        beta,
        ln_out + off,
        nullptr,
        mean_out,
        rstd_out,
        nullptr,
        nullptr,
        row,
        col,
        hlane,
        hmask
    );
}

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
    const int row = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 4);
    if (row >= rows) {
        return;
    }
    const int hlane = static_cast<int>(threadIdx.x) & 15, col = hlane * 8;
    const unsigned int hmask =
        ((static_cast<int>(threadIdx.x) & 16) == 0) ? 0x0000FFFFU : 0xFFFF0000U;
    const std::size_t off = static_cast<std::size_t>(row) * 128U + col;
    Bf16x8 bv_in = load_bf16x8(branch + off);
    if (branch_bias != nullptr) {
        bv_in = hadd2_bf16x8(bv_in, load_bf16x8(branch_bias + col));
    }
    const Bf16x8 hv = hadd2_bf16x8(load_bf16x8(res + off), bv_in);
    if (res_out != nullptr) {
        store_bf16x8_raw(res_out + off, hv.v0, hv.v1, hv.v2, hv.v3);
    }
    emit_ln_d128_from_vec<true>(
        hv,
        gamma,
        beta,
        nullptr,
        ln_out_fp8 + off,
        mean_out,
        rstd_out,
        d_inv_scale,
        d_amax_cur,
        row,
        col,
        hlane,
        hmask
    );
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
    const float inv_w = 1.0f / static_cast<float>(width), mean = warp_sum(sum) * inv_w;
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

__global__ __launch_bounds__(kLnBlockThreads) void ln_fwd_bf16_w512_kernel(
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
    const int lane = static_cast<int>(threadIdx.x) & 31, col = lane * 16;
    const std::size_t off = static_cast<std::size_t>(row) * 512U + col;
    emit_ln_512_from_vec(
        load_bf16x16_stream(x + off),
        gamma,
        beta,
        y + off,
        mean_out,
        rstd_out,
        row,
        col,
        lane
    );
}

__global__ __launch_bounds__(kLnBlockThreads) void add_ln_fwd_bf16_w512_kernel(
    const __nv_bfloat16* res,
    const __nv_bfloat16* __restrict__ branch,
    const __nv_bfloat16* __restrict__ branch_bias,
    __nv_bfloat16* res_out,
    const __nv_bfloat16* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ beta,
    __nv_bfloat16* __restrict__ ln_out,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    int rows
) {
    const int row = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    if (row >= rows) {
        return;
    }
    const int lane = static_cast<int>(threadIdx.x) & 31, col = lane * 16;
    const std::size_t off = static_cast<std::size_t>(row) * 512U + col;
    const Bf16x16 rv = load_bf16x16_stream(res + off);
    Bf16x16 bv = load_bf16x16_stream(branch + off);
    if (branch_bias != nullptr) {
        bv.lo = hadd2_bf16x8(bv.lo, load_bf16x8(branch_bias + col));
        bv.hi = hadd2_bf16x8(bv.hi, load_bf16x8(branch_bias + col + 8));
    }
    const Bf16x16 hv{hadd2_bf16x8(rv.lo, bv.lo), hadd2_bf16x8(rv.hi, bv.hi)};
    if (res_out != nullptr) {
        store_bf16x16_stream(res_out + off, hv);
    }
    emit_ln_512_from_vec(hv, gamma, beta, ln_out + off, mean_out, rstd_out, row, col, lane);
}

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
    const int row = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 4);
    if (row >= total_rows) {
        return;
    }
    const int hlane = static_cast<int>(threadIdx.x) & 15, col = hlane * 8;
    const unsigned int hmask =
        ((static_cast<int>(threadIdx.x) & 16) == 0) ? 0x0000FFFFU : 0xFFFF0000U;
    const std::size_t off = static_cast<std::size_t>(row) * 128U + col;
    const Bf16x8 hv = hadd2_bf16x8(
        load_bf16x8(x_proj + off),
        load_bf16x8(role_table + static_cast<std::size_t>(row % seq_len) * 128U + col)
    );
    if (x_pre_out != nullptr) {
        store_bf16x8_raw(x_pre_out + off, hv.v0, hv.v1, hv.v2, hv.v3);
    }
    if (y_out == nullptr) {
        return;
    }
    emit_ln_d128_from_vec<false>(
        hv,
        gamma,
        beta,
        y_out + off,
        nullptr,
        mean_out,
        rstd_out,
        nullptr,
        nullptr,
        row,
        col,
        hlane,
        hmask
    );
}

__global__ __launch_bounds__(kLnBlockThreads) void add_role_ln_fwd_bf16_w512_kernel(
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
    const int row = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    if (row >= total_rows) {
        return;
    }
    const int lane = static_cast<int>(threadIdx.x) & 31, col = lane * 16;
    const std::size_t off = static_cast<std::size_t>(row) * 512U + col;
    const std::size_t roff = static_cast<std::size_t>(row % seq_len) * 512U + col;
    const Bf16x16 xv = load_bf16x16_stream(x_proj + off);
    const Bf16x16 hv{
        hadd2_bf16x8(xv.lo, load_bf16x8(role_table + roff)),
        hadd2_bf16x8(xv.hi, load_bf16x8(role_table + roff + 8))
    };
    if (x_pre_out != nullptr) {
        store_bf16x16_stream(x_pre_out + off, hv);
    }
    if (y_out == nullptr) {
        return;
    }
    emit_ln_512_from_vec(hv, gamma, beta, y_out + off, mean_out, rstd_out, row, col, lane);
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
    const __nv_bfloat16* xp =
        x_proj + static_cast<std::size_t>(row) * static_cast<std::size_t>(width);
    const __nv_bfloat16* rp =
        role_table + static_cast<std::size_t>(row % seq_len) * static_cast<std::size_t>(width);
    __nv_bfloat16* xpre = (x_pre_out != nullptr)
        ? (x_pre_out + static_cast<std::size_t>(row) * static_cast<std::size_t>(width))
        : nullptr;
    __nv_bfloat16* yr = y_out + static_cast<std::size_t>(row) * static_cast<std::size_t>(width);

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
    const float inv_w = 1.0f / static_cast<float>(width), mean = warp_sum(sum) * inv_w;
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
    } else if (
        width == 512 && ptr_aligned32(x) && ptr_aligned32(y) && ptr_aligned16(gamma) &&
        ptr_aligned16(beta)
    ) {
        ln_fwd_bf16_w512_kernel<<<ln_blocks(rows), kLnBlockThreads, 0, stream>>>(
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
    if (width == 512 && ptr_aligned32(res) && ptr_aligned32(branch) && ptr_aligned32(res_out) &&
        ptr_aligned32(ln_out) && ptr_aligned16(gamma) && ptr_aligned16(beta) &&
        ptr_aligned16(branch_bias)) {
        add_ln_fwd_bf16_w512_kernel<<<ln_blocks(rows), kLnBlockThreads, 0, stream>>>(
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
    if (width == 512 && ptr_aligned32(x_proj) && ptr_aligned32(x_pre_out) && ptr_aligned32(y_out) &&
        ptr_aligned16(role_table) && ptr_aligned16(gamma) && ptr_aligned16(beta)) {
        add_role_ln_fwd_bf16_w512_kernel<<<ln_blocks(total), kLnBlockThreads, 0, stream>>>(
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

}  // namespace hydra3::kernels
