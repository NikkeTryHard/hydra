#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "detail/ln_common.cuh"
#include "hydra3/kernels.cuh"

namespace hydra3::kernels {

using namespace detail;

namespace {

// Single-pass vectorized BF16 cat2_ln_bwd for half_width == 128 (full width 256).
// Optionally accumulates d_right column sums into d_right_bias_grad_f32 and emits
// direct FP8 E5M2 gradients for edit.2 (left) and desc.p2 (right).
template <bool kAccRightBias = false, bool kFp8Out = false>
__global__ __launch_bounds__(128) void cat2_ln_bwd_bf16_d128_kernel(
    const __nv_bfloat16* __restrict__ dy,
    const __nv_bfloat16* __restrict__ left,
    const __nv_bfloat16* __restrict__ right,
    const __nv_bfloat16* __restrict__ gamma,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    __nv_bfloat16* __restrict__ d_left,
    __nv_bfloat16* __restrict__ d_right,
    float* __restrict__ dgamma_f32,
    float* __restrict__ dbeta_f32,
    float* __restrict__ d_right_bias_grad_f32,
    std::uint8_t* __restrict__ d_left_fp8,
    const float* __restrict__ left_inv_scale,
    std::uint32_t* __restrict__ left_amax_cur,
    std::uint8_t* __restrict__ d_right_fp8,
    const float* __restrict__ right_inv_scale,
    std::uint32_t* __restrict__ right_amax_cur,
    int rows
) {
    constexpr int kRowsPerWarp = 16;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row_start = static_cast<int>(blockIdx.x) * (4 * kRowsPerWarp) + warp * kRowsPerWarp;
    const int col = lane * 4;

    const Bf16x4 gl = load_bf16x4(gamma + col);
    const Bf16x4 gr = load_bf16x4(gamma + 128 + col);

    float agl0 = 0.0f, agl1 = 0.0f, agl2 = 0.0f, agl3 = 0.0f;
    float agr0 = 0.0f, agr1 = 0.0f, agr2 = 0.0f, agr3 = 0.0f;
    float abl0 = 0.0f, abl1 = 0.0f, abl2 = 0.0f, abl3 = 0.0f;
    float abr0 = 0.0f, abr1 = 0.0f, abr2 = 0.0f, abr3 = 0.0f;
    float ar0 = 0.0f, ar1 = 0.0f, ar2 = 0.0f, ar3 = 0.0f;
    const float l_inv_sc = kFp8Out ? *left_inv_scale : 0.0f;
    const float r_inv_sc = kFp8Out ? *right_inv_scale : 0.0f;
    float lmax_l = 0.0f;
    float lmax_r = 0.0f;

#pragma unroll 1
    for (int r_off = 0; r_off < kRowsPerWarp; ++r_off) {
        const int row = row_start + r_off;
        if (row >= rows) {
            break;
        }
        const std::size_t hoff =
            static_cast<std::size_t>(row) * 128U + static_cast<std::size_t>(col);
        const std::size_t foff =
            static_cast<std::size_t>(row) * 256U + static_cast<std::size_t>(col);
        const Bf16x4 lv = load_bf16x4(left + hoff);
        const Bf16x4 rv = load_bf16x4(right + hoff);
        const Bf16x4 dyl = load_bf16x4(dy + foff);
        const Bf16x4 dyr = load_bf16x4(dy + foff + 128U);
        const float2 l01 = __bfloat1622float2(lv.lo), l23 = __bfloat1622float2(lv.hi);
        const float2 r01 = __bfloat1622float2(rv.lo), r23 = __bfloat1622float2(rv.hi);
        const float2 yl01 = __bfloat1622float2(dyl.lo), yl23 = __bfloat1622float2(dyl.hi);
        const float2 yr01 = __bfloat1622float2(dyr.lo), yr23 = __bfloat1622float2(dyr.hi);

        const float m = mean[row];
        const float rs = rstd[row];
        const float xl0 = (l01.x - m) * rs, xl1 = (l01.y - m) * rs;
        const float xl2 = (l23.x - m) * rs, xl3 = (l23.y - m) * rs;
        const float xr0 = (r01.x - m) * rs, xr1 = (r01.y - m) * rs;
        const float xr2 = (r23.x - m) * rs, xr3 = (r23.y - m) * rs;

        agl0 += yl01.x * xl0;
        agl1 += yl01.y * xl1;
        agl2 += yl23.x * xl2;
        agl3 += yl23.y * xl3;
        agr0 += yr01.x * xr0;
        agr1 += yr01.y * xr1;
        agr2 += yr23.x * xr2;
        agr3 += yr23.y * xr3;
        abl0 += yl01.x;
        abl1 += yl01.y;
        abl2 += yl23.x;
        abl3 += yl23.y;
        abr0 += yr01.x;
        abr1 += yr01.y;
        abr2 += yr23.x;
        abr3 += yr23.y;

        const float2 gl01 = __bfloat1622float2(gl.lo), gl23 = __bfloat1622float2(gl.hi);
        const float2 gr01 = __bfloat1622float2(gr.lo), gr23 = __bfloat1622float2(gr.hi);
        const float dgl0 = yl01.x * gl01.x, dgl1 = yl01.y * gl01.y;
        const float dgl2 = yl23.x * gl23.x, dgl3 = yl23.y * gl23.y;
        const float dgr0 = yr01.x * gr01.x, dgr1 = yr01.y * gr01.y;
        const float dgr2 = yr23.x * gr23.x, dgr3 = yr23.y * gr23.y;

        const float s1 =
            warp_sum(dgl0 + dgl1 + dgl2 + dgl3 + dgr0 + dgr1 + dgr2 + dgr3) * (1.0f / 256.0f);
        const float s2 = warp_sum(
                             dgl0 * xl0 + dgl1 * xl1 + dgl2 * xl2 + dgl3 * xl3 + dgr0 * xr0 +
                             dgr1 * xr1 + dgr2 * xr2 + dgr3 * xr3
                         ) *
            (1.0f / 256.0f);

        const float ol0 = rs * (dgl0 - s1 - xl0 * s2);
        const float ol1 = rs * (dgl1 - s1 - xl1 * s2);
        const float ol2 = rs * (dgl2 - s1 - xl2 * s2);
        const float ol3 = rs * (dgl3 - s1 - xl3 * s2);
        const float or0 = rs * (dgr0 - s1 - xr0 * s2);
        const float or1 = rs * (dgr1 - s1 - xr1 * s2);
        const float or2 = rs * (dgr2 - s1 - xr2 * s2);
        const float or3 = rs * (dgr3 - s1 - xr3 * s2);

        if constexpr (kFp8Out) {
            lmax_l =
                fmaxf(lmax_l, fmaxf(fmaxf(fabsf(ol0), fabsf(ol1)), fmaxf(fabsf(ol2), fabsf(ol3))));
            lmax_r =
                fmaxf(lmax_r, fmaxf(fmaxf(fabsf(or0), fabsf(or1)), fmaxf(fabsf(or2), fabsf(or3))));
            store_fp8x4_e5m2(d_left_fp8 + hoff, l_inv_sc, ol0, ol1, ol2, ol3);
            store_fp8x4_e5m2(d_right_fp8 + hoff, r_inv_sc, or0, or1, or2, or3);
        } else {
            store_bf16x4(d_left + hoff, ol0, ol1, ol2, ol3);
            store_bf16x4(d_right + hoff, or0, or1, or2, or3);
        }
        if constexpr (kAccRightBias) {
            ar0 += or0;
            ar1 += or1;
            ar2 += or2;
            ar3 += or3;
        }
    }

    __shared__ float sg[4][256];
    __shared__ float sb[4][256];
    sg[warp][col + 0] = agl0;
    sg[warp][col + 1] = agl1;
    sg[warp][col + 2] = agl2;
    sg[warp][col + 3] = agl3;
    sg[warp][128 + col + 0] = agr0;
    sg[warp][128 + col + 1] = agr1;
    sg[warp][128 + col + 2] = agr2;
    sg[warp][128 + col + 3] = agr3;
    sb[warp][col + 0] = abl0;
    sb[warp][col + 1] = abl1;
    sb[warp][col + 2] = abl2;
    sb[warp][col + 3] = abl3;
    sb[warp][128 + col + 0] = abr0;
    sb[warp][128 + col + 1] = abr1;
    sb[warp][128 + col + 2] = abr2;
    sb[warp][128 + col + 3] = abr3;
    __syncthreads();

    const int tid = static_cast<int>(threadIdx.x);
    atomicAdd(&dgamma_f32[tid], sg[0][tid] + sg[1][tid] + sg[2][tid] + sg[3][tid]);
    atomicAdd(&dbeta_f32[tid], sb[0][tid] + sb[1][tid] + sb[2][tid] + sb[3][tid]);
    atomicAdd(
        &dgamma_f32[128 + tid],
        sg[0][128 + tid] + sg[1][128 + tid] + sg[2][128 + tid] + sg[3][128 + tid]
    );
    atomicAdd(
        &dbeta_f32[128 + tid],
        sb[0][128 + tid] + sb[1][128 + tid] + sb[2][128 + tid] + sb[3][128 + tid]
    );
    if constexpr (kAccRightBias) {
        __syncthreads();
        sg[warp][col + 0] = ar0;
        sg[warp][col + 1] = ar1;
        sg[warp][col + 2] = ar2;
        sg[warp][col + 3] = ar3;
        __syncthreads();
        atomicAdd(&d_right_bias_grad_f32[tid], sg[0][tid] + sg[1][tid] + sg[2][tid] + sg[3][tid]);
    }
    if constexpr (kFp8Out) {
        lmax_l = warp_max_ln(lmax_l);
        lmax_r = warp_max_ln(lmax_r);
        if (lane == 0) {
            if (isfinite(lmax_l)) {
                const std::uint32_t ul = __float_as_uint(lmax_l);
                if (ul > *left_amax_cur) {
                    atomicMax(left_amax_cur, ul);
                }
            }
            if (isfinite(lmax_r)) {
                const std::uint32_t ur = __float_as_uint(lmax_r);
                if (ur > *right_amax_cur) {
                    atomicMax(right_amax_cur, ur);
                }
            }
        }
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

    static constexpr int kMaxSmemCols = 1024;
    __shared__ float sg[4][kMaxSmemCols];
    __shared__ float sb[4][kMaxSmemCols];
    const int smem_cols = (full_w < kMaxSmemCols) ? full_w : kMaxSmemCols;
    for (int i = lane; i < smem_cols; i += 32) {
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
            if (i < kMaxSmemCols) {
                sg[warp][i] += yl * xhl;
                sb[warp][i] += yl;
            } else {
                atomicAdd(&dgamma_f32[i], yl * xhl);
                atomicAdd(&dbeta_f32[i], yl);
            }
            if (half_width + i < kMaxSmemCols) {
                sg[warp][half_width + i] += yr * xhr;
                sb[warp][half_width + i] += yr;
            } else {
                atomicAdd(&dgamma_f32[half_width + i], yr * xhr);
                atomicAdd(&dbeta_f32[half_width + i], yr);
            }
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
    for (int i = static_cast<int>(threadIdx.x); i < smem_cols; i += static_cast<int>(blockDim.x)) {
        atomicAdd(&dgamma_f32[i], sg[0][i] + sg[1][i] + sg[2][i] + sg[3][i]);
        atomicAdd(&dbeta_f32[i], sb[0][i] + sb[1][i] + sb[2][i] + sb[3][i]);
    }
}

}  // namespace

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
    cudaStream_t stream,
    float* d_right_bias_grad_f32,
    std::uint8_t* d_left_fp8_e5m2,
    const float* left_inv_scale,
    std::uint32_t* left_amax_cur,
    std::uint8_t* d_right_fp8_e5m2,
    const float* right_inv_scale,
    std::uint32_t* right_amax_cur
) {
    if (rows <= 0) {
        return;
    }
    if (half_width == 128) {
        const unsigned int g = (static_cast<unsigned int>(rows) + 63U) / 64U;
        const bool acc_rb = (d_right_bias_grad_f32 != nullptr);
        const bool fp8_out = (d_left_fp8_e5m2 != nullptr);
        auto run = [&](auto rb_tag, auto fp8_tag) {
            cat2_ln_bwd_bf16_d128_kernel<rb_tag.value, fp8_tag.value><<<g, 128, 0, stream>>>(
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
                rb_tag.value ? d_right_bias_grad_f32 : nullptr,
                fp8_tag.value ? d_left_fp8_e5m2 : nullptr,
                fp8_tag.value ? left_inv_scale : nullptr,
                fp8_tag.value ? left_amax_cur : nullptr,
                fp8_tag.value ? d_right_fp8_e5m2 : nullptr,
                fp8_tag.value ? right_inv_scale : nullptr,
                fp8_tag.value ? right_amax_cur : nullptr,
                rows
            );
        };
        if (acc_rb) {
            if (fp8_out) {
                run(std::true_type{}, std::true_type{});
            } else {
                run(std::true_type{}, std::false_type{});
            }
        } else {
            if (fp8_out) {
                run(std::false_type{}, std::true_type{});
            } else {
                run(std::false_type{}, std::false_type{});
            }
        }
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
    if (d_right_bias_grad_f32 != nullptr) {
        launch_bias_grad_bf16(d_right, d_right_bias_grad_f32, rows, half_width, stream);
    }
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

}  // namespace hydra3::kernels
