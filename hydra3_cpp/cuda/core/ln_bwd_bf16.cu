#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include "detail/ln_common.cuh"
#include "hydra3/kernels.cuh"

namespace hydra3::kernels {

using namespace detail;

namespace {

// Legacy fallback for callers that do not supply a partial reduction buffer.
template <bool kAddDx, bool kAccDxBias, bool kFp8Out = false>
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
    std::uint8_t* __restrict__ dx_fp8,
    const float* __restrict__ d_inv_scale,
    std::uint32_t* __restrict__ d_amax_cur,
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
    const float inv_scale = kFp8Out ? *d_inv_scale : 0.0f;
    float local_max = 0.0f;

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
        if constexpr (kFp8Out) {
            local_max = fmaxf(
                local_max,
                fmaxf(fmaxf(fabsf(dx0), fabsf(dx1)), fmaxf(fabsf(dx2), fabsf(dx3)))
            );
            store_fp8x4_e5m2(dx_fp8 + off, inv_scale, dx0, dx1, dx2, dx3);
        }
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
    if constexpr (kFp8Out) {
        local_max = warp_max_ln(local_max);
        if (lane == 0 && isfinite(local_max)) {
            const std::uint32_t u = __float_as_uint(local_max);
            if (u > *d_amax_cur) {
                atomicMax(d_amax_cur, u);
            }
        }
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

    static constexpr int kMaxSmemCols = 1024;
    __shared__ float sg[4][kMaxSmemCols];
    __shared__ float sb[4][kMaxSmemCols];
    const int smem_cols = (width < kMaxSmemCols) ? width : kMaxSmemCols;
    for (int i = lane; i < smem_cols; i += 32) {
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
            if (i < kMaxSmemCols) {
                sg[warp][i] += yv * xh;
                sb[warp][i] += yv;
            } else {
                atomicAdd(&dgamma_f32[i], yv * xh);
                atomicAdd(&dbeta_f32[i], yv);
            }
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
    for (int i = static_cast<int>(threadIdx.x); i < smem_cols; i += static_cast<int>(blockDim.x)) {
        atomicAdd(&dgamma_f32[i], sg[0][i] + sg[1][i] + sg[2][i] + sg[3][i]);
        atomicAdd(&dbeta_f32[i], sb[0][i] + sb[1][i] + sb[2][i] + sb[3][i]);
    }
}

}  // namespace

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
    float* dx_bias_grad_f32,
    std::uint8_t* dx_fp8_e5m2,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    float* partial_buf
) {
    if (rows <= 0) {
        return;
    }
    const unsigned int blocks = (static_cast<unsigned int>(rows) + 31U) / 32U;
    if (width == 128) {
        if (partial_buf != nullptr) {
            detail::launch_ln_bwd_bf16_d128_2stage(
                dy,
                x,
                gamma,
                mean,
                rstd,
                dx,
                dgamma_f32,
                dbeta_f32,
                rows,
                add_dx,
                stream,
                dx_bias_grad_f32,
                dx_fp8_e5m2,
                d_inv_scale,
                d_amax_cur,
                partial_buf
            );
            return;
        }
        const bool fp8_out = (dx_fp8_e5m2 != nullptr);
        const unsigned int g = (static_cast<unsigned int>(rows) + 63U) / 64U;
        auto launch_d128 = [&](auto add_tag, auto bias_tag, auto fp8_tag) {
            ln_bwd_bf16_d128_kernel<add_tag.value, bias_tag.value, fp8_tag.value>
                <<<g, 128, 0, stream>>>(
                    dy,
                    x,
                    gamma,
                    mean,
                    rstd,
                    dx,
                    dgamma_f32,
                    dbeta_f32,
                    bias_tag.value ? dx_bias_grad_f32 : nullptr,
                    fp8_tag.value ? dx_fp8_e5m2 : nullptr,
                    fp8_tag.value ? d_inv_scale : nullptr,
                    fp8_tag.value ? d_amax_cur : nullptr,
                    rows
                );
        };
        if (add_dx) {
            if (dx_bias_grad_f32 != nullptr) {
                if (fp8_out) {
                    launch_d128(std::true_type{}, std::true_type{}, std::true_type{});
                } else {
                    launch_d128(std::true_type{}, std::true_type{}, std::false_type{});
                }
            } else {
                if (fp8_out) {
                    launch_d128(std::true_type{}, std::false_type{}, std::true_type{});
                } else {
                    launch_d128(std::true_type{}, std::false_type{}, std::false_type{});
                }
            }
        } else {
            if (dx_bias_grad_f32 != nullptr) {
                if (fp8_out) {
                    launch_d128(std::false_type{}, std::true_type{}, std::true_type{});
                } else {
                    launch_d128(std::false_type{}, std::true_type{}, std::false_type{});
                }
            } else {
                if (fp8_out) {
                    launch_d128(std::false_type{}, std::false_type{}, std::true_type{});
                } else {
                    launch_d128(std::false_type{}, std::false_type{}, std::false_type{});
                }
            }
        }
        return;
    }
    if (dx_fp8_e5m2 != nullptr) {
        if ((width % 8) != 0) {
            throw std::invalid_argument("launch_ln_bwd_bf16 with dx_fp8 requires width % 8 == 0");
        }
        detail::launch_ln_bwd_bf16_to_fp8_wide(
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
            width,
            add_dx,
            stream
        );
        if (dx_bias_grad_f32 != nullptr) {
            launch_bias_grad_bf16(dx, dx_bias_grad_f32, rows, width, stream);
        }
        return;
    }
    if (detail::try_launch_ln_bwd_bf16_wide(
            dy,
            x,
            gamma,
            mean,
            rstd,
            dx,
            dgamma_f32,
            dbeta_f32,
            rows,
            width,
            add_dx,
            dx_bias_grad_f32,
            stream
        )) {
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

}  // namespace hydra3::kernels
