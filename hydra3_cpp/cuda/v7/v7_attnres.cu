#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include "detail/ln_common.cuh"
#include "detail/v7_common.cuh"
#include "hydra3/kernels/v7_blocks.cuh"

namespace hydra3::kernels {

using detail::load_elem_f32;
using detail::store_elem_t;
using detail::warp_max_ln;
using detail::warp_sum;

namespace {

template <int kI, typename Ptr>
__device__ __forceinline__ Ptr pick_ptr(Ptr p0, Ptr p1, Ptr p2, Ptr p3, Ptr p4) {
    if constexpr (kI == 0) {
        return p0;
    } else if constexpr (kI == 1) {
        return p1;
    } else if constexpr (kI == 2) {
        return p2;
    } else if constexpr (kI == 3) {
        return p3;
    } else {
        return p4;
    }
}

template <int kI, int kN, typename Fn>
__device__ __forceinline__ void unroll_k(Fn&& fn) {
    if constexpr (kI < kN) {
        fn(std::integral_constant<int, kI>{});
        unroll_k<kI + 1, kN>(fn);
    }
}

template <typename T, int kN>
__global__ __launch_bounds__(128) void block_attnres_fwd_kernel(
    const T* __restrict__ s0,
    const T* __restrict__ s1,
    const T* __restrict__ s2,
    const T* __restrict__ s3,
    const T* __restrict__ s4,
    const T* __restrict__ query,
    T* __restrict__ out,
    float* __restrict__ alpha_out,
    float* __restrict__ rms_inv_out,
    int rows,
    int width
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;
    if (row >= rows) {
        return;
    }
    const std::size_t row_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(width);
    const float inv_w = 1.0f / static_cast<float>(width);

    __shared__ float s_rms_inv[4][5];
    __shared__ float s_alpha[4][5];

    unroll_k<0, kN>([&](auto k_tag) {
        constexpr int k = decltype(k_tag)::value;
        float sq_sum = 0.0f;
        float qdot = 0.0f;
        const T* src = pick_ptr<k>(s0, s1, s2, s3, s4) + row_off;
        for (int col = lane; col < width; col += 32) {
            const float v = load_elem_f32(src[col]);
            const float qk = load_elem_f32(query[col]);
            sq_sum += v * v;
            qdot += qk * v;
        }
        sq_sum = warp_sum(sq_sum);
        qdot = warp_sum(qdot);
        if (lane == 0) {
            const float r_k = rsqrtf(sq_sum * inv_w + 1e-5f);
            s_rms_inv[warp][k] = r_k;
            s_alpha[warp][k] = qdot * r_k;
        }
    });
    __syncwarp();

    if (lane == 0) {
        float mx = s_alpha[warp][0];
        for (int k = 1; k < kN; ++k) {
            mx = fmaxf(mx, s_alpha[warp][k]);
        }
        float se = 0.0f;
        for (int k = 0; k < kN; ++k) {
            const float e = expf(s_alpha[warp][k] - mx);
            s_alpha[warp][k] = e;
            se += e;
        }
        const float inv_se = 1.0f / se;
        for (int k = 0; k < kN; ++k) {
            const float a = s_alpha[warp][k] * inv_se;
            s_alpha[warp][k] = a;
            if (alpha_out != nullptr) {
                alpha_out[static_cast<std::size_t>(row) * 5U + static_cast<std::size_t>(k)] = a;
            }
            if (rms_inv_out != nullptr) {
                rms_inv_out[static_cast<std::size_t>(row) * 5U + static_cast<std::size_t>(k)] =
                    s_rms_inv[warp][k];
            }
        }
    }
    __syncwarp();

    T* dst = out + row_off;
    for (int col = lane; col < width; col += 32) {
        float acc = 0.0f;
        unroll_k<0, kN>([&](auto k_tag) {
            constexpr int k = decltype(k_tag)::value;
            const T* src = pick_ptr<k>(s0, s1, s2, s3, s4);
            acc += s_alpha[warp][k] * load_elem_f32(src[row_off + static_cast<std::size_t>(col)]);
        });
        dst[col] = store_elem_t<T>(acc);
    }
}

template <typename T, int kN>
__global__ __launch_bounds__(128) void block_attnres_bwd_kernel(
    const T* __restrict__ d_out,
    const T* __restrict__ s0,
    const T* __restrict__ s1,
    const T* __restrict__ s2,
    const T* __restrict__ s3,
    const T* __restrict__ s4,
    const T* __restrict__ query,
    const float* __restrict__ alpha,
    const float* __restrict__ rms_inv,
    float* __restrict__ ds0,
    float* __restrict__ ds1,
    float* __restrict__ ds2,
    float* __restrict__ ds3,
    float* __restrict__ ds4,
    float* __restrict__ d_query_f32,
    int rows,
    int width
) {
    constexpr int kMaxSmemCols = 1024;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;
    const float inv_w = 1.0f / static_cast<float>(width);
    const int smem_cols = (width < kMaxSmemCols) ? width : kMaxSmemCols;

    __shared__ float s_a[4][5];
    __shared__ float s_r[4][5];
    __shared__ float s_s[4][5];
    __shared__ float s_ds[4][5];
    __shared__ float s_dq[kMaxSmemCols];

    for (int i = tid; i < smem_cols; i += static_cast<int>(blockDim.x)) {
        s_dq[i] = 0.0f;
    }
    __syncthreads();

    if (row < rows) {
        const std::size_t row_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(width);
        if (lane < kN) {
            const std::size_t st_idx =
                static_cast<std::size_t>(row) * 5U + static_cast<std::size_t>(lane);
            s_a[warp][lane] = alpha[st_idx];
            s_r[warp][lane] = rms_inv[st_idx];
        }
        __syncwarp();

        unroll_k<0, kN>([&](auto k_tag) {
            constexpr int k = decltype(k_tag)::value;
            float da = 0.0f;
            float qdot = 0.0f;
            const T* src = pick_ptr<k>(s0, s1, s2, s3, s4) + row_off;
            const T* dy_ptr = d_out + row_off;
            for (int col = lane; col < width; col += 32) {
                const float vk = load_elem_f32(src[col]);
                da += load_elem_f32(dy_ptr[col]) * vk;
                qdot += load_elem_f32(query[col]) * vk;
            }
            da = warp_sum(da);
            qdot = warp_sum(qdot);
            if (lane == 0) {
                s_ds[warp][k] = da;
                s_s[warp][k] = qdot * s_r[warp][k];
            }
        });
        __syncwarp();
        if (lane == 0) {
            float dot_a = 0.0f;
            for (int k = 0; k < kN; ++k) {
                dot_a += s_a[warp][k] * s_ds[warp][k];
            }
            for (int k = 0; k < kN; ++k) {
                s_ds[warp][k] = s_a[warp][k] * (s_ds[warp][k] - dot_a);
            }
        }
        __syncwarp();

        const T* dy_ptr = d_out + row_off;
        for (int col = lane; col < width; col += 32) {
            const float dy_v = load_elem_f32(dy_ptr[col]);
            const float q_v = load_elem_f32(query[col]);
            float dq_row = 0.0f;
            unroll_k<0, kN>([&](auto k_tag) {
                constexpr int k = decltype(k_tag)::value;
                const T* src = pick_ptr<k>(s0, s1, s2, s3, s4);
                float* dst = pick_ptr<k>(ds0, ds1, ds2, ds3, ds4);
                const float vk = load_elem_f32(src[row_off + static_cast<std::size_t>(col)]);
                const float ak = s_a[warp][k];
                const float rk = s_r[warp][k];
                const float sk = s_s[warp][k];
                const float dsk = s_ds[warp][k];
                dq_row += dsk * rk * vk;
                if (dst != nullptr) {
                    dst[row_off + static_cast<std::size_t>(col)] +=
                        ak * dy_v + dsk * rk * (q_v - (sk * rk * inv_w) * vk);
                }
            });
            if (d_query_f32 != nullptr && dq_row != 0.0f) {
                if (col < kMaxSmemCols) {
                    atomicAdd(&s_dq[col], dq_row);
                } else {
                    atomicAdd(&d_query_f32[col], dq_row);
                }
            }
        }
    }
    __syncthreads();
    if (d_query_f32 != nullptr) {
        for (int i = tid; i < smem_cols; i += static_cast<int>(blockDim.x)) {
            const float v = s_dq[i];
            if (v != 0.0f) {
                atomicAdd(&d_query_f32[i], v);
            }
        }
    }
}

template <typename T>
__global__ __launch_bounds__(256) void accum_block_delta_kernel(
    const T* __restrict__ partial_in,
    const T* __restrict__ x_in,
    const T* __restrict__ x_mid,
    const T* __restrict__ ff2_out,
    const T* __restrict__ ff2_bias,
    T* __restrict__ partial_out,
    int rows,
    int width
) {
    const int row = static_cast<int>(blockIdx.x);
    const int col = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
    if (row >= rows || col >= width) {
        return;
    }
    const std::size_t idx = static_cast<std::size_t>(row) * static_cast<std::size_t>(width) +
        static_cast<std::size_t>(col);
    const float pin = (partial_in != nullptr) ? load_elem_f32(partial_in[idx]) : 0.0f;
    const float bias = (ff2_bias != nullptr) ? load_elem_f32(ff2_bias[col]) : 0.0f;
    const float val = pin + (load_elem_f32(x_mid[idx]) - load_elem_f32(x_in[idx])) +
        load_elem_f32(ff2_out[idx]) + bias;
    partial_out[idx] = store_elem_t<T>(val);
}

__global__ __launch_bounds__(256) void bf16_add_inplace_kernel(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    std::size_t numel
) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    if (idx < numel) {
        dst[idx] = __float2bfloat16(__bfloat162float(dst[idx]) + __bfloat162float(src[idx]));
    }
}

__global__ __launch_bounds__(256) void f32_add_inplace_kernel(
    float* __restrict__ dst,
    const float* __restrict__ src,
    std::size_t numel
) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    if (idx < numel) {
        dst[idx] += src[idx];
    }
}

__global__ __launch_bounds__(256) void f32_to_bf16_and_opt_fp8_e5m2_kernel(
    const float* __restrict__ src_f32,
    __nv_bfloat16* __restrict__ dst_bf16,
    std::uint8_t* __restrict__ dst_fp8,
    const float* __restrict__ d_inv_scale,
    std::uint32_t* __restrict__ d_amax_cur,
    std::size_t numel
) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    const bool emit_fp8 = (dst_fp8 != nullptr);
    const float inv_scale = emit_fp8 ? *d_inv_scale : 0.0f;
    float local_max = 0.0f;
    if (idx < numel) {
        const float v = src_f32[idx];
        dst_bf16[idx] = __float2bfloat16(v);
        if (emit_fp8) {
            const __nv_fp8_e5m2 q(v * inv_scale);
            dst_fp8[idx] = q.__x;
            local_max = fabsf(v);
        }
    }
    if (emit_fp8) {
        local_max = warp_max_ln(local_max);
        if (lane == 0 && isfinite(local_max)) {
            const std::uint32_t u = __float_as_uint(local_max);
            if (u > *d_amax_cur) {
                atomicMax(d_amax_cur, u);
            }
        }
    }
}

void validate_attnres_sources(int num_sources, int width) {
    if (num_sources < 1 || num_sources > 5) {
        throw std::invalid_argument("Block AttnRes requires 1 <= num_sources <= 5");
    }
    if (width <= 0) {
        throw std::invalid_argument("Block AttnRes requires width > 0");
    }
}

template <typename T>
void dispatch_block_attnres_fwd(
    AttnResPtrs<T> s,
    int num_sources,
    const T* query,
    T* out,
    float* alpha_out,
    float* rms_inv_out,
    int rows,
    int width,
    cudaStream_t stream
) {
    validate_attnres_sources(num_sources, width);
    if (rows <= 0) {
        return;
    }
    const unsigned int blocks = (static_cast<unsigned int>(rows) + 3U) / 4U;
    auto launch = [&](auto k_tag) {
        constexpr int kN = decltype(k_tag)::value;
        block_attnres_fwd_kernel<T, kN><<<blocks, 128U, 0U, stream>>>(
            s.ptr[0],
            s.ptr[1],
            s.ptr[2],
            s.ptr[3],
            s.ptr[4],
            query,
            out,
            alpha_out,
            rms_inv_out,
            rows,
            width
        );
    };
    switch (num_sources) {
        case 1:
            launch(std::integral_constant<int, 1>{});
            break;
        case 2:
            launch(std::integral_constant<int, 2>{});
            break;
        case 3:
            launch(std::integral_constant<int, 3>{});
            break;
        case 4:
            launch(std::integral_constant<int, 4>{});
            break;
        default:
            launch(std::integral_constant<int, 5>{});
            break;
    }
}

template <typename T>
void dispatch_block_attnres_bwd(
    const T* d_out,
    AttnResPtrs<T> s,
    int num_sources,
    const T* query,
    const float* alpha,
    const float* rms_inv,
    AttnResGradPtrs ds,
    float* d_query_f32,
    int rows,
    int width,
    cudaStream_t stream
) {
    validate_attnres_sources(num_sources, width);
    if (rows <= 0) {
        return;
    }
    const unsigned int blocks = (static_cast<unsigned int>(rows) + 3U) / 4U;
    auto launch = [&](auto k_tag) {
        constexpr int kN = decltype(k_tag)::value;
        block_attnres_bwd_kernel<T, kN><<<blocks, 128U, 0U, stream>>>(
            d_out,
            s.ptr[0],
            s.ptr[1],
            s.ptr[2],
            s.ptr[3],
            s.ptr[4],
            query,
            alpha,
            rms_inv,
            ds.ptr[0],
            ds.ptr[1],
            ds.ptr[2],
            ds.ptr[3],
            ds.ptr[4],
            d_query_f32,
            rows,
            width
        );
    };
    switch (num_sources) {
        case 1:
            launch(std::integral_constant<int, 1>{});
            break;
        case 2:
            launch(std::integral_constant<int, 2>{});
            break;
        case 3:
            launch(std::integral_constant<int, 3>{});
            break;
        case 4:
            launch(std::integral_constant<int, 4>{});
            break;
        default:
            launch(std::integral_constant<int, 5>{});
            break;
    }
}

}  // namespace

void launch_block_attnres_fwd_bf16(
    AttnResPtrs<__nv_bfloat16> sources,
    int num_sources,
    const __nv_bfloat16* query,
    __nv_bfloat16* out,
    float* alpha_out,
    float* rms_inv_out,
    int rows,
    int width,
    cudaStream_t stream
) {
    dispatch_block_attnres_fwd(
        sources,
        num_sources,
        query,
        out,
        alpha_out,
        rms_inv_out,
        rows,
        width,
        stream
    );
}

void launch_block_attnres_fwd_fp32(
    AttnResPtrs<float> sources,
    int num_sources,
    const float* query,
    float* out,
    float* alpha_out,
    float* rms_inv_out,
    int rows,
    int width,
    cudaStream_t stream
) {
    dispatch_block_attnres_fwd(
        sources,
        num_sources,
        query,
        out,
        alpha_out,
        rms_inv_out,
        rows,
        width,
        stream
    );
}

void launch_block_attnres_bwd_bf16(
    const __nv_bfloat16* d_out,
    AttnResPtrs<__nv_bfloat16> sources,
    int num_sources,
    const __nv_bfloat16* query,
    const float* alpha,
    const float* rms_inv,
    AttnResGradPtrs d_sources_f32,
    float* d_query_f32,
    int rows,
    int width,
    cudaStream_t stream
) {
    dispatch_block_attnres_bwd(
        d_out,
        sources,
        num_sources,
        query,
        alpha,
        rms_inv,
        d_sources_f32,
        d_query_f32,
        rows,
        width,
        stream
    );
}

void launch_block_attnres_bwd_fp32(
    const float* d_out,
    AttnResPtrs<float> sources,
    int num_sources,
    const float* query,
    const float* alpha,
    const float* rms_inv,
    AttnResGradPtrs d_sources_f32,
    float* d_query_f32,
    int rows,
    int width,
    cudaStream_t stream
) {
    dispatch_block_attnres_bwd(
        d_out,
        sources,
        num_sources,
        query,
        alpha,
        rms_inv,
        d_sources_f32,
        d_query_f32,
        rows,
        width,
        stream
    );
}

void launch_accum_block_delta_bf16(
    const __nv_bfloat16* partial_in,
    const __nv_bfloat16* x_in,
    const __nv_bfloat16* x_mid,
    const __nv_bfloat16* ff2_out,
    const __nv_bfloat16* ff2_bias,
    __nv_bfloat16* partial_out,
    int rows,
    int width,
    cudaStream_t stream
) {
    if (rows <= 0 || width <= 0) {
        return;
    }
    if (detail::try_launch_accum_block_delta_bf16_wide(
            partial_in,
            x_in,
            x_mid,
            ff2_out,
            ff2_bias,
            partial_out,
            rows,
            width,
            stream
        )) {
        return;
    }
    const dim3 grid(
        static_cast<unsigned int>(rows),
        (static_cast<unsigned int>(width) + 255U) / 256U
    );
    accum_block_delta_kernel<__nv_bfloat16><<<grid, 256U, 0U, stream>>>(
        partial_in,
        x_in,
        x_mid,
        ff2_out,
        ff2_bias,
        partial_out,
        rows,
        width
    );
}

void launch_accum_block_delta_fp32(
    const float* partial_in,
    const float* x_in,
    const float* x_mid,
    const float* ff2_out,
    const float* ff2_bias,
    float* partial_out,
    int rows,
    int width,
    cudaStream_t stream
) {
    if (rows <= 0 || width <= 0) {
        return;
    }
    const dim3 grid(
        static_cast<unsigned int>(rows),
        (static_cast<unsigned int>(width) + 255U) / 256U
    );
    accum_block_delta_kernel<float><<<grid, 256U, 0U, stream>>>(
        partial_in,
        x_in,
        x_mid,
        ff2_out,
        ff2_bias,
        partial_out,
        rows,
        width
    );
}

void launch_bf16_add_inplace(
    __nv_bfloat16* dst_inout,
    const __nv_bfloat16* src,
    std::size_t numel,
    cudaStream_t stream
) {
    if (numel == 0U) {
        return;
    }
    if (detail::try_launch_bf16_add_inplace_vec8(dst_inout, src, numel, stream)) {
        return;
    }
    const unsigned int blocks = static_cast<unsigned int>((numel + 255U) / 256U);
    bf16_add_inplace_kernel<<<blocks, 256U, 0U, stream>>>(dst_inout, src, numel);
}

void launch_f32_add_inplace(
    float* dst_inout,
    const float* src,
    std::size_t numel,
    cudaStream_t stream
) {
    if (numel == 0U) {
        return;
    }
    const unsigned int blocks = static_cast<unsigned int>((numel + 255U) / 256U);
    f32_add_inplace_kernel<<<blocks, 256U, 0U, stream>>>(dst_inout, src, numel);
}

void launch_f32_to_bf16_and_opt_fp8_e5m2(
    const float* src_f32,
    __nv_bfloat16* dst_bf16,
    std::uint8_t* dst_fp8_e5m2,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    std::size_t numel,
    cudaStream_t stream
) {
    if (numel == 0U) {
        return;
    }
    const unsigned int blocks = static_cast<unsigned int>((numel + 255U) / 256U);
    f32_to_bf16_and_opt_fp8_e5m2_kernel<<<blocks, 256U, 0U, stream>>>(
        src_f32,
        dst_bf16,
        dst_fp8_e5m2,
        d_inv_scale,
        d_amax_cur,
        numel
    );
}

}  // namespace hydra3::kernels
