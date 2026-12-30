#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "detail/ln_common.cuh"
#include "hydra3/kernels.cuh"

namespace hydra3::kernels {

using namespace detail;

namespace {

__global__ __launch_bounds__(kLnBlockThreads) void dot1_bias_bf16_d128_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ bias,
    float* __restrict__ out_f32,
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
    const Bf16x8 xv = load_bf16x8(x + static_cast<std::size_t>(row) * 128U + col);
    const Bf16x8 wv = load_bf16x8(w + col);
    const float2 x01 = __bfloat1622float2(xv.v0);
    const float2 x23 = __bfloat1622float2(xv.v1);
    const float2 x45 = __bfloat1622float2(xv.v2);
    const float2 x67 = __bfloat1622float2(xv.v3);
    const float2 w01 = __bfloat1622float2(wv.v0);
    const float2 w23 = __bfloat1622float2(wv.v1);
    const float2 w45 = __bfloat1622float2(wv.v2);
    const float2 w67 = __bfloat1622float2(wv.v3);
    const float acc = x01.x * w01.x + x01.y * w01.y + x23.x * w23.x + x23.y * w23.y +
        x45.x * w45.x + x45.y * w45.y + x67.x * w67.x + x67.y * w67.y;
    const float sum = half_warp_sum(acc, hmask);
    if (hlane == 0) {
        out_f32[row] = sum + __bfloat162float(bias[0]);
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

__global__ __launch_bounds__(kLnBlockThreads) void dot1_bias_bf16_d512_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ bias,
    float* __restrict__ out_f32,
    int rows
) {
    const int row = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    if (row >= rows) {
        return;
    }
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int c0 = lane * 16;
    const std::size_t off = static_cast<std::size_t>(row) * 512U + static_cast<std::size_t>(c0);
    auto dot8 = [](const Bf16x8& xv, const Bf16x8& wv) {
        const float2 x01 = __bfloat1622float2(xv.v0), w01 = __bfloat1622float2(wv.v0);
        const float2 x23 = __bfloat1622float2(xv.v1), w23 = __bfloat1622float2(wv.v1);
        const float2 x45 = __bfloat1622float2(xv.v2), w45 = __bfloat1622float2(wv.v2);
        const float2 x67 = __bfloat1622float2(xv.v3), w67 = __bfloat1622float2(wv.v3);
        return x01.x * w01.x + x01.y * w01.y + x23.x * w23.x + x23.y * w23.y + x45.x * w45.x +
            x45.y * w45.y + x67.x * w67.x + x67.y * w67.y;
    };
    const float acc = dot8(load_bf16x8(x + off), load_bf16x8(w + c0)) +
        dot8(load_bf16x8(x + off + 8U), load_bf16x8(w + c0 + 8));
    const float sum = warp_sum(acc);
    if (lane == 0) {
        out_f32[row] = sum + __bfloat162float(bias[0]);
    }
}

// Backward pass for dot1_bias, where y[r] = dot(x[r], w) + b[0].
// Vectorized persistent BF16 D=128 dot1_bias_bwd using 16-byte uint4 loads/stores
// (16 threads/row, 8 rows/step) and at most 48 CTAs to minimize global atomicAdd contention.
__global__ __launch_bounds__(128) void dot1_bias_bwd_bf16_d128_kernel(
    const float* __restrict__ dy_f32,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ dx,
    float* __restrict__ dw_f32,
    float* __restrict__ db_f32,
    int rows
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int hw = tid >> 4;  // 0..7
    const int hlane = tid & 15;  // 0..15
    const int col = hlane * 8;

    const Bf16x8 wv = load_bf16x8(w + col);
    const float2 w01 = __bfloat1622float2(wv.v0);
    const float2 w23 = __bfloat1622float2(wv.v1);
    const float2 w45 = __bfloat1622float2(wv.v2);
    const float2 w67 = __bfloat1622float2(wv.v3);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float acc_db = 0.0f;

    const int stride = static_cast<int>(gridDim.x) * 8;
#pragma unroll 1
    for (int r = static_cast<int>(blockIdx.x) * 8 + hw; r < rows; r += stride) {
        const float gy = __ldg(dy_f32 + r);
        const std::size_t off = static_cast<std::size_t>(r) * 128U + static_cast<std::size_t>(col);
        const Bf16x8 xv = load_bf16x8(x + off);
        const float2 x01 = __bfloat1622float2(xv.v0);
        const float2 x23 = __bfloat1622float2(xv.v1);
        const float2 x45 = __bfloat1622float2(xv.v2);
        const float2 x67 = __bfloat1622float2(xv.v3);
        store_bf16x8(
            dx + off,
            gy * w01.x,
            gy * w01.y,
            gy * w23.x,
            gy * w23.y,
            gy * w45.x,
            gy * w45.y,
            gy * w67.x,
            gy * w67.y
        );
        a0 += gy * x01.x;
        a1 += gy * x01.y;
        a2 += gy * x23.x;
        a3 += gy * x23.y;
        a4 += gy * x45.x;
        a5 += gy * x45.y;
        a6 += gy * x67.x;
        a7 += gy * x67.y;
        if (hlane == 0) {
            acc_db += gy;
        }
    }

    __shared__ float sdw[8][128];
    __shared__ float sdb[8];
    sdw[hw][col + 0] = a0;
    sdw[hw][col + 1] = a1;
    sdw[hw][col + 2] = a2;
    sdw[hw][col + 3] = a3;
    sdw[hw][col + 4] = a4;
    sdw[hw][col + 5] = a5;
    sdw[hw][col + 6] = a6;
    sdw[hw][col + 7] = a7;
    if (hlane == 0) {
        sdb[hw] = acc_db;
    }
    __syncthreads();

    float tot_dw = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        tot_dw += sdw[i][tid];
    }
    atomicAdd(&dw_f32[tid], tot_dw);
    if (tid == 0 && db_f32 != nullptr) {
        float tot_db = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            tot_db += sdb[i];
        }
        atomicAdd(db_f32, tot_db);
    }
}

__global__ __launch_bounds__(128) void dot1_bias_bwd_bf16_d512_kernel(
    const float* __restrict__ dy_f32,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ dx,
    float* __restrict__ dw_f32,
    float* __restrict__ db_f32,
    int rows
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int c0 = lane * 16;
    auto unpack8 = [](const Bf16x8& v, float (&f)[8]) {
        const float2 a = __bfloat1622float2(v.v0), b = __bfloat1622float2(v.v1);
        const float2 c = __bfloat1622float2(v.v2), d = __bfloat1622float2(v.v3);
        f[0] = a.x;
        f[1] = a.y;
        f[2] = b.x;
        f[3] = b.y;
        f[4] = c.x;
        f[5] = c.y;
        f[6] = d.x;
        f[7] = d.y;
    };
    float w0[8], w1[8], a0[8]{}, a1[8]{};
    unpack8(load_bf16x8(w + c0), w0);
    unpack8(load_bf16x8(w + c0 + 8), w1);
    float acc_db = 0.0f;

    const int stride = static_cast<int>(gridDim.x) * 4;
#pragma unroll 1
    for (int r = static_cast<int>(blockIdx.x) * 4 + warp; r < rows; r += stride) {
        const float gy = __ldg(dy_f32 + r);
        const std::size_t base = static_cast<std::size_t>(r) * 512U + static_cast<std::size_t>(c0);
        float x0[8], x1[8];
        unpack8(load_bf16x8(x + base), x0);
        unpack8(load_bf16x8(x + base + 8U), x1);
        store_bf16x8(
            dx + base,
            gy * w0[0],
            gy * w0[1],
            gy * w0[2],
            gy * w0[3],
            gy * w0[4],
            gy * w0[5],
            gy * w0[6],
            gy * w0[7]
        );
        store_bf16x8(
            dx + base + 8U,
            gy * w1[0],
            gy * w1[1],
            gy * w1[2],
            gy * w1[3],
            gy * w1[4],
            gy * w1[5],
            gy * w1[6],
            gy * w1[7]
        );
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            a0[i] = fmaf(gy, x0[i], a0[i]);
            a1[i] = fmaf(gy, x1[i], a1[i]);
        }
        if (lane == 0) {
            acc_db += gy;
        }
    }

    __shared__ float sdw[4][512];
    __shared__ float sdb[4];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        sdw[warp][c0 + i] = a0[i];
        sdw[warp][c0 + 8 + i] = a1[i];
    }
    if (lane == 0) {
        sdb[warp] = acc_db;
    }
    __syncthreads();

#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int col = tid + k * 128;
        atomicAdd(&dw_f32[col], sdw[0][col] + sdw[1][col] + sdw[2][col] + sdw[3][col]);
    }
    if (tid == 0 && db_f32 != nullptr) {
        atomicAdd(db_f32, sdb[0] + sdb[1] + sdb[2] + sdb[3]);
    }
}

// The grid is ceil(rows / 32) by ceil(width / 128), and each block has 128 threads.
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

}  // namespace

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
    if (width == 128) {
        dot1_bias_bf16_d128_kernel<<<ln_blocks_8(rows), kLnBlockThreads, 0, stream>>>(
            x,
            w,
            bias,
            out_f32,
            rows
        );
        return;
    }
    if (width == 512 &&
        (((reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(w)) & 15U) ==
         0U)) {
        dot1_bias_bf16_d512_kernel<<<ln_blocks(rows), kLnBlockThreads, 0, stream>>>(
            x,
            w,
            bias,
            out_f32,
            rows
        );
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
    if (width == 128) {
        const int need = (rows + 7) / 8;
        const unsigned int blocks = static_cast<unsigned int>(need < 48 ? need : 48);
        dot1_bias_bwd_bf16_d128_kernel<<<blocks, 128U, 0, stream>>>(
            dy_f32,
            x,
            w,
            dx,
            dw_f32,
            db_f32,
            rows
        );
        return;
    }
    if (width == 512 &&
        (((reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(w) |
           reinterpret_cast<std::uintptr_t>(dx)) &
          15U) == 0U)) {
        const int need = (rows + 3) / 4;
        const unsigned int blocks = static_cast<unsigned int>(need < 188 ? need : 188);
        dot1_bias_bwd_bf16_d512_kernel<<<blocks, 128U, 0, stream>>>(
            dy_f32,
            x,
            w,
            dx,
            dw_f32,
            db_f32,
            rows
        );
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
