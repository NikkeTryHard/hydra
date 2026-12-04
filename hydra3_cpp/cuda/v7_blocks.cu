#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "detail/ln_common.cuh"
#include "detail/v7_common.cuh"
#include "hydra3/kernels/v7_blocks.cuh"

namespace hydra3::kernels {

using detail::kFullMask;
using detail::load_elem_f32;
using detail::store_elem_t;
using detail::warp_max_ln;
using detail::warp_sum;

namespace {

__global__ __launch_bounds__(128) void g1_attn_gate_fwd_bf16_kernel(
    const __nv_bfloat16* attn_o_pre,
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ w_gate,
    const __nv_bfloat16* __restrict__ b_gate,
    __nv_bfloat16* attn_o_out,
    float* __restrict__ gate_probs_out,
    std::uint8_t* __restrict__ attn_o_fp8_out,
    const float* __restrict__ d_inv_scale,
    std::uint32_t* __restrict__ d_amax_cur,
    int rows,
    int width,
    int heads
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;
    if (row >= rows) {
        return;
    }
    const int hd = width / heads;
    const std::size_t row_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(width);
    const bool emit_fp8 = (attn_o_fp8_out != nullptr);
    const float inv_scale = emit_fp8 ? *d_inv_scale : 0.0f;
    float local_max = 0.0f;

    for (int h = 0; h < heads; ++h) {
        const std::size_t w_off = static_cast<std::size_t>(h) * static_cast<std::size_t>(width);
        float dot = 0.0f;
        for (int col = lane; col < width; col += 32) {
            dot += __bfloat162float(x_in[row_off + static_cast<std::size_t>(col)]) *
                __bfloat162float(w_gate[w_off + static_cast<std::size_t>(col)]);
        }
        dot = warp_sum(dot);
        const float bias = (b_gate != nullptr) ? __bfloat162float(b_gate[h]) : 0.0f;
        const float z = dot + bias;
        const float g = 1.0f / (1.0f + expf(-z));
        if (lane == 0 && gate_probs_out != nullptr) {
            gate_probs_out
                [static_cast<std::size_t>(row) * static_cast<std::size_t>(heads) +
                 static_cast<std::size_t>(h)] = g;
        }
        const std::size_t h_off =
            row_off + static_cast<std::size_t>(h) * static_cast<std::size_t>(hd);
        for (int k = lane; k < hd; k += 32) {
            const float val = __bfloat162float(attn_o_pre[h_off + static_cast<std::size_t>(k)]) * g;
            if (attn_o_out != nullptr) {
                attn_o_out[h_off + static_cast<std::size_t>(k)] = __float2bfloat16(val);
            }
            if (emit_fp8) {
                const __nv_fp8_e4m3 q(val * inv_scale);
                attn_o_fp8_out[h_off + static_cast<std::size_t>(k)] = q.__x;
                local_max = fmaxf(local_max, fabsf(val));
            }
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

__global__ __launch_bounds__(128) void g1_attn_gate_fwd_fp32_kernel(
    const float* attn_o_pre,
    const float* __restrict__ x_in,
    const float* __restrict__ w_gate,
    const float* __restrict__ b_gate,
    float* attn_o_out,
    float* __restrict__ gate_probs_out,
    int rows,
    int width,
    int heads
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;
    if (row >= rows) {
        return;
    }
    const int hd = width / heads;
    const std::size_t row_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(width);

    for (int h = 0; h < heads; ++h) {
        const std::size_t w_off = static_cast<std::size_t>(h) * static_cast<std::size_t>(width);
        float dot = 0.0f;
        for (int col = lane; col < width; col += 32) {
            dot += x_in[row_off + static_cast<std::size_t>(col)] *
                w_gate[w_off + static_cast<std::size_t>(col)];
        }
        dot = warp_sum(dot);
        const float bias = (b_gate != nullptr) ? b_gate[h] : 0.0f;
        const float g = 1.0f / (1.0f + expf(-(dot + bias)));
        if (lane == 0 && gate_probs_out != nullptr) {
            gate_probs_out
                [static_cast<std::size_t>(row) * static_cast<std::size_t>(heads) +
                 static_cast<std::size_t>(h)] = g;
        }
        const std::size_t h_off =
            row_off + static_cast<std::size_t>(h) * static_cast<std::size_t>(hd);
        for (int k = lane; k < hd; k += 32) {
            if (attn_o_out != nullptr) {
                attn_o_out[h_off + static_cast<std::size_t>(k)] =
                    attn_o_pre[h_off + static_cast<std::size_t>(k)] * g;
            }
        }
    }
}

template <typename T>
__global__ __launch_bounds__(256) void g1_apply_gate_kernel(
    const T* __restrict__ attn_o_pre,
    const float* __restrict__ gate_probs,
    T* __restrict__ attn_o_out,
    int rows,
    int width,
    int heads
) {
    const int row = static_cast<int>(blockIdx.x);
    const int col = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
    if (row >= rows || col >= width) {
        return;
    }
    const int hd = width / heads;
    const int h = col / hd;
    const float g = gate_probs
        [static_cast<std::size_t>(row) * static_cast<std::size_t>(heads) +
         static_cast<std::size_t>(h)];
    const std::size_t idx = static_cast<std::size_t>(row) * static_cast<std::size_t>(width) +
        static_cast<std::size_t>(col);
    attn_o_out[idx] = store_elem_t<T>(load_elem_f32(attn_o_pre[idx]) * g);
}

template <typename T>
__global__ __launch_bounds__(128) void g1_attn_gate_bwd_kernel(
    const T* d_y,
    const T* __restrict__ attn_o_pre,
    const float* __restrict__ gate_probs,
    T* d_attn_o_pre_out,
    float* __restrict__ d_z_out,
    float* __restrict__ d_b_gate_f32,
    int rows,
    int width,
    int heads
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int h = static_cast<int>(blockIdx.y);
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;
    const int hd = width / heads;

    __shared__ float sb[4];
    float dz_val = 0.0f;

    if (row < rows) {
        const float g = gate_probs
            [static_cast<std::size_t>(row) * static_cast<std::size_t>(heads) +
             static_cast<std::size_t>(h)];
        const std::size_t h_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(width) +
            static_cast<std::size_t>(h) * static_cast<std::size_t>(hd);
        float dg = 0.0f;
        for (int k = lane; k < hd; k += 32) {
            const float dy_v = load_elem_f32(d_y[h_off + static_cast<std::size_t>(k)]);
            const float pre_v = load_elem_f32(attn_o_pre[h_off + static_cast<std::size_t>(k)]);
            dg += dy_v * pre_v;
            d_attn_o_pre_out[h_off + static_cast<std::size_t>(k)] = store_elem_t<T>(dy_v * g);
        }
        dg = warp_sum(dg);
        if (lane == 0) {
            dz_val = dg * g * (1.0f - g);
            d_z_out
                [static_cast<std::size_t>(row) * static_cast<std::size_t>(heads) +
                 static_cast<std::size_t>(h)] = dz_val;
        }
    }
    if (lane == 0) {
        sb[warp] = dz_val;
    }
    __syncthreads();
    if (threadIdx.x == 0U && d_b_gate_f32 != nullptr) {
        const float s = sb[0] + sb[1] + sb[2] + sb[3];
        if (s != 0.0f) {
            atomicAdd(&d_b_gate_f32[h], s);
        }
    }
}

template <typename T>
__global__ __launch_bounds__(256) void g1_gate_proj_dx_kernel(
    const float* __restrict__ d_z,
    const T* __restrict__ w_gate,
    T* __restrict__ d_x_in_inout,
    int rows,
    int width,
    int heads
) {
    const int col = static_cast<int>(blockIdx.x) * 32 + static_cast<int>(threadIdx.x);
    const int row = static_cast<int>(blockIdx.y) * 8 + static_cast<int>(threadIdx.y);
    if (row >= rows || col >= width) {
        return;
    }
    float acc = 0.0f;
    const std::size_t z_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(heads);
    for (int h = 0; h < heads; ++h) {
        acc += d_z[z_off + static_cast<std::size_t>(h)] *
            load_elem_f32(
                   w_gate
                       [static_cast<std::size_t>(h) * static_cast<std::size_t>(width) +
                        static_cast<std::size_t>(col)]
            );
    }
    const std::size_t idx = static_cast<std::size_t>(row) * static_cast<std::size_t>(width) +
        static_cast<std::size_t>(col);
    d_x_in_inout[idx] = store_elem_t<T>(load_elem_f32(d_x_in_inout[idx]) + acc);
}

template <typename T>
__global__ __launch_bounds__(256) void g1_gate_proj_dw_kernel(
    const float* __restrict__ d_z,
    const T* __restrict__ x_in,
    float* __restrict__ d_w_gate_f32,
    int rows,
    int width,
    int heads
) {
    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);
    const int col = static_cast<int>(blockIdx.x) * 32 + tx;
    const int h = static_cast<int>(blockIdx.y);
    const int r_begin = static_cast<int>(blockIdx.z) * 64;
    const int r_end = (r_begin + 64 < rows) ? (r_begin + 64) : rows;

    float acc = 0.0f;
    if (col < width) {
        for (int r = r_begin + ty; r < r_end; r += 8) {
            acc += d_z[static_cast<std::size_t>(r) * static_cast<std::size_t>(heads) +
                       static_cast<std::size_t>(h)] *
                load_elem_f32(
                       x_in
                           [static_cast<std::size_t>(r) * static_cast<std::size_t>(width) +
                            static_cast<std::size_t>(col)]
                );
        }
    }
    __shared__ float s_acc[8][32];
    s_acc[ty][tx] = acc;
    __syncthreads();
    if (ty == 0 && col < width) {
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            sum += s_acc[k][tx];
        }
        if (sum != 0.0f) {
            atomicAdd(
                &d_w_gate_f32
                    [static_cast<std::size_t>(h) * static_cast<std::size_t>(width) +
                     static_cast<std::size_t>(col)],
                sum
            );
        }
    }
}

template <typename T>
__global__ __launch_bounds__(128) void critic_head_c_fwd_kernel(
    const T* __restrict__ h1,
    const T* __restrict__ w,
    const T* __restrict__ b_w,
    float* __restrict__ out_f32,
    int batch,
    int width,
    int classes
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int b = static_cast<int>(blockIdx.x) * 4 + warp;
    if (b >= batch) {
        return;
    }
    const T* h_row = h1 + static_cast<std::size_t>(b) * static_cast<std::size_t>(width);
    for (int c = 0; c < classes; ++c) {
        const T* w_row = w + static_cast<std::size_t>(c) * static_cast<std::size_t>(width);
        float dot = 0.0f;
        for (int col = lane; col < width; col += 32) {
            dot += load_elem_f32(h_row[col]) * load_elem_f32(w_row[col]);
        }
        dot = warp_sum(dot);
        if (lane == 0) {
            const float bias = (b_w != nullptr) ? load_elem_f32(b_w[c]) : 0.0f;
            out_f32
                [static_cast<std::size_t>(b) * static_cast<std::size_t>(classes) +
                 static_cast<std::size_t>(c)] = dot + bias;
        }
    }
}

template <typename T>
__global__ __launch_bounds__(256) void critic_head_c_bwd_dx_kernel(
    const float* __restrict__ d_out_f32,
    const T* __restrict__ w,
    T* __restrict__ d_h1,
    int batch,
    int width,
    int classes
) {
    const int col = static_cast<int>(blockIdx.x) * 32 + static_cast<int>(threadIdx.x);
    const int b = static_cast<int>(blockIdx.y) * 8 + static_cast<int>(threadIdx.y);
    if (b >= batch || col >= width) {
        return;
    }
    float acc = 0.0f;
    const std::size_t o_off = static_cast<std::size_t>(b) * static_cast<std::size_t>(classes);
    for (int c = 0; c < classes; ++c) {
        acc += d_out_f32[o_off + static_cast<std::size_t>(c)] *
            load_elem_f32(
                   w[static_cast<std::size_t>(c) * static_cast<std::size_t>(width) +
                     static_cast<std::size_t>(col)]
            );
    }
    d_h1
        [static_cast<std::size_t>(b) * static_cast<std::size_t>(width) +
         static_cast<std::size_t>(col)] = store_elem_t<T>(acc);
}

__global__ __launch_bounds__(128) void critic_head_c_bwd_db_kernel(
    const float* __restrict__ d_out_f32,
    float* __restrict__ d_b_f32,
    int batch,
    int classes
) {
    const int c = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int r0 = static_cast<int>(blockIdx.x) * 512;
    const int r_end = (r0 + 512 < batch) ? (r0 + 512) : batch;
    float sum = 0.0f;
    for (int r = r0 + tid; r < r_end; r += static_cast<int>(blockDim.x)) {
        sum += d_out_f32
            [static_cast<std::size_t>(r) * static_cast<std::size_t>(classes) +
             static_cast<std::size_t>(c)];
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
    sum = warp_sum(sum);
    __shared__ float sw[4];
    if (lane == 0) {
        sw[warp] = sum;
    }
    __syncthreads();
    if (tid == 0) {
        const float tot = sw[0] + sw[1] + sw[2] + sw[3];
        if (tot != 0.0f) {
            atomicAdd(&d_b_f32[c], tot);
        }
    }
}

void validate_gate_dims(int width, int heads) {
    if (heads <= 0 || width <= 0 || (width % heads) != 0) {
        throw std::invalid_argument("G1 attention gate requires width > 0 divisible by heads > 0");
    }
}

}  // namespace

void launch_g1_attn_gate_fwd_bf16(
    const __nv_bfloat16* attn_o_pre,
    const __nv_bfloat16* x_in,
    const __nv_bfloat16* w_gate,
    const __nv_bfloat16* b_gate,
    __nv_bfloat16* attn_o_out,
    float* gate_probs_out,
    std::uint8_t* attn_o_fp8_out,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    int rows,
    int width,
    int heads,
    cudaStream_t stream
) {
    validate_gate_dims(width, heads);
    if (rows <= 0) {
        return;
    }
    if (detail::try_launch_g1_attn_gate_fwd_bf16_wide(
            attn_o_pre,
            x_in,
            w_gate,
            b_gate,
            attn_o_out,
            gate_probs_out,
            attn_o_fp8_out,
            d_inv_scale,
            d_amax_cur,
            rows,
            width,
            heads,
            stream
        )) {
        return;
    }
    const unsigned int blocks = (static_cast<unsigned int>(rows) + 3U) / 4U;
    g1_attn_gate_fwd_bf16_kernel<<<blocks, 128U, 0U, stream>>>(
        attn_o_pre,
        x_in,
        w_gate,
        b_gate,
        attn_o_out,
        gate_probs_out,
        attn_o_fp8_out,
        d_inv_scale,
        d_amax_cur,
        rows,
        width,
        heads
    );
}

void launch_g1_attn_gate_fwd_fp32(
    const float* attn_o_pre,
    const float* x_in,
    const float* w_gate,
    const float* b_gate,
    float* attn_o_out,
    float* gate_probs_out,
    int rows,
    int width,
    int heads,
    cudaStream_t stream
) {
    validate_gate_dims(width, heads);
    if (rows <= 0) {
        return;
    }
    const unsigned int blocks = (static_cast<unsigned int>(rows) + 3U) / 4U;
    g1_attn_gate_fwd_fp32_kernel<<<blocks, 128U, 0U, stream>>>(
        attn_o_pre,
        x_in,
        w_gate,
        b_gate,
        attn_o_out,
        gate_probs_out,
        rows,
        width,
        heads
    );
}

void launch_g1_apply_gate_bf16(
    const __nv_bfloat16* attn_o_pre,
    const float* gate_probs,
    __nv_bfloat16* attn_o_out,
    int rows,
    int width,
    int heads,
    cudaStream_t stream
) {
    validate_gate_dims(width, heads);
    if (rows <= 0) {
        return;
    }
    const dim3 grid(
        static_cast<unsigned int>(rows),
        (static_cast<unsigned int>(width) + 255U) / 256U
    );
    g1_apply_gate_kernel<__nv_bfloat16>
        <<<grid, 256U, 0U, stream>>>(attn_o_pre, gate_probs, attn_o_out, rows, width, heads);
}

void launch_g1_apply_gate_fp32(
    const float* attn_o_pre,
    const float* gate_probs,
    float* attn_o_out,
    int rows,
    int width,
    int heads,
    cudaStream_t stream
) {
    validate_gate_dims(width, heads);
    if (rows <= 0) {
        return;
    }
    const dim3 grid(
        static_cast<unsigned int>(rows),
        (static_cast<unsigned int>(width) + 255U) / 256U
    );
    g1_apply_gate_kernel<float>
        <<<grid, 256U, 0U, stream>>>(attn_o_pre, gate_probs, attn_o_out, rows, width, heads);
}

void launch_g1_attn_gate_bwd_bf16(
    const __nv_bfloat16* d_y,
    const __nv_bfloat16* attn_o_pre,
    const float* gate_probs,
    __nv_bfloat16* d_attn_o_pre_out,
    float* d_z_out,
    float* d_b_gate_f32,
    int rows,
    int width,
    int heads,
    cudaStream_t stream
) {
    validate_gate_dims(width, heads);
    if (rows <= 0) {
        return;
    }
    if (detail::try_launch_g1_attn_gate_bwd_bf16_wide(
            d_y,
            attn_o_pre,
            gate_probs,
            d_attn_o_pre_out,
            d_z_out,
            d_b_gate_f32,
            rows,
            width,
            heads,
            stream
        )) {
        return;
    }
    const dim3 grid((static_cast<unsigned int>(rows) + 3U) / 4U, static_cast<unsigned int>(heads));
    g1_attn_gate_bwd_kernel<__nv_bfloat16><<<grid, 128U, 0U, stream>>>(
        d_y,
        attn_o_pre,
        gate_probs,
        d_attn_o_pre_out,
        d_z_out,
        d_b_gate_f32,
        rows,
        width,
        heads
    );
}

void launch_g1_attn_gate_bwd_fp32(
    const float* d_y,
    const float* attn_o_pre,
    const float* gate_probs,
    float* d_attn_o_pre_out,
    float* d_z_out,
    float* d_b_gate_f32,
    int rows,
    int width,
    int heads,
    cudaStream_t stream
) {
    validate_gate_dims(width, heads);
    if (rows <= 0) {
        return;
    }
    const dim3 grid((static_cast<unsigned int>(rows) + 3U) / 4U, static_cast<unsigned int>(heads));
    g1_attn_gate_bwd_kernel<float><<<grid, 128U, 0U, stream>>>(
        d_y,
        attn_o_pre,
        gate_probs,
        d_attn_o_pre_out,
        d_z_out,
        d_b_gate_f32,
        rows,
        width,
        heads
    );
}

void launch_g1_gate_proj_dw_bf16(
    const float* d_z,
    const __nv_bfloat16* x_in,
    float* d_w_gate_f32,
    int rows,
    int width,
    int heads,
    cudaStream_t stream
) {
    validate_gate_dims(width, heads);
    if (rows <= 0 || d_w_gate_f32 == nullptr || x_in == nullptr) {
        return;
    }
    if (detail::try_launch_g1_gate_proj_dw_bf16_wide(
            d_z,
            x_in,
            d_w_gate_f32,
            rows,
            width,
            heads,
            stream
        )) {
        return;
    }
    const dim3 grid_dw(
        (static_cast<unsigned int>(width) + 31U) / 32U,
        static_cast<unsigned int>(heads),
        (static_cast<unsigned int>(rows) + 63U) / 64U
    );
    g1_gate_proj_dw_kernel<__nv_bfloat16>
        <<<grid_dw, dim3(32U, 8U), 0U, stream>>>(d_z, x_in, d_w_gate_f32, rows, width, heads);
}

void launch_g1_gate_proj_bwd_bf16(
    const float* d_z,
    const __nv_bfloat16* x_in,
    const __nv_bfloat16* w_gate,
    __nv_bfloat16* d_x_in_inout,
    float* d_w_gate_f32,
    int rows,
    int width,
    int heads,
    cudaStream_t stream
) {
    validate_gate_dims(width, heads);
    if (rows <= 0) {
        return;
    }
    if (d_x_in_inout != nullptr && w_gate != nullptr) {
        if (!detail::try_launch_g1_gate_proj_dx_bf16_wide(
                d_z,
                w_gate,
                d_x_in_inout,
                rows,
                width,
                heads,
                stream
            )) {
            const dim3 grid_dx(
                (static_cast<unsigned int>(width) + 31U) / 32U,
                (static_cast<unsigned int>(rows) + 7U) / 8U
            );
            g1_gate_proj_dx_kernel<__nv_bfloat16><<<grid_dx, dim3(32U, 8U), 0U, stream>>>(
                d_z,
                w_gate,
                d_x_in_inout,
                rows,
                width,
                heads
            );
        }
    }
    if (d_w_gate_f32 != nullptr && x_in != nullptr) {
        launch_g1_gate_proj_dw_bf16(d_z, x_in, d_w_gate_f32, rows, width, heads, stream);
    }
}

void launch_g1_gate_proj_bwd_fp32(
    const float* d_z,
    const float* x_in,
    const float* w_gate,
    float* d_x_in_inout,
    float* d_w_gate_f32,
    int rows,
    int width,
    int heads,
    cudaStream_t stream
) {
    validate_gate_dims(width, heads);
    if (rows <= 0) {
        return;
    }
    if (d_x_in_inout != nullptr && w_gate != nullptr) {
        const dim3 grid_dx(
            (static_cast<unsigned int>(width) + 31U) / 32U,
            (static_cast<unsigned int>(rows) + 7U) / 8U
        );
        g1_gate_proj_dx_kernel<float>
            <<<grid_dx, dim3(32U, 8U), 0U, stream>>>(d_z, w_gate, d_x_in_inout, rows, width, heads);
    }
    if (d_w_gate_f32 != nullptr && x_in != nullptr) {
        const dim3 grid_dw(
            (static_cast<unsigned int>(width) + 31U) / 32U,
            static_cast<unsigned int>(heads),
            (static_cast<unsigned int>(rows) + 63U) / 64U
        );
        g1_gate_proj_dw_kernel<float>
            <<<grid_dw, dim3(32U, 8U), 0U, stream>>>(d_z, x_in, d_w_gate_f32, rows, width, heads);
    }
}

void launch_critic_head_c_fwd_bf16(
    const __nv_bfloat16* h1,
    const __nv_bfloat16* w,
    const __nv_bfloat16* b_w,
    float* out_f32,
    int batch,
    int width,
    int classes,
    cudaStream_t stream
) {
    if (batch <= 0 || classes <= 0 || width <= 0) {
        return;
    }
    const unsigned int blocks = (static_cast<unsigned int>(batch) + 3U) / 4U;
    critic_head_c_fwd_kernel<__nv_bfloat16>
        <<<blocks, 128U, 0U, stream>>>(h1, w, b_w, out_f32, batch, width, classes);
}

void launch_critic_head_c_fwd_fp32(
    const float* h1,
    const float* w,
    const float* b_w,
    float* out_f32,
    int batch,
    int width,
    int classes,
    cudaStream_t stream
) {
    if (batch <= 0 || classes <= 0 || width <= 0) {
        return;
    }
    const unsigned int blocks = (static_cast<unsigned int>(batch) + 3U) / 4U;
    critic_head_c_fwd_kernel<float>
        <<<blocks, 128U, 0U, stream>>>(h1, w, b_w, out_f32, batch, width, classes);
}

void launch_critic_head_c_bwd_bf16(
    const float* d_out_f32,
    const __nv_bfloat16* h1,
    const __nv_bfloat16* w,
    __nv_bfloat16* d_h1,
    float* d_w_f32,
    float* d_b_f32,
    int batch,
    int width,
    int classes,
    cudaStream_t stream
) {
    if (batch <= 0 || classes <= 0 || width <= 0) {
        return;
    }
    if (d_h1 != nullptr && w != nullptr) {
        const dim3 grid_dx(
            (static_cast<unsigned int>(width) + 31U) / 32U,
            (static_cast<unsigned int>(batch) + 7U) / 8U
        );
        critic_head_c_bwd_dx_kernel<__nv_bfloat16>
            <<<grid_dx, dim3(32U, 8U), 0U, stream>>>(d_out_f32, w, d_h1, batch, width, classes);
    }
    if (d_w_f32 != nullptr && h1 != nullptr) {
        if (!detail::try_launch_g1_gate_proj_dw_bf16_wide(
                d_out_f32,
                h1,
                d_w_f32,
                batch,
                width,
                classes,
                stream
            )) {
            const dim3 grid_dw(
                (static_cast<unsigned int>(width) + 31U) / 32U,
                static_cast<unsigned int>(classes),
                (static_cast<unsigned int>(batch) + 63U) / 64U
            );
            g1_gate_proj_dw_kernel<__nv_bfloat16><<<grid_dw, dim3(32U, 8U), 0U, stream>>>(
                d_out_f32,
                h1,
                d_w_f32,
                batch,
                width,
                classes
            );
        }
    }
    if (d_b_f32 != nullptr) {
        const dim3 grid_db(
            (static_cast<unsigned int>(batch) + 511U) / 512U,
            static_cast<unsigned int>(classes)
        );
        critic_head_c_bwd_db_kernel<<<grid_db, 128U, 0U, stream>>>(
            d_out_f32,
            d_b_f32,
            batch,
            classes
        );
    }
}

void launch_critic_head_c_bwd_fp32(
    const float* d_out_f32,
    const float* h1,
    const float* w,
    float* d_h1,
    float* d_w_f32,
    float* d_b_f32,
    int batch,
    int width,
    int classes,
    cudaStream_t stream
) {
    if (batch <= 0 || classes <= 0 || width <= 0) {
        return;
    }
    if (d_h1 != nullptr && w != nullptr) {
        const dim3 grid_dx(
            (static_cast<unsigned int>(width) + 31U) / 32U,
            (static_cast<unsigned int>(batch) + 7U) / 8U
        );
        critic_head_c_bwd_dx_kernel<float>
            <<<grid_dx, dim3(32U, 8U), 0U, stream>>>(d_out_f32, w, d_h1, batch, width, classes);
    }
    if (d_w_f32 != nullptr && h1 != nullptr) {
        const dim3 grid_dw(
            (static_cast<unsigned int>(width) + 31U) / 32U,
            static_cast<unsigned int>(classes),
            (static_cast<unsigned int>(batch) + 63U) / 64U
        );
        g1_gate_proj_dw_kernel<float>
            <<<grid_dw, dim3(32U, 8U), 0U, stream>>>(d_out_f32, h1, d_w_f32, batch, width, classes);
    }
    if (d_b_f32 != nullptr) {
        const dim3 grid_db(
            (static_cast<unsigned int>(batch) + 511U) / 512U,
            static_cast<unsigned int>(classes)
        );
        critic_head_c_bwd_db_kernel<<<grid_db, 128U, 0U, stream>>>(
            d_out_f32,
            d_b_f32,
            batch,
            classes
        );
    }
}

}  // namespace hydra3::kernels
