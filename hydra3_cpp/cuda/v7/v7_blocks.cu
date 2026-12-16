#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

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

struct F8 {
    float v0, v1, v2, v3, v4, v5, v6, v7;
};

__device__ __forceinline__ void fma8_bf16(const detail::Bf16x8& v, float a, F8& r) {
    detail::fma8_from_bf16(v, a, r.v0, r.v1, r.v2, r.v3, r.v4, r.v5, r.v6, r.v7);
}

inline unsigned int ceil_div_u(int n, unsigned int d) noexcept {
    return (static_cast<unsigned int>(n) + d - 1U) / d;
}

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
    const auto w_u = static_cast<std::size_t>(width);
    const auto hd_u = static_cast<std::size_t>(hd);
    const auto row_u = static_cast<std::size_t>(row);
    const std::size_t row_off = row_u * w_u;
    const bool emit_fp8 = (attn_o_fp8_out != nullptr);
    const float inv_scale = emit_fp8 ? *d_inv_scale : 0.0f;
    float local_max = 0.0f;

    for (int h = 0; h < heads; ++h) {
        const auto h_u = static_cast<std::size_t>(h);
        const std::size_t w_off = h_u * w_u;
        float dot = 0.0f;
        for (int col = lane; col < width; col += 32) {
            const auto c_u = static_cast<std::size_t>(col);
            dot += __bfloat162float(x_in[row_off + c_u]) * __bfloat162float(w_gate[w_off + c_u]);
        }
        dot = warp_sum(dot);
        const float bias = (b_gate != nullptr) ? __bfloat162float(b_gate[h]) : 0.0f;
        const float g = 1.0f / (1.0f + expf(-(dot + bias)));
        if (lane == 0 && gate_probs_out != nullptr) {
            gate_probs_out[row_u * static_cast<std::size_t>(heads) + h_u] = g;
        }
        const std::size_t h_off = row_off + h_u * hd_u;
        for (int k = lane; k < hd; k += 32) {
            const auto k_u = static_cast<std::size_t>(k);
            const float val = __bfloat162float(attn_o_pre[h_off + k_u]) * g;
            if (attn_o_out != nullptr) {
                attn_o_out[h_off + k_u] = __float2bfloat16(val);
            }
            if (emit_fp8) {
                const __nv_fp8_e4m3 q(val * inv_scale);
                attn_o_fp8_out[h_off + k_u] = q.__x;
                local_max = fmaxf(local_max, fabsf(val));
            }
        }
    }
    if (emit_fp8) {
        local_max = warp_max_ln(local_max);
        if (lane == 0 && d_amax_cur != nullptr && isfinite(local_max)) {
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
    const auto w_u = static_cast<std::size_t>(width);
    const auto hd_u = static_cast<std::size_t>(hd);
    const auto row_u = static_cast<std::size_t>(row);
    const std::size_t row_off = row_u * w_u;

    for (int h = 0; h < heads; ++h) {
        const auto h_u = static_cast<std::size_t>(h);
        const std::size_t w_off = h_u * w_u;
        float dot = 0.0f;
        for (int col = lane; col < width; col += 32) {
            const auto c_u = static_cast<std::size_t>(col);
            dot += x_in[row_off + c_u] * w_gate[w_off + c_u];
        }
        dot = warp_sum(dot);
        const float bias = (b_gate != nullptr) ? b_gate[h] : 0.0f;
        const float g = 1.0f / (1.0f + expf(-(dot + bias)));
        if (lane == 0 && gate_probs_out != nullptr) {
            gate_probs_out[row_u * static_cast<std::size_t>(heads) + h_u] = g;
        }
        const std::size_t h_off = row_off + h_u * hd_u;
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
    const int h = col / (width / heads);
    const auto row_u = static_cast<std::size_t>(row);
    const float g =
        gate_probs[row_u * static_cast<std::size_t>(heads) + static_cast<std::size_t>(h)];
    const std::size_t idx = row_u * static_cast<std::size_t>(width) + static_cast<std::size_t>(col);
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
        const auto row_u = static_cast<std::size_t>(row);
        const auto h_u = static_cast<std::size_t>(h);
        const std::size_t g_idx = row_u * static_cast<std::size_t>(heads) + h_u;
        const float g = gate_probs[g_idx];
        const std::size_t h_off =
            row_u * static_cast<std::size_t>(width) + h_u * static_cast<std::size_t>(hd);
        float dg = 0.0f;
        for (int k = lane; k < hd; k += 32) {
            const auto k_u = static_cast<std::size_t>(k);
            const float dy_v = load_elem_f32(d_y[h_off + k_u]);
            dg += dy_v * load_elem_f32(attn_o_pre[h_off + k_u]);
            d_attn_o_pre_out[h_off + k_u] = store_elem_t<T>(dy_v * g);
        }
        dg = warp_sum(dg);
        if (lane == 0) {
            dz_val = dg * g * (1.0f - g);
            d_z_out[g_idx] = dz_val;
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
    const auto w_u = static_cast<std::size_t>(width);
    const auto c_u = static_cast<std::size_t>(col);
    const std::size_t z_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(heads);
    float acc = 0.0f;
    for (int h = 0; h < heads; ++h) {
        acc += d_z[z_off + static_cast<std::size_t>(h)] *
            load_elem_f32(w_gate[static_cast<std::size_t>(h) * w_u + c_u]);
    }
    const std::size_t idx = static_cast<std::size_t>(row) * w_u + c_u;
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
    const auto w_u = static_cast<std::size_t>(width);
    const auto h_u = static_cast<std::size_t>(h);
    const auto c_u = static_cast<std::size_t>(col);

    float acc = 0.0f;
    if (col < width) {
        const auto hs_u = static_cast<std::size_t>(heads);
        for (int r = r_begin + ty; r < r_end; r += 8) {
            const auto r_u = static_cast<std::size_t>(r);
            acc += d_z[r_u * hs_u + h_u] * load_elem_f32(x_in[r_u * w_u + c_u]);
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
            atomicAdd(&d_w_gate_f32[h_u * w_u + c_u], sum);
        }
    }
}

template <typename T, bool kBf16Vec8C4 = false>
__global__ __launch_bounds__(128, 8) void critic_head_c_fwd_kernel(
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
    const auto w_u = static_cast<std::size_t>(width);
    const auto b_u = static_cast<std::size_t>(b);
    const T* h_row = h1 + b_u * w_u;
    if constexpr (std::is_same_v<T, __nv_bfloat16> && kBf16Vec8C4) {
        const int w8 = width >> 3;
        float d0 = 0.0f;
        float d1 = 0.0f;
        float d2 = 0.0f;
        float d3 = 0.0f;
        for (int c8 = lane; c8 < w8; c8 += 32) {
            const auto col = static_cast<std::size_t>(c8 << 3);
            const detail::Bf16x8 hv = detail::load_bf16x8(h_row + col);
            d0 += detail::dot8(hv, detail::load_bf16x8(w + 0U * w_u + col));
            d1 += detail::dot8(hv, detail::load_bf16x8(w + 1U * w_u + col));
            d2 += detail::dot8(hv, detail::load_bf16x8(w + 2U * w_u + col));
            d3 += detail::dot8(hv, detail::load_bf16x8(w + 3U * w_u + col));
        }
        d0 = warp_sum(d0);
        d1 = warp_sum(d1);
        d2 = warp_sum(d2);
        d3 = warp_sum(d3);
        if (lane == 0) {
            const auto ob = b_u * 4U;
            out_f32[ob + 0U] = d0 + ((b_w != nullptr) ? __bfloat162float(b_w[0]) : 0.0f);
            out_f32[ob + 1U] = d1 + ((b_w != nullptr) ? __bfloat162float(b_w[1]) : 0.0f);
            out_f32[ob + 2U] = d2 + ((b_w != nullptr) ? __bfloat162float(b_w[2]) : 0.0f);
            out_f32[ob + 3U] = d3 + ((b_w != nullptr) ? __bfloat162float(b_w[3]) : 0.0f);
        }
        return;
    }
    const auto cls_u = static_cast<std::size_t>(classes);
    if constexpr (std::is_same_v<T, __nv_bfloat16> && !kBf16Vec8C4) {
        if ((width & 7) == 0 && ((reinterpret_cast<std::uintptr_t>(h1) & 15U) == 0U) &&
            ((reinterpret_cast<std::uintptr_t>(w) & 15U) == 0U)) {
            const int w8 = width >> 3;
            for (int c = 0; c < classes; ++c) {
                const __nv_bfloat16* w_row = w + static_cast<std::size_t>(c) * w_u;
                float dot = 0.0f;
                for (int c8 = lane; c8 < w8; c8 += 32) {
                    const auto col = static_cast<std::size_t>(c8 << 3);
                    dot += detail::dot8(
                        detail::load_bf16x8(h_row + col),
                        detail::load_bf16x8(w_row + col)
                    );
                }
                dot = warp_sum(dot);
                if (lane == 0) {
                    out_f32[b_u * cls_u + static_cast<std::size_t>(c)] =
                        dot + ((b_w != nullptr) ? __bfloat162float(b_w[c]) : 0.0f);
                }
            }
            return;
        }
    }
    for (int c = 0; c < classes; ++c) {
        const T* w_row = w + static_cast<std::size_t>(c) * w_u;
        float dot = 0.0f;
        for (int col = lane; col < width; col += 32) {
            dot += load_elem_f32(h_row[col]) * load_elem_f32(w_row[col]);
        }
        dot = warp_sum(dot);
        if (lane == 0) {
            out_f32[b_u * cls_u + static_cast<std::size_t>(c)] =
                dot + ((b_w != nullptr) ? load_elem_f32(b_w[c]) : 0.0f);
        }
    }
}

__global__ __launch_bounds__(128) void critic_head_c_bwd_dx_bf16_vec8_kernel(
    const float* __restrict__ d_out_f32,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ d_h1,
    int batch,
    int width,
    int classes
) {
    const int b = static_cast<int>(blockIdx.x) * 2 + (static_cast<int>(threadIdx.x) >> 6);
    if (b >= batch) {
        return;
    }
    const int lane64 = static_cast<int>(threadIdx.x) & 63;
    const int w8 = width >> 3;
    const auto w_u = static_cast<std::size_t>(width);
    const std::size_t o_off = static_cast<std::size_t>(b) * static_cast<std::size_t>(classes);
    __nv_bfloat16* dst_row = d_h1 + static_cast<std::size_t>(b) * w_u;
    for (int c8 = lane64; c8 < w8; c8 += 64) {
        const auto col = static_cast<std::size_t>(c8 << 3);
        F8 r{};
        if (classes == 4) {
            fma8_bf16(detail::load_bf16x8(w + 0U * w_u + col), d_out_f32[o_off + 0U], r);
            fma8_bf16(detail::load_bf16x8(w + 1U * w_u + col), d_out_f32[o_off + 1U], r);
            fma8_bf16(detail::load_bf16x8(w + 2U * w_u + col), d_out_f32[o_off + 2U], r);
            fma8_bf16(detail::load_bf16x8(w + 3U * w_u + col), d_out_f32[o_off + 3U], r);
        } else {
            for (int c = 0; c < classes; ++c) {
                const auto cu = static_cast<std::size_t>(c);
                fma8_bf16(detail::load_bf16x8(w + cu * w_u + col), d_out_f32[o_off + cu], r);
            }
        }
        detail::store_bf16x8(dst_row + col, r.v0, r.v1, r.v2, r.v3, r.v4, r.v5, r.v6, r.v7);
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
    const auto w_u = static_cast<std::size_t>(width);
    const auto c_u = static_cast<std::size_t>(col);
    const std::size_t o_off = static_cast<std::size_t>(b) * static_cast<std::size_t>(classes);
    float acc = 0.0f;
    for (int c = 0; c < classes; ++c) {
        acc += d_out_f32[o_off + static_cast<std::size_t>(c)] *
            load_elem_f32(w[static_cast<std::size_t>(c) * w_u + c_u]);
    }
    d_h1[static_cast<std::size_t>(b) * w_u + c_u] = store_elem_t<T>(acc);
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
    const auto cls_u = static_cast<std::size_t>(classes);
    const auto c_u = static_cast<std::size_t>(c);
    float sum = 0.0f;
    for (int r = r0 + tid; r < r_end; r += static_cast<int>(blockDim.x)) {
        sum += d_out_f32[static_cast<std::size_t>(r) * cls_u + c_u];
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

void launch_critic_db(const float* d_out, float* d_b, int batch, int classes, cudaStream_t stream) {
    const dim3 g(ceil_div_u(batch, 512U), static_cast<unsigned int>(classes));
    critic_head_c_bwd_db_kernel<<<g, 128U, 0U, stream>>>(d_out, d_b, batch, classes);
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
    g1_attn_gate_fwd_bf16_kernel<<<ceil_div_u(rows, 4U), 128U, 0U, stream>>>(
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
    g1_attn_gate_fwd_fp32_kernel<<<ceil_div_u(rows, 4U), 128U, 0U, stream>>>(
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
    const dim3 grid(static_cast<unsigned int>(rows), ceil_div_u(width, 256U));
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
    const dim3 grid(static_cast<unsigned int>(rows), ceil_div_u(width, 256U));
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
    const dim3 grid(ceil_div_u(rows, 4U), static_cast<unsigned int>(heads));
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
    const dim3 grid(ceil_div_u(rows, 4U), static_cast<unsigned int>(heads));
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
    const dim3 g(ceil_div_u(width, 32U), static_cast<unsigned int>(heads), ceil_div_u(rows, 64U));
    g1_gate_proj_dw_kernel<__nv_bfloat16>
        <<<g, dim3(32U, 8U), 0U, stream>>>(d_z, x_in, d_w_gate_f32, rows, width, heads);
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
    if (d_x_in_inout != nullptr && w_gate != nullptr &&
        !detail::try_launch_g1_gate_proj_dx_bf16_wide(
            d_z,
            w_gate,
            d_x_in_inout,
            rows,
            width,
            heads,
            stream
        )) {
        const dim3 g(ceil_div_u(width, 32U), ceil_div_u(rows, 8U));
        g1_gate_proj_dx_kernel<__nv_bfloat16>
            <<<g, dim3(32U, 8U), 0U, stream>>>(d_z, w_gate, d_x_in_inout, rows, width, heads);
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
        const dim3 g(ceil_div_u(width, 32U), ceil_div_u(rows, 8U));
        g1_gate_proj_dx_kernel<float>
            <<<g, dim3(32U, 8U), 0U, stream>>>(d_z, w_gate, d_x_in_inout, rows, width, heads);
    }
    if (d_w_gate_f32 != nullptr && x_in != nullptr) {
        const dim3 g(
            ceil_div_u(width, 32U),
            static_cast<unsigned int>(heads),
            ceil_div_u(rows, 64U)
        );
        g1_gate_proj_dw_kernel<float>
            <<<g, dim3(32U, 8U), 0U, stream>>>(d_z, x_in, d_w_gate_f32, rows, width, heads);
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
    if (classes == 4 && (width & 7) == 0 && detail::ptr_aligned16(h1) && detail::ptr_aligned16(w)) {
        critic_head_c_fwd_kernel<__nv_bfloat16, true><<<ceil_div_u(batch, 4U), 128U, 0U, stream>>>(
            h1,
            w,
            b_w,
            out_f32,
            batch,
            width,
            classes
        );
        return;
    }
    critic_head_c_fwd_kernel<__nv_bfloat16, false>
        <<<ceil_div_u(batch, 4U), 128U, 0U, stream>>>(h1, w, b_w, out_f32, batch, width, classes);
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
    critic_head_c_fwd_kernel<float>
        <<<ceil_div_u(batch, 4U), 128U, 0U, stream>>>(h1, w, b_w, out_f32, batch, width, classes);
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
        if ((width & 7) == 0 && detail::ptr_aligned16(w) && detail::ptr_aligned16(d_h1)) {
            critic_head_c_bwd_dx_bf16_vec8_kernel<<<ceil_div_u(batch, 2U), 128U, 0U, stream>>>(
                d_out_f32,
                w,
                d_h1,
                batch,
                width,
                classes
            );
        } else {
            const dim3 g(ceil_div_u(width, 32U), ceil_div_u(batch, 8U));
            critic_head_c_bwd_dx_kernel<__nv_bfloat16>
                <<<g, dim3(32U, 8U), 0U, stream>>>(d_out_f32, w, d_h1, batch, width, classes);
        }
    }
    if (d_w_f32 != nullptr && h1 != nullptr &&
        !detail::try_launch_g1_gate_proj_dw_bf16_wide(
            d_out_f32,
            h1,
            d_w_f32,
            batch,
            width,
            classes,
            stream
        )) {
        const dim3 g(
            ceil_div_u(width, 32U),
            static_cast<unsigned int>(classes),
            ceil_div_u(batch, 64U)
        );
        g1_gate_proj_dw_kernel<__nv_bfloat16>
            <<<g, dim3(32U, 8U), 0U, stream>>>(d_out_f32, h1, d_w_f32, batch, width, classes);
    }
    if (d_b_f32 != nullptr) {
        launch_critic_db(d_out_f32, d_b_f32, batch, classes, stream);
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
        const dim3 g(ceil_div_u(width, 32U), ceil_div_u(batch, 8U));
        critic_head_c_bwd_dx_kernel<float>
            <<<g, dim3(32U, 8U), 0U, stream>>>(d_out_f32, w, d_h1, batch, width, classes);
    }
    if (d_w_f32 != nullptr && h1 != nullptr) {
        const dim3 g(
            ceil_div_u(width, 32U),
            static_cast<unsigned int>(classes),
            ceil_div_u(batch, 64U)
        );
        g1_gate_proj_dw_kernel<float>
            <<<g, dim3(32U, 8U), 0U, stream>>>(d_out_f32, h1, d_w_f32, batch, width, classes);
    }
    if (d_b_f32 != nullptr) {
        launch_critic_db(d_out_f32, d_b_f32, batch, classes, stream);
    }
}

}  // namespace hydra3::kernels
