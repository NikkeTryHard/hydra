#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <stdexcept>

#include "hydra3/kernels.cuh"

namespace hydra3::kernels {

namespace {

// Exact FP32 reference attention kernel, used for parity checks and gradient checks.
template <int D, int S>
__global__ void __launch_bounds__(128) attn_fwd_qkv_fp32_kernel(
    const float* __restrict__ qkv,
    float* __restrict__ out,
    float* __restrict__ lse_out,
    int heads,
    float scale
) {
    __shared__ __align__(128) float sq[S * D];
    __shared__ __align__(128) float sk[S * D];
    __shared__ __align__(128) float sv[S * D];
    __shared__ __align__(128) float sp[S * S];

    const int lane = static_cast<int>(threadIdx.x);
    const int bh = static_cast<int>(blockIdx.x);
    const int b = bh / heads;
    const int h = bh - b * heads;
    const int width = heads * D;
    const std::size_t qkv_base = static_cast<std::size_t>(b) * static_cast<std::size_t>(S) *
        static_cast<std::size_t>(3 * width);
    const std::size_t h_off = static_cast<std::size_t>(h) * static_cast<std::size_t>(D);

    for (int i = lane; i < S * D; i += static_cast<int>(blockDim.x)) {
        const int r = i / D;
        const int c = i - r * D;
        const std::size_t row_base = qkv_base +
            static_cast<std::size_t>(r) * static_cast<std::size_t>(3 * width) + h_off +
            static_cast<std::size_t>(c);
        sq[i] = qkv[row_base];
        sk[i] = qkv[row_base + static_cast<std::size_t>(width)];
        sv[i] = qkv[row_base + static_cast<std::size_t>(2 * width)];
    }
    __syncthreads();

    for (int i = lane; i < S * S; i += static_cast<int>(blockDim.x)) {
        const int r = i / S;
        const int c = i - r * S;
        float acc = 0.0f;
        for (int k = 0; k < D; ++k) {
            acc += sq[r * D + k] * sk[c * D + k];
        }
        sp[i] = acc * scale;
    }
    __syncthreads();

    if (lane < S) {
        float* row = sp + lane * S;
        float mx = -INFINITY;
        for (int j = 0; j < S; ++j) {
            mx = fmaxf(mx, row[j]);
        }
        float sum = 0.0f;
        for (int j = 0; j < S; ++j) {
            const float e = expf(row[j] - mx);
            row[j] = e;
            sum += e;
        }
        if (lse_out != nullptr) {
            lse_out
                [static_cast<std::size_t>(bh) * static_cast<std::size_t>(S) +
                 static_cast<std::size_t>(lane)] = mx + logf(sum);
        }
        const float inv = 1.0f / sum;
        for (int j = 0; j < S; ++j) {
            row[j] *= inv;
        }
    }
    __syncthreads();

    const std::size_t out_base = static_cast<std::size_t>(b) * static_cast<std::size_t>(S) *
            static_cast<std::size_t>(width) +
        h_off;
    for (int i = lane; i < S * D; i += static_cast<int>(blockDim.x)) {
        const int r = i / D;
        const int c = i - r * D;
        float acc = 0.0f;
        for (int j = 0; j < S; ++j) {
            acc += sp[r * S + j] * sv[j * D + c];
        }
        out[out_base + static_cast<std::size_t>(r) * static_cast<std::size_t>(width) +
            static_cast<std::size_t>(c)] = acc;
    }
}

// Exact FP32 reference attention backward pass, used for parity checks and
// finite-difference gradient checks.
template <int D, int S>
__global__ void __launch_bounds__(128) attn_bwd_qkv_fp32_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ dout,
    const float* __restrict__ lse,
    float* __restrict__ dqkv,
    int heads,
    float scale
) {
    __shared__ __align__(128) float sq[S * D];
    __shared__ __align__(128) float sk[S * D];
    __shared__ __align__(128) float sdo[S * D];
    __shared__ __align__(128) float sp[S * S];
    __shared__ __align__(128) float sds[S * S];
    __shared__ float lse_s[S];

    const int lane = static_cast<int>(threadIdx.x);
    const int bh = static_cast<int>(blockIdx.x);
    const int b = bh / heads;
    const int h = bh - b * heads;
    const int width = heads * D;
    const std::size_t qkv_base = static_cast<std::size_t>(b) * static_cast<std::size_t>(S) *
        static_cast<std::size_t>(3 * width);
    const std::size_t do_base =
        static_cast<std::size_t>(b) * static_cast<std::size_t>(S) * static_cast<std::size_t>(width);
    const std::size_t h_off = static_cast<std::size_t>(h) * static_cast<std::size_t>(D);

    if (lane < S) {
        lse_s[lane] =
            lse[static_cast<std::size_t>(bh) * static_cast<std::size_t>(S) +
                static_cast<std::size_t>(lane)];
    }
    for (int i = lane; i < S * D; i += static_cast<int>(blockDim.x)) {
        const int r = i / D;
        const int c = i - r * D;
        const std::size_t rbase = qkv_base +
            static_cast<std::size_t>(r) * static_cast<std::size_t>(3 * width) + h_off +
            static_cast<std::size_t>(c);
        sq[i] = qkv[rbase];
        sk[i] = qkv[rbase + static_cast<std::size_t>(width)];
        sdo[i] = dout
            [do_base + static_cast<std::size_t>(r) * static_cast<std::size_t>(width) + h_off +
             static_cast<std::size_t>(c)];
    }
    __syncthreads();

    for (int i = lane; i < S * S; i += static_cast<int>(blockDim.x)) {
        const int r = i / S;
        const int c = i - r * S;
        const std::size_t v_row = qkv_base +
            static_cast<std::size_t>(c) * static_cast<std::size_t>(3 * width) +
            static_cast<std::size_t>(2 * width) + h_off;
        float s_acc = 0.0f;
        float dp_acc = 0.0f;
        for (int k = 0; k < D; ++k) {
            s_acc += sq[r * D + k] * sk[c * D + k];
            dp_acc += sdo[r * D + k] * qkv[v_row + static_cast<std::size_t>(k)];
        }
        sp[i] = expf(s_acc * scale - lse_s[r]);
        sds[i] = dp_acc;
    }
    __syncthreads();

    if (lane < S) {
        float dot = 0.0f;
        for (int j = 0; j < S; ++j) {
            dot += sp[lane * S + j] * sds[lane * S + j];
        }
        for (int j = 0; j < S; ++j) {
            sds[lane * S + j] = sp[lane * S + j] * (sds[lane * S + j] - dot) * scale;
        }
    }
    __syncthreads();

    for (int i = lane; i < S * D; i += static_cast<int>(blockDim.x)) {
        const int r = i / D;
        const int c = i - r * D;
        float dq = 0.0f;
        float dk = 0.0f;
        float dv = 0.0f;
        for (int j = 0; j < S; ++j) {
            dq += sds[r * S + j] * sk[j * D + c];
            dk += sds[j * S + r] * sq[j * D + c];
            dv += sp[j * S + r] * sdo[j * D + c];
        }
        const std::size_t rbase = qkv_base +
            static_cast<std::size_t>(r) * static_cast<std::size_t>(3 * width) + h_off +
            static_cast<std::size_t>(c);
        dqkv[rbase] = dq;
        dqkv[rbase + static_cast<std::size_t>(width)] = dk;
        dqkv[rbase + static_cast<std::size_t>(2 * width)] = dv;
    }
}

}  // namespace

void launch_attn_fwd_qkv_fp32(
    const float* qkv,
    float* out,
    float* lse_out,
    int batch,
    int seq_len,
    int heads,
    int head_dim,
    cudaStream_t stream
) {
    if (batch <= 0) {
        return;
    }
    const unsigned int grid = static_cast<unsigned int>(batch * heads);
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    if (seq_len == 39 && head_dim == 32) {
        attn_fwd_qkv_fp32_kernel<32, 39><<<grid, 128, 0, stream>>>(qkv, out, lse_out, heads, scale);
    } else if (seq_len == 39 && head_dim == 64) {
        attn_fwd_qkv_fp32_kernel<64, 39><<<grid, 128, 0, stream>>>(qkv, out, lse_out, heads, scale);
    } else {
        throw std::invalid_argument("Unsupported FP32 attention geometry");
    }
}

void launch_attn_bwd_qkv_fp32(
    const float* qkv,
    const float* dout,
    const float* lse,
    float* dqkv,
    int batch,
    int seq_len,
    int heads,
    int head_dim,
    cudaStream_t stream
) {
    if (batch <= 0) {
        return;
    }
    const unsigned int grid = static_cast<unsigned int>(batch * heads);
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    if (seq_len == 39 && head_dim == 32) {
        attn_bwd_qkv_fp32_kernel<32, 39>
            <<<grid, 128, 0, stream>>>(qkv, dout, lse, dqkv, heads, scale);
    } else if (seq_len == 39 && head_dim == 64) {
        attn_bwd_qkv_fp32_kernel<64, 39>
            <<<grid, 128, 0, stream>>>(qkv, dout, lse, dqkv, heads, scale);
    } else {
        throw std::invalid_argument("Unsupported FP32 attention backward geometry");
    }
}

}  // namespace hydra3::kernels
