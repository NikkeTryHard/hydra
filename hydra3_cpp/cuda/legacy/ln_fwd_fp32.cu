#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>

#include "detail/ln_common.cuh"
#include "hydra3/kernels.cuh"

namespace hydra3::kernels {

using namespace detail;

namespace {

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
    const float* res,
    const float* __restrict__ branch,
    float* res_out,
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
    float* ro = (res_out != nullptr) ? (res_out + off) : nullptr;
    float* yo = ln_out + off;
    float sum = 0.0f;
    for (int i = lane; i < width; i += 32) {
        const float v = rr[i] + br[i];
        if (ro != nullptr) {
            ro[i] = v;
        }
        sum += v;
    }
    const float inv_w = 1.0f / static_cast<float>(width);
    const float mean = warp_sum(sum) * inv_w;
    float var_sum = 0.0f;
    for (int i = lane; i < width; i += 32) {
        const float v = (ro != nullptr) ? ro[i] : (rr[i] + br[i]);
        const float d = v - mean;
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
        const float v = (ro != nullptr) ? ro[i] : (rr[i] + br[i]);
        yo[i] = (v - mean) * rstd * gamma[i] + beta[i];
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

}  // namespace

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

}  // namespace hydra3::kernels
