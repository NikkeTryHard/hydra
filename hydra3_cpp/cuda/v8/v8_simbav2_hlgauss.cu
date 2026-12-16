#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "detail/v8_opt_common.cuh"
#include "hydra3/kernels/v8_arch_dispatch.cuh"
#include "hydra3/kernels/v8_heads_opt.cuh"

namespace hydra3::kernels::v8 {

namespace {

constexpr unsigned int kFullMask = 0xFFFFFFFFU;
constexpr int kBlockThreads = 256;
constexpr int kWarpsPerBlock = kBlockThreads / 32;
constexpr int kSimbaSmemWidth = 768;

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(kFullMask, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(kFullMask, val, offset));
    }
    return val;
}

}  // namespace

__global__ void __launch_bounds__(kBlockThreads, 4) v8_simbav2_block_fwd_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ residual_in,
    const float* __restrict__ alpha_f32,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ rstd_out,
    int batch,
    int width,
    float eps,
    float lerp_alpha_init
) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= batch) {
        return;
    }
    __shared__ float s_y[kSimbaSmemWidth];
    __shared__ float s_warp[kWarpsPerBlock];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float alpha = (alpha_f32 != nullptr) ? alpha_f32[0] : lerp_alpha_init;
    const float one_minus_a = 1.0f - alpha;
    const std::size_t row_off = static_cast<std::size_t>(b) * static_cast<std::size_t>(width);

    float local_sq = 0.0f;
    for (int j = tid; j < width; j += kBlockThreads) {
        const float x = __bfloat162float(x_in[row_off + static_cast<std::size_t>(j)]);
        const float r = __bfloat162float(residual_in[row_off + static_cast<std::size_t>(j)]);
        const float y = one_minus_a * x + alpha * r;
        if (j < kSimbaSmemWidth) {
            s_y[j] = y;
        }
        local_sq += y * y;
    }
    local_sq = warp_reduce_sum(local_sq);
    if (lane == 0) {
        s_warp[warp] = local_sq;
    }
    __syncthreads();

    float total_sq = (tid < kWarpsPerBlock) ? s_warp[tid] : 0.0f;
    if (warp == 0) {
        total_sq = warp_reduce_sum(total_sq);
        if (lane == 0) {
            s_warp[0] = rsqrtf(total_sq + eps);
        }
    }
    __syncthreads();

    const float rstd = s_warp[0];
    if (tid == 0 && rstd_out != nullptr) {
        rstd_out[b] = rstd;
    }
    for (int j = tid; j < width; j += kBlockThreads) {
        float y = 0.0f;
        if (j < kSimbaSmemWidth) {
            y = s_y[j];
        } else {
            const float x = __bfloat162float(x_in[row_off + static_cast<std::size_t>(j)]);
            const float r = __bfloat162float(residual_in[row_off + static_cast<std::size_t>(j)]);
            y = one_minus_a * x + alpha * r;
        }
        out[row_off + static_cast<std::size_t>(j)] = __float2bfloat16(y * rstd);
    }
}

__global__ void __launch_bounds__(kBlockThreads, 4) v8_simbav2_block_bwd_kernel(
    const __nv_bfloat16* __restrict__ d_out,
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ residual_in,
    const float* __restrict__ alpha_f32,
    const float* __restrict__ rstd_in,
    __nv_bfloat16* __restrict__ d_x_out,
    __nv_bfloat16* __restrict__ d_residual_out,
    float* __restrict__ d_alpha_f32_out,
    int batch,
    int width,
    float lerp_alpha_init
) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= batch) {
        return;
    }
    __shared__ float s_yhat[kSimbaSmemWidth];
    __shared__ float s_warp[kWarpsPerBlock];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float alpha = (alpha_f32 != nullptr) ? alpha_f32[0] : lerp_alpha_init;
    const float one_minus_a = 1.0f - alpha;
    const float rstd = rstd_in[b];
    const std::size_t row_off = static_cast<std::size_t>(b) * static_cast<std::size_t>(width);

    float local_dot = 0.0f;
    for (int j = tid; j < width; j += kBlockThreads) {
        const std::size_t idx = row_off + static_cast<std::size_t>(j);
        const float x = __bfloat162float(x_in[idx]);
        const float r = __bfloat162float(residual_in[idx]);
        const float dy = __bfloat162float(d_out[idx]);
        const float yhat = (one_minus_a * x + alpha * r) * rstd;
        if (j < kSimbaSmemWidth) {
            s_yhat[j] = yhat;
        }
        local_dot += dy * yhat;
    }
    local_dot = warp_reduce_sum(local_dot);
    if (lane == 0) {
        s_warp[warp] = local_dot;
    }
    __syncthreads();

    float total_dot = (tid < kWarpsPerBlock) ? s_warp[tid] : 0.0f;
    if (warp == 0) {
        total_dot = warp_reduce_sum(total_dot);
        if (lane == 0) {
            s_warp[0] = total_dot;
        }
    }
    __syncthreads();

    const float dot_val = s_warp[0];
    __syncthreads();
    float local_da = 0.0f;
    for (int j = tid; j < width; j += kBlockThreads) {
        const std::size_t idx = row_off + static_cast<std::size_t>(j);
        const float x = __bfloat162float(x_in[idx]);
        const float r = __bfloat162float(residual_in[idx]);
        const float dy = __bfloat162float(d_out[idx]);
        const float yhat =
            (j < kSimbaSmemWidth) ? s_yhat[j] : ((one_minus_a * x + alpha * r) * rstd);
        const float d_yraw = rstd * (dy - yhat * dot_val);
        if (d_x_out != nullptr) {
            d_x_out[idx] = __float2bfloat16(one_minus_a * d_yraw);
        }
        if (d_residual_out != nullptr) {
            d_residual_out[idx] = __float2bfloat16(alpha * d_yraw);
        }
        local_da += d_yraw * (r - x);
    }

    if (d_alpha_f32_out != nullptr) {
        local_da = warp_reduce_sum(local_da);
        if (lane == 0) {
            s_warp[warp] = local_da;
        }
        __syncthreads();
        if (warp == 0) {
            float tot_da = (lane < kWarpsPerBlock) ? s_warp[lane] : 0.0f;
            tot_da = warp_reduce_sum(tot_da);
            if (lane == 0 && tot_da != 0.0f) {
                atomicAdd(d_alpha_f32_out, tot_da);
            }
        }
    }
}

__global__ void __launch_bounds__(kBlockThreads, 4) v8_simbav2_weight_l2_proj_kernel(
    float* __restrict__ w_f32,
    __nv_bfloat16* __restrict__ w_bf16_opt,
    int rows,
    int cols,
    float eps,
    const std::uint32_t* __restrict__ nonfinite_dev_opt
) {
    if (nonfinite_dev_opt != nullptr && *nonfinite_dev_opt != 0U) {
        return;
    }
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows) {
        return;
    }
    __shared__ float s_warp[kWarpsPerBlock];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::size_t base = static_cast<std::size_t>(r) * static_cast<std::size_t>(cols);

    float sq = 0.0f;
    for (int c = tid; c < cols; c += kBlockThreads) {
        const float w = w_f32[base + static_cast<std::size_t>(c)];
        sq += w * w;
    }
    sq = warp_reduce_sum(sq);
    if (lane == 0) {
        s_warp[warp] = sq;
    }
    __syncthreads();

    if (warp == 0) {
        float tot = (lane < kWarpsPerBlock) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) {
            s_warp[0] = rsqrtf(tot + eps);
        }
    }
    __syncthreads();

    const float inv_norm = s_warp[0];
    for (int c = tid; c < cols; c += kBlockThreads) {
        const std::size_t idx = base + static_cast<std::size_t>(c);
        const float w_proj = w_f32[idx] * inv_norm;
        w_f32[idx] = w_proj;
        if (w_bf16_opt != nullptr) {
            w_bf16_opt[idx] = __float2bfloat16(w_proj);
        }
    }
}

// 1 warp (32 lanes) handles 1 batch row for any runtime 1 <= num_bins <= 32
// (31-bin terminal margin [-30k,+60k] AND 21-bin B3 kyoku delta [-24k,+24k]).
__global__ void __launch_bounds__(kBlockThreads, 4) v8_hl_gauss_loss_bwd_kernel(
    const float* __restrict__ logits_f32,
    const float* __restrict__ targets_f32,
    const float* __restrict__ weights_opt,
    float* __restrict__ d_logits_f32,
    float* __restrict__ d_loss_sum,
    int batch,
    int num_bins,
    float v_min,
    float v_max,
    float sigma,
    float loss_weight
) {
    __shared__ float s_w[kWarpsPerBlock];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float inv_denom = (batch > 0) ? (1.0f / static_cast<float>(batch)) : 0.0f;
    if (weights_opt != nullptr) {
        float w_loc = 0.0f;
        for (int i = tid; i < batch; i += kBlockThreads) {
            w_loc += fmaxf(weights_opt[i], 0.0f);
        }
        w_loc = warp_reduce_sum(w_loc);
        if (lane == 0) {
            s_w[warp] = w_loc;
        }
        __syncthreads();
        if (warp == 0) {
            float w_tot = (lane < kWarpsPerBlock) ? s_w[lane] : 0.0f;
            w_tot = warp_reduce_sum(w_tot);
            if (lane == 0) {
                s_w[0] = (w_tot > 0.0f) ? (1.0f / w_tot) : 0.0f;
            }
        }
        __syncthreads();
        inv_denom = s_w[0];
    }
    const int b = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp;
    if (b >= batch || num_bins <= 0 || num_bins > detail::kMaxHlGaussBins) {
        return;
    }

    const std::size_t off = static_cast<std::size_t>(b) * static_cast<std::size_t>(num_bins);
    const bool active = (lane < num_bins);
    const float z = active ? logits_f32[off + static_cast<std::size_t>(lane)] : -INFINITY;
    const float mx = warp_reduce_max(z);
    const float ex = active ? expf(z - mx) : 0.0f;
    const float se = warp_reduce_sum(ex);
    const float lse = mx + logf(fmaxf(se, 1.0e-30f));
    const float p_pred = active ? (ex / fmaxf(se, 1.0e-30f)) : 0.0f;

    const float p_tgt = active
        ? detail::hl_gauss_bin_prob(lane, num_bins, targets_f32[b], v_min, v_max, sigma)
        : 0.0f;
    const float row_w = (weights_opt != nullptr) ? fmaxf(weights_opt[b], 0.0f) : 1.0f;
    const float ce_part = active ? (-p_tgt * (z - lse)) : 0.0f;
    const float ce = warp_reduce_sum(ce_part);
    const float scale = loss_weight * row_w * inv_denom;

    if (active && d_logits_f32 != nullptr) {
        d_logits_f32[off + static_cast<std::size_t>(lane)] = scale * (p_pred - p_tgt);
    }
    if (lane == 0 && d_loss_sum != nullptr) {
        const float contrib = scale * ce;
        if (contrib != 0.0f) {
            atomicAdd(d_loss_sum, contrib);
        }
    }
}

void launch_v8_simbav2_block_fwd(
    const SimBaV2Config& cfg,
    const SimBaV2FwdViews& v,
    cudaStream_t s
) {
    if (cfg.batch <= 0 || cfg.width <= 0 || v.x_in == nullptr || v.residual_in == nullptr ||
        v.out == nullptr) {
        return;
    }
    v8_simbav2_block_fwd_kernel<<<static_cast<unsigned int>(cfg.batch), kBlockThreads, 0, s>>>(
        v.x_in,
        v.residual_in,
        v.alpha_f32,
        v.out,
        v.rstd_out,
        cfg.batch,
        cfg.width,
        cfg.eps,
        cfg.lerp_alpha_init
    );
}

void launch_v8_simbav2_block_bwd(
    const SimBaV2Config& cfg,
    const SimBaV2BwdViews& v,
    cudaStream_t s
) {
    if (cfg.batch <= 0 || cfg.width <= 0 || v.d_out == nullptr || v.x_in == nullptr ||
        v.residual_in == nullptr || v.rstd == nullptr) {
        return;
    }
    v8_simbav2_block_bwd_kernel<<<static_cast<unsigned int>(cfg.batch), kBlockThreads, 0, s>>>(
        v.d_out,
        v.x_in,
        v.residual_in,
        v.alpha_f32,
        v.rstd,
        v.d_x_out,
        v.d_residual_out,
        v.d_alpha_f32_out,
        cfg.batch,
        cfg.width,
        cfg.lerp_alpha_init
    );
}

void launch_v8_simbav2_weight_l2_proj(
    int rows,
    int cols,
    float* w_f32,
    __nv_bfloat16* w_bf16_opt,
    float eps,
    cudaStream_t stream,
    const std::uint32_t* nonfinite_dev_opt
) {
    if (rows <= 0 || cols <= 0 || w_f32 == nullptr) {
        return;
    }
    v8_simbav2_weight_l2_proj_kernel<<<static_cast<unsigned int>(rows), kBlockThreads, 0, stream>>>(
        w_f32,
        w_bf16_opt,
        rows,
        cols,
        eps,
        nonfinite_dev_opt
    );
}

void launch_v8_hl_gauss_loss_bwd(
    const HlGaussConfig& cfg,
    const float* logits_f32,
    const float* targets_f32,
    const float* weights_opt,
    float* d_logits_f32,
    float* d_loss_sum,
    cudaStream_t stream
) {
    if (cfg.batch <= 0 || cfg.num_bins <= 0 || cfg.num_bins > detail::kMaxHlGaussBins ||
        logits_f32 == nullptr || targets_f32 == nullptr) {
        return;
    }
    const unsigned int blocks =
        static_cast<unsigned int>((cfg.batch + kWarpsPerBlock - 1) / kWarpsPerBlock);
    v8_hl_gauss_loss_bwd_kernel<<<blocks, kBlockThreads, 0, stream>>>(
        logits_f32,
        targets_f32,
        weights_opt,
        d_logits_f32,
        d_loss_sum,
        cfg.batch,
        cfg.num_bins,
        cfg.v_min,
        cfg.v_max,
        cfg.sigma,
        cfg.loss_weight
    );
}

}  // namespace hydra3::kernels::v8
