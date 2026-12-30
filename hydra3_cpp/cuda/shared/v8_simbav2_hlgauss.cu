#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "detail/v8_opt_common.cuh"
#include "hydra3/kernels/v8_arch_dispatch.cuh"
#include "hydra3/shared/simbav2_hlgauss.cuh"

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

// Canonical SimBaV2 hyperspherical LERP block (arXiv:2502.15280 Sec. 4.1):
//   x_hat = L2Norm(x_in), r_hat = L2Norm(residual_in),
//   y = (1 - alpha) * x_hat + alpha * r_hat, out = L2Norm(y).
__global__ void __launch_bounds__(kBlockThreads, 4) v8_simbav2_block_fwd_kernel(
    SimBaV2Config cfg,
    SimBaV2FwdViews v
) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= cfg.batch) {
        return;
    }
    __shared__ float s_y[kSimbaSmemWidth];
    __shared__ float s_warp_x[kWarpsPerBlock];
    __shared__ float s_warp_r[kWarpsPerBlock];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float alpha = (v.alpha_f32 != nullptr) ? v.alpha_f32[0] : cfg.lerp_alpha_init;
    const float one_minus_a = 1.0f - alpha;
    const std::size_t row_off = static_cast<std::size_t>(b) * static_cast<std::size_t>(cfg.width);

    float local_sq_x = 0.0f;
    float local_sq_r = 0.0f;
    for (int j = tid; j < cfg.width; j += kBlockThreads) {
        const std::size_t idx = row_off + static_cast<std::size_t>(j);
        const float x = __bfloat162float(v.x_in[idx]);
        const float r = __bfloat162float(v.residual_in[idx]);
        local_sq_x += x * x;
        local_sq_r += r * r;
    }
    local_sq_x = warp_reduce_sum(local_sq_x);
    local_sq_r = warp_reduce_sum(local_sq_r);
    if (lane == 0) {
        s_warp_x[warp] = local_sq_x;
        s_warp_r[warp] = local_sq_r;
    }
    __syncthreads();

    if (warp == 0) {
        float tot_x = (lane < kWarpsPerBlock) ? s_warp_x[lane] : 0.0f;
        float tot_r = (lane < kWarpsPerBlock) ? s_warp_r[lane] : 0.0f;
        tot_x = warp_reduce_sum(tot_x);
        tot_r = warp_reduce_sum(tot_r);
        if (lane == 0) {
            s_warp_x[0] = rsqrtf(tot_x + cfg.eps);
            s_warp_r[0] = rsqrtf(tot_r + cfg.eps);
        }
    }
    __syncthreads();

    const float inv_x = s_warp_x[0];
    const float inv_r = s_warp_r[0];
    __syncthreads();

    float local_sq_y = 0.0f;
    for (int j = tid; j < cfg.width; j += kBlockThreads) {
        const std::size_t idx = row_off + static_cast<std::size_t>(j);
        const float x_hat = __bfloat162float(v.x_in[idx]) * inv_x;
        const float r_hat = __bfloat162float(v.residual_in[idx]) * inv_r;
        const float y = one_minus_a * x_hat + alpha * r_hat;
        if (j < kSimbaSmemWidth) {
            s_y[j] = y;
        }
        local_sq_y += y * y;
    }
    local_sq_y = warp_reduce_sum(local_sq_y);
    if (lane == 0) {
        s_warp_x[warp] = local_sq_y;
    }
    __syncthreads();

    if (warp == 0) {
        float tot_y = (lane < kWarpsPerBlock) ? s_warp_x[lane] : 0.0f;
        tot_y = warp_reduce_sum(tot_y);
        if (lane == 0) {
            s_warp_x[0] = rsqrtf(tot_y + cfg.eps);
        }
    }
    __syncthreads();

    const float rstd = s_warp_x[0];
    if (tid == 0 && v.rstd_out != nullptr) {
        v.rstd_out[b] = rstd;
    }
    for (int j = tid; j < cfg.width; j += kBlockThreads) {
        const std::size_t idx = row_off + static_cast<std::size_t>(j);
        float y = 0.0f;
        if (j < kSimbaSmemWidth) {
            y = s_y[j];
        } else {
            const float x_hat = __bfloat162float(v.x_in[idx]) * inv_x;
            const float r_hat = __bfloat162float(v.residual_in[idx]) * inv_r;
            y = one_minus_a * x_hat + alpha * r_hat;
        }
        v.out[idx] = __float2bfloat16(y * rstd);
    }
}

// Exact VJP through outer L2Norm, hyperspherical LERP, and pre-LERP L2Norm on x_in & residual_in.
__global__ void __launch_bounds__(kBlockThreads, 4) v8_simbav2_block_bwd_kernel(
    SimBaV2Config cfg,
    SimBaV2BwdViews v
) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= cfg.batch) {
        return;
    }
    __shared__ float s_red[5][kWarpsPerBlock];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float alpha = (v.alpha_f32 != nullptr) ? v.alpha_f32[0] : cfg.lerp_alpha_init;
    const float one_minus_a = 1.0f - alpha;
    const float rstd_y = v.rstd[b];
    const std::size_t row_off = static_cast<std::size_t>(b) * static_cast<std::size_t>(cfg.width);

    float local_sq_x = 0.0f;
    float local_sq_r = 0.0f;
    for (int j = tid; j < cfg.width; j += kBlockThreads) {
        const std::size_t idx = row_off + static_cast<std::size_t>(j);
        const float x = __bfloat162float(v.x_in[idx]);
        const float r = __bfloat162float(v.residual_in[idx]);
        local_sq_x += x * x;
        local_sq_r += r * r;
    }
    local_sq_x = warp_reduce_sum(local_sq_x);
    local_sq_r = warp_reduce_sum(local_sq_r);
    if (lane == 0) {
        s_red[0][warp] = local_sq_x;
        s_red[1][warp] = local_sq_r;
    }
    __syncthreads();

    if (warp == 0) {
        float tot_x = (lane < kWarpsPerBlock) ? s_red[0][lane] : 0.0f;
        float tot_r = (lane < kWarpsPerBlock) ? s_red[1][lane] : 0.0f;
        tot_x = warp_reduce_sum(tot_x);
        tot_r = warp_reduce_sum(tot_r);
        if (lane == 0) {
            s_red[0][0] = rsqrtf(tot_x + cfg.eps);
            s_red[1][0] = rsqrtf(tot_r + cfg.eps);
        }
    }
    __syncthreads();

    const float inv_x = s_red[0][0];
    const float inv_r = s_red[1][0];
    __syncthreads();

    // Fused 5-dot reduction using dy = rstd_y * (g - y_hat * <g, y_hat>):
    //   <dy, x_hat> = rstd_y * (<g, x_hat> - <g, y_hat> * <y_hat, x_hat>)
    //   <dy, r_hat> = rstd_y * (<g, r_hat> - <g, y_hat> * <y_hat, r_hat>)
    //   d_alpha     = <dy, r_hat> - <dy, x_hat>
    float dot_gy = 0.0f;
    float dot_gx = 0.0f;
    float dot_gr = 0.0f;
    float dot_yx = 0.0f;
    float dot_yr = 0.0f;
    for (int j = tid; j < cfg.width; j += kBlockThreads) {
        const std::size_t idx = row_off + static_cast<std::size_t>(j);
        const float x_hat = __bfloat162float(v.x_in[idx]) * inv_x;
        const float r_hat = __bfloat162float(v.residual_in[idx]) * inv_r;
        const float g = __bfloat162float(v.d_out[idx]);
        const float y_hat = (one_minus_a * x_hat + alpha * r_hat) * rstd_y;
        dot_gy += g * y_hat;
        dot_gx += g * x_hat;
        dot_gr += g * r_hat;
        dot_yx += y_hat * x_hat;
        dot_yr += y_hat * r_hat;
    }
    dot_gy = warp_reduce_sum(dot_gy);
    dot_gx = warp_reduce_sum(dot_gx);
    dot_gr = warp_reduce_sum(dot_gr);
    dot_yx = warp_reduce_sum(dot_yx);
    dot_yr = warp_reduce_sum(dot_yr);
    if (lane == 0) {
        s_red[0][warp] = dot_gy;
        s_red[1][warp] = dot_gx;
        s_red[2][warp] = dot_gr;
        s_red[3][warp] = dot_yx;
        s_red[4][warp] = dot_yr;
    }
    __syncthreads();

    if (warp == 0) {
        float t0 = (lane < kWarpsPerBlock) ? s_red[0][lane] : 0.0f;
        float t1 = (lane < kWarpsPerBlock) ? s_red[1][lane] : 0.0f;
        float t2 = (lane < kWarpsPerBlock) ? s_red[2][lane] : 0.0f;
        float t3 = (lane < kWarpsPerBlock) ? s_red[3][lane] : 0.0f;
        float t4 = (lane < kWarpsPerBlock) ? s_red[4][lane] : 0.0f;
        t0 = warp_reduce_sum(t0);
        t1 = warp_reduce_sum(t1);
        t2 = warp_reduce_sum(t2);
        t3 = warp_reduce_sum(t3);
        t4 = warp_reduce_sum(t4);
        if (lane == 0) {
            const float dy_dot_x = rstd_y * (t1 - t0 * t3);
            const float dy_dot_r = rstd_y * (t2 - t0 * t4);
            s_red[0][0] = t0;
            s_red[1][0] = dy_dot_x;
            s_red[2][0] = dy_dot_r;
            if (v.d_alpha_f32_out != nullptr) {
                const float d_alpha_row = dy_dot_r - dy_dot_x;
                if (d_alpha_row != 0.0f) {
                    atomicAdd(v.d_alpha_f32_out, d_alpha_row);
                }
            }
        }
    }
    __syncthreads();

    const float tot_dot_gy = s_red[0][0];
    const float dy_dot_x = s_red[1][0];
    const float dy_dot_r = s_red[2][0];
    const float scale_x = inv_x * one_minus_a;
    const float scale_r = inv_r * alpha;

    for (int j = tid; j < cfg.width; j += kBlockThreads) {
        const std::size_t idx = row_off + static_cast<std::size_t>(j);
        const float x_hat = __bfloat162float(v.x_in[idx]) * inv_x;
        const float r_hat = __bfloat162float(v.residual_in[idx]) * inv_r;
        const float g = __bfloat162float(v.d_out[idx]);
        const float y_hat = (one_minus_a * x_hat + alpha * r_hat) * rstd_y;
        const float d_yraw = rstd_y * (g - y_hat * tot_dot_gy);
        if (v.d_x_out != nullptr) {
            v.d_x_out[idx] = __float2bfloat16(scale_x * (d_yraw - x_hat * dy_dot_x));
        }
        if (v.d_residual_out != nullptr) {
            v.d_residual_out[idx] = __float2bfloat16(scale_r * (d_yraw - r_hat * dy_dot_r));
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
        cfg,
        v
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
        cfg,
        v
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
