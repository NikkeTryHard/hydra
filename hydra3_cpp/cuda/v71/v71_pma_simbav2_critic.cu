#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "detail/v71_vec4_common.cuh"
#include "hydra3/v71/h100_opt.cuh"
#include "hydra3/v71/kernels.cuh"

namespace hydra3::v71::kernels {

namespace {

constexpr unsigned int kFullMask = 0xFFFFFFFFU;
constexpr int kPmaThreads = 128;
constexpr int kPmaWarps = kPmaThreads / 32;
constexpr int kMaxPmaSeeds = 8;
constexpr int kMaxPmaSeq = 128;

constexpr int kBlockThreads256 = 256;
constexpr int kBlockWarps256 = kBlockThreads256 / 32;
constexpr int kSimbaSmemWidth = 1024;
constexpr unsigned int kSimbaBwdMaxCtas = 64U;
constexpr int kMaxHlBins = 32;
constexpr float kInvSqrt2 = 0.70710678118654752440F;

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(kFullMask, v, off));
    }
    return v;
}

__device__ __forceinline__ float block_sum_256(float val, float* s_warp, int warp, int lane) {
    val = warp_sum_f32(val);
    if (lane == 0) {
        s_warp[warp] = val;
    }
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < kBlockWarps256) ? s_warp[lane] : 0.0F;
        tot = warp_sum_f32(tot);
        if (lane == 0) {
            s_warp[0] = tot;
        }
    }
    __syncthreads();
    const float res = s_warp[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float hl_gauss_cdf_f32(float x, float mean, float inv_sqrt2_sigma) {
    return 0.5F * (1.0F + erff((x - mean) * inv_sqrt2_sigma));
}

__device__ __forceinline__ float hl_gauss_bin_prob_f32(
    int bin,
    int num_bins,
    float target,
    float v_min,
    float v_max,
    float sigma
) {
    const float clamped = fminf(fmaxf(target, v_min), v_max);
    const float inv_s = kInvSqrt2 / fmaxf(sigma, 1.0e-6F);
    const float cdf_lo = hl_gauss_cdf_f32(v_min, clamped, inv_s);
    const float cdf_hi = hl_gauss_cdf_f32(v_max, clamped, inv_s);
    const float denom = fmaxf(cdf_hi - cdf_lo, 1.0e-7F);
    const float bw = (v_max - v_min) / static_cast<float>(num_bins);
    const float e0 = v_min + static_cast<float>(bin) * bw;
    const float e1 = (bin + 1 == num_bins) ? v_max : (v_min + static_cast<float>(bin + 1) * bw);
    const float raw = hl_gauss_cdf_f32(e1, clamped, inv_s) - hl_gauss_cdf_f32(e0, clamped, inv_s);
    return fmaxf(raw, 0.0F) / denom;
}

}  // namespace

// Grid: (batch, heads), Block: 128 threads (4 warps).
// Cross-attention from `seeds` learned queries [seeds, W] over T tokens (K, V: [B, T, W]).
__global__ void __launch_bounds__(kPmaThreads, 4) v71_pma4_fwd_kernel(
    Pma4Config cfg,
    Pma4FwdViews v
) {
    const int b = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    if (b >= cfg.batch || h >= cfg.heads || cfg.seq_len <= 0 || cfg.seq_len > kMaxPmaSeq ||
        cfg.seeds <= 0 || cfg.seeds > kMaxPmaSeeds || cfg.head_dim <= 0) {
        return;
    }

    __shared__ float s_scores[kPmaWarps][kMaxPmaSeq];
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const std::size_t w_sz = static_cast<std::size_t>(cfg.heads * cfg.head_dim);
    const std::size_t h_off = static_cast<std::size_t>(h * cfg.head_dim);
    const std::size_t kv_b =
        static_cast<std::size_t>(b) * static_cast<std::size_t>(cfg.seq_len) * w_sz + h_off;
    const float scale = rsqrtf(static_cast<float>(cfg.head_dim));

    for (int s = warp; s < cfg.seeds; s += kPmaWarps) {
        const std::size_t q_off = static_cast<std::size_t>(s) * w_sz + h_off;
        for (int t = 0; t < cfg.seq_len; ++t) {
            const std::size_t k_off = kv_b + static_cast<std::size_t>(t) * w_sz;
            float dot = 0.0F;
            for (int d = lane; d < cfg.head_dim; d += 32) {
                dot += v.seed_q[q_off + static_cast<std::size_t>(d)] *
                    v.k_proj[k_off + static_cast<std::size_t>(d)];
            }
            dot = warp_sum_f32(dot);
            if (lane == 0) {
                s_scores[warp][t] = dot * scale;
            }
        }
        __syncwarp(kFullMask);

        float mx = -INFINITY;
        for (int t = lane; t < cfg.seq_len; t += 32) {
            mx = fmaxf(mx, s_scores[warp][t]);
        }
        mx = warp_max_f32(mx);

        float sum_e = 0.0F;
        for (int t = lane; t < cfg.seq_len; t += 32) {
            const float ex = expf(s_scores[warp][t] - mx);
            s_scores[warp][t] = ex;
            sum_e += ex;
        }
        const float inv_se = 1.0F / fmaxf(warp_sum_f32(sum_e), 1.0e-30F);

        const std::size_t p_base =
            ((static_cast<std::size_t>(b) * static_cast<std::size_t>(cfg.heads) +
              static_cast<std::size_t>(h)) *
                 static_cast<std::size_t>(cfg.seeds) +
             static_cast<std::size_t>(s)) *
            static_cast<std::size_t>(cfg.seq_len);
        for (int t = lane; t < cfg.seq_len; t += 32) {
            const float p = s_scores[warp][t] * inv_se;
            s_scores[warp][t] = p;
            if (v.attn_probs != nullptr) {
                v.attn_probs[p_base + static_cast<std::size_t>(t)] = p;
            }
        }
        __syncwarp(kFullMask);

        const std::size_t out_off =
            (static_cast<std::size_t>(b) * static_cast<std::size_t>(cfg.seeds) +
             static_cast<std::size_t>(s)) *
                w_sz +
            h_off;
        for (int d = lane; d < cfg.head_dim; d += 32) {
            float acc = 0.0F;
            const std::size_t d_sz = static_cast<std::size_t>(d);
            for (int t = 0; t < cfg.seq_len; ++t) {
                acc +=
                    s_scores[warp][t] * v.v_proj[kv_b + static_cast<std::size_t>(t) * w_sz + d_sz];
            }
            v.pooled_out[out_off + d_sz] = acc;
        }
    }
}

// Grid: (batch, heads), Block: 128 threads (4 warps).
// Exact backward for d_v_proj, d_k_proj (overwrite), and d_seed_q (accumulated).
__global__ void __launch_bounds__(kPmaThreads, 4) v71_pma4_bwd_kernel(
    Pma4Config cfg,
    Pma4BwdViews v
) {
    const int b = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    if (b >= cfg.batch || h >= cfg.heads || cfg.seq_len <= 0 || cfg.seq_len > kMaxPmaSeq ||
        cfg.seeds <= 0 || cfg.seeds > kMaxPmaSeeds || cfg.head_dim <= 0) {
        return;
    }

    __shared__ float s_probs[kMaxPmaSeeds][kMaxPmaSeq];
    __shared__ float s_dscore[kMaxPmaSeeds][kMaxPmaSeq];
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const std::size_t w_sz = static_cast<std::size_t>(cfg.heads * cfg.head_dim);
    const std::size_t h_off = static_cast<std::size_t>(h * cfg.head_dim);
    const std::size_t kv_b =
        static_cast<std::size_t>(b) * static_cast<std::size_t>(cfg.seq_len) * w_sz + h_off;
    const float scale = rsqrtf(static_cast<float>(cfg.head_dim));

    for (int s = warp; s < cfg.seeds; s += kPmaWarps) {
        const std::size_t dp_off =
            (static_cast<std::size_t>(b) * static_cast<std::size_t>(cfg.seeds) +
             static_cast<std::size_t>(s)) *
                w_sz +
            h_off;
        const std::size_t p_base =
            ((static_cast<std::size_t>(b) * static_cast<std::size_t>(cfg.heads) +
              static_cast<std::size_t>(h)) *
                 static_cast<std::size_t>(cfg.seeds) +
             static_cast<std::size_t>(s)) *
            static_cast<std::size_t>(cfg.seq_len);

        for (int t = 0; t < cfg.seq_len; ++t) {
            const std::size_t v_off = kv_b + static_cast<std::size_t>(t) * w_sz;
            float dp = 0.0F;
            for (int d = lane; d < cfg.head_dim; d += 32) {
                dp += v.d_pooled[dp_off + static_cast<std::size_t>(d)] *
                    v.v_proj[v_off + static_cast<std::size_t>(d)];
            }
            dp = warp_sum_f32(dp);
            if (lane == 0) {
                s_probs[s][t] = v.attn_probs[p_base + static_cast<std::size_t>(t)];
                s_dscore[s][t] = dp;
            }
        }
        __syncwarp(kFullMask);

        float dot_p = 0.0F;
        for (int t = lane; t < cfg.seq_len; t += 32) {
            dot_p += s_probs[s][t] * s_dscore[s][t];
        }
        dot_p = warp_sum_f32(dot_p);
        for (int t = lane; t < cfg.seq_len; t += 32) {
            s_dscore[s][t] = s_probs[s][t] * (s_dscore[s][t] - dot_p) * scale;
        }
    }
    __syncthreads();

    if (v.d_v_proj != nullptr || v.d_k_proj != nullptr) {
        for (int t = warp; t < cfg.seq_len; t += kPmaWarps) {
            const std::size_t kv_t = kv_b + static_cast<std::size_t>(t) * w_sz;
            for (int d = lane; d < cfg.head_dim; d += 32) {
                const std::size_t d_sz = static_cast<std::size_t>(d);
                float dv = 0.0F;
                float dk = 0.0F;
                for (int s = 0; s < cfg.seeds; ++s) {
                    const std::size_t dp_off =
                        (static_cast<std::size_t>(b) * static_cast<std::size_t>(cfg.seeds) +
                         static_cast<std::size_t>(s)) *
                            w_sz +
                        h_off + d_sz;
                    dv += s_probs[s][t] * v.d_pooled[dp_off];
                    dk += s_dscore[s][t] *
                        v.seed_q[static_cast<std::size_t>(s) * w_sz + h_off + d_sz];
                }
                if (v.d_v_proj != nullptr) {
                    v.d_v_proj[kv_t + d_sz] = dv;
                }
                if (v.d_k_proj != nullptr) {
                    v.d_k_proj[kv_t + d_sz] = dk;
                }
            }
        }
    }

    if (v.d_seed_q != nullptr) {
        for (int s = warp; s < cfg.seeds; s += kPmaWarps) {
            const std::size_t q_off = static_cast<std::size_t>(s) * w_sz + h_off;
            for (int d = lane; d < cfg.head_dim; d += 32) {
                const std::size_t d_sz = static_cast<std::size_t>(d);
                float dq = 0.0F;
                for (int t = 0; t < cfg.seq_len; ++t) {
                    dq +=
                        s_dscore[s][t] * v.k_proj[kv_b + static_cast<std::size_t>(t) * w_sz + d_sz];
                }
                if (dq != 0.0F) {
                    atomicAdd(&v.d_seed_q[q_off + d_sz], dq);
                }
            }
        }
    }
}

// Canonical FP32 SimBaV2 hyperspherical lerp block (arXiv:2502.15280 Sec. 4.1-4.4,
// nGPT arXiv:2410.01131 App. A.2):
//   xh = x_in * rsqrtf(||x_in||^2 + eps), rh = residual * rsqrtf(||residual||^2 + eps),
//   a_eff = |alpha_c|, u = xh + a_eff * (rh - xh),
//   inv_u = rsqrtf(||u||^2 + eps), out = u * inv_u.
__global__ void __launch_bounds__(kBlockThreads256, 4) v71_simbav2_fwd_kernel(
    SimBaV2V71Config cfg,
    SimBaV2V71FwdViews v
) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= cfg.batch) {
        return;
    }
    __shared__ float s_u[kSimbaSmemWidth];
    __shared__ float s_warp[kBlockWarps256];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::size_t row_off = static_cast<std::size_t>(b) * static_cast<std::size_t>(cfg.width);

    float local_sq_x = 0.0F;
    float local_sq_r = 0.0F;
    for (int c = tid; c < cfg.width; c += kBlockThreads256) {
        const std::size_t idx = row_off + static_cast<std::size_t>(c);
        const float x = v.x_in[idx];
        const float r = v.residual[idx];
        local_sq_x += x * x;
        local_sq_r += r * r;
    }
    const float inv_x = rsqrtf(block_sum_256(local_sq_x, s_warp, warp, lane) + cfg.eps);
    const float inv_r = rsqrtf(block_sum_256(local_sq_r, s_warp, warp, lane) + cfg.eps);

    float local_sq_u = 0.0F;
    for (int c = tid; c < cfg.width; c += kBlockThreads256) {
        const std::size_t idx = row_off + static_cast<std::size_t>(c);
        const float xh = v.x_in[idx] * inv_x;
        const float rh = v.residual[idx] * inv_r;
        const float a_eff = fabsf((v.alpha != nullptr) ? v.alpha[c] : 0.5F);
        const float u = xh + a_eff * (rh - xh);
        if (c < kSimbaSmemWidth) {
            s_u[c] = u;
        }
        local_sq_u += u * u;
    }
    const float inv_u = rsqrtf(block_sum_256(local_sq_u, s_warp, warp, lane) + cfg.eps);
    if (tid == 0 && v.inv_norm_out != nullptr) {
        v.inv_norm_out[b] = inv_u;
    }
    for (int c = tid; c < cfg.width; c += kBlockThreads256) {
        const std::size_t idx = row_off + static_cast<std::size_t>(c);
        float u = 0.0F;
        if (c < kSimbaSmemWidth) {
            u = s_u[c];
        } else {
            const float xh = v.x_in[idx] * inv_x;
            const float rh = v.residual[idx] * inv_r;
            const float a_eff = fabsf((v.alpha != nullptr) ? v.alpha[c] : 0.5F);
            u = xh + a_eff * (rh - xh);
        }
        v.out[idx] = u * inv_u;
    }
}

// Grid: min(batch, 64), Block: 256 threads.
// Exact backward through all three unit-L2 normalizations (inv_u, inv_x, inv_r) and |alpha|.
// Accumulates dalpha in SMEM across CTA's rows before flushing with atomicAdd.
__global__ void __launch_bounds__(kBlockThreads256, 4) v71_simbav2_bwd_kernel(
    SimBaV2V71Config cfg,
    SimBaV2V71BwdViews v
) {
    __shared__ float s_da[kSimbaSmemWidth];
    __shared__ float s_warp[kBlockWarps256];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int smem_w = (cfg.width < kSimbaSmemWidth) ? cfg.width : kSimbaSmemWidth;
    if (v.dalpha != nullptr) {
        for (int c = tid; c < smem_w; c += kBlockThreads256) {
            s_da[c] = 0.0F;
        }
    }
    __syncthreads();

    for (int b = static_cast<int>(blockIdx.x); b < cfg.batch; b += static_cast<int>(gridDim.x)) {
        const std::size_t row_off =
            static_cast<std::size_t>(b) * static_cast<std::size_t>(cfg.width);
        const float inv_u = v.inv_norm[b];

        float local_sq_x = 0.0F;
        float local_sq_r = 0.0F;
        for (int c = tid; c < cfg.width; c += kBlockThreads256) {
            const std::size_t idx = row_off + static_cast<std::size_t>(c);
            const float x = v.x_in[idx];
            const float r = v.residual[idx];
            local_sq_x += x * x;
            local_sq_r += r * r;
        }
        const float inv_x = rsqrtf(block_sum_256(local_sq_x, s_warp, warp, lane) + cfg.eps);
        const float inv_r = rsqrtf(block_sum_256(local_sq_r, s_warp, warp, lane) + cfg.eps);

        float local_dot_y = 0.0F;
        for (int c = tid; c < cfg.width; c += kBlockThreads256) {
            const std::size_t idx = row_off + static_cast<std::size_t>(c);
            const float xh = v.x_in[idx] * inv_x;
            const float rh = v.residual[idx] * inv_r;
            const float a_eff = fabsf((v.alpha != nullptr) ? v.alpha[c] : 0.5F);
            const float y_hat = (xh + a_eff * (rh - xh)) * inv_u;
            local_dot_y += v.dout[idx] * y_hat;
        }
        const float dot_y = block_sum_256(local_dot_y, s_warp, warp, lane);

        float local_dot_x = 0.0F;
        float local_dot_r = 0.0F;
        for (int c = tid; c < cfg.width; c += kBlockThreads256) {
            const std::size_t idx = row_off + static_cast<std::size_t>(c);
            const float xh = v.x_in[idx] * inv_x;
            const float rh = v.residual[idx] * inv_r;
            const float a_eff = fabsf((v.alpha != nullptr) ? v.alpha[c] : 0.5F);
            const float y_hat = (xh + a_eff * (rh - xh)) * inv_u;
            const float du = inv_u * (v.dout[idx] - y_hat * dot_y);
            local_dot_x += ((1.0F - a_eff) * du) * xh;
            local_dot_r += (a_eff * du) * rh;
        }
        const float dot_x = block_sum_256(local_dot_x, s_warp, warp, lane);
        const float dot_r = block_sum_256(local_dot_r, s_warp, warp, lane);

        for (int c = tid; c < cfg.width; c += kBlockThreads256) {
            const std::size_t idx = row_off + static_cast<std::size_t>(c);
            const float xh = v.x_in[idx] * inv_x;
            const float rh = v.residual[idx] * inv_r;
            const float a_raw = (v.alpha != nullptr) ? v.alpha[c] : 0.5F;
            const float a_eff = fabsf(a_raw);
            const float sign_a = (a_raw < 0.0F) ? -1.0F : 1.0F;
            const float y_hat = (xh + a_eff * (rh - xh)) * inv_u;
            const float du = inv_u * (v.dout[idx] - y_hat * dot_y);
            if (v.dx_in != nullptr) {
                const float dxh = (1.0F - a_eff) * du;
                v.dx_in[idx] = inv_x * (dxh - xh * dot_x);
            }
            if (v.dresidual != nullptr) {
                const float drh = a_eff * du;
                v.dresidual[idx] = inv_r * (drh - rh * dot_r);
            }
            if (v.dalpha != nullptr) {
                const float g_a = du * (rh - xh) * sign_a;
                if (c < kSimbaSmemWidth) {
                    s_da[c] += g_a;
                } else if (g_a != 0.0F) {
                    atomicAdd(&v.dalpha[c], g_a);
                }
            }
        }
    }

    if (v.dalpha != nullptr) {
        __syncthreads();
        for (int c = tid; c < smem_w; c += kBlockThreads256) {
            const float ga = s_da[c];
            if (ga != 0.0F) {
                atomicAdd(&v.dalpha[c], ga);
            }
        }
    }
}

// Row-wise unit-L2 projection for SimBaV2 weight matrices (arXiv:2502.15280 Sec. 4.1).
// Skips bit-exact when nonfinite_flag != 0.
__global__ void __launch_bounds__(kBlockThreads256, 4) v71_simbav2_weight_l2_proj_kernel(
    SimBaV2WeightProjConfig cfg,
    SimBaV2WeightProjViews v
) {
    if (v.nonfinite_flag != nullptr && *v.nonfinite_flag != 0U) {
        return;
    }
    const int r = static_cast<int>(blockIdx.x);
    if (r >= cfg.rows || cfg.cols <= 0) {
        return;
    }
    __shared__ float s_warp[kBlockWarps256];
    const int tid = static_cast<int>(threadIdx.x);
    const std::size_t row_off = static_cast<std::size_t>(r) * static_cast<std::size_t>(cfg.cols);

    float local_sq = 0.0F;
    float local_g_nz = 0.0F;
    for (int c = tid; c < cfg.cols; c += kBlockThreads256) {
        const std::size_t idx = row_off + static_cast<std::size_t>(c);
        const float w = v.weight_f32[idx];
        local_sq += w * w;
        if (v.grad_f32 != nullptr && v.grad_f32[idx] != 0.0F) {
            local_g_nz = 1.0F;
        }
    }
    const float tot_sq = block_sum_256(local_sq, s_warp, tid >> 5, tid & 31);
    if (v.grad_f32 != nullptr) {
        const float any_g = block_sum_256(local_g_nz, s_warp, tid >> 5, tid & 31);
        if (any_g == 0.0F && fabsf(tot_sq - 1.0F) <= 1.0e-5F) {
            return;
        }
    }
    const float inv_norm = 1.0F / fmaxf(sqrtf(fmaxf(tot_sq, 0.0F)), fmaxf(cfg.eps, 1.0e-12F));

    for (int c = tid; c < cfg.cols; c += kBlockThreads256) {
        const std::size_t idx = row_off + static_cast<std::size_t>(c);
        const float w_proj = v.weight_f32[idx] * inv_norm;
        v.weight_f32[idx] = w_proj;
        if (v.weight_bf16 != nullptr) {
            v.weight_bf16[idx] = __float2bfloat16(w_proj);
        }
    }
}

// 1 warp per batch row for any 1 <= num_bins <= 32.
// When weights != nullptr, normalizes by 1 / sum(weights) (0 if sum == 0).
__global__ void __launch_bounds__(kBlockThreads256, 4) v71_hl_gauss_loss_bwd_kernel(
    HlGaussV71Config cfg,
    HlGaussV71Views v
) {
    __shared__ float s_w[kBlockWarps256];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float inv_denom = (cfg.batch > 0) ? (1.0F / static_cast<float>(cfg.batch)) : 0.0F;
    if (v.weights != nullptr) {
        float w_loc = 0.0F;
        for (int i = tid; i < cfg.batch; i += kBlockThreads256) {
            w_loc += fmaxf(v.weights[i], 0.0F);
        }
        const float w_tot = block_sum_256(w_loc, s_w, warp, lane);
        inv_denom = (w_tot > 0.0F) ? (1.0F / w_tot) : 0.0F;
    }

    const int b = static_cast<int>(blockIdx.x) * kBlockWarps256 + warp;
    if (b >= cfg.batch || cfg.num_bins <= 0 || cfg.num_bins > kMaxHlBins) {
        return;
    }

    const std::size_t off = static_cast<std::size_t>(b) * static_cast<std::size_t>(cfg.num_bins);
    const bool active = (lane < cfg.num_bins);
    const float z = active ? v.logits[off + static_cast<std::size_t>(lane)] : -INFINITY;
    const float mx = warp_max_f32(z);
    const float ex = active ? expf(z - mx) : 0.0F;
    const float safe_se = fmaxf(warp_sum_f32(ex), 1.0e-30F);
    const float lse = mx + logf(safe_se);
    const float p_pred = active ? (ex / safe_se) : 0.0F;

    if (v.expected_out != nullptr) {
        const float bw = (cfg.v_max - cfg.v_min) / static_cast<float>(cfg.num_bins);
        const float center = cfg.v_min + (static_cast<float>(lane) + 0.5F) * bw;
        const float exp_v = warp_sum_f32(active ? (p_pred * center) : 0.0F);
        if (lane == 0) {
            v.expected_out[b] = exp_v;
        }
    }

    const float p_tgt = active
        ? hl_gauss_bin_prob_f32(lane, cfg.num_bins, v.targets[b], cfg.v_min, cfg.v_max, cfg.sigma)
        : 0.0F;
    const float row_w = (v.weights != nullptr) ? fmaxf(v.weights[b], 0.0F) : 1.0F;
    const float ce = warp_sum_f32(active ? (-p_tgt * (z - lse)) : 0.0F);
    const float scale = cfg.loss_weight * row_w * inv_denom;

    if (active && v.d_logits != nullptr) {
        v.d_logits[off + static_cast<std::size_t>(lane)] = scale * (p_pred - p_tgt);
    }
    if (lane == 0 && v.d_loss_out != nullptr) {
        const float contrib = scale * ce;
        if (contrib != 0.0F) {
            atomicAdd(v.d_loss_out, contrib);
        }
    }
}

void launch_v71_pma4_fwd(const Pma4Config& cfg, const Pma4FwdViews& v, cudaStream_t s) {
    if (cfg.batch <= 0 || cfg.seq_len <= 0 || cfg.seq_len > kMaxPmaSeq || cfg.seeds <= 0 ||
        cfg.seeds > kMaxPmaSeeds || cfg.heads <= 0 || cfg.head_dim <= 0 || v.seed_q == nullptr ||
        v.k_proj == nullptr || v.v_proj == nullptr || v.pooled_out == nullptr) {
        return;
    }
    if (detail::query_cur_is_hopper() && try_launch_v71_pma4_fwd_h100(cfg, v, s)) {
        return;
    }
    const dim3 grid(static_cast<unsigned int>(cfg.batch), static_cast<unsigned int>(cfg.heads));
    v71_pma4_fwd_kernel<<<grid, kPmaThreads, 0, s>>>(cfg, v);
}

void launch_v71_pma4_bwd(const Pma4Config& cfg, const Pma4BwdViews& v, cudaStream_t s) {
    if (cfg.batch <= 0 || cfg.seq_len <= 0 || cfg.seq_len > kMaxPmaSeq || cfg.seeds <= 0 ||
        cfg.seeds > kMaxPmaSeeds || cfg.heads <= 0 || cfg.head_dim <= 0 || v.seed_q == nullptr ||
        v.k_proj == nullptr || v.v_proj == nullptr || v.attn_probs == nullptr ||
        v.d_pooled == nullptr) {
        return;
    }
    if (detail::query_cur_is_hopper() && try_launch_v71_pma4_bwd_h100(cfg, v, s)) {
        return;
    }
    const dim3 grid(static_cast<unsigned int>(cfg.batch), static_cast<unsigned int>(cfg.heads));
    v71_pma4_bwd_kernel<<<grid, kPmaThreads, 0, s>>>(cfg, v);
}

void launch_v71_simbav2_fwd(
    const SimBaV2V71Config& cfg,
    const SimBaV2V71FwdViews& v,
    cudaStream_t s
) {
    if (cfg.batch <= 0 || cfg.width <= 0 || v.x_in == nullptr || v.residual == nullptr ||
        v.out == nullptr) {
        return;
    }
    v71_simbav2_fwd_kernel<<<static_cast<unsigned int>(cfg.batch), kBlockThreads256, 0, s>>>(
        cfg,
        v
    );
}

void launch_v71_simbav2_bwd(
    const SimBaV2V71Config& cfg,
    const SimBaV2V71BwdViews& v,
    cudaStream_t s
) {
    if (cfg.batch <= 0 || cfg.width <= 0 || v.x_in == nullptr || v.residual == nullptr ||
        v.inv_norm == nullptr || v.dout == nullptr) {
        return;
    }
    const unsigned int blocks = (static_cast<unsigned int>(cfg.batch) < kSimbaBwdMaxCtas)
        ? static_cast<unsigned int>(cfg.batch)
        : kSimbaBwdMaxCtas;
    v71_simbav2_bwd_kernel<<<blocks, kBlockThreads256, 0, s>>>(cfg, v);
}

void launch_v71_simbav2_weight_l2_proj(
    const SimBaV2WeightProjConfig& cfg,
    const SimBaV2WeightProjViews& v,
    cudaStream_t s
) {
    if (cfg.rows <= 0 || cfg.cols <= 0 || v.weight_f32 == nullptr) {
        return;
    }
    v71_simbav2_weight_l2_proj_kernel<<<
        static_cast<unsigned int>(cfg.rows),
        kBlockThreads256,
        0,
        s>>>(cfg, v);
}

void launch_v71_hl_gauss_loss_bwd(
    const HlGaussV71Config& cfg,
    const HlGaussV71Views& v,
    cudaStream_t s
) {
    if (cfg.batch <= 0 || cfg.num_bins <= 0 || cfg.num_bins > kMaxHlBins || v.logits == nullptr ||
        v.targets == nullptr) {
        return;
    }
    const unsigned int blocks =
        static_cast<unsigned int>((cfg.batch + kBlockWarps256 - 1) / kBlockWarps256);
    v71_hl_gauss_loss_bwd_kernel<<<blocks, kBlockThreads256, 0, s>>>(cfg, v);
}

}  // namespace hydra3::v71::kernels
