#include <cmath>
#include <stdexcept>

#include "v72_heads_detail.cuh"

namespace hydra3::v72 {
namespace {

using namespace heads_detail;

// 3. PMA-4 Pooling Forward & Backward (Fused 4-seed per state -> 0 d_enc atomics)

__device__ __forceinline__ float dot_u4_bf16(uint4 a, uint4 b) noexcept {
    const float2 a0 = u32_to_f2(a.x);
    const float2 a1 = u32_to_f2(a.y);
    const float2 a2 = u32_to_f2(a.z);
    const float2 a3 = u32_to_f2(a.w);
    const float2 b0 = u32_to_f2(b.x);
    const float2 b1 = u32_to_f2(b.y);
    const float2 b2 = u32_to_f2(b.z);
    const float2 b3 = u32_to_f2(b.w);
    return a0.x * b0.x + a0.y * b0.y + a1.x * b1.x + a1.y * b1.y + a2.x * b2.x + a2.y * b2.y +
        a3.x * b3.x + a3.y * b3.y;
}

__global__ void __launch_bounds__(128, 6) v72_pma4_pool_fwd_kernel(
    Pma4V72Config cfg,
    Pma4V72FwdViews v
) {
    __shared__ float s_wred[4][kV72PmaSeeds];
    __shared__ float s_attn[kV72PmaSeeds][kMaxSeq];

    const int b = static_cast<int>(blockIdx.x);
    if (b >= cfg.batch) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int vecs = cfg.width >> 3;
    const Sz w = static_cast<Sz>(cfg.width);
    const float inv_sqrt_w = rsqrtf(static_cast<float>(cfg.width));

    uint4 qv[kV72PmaSeeds];
#pragma unroll
    for (int s = 0; s < kV72PmaSeeds; ++s) {
        qv[s] = (tid < vecs && s < cfg.seeds)
            ? *reinterpret_cast<const uint4*>(v.seeds + static_cast<Sz>(s) * w + tid * 8)
            : uint4{};
    }

    const Bf16* enc_b = v.encoded + static_cast<Sz>(b) * static_cast<Sz>(cfg.seq_len) * w;
    for (int t = 0; t < cfg.seq_len; ++t) {
        const uint4 xv = (tid < vecs)
            ? *reinterpret_cast<const uint4*>(enc_b + static_cast<Sz>(t) * w + tid * 8)
            : uint4{};
#pragma unroll
        for (int s = 0; s < kV72PmaSeeds; ++s) {
            const float part =
                warp_sum((tid < vecs && s < cfg.seeds) ? dot_u4_bf16(qv[s], xv) : 0.0F);
            if (lane == 0) {
                s_wred[warp][s] = part;
            }
        }
        __syncthreads();
        if (tid < cfg.seeds) {
            s_attn[tid][t] =
                (s_wred[0][tid] + s_wred[1][tid] + s_wred[2][tid] + s_wred[3][tid]) * inv_sqrt_w;
        }
        __syncthreads();
    }

    if (tid < cfg.seeds) {
        float mx = s_attn[tid][0];
        for (int t = 1; t < cfg.seq_len; ++t) {
            mx = fmaxf(mx, s_attn[tid][t]);
        }
        float sm = 0.0F;
        for (int t = 0; t < cfg.seq_len; ++t) {
            const float e = expf(s_attn[tid][t] - mx);
            s_attn[tid][t] = e;
            sm += e;
        }
        const float inv_sm = 1.0F / sm;
        const Sz aoff = (static_cast<Sz>(b) * static_cast<Sz>(cfg.seeds) + static_cast<Sz>(tid)) *
            static_cast<Sz>(cfg.seq_len);
        for (int t = 0; t < cfg.seq_len; ++t) {
            const float a = s_attn[tid][t] * inv_sm;
            s_attn[tid][t] = a;
            if (v.attn_w_out != nullptr) {
                v.attn_w_out[aoff + static_cast<Sz>(t)] = a;
            }
        }
    }
    __syncthreads();

    if (tid < vecs) {
        for (int s = 0; s < cfg.seeds; ++s) {
            float o[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
            for (int t = 0; t < cfg.seq_len; ++t) {
                const float a = s_attn[s][t];
                const uint4 xv =
                    *reinterpret_cast<const uint4*>(enc_b + static_cast<Sz>(t) * w + tid * 8);
                const float2 x0 = u32_to_f2(xv.x);
                const float2 x1 = u32_to_f2(xv.y);
                const float2 x2 = u32_to_f2(xv.z);
                const float2 x3 = u32_to_f2(xv.w);
                o[0] += a * x0.x;
                o[1] += a * x0.y;
                o[2] += a * x1.x;
                o[3] += a * x1.y;
                o[4] += a * x2.x;
                o[5] += a * x2.y;
                o[6] += a * x3.x;
                o[7] += a * x3.y;
            }
            const Sz out_idx = static_cast<Sz>(b) * static_cast<Sz>(cfg.seeds) + static_cast<Sz>(s);
            *reinterpret_cast<uint4*>(v.pooled_out + out_idx * w + tid * 8) = make_uint4(
                f2_to_u32(o[0], o[1]),
                f2_to_u32(o[2], o[3]),
                f2_to_u32(o[4], o[5]),
                f2_to_u32(o[6], o[7])
            );
        }
    }
}

__global__ void __launch_bounds__(128, 5) v72_pma4_pool_bwd_kernel(
    Pma4V72Config cfg,
    Pma4V72BwdViews v
) {
    __shared__ float s_wred[4][kV72PmaSeeds];
    __shared__ float s_da[kV72PmaSeeds][kMaxSeq];
    __shared__ float s_dz[kV72PmaSeeds][kMaxSeq];
    __shared__ float s_dseeds[kV72PmaSeeds][1024];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int vecs = cfg.width >> 3;
    const Sz w = static_cast<Sz>(cfg.width);
    const float inv_sqrt_w = rsqrtf(static_cast<float>(cfg.width));

    if (tid < vecs) {
#pragma unroll
        for (int s = 0; s < kV72PmaSeeds; ++s) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                s_dseeds[s][tid * 8 + i] = 0.0F;
            }
        }
    }
    __syncthreads();

    uint4 qv[kV72PmaSeeds];
#pragma unroll
    for (int s = 0; s < kV72PmaSeeds; ++s) {
        qv[s] = (tid < vecs && s < cfg.seeds)
            ? *reinterpret_cast<const uint4*>(v.seeds + static_cast<Sz>(s) * w + tid * 8)
            : uint4{};
    }

    const int stride_b = static_cast<int>(gridDim.x);
    for (int b = static_cast<int>(blockIdx.x); b < cfg.batch; b += stride_b) {
        uint4 dpv[kV72PmaSeeds];
#pragma unroll
        for (int s = 0; s < kV72PmaSeeds; ++s) {
            const Sz bs = static_cast<Sz>(b) * static_cast<Sz>(cfg.seeds) + static_cast<Sz>(s);
            dpv[s] = (tid < vecs && s < cfg.seeds)
                ? *reinterpret_cast<const uint4*>(v.d_pooled + bs * w + tid * 8)
                : uint4{};
        }

        const Bf16* enc_b = v.encoded + static_cast<Sz>(b) * static_cast<Sz>(cfg.seq_len) * w;
        const Sz a_base =
            static_cast<Sz>(b) * static_cast<Sz>(cfg.seeds) * static_cast<Sz>(cfg.seq_len);

        for (int t = 0; t < cfg.seq_len; ++t) {
            const uint4 xv = (tid < vecs)
                ? *reinterpret_cast<const uint4*>(enc_b + static_cast<Sz>(t) * w + tid * 8)
                : uint4{};
#pragma unroll
            for (int s = 0; s < kV72PmaSeeds; ++s) {
                const float part =
                    warp_sum((tid < vecs && s < cfg.seeds) ? dot_u4_bf16(dpv[s], xv) : 0.0F);
                if (lane == 0) {
                    s_wred[warp][s] = part;
                }
            }
            __syncthreads();
            if (tid < cfg.seeds) {
                s_da[tid][t] = s_wred[0][tid] + s_wred[1][tid] + s_wred[2][tid] + s_wred[3][tid];
            }
            __syncthreads();
        }

        if (tid < cfg.seeds) {
            const Sz aoff = a_base + static_cast<Sz>(tid) * static_cast<Sz>(cfg.seq_len);
            float m = 0.0F;
            for (int t = 0; t < cfg.seq_len; ++t) {
                m += v.attn_w[aoff + static_cast<Sz>(t)] * s_da[tid][t];
            }
            for (int t = 0; t < cfg.seq_len; ++t) {
                s_dz[tid][t] =
                    v.attn_w[aoff + static_cast<Sz>(t)] * (s_da[tid][t] - m) * inv_sqrt_w;
            }
        }
        __syncthreads();

        if (tid < vecs) {
            float* denc_b = v.d_encoded_f32_io +
                static_cast<Sz>(b) * static_cast<Sz>(cfg.seq_len) * w + tid * 8;
            for (int t = 0; t < cfg.seq_len; ++t) {
                const uint4 xv =
                    *reinterpret_cast<const uint4*>(enc_b + static_cast<Sz>(t) * w + tid * 8);
                const float2 x0 = u32_to_f2(xv.x);
                const float2 x1 = u32_to_f2(xv.y);
                const float2 x2 = u32_to_f2(xv.z);
                const float2 x3 = u32_to_f2(xv.w);

                float dx[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
                for (int s = 0; s < kV72PmaSeeds; ++s) {
                    if (s < cfg.seeds) {
                        const float a =
                            v.attn_w
                                [a_base + static_cast<Sz>(s) * static_cast<Sz>(cfg.seq_len) +
                                 static_cast<Sz>(t)];
                        const float dz = s_dz[s][t];
                        const float2 d0 = u32_to_f2(dpv[s].x);
                        const float2 d1 = u32_to_f2(dpv[s].y);
                        const float2 d2 = u32_to_f2(dpv[s].z);
                        const float2 d3 = u32_to_f2(dpv[s].w);
                        const float2 q0 = u32_to_f2(qv[s].x);
                        const float2 q1 = u32_to_f2(qv[s].y);
                        const float2 q2 = u32_to_f2(qv[s].z);
                        const float2 q3 = u32_to_f2(qv[s].w);
                        dx[0] += a * d0.x + dz * q0.x;
                        dx[1] += a * d0.y + dz * q0.y;
                        dx[2] += a * d1.x + dz * q1.x;
                        dx[3] += a * d1.y + dz * q1.y;
                        dx[4] += a * d2.x + dz * q2.x;
                        dx[5] += a * d2.y + dz * q2.y;
                        dx[6] += a * d3.x + dz * q3.x;
                        dx[7] += a * d3.y + dz * q3.y;

                        s_dseeds[s][tid * 8 + 0] += dz * x0.x;
                        s_dseeds[s][tid * 8 + 1] += dz * x0.y;
                        s_dseeds[s][tid * 8 + 2] += dz * x1.x;
                        s_dseeds[s][tid * 8 + 3] += dz * x1.y;
                        s_dseeds[s][tid * 8 + 4] += dz * x2.x;
                        s_dseeds[s][tid * 8 + 5] += dz * x2.y;
                        s_dseeds[s][tid * 8 + 6] += dz * x3.x;
                        s_dseeds[s][tid * 8 + 7] += dz * x3.y;
                    }
                }
                non_atomic_add_f8(denc_b + static_cast<Sz>(t) * w, dx);
            }
        }
        __syncthreads();
    }

    if (tid < vecs) {
        for (int s = 0; s < cfg.seeds; ++s) {
            float dq[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                dq[i] = s_dseeds[s][tid * 8 + i];
            }
            atomic_add_f8(v.d_seeds_f32_io + static_cast<Sz>(s) * w + tid * 8, dq);
        }
    }
}

// 4. Token Slice Extract & Scatter-Add

__global__ void __launch_bounds__(
    256,
    4
) v72_extract_slices_kernel(int batch, int width, SliceExtractV72Views v) {
    const int vecs = width >> 3;
    const Sz total = static_cast<Sz>(batch) * 39U * static_cast<Sz>(vecs);
    const Sz g = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    if (g >= total) {
        return;
    }
    const Sz tok_idx = g / static_cast<Sz>(vecs);
    const int col = static_cast<int>(g - tok_idx * static_cast<Sz>(vecs)) * 8;
    const Sz b = tok_idx / 39U;
    const int t = static_cast<int>(tok_idx - b * 39U);
    const Sz w = static_cast<Sz>(width);
    const uint4 val = *reinterpret_cast<const uint4*>(v.encoded + tok_idx * w + col);
    if (t < 34) {
        *reinterpret_cast<uint4*>(v.tiles_out + (b * 34U + static_cast<Sz>(t)) * w + col) = val;
    } else if (t < 38) {
        *reinterpret_cast<uint4*>(v.seats_out + (b * 4U + static_cast<Sz>(t - 34)) * w + col) = val;
    } else {
        *reinterpret_cast<uint4*>(v.glob_out + b * w + col) = val;
    }
}

__global__ void __launch_bounds__(
    256,
    4
) v72_scatter_add_slices_kernel(int batch, int width, SliceScatterV72Views v) {
    const int vecs = width >> 3;
    const Sz total = static_cast<Sz>(batch) * 39U * static_cast<Sz>(vecs);
    const Sz g = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    if (g >= total) {
        return;
    }
    const Sz tok_idx = g / static_cast<Sz>(vecs);
    const int col = static_cast<int>(g - tok_idx * static_cast<Sz>(vecs)) * 8;
    const Sz b = tok_idx / 39U;
    const int t = static_cast<int>(tok_idx - b * 39U);
    const Sz w = static_cast<Sz>(width);

    const Bf16* src = nullptr;
    if (t < 34 && v.d_tiles != nullptr) {
        src = v.d_tiles + (b * 34U + static_cast<Sz>(t)) * w + col;
    } else if (t >= 34 && t < 38 && v.d_seats != nullptr) {
        src = v.d_seats + (b * 4U + static_cast<Sz>(t - 34)) * w + col;
    } else if (t == 38 && v.d_glob != nullptr) {
        src = v.d_glob + b * w + col;
    }
    if (src == nullptr) {
        return;
    }
    const uint4 u = *reinterpret_cast<const uint4*>(src);
    float f[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    add_u4_to_f8(f, u);
    non_atomic_add_f8(v.d_encoded_f32_io + tok_idx * w + col, f);
}

// 5. Losses: 4-Seat Rank CE, Belief BCE, Candidate MSE (for PrivQCritic)

__device__ __forceinline__ void block_atomic_add_f32(float val, float* dst) noexcept {
    __shared__ float s_red[8];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_down_sync(kFullMask, val, off);
    }
    const int tid = static_cast<int>(threadIdx.x);
    if ((tid & 31) == 0) {
        s_red[tid >> 5] = val;
    }
    __syncthreads();
    if (tid == 0) {
        const float tot =
            s_red[0] + s_red[1] + s_red[2] + s_red[3] + s_red[4] + s_red[5] + s_red[6] + s_red[7];
        if (tot != 0.0F) {
            atomicAdd(dst, tot);
        }
    }
}

__global__ void __launch_bounds__(256, 4) v72_rank4_ce_loss_bwd_kernel(
    Rank4CeV72Config cfg,
    const float* logits,
    const std::uint8_t* targets,
    const float* soft_targets,  // optional [B, 4, 4] probability distribution (sum <= 0 -> ignore)
    float* d_logits_out,
    float* d_loss_sum_out
) {
    // Single-CTA 2-pass exact active-count normalization so masked held-out lanes (e.g. 1/8 TV
    // calib holdout) never dilute loss or gradients by 7/8.
    constexpr int kBlockThreads = 256;
    const int total = cfg.batch * 4;
    const int tid = static_cast<int>(threadIdx.x);

    int local_active = 0;
    for (int bs = tid; bs < total; bs += kBlockThreads) {
        if (soft_targets != nullptr) {
            const float* sp = soft_targets + static_cast<Sz>(bs) * 4U;
            const float qsum = sp[0] + sp[1] + sp[2] + sp[3];
            if (qsum > 0.5F) {
                ++local_active;
            }
        } else {
            const int tgt = (targets != nullptr) ? static_cast<int>(targets[bs]) : -1;
            if (tgt >= 0 && tgt < 4) {
                ++local_active;
            }
        }
    }
    __shared__ int s_active[8];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_active += __shfl_down_sync(kFullMask, local_active, off);
    }
    if ((tid & 31) == 0) {
        s_active[tid >> 5] = local_active;
    }
    __syncthreads();
    if (tid == 0) {
        s_active[0] = s_active[0] + s_active[1] + s_active[2] + s_active[3] + s_active[4] +
            s_active[5] + s_active[6] + s_active[7];
    }
    __syncthreads();

    const int active_cnt = s_active[0];
    const float scale =
        (active_cnt > 0) ? (cfg.loss_weight / static_cast<float>(active_cnt)) : 0.0F;
    float loss_acc = 0.0F;
    for (int bs = tid; bs < total; bs += kBlockThreads) {
        const float* lp = logits + static_cast<Sz>(bs) * 4U;
        float* dp = d_logits_out + static_cast<Sz>(bs) * 4U;
        float q0 = 0.0F;
        float q1 = 0.0F;
        float q2 = 0.0F;
        float q3 = 0.0F;
        bool valid = (active_cnt > 0);
        if (valid) {
            if (soft_targets != nullptr) {
                const float* sp = soft_targets + static_cast<Sz>(bs) * 4U;
                q0 = sp[0];
                q1 = sp[1];
                q2 = sp[2];
                q3 = sp[3];
                const float qsum = q0 + q1 + q2 + q3;
                if (!(qsum > 0.5F)) {
                    dp[0] = dp[1] = dp[2] = dp[3] = 0.0F;
                    valid = false;
                } else {
                    const float inv_q = 1.0F / qsum;
                    q0 *= inv_q;
                    q1 *= inv_q;
                    q2 *= inv_q;
                    q3 *= inv_q;
                }
            } else {
                const int tgt = (targets != nullptr) ? static_cast<int>(targets[bs]) : -1;
                if (tgt < 0 || tgt >= 4) {
                    dp[0] = dp[1] = dp[2] = dp[3] = 0.0F;
                    valid = false;
                } else {
                    q0 = (tgt == 0) ? 1.0F : 0.0F;
                    q1 = (tgt == 1) ? 1.0F : 0.0F;
                    q2 = (tgt == 2) ? 1.0F : 0.0F;
                    q3 = (tgt == 3) ? 1.0F : 0.0F;
                }
            }
        } else {
            dp[0] = dp[1] = dp[2] = dp[3] = 0.0F;
        }
        if (valid) {
            const float l0 = lp[0];
            const float l1 = lp[1];
            const float l2 = lp[2];
            const float l3 = lp[3];
            const float mx = fmaxf(fmaxf(l0, l1), fmaxf(l2, l3));
            const float e0 = expf(l0 - mx);
            const float e1 = expf(l1 - mx);
            const float e2 = expf(l2 - mx);
            const float e3 = expf(l3 - mx);
            const float sm = e0 + e1 + e2 + e3;
            const float inv_sm = 1.0F / sm;
            const float lz = mx + logf(sm);
            dp[0] = (e0 * inv_sm - q0) * scale;
            dp[1] = (e1 * inv_sm - q1) * scale;
            dp[2] = (e2 * inv_sm - q2) * scale;
            dp[3] = (e3 * inv_sm - q3) * scale;
            if (d_loss_sum_out != nullptr) {
                loss_acc +=
                    -(q0 * (l0 - lz) + q1 * (l1 - lz) + q2 * (l2 - lz) + q3 * (l3 - lz)) * scale;
            }
        }
    }
    if (d_loss_sum_out != nullptr) {
        block_atomic_add_f32(loss_acc, d_loss_sum_out);
    }
}

__global__ void __launch_bounds__(256, 4) v72_bce_logits_loss_bwd_kernel(
    BceLogitsV72Config cfg,
    const float* logits,
    const float* targets,
    float* d_logits_out,
    float* d_loss_sum_out
) {
    // Single-CTA 2-pass active-count normalization: negative target sentinels (y < 0.0F, used to
    // mask non-hero opponent turns in league mode) receive zero grad/loss and do not dilute scale.
    constexpr int kBlockThreads = 256;
    const int tid = static_cast<int>(threadIdx.x);

    int local_active = 0;
    for (int idx = tid; idx < cfg.numel; idx += kBlockThreads) {
        if (targets[idx] >= 0.0F) {
            ++local_active;
        }
    }
    __shared__ int s_active[8];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_active += __shfl_down_sync(kFullMask, local_active, off);
    }
    if ((tid & 31) == 0) {
        s_active[tid >> 5] = local_active;
    }
    __syncthreads();
    if (tid == 0) {
        s_active[0] = s_active[0] + s_active[1] + s_active[2] + s_active[3] + s_active[4] +
            s_active[5] + s_active[6] + s_active[7];
    }
    __syncthreads();

    const int active_cnt = s_active[0];
    const float scale =
        (active_cnt > 0) ? (cfg.loss_weight / static_cast<float>(active_cnt)) : 0.0F;
    float loss_acc = 0.0F;
    for (int idx = tid; idx < cfg.numel; idx += kBlockThreads) {
        const float y = targets[idx];
        if (!(y >= 0.0F) || active_cnt <= 0) {
            d_logits_out[idx] = 0.0F;
            continue;
        }
        const float x = logits[idx];
        const float p = 1.0F / (1.0F + expf(-x));
        d_logits_out[idx] = (p - y) * scale;
        if (d_loss_sum_out != nullptr) {
            const float max_x = fmaxf(x, 0.0F);
            loss_acc += (max_x - x * y + log1pf(expf(-fabsf(x)))) * scale;
        }
    }
    if (d_loss_sum_out != nullptr) {
        block_atomic_add_f32(loss_acc, d_loss_sum_out);
    }
}

__global__ void __launch_bounds__(256, 4) v72_cand_mse_loss_bwd_kernel(
    CandMseV72Config cfg,
    const float* q_pred,
    const float* q_target,
    const float* mask_opt,
    float* d_q_pred_out,
    float* d_loss_sum_out
) {
    // Single-CTA 2-pass exact active-mask normalization (matching v72_rank4_ce_loss_bwd_kernel
    // and preventing masked-slot NaN leaks by skipping q_target reads where !(m > 0.0F)).
    constexpr int kBlockThreads = 256;
    const int tid = static_cast<int>(threadIdx.x);

    float local_active = 0.0F;
    if (mask_opt != nullptr) {
        for (int idx = tid; idx < cfg.total_cands; idx += kBlockThreads) {
            const float m = mask_opt[idx];
            if (m > 0.0F) {
                local_active += m;
            }
        }
    } else if (tid == 0) {
        local_active = static_cast<float>(cfg.total_cands);
    }
    __shared__ float s_active[8];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_active += __shfl_down_sync(kFullMask, local_active, off);
    }
    if ((tid & 31) == 0) {
        s_active[tid >> 5] = local_active;
    }
    __syncthreads();
    if (tid == 0) {
        s_active[0] = s_active[0] + s_active[1] + s_active[2] + s_active[3] + s_active[4] +
            s_active[5] + s_active[6] + s_active[7];
    }
    __syncthreads();

    const float active_sum = s_active[0];
    const float scale = (active_sum > 0.0F) ? (cfg.loss_weight / fmaxf(active_sum, 1.0F)) : 0.0F;
    float loss_acc = 0.0F;
    for (int idx = tid; idx < cfg.total_cands; idx += kBlockThreads) {
        const float m = (mask_opt != nullptr) ? mask_opt[idx] : 1.0F;
        if (!(m > 0.0F) || !(active_sum > 0.0F)) {
            d_q_pred_out[idx] = 0.0F;
            continue;
        }
        const float diff = q_pred[idx] - q_target[idx];
        d_q_pred_out[idx] = m * diff * scale;
        if (d_loss_sum_out != nullptr) {
            loss_acc += 0.5F * m * diff * diff * scale;
        }
    }
    if (d_loss_sum_out != nullptr) {
        block_atomic_add_f32(loss_acc, d_loss_sum_out);
    }
}

}  // namespace

void launch_v72_pma4_pool_fwd(
    const Pma4V72Config& cfg,
    const Pma4V72FwdViews& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0 || cfg.seq_len <= 0 || cfg.seq_len > kMaxSeq || cfg.width <= 0 ||
        (cfg.width % 8) != 0 || cfg.width > 1024 || cfg.seeds <= 0 || cfg.seeds > kV72PmaSeeds ||
        v.encoded == nullptr || v.seeds == nullptr || v.pooled_out == nullptr) {
        throw std::invalid_argument("launch_v72_pma4_pool_fwd: invalid args");
    }
    const unsigned int blocks = static_cast<unsigned int>(cfg.batch);
    v72_pma4_pool_fwd_kernel<<<blocks, 128U, 0U, stream>>>(cfg, v);
    check_cuda(cudaGetLastError(), "v72_pma4_pool_fwd");
}

void launch_v72_pma4_pool_bwd(
    const Pma4V72Config& cfg,
    const Pma4V72BwdViews& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0 || cfg.seq_len <= 0 || cfg.seq_len > kMaxSeq || cfg.width <= 0 ||
        (cfg.width % 8) != 0 || cfg.width > 1024 || cfg.seeds <= 0 || cfg.seeds > kV72PmaSeeds ||
        v.encoded == nullptr || v.seeds == nullptr || v.attn_w == nullptr ||
        v.d_pooled == nullptr || v.d_encoded_f32_io == nullptr || v.d_seeds_f32_io == nullptr) {
        throw std::invalid_argument("launch_v72_pma4_pool_bwd: invalid args");
    }
    const unsigned int blocks = static_cast<unsigned int>(cfg.batch < 512 ? cfg.batch : 512);
    v72_pma4_pool_bwd_kernel<<<blocks, 128U, 0U, stream>>>(cfg, v);
    check_cuda(cudaGetLastError(), "v72_pma4_pool_bwd");
}

void launch_v72_extract_slices(
    int batch,
    int width,
    const SliceExtractV72Views& v,
    cudaStream_t stream
) {
    if (batch <= 0 || width <= 0 || (width % 8) != 0) {
        return;
    }
    const Sz total = static_cast<Sz>(batch) * 39U * static_cast<Sz>(width >> 3);
    const unsigned int blocks = static_cast<unsigned int>((total + 255U) / 256U);
    v72_extract_slices_kernel<<<blocks, 256U, 0U, stream>>>(batch, width, v);
    check_cuda(cudaGetLastError(), "v72_extract_slices");
}

void launch_v72_scatter_add_slices(
    int batch,
    int width,
    const SliceScatterV72Views& v,
    cudaStream_t stream
) {
    if (batch <= 0 || width <= 0 || (width % 8) != 0) {
        return;
    }
    const Sz total = static_cast<Sz>(batch) * 39U * static_cast<Sz>(width >> 3);
    const unsigned int blocks = static_cast<unsigned int>((total + 255U) / 256U);
    v72_scatter_add_slices_kernel<<<blocks, 256U, 0U, stream>>>(batch, width, v);
    check_cuda(cudaGetLastError(), "v72_scatter_add_slices");
}

void launch_v72_rank4_ce_loss_bwd(
    const Rank4CeV72Config& cfg,
    const float* logits_f32,
    const std::uint8_t* targets_u8,
    float* d_logits_out,
    float* d_loss_sum_out,
    cudaStream_t stream,
    const float* soft_targets_f32
) {
    if (cfg.batch <= 0) {
        return;
    }
    v72_rank4_ce_loss_bwd_kernel<<<1U, 256U, 0U, stream>>>(
        cfg,
        logits_f32,
        targets_u8,
        soft_targets_f32,
        d_logits_out,
        d_loss_sum_out
    );
    check_cuda(cudaGetLastError(), "v72_rank4_ce_loss_bwd");
}

void launch_v72_bce_logits_loss_bwd(
    const BceLogitsV72Config& cfg,
    const float* logits_f32,
    const float* targets_f32,
    float* d_logits_out,
    float* d_loss_sum_out,
    cudaStream_t stream
) {
    if (cfg.numel <= 0) {
        return;
    }
    v72_bce_logits_loss_bwd_kernel<<<1U, 256U, 0U, stream>>>(
        cfg,
        logits_f32,
        targets_f32,
        d_logits_out,
        d_loss_sum_out
    );
    check_cuda(cudaGetLastError(), "v72_bce_logits_loss_bwd");
}

void launch_v72_cand_mse_loss_bwd(
    const CandMseV72Config& cfg,
    const float* q_pred_f32,
    const float* q_target_f32,
    const float* mask_opt,
    float* d_q_pred_out,
    float* d_loss_sum_out,
    cudaStream_t stream
) {
    if (cfg.total_cands <= 0) {
        return;
    }
    v72_cand_mse_loss_bwd_kernel<<<1U, 256U, 0U, stream>>>(
        cfg,
        q_pred_f32,
        q_target_f32,
        mask_opt,
        d_q_pred_out,
        d_loss_sum_out
    );
    check_cuda(cudaGetLastError(), "v72_cand_mse_loss_bwd");
}

}  // namespace hydra3::v72
