#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "detail/token_pack.cuh"
#include "hydra3/config.hpp"
#include "hydra3/kernels.cuh"

namespace hydra3::kernels {

namespace {

constexpr unsigned int kFullMask = 0xFFFFFFFFU;
constexpr int kSampleWarpsPerBlock = 4;
constexpr int kSampleBlockThreads = kSampleWarpsPerBlock * 32;
constexpr std::size_t kTokenElems =
    static_cast<std::size_t>(kTokenCount) * static_cast<std::size_t>(kTokenWidth);  // 1872

// Loss, minibatch gathering, gradient norm, and vectorized AdamW, with no host synchronisation.

__global__ void count_actor_rows_kernel(
    const std::uint8_t* __restrict__ legal_count,
    const float* __restrict__ actor_weight,
    std::uint32_t* __restrict__ d_actor_rows,
    int batch,
    bool critic_only
) {
    if (critic_only) {
        if (threadIdx.x == 0U) {
            *d_actor_rows = 0U;
        }
        return;
    }
    __shared__ std::uint32_t s_cnt[256];
    std::uint32_t local = 0U;
    for (int i = static_cast<int>(threadIdx.x); i < batch; i += static_cast<int>(blockDim.x)) {
        if (legal_count[i] > 1U && (actor_weight == nullptr || actor_weight[i] > 0.0f)) {
            ++local;
        }
    }
    s_cnt[threadIdx.x] = local;
    __syncthreads();
    for (unsigned int s = 128U; s > 0U; s >>= 1U) {
        if (threadIdx.x < s) {
            s_cnt[threadIdx.x] += s_cnt[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0U) {
        *d_actor_rows = s_cnt[0];
    }
}

// One warp handles decision b over the ragged logits from offsets[b] to
// offsets[b] + legal_count[b]. It computes the exact PPO or behaviour-cloning
// loss, the exact d_logits and d_value, and six device metrics:
// [total_loss, policy_sum, entropy_sum, value_sum, kl_sum, clip_hits].
__device__ __forceinline__ float four_class_ce_grad_row(
    const float* __restrict__ value_f32,
    float* __restrict__ d_value_f32,
    int b,
    int cls,
    int batch,
    float value_coef,
    int lane
) {
    const std::size_t vbase = static_cast<std::size_t>(b) * 4U;
    const float z0 = value_f32[vbase + 0U];
    const float z1 = value_f32[vbase + 1U];
    const float z2 = value_f32[vbase + 2U];
    const float z3 = value_f32[vbase + 3U];
    const float mx_v = fmaxf(fmaxf(z0, z1), fmaxf(z2, z3));
    const float e0 = expf(z0 - mx_v);
    const float e1 = expf(z1 - mx_v);
    const float e2 = expf(z2 - mx_v);
    const float e3 = expf(z3 - mx_v);
    const float se = e0 + e1 + e2 + e3;
    const float inv_se = 1.0f / se;
    const float lse_v = mx_v + logf(se);
    const float z_cls = (cls == 0) ? z0 : ((cls == 1) ? z1 : ((cls == 2) ? z2 : z3));
    const float ce = lse_v - z_cls;
    if (lane == 0 && d_value_f32 != nullptr) {
        const float scale = value_coef / static_cast<float>(batch);
        d_value_f32[vbase + 0U] = scale * (e0 * inv_se - ((cls == 0) ? 1.0f : 0.0f));
        d_value_f32[vbase + 1U] = scale * (e1 * inv_se - ((cls == 1) ? 1.0f : 0.0f));
        d_value_f32[vbase + 2U] = scale * (e2 * inv_se - ((cls == 2) ? 1.0f : 0.0f));
        d_value_f32[vbase + 3U] = scale * (e3 * inv_se - ((cls == 3) ? 1.0f : 0.0f));
    }
    return ce;
}

__device__ __forceinline__ int target_to_placement_class(float t) {
    const int raw_cls = static_cast<int>(lroundf(1.5f - t));
    return (raw_cls < 0) ? 0 : ((raw_cls > 3) ? 3 : raw_cls);
}

__global__ void __launch_bounds__(kSampleBlockThreads) ppo_or_bc_loss_bwd_kernel(
    const float* __restrict__ logits_f32,
    const float* __restrict__ value_f32,
    const std::uint32_t* __restrict__ offsets,
    const std::uint8_t* __restrict__ legal_count,
    const std::uint8_t* __restrict__ chosen_idx,
    const float* __restrict__ target,
    const float* __restrict__ old_logp,
    const float* __restrict__ old_value,
    float* __restrict__ d_logits_f32,
    float* __restrict__ d_value_f32,
    float* __restrict__ d_metrics6,
    const std::uint32_t* __restrict__ d_actor_rows,
    int batch,
    bool bc_mode,
    float ppo_clip,
    float value_coef,
    float entropy_coef,
    int critic_classes,
    float ppo_lambda,
    const float* __restrict__ precomputed_adv,
    const float* __restrict__ actor_weight,
    const float* __restrict__ critic_weight,
    bool chord_parabolic,
    bool critic_only
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int b = static_cast<int>(blockIdx.x) * kSampleWarpsPerBlock + warp;

    __shared__ float s_m[kSampleWarpsPerBlock][6];
    if (b >= batch && lane < 6) {
        s_m[warp][lane] = 0.0f;
    }

    if (b < batch) {
        const float aw = (actor_weight != nullptr) ? actor_weight[b] : 1.0f;
        const float cw = (critic_weight != nullptr) ? critic_weight[b] : 1.0f;
        const int lc = static_cast<int>(legal_count[b]);
        const bool is_actor = !critic_only && (logits_f32 != nullptr) && (lc > 1) && (aw > 0.0f);
        const std::uint32_t off = is_actor ? offsets[b] : 0U;
        const int chosen = is_actor ? static_cast<int>(chosen_idx[b]) : 0;
        const std::uint32_t actor_rows = *d_actor_rows;
        const float inv_rows = (actor_rows > 0U) ? (1.0f / static_cast<float>(actor_rows)) : 0.0f;

        // Cache logits in registers (lc <= 87 < 3*32) so logits_f32 is read once.
        float z_reg[3]{0.0f, 0.0f, 0.0f};
        float p_reg[3]{0.0f, 0.0f, 0.0f};
        float mx = -INFINITY;
        float sum_exp = 0.0f;
        float lse = 0.0f;
        float inv_sum = 0.0f;
        float H = 0.0f;
        float z_chosen = 0.0f;
        if (is_actor) {
#pragma unroll
            for (int r = 0; r < 3; ++r) {
                const int k = r * 32 + lane;
                if (k < lc) {
                    const float z = logits_f32[off + static_cast<std::uint32_t>(k)];
                    z_reg[r] = z;
                    mx = fmaxf(mx, z);
                }
            }
#pragma unroll
            for (int s = 16; s > 0; s >>= 1) {
                mx = fmaxf(mx, __shfl_xor_sync(kFullMask, mx, s));
            }
#pragma unroll
            for (int r = 0; r < 3; ++r) {
                const int k = r * 32 + lane;
                if (k < lc) {
                    const float e = expf(z_reg[r] - mx);
                    p_reg[r] = e;
                    sum_exp += e;
                }
            }
#pragma unroll
            for (int s = 16; s > 0; s >>= 1) {
                sum_exp += __shfl_xor_sync(kFullMask, sum_exp, s);
            }
            lse = mx + logf(sum_exp);
            inv_sum = 1.0f / sum_exp;

            float ent_part = 0.0f;
#pragma unroll
            for (int r = 0; r < 3; ++r) {
                const int k = r * 32 + lane;
                if (k < lc) {
                    const float p = p_reg[r] * inv_sum;
                    p_reg[r] = p;
                    ent_part -= p * (z_reg[r] - lse);
                }
            }
#pragma unroll
            for (int s = 16; s > 0; s >>= 1) {
                ent_part += __shfl_xor_sync(kFullMask, ent_part, s);
            }
            H = ent_part;
            const int c_r = chosen >> 5;
            const int c_lane = chosen & 31;
            const float z_mine = (c_r == 0) ? z_reg[0] : ((c_r == 1) ? z_reg[1] : z_reg[2]);
            z_chosen = __shfl_sync(kFullMask, z_mine, c_lane);
        }

        // Scalar PPO and behaviour-cloning terms, computed identically by every lane
        // in the warp.
        const float lp_c = is_actor ? (z_chosen - lse) : 0.0f;
        float A = 0.0f;
        float B = 0.0f;
        float per_policy = 0.0f;
        float per_val = 0.0f;
        float kl_term = 0.0f;
        float clip_hit = 0.0f;
        float row_loss = 0.0f;

        if (bc_mode) {
            if (value_f32 != nullptr && target != nullptr && value_coef > 0.0f) {
                const float t = target[b];
                if (critic_classes == 4) {
                    const int cls = target_to_placement_class(t);
                    per_val = four_class_ce_grad_row(
                        value_f32,
                        d_value_f32,
                        b,
                        cls,
                        batch,
                        value_coef * cw,
                        lane
                    );
                    row_loss = value_coef * cw * per_val / static_cast<float>(batch);
                } else {
                    const float v = value_f32[b];
                    const float diff = v - t;
                    per_val = 0.5f * diff * diff;
                    row_loss = value_coef * cw * per_val / static_cast<float>(batch);
                    if (lane == 0 && d_value_f32 != nullptr) {
                        d_value_f32[b] = value_coef * cw * diff / static_cast<float>(batch);
                    }
                }
            }
            if (is_actor && actor_rows > 0U) {
                const float p_c = expf(lp_c);
                const float phi = chord_parabolic ? (4.0f * p_c * (1.0f - p_c)) : 1.0f;
                per_policy = -lp_c;
                A = -inv_rows * aw * phi;
                row_loss += (aw * phi * per_policy) * inv_rows;
            }
        } else {
            const float t = target[b];
            const int cls = target_to_placement_class(t);
            if (critic_classes == 4) {
                if (value_f32 != nullptr) {
                    per_val = four_class_ce_grad_row(
                        value_f32,
                        d_value_f32,
                        b,
                        cls,
                        batch,
                        value_coef * cw,
                        lane
                    );
                    row_loss = value_coef * cw * per_val / static_cast<float>(batch);
                }
            } else {
                const float v = (value_f32 != nullptr) ? value_f32[b] : 0.0f;
                const float diff = v - t;
                per_val = 0.5f * diff * diff;
                row_loss = value_coef * cw * per_val / static_cast<float>(batch);
                if (lane == 0 && d_value_f32 != nullptr) {
                    d_value_f32[b] = value_coef * cw * diff / static_cast<float>(batch);
                }
            }
            if (is_actor && actor_rows > 0U) {
                const float u_real =
                    ((cls == 0) ? 6.0f : ((cls == 1) ? 3.0f : ((cls == 3) ? -ppo_lambda : 0.0f))) *
                    (1.0f / 6.0f);
                const float adv = (precomputed_adv != nullptr)
                    ? precomputed_adv[b]
                    : (((critic_classes == 4) ? u_real : t) - old_value[b]);
                const float lr = lp_c - old_logp[b];
                const float lr_c = fminf(lr, 20.0f);
                const float ratio = expf(lr_c);
                const float clipped = fminf(fmaxf(ratio, 1.0f - ppo_clip), 1.0f + ppo_clip);
                const float s1 = ratio * adv;
                const float s2 = clipped * adv;
                per_policy = -fminf(s1, s2);
                const bool pick = ((adv * (ratio - clipped) <= 0.0f) && (lr < 20.0f));
                A = pick ? (-inv_rows * aw * adv * ratio) : 0.0f;
                B = entropy_coef * inv_rows * aw;
                row_loss += aw * (per_policy - entropy_coef * H) * inv_rows;
                const float dr = ratio - 1.0f;
                kl_term = dr - lr;
                clip_hit = (fabsf(dr) > ppo_clip) ? 1.0f : 0.0f;
            }
        }

        // Write exact d_logits directly from register cache (forced lc <= 1 rows
        // already have zeroed d_logits from cudaMemsetAsync).
        if (is_actor) {
#pragma unroll
            for (int r = 0; r < 3; ++r) {
                const int k = r * 32 + lane;
                if (k < lc) {
                    const float p = p_reg[r];
                    const float lp = z_reg[r] - lse;
                    const float ind = (k == chosen) ? 1.0f : 0.0f;
                    d_logits_f32[off + static_cast<std::uint32_t>(k)] =
                        A * (ind - p) + B * p * (lp + H);
                }
            }
        }

        if (lane == 0) {
            s_m[warp][0] = row_loss;
            s_m[warp][1] = is_actor ? per_policy : 0.0f;
            s_m[warp][2] = is_actor ? H : 0.0f;
            s_m[warp][3] = per_val;
            s_m[warp][4] = is_actor ? kl_term : 0.0f;
            s_m[warp][5] = is_actor ? clip_hit : 0.0f;
        }
    }
    __syncthreads();
    if (threadIdx.x < 6U && d_metrics6 != nullptr) {
        const float sum =
            s_m[0][threadIdx.x] + s_m[1][threadIdx.x] + s_m[2][threadIdx.x] + s_m[3][threadIdx.x];
        if (sum != 0.0f) {
            atomicAdd(&d_metrics6[threadIdx.x], sum);
        }
    }
}

// Phase 1 of the minibatch gather: single-CTA deterministic prefix scan that
// assigns monotonically increasing candidate offsets with zero global atomics,
// writes *d_total_cands directly (no preceding cudaMemsetAsync), and copies
// only the non-null per-decision scalars.
__global__ void __launch_bounds__(256) gather_minibatch_meta_kernel(
    const ArchiveGatherSrc src,
    const std::uint32_t* __restrict__ mb_indices,
    const std::uint32_t* __restrict__ d_mb_cursor,
    const MinibatchDst dst,
    int batch,
    int cand_cap
) {
    __shared__ std::uint32_t s_warp_off[8];
    __shared__ std::uint32_t s_chunk_tot;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::size_t perm_off = (d_mb_cursor != nullptr)
        ? (static_cast<std::size_t>(*d_mb_cursor) * static_cast<std::size_t>(batch))
        : 0U;

    std::uint32_t running_base = 0U;
    for (int base = 0; base < batch; base += 256) {
        const int i = base + tid;
        std::uint32_t src_d = 0U;
        std::uint8_t lc = 0U;
        if (i < batch) {
            src_d = mb_indices[perm_off + static_cast<std::size_t>(i)];
            lc = src.legal_count[src_d];
        }
        std::uint32_t scan = static_cast<std::uint32_t>(lc);
#pragma unroll
        for (int stride = 1; stride < 32; stride <<= 1) {
            const std::uint32_t prev = __shfl_up_sync(kFullMask, scan, stride);
            if (lane >= stride) {
                scan += prev;
            }
        }
        if (lane == 31) {
            s_warp_off[warp] = scan;
        }
        __syncthreads();

        if (warp == 0) {
            std::uint32_t wv = (lane < 8) ? s_warp_off[lane] : 0U;
            std::uint32_t wscan = wv;
#pragma unroll
            for (int stride = 1; stride < 8; stride <<= 1) {
                const std::uint32_t prev = __shfl_up_sync(kFullMask, wscan, stride);
                if (lane >= stride) {
                    wscan += prev;
                }
            }
            if (lane < 8) {
                s_warp_off[lane] = wscan - wv;
            }
            if (lane == 7) {
                s_chunk_tot = wscan;
            }
        }
        __syncthreads();

        const std::uint32_t off =
            running_base + s_warp_off[warp] + (scan - static_cast<std::uint32_t>(lc));
        running_base += s_chunk_tot;

        if (i < batch) {
            if (off + static_cast<std::uint32_t>(lc) <= static_cast<std::uint32_t>(cand_cap)) {
                dst.offsets[i] = off;
                dst.legal_count[i] = lc;
            } else {
                dst.offsets[i] = 0U;
                dst.legal_count[i] = 0U;
            }
            dst.chosen_idx[i] = src.chosen_idx[src_d];
            if (src.target != nullptr && dst.target != nullptr) {
                dst.target[i] = src.target[src_d];
            }
            if (src.old_logp != nullptr && dst.old_logp != nullptr) {
                dst.old_logp[i] = src.old_logp[src_d];
            }
            if (src.old_value != nullptr && dst.old_value != nullptr) {
                dst.old_value[i] = src.old_value[src_d];
            }
            if (src.adv != nullptr && dst.adv != nullptr) {
                dst.adv[i] = src.adv[src_d];
            }
            if (src.actor_weight != nullptr && dst.actor_weight != nullptr) {
                dst.actor_weight[i] = src.actor_weight[src_d];
            }
            if (src.critic_weight != nullptr && dst.critic_weight != nullptr) {
                dst.critic_weight[i] = src.critic_weight[src_d];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        *dst.d_total_cands = running_base;
    }
}

__global__ void accum_epoch_metrics_kernel(
    const float* __restrict__ d_mb_metrics6,
    const std::uint32_t* __restrict__ d_mb_actor_rows,
    float* __restrict__ d_epoch_metrics6,
    std::uint64_t* __restrict__ d_epoch_actor_rows,
    std::uint32_t* __restrict__ d_mb_cursor
) {
    const unsigned int tid = threadIdx.x;
    if (tid < 6U) {
        d_epoch_metrics6[tid] += d_mb_metrics6[tid];
    } else if (tid == 6U) {
        *d_epoch_actor_rows += static_cast<std::uint64_t>(*d_mb_actor_rows);
    } else if (tid == 7U && d_mb_cursor != nullptr) {
        *d_mb_cursor += 1U;
    }
}

// Phase 2 of the minibatch gather: copy the tokens in 16-byte vectors and the
// ragged desc_i8 rows.
__global__ void gather_minibatch_payload_kernel(
    const ArchiveGatherSrc src,
    const std::uint32_t* __restrict__ mb_indices,
    const std::uint32_t* __restrict__ d_mb_cursor,
    const MinibatchDst dst,
    int batch
) {
    const int i = static_cast<int>(blockIdx.x);
    if (i >= batch) {
        return;
    }
    const std::size_t perm_off = (d_mb_cursor != nullptr)
        ? (static_cast<std::size_t>(*d_mb_cursor) * static_cast<std::size_t>(batch))
        : 0U;
    const std::uint32_t src_d = mb_indices[perm_off + static_cast<std::size_t>(i)];
    if (src.tokens_packed != nullptr) {
        detail::unpack_token_block_816b_to_bf16(
            src.tokens_packed + static_cast<std::size_t>(src_d) * detail::kPackedTokenBytes,
            dst.tokens + static_cast<std::size_t>(i) * kTokenElems
        );
    } else {
        constexpr std::size_t kTokenUint4s = (kTokenElems * sizeof(std::uint16_t)) / sizeof(uint4);
        const auto* st = reinterpret_cast<const uint4*>(
            src.tokens + static_cast<std::size_t>(src_d) * kTokenElems
        );
        auto* dt = reinterpret_cast<uint4*>(dst.tokens + static_cast<std::size_t>(i) * kTokenElems);
        for (std::size_t k = threadIdx.x; k < kTokenUint4s; k += blockDim.x) {
            dt[k] = st[k];
        }
    }
    const int lc = static_cast<int>(dst.legal_count[i]);
    const std::uint32_t src_off = src.offsets[src_d];
    const std::uint32_t dst_off = dst.offsets[i];
    const auto* sd = reinterpret_cast<const uint4*>(src.desc_i8);
    auto* dd = reinterpret_cast<uint4*>(dst.desc_i8);
    for (int k = static_cast<int>(threadIdx.x); k < lc; k += static_cast<int>(blockDim.x)) {
        dd[dst_off + static_cast<std::uint32_t>(k)] = sd[src_off + static_cast<std::uint32_t>(k)];
    }
}

// First of the two zero-sync optimizer kernels. It computes the squared global L2
// gradient norm and flags non-finite values.
__global__ __launch_bounds__(256) void gradnorm_partial_kernel(
    const float* __restrict__ grad_fp32,
    std::size_t start_n4,
    std::size_t n4,
    float* __restrict__ d_sum_sq,
    std::uint32_t* __restrict__ d_nonfinite_flag
) {
    const std::size_t tid =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
    const auto* g4 = reinterpret_cast<const float4*>(grad_fp32);

    float acc = 0.0f;
    std::uint32_t bad = 0U;
    for (std::size_t i = start_n4 + tid; i < n4; i += stride) {
        const float4 v = g4[i];
        if (!isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) || !isfinite(v.w)) {
            bad = 1U;
        }
        acc += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(kFullMask, acc, off);
        bad |= __shfl_xor_sync(kFullMask, bad, off);
    }
    __shared__ float s_sum[8];
    __shared__ std::uint32_t s_bad[8];
    if ((threadIdx.x & 31U) == 0U) {
        s_sum[threadIdx.x >> 5U] = acc;
        s_bad[threadIdx.x >> 5U] = bad;
    }
    __syncthreads();
    if (threadIdx.x == 0U) {
        float tot = 0.0f;
        std::uint32_t any_bad = 0U;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            tot += s_sum[w];
            any_bad |= s_bad[w];
        }
        atomicAdd(d_sum_sq, tot);
        if (any_bad != 0U) {
            atomicOr(d_nonfinite_flag, 1U);
        }
    }
}

// Second of the two zero-sync optimizer kernels: clipped vectorized decoupled
// AdamW and the BF16 compute copy. It matches torch.optim.AdamW(lr, betas, eps,
// weight_decay) with clip_grad_norm_(max_grad_norm), with no host synchronisation:
// it reads d_sum_sq, d_nonfinite_flag, and d_step_t directly from device memory.
__global__ __launch_bounds__(256) void adamw_vec4_kernel(
    float* __restrict__ fp32_master,
    float* __restrict__ adam_m,
    float* __restrict__ adam_v,
    const float* __restrict__ grad_fp32,
    __nv_bfloat16* __restrict__ bf16_compute,
    std::size_t start_n4,
    std::size_t n4,
    float lr,
    float min_lr,
    std::uint32_t warmup_steps,
    std::uint32_t total_steps,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float max_grad_norm,
    const float* __restrict__ d_sum_sq,
    const std::uint32_t* __restrict__ d_nonfinite_flag,
    std::uint32_t* __restrict__ d_step_t
) {
    if (*d_nonfinite_flag != 0U) {
        return;
    }
    __shared__ float s_scalars[4];
    if (threadIdx.x == 0U) {
        const std::uint32_t step = *d_step_t + 1U;
        const float total_norm = sqrtf(*d_sum_sq);
        const float clip_coef =
            (max_grad_norm > 0.0f) ? fminf(1.0f, max_grad_norm / (total_norm + 1e-6f)) : 1.0f;
        const float bc1 = 1.0f - powf(beta1, static_cast<float>(step));
        const float bc2 = 1.0f - powf(beta2, static_cast<float>(step));
        float eff_lr = lr;
        if (warmup_steps > 0U && step <= warmup_steps) {
            eff_lr = lr * (static_cast<float>(step) / static_cast<float>(warmup_steps));
        } else if (total_steps > warmup_steps) {
            const float prog = fminf(
                1.0f,
                fmaxf(
                    0.0f,
                    static_cast<float>(step - warmup_steps) /
                        static_cast<float>(total_steps - warmup_steps)
                )
            );
            eff_lr =
                min_lr + 0.5f * (lr - min_lr) * (1.0f + __cosf(3.14159265358979323846f * prog));
        }
        s_scalars[0] = clip_coef;
        s_scalars[1] = eff_lr / bc1;
        s_scalars[2] = rsqrtf(bc2);
        s_scalars[3] = 1.0f - eff_lr * weight_decay;
    }
    __syncthreads();
    const float clip_coef = s_scalars[0];
    const float step_size = s_scalars[1];
    const float inv_sqrt_bc2 = s_scalars[2];
    const float wd_scale = s_scalars[3];
    const float one_m_b1 = 1.0f - beta1;
    const float one_m_b2 = 1.0f - beta2;

    const std::size_t tid =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);

    auto* p4 = reinterpret_cast<float4*>(fp32_master);
    auto* m4 = reinterpret_cast<float4*>(adam_m);
    auto* v4 = reinterpret_cast<float4*>(adam_v);
    const auto* g4 = reinterpret_cast<const float4*>(grad_fp32);
    auto* b4 = reinterpret_cast<uint2*>(bf16_compute);

    auto upd = [&](float& p, float& m, float& v, float g_raw) {
        const float g = g_raw * clip_coef;
        p *= wd_scale;
        m = beta1 * m + one_m_b1 * g;
        v = beta2 * v + one_m_b2 * g * g;
        p -= step_size * m / (sqrtf(v) * inv_sqrt_bc2 + eps);
    };

    for (std::size_t i = start_n4 + tid; i < n4; i += stride) {
        float4 p = p4[i];
        float4 m = m4[i];
        float4 v = v4[i];
        const float4 g = g4[i];
        upd(p.x, m.x, v.x, g.x);
        upd(p.y, m.y, v.y, g.y);
        upd(p.z, m.z, v.z, g.z);
        upd(p.w, m.w, v.w, g.w);
        p4[i] = p;
        m4[i] = m;
        v4[i] = v;
        if (b4 != nullptr) {
            const __nv_bfloat162 lo = __floats2bfloat162_rn(p.x, p.y);
            const __nv_bfloat162 hi = __floats2bfloat162_rn(p.z, p.w);
            uint2 pack;
            pack.x = *reinterpret_cast<const unsigned int*>(&lo);
            pack.y = *reinterpret_cast<const unsigned int*>(&hi);
            b4[i] = pack;
        }
    }
}

__global__ void increment_step_if_finite_kernel(
    const std::uint32_t* __restrict__ d_step_nonfinite,
    std::uint32_t* __restrict__ d_epoch_nonfinite,
    std::uint32_t* __restrict__ d_step_t
) {
    if (*d_step_nonfinite == 0U) {
        *d_step_t = *d_step_t + 1U;
    } else if (d_epoch_nonfinite != nullptr) {
        *d_epoch_nonfinite = *d_epoch_nonfinite + 1U;
    }
}

}  // namespace

void launch_ppo_or_bc_loss_bwd(
    const float* logits_f32,
    const float* value_f32,
    const std::uint32_t* offsets,
    const std::uint8_t* legal_count,
    const std::uint8_t* chosen_idx,
    const float* target,
    const float* old_logp,
    const float* old_value,
    float* d_logits_f32,
    float* d_value_f32,
    float* d_metrics6,
    std::uint32_t* d_actor_rows,
    int batch,
    int total_cand_rows,
    bool bc_mode,
    float ppo_clip,
    float value_coef,
    float entropy_coef,
    cudaStream_t stream,
    int critic_classes,
    float ppo_lambda,
    const float* precomputed_adv,
    const float* actor_weight,
    const float* critic_weight,
    bool chord_parabolic,
    bool critic_only
) {
    if (batch <= 0) {
        return;
    }
    if (total_cand_rows > 0 && d_logits_f32 != nullptr && !critic_only) {
        (void)cudaMemsetAsync(
            d_logits_f32,
            0,
            static_cast<std::size_t>(total_cand_rows) * sizeof(float),
            stream
        );
    }
    if (d_value_f32 != nullptr && critic_classes > 0 &&
        (value_f32 == nullptr || (!critic_only && bc_mode && value_coef <= 0.0f))) {
        (void)cudaMemsetAsync(
            d_value_f32,
            0,
            static_cast<std::size_t>(batch) * static_cast<std::size_t>(critic_classes) *
                sizeof(float),
            stream
        );
    }
    if (d_metrics6 != nullptr) {
        (void)cudaMemsetAsync(d_metrics6, 0, 6U * sizeof(float), stream);
    }
    count_actor_rows_kernel<<<1, 256, 0, stream>>>(
        legal_count,
        actor_weight,
        d_actor_rows,
        batch,
        critic_only
    );
    const unsigned int blocks =
        (static_cast<unsigned int>(batch) + static_cast<unsigned int>(kSampleWarpsPerBlock) - 1U) /
        static_cast<unsigned int>(kSampleWarpsPerBlock);
    ppo_or_bc_loss_bwd_kernel<<<blocks, kSampleBlockThreads, 0, stream>>>(
        logits_f32,
        value_f32,
        offsets,
        legal_count,
        chosen_idx,
        target,
        old_logp,
        old_value,
        d_logits_f32,
        d_value_f32,
        d_metrics6,
        d_actor_rows,
        batch,
        bc_mode,
        ppo_clip,
        value_coef,
        entropy_coef,
        critic_classes,
        ppo_lambda,
        precomputed_adv,
        actor_weight,
        critic_weight,
        chord_parabolic,
        critic_only
    );
}

void launch_gather_minibatch_bf16(
    const ArchiveGatherSrc& src,
    const std::uint32_t* mb_indices,
    const MinibatchDst& dst,
    int batch,
    int cand_cap,
    cudaStream_t stream,
    const std::uint32_t* d_mb_cursor
) {
    if (batch <= 0) {
        return;
    }
    gather_minibatch_meta_kernel<<<1U, 256U, 0, stream>>>(
        src,
        mb_indices,
        d_mb_cursor,
        dst,
        batch,
        cand_cap
    );
    gather_minibatch_payload_kernel<<<static_cast<unsigned int>(batch), 256U, 0, stream>>>(
        src,
        mb_indices,
        d_mb_cursor,
        dst,
        batch
    );
}

void launch_accum_epoch_metrics(
    const float* d_mb_metrics6,
    const std::uint32_t* d_mb_actor_rows,
    float* d_epoch_metrics6,
    std::uint64_t* d_epoch_actor_rows,
    cudaStream_t stream,
    std::uint32_t* d_mb_cursor
) {
    accum_epoch_metrics_kernel<<<1U, 32U, 0, stream>>>(
        d_mb_metrics6,
        d_mb_actor_rows,
        d_epoch_metrics6,
        d_epoch_actor_rows,
        d_mb_cursor
    );
}

void launch_gradnorm_and_adamw_vec4(
    float* fp32_master,
    float* adam_m,
    float* adam_v,
    const float* grad_fp32,
    __nv_bfloat16* bf16_compute,
    std::size_t padded_numel,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float max_grad_norm,
    float* d_sum_sq,
    std::uint32_t* d_step_nonfinite,
    std::uint32_t* d_epoch_nonfinite,
    std::uint32_t* d_step_t,
    cudaStream_t stream,
    float min_lr,
    std::uint32_t warmup_steps,
    std::uint32_t total_steps,
    std::size_t start_elem
) {
    if (padded_numel == 0U) {
        return;
    }
    const std::size_t n4 = padded_numel / 4U;
    const std::size_t start_n4 = (start_elem / 4U <= n4) ? (start_elem / 4U) : n4;
    if (reinterpret_cast<const std::byte*>(d_step_nonfinite) ==
        reinterpret_cast<const std::byte*>(d_sum_sq) + sizeof(float)) {
        (void)cudaMemsetAsync(d_sum_sq, 0, sizeof(float) + sizeof(std::uint32_t), stream);
    } else {
        (void)cudaMemsetAsync(d_sum_sq, 0, sizeof(float), stream);
        (void)cudaMemsetAsync(d_step_nonfinite, 0, sizeof(std::uint32_t), stream);
    }
    gradnorm_partial_kernel<<<144U, 256U, 0, stream>>>(
        grad_fp32,
        start_n4,
        n4,
        d_sum_sq,
        d_step_nonfinite
    );
    adamw_vec4_kernel<<<144U, 256U, 0, stream>>>(
        fp32_master,
        adam_m,
        adam_v,
        grad_fp32,
        bf16_compute,
        start_n4,
        n4,
        lr,
        min_lr,
        warmup_steps,
        total_steps,
        beta1,
        beta2,
        eps,
        weight_decay,
        max_grad_norm,
        d_sum_sq,
        d_step_nonfinite,
        d_step_t
    );
    increment_step_if_finite_kernel<<<1, 1, 0, stream>>>(
        d_step_nonfinite,
        d_epoch_nonfinite,
        d_step_t
    );
}

}  // namespace hydra3::kernels
