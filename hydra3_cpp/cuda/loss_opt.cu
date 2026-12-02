#include "hydra3/kernels.cuh"

#include "hydra3/config.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace hydra3::kernels {

namespace {

constexpr unsigned int kFullMask = 0xFFFFFFFFU;
constexpr int kSampleWarpsPerBlock = 4;
constexpr int kSampleBlockThreads = kSampleWarpsPerBlock * 32;
constexpr std::size_t kTokenElems =
        static_cast<std::size_t>(kTokenCount) * static_cast<std::size_t>(kTokenWidth); // 1872

__device__ __forceinline__ float uniform_open01(std::uint64_t seed, std::uint32_t step,
                                                std::uint32_t lane_id) {
    std::uint64_t x = seed ^ (static_cast<std::uint64_t>(step) * 0x9E3779B97F4A7C15ULL) ^
                      (static_cast<std::uint64_t>(lane_id) * 0xBF58476D1CE4E5B9ULL);
    x ^= x >> 30U;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27U;
    x *= 0x94D049BB133111EBULL;
    x ^= x >> 31U;
    const std::uint32_t bits = static_cast<std::uint32_t>(x >> 40U);
    return (static_cast<float>(bits) + 0.5f) * (1.0f / 16777216.0f);
}

__global__ void reset_turn_stage_kernel(std::uint32_t *__restrict__ d_turn_dec,
                                        std::uint32_t *__restrict__ d_turn_act,
                                        std::uint32_t *__restrict__ d_turn_active,
                                        std::uint8_t *__restrict__ turn_legal_count, int games) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i == 0) {
        if (d_turn_dec != nullptr) {
            *d_turn_dec = 0U;
        }
        if (d_turn_act != nullptr) {
            *d_turn_act = 0U;
        }
        if (d_turn_active != nullptr) {
            *d_turn_active = 0U;
        }
    }
    if (i < games && turn_legal_count != nullptr) {
        turn_legal_count[i] = 0U;
    }
}

// 1 warp per game lane g. Computes exact softmax/argmax over ragged FP32 logits,
// writes external action id for mahcu::step_cohort_async, and records per-turn
// behavior outputs (chosen_idx, old_logp, old_value).
__global__ void __launch_bounds__(kSampleBlockThreads) ragged_sample_or_argmax_f32_kernel(
        const float *__restrict__ logits_f32, const float *__restrict__ values_f32,
        const std::int8_t *__restrict__ desc_i8, const std::uint32_t *__restrict__ offsets,
        const std::uint8_t *__restrict__ legal_count,
        const std::int32_t *__restrict__ turn_dec_map, std::int32_t *__restrict__ out_ext_actions,
        std::uint8_t *__restrict__ out_chosen_idx, float *__restrict__ out_old_logp,
        float *__restrict__ out_old_value, const std::uint64_t *__restrict__ d_rng_seed,
        const std::uint32_t *__restrict__ d_step_counter, bool greedy, int games) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = static_cast<int>(blockIdx.x) * kSampleWarpsPerBlock + warp;

    __shared__ float s_probs[kSampleWarpsPerBlock][96];

    if (g >= games) {
        return;
    }
    const std::int32_t dec = turn_dec_map[g];
    if (dec < 0) {
        if (lane == 0) {
            out_ext_actions[g] = -1;
        }
        return;
    }
    const std::uint32_t off = offsets[dec];
    const int lc = static_cast<int>(legal_count[dec]);
    if (lc <= 0) {
        if (lane == 0) {
            out_ext_actions[g] = -1;
        }
        return;
    }

    float local_max = -INFINITY;
    int local_arg = lc;
    for (int k = lane; k < lc; k += 32) {
        const float z = logits_f32[off + static_cast<std::uint32_t>(k)];
        if (z > local_max || (z == local_max && k < local_arg)) {
            local_max = z;
            local_arg = k;
        }
    }
#pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        const float other_max = __shfl_xor_sync(kFullMask, local_max, stride);
        const int other_arg = __shfl_xor_sync(kFullMask, local_arg, stride);
        if (other_max > local_max || (other_max == local_max && other_arg < local_arg)) {
            local_max = other_max;
            local_arg = other_arg;
        }
    }
    const float mx = local_max;
    const int argmax_k = local_arg;

    float local_sum = 0.0f;
    for (int k = lane; k < lc; k += 32) {
        const float z = logits_f32[off + static_cast<std::uint32_t>(k)];
        const float e = expf(z - mx);
        s_probs[warp][k] = e;
        local_sum += e;
    }
#pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        local_sum += __shfl_xor_sync(kFullMask, local_sum, stride);
    }
    __syncwarp();

    if (lane == 0) {
        int chosen = argmax_k;
        if (!greedy && lc > 1) {
            const std::uint64_t rng_seed = (d_rng_seed != nullptr) ? *d_rng_seed : 0ULL;
            const std::uint32_t step = (d_step_counter != nullptr) ? *d_step_counter : 0U;
            const float target =
                    uniform_open01(rng_seed, step, static_cast<std::uint32_t>(g)) * local_sum;
            float cdf = 0.0f;
            chosen = lc - 1;
            for (int k = 0; k < lc; ++k) {
                cdf += s_probs[warp][k];
                if (cdf >= target) {
                    chosen = k;
                    break;
                }
            }
        }
        const std::size_t desc_row =
                (static_cast<std::size_t>(off) + static_cast<std::size_t>(chosen)) *
                static_cast<std::size_t>(kActionWidth);
        out_ext_actions[g] = static_cast<std::int32_t>(desc_i8[desc_row]);
        if (out_chosen_idx != nullptr) {
            out_chosen_idx[dec] = static_cast<std::uint8_t>(chosen);
        }
        if (out_old_logp != nullptr) {
            const float zc = logits_f32[off + static_cast<std::uint32_t>(chosen)];
            out_old_logp[dec] = zc - (mx + logf(local_sum));
        }
        if (out_old_value != nullptr && values_f32 != nullptr) {
            out_old_value[dec] = values_f32[dec];
        }
    }
}

__global__ void increment_u32_kernel(std::uint32_t *__restrict__ ptr) { *ptr = *ptr + 1U; }

__global__ void reserve_archive_span_kernel(const std::uint32_t *__restrict__ d_turn_dec,
                                            const std::uint32_t *__restrict__ d_turn_act,
                                            std::uint32_t *__restrict__ d_ep_dec,
                                            std::uint32_t *__restrict__ d_ep_act,
                                            std::uint32_t *__restrict__ d_bases) {
    const std::uint32_t n_dec = *d_turn_dec;
    const std::uint32_t n_act = *d_turn_act;
    d_bases[0] = (n_dec > 0U) ? atomicAdd(d_ep_dec, n_dec) : *d_ep_dec;
    d_bases[1] = (n_act > 0U) ? atomicAdd(d_ep_act, n_act) : *d_ep_act;
}

// Vectorized 16B copy of turn tokens + per-decision metadata into EpisodeArchive.
__global__ void copy_turn_decisions_to_archive_kernel(const TurnStageViews src,
                                                      const EpisodeAppendViews dst) {
    const std::uint32_t n_dec = *src.d_dec_count;
    const std::uint32_t dec_base = dst.d_scratch_bases[0];
    const std::uint32_t act_base = dst.d_scratch_bases[1];
    const std::uint32_t b = blockIdx.x;
    if (b >= n_dec) {
        return;
    }
    const std::uint32_t dst_dec = dec_base + b;
    if (dst_dec >= dst.cap_dec) {
        return;
    }
    // 1872 u16 = 3744 bytes = 234 uint4 (exact multiple of 16 bytes!)
    constexpr std::size_t kTokenUint4s = (kTokenElems * sizeof(std::uint16_t)) / sizeof(uint4);
    const auto *src_tok = reinterpret_cast<const uint4 *>(
            src.tokens + static_cast<std::size_t>(b) * kTokenElems);
    auto *dst_tok = reinterpret_cast<uint4 *>(
            dst.tokens + static_cast<std::size_t>(dst_dec) * kTokenElems);
    for (std::size_t i = threadIdx.x; i < kTokenUint4s; i += blockDim.x) {
        dst_tok[i] = src_tok[i];
    }
    if (threadIdx.x == 0) {
        dst.offsets[dst_dec] = act_base + src.offsets[b];
        dst.legal_count[dst_dec] = src.legal_count[b];
        dst.slot[dst_dec] = src.slot[b];
        dst.seat[dst_dec] = src.seat[b];
        if (dst.round_id != nullptr && src.round_id != nullptr) {
            dst.round_id[dst_dec] = src.round_id[b];
        }
        if (dst.step_flags != nullptr && src.step_flags != nullptr) {
            dst.step_flags[dst_dec] = src.step_flags[b];
        }
        if (dst.max_readout != nullptr && src.max_readout != nullptr) {
            dst.max_readout[dst_dec] = src.max_readout[b];
        }
        if (dst.chosen_idx != nullptr && src.chosen_idx != nullptr) {
            dst.chosen_idx[dst_dec] = src.chosen_idx[b];
        }
        if (dst.old_logp != nullptr && src.old_logp != nullptr) {
            dst.old_logp[dst_dec] = src.old_logp[b];
        }
        if (dst.old_value != nullptr && src.old_value != nullptr) {
            dst.old_value[dst_dec] = src.old_value[b];
        }
    }
}

__global__ void copy_turn_descs_to_archive_kernel(const TurnStageViews src,
                                                  const EpisodeAppendViews dst) {
    const std::uint32_t n_act = *src.d_act_count;
    const std::uint32_t act_base = dst.d_scratch_bases[1];
    const std::uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_act) {
        return;
    }
    const std::uint32_t dst_row = act_base + idx;
    if (dst_row >= dst.cap_act) {
        return;
    }
    const auto *src_v = reinterpret_cast<const uint4 *>(src.desc_i8);
    auto *dst_v = reinterpret_cast<uint4 *>(dst.desc_i8);
    dst_v[dst_row] = src_v[idx];
}

// GPU paired evaluation partition: splits active turn decisions by focal seat (seat == (slot & 3)).
// d_cand_counts = [n_dec, n_act], d_ref_counts = [n_dec, n_act].
__global__ void eval_partition_turn_kernel(
        const std::uint16_t *__restrict__ turn_slot, const std::uint8_t *__restrict__ turn_seat,
        const std::uint8_t *__restrict__ turn_legal, const std::uint32_t *__restrict__ d_turn_dec,
        std::int32_t *__restrict__ cand_dec_ids, std::uint32_t *__restrict__ cand_offsets,
        std::uint8_t *__restrict__ cand_legal, std::uint32_t *__restrict__ d_cand_counts,
        std::int32_t *__restrict__ ref_dec_ids, std::uint32_t *__restrict__ ref_offsets,
        std::uint8_t *__restrict__ ref_legal, std::uint32_t *__restrict__ d_ref_counts) {
    const std::uint32_t n_dec = *d_turn_dec;
    const std::uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n_dec) {
        return;
    }
    const std::uint16_t slot = turn_slot[d];
    const std::uint8_t seat = turn_seat[d];
    const std::uint8_t lc = turn_legal[d];
    const bool is_cand = (seat == static_cast<std::uint8_t>(slot & 3U));
    if (is_cand) {
        const std::uint32_t out_i = atomicAdd(&d_cand_counts[0], 1U);
        const std::uint32_t out_a = atomicAdd(&d_cand_counts[1], static_cast<std::uint32_t>(lc));
        cand_dec_ids[out_i] = static_cast<std::int32_t>(d);
        cand_offsets[out_i] = out_a;
        cand_legal[out_i] = lc;
    } else {
        const std::uint32_t out_i = atomicAdd(&d_ref_counts[0], 1U);
        const std::uint32_t out_a = atomicAdd(&d_ref_counts[1], static_cast<std::uint32_t>(lc));
        ref_dec_ids[out_i] = static_cast<std::int32_t>(d);
        ref_offsets[out_i] = out_a;
        ref_legal[out_i] = lc;
    }
}

__global__ void eval_gather_subset_kernel(const std::uint16_t *__restrict__ turn_tokens,
                                          const std::int8_t *__restrict__ turn_desc_i8,
                                          const std::uint32_t *__restrict__ turn_offsets,
                                          const std::int32_t *__restrict__ sub_dec_ids,
                                          const std::uint32_t *__restrict__ sub_offsets,
                                          const std::uint8_t *__restrict__ sub_legal,
                                          std::uint16_t *__restrict__ sub_tokens,
                                          std::int8_t *__restrict__ sub_desc_i8, int sub_n) {
    const int i = static_cast<int>(blockIdx.x);
    if (i >= sub_n) {
        return;
    }
    const int src_dec = sub_dec_ids[i];
    constexpr std::size_t kTokenUint4s = (kTokenElems * sizeof(std::uint16_t)) / sizeof(uint4);
    const auto *src_t = reinterpret_cast<const uint4 *>(
            turn_tokens + static_cast<std::size_t>(src_dec) * kTokenElems);
    auto *dst_t =
            reinterpret_cast<uint4 *>(sub_tokens + static_cast<std::size_t>(i) * kTokenElems);
    for (std::size_t k = threadIdx.x; k < kTokenUint4s; k += blockDim.x) {
        dst_t[k] = src_t[k];
    }
    const std::uint32_t src_off = turn_offsets[src_dec];
    const std::uint32_t dst_off = sub_offsets[i];
    const int lc = static_cast<int>(sub_legal[i]);
    const auto *src_d = reinterpret_cast<const uint4 *>(turn_desc_i8);
    auto *dst_d = reinterpret_cast<uint4 *>(sub_desc_i8);
    for (int k = static_cast<int>(threadIdx.x); k < lc; k += static_cast<int>(blockDim.x)) {
        dst_d[dst_off + static_cast<std::uint32_t>(k)] =
                src_d[src_off + static_cast<std::uint32_t>(k)];
    }
}

__global__ void __launch_bounds__(kSampleBlockThreads) eval_argmax_scatter_kernel(
        const float *__restrict__ sub_logits, const std::int8_t *__restrict__ sub_desc_i8,
        const std::int32_t *__restrict__ sub_dec_ids, const std::uint32_t *__restrict__ sub_offsets,
        const std::uint8_t *__restrict__ sub_legal, const std::uint16_t *__restrict__ turn_slot,
        std::int32_t *__restrict__ out_ext_actions, int sub_n) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int i = static_cast<int>(blockIdx.x) * kSampleWarpsPerBlock + warp;
    if (i >= sub_n) {
        return;
    }
    const std::uint32_t off = sub_offsets[i];
    const int lc = static_cast<int>(sub_legal[i]);
    float best_v = -INFINITY;
    int best_k = lc;
    for (int k = lane; k < lc; k += 32) {
        const float z = sub_logits[off + static_cast<std::uint32_t>(k)];
        if (z > best_v || (z == best_v && k < best_k)) {
            best_v = z;
            best_k = k;
        }
    }
#pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        const float ov = __shfl_xor_sync(kFullMask, best_v, stride);
        const int ok = __shfl_xor_sync(kFullMask, best_k, stride);
        if (ov > best_v || (ov == best_v && ok < best_k)) {
            best_v = ov;
            best_k = ok;
        }
    }
    if (lane == 0) {
        const int src_dec = sub_dec_ids[i];
        const int g = static_cast<int>(turn_slot[src_dec]);
        const std::size_t row =
                (static_cast<std::size_t>(off) + static_cast<std::size_t>(best_k)) *
                static_cast<std::size_t>(kActionWidth);
        out_ext_actions[g] = static_cast<std::int32_t>(sub_desc_i8[row]);
    }
}

// =============================================================================
// Phase 3 Loss, Minibatch Gather, GradNorm & Vec4 AdamW (Zero Host Sync!)
// =============================================================================

__global__ void count_actor_rows_kernel(const std::uint8_t *__restrict__ legal_count,
                                        std::uint32_t *__restrict__ d_actor_rows, int batch) {
    __shared__ std::uint32_t s_cnt[256];
    std::uint32_t local = 0U;
    for (int i = static_cast<int>(threadIdx.x); i < batch; i += static_cast<int>(blockDim.x)) {
        if (legal_count[i] > 1U) {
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

// 1 warp per decision b over ragged logits[offsets[b] .. offsets[b] + legal_count[b]).
// Computes exact PPO or BC loss, exact d_logits / d_value, and 6-float device metrics:
//   [total_loss, policy_sum, entropy_sum, value_sum, kl_sum, clip_hits].
__global__ void __launch_bounds__(kSampleBlockThreads) ppo_or_bc_loss_bwd_kernel(
        const float *__restrict__ logits_f32, const float *__restrict__ value_f32,
        const std::uint32_t *__restrict__ offsets, const std::uint8_t *__restrict__ legal_count,
        const std::uint8_t *__restrict__ chosen_idx, const float *__restrict__ target,
        const float *__restrict__ old_logp, const float *__restrict__ old_value,
        float *__restrict__ d_logits_f32, float *__restrict__ d_value_f32,
        float *__restrict__ d_metrics6, const std::uint32_t *__restrict__ d_actor_rows, int batch,
        bool bc_mode, float ppo_clip, float value_coef, float entropy_coef) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int b = static_cast<int>(blockIdx.x) * kSampleWarpsPerBlock + warp;

    __shared__ float s_m[kSampleWarpsPerBlock][6];
    if (lane < 6) {
        s_m[warp][lane] = 0.0f;
    }

    if (b < batch) {
        const std::uint32_t off = offsets[b];
        const int lc = static_cast<int>(legal_count[b]);
        const int chosen = static_cast<int>(chosen_idx[b]);
        const std::uint32_t actor_rows = *d_actor_rows;
        const bool is_actor = (lc > 1);
        const float inv_rows = (actor_rows > 0U) ? (1.0f / static_cast<float>(actor_rows)) : 0.0f;

        // Pass 1: max logit
        float mx = -INFINITY;
        float sum_exp = 0.0f;
        float lse = 0.0f;
        float inv_sum = 0.0f;
        float H = 0.0f;
        if (lc > 0) {
            for (int k = lane; k < lc; k += 32) {
                mx = fmaxf(mx, logits_f32[off + static_cast<std::uint32_t>(k)]);
            }
#pragma unroll
            for (int s = 16; s > 0; s >>= 1) {
                mx = fmaxf(mx, __shfl_xor_sync(kFullMask, mx, s));
            }

            // Pass 2: sum exp & LSE
            for (int k = lane; k < lc; k += 32) {
                sum_exp += expf(logits_f32[off + static_cast<std::uint32_t>(k)] - mx);
            }
#pragma unroll
            for (int s = 16; s > 0; s >>= 1) {
                sum_exp += __shfl_xor_sync(kFullMask, sum_exp, s);
            }
            lse = mx + logf(sum_exp);
            inv_sum = 1.0f / sum_exp;

            // Pass 3: entropy H = -sum_k p_k * (z_k - lse)
            float ent_part = 0.0f;
            for (int k = lane; k < lc; k += 32) {
                const float z = logits_f32[off + static_cast<std::uint32_t>(k)];
                const float p = expf(z - mx) * inv_sum;
                ent_part -= p * (z - lse);
            }
#pragma unroll
            for (int s = 16; s > 0; s >>= 1) {
                ent_part += __shfl_xor_sync(kFullMask, ent_part, s);
            }
            H = ent_part;
        }

        // Scalar PPO / BC terms (computed identically by all lanes in the warp).
        const float lp_c =
                (lc > 0) ? (logits_f32[off + static_cast<std::uint32_t>(chosen)] - lse) : 0.0f;
        float A = 0.0f;
        float B = 0.0f;
        float per_policy = 0.0f;
        float per_val = 0.0f;
        float kl_term = 0.0f;
        float clip_hit = 0.0f;
        float row_loss = 0.0f;

        if (bc_mode) {
            if (is_actor && actor_rows > 0U) {
                per_policy = -lp_c;
                A = -inv_rows;
                row_loss = per_policy * inv_rows;
            }
            if (lane == 0 && d_value_f32 != nullptr) {
                d_value_f32[b] = 0.0f;
            }
        } else {
            const float v = (value_f32 != nullptr) ? value_f32[b] : 0.0f;
            const float t = target[b];
            const float diff = v - t;
            per_val = 0.5f * diff * diff;
            row_loss = value_coef * per_val / static_cast<float>(batch);
            if (lane == 0 && d_value_f32 != nullptr) {
                d_value_f32[b] = value_coef * diff / static_cast<float>(batch);
            }
            if (is_actor && actor_rows > 0U) {
                const float adv = t - old_value[b];
                const float lr = lp_c - old_logp[b];
                const float lr_c = fminf(lr, 20.0f);
                const float ratio = expf(lr_c);
                const float clipped = fminf(fmaxf(ratio, 1.0f - ppo_clip), 1.0f + ppo_clip);
                const float s1 = ratio * adv;
                const float s2 = clipped * adv;
                per_policy = -fminf(s1, s2);
                const bool pick = ((adv * (ratio - clipped) <= 0.0f) && (lr < 20.0f));
                A = pick ? (-inv_rows * adv * ratio) : 0.0f;
                B = entropy_coef * inv_rows;
                row_loss += (per_policy - entropy_coef * H) * inv_rows;
                const float dr = ratio - 1.0f;
                kl_term = dr - lr;
                clip_hit = (fabsf(dr) > ppo_clip) ? 1.0f : 0.0f;
            }
        }

        // Pass 4: write exact d_logits for all legal candidates of decision b.
        for (int k = lane; k < lc; k += 32) {
            const float z = logits_f32[off + static_cast<std::uint32_t>(k)];
            const float lp = z - lse;
            const float p = expf(z - mx) * inv_sum;
            const float ind = (k == chosen) ? 1.0f : 0.0f;
            d_logits_f32[off + static_cast<std::uint32_t>(k)] = A * (ind - p) + B * p * (lp + H);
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
        const float sum = s_m[0][threadIdx.x] + s_m[1][threadIdx.x] + s_m[2][threadIdx.x] +
                          s_m[3][threadIdx.x];
        if (sum != 0.0f) {
            atomicAdd(&d_metrics6[threadIdx.x], sum);
        }
    }
}

// Phase 1 of minibatch gather: reserve ragged candidate offsets + copy per-decision scalars.
__global__ void gather_minibatch_meta_kernel(const ArchiveGatherSrc src,
                                             const std::uint32_t *__restrict__ mb_indices,
                                             const std::uint32_t *__restrict__ d_mb_cursor,
                                             const MinibatchDst dst, int batch, int cand_cap) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= batch) {
        return;
    }
    const std::size_t perm_off =
            (d_mb_cursor != nullptr)
                    ? (static_cast<std::size_t>(*d_mb_cursor) * static_cast<std::size_t>(batch))
                    : 0U;
    const std::uint32_t src_d = mb_indices[perm_off + static_cast<std::size_t>(i)];
    const std::uint8_t lc = src.legal_count[src_d];
    const std::uint32_t off = atomicAdd(dst.d_total_cands, static_cast<std::uint32_t>(lc));
    if (off + static_cast<std::uint32_t>(lc) <= static_cast<std::uint32_t>(cand_cap)) {
        dst.offsets[i] = off;
        dst.legal_count[i] = lc;
    } else {
        dst.offsets[i] = 0U;
        dst.legal_count[i] = 0U;
    }
    dst.chosen_idx[i] = src.chosen_idx[src_d];
    dst.target[i] = (src.target != nullptr) ? src.target[src_d] : 0.0f;
    dst.old_logp[i] = (src.old_logp != nullptr) ? src.old_logp[src_d] : 0.0f;
    dst.old_value[i] = (src.old_value != nullptr) ? src.old_value[src_d] : 0.0f;
}

__global__ void fill_terminal_targets_f32_kernel(const std::uint16_t *__restrict__ d_slot,
                                                 const std::uint8_t *__restrict__ d_seat,
                                                 const std::uint8_t *__restrict__ d_ranks4,
                                                 float *__restrict__ d_target, int num_dec) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= num_dec) {
        return;
    }
    const std::uint32_t idx = static_cast<std::uint32_t>(d_slot[i]) * 4U +
                              static_cast<std::uint32_t>(d_seat[i]);
    d_target[i] = 2.5f - static_cast<float>(d_ranks4[idx]);
}

__global__ void accum_epoch_metrics_kernel(const float *__restrict__ d_mb_metrics6,
                                           const std::uint32_t *__restrict__ d_mb_actor_rows,
                                           float *__restrict__ d_epoch_metrics6,
                                           std::uint64_t *__restrict__ d_epoch_actor_rows,
                                           std::uint32_t *__restrict__ d_mb_cursor) {
    const unsigned int tid = threadIdx.x;
    if (tid < 6U) {
        d_epoch_metrics6[tid] += d_mb_metrics6[tid];
    } else if (tid == 6U) {
        *d_epoch_actor_rows += static_cast<std::uint64_t>(*d_mb_actor_rows);
    } else if (tid == 7U && d_mb_cursor != nullptr) {
        *d_mb_cursor += 1U;
    }
}

// Phase 2 of minibatch gather: vectorized 16B copy of tokens + ragged desc_i8 rows.
__global__ void gather_minibatch_payload_kernel(const ArchiveGatherSrc src,
                                                const std::uint32_t *__restrict__ mb_indices,
                                                const std::uint32_t *__restrict__ d_mb_cursor,
                                                const MinibatchDst dst, int batch) {
    const int i = static_cast<int>(blockIdx.x);
    if (i >= batch) {
        return;
    }
    const std::size_t perm_off =
            (d_mb_cursor != nullptr)
                    ? (static_cast<std::size_t>(*d_mb_cursor) * static_cast<std::size_t>(batch))
                    : 0U;
    const std::uint32_t src_d = mb_indices[perm_off + static_cast<std::size_t>(i)];
    constexpr std::size_t kTokenUint4s = (kTokenElems * sizeof(std::uint16_t)) / sizeof(uint4);
    const auto *st = reinterpret_cast<const uint4 *>(
            src.tokens + static_cast<std::size_t>(src_d) * kTokenElems);
    auto *dt = reinterpret_cast<uint4 *>(dst.tokens + static_cast<std::size_t>(i) * kTokenElems);
    for (std::size_t k = threadIdx.x; k < kTokenUint4s; k += blockDim.x) {
        dt[k] = st[k];
    }
    const int lc = static_cast<int>(dst.legal_count[i]);
    const std::uint32_t src_off = src.offsets[src_d];
    const std::uint32_t dst_off = dst.offsets[i];
    const auto *sd = reinterpret_cast<const uint4 *>(src.desc_i8);
    auto *dd = reinterpret_cast<uint4 *>(dst.desc_i8);
    for (int k = static_cast<int>(threadIdx.x); k < lc; k += static_cast<int>(blockDim.x)) {
        dd[dst_off + static_cast<std::uint32_t>(k)] = sd[src_off + static_cast<std::uint32_t>(k)];
    }
}

// Kernel 1 of 2-kernel zero-sync optimizer: global L2 grad-norm^2 + non-finite detector.
__global__ __launch_bounds__(256) void gradnorm_partial_kernel(
        const float *__restrict__ grad_fp32, std::size_t n4, float *__restrict__ d_sum_sq,
        std::uint32_t *__restrict__ d_nonfinite_flag) {
    const std::size_t tid =
            static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
            static_cast<std::size_t>(threadIdx.x);
    const std::size_t stride =
            static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
    const auto *g4 = reinterpret_cast<const float4 *>(grad_fp32);

    float acc = 0.0f;
    std::uint32_t bad = 0U;
    for (std::size_t i = tid; i < n4; i += stride) {
        const float4 v = g4[i];
        if (!isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) || !isfinite(v.w)) {
            bad = 1U;
        }
        acc += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }

    __shared__ float s_sum[256];
    __shared__ std::uint32_t s_bad[256];
    s_sum[threadIdx.x] = acc;
    s_bad[threadIdx.x] = bad;
    __syncthreads();

    for (unsigned int s = 128U; s > 0U; s >>= 1U) {
        if (threadIdx.x < s) {
            s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
            s_bad[threadIdx.x] |= s_bad[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0U) {
        atomicAdd(d_sum_sq, s_sum[0]);
        if (s_bad[0] != 0U) {
            atomicOr(d_nonfinite_flag, 1U);
        }
    }
}

// Kernel 2 of 2-kernel zero-sync optimizer: clipped Vec4 Decoupled AdamW + BF16 compute copy.
// Matches torch.optim.AdamW(lr, betas, eps, weight_decay) + clip_grad_norm_(max_grad_norm)
// with zero host sync (reads d_sum_sq, d_nonfinite_flag, d_step_t directly from device memory).
__global__ __launch_bounds__(256) void adamw_vec4_kernel(
        float *__restrict__ fp32_master, float *__restrict__ adam_m, float *__restrict__ adam_v,
        const float *__restrict__ grad_fp32, __nv_bfloat16 *__restrict__ bf16_compute,
        std::size_t n4, float lr, float beta1, float beta2, float eps, float weight_decay,
        float max_grad_norm, const float *__restrict__ d_sum_sq,
        const std::uint32_t *__restrict__ d_nonfinite_flag, std::uint32_t *__restrict__ d_step_t) {
    if (*d_nonfinite_flag != 0U) {
        return;
    }
    const std::uint32_t step = *d_step_t + 1U;
    const float total_norm = sqrtf(*d_sum_sq);
    const float clip_coef =
            (max_grad_norm > 0.0f) ? fminf(1.0f, max_grad_norm / (total_norm + 1e-6f)) : 1.0f;
    const float bc1 = 1.0f - powf(beta1, static_cast<float>(step));
    const float bc2 = 1.0f - powf(beta2, static_cast<float>(step));
    const float step_size = lr / bc1;
    const float inv_sqrt_bc2 = rsqrtf(bc2);
    const float wd_scale = 1.0f - lr * weight_decay;
    const float one_m_b1 = 1.0f - beta1;
    const float one_m_b2 = 1.0f - beta2;

    const std::size_t tid =
            static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
            static_cast<std::size_t>(threadIdx.x);
    const std::size_t stride =
            static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);

    auto *p4 = reinterpret_cast<float4 *>(fp32_master);
    auto *m4 = reinterpret_cast<float4 *>(adam_m);
    auto *v4 = reinterpret_cast<float4 *>(adam_v);
    const auto *g4 = reinterpret_cast<const float4 *>(grad_fp32);
    auto *b4 = reinterpret_cast<uint2 *>(bf16_compute);

    auto upd = [&](float &p, float &m, float &v, float g_raw) {
        const float g = g_raw * clip_coef;
        p *= wd_scale;
        m = beta1 * m + one_m_b1 * g;
        v = beta2 * v + one_m_b2 * g * g;
        p -= step_size * m / (sqrtf(v) * inv_sqrt_bc2 + eps);
    };

    for (std::size_t i = tid; i < n4; i += stride) {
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
            pack.x = *reinterpret_cast<const unsigned int *>(&lo);
            pack.y = *reinterpret_cast<const unsigned int *>(&hi);
            b4[i] = pack;
        }
    }
}

__global__ void increment_step_if_finite_kernel(const std::uint32_t *__restrict__ d_step_nonfinite,
                                                std::uint32_t *__restrict__ d_epoch_nonfinite,
                                                std::uint32_t *__restrict__ d_step_t) {
    if (*d_step_nonfinite == 0U) {
        *d_step_t = *d_step_t + 1U;
    } else if (d_epoch_nonfinite != nullptr) {
        *d_epoch_nonfinite = *d_epoch_nonfinite + 1U;
    }
}

} // namespace

void launch_reset_turn_stage(std::uint32_t *d_turn_dec, std::uint32_t *d_turn_act,
                             std::uint32_t *d_turn_active, std::uint8_t *turn_legal_count,
                             int games, cudaStream_t stream) {
    const int n = (games > 0) ? games : 1;
    constexpr unsigned int kThreads = 256U;
    reset_turn_stage_kernel<<<static_cast<unsigned int>((n + 255) / 256), kThreads, 0, stream>>>(
            d_turn_dec, d_turn_act, d_turn_active, turn_legal_count, games);
}

void launch_ragged_sample_or_argmax_f32(
        const float *logits_f32, const float *values_f32, const std::int8_t *desc_i8,
        const std::uint32_t *offsets, const std::uint8_t *legal_count,
        const std::int32_t *turn_dec_map, std::int32_t *out_ext_actions,
        std::uint8_t *out_chosen_idx, float *out_old_logp, float *out_old_value,
        const std::uint64_t *d_rng_seed, std::uint32_t *d_step_counter, bool greedy, int games,
        cudaStream_t stream) {
    if (games <= 0) {
        return;
    }
    const unsigned int blocks =
            (static_cast<unsigned int>(games) + static_cast<unsigned int>(kSampleWarpsPerBlock) -
             1U) /
            static_cast<unsigned int>(kSampleWarpsPerBlock);
    ragged_sample_or_argmax_f32_kernel<<<blocks, kSampleBlockThreads, 0, stream>>>(
            logits_f32, values_f32, desc_i8, offsets, legal_count, turn_dec_map, out_ext_actions,
            out_chosen_idx, out_old_logp, out_old_value, d_rng_seed, d_step_counter, greedy, games);
    if (d_step_counter != nullptr) {
        increment_u32_kernel<<<1, 1, 0, stream>>>(d_step_counter);
    }
}

void launch_append_turn_to_archive(const TurnStageViews &src, const EpisodeAppendViews &dst,
                                   int max_games, int max_turn_acts, cudaStream_t stream) {
    if (max_games <= 0 || max_turn_acts <= 0) {
        return;
    }
    reserve_archive_span_kernel<<<1, 1, 0, stream>>>(src.d_dec_count, src.d_act_count,
                                                     dst.d_dec_cursor, dst.d_act_cursor,
                                                     dst.d_scratch_bases);
    copy_turn_decisions_to_archive_kernel<<<static_cast<unsigned int>(max_games), 128U, 0,
                                            stream>>>(src, dst);
    constexpr unsigned int kThreads = 256U;
    copy_turn_descs_to_archive_kernel<<<static_cast<unsigned int>((max_turn_acts + 255) / 256),
                                        kThreads, 0, stream>>>(src, dst);
}

void launch_eval_partition_turn(const std::uint16_t *turn_slot, const std::uint8_t *turn_seat,
                                const std::uint8_t *turn_legal, const std::uint32_t *d_turn_dec,
                                std::int32_t *cand_dec_ids, std::uint32_t *cand_offsets,
                                std::uint8_t *cand_legal, std::uint32_t *d_cand_counts,
                                std::int32_t *ref_dec_ids, std::uint32_t *ref_offsets,
                                std::uint8_t *ref_legal, std::uint32_t *d_ref_counts,
                                int max_games, cudaStream_t stream) {
    if (max_games <= 0) {
        return;
    }
    (void)cudaMemsetAsync(d_cand_counts, 0, 2U * sizeof(std::uint32_t), stream);
    (void)cudaMemsetAsync(d_ref_counts, 0, 2U * sizeof(std::uint32_t), stream);
    constexpr unsigned int kThreads = 256U;
    eval_partition_turn_kernel<<<static_cast<unsigned int>((max_games + 255) / 256), kThreads, 0,
                                 stream>>>(turn_slot, turn_seat, turn_legal, d_turn_dec,
                                           cand_dec_ids, cand_offsets, cand_legal, d_cand_counts,
                                           ref_dec_ids, ref_offsets, ref_legal, d_ref_counts);
}

void launch_eval_gather_subset(const std::uint16_t *turn_tokens, const std::int8_t *turn_desc_i8,
                               const std::uint32_t *turn_offsets, const std::int32_t *sub_dec_ids,
                               const std::uint32_t *sub_offsets, const std::uint8_t *sub_legal,
                               std::uint16_t *sub_tokens, std::int8_t *sub_desc_i8, int sub_n,
                               cudaStream_t stream) {
    if (sub_n <= 0) {
        return;
    }
    eval_gather_subset_kernel<<<static_cast<unsigned int>(sub_n), 128U, 0, stream>>>(
            turn_tokens, turn_desc_i8, turn_offsets, sub_dec_ids, sub_offsets, sub_legal,
            sub_tokens, sub_desc_i8, sub_n);
}

void launch_eval_argmax_scatter(const float *sub_logits, const std::int8_t *sub_desc_i8,
                                const std::int32_t *sub_dec_ids, const std::uint32_t *sub_offsets,
                                const std::uint8_t *sub_legal, const std::uint16_t *turn_slot,
                                std::int32_t *out_ext_actions, int sub_n, cudaStream_t stream) {
    if (sub_n <= 0) {
        return;
    }
    const unsigned int blocks =
            (static_cast<unsigned int>(sub_n) + static_cast<unsigned int>(kSampleWarpsPerBlock) -
             1U) /
            static_cast<unsigned int>(kSampleWarpsPerBlock);
    eval_argmax_scatter_kernel<<<blocks, kSampleBlockThreads, 0, stream>>>(
            sub_logits, sub_desc_i8, sub_dec_ids, sub_offsets, sub_legal, turn_slot,
            out_ext_actions, sub_n);
}

void launch_ppo_or_bc_loss_bwd(
        const float *logits_f32, const float *value_f32, const std::uint32_t *offsets,
        const std::uint8_t *legal_count, const std::uint8_t *chosen_idx, const float *target,
        const float *old_logp, const float *old_value, float *d_logits_f32, float *d_value_f32,
        float *d_metrics6, std::uint32_t *d_actor_rows, int batch, int total_cand_rows,
        bool bc_mode, float ppo_clip, float value_coef, float entropy_coef, cudaStream_t stream) {
    if (batch <= 0) {
        return;
    }
    if (total_cand_rows > 0) {
        (void)cudaMemsetAsync(d_logits_f32, 0,
                              static_cast<std::size_t>(total_cand_rows) * sizeof(float), stream);
    }
    if (d_metrics6 != nullptr) {
        (void)cudaMemsetAsync(d_metrics6, 0, 6U * sizeof(float), stream);
    }
    count_actor_rows_kernel<<<1, 256, 0, stream>>>(legal_count, d_actor_rows, batch);
    const unsigned int blocks =
            (static_cast<unsigned int>(batch) + static_cast<unsigned int>(kSampleWarpsPerBlock) -
             1U) /
            static_cast<unsigned int>(kSampleWarpsPerBlock);
    ppo_or_bc_loss_bwd_kernel<<<blocks, kSampleBlockThreads, 0, stream>>>(
            logits_f32, value_f32, offsets, legal_count, chosen_idx, target, old_logp, old_value,
            d_logits_f32, d_value_f32, d_metrics6, d_actor_rows, batch, bc_mode, ppo_clip,
            value_coef, entropy_coef);
}

void launch_gather_minibatch_bf16(const ArchiveGatherSrc &src, const std::uint32_t *mb_indices,
                                  const MinibatchDst &dst, int batch, int cand_cap,
                                  cudaStream_t stream, const std::uint32_t *d_mb_cursor) {
    if (batch <= 0) {
        return;
    }
    (void)cudaMemsetAsync(dst.d_total_cands, 0, sizeof(std::uint32_t), stream);
    constexpr unsigned int kThreads = 256U;
    gather_minibatch_meta_kernel<<<static_cast<unsigned int>((batch + 255) / 256), kThreads, 0,
                                   stream>>>(src, mb_indices, d_mb_cursor, dst, batch, cand_cap);
    gather_minibatch_payload_kernel<<<static_cast<unsigned int>(batch), 128U, 0, stream>>>(
            src, mb_indices, d_mb_cursor, dst, batch);
}

void launch_fill_terminal_targets_f32(const std::uint16_t *d_slot, const std::uint8_t *d_seat,
                                      const std::uint8_t *d_ranks4, float *d_target, int num_dec,
                                      cudaStream_t stream) {
    if (num_dec <= 0) {
        return;
    }
    constexpr unsigned int kThreads = 256U;
    fill_terminal_targets_f32_kernel<<<static_cast<unsigned int>((num_dec + 255) / 256), kThreads,
                                       0, stream>>>(d_slot, d_seat, d_ranks4, d_target, num_dec);
}

void launch_accum_epoch_metrics(const float *d_mb_metrics6, const std::uint32_t *d_mb_actor_rows,
                                float *d_epoch_metrics6, std::uint64_t *d_epoch_actor_rows,
                                cudaStream_t stream, std::uint32_t *d_mb_cursor) {
    accum_epoch_metrics_kernel<<<1U, 32U, 0, stream>>>(d_mb_metrics6, d_mb_actor_rows,
                                                       d_epoch_metrics6, d_epoch_actor_rows,
                                                       d_mb_cursor);
}

void launch_gradnorm_and_adamw_vec4(float *fp32_master, float *adam_m, float *adam_v,
                                    const float *grad_fp32, __nv_bfloat16 *bf16_compute,
                                    std::size_t padded_numel, float lr, float beta1, float beta2,
                                    float eps, float weight_decay, float max_grad_norm,
                                    float *d_sum_sq, std::uint32_t *d_step_nonfinite,
                                    std::uint32_t *d_epoch_nonfinite, std::uint32_t *d_step_t,
                                    cudaStream_t stream) {
    if (padded_numel == 0U) {
        return;
    }
    const std::size_t n4 = padded_numel / 4U;
    (void)cudaMemsetAsync(d_sum_sq, 0, sizeof(float), stream);
    (void)cudaMemsetAsync(d_step_nonfinite, 0, sizeof(std::uint32_t), stream);
    gradnorm_partial_kernel<<<128U, 256U, 0, stream>>>(grad_fp32, n4, d_sum_sq, d_step_nonfinite);
    adamw_vec4_kernel<<<128U, 256U, 0, stream>>>(fp32_master, adam_m, adam_v, grad_fp32,
                                                 bf16_compute, n4, lr, beta1, beta2, eps,
                                                 weight_decay, max_grad_norm, d_sum_sq,
                                                 d_step_nonfinite, d_step_t);
    increment_step_if_finite_kernel<<<1, 1, 0, stream>>>(d_step_nonfinite, d_epoch_nonfinite,
                                                         d_step_t);
}

} // namespace hydra3::kernels
