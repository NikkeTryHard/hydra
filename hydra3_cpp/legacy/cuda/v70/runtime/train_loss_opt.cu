#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "detail/token_pack.cuh"
#include "hydra3/config.hpp"
#include "hydra3/kernels.cuh"
#include "hydra3/slot_layout.hpp"

namespace hydra3::kernels {

namespace {

constexpr unsigned int kFullMask = 0xFFFFFFFFU;
constexpr int kSampleWarpsPerBlock = 4;
constexpr int kSampleBlockThreads = kSampleWarpsPerBlock * 32;
constexpr std::size_t kTokenElems =
    static_cast<std::size_t>(kTokenCount) * static_cast<std::size_t>(kTokenWidth);  // 1872

// Loss and minibatch gathering, with no host synchronisation.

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

struct LossBwdArgs {
    const float *logits_f32, *value_f32, *target, *old_logp, *old_value;
    const float *precomputed_adv, *actor_weight, *critic_weight, *d_anchor_kl_coef;
    const __half* anchor_cand_logp;
    const std::uint32_t *offsets, *d_actor_rows;
    const std::uint8_t *legal_count, *chosen_idx;
    float *d_logits_f32, *d_value_f32, *d_metrics6, *d_exact_kl_sum;
    int batch, critic_classes;
    std::uint32_t anchor_kl_mode;
    float ppo_clip, value_coef, entropy_coef, ppo_lambda, anchor_kl_coef;
    bool bc_mode, chord_parabolic, critic_only;
};

__global__ void __launch_bounds__(kSampleBlockThreads) ppo_or_bc_loss_bwd_kernel(LossBwdArgs a) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int b = static_cast<int>(blockIdx.x) * kSampleWarpsPerBlock + warp;

    using L = LossMetricSlot;
    using K = ExactKlStatSlot;
    constexpr int kLossSumSlots = slot_i(L::RatioMax);
    constexpr int kSmMetricSlots = kLossSumSlots + 1;
    constexpr int kKlTailSlots = slot_i(K::Count) - 1;
    constexpr unsigned int kLossSumSlotsU = static_cast<unsigned int>(kLossSumSlots);
    constexpr unsigned int kSmMetricSlotsU = static_cast<unsigned int>(kSmMetricSlots);
    constexpr unsigned int kKlTailSlotsU = static_cast<unsigned int>(kKlTailSlots);

    __shared__ float s_m[kSampleWarpsPerBlock][kSmMetricSlots];
    __shared__ float s_kl_tail[kSampleWarpsPerBlock][kKlTailSlots];
    __shared__ std::uint32_t s_ratio_mm[kSampleWarpsPerBlock][2];
    if (b >= a.batch) {
        if (lane < kSmMetricSlots) {
            s_m[warp][lane] = 0.0f;
        }
        if (lane < kKlTailSlots) {
            s_kl_tail[warp][lane] = 0.0f;
        }
        if (lane < 2) {
            s_ratio_mm[warp][lane] = 0U;
        }
    }

    if (b < a.batch) {
        const float aw = (a.actor_weight != nullptr) ? a.actor_weight[b] : 1.0f;
        const float cw = (a.critic_weight != nullptr) ? a.critic_weight[b] : 1.0f;
        const int lc = static_cast<int>(a.legal_count[b]);
        const bool is_actor =
            !a.critic_only && (a.logits_f32 != nullptr) && (lc > 1) && (aw > 0.0f);
        const std::uint32_t off = is_actor ? a.offsets[b] : 0U;
        const int chosen = is_actor ? static_cast<int>(a.chosen_idx[b]) : 0;
        const std::uint32_t actor_rows = *a.d_actor_rows;
        const float inv_rows = (actor_rows > 0U) ? (1.0f / static_cast<float>(actor_rows)) : 0.0f;
        const bool has_anchor_cand = (!a.bc_mode && a.anchor_cand_logp != nullptr);
        const bool need_fkl = has_anchor_cand && (a.anchor_kl_mode != 0U);

        // Cache logits and anchor logprobs in registers (lc <= 87 < 3*32).
        float z_reg[3]{0.0f, 0.0f, 0.0f};
        float p_reg[3]{0.0f, 0.0f, 0.0f};
        float lp_ref_reg[3]{0.0f, 0.0f, 0.0f};
        float mx = -INFINITY;
        float sum_exp = 0.0f;
        float lse = 0.0f;
        float inv_sum = 0.0f;
        float H = 0.0f;
        float exact_rkl = 0.0f;
        float exact_kl = 0.0f;
        float inv_q_sum = 0.0f;
        float z_chosen = 0.0f;
        if (is_actor) {
#pragma unroll
            for (int r = 0; r < 3; ++r) {
                const int k = r * 32 + lane;
                if (k < lc) {
                    const float z = a.logits_f32[off + static_cast<std::uint32_t>(k)];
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
            float exact_rkl_part = 0.0f;
            float q_sum_part = 0.0f;
            float q_num_part = 0.0f;
#pragma unroll
            for (int r = 0; r < 3; ++r) {
                const int k = r * 32 + lane;
                if (k < lc) {
                    const float p = p_reg[r] * inv_sum;
                    p_reg[r] = p;
                    const float lp = z_reg[r] - lse;
                    ent_part -= p * lp;
                    if (has_anchor_cand) {
                        const float lpr = fmaxf(
                            __half2float(a.anchor_cand_logp[off + static_cast<std::uint32_t>(k)]),
                            -20.0f
                        );
                        lp_ref_reg[r] = lpr;
                        exact_rkl_part += p * (lp - lpr);
                        if (need_fkl) {
                            const float qr = expf(lpr);
                            q_sum_part += qr;
                            q_num_part += qr * (lpr - lp);
                        }
                    }
                }
            }
#pragma unroll
            for (int s = 16; s > 0; s >>= 1) {
                ent_part += __shfl_xor_sync(kFullMask, ent_part, s);
                exact_rkl_part += __shfl_xor_sync(kFullMask, exact_rkl_part, s);
                if (need_fkl) {
                    q_sum_part += __shfl_xor_sync(kFullMask, q_sum_part, s);
                    q_num_part += __shfl_xor_sync(kFullMask, q_num_part, s);
                }
            }
            H = ent_part;
            exact_rkl = has_anchor_cand ? exact_rkl_part : 0.0f;
            if (need_fkl) {
                const float safe_q_sum = fmaxf(q_sum_part, 1e-20f);
                inv_q_sum = 1.0f / safe_q_sum;
                const float log_q_sum = logf(safe_q_sum);
                const float exact_fkl = q_num_part * inv_q_sum - log_q_sum;
                exact_kl = (a.anchor_kl_mode == 1U)
                    ? exact_fkl
                    : (0.5f * ((exact_rkl + log_q_sum) + exact_fkl));
            } else {
                exact_kl = exact_rkl;
            }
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
        float C = 0.0f;
        float per_policy = 0.0f;
        float per_val = 0.0f;
        float kl_term = 0.0f;
        float clip_hit = 0.0f;
        float clip_hi_hit = 0.0f;
        float clip_lo_hit = 0.0f;
        float ratio_val = 0.0f;
        bool has_ratio = false;
        float row_loss = 0.0f;

        const float t = (a.target != nullptr) ? a.target[b] : 0.0f;
        const int cls = target_to_placement_class(t);
        const bool do_val = a.bc_mode
            ? (a.value_f32 != nullptr && a.target != nullptr && a.value_coef > 0.0f)
            : true;
        if (do_val) {
            if (cw > 0.0f) {
                if (a.critic_classes == 4) {
                    if (a.value_f32 != nullptr) {
                        per_val = four_class_ce_grad_row(
                            a.value_f32,
                            a.d_value_f32,
                            b,
                            cls,
                            a.batch,
                            a.value_coef * cw,
                            lane
                        );
                        row_loss = a.value_coef * cw * per_val / static_cast<float>(a.batch);
                    }
                } else {
                    const float v = (a.value_f32 != nullptr) ? a.value_f32[b] : 0.0f;
                    const float diff = v - t;
                    per_val = 0.5f * diff * diff;
                    row_loss = a.value_coef * cw * per_val / static_cast<float>(a.batch);
                    if (lane == 0 && a.d_value_f32 != nullptr) {
                        a.d_value_f32[b] = a.value_coef * cw * diff / static_cast<float>(a.batch);
                    }
                }
            } else if (lane == 0 && a.d_value_f32 != nullptr) {
                if (a.critic_classes == 4) {
                    const std::size_t vbase = static_cast<std::size_t>(b) * 4U;
                    a.d_value_f32[vbase + 0U] = 0.0f;
                    a.d_value_f32[vbase + 1U] = 0.0f;
                    a.d_value_f32[vbase + 2U] = 0.0f;
                    a.d_value_f32[vbase + 3U] = 0.0f;
                } else {
                    a.d_value_f32[b] = 0.0f;
                }
            }
        }
        if (a.bc_mode) {
            if (is_actor && actor_rows > 0U) {
                const float p_c = expf(lp_c);
                const float phi = a.chord_parabolic ? (4.0f * p_c * (1.0f - p_c)) : 1.0f;
                per_policy = -lp_c;
                A = -inv_rows * aw * phi;
                row_loss += (aw * phi * per_policy) * inv_rows;
            }
        } else if (is_actor && actor_rows > 0U) {
            const float u_real =
                ((cls == 0) ? 6.0f : ((cls == 1) ? 3.0f : ((cls == 3) ? -a.ppo_lambda : 0.0f))) *
                (1.0f / 6.0f);
            const float adv = (a.precomputed_adv != nullptr)
                ? a.precomputed_adv[b]
                : (((a.critic_classes == 4) ? u_real : t) - a.old_value[b]);
            const float lr = lp_c - a.old_logp[b];
            const float lr_c = fminf(lr, 20.0f);
            const float ratio = expf(lr_c);
            const float clipped = fminf(fmaxf(ratio, 1.0f - a.ppo_clip), 1.0f + a.ppo_clip);
            const float s1 = ratio * adv;
            const float s2 = clipped * adv;
            float surr = fminf(s1, s2);
            constexpr float kDualClip = 3.0f;
            const bool dual_clipped = (adv < 0.0f) && (ratio > kDualClip);
            if (dual_clipped) {
                surr = fmaxf(surr, kDualClip * adv);
            }
            per_policy = -surr;
            const bool pick = ((adv * (ratio - clipped) <= 0.0f) && !dual_clipped && (lr < 20.0f));
            A = pick ? (-inv_rows * aw * adv * ratio) : 0.0f;
            B = a.entropy_coef * inv_rows * aw;
            const float kl_coef =
                (a.d_anchor_kl_coef != nullptr) ? *a.d_anchor_kl_coef : a.anchor_kl_coef;
            C = (has_anchor_cand && kl_coef > 0.0f) ? (kl_coef * inv_rows * aw) : 0.0f;
            row_loss += aw * (per_policy - a.entropy_coef * H + kl_coef * exact_kl) * inv_rows;
            const float dr = ratio - 1.0f;
            kl_term = dr - lr;
            clip_hi_hit = (dr > a.ppo_clip) ? 1.0f : 0.0f;
            clip_lo_hit = (dr < -a.ppo_clip) ? 1.0f : 0.0f;
            clip_hit = ((clip_hi_hit + clip_lo_hit) > 0.0f) ? 1.0f : 0.0f;
            ratio_val = ratio;
            has_ratio = true;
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
                    float kl_g = 0.0f;
                    if (C > 0.0f) {
                        if (a.anchor_kl_mode == 0U) {
                            kl_g = C * p * ((lp - lp_ref_reg[r]) - exact_rkl);
                        } else {
                            const float q = expf(lp_ref_reg[r]) * inv_q_sum;
                            const float fkl_g = p - q;
                            kl_g = (a.anchor_kl_mode == 1U)
                                ? (C * fkl_g)
                                : (0.5f * C * (p * ((lp - lp_ref_reg[r]) - exact_rkl) + fkl_g));
                        }
                    }
                    a.d_logits_f32[off + static_cast<std::uint32_t>(k)] =
                        A * (ind - p) + B * p * (lp + H) + kl_g;
                }
            }
        }

        if (lane == 0) {
            const float ekl_val = (is_actor && has_anchor_cand) ? fmaxf(exact_kl, 0.0f) : 0.0f;
            s_m[warp][slot_idx(L::TotalLoss)] = row_loss;
            s_m[warp][slot_idx(L::PolicyLoss)] = is_actor ? per_policy : 0.0f;
            s_m[warp][slot_idx(L::Entropy)] = is_actor ? H : 0.0f;
            s_m[warp][slot_idx(L::ValueLoss)] = per_val;
            s_m[warp][slot_idx(L::ApproxKl)] = is_actor ? kl_term : 0.0f;
            s_m[warp][slot_idx(L::ClipFrac)] = is_actor ? clip_hit : 0.0f;
            s_m[warp][slot_idx(L::ClipHiFrac)] = is_actor ? clip_hi_hit : 0.0f;
            s_m[warp][slot_idx(L::ClipLoFrac)] = is_actor ? clip_lo_hit : 0.0f;
            s_m[warp][kLossSumSlots] = (a.anchor_kl_mode != 0U)
                ? ekl_val
                : ((is_actor && has_anchor_cand) ? exact_kl : 0.0f);
            s_kl_tail[warp][slot_idx(K::Gt01) - 1U] = (ekl_val > 0.1f) ? 1.0f : 0.0f;
            s_kl_tail[warp][slot_idx(K::Gt05) - 1U] = (ekl_val > 0.5f) ? 1.0f : 0.0f;
            s_kl_tail[warp][slot_idx(K::Max) - 1U] = ekl_val;
            if (has_ratio && isfinite(ratio_val)) {
                const std::uint32_t ru = __float_as_uint(fmaxf(ratio_val, 0.0f));
                s_ratio_mm[warp][0] = ru;
                s_ratio_mm[warp][1] = kRatioMinEncBias - ru;
            } else {
                s_ratio_mm[warp][0] = 0U;
                s_ratio_mm[warp][1] = 0U;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < kSmMetricSlotsU) {
        const float sum =
            s_m[0][threadIdx.x] + s_m[1][threadIdx.x] + s_m[2][threadIdx.x] + s_m[3][threadIdx.x];
        if (sum != 0.0f) {
            if (threadIdx.x < kLossSumSlotsU && a.d_metrics6 != nullptr) {
                atomicAdd(&a.d_metrics6[threadIdx.x], sum);
            } else if (threadIdx.x == kLossSumSlotsU && a.d_exact_kl_sum != nullptr) {
                atomicAdd(&a.d_exact_kl_sum[slot_idx(K::Sum)], sum);
            }
        }
    } else if (
        a.d_exact_kl_sum != nullptr && threadIdx.x >= kSmMetricSlotsU &&
        threadIdx.x < kSmMetricSlotsU + kKlTailSlotsU
    ) {
        const unsigned int t = threadIdx.x - kSmMetricSlotsU;
        constexpr unsigned int kMaxTailU = static_cast<unsigned int>(slot_idx(K::Max) - 1U);
        if (t < kMaxTailU) {
            const float sum = s_kl_tail[0][t] + s_kl_tail[1][t] + s_kl_tail[2][t] + s_kl_tail[3][t];
            if (sum != 0.0f) {
                atomicAdd(&a.d_exact_kl_sum[slot_idx(K::Gt01) + t], sum);
            }
        } else {
            constexpr std::size_t kMaxTail = slot_idx(K::Max) - 1U;
            const float mx = fmaxf(
                fmaxf(s_kl_tail[0][kMaxTail], s_kl_tail[1][kMaxTail]),
                fmaxf(s_kl_tail[2][kMaxTail], s_kl_tail[3][kMaxTail])
            );
            if (mx > 0.0f && isfinite(mx)) {
                atomicMax(
                    reinterpret_cast<unsigned int*>(&a.d_exact_kl_sum[slot_idx(K::Max)]),
                    __float_as_uint(mx)
                );
            }
        }
    } else if (
        a.d_metrics6 != nullptr && threadIdx.x >= kSmMetricSlotsU + kKlTailSlotsU &&
        threadIdx.x < kSmMetricSlotsU + kKlTailSlotsU + 2U
    ) {
        const unsigned int ri = threadIdx.x - (kSmMetricSlotsU + kKlTailSlotsU);
        const std::uint32_t m01 =
            (s_ratio_mm[0][ri] > s_ratio_mm[1][ri]) ? s_ratio_mm[0][ri] : s_ratio_mm[1][ri];
        const std::uint32_t m23 =
            (s_ratio_mm[2][ri] > s_ratio_mm[3][ri]) ? s_ratio_mm[2][ri] : s_ratio_mm[3][ri];
        const std::uint32_t blk_u = (m01 > m23) ? m01 : m23;
        if (blk_u > 0U) {
            const std::size_t slot = (ri == 0U) ? slot_idx(L::RatioMax) : slot_idx(L::RatioMin);
            atomicMax(reinterpret_cast<unsigned int*>(&a.d_metrics6[slot]), blk_u);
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
    const std::uint32_t* __restrict__ d_total_decisions,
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
    const bool has_tot = (d_total_decisions != nullptr);
    const std::size_t tot_dec = has_tot ? static_cast<std::size_t>(*d_total_decisions)
                                        : (perm_off + static_cast<std::size_t>(batch));
    const std::size_t valid_n = (perm_off < tot_dec)
        ? ((tot_dec - perm_off < static_cast<std::size_t>(batch)) ? (tot_dec - perm_off)
                                                                  : static_cast<std::size_t>(batch))
        : 0U;
    const float aw_scale = (valid_n < static_cast<std::size_t>(batch))
        ? (static_cast<float>(valid_n) / static_cast<float>(batch))
        : 1.0f;

    std::uint32_t running_base = 0U;
    for (int base = 0; base < batch; base += 256) {
        const int i = base + tid;
        const bool valid = (i < batch) && (static_cast<std::size_t>(i) < valid_n);
        std::uint32_t src_d = 0U;
        std::uint8_t lc = 0U;
        if (valid) {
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
            const bool ok = valid &&
                (off + static_cast<std::uint32_t>(lc) <= static_cast<std::uint32_t>(cand_cap));
            dst.offsets[i] = ok ? off : 0U;
            dst.legal_count[i] = ok ? lc : 0U;
            dst.chosen_idx[i] = valid ? src.chosen_idx[src_d] : 0U;
            auto copy_opt = [&](const float* sp, float* dp, float def_v, float sc) {
                if (dp != nullptr && (has_tot || sp != nullptr)) {
                    dp[i] = valid ? (((sp != nullptr) ? sp[src_d] : def_v) * sc) : 0.0f;
                }
            };
            copy_opt(src.target, dst.target, 0.0f, 1.0f);
            copy_opt(src.old_logp, dst.old_logp, 0.0f, 1.0f);
            copy_opt(src.old_value, dst.old_value, 0.0f, 1.0f);
            copy_opt(src.adv, dst.adv, 0.0f, 1.0f);
            copy_opt(src.actor_weight, dst.actor_weight, 1.0f, aw_scale);
            copy_opt(src.critic_weight, dst.critic_weight, 1.0f, 1.0f);
        }
        __syncthreads();
    }

    if (tid == 0) {
        *dst.d_total_cands = running_base;
    }
}

// Phase 2 of the minibatch gather: copy the tokens in 16-byte vectors and the
// ragged desc_i8 rows.
__global__ void gather_minibatch_payload_kernel(
    const ArchiveGatherSrc src,
    const std::uint32_t* __restrict__ mb_indices,
    const std::uint32_t* __restrict__ d_mb_cursor,
    const std::uint32_t* __restrict__ d_total_decisions,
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
    constexpr std::size_t kTokenUint4s = (kTokenElems * sizeof(std::uint16_t)) / sizeof(uint4);
    if (d_total_decisions != nullptr &&
        perm_off + static_cast<std::size_t>(i) >= static_cast<std::size_t>(*d_total_decisions)) {
        auto* dt = reinterpret_cast<uint4*>(dst.tokens + static_cast<std::size_t>(i) * kTokenElems);
        const uint4 z = make_uint4(0U, 0U, 0U, 0U);
        for (std::size_t k = threadIdx.x; k < kTokenUint4s; k += blockDim.x) {
            dt[k] = z;
        }
        return;
    }
    const std::uint32_t src_d = mb_indices[perm_off + static_cast<std::size_t>(i)];
    if (src.tokens_packed != nullptr) {
        detail::unpack_token_block_816b_to_bf16(
            src.tokens_packed + static_cast<std::size_t>(src_d) * detail::kPackedTokenBytes,
            dst.tokens + static_cast<std::size_t>(i) * kTokenElems
        );
    } else {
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
        const std::uint32_t dk = dst_off + static_cast<std::uint32_t>(k);
        const std::uint32_t sk = src_off + static_cast<std::uint32_t>(k);
        dd[dk] = sd[sk];
        if (src.anchor_cand_logp != nullptr && dst.anchor_cand_logp != nullptr) {
            dst.anchor_cand_logp[dk] = src.anchor_cand_logp[sk];
        }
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
    bool critic_only,
    const __half* anchor_cand_logp,
    float anchor_kl_coef,
    float* d_exact_kl_sum,
    const float* d_anchor_kl_coef,
    std::uint32_t anchor_kl_mode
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
        (void)
            cudaMemsetAsync(d_metrics6, 0, slot_idx(LossMetricSlot::Count) * sizeof(float), stream);
    }
    if (d_exact_kl_sum != nullptr) {
        (void)cudaMemsetAsync(
            d_exact_kl_sum,
            0,
            slot_idx(ExactKlStatSlot::Count) * sizeof(float),
            stream
        );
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
    const LossBwdArgs largs{logits_f32,       value_f32,        target,       old_logp,
                            old_value,        precomputed_adv,  actor_weight, critic_weight,
                            d_anchor_kl_coef, anchor_cand_logp, offsets,      d_actor_rows,
                            legal_count,      chosen_idx,       d_logits_f32, d_value_f32,
                            d_metrics6,       d_exact_kl_sum,   batch,        critic_classes,
                            anchor_kl_mode,   ppo_clip,         value_coef,   entropy_coef,
                            ppo_lambda,       anchor_kl_coef,   bc_mode,      chord_parabolic,
                            critic_only};
    ppo_or_bc_loss_bwd_kernel<<<blocks, kSampleBlockThreads, 0, stream>>>(largs);
}

void launch_gather_minibatch_bf16(
    const ArchiveGatherSrc& src,
    const std::uint32_t* mb_indices,
    const MinibatchDst& dst,
    int batch,
    int cand_cap,
    cudaStream_t stream,
    const std::uint32_t* d_mb_cursor,
    const std::uint32_t* d_total_decisions
) {
    if (batch <= 0) {
        return;
    }
    gather_minibatch_meta_kernel<<<1U, 256U, 0, stream>>>(
        src,
        mb_indices,
        d_mb_cursor,
        d_total_decisions,
        dst,
        batch,
        cand_cap
    );
    gather_minibatch_payload_kernel<<<static_cast<unsigned int>(batch), 256U, 0, stream>>>(
        src,
        mb_indices,
        d_mb_cursor,
        d_total_decisions,
        dst,
        batch
    );
}

}  // namespace hydra3::kernels
