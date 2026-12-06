#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "detail/v8_opt_common.cuh"
#include "hydra3/config.hpp"
#include "hydra3/kernels/v8_arch_dispatch.cuh"
#include "hydra3/kernels/v8_heads_opt.cuh"

namespace hydra3::kernels::v8 {

namespace {

constexpr unsigned int kFullMask = 0xFFFFFFFFU;
constexpr int kRlBlockThreads = 256;
constexpr int kRlWarps = kRlBlockThreads / 32;
constexpr float kProbEps = 1.0e-8f;
constexpr float kJackknifeNoiseMult = 1.5f;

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

__device__ __forceinline__ void softmax3_warp(
    float z0,
    float z1,
    float z2,
    int lc,
    int lane,
    float& p0,
    float& p1,
    float& p2
) {
    float mx = -INFINITY;
    if (lane < lc) {
        mx = fmaxf(mx, z0);
    }
    if (32 + lane < lc) {
        mx = fmaxf(mx, z1);
    }
    if (64 + lane < lc) {
        mx = fmaxf(mx, z2);
    }
    mx = warp_max_f32(mx);

    const float e0 = (lane < lc) ? expf(z0 - mx) : 0.0f;
    const float e1 = (32 + lane < lc) ? expf(z1 - mx) : 0.0f;
    const float e2 = (64 + lane < lc) ? expf(z2 - mx) : 0.0f;
    const float inv_s = 1.0f / fmaxf(warp_sum_f32(e0 + e1 + e2), 1.0e-30f);
    p0 = e0 * inv_s;
    p1 = e1 * inv_s;
    p2 = e2 * inv_s;
}

__device__ __forceinline__ float kl3_warp(
    float p0,
    float p1,
    float p2,
    float q0,
    float q1,
    float q2,
    int lc,
    int lane
) {
    float acc = 0.0f;
    if (lane < lc && p0 > kProbEps) {
        acc += p0 * (logf(p0) - logf(fmaxf(q0, kProbEps)));
    }
    if (32 + lane < lc && p1 > kProbEps) {
        acc += p1 * (logf(p1) - logf(fmaxf(q1, kProbEps)));
    }
    if (64 + lane < lc && p2 > kProbEps) {
        acc += p2 * (logf(p2) - logf(fmaxf(q2, kProbEps)));
    }
    return fmaxf(warp_sum_f32(acc), 0.0f);
}

}  // namespace

// Analytical 1-ply B2b Rao-Blackwellized Gumbel-MMD target + Split-Half Jackknife
// (K/2 vs K/2) MC noise-floor estimation (kl_mc, kl_signal). 1 warp per decision.
__global__ void __launch_bounds__(kRlBlockThreads, 4) v8_b2b_rb_gsmd_target_kernel(
    const float* __restrict__ particle_policy_ka,
    const float* __restrict__ particle_q_ka,
    const float* __restrict__ b2b_danger_a,
    const std::uint8_t* __restrict__ legal_count,
    float* __restrict__ rb_target_policy_out,
    float* __restrict__ kl_mc_out,
    float* __restrict__ kl_signal_out,
    int batch,
    int k_particles,
    float dinkelbach_lambda
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int b = static_cast<int>(blockIdx.x) * kRlWarps + warp;
    if (b >= batch || k_particles < 2) {
        return;
    }

    const int lc = static_cast<int>(legal_count[b]);
    if (lc <= 0) {
        return;
    }
    const int k_half = k_particles / 2;
    const int k_rem = k_particles - k_half;
    const float inv_k = 1.0f / static_cast<float>(k_particles);
    const float inv_h1 = 1.0f / static_cast<float>(k_half);
    const float inv_h2 = 1.0f / static_cast<float>(k_rem);
    const float ron_cost =
        (dinkelbach_lambda > 0.0f) ? (-dinkelbach_lambda * (1.0f / 6.0f)) : -1.0f;

    const std::size_t a_stride = static_cast<std::size_t>(kMaxActions);
    const std::size_t b_ka_base =
        static_cast<std::size_t>(b) * static_cast<std::size_t>(k_particles) * a_stride;
    const std::size_t b_a_base = static_cast<std::size_t>(b) * a_stride;

    float prior0 = 0.0f;
    float prior1 = 0.0f;
    float prior2 = 0.0f;
    float q1_0 = 0.0f;
    float q1_1 = 0.0f;
    float q1_2 = 0.0f;
    float q2_0 = 0.0f;
    float q2_1 = 0.0f;
    float q2_2 = 0.0f;

    for (int k = 0; k < k_particles; ++k) {
        const std::size_t ka_off = b_ka_base + static_cast<std::size_t>(k) * a_stride;
        const bool first_half = (k < k_half);
        if (lane < lc) {
            const std::size_t idx = ka_off + static_cast<std::size_t>(lane);
            prior0 += particle_policy_ka[idx];
            const float qv = particle_q_ka[idx];
            if (first_half) {
                q1_0 += qv;
            } else {
                q2_0 += qv;
            }
        }
        if (32 + lane < lc) {
            const std::size_t idx = ka_off + static_cast<std::size_t>(32 + lane);
            prior1 += particle_policy_ka[idx];
            const float qv = particle_q_ka[idx];
            if (first_half) {
                q1_1 += qv;
            } else {
                q2_1 += qv;
            }
        }
        if (64 + lane < lc) {
            const std::size_t idx = ka_off + static_cast<std::size_t>(64 + lane);
            prior2 += particle_policy_ka[idx];
            const float qv = particle_q_ka[idx];
            if (first_half) {
                q1_2 += qv;
            } else {
                q2_2 += qv;
            }
        }
    }

    prior0 *= inv_k;
    prior1 *= inv_k;
    prior2 *= inv_k;
    const float inv_ps = 1.0f / fmaxf(warp_sum_f32(prior0 + prior1 + prior2), 1.0e-30f);
    prior0 *= inv_ps;
    prior1 *= inv_ps;
    prior2 *= inv_ps;

    const float pr0 = (b2b_danger_a != nullptr && lane < lc)
        ? fminf(fmaxf(b2b_danger_a[b_a_base + static_cast<std::size_t>(lane)], 0.0f), 0.99f)
        : 0.0f;
    const float pr1 = (b2b_danger_a != nullptr && 32 + lane < lc)
        ? fminf(fmaxf(b2b_danger_a[b_a_base + static_cast<std::size_t>(32 + lane)], 0.0f), 0.99f)
        : 0.0f;
    const float pr2 = (b2b_danger_a != nullptr && 64 + lane < lc)
        ? fminf(fmaxf(b2b_danger_a[b_a_base + static_cast<std::size_t>(64 + lane)], 0.0f), 0.99f)
        : 0.0f;

    const float rb1_0 = pr0 * ron_cost + (1.0f - pr0) * (q1_0 * inv_h1);
    const float rb1_1 = pr1 * ron_cost + (1.0f - pr1) * (q1_1 * inv_h1);
    const float rb1_2 = pr2 * ron_cost + (1.0f - pr2) * (q1_2 * inv_h1);

    const float rb2_0 = pr0 * ron_cost + (1.0f - pr0) * (q2_0 * inv_h2);
    const float rb2_1 = pr1 * ron_cost + (1.0f - pr1) * (q2_1 * inv_h2);
    const float rb2_2 = pr2 * ron_cost + (1.0f - pr2) * (q2_2 * inv_h2);

    const float lp0 = logf(fmaxf(prior0, kProbEps));
    const float lp1 = logf(fmaxf(prior1, kProbEps));
    const float lp2 = logf(fmaxf(prior2, kProbEps));

    float h1_0 = 0.0f;
    float h1_1 = 0.0f;
    float h1_2 = 0.0f;
    softmax3_warp(lp0 + rb1_0, lp1 + rb1_1, lp2 + rb1_2, lc, lane, h1_0, h1_1, h1_2);

    float h2_0 = 0.0f;
    float h2_1 = 0.0f;
    float h2_2 = 0.0f;
    softmax3_warp(lp0 + rb2_0, lp1 + rb2_1, lp2 + rb2_2, lc, lane, h2_0, h2_1, h2_2);

    const float w_h1 = static_cast<float>(k_half) * inv_k;
    const float w_h2 = static_cast<float>(k_rem) * inv_k;
    float tg0 = 0.0f;
    float tg1 = 0.0f;
    float tg2 = 0.0f;
    softmax3_warp(
        lp0 + (w_h1 * rb1_0 + w_h2 * rb2_0),
        lp1 + (w_h1 * rb1_1 + w_h2 * rb2_1),
        lp2 + (w_h1 * rb1_2 + w_h2 * rb2_2),
        lc,
        lane,
        tg0,
        tg1,
        tg2
    );

    if (rb_target_policy_out != nullptr) {
        if (lane < lc) {
            rb_target_policy_out[b_a_base + static_cast<std::size_t>(lane)] = tg0;
        }
        if (32 + lane < lc) {
            rb_target_policy_out[b_a_base + static_cast<std::size_t>(32 + lane)] = tg1;
        }
        if (64 + lane < lc) {
            rb_target_policy_out[b_a_base + static_cast<std::size_t>(64 + lane)] = tg2;
        }
    }

    const float kl12 = kl3_warp(h1_0, h1_1, h1_2, h2_0, h2_1, h2_2, lc, lane);
    const float kl21 = kl3_warp(h2_0, h2_1, h2_2, h1_0, h1_1, h1_2, lc, lane);
    const float kl_mc = 0.5f * (kl12 + kl21);
    const float kl_raw = kl3_warp(tg0, tg1, tg2, prior0, prior1, prior2, lc, lane);
    const float kl_sig = fmaxf(0.0f, kl_raw - kJackknifeNoiseMult * kl_mc);

    if (lane == 0) {
        if (kl_mc_out != nullptr) {
            kl_mc_out[b] = kl_mc;
        }
        if (kl_signal_out != nullptr) {
            kl_signal_out[b] = kl_sig;
        }
    }
}

// Unified v8 RL & distillation loss+bwd kernel supporting all 5 V8RlClipMode modes:
// DapoHard, CispoSoftIs, SapoSmooth, ForwardKlGsmd (online H-GSMD), SkewReverseKlGkd (leaf).
__global__ void __launch_bounds__(kRlBlockThreads, 4) v8_jackknife_snr_rl_loss_kernel(
    const float* __restrict__ logits_f32,
    const float* __restrict__ old_logp,
    const float* __restrict__ target_policy_opt,
    const float* __restrict__ adv_f32,
    const float* __restrict__ kl_mc,
    const float* __restrict__ kl_signal,
    const float* __restrict__ zipf_weight_opt,
    const std::uint32_t* __restrict__ offsets,
    const std::uint8_t* __restrict__ legal_count,
    const std::uint8_t* __restrict__ chosen_idx,
    const std::int8_t* __restrict__ desc_i8_opt,
    float* __restrict__ d_logits_f32_out,
    float* __restrict__ w_surp_snr_out,
    double* __restrict__ d_metrics_out,
    double* __restrict__ d_action_diag12_opt,
    int batch,
    V8RlClipMode clip_mode,
    float clip_lo,
    float clip_hi,
    float tis_cap,
    float zipf_cap,
    float skew_alpha,
    float entropy_coef,
    float kl_alarm_thresh
) {
    __shared__ double s_m[kRlWarps][6];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int b = static_cast<int>(blockIdx.x) * kRlWarps + warp;

    if (lane < 6) {
        s_m[warp][lane] = 0.0;
    }

    if (b < batch) {
        const int lc = static_cast<int>(legal_count[b]);
        if (lc > 1) {
            const std::uint32_t off = offsets[b];
            unsigned int legal_mask = 0U;
            if (desc_i8_opt != nullptr && d_action_diag12_opt != nullptr) {
                auto add_kind = [&](int k) {
                    if (k < lc) {
                        const std::uint32_t row = off + static_cast<std::uint32_t>(k);
                        const int kind =
                            static_cast<int>(desc_i8_opt
                                                 [static_cast<std::size_t>(row) *
                                                      static_cast<std::size_t>(kActionWidth) +
                                                  1U]);
                        if (kind >= 0 && kind < 16) {
                            legal_mask |= (1U << static_cast<unsigned int>(kind));
                        }
                    }
                };
                add_kind(lane);
                add_kind(32 + lane);
                add_kind(64 + lane);
#pragma unroll
                for (int s = 16; s > 0; s >>= 1) {
                    legal_mask |= __shfl_xor_sync(kFullMask, legal_mask, s);
                }
            }
            const float z0 =
                (lane < lc) ? logits_f32[off + static_cast<std::uint32_t>(lane)] : -INFINITY;
            const float z1 = (32 + lane < lc)
                ? logits_f32[off + static_cast<std::uint32_t>(32 + lane)]
                : -INFINITY;
            const float z2 = (64 + lane < lc)
                ? logits_f32[off + static_cast<std::uint32_t>(64 + lane)]
                : -INFINITY;

            const float mx = warp_max_f32(fmaxf(z0, fmaxf(z1, z2)));
            const float e0 = (lane < lc) ? expf(z0 - mx) : 0.0f;
            const float e1 = (32 + lane < lc) ? expf(z1 - mx) : 0.0f;
            const float e2 = (64 + lane < lc) ? expf(z2 - mx) : 0.0f;
            const float se = warp_sum_f32(e0 + e1 + e2);
            const float inv_s = 1.0f / fmaxf(se, 1.0e-30f);
            const float lse = mx + logf(fmaxf(se, 1.0e-30f));

            const float p0 = e0 * inv_s;
            const float p1 = e1 * inv_s;
            const float p2 = e2 * inv_s;

            float ent = 0.0f;
            if (lane < lc) {
                ent -= p0 * (z0 - lse);
            }
            if (32 + lane < lc) {
                ent -= p1 * (z1 - lse);
            }
            if (64 + lane < lc) {
                ent -= p2 * (z2 - lse);
            }
            const float H = warp_sum_f32(ent);

            const float w_zipf = (zipf_weight_opt != nullptr)
                ? fminf(fmaxf(zipf_weight_opt[b], 0.0f), zipf_cap)
                : 1.0f;
            (void)kl_mc;
            const float ks = (kl_signal != nullptr) ? fmaxf(kl_signal[b], 0.0f) : 0.0f;
            const float w_surp = 0.5f + 0.5f * fminf(ks, 4.0f);
            if (lane == 0 && w_surp_snr_out != nullptr) {
                w_surp_snr_out[b] = w_surp;
            }

            const float inv_b = 1.0f / static_cast<float>(batch);
            float pol_loss = 0.0f;
            float kl_m = 0.0f;
            float clip_hit = 0.0f;
            float alarm_hit = 0.0f;

            if (clip_mode == V8RlClipMode::ForwardKlGsmd ||
                clip_mode == V8RlClipMode::SkewReverseKlGkd) {
                const float pt0 = (target_policy_opt != nullptr && lane < lc)
                    ? target_policy_opt[off + static_cast<std::uint32_t>(lane)]
                    : 0.0f;
                const float pt1 = (target_policy_opt != nullptr && 32 + lane < lc)
                    ? target_policy_opt[off + static_cast<std::uint32_t>(32 + lane)]
                    : 0.0f;
                const float pt2 = (target_policy_opt != nullptr && 64 + lane < lc)
                    ? target_policy_opt[off + static_cast<std::uint32_t>(64 + lane)]
                    : 0.0f;
                const float scale = inv_b * w_zipf * w_surp;

                if (clip_mode == V8RlClipMode::ForwardKlGsmd) {
                    float ce = 0.0f;
                    if (lane < lc) {
                        ce -= pt0 * (z0 - lse);
                    }
                    if (32 + lane < lc) {
                        ce -= pt1 * (z1 - lse);
                    }
                    if (64 + lane < lc) {
                        ce -= pt2 * (z2 - lse);
                    }
                    pol_loss = w_zipf * w_surp * warp_sum_f32(ce);
                    if (d_logits_f32_out != nullptr) {
                        if (lane < lc) {
                            d_logits_f32_out[off + static_cast<std::uint32_t>(lane)] =
                                scale * (p0 - pt0);
                        }
                        if (32 + lane < lc) {
                            d_logits_f32_out[off + static_cast<std::uint32_t>(32 + lane)] =
                                scale * (p1 - pt1);
                        }
                        if (64 + lane < lc) {
                            d_logits_f32_out[off + static_cast<std::uint32_t>(64 + lane)] =
                                scale * (p2 - pt2);
                        }
                    }
                } else {
                    const float lr0 = (lane < lc)
                        ? (logf(fmaxf(p0, kProbEps)) - logf(fmaxf(pt0, 1.0e-6f)))
                        : 0.0f;
                    const float lr1 = (32 + lane < lc)
                        ? (logf(fmaxf(p1, kProbEps)) - logf(fmaxf(pt1, 1.0e-6f)))
                        : 0.0f;
                    const float lr2 = (64 + lane < lc)
                        ? (logf(fmaxf(p2, kProbEps)) - logf(fmaxf(pt2, 1.0e-6f)))
                        : 0.0f;
                    const float e_lr = warp_sum_f32(p0 * lr0 + p1 * lr1 + p2 * lr2);
                    const float rev_kl = fmaxf(e_lr, 0.0f);
                    const float fwd_kl = kl3_warp(pt0, pt1, pt2, p0, p1, p2, lc, lane);
                    pol_loss =
                        w_zipf * w_surp * (skew_alpha * rev_kl + (1.0f - skew_alpha) * fwd_kl);
                    if (d_logits_f32_out != nullptr) {
                        const float one_m_a = 1.0f - skew_alpha;
                        if (lane < lc) {
                            const float g = skew_alpha * p0 * (lr0 - e_lr) + one_m_a * (p0 - pt0);
                            d_logits_f32_out[off + static_cast<std::uint32_t>(lane)] = scale * g;
                        }
                        if (32 + lane < lc) {
                            const float g = skew_alpha * p1 * (lr1 - e_lr) + one_m_a * (p1 - pt1);
                            d_logits_f32_out[off + static_cast<std::uint32_t>(32 + lane)] =
                                scale * g;
                        }
                        if (64 + lane < lc) {
                            const float g = skew_alpha * p2 * (lr2 - e_lr) + one_m_a * (p2 - pt2);
                            d_logits_f32_out[off + static_cast<std::uint32_t>(64 + lane)] =
                                scale * g;
                        }
                    }
                }
            } else {
                const int chosen = static_cast<int>(chosen_idx[b]);
                const int c_r = chosen >> 5;
                const int c_lane = chosen & 31;
                const float z_mine = (c_r == 0) ? z0 : ((c_r == 1) ? z1 : z2);
                const float z_chosen = __shfl_sync(kFullMask, z_mine, c_lane);
                const float lp_c = z_chosen - lse;
                const float lr = fminf(fmaxf(lp_c - old_logp[b], -20.0f), 20.0f);
                const float ratio = expf(lr);
                const float adv = adv_f32[b];
                const float w_tis = fminf(ratio, tis_cap);
                const float r_clip = fminf(fmaxf(ratio, 1.0f - clip_lo), 1.0f + clip_hi);

                kl_m = (ratio - 1.0f) - lr;
                clip_hit = (ratio < (1.0f - clip_lo) || ratio > (1.0f + clip_hi)) ? 1.0f : 0.0f;
                alarm_hit = (kl_m > kl_alarm_thresh) ? 1.0f : 0.0f;

                float a_coef = 0.0f;
                if (clip_mode == V8RlClipMode::DapoHard) {
                    const bool active_grad = (adv * (ratio - r_clip) <= 0.0f);
                    pol_loss = -fminf(ratio * adv, r_clip * adv) * w_zipf;
                    a_coef = active_grad ? (-inv_b * w_zipf * adv * w_tis) : 0.0f;
                } else if (clip_mode == V8RlClipMode::CispoSoftIs) {
                    pol_loss = -r_clip * adv * lp_c * w_zipf;
                    a_coef = -inv_b * w_zipf * r_clip * adv;
                } else {
                    const float g_sapo = detail::sapo_soft_gate(ratio, adv, clip_lo, clip_hi);
                    pol_loss = -g_sapo * w_tis * adv * lp_c * w_zipf;
                    a_coef = -inv_b * w_zipf * g_sapo * w_tis * adv;
                }
                const float b_coef = entropy_coef * inv_b * w_zipf;

                if (d_logits_f32_out != nullptr) {
                    if (lane < lc) {
                        const float ind = (lane == chosen) ? 1.0f : 0.0f;
                        d_logits_f32_out[off + static_cast<std::uint32_t>(lane)] =
                            a_coef * (ind - p0) + b_coef * p0 * ((z0 - lse) + H);
                    }
                    if (32 + lane < lc) {
                        const float ind = (32 + lane == chosen) ? 1.0f : 0.0f;
                        d_logits_f32_out[off + static_cast<std::uint32_t>(32 + lane)] =
                            a_coef * (ind - p1) + b_coef * p1 * ((z1 - lse) + H);
                    }
                    if (64 + lane < lc) {
                        const float ind = (64 + lane == chosen) ? 1.0f : 0.0f;
                        d_logits_f32_out[off + static_cast<std::uint32_t>(64 + lane)] =
                            a_coef * (ind - p2) + b_coef * p2 * ((z2 - lse) + H);
                    }
                }
            }

            if (lane == 0) {
                const bool is_rl_mode = (clip_mode != V8RlClipMode::ForwardKlGsmd) &&
                    (clip_mode != V8RlClipMode::SkewReverseKlGkd);
                const float ent_term = is_rl_mode ? (entropy_coef * w_zipf * H) : 0.0f;
                s_m[warp][0] = static_cast<double>(pol_loss - ent_term);
                s_m[warp][1] = static_cast<double>(pol_loss);
                s_m[warp][2] = static_cast<double>(H);
                s_m[warp][3] = static_cast<double>(kl_m);
                s_m[warp][4] = static_cast<double>(clip_hit);
                s_m[warp][5] = static_cast<double>(alarm_hit);
                if (desc_i8_opt != nullptr && d_action_diag12_opt != nullptr) {
                    const bool r_opp = ((legal_mask & (1U << 3U)) != 0U) &&
                        ((legal_mask & ((1U << 1U) | (1U << 2U))) != 0U);
                    const bool c_opp =
                        ((legal_mask & ((1U << 4U) | (1U << 5U) | (1U << 6U))) != 0U) &&
                        ((legal_mask & 1U) != 0U);
                    const bool d_opp = ((legal_mask & ((1U << 1U) | (1U << 2U))) != 0U) && !r_opp;
                    const int cat = r_opp ? 2 : (c_opp ? 1 : (d_opp ? 0 : -1));
                    if (cat >= 0) {
                        const int base = cat * 4;
                        atomicAdd(&d_action_diag12_opt[base + 0], 1.0);
                        atomicAdd(&d_action_diag12_opt[base + 1], static_cast<double>(H));
                        atomicAdd(&d_action_diag12_opt[base + 2], static_cast<double>(kl_m));
                        atomicAdd(&d_action_diag12_opt[base + 3], static_cast<double>(clip_hit));
                    }
                }
            }
        } else if (lc == 1) {
            if (lane == 0) {
                if (d_logits_f32_out != nullptr) {
                    d_logits_f32_out[offsets[b]] = 0.0f;
                }
                if (w_surp_snr_out != nullptr) {
                    w_surp_snr_out[b] = 0.5f;
                }
            }
        }
    }
    __syncthreads();

    if (warp == 0 && lane < 6 && d_metrics_out != nullptr) {
        double sum = 0.0;
#pragma unroll
        for (int w = 0; w < kRlWarps; ++w) {
            sum += s_m[w][lane];
        }
        if (sum != 0.0) {
            atomicAdd(&d_metrics_out[lane], sum);
        }
    }
}

// CD6 Bayesian-Surprise PER priority update + 256-wide FP32 block SumTree delta.
__global__ void __launch_bounds__(kRlBlockThreads, 4) v8_cd6_per_priority_update_kernel(
    const std::int32_t* __restrict__ indices,
    const float* __restrict__ td_error,
    const float* __restrict__ kl_signal_opt,
    float* __restrict__ priorities_io,
    float* __restrict__ sumtree_io,
    int num_items,
    float alpha,
    float eps,
    float max_priority
) {
    const int i = static_cast<int>(blockIdx.x) * kRlBlockThreads + static_cast<int>(threadIdx.x);
    if (i >= num_items) {
        return;
    }
    const std::int32_t idx = indices[i];
    if (idx < 0) {
        return;
    }
    const float sig = (kl_signal_opt != nullptr) ? fmaxf(kl_signal_opt[i], 0.0f) : 1.0f;
    const float raw = fabsf(td_error[i]) * sig + eps;
    const float new_p = fminf(powf(raw, alpha), max_priority);
    const float old_p = atomicExch(&priorities_io[idx], new_p);
    if (sumtree_io != nullptr) {
        const float delta = new_p - old_p;
        if (delta != 0.0f) {
            atomicAdd(&sumtree_io[idx >> 8], delta);
        }
    }
}

void launch_v8_b2b_rb_gsmd_target(
    const JackknifeRlConfig& cfg,
    const B2bRbGsmdViews& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0 || cfg.k_particles < 2 || v.particle_policy_ka == nullptr ||
        v.particle_q_ka == nullptr || v.legal_count == nullptr) {
        return;
    }
    const unsigned int blocks = static_cast<unsigned int>((cfg.batch + kRlWarps - 1) / kRlWarps);
    v8_b2b_rb_gsmd_target_kernel<<<blocks, kRlBlockThreads, 0, stream>>>(
        v.particle_policy_ka,
        v.particle_q_ka,
        v.b2b_danger_a,
        v.legal_count,
        v.rb_target_policy_out,
        v.kl_mc_out,
        v.kl_signal_out,
        cfg.batch,
        cfg.k_particles,
        cfg.dinkelbach_lambda
    );
}

void launch_v8_jackknife_snr_rl_loss(
    const JackknifeRlConfig& cfg,
    const JackknifeRlViews& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0 || v.logits_f32 == nullptr || v.offsets == nullptr ||
        v.legal_count == nullptr) {
        return;
    }
    if (v.d_metrics_out != nullptr) {
        (void)cudaMemsetAsync(v.d_metrics_out, 0, 6U * sizeof(double), stream);
    }
    if (v.d_action_diag12_opt != nullptr) {
        (void)cudaMemsetAsync(v.d_action_diag12_opt, 0, 12U * sizeof(double), stream);
    }
    const unsigned int blocks = static_cast<unsigned int>((cfg.batch + kRlWarps - 1) / kRlWarps);
    v8_jackknife_snr_rl_loss_kernel<<<blocks, kRlBlockThreads, 0, stream>>>(
        v.logits_f32,
        v.old_logp,
        v.target_policy_opt,
        v.adv_f32,
        v.kl_mc,
        v.kl_signal,
        v.zipf_weight_opt,
        v.offsets,
        v.legal_count,
        v.chosen_idx,
        v.desc_i8_opt,
        v.d_logits_f32_out,
        v.w_surp_snr_out,
        v.d_metrics_out,
        v.d_action_diag12_opt,
        cfg.batch,
        cfg.clip_mode,
        cfg.clip_lo,
        cfg.clip_hi,
        cfg.tis_cap,
        cfg.zipf_cap,
        cfg.skew_alpha,
        cfg.entropy_coef,
        cfg.kl_alarm_thresh
    );
}

void launch_v8_cd6_per_priority_update(
    const Cd6PerConfig& c,
    const Cd6PerViews& v,
    cudaStream_t s
) {
    if (c.num_items <= 0 || v.indices == nullptr || v.td_error == nullptr ||
        v.priorities_io == nullptr) {
        return;
    }
    const unsigned int blocks =
        static_cast<unsigned int>((c.num_items + kRlBlockThreads - 1) / kRlBlockThreads);
    v8_cd6_per_priority_update_kernel<<<blocks, kRlBlockThreads, 0, s>>>(
        v.indices,
        v.td_error,
        v.kl_signal_opt,
        v.priorities_io,
        v.sumtree_io,
        c.num_items,
        c.alpha,
        c.eps,
        c.max_priority
    );
}

}  // namespace hydra3::kernels::v8
