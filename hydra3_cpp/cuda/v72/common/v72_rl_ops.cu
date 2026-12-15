#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "hydra3/v72/v72_rl.hpp"
#include "hydra3/v72/v72_rng.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/token_wire.hpp"

namespace hydra3::v72 {
namespace {

using Bf16 = __nv_bfloat16;
using Sz = std::size_t;
using U32 = std::uint32_t;
using U64 = std::uint64_t;

constexpr int kWarp = 32;
constexpr int kThreads = 128;
constexpr int kWarpsPerBlk = kThreads / kWarp;
constexpr U32 kFullMask = 0xFFFFFFFFU;

__device__ __forceinline__ float warp_max(float v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(kFullMask, v, off));
    }
    return v;
}

__device__ __forceinline__ float warp_sum(float v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

// -----------------------------------------------------------------------------
// 1. Exact Log-Softmax + Gumbel-Max Rollout Sampler + 4-Category / Win Classifier
// -----------------------------------------------------------------------------

__global__ void __launch_bounds__(kThreads, 6) v72_logsoftmax_sample_kernel(
    RlSampleV72Config cfg,
    RlSampleV72Views v
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = static_cast<int>(blockIdx.x) * kWarpsPerBlk + warp;
    if (g >= cfg.batch) {
        return;
    }

    const U32 off = v.offsets[g];
    const int lc = static_cast<int>(v.legal_count[g]);
    if (lc <= 0) {
        if (lane == 0) {
            if (v.chosen_idx_out != nullptr) {
                v.chosen_idx_out[g] = 0U;
            }
            if (v.action_id_out != nullptr) {
                v.action_id_out[g] = 0;
            }
            if (v.cat_win_out != nullptr) {
                v.cat_win_out[g] = 3U;
            }
        }
        return;
    }

    const bool sample_gumbel = (cfg.inv_temp > 0.0F);
    const float logit_scale = sample_gumbel ? cfg.inv_temp : 1.0F;

    float mx = -FLT_MAX;
    for (int a = lane; a < lc; a += kWarp) {
        mx = fmaxf(mx, v.logits[off + static_cast<U32>(a)] * logit_scale);
    }
    mx = warp_max(mx);

    float se = 0.0F;
    for (int a = lane; a < lc; a += kWarp) {
        se += expf(v.logits[off + static_cast<U32>(a)] * logit_scale - mx);
    }
    const float log_z = mx + logf(fmaxf(warp_sum(se), 1.0e-30F));

    float best_sc = -FLT_MAX;
    int best_k = 0;
    U32 flags = 0U;  // bit0=win, bit1=riichi, bit2=meld, bit3=discard

    for (int a = lane; a < lc; a += kWarp) {
        const U32 idx = off + static_cast<U32>(a);
        const float l_sc = v.logits[idx] * logit_scale;
        if (v.logp_out != nullptr) {
            v.logp_out[idx] = l_sc - log_z;
        }
        float sc = l_sc;
        if (sample_gumbel) {
            const float gumbel = philox_gumbel(
                static_cast<U32>(a),
                static_cast<U32>(g),
                cfg.rng_step,
                cfg.rng_stream_id,
                cfg.rng_seed
            );
            sc = l_sc + gumbel;
        }
        if (sc > best_sc) {
            best_sc = sc;
            best_k = a;
        }
        if (v.desc_i8 != nullptr) {
            const int kind = static_cast<int>(v.desc_i8[static_cast<Sz>(idx) * 16U + 1U]);
            if (kind == mahcu::token_wire_detail::kKindTsumo ||
                kind == mahcu::token_wire_detail::kKindRon) {
                flags |= 1U;
            } else if (kind == mahcu::token_wire_detail::kKindRiichiDiscard) {
                flags |= 2U;
            } else if (
                kind >= mahcu::token_wire_detail::kKindChi &&
                kind <= mahcu::token_wire_detail::kKindKakan
            ) {
                flags |= 4U;
            } else if (
                kind == mahcu::token_wire_detail::kKindDiscard ||
                kind == mahcu::token_wire_detail::kKindTsumogiri
            ) {
                flags |= 8U;
            }
        }
    }

    // Warp argmax + OR reduction of flags
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        const float osc = __shfl_xor_sync(kFullMask, best_sc, s);
        const int ok = __shfl_xor_sync(kFullMask, best_k, s);
        if (osc > best_sc || (osc == best_sc && ok < best_k)) {
            best_sc = osc;
            best_k = ok;
        }
        flags |= __shfl_xor_sync(kFullMask, flags, s);
    }

    if (lane == 0) {
        if (v.chosen_idx_out != nullptr) {
            v.chosen_idx_out[g] = static_cast<std::uint8_t>(best_k);
        }
        if (v.action_id_out != nullptr && v.desc_i8 != nullptr) {
            const Sz row_off = (static_cast<Sz>(off) + static_cast<Sz>(best_k)) * 16U;
            v.action_id_out[g] =
                static_cast<std::int32_t>(static_cast<std::uint8_t>(v.desc_i8[row_off]));
            if (v.style_stats_out != nullptr && lc > 1) {
                const int ch_kind = static_cast<int>(v.desc_i8[row_off + 1U]);
                atomicAdd(&v.style_stats_out[0], 1U);
                if (ch_kind == mahcu::token_wire_detail::kKindTsumo ||
                    ch_kind == mahcu::token_wire_detail::kKindRon) {
                    atomicAdd(&v.style_stats_out[1], 1U);
                } else if (ch_kind == mahcu::token_wire_detail::kKindRiichiDiscard) {
                    atomicAdd(&v.style_stats_out[2], 1U);
                } else if (
                    ch_kind >= mahcu::token_wire_detail::kKindChi &&
                    ch_kind <= mahcu::token_wire_detail::kKindKakan
                ) {
                    atomicAdd(&v.style_stats_out[3], 1U);
                }
                if ((flags & 4U) != 0U) {
                    atomicAdd(&v.style_stats_out[4], 1U);
                }
                if ((flags & 2U) != 0U) {
                    atomicAdd(&v.style_stats_out[5], 1U);
                }
            }
        }
        if (v.cat_win_out != nullptr) {
            std::uint8_t cat = 3U;
            if (lc <= 1) {
                cat = 3U;
            } else if ((flags & 2U) != 0U) {
                cat = 1U;  // riichi choice
            } else if ((flags & 4U) != 0U) {
                cat = 2U;  // meld / kan call
            } else if ((flags & 8U) != 0U) {
                cat = 0U;  // standard discard
            }
            const std::uint8_t win_bit = ((flags & 1U) != 0U) ? 0x80U : 0x00U;
            v.cat_win_out[g] = static_cast<std::uint8_t>(cat | win_bit);
        }
    }
}

// -----------------------------------------------------------------------------
// 2. Dual-Anchor Reverse KL (EMA + BC) + Win-Masked 4-Category Fixed Entropy
// -----------------------------------------------------------------------------

__global__ void __launch_bounds__(kThreads, 6) v72_rl_reg_loss_bwd_kernel(
    RlRegV72Config cfg,
    RlRegV72Views v
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = static_cast<int>(blockIdx.x) * kWarpsPerBlk + warp;
    if (g >= cfg.batch) {
        return;
    }

    const U32 off = v.offsets[g];
    const int lc = static_cast<int>(v.legal_count[g]);
    if (lc <= 1 || (v.hero_mask != nullptr && v.hero_mask[g] == 0U)) {
        return;
    }

    const std::uint8_t cw = (v.cat_win != nullptr) ? v.cat_win[g] : 0U;
    const bool win_legal = ((cw & 0x80U) != 0U);
    const int cat = static_cast<int>(cw & 3U);
    float ent_w = 0.0F;
    if (!win_legal) {
        ent_w = (cat == 0)
            ? cfg.ent_alpha0
            : ((cat == 1) ? cfg.ent_alpha1 : ((cat == 2) ? cfg.ent_alpha2 : cfg.ent_alpha3));
        ent_w += cfg.kl_unif_beta;
    }

    float mx = -FLT_MAX;
    for (int a = lane; a < lc; a += kWarp) {
        mx = fmaxf(mx, v.logits[off + static_cast<U32>(a)]);
    }
    mx = warp_max(mx);

    float se = 0.0F;
    for (int a = lane; a < lc; a += kWarp) {
        se += expf(v.logits[off + static_cast<U32>(a)] - mx);
    }
    const float log_z = mx + logf(fmaxf(warp_sum(se), 1.0e-30F));

    const bool use_ema = (v.ema_logp != nullptr && cfg.kl_ema_beta > 0.0F);
    const bool use_bc = (v.bc_logp != nullptr && cfg.kl_bc_beta > 0.0F);
    const bool use_old = (v.old_logp != nullptr);

    float kl_ema = 0.0F;
    float kl_bc = 0.0F;
    float neg_ent = 0.0F;
    float kl_old = 0.0F;
    for (int a = lane; a < lc; a += kWarp) {
        const U32 idx = off + static_cast<U32>(a);
        const float lp = v.logits[idx] - log_z;
        const float p = expf(lp);
        neg_ent += p * lp;
        if (use_ema) {
            kl_ema += p * (lp - v.ema_logp[idx]);
        }
        if (use_bc) {
            kl_bc += p * (lp - v.bc_logp[idx]);
        }
        if (use_old) {
            kl_old += p * (lp - v.old_logp[idx]);
        }
    }
    kl_ema = warp_sum(kl_ema);
    kl_bc = warp_sum(kl_bc);
    neg_ent = warp_sum(neg_ent);
    kl_old = warp_sum(kl_old);

    // Exact softmax VJP:
    //   d[beta_ema * KL(p||p_ema) + beta_bc * KL(p||p_bc) + ent_w * sum p log p] / d(z_a)
    //     = p_a * [ beta_ema*((lp - lp_ema) - kl_ema)
    //             + beta_bc*((lp - lp_bc) - kl_bc)
    //             + ent_w*(lp - neg_ent) ] * loss_scale
    for (int a = lane; a < lc; a += kWarp) {
        const U32 idx = off + static_cast<U32>(a);
        const float lp = v.logits[idx] - log_z;
        const float p = expf(lp);
        float g_term = ent_w * (lp - neg_ent);
        if (use_ema) {
            g_term += cfg.kl_ema_beta * ((lp - v.ema_logp[idx]) - kl_ema);
        }
        if (use_bc) {
            g_term += cfg.kl_bc_beta * ((lp - v.bc_logp[idx]) - kl_bc);
        }
        if (use_old && cfg.kl_old_beta > 0.0F) {
            g_term += cfg.kl_old_beta * ((lp - v.old_logp[idx]) - kl_old);
        }
        v.d_logits_io[idx] += p * g_term * cfg.loss_scale;
    }

    if (lane == 0 && v.metrics_out6 != nullptr) {
        atomicAdd(&v.metrics_out6[0], kl_ema);
        atomicAdd(&v.metrics_out6[1], kl_bc);
        atomicAdd(&v.metrics_out6[2], -neg_ent);
        atomicAdd(&v.metrics_out6[3], kl_old);
        atomicAdd(&v.metrics_out6[4], 1.0F);
        atomicAdd(&v.metrics_out6[5], win_legal ? 1.0F : 0.0F);
    }
}

// -----------------------------------------------------------------------------
// 3. Stage-2 RL Cautious-AdamW + Anchor Weight Decay (Vectorized float4, STACK: 0)
// -----------------------------------------------------------------------------

__device__ __forceinline__ float adamw_elem(
    float w,
    float w_anc,
    float g,
    float& m,
    float& v,
    const RlAdamWAnchorConfig& c
) noexcept {
    m = c.beta1 * m + (1.0F - c.beta1) * g;
    v = c.beta2 * v + (1.0F - c.beta2) * g * g;
    const float m_hat = m * c.bc1_inv;
    const float v_hat = v * c.bc2_inv;
    float upd = m_hat / (sqrtf(v_hat) + c.eps);
    if (c.cautious_mask && (upd * g <= 0.0F)) {
        upd = 0.0F;
    }
    // Anchor weight decay pulls w toward w_anc (or 0 if w_anc == 0)
    return w - c.lr * (upd + c.anchor_wd * (w - w_anc));
}

__global__ void __launch_bounds__(256, 4) v72_rl_cautious_adamw_anchor_kernel(
    RlAdamWAnchorConfig cfg,
    RlAdamWAnchorViews vw
) {
    if (vw.d_nonfinite != nullptr && *vw.d_nonfinite != 0U) {
        return;
    }
    float gscale = 1.0F;
    if (cfg.max_grad_norm > 0.0F && vw.d_grad_norm_sq != nullptr) {
        const float gn = sqrtf(fmaxf(vw.d_grad_norm_sq[0], 0.0F));
        if (gn > cfg.max_grad_norm) {
            gscale = cfg.max_grad_norm / gn;
        }
    }

    const Sz idx = (static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x)) * 4U;
    if (idx + 4U <= cfg.numel) {
        float4 w = *reinterpret_cast<const float4*>(vw.param_f32 + idx);
        const float4 wa = (vw.anchor_f32 != nullptr)
            ? *reinterpret_cast<const float4*>(vw.anchor_f32 + idx)
            : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        const float4 g = *reinterpret_cast<const float4*>(vw.grad_f32 + idx);
        float4 m = *reinterpret_cast<const float4*>(vw.m_f32 + idx);
        float4 vv = *reinterpret_cast<const float4*>(vw.v_f32 + idx);

        w.x = adamw_elem(w.x, wa.x, g.x * gscale, m.x, vv.x, cfg);
        w.y = adamw_elem(w.y, wa.y, g.y * gscale, m.y, vv.y, cfg);
        w.z = adamw_elem(w.z, wa.z, g.z * gscale, m.z, vv.z, cfg);
        w.w = adamw_elem(w.w, wa.w, g.w * gscale, m.w, vv.w, cfg);

        *reinterpret_cast<float4*>(vw.param_f32 + idx) = w;
        *reinterpret_cast<float4*>(vw.m_f32 + idx) = m;
        *reinterpret_cast<float4*>(vw.v_f32 + idx) = vv;
        if (vw.param_bf16 != nullptr) {
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(w.x, w.y);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(w.z, w.w);
            uint2 packed{};
            packed.x = *reinterpret_cast<const U32*>(&b0);
            packed.y = *reinterpret_cast<const U32*>(&b1);
            *reinterpret_cast<uint2*>(vw.param_bf16 + idx) = packed;
        }
    } else {
        for (Sz i = idx; i < cfg.numel; ++i) {
            const float wa = (vw.anchor_f32 != nullptr) ? vw.anchor_f32[i] : 0.0F;
            float m = vw.m_f32[i];
            float vv = vw.v_f32[i];
            const float wn = adamw_elem(vw.param_f32[i], wa, vw.grad_f32[i] * gscale, m, vv, cfg);
            vw.param_f32[i] = wn;
            vw.m_f32[i] = m;
            vw.v_f32[i] = vv;
            if (vw.param_bf16 != nullptr) {
                vw.param_bf16[i] = __float2bfloat16(wn);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 4. Expected-SARSA Value V_exp(w_t), Semi-MDP GAE, & Chosen-Action Q Scatter
// -----------------------------------------------------------------------------

__global__ void __launch_bounds__(kThreads, 6) v72_compute_v_exp_kernel(
    int batch,
    RlExpectedValViews v
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = static_cast<int>(blockIdx.x) * kWarpsPerBlk + warp;
    if (g >= batch) {
        return;
    }
    const U32 off = v.offsets[g];
    const int lc = static_cast<int>(v.legal_count[g]);
    const bool want4 = (v.q_priv4_rel != nullptr && v.v_exp4_rel_out != nullptr);
    float ve = 0.0F;
    float ve1 = 0.0F;
    float ve2 = 0.0F;
    float ve3 = 0.0F;
    float ps = 0.0F;
    for (int a = lane; a < lc; a += kWarp) {
        const U32 idx = off + static_cast<U32>(a);
        const float p = expf(v.old_logp[idx]);
        ps += p;
        ve += p * v.q_priv[idx];
        if (want4) {
            const float* q4 = v.q_priv4_rel + static_cast<Sz>(idx) * 4U;
            ve1 += p * q4[1];
            ve2 += p * q4[2];
            ve3 += p * q4[3];
        }
    }
    ve = warp_sum(ve);
    ps = warp_sum(ps);
    if (want4) {
        ve1 = warp_sum(ve1);
        ve2 = warp_sum(ve2);
        ve3 = warp_sum(ve3);
    }
    if (lane == 0) {
        const float inv_ps = (ps > 1.0e-7F) ? (1.0F / ps) : 0.0F;
        const float v0 = ve * inv_ps;
        v.v_exp_out[g] = v0;
        const int ch = (v.chosen_idx != nullptr) ? static_cast<int>(v.chosen_idx[g]) : -1;
        if (v.q_chosen_out != nullptr && v.chosen_idx != nullptr) {
            v.q_chosen_out[g] = (ch >= 0 && ch < lc) ? v.q_priv[off + static_cast<U32>(ch)] : v0;
        }
        if (want4) {
            const float v1 = ve1 * inv_ps;
            const float v2 = ve2 * inv_ps;
            const float v3 = ve3 * inv_ps;
            float* dst_v = v.v_exp4_rel_out + static_cast<Sz>(g) * 4U;
            dst_v[0] = v0;
            dst_v[1] = v1;
            dst_v[2] = v2;
            dst_v[3] = v3;
            if (v.q_chosen4_rel_out != nullptr && v.chosen_idx != nullptr) {
                float* dst_q = v.q_chosen4_rel_out + static_cast<Sz>(g) * 4U;
                if (ch >= 0 && ch < lc) {
                    const float* q4 =
                        v.q_priv4_rel + static_cast<Sz>(off + static_cast<U32>(ch)) * 4U;
                    dst_q[0] = q4[0];
                    dst_q[1] = q4[1];
                    dst_q[2] = q4[2];
                    dst_q[3] = q4[3];
                } else {
                    dst_q[0] = v0;
                    dst_q[1] = v1;
                    dst_q[2] = v2;
                    dst_q[3] = v3;
                }
            }
        }
    }
}

__device__ __forceinline__ V72PayoffVec
rl_payoff_vec_dev(V72UtilityMode mode, float lam, bool has_lane_lam) noexcept;

// VR-1C Unified Truncation Head: computes abs-seat bootstrap values [B, 4] from Q_scorer V_exp
// on the acting seat (and all 4 seats when q_priv4_rel != nullptr), falling back cleanly to
// V_state (boot_rank4_abs . u) for non-acting seats when 4-seat Q-Boost is off or lc == 0.
__global__ void __launch_bounds__(kThreads, 6) v72_compute_boot_v_exp4_kernel(RlBootVExpArgs a) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = static_cast<int>(blockIdx.x) * kWarpsPerBlk + warp;
    if (g >= a.games) {
        return;
    }
    const U32 off = a.offsets[g];
    const int lc = static_cast<int>(a.legal_count[g]);
    const int cur = (a.cur_player != nullptr) ? (static_cast<int>(a.cur_player[g]) & 3) : 0;
    const bool has_all4 = (a.q_priv4_rel != nullptr);

    float ve0 = 0.0F;
    float ve1 = 0.0F;
    float ve2 = 0.0F;
    float ve3 = 0.0F;
    float ps = 0.0F;
    for (int k = lane; k < lc; k += kWarp) {
        const U32 idx = off + static_cast<U32>(k);
        const float p = expf(a.beh_logp[idx]);
        ps += p;
        ve0 += p * a.q_priv[idx];
        if (has_all4) {
            const float* q4 = a.q_priv4_rel + static_cast<Sz>(idx) * 4U;
            ve1 += p * q4[1];
            ve2 += p * q4[2];
            ve3 += p * q4[3];
        }
    }
    ve0 = warp_sum(ve0);
    ps = warp_sum(ps);
    if (has_all4) {
        ve1 = warp_sum(ve1);
        ve2 = warp_sum(ve2);
        ve3 = warp_sum(ve3);
    }
    if (lane == 0) {
        const bool has_lam = (a.lane_lambda != nullptr);
        const float lam = has_lam ? a.lane_lambda[g] : a.uma_lambda;
        const V72PayoffVec pv = rl_payoff_vec_dev(a.utility_mode, lam, has_lam);
        float* dst = a.boot_v_exp_abs_out + static_cast<Sz>(g) * 4U;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            if (a.boot_rank4_abs != nullptr) {
                const float* bp =
                    a.boot_rank4_abs + (static_cast<Sz>(g) * 4U + static_cast<Sz>(p)) * 4U;
                dst[p] = bp[0] * pv.u[0] + bp[1] * pv.u[1] + bp[2] * pv.u[2] + bp[3] * pv.u[3];
            } else {
                dst[p] = 0.0F;
            }
        }
        if (lc > 0 && ps > 1.0e-7F) {
            const float inv_ps = 1.0F / ps;
            dst[cur] = ve0 * inv_ps;
            if (has_all4) {
                dst[(cur + 1) & 3] = ve1 * inv_ps;
                dst[(cur + 2) & 3] = ve2 * inv_ps;
                dst[(cur + 3) & 3] = ve3 * inv_ps;
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) v72_gae_expected_sarsa_kernel(
    RlGaeV72Config cfg,
    RlGaeV72Views v
) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= cfg.games) {
        return;
    }
    const Sz b = static_cast<Sz>(cfg.games);
    float gae = 0.0F;
    float next_v = (v.v_bootstrap_b != nullptr) ? v.v_bootstrap_b[g] : 0.0F;
    for (int t = cfg.horizon - 1; t >= 0; --t) {
        const Sz idx = static_cast<Sz>(t) * b + static_cast<Sz>(g);
        const float nonterm = (v.dones_tb[idx] != 0U) ? 0.0F : 1.0F;
        const float vt = v.v_exp_tb[idx];
        const float delta = v.rewards_tb[idx] + cfg.gamma * next_v * nonterm - vt;
        gae = delta + cfg.gamma * cfg.gae_lambda * nonterm * gae;
        v.adv_out_tb[idx] = gae;
        v.ret_out_tb[idx] = gae + vt;
        next_v = vt;
    }
}

__global__ void __launch_bounds__(256, 4) v72_scatter_chosen_q_targets_kernel(
    int batch,
    RlScatterChosenQViews v
) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= batch) {
        return;
    }
    const int lc = static_cast<int>(v.legal_count[g]);
    const int ch = static_cast<int>(v.chosen_idx[g]);
    if (lc <= 0 || ch < 0 || ch >= lc) {
        return;
    }
    const U32 idx = v.offsets[g] + static_cast<U32>(ch);
    v.q_targets_out[idx] = v.ret_b[g];
    v.q_mask_out[idx] = 1.0F;
    if (v.rank4_soft_tb != nullptr && v.q_rank4_tgt_out != nullptr &&
        v.q_rank4_mask_out != nullptr) {
        const float* src = v.rank4_soft_tb + static_cast<Sz>(g) * 16U;  // rel=0 is acting seat!
        float* dst = v.q_rank4_tgt_out + static_cast<Sz>(idx) * 4U;
        dst[0] = src[0];
        dst[1] = src[1];
        dst[2] = src[2];
        dst[3] = src[3];
        v.q_rank4_mask_out[idx] = 1.0F;
        if (v.q_rank4_opp_tgt_out != nullptr) {
            float* dst_opp = v.q_rank4_opp_tgt_out + static_cast<Sz>(idx) * 12U;
#pragma unroll
            for (int k = 0; k < 12; ++k) {
                dst_opp[k] = src[4 + k];
            }
            if (v.q_rank4_opp_mask_out != nullptr) {
                v.q_rank4_opp_mask_out[idx] = 1.0F;
            }
        }
    }
}

__device__ __forceinline__ V72PayoffVec
rl_payoff_vec_dev(V72UtilityMode mode, float lam, bool has_lane_lam) noexcept {
    if (has_lane_lam) {
        return V72PayoffVec{{1.0F, 0.5F, 0.0F, -(lam / 6.0F)}};
    }
    return v72_payoff_vec(mode, lam);
}

// Converts post-horizon PrivQCritic rank4_logits [B, 4, 4] (relative to cur_player) into
// absolute-seat placement probability distributions [B, 4, 4].
__global__ void __launch_bounds__(256, 4) v72_extract_boot_rank4_probs_kernel(
    int games,
    const float* rank4_logits_rel,
    const std::uint8_t* cur_player_b,
    float* boot_rank4_abs_out
) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= games) {
        return;
    }
    const int cur = (cur_player_b != nullptr) ? (static_cast<int>(cur_player_b[g]) & 3) : 0;
    for (int rel = 0; rel < 4; ++rel) {
        const int abs_seat = (cur + rel) & 3;
        const float* src = rank4_logits_rel + (static_cast<Sz>(g) * 4U + static_cast<Sz>(rel)) * 4U;
        const float l0 = src[0];
        const float l1 = src[1];
        const float l2 = src[2];
        const float l3 = src[3];
        const float mx = fmaxf(fmaxf(l0, l1), fmaxf(l2, l3));
        const float e0 = expf(l0 - mx);
        const float e1 = expf(l1 - mx);
        const float e2 = expf(l2 - mx);
        const float e3 = expf(l3 - mx);
        const float inv = 1.0F / fmaxf(e0 + e1 + e2 + e3, 1.0e-30F);
        float* dst =
            boot_rank4_abs_out + (static_cast<Sz>(g) * 4U + static_cast<Sz>(abs_seat)) * 4U;
        dst[0] = e0 * inv;
        dst[1] = e1 * inv;
        dst[2] = e2 * inv;
        dst[3] = e3 * inv;
    }
}

__global__ void __launch_bounds__(256, 4) v72_extract_act_rank4_probs_kernel(
    int games,
    const float* rank4_logits_rel,
    float* act_rank4_out
) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= games) {
        return;
    }
    const float* src = rank4_logits_rel + static_cast<Sz>(g) * 16U;
    const float l0 = src[0];
    const float l1 = src[1];
    const float l2 = src[2];
    const float l3 = src[3];
    const float mx = fmaxf(fmaxf(l0, l1), fmaxf(l2, l3));
    const float e0 = expf(l0 - mx);
    const float e1 = expf(l1 - mx);
    const float e2 = expf(l2 - mx);
    const float e3 = expf(l3 - mx);
    const float inv = 1.0F / fmaxf(e0 + e1 + e2 + e3, 1.0e-30F);
    float* dst = act_rank4_out + static_cast<Sz>(g) * 4U;
    dst[0] = e0 * inv;
    dst[1] = e1 * inv;
    dst[2] = e2 * inv;
    dst[3] = e3 * inv;
}

// Exact 4-Seat Semi-MDP GAE + Truncation Bootstrapping + Terminal/Bootstrapped Soft Rank4
// + End-of-Kyoku HL-Gauss Point-Delta Backfill (register-only 4-seat state, STACK: 0!).
__global__ void __launch_bounds__(128, 4) v72_gae_4seat_semimdp_kernel(
    RlSeatGaeV72Config cfg,
    RlSeatGaeV72Views v
) {
    const int g = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
    if (g >= cfg.games) {
        return;
    }
    const Sz b = static_cast<Sz>(cfg.games);
    const bool has_lane_lam = (v.lane_lambda_b != nullptr);
    const float lam = has_lane_lam ? v.lane_lambda_b[g] : cfg.uma_lambda;
    const V72PayoffVec pv = rl_payoff_vec_dev(cfg.utility_mode, lam, has_lane_lam);
    const float u0 = pv.u[0];
    const float u1 = pv.u[1];
    const float u2 = pv.u[2];
    const float u3 = pv.u[3];
    const bool use_qb = cfg.use_q_boost && (v.q_chosen_tb != nullptr);
    const bool use_qb4 = use_qb && cfg.qboost_4seat && (v.v_exp4_rel_tb != nullptr) &&
        (v.q_chosen4_rel_tb != nullptr);

    float gae0 = 0.0F;
    float gae1 = 0.0F;
    float gae2 = 0.0F;
    float gae3 = 0.0F;
    float nv0 = 0.0F;
    float nv1 = 0.0F;
    float nv2 = 0.0F;
    float nv3 = 0.0F;
    float ar0 = 0.0F;
    float ar1 = 0.0F;
    float ar2 = 0.0F;
    float ar3 = 0.0F;
    float kp0 = 0.0F;
    float kp1 = 0.0F;
    float kp2 = 0.0F;
    float kp3 = 0.0F;
    U32 kres_mask = 0U;

    auto load_boot_rp = [&](int p, float& nv_out) -> float4 {
        float4 rp = make_float4(0.25F, 0.25F, 0.25F, 0.25F);
        if (v.boot_rank4_abs_b != nullptr) {
            const float* bp =
                v.boot_rank4_abs_b + (static_cast<Sz>(g) * 4U + static_cast<Sz>(p)) * 4U;
            rp = make_float4(bp[0], bp[1], bp[2], bp[3]);
            nv_out = rp.x * u0 + rp.y * u1 + rp.z * u2 + rp.w * u3;
        } else {
            nv_out = 0.0F;
        }
        if (v.boot_v_exp_abs_b != nullptr) {
            nv_out = v.boot_v_exp_abs_b[static_cast<Sz>(g) * 4U + static_cast<Sz>(p)];
        }
        return rp;
    };
    float4 rp0 = load_boot_rp(0, nv0);
    float4 rp1 = load_boot_rp(1, nv1);
    float4 rp2 = load_boot_rp(2, nv2);
    float4 rp3 = load_boot_rp(3, nv3);

    auto one_hot_rk = [](int rk) -> float4 {
        return make_float4(
            (rk == 0) ? 1.0F : 0.0F,
            (rk == 1) ? 1.0F : 0.0F,
            (rk == 2) ? 1.0F : 0.0F,
            (rk == 3) ? 1.0F : 0.0F
        );
    };
    auto select_f4 = [](int s, float a0, float a1, float a2, float a3) -> float {
        if (s == 0) {
            return a0;
        }
        if (s == 1) {
            return a1;
        }
        if (s == 2) {
            return a2;
        }
        return a3;
    };
    auto select_rp = [&](int s) -> float4 {
        if (s == 0) {
            return rp0;
        }
        if (s == 1) {
            return rp1;
        }
        if (s == 2) {
            return rp2;
        }
        return rp3;
    };

    for (int t = cfg.horizon - 1; t >= 0; --t) {
        const Sz idx = static_cast<Sz>(t) * b + static_cast<Sz>(g);
        const bool is_valid = (v.valid_tb == nullptr) || (v.valid_tb[idx] != 0U);
        if (!is_valid) {
            v.adv_out_tb[idx] = 0.0F;
            v.ret_out_tb[idx] = 0.0F;
            if (v.hlgauss_pts_out_tb != nullptr) {
                v.hlgauss_pts_out_tb[idx] = 0.0F;
            }
            if (v.hlgauss_mask_out_tb != nullptr) {
                v.hlgauss_mask_out_tb[idx] = 0.0F;
            }
            if (v.rank4_soft_out_tb != nullptr) {
                float* dst = v.rank4_soft_out_tb + idx * 16U;
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    dst[i] = 0.0F;
                }
            }
            continue;
        }

        const bool is_term = (v.term_done_tb != nullptr) && (v.term_done_tb[idx] != 0U);
        const bool is_kyoku =
            is_term || ((v.kyoku_done_tb != nullptr) && (v.kyoku_done_tb[idx] != 0U));
        if (is_term) {
            gae0 = 0.0F;
            gae1 = 0.0F;
            gae2 = 0.0F;
            gae3 = 0.0F;
            nv0 = 0.0F;
            nv1 = 0.0F;
            nv2 = 0.0F;
            nv3 = 0.0F;
            ar0 = 0.0F;
            ar1 = 0.0F;
            ar2 = 0.0F;
            ar3 = 0.0F;
            const int rk0 = (v.term_rank4_abs_tb != nullptr)
                ? static_cast<int>(v.term_rank4_abs_tb[idx * 4U + 0U])
                : 0;
            const int rk1 = (v.term_rank4_abs_tb != nullptr)
                ? static_cast<int>(v.term_rank4_abs_tb[idx * 4U + 1U])
                : 1;
            const int rk2 = (v.term_rank4_abs_tb != nullptr)
                ? static_cast<int>(v.term_rank4_abs_tb[idx * 4U + 2U])
                : 2;
            const int rk3 = (v.term_rank4_abs_tb != nullptr)
                ? static_cast<int>(v.term_rank4_abs_tb[idx * 4U + 3U])
                : 3;
            rp0 = one_hot_rk(rk0);
            rp1 = one_hot_rk(rk1);
            rp2 = one_hot_rk(rk2);
            rp3 = one_hot_rk(rk3);
        }
        if (is_kyoku) {
            kp0 = 0.0F;
            kp1 = 0.0F;
            kp2 = 0.0F;
            kp3 = 0.0F;
            kres_mask = 0xFU;
        }
        ar0 += v.rewards4_tb[idx * 4U + 0U];
        ar1 += v.rewards4_tb[idx * 4U + 1U];
        ar2 += v.rewards4_tb[idx * 4U + 2U];
        ar3 += v.rewards4_tb[idx * 4U + 3U];
        if (v.ds4_pts_tb != nullptr) {
            kp0 += v.ds4_pts_tb[idx * 4U + 0U];
            kp1 += v.ds4_pts_tb[idx * 4U + 1U];
            kp2 += v.ds4_pts_tb[idx * 4U + 2U];
            kp3 += v.ds4_pts_tb[idx * 4U + 3U];
        }

        const int act = static_cast<int>(v.actor_seat_tb[idx]) & 3;
        const float vt = v.v_exp_tb[idx];
        const float cur_ar = select_f4(act, ar0, ar1, ar2, ar3);
        const float cur_nv = select_f4(act, nv0, nv1, nv2, nv3);
        const float cur_gae = select_f4(act, gae0, gae1, gae2, gae3);
        float new_trace = 0.0F;
        if (use_qb) {
            // Fan & Farina (arXiv:2605.19235) Q-Boosting:
            //   delta^+_t = r_t + gamma * V_exp(w_{t+1}) - Q_priv(w_t, A_t)
            //   trace_t   = delta^+_t + gamma * lambda * trace_{t+1}
            //   adv_t     = (Q_priv(w_t, A_t) - V_exp(w_t)) + trace_t
            //   ret_t     = Q_priv(w_t, A_t) + trace_t   (= adv_t + V_exp(w_t))
            // Eliminates future hero action-sampling variance from the GAE trace!
            const float qt = v.q_chosen_tb[idx];
            const float delta_plus = cur_ar + cfg.gamma * cur_nv - qt;
            new_trace = delta_plus + cfg.gamma * cfg.gae_lambda * cur_gae;
            v.adv_out_tb[idx] = (qt - vt) + new_trace;
            v.ret_out_tb[idx] = qt + new_trace;
        } else {
            const float delta = cur_ar + cfg.gamma * cur_nv - vt;
            new_trace = delta + cfg.gamma * cfg.gae_lambda * cur_gae;
            v.adv_out_tb[idx] = new_trace;
            v.ret_out_tb[idx] = new_trace + vt;
        }

        if (act == 0) {
            gae0 = new_trace;
            ar0 = 0.0F;
            nv0 = vt;
        } else if (act == 1) {
            gae1 = new_trace;
            ar1 = 0.0F;
            nv1 = vt;
        } else if (act == 2) {
            gae2 = new_trace;
            ar2 = 0.0F;
            nv2 = vt;
        } else {
            gae3 = new_trace;
            ar3 = 0.0F;
            nv3 = vt;
        }

        // VR-1C Full 4-Seat All-Ply Q-Boosting (Fan & Farina arXiv:2605.19235):
        // Subtract exact zero-mean opponent action-sampling CV (Q^(p)(w_t, A_t) - V_exp^(p)(w_t))
        // for the 3 non-acting seats p != act, canceling opponent action variance between hero
        // turns with provably zero bias (E_{A_t ~ pi_beh}[Q^(p) - V_exp^(p) | w_t] == 0)!
        if (use_qb4) {
            const float* ve4 = v.v_exp4_rel_tb + idx * 4U;
            const float* qc4 = v.q_chosen4_rel_tb + idx * 4U;
            const float d1 = qc4[1] - ve4[1];
            const float d2 = qc4[2] - ve4[2];
            const float d3 = qc4[3] - ve4[3];
            if (act == 0) {
                ar1 -= d1;
                ar2 -= d2;
                ar3 -= d3;
            } else if (act == 1) {
                ar2 -= d1;
                ar3 -= d2;
                ar0 -= d3;
            } else if (act == 2) {
                ar3 -= d1;
                ar0 -= d2;
                ar1 -= d3;
            } else {
                ar0 -= d1;
                ar1 -= d2;
                ar2 -= d3;
            }
        }

        if (v.rank4_soft_out_tb != nullptr) {
            float* dst = v.rank4_soft_out_tb + idx * 16U;
#pragma unroll
            for (int rel = 0; rel < 4; ++rel) {
                const float4 rp = select_rp((act + rel) & 3);
                dst[rel * 4 + 0] = rp.x;
                dst[rel * 4 + 1] = rp.y;
                dst[rel * 4 + 2] = rp.z;
                dst[rel * 4 + 3] = rp.w;
            }
        }
        // Keep rp0..rp3 strictly equal to terminal one-hot or post-horizon privq_ema bootstrap
        // (never overwrite with stale in-rollout v_rk4_act[t_last] across earlier kyokus!).
        if (v.hlgauss_pts_out_tb != nullptr) {
            v.hlgauss_pts_out_tb[idx] = select_f4(act, kp0, kp1, kp2, kp3);
        }
        if (v.hlgauss_mask_out_tb != nullptr) {
            v.hlgauss_mask_out_tb[idx] =
                (((kres_mask >> static_cast<U32>(act)) & 1U) != 0U) ? 1.0F : 0.0F;
        }
    }
}

// Strictly public-information criticality score: H(pi_old(. | o_t)) from public old_logp.
// Never conditions on hidden world w_true, preserving unbiasedness of E_{w | o_t}[RevKL].
__global__ void __launch_bounds__(256, 4) v72_public_entropy_stats_kernel(
    int games,
    RlPublicCritStatsViews v
) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    float ent = 0.0F;
    float valid = 0.0F;
    if (g < games) {
        const int lc = static_cast<int>(v.legal_count[g]);
        const bool is_h = (v.hero_mask == nullptr || v.hero_mask[g] != 0U);
        if (is_h && lc >= 2) {
            const U32 off = v.offsets[g];
            float h = 0.0F;
            for (int k = 0; k < lc; ++k) {
                const float lp = v.old_logp[off + static_cast<U32>(k)];
                h -= expf(lp) * lp;
            }
            ent = fmaxf(0.0F, h);
            valid = 1.0F;
        }
        v.crit_out[g] = ent;
    }
    float s1 = ent * valid;
    float s2 = ent * ent * valid;
    float cn = valid;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        s1 += __shfl_down_sync(kFullMask, s1, d);
        s2 += __shfl_down_sync(kFullMask, s2, d);
        cn += __shfl_down_sync(kFullMask, cn, d);
    }
    if ((threadIdx.x & 31U) == 0U && cn > 0.0F) {
        atomicAdd(v.stats3_out + 0, s1);
        atomicAdd(v.stats3_out + 1, s2);
        atomicAdd(v.stats3_out + 2, cn);
    }
}

// Information-Respecting Privileged Reverse-KL Stage-2B Gradient:
//   L_rev(s; w) = KL(s || p_w), where log p_w(a) = log pi_old(a) + Q_priv(w, a) / T - log Z_w.
// Because T * E_w[KL(s || p_w)] = T * KL(s || p_*) + (E_w[F(Q_w)] - F(E_w Q_w)),
// and log Z_w cancels identically in the softmax VJP:
//   d L_rev / d z_i = p_cur_i * ((log p_cur_i - l_w_i) - sum_j p_cur_j * (log p_cur_j - l_w_j))
// minimizing over unbiased single-world trajectories converges to exact belief-pooled p_*!
__global__ void __launch_bounds__(256, 4) v72_stage2b_revkl_bwd_kernel(
    RlStage2BRevKlConfig cfg,
    RlStage2BRevKlViews v
) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= cfg.games) {
        return;
    }
    const int lc = static_cast<int>(v.legal_count[g]);
    if (lc < 2 || (v.hero_mask != nullptr && v.hero_mask[g] == 0U)) {
        return;
    }
    if (v.crit != nullptr && v.stats3 != nullptr) {
        const float cnt = v.stats3[2];
        if (cnt < 0.5F) {
            return;
        }
        const float mean = v.stats3[0] / cnt;
        const float var = fmaxf(0.0F, (v.stats3[1] / cnt) - mean * mean);
        const float std_v = sqrtf(var);
        const bool selected = (std_v > 1.0e-6F)
            ? (v.crit[g] >= mean + cfg.z_cut * std_v)
            : ((g % ((cfg.fallback_stride > 0) ? cfg.fallback_stride : 1)) == 0);
        if (!selected) {
            return;
        }
    }
    const U32 off = v.offsets[g];
    float mx_p = v.logits[off];
    for (int k = 1; k < lc; ++k) {
        mx_p = fmaxf(mx_p, v.logits[off + static_cast<U32>(k)]);
    }
    float sp = 0.0F;
    for (int k = 0; k < lc; ++k) {
        sp += expf(v.logits[off + static_cast<U32>(k)] - mx_p);
    }
    const float inv_sp = 1.0F / fmaxf(sp, 1.0e-30F);
    const float lz_p = mx_p + logf(fmaxf(sp, 1.0e-30F));

    float mean_diff = 0.0F;
    for (int k = 0; k < lc; ++k) {
        const U32 i = off + static_cast<U32>(k);
        const float lp = v.logits[i] - lz_p;
        const float p_cur = expf(v.logits[i] - mx_p) * inv_sp;
        const float lw = v.old_logp[i] + v.q_priv[i] * cfg.inv_tau;
        mean_diff += p_cur * (lp - lw);
    }
    for (int k = 0; k < lc; ++k) {
        const U32 i = off + static_cast<U32>(k);
        const float lp = v.logits[i] - lz_p;
        const float p_cur = expf(v.logits[i] - mx_p) * inv_sp;
        const float lw = v.old_logp[i] + v.q_priv[i] * cfg.inv_tau;
        v.d_logits_io[i] += cfg.weight_scale * p_cur * ((lp - lw) - mean_diff);
    }
    if (v.sd_count_out != nullptr) {
        atomicAdd(v.sd_count_out, 1U);
    }
}

// Doubly-Robust 1-Alternative Sparse Counterfactual Contrast Correction (Frontier Theorem F2).
// Exact unbiased softmax gradient correction (STACK: 0, 1 warp per forked decision):
//   delta_dlogits_k = -grad_scale * pi_k * (1_{k=b} - pi_b) * ((G_b - G_a) - (C_b - C_a)) / (rho * q_b)
__global__ void __launch_bounds__(kThreads, 6) v72_sparse_contrast_bwd_kernel(
    RlSparseContrastConfig cfg,
    RlSparseContrastViews v
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int fi = static_cast<int>(blockIdx.x) * kWarpsPerBlk + warp;
    if (fi >= cfg.num_forks) {
        return;
    }
    if (v.fork_valid != nullptr && v.fork_valid[fi] == 0U) {
        return;
    }
    int g = cfg.src_offset + fi;
    if (v.fork_src_lane != nullptr && v.fork_src_t != nullptr) {
        const int ft = v.fork_src_t[fi];
        const int sl = v.fork_src_lane[fi];
        if (sl < 0) {
            return;
        }
        if (ft == cfg.cur_t0) {
            g = sl;
        } else if (cfg.cur_t1 >= 0 && ft == cfg.cur_t1) {
            g = cfg.games + sl;
        } else {
            return;
        }
    }
    const U32 off = v.offsets[g];
    const int lc = static_cast<int>(v.legal_count[g]);
    const int alt_k = static_cast<int>(v.fork_alt_idx[fi]);
    const float qb = v.fork_alt_qprob[fi];
    if (lc < 2 || alt_k < 0 || alt_k >= lc || qb <= 1.0e-7F) {
        return;
    }

    float mx = -FLT_MAX;
    for (int a = lane; a < lc; a += kWarp) {
        mx = fmaxf(mx, v.logits[off + static_cast<U32>(a)]);
    }
    mx = warp_max(mx);
    float se = 0.0F;
    for (int a = lane; a < lc; a += kWarp) {
        se += expf(v.logits[off + static_cast<U32>(a)] - mx);
    }
    const float inv_se = 1.0F / fmaxf(warp_sum(se), 1.0e-30F);
    const float pi_b = expf(v.logits[off + static_cast<U32>(alt_k)] - mx) * inv_se;

    float r_b = ((v.fork_g_b[fi] - v.fork_g_a[fi]) - (v.fork_c_b[fi] - v.fork_c_a[fi])) *
        (cfg.inv_fork_prob / qb);
    if (cfg.clip_residual > 0.0F) {
        r_b = fminf(cfg.clip_residual, fmaxf(-cfg.clip_residual, r_b));
    }

    for (int a = lane; a < lc; a += kWarp) {
        const U32 idx = off + static_cast<U32>(a);
        const float pi_k = expf(v.logits[idx] - mx) * inv_se;
        const float ind = (a == alt_k) ? 1.0F : 0.0F;
        v.d_logits_io[idx] += -cfg.grad_scale * pi_k * (ind - pi_b) * r_b;
    }
}

void ck_launch(cudaError_t err, const char* tag) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(tag) + ": " + cudaGetErrorString(err));
    }
}

}  // namespace

void launch_v72_logsoftmax_sample(
    const RlSampleV72Config& cfg,
    const RlSampleV72Views& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0) {
        return;
    }
    const unsigned int blks =
        static_cast<unsigned int>((cfg.batch + kWarpsPerBlk - 1) / kWarpsPerBlk);
    v72_logsoftmax_sample_kernel<<<blks, kThreads, 0U, stream>>>(cfg, v);
    ck_launch(cudaGetLastError(), "v72_logsoftmax_sample");
}

void launch_v72_rl_reg_loss_bwd(
    const RlRegV72Config& cfg,
    const RlRegV72Views& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0) {
        return;
    }
    const unsigned int blks =
        static_cast<unsigned int>((cfg.batch + kWarpsPerBlk - 1) / kWarpsPerBlk);
    v72_rl_reg_loss_bwd_kernel<<<blks, kThreads, 0U, stream>>>(cfg, v);
    ck_launch(cudaGetLastError(), "v72_rl_reg_loss_bwd");
}

void launch_v72_rl_cautious_adamw_anchor(
    const RlAdamWAnchorConfig& cfg,
    const RlAdamWAnchorViews& v,
    cudaStream_t stream
) {
    if (cfg.numel == 0U) {
        return;
    }
    const Sz n4 = (cfg.numel + 3U) / 4U;
    const unsigned int blks = static_cast<unsigned int>((n4 + 255U) / 256U);
    v72_rl_cautious_adamw_anchor_kernel<<<blks, 256U, 0U, stream>>>(cfg, v);
    ck_launch(cudaGetLastError(), "v72_rl_cautious_adamw_anchor");
}

void launch_v72_compute_v_exp(int batch, const RlExpectedValViews& v, cudaStream_t stream) {
    if (batch <= 0) {
        return;
    }
    const unsigned int blks = static_cast<unsigned int>((batch + kWarpsPerBlk - 1) / kWarpsPerBlk);
    v72_compute_v_exp_kernel<<<blks, kThreads, 0U, stream>>>(batch, v);
    ck_launch(cudaGetLastError(), "v72_compute_v_exp");
}

void launch_v72_compute_boot_v_exp4(const RlBootVExpArgs& a, cudaStream_t stream) {
    if (a.games <= 0) {
        return;
    }
    const unsigned int blks =
        static_cast<unsigned int>((a.games + kWarpsPerBlk - 1) / kWarpsPerBlk);
    v72_compute_boot_v_exp4_kernel<<<blks, kThreads, 0U, stream>>>(a);
    ck_launch(cudaGetLastError(), "v72_compute_boot_v_exp4");
}

void launch_v72_gae_expected_sarsa(
    const RlGaeV72Config& cfg,
    const RlGaeV72Views& v,
    cudaStream_t stream
) {
    if (cfg.games <= 0 || cfg.horizon <= 0) {
        return;
    }
    const unsigned int blks = static_cast<unsigned int>((cfg.games + 255) / 256);
    v72_gae_expected_sarsa_kernel<<<blks, 256U, 0U, stream>>>(cfg, v);
    ck_launch(cudaGetLastError(), "v72_gae_expected_sarsa");
}

void launch_v72_scatter_chosen_q_targets(
    int batch,
    const RlScatterChosenQViews& v,
    cudaStream_t stream
) {
    if (batch <= 0) {
        return;
    }
    const unsigned int blks = static_cast<unsigned int>((batch + 255) / 256);
    v72_scatter_chosen_q_targets_kernel<<<blks, 256U, 0U, stream>>>(batch, v);
    ck_launch(cudaGetLastError(), "v72_scatter_chosen_q_targets");
}

void launch_v72_extract_boot_rank4_probs(
    int games,
    const float* rank4_logits_rel,
    const std::uint8_t* cur_player_b,
    float* boot_rank4_abs_out,
    cudaStream_t stream
) {
    if (games <= 0) {
        return;
    }
    const unsigned int blks = static_cast<unsigned int>((games + 255) / 256);
    v72_extract_boot_rank4_probs_kernel<<<blks, 256U, 0U, stream>>>(
        games,
        rank4_logits_rel,
        cur_player_b,
        boot_rank4_abs_out
    );
    ck_launch(cudaGetLastError(), "v72_extract_boot_rank4_probs");
}

void launch_v72_extract_act_rank4_probs(
    int games,
    const float* rank4_logits_rel,
    float* act_rank4_out,
    cudaStream_t stream
) {
    if (games <= 0) {
        return;
    }
    const unsigned int blks = static_cast<unsigned int>((games + 255) / 256);
    v72_extract_act_rank4_probs_kernel<<<blks, 256U, 0U, stream>>>(
        games,
        rank4_logits_rel,
        act_rank4_out
    );
    ck_launch(cudaGetLastError(), "v72_extract_act_rank4_probs");
}

void launch_v72_gae_4seat_semimdp(
    const RlSeatGaeV72Config& cfg,
    const RlSeatGaeV72Views& v,
    cudaStream_t stream
) {
    if (cfg.games <= 0 || cfg.horizon <= 0) {
        return;
    }
    const unsigned int blks = static_cast<unsigned int>((cfg.games + 127) / 128);
    v72_gae_4seat_semimdp_kernel<<<blks, 128U, 0U, stream>>>(cfg, v);
    ck_launch(cudaGetLastError(), "v72_gae_4seat_semimdp");
}

void launch_v72_public_entropy_stats(
    int games,
    const RlPublicCritStatsViews& v,
    cudaStream_t stream
) {
    if (games <= 0) {
        return;
    }
    const unsigned int blks = static_cast<unsigned int>((games + 255) / 256);
    v72_public_entropy_stats_kernel<<<blks, 256U, 0U, stream>>>(games, v);
    ck_launch(cudaGetLastError(), "v72_public_entropy_stats");
}

void launch_v72_stage2b_revkl_bwd(
    const RlStage2BRevKlConfig& cfg,
    const RlStage2BRevKlViews& v,
    cudaStream_t stream
) {
    if (cfg.games <= 0) {
        return;
    }
    const unsigned int blks = static_cast<unsigned int>((cfg.games + 255) / 256);
    v72_stage2b_revkl_bwd_kernel<<<blks, 256U, 0U, stream>>>(cfg, v);
    ck_launch(cudaGetLastError(), "v72_stage2b_revkl_bwd");
}

void launch_v72_sparse_contrast_bwd(
    const RlSparseContrastConfig& cfg,
    const RlSparseContrastViews& v,
    cudaStream_t stream
) {
    if (cfg.num_forks <= 0) {
        return;
    }
    const unsigned int blks =
        static_cast<unsigned int>((cfg.num_forks + kWarpsPerBlk - 1) / kWarpsPerBlk);
    v72_sparse_contrast_bwd_kernel<<<blks, kThreads, 0U, stream>>>(cfg, v);
    ck_launch(cudaGetLastError(), "v72_sparse_contrast_bwd");
}

namespace {

__device__ __forceinline__ int fork_seat_rank_of(
    const mahcu::LaneRolloutMeta& m,
    int target_seat
) noexcept {
    const int s_t = m.scores[target_seat];
    const int w_t = static_cast<int>(m.init_wind[target_seat]);
    int rk = 0;
    for (int p = 0; p < 4; ++p) {
        if (p == target_seat) {
            continue;
        }
        if (m.scores[p] > s_t || (m.scores[p] == s_t && static_cast<int>(m.init_wind[p]) < w_t)) {
            ++rk;
        }
    }
    return rk;
}

// Single-CTA without-replacement selector for rollout-wide counterfactual forks (STACK: 0):
//   - Pass 1 (slots [slot_base .. slot_base + n_unif - 1]): exact Philox SRS over all eligible
//     lanes (done == 0 && lc >= 2) for unbiased calibration measurements.
//   - Pass 2 (slots [slot_base + n_unif .. slot_base + n_unif + n_strat - 1]): exact
//     Efraimidis-Spirakis weighted sampling without replacement prioritizing riichi/dama,
//     marginal calls, push/fold vs opponent riichi or multi-meld threats, and Oorasu/tight-score
//     placement-changing spots.
__global__ void __launch_bounds__(256, 1) v72_fork_select_wave_kernel(RlForkSelectWaveArgs a) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_min_v[8];
    __shared__ int s_min_g[8];

    auto pick_min = [&](int out_slot, std::uint8_t is_unif) {
        float bv = 1.0e30F;
        int bg = -1;
        for (int g = tid; g < a.games; g += 256) {
            const float kv = a.scratch_keys_b[g];
            if (kv < bv || (kv == bv && (bg < 0 || g < bg))) {
                bv = kv;
                bg = g;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFU, bv, off);
            const int og = __shfl_down_sync(0xFFFFFFFFU, bg, off);
            if (ov < bv || (ov == bv && og >= 0 && (bg < 0 || og < bg))) {
                bv = ov;
                bg = og;
            }
        }
        if (lane == 0) {
            s_min_v[warp] = bv;
            s_min_g[warp] = bg;
        }
        __syncthreads();
        if (tid == 0) {
            float gv = 1.0e30F;
            int gg = -1;
            for (int w = 0; w < 8; ++w) {
                if (s_min_v[w] < gv ||
                    (s_min_v[w] == gv && s_min_g[w] >= 0 && (gg < 0 || s_min_g[w] < gg))) {
                    gv = s_min_v[w];
                    gg = s_min_g[w];
                }
            }
            const bool ok = (gv < 1.0e29F && gg >= 0);
            a.fork_src_lane[out_slot] = ok ? gg : -1;
            a.fork_src_t[out_slot] = a.cur_t;
            a.fork_is_unif[out_slot] = is_unif;
            if (ok) {
                a.scratch_keys_b[gg] = 1.0e30F;
            }
        }
        __syncthreads();
    };

    for (int g = tid; g < a.games; g += 256) {
        const bool elig = (a.meta_pre[g].done == 0U && a.lc[g] >= 2U);
        a.scratch_keys_b[g] = elig
            ? philox_uniform_open(0U, static_cast<U32>(g), a.rng_step, a.rng_stream_id, a.rng_seed)
            : 1.0e30F;
    }
    __syncthreads();
    for (int i = 0; i < a.n_unif; ++i) {
        pick_min(a.slot_base + i, 1U);
    }

    if (a.n_strat > 0) {
        for (int g = tid; g < a.games; g += 256) {
            if (a.scratch_keys_b[g] >= 1.0e29F) {
                continue;
            }
            const mahcu::LaneRolloutMeta& mp = a.meta_pre[g];
            const int hero = static_cast<int>(mp.current_player) & 3;
            const std::uint8_t cw = (a.cat_win != nullptr) ? a.cat_win[g] : 0U;
            const int cat = static_cast<int>(cw & 3U);
            const bool win_legal = (cw & 0x80U) != 0U;
            float w = 1.0F;
            if (!win_legal) {
                if (cat == 1) {
                    w += 7.0F;  // Riichi vs dama
                } else if (cat == 2) {
                    w += 5.0F;  // Marginal chi/pon/kan call vs pass
                }
                const std::uint8_t opp_m =
                    static_cast<std::uint8_t>(0xFU & ~(1U << static_cast<unsigned>(hero)));
                const bool opp_riichi = (mp.riichi_mask & opp_m) != 0U;
                const bool opp_open2 = ((mp.open_meld_mask >> 4U) & opp_m) != 0U;
                if (opp_riichi || opp_open2) {
                    w += 5.0F;  // Push vs fold against riichi or multi-meld open threat
                }
                if (mp.round >= 6) {
                    w += 5.0F;  // South-3 / South-4 Oorasu placement-deciding hands
                } else if (mp.round >= 4) {
                    const std::int32_t hs = mp.scores[hero];
                    std::int32_t min_gap = 100000;
                    for (int p = 0; p < 4; ++p) {
                        if (p != hero) {
                            const std::int32_t gap =
                                (hs >= mp.scores[p]) ? (hs - mp.scores[p]) : (mp.scores[p] - hs);
                            if (gap < min_gap) {
                                min_gap = gap;
                            }
                        }
                    }
                    if (min_gap <= 40) {
                        w += 3.0F;  // Tight South placement battle (<= 4,000 pts)
                    }
                }
            }
            const float u = philox_uniform_open(
                1U,
                static_cast<U32>(g),
                a.rng_step,
                a.rng_stream_id,
                a.rng_seed
            );
            a.scratch_keys_b[g] = -logf(fmaxf(u, 1.0e-7F)) / w;
        }
        __syncthreads();
        for (int i = 0; i < a.n_strat; ++i) {
            pick_min(a.slot_base + a.n_unif + i, 0U);
        }
    }
}

__global__ void __launch_bounds__(64, 4) v72_fork_sample_alt_kernel(RlForkSampleAltArgs a) {
    const int fi = static_cast<int>(blockIdx.x) * 64 + static_cast<int>(threadIdx.x);
    if (fi >= a.num_forks) {
        return;
    }
    const bool indexed = (a.fork_src_lane != nullptr && a.fork_src_t != nullptr);
    const int g = indexed ? a.fork_src_lane[fi] : (a.src_offset + fi);
    const int ft = indexed ? a.fork_src_t[fi] : 0;
    a.fork_done_2f[fi] = 0U;
    a.fork_done_2f[a.num_forks + fi] = 0U;
    a.fork_acc_r_2f[fi] = 0.0F;
    a.fork_acc_r_2f[a.num_forks + fi] = 0.0F;
    a.fork_steps_2f[fi] = 0U;
    a.fork_steps_2f[a.num_forks + fi] = 0U;
    if (g < 0 || (indexed && (g >= a.games || ft < 0))) {
        a.fork_valid[fi] = 0U;
        a.fork_alt_idx[fi] = 0U;
        a.fork_alt_qprob[fi] = 1.0F;
        a.fork_root_seat[fi] = 0U;
        a.fork_c_a[fi] = 0.0F;
        a.fork_c_b[fi] = 0.0F;
        a.fork_actions_2f[fi] = 0;
        a.fork_actions_2f[a.num_forks + fi] = 0;
        a.fork_done_2f[fi] = 1U;
        a.fork_done_2f[a.num_forks + fi] = 1U;
        return;
    }
    const Sz tb = indexed ? (static_cast<Sz>(ft) * static_cast<Sz>(a.games) + static_cast<Sz>(g))
                          : static_cast<Sz>(g);
    const Sz cand_base = indexed ? (static_cast<Sz>(ft) * static_cast<Sz>(a.cap_cands)) : 0U;
    const bool is_done = (a.valid_tb != nullptr)
        ? (a.valid_tb[tb] == 0U)
        : (a.meta_pre != nullptr ? (a.meta_pre[g].done != 0U) : false);
    const std::uint8_t seat = (a.actor_seat_tb != nullptr)
        ? static_cast<std::uint8_t>(a.actor_seat_tb[tb] & 3U)
        : static_cast<std::uint8_t>((a.meta_pre != nullptr ? a.meta_pre[g].current_player : 0) & 3);
    const int lc = static_cast<int>(a.lc[tb]);
    const U32 off = a.offsets[tb];
    const int ch = static_cast<int>(a.chosen_idx[tb]);
    a.fork_root_seat[fi] = seat;

    const Sz c_off = cand_base + static_cast<Sz>(off);
    const std::int32_t act_a = (lc > 0 && ch >= 0 && ch < lc)
        ? static_cast<std::int32_t>(
              static_cast<std::uint8_t>(a.desc_compact[(c_off + static_cast<Sz>(ch)) * 16U])
          )
        : 0;
    a.fork_actions_2f[fi] = act_a;
    if (is_done || lc < 2 || ch < 0 || ch >= lc) {
        a.fork_valid[fi] = 0U;
        a.fork_alt_idx[fi] = static_cast<std::uint8_t>(ch >= 0 ? ch : 0);
        a.fork_alt_qprob[fi] = 1.0F;
        a.fork_c_a[fi] = 0.0F;
        a.fork_c_b[fi] = 0.0F;
        a.fork_actions_2f[a.num_forks + fi] = act_a;
        a.fork_done_2f[fi] = 1U;
        a.fork_done_2f[a.num_forks + fi] = 1U;
        return;
    }

    float mx = -1.0e30F;
    for (int k = 0; k < lc; ++k) {
        if (k == ch) {
            continue;
        }
        const Sz idx = c_off + static_cast<Sz>(k);
        const float sc = a.old_logp[idx] + 2.0F * a.q_priv[idx];
        mx = fmaxf(mx, sc);
    }
    float se = 0.0F;
    for (int k = 0; k < lc; ++k) {
        if (k == ch) {
            continue;
        }
        const Sz idx = c_off + static_cast<Sz>(k);
        se += expf((a.old_logp[idx] + 2.0F * a.q_priv[idx]) - mx);
    }
    const float inv_se = 1.0F / fmaxf(se, 1.0e-30F);
    const float unif = 1.0F / static_cast<float>(lc - 1);
    const float u =
        philox_uniform_open(0U, static_cast<U32>(fi), a.rng_step, a.rng_stream_id, a.rng_seed);

    // 50% policy+critic proposal + 50% uniform exploration so undervalued actions both networks
    // currently misrank receive substantial counterfactual coverage (exact importance weight qk).
    float cdf = 0.0F;
    int picked = (ch == 0) ? 1 : 0;
    float picked_q = unif;
    for (int k = 0; k < lc; ++k) {
        if (k == ch) {
            continue;
        }
        const Sz idx = c_off + static_cast<Sz>(k);
        const float p_soft = expf((a.old_logp[idx] + 2.0F * a.q_priv[idx]) - mx) * inv_se;
        const float qk = 0.50F * p_soft + 0.50F * unif;
        cdf += qk;
        picked = k;
        picked_q = qk;
        if (u <= cdf) {
            break;
        }
    }

    a.fork_valid[fi] = 1U;
    a.fork_alt_idx[fi] = static_cast<std::uint8_t>(picked);
    a.fork_alt_qprob[fi] = fmaxf(picked_q, 1.0e-6F);
    a.fork_c_a[fi] = a.q_priv[c_off + static_cast<Sz>(ch)];
    a.fork_c_b[fi] = a.q_priv[c_off + static_cast<Sz>(picked)];
    a.fork_actions_2f[a.num_forks + fi] = static_cast<std::int32_t>(
        static_cast<std::uint8_t>(a.desc_compact[(c_off + static_cast<Sz>(picked)) * 16U])
    );
}

__global__ void __launch_bounds__(64, 4) v72_fork_step_accum_kernel(RlForkStepAccumArgs a) {
    const int lane = static_cast<int>(blockIdx.x) * 64 + static_cast<int>(threadIdx.x);
    if (lane >= 2 * a.num_forks || a.done_2f[lane] != 0U) {
        return;
    }
    const int fi = (lane < a.num_forks) ? lane : (lane - a.num_forks);
    const int seat = static_cast<int>(a.root_seat_f[fi]) & 3;
    const mahcu::LaneRolloutMeta& mp = a.pre[lane];
    const mahcu::LaneRolloutMeta& mn = a.post[lane];
    const V72PayoffVec pv = v72_payoff_vec(a.utility_mode, a.uma_lambda);

    if (mp.done != 0U) {
        a.done_2f[lane] = 1U;
        return;
    }
    a.steps_2f[lane] = static_cast<std::uint8_t>(a.steps_2f[lane] + 1U);
    if (mn.done != 0U) {
        const int rk = fork_seat_rank_of(mn, seat);
        a.acc_r_2f[lane] += a.gamma_pow * pv.u[rk];
        float* dst = a.term_rk4_2f + static_cast<Sz>(lane) * 4U;
        dst[0] = (rk == 0) ? 1.0F : 0.0F;
        dst[1] = (rk == 1) ? 1.0F : 0.0F;
        dst[2] = (rk == 2) ? 1.0F : 0.0F;
        dst[3] = (rk == 3) ? 1.0F : 0.0F;
        a.done_2f[lane] = 1U;
    } else if (a.score_shaping_weight != 0.0F) {
        const float ds_pts =
            static_cast<float>(mn.scores[seat] - mp.scores[seat]) * kV72ScoreUnitPts;
        a.acc_r_2f[lane] += a.gamma_pow * ds_pts * (1.0F / 25000.0F) * a.score_shaping_weight;
    }
}

__global__ void __launch_bounds__(64, 4) v72_fork_finalize_returns_kernel(RlForkFinalizeArgs a) {
    const int fi = static_cast<int>(blockIdx.x) * 64 + static_cast<int>(threadIdx.x);
    if (fi >= a.num_forks) {
        return;
    }
    const int seat = static_cast<int>(a.root_seat_f[fi]) & 3;
    const V72PayoffVec pv = v72_payoff_vec(a.utility_mode, a.uma_lambda);

    auto eval_branch = [&](int lane, float& g_out, float* rk4_out) {
        if (a.done_2f[lane] != 0U) {
            g_out = a.acc_r_2f[lane];
            const float* src = a.term_rk4_2f + static_cast<Sz>(lane) * 4U;
            rk4_out[0] = src[0];
            rk4_out[1] = src[1];
            rk4_out[2] = src[2];
            rk4_out[3] = src[3];
        } else {
            const float* bp =
                a.boot_rk4_abs_2f + (static_cast<Sz>(lane) * 4U + static_cast<Sz>(seat)) * 4U;
            const float v_boot =
                bp[0] * pv.u[0] + bp[1] * pv.u[1] + bp[2] * pv.u[2] + bp[3] * pv.u[3];
            const float disc = powf(a.gamma, static_cast<float>(a.steps_2f[lane]));
            g_out = a.acc_r_2f[lane] + disc * v_boot;
            rk4_out[0] = bp[0];
            rk4_out[1] = bp[1];
            rk4_out[2] = bp[2];
            rk4_out[3] = bp[3];
        }
    };
    eval_branch(fi, a.g_a_out[fi], a.rk4_a_out + static_cast<Sz>(fi) * 4U);
    eval_branch(a.num_forks + fi, a.g_b_out[fi], a.rk4_b_out + static_cast<Sz>(fi) * 4U);
}

__global__ void __launch_bounds__(64, 4) v72_fork_scatter_critic_pair_kernel(
    RlForkScatterCriticArgs a
) {
    const int fi = static_cast<int>(blockIdx.x) * 64 + static_cast<int>(threadIdx.x);
    if (fi >= a.num_forks || a.fork_valid[fi] == 0U) {
        return;
    }
    int g = a.src_offset + fi;
    if (a.fork_src_lane != nullptr && a.fork_src_t != nullptr) {
        const int ft = a.fork_src_t[fi];
        const int sl = a.fork_src_lane[fi];
        if (sl < 0) {
            return;
        }
        if (ft == a.cur_t0) {
            g = sl;
        } else if (a.cur_t1 >= 0 && ft == a.cur_t1) {
            g = a.games + sl;
        } else {
            return;
        }
    }
    const int lc = static_cast<int>(a.lc[g]);
    const int ch = static_cast<int>(a.chosen_idx[g]);
    const int alt = static_cast<int>(a.fork_alt_idx[fi]);
    if (lc < 2 || ch < 0 || ch >= lc || alt < 0 || alt >= lc) {
        return;
    }
    const U32 ia = a.offsets[g] + static_cast<U32>(ch);
    const U32 ib = a.offsets[g] + static_cast<U32>(alt);
    a.q_tgt_io[ib] = a.fork_g_b[fi];
    a.q_mask_io[ib] = 1.0F;
    if (a.q_rk4_tgt_io != nullptr && a.q_rk4_mask_io != nullptr && a.fork_rk4_b != nullptr) {
        const float* src = a.fork_rk4_b + static_cast<Sz>(fi) * 4U;
        float* dst = a.q_rk4_tgt_io + static_cast<Sz>(ib) * 4U;
        dst[0] = src[0];
        dst[1] = src[1];
        dst[2] = src[2];
        dst[3] = src[3];
        a.q_rk4_mask_io[ib] = 1.0F;
    }
    if (a.q_pair_grad_io != nullptr && a.q_pred != nullptr && a.pair_weight > 0.0F) {
        const float pred_gap = a.q_pred[ib] - a.q_pred[ia];
        const float true_gap = a.fork_g_b[fi] - a.fork_g_a[fi];
        const float g_pair =
            (a.pair_weight / static_cast<float>(a.num_forks)) * (pred_gap - true_gap);
        a.q_pair_grad_io[ib] += g_pair;
        a.q_pair_grad_io[ia] -= g_pair;
    }
}

__device__ __forceinline__ float rl_payoff_at(V72PayoffVec pv, int rk) noexcept {
    if (rk <= 0) {
        return pv.u[0];
    }
    if (rk == 1) {
        return pv.u[1];
    }
    if (rk == 2) {
        return pv.u[2];
    }
    return pv.u[3];
}

__global__ void __launch_bounds__(256, 4) v72_regret_gauge_grad_kernel(RlRegretGaugeArgs a) {
    const int b = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (b >= a.batch) {
        return;
    }
    const U32 off = a.offsets[b];
    const int lc = static_cast<int>(a.lc[b]);
    if (lc <= 0) {
        return;
    }
    if (lc < 2 || a.gauge_weight <= 0.0F || a.old_logp == nullptr) {
        for (int k = 0; k < lc; ++k) {
            a.regret_grad_out[off + static_cast<U32>(k)] = 0.0F;
        }
        return;
    }
    float mean_d = 0.0F;
    for (int k = 0; k < lc; ++k) {
        const U32 idx = off + static_cast<U32>(k);
        mean_d += expf(a.old_logp[idx]) * a.regret_pred[idx];
    }
    const float sc = (a.gauge_weight / static_cast<float>(a.batch)) * mean_d;
    for (int k = 0; k < lc; ++k) {
        const U32 idx = off + static_cast<U32>(k);
        a.regret_grad_out[idx] = sc * expf(a.old_logp[idx]);
    }
}

__global__ void __launch_bounds__(64, 4) v72_fork_scatter_regret_pair_kernel(
    RlForkRegretPairArgs a
) {
    const int fi = static_cast<int>(blockIdx.x) * 64 + static_cast<int>(threadIdx.x);
    if (fi >= a.num_forks || a.fork_valid[fi] == 0U || a.regret_weight <= 0.0F) {
        return;
    }
    if (a.fork_src_lane == nullptr || a.fork_src_t == nullptr) {
        return;
    }
    const int ft = a.fork_src_t[fi];
    const int sl = a.fork_src_lane[fi];
    if (sl < 0) {
        return;
    }
    int g = -1;
    if (ft == a.cur_t0) {
        g = sl;
    } else if (a.cur_t1 >= 0 && ft == a.cur_t1) {
        g = a.games + sl;
    } else {
        return;
    }
    const int lc = static_cast<int>(a.lc[g]);
    const int ch = static_cast<int>(a.chosen_idx[g]);
    const int alt = static_cast<int>(a.fork_alt_idx[fi]);
    if (lc < 2 || ch < 0 || ch >= lc || alt < 0 || alt >= lc) {
        return;
    }
    const U32 ia = a.offsets[g] + static_cast<U32>(ch);
    const U32 ib = a.offsets[g] + static_cast<U32>(alt);
    const float pred_gap = a.regret_pred[ib] - a.regret_pred[ia];
    const float true_gap = a.fork_g_b[fi] - a.fork_g_a[fi];
    const float err = pred_gap - true_gap;
    const float delta = fmaxf(a.huber_delta, 1.0e-3F);
    const float h_grad = (fabsf(err) <= delta) ? err : ((err > 0.0F) ? delta : -delta);
    const float g_reg = (a.regret_weight / fmaxf(1.0F, static_cast<float>(a.num_forks))) * h_grad;
    atomicAdd(&a.regret_grad_io[ib], g_reg);
    atomicAdd(&a.regret_grad_io[ia], -g_reg);
    if (a.metrics2_io != nullptr) {
        atomicAdd(&a.metrics2_io[0], err * err);
        atomicAdd(&a.metrics2_io[1], 1.0F);
    }
}

__global__ void __launch_bounds__(64, 4) v72_fork_extract_regret_kernel(RlForkExtractRegretArgs a) {
    const int fi = static_cast<int>(blockIdx.x) * 64 + static_cast<int>(threadIdx.x);
    if (fi >= a.num_forks) {
        return;
    }
    if (a.fork_valid[fi] == 0U || a.fork_src_lane == nullptr || a.fork_src_t == nullptr) {
        a.fork_d_a_out[fi] = 0.0F;
        a.fork_d_b_out[fi] = 0.0F;
        return;
    }
    const int g = a.fork_src_lane[fi];
    const int ft = a.fork_src_t[fi];
    if (g < 0 || g >= a.games || ft < 0) {
        a.fork_d_a_out[fi] = 0.0F;
        a.fork_d_b_out[fi] = 0.0F;
        return;
    }
    const Sz tb = static_cast<Sz>(ft) * static_cast<Sz>(a.games) + static_cast<Sz>(g);
    const int lc = static_cast<int>(a.lc[tb]);
    const int ch = static_cast<int>(a.chosen_idx[tb]);
    const int alt = static_cast<int>(a.fork_alt_idx[fi]);
    if (lc < 2 || ch < 0 || ch >= lc || alt < 0 || alt >= lc) {
        a.fork_d_a_out[fi] = 0.0F;
        a.fork_d_b_out[fi] = 0.0F;
        return;
    }
    const Sz c_off =
        static_cast<Sz>(ft) * static_cast<Sz>(a.cap_cands) + static_cast<Sz>(a.offsets[tb]);
    a.fork_d_a_out[fi] = a.regret_priv[c_off + static_cast<Sz>(ch)];
    a.fork_d_b_out[fi] = a.regret_priv[c_off + static_cast<Sz>(alt)];
}

__global__ void __launch_bounds__(256, 4) v72_blend_f32_kernel(RlBlendF32Args a) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i >= a.n) {
        return;
    }
    const float wb = a.weight_b;
    a.out[i] = (1.0F - wb) * a.a[i] + wb * a.b[i];
}

// 1 warp (32 lanes) per game lane g (4 warps/CTA, STACK: 0).
// Captures slot 0 via exact uniform reservoir (unbiased calibration) and slots 1..S-1 via
// Efraimidis-Spirakis priority reservoir (riichi/dama, calls, open/riichi threat, Oorasu,
// tight South battle, plus actor-critic top-action disagreement!).
__global__ void __launch_bounds__(128, 4) v72_tv_capture_step_kernel(RlTvCaptureArgs a) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = static_cast<int>(blockIdx.x) * 4 + warp;
    if (g >= a.games || a.slots_per_game <= 0) {
        return;
    }

    const bool heldout_lane = (a.games >= 8) ? ((g & 7) == 0) : (a.games >= 2 && g == 0);
    int slot_u = -1;
    int slot_p = -1;
    float p_key_new = 1.0e30F;
    std::uint8_t seat_v = 0U;
    int ch_v = 0;
    U32 off_v = 0U;

    if (lane == 0) {
        const mahcu::LaneRolloutMeta& mp = a.meta_pre_b[g];
        const int lc = static_cast<int>(a.lc_b[g]);
        const int ch = static_cast<int>(a.chosen_idx_b[g]);
        if (mp.done == 0U && lc >= 2 && ch >= 0 && ch < lc) {
            seat_v = static_cast<std::uint8_t>(mp.current_player & 3);
            ch_v = ch;
            off_v = a.offsets_b[g];

            // Slot 0: strictly uniform reservoir across all non-trivial decisions in this hanchan
            const U32 seen = a.lane_unif_seen[g] + 1U;
            a.lane_unif_seen[g] = seen;
            const float u0 = philox_uniform_open(
                0U,
                static_cast<U32>(g),
                a.rng_step,
                a.rng_stream_id,
                a.rng_seed
            );
            if (u0 * static_cast<float>(seen) < 1.0F) {
                slot_u = 0;
            }

            // Slots 1..S-1: strategic + actor-critic disagreement weighted reservoir (training
            // lanes ONLY; held-out calibration lanes only capture uniform slot 0 and never enter
            // TV training gradients).
            if (!heldout_lane && a.slots_per_game > 1) {
                const int hero = static_cast<int>(seat_v);
                const std::uint8_t cw = (a.cat_win_b != nullptr) ? a.cat_win_b[g] : 0U;
                const int cat = static_cast<int>(cw & 3U);
                const bool win_legal = (cw & 0x80U) != 0U;
                float w = 1.0F;
                if (!win_legal) {
                    if (cat == 1) {
                        w += 7.0F;
                    } else if (cat == 2) {
                        w += 5.0F;
                    }
                    const std::uint8_t opp_m =
                        static_cast<std::uint8_t>(0xFU & ~(1U << static_cast<unsigned>(hero)));
                    const bool opp_riichi = (mp.riichi_mask & opp_m) != 0U;
                    const bool opp_open2 = ((mp.open_meld_mask >> 4U) & opp_m) != 0U;
                    if (opp_riichi || opp_open2) {
                        w += 5.0F;
                    }
                    if (mp.round >= 6) {
                        w += 5.0F;
                    } else if (mp.round >= 4) {
                        const std::int32_t hs = mp.scores[hero];
                        std::int32_t min_gap = 100000;
                        for (int p = 0; p < 4; ++p) {
                            if (p != hero) {
                                const std::int32_t gap = (hs >= mp.scores[p]) ? (hs - mp.scores[p])
                                                                              : (mp.scores[p] - hs);
                                if (gap < min_gap) {
                                    min_gap = gap;
                                }
                            }
                        }
                        if (min_gap <= 40) {
                            w += 3.0F;
                        }
                    }
                    if (a.beh_logp_c != nullptr && a.q_priv_c != nullptr) {
                        int top_pi = 0;
                        int top_q = 0;
                        float best_pi = a.beh_logp_c[off_v];
                        float best_q = a.q_priv_c[off_v];
                        for (int k = 1; k < lc; ++k) {
                            const float lp = a.beh_logp_c[off_v + static_cast<U32>(k)];
                            const float qv = a.q_priv_c[off_v + static_cast<U32>(k)];
                            if (lp > best_pi) {
                                best_pi = lp;
                                top_pi = k;
                            }
                            if (qv > best_q) {
                                best_q = qv;
                                top_q = k;
                            }
                        }
                        if (top_pi != top_q) {
                            w += 4.0F;  // Actor-critic disagreement
                        }
                    }
                }
                const float u1 = philox_uniform_open(
                    1U,
                    static_cast<U32>(g),
                    a.rng_step,
                    a.rng_stream_id,
                    a.rng_seed
                );
                const float key = -logf(fmaxf(u1, 1.0e-7F)) / w;
                const Sz base_s = static_cast<Sz>(g) * static_cast<Sz>(a.slots_per_game);
                int worst_s = 1;
                float worst_k = a.pend_prio_key[base_s + 1U];
                for (int s = 2; s < a.slots_per_game; ++s) {
                    const float kv = a.pend_prio_key[base_s + static_cast<Sz>(s)];
                    if (kv > worst_k) {
                        worst_k = kv;
                        worst_s = s;
                    }
                }
                if (key < worst_k) {
                    slot_p = worst_s;
                    p_key_new = key;
                }
            }
        }
    }

    slot_u = __shfl_sync(0xFFFFFFFFU, slot_u, 0);
    slot_p = __shfl_sync(0xFFFFFFFFU, slot_p, 0);
    if (slot_u < 0 && slot_p < 0) {
        return;
    }
    const U32 off_b = __shfl_sync(0xFFFFFFFFU, off_v, 0);
    const int ch_b = __shfl_sync(0xFFFFFFFFU, ch_v, 0);

    const auto copy_to_slot = [&](int slot, std::uint8_t is_unif, float prio_key_val) {
        const Sz gs =
            static_cast<Sz>(g) * static_cast<Sz>(a.slots_per_game) + static_cast<Sz>(slot);
        // Copy tok_priv [39 * 104 = 4056 uint16 = 2028 uint32] coalesced across 32 lanes
        const U32* src_tp = reinterpret_cast<const U32*>(a.tok_priv_b + static_cast<Sz>(g) * 4056U);
        U32* dst_tp = reinterpret_cast<U32*>(a.pend_tok_priv + gs * 4056U);
        for (int idx = lane; idx < 2028; idx += 32) {
            dst_tp[idx] = src_tp[idx];
        }
        if (a.events_b != nullptr && a.pend_events != nullptr) {
            const U32* src_ev = a.events_b + static_cast<Sz>(g) * 72U;
            U32* dst_ev = a.pend_events + gs * 72U;
            for (int idx = lane; idx < 72; idx += 32) {
                dst_ev[idx] = src_ev[idx];
            }
        }
        if (lane < 16) {
            const Sz src_d = (static_cast<Sz>(off_b) + static_cast<Sz>(ch_b)) * 16U;
            a.pend_desc16[gs * 16U + static_cast<Sz>(lane)] =
                a.desc_compact_c[src_d + static_cast<Sz>(lane)];
        }
        if (lane == 0) {
            if (a.event_lens_b != nullptr && a.pend_event_lens != nullptr) {
                a.pend_event_lens[gs] = a.event_lens_b[g];
            }
            a.pend_seat[gs] = seat_v;
            a.pend_unif_flag[gs] = is_unif;
            a.pend_valid[gs] = 1U;
            a.pend_prio_key[gs] = prio_key_val;
        }
    };

    if (slot_u >= 0) {
        copy_to_slot(slot_u, heldout_lane ? 1U : 0U, 0.0F);
    }
    if (slot_p >= 0) {
        copy_to_slot(slot_p, 0U, p_key_new);
    }
}

// 1 warp (32 lanes) per game lane g (4 warps/CTA, STACK: 0).
// Exits in < 1 ns when meta_post[g].done == 0. On hanchan completion, stamps exact ground-truth
// 4-seat final ranks & hero placement utility onto every populated pending slot of lane g.
__global__ void __launch_bounds__(128, 4) v72_tv_commit_completed_kernel(RlTvCommitArgs a) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = static_cast<int>(blockIdx.x) * 4 + warp;
    if (g >= a.games || a.slots_per_game <= 0 || a.ring_cap <= 0) {
        return;
    }
    if (a.term_done_b[g] == 0U) {
        return;
    }
    const V72PayoffVec pv = v72_payoff_vec(a.utility_mode, a.uma_lambda);
    const std::uint8_t* rk_abs = a.term_rank4_abs_b + static_cast<Sz>(g) * 4U;
    int r0 = 0;
    int r1 = 0;
    int r2 = 0;
    int r3 = 0;
    if (lane == 0) {
        r0 = static_cast<int>(rk_abs[0]);
        r1 = static_cast<int>(rk_abs[1]);
        r2 = static_cast<int>(rk_abs[2]);
        r3 = static_cast<int>(rk_abs[3]);
    }
    const auto rank_of = [&](int p) noexcept -> int {
        return (p == 0) ? r0 : ((p == 1) ? r1 : ((p == 2) ? r2 : r3));
    };

    for (int s = 0; s < a.slots_per_game; ++s) {
        const Sz gs = static_cast<Sz>(g) * static_cast<Sz>(a.slots_per_game) + static_cast<Sz>(s);
        int dst_i = -1;
        if (lane == 0 && a.pend_valid[gs] != 0U) {
            const U32 cur = atomicAdd(a.ring_write_cursor, 1U);
            if (a.gen_verified_cnt != nullptr) {
                atomicAdd(a.gen_verified_cnt, 1U);
            }
            dst_i = static_cast<int>(cur % static_cast<U32>(a.ring_cap));
        }
        dst_i = __shfl_sync(0xFFFFFFFFU, dst_i, 0);
        if (dst_i < 0) {
            continue;
        }
        const Sz du = static_cast<Sz>(dst_i);
        const U32* src_tp = reinterpret_cast<const U32*>(a.pend_tok_priv + gs * 4056U);
        U32* dst_tp = reinterpret_cast<U32*>(a.ring_tok_priv + du * 4056U);
        for (int idx = lane; idx < 2028; idx += 32) {
            dst_tp[idx] = src_tp[idx];
        }
        if (a.pend_events != nullptr && a.ring_events != nullptr) {
            const U32* src_ev = a.pend_events + gs * 72U;
            U32* dst_ev = a.ring_events + du * 72U;
            for (int idx = lane; idx < 72; idx += 32) {
                dst_ev[idx] = src_ev[idx];
            }
        }
        if (lane < 16) {
            a.ring_desc16[du * 16U + static_cast<Sz>(lane)] =
                a.pend_desc16[gs * 16U + static_cast<Sz>(lane)];
        }
        if (lane == 0) {
            if (a.pend_event_lens != nullptr && a.ring_event_lens != nullptr) {
                a.ring_event_lens[du] = a.pend_event_lens[gs];
            }
            const int seat = static_cast<int>(a.pend_seat[gs]) & 3;
            const int hrk = rank_of(seat);
            a.ring_hero_u[du] = rl_payoff_at(pv, hrk);
            a.ring_unif_flag[du] = a.pend_unif_flag[gs];
            for (int rel = 0; rel < 4; ++rel) {
                a.ring_rank4_rel[du * 4U + static_cast<Sz>(rel)] =
                    static_cast<std::uint8_t>(rank_of((seat + rel) & 3));
            }
            a.pend_valid[gs] = 0U;
            a.pend_prio_key[gs] = 1.0e30F;
        }
    }
    if (lane == 0) {
        a.lane_unif_seen[g] = 0U;
    }
}

// 1 warp (32 lanes) per output minibatch sample i < batch_tv (4 warps/CTA, STACK: 0).
__global__ void __launch_bounds__(128, 4) v72_tv_gather_minibatch_kernel(RlTvGatherArgs a) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int i = static_cast<int>(blockIdx.x) * 4 + warp;
    if (i >= a.batch_tv || a.filled_verified <= 0 || a.ring_cap <= 0) {
        return;
    }
    int src_i = 0;
    std::uint8_t is_unif = 1U;
    std::uint8_t valid_sample = 1U;
    if (lane == 0) {
        const U32 lim =
            static_cast<U32>((a.filled_verified < a.ring_cap) ? a.filled_verified : a.ring_cap);
        if (a.uniform_only && a.ring_unif_flag != nullptr) {
            // Strictly held-out calibration lanes (ring_unif_flag == 1) ONLY.
            is_unif = 0U;
            valid_sample = 0U;
            for (U32 p = 0U; p < 128U; ++p) {
                const U32 r =
                    philox_u32(p, static_cast<U32>(i), a.rng_step, a.rng_stream_id, a.rng_seed);
                const int cand = static_cast<int>(r % lim);
                if (a.ring_unif_flag[cand] != 0U) {
                    src_i = cand;
                    is_unif = 1U;
                    valid_sample = 1U;
                    break;
                }
            }
        } else if (a.ring_unif_flag != nullptr) {
            // Training gather: strictly training lanes (ring_unif_flag == 0) ONLY — held-out
            // calibration matches can NEVER enter TV critic gradients!
            is_unif = 1U;
            valid_sample = 0U;
            for (U32 p = 0U; p < 32U; ++p) {
                const U32 r =
                    philox_u32(p, static_cast<U32>(i), a.rng_step, a.rng_stream_id, a.rng_seed);
                const int cand = static_cast<int>(r % lim);
                if (a.ring_unif_flag[cand] == 0U) {
                    src_i = cand;
                    is_unif = 0U;
                    valid_sample = 1U;
                    break;
                }
            }
        } else {
            const U32 r =
                philox_u32(0U, static_cast<U32>(i), a.rng_step, a.rng_stream_id, a.rng_seed);
            src_i = static_cast<int>(r % lim);
            is_unif = 0U;
            valid_sample = 1U;
        }
    }
    src_i = __shfl_sync(0xFFFFFFFFU, src_i, 0);
    is_unif = static_cast<std::uint8_t>(__shfl_sync(0xFFFFFFFFU, static_cast<int>(is_unif), 0));
    valid_sample =
        static_cast<std::uint8_t>(__shfl_sync(0xFFFFFFFFU, static_cast<int>(valid_sample), 0));
    const Sz su = static_cast<Sz>(src_i);
    const Sz du = static_cast<Sz>(i);

    const U32* src_tp = reinterpret_cast<const U32*>(a.ring_tok_priv + su * 4056U);
    U32* dst_tp = reinterpret_cast<U32*>(a.out_tok_priv + du * 4056U);
    for (int idx = lane; idx < 2028; idx += 32) {
        dst_tp[idx] = src_tp[idx];
    }
    if (a.ring_events != nullptr && a.out_events != nullptr) {
        const U32* src_ev = a.ring_events + su * 72U;
        U32* dst_ev = a.out_events + du * 72U;
        for (int idx = lane; idx < 72; idx += 32) {
            dst_ev[idx] = src_ev[idx];
        }
    }
    if (lane < 16) {
        a.out_desc16[du * 16U + static_cast<Sz>(lane)] =
            a.ring_desc16[su * 16U + static_cast<Sz>(lane)];
    }
    if (lane == 0) {
        if (a.ring_event_lens != nullptr && a.out_event_lens != nullptr) {
            a.out_event_lens[du] = a.ring_event_lens[su];
        }
        a.out_offsets[du] = static_cast<U32>(i);
        a.out_lc[du] = 1U;
        a.out_q_tgt[du] = a.ring_hero_u[su];
        a.out_q_mask[du] = (valid_sample != 0U) ? 1.0F : 0.0F;
        if (a.out_unif_flag != nullptr) {
            a.out_unif_flag[du] = is_unif;
        }
        const std::uint8_t hrk = a.ring_rank4_rel[su * 4U];
        for (int rel = 0; rel < 4; ++rel) {
            a.out_rank4_hard[du * 4U + static_cast<Sz>(rel)] =
                a.ring_rank4_rel[su * 4U + static_cast<Sz>(rel)];
        }
        if (a.out_q_rk4_soft != nullptr) {
            for (int r = 0; r < 4; ++r) {
                a.out_q_rk4_soft[du * 4U + static_cast<Sz>(r)] =
                    (static_cast<int>(hrk) == r) ? 1.0F : 0.0F;
            }
        }
        if (a.out_q_rk4_opp_soft != nullptr) {
            for (int opp = 0; opp < 3; ++opp) {
                const std::uint8_t ork = a.ring_rank4_rel[su * 4U + static_cast<Sz>(1 + opp)];
                for (int r = 0; r < 4; ++r) {
                    a.out_q_rk4_opp_soft[du * 12U + static_cast<Sz>(opp * 4 + r)] =
                        (static_cast<int>(ork) == r) ? 1.0F : 0.0F;
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) v72_grad_snr_dot4_kernel(RlGradSnrDotArgs a) {
    const Sz tid = static_cast<Sz>(threadIdx.x);
    const Sz stride = static_cast<Sz>(gridDim.x) * 256U;
    double s_ab = 0.0;
    double s_aa = 0.0;
    double s_bb = 0.0;
    double s_dd = 0.0;
    for (Sz i = static_cast<Sz>(blockIdx.x) * 256U + tid; i < a.numel; i += stride) {
        const double va = static_cast<double>(a.g_a[i]);
        const double vb = static_cast<double>(a.g_b[i]);
        const double d = va - vb;
        s_ab += va * vb;
        s_aa += va * va;
        s_bb += vb * vb;
        s_dd += d * d;
    }
    __shared__ double sh[4][8];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s_ab += __shfl_xor_sync(kFullMask, s_ab, off);
        s_aa += __shfl_xor_sync(kFullMask, s_aa, off);
        s_bb += __shfl_xor_sync(kFullMask, s_bb, off);
        s_dd += __shfl_xor_sync(kFullMask, s_dd, off);
    }
    if ((tid & 31U) == 0U) {
        const Sz w = tid >> 5;
        sh[0][w] = s_ab;
        sh[1][w] = s_aa;
        sh[2][w] = s_bb;
        sh[3][w] = s_dd;
    }
    __syncthreads();
    if (tid < 4U) {
        const double tot = sh[tid][0] + sh[tid][1] + sh[tid][2] + sh[tid][3] + sh[tid][4] +
            sh[tid][5] + sh[tid][6] + sh[tid][7];
        atomicAdd(a.out_dot4 + tid, tot);
    }
}

__global__ void __launch_bounds__(256, 4) v72_rl_extract_cur_player_kernel(
    const mahcu::LaneRolloutMeta* meta,
    std::uint8_t* cur_player_out,
    int games
) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= games) {
        return;
    }
    cur_player_out[g] = static_cast<std::uint8_t>(meta[g].current_player & 3);
}

}  // namespace

void launch_v72_regret_gauge_grad(const RlRegretGaugeArgs& a, cudaStream_t stream) {
    if (a.batch <= 0) {
        return;
    }
    v72_regret_gauge_grad_kernel<<<
        static_cast<unsigned int>((a.batch + 255) / 256),
        256U,
        0U,
        stream>>>(a);
    ck_launch(cudaGetLastError(), "v72_regret_gauge_grad");
}

void launch_v72_fork_scatter_regret_pair(const RlForkRegretPairArgs& a, cudaStream_t stream) {
    if (a.num_forks <= 0) {
        return;
    }
    v72_fork_scatter_regret_pair_kernel<<<
        static_cast<unsigned int>((a.num_forks + 63) / 64),
        64U,
        0U,
        stream>>>(a);
    ck_launch(cudaGetLastError(), "v72_fork_scatter_regret_pair");
}

void launch_v72_fork_extract_regret(const RlForkExtractRegretArgs& a, cudaStream_t stream) {
    if (a.num_forks <= 0) {
        return;
    }
    v72_fork_extract_regret_kernel<<<
        static_cast<unsigned int>((a.num_forks + 63) / 64),
        64U,
        0U,
        stream>>>(a);
    ck_launch(cudaGetLastError(), "v72_fork_extract_regret");
}

void launch_v72_blend_f32(const RlBlendF32Args& a, cudaStream_t stream) {
    if (a.n <= 0) {
        return;
    }
    v72_blend_f32_kernel<<<static_cast<unsigned int>((a.n + 255) / 256), 256U, 0U, stream>>>(a);
    ck_launch(cudaGetLastError(), "v72_blend_f32");
}

void launch_v72_tv_capture_step(const RlTvCaptureArgs& a, cudaStream_t stream) {
    if (a.games <= 0 || a.slots_per_game <= 0) {
        return;
    }
    v72_tv_capture_step_kernel<<<static_cast<unsigned int>((a.games + 3) / 4), 128U, 0U, stream>>>(
        a
    );
    ck_launch(cudaGetLastError(), "v72_tv_capture_step");
}

void launch_v72_tv_commit_completed(const RlTvCommitArgs& a, cudaStream_t stream) {
    if (a.games <= 0 || a.slots_per_game <= 0 || a.ring_cap <= 0) {
        return;
    }
    v72_tv_commit_completed_kernel<<<
        static_cast<unsigned int>((a.games + 3) / 4),
        128U,
        0U,
        stream>>>(a);
    ck_launch(cudaGetLastError(), "v72_tv_commit_completed");
}

void launch_v72_tv_gather_minibatch(const RlTvGatherArgs& a, cudaStream_t stream) {
    if (a.batch_tv <= 0 || a.filled_verified <= 0 || a.ring_cap <= 0) {
        return;
    }
    v72_tv_gather_minibatch_kernel<<<
        static_cast<unsigned int>((a.batch_tv + 3) / 4),
        128U,
        0U,
        stream>>>(a);
    ck_launch(cudaGetLastError(), "v72_tv_gather_minibatch");
}

void launch_v72_fork_select_wave(const RlForkSelectWaveArgs& a, cudaStream_t stream) {
    if ((a.n_unif + a.n_strat) <= 0 || a.games <= 0) {
        return;
    }
    v72_fork_select_wave_kernel<<<1U, 256U, 0U, stream>>>(a);
    ck_launch(cudaGetLastError(), "v72_fork_select_wave");
}

void launch_v72_fork_sample_alt(const RlForkSampleAltArgs& a, cudaStream_t stream) {
    if (a.num_forks <= 0) {
        return;
    }
    v72_fork_sample_alt_kernel<<<
        static_cast<unsigned int>((a.num_forks + 63) / 64),
        64U,
        0U,
        stream>>>(a);
    ck_launch(cudaGetLastError(), "v72_fork_sample_alt");
}

void launch_v72_fork_step_accum(const RlForkStepAccumArgs& a, cudaStream_t stream) {
    if (a.num_forks <= 0) {
        return;
    }
    const int f2 = 2 * a.num_forks;
    v72_fork_step_accum_kernel<<<static_cast<unsigned int>((f2 + 63) / 64), 64U, 0U, stream>>>(a);
    ck_launch(cudaGetLastError(), "v72_fork_step_accum");
}

void launch_v72_fork_finalize_returns(const RlForkFinalizeArgs& a, cudaStream_t stream) {
    if (a.num_forks <= 0) {
        return;
    }
    v72_fork_finalize_returns_kernel<<<
        static_cast<unsigned int>((a.num_forks + 63) / 64),
        64U,
        0U,
        stream>>>(a);
    ck_launch(cudaGetLastError(), "v72_fork_finalize_returns");
}

void launch_v72_fork_scatter_critic_pair(const RlForkScatterCriticArgs& a, cudaStream_t stream) {
    if (a.num_forks <= 0) {
        return;
    }
    v72_fork_scatter_critic_pair_kernel<<<
        static_cast<unsigned int>((a.num_forks + 63) / 64),
        64U,
        0U,
        stream>>>(a);
    ck_launch(cudaGetLastError(), "v72_fork_scatter_critic_pair");
}

void launch_v72_grad_snr_dot4(const RlGradSnrDotArgs& a, cudaStream_t stream) {
    if (a.numel == 0U || a.g_a == nullptr || a.g_b == nullptr || a.out_dot4 == nullptr) {
        return;
    }
    const unsigned int blocks = static_cast<unsigned int>(
        ((a.numel + 255U) / 256U < 256U) ? ((a.numel + 255U) / 256U) : 256U
    );
    v72_grad_snr_dot4_kernel<<<blocks, 256U, 0U, stream>>>(a);
    ck_launch(cudaGetLastError(), "v72_grad_snr_dot4");
}

void launch_v72_extract_cur_player(
    const mahcu::LaneRolloutMeta* meta,
    std::uint8_t* cur_player_out,
    int games,
    cudaStream_t stream
) {
    if (games <= 0) {
        return;
    }
    v72_rl_extract_cur_player_kernel<<<
        static_cast<unsigned int>((games + 255) / 256),
        256U,
        0U,
        stream>>>(meta, cur_player_out, games);
    ck_launch(cudaGetLastError(), "v72_rl_extract_cur_player");
}

}  // namespace hydra3::v72
