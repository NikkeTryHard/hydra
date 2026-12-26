#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "hydra3/kernels/v8_heads_opt.cuh"
#include "hydra3/v72/v72_model.hpp"
#include "hydra3/v72/v72_rl.hpp"
#include "hydra3/v72/v72_rng.hpp"
#include "hydra3/v72/v72_wave4_ops.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/token_wire.hpp"
#include "v72/runtime/v72_terminal_critic.cuh"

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

__device__ __forceinline__ double warp_sum_f64(double v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

__device__ __forceinline__ bool rl_tv_is_heldout_lane(int g, int games) noexcept {
    return (games >= 8) ? ((g & 7) == 0) : (games >= 2 && g == 0);
}

// 1. Exact Log-Softmax + Gumbel-Max Rollout Sampler + 4-Category / Win Classifier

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
            if (v.score_wt_out != nullptr) {
                v.score_wt_out[g] = 0.0F;
            }
        }
        return;
    }

    const bool sample_gumbel = (cfg.inv_temp > 0.0F);
    const float logit_scale = sample_gumbel ? cfg.inv_temp : 1.0F;
    const bool has_slot_rng = (v.slot_rng_keys_opt != nullptr);
    const U64 g_seed = has_slot_rng ? v.slot_rng_keys_opt[g] : cfg.rng_seed;
    const U64 g_step = (v.slot_rng_steps_opt != nullptr) ? static_cast<U64>(v.slot_rng_steps_opt[g])
                                                         : cfg.rng_step;
    const U32 g_lane = has_slot_rng ? 0U : static_cast<U32>(g);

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
    float sum_p2 = 0.0F;
    U32 flags = 0U;  // bit0=win, bit1=riichi, bit2=meld, bit3=discard

    for (int a = lane; a < lc; a += kWarp) {
        const U32 idx = off + static_cast<U32>(a);
        const float l_sc = v.logits[idx] * logit_scale;
        const float lp = l_sc - log_z;
        if (v.logp_out != nullptr) {
            v.logp_out[idx] = lp;
        }
        if (v.score_wt_out != nullptr) {
            const float p = expf(lp);
            sum_p2 += p * p;
        }
        float sc = l_sc;
        if (sample_gumbel) {
            const float gumbel =
                philox_gumbel(static_cast<U32>(a), g_lane, g_step, cfg.rng_stream_id, g_seed);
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

    // Warp argmax + OR reduction of flags + VR2-2 score variance sum(p^2)
    sum_p2 = (v.score_wt_out != nullptr) ? warp_sum(sum_p2) : 0.0F;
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
        if (v.score_wt_out != nullptr) {
            v.score_wt_out[g] = (lc >= 2) ? fmaxf(0.0F, 1.0F - sum_p2) : 0.0F;
        }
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
            // [P1-1] Exempt guaranteed-4th suicide-win turns (tok[38, 114] CertBottom Tsumo |
            // tok[38, 116] still_4th_ends) from win-masking so entropy/Forward-KL stay live!
            bool suppress_win_mask = false;
            if (((flags & 1U) != 0U) && v.tok_pub_bf16_opt != nullptr) {
                const Sz m38 = static_cast<Sz>(g) * static_cast<Sz>(kV72PublicWireFloats) +
                    38U * static_cast<Sz>(kV72PublicWireWidth);
                const float cb_tsumo = __bfloat162float(v.tok_pub_bf16_opt[m38 + 114U]);
                const float still_4th = __bfloat162float(v.tok_pub_bf16_opt[m38 + 116U]);
                suppress_win_mask = (cb_tsumo > 0.5F) || (still_4th > 0.5F);
            }
            const std::uint8_t win_bit =
                (((flags & 1U) != 0U) && !suppress_win_mask) ? 0x80U : 0x00U;
            v.cat_win_out[g] = static_cast<std::uint8_t>(cat | win_bit);
        }
    }
}

// 2. Dual-Anchor Reverse/Forward KL (EMA + BC) + Win-Masked 4-Category Fixed Entropy
//    + Win-Masked Forward-KL KL(U || pi) + Conditional Tenpai Dama-vs-Riichi KL (STACK: 0)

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
    bool mask_win_reg = win_legal;
    if (mask_win_reg && v.tok_pub_bf16_opt != nullptr) {
        const Sz m38 = static_cast<Sz>(g) * static_cast<Sz>(kV72PublicWireFloats) +
            38U * static_cast<Sz>(kV72PublicWireWidth);
        const float cb_tsumo = __bfloat162float(v.tok_pub_bf16_opt[m38 + 114U]);
        const float still_4th = __bfloat162float(v.tok_pub_bf16_opt[m38 + 116U]);
        if (cb_tsumo > 0.5F || still_4th > 0.5F) {
            mask_win_reg = false;
        }
    }
    const int cat = static_cast<int>(cw & 3U);
    float ent_w = 0.0F;
    float fwd_w = 0.0F;
    if (!mask_win_reg) {
        ent_w = (cat == 0)
            ? cfg.ent_alpha0
            : ((cat == 1) ? cfg.ent_alpha1 : ((cat == 2) ? cfg.ent_alpha2 : cfg.ent_alpha3));
        ent_w += cfg.kl_unif_beta;
        fwd_w = (cat == 0)
            ? cfg.kl_unif_fwd_w[0]
            : ((cat == 1) ? cfg.kl_unif_fwd_w[1]
                          : ((cat == 2) ? cfg.kl_unif_fwd_w[2] : cfg.kl_unif_fwd_w[3]));
    }
    const float inv_lc = 1.0F / static_cast<float>(lc);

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
    float sum_p_ema = 0.0F;
    float kl_bc = 0.0F;
    float neg_ent = 0.0F;
    float kl_old = 0.0F;
    for (int a = lane; a < lc; a += kWarp) {
        const U32 idx = off + static_cast<U32>(a);
        const float lp = v.logits[idx] - log_z;
        const float p = expf(lp);
        neg_ent += p * lp;
        if (use_ema) {
            const float ema_lp = v.ema_logp[idx];
            if (cfg.kl_ema_forward) {
                const float p_ema = expf(ema_lp);
                sum_p_ema += p_ema;
                kl_ema += p_ema * (ema_lp - lp);
            } else {
                kl_ema += p * (lp - ema_lp);
            }
        }
        if (use_bc) {
            kl_bc += p * (lp - v.bc_logp[idx]);
        }
        if (use_old) {
            kl_old += p * (lp - v.old_logp[idx]);
        }
    }
    kl_ema = warp_sum(kl_ema);
    sum_p_ema = (use_ema && cfg.kl_ema_forward) ? warp_sum(sum_p_ema) : 1.0F;
    const float inv_ema_sum =
        (use_ema && cfg.kl_ema_forward) ? (1.0F / fmaxf(sum_p_ema, 1.0e-30F)) : 1.0F;
    if (use_ema && cfg.kl_ema_forward) {
        kl_ema = fmaxf(0.0F, kl_ema * inv_ema_sum - logf(fmaxf(sum_p_ema, 1.0e-30F)));
    }
    kl_bc = warp_sum(kl_bc);
    neg_ent = warp_sum(neg_ent);
    kl_old = warp_sum(kl_old);

    // Optional conditional Tenpai Dama-vs-Riichi KL (exact match to rl_loss.py:1254-1365).
    // 64-bit warp bitmask tracks all Riichi discard faces (0..33) with zero SMEM and STACK: 0.
    U64 rii_face_mask = 0ULL;
    float z_d = 0.0F;
    float z_r = 0.0F;
    float rd_coeff = 0.0F;
    const bool want_rd =
        (cfg.kl_riichi_dama_beta > 0.0F) && (v.desc_i8_opt != nullptr) && !win_legal;
    if (want_rd) {
        U32 rii_lo = 0U;
        U32 rii_hi = 0U;
        U32 win_desc = 0U;
        for (int a = lane; a < lc; a += kWarp) {
            const Sz row = (static_cast<Sz>(off) + static_cast<Sz>(a)) * 16U;
            const int kind = static_cast<int>(v.desc_i8_opt[row + 1U]);
            const int face = static_cast<int>(v.desc_i8_opt[row + 3U]);
            const int decl_rii = static_cast<int>(v.desc_i8_opt[row + 6U]);
            if (kind == mahcu::token_wire_detail::kKindTsumo ||
                kind == mahcu::token_wire_detail::kKindRon) {
                win_desc = 1U;
            }
            if ((kind == mahcu::token_wire_detail::kKindRiichiDiscard || decl_rii > 0) &&
                face >= 0 && face < 34) {
                if (face < 32) {
                    rii_lo |= (1U << static_cast<unsigned int>(face));
                } else {
                    rii_hi |= (1U << static_cast<unsigned int>(face - 32));
                }
            }
        }
#pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
            rii_lo |= __shfl_xor_sync(kFullMask, rii_lo, s);
            rii_hi |= __shfl_xor_sync(kFullMask, rii_hi, s);
            win_desc |= __shfl_xor_sync(kFullMask, win_desc, s);
        }
        if (win_desc == 0U && (rii_lo != 0U || rii_hi != 0U)) {
            rii_face_mask = static_cast<U64>(rii_lo) | (static_cast<U64>(rii_hi) << 32U);
            const Sz g_tok_base = static_cast<Sz>(g) * static_cast<Sz>(kV72PublicWireFloats);
            auto classify_rd = [&](int a_idx, bool& is_r, bool& is_d) noexcept {
                const Sz row = (static_cast<Sz>(off) + static_cast<Sz>(a_idx)) * 16U;
                const int kind = static_cast<int>(v.desc_i8_opt[row + 1U]);
                const int face = static_cast<int>(v.desc_i8_opt[row + 3U]);
                const int decl_rii = static_cast<int>(v.desc_i8_opt[row + 6U]);
                is_r = (kind == mahcu::token_wire_detail::kKindRiichiDiscard) || (decl_rii > 0);
                const bool face_ok = (face >= 0 && face < 34) &&
                    (((rii_face_mask >> static_cast<unsigned int>(face)) & 1ULL) != 0ULL);
                is_d = ((kind == mahcu::token_wire_detail::kKindDiscard) ||
                        (kind == mahcu::token_wire_detail::kKindTsumogiri)) &&
                    (decl_rii == 0) && face_ok;
                if (cfg.kl_riichi_dama_one_sided && v.tok_pub_bf16_opt != nullptr) {
                    bool has_yaku = false;
                    if (face >= 0 && face < 34) {
                        const Sz ti = g_tok_base +
                            static_cast<Sz>(face) * static_cast<Sz>(kV72PublicWireWidth) + 112U;
                        has_yaku = (__bfloat162float(v.tok_pub_bf16_opt[ti]) >= 0.5F);
                    }
                    is_r = is_r && has_yaku;
                    is_d = is_d && has_yaku;
                }
            };
            float mx_d = -FLT_MAX;
            float mx_r = -FLT_MAX;
            for (int a = lane; a < lc; a += kWarp) {
                bool is_r = false;
                bool is_d = false;
                classify_rd(a, is_r, is_d);
                const float z = v.logits[off + static_cast<U32>(a)];
                if (is_d) {
                    mx_d = fmaxf(mx_d, z);
                }
                if (is_r) {
                    mx_r = fmaxf(mx_r, z);
                }
            }
            mx_d = warp_max(mx_d);
            mx_r = warp_max(mx_r);
            if (mx_d > -0.5F * FLT_MAX && mx_r > -0.5F * FLT_MAX) {
                float se_d = 0.0F;
                float se_r = 0.0F;
                for (int a = lane; a < lc; a += kWarp) {
                    bool is_r = false;
                    bool is_d = false;
                    classify_rd(a, is_r, is_d);
                    const float z = v.logits[off + static_cast<U32>(a)];
                    if (is_d) {
                        se_d += expf(z - mx_d);
                    }
                    if (is_r) {
                        se_r += expf(z - mx_r);
                    }
                }
                z_d = mx_d + logf(fmaxf(warp_sum(se_d), 1.0e-30F));
                z_r = mx_r + logf(fmaxf(warp_sum(se_r), 1.0e-30F));
                const float z_max = fmaxf(z_d, z_r);
                const float z_dr = z_max + logf(expf(z_d - z_max) + expf(z_r - z_max));
                const float log_p_d = z_d - z_dr;
                const float p_d = expf(log_p_d);
                const float p_r = expf(z_r - z_dr);
                const float p_t = fminf(fmaxf(cfg.p_dama_target, 0.0F), 1.0F);
                if (cfg.kl_riichi_dama_one_sided) {
                    if (log_p_d < logf(fmaxf(p_t, 1.0e-6F))) {
                        rd_coeff = -cfg.kl_riichi_dama_beta * p_r;
                    }
                } else {
                    rd_coeff = cfg.kl_riichi_dama_beta * (p_d - p_t);
                }
            }
        }
    }

    // Exact softmax VJP:
    //   Reverse-KL: d[beta * KL(p||p_ref)] / dz_a = beta * p_a * ((lp - lp_ref) - kl)
    //   Forward-KL (EMAgnet): d[beta * KL(p_ema||p)] / dz_a = beta * (p_a - p_ema_a)
    //   Forward-KL (Uniform): d[w_fwd * KL(U||p)] / dz_a = w_fwd * (p_a - 1 / lc)
    //   Dama-vs-Riichi KL: +rd_coeff * q_D(a) on S_D, -rd_coeff * q_R(a) on S_R, 0 elsewhere
    const Sz g_tok_base = static_cast<Sz>(g) * static_cast<Sz>(kV72PublicWireFloats);
    for (int a = lane; a < lc; a += kWarp) {
        const U32 idx = off + static_cast<U32>(a);
        const float lp = v.logits[idx] - log_z;
        const float p = expf(lp);
        float g_term = ent_w * (lp - neg_ent);
        if (use_ema && !cfg.kl_ema_forward) {
            g_term += cfg.kl_ema_beta * ((lp - v.ema_logp[idx]) - kl_ema);
        }
        if (use_bc) {
            g_term += cfg.kl_bc_beta * ((lp - v.bc_logp[idx]) - kl_bc);
        }
        if (use_old && cfg.kl_old_beta > 0.0F) {
            g_term += cfg.kl_old_beta * ((lp - v.old_logp[idx]) - kl_old);
        }
        float d_z = p * g_term;
        if (fwd_w > 0.0F) {
            d_z += fwd_w * (p - inv_lc);
        }
        if (use_ema && cfg.kl_ema_forward) {
            const float p_ema = expf(v.ema_logp[idx]) * inv_ema_sum;
            d_z += cfg.kl_ema_beta * (p - p_ema);
        }
        if (rd_coeff != 0.0F) {
            const Sz row = static_cast<Sz>(idx) * 16U;
            const int kind = static_cast<int>(v.desc_i8_opt[row + 1U]);
            const int face = static_cast<int>(v.desc_i8_opt[row + 3U]);
            const int decl_rii = static_cast<int>(v.desc_i8_opt[row + 6U]);
            bool is_r = (kind == mahcu::token_wire_detail::kKindRiichiDiscard) || (decl_rii > 0);
            const bool face_ok = (face >= 0 && face < 34) &&
                (((rii_face_mask >> static_cast<unsigned int>(face)) & 1ULL) != 0ULL);
            bool is_d = ((kind == mahcu::token_wire_detail::kKindDiscard) ||
                         (kind == mahcu::token_wire_detail::kKindTsumogiri)) &&
                (decl_rii == 0) && face_ok;
            if (cfg.kl_riichi_dama_one_sided && v.tok_pub_bf16_opt != nullptr) {
                bool has_yaku = false;
                if (face >= 0 && face < 34) {
                    const Sz ti = g_tok_base +
                        static_cast<Sz>(face) * static_cast<Sz>(kV72PublicWireWidth) + 112U;
                    has_yaku = (__bfloat162float(v.tok_pub_bf16_opt[ti]) >= 0.5F);
                }
                is_r = is_r && has_yaku;
                is_d = is_d && has_yaku;
            }
            if (is_d) {
                d_z += rd_coeff * expf(v.logits[idx] - z_d);
            } else if (is_r) {
                d_z -= rd_coeff * expf(v.logits[idx] - z_r);
            }
        }
        v.d_logits_io[idx] += d_z * cfg.loss_scale;
    }

    if (lane == 0 && v.metrics_out6 != nullptr) {
        atomicAdd(&v.metrics_out6[0], kl_ema);
        atomicAdd(&v.metrics_out6[1], kl_bc);
        atomicAdd(&v.metrics_out6[2], -neg_ent);
        atomicAdd(&v.metrics_out6[3], kl_old);
        atomicAdd(&v.metrics_out6[4], 1.0F);
        atomicAdd(&v.metrics_out6[5], mask_win_reg ? 1.0F : 0.0F);
    }
}

// Stage-2 RL Full Cautious-AdamW (128-element warp-group phi = 1 / max(mean(mask), 0.25),
// norm/bias/pad/dead-row WD exclusion, strict d_nonfinite skip, vectorized float4, STACK: 0).

__device__ __forceinline__ float rl_adamw_moment_step(
    float g,
    float& m,
    float& v,
    const RlAdamWAnchorConfig& c,
    U32& a_mask,
    U32 bit_mask
) noexcept {
    m = c.beta1 * m + (1.0F - c.beta1) * g;
    v = c.beta2 * v + (1.0F - c.beta2) * g * g;
    const float m_hat = m * c.bc1_inv;
    const float v_hat = v * c.bc2_inv;
    if (c.cautious_mask && (m_hat * g > 0.0F)) {
        a_mask |= bit_mask;
    }
    return m_hat / (sqrtf(v_hat) + c.eps);
}

__device__ __forceinline__ float rl_adamw_apply_update(
    float w,
    float w_anc,
    float u,
    float phi,
    bool active_bit,
    bool wd_ok,
    bool has_anchor,
    const RlAdamWAnchorConfig& c
) noexcept {
    const float u_eff = c.cautious_mask ? (active_bit ? (phi * u) : 0.0F) : u;
    float wd_term = 0.0F;
    if (c.anchor_wd > 0.0F && wd_ok) {
        const float dw = w - w_anc;
        if (has_anchor) {
            if (!c.cautious_wd || (u_eff * dw > 0.0F)) {
                wd_term = c.anchor_wd * dw;
            }
        } else {
            // Unconditional decoupled WD when !cautious_wd (matches TPU optim.py & Region-B AdamW).
            const bool apply_wd = c.cautious_wd ? (u_eff * dw > 0.0F) : true;
            if (apply_wd) {
                wd_term = c.anchor_wd * dw;
            }
        }
    }
    return w - c.lr * (u_eff + wd_term);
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
        const float gsq = vw.d_grad_norm_sq[0];
        if (!isfinite(gsq)) {
            return;
        }
        const float gn = sqrtf(fmaxf(gsq, 0.0F));
        if (gn > cfg.max_grad_norm) {
            gscale = cfg.max_grad_norm / gn;
        }
    }

    const Sz idx = (static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x)) * 4U;
    const bool full4 = (idx + 4U <= cfg.numel);
    const bool has_anc = (vw.anchor_f32 != nullptr);

    float4 w = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    float4 wa = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    float4 g = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    float4 m = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    float4 vv = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    std::uint8_t fl0 = kRlAdamPadMask;
    std::uint8_t fl1 = kRlAdamPadMask;
    std::uint8_t fl2 = kRlAdamPadMask;
    std::uint8_t fl3 = kRlAdamPadMask;

    if (full4) {
        w = *reinterpret_cast<const float4*>(vw.param_f32 + idx);
        if (has_anc) {
            wa = *reinterpret_cast<const float4*>(vw.anchor_f32 + idx);
        }
        g = *reinterpret_cast<const float4*>(vw.grad_f32 + idx);
        m = *reinterpret_cast<const float4*>(vw.m_f32 + idx);
        vv = *reinterpret_cast<const float4*>(vw.v_f32 + idx);
        if (vw.wd_mask != nullptr) {
            fl0 = vw.wd_mask[idx + 0U];
            fl1 = vw.wd_mask[idx + 1U];
            fl2 = vw.wd_mask[idx + 2U];
            fl3 = vw.wd_mask[idx + 3U];
        } else if (vw.live_mask4_opt != nullptr || vw.wd_mask4_opt != nullptr) {
            const Sz q = idx >> 2U;
            const std::uint8_t lm = (vw.live_mask4_opt != nullptr) ? vw.live_mask4_opt[q] : 0x0FU;
            const std::uint8_t wm = (vw.wd_mask4_opt != nullptr) ? vw.wd_mask4_opt[q] : 0x0FU;
            auto decode_fl = [&](unsigned int lane_b) noexcept -> std::uint8_t {
                if (((lm >> lane_b) & 1U) == 0U) {
                    return kRlAdamPadMask;
                }
                return (((wm >> lane_b) & 1U) != 0U) ? kRlAdamWdApply : kRlAdamWdExempt;
            };
            fl0 = decode_fl(0U);
            fl1 = decode_fl(1U);
            fl2 = decode_fl(2U);
            fl3 = decode_fl(3U);
        } else {
            fl0 = kRlAdamWdApply;
            fl1 = kRlAdamWdApply;
            fl2 = kRlAdamWdApply;
            fl3 = kRlAdamWdApply;
        }
    } else if (idx < cfg.numel) {
        const Sz q = idx >> 2U;
        const std::uint8_t lm = (vw.live_mask4_opt != nullptr) ? vw.live_mask4_opt[q] : 0x0FU;
        const std::uint8_t wm = (vw.wd_mask4_opt != nullptr) ? vw.wd_mask4_opt[q] : 0x0FU;
        auto load_one =
            [&](Sz k, float& wk, float& wak, float& gk, float& mk, float& vk, std::uint8_t& fk) {
                const Sz p = idx + k;
                if (p < cfg.numel) {
                    wk = vw.param_f32[p];
                    wak = has_anc ? vw.anchor_f32[p] : 0.0F;
                    gk = vw.grad_f32[p];
                    mk = vw.m_f32[p];
                    vk = vw.v_f32[p];
                    if (vw.wd_mask != nullptr) {
                        fk = vw.wd_mask[p];
                    } else if (vw.live_mask4_opt != nullptr || vw.wd_mask4_opt != nullptr) {
                        const auto lane_b = static_cast<unsigned int>(k);
                        fk = (((lm >> lane_b) & 1U) == 0U)
                            ? kRlAdamPadMask
                            : ((((wm >> lane_b) & 1U) != 0U) ? kRlAdamWdApply : kRlAdamWdExempt);
                    } else {
                        fk = kRlAdamWdApply;
                    }
                }
            };
        load_one(0U, w.x, wa.x, g.x, m.x, vv.x, fl0);
        load_one(1U, w.y, wa.y, g.y, m.y, vv.y, fl1);
        load_one(2U, w.z, wa.z, g.z, m.z, vv.z, fl2);
        load_one(3U, w.w, wa.w, g.w, m.w, vv.w, fl3);
    }

    const bool ok0 = ((fl0 & kRlAdamPadMask) == 0U);
    const bool ok1 = ((fl1 & kRlAdamPadMask) == 0U);
    const bool ok2 = ((fl2 & kRlAdamPadMask) == 0U);
    const bool ok3 = ((fl3 & kRlAdamPadMask) == 0U);

    int lane_valid = 0;
    U32 a_mask = 0U;
    float u0 = 0.0F;
    float u1 = 0.0F;
    float u2 = 0.0F;
    float u3 = 0.0F;
    const float gx = g.x * gscale;
    const float gy = g.y * gscale;
    const float gz = g.z * gscale;
    const float gw = g.w * gscale;
    if (ok0) {
        ++lane_valid;
        u0 = rl_adamw_moment_step(gx, m.x, vv.x, cfg, a_mask, 1U);
    }
    if (ok1) {
        ++lane_valid;
        u1 = rl_adamw_moment_step(gy, m.y, vv.y, cfg, a_mask, 2U);
    }
    if (ok2) {
        ++lane_valid;
        u2 = rl_adamw_moment_step(gz, m.z, vv.z, cfg, a_mask, 4U);
    }
    if (ok3) {
        ++lane_valid;
        u3 = rl_adamw_moment_step(gw, m.w, vv.w, cfg, a_mask, 8U);
    }

    // All 32 warp lanes (128-element group) participate unconditionally in phi reduction.
    float phi = 1.0F;
    if (cfg.cautious_mask) {
        const float warp_act = warp_sum(static_cast<float>(__popc(a_mask)));
        const float warp_valid = warp_sum(static_cast<float>(lane_valid));
        const float mean_mask = (warp_valid > 0.0F) ? (warp_act / warp_valid) : 1.0F;
        phi = 1.0F / fmaxf(mean_mask, 0.25F);
    }

    if (ok0) {
        w.x = rl_adamw_apply_update(
            w.x,
            wa.x,
            u0,
            phi,
            (a_mask & 1U) != 0U,
            (fl0 & kRlAdamWdApply) != 0U,
            has_anc,
            cfg
        );
    }
    if (ok1) {
        w.y = rl_adamw_apply_update(
            w.y,
            wa.y,
            u1,
            phi,
            (a_mask & 2U) != 0U,
            (fl1 & kRlAdamWdApply) != 0U,
            has_anc,
            cfg
        );
    }
    if (ok2) {
        w.z = rl_adamw_apply_update(
            w.z,
            wa.z,
            u2,
            phi,
            (a_mask & 4U) != 0U,
            (fl2 & kRlAdamWdApply) != 0U,
            has_anc,
            cfg
        );
    }
    if (ok3) {
        w.w = rl_adamw_apply_update(
            w.w,
            wa.w,
            u3,
            phi,
            (a_mask & 8U) != 0U,
            (fl3 & kRlAdamWdApply) != 0U,
            has_anc,
            cfg
        );
    }

    if (full4 && ok0 && ok1 && ok2 && ok3) {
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
    } else if (lane_valid > 0) {
        auto store_one = [&](Sz k, bool ok, float wk, float mk, float vk) {
            if (!ok) {
                return;
            }
            const Sz p = idx + k;
            vw.param_f32[p] = wk;
            vw.m_f32[p] = mk;
            vw.v_f32[p] = vk;
            if (vw.param_bf16 != nullptr) {
                vw.param_bf16[p] = __float2bfloat16(wk);
            }
        };
        store_one(0U, ok0, w.x, m.x, vv.x);
        store_one(1U, ok1, w.y, m.y, vv.y);
        store_one(2U, ok2, w.z, m.z, vv.z);
        store_one(3U, ok3, w.w, m.w, vv.w);
    }
}

// 4. Expected-SARSA Value V_exp(w_t), Semi-MDP GAE, & Chosen-Action Q Scatter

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

// Pure V_head state value: v_exp_out[i] = sum_{r=0..3} v_rk4_act_b4[i*4 + r] * u[r] (STACK: 0).
__global__ void __launch_bounds__(256, 4) v72_compute_v_state_from_rk4_kernel(
    int batch,
    const float* __restrict__ v_rk4_act_b4,
    const float* __restrict__ lane_lambda_opt,
    V72UtilityMode utility_mode,
    float default_lambda,
    float* __restrict__ v_exp_out
) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i >= batch) {
        return;
    }
    const bool has_lam = (lane_lambda_opt != nullptr);
    const float lam = has_lam ? lane_lambda_opt[i] : default_lambda;
    const V72PayoffVec pv = rl_payoff_vec_dev(utility_mode, lam, has_lam);
    const float* p = v_rk4_act_b4 + static_cast<Sz>(i) * 4U;
    v_exp_out[i] = p[0] * pv.u[0] + p[1] * pv.u[1] + p[2] * pv.u[2] + p[3] * pv.u[3];
}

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
    if (v.hero_mask != nullptr && v.hero_mask[g] == 0U) {
        return;
    }
    if (v.mask_tv_heldout) {
        const int gs = (v.games_stride > 0) ? v.games_stride : batch;
        const int gl = g % gs;
        if (rl_tv_is_heldout_lane(gl, gs)) {
            return;
        }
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
    const bool use_opp_cv = use_qb4 && (cfg.opp_cv_scale != 0.0F);
    const bool use_cv = (v.chance_cv4_tb != nullptr) || use_opp_cv;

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
    float cv_gae0 = 0.0F;
    float cv_gae1 = 0.0F;
    float cv_gae2 = 0.0F;
    float cv_gae3 = 0.0F;
    float cv_ar0 = 0.0F;
    float cv_ar1 = 0.0F;
    float cv_ar2 = 0.0F;
    float cv_ar3 = 0.0F;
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
            if (v.adv_raw_out_tb != nullptr) {
                v.adv_raw_out_tb[idx] = 0.0F;
            }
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
            cv_gae0 = 0.0F;
            cv_gae1 = 0.0F;
            cv_gae2 = 0.0F;
            cv_gae3 = 0.0F;
            cv_ar0 = 0.0F;
            cv_ar1 = 0.0F;
            cv_ar2 = 0.0F;
            cv_ar3 = 0.0F;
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
        if (v.chance_cv4_tb != nullptr) {
            cv_ar0 += v.chance_cv4_tb[idx * 4U + 0U];
            cv_ar1 += v.chance_cv4_tb[idx * 4U + 1U];
            cv_ar2 += v.chance_cv4_tb[idx * 4U + 2U];
            cv_ar3 += v.chance_cv4_tb[idx * 4U + 3U];
        }
        if (v.ds4_pts_tb != nullptr) {
            kp0 += v.ds4_pts_tb[idx * 4U + 0U];
            kp1 += v.ds4_pts_tb[idx * 4U + 1U];
            kp2 += v.ds4_pts_tb[idx * 4U + 2U];
            kp3 += v.ds4_pts_tb[idx * 4U + 3U];
        }

        const int act = static_cast<int>(v.actor_seat_tb[idx]) & 3;
        const bool is_forced = (v.legal_count_tb != nullptr) && (v.legal_count_tb[idx] <= 1U);
        if (is_forced) {
            // Forced lc <= 1 post-Riichi tsumogiri ticks carry rewards & VR-2 CVs straight
            // through without bootstrapping OOD V_priv(s_t) or applying gae_lambda decay.
            const float cur_ar = select_f4(act, ar0, ar1, ar2, ar3);
            const float cur_nv = select_f4(act, nv0, nv1, nv2, nv3);
            v.adv_out_tb[idx] = 0.0F;
            if (v.adv_raw_out_tb != nullptr) {
                v.adv_raw_out_tb[idx] = 0.0F;
            }
            v.ret_out_tb[idx] = cur_ar + cfg.gamma * cur_nv;
        } else {
            const float vt = v.v_exp_tb[idx];
            const float cur_ar = select_f4(act, ar0, ar1, ar2, ar3);
            const float cur_nv = select_f4(act, nv0, nv1, nv2, nv3);
            const float cur_gae = select_f4(act, gae0, gae1, gae2, gae3);
            float new_trace = 0.0F;
            float adv_raw = 0.0F;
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
                adv_raw = (qt - vt) + new_trace;
                v.ret_out_tb[idx] = qt + new_trace;
            } else {
                const float delta = cur_ar + cfg.gamma * cur_nv - vt;
                new_trace = delta + cfg.gamma * cfg.gae_lambda * cur_gae;
                adv_raw = new_trace;
                v.ret_out_tb[idx] = new_trace + vt;
            }
            // Actor-only zero-mean CV trace (VR-2 chance CV + [P0-4] lagged-gated 4-seat opp CV).
            // NEVER added to ar0..ar3 / ret_out_tb so PrivQCritic targets stay 100% uncorrupted!
            float new_cv_trace = 0.0F;
            if (use_cv) {
                const float cur_cv_ar = select_f4(act, cv_ar0, cv_ar1, cv_ar2, cv_ar3);
                const float cur_cv_gae = select_f4(act, cv_gae0, cv_gae1, cv_gae2, cv_gae3);
                new_cv_trace = cur_cv_ar + cfg.gamma * cfg.gae_lambda * cur_cv_gae;
                if (act == 0) {
                    cv_gae0 = new_cv_trace;
                    cv_ar0 = 0.0F;
                } else if (act == 1) {
                    cv_gae1 = new_cv_trace;
                    cv_ar1 = 0.0F;
                } else if (act == 2) {
                    cv_gae2 = new_cv_trace;
                    cv_ar2 = 0.0F;
                } else {
                    cv_gae3 = new_cv_trace;
                    cv_ar3 = 0.0F;
                }
            }
            v.adv_out_tb[idx] = adv_raw + new_cv_trace;
            if (v.adv_raw_out_tb != nullptr) {
                v.adv_raw_out_tb[idx] = adv_raw;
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

            // [P0-4] VR-1C Full 4-Seat All-Ply Q-Boosting (actor-only via cv_ar0..3, ZERO extra
            // regs): Subtract cfg.opp_cv_scale * (Q^(p)(w_t, A_t) - V_exp^(p)(w_t)) strictly into
            // actor-only cv_ar[p] (never ar[p]!), staying 0.0F during critic_only warmup.
            if (use_opp_cv) {
                const float* ve4 = v.v_exp4_rel_tb + idx * 4U;
                const float* qc4 = v.q_chosen4_rel_tb + idx * 4U;
                const float sc = cfg.opp_cv_scale;
                const float d1 = sc * (qc4[1] - ve4[1]);
                const float d2 = sc * (qc4[2] - ve4[2]);
                const float d3 = sc * (qc4[3] - ve4[3]);
                if (act == 0) {
                    cv_ar1 -= d1;
                    cv_ar2 -= d2;
                    cv_ar3 -= d3;
                } else if (act == 1) {
                    cv_ar2 -= d1;
                    cv_ar3 -= d2;
                    cv_ar0 -= d3;
                } else if (act == 2) {
                    cv_ar3 -= d1;
                    cv_ar0 -= d2;
                    cv_ar1 -= d3;
                } else {
                    cv_ar0 -= d1;
                    cv_ar1 -= d2;
                    cv_ar2 -= d3;
                }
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

// [P0-4] Lightweight companion kernel (~18 regs, STACK: 0) emitting the unit 4-seat opponent CV
// trace (opp_cv_scale = 1.0, uncontaminated by chance_cv4_tb and active even when opp_cv_scale=0)
// so trainers compute lagged cstar_opp = clip(-Cov(adv_raw, opp_cv_unit) / Var, 0, 1) cleanly.
__global__ void __launch_bounds__(128, 6) v72_opp_cv_unit_trace_kernel(
    RlSeatGaeV72Config cfg,
    RlSeatGaeV72Views v
) {
    const int g = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
    if (g >= cfg.games || v.opp_cv_unit_out_tb == nullptr) {
        return;
    }
    const Sz b = static_cast<Sz>(cfg.games);
    const bool use_qb4 = cfg.use_q_boost && (v.q_chosen_tb != nullptr) && cfg.qboost_4seat &&
        (v.v_exp4_rel_tb != nullptr) && (v.q_chosen4_rel_tb != nullptr);
    if (!use_qb4) {
        for (int t = 0; t < cfg.horizon; ++t) {
            v.opp_cv_unit_out_tb[static_cast<Sz>(t) * b + static_cast<Sz>(g)] = 0.0F;
        }
        return;
    }
    float ocv_gae0 = 0.0F;
    float ocv_gae1 = 0.0F;
    float ocv_gae2 = 0.0F;
    float ocv_gae3 = 0.0F;
    float ocv_ar0 = 0.0F;
    float ocv_ar1 = 0.0F;
    float ocv_ar2 = 0.0F;
    float ocv_ar3 = 0.0F;
    const float gl = cfg.gamma * cfg.gae_lambda;
    for (int t = cfg.horizon - 1; t >= 0; --t) {
        const Sz idx = static_cast<Sz>(t) * b + static_cast<Sz>(g);
        const bool is_valid = (v.valid_tb == nullptr) || (v.valid_tb[idx] != 0U);
        if (!is_valid) {
            v.opp_cv_unit_out_tb[idx] = 0.0F;
            continue;
        }
        if (v.term_done_tb != nullptr && v.term_done_tb[idx] != 0U) {
            ocv_gae0 = 0.0F;
            ocv_gae1 = 0.0F;
            ocv_gae2 = 0.0F;
            ocv_gae3 = 0.0F;
            ocv_ar0 = 0.0F;
            ocv_ar1 = 0.0F;
            ocv_ar2 = 0.0F;
            ocv_ar3 = 0.0F;
        }
        if (v.legal_count_tb != nullptr && v.legal_count_tb[idx] <= 1U) {
            v.opp_cv_unit_out_tb[idx] = 0.0F;
            continue;
        }
        const int act = static_cast<int>(v.actor_seat_tb[idx]) & 3;
        float cur_ar = ocv_ar3;
        float cur_gae = ocv_gae3;
        if (act == 0) {
            cur_ar = ocv_ar0;
            cur_gae = ocv_gae0;
        } else if (act == 1) {
            cur_ar = ocv_ar1;
            cur_gae = ocv_gae1;
        } else if (act == 2) {
            cur_ar = ocv_ar2;
            cur_gae = ocv_gae2;
        }
        const float unit_trace = cur_ar + gl * cur_gae;
        v.opp_cv_unit_out_tb[idx] = unit_trace;
        if (act == 0) {
            ocv_gae0 = unit_trace;
            ocv_ar0 = 0.0F;
        } else if (act == 1) {
            ocv_gae1 = unit_trace;
            ocv_ar1 = 0.0F;
        } else if (act == 2) {
            ocv_gae2 = unit_trace;
            ocv_ar2 = 0.0F;
        } else {
            ocv_gae3 = unit_trace;
            ocv_ar3 = 0.0F;
        }
        const float* ve4 = v.v_exp4_rel_tb + idx * 4U;
        const float* qc4 = v.q_chosen4_rel_tb + idx * 4U;
        const float d1 = qc4[1] - ve4[1];
        const float d2 = qc4[2] - ve4[2];
        const float d3 = qc4[3] - ve4[3];
        if (act == 0) {
            ocv_ar1 -= d1;
            ocv_ar2 -= d2;
            ocv_ar3 -= d3;
        } else if (act == 1) {
            ocv_ar2 -= d1;
            ocv_ar3 -= d2;
            ocv_ar0 -= d3;
        } else if (act == 2) {
            ocv_ar3 -= d1;
            ocv_ar0 -= d2;
            ocv_ar1 -= d3;
        } else {
            ocv_ar0 -= d1;
            ocv_ar1 -= d2;
            ocv_ar2 -= d3;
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

void launch_v72_compute_v_state_from_rk4(
    int batch,
    const float* v_rk4_act_b4,
    const float* lane_lambda_opt,
    V72UtilityMode utility_mode,
    float default_lambda,
    float* v_exp_out,
    cudaStream_t stream
) {
    if (batch <= 0 || v_rk4_act_b4 == nullptr || v_exp_out == nullptr) {
        return;
    }
    const unsigned int blks = static_cast<unsigned int>((batch + 255) / 256);
    v72_compute_v_state_from_rk4_kernel<<<blks, 256U, 0U, stream>>>(
        batch,
        v_rk4_act_b4,
        lane_lambda_opt,
        utility_mode,
        default_lambda,
        v_exp_out
    );
    ck_launch(cudaGetLastError(), "v72_compute_v_state_from_rk4");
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
    if (v.opp_cv_unit_out_tb != nullptr) {
        v72_opp_cv_unit_trace_kernel<<<blks, 128U, 0U, stream>>>(cfg, v);
        ck_launch(cudaGetLastError(), "v72_opp_cv_unit_trace");
    }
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
        const bool is_hero = (a.hero_mask == nullptr) || (a.hero_mask[g] != 0U);
        const bool is_tv_ho = a.mask_tv_heldout && rl_tv_is_heldout_lane(g, a.games);
        const bool elig = (!is_tv_ho && a.meta_pre[g].done == 0U && a.lc[g] >= 2U && is_hero);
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
    const int src_g =
        (a.lane_lambda_b != nullptr && a.fork_src_lane != nullptr) ? a.fork_src_lane[fi] : -1;
    const bool has_lane_lam = (src_g >= 0);
    const float lam = has_lane_lam ? a.lane_lambda_b[src_g] : a.uma_lambda;
    const V72PayoffVec pv = rl_payoff_vec_dev(a.utility_mode, lam, has_lane_lam);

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
    const int src_g =
        (a.lane_lambda_b != nullptr && a.fork_src_lane != nullptr) ? a.fork_src_lane[fi] : -1;
    const bool has_lane_lam = (src_g >= 0);
    const float lam = has_lane_lam ? a.lane_lambda_b[src_g] : a.uma_lambda;
    const V72PayoffVec pv = rl_payoff_vec_dev(a.utility_mode, lam, has_lane_lam);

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
    int g_lane = (a.games > 0) ? (g % a.games) : g;
    if (a.fork_src_lane != nullptr && a.fork_src_t != nullptr) {
        const int ft = a.fork_src_t[fi];
        const int sl = a.fork_src_lane[fi];
        if (sl < 0) {
            return;
        }
        g_lane = sl;
        if (ft == a.cur_t0) {
            g = sl;
        } else if (a.cur_t1 >= 0 && ft == a.cur_t1) {
            g = a.games + sl;
        } else {
            return;
        }
    }
    if (a.mask_tv_heldout && a.games > 0 && rl_tv_is_heldout_lane(g_lane, a.games)) {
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
        const float mb_mult = static_cast<float>((a.num_mb_critic > 0) ? a.num_mb_critic : 1);
        const float g_pair =
            (a.pair_weight * mb_mult / fmaxf(1.0F, static_cast<float>(a.num_forks))) *
            (pred_gap - true_gap);
        atomicAdd(&a.q_pair_grad_io[ib], g_pair);
        atomicAdd(&a.q_pair_grad_io[ia], -g_pair);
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
    const bool heldout = a.mask_tv_heldout &&
        rl_tv_is_heldout_lane(
                             b % ((a.games_stride > 0) ? a.games_stride : a.batch),
                             (a.games_stride > 0) ? a.games_stride : a.batch
        );
    const bool nonhero = (a.hero_mask != nullptr) && (a.hero_mask[b] == 0U);
    if (heldout || nonhero || lc < 2 || a.gauge_weight <= 0.0F || a.old_logp == nullptr) {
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
    if (a.mask_tv_heldout && a.games > 0 && rl_tv_is_heldout_lane(sl, a.games)) {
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
    const float mb_mult = static_cast<float>((a.num_mb_critic > 0) ? a.num_mb_critic : 1);
    const float g_reg =
        (a.regret_weight * mb_mult / fmaxf(1.0F, static_cast<float>(a.num_forks))) * h_grad;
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
// Lock-free flat-pool horizon-independent Bernoulli capture:
//   - Held-out calibration lanes ((g&7)==0): constant p_calib (VIF=1.00x, 0% length bias).
//   - Training lanes ((g&7)!=0): constant c_tv if uniform_train, else p_t = min(1.0, c_tv * w_t).
__global__ void __launch_bounds__(128, 4) v72_tv_capture_step_kernel(
    RlTvCaptureArgs a,
    RlTvV73CaptureExt ext
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = static_cast<int>(blockIdx.x) * 4 + warp;
    if (g >= a.games || a.pend_cap <= 0) {
        return;
    }

    const bool heldout_lane = rl_tv_is_heldout_lane(g, a.games);
    int slot_id = -1;
    std::uint8_t seat_v = 0U;
    int ch_v = 0;
    U32 off_v = 0U;

    if (lane == 0) {
        const mahcu::LaneRolloutMeta& mp = a.meta_pre_b[g];
        const bool is_hero = (a.hero_mask_b == nullptr) || (a.hero_mask_b[g] != 0U);
        const int lc = static_cast<int>(a.lc_b[g]);
        const int ch = static_cast<int>(a.chosen_idx_b[g]);
        if (is_hero && mp.done == 0U && lc >= 2 && ch >= 0 && ch < lc) {
            seat_v = static_cast<std::uint8_t>(mp.current_player & 3);
            ch_v = ch;
            off_v = a.offsets_b[g];

            float p_cap = 0.0F;
            if (heldout_lane) {
                p_cap = fminf(1.0F, fmaxf(0.0F, a.p_calib));
            } else if (a.uniform_train) {
                p_cap = fminf(1.0F, fmaxf(0.0F, a.c_tv));
            } else {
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
                    // Strictly public-state priority capped at w_t <= 8 (eliminates top_pi!=top_q
                    // Q_priv Winner's Curse selection bias and pending pool overflow).
                    w = fminf(w, 8.0F);
                }
                p_cap = fminf(1.0F, fmaxf(0.0F, a.c_tv * w));
            }

            const float u = philox_uniform_open(
                0U,
                static_cast<U32>(g),
                a.rng_step,
                a.rng_stream_id,
                a.rng_seed
            );
            if (u < p_cap) {
                // Non-underflowing atomicCAS pop from lock-free pool stack (capture-only phase).
                // Physically split held-out calib_free_stack prevents training overflow from
                // starving held-out ((g&7)==0) calibration captures.
                const bool split_pool =
                    (a.calib_free_stack != nullptr && a.d_calib_free_top != nullptr &&
                     a.calib_pend_cap > 0 && a.calib_pend_cap < a.pend_cap);
                int* const stack_ptr =
                    (heldout_lane && split_pool) ? a.calib_free_stack : a.free_stack;
                int* const top_ptr =
                    (heldout_lane && split_pool) ? a.d_calib_free_top : a.d_free_top;
                int cur_top = *top_ptr;
                while (cur_top > 0) {
                    const int prev = atomicCAS(top_ptr, cur_top, cur_top - 1);
                    if (prev == cur_top) {
                        slot_id = stack_ptr[cur_top - 1];
                        break;
                    }
                    cur_top = prev;
                }
                if (slot_id < 0 && a.d_pend_overflow != nullptr) {
                    atomicAdd(a.d_pend_overflow, 1U);
                }
            }
        }
    }

    slot_id = __shfl_sync(kFullMask, slot_id, 0);
    if (slot_id < 0 || slot_id >= a.pend_cap) {
        return;
    }
    const U32 off_b = __shfl_sync(kFullMask, off_v, 0);
    const int ch_b = __shfl_sync(kFullMask, ch_v, 0);
    const Sz su = static_cast<Sz>(slot_id);

    constexpr Sz kPrivFloats = static_cast<Sz>(kV72PrivWireFloats);
    constexpr int kPrivU32 = kV72PrivWireFloats / 2;
    const U32* src_tp =
        reinterpret_cast<const U32*>(a.tok_priv_b + static_cast<Sz>(g) * kPrivFloats);
    U32* dst_tp = reinterpret_cast<U32*>(a.pend_tok_priv + su * kPrivFloats);
    for (int idx = lane; idx < kPrivU32; idx += 32) {
        dst_tp[idx] = src_tp[idx];
    }
    if (ext.tok_ext_b != nullptr && ext.pend_tok_ext != nullptr) {
        constexpr Sz kExtFloats = static_cast<Sz>(kV72SeqLen * kV73TokExtCols);
        constexpr int kExtU32 = (kV72SeqLen * kV73TokExtCols) / 2;
        const U32* src_te =
            reinterpret_cast<const U32*>(ext.tok_ext_b + static_cast<Sz>(g) * kExtFloats);
        U32* dst_te = reinterpret_cast<U32*>(ext.pend_tok_ext + su * kExtFloats);
        for (int idx = lane; idx < kExtU32; idx += 32) {
            dst_te[idx] = src_te[idx];
        }
    }
    if (a.events_b != nullptr && a.pend_events != nullptr) {
        const int max_ev = (ext.max_events > 0) ? ext.max_events : kV72MaxEvents;
        const Sz ev_s = static_cast<Sz>(max_ev);
        const U32* src_ev = a.events_b + static_cast<Sz>(g) * ev_s;
        U32* dst_ev = a.pend_events + su * ev_s;
        for (int idx = lane; idx < max_ev; idx += 32) {
            dst_ev[idx] = src_ev[idx];
        }
    }
    if (lane < 16) {
        const Sz src_d = (static_cast<Sz>(off_b) + static_cast<Sz>(ch_b)) * 16U;
        a.pend_desc16[su * 16U + static_cast<Sz>(lane)] =
            a.desc_compact_c[src_d + static_cast<Sz>(lane)];
        if (ext.cand_feat_c != nullptr && ext.pend_cand_feat16 != nullptr) {
            ext.pend_cand_feat16[su * 16U + static_cast<Sz>(lane)] =
                ext.cand_feat_c[src_d + static_cast<Sz>(lane)];
        }
    }
    if (lane == 0) {
        if (a.event_lens_b != nullptr && a.pend_event_lens != nullptr) {
            a.pend_event_lens[su] = a.event_lens_b[g];
        }
        a.pend_seat[su] = seat_v;
        if (a.pend_lambda != nullptr) {
            a.pend_lambda[su] =
                (a.lane_lambda_b != nullptr) ? a.lane_lambda_b[g] : a.default_lambda;
        }
        a.pend_next[su] = a.pend_head[g];
        a.pend_head[g] = slot_id;
    }
}

// 1 warp (32 lanes) per game lane g (4 warps/CTA, STACK: 0).
// On hanchan completion, drains lane g's pending linked list into physically split train_ring
// ((g&7)!=0) or calib_ring ((g&7)==0) and returns every slot to free_stack.
__global__ void __launch_bounds__(128, 4) v72_tv_commit_completed_kernel(
    RlTvCommitArgs a,
    RlTvV73CommitExt ext
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = static_cast<int>(blockIdx.x) * 4 + warp;
    if (g >= a.games || a.pend_cap <= 0 || a.ring_cap <= 0) {
        return;
    }
    if (a.term_done_b[g] == 0U) {
        return;
    }
    const bool heldout_lane = rl_tv_is_heldout_lane(g, a.games);
    std::uint16_t* dst_tok = heldout_lane ? a.calib_tok_priv : a.ring_tok_priv;
    std::uint16_t* dst_te_arr = heldout_lane ? ext.calib_tok_ext : ext.ring_tok_ext;
    U32* dst_ev_arr = heldout_lane ? a.calib_events : a.ring_events;
    std::int32_t* dst_evl_arr = heldout_lane ? a.calib_event_lens : a.ring_event_lens;
    std::int8_t* dst_desc_arr = heldout_lane ? a.calib_desc16 : a.ring_desc16;
    std::uint16_t* dst_cf_arr = heldout_lane ? ext.calib_cand_feat16 : ext.ring_cand_feat16;
    std::uint8_t* dst_rk4_arr = heldout_lane ? a.calib_rank4_rel : a.ring_rank4_rel;
    float* dst_u_arr = heldout_lane ? a.calib_hero_u : a.ring_hero_u;
    float* dst_lam_arr = heldout_lane ? a.calib_lambda : a.ring_lambda;
    U32* dst_cursor = heldout_lane ? a.calib_write_cursor : a.ring_write_cursor;
    const int dst_cap = heldout_lane ? a.calib_cap : a.ring_cap;

    const std::uint8_t* rk_abs = a.term_rank4_abs_b + static_cast<Sz>(g) * 4U;
    int r0 = 0;
    int r1 = 0;
    int r2 = 0;
    int r3 = 0;
    int cur_slot = -1;
    if (lane == 0) {
        r0 = static_cast<int>(rk_abs[0]);
        r1 = static_cast<int>(rk_abs[1]);
        r2 = static_cast<int>(rk_abs[2]);
        r3 = static_cast<int>(rk_abs[3]);
        cur_slot = a.pend_head[g];
        a.pend_head[g] = -1;
    }
    cur_slot = __shfl_sync(kFullMask, cur_slot, 0);
    const auto rank_of = [&](int p) noexcept -> int {
        return (p == 0) ? r0 : ((p == 1) ? r1 : ((p == 2) ? r2 : r3));
    };

    while (cur_slot >= 0 && cur_slot < a.pend_cap) {
        const Sz su = static_cast<Sz>(cur_slot);
        int next_slot = -1;
        int dst_i = -1;
        if (lane == 0) {
            next_slot = a.pend_next[su];
            a.pend_next[su] = -1;
            if (dst_tok != nullptr && dst_cursor != nullptr && dst_cap > 0) {
                const U32 cur = atomicAdd(dst_cursor, 1U);
                if (a.gen_verified_cnt != nullptr) {
                    atomicAdd(a.gen_verified_cnt, 1U);
                }
                dst_i = static_cast<int>(cur % static_cast<U32>(dst_cap));
            }
        }
        next_slot = __shfl_sync(kFullMask, next_slot, 0);
        dst_i = __shfl_sync(kFullMask, dst_i, 0);

        if (dst_i >= 0) {
            const Sz du = static_cast<Sz>(dst_i);
            constexpr Sz kPrivFloats = static_cast<Sz>(kV72PrivWireFloats);
            constexpr int kPrivU32 = kV72PrivWireFloats / 2;
            const U32* src_tp = reinterpret_cast<const U32*>(a.pend_tok_priv + su * kPrivFloats);
            U32* dst_tp = reinterpret_cast<U32*>(dst_tok + du * kPrivFloats);
            for (int idx = lane; idx < kPrivU32; idx += 32) {
                dst_tp[idx] = src_tp[idx];
            }
            if (ext.pend_tok_ext != nullptr && dst_te_arr != nullptr) {
                constexpr Sz kExtFloats = static_cast<Sz>(kV72SeqLen * kV73TokExtCols);
                constexpr int kExtU32 = (kV72SeqLen * kV73TokExtCols) / 2;
                const U32* src_te =
                    reinterpret_cast<const U32*>(ext.pend_tok_ext + su * kExtFloats);
                U32* dst_te = reinterpret_cast<U32*>(dst_te_arr + du * kExtFloats);
                for (int idx = lane; idx < kExtU32; idx += 32) {
                    dst_te[idx] = src_te[idx];
                }
            }
            if (a.pend_events != nullptr && dst_ev_arr != nullptr) {
                const int max_ev = (ext.max_events > 0) ? ext.max_events : kV72MaxEvents;
                const Sz ev_s = static_cast<Sz>(max_ev);
                const U32* src_ev = a.pend_events + su * ev_s;
                U32* dst_ev = dst_ev_arr + du * ev_s;
                for (int idx = lane; idx < max_ev; idx += 32) {
                    dst_ev[idx] = src_ev[idx];
                }
            }
            if (lane < 16) {
                dst_desc_arr[du * 16U + static_cast<Sz>(lane)] =
                    a.pend_desc16[su * 16U + static_cast<Sz>(lane)];
                if (ext.pend_cand_feat16 != nullptr && dst_cf_arr != nullptr) {
                    dst_cf_arr[du * 16U + static_cast<Sz>(lane)] =
                        ext.pend_cand_feat16[su * 16U + static_cast<Sz>(lane)];
                }
            }
            if (lane == 0) {
                if (a.pend_event_lens != nullptr && dst_evl_arr != nullptr) {
                    dst_evl_arr[du] = a.pend_event_lens[su];
                }
                const bool use_slot_lam = a.has_multi_lambda && (a.pend_lambda != nullptr);
                const float lam = use_slot_lam ? a.pend_lambda[su] : a.uma_lambda;
                const V72PayoffVec pv = rl_payoff_vec_dev(a.utility_mode, lam, use_slot_lam);
                const int seat = static_cast<int>(a.pend_seat[su]) & 3;
                const int hrk = rank_of(seat);
                dst_u_arr[du] = rl_payoff_at(pv, hrk);
                if (dst_lam_arr != nullptr) {
                    dst_lam_arr[du] = lam;
                }
                for (int rel = 0; rel < 4; ++rel) {
                    dst_rk4_arr[du * 4U + static_cast<Sz>(rel)] =
                        static_cast<std::uint8_t>(rank_of((seat + rel) & 3));
                }
            }
        }
        __syncwarp(kFullMask);
        if (lane == 0) {
            const bool split_pool =
                (a.calib_free_stack != nullptr && a.d_calib_free_top != nullptr &&
                 a.calib_pend_cap > 0 && a.calib_pend_cap < a.pend_cap);
            int* const stack_ptr = (heldout_lane && split_pool) ? a.calib_free_stack : a.free_stack;
            int* const top_ptr = (heldout_lane && split_pool) ? a.d_calib_free_top : a.d_free_top;
            const int stack_cap = split_pool
                ? (heldout_lane ? a.calib_pend_cap : (a.pend_cap - a.calib_pend_cap))
                : a.pend_cap;
            const int pos = atomicAdd(top_ptr, 1);
            if (pos >= 0 && pos < stack_cap) {
                stack_ptr[pos] = cur_slot;
            }
        }
        cur_slot = next_slot;
    }
}

// 1 warp (32 lanes) per output minibatch sample i < batch_tv (4 warps/CTA, STACK: 0).
// Direct O(1) uniform draw from physically split ring (zero rejection loop, 0.00% leakage).
__global__ void __launch_bounds__(128, 4) v72_tv_gather_minibatch_kernel(
    RlTvGatherArgs a,
    RlTvV73GatherExt ext
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int i = static_cast<int>(blockIdx.x) * 4 + warp;
    if (i >= a.batch_tv || a.filled_verified <= 0 || a.ring_cap <= 0) {
        return;
    }
    int src_i = 0;
    if (lane == 0) {
        const U32 lim =
            static_cast<U32>((a.filled_verified < a.ring_cap) ? a.filled_verified : a.ring_cap);
        const U32 r = philox_u32(0U, static_cast<U32>(i), a.rng_step, a.rng_stream_id, a.rng_seed);
        src_i = static_cast<int>(r % lim);
    }
    src_i = __shfl_sync(kFullMask, src_i, 0);
    const Sz su = static_cast<Sz>(src_i);
    const Sz du = static_cast<Sz>(i);

    constexpr Sz kPrivFloats = static_cast<Sz>(kV72PrivWireFloats);
    constexpr int kPrivU32 = kV72PrivWireFloats / 2;
    const U32* src_tp = reinterpret_cast<const U32*>(a.ring_tok_priv + su * kPrivFloats);
    U32* dst_tp = reinterpret_cast<U32*>(a.out_tok_priv + du * kPrivFloats);
    for (int idx = lane; idx < kPrivU32; idx += 32) {
        dst_tp[idx] = src_tp[idx];
    }
    if (ext.ring_tok_ext != nullptr && ext.out_tok_ext != nullptr) {
        constexpr Sz kExtFloats = static_cast<Sz>(kV72SeqLen * kV73TokExtCols);
        constexpr int kExtU32 = (kV72SeqLen * kV73TokExtCols) / 2;
        const U32* src_te = reinterpret_cast<const U32*>(ext.ring_tok_ext + su * kExtFloats);
        U32* dst_te = reinterpret_cast<U32*>(ext.out_tok_ext + du * kExtFloats);
        for (int idx = lane; idx < kExtU32; idx += 32) {
            dst_te[idx] = src_te[idx];
        }
    }
    if (a.ring_events != nullptr && a.out_events != nullptr) {
        const int max_ev = (ext.max_events > 0) ? ext.max_events : kV72MaxEvents;
        const Sz ev_s = static_cast<Sz>(max_ev);
        const U32* src_ev = a.ring_events + su * ev_s;
        U32* dst_ev = a.out_events + du * ev_s;
        for (int idx = lane; idx < max_ev; idx += 32) {
            dst_ev[idx] = src_ev[idx];
        }
    }
    if (lane < 16) {
        a.out_desc16[du * 16U + static_cast<Sz>(lane)] =
            a.ring_desc16[su * 16U + static_cast<Sz>(lane)];
        if (ext.ring_cand_feat16 != nullptr && ext.out_cand_feat16 != nullptr) {
            ext.out_cand_feat16[du * 16U + static_cast<Sz>(lane)] =
                ext.ring_cand_feat16[su * 16U + static_cast<Sz>(lane)];
        }
    }
    if (lane == 0) {
        if (a.ring_event_lens != nullptr && a.out_event_lens != nullptr) {
            a.out_event_lens[du] = a.ring_event_lens[su];
        }
        a.out_offsets[du] = static_cast<U32>(i);
        a.out_lc[du] = 1U;
        a.out_q_tgt[du] = a.ring_hero_u[su];
        a.out_q_mask[du] = 1.0F;
        if (a.out_lambda != nullptr) {
            a.out_lambda[du] = (a.ring_lambda != nullptr) ? a.ring_lambda[su] : a.default_lambda;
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

__device__ __forceinline__ void tv_copy_u32_warp_u4(
    void* dst_raw,
    const void* src_raw,
    int n_u32,
    int lane
) noexcept {
    const std::uintptr_t da = reinterpret_cast<std::uintptr_t>(dst_raw);
    const std::uintptr_t sa = reinterpret_cast<std::uintptr_t>(src_raw);
    if (((da | sa) & static_cast<std::uintptr_t>(15U)) == 0U && (n_u32 & 3) == 0) {
        const int n_u4 = n_u32 >> 2;
        const auto* src4 = reinterpret_cast<const uint4*>(src_raw);
        auto* dst4 = reinterpret_cast<uint4*>(dst_raw);
        for (int idx = lane; idx < n_u4; idx += 32) {
            dst4[idx] = src4[idx];
        }
    } else {
        const auto* src1 = reinterpret_cast<const U32*>(src_raw);
        auto* dst1 = reinterpret_cast<U32*>(dst_raw);
        for (int idx = lane; idx < n_u32; idx += 32) {
            dst1[idx] = src1[idx];
        }
    }
}

__device__ __forceinline__ void tv_copy_16b_warp(
    void* dst_raw,
    const void* src_raw,
    int lane
) noexcept {
    const std::uintptr_t da = reinterpret_cast<std::uintptr_t>(dst_raw);
    const std::uintptr_t sa = reinterpret_cast<std::uintptr_t>(src_raw);
    if (((da | sa) & static_cast<std::uintptr_t>(15U)) == 0U) {
        if (lane == 0) {
            *reinterpret_cast<uint4*>(dst_raw) = *reinterpret_cast<const uint4*>(src_raw);
        }
    } else if (lane < 16) {
        reinterpret_cast<std::uint8_t*>(dst_raw)[lane] =
            reinterpret_cast<const std::uint8_t*>(src_raw)[lane];
    }
}

// Pass A: 1 thread per lane g scans t=0..T-1 in registers + coalesced [T, B] staging scratch
// (zero local arrays -> STACK: 0). Emits disjoint commit_jobs (pend->ring + direct rb->ring)
// and surviving save_jobs (rb->pend) with zero free_stack mutation during Pass A.
__global__ void __launch_bounds__(128, 4) v72_tv_plan_batched_kernel(
    RlTvBatchedConfig cfg,
    RlTvBatchedViews v
) {
    const int g = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
    if (g >= cfg.games || cfg.horizon <= 0 || cfg.pend_cap <= 0) {
        return;
    }

    const bool heldout_lane = rl_tv_is_heldout_lane(g, cfg.games);
    const std::uint8_t dst_is_calib_u8 = heldout_lane ? 1U : 0U;
    const int dst_cap = heldout_lane ? cfg.calib_cap : cfg.ring_cap;
    std::uint16_t* const dst_tok = heldout_lane ? v.calib_tok_priv : v.ring_tok_priv;
    U32* const dst_cursor = heldout_lane ? v.calib_write_cursor : v.ring_write_cursor;
    const bool ring_writable = (dst_tok != nullptr && dst_cursor != nullptr && dst_cap > 0);
    const bool can_capture =
        (v.meta_pre_tb != nullptr && v.lc_tb != nullptr && v.chosen_idx_tb != nullptr &&
         v.offsets_tb != nullptr);
    const bool can_commit = (v.term_done_tb != nullptr && v.term_rank4_abs_tb != nullptr);

    const Sz bu = static_cast<Sz>(cfg.games);
    const Sz gu = static_cast<Sz>(g);
    const Sz ccu = static_cast<Sz>(cfg.cap_cands);

    const int orig_old_head = (v.pend_head != nullptr) ? v.pend_head[g] : -1;
    int old_head = orig_old_head;
    int rb_cnt = 0;

    for (int t = 0; t < cfg.horizon; ++t) {
        const Sz tu = static_cast<Sz>(t);
        const Sz rb_idx = tu * bu + gu;
        if (v.valid_step_tb != nullptr && v.valid_step_tb[rb_idx] == 0U) {
            continue;
        }

        if (can_capture) {
            const mahcu::LaneRolloutMeta& mp = v.meta_pre_tb[rb_idx];
            const bool is_hero = (v.hero_mask_tb == nullptr) || (v.hero_mask_tb[rb_idx] != 0U);
            const int lc = static_cast<int>(v.lc_tb[rb_idx]);
            const int ch = static_cast<int>(v.chosen_idx_tb[rb_idx]);
            if (is_hero && mp.done == 0U && lc >= 2 && ch >= 0 && ch < lc) {
                const std::uint8_t seat_v = static_cast<std::uint8_t>(mp.current_player & 3);
                float p_cap = 0.0F;
                if (heldout_lane) {
                    p_cap = fminf(1.0F, fmaxf(0.0F, cfg.p_calib));
                } else if (cfg.uniform_train) {
                    p_cap = fminf(1.0F, fmaxf(0.0F, cfg.c_tv));
                } else {
                    const int hero = static_cast<int>(seat_v);
                    const std::uint8_t cw = (v.cat_win_tb != nullptr) ? v.cat_win_tb[rb_idx] : 0U;
                    const int cat = static_cast<int>(cw & 3U);
                    const bool win_legal = (cw & 0x80U) != 0U;
                    float w = 1.0F;
                    if (!win_legal) {
                        if (cat == 1) {
                            w += 7.0F;
                        } else if (cat == 2) {
                            w += 5.0F;
                        }
                        const std::uint8_t opp_m = static_cast<std::uint8_t>(
                            0xFU & ~(1U << static_cast<unsigned int>(hero))
                        );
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
                                    const std::int32_t gap = (hs >= mp.scores[p])
                                        ? (hs - mp.scores[p])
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
                        w = fminf(w, 8.0F);
                    }
                    p_cap = fminf(1.0F, fmaxf(0.0F, cfg.c_tv * w));
                }

                const float u = philox_uniform_open(
                    0U,
                    static_cast<U32>(g),
                    cfg.rng_step_base + static_cast<U64>(t),
                    cfg.rng_stream_id,
                    cfg.rng_seed
                );
                if (u < p_cap && rb_cnt < cfg.horizon) {
                    v.stage_t_seat[static_cast<Sz>(rb_cnt) * bu + gu] =
                        (static_cast<U32>(t) << 2U) | static_cast<U32>(seat_v & 3U);
                    ++rb_cnt;
                }
            }
        }

        if (can_commit && v.term_done_tb[rb_idx] != 0U) {
            int old_cnt = 0;
            if (v.pend_next != nullptr) {
                for (int cur = old_head; cur >= 0 && cur < cfg.pend_cap && old_cnt < cfg.pend_cap;
                     cur = v.pend_next[static_cast<Sz>(cur)]) {
                    ++old_cnt;
                }
            }
            const int total_cnt = old_cnt + rb_cnt;
            if (total_cnt > 0) {
                const std::uint8_t* const rk_abs = v.term_rank4_abs_tb + rb_idx * 4U;
                const int r0 = static_cast<int>(rk_abs[0]);
                const int r1 = static_cast<int>(rk_abs[1]);
                const int r2 = static_cast<int>(rk_abs[2]);
                const int r3 = static_cast<int>(rk_abs[3]);
                const auto rank_of = [&](int p) noexcept -> int {
                    return (p == 0) ? r0 : ((p == 1) ? r1 : ((p == 2) ? r2 : r3));
                };

                const U32 cnt_u = static_cast<U32>(total_cnt);
                U32 ring_base = 0U;
                if (ring_writable) {
                    ring_base = atomicAdd(dst_cursor, cnt_u);
                    if (v.gen_verified_cnt != nullptr) {
                        atomicAdd(v.gen_verified_cnt, cnt_u);
                    }
                }
                const U32 job_base = atomicAdd(&v.d_job_counts[0], cnt_u);
                const U32 max_cj = static_cast<U32>(cfg.max_commit_jobs);
                U32 emitted = 0U;

                int cur = old_head;
                for (int oi = 0; oi < old_cnt && cur >= 0 && cur < cfg.pend_cap; ++oi) {
                    const Sz su = static_cast<Sz>(cur);
                    const int next_slot = v.pend_next[su];
                    const U32 j_idx = job_base + emitted;
                    if (j_idx < max_cj) {
                        const bool use_slot_lam =
                            cfg.has_multi_lambda && (v.pend_lambda != nullptr);
                        const float lam = use_slot_lam ? v.pend_lambda[su] : cfg.uma_lambda;
                        const V72PayoffVec pv =
                            rl_payoff_vec_dev(cfg.utility_mode, lam, use_slot_lam);
                        const int seat =
                            (v.pend_seat != nullptr) ? (static_cast<int>(v.pend_seat[su]) & 3) : 0;
                        const int hrk = rank_of(seat);
                        const U32 rk4_p = static_cast<U32>(hrk & 0xFF) |
                            (static_cast<U32>(rank_of((seat + 1) & 3) & 0xFF) << 8U) |
                            (static_cast<U32>(rank_of((seat + 2) & 3) & 0xFF) << 16U) |
                            (static_cast<U32>(rank_of((seat + 3) & 3) & 0xFF) << 24U);
                        RlTvCommitJob& dst = v.commit_jobs[j_idx];
                        dst.src_idx = static_cast<U32>(cur);
                        dst.dst_pos = ring_base + emitted;
                        dst.cand_src_idx = 0U;
                        dst.rk4_packed = rk4_p;
                        dst.hero_u = rl_payoff_at(pv, hrk);
                        dst.lambda_val = lam;
                        dst.src_is_rb = 0U;
                        dst.dst_is_calib = dst_is_calib_u8;
                        dst.skip_ring_write = ring_writable ? 0U : 1U;
                        dst.pad0 = 0U;
                        dst.pad1 = 0U;
                    }
                    ++emitted;
                    cur = next_slot;
                }
                old_head = -1;

                const bool use_rb_lam = cfg.has_multi_lambda &&
                    (v.lane_lambda_b != nullptr || v.pend_lambda != nullptr);
                const float rb_lam = use_rb_lam
                    ? ((v.lane_lambda_b != nullptr) ? v.lane_lambda_b[g] : cfg.default_lambda)
                    : cfg.uma_lambda;
                const V72PayoffVec pv_rb = rl_payoff_vec_dev(cfg.utility_mode, rb_lam, use_rb_lam);
                for (int k = 0; k < rb_cnt; ++k) {
                    const U32 packed = v.stage_t_seat[static_cast<Sz>(k) * bu + gu];
                    const U32 cap_t = packed >> 2U;
                    const int rb_seat = static_cast<int>(packed & 3U);
                    const Sz cap_rb_idx = static_cast<Sz>(cap_t) * bu + gu;
                    const U32 cand_idx = static_cast<U32>(
                        static_cast<Sz>(cap_t) * ccu + static_cast<Sz>(v.offsets_tb[cap_rb_idx]) +
                        static_cast<Sz>(v.chosen_idx_tb[cap_rb_idx])
                    );
                    const U32 j_idx = job_base + emitted;
                    if (j_idx < max_cj) {
                        const int rb_hrk = rank_of(rb_seat);
                        const U32 rb_rk4_p = static_cast<U32>(rb_hrk & 0xFF) |
                            (static_cast<U32>(rank_of((rb_seat + 1) & 3) & 0xFF) << 8U) |
                            (static_cast<U32>(rank_of((rb_seat + 2) & 3) & 0xFF) << 16U) |
                            (static_cast<U32>(rank_of((rb_seat + 3) & 3) & 0xFF) << 24U);
                        RlTvCommitJob& rb_dst = v.commit_jobs[j_idx];
                        rb_dst.src_idx = static_cast<U32>(cap_rb_idx);
                        rb_dst.dst_pos = ring_base + emitted;
                        rb_dst.cand_src_idx = cand_idx;
                        rb_dst.rk4_packed = rb_rk4_p;
                        rb_dst.hero_u = rl_payoff_at(pv_rb, rb_hrk);
                        rb_dst.lambda_val = rb_lam;
                        rb_dst.src_is_rb = 1U;
                        rb_dst.dst_is_calib = dst_is_calib_u8;
                        rb_dst.skip_ring_write = ring_writable ? 0U : 1U;
                        rb_dst.pad0 = 0U;
                        rb_dst.pad1 = 0U;
                    }
                    ++emitted;
                }
                rb_cnt = 0;
            }
        }
    }

    if (old_head != orig_old_head && v.pend_head != nullptr) {
        v.pend_head[g] = old_head;
    }
    if (rb_cnt > 0) {
        const bool split_pool =
            (v.calib_free_stack != nullptr && v.d_calib_free_top != nullptr &&
             cfg.calib_pend_cap > 0 && cfg.calib_pend_cap < cfg.pend_cap);
        const U32 cnt_u = static_cast<U32>(rb_cnt);
        const U32 save_base = atomicAdd(&v.d_job_counts[1], cnt_u);
        const U32 max_sj = static_cast<U32>(cfg.max_save_jobs);
        if (save_base < max_sj) {
            const U32 avail = max_sj - save_base;
            const U32 emit_cnt = (cnt_u < avail) ? cnt_u : avail;
            const U32 pool_base =
                atomicAdd(&v.d_job_counts[(heldout_lane && split_pool) ? 3 : 2], emit_cnt);
            for (U32 sk = 0U; sk < emit_cnt; ++sk) {
                const U32 s_idx = save_base + sk;
                const U32 spacked = v.stage_t_seat[static_cast<Sz>(sk) * bu + gu];
                const U32 scap_t = spacked >> 2U;
                const std::uint8_t sseat = static_cast<std::uint8_t>(spacked & 3U);
                const Sz scap_rb_idx = static_cast<Sz>(scap_t) * bu + gu;
                const U32 scand_idx = static_cast<U32>(
                    static_cast<Sz>(scap_t) * ccu + static_cast<Sz>(v.offsets_tb[scap_rb_idx]) +
                    static_cast<Sz>(v.chosen_idx_tb[scap_rb_idx])
                );
                RlTvSaveJob& sdst = v.save_jobs[s_idx];
                sdst.rb_idx = static_cast<U32>(scap_rb_idx);
                sdst.cand_src_idx = scand_idx;
                sdst.pool_rank = pool_base + sk;
                sdst.lane_g = static_cast<U32>(g);
                sdst.actor_seat = sseat;
                sdst.is_calib = dst_is_calib_u8;
                sdst.pad0 = 0U;
                sdst.pad1 = 0U;
            }
        }
    }
}

// Pass B1: 8 warps/CTA grid-stride loop over commit_jobs[0..n_commit-1] (zero host sync, STACK: 0).
// Copies pend/rb -> ring/calib using coalesced 128-bit uint4 transactions, skips overwritten wrapped
// positions for guaranteed zero WAW hazards, and pushes drained pend slots back onto free_stack.
__global__ void __launch_bounds__(256, 4) v72_tv_exec_commit_uint4_kernel(
    RlTvBatchedConfig cfg,
    RlTvBatchedViews v
) {
    const int warp_in_blk = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const U32 warp_global = static_cast<U32>(blockIdx.x) * 8U + static_cast<U32>(warp_in_blk);
    const U32 warp_stride = static_cast<U32>(gridDim.x) * 8U;

    const U32 raw_n = v.d_job_counts[0];
    const U32 cap_n = static_cast<U32>(cfg.max_commit_jobs);
    const U32 n_jobs = (raw_n < cap_n) ? raw_n : cap_n;
    if (n_jobs == 0U) {
        return;
    }

    const U32 train_end_pos = (v.ring_write_cursor != nullptr) ? *v.ring_write_cursor : 0U;
    const U32 calib_end_pos = (v.calib_write_cursor != nullptr) ? *v.calib_write_cursor : 0U;
    const int max_ev = (cfg.max_events > 0) ? cfg.max_events : kV72MaxEvents;
    const Sz ev_s = static_cast<Sz>(max_ev);
    constexpr Sz kPrivFloats = static_cast<Sz>(kV72PrivWireFloats);
    constexpr int kPrivU32 = kV72PrivWireFloats / 2;
    constexpr Sz kExtFloats = static_cast<Sz>(kV72SeqLen * kV73TokExtCols);
    constexpr int kExtU32 = (kV72SeqLen * kV73TokExtCols) / 2;
    constexpr int kCfU32 = kV73CandFeatCols / 2;
    const bool split_pool =
        (v.calib_free_stack != nullptr && v.d_calib_free_top != nullptr && cfg.calib_pend_cap > 0 &&
         cfg.calib_pend_cap < cfg.pend_cap);

    for (U32 j = warp_global; j < n_jobs; j += warp_stride) {
        const RlTvCommitJob* const jp = v.commit_jobs + j;
        const U32 src_idx = jp->src_idx;
        const U32 dst_pos = jp->dst_pos;
        const U32 cand_src_idx = jp->cand_src_idx;
        const U32 rk4_p = jp->rk4_packed;
        const float hero_u = jp->hero_u;
        const float lam = jp->lambda_val;
        const bool src_is_rb = (jp->src_is_rb != 0U);
        const bool dst_is_calib = (jp->dst_is_calib != 0U);
        const bool skip_ring = (jp->skip_ring_write != 0U);

        const int dst_cap = dst_is_calib ? cfg.calib_cap : cfg.ring_cap;
        const U32 end_pos = dst_is_calib ? calib_end_pos : train_end_pos;
        const bool do_write =
            !skip_ring && (dst_cap > 0) && ((end_pos - dst_pos) <= static_cast<U32>(dst_cap));

        if (do_write) {
            const Sz su = static_cast<Sz>(src_idx);
            const Sz du = static_cast<Sz>(dst_pos % static_cast<U32>(dst_cap));

            std::uint16_t* const dst_tok = dst_is_calib ? v.calib_tok_priv : v.ring_tok_priv;
            std::uint16_t* const dst_te = dst_is_calib ? v.calib_tok_ext : v.ring_tok_ext;
            U32* const dst_ev = dst_is_calib ? v.calib_events : v.ring_events;
            std::int32_t* const dst_evl = dst_is_calib ? v.calib_event_lens : v.ring_event_lens;
            std::int8_t* const dst_desc = dst_is_calib ? v.calib_desc16 : v.ring_desc16;
            std::uint16_t* const dst_cf = dst_is_calib ? v.calib_cand_feat16 : v.ring_cand_feat16;
            std::uint8_t* const dst_rk4 = dst_is_calib ? v.calib_rank4_rel : v.ring_rank4_rel;
            float* const dst_u = dst_is_calib ? v.calib_hero_u : v.ring_hero_u;
            float* const dst_lam = dst_is_calib ? v.calib_lambda : v.ring_lambda;

            const std::uint16_t* const src_tok = src_is_rb ? v.tok_priv_tb : v.pend_tok_priv;
            const std::uint16_t* const src_te = src_is_rb ? v.tok_ext_tb : v.pend_tok_ext;
            const U32* const src_ev = src_is_rb ? v.events_tb : v.pend_events;
            const std::int32_t* const src_evl = src_is_rb ? v.event_lens_tb : v.pend_event_lens;
            const std::int8_t* const src_desc = src_is_rb ? v.desc_compact_tc : v.pend_desc16;
            const std::uint16_t* const src_cf = src_is_rb ? v.cand_feat_tc : v.pend_cand_feat16;
            const Sz csu = src_is_rb ? static_cast<Sz>(cand_src_idx) : su;

            if (src_tok != nullptr && dst_tok != nullptr) {
                tv_copy_u32_warp_u4(
                    dst_tok + du * kPrivFloats,
                    src_tok + su * kPrivFloats,
                    kPrivU32,
                    lane
                );
            }
            if (src_te != nullptr && dst_te != nullptr) {
                tv_copy_u32_warp_u4(
                    dst_te + du * kExtFloats,
                    src_te + su * kExtFloats,
                    kExtU32,
                    lane
                );
            }
            if (src_ev != nullptr && dst_ev != nullptr) {
                tv_copy_u32_warp_u4(dst_ev + du * ev_s, src_ev + su * ev_s, max_ev, lane);
            }
            if (src_desc != nullptr && dst_desc != nullptr) {
                tv_copy_16b_warp(dst_desc + du * 16U, src_desc + csu * 16U, lane);
            }
            if (src_cf != nullptr && dst_cf != nullptr) {
                tv_copy_u32_warp_u4(
                    dst_cf + du * static_cast<Sz>(kV73CandFeatCols),
                    src_cf + csu * static_cast<Sz>(kV73CandFeatCols),
                    kCfU32,
                    lane
                );
            }
            if (lane == 0) {
                if (src_evl != nullptr && dst_evl != nullptr) {
                    dst_evl[du] = src_evl[su];
                }
                if (dst_u != nullptr) {
                    dst_u[du] = hero_u;
                }
                if (dst_lam != nullptr) {
                    dst_lam[du] = lam;
                }
                if (dst_rk4 != nullptr) {
                    dst_rk4[du * 4U + 0U] = static_cast<std::uint8_t>(rk4_p & 0xFFU);
                    dst_rk4[du * 4U + 1U] = static_cast<std::uint8_t>((rk4_p >> 8U) & 0xFFU);
                    dst_rk4[du * 4U + 2U] = static_cast<std::uint8_t>((rk4_p >> 16U) & 0xFFU);
                    dst_rk4[du * 4U + 3U] = static_cast<std::uint8_t>((rk4_p >> 24U) & 0xFFU);
                }
            }
        }

        if (!src_is_rb) {
            __syncwarp(kFullMask);
            if (lane == 0 && src_idx < static_cast<U32>(cfg.pend_cap)) {
                if (v.pend_next != nullptr) {
                    v.pend_next[static_cast<Sz>(src_idx)] = -1;
                }
                int* const stack_ptr =
                    (dst_is_calib && split_pool) ? v.calib_free_stack : v.free_stack;
                int* const top_ptr =
                    (dst_is_calib && split_pool) ? v.d_calib_free_top : v.d_free_top;
                const int stack_cap = split_pool
                    ? (dst_is_calib ? cfg.calib_pend_cap : (cfg.pend_cap - cfg.calib_pend_cap))
                    : cfg.pend_cap;
                if (stack_ptr != nullptr && top_ptr != nullptr && stack_cap > 0) {
                    const int pos = atomicAdd(top_ptr, 1);
                    if (pos >= 0 && pos < stack_cap) {
                        stack_ptr[pos] = static_cast<int>(src_idx);
                    }
                }
            }
        }
    }
}

// Pass B2: 8 warps/CTA grid-stride loop over surviving save_jobs[0..n_save-1] (STACK: 0).
// Runs after Pass B1 on the same stream so all drained slots are already back on free_stack.
// Zero-atomic pop-only indexed free_stack read + coalesced uint4 rb->pend copy + list prepend.
__global__ void __launch_bounds__(256, 4) v72_tv_exec_save_uint4_kernel(
    RlTvBatchedConfig cfg,
    RlTvBatchedViews v
) {
    const int warp_in_blk = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const U32 warp_global = static_cast<U32>(blockIdx.x) * 8U + static_cast<U32>(warp_in_blk);
    const U32 warp_stride = static_cast<U32>(gridDim.x) * 8U;

    const U32 raw_n = v.d_job_counts[1];
    const U32 cap_n = static_cast<U32>(cfg.max_save_jobs);
    const U32 n_jobs = (raw_n < cap_n) ? raw_n : cap_n;
    if (n_jobs == 0U || cfg.pend_cap <= 0) {
        return;
    }

    const int max_ev = (cfg.max_events > 0) ? cfg.max_events : kV72MaxEvents;
    const Sz ev_s = static_cast<Sz>(max_ev);
    constexpr Sz kPrivFloats = static_cast<Sz>(kV72PrivWireFloats);
    constexpr int kPrivU32 = kV72PrivWireFloats / 2;
    constexpr Sz kExtFloats = static_cast<Sz>(kV72SeqLen * kV73TokExtCols);
    constexpr int kExtU32 = (kV72SeqLen * kV73TokExtCols) / 2;
    constexpr int kCfU32 = kV73CandFeatCols / 2;
    const bool split_pool =
        (v.calib_free_stack != nullptr && v.d_calib_free_top != nullptr && cfg.calib_pend_cap > 0 &&
         cfg.calib_pend_cap < cfg.pend_cap);
    const int train_cap = split_pool ? (cfg.pend_cap - cfg.calib_pend_cap) : cfg.pend_cap;
    const int raw_train_top = (v.d_free_top != nullptr) ? *v.d_free_top : 0;
    const int train_base_top = (raw_train_top < train_cap) ? raw_train_top : train_cap;
    const int raw_calib_top =
        (split_pool && v.d_calib_free_top != nullptr) ? *v.d_calib_free_top : 0;
    const int calib_base_top =
        (raw_calib_top < cfg.calib_pend_cap) ? raw_calib_top : cfg.calib_pend_cap;

    for (U32 j = warp_global; j < n_jobs; j += warp_stride) {
        const RlTvSaveJob* const sp = v.save_jobs + j;
        const U32 rb_idx = sp->rb_idx;
        const U32 cand_src_idx = sp->cand_src_idx;
        const U32 pr = sp->pool_rank;
        const U32 lane_g = sp->lane_g;
        const std::uint8_t seat_v = sp->actor_seat;
        const bool heldout_lane = (sp->is_calib != 0U);

        int slot_id = -1;
        if (lane == 0) {
            const bool use_calib = heldout_lane && split_pool;
            const int* const stack_ptr = use_calib ? v.calib_free_stack : v.free_stack;
            const int base_top = use_calib ? calib_base_top : train_base_top;
            if (stack_ptr != nullptr && base_top > 0 && pr < static_cast<U32>(base_top)) {
                slot_id = stack_ptr[base_top - 1 - static_cast<int>(pr)];
            }
            if (slot_id < 0 && v.d_pend_overflow != nullptr) {
                atomicAdd(v.d_pend_overflow, 1U);
            }
        }
        slot_id = __shfl_sync(kFullMask, slot_id, 0);
        if (slot_id < 0 || slot_id >= cfg.pend_cap) {
            continue;
        }

        const Sz su = static_cast<Sz>(slot_id);
        const Sz ru = static_cast<Sz>(rb_idx);
        const Sz cu = static_cast<Sz>(cand_src_idx);

        if (v.tok_priv_tb != nullptr && v.pend_tok_priv != nullptr) {
            tv_copy_u32_warp_u4(
                v.pend_tok_priv + su * kPrivFloats,
                v.tok_priv_tb + ru * kPrivFloats,
                kPrivU32,
                lane
            );
        }
        if (v.tok_ext_tb != nullptr && v.pend_tok_ext != nullptr) {
            tv_copy_u32_warp_u4(
                v.pend_tok_ext + su * kExtFloats,
                v.tok_ext_tb + ru * kExtFloats,
                kExtU32,
                lane
            );
        }
        if (v.events_tb != nullptr && v.pend_events != nullptr) {
            tv_copy_u32_warp_u4(v.pend_events + su * ev_s, v.events_tb + ru * ev_s, max_ev, lane);
        }
        if (v.desc_compact_tc != nullptr && v.pend_desc16 != nullptr) {
            tv_copy_16b_warp(v.pend_desc16 + su * 16U, v.desc_compact_tc + cu * 16U, lane);
        }
        if (v.cand_feat_tc != nullptr && v.pend_cand_feat16 != nullptr) {
            tv_copy_u32_warp_u4(
                v.pend_cand_feat16 + su * static_cast<Sz>(kV73CandFeatCols),
                v.cand_feat_tc + cu * static_cast<Sz>(kV73CandFeatCols),
                kCfU32,
                lane
            );
        }
        if (lane == 0) {
            if (v.event_lens_tb != nullptr && v.pend_event_lens != nullptr) {
                v.pend_event_lens[su] = v.event_lens_tb[ru];
            }
            if (v.pend_seat != nullptr) {
                v.pend_seat[su] = seat_v;
            }
            if (v.pend_lambda != nullptr) {
                v.pend_lambda[su] =
                    (v.lane_lambda_b != nullptr) ? v.lane_lambda_b[lane_g] : cfg.default_lambda;
            }
            if (v.pend_head != nullptr && v.pend_next != nullptr &&
                lane_g < static_cast<U32>(cfg.games)) {
                const int prev_head = atomicExch(&v.pend_head[lane_g], slot_id);
                v.pend_next[su] = prev_head;
            }
        }
    }
}

// Pass B3: 1-thread stack-top decrement after pop-only Pass B2 (STACK: 0).
__global__ void __launch_bounds__(32, 1) v72_tv_finalize_save_top_kernel(
    RlTvBatchedConfig cfg,
    RlTvBatchedViews v
) {
    if (blockIdx.x != 0U || threadIdx.x != 0U) {
        return;
    }
    const bool split_pool =
        (v.calib_free_stack != nullptr && v.d_calib_free_top != nullptr && cfg.calib_pend_cap > 0 &&
         cfg.calib_pend_cap < cfg.pend_cap);
    if (v.d_free_top != nullptr) {
        const int train_cap = split_pool ? (cfg.pend_cap - cfg.calib_pend_cap) : cfg.pend_cap;
        const int raw_top = *v.d_free_top;
        const int base_top = (raw_top < train_cap) ? raw_top : train_cap;
        const U32 popped = v.d_job_counts[2];
        *v.d_free_top = (base_top > 0 && popped < static_cast<U32>(base_top))
            ? (base_top - static_cast<int>(popped))
            : 0;
    }
    if (split_pool && v.d_calib_free_top != nullptr) {
        const int raw_top = *v.d_calib_free_top;
        const int base_top = (raw_top < cfg.calib_pend_cap) ? raw_top : cfg.calib_pend_cap;
        const U32 popped = v.d_job_counts[3];
        *v.d_calib_free_top = (base_top > 0 && popped < static_cast<U32>(base_top))
            ? (base_top - static_cast<int>(popped))
            : 0;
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

// ADR-V72-038 VR-2: Unified 21x21 Score-Weighted Lagged-Ridge Gram Accumulator +
// Zero-Bias Imaginary-Deal Inter-Kyoku Value & Scatter Kernels (ALL STACK: 0!)

// 1 warp (32 threads) per game: lanes 0..K-1 (K=20 or 21) track the exact backward Semi-MDP trace
// of delta_ch[c] in registers (ZERO stack arrays!), subtract dot(w_lag_cur, X_t) to recover the
// exact un-VR2'd target (or DR residual), and accumulate actor score-variance-weighted FP64 Gram.
__global__ void __launch_bounds__(kThreads, 2) v72_aivat_rl_accum_gram_kernel(RlAivatGramArgs a) {
    const int warp_in_blk = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = static_cast<int>(blockIdx.x) * kWarpsPerBlk + warp_in_blk;
    if (g >= a.games) {
        return;
    }

    const int K = (a.num_channels > 0 && a.num_channels <= kV72Vr2RidgeDim) ? a.num_channels
                                                                            : kV72AivatChannels;
    const Sz ku = static_cast<Sz>(K);

    __shared__ double s_xtx[kWarpsPerBlk][kV72Vr2RidgeDim][kV72Vr2RidgeDim];
    __shared__ double s_xty[kWarpsPerBlk][kV72Vr2RidgeDim];
    __shared__ double s_cnt[kWarpsPerBlk];

    if (lane < K) {
        for (int j = 0; j < K; ++j) {
            s_xtx[warp_in_blk][lane][j] = 0.0;
        }
        s_xty[warp_in_blk][lane] = 0.0;
    }
    if (lane == 0) {
        s_cnt[warp_in_blk] = 0.0;
    }

    const Sz b = static_cast<Sz>(a.games);
    const float w_c = (lane < K && a.w_lag20_cur != nullptr) ? a.w_lag20_cur[lane] : 0.0F;
    const float decay = a.gamma * a.gae_lambda;
    float tr0 = 0.0F;
    float tr1 = 0.0F;
    float tr2 = 0.0F;
    float tr3 = 0.0F;
    float ar0 = 0.0F;
    float ar1 = 0.0F;
    float ar2 = 0.0F;
    float ar3 = 0.0F;

    for (int t = a.horizon - 1; t >= 0; --t) {
        const Sz idx = static_cast<Sz>(t) * b + static_cast<Sz>(g);
        const bool is_valid = (a.valid_tb == nullptr) || (a.valid_tb[idx] != 0U);
        if (!is_valid) {
            continue;
        }
        const bool is_term = (a.term_done_tb != nullptr) && (a.term_done_tb[idx] != 0U);
        if (is_term) {
            tr0 = 0.0F;
            tr1 = 0.0F;
            tr2 = 0.0F;
            tr3 = 0.0F;
            ar0 = 0.0F;
            ar1 = 0.0F;
            ar2 = 0.0F;
            ar3 = 0.0F;
        }
        const int act = static_cast<int>(a.actor_seat_tb[idx]) & 3;
        float x_c = 0.0F;
        if (lane < K) {
            const Sz base = idx * 4U * ku;
            ar0 += a.delta_ch_tb4x20[base + 0U * ku + static_cast<Sz>(lane)];
            ar1 += a.delta_ch_tb4x20[base + 1U * ku + static_cast<Sz>(lane)];
            ar2 += a.delta_ch_tb4x20[base + 2U * ku + static_cast<Sz>(lane)];
            ar3 += a.delta_ch_tb4x20[base + 3U * ku + static_cast<Sz>(lane)];
            const float cur_ar = (act == 0) ? ar0 : ((act == 1) ? ar1 : ((act == 2) ? ar2 : ar3));
            const float cur_tr = (act == 0) ? tr0 : ((act == 1) ? tr1 : ((act == 2) ? tr2 : tr3));
            x_c = cur_ar + decay * cur_tr;
            if (act == 0) {
                tr0 = x_c;
                ar0 = 0.0F;
            } else if (act == 1) {
                tr1 = x_c;
                ar1 = 0.0F;
            } else if (act == 2) {
                tr2 = x_c;
                ar2 = 0.0F;
            } else {
                tr3 = x_c;
                ar3 = 0.0F;
            }
        }
        const float aivat_trace = warp_sum(w_c * x_c);
        const bool is_hero = (a.hero_mask_tb == nullptr) || (a.hero_mask_tb[idx] != 0U);
        const double omega =
            (a.score_wt_tb != nullptr) ? static_cast<double>(fmaxf(0.0F, a.score_wt_tb[idx])) : 1.0;
        if (is_hero && omega > 0.0) {
            float target_adv = a.adv_out_tb[idx] - aivat_trace;
            if (a.q_chosen_tb != nullptr && a.v_exp_tb != nullptr && a.dr_alpha_q > 0.0F) {
                const int cat =
                    (a.cat_win_tb != nullptr) ? static_cast<int>(a.cat_win_tb[idx] & 3U) : 0;
                const float w_q =
                    a.dr_use_cstar ? fminf(a.dr_alpha_q, a.dr_cstar_cat[cat]) : a.dr_alpha_q;
                if (w_q > 0.0F) {
                    float a_q_ch = a.q_chosen_tb[idx] - a.v_exp_tb[idx];
                    if (a.dr_adv_clip > 0.0F) {
                        a_q_ch = fminf(a.dr_adv_clip, fmaxf(-a.dr_adv_clip, a_q_ch));
                    }
                    target_adv -= w_q * a_q_ch;
                }
            }
            const double w_xd = (lane < K) ? (omega * static_cast<double>(x_c)) : 0.0;
            for (int j = 0; j < K; ++j) {
                const float xj = __shfl_sync(kFullMask, x_c, j);
                if (lane < K) {
                    s_xtx[warp_in_blk][lane][j] += w_xd * static_cast<double>(xj);
                }
            }
            if (lane < K) {
                s_xty[warp_in_blk][lane] += w_xd * static_cast<double>(-target_adv);
            }
            if (lane == 0) {
                s_cnt[warp_in_blk] += omega;
            }
        }
    }

    if (lane < K) {
        for (int j = 0; j < K; ++j) {
            const double v_ij = s_xtx[warp_in_blk][lane][j];
            if (v_ij != 0.0) {
                atomicAdd(a.out_gram421 + lane * K + j, v_ij);
            }
        }
        const double v_y = s_xty[warp_in_blk][lane];
        if (v_y != 0.0) {
            atomicAdd(a.out_gram421 + K * K + lane, v_y);
        }
    }
    if (lane == 0 && s_cnt[warp_in_blk] > 0.0) {
        atomicAdd(a.out_gram421 + K * K + K, s_cnt[warp_in_blk]);
    }
}

__global__ void __launch_bounds__(256, 4) v72_imag_deal_stamp_lambda_kernel(
    RlImagDealStampLambdaArgs a
) {
    const int k = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (k >= a.count) {
        return;
    }
    const int g = a.kd_g[k];
    const int raw_lid = static_cast<int>(a.lane_lid_b[g]);
    const int lid = (raw_lid < 0) ? 0 : ((raw_lid > 4) ? 4 : raw_lid);
    const float lnorm = fminf(1.5F, fmaxf(0.0F, a.lane_lambda_b[g] * (1.0F / 12.0F)));
    const std::uint16_t one_u16 = __bfloat16_as_ushort(__float2bfloat16(1.0F));
    const std::uint16_t zero_u16 = __bfloat16_as_ushort(__float2bfloat16(0.0F));
    const std::uint16_t val_u16 = __bfloat16_as_ushort(__float2bfloat16(lnorm));
    std::uint16_t* r_priv = a.tok_priv_bf16 +
        (static_cast<Sz>(k) * static_cast<Sz>(kV72SeqLen) + 38U) *
            static_cast<Sz>(kV72PrivWireWidth);
    // Zero-all then indexed store avoids nvcc/ptxas 12.9 sm_90a VIMNMX.RELU predicate clobber.
#pragma unroll
    for (int i = 0; i < 5; ++i) {
        r_priv[81 + i] = zero_u16;
    }
    r_priv[81 + lid] = one_u16;
    r_priv[86] = val_u16;
}

__global__ void __launch_bounds__(256, 4) v72_imag_deal_accum_val_kernel(RlImagDealAccumValArgs a) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i >= a.chunk) {
        return;
    }
    const int k = a.offset + i;
    const int dealer = static_cast<int>(a.kd_dealer[k]) & 3;
    const bool has_lane_lam = (a.lane_lambda_b != nullptr);
    const float lam = has_lane_lam ? a.lane_lambda_b[a.kd_g[k]] : a.uma_lambda;
    const V72PayoffVec pv = rl_payoff_vec_dev(a.utility_mode, lam, has_lane_lam);
    const float* lg_base = a.rank4_logits + static_cast<Sz>(i) * 16U;
#pragma unroll
    for (int rel = 0; rel < 4; ++rel) {
        const float* lg = lg_base + static_cast<Sz>(rel) * 4U;
        const float m = fmaxf(fmaxf(lg[0], lg[1]), fmaxf(lg[2], lg[3]));
        const float e0 = expf(lg[0] - m);
        const float e1 = expf(lg[1] - m);
        const float e2 = expf(lg[2] - m);
        const float e3 = expf(lg[3] - m);
        const float inv = 1.0F / fmaxf(e0 + e1 + e2 + e3, 1.0e-12F);
        const float val = (e0 * pv.u[0] + e1 * pv.u[1] + e2 * pv.u[2] + e3 * pv.u[3]) * inv;
        const int abs_p = (dealer + rel) & 3;
        const Sz out_idx = static_cast<Sz>(k) * 4U + static_cast<Sz>(abs_p);
        if (a.is_real) {
            a.v_real_out[out_idx] = val;
        } else {
            a.v_imag_sum_io[out_idx] += val;
        }
    }
}

__global__ void __launch_bounds__(256, 4) v72_imag_deal_scatter_cv_kernel(
    RlImagDealScatterCvArgs a
) {
    const int k = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (k >= a.count || a.imag_m <= 0) {
        return;
    }
    const int t = a.kd_t[k];
    const int g = a.kd_g[k];
    const float inv_m = 1.0F / static_cast<float>(a.imag_m);
    const float w_ch20 = (a.w_lag21_opt != nullptr)
        ? a.w_lag21_opt[kV72AivatChannels]
        : (static_cast<float>(a.imag_m) / static_cast<float>(a.imag_m + 1));
    const Sz src4 = static_cast<Sz>(k) * 4U;
    const Sz tb = static_cast<Sz>(t) * static_cast<Sz>(a.games) + static_cast<Sz>(g);
    const Sz dst4 = tb * 4U;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float raw_cv = a.gamma *
            (a.v_imag_sum[src4 + static_cast<Sz>(p)] * inv_m - a.v_real[src4 + static_cast<Sz>(p)]);
        if (a.delta_ch_tb4x21_io != nullptr) {
            const Sz ch_idx = (tb * 4U + static_cast<Sz>(p)) * static_cast<Sz>(kV72Vr2RidgeDim) +
                static_cast<Sz>(kV72AivatChannels);
            a.delta_ch_tb4x21_io[ch_idx] += raw_cv;
        }
        if (a.chance_cv4_tb_io != nullptr) {
            a.chance_cv4_tb_io[dst4 + static_cast<Sz>(p)] += w_ch20 * raw_cv;
        }
    }
}

__global__ void __launch_bounds__(
    256,
    4
) v72_ema_update_f32_kernel(Sz numel, const float* src_f32, float* ema_f32, float beta) {
    const Sz idx = (static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x)) * 4U;
    const float one_m_b = 1.0F - beta;
    if (idx + 4U <= numel) {
        const float4 s = *reinterpret_cast<const float4*>(src_f32 + idx);
        float4 e = *reinterpret_cast<const float4*>(ema_f32 + idx);
        e.x = beta * e.x + one_m_b * s.x;
        e.y = beta * e.y + one_m_b * s.y;
        e.z = beta * e.z + one_m_b * s.z;
        e.w = beta * e.w + one_m_b * s.w;
        *reinterpret_cast<float4*>(ema_f32 + idx) = e;
    } else {
        for (Sz k = 0U; k < 4U && (idx + k) < numel; ++k) {
            ema_f32[idx + k] = beta * ema_f32[idx + k] + one_m_b * src_f32[idx + k];
        }
    }
}

__global__ void __launch_bounds__(256, 4) v72_mask_tv_heldout_critic_targets_kernel(
    int horizon,
    int games,
    float* rank4_soft_tb16,
    float* hlgauss_mask_tb,
    bool do_tv_heldout,
    const std::uint8_t* hero_mask_tb,
    std::uint8_t* chosen_idx_tb
) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int total = horizon * games;
    if (idx >= total) {
        return;
    }
    const int g = idx % games;
    const bool is_tv_ho = do_tv_heldout && rl_tv_is_heldout_lane(g, games);
    const bool is_nonhero = (hero_mask_tb != nullptr) && (hero_mask_tb[idx] == 0U);
    if (!is_tv_ho && !is_nonhero) {
        return;
    }
    if (hlgauss_mask_tb != nullptr) {
        hlgauss_mask_tb[idx] = 0.0F;
    }
    if (rank4_soft_tb16 != nullptr) {
        float* dst = rank4_soft_tb16 + static_cast<Sz>(idx) * 16U;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            dst[k] = 0.0F;
        }
    }
    if (chosen_idx_tb != nullptr && is_nonhero) {
        chosen_idx_tb[idx] = 255U;
    }
}

__global__ void __launch_bounds__(256, 4) v72_mask_nonhero_actor_aux_kernel(
    RlMaskNonHeroActorAuxArgs a
) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int total = a.horizon * a.games;
    if (idx >= total || a.hero_mask_tb == nullptr || a.hero_mask_tb[idx] != 0U) {
        return;
    }
    const Sz idx_u = static_cast<Sz>(idx);
    if (a.b1_rows_tb4 != nullptr) {
        float* r = a.b1_rows_tb4 + idx_u * 4U;
        r[0] = r[1] = r[2] = r[3] = 0.0F;
    }
    if (a.b1_cols_tb37 != nullptr) {
        float* c = a.b1_cols_tb37 + idx_u * 37U;
        for (int k = 0; k < 37; ++k) {
            c[k] = 0.0F;
        }
    }
    if (a.b1_counts_tb148 != nullptr) {
        float* t = a.b1_counts_tb148 + idx_u * 148U;
        for (int k = 0; k < 148; ++k) {
            t[k] = 0.0F;
        }
    }
    if (a.b2_wait_tb102 != nullptr) {
        float* bw = a.b2_wait_tb102 + idx_u * 102U;
        for (int k = 0; k < 102; ++k) {
            bw[k] = -1.0F;
        }
    }
    if (a.b2_danger_tb102 != nullptr) {
        float* bd = a.b2_danger_tb102 + idx_u * 102U;
        for (int k = 0; k < 102; ++k) {
            bd[k] = -1.0F;
        }
    }
    if (a.rank4_soft_tb16 != nullptr) {
        float* rk = a.rank4_soft_tb16 + idx_u * 16U;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            rk[k] = 0.0F;
        }
    }
    if (a.hlgauss_mask_tb != nullptr) {
        a.hlgauss_mask_tb[idx] = 0.0F;
    }
}

struct CountHeroPerTickArgs {
    const std::uint8_t* hero_mask_tb = nullptr;  // [T, B]
    U32* hero_cnt_t_out = nullptr;  // [T]
    int games = 0;
};

__global__ void __launch_bounds__(256, 4) v72_count_hero_per_tick_kernel(CountHeroPerTickArgs a) {
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const std::uint8_t* row = a.hero_mask_tb + static_cast<Sz>(t) * static_cast<Sz>(a.games);
    U32 cnt = 0U;
    for (int g = tid; g < a.games; g += 256) {
        cnt += (row[g] != 0U) ? 1U : 0U;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        cnt += __shfl_down_sync(kFullMask, cnt, off);
    }
    __shared__ U32 s_warp[8];
    if ((tid & 31) == 0) {
        s_warp[tid >> 5] = cnt;
    }
    __syncthreads();
    if (tid == 0) {
        a.hero_cnt_t_out[t] = s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3] + s_warp[4] +
            s_warp[5] + s_warp[6] + s_warp[7];
    }
}

__global__ void __launch_bounds__(kThreads, 4) v72_accum_decoupled_cstar_kernel(
    RlDecoupledCstarArgs a
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int idx = static_cast<int>(blockIdx.x) * kWarpsPerBlk + warp;
    const int total = a.horizon * a.games;
    if (idx >= total) {
        return;
    }
    if ((a.valid_tb != nullptr && a.valid_tb[idx] == 0U) ||
        (a.hero_mask_tb != nullptr && a.hero_mask_tb[idx] == 0U)) {
        return;
    }
    const int lc = static_cast<int>(a.lc_tb[idx]);
    const int chosen = static_cast<int>(a.chosen_idx_tb[idx]);
    if (lc < 2 || chosen < 0 || chosen >= lc) {
        return;
    }
    const int t = idx / a.games;
    const int g = idx - t * a.games;
    const Sz cand_base =
        static_cast<Sz>(t) * static_cast<Sz>(a.cap_cands) + static_cast<Sz>(a.offsets_tb[idx]);

    float old_p_sum = 0.0F;
    float q_weighted = 0.0F;
    for (int k = lane; k < lc; k += kWarp) {
        const float p = expf(a.old_logp_tc[cand_base + static_cast<Sz>(k)]);
        old_p_sum += p;
        q_weighted += p * a.q_priv_tc[cand_base + static_cast<Sz>(k)];
    }
    old_p_sum = warp_sum(old_p_sum);
    q_weighted = warp_sum(q_weighted);
    const float inv_p_sum = (old_p_sum > 1.0e-30F) ? (1.0F / old_p_sum) : 0.0F;
    const float b_q = q_weighted * inv_p_sum;

    // Action-independent V_state baseline eliminates the +0.50 pure-noise PrivQ c* bias.
    float v_state = 0.0F;
    if (a.v_rk4_act_tb4 != nullptr) {
        const bool has_lane_lam = (a.lane_lambda_b != nullptr);
        const float lam = has_lane_lam ? a.lane_lambda_b[g] : a.uma_lambda;
        const V72PayoffVec pv = rl_payoff_vec_dev(a.utility_mode, lam, has_lane_lam);
        const float* vr = a.v_rk4_act_tb4 + static_cast<Sz>(idx) * 4U;
        v_state = vr[0] * pv.u[0] + vr[1] * pv.u[1] + vr[2] * pv.u[2] + vr[3] * pv.u[3];
    }
    const float a_scale = (a.adv_scale > 0.0F) ? a.adv_scale : 1.0F;
    const float adv_state = (a.adv_tb[idx] + a.v_exp_tb[idx] - v_state) * a_scale;

    float sum_g_cv = 0.0F;
    for (int k = lane; k < lc; k += kWarp) {
        const float p = expf(a.old_logp_tc[cand_base + static_cast<Sz>(k)]) * inv_p_sum;
        float a_q = (a.q_priv_tc[cand_base + static_cast<Sz>(k)] - b_q) * a_scale;
        if (a.adv_clip > 0.0F) {
            a_q = fminf(a.adv_clip, fmaxf(-a.adv_clip, a_q));
        }
        float g_cv_lp = -p * a_q;
        if (k == chosen) {
            g_cv_lp += a_q;
        }
        sum_g_cv += g_cv_lp;
    }
    sum_g_cv = warp_sum(sum_g_cv);

    float dot_neg_uv = 0.0F;
    float dot_vv = 0.0F;
    for (int k = lane; k < lc; k += kWarp) {
        const float p = expf(a.old_logp_tc[cand_base + static_cast<Sz>(k)]) * inv_p_sum;
        float a_q = (a.q_priv_tc[cand_base + static_cast<Sz>(k)] - b_q) * a_scale;
        if (a.adv_clip > 0.0F) {
            a_q = fminf(a.adv_clip, fmaxf(-a.adv_clip, a_q));
        }
        float g_cv_lp = -p * a_q;
        if (k == chosen) {
            g_cv_lp += a_q;
        }
        const float u_est = -adv_state * (((k == chosen) ? 1.0F : 0.0F) - p);
        const float v_a = g_cv_lp - p * sum_g_cv;
        dot_neg_uv += (-u_est) * v_a;
        dot_vv += v_a * v_a;
    }
    dot_neg_uv = warp_sum(dot_neg_uv);
    dot_vv = warp_sum(dot_vv);

    if (lane == 0) {
        const int cat = (a.cat_win_tb != nullptr) ? static_cast<int>(a.cat_win_tb[idx] & 3U) : 0;
        atomicAdd(&a.cstar_stats8_out[cat], dot_neg_uv);
        atomicAdd(&a.cstar_stats8_out[4 + cat], dot_vv);
    }
}

__global__ void __launch_bounds__(256, 4) v72_accum_hero_style_stats_kernel(RlHeroStyleArgs a) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int total = a.horizon * a.games;
    bool ok = (idx < total);
    bool is_win_ch = false;
    bool is_riichi_ch = false;
    bool is_meld_ch = false;
    bool has_meld_opp = false;
    bool has_riichi_opp = false;
    bool has_win_opp = false;

    if (ok) {
        const bool valid = (a.valid_step == nullptr) || (a.valid_step[idx] != 0U);
        const bool hero = (a.hero_mask == nullptr) || (a.hero_mask[idx] != 0U);
        const int lc = static_cast<int>(a.lc[idx]);
        const int ch = static_cast<int>(a.chosen_idx[idx]);
        if (!valid || !hero || lc <= 1 || ch < 0 || ch >= lc) {
            ok = false;
        } else {
            const int t = idx / a.games;
            const Sz cand_base =
                static_cast<Sz>(t) * static_cast<Sz>(a.cap_cands) + static_cast<Sz>(a.offsets[idx]);
            const int ch_kind =
                static_cast<int>(a.desc_compact[(cand_base + static_cast<Sz>(ch)) * 16U + 1U]);
            is_win_ch =
                (ch_kind == mahcu::token_wire_detail::kKindTsumo ||
                 ch_kind == mahcu::token_wire_detail::kKindRon);
            is_riichi_ch = (ch_kind == mahcu::token_wire_detail::kKindRiichiDiscard);
            is_meld_ch =
                (ch_kind >= mahcu::token_wire_detail::kKindChi &&
                 ch_kind <= mahcu::token_wire_detail::kKindKakan);
            has_win_opp = (a.cat_win != nullptr) && ((a.cat_win[idx] & 0x80U) != 0U);
            for (int k = 0; k < lc; ++k) {
                const int kind =
                    static_cast<int>(a.desc_compact[(cand_base + static_cast<Sz>(k)) * 16U + 1U]);
                if (kind == mahcu::token_wire_detail::kKindTsumo ||
                    kind == mahcu::token_wire_detail::kKindRon) {
                    has_win_opp = true;
                } else if (kind == mahcu::token_wire_detail::kKindRiichiDiscard) {
                    has_riichi_opp = true;
                } else if (
                    kind >= mahcu::token_wire_detail::kKindChi &&
                    kind <= mahcu::token_wire_detail::kKindKakan
                ) {
                    has_meld_opp = true;
                }
            }
        }
    }

    const U32 c_dec = static_cast<U32>(__popc(__ballot_sync(kFullMask, ok)));
    const U32 c_wch = static_cast<U32>(__popc(__ballot_sync(kFullMask, is_win_ch)));
    const U32 c_rch = static_cast<U32>(__popc(__ballot_sync(kFullMask, is_riichi_ch)));
    const U32 c_mch = static_cast<U32>(__popc(__ballot_sync(kFullMask, is_meld_ch)));
    const U32 c_mop = static_cast<U32>(__popc(__ballot_sync(kFullMask, has_meld_opp)));
    const U32 c_rop = static_cast<U32>(__popc(__ballot_sync(kFullMask, has_riichi_opp)));
    const U32 c_wop = static_cast<U32>(__popc(__ballot_sync(kFullMask, has_win_opp)));
    if ((static_cast<int>(threadIdx.x) & 31) == 0 && c_dec > 0U) {
        atomicAdd(&a.style_stats7_out[0], c_dec);
        if (c_wch > 0U) {
            atomicAdd(&a.style_stats7_out[1], c_wch);
        }
        if (c_rch > 0U) {
            atomicAdd(&a.style_stats7_out[2], c_rch);
        }
        if (c_mch > 0U) {
            atomicAdd(&a.style_stats7_out[3], c_mch);
        }
        if (c_mop > 0U) {
            atomicAdd(&a.style_stats7_out[4], c_mop);
        }
        if (c_rop > 0U) {
            atomicAdd(&a.style_stats7_out[5], c_rop);
        }
        if (c_wop > 0U) {
            atomicAdd(&a.style_stats7_out[6], c_wop);
        }
    }
}

__global__ void __launch_bounds__(256, 4) v72_critic_ev_stats_kernel(
    int n,
    const float* pred_v,
    const float* target_ret,
    const std::uint8_t* valid_opt,
    const std::uint8_t* hero_mask_opt,
    double* stats6_out
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(gridDim.x) * 256;
    double sy = 0.0;
    double sy2 = 0.0;
    double sp = 0.0;
    double se = 0.0;
    double se2 = 0.0;
    double cnt = 0.0;
    for (int i = static_cast<int>(blockIdx.x) * 256 + tid; i < n; i += stride) {
        if ((valid_opt != nullptr && valid_opt[i] == 0U) ||
            (hero_mask_opt != nullptr && hero_mask_opt[i] == 0U)) {
            continue;
        }
        const double y = static_cast<double>(target_ret[i]);
        const double p = static_cast<double>(pred_v[i]);
        const double e = p - y;
        sy += y;
        sy2 += y * y;
        sp += p;
        se += e;
        se2 += e * e;
        cnt += 1.0;
    }
    sy = warp_sum_f64(sy);
    sy2 = warp_sum_f64(sy2);
    sp = warp_sum_f64(sp);
    se = warp_sum_f64(se);
    se2 = warp_sum_f64(se2);
    cnt = warp_sum_f64(cnt);
    __shared__ double sh[6][8];
    if ((tid & 31) == 0) {
        const int w = tid >> 5;
        sh[0][w] = sy;
        sh[1][w] = sy2;
        sh[2][w] = sp;
        sh[3][w] = se;
        sh[4][w] = se2;
        sh[5][w] = cnt;
    }
    __syncthreads();
    if (tid < 6) {
        const double tot = sh[tid][0] + sh[tid][1] + sh[tid][2] + sh[tid][3] + sh[tid][4] +
            sh[tid][5] + sh[tid][6] + sh[tid][7];
        if (tot != 0.0) {
            atomicAdd(stats6_out + tid, tot);
        }
    }
}

__global__ void __launch_bounds__(256, 4) v72_param_rel_diff2_kernel(
    Sz numel,
    const float* param_f32,
    const float* ema_f32,
    double* diff_norm2_out
) {
    const Sz tid = static_cast<Sz>(threadIdx.x);
    const Sz stride = static_cast<Sz>(gridDim.x) * 256U;
    double sd2 = 0.0;
    double sw2 = 0.0;
    for (Sz i = static_cast<Sz>(blockIdx.x) * 256U + tid; i < numel; i += stride) {
        const double w = static_cast<double>(param_f32[i]);
        const double e = static_cast<double>(ema_f32[i]);
        const double d = w - e;
        sd2 += d * d;
        sw2 += w * w;
    }
    sd2 = warp_sum_f64(sd2);
    sw2 = warp_sum_f64(sw2);
    __shared__ double sh[2][8];
    if ((tid & 31U) == 0U) {
        const Sz w = tid >> 5;
        sh[0][w] = sd2;
        sh[1][w] = sw2;
    }
    __syncthreads();
    if (tid < 2U) {
        const double tot = sh[tid][0] + sh[tid][1] + sh[tid][2] + sh[tid][3] + sh[tid][4] +
            sh[tid][5] + sh[tid][6] + sh[tid][7];
        if (tot != 0.0) {
            atomicAdd(diff_norm2_out + tid, tot);
        }
    }
}

bool slice_is_wd_eligible(const V72TensorSlice& sl) noexcept {
    if (sl.shape.size() < 2U && sl.name != "scorer.w_out") {
        return false;
    }
    const std::string& n = sl.name;
    if (n.find(".gamma") != std::string::npos || n.find("gamma_") != std::string::npos) {
        return false;
    }
    if (n.rfind("attnres.q.", 0U) == 0U || n.rfind("rec.loop_emb.", 0U) == 0U ||
        n == "critic.pma_seeds" || n.find("b_graph") != std::string::npos) {
        return false;
    }
    const Sz dot = n.rfind('.');
    const std::string leaf = (dot == std::string::npos) ? n : n.substr(dot + 1U);
    if (leaf == "b" || leaf.rfind("b_", 0U) == 0U || leaf.rfind("b1_bias", 0U) == 0U ||
        leaf.rfind("alpha_", 0U) == 0U) {
        return false;
    }
    if (leaf.size() >= 2U && leaf.compare(leaf.size() - 2U, 2U, "_b") == 0) {
        return false;
    }
    if (leaf.size() >= 3U &&
        (leaf.compare(leaf.size() - 3U, 3U, "_bx") == 0 ||
         leaf.compare(leaf.size() - 3U, 3U, "_bh") == 0)) {
        return false;
    }
    return true;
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

void launch_v72_tv_capture_step_v73(
    const RlTvCaptureArgs& a,
    const RlTvV73CaptureExt& ext,
    cudaStream_t stream
) {
    if (a.games <= 0 || a.pend_cap <= 0) {
        return;
    }
    v72_tv_capture_step_kernel<<<static_cast<unsigned int>((a.games + 3) / 4), 128U, 0U, stream>>>(
        a,
        ext
    );
    ck_launch(cudaGetLastError(), "v72_tv_capture_step");
}

void launch_v72_tv_capture_step(const RlTvCaptureArgs& a, cudaStream_t stream) {
    launch_v72_tv_capture_step_v73(a, RlTvV73CaptureExt{}, stream);
}

void launch_v72_tv_commit_completed_v73(
    const RlTvCommitArgs& a,
    const RlTvV73CommitExt& ext,
    cudaStream_t stream
) {
    if (a.games <= 0 || a.pend_cap <= 0 || a.ring_cap <= 0) {
        return;
    }
    v72_tv_commit_completed_kernel<<<
        static_cast<unsigned int>((a.games + 3) / 4),
        128U,
        0U,
        stream>>>(a, ext);
    ck_launch(cudaGetLastError(), "v72_tv_commit_completed");
}

void launch_v72_tv_commit_completed(const RlTvCommitArgs& a, cudaStream_t stream) {
    launch_v72_tv_commit_completed_v73(a, RlTvV73CommitExt{}, stream);
}

void launch_v72_tv_gather_minibatch_v73(
    const RlTvGatherArgs& a,
    const RlTvV73GatherExt& ext,
    cudaStream_t stream
) {
    if (a.batch_tv <= 0 || a.filled_verified <= 0 || a.ring_cap <= 0) {
        return;
    }
    v72_tv_gather_minibatch_kernel<<<
        static_cast<unsigned int>((a.batch_tv + 3) / 4),
        128U,
        0U,
        stream>>>(a, ext);
    ck_launch(cudaGetLastError(), "v72_tv_gather_minibatch");
}

void launch_v72_tv_gather_minibatch(const RlTvGatherArgs& a, cudaStream_t stream) {
    launch_v72_tv_gather_minibatch_v73(a, RlTvV73GatherExt{}, stream);
}

void launch_v72_tv_capture_and_commit_batched(
    const RlTvBatchedConfig& cfg,
    const RlTvBatchedViews& v,
    cudaStream_t stream
) {
    if (cfg.games <= 0 || cfg.horizon <= 0 || cfg.pend_cap <= 0 || cfg.max_commit_jobs <= 0 ||
        cfg.max_save_jobs <= 0 || v.d_job_counts == nullptr || v.stage_t_seat == nullptr ||
        v.commit_jobs == nullptr || v.save_jobs == nullptr) {
        return;
    }
    ck_launch(
        cudaMemsetAsync(v.d_job_counts, 0, 4U * sizeof(U32), stream),
        "v72_tv_batched zero job_counts"
    );
    const unsigned int plan_blks = static_cast<unsigned int>((cfg.games + 127) / 128);
    v72_tv_plan_batched_kernel<<<plan_blks, 128U, 0U, stream>>>(cfg, v);
    ck_launch(cudaGetLastError(), "v72_tv_plan_batched");

    const unsigned int raw_c_blks = static_cast<unsigned int>((cfg.max_commit_jobs + 7) / 8);
    const unsigned int commit_blks = (raw_c_blks < 1024U) ? raw_c_blks : 1024U;
    v72_tv_exec_commit_uint4_kernel<<<commit_blks, 256U, 0U, stream>>>(cfg, v);
    ck_launch(cudaGetLastError(), "v72_tv_exec_commit_uint4");

    const unsigned int raw_s_blks = static_cast<unsigned int>((cfg.max_save_jobs + 7) / 8);
    const unsigned int save_blks = (raw_s_blks < 1024U) ? raw_s_blks : 1024U;
    v72_tv_exec_save_uint4_kernel<<<save_blks, 256U, 0U, stream>>>(cfg, v);
    ck_launch(cudaGetLastError(), "v72_tv_exec_save_uint4");

    v72_tv_finalize_save_top_kernel<<<1U, 1U, 0U, stream>>>(cfg, v);
    ck_launch(cudaGetLastError(), "v72_tv_finalize_save_top");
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

void launch_v72_aivat_rl_accum_gram(const RlAivatGramArgs& a, cudaStream_t stream) {
    if (a.games <= 0 || a.horizon <= 0 || a.delta_ch_tb4x20 == nullptr || a.adv_out_tb == nullptr ||
        a.out_gram421 == nullptr) {
        return;
    }
    const unsigned int blocks =
        static_cast<unsigned int>((a.games + kWarpsPerBlk - 1) / kWarpsPerBlk);
    v72_aivat_rl_accum_gram_kernel<<<blocks, static_cast<unsigned int>(kThreads), 0U, stream>>>(a);
    ck_launch(cudaGetLastError(), "v72_aivat_rl_accum_gram");
}

float v72_solve_vr2_ridge_corr(
    const double* gram,
    int dim,
    float* w_out,
    float max_abs_w,
    double corr_ridge
) {
    if (w_out == nullptr || dim <= 0 || dim > kV72Vr2RidgeDim) {
        return 0.0F;
    }
    for (int i = 0; i < dim; ++i) {
        w_out[i] = 0.0F;
    }
    if (gram == nullptr) {
        return 0.0F;
    }
    const double n = gram[dim * dim + dim];
    if (!std::isfinite(n) || n < 16.0) {
        return 0.0F;
    }

    int act[kV72Vr2RidgeDim]{};
    double d[kV72Vr2RidgeDim]{};
    int m = 0;
    for (int f = 0; f < dim; ++f) {
        const double aff = gram[f * dim + f];
        if (std::isfinite(aff) && aff > 1.0e-12) {
            act[m] = f;
            d[m] = std::sqrt(aff);
            ++m;
        }
    }
    if (m == 0) {
        return 0.0F;
    }

    const double base_ridge = std::max(corr_ridge, 1.0e-9);
    double r_mat[kV72Vr2RidgeDim][kV72Vr2RidgeDim]{};
    double bn[kV72Vr2RidgeDim]{};
    for (int i = 0; i < m; ++i) {
        const int fi = act[i];
        const double bi = gram[dim * dim + fi];
        bn[i] = std::isfinite(bi) ? (bi / d[i]) : 0.0;
        for (int j = 0; j < m; ++j) {
            const int fj = act[j];
            const double aij = gram[fi * dim + fj];
            const double aji = gram[fj * dim + fi];
            const double sym =
                0.5 * ((std::isfinite(aij) ? aij : 0.0) + (std::isfinite(aji) ? aji : 0.0));
            r_mat[i][j] = (i == j) ? (1.0 + base_ridge) : (sym / (d[i] * d[j]));
        }
    }

    double l_mat[kV72Vr2RidgeDim][kV72Vr2RidgeDim]{};
    bool chol_ok = false;
    for (int attempt = 0; attempt < 3 && !chol_ok; ++attempt) {
        if (attempt > 0) {
            const double bump = (attempt == 1) ? 1.0e-2 : 1.0e-1;
            for (int i = 0; i < m; ++i) {
                r_mat[i][i] += bump;
            }
        }
        chol_ok = true;
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j <= i; ++j) {
                double s = r_mat[i][j];
                for (int k = 0; k < j; ++k) {
                    s -= l_mat[i][k] * l_mat[j][k];
                }
                if (i == j) {
                    if (!(s > 1.0e-15)) {
                        chol_ok = false;
                        break;
                    }
                    l_mat[i][j] = std::sqrt(s);
                } else {
                    l_mat[i][j] = s / l_mat[j][j];
                }
            }
            if (!chol_ok) {
                break;
            }
        }
    }
    if (!chol_ok) {
        return 0.0F;
    }

    double z[kV72Vr2RidgeDim]{};
    for (int i = 0; i < m; ++i) {
        double s = bn[i];
        for (int k = 0; k < i; ++k) {
            s -= l_mat[i][k] * z[k];
        }
        z[i] = s / l_mat[i][i];
    }
    double y[kV72Vr2RidgeDim]{};
    for (int i = m - 1; i >= 0; --i) {
        double s = z[i];
        for (int k = i + 1; k < m; ++k) {
            s -= l_mat[k][i] * y[k];
        }
        y[i] = s / l_mat[i][i];
    }

    double l2_sq = 0.0;
    const double cap = static_cast<double>(max_abs_w > 0.0F ? max_abs_w : 4.0F);
    for (int i = 0; i < m; ++i) {
        double wi = y[i] / d[i];
        if (!std::isfinite(wi)) {
            wi = 0.0;
        }
        if (wi > cap) {
            wi = cap;
        } else if (wi < -cap) {
            wi = -cap;
        }
        w_out[act[i]] = static_cast<float>(wi);
        l2_sq += wi * wi;
    }
    return static_cast<float>(std::sqrt(l2_sq));
}

float v72_solve_aivat_ridge_20(
    const double gram421[kV72AivatGramDoubles],
    float w_out[kV72AivatChannels],
    float max_abs_w
) {
    return v72_solve_vr2_ridge_corr(gram421, kV72AivatChannels, w_out, max_abs_w, 0.002);
}

void launch_v72_imag_deal_stamp_lambda(const RlImagDealStampLambdaArgs& a, cudaStream_t stream) {
    if (a.count <= 0 || a.tok_priv_bf16 == nullptr || a.kd_g == nullptr ||
        a.lane_lid_b == nullptr || a.lane_lambda_b == nullptr) {
        return;
    }
    v72_imag_deal_stamp_lambda_kernel<<<
        static_cast<unsigned int>((a.count + 255) / 256),
        256U,
        0U,
        stream>>>(a);
    ck_launch(cudaGetLastError(), "v72_imag_deal_stamp_lambda");
}

void launch_v72_imag_deal_accum_val(const RlImagDealAccumValArgs& a, cudaStream_t stream) {
    if (a.chunk <= 0 || a.rank4_logits == nullptr || a.kd_dealer == nullptr) {
        return;
    }
    v72_imag_deal_accum_val_kernel<<<
        static_cast<unsigned int>((a.chunk + 255) / 256),
        256U,
        0U,
        stream>>>(a);
    ck_launch(cudaGetLastError(), "v72_imag_deal_accum_val");
}

void launch_v72_imag_deal_scatter_cv(const RlImagDealScatterCvArgs& a, cudaStream_t stream) {
    if (a.count <= 0 || a.imag_m <= 0 ||
        (a.chance_cv4_tb_io == nullptr && a.delta_ch_tb4x21_io == nullptr)) {
        return;
    }
    v72_imag_deal_scatter_cv_kernel<<<
        static_cast<unsigned int>((a.count + 255) / 256),
        256U,
        0U,
        stream>>>(a);
    ck_launch(cudaGetLastError(), "v72_imag_deal_scatter_cv");
}

void launch_v72_ema_update_f32(
    std::size_t numel,
    const float* src_f32,
    float* ema_f32,
    float beta,
    cudaStream_t stream
) {
    if (numel == 0U || src_f32 == nullptr || ema_f32 == nullptr) {
        return;
    }
    const std::size_t n4 = (numel + 3U) / 4U;
    v72_ema_update_f32_kernel<<<static_cast<unsigned int>((n4 + 255U) / 256U), 256U, 0U, stream>>>(
        numel,
        src_f32,
        ema_f32,
        beta
    );
    ck_launch(cudaGetLastError(), "v72_ema_update_f32");
}

void launch_v72_mask_tv_heldout_critic_targets(
    int horizon,
    int games,
    float* rank4_soft_tb16,
    float* hlgauss_mask_tb,
    cudaStream_t stream,
    bool mask_tv_heldout,
    const std::uint8_t* hero_mask_tb,
    std::uint8_t* chosen_idx_tb
) {
    const int total = horizon * games;
    const bool do_tv = mask_tv_heldout && (games >= 2);
    if (total <= 0 || (!do_tv && hero_mask_tb == nullptr) ||
        (rank4_soft_tb16 == nullptr && hlgauss_mask_tb == nullptr && chosen_idx_tb == nullptr)) {
        return;
    }
    v72_mask_tv_heldout_critic_targets_kernel<<<
        static_cast<unsigned int>((total + 255) / 256),
        256U,
        0U,
        stream>>>(
        horizon,
        games,
        rank4_soft_tb16,
        hlgauss_mask_tb,
        do_tv,
        hero_mask_tb,
        chosen_idx_tb
    );
    ck_launch(cudaGetLastError(), "v72_mask_tv_heldout_critic_targets");
}

void launch_v72_mask_nonhero_actor_aux(const RlMaskNonHeroActorAuxArgs& a, cudaStream_t stream) {
    const int total = a.horizon * a.games;
    if (total <= 0 || a.hero_mask_tb == nullptr) {
        return;
    }
    v72_mask_nonhero_actor_aux_kernel<<<
        static_cast<unsigned int>((total + 255) / 256),
        256U,
        0U,
        stream>>>(a);
    ck_launch(cudaGetLastError(), "v72_mask_nonhero_actor_aux");
}

void launch_v72_count_hero_per_tick(
    const std::uint8_t* hero_mask_tb,
    int horizon,
    int games,
    std::uint32_t* hero_cnt_t_out,
    cudaStream_t stream
) {
    if (horizon <= 0 || games <= 0 || hero_mask_tb == nullptr || hero_cnt_t_out == nullptr) {
        return;
    }
    v72_count_hero_per_tick_kernel<<<static_cast<unsigned int>(horizon), 256U, 0U, stream>>>(
        {hero_mask_tb, hero_cnt_t_out, games}
    );
    ck_launch(cudaGetLastError(), "v72_count_hero_per_tick");
}

void launch_v72_accum_decoupled_cstar(const RlDecoupledCstarArgs& a, cudaStream_t stream) {
    const int total = a.horizon * a.games;
    if (total <= 0 || a.offsets_tb == nullptr || a.lc_tb == nullptr || a.chosen_idx_tb == nullptr ||
        a.old_logp_tc == nullptr || a.q_priv_tc == nullptr || a.adv_tb == nullptr ||
        a.v_exp_tb == nullptr || a.cstar_stats8_out == nullptr) {
        return;
    }
    const unsigned int blks = static_cast<unsigned int>((total + kWarpsPerBlk - 1) / kWarpsPerBlk);
    v72_accum_decoupled_cstar_kernel<<<blks, kThreads, 0U, stream>>>(a);
    ck_launch(cudaGetLastError(), "v72_accum_decoupled_cstar");
}

void launch_v72_accum_hero_style_stats(const RlHeroStyleArgs& a, cudaStream_t stream) {
    const int total = a.horizon * a.games;
    if (total <= 0 || a.desc_compact == nullptr || a.offsets == nullptr || a.lc == nullptr ||
        a.chosen_idx == nullptr || a.style_stats7_out == nullptr) {
        return;
    }
    v72_accum_hero_style_stats_kernel<<<
        static_cast<unsigned int>((total + 255) / 256),
        256U,
        0U,
        stream>>>(a);
    ck_launch(cudaGetLastError(), "v72_accum_hero_style_stats");
}

void launch_v72_critic_ev_stats(
    int n,
    const float* pred_v,
    const float* target_ret,
    const std::uint8_t* valid_opt,
    double* stats6_out,
    cudaStream_t stream,
    const std::uint8_t* hero_mask_opt
) {
    if (n <= 0 || pred_v == nullptr || target_ret == nullptr || stats6_out == nullptr) {
        return;
    }
    const unsigned int blks =
        static_cast<unsigned int>(((n + 255) / 256 < 256) ? ((n + 255) / 256) : 256);
    v72_critic_ev_stats_kernel<<<blks, 256U, 0U, stream>>>(
        n,
        pred_v,
        target_ret,
        valid_opt,
        hero_mask_opt,
        stats6_out
    );
    ck_launch(cudaGetLastError(), "v72_critic_ev_stats");
}

void launch_v72_param_rel_diff2(
    std::size_t numel,
    const float* param_f32,
    const float* ema_f32,
    double* diff_norm2_out,
    cudaStream_t stream
) {
    if (numel == 0U || param_f32 == nullptr || ema_f32 == nullptr || diff_norm2_out == nullptr) {
        return;
    }
    const unsigned int blks =
        static_cast<unsigned int>(((numel + 255U) / 256U < 256U) ? ((numel + 255U) / 256U) : 256U);
    v72_param_rel_diff2_kernel<<<blks, 256U, 0U, stream>>>(
        numel,
        param_f32,
        ema_f32,
        diff_norm2_out
    );
    ck_launch(cudaGetLastError(), "v72_param_rel_diff2");
}

std::vector<std::uint8_t> v72_build_adam_wd_mask(const V72ModelParams& model) {
    std::vector<std::uint8_t> mask(model.total_numel, kRlAdamPadMask);
    for (const auto& sl : model.slices) {
        const std::uint8_t val = slice_is_wd_eligible(sl) ? kRlAdamWdApply : kRlAdamWdExempt;
        const Sz end = std::min(model.total_numel, sl.offset + sl.numel);
        for (Sz i = sl.offset; i < end; ++i) {
            mask[i] = val;
        }
    }
    return mask;
}

std::vector<std::uint8_t> v72_build_league_seat_table(
    int games,
    int n_opp_models,
    const std::vector<std::uint8_t>& slot_model,
    bool balanced_tables,
    float frac_1v3,
    std::uint64_t seed,
    float frac_self
) {
    std::vector<std::uint8_t> h_osm(static_cast<Sz>(std::max(0, games)) * 4U, 255U);
    if (games <= 0 || n_opp_models <= 0) {
        return h_osm;
    }
    U64 lseed = seed ^ static_cast<U64>(0x9E3779B97F4A7C15ULL);
    auto next_u64 = [&]() noexcept -> U64 {
        lseed = (lseed ^ (lseed >> 30U)) * static_cast<U64>(0xBF58476D1CE4E5B9ULL);
        lseed ^= (lseed >> 27U);
        return lseed;
    };
    if (!balanced_tables) {
        const Sz n_slots = std::max<Sz>(1U, slot_model.size());
        for (int g = 0; g < games; ++g) {
            const int hero = g & 3;
            for (int s = 0; s < 4; ++s) {
                if (s == hero) {
                    continue;
                }
                h_osm[static_cast<Sz>(g) * 4U + static_cast<Sz>(s)] =
                    slot_model[static_cast<Sz>(next_u64() % static_cast<U64>(n_slots))];
            }
        }
        return h_osm;
    }

    const float f13 = std::clamp(frac_1v3, 0.0F, 1.0F);
    int n_4self = 0;
    int n_3v1 = 0;
    int n_2v2 = 0;
    int n_1v3 = 0;
    if (frac_self >= 0.0F) {
        const float f_self = std::clamp(frac_self, 0.0F, 1.0F);
        n_4self = std::clamp(
            static_cast<int>(std::lround(static_cast<double>(games) * f_self)),
            0,
            games
        );
        n_1v3 = std::clamp(
            static_cast<int>(std::lround(static_cast<double>(games) * f13)),
            0,
            games - n_4self
        );
        n_3v1 = games - n_4self - n_1v3;
        n_2v2 = 0;
    } else {
        n_1v3 =
            std::clamp(static_cast<int>(std::lround(static_cast<double>(games) * f13)), 0, games);
        const int rem = games - n_1v3;
        n_2v2 = rem / 3;
        n_3v1 = (rem - n_2v2) / 2;
        n_4self = rem - n_2v2 - n_3v1;
    }

    std::vector<int> opp_cnt(static_cast<Sz>(games), 0);
    int idx = 0;
    for (int i = 0; i < n_4self; ++i) {
        opp_cnt[static_cast<Sz>(idx++)] = 0;
    }
    for (int i = 0; i < n_3v1; ++i) {
        opp_cnt[static_cast<Sz>(idx++)] = 1;
    }
    for (int i = 0; i < n_2v2; ++i) {
        opp_cnt[static_cast<Sz>(idx++)] = 2;
    }
    for (int i = 0; i < n_1v3; ++i) {
        opp_cnt[static_cast<Sz>(idx++)] = 3;
    }
    const int n_non_self = n_3v1 + n_2v2 + n_1v3;
    int slice_start = 0;
    if (n_non_self > 0 && n_non_self < games && games >= 256) {
        const int slice_len = std::min(games, ((n_non_self + 255) / 256) * 256);
        slice_start = games - slice_len;
    }
    for (int i = games - 1; i > slice_start; --i) {
        const int span = i - slice_start + 1;
        const int j = slice_start + static_cast<int>(next_u64() % static_cast<U64>(span));
        std::swap(opp_cnt[static_cast<Sz>(i)], opp_cnt[static_cast<Sz>(j)]);
    }

    const U64 n_opp_u = static_cast<U64>(n_opp_models);
    for (int g = 0; g < games; ++g) {
        const int hero = g & 3;
        const int k_opp = opp_cnt[static_cast<Sz>(g)];
        int seats[3] = {(hero + 1) & 3, (hero + 2) & 3, (hero + 3) & 3};
        for (int i = 2; i > 0; --i) {
            const int j = static_cast<int>(next_u64() % static_cast<U64>(i + 1));
            std::swap(seats[i], seats[j]);
        }
        for (int k = 0; k < k_opp; ++k) {
            const auto m = static_cast<std::uint8_t>(next_u64() % n_opp_u);
            h_osm[static_cast<Sz>(g) * 4U + static_cast<Sz>(seats[k])] = m;
        }
    }
    return h_osm;
}

int v72_league_active_slice_start(const std::vector<std::uint8_t>& h_osm, int games) noexcept {
    if (games < 512 || h_osm.size() < static_cast<Sz>(games) * 4U) {
        return 0;
    }
    const int max_start = ((games - 256) / 256) * 256;
    int first_opp = max_start;
    for (int g = 0; g < max_start; ++g) {
        const Sz base = static_cast<Sz>(g) * 4U;
        if (h_osm[base + 0U] != 255U || h_osm[base + 1U] != 255U || h_osm[base + 2U] != 255U ||
            h_osm[base + 3U] != 255U) {
            first_opp = g;
            break;
        }
    }
    return (first_opp / 256) * 256;
}

namespace {

// Zero-copy trailing-slice opponent candidate packer (8 warps/CTA = 1 warp/lane, STACK: 0).
__global__ void __launch_bounds__(256, 4) v72_league_slice_pack_cands_kernel(
    RlLeagueSlicePackArgs a
) {
    __shared__ U32 s_lc[8];
    __shared__ U32 s_base;

    const int warp_in_blk = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int sg = static_cast<int>(blockIdx.x) * 8 + warp_in_blk;
    const bool active = (sg < a.slice_len);
    const int g = a.slice_start + sg;
    const U32 lc = active ? static_cast<U32>(a.lc_in[g]) : 0U;

    if (lane == 0) {
        s_lc[warp_in_blk] = lc;
    }
    __syncthreads();
    if (threadIdx.x == 0U) {
        U32 sum = 0U;
        for (int w = 0; w < 8; ++w) {
            const U32 v = s_lc[w];
            s_lc[w] = sum;
            sum += v;
        }
        s_base = (sum > 0U) ? atomicAdd(a.d_tc_opp_out, sum) : 0U;
    }
    __syncthreads();
    if (!active) {
        return;
    }

    U32 dst_off = 0U;
    if (lc > 0U) {
        dst_off = s_base + s_lc[warp_in_blk];
        if (dst_off > a.opp_cap_cands) {
            dst_off = a.opp_cap_cands;
        }
    }
    if (lane == 0) {
        a.opp_offsets_out[sg] = dst_off;
    }

    const U32 avail = (dst_off < a.opp_cap_cands) ? (a.opp_cap_cands - dst_off) : 0U;
    const U32 copy_lc = (lc < avail) ? lc : avail;
    if (copy_lc == 0U) {
        return;
    }

    const U32 src_off = a.offsets_in[g];
    const std::int8_t* const src_d = a.desc_compact_in + static_cast<Sz>(src_off) * 16U;
    std::int8_t* const dst_d = a.opp_desc_out + static_cast<Sz>(dst_off) * 16U;
    const std::uintptr_t da = reinterpret_cast<std::uintptr_t>(dst_d);
    const std::uintptr_t sa = reinterpret_cast<std::uintptr_t>(src_d);
    if (((da | sa) & static_cast<std::uintptr_t>(15U)) == 0U) {
        const auto* const s4 = reinterpret_cast<const uint4*>(src_d);
        auto* const d4 = reinterpret_cast<uint4*>(dst_d);
        for (U32 k = static_cast<U32>(lane); k < copy_lc; k += 32U) {
            d4[k] = s4[k];
        }
    } else {
        const U32 n_b = copy_lc * 16U;
        for (U32 i = static_cast<U32>(lane); i < n_b; i += 32U) {
            dst_d[i] = src_d[i];
        }
    }

    if (a.cand_feat_in != nullptr && a.opp_cand_feat_out != nullptr) {
        const std::uint16_t* const src_cf = a.cand_feat_in + static_cast<Sz>(src_off) * 16U;
        std::uint16_t* const dst_cf = a.opp_cand_feat_out + static_cast<Sz>(dst_off) * 16U;
        const std::uintptr_t cda = reinterpret_cast<std::uintptr_t>(dst_cf);
        const std::uintptr_t csa = reinterpret_cast<std::uintptr_t>(src_cf);
        if (((cda | csa) & static_cast<std::uintptr_t>(15U)) == 0U) {
            const auto* const cf_s4 = reinterpret_cast<const uint4*>(src_cf);
            auto* const cf_d4 = reinterpret_cast<uint4*>(dst_cf);
            const U32 n_u4 = copy_lc * 2U;
            for (U32 k = static_cast<U32>(lane); k < n_u4; k += 32U) {
                cf_d4[k] = cf_s4[k];
            }
        } else {
            const U32 n_u16 = copy_lc * 16U;
            for (U32 i = static_cast<U32>(lane); i < n_u16; i += 32U) {
                dst_cf[i] = src_cf[i];
            }
        }
    }
}

// ABC-1b: Extract BF16 softmax probs [tc0 + tc1, 4] from PrivQ_ema q_rank4_logits (STACK: 0).
__global__ void __launch_bounds__(256, 4) v72_extract_q_rank4_probs_bf16_kernel(
    RlExtractQRank4ProbsArgs a
) {
    const int tot = a.tc0 + a.tc1;
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (c >= tot) {
        return;
    }
    const Sz src_off = static_cast<Sz>(c) * 4U;
    const float z0 = a.q_rk4_logits[src_off + 0U];
    const float z1 = a.q_rk4_logits[src_off + 1U];
    const float z2 = a.q_rk4_logits[src_off + 2U];
    const float z3 = a.q_rk4_logits[src_off + 3U];
    const float mx = fmaxf(fmaxf(z0, z1), fmaxf(z2, z3));
    const float e0 = expf(z0 - mx);
    const float e1 = expf(z1 - mx);
    const float e2 = expf(z2 - mx);
    const float e3 = expf(z3 - mx);
    const float inv_s = 1.0F / fmaxf(e0 + e1 + e2 + e3, 1.0e-30F);
    Bf16* dst = (c < a.tc0) ? (a.dst0_bf16 + static_cast<Sz>(c) * 4U)
                            : (a.dst1_bf16 + static_cast<Sz>(c - a.tc0) * 4U);
    dst[0] = __float2bfloat16_rn(e0 * inv_s);
    dst[1] = __float2bfloat16_rn(e1 * inv_s);
    dst[2] = __float2bfloat16_rn(e2 * inv_s);
    dst[3] = __float2bfloat16_rn(e3 * inv_s);
}

// ABC-1b: Behavior-weighted soft CE backward for Actor Q_pub_rank4 (1 warp/decision, STACK: 0).
__global__ void __launch_bounds__(kThreads, 4) v72_q_pub_rank4_distill_bwd_kernel(
    RlQPubRank4DistillBwdArgs a
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = static_cast<int>(blockIdx.x) * kWarpsPerBlk + warp;
    if (g >= a.batch) {
        return;
    }
    const U32 off = a.offsets[g];
    const int lc = static_cast<int>(a.legal_count[g]);
    if (lc <= 0) {
        return;
    }
    const bool hero_ok = (a.hero_mask == nullptr) || (a.hero_mask[g] != 0U);
    if (lc <= 1 || !hero_ok || !(a.weight > 0.0F) || !(a.loss_scale > 0.0F)) {
        for (int k = lane; k < lc; k += kWarp) {
            float* dst = a.d_q_pub_out + (static_cast<Sz>(off) + static_cast<Sz>(k)) * 4U;
            dst[0] = 0.0F;
            dst[1] = 0.0F;
            dst[2] = 0.0F;
            dst[3] = 0.0F;
        }
        return;
    }

    float p_old_sum = 0.0F;
    for (int k = lane; k < lc; k += kWarp) {
        p_old_sum += expf(a.old_logp[off + static_cast<U32>(k)]);
    }
    p_old_sum = warp_sum(p_old_sum);
    const float inv_p_sum = (p_old_sum > 1.0e-7F) ? (1.0F / p_old_sum) : 1.0F;
    const bool use_p0 = (a.p0 > 0.0F);
    const float inv_p0 = use_p0 ? (1.0F / a.p0) : 0.0F;

    float w_sum = 0.0F;
    for (int k = lane; k < lc; k += kWarp) {
        const float po = expf(a.old_logp[off + static_cast<U32>(k)]) * inv_p_sum;
        const float gate = use_p0 ? fminf(1.0F, po * inv_p0) : 1.0F;
        w_sum += po * gate;
    }
    w_sum = warp_sum(w_sum);
    if (!(w_sum > 1.0e-12F)) {
        for (int k = lane; k < lc; k += kWarp) {
            float* dst = a.d_q_pub_out + (static_cast<Sz>(off) + static_cast<Sz>(k)) * 4U;
            dst[0] = 0.0F;
            dst[1] = 0.0F;
            dst[2] = 0.0F;
            dst[3] = 0.0F;
        }
        return;
    }
    const float inv_w_sum = 1.0F / w_sum;

    float ce_loc = 0.0F;
    for (int k = lane; k < lc; k += kWarp) {
        const U32 idx = off + static_cast<U32>(k);
        const Sz r4 = static_cast<Sz>(idx) * 4U;
        const float po = expf(a.old_logp[idx]) * inv_p_sum;
        const float gate = use_p0 ? fminf(1.0F, po * inv_p0) : 1.0F;
        const float w_norm = (po * gate) * inv_w_sum;

        float t0 = fmaxf(__bfloat162float(a.priv_q_rk4_probs_bf16[r4 + 0U]), 0.0F);
        float t1 = fmaxf(__bfloat162float(a.priv_q_rk4_probs_bf16[r4 + 1U]), 0.0F);
        float t2 = fmaxf(__bfloat162float(a.priv_q_rk4_probs_bf16[r4 + 2U]), 0.0F);
        float t3 = fmaxf(__bfloat162float(a.priv_q_rk4_probs_bf16[r4 + 3U]), 0.0F);
        const float tsum = t0 + t1 + t2 + t3;
        float* dst = a.d_q_pub_out + r4;
        if (!(tsum > 0.5F)) {
            dst[0] = 0.0F;
            dst[1] = 0.0F;
            dst[2] = 0.0F;
            dst[3] = 0.0F;
            continue;
        }
        const float inv_t = 1.0F / tsum;
        t0 *= inv_t;
        t1 *= inv_t;
        t2 *= inv_t;
        t3 *= inv_t;

        const float z0 = a.actor_q_pub_logits[r4 + 0U];
        const float z1 = a.actor_q_pub_logits[r4 + 1U];
        const float z2 = a.actor_q_pub_logits[r4 + 2U];
        const float z3 = a.actor_q_pub_logits[r4 + 3U];
        const float mx = fmaxf(fmaxf(z0, z1), fmaxf(z2, z3));
        const float e0 = expf(z0 - mx);
        const float e1 = expf(z1 - mx);
        const float e2 = expf(z2 - mx);
        const float e3 = expf(z3 - mx);
        const float se = fmaxf(e0 + e1 + e2 + e3, 1.0e-30F);
        const float inv_se = 1.0F / se;
        const float lse = mx + logf(se);

        const float sc = a.weight * a.loss_scale * w_norm;
        dst[0] = sc * (e0 * inv_se - t0);
        dst[1] = sc * (e1 * inv_se - t1);
        dst[2] = sc * (e2 * inv_se - t2);
        dst[3] = sc * (e3 * inv_se - t3);

        if (a.loss_out2 != nullptr) {
            const float ce =
                -(t0 * (z0 - lse) + t1 * (z1 - lse) + t2 * (z2 - lse) + t3 * (z3 - lse));
            ce_loc += w_norm * ce;
        }
    }
    if (a.loss_out2 != nullptr) {
        const float ce_tot = warp_sum(ce_loc);
        if (lane == 0) {
            atomicAdd(&a.loss_out2[0], ce_tot * a.weight * a.loss_scale);
            atomicAdd(&a.loss_out2[1], 1.0F);
        }
    }
}

// ABC-2: Extract all-4-seat [B, 4, 4] + [B, hl_bins] BF16 probs from PrivV_ema (STACK: 0).
__global__ void __launch_bounds__(kThreads, 4) v72_extract_priv_vh_probs_bf16_kernel(
    RlExtractPrivVhProbsArgs a
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int b = static_cast<int>(blockIdx.x) * kWarpsPerBlk + warp;
    if (b >= a.batch) {
        return;
    }

    if (a.rank4_logits_rel != nullptr && a.out_rk4_bf16 != nullptr) {
        const Sz off16 = static_cast<Sz>(b) * 16U;
        const float z = (lane < 16) ? a.rank4_logits_rel[off16 + static_cast<Sz>(lane)] : -FLT_MAX;
        float mx = z;
        mx = fmaxf(mx, __shfl_xor_sync(kFullMask, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(kFullMask, mx, 2));
        const float ex = (lane < 16) ? expf(z - mx) : 0.0F;
        float se = ex;
        se += __shfl_xor_sync(kFullMask, se, 1);
        se += __shfl_xor_sync(kFullMask, se, 2);
        if (lane < 16) {
            a.out_rk4_bf16[off16 + static_cast<Sz>(lane)] =
                __float2bfloat16_rn(ex / fmaxf(se, 1.0e-30F));
        }
    }

    if (a.hlgauss_logits != nullptr && a.out_hlg_bf16 != nullptr && a.hl_bins > 0 &&
        a.hl_bins <= 32) {
        const Sz bins = static_cast<Sz>(a.hl_bins);
        const Sz off_h = static_cast<Sz>(b) * bins;
        const bool act = (lane < a.hl_bins);
        const float hz = act ? a.hlgauss_logits[off_h + static_cast<Sz>(lane)] : -FLT_MAX;
        const float hmx = warp_max(hz);
        const float hex = act ? expf(hz - hmx) : 0.0F;
        const float hse = warp_sum(hex);
        if (act) {
            a.out_hlg_bf16[off_h + static_cast<Sz>(lane)] =
                __float2bfloat16_rn(hex / fmaxf(hse, 1.0e-30F));
        }
    }
}

// ABC-2: Mask-preserving 4-seat Rank-4 target blend (STACK: 0).
// Strictly enforces valid_rk4 = hero_ok && (sum(src_rk4_soft) > 0.5F) BEFORE blending so
// zeroed held-out 1/8 TV lanes and non-hero rows NEVER get unmasked!
__global__ void __launch_bounds__(256, 4) v72_blend_actor_vh_rank4_kernel(
    RlBlendActorVhRank4Args a
) {
    const int row = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int total_rows = a.batch * 4;
    if (row >= total_rows) {
        return;
    }
    const int b = row >> 2;
    const Sz off4 = static_cast<Sz>(row) * 4U;
    const bool hero_ok = (a.hero_mask_opt == nullptr) || (a.hero_mask_opt[b] != 0U);
    const float y0 = a.src_rk4_soft[off4 + 0U];
    const float y1 = a.src_rk4_soft[off4 + 1U];
    const float y2 = a.src_rk4_soft[off4 + 2U];
    const float y3 = a.src_rk4_soft[off4 + 3U];
    const float ysum = y0 + y1 + y2 + y3;
    float* dst = a.dst_rk4_soft + off4;
    if (!hero_ok || !(ysum > 0.5F)) {
        dst[0] = 0.0F;
        dst[1] = 0.0F;
        dst[2] = 0.0F;
        dst[3] = 0.0F;
        return;
    }
    const float beta = fminf(fmaxf(a.beta, 0.0F), 1.0F);
    float p0 = fmaxf(__bfloat162float(a.priv_v_rk4_bf16[off4 + 0U]), 0.0F);
    float p1 = fmaxf(__bfloat162float(a.priv_v_rk4_bf16[off4 + 1U]), 0.0F);
    float p2 = fmaxf(__bfloat162float(a.priv_v_rk4_bf16[off4 + 2U]), 0.0F);
    float p3 = fmaxf(__bfloat162float(a.priv_v_rk4_bf16[off4 + 3U]), 0.0F);
    const float psum = p0 + p1 + p2 + p3;
    if (psum > 1.0e-6F) {
        const float inv_p = 1.0F / psum;
        p0 *= inv_p;
        p1 *= inv_p;
        p2 *= inv_p;
        p3 *= inv_p;
    } else {
        p0 = y0;
        p1 = y1;
        p2 = y2;
        p3 = y3;
    }
    const float omb = 1.0F - beta;
    dst[0] = omb * y0 + beta * p0;
    dst[1] = omb * y1 + beta * p1;
    dst[2] = omb * y2 + beta * p2;
    dst[3] = omb * y3 + beta * p3;
}

struct RlSmoothGpaEq12KernelArgs {
    RlSmoothGpaEq12Args base{};
    bool cautious_wd = false;
};

// MRG-2: Smooth GPA Eq. 12 displacement update (arXiv:2512.17131, STACK: 0).
__global__ void __launch_bounds__(256, 4) v72_smooth_gpa_eq12_kernel(RlSmoothGpaEq12KernelArgs ka) {
    const RlSmoothGpaEq12Args& a = ka.base;
    if (a.nonfinite_dev_opt != nullptr && *a.nonfinite_dev_opt != 0U) {
        return;
    }
    const Sz i =
        static_cast<Sz>(blockIdx.x) * static_cast<Sz>(blockDim.x) + static_cast<Sz>(threadIdx.x);
    if (i >= a.total_numel) {
        return;
    }
    const float y_old = a.y_old_f32[i];
    const float y_in = a.y_f32[i];
    const float z_old = a.z_f32[i];
    const float v73_lr_mult = (a.v73_lr_mult > 0.0F) ? a.v73_lr_mult : 1.0F;
    const float dw_lr_mult = (a.dw_lr_mult > 0.0F) ? a.dw_lr_mult : 1.0F;

    float grad_scale = 1.0F;
    float lr_i = a.lr_adamw;
    float wd_i = 0.0F;
    float l2i_i = 0.0F;

    if (a.use_muon) {
        if (i < a.muon_numel) {
            const bool is_sb =
                (i >= a.sb1_beg && i < a.sb1_end) || (i >= a.sb2_beg && i < a.sb2_end);
            const bool is_hero = (i >= a.hero_beg && i < a.hero_end);
            lr_i = is_hero ? (a.lr_muon * v73_lr_mult) : a.lr_muon;
            wd_i = is_sb ? 0.0F : a.muon_wd;
            l2i_i = (is_sb || a.init_f32_opt == nullptr) ? 0.0F : a.l2_init_wd;
        } else {
            const Sz rel = i - a.muon_numel;
            const Sz q = rel >> 2U;
            const unsigned int bit = 1U << static_cast<unsigned int>(rel & 3U);
            if (a.live_mask4_opt != nullptr && (a.live_mask4_opt[q] & bit) == 0U) {
                return;
            }
            const bool allow_wd = (a.wd_mask4_opt == nullptr) || ((a.wd_mask4_opt[q] & bit) != 0U);
            const bool is_dw =
                (i >= a.dw1_beg && i < a.dw1_end) || (i >= a.dw2_beg && i < a.dw2_end);
            const bool is_v73 = (a.v73_mask4_opt != nullptr) && ((a.v73_mask4_opt[q] & bit) != 0U);
            lr_i = a.lr_adamw * (is_dw ? dw_lr_mult : 1.0F) * (is_v73 ? v73_lr_mult : 1.0F);
            wd_i = allow_wd ? a.adam_wd : 0.0F;
            l2i_i = (allow_wd && a.init_f32_opt != nullptr) ? a.l2_init_wd : 0.0F;
        }
    } else {
        const std::uint8_t fl =
            (a.full_wd_mask_opt != nullptr) ? a.full_wd_mask_opt[i] : kRlAdamWdApply;
        if ((fl & kRlAdamPadMask) != 0U) {
            return;
        }
        const bool is_sb = (i >= a.sb1_beg && i < a.sb1_end) || (i >= a.sb2_beg && i < a.sb2_end);
        const bool allow_wd = !is_sb && ((fl & kRlAdamWdApply) != 0U);
        float lr_mult_i = 1.0F;
        if (i < a.muon_numel) {
            if (i >= a.hero_beg && i < a.hero_end) {
                lr_mult_i = v73_lr_mult;
            }
        } else {
            const Sz rel = i - a.muon_numel;
            const Sz q = rel >> 2U;
            const unsigned int bit = 1U << static_cast<unsigned int>(rel & 3U);
            const bool is_dw =
                (i >= a.dw1_beg && i < a.dw1_end) || (i >= a.dw2_beg && i < a.dw2_end);
            const bool is_v73 = (a.v73_mask4_opt != nullptr) && ((a.v73_mask4_opt[q] & bit) != 0U);
            lr_mult_i = (is_dw ? dw_lr_mult : 1.0F) * (is_v73 ? v73_lr_mult : 1.0F);
        }
        // Inner scalar-LR AdamW step produced y_in - y_old = -lr_adamw * u_eff; scale by
        // lr_mult_i so both the gradient step and decoupled WD/L2-Init honor v73/dw multipliers.
        grad_scale = lr_mult_i;
        lr_i = a.lr_adamw * lr_mult_i;
        wd_i = allow_wd ? a.adam_wd : 0.0F;
        l2i_i = (allow_wd && a.init_f32_opt != nullptr) ? a.l2_init_wd : 0.0F;
    }

    const float dz_grad = (y_in - y_old) * grad_scale;
    float dz = dz_grad;
    // Cautious WD (arXiv:2510.12402): dz_grad = -lr_i * u_eff, so u_eff * z_old > 0 iff
    // dz_grad * z_old < 0. L2-Init anchor decay stays unconditional (matching Muon & TPU optim.py).
    if (wd_i > 0.0F && (!ka.cautious_wd || (dz_grad * z_old < 0.0F))) {
        dz -= lr_i * wd_i * z_old;
    }
    if (l2i_i > 0.0F && a.init_f32_opt != nullptr) {
        dz -= lr_i * l2i_i * (z_old - a.init_f32_opt[i]);
    }
    const float z_new = z_old + dz;
    const float y_new = a.mu_x * y_old + (1.0F - a.mu_x) * z_old + (1.0F - a.mu_x * a.mu_y) * dz;
    a.z_f32[i] = z_new;
    a.y_f32[i] = y_new;
    if (a.y_bf16_opt != nullptr) {
        a.y_bf16_opt[i] = __float2bfloat16_rn(y_new);
    }
}

// MRG-2: Recover Smooth GPA primal average x = (1 / mu_y) * y + (1 - 1 / mu_y) * z (STACK: 0).
__global__ void __launch_bounds__(256, 4) v72_recover_gpa_primal_x_kernel(
    RlRecoverGpaPrimalXArgs a
) {
    const Sz idx = (static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x)) * 4U;
    const float inv_my = 1.0F / fmaxf(a.mu_y, 1.0e-6F);
    const float one_m = 1.0F - inv_my;
    if (idx + 4U <= a.numel) {
        const float4 y = *reinterpret_cast<const float4*>(a.y_f32 + idx);
        const float4 z = *reinterpret_cast<const float4*>(a.z_f32 + idx);
        *reinterpret_cast<float4*>(a.x_out_f32 + idx) = make_float4(
            inv_my * y.x + one_m * z.x,
            inv_my * y.y + one_m * z.y,
            inv_my * y.z + one_m * z.z,
            inv_my * y.w + one_m * z.w
        );
    } else {
        for (Sz i = idx; i < a.numel; ++i) {
            a.x_out_f32[i] = inv_my * a.y_f32[i] + one_m * a.z_f32[i];
        }
    }
}

// L2 ball projection cap for small 1D vectors (e.g. nap_w_out_cap on scorer.w_out, STACK: 0).
__global__ void __launch_bounds__(256, 1) v72_cap_l2_norm_f32_kernel(RlCapL2NormArgs a) {
    if (a.nonfinite_dev_opt != nullptr && *a.nonfinite_dev_opt != 0U) {
        return;
    }
    if (a.numel <= 0 || !(a.max_norm > 0.0F) || a.vec_f32 == nullptr) {
        return;
    }
    __shared__ float s_red[8];
    const int tid = static_cast<int>(threadIdx.x);
    float sq = 0.0F;
    for (int i = tid; i < a.numel; i += 256) {
        const float v = a.vec_f32[i];
        sq += v * v;
    }
    sq = warp_sum(sq);
    if ((tid & 31) == 0) {
        s_red[tid >> 5] = sq;
    }
    __syncthreads();
    if (tid == 0) {
        const float tot =
            s_red[0] + s_red[1] + s_red[2] + s_red[3] + s_red[4] + s_red[5] + s_red[6] + s_red[7];
        const float nrm = sqrtf(tot + 1.0e-12F);
        s_red[0] = (nrm > a.max_norm) ? (a.max_norm / nrm) : 1.0F;
    }
    __syncthreads();
    const float sc = s_red[0];
    if (sc < 1.0F) {
        for (int i = tid; i < a.numel; i += 256) {
            const float nv = a.vec_f32[i] * sc;
            a.vec_f32[i] = nv;
            if (a.vec_bf16_opt != nullptr) {
                a.vec_bf16_opt[i] = __float2bfloat16_rn(nv);
            }
        }
    }
}

}  // namespace

void launch_v72_league_slice_pack_cands(const RlLeagueSlicePackArgs& a, cudaStream_t stream) {
    if (a.d_tc_opp_out != nullptr) {
        ck_launch(
            cudaMemsetAsync(a.d_tc_opp_out, 0, sizeof(U32), stream),
            "v72_league_slice_pack_cands zero tc_opp"
        );
    }
    if (a.slice_len <= 0 || a.slice_start < 0 || a.desc_compact_in == nullptr ||
        a.offsets_in == nullptr || a.lc_in == nullptr || a.opp_desc_out == nullptr ||
        a.opp_offsets_out == nullptr || a.d_tc_opp_out == nullptr) {
        return;
    }
    const unsigned int blks = static_cast<unsigned int>((a.slice_len + 7) / 8);
    v72_league_slice_pack_cands_kernel<<<blks, 256U, 0U, stream>>>(a);
    ck_launch(cudaGetLastError(), "v72_league_slice_pack_cands");
}

void launch_v72_extract_q_rank4_probs_bf16(const RlExtractQRank4ProbsArgs& a, cudaStream_t stream) {
    const int tot = a.tc0 + a.tc1;
    if (tot <= 0 || a.q_rk4_logits == nullptr || a.dst0_bf16 == nullptr) {
        return;
    }
    const unsigned int blks = static_cast<unsigned int>((tot + 255) / 256);
    v72_extract_q_rank4_probs_bf16_kernel<<<blks, 256U, 0U, stream>>>(a);
    ck_launch(cudaGetLastError(), "v72_extract_q_rank4_probs_bf16");
}

void launch_v72_q_pub_rank4_distill_bwd(const RlQPubRank4DistillBwdArgs& a, cudaStream_t stream) {
    if (a.batch <= 0 || a.offsets == nullptr || a.legal_count == nullptr || a.old_logp == nullptr ||
        a.actor_q_pub_logits == nullptr || a.priv_q_rk4_probs_bf16 == nullptr ||
        a.d_q_pub_out == nullptr) {
        return;
    }
    const unsigned int blks =
        static_cast<unsigned int>((a.batch + kWarpsPerBlk - 1) / kWarpsPerBlk);
    v72_q_pub_rank4_distill_bwd_kernel<<<blks, kThreads, 0U, stream>>>(a);
    ck_launch(cudaGetLastError(), "v72_q_pub_rank4_distill_bwd");
}

void launch_v72_extract_priv_vh_probs_bf16(const RlExtractPrivVhProbsArgs& a, cudaStream_t stream) {
    if (a.batch <= 0) {
        return;
    }
    const unsigned int blks =
        static_cast<unsigned int>((a.batch + kWarpsPerBlk - 1) / kWarpsPerBlk);
    v72_extract_priv_vh_probs_bf16_kernel<<<blks, kThreads, 0U, stream>>>(a);
    ck_launch(cudaGetLastError(), "v72_extract_priv_vh_probs_bf16");
}

void launch_v72_blend_actor_vh_rank4(const RlBlendActorVhRank4Args& a, cudaStream_t stream) {
    if (a.batch <= 0 || a.src_rk4_soft == nullptr || a.priv_v_rk4_bf16 == nullptr ||
        a.dst_rk4_soft == nullptr) {
        return;
    }
    const int rows = a.batch * 4;
    const unsigned int blks = static_cast<unsigned int>((rows + 255) / 256);
    v72_blend_actor_vh_rank4_kernel<<<blks, 256U, 0U, stream>>>(a);
    ck_launch(cudaGetLastError(), "v72_blend_actor_vh_rank4");
}

void launch_v72_smooth_gpa_eq12(
    const RlSmoothGpaEq12Args& a,
    bool cautious_wd,
    cudaStream_t stream
) {
    if (a.total_numel == 0U || a.y_f32 == nullptr || a.z_f32 == nullptr || a.y_old_f32 == nullptr) {
        return;
    }
    const unsigned int blks = static_cast<unsigned int>((a.total_numel + 255U) / 256U);
    v72_smooth_gpa_eq12_kernel<<<blks, 256U, 0U, stream>>>({a, cautious_wd});
    ck_launch(cudaGetLastError(), "v72_smooth_gpa_eq12");
}

void launch_v72_smooth_gpa_eq12(const RlSmoothGpaEq12Args& a, cudaStream_t stream) {
    launch_v72_smooth_gpa_eq12(a, false, stream);
}

void launch_v72_recover_gpa_primal_x(const RlRecoverGpaPrimalXArgs& a, cudaStream_t stream) {
    if (a.numel == 0U || a.y_f32 == nullptr || a.z_f32 == nullptr || a.x_out_f32 == nullptr) {
        return;
    }
    const Sz vecs = (a.numel + 3U) / 4U;
    const unsigned int blks = static_cast<unsigned int>((vecs + 255U) / 256U);
    v72_recover_gpa_primal_x_kernel<<<blks, 256U, 0U, stream>>>(a);
    ck_launch(cudaGetLastError(), "v72_recover_gpa_primal_x");
}

void launch_v72_cap_l2_norm_f32(const RlCapL2NormArgs& a, cudaStream_t stream) {
    if (a.numel <= 0 || !(a.max_norm > 0.0F) || a.vec_f32 == nullptr) {
        return;
    }
    v72_cap_l2_norm_f32_kernel<<<1U, 256U, 0U, stream>>>(a);
    ck_launch(cudaGetLastError(), "v72_cap_l2_norm_f32");
}

void v72_recover_gpa_primal_x(
    const V72ModelParams& actor,
    const float* y_f32,
    const float* z_f32,
    float* x_out_f32,
    float mu_y,
    float nap_w_out_cap,
    cudaStream_t stream
) {
    if (actor.master_f32 == nullptr || actor.total_numel == 0U || y_f32 == nullptr ||
        z_f32 == nullptr || x_out_f32 == nullptr) {
        return;
    }
    launch_v72_recover_gpa_primal_x({y_f32, z_f32, x_out_f32, actor.total_numel, mu_y}, stream);
    const int W = actor.cfg.width;
    if (actor.f32.w_sb1 != nullptr) {
        const Sz off_sb1 = static_cast<Sz>(actor.f32.w_sb1 - actor.master_f32);
        hydra3::kernels::v8::launch_v8_simbav2_weight_l2_proj(
            W,
            W,
            x_out_f32 + off_sb1,
            nullptr,
            1.0e-6F,
            stream,
            nullptr
        );
    }
    if (actor.f32.w_sb2 != nullptr) {
        const Sz off_sb2 = static_cast<Sz>(actor.f32.w_sb2 - actor.master_f32);
        hydra3::kernels::v8::launch_v8_simbav2_weight_l2_proj(
            W,
            W,
            x_out_f32 + off_sb2,
            nullptr,
            1.0e-6F,
            stream,
            nullptr
        );
    }
    if (nap_w_out_cap > 0.0F && actor.f32.w_scorer_out != nullptr) {
        const Sz off_wout = static_cast<Sz>(actor.f32.w_scorer_out - actor.master_f32);
        launch_v72_cap_l2_norm_f32(
            {x_out_f32 + off_wout, nullptr, nullptr, W, nap_w_out_cap},
            stream
        );
    }
    if (actor.cfg.enable_s3_equiv) {
        v72_project_s3_equiv_flat(actor, x_out_f32, stream);
    }
}

}  // namespace hydra3::v72
