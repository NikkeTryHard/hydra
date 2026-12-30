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

#include "hydra3/shared/simbav2_hlgauss.cuh"
#include "hydra3/v72/v72_model.hpp"
#include "hydra3/v72/v72_rl.hpp"
#include "hydra3/v72/v72_rng.hpp"
#include "hydra3/v72/v72_wave4_ops.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/token_wire.hpp"
#include "v72/runtime/v72_terminal_critic.cuh"
#include "v72_rl_ops_detail.cuh"

namespace hydra3::v72 {
using namespace rl_ops_detail;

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

}  // namespace hydra3::v72
