#pragma once
#include <algorithm>
#include <cmath>
#include <cstring>

#include "kernels.hpp"

namespace hydra3::vgrp {

inline void H3Grp2Mlp::sanitize_iw(const std::uint8_t in[4], std::uint8_t out[4]) noexcept {
    unsigned m = 0U;
    for (int i = 0; i < 4; ++i) {
        m |= (in[i] < 4U) ? (1U << in[i]) : 0U;
        out[i] = in[i];
    }
    if (m != 0xFU) {
        for (int i = 0; i < 4; ++i) {
            out[i] = static_cast<std::uint8_t>(i);
        }
    }
}

inline int H3Grp2Mlp::compute_rank(
    const std::int32_t sc_pts[4],
    const std::uint8_t iw[4],
    int target
) noexcept {
    const int t = target & 3;
    const std::int32_t st = sc_pts[t];
    const std::uint8_t wt = iw[t];
    int rk = 0;
    for (int p = 0; p < 4; ++p) {
        if (p != t && (sc_pts[p] > st || (sc_pts[p] == st && iw[p] < wt))) {
            ++rk;
        }
    }
    return rk;
}

inline bool H3Grp2Mlp::game_ends(
    const std::int32_t sc_pts[4],
    const std::uint8_t iw[4],
    int dealer,
    int round_num,
    bool dealer_continues,
    const RuleParams& r
) noexcept {
    if (r.tobi_enabled && (sc_pts[0] < 0 || sc_pts[1] < 0 || sc_pts[2] < 0 || sc_pts[3] < 0)) {
        return true;
    }
    const bool final_round = (round_num >= r.round_limit);
    const bool last_extra = (round_num >= r.round_limit + r.sudden_death_rounds);
    const bool deal_passes =
        !dealer_continues || (r.agariyame_enabled && compute_rank(sc_pts, iw, dealer & 3) == 0);
    const std::int32_t mx01 = (sc_pts[0] > sc_pts[1]) ? sc_pts[0] : sc_pts[1];
    const std::int32_t mx23 = (sc_pts[2] > sc_pts[3]) ? sc_pts[2] : sc_pts[3];
    const std::int32_t best_sc = (mx01 > mx23) ? mx01 : mx23;
    if (r.west_round_enabled) {
        return (last_extra && !dealer_continues) ||
            (final_round && deal_passes && best_sc >= r.target_score);
    }
    return final_round && deal_passes;
}

inline void H3Grp2Mlp::encode_features(
    const std::int32_t sc_pts[4],
    const std::uint8_t init_wind[4],
    int gk,
    int honba,
    int kyo,
    const RuleParams& r,
    float x[25]
) noexcept {
    std::uint8_t iw[4];
    sanitize_iw(init_wind, iw);
    float iws[4] = {};
    for (int p = 0; p < 4; ++p) {
        iws[iw[p]] = static_cast<float>(sc_pts[p]);
    }
    const float mean = 0.25F * (iws[0] + iws[1] + iws[2] + iws[3]);
    std::memset(x, 0, 25U * sizeof(float));
    x[0] = static_cast<float>(gk) / 12.0F;
    x[1] = static_cast<float>(honba) / 8.0F;
    x[2] = static_cast<float>(kyo) / 4.0F;
    for (int i = 0; i < 4; ++i) {
        x[3 + i] = (iws[i] - 25000.0F) / 10000.0F;
        x[7 + i] = (iws[i] - mean) / 10000.0F;
    }
    const int gk_clamped = std::clamp(gk, 0, 11);
    x[11 + gk_clamped] = 1.0F;
    x[23] = (r.west_round_enabled && gk >= r.round_limit + 1) ? 1.0F : 0.0F;
    x[24] = (gk == r.round_limit ||
             (r.west_round_enabled && gk >= r.round_limit + r.sudden_death_rounds))
        ? 1.0F
        : 0.0F;
}

inline void H3Grp2Mlp::eval_probs_mlp_only(
    const std::int32_t sc_pts[4],
    const std::uint8_t init_wind[4],
    int gk,
    int honba,
    int kyo,
    const RuleParams& r,
    float out_probs[4][4]
) const noexcept {
    std::uint8_t iw[4];
    sanitize_iw(init_wind, iw);
    float p24[24];
    if (!loaded_) {
        eval_plackett_luce_24(sc_pts, iw, gk, r, p24);
    } else {
        alignas(64) float x32[32] = {};
        encode_features(sc_pts, iw, gk, honba, kyo, r, x32);
        eval_mlp_single_p24(x32, p24);
    }
    marginalize_p24(p24, iw, out_probs);
}

inline void H3Grp2Mlp::eval_post_kyoku_probs(
    const std::int32_t sc_pts[4],
    const std::uint8_t init_wind[4],
    int dealer,
    int rnd,
    bool dealer_cont,
    int next_honba,
    int next_kyo,
    const RuleParams& r,
    float out_probs[4][4],
    bool* out_ended
) const noexcept {
    std::uint8_t iw[4];
    sanitize_iw(init_wind, iw);
    if (game_ends(sc_pts, iw, dealer, rnd, dealer_cont, r)) {
        std::memset(out_probs, 0, 16U * sizeof(float));
        for (int p = 0; p < 4; ++p) {
            const int rk = compute_rank(sc_pts, iw, p);
            out_probs[p][rk] = 1.0F;
        }
        if (out_ended != nullptr) {
            *out_ended = true;
        }
        return;
    }
    if (out_ended != nullptr) {
        *out_ended = false;
    }
    eval_probs_mlp_only(
        sc_pts,
        iw,
        dealer_cont ? rnd : (rnd + 1),
        next_honba,
        next_kyo,
        r,
        out_probs
    );
}

inline GrpEvalResult H3Grp2Mlp::eval_mlp_only(
    const std::int32_t sc_pts[4],
    const std::uint8_t init_wind[4],
    int gk,
    int honba,
    int kyo,
    const float payoff[4],
    const RuleParams& r
) const noexcept {
    const float* pf = (payoff != nullptr) ? payoff : kDefaultPayoffPl120;
    GrpEvalResult res{};
    eval_probs_mlp_only(sc_pts, init_wind, gk, honba, kyo, r, res.probs);
    for (int ph = 0; ph < 4; ++ph) {
        res.util[ph] = dot4(res.probs[ph], pf);
    }
    return res;
}

inline GrpEvalResult H3Grp2Mlp::eval_post_kyoku(
    const std::int32_t sc_pts[4],
    const std::uint8_t init_wind[4],
    int dealer,
    int rnd,
    bool dealer_cont,
    int next_honba,
    int next_kyo,
    const float payoff[4],
    const RuleParams& r
) const noexcept {
    const float* pf = (payoff != nullptr) ? payoff : kDefaultPayoffPl120;
    GrpEvalResult res{};
    eval_post_kyoku_probs(
        sc_pts,
        init_wind,
        dealer,
        rnd,
        dealer_cont,
        next_honba,
        next_kyo,
        r,
        res.probs,
        &res.ended
    );
    for (int ph = 0; ph < 4; ++ph) {
        res.util[ph] = dot4(res.probs[ph], pf);
    }
    return res;
}

inline void H3Grp2Mlp::eval_post_kyoku_per_seat_u4(
    const std::int32_t sc_pts[4],
    const std::uint8_t init_wind[4],
    int dealer,
    int rnd,
    bool dealer_cont,
    int next_honba,
    int next_kyo,
    const float u4_per_seat[4][4],
    float out_v4[4],
    const RuleParams& r
) const noexcept {
    float probs[4][4];
    eval_post_kyoku_probs(
        sc_pts,
        init_wind,
        dealer,
        rnd,
        dealer_cont,
        next_honba,
        next_kyo,
        r,
        probs
    );
    for (int s = 0; s < 4; ++s) {
        out_v4[s] = dot4(probs[s], u4_per_seat[s]);
    }
}

inline void H3Grp2Mlp::eval_vgrp_u4_per_seat_and_jacobian(
    int round,
    int honba,
    int kyotaku,
    const std::int32_t scores4_pts[4],
    const float u4_per_seat[4][4],
    float out_v4[4],
    float out_dv_dpts4[4],
    const std::uint8_t init_wind_opt[4],
    int dealer_opt,
    const RuleParams& r
) const noexcept {
    std::uint8_t iw_raw[4] = {0U, 1U, 2U, 3U};
    if (init_wind_opt != nullptr) {
        for (int p = 0; p < 4; ++p) {
            iw_raw[p] = init_wind_opt[p];
        }
    }
    std::uint8_t iw[4];
    sanitize_iw(iw_raw, iw);
    int oya = (dealer_opt >= 0) ? (dealer_opt & 3) : (round & 3);
    if (dealer_opt < 0 && init_wind_opt != nullptr) {
        const std::uint8_t target_w = static_cast<std::uint8_t>(round & 3);
        for (int p = 0; p < 4; ++p) {
            if (iw[p] == target_w) {
                oya = p;
                break;
            }
        }
    }

    // Base pre-step V_grp at current kyoku (or exact terminal if already
    // busted/ended).
    float base_probs[4][4];
    const int max_gk = r.round_limit + (r.west_round_enabled ? r.sudden_death_rounds : 0);
    const bool already_term = (round > max_gk) ||
        (r.tobi_enabled &&
         (scores4_pts[0] < 0 || scores4_pts[1] < 0 || scores4_pts[2] < 0 || scores4_pts[3] < 0));
    if (already_term) {
        std::memset(base_probs, 0, sizeof(base_probs));
        for (int p = 0; p < 4; ++p) {
            base_probs[p][compute_rank(scores4_pts, iw, p)] = 1.0F;
        }
    } else {
        eval_probs_mlp_only(scores4_pts, iw, round, honba, kyotaku, r, base_probs);
    }
    for (int s = 0; s < 4; ++s) {
        out_v4[s] = dot4(base_probs[s], u4_per_seat[s]);
    }

    // Build 4 zero-sum +8000 and 4 zero-sum -8000 post-kyoku states.
    // Batch all non-terminal MLP evaluations 4-at-a-time so W1/W2/W3 stay hot in
    // L1/L2!
    constexpr std::int32_t kDeltaPts = 8000;
    constexpr float kInvTwoDelta = 1.0F / static_cast<float>(2 * kDeltaPts);

    float v_plus[4] = {};
    float v_minus[4] = {};

    auto eval_four_perturbed = [&](bool is_plus, float out_u[4]) noexcept {
        alignas(64) float x_batch[4][32] = {};
        int mlp_seats[4] = {};
        int n_mlp = 0;
        for (int s = 0; s < 4; ++s) {
            std::int32_t sc[4];
            for (int p = 0; p < 4; ++p) {
                sc[p] = scores4_pts[p];
            }
            if (is_plus) {
                sc[s] += kDeltaPts;
                if (s == oya) {
                    for (int p = 0; p < 4; ++p) {
                        if (p != s) {
                            sc[p] -= (p == ((s + 1) & 3)) ? 2600 : 2700;
                        }
                    }
                } else {
                    for (int p = 0; p < 4; ++p) {
                        if (p != s) {
                            sc[p] -= (p == oya) ? 4000 : 2000;
                        }
                    }
                }
            } else {
                sc[s] -= kDeltaPts;
                // Give +8000 to highest-scoring opponent (or split evenly across
                // opponents) using zero-sum conservation; splitting across 3 opponents
                // avoids single-opponent discontinuity while staying strictly G^-
                // measurable.
                for (int p = 0; p < 4; ++p) {
                    if (p != s) {
                        sc[p] += (p == ((s + 1) & 3)) ? 2600 : 2700;
                    }
                }
            }

            const bool d_cont = is_plus && (s == oya);
            const int nxt_rnd = d_cont ? round : (round + 1);
            const int nxt_honba = d_cont ? (honba + 1) : 0;
            if (game_ends(sc, iw, oya, round, d_cont, r)) {
                const int rk = compute_rank(sc, iw, s);
                out_u[s] = u4_per_seat[s][rk];
            } else if (!loaded_) {
                float p24[24];
                float probs[4][4];
                eval_plackett_luce_24(sc, iw, nxt_rnd, r, p24);
                marginalize_p24(p24, iw, probs);
                out_u[s] = dot4(probs[s], u4_per_seat[s]);
            } else {
                encode_features(sc, iw, nxt_rnd, nxt_honba, 0, r, x_batch[n_mlp]);
                mlp_seats[n_mlp++] = s;
            }
        }
        if (n_mlp == 4) {
            float p24_4[4][24];
            eval_mlp_batch4_p24(x_batch, p24_4);
            for (int b = 0; b < 4; ++b) {
                const int s = mlp_seats[b];
                float probs[4][4];
                marginalize_p24(p24_4[b], iw, probs);
                out_u[s] = dot4(probs[s], u4_per_seat[s]);
            }
        } else {
            for (int b = 0; b < n_mlp; ++b) {
                const int s = mlp_seats[b];
                float p24[24];
                float probs[4][4];
                eval_mlp_single_p24(x_batch[b], p24);
                marginalize_p24(p24, iw, probs);
                out_u[s] = dot4(probs[s], u4_per_seat[s]);
            }
        }
    };

    eval_four_perturbed(true, v_plus);
    eval_four_perturbed(false, v_minus);

    for (int s = 0; s < 4; ++s) {
        const float diff = v_plus[s] - v_minus[s];
        out_dv_dpts4[s] = (diff > 0.0F) ? (diff * kInvTwoDelta) : 0.0F;
    }
}

inline void H3Grp2Mlp::eval_vgrp_u4_and_jacobian(
    int round,
    int honba,
    int kyotaku,
    const std::int32_t scores4_pts[4],
    const float u4_4[4],
    float out_v4[4],
    float out_dv_dpts4[4],
    const std::uint8_t init_wind_opt[4],
    int dealer_opt,
    const RuleParams& r
) const noexcept {
    const float* pf = (u4_4 != nullptr) ? u4_4 : kDefaultPayoffPl120;
    float u4_per_seat[4][4];
    for (int s = 0; s < 4; ++s) {
        for (int rk = 0; rk < 4; ++rk) {
            u4_per_seat[s][rk] = pf[rk];
        }
    }
    eval_vgrp_u4_per_seat_and_jacobian(
        round,
        honba,
        kyotaku,
        scores4_pts,
        u4_per_seat,
        out_v4,
        out_dv_dpts4,
        init_wind_opt,
        dealer_opt,
        r
    );
}
}  // namespace hydra3::vgrp
