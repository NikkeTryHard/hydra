#pragma once

#include "belief_repair_riichi.hpp"

namespace hydra3::tpu_host {
namespace belief_detail {

// Conservation-exact wall-only non-Riichi open-meld & dama shanten/tenpai
// matching: Restores realistic open-meld tenpai (~40-85% by meld count & turn)
// and concealed dama tenpai via B1/B2-calibrated wall-only swaps, including
// defensive worlds (tilted x1.25), while keeping exact 37-face, aka5, and
// zone-size conservation and never perturbing other opponents.
inline void refine_non_riichi_shanten_swar(
    const Tables& tb,
    u8 w4[4][37],
    const BeliefGameMeta& meta,
    const float* b1_4x37,
    const float* b2_3x34,
    u64 seed,
    int kw,
    bool is_def = false,
    float b2_logit_bias = 0.0F,
    const State* root = nullptr,
    const RuleConfig* rules = nullptr,
    bool b2_is_nwm = false,
    u8 constructed_mask = 0U
) noexcept {
    static constexpr float kAlphaB1 = 0.35F;
    static constexpr float kAlphaB2 = 0.65F;
    const bool use_b1 = (b1_4x37 != nullptr);
    const bool use_b2 = (b2_3x34 != nullptr);
    const bool use_hoisted_b1 = use_b1 && meta.has_hoisted_log_b1;
    const bool use_hoisted_b2 = use_b2 && meta.has_hoisted_b2_cal &&
        meta.hoisted_b2_logit_bias == b2_logit_bias && meta.hoisted_b2_is_nwm == b2_is_nwm;
    const bool check_yaku = (root != nullptr && rules != nullptr);
    for (int z = 0; z < 3; ++z) {
        if (((meta.riichi_mask >> z) & 1) != 0) {
            continue;
        }
        if (((constructed_mask >> static_cast<u32>(z)) & 1U) != 0U) {
            continue;
        }
        const int m = clamp_int(meta.opp_melds[z], 0, 4);
        const int disc = std::max(0, meta.opp_disc_cnt[z]);
        float b2_cal_local[34] = {};
        const float* b2_cal_ptr = b2_cal_local;
        float p_b2_tenpai = 0.0F;
        if (use_b2) {
            if (use_hoisted_b2) {
                b2_cal_ptr = meta.b2_cal[z];
                p_b2_tenpai = meta.p_b2_tenpai[z];
            } else {
                p_b2_tenpai = compute_b2_cal_row(
                    b2_3x34 + static_cast<std::size_t>(z) * 34U,
                    b2_logit_bias,
                    b2_cal_local,
                    b2_is_nwm
                );
            }
        }
        const float p_tenpai_eff = (b2_is_nwm && use_b2)
            ? (is_def ? std::min(0.95F, 1.25F * p_b2_tenpai) : p_b2_tenpai)
            : compute_non_riichi_tenpai_prob(m, disc, p_b2_tenpai, is_def);
        const bool want_tenpai = (non_riichi_tenpai_u01(seed, kw, z) < p_tenpai_eff);

        int target_sh = 99;
        int max_swaps = 0;
        if (want_tenpai) {
            target_sh = 0;
            max_swaps = (m >= 1) ? 3 : 2;
        } else if (m >= 1 || disc >= 5) {
            target_sh = (m >= 2) ? 1 : ((disc >= 10) ? 1 : 2);
            max_swaps = (m >= 1) ? 2 : 1;
        } else {
            continue;
        }

        u8 h34[34];
        const int tot = fold34(w4[z], h34);
        if (tot <= 0 || tot > 13 || (tot % 3) != 1) {
            continue;
        }
        const int op =
            (root != nullptr) ? ((static_cast<int>(root->current_player) + 1 + z) & 3) : -1;
        const int mc = clamp_int((13 - tot + 1) / 3, 0, 4);

        int cur_sh = shanten_u8(tb, h34, mc);
        if (cur_sh == 0 && tenpai_mask_u8(tb, h34, mc) == 0ULL) {
            cur_sh = 1;
        }
        if (cur_sh <= target_sh) {
            continue;
        }

        float log_b1_local[34] = {};
        const float* log_b1_ptr = log_b1_local;
        if (use_b1) {
            if (use_hoisted_b1) {
                log_b1_ptr = meta.log_b1_34[z];
            } else {
                const float* b1_row = b1_4x37 + static_cast<std::size_t>(z) * 37U;
                for (int f = 0; f < 34; ++f) {
                    const int rf = red_slot(f);
                    float raw_p = b1_row[f];
                    if (rf >= 0) {
                        const int cb = static_cast<int>(w4[0][f]) + static_cast<int>(w4[1][f]) +
                            static_cast<int>(w4[2][f]) + static_cast<int>(w4[3][f]);
                        const int cr = static_cast<int>(w4[0][rf]) + static_cast<int>(w4[1][rf]) +
                            static_cast<int>(w4[2][rf]) + static_cast<int>(w4[3][rf]);
                        if (cb + cr > 0) {
                            raw_p = (static_cast<float>(cb) * b1_row[f] +
                                     static_cast<float>(cr) * b1_row[rf]) /
                                static_cast<float>(cb + cr);
                        }
                    }
                    const float safe_p =
                        (std::isfinite(raw_p) && raw_p > 1.0e-5F) ? raw_p : 1.0e-5F;
                    log_b1_local[f] = std::log(safe_p);
                }
            }
        }
        u8 wall34[34] = {};
        u8 other_opp34[34] = {};
        for (int f = 0; f < 34; ++f) {
            const int rf = red_slot(f);
            wall34[f] = static_cast<u8>(w4[3][f] + ((rf >= 0) ? w4[3][rf] : 0));
            int other_c = 0;
            for (int d = 0; d < 3; ++d) {
                if (d != z) {
                    other_c +=
                        static_cast<int>(w4[d][f]) + ((rf >= 0) ? static_cast<int>(w4[d][rf]) : 0);
                }
            }
            other_opp34[f] = static_cast<u8>(other_c);
        }
        const u64 genb_z = meta.genb[z];

        for (int sw = 0; sw < max_swaps && cur_sh > target_sh; ++sw) {
            int best_rc = cur_sh * 8;
            int best_sh = cur_sh;
            int bo = -1, bi = -1;
            float best_cost = 1.0e30F;
            u64 bk = ~0ULL;
            SuitDecompShanten sd;
            sd.build(tb, h34, wall34, mc);
            int c_in[34];
            int n_ci = 0;
            unsigned in_smask = 0U;
            for (int j = 0; j < sd.n_in; ++j) {
                const int inf = sd.in_list[j];
                if (sd.sh_plus[inf] < cur_sh) {
                    c_in[n_ci++] = inf;
                    in_smask |= 1U << static_cast<unsigned>(SuitDecompShanten::face_suit(inf));
                }
            }
            if (n_ci == 0) {
                break;
            }
            for (int i = 0; i < sd.n_out; ++i) {
                const int of = sd.out_list[i];
                if (sd.sh_minus[of] > cur_sh) {
                    continue;
                }
                const auto octx = sd.make_out_ctx(h34, of, in_smask);
                for (int j = 0; j < n_ci; ++j) {
                    const int inf = c_in[j];
                    if (inf == of) {
                        continue;
                    }
                    const int sh = sd.eval_swap(tb, h34, octx, inf);
                    if (sh >= cur_sh || sh * 8 > best_rc) {
                        continue;
                    }
                    int pen = 0;
                    u64 cw = 0ULL;
                    u64 live_cw = 0ULL;
                    if (sh == 0) {
                        --h34[of];
                        ++h34[inf];
                        cw = tenpai_mask_u8(tb, h34, mc);
                        if (cw == 0ULL) {
                            --h34[inf];
                            ++h34[of];
                            continue;
                        }
                        if ((cw & genb_z) != 0ULL) {
                            pen += ((cw & ~genb_z) == 0ULL) ? 2 : 1;
                        }
                        live_cw = ((cw & ~genb_z) != 0ULL) ? (cw & ~genb_z) : cw;
                        bool has_unseen_live = false;
                        for (u64 wm = live_cw; wm != 0ULL; wm &= wm - 1ULL) {
                            const int wf = std::countr_zero(wm);
                            const int avail_wf = static_cast<int>(wall34[wf]) +
                                static_cast<int>(other_opp34[wf]) - ((wf == inf) ? 1 : 0) +
                                ((wf == of) ? 1 : 0);
                            if (avail_wf > 0) {
                                has_unseen_live = true;
                                break;
                            }
                        }
                        if (!has_unseen_live) {
                            pen += 1;
                        }
                        if (check_yaku && live_cw != 0ULL) {
                            static constexpr i8 kZeroDora[kTileTypes] = {};
                            i8 cand_h37[kTileTypesWithRed] = {};
                            for (int f = 0; f < kTileTypes; ++f) {
                                cand_h37[f] = static_cast<i8>(h34[f]);
                            }
                            bool has_valid_yaku = false;
                            int checked_waits = 0;
                            for (u64 wm = live_cw; wm != 0ULL && checked_waits < 3;
                                 wm &= wm - 1ULL, ++checked_waits) {
                                const int wf = std::countr_zero(wm);
                                if (eval_seat_yaku(
                                        tb,
                                        *rules,
                                        *root,
                                        op,
                                        cand_h37,
                                        wf,
                                        true,
                                        kZeroDora
                                    )
                                        .has_yaku) {
                                    has_valid_yaku = true;
                                    break;
                                }
                            }
                            if (!has_valid_yaku) {
                                pen += 2;
                            }
                        }
                        --h34[inf];
                        ++h34[of];
                    }
                    const int rc = sh * 8 + pen;
                    if (rc > best_rc) {
                        continue;
                    }
                    const u64 km = splitmix64(
                        seed ^ (static_cast<u64>(kw) * 0x9E3779B97F4A7C15ULL) ^
                        (static_cast<u64>(z) << 56U) ^ (static_cast<u64>(sw) << 44U) ^
                        (static_cast<u64>(of) << 8U) ^ static_cast<u64>(inf)
                    );
                    float bcost = use_b1 ? (-kAlphaB1 * (log_b1_ptr[inf] - log_b1_ptr[of])) : 0.0F;
                    const bool has_b2_term = (use_b2 && sh == 0 && live_cw != 0ULL);
                    if (has_b2_term) {
                        float max_bw = 1.0e-4F;
                        for (u64 wm = live_cw; wm != 0ULL; wm &= wm - 1ULL) {
                            const int wf = std::countr_zero(wm);
                            max_bw = std::max(max_bw, b2_cal_ptr[wf]);
                        }
                        bcost -= kAlphaB2 * std::log(std::max(max_bw, 1.0e-4F));
                    }
                    if (use_b1 || has_b2_term) {
                        const u64 gh = splitmix64(km ^ 0xA24BAED4963EE407ULL);
                        bcost -= kRepairGumbelTemp * gumbel01_from_hash(gh);
                    }
                    if (rc == best_rc && bcost > best_cost + 1.0e-5F) {
                        continue;
                    }
                    const bool better = (rc < best_rc) ||
                        (rc == best_rc &&
                         (bcost < best_cost - 1.0e-5F ||
                          (std::fabs(bcost - best_cost) <= 1.0e-5F && km < bk)));
                    if (better) {
                        best_rc = rc;
                        best_sh = sh;
                        best_cost = bcost;
                        bk = km;
                        bo = of;
                        bi = inf;
                    }
                }
            }
            if (bo < 0 || bi < 0) {
                break;
            }
            const int rfo = red_slot(bo), rfi = red_slot(bi);
            const int ot = (w4[z][bo] > 0U || rfo < 0) ? bo : rfo;
            const int it = (w4[3][bi] > 0U || rfi < 0) ? bi : rfi;
            if (w4[z][ot] == 0U || w4[3][it] == 0U) {
                break;
            }
            --w4[z][ot];
            ++w4[3][ot];
            --w4[3][it];
            ++w4[z][it];
            --h34[bo];
            ++h34[bi];
            --wall34[bi];
            ++wall34[bo];
            cur_sh = best_sh;
        }
    }
}

}  // namespace belief_detail
}  // namespace hydra3::tpu_host
