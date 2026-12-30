#pragma once

#include "belief_repair_shanten.hpp"

namespace hydra3::tpu_host {
namespace belief_detail {

inline constexpr float kFuritenRiichiPenalty = -2.5F;

inline u64 seat_tenpai_mask(const Tables& tb, const u8 w37[37]) noexcept {
    u8 h34[34];
    const int tot = fold34(w37, h34);
    if (tot <= 0 || tot > 13 || (tot % 3) != 1) {
        return 0ULL;
    }
    for (int f = 0; f < 34; ++f) {
        if (h34[f] > 4U) {
            return 0ULL;
        }
    }
    const int mc = clamp_int((13 - tot + 1) / 3, 0, 4);
    return tenpai_mask_u8(tb, h34, mc);
}

inline bool check_world_conserved(
    const u8 w4[4][37],
    const int unseen[37],
    const int zone_sz[4]
) noexcept {
    int rsum[4] = {};
    for (int t = 0; t < 37; ++t) {
        int csum = 0;
        for (int z = 0; z < 4; ++z) {
            const int v = static_cast<int>(w4[z][t]);
            csum += v;
            rsum[z] += v;
        }
        if (csum != unseen[t]) {
            return false;
        }
    }
    for (int z = 0; z < 4; ++z) {
        if (rsum[z] != zone_sz[z]) {
            return false;
        }
    }
    return true;
}

inline void pack_genbutsu_3x34(const u8* gb_3x34, u64 out[3]) noexcept {
    for (int o = 0; o < 3; ++o) {
        u64 m = 0ULL;
        const u8* row = gb_3x34 + static_cast<std::size_t>(o) * 34U;
        for (int f = 0; f < 34; ++f) {
            if (row[f] != 0U) {
                m |= 1ULL << static_cast<u32>(f);
            }
        }
        out[o] = m;
    }
}

inline double logaddexp_d(double a, double b) noexcept {
    const double m = std::max(a, b);
    return m + std::log(std::exp(a - m) + std::exp(b - m));
}

inline bool has_any_riichi_invalid(const Tables& tb, const u8 w4[4][37], int rmask) noexcept {
    if (rmask == 0) {
        return false;
    }
    for (int z = 0; z < 3; ++z) {
        if (((rmask >> z) & 1) == 0) {
            continue;
        }
        if (seat_tenpai_mask(tb, w4[z]) == 0ULL) {
            return true;
        }
    }
    return false;
}

inline bool eval_world_riichi_post_repair(
    const Tables& tb,
    const u8 w4[4][37],
    int rmask,
    const u64 genb[3],
    float& out_fur_pen
) noexcept {
    out_fur_pen = 0.0F;
    if (rmask == 0) {
        return true;
    }
    for (int z = 0; z < 3; ++z) {
        if (((rmask >> z) & 1) == 0) {
            continue;
        }
        const u64 wm = seat_tenpai_mask(tb, w4[z]);
        if (wm == 0ULL) {
            out_fur_pen = 0.0F;
            return false;
        }
        if ((wm & genb[z]) != 0ULL) {
            out_fur_pen += kFuritenRiichiPenalty;
        }
    }
    return true;
}

inline void build_belief_game_meta(
    const State& s,
    const RuleConfig& rules,
    const u8* gb_3x34_opt,
    const float* b1_4x37_opt,
    BeliefGameMeta& out
) noexcept {
    out.has_hoisted_b2_cal = false;
    out.has_hoisted_log_b1 = false;
    u64 state_genb[3] = {};
    const int hero = s.current_player & 3;
    collect_public_unseen(s, rules, hero, out.unseen_37, out.zone_sz, state_genb, out.riichi_mask);
    const bool is_houtei = s.round.is_haitei || live_wall_is_empty(s);
    const u32 prev_w = static_cast<u32>((s.round.round / kPlayers) & 3);
    for (int o = 0; o < 3; ++o) {
        const int op = (hero + 1 + o) & 3;
        out.opp_disc_cnt[o] = clamp_int(static_cast<int>(s.players.discard_counts[op]), 0, 24);
        out.opp_melds[o] = clamp_int(static_cast<int>(s.players.meld_counts[op]), 0, 4);
        out.opp_progress[o] = out.opp_disc_cnt[o] + 2 * out.opp_melds[o];

        OpenYakuMeta oy{};
        oy.is_concealed = (s.players.is_hand_concealed[op] != 0);
        const u32 seat_w = static_cast<u32>(s.round.seat_wind[op] & 3);
        oy.yakuhai_mask = static_cast<u8>((1U << seat_w) | (1U << prev_w) | 0x70U);
        bool has_exp_yakuhai = false;
        int n_kan_melds = 0;
        for (int mi = 0; mi < out.opp_melds[o]; ++mi) {
            const u16 mw = s.players.melds[op][mi];
            if (meld_is_empty(mw)) {
                continue;
            }
            if (!meld_is_closed_kan(mw)) {
                oy.is_concealed = false;
            }
            const int tf = meld_target_type(mw);
            if (tf < 0 || tf >= kTileTypes) {
                continue;
            }
            if (!meld_has_outside(mw)) {
                oy.open_all_outside = false;
            }
            if (meld_is_chi(mw)) {
                oy.open_all_pung = false;
                const int lo = clamp_int(tf - chi_index(meld_action(mw)), 0, 31);
                if (lo < 27) {
                    oy.open_chow_mask |= 1U << static_cast<u32>(lo);
                    oy.open_suit_mask |= static_cast<u8>(1U << static_cast<u32>(lo / 9));
                    const int rk = lo % 9;
                    if (rk == 0 || rk >= 6) {
                        oy.open_tanyao = false;
                    }
                }
            } else if (meld_is_pon(mw) || meld_is_kan(mw)) {
                if (tf >= 27) {
                    oy.open_has_honor = true;
                    oy.open_tanyao = false;
                    if (((oy.yakuhai_mask >> static_cast<u32>(tf - 27)) & 1U) != 0U) {
                        has_exp_yakuhai = true;
                    }
                } else {
                    oy.open_pung_mask |= 1U << static_cast<u32>(tf);
                    oy.open_suit_mask |= static_cast<u8>(1U << static_cast<u32>(tf / 9));
                    const int rk = tf % 9;
                    if (rk == 0 || rk == 8) {
                        oy.open_tanyao = false;
                    }
                }
                if (meld_is_kan(mw)) {
                    ++n_kan_melds;
                }
            }
        }
        const bool exp_ittsuu = ((oy.open_chow_mask & 0x49U) == 0x49U) ||
            (((oy.open_chow_mask >> 9U) & 0x49U) == 0x49U) ||
            (((oy.open_chow_mask >> 18U) & 0x49U) == 0x49U);
        const bool exp_sanshoku_chi =
            ((oy.open_chow_mask & (oy.open_chow_mask >> 9U) & (oy.open_chow_mask >> 18U)) &
             0x7FU) != 0U;
        const bool exp_sanshoku_pon =
            ((oy.open_pung_mask & (oy.open_pung_mask >> 9U) & (oy.open_pung_mask >> 18U)) &
             0x1FFU) != 0U;
        oy.guaranteed_yaku = is_houtei || has_exp_yakuhai || (n_kan_melds >= 3) || exp_ittsuu ||
            exp_sanshoku_chi || exp_sanshoku_pon;
        out.opp_yaku[o] = oy;
    }
    if (gb_3x34_opt != nullptr) {
        pack_genbutsu_3x34(gb_3x34_opt, out.genb);
        out.genb[0] |= state_genb[0];
        out.genb[1] |= state_genb[1];
        out.genb[2] |= state_genb[2];
    } else {
        out.genb[0] = state_genb[0];
        out.genb[1] = state_genb[1];
        out.genb[2] = state_genb[2];
    }
    if (b1_4x37_opt != nullptr) {
        for (int z = 0; z < 4; ++z) {
            for (int t = 0; t < 37; ++t) {
                const float raw = b1_4x37_opt[z * 37 + t];
                const double p =
                    (std::isfinite(raw) && raw > 1.0e-6F) ? static_cast<double>(raw) : 1.0e-6;
                out.log_b1[z][t] = std::log(p);
            }
        }
    }
}

inline void hoist_belief_game_meta_caches(
    BeliefGameMeta& meta,
    const float* b1_4x37,
    const float* b2_3x34,
    float b2_logit_bias,
    bool b2_is_nwm
) noexcept {
    meta.has_hoisted_b2_cal = false;
    meta.has_hoisted_log_b1 = false;
    if (b2_3x34 != nullptr) {
        meta.has_hoisted_b2_cal = true;
        meta.hoisted_b2_logit_bias = b2_logit_bias;
        meta.hoisted_b2_is_nwm = b2_is_nwm;
        for (int o = 0; o < 3; ++o) {
            meta.p_b2_tenpai[o] = compute_b2_cal_row(
                b2_3x34 + static_cast<std::size_t>(o) * 34U,
                b2_logit_bias,
                meta.b2_cal[o],
                b2_is_nwm
            );
            float wsum = 0.0F;
            float tot_m2 = 0.0F;
            int first_ok = -1;
            const u64 genb_o = meta.genb[o];
            for (int f = 0; f < 34; ++f) {
                if (((genb_o >> static_cast<u32>(f)) & 1ULL) == 0ULL) {
                    first_ok = (first_ok < 0) ? f : first_ok;
                    const float raw_w = meta.b2_cal[o][f];
                    meta.wp_base[o][f] = raw_w;
                    wsum += raw_w;
                    tot_m2 += std::max(raw_w, 0.0F);
                } else {
                    meta.wp_base[o][f] = 0.0F;
                }
            }
            meta.wp_base_sum[o] = wsum;
            meta.wp_first_ok[o] = first_ok;
            meta.open_inv_tot_m2[o] = 1.0F / std::max(tot_m2, 1.0e-6F);
        }
    }
    if (b1_4x37 != nullptr) {
        meta.has_hoisted_log_b1 = true;
        for (int z = 0; z < 4; ++z) {
            const float* b1_row = b1_4x37 + static_cast<std::size_t>(z) * 37U;
            for (int t = 0; t < 37; ++t) {
                meta.wb1_base[z][t] =
                    std::isfinite(b1_row[t]) ? std::max(b1_row[t], 1.0e-12F) : 1.0e-6F;
            }
        }
        meta.unseen_n_av3 = 0;
        for (int f = 0; f < 34; ++f) {
            const int rf = red_slot(f);
            const int av = meta.unseen_37[f] + ((rf >= 0) ? meta.unseen_37[rf] : 0);
            meta.unseen_av34[f] = av;
            if (av >= 3) {
                ++meta.unseen_n_av3;
            }
        }
        for (int o = 0; o < 3; ++o) {
            const float* b1_row = b1_4x37 + static_cast<std::size_t>(o) * 37U;
            for (int f = 0; f < 34; ++f) {
                const int rf = red_slot(f);
                float raw_p = b1_row[f];
                if (rf >= 0) {
                    const int cb = meta.unseen_37[f];
                    const int cr = meta.unseen_37[rf];
                    if (cb + cr > 0) {
                        raw_p = (static_cast<float>(cb) * b1_row[f] +
                                 static_cast<float>(cr) * b1_row[rf]) /
                            static_cast<float>(cb + cr);
                    }
                }
                const float safe_p = (std::isfinite(raw_p) && raw_p > 1.0e-5F) ? raw_p : 1.0e-5F;
                meta.log_b1_34[o][f] = std::log(safe_p);
            }

            OpenTplRootCache& oc = meta.open_tpl_cache[o];
            oc = OpenTplRootCache{};
            const float* wb1_o = meta.wb1_base[o];
            const u64 genb_o = meta.genb[o];
            float bf_sum = 0.0F;
            int bf_cnt = 0;
            for (int f = 0; f < 34; ++f) {
                const int rf = red_slot(f);
                const int cb = meta.unseen_37[f];
                const int cr = (rf >= 0) ? meta.unseen_37[rf] : 0;
                const int av = cb + cr;
                if (av > 0) {
                    const float w = (static_cast<float>(cb) * wb1_o[f] +
                                     ((rf >= 0) ? static_cast<float>(cr) * wb1_o[rf] : 0.0F)) /
                        static_cast<float>(av);
                    oc.bf[f] = std::max(w, 1.0e-5F);
                    bf_sum += oc.bf[f];
                    ++bf_cnt;
                    if (av >= 2 && ((genb_o >> static_cast<u32>(f)) & 1ULL) == 0ULL) {
                        ++oc.n_nf_av2;
                    }
                }
            }
            if (bf_cnt > 0) {
                oc.valid = true;
                const float inv_mean = static_cast<float>(bf_cnt) / std::max(bf_sum, 1.0e-12F);
                const bool need_open_logs = (((meta.riichi_mask >> o) & 1) == 0) &&
                    !meta.opp_yaku[o].guaranteed_yaku && meta.zone_sz[o] >= 4;
                oc.has_log_bf = need_open_logs;
                float tot_m1 = 0.0F;
                for (int f = 0; f < 34; ++f) {
                    oc.bf[f] *= inv_mean;
                    if (need_open_logs && f < 27 && meta.unseen_av34[f] > 0) {
                        oc.log_bf[f] = std::log(std::max(oc.bf[f], 1.0e-3F));
                    }
                    tot_m1 += static_cast<float>(meta.unseen_av34[f]) * oc.bf[f];
                }
                oc.inv_tot_m1 = 1.0F / std::max(tot_m1, 1.0e-6F);
            }
        }
    }
}

inline int compute_chunk(int total, int num_threads, int max_chunk = 8) noexcept {
    const int denom = std::max(1, num_threads * 2);
    return std::max(1, std::min(max_chunk, total / denom));
}

inline int default_search_threads() noexcept {
    const unsigned hw_u = std::thread::hardware_concurrency();
    if (hw_u == 0U) {
        return 4;
    }
    const int hw = static_cast<int>(hw_u);
    return (hw >= 24) ? std::min(24, std::max(4, hw - 8)) : std::min(24, std::max(1, hw));
}

}  // namespace belief_detail
}  // namespace hydra3::tpu_host
