#pragma once

namespace hydra3::v8_dfa {
inline bool UnifiedTenpaiDfaWorkspace::compute_face_marginals(
    const UnifiedTenpaiAutomaton& dfa,
    double out_e_cnt[kTileFaces]
) const noexcept {
    if (!prepared_ || out_e_cnt == nullptr || z_total_hat_ <= 0.0) {
        return false;
    }
    for (int t = 0; t < kTileFaces; ++t) {
        out_e_cnt[t] = 0.0;
    }

    const double inv_z = 1.0 / z_total_hat_;
    if (z_std_chii_hat_ > 0.0) {
        double b_grp[5][kNumLiveAgg][kMaxConcealed + 1] = {};
        for (u8 agg = 0U; agg < kNumLiveAgg; ++agg) {
            if (detail::is_agg_accepting(agg, allow_special_) && group_dp_[4][agg][rc_o_] > 0.0) {
                b_grp[4][agg][rc_o_] = inv_z;
            }
        }

        const int cmode = allow_special_ ? 1 : 0;
        double b_term[4][kSuitTermCap] = {};
        for (int g = 3; g >= 0; --g) {
            const double* const z_g = (g < 3) ? (suit_f_[g] + dfa.suit().layer_off[kSuitRanks])
                                              : (hon_f_ + dfa.honor().layer_off[kHonorFaces]);
            const TermInfo* const terms = (g < 3) ? dfa.suit().terms : dfa.honor().terms;
            const u16 q_end = (g < 3) ? dfa.suit().layer_tot_end[kSuitRanks][rc_o_]
                                      : dfa.honor().layer_tot_end[kHonorFaces][rc_o_];

            u8 active_q[kSuitTermCap] = {};
            u16 n_active = 0U;
            for (u16 q = 0U; q < q_end; ++q) {
                if (z_g[q] > 0.0) {
                    active_q[n_active++] = static_cast<u8>(q);
                }
            }
            for (u8 cur_agg = 0U; cur_agg < kNumLiveAgg; ++cur_agg) {
                if (!allow_special_ && (cur_agg % 3U) != 2U) {
                    continue;
                }
                for (int cur_t = 0; cur_t <= rc_o_; ++cur_t) {
                    const double bg_next = b_grp[g + 1][cur_agg][cur_t];
                    if (bg_next == 0.0) {
                        continue;
                    }
                    for (u16 ai = 0U; ai < n_active; ++ai) {
                        const u8 q = active_q[ai];
                        const TermInfo ti = terms[q];
                        const int prev_t = cur_t - static_cast<int>(ti.tot);
                        if (prev_t < 0) {
                            break;
                        }
                        u32 mask = dfa.rev_agg_mask(cmode, cur_agg, ti.std_cls, ti.chii_cls);
                        if (mask == 0U) {
                            continue;
                        }
                        const double zq_bg = z_g[q] * bg_next;
                        double sum_f = 0.0;
                        while (mask != 0U) {
                            const unsigned pa = static_cast<unsigned>(std::countr_zero(mask));
                            mask &= (mask - 1U);
                            const double fg = group_dp_[g][pa][prev_t];
                            if (fg > 0.0) {
                                sum_f += fg;
                                if (g > 0) {
                                    b_grp[g][pa][prev_t] += zq_bg;
                                }
                            }
                        }
                        if (sum_f > 0.0) {
                            b_term[g][q] += sum_f * bg_next;
                        }
                    }
                }
            }
        }

        for (int m = 0; m < 3; ++m) {
            dfa.suit().backward_marginals(
                eff_cap_ + m * 9,
                b_pow_ + m * 9,
                suit_f_[m],
                b_term[m],
                rc_o_,
                out_e_cnt + m * 9
            );
        }
        dfa.honor().backward_marginals(
            eff_cap_ + 27,
            b_pow_ + 27,
            hon_f_,
            b_term[3],
            rc_o_,
            out_e_cnt + 27
        );
    }

    if (allow_special_ && z_koku_hat_ > 0.0) {
        double koku_e[13] = {};
        const double q0 = koku_w_[0] * inv_z;
        if (q0 > 0.0) {
            for (int i = 0; i < 13; ++i) {
                koku_e[i] += q0;
            }
        }
        for (int m = 0; m < 13; ++m) {
            double row_sum = 0.0;
            for (int p_slot = 0; p_slot < 12; ++p_slot) {
                const double q_mp = koku_w_[1 + m * 12 + p_slot] * inv_z;
                if (q_mp == 0.0) {
                    continue;
                }
                const int p = (p_slot < m) ? p_slot : (p_slot + 1);
                row_sum += q_mp;
                koku_e[p] += q_mp;
            }
            if (row_sum > 0.0) {
                for (int i = 0; i < 13; ++i) {
                    if (i != m) {
                        koku_e[i] += row_sum;
                    }
                }
            }
        }
        for (int i = 0; i < 13; ++i) {
            out_e_cnt[kOrphanFaces[static_cast<std::size_t>(i)]] += koku_e[i];
        }
    }
    return true;
}

inline bool UnifiedTenpaiDfaWorkspace::compute_face_marginals(
    double out_e_cnt[kTileFaces]
) const noexcept {
    if (!prepared_ || dfa_ == nullptr) {
        return false;
    }
    return compute_face_marginals(*dfa_, out_e_cnt);
}

inline double UnifiedTenpaiDfaWorkspace::unscale_z(double z_hat) const noexcept {
    if (!prepared_ || z_hat <= 0.0) {
        return 0.0;
    }
    return (log_scale_ == 0.0)
        ? z_hat
        : std::exp(std::log(z_hat) + static_cast<double>(rc_o_) * log_scale_);
}

inline bool UnifiedTenpaiDfaWorkspace::build_scaled_weights(
    const u8 cap_in[kTileFaces],
    const double lb[kTileFaces],
    bool same_lb
) noexcept {
    const double dbl_min = std::numeric_limits<double>::min();
    for (int t = 0; t < kTileFaces; ++t) {
        b_pow_[t][0] = 1.0;
        log_b_pow_[t][0] = 0.0;
        for (int c = 1; c <= 4; ++c) {
            b_pow_[t][c] = 0.0;
            log_b_pow_[t][c] = detail::kNegInf;
        }
        const u8 cap = cap_in[t];
        if (cap == 0U) {
            eff_cap_[t] = 0U;
            b_hat_[t] = 0.0;
            log_b_hat_[t] = detail::kNegInf;
            continue;
        }
        const double lbh = same_lb ? 0.0 : (lb[t] - log_scale_);
        const double bh = (log_scale_ == 0.0) ? b_raw_[t] : (same_lb ? 1.0 : std::exp(lbh));
        if (!std::isfinite(bh)) {
            return false;
        }
        if (bh <= 0.0) {
            eff_cap_[t] = 0U;
            b_hat_[t] = 0.0;
            log_b_hat_[t] = detail::kNegInf;
            continue;
        }
        b_hat_[t] = bh;
        const double exact_lbh = (bh >= dbl_min) ? lbh : std::log(bh);
        log_b_hat_[t] = exact_lbh;
        const u8 a = avail_clamped_[t];
        double p = bh;
        u8 max_pos_c = 0U;
        for (u8 c = 1U; c <= cap; ++c) {
            const double mult = include_copy_mult_ ? detail::kBinom[a][c] : 1.0;
            const double w = p * mult;
            if (!std::isfinite(w)) {
                return false;
            }
            if (w > 0.0) {
                b_pow_[t][c] = w;
                if (w >= dbl_min) {
                    log_b_pow_[t][c] = static_cast<double>(c) * exact_lbh +
                        (include_copy_mult_ ? detail::kLogBinom[a][c] : 0.0);
                } else {
                    log_b_pow_[t][c] = std::log(w);
                }
                max_pos_c = c;
            } else {
                break;
            }
            if (c < cap) {
                p *= bh;
            }
        }
        eff_cap_[t] = max_pos_c;
        if (max_pos_c == 0U) {
            b_hat_[t] = 0.0;
            log_b_hat_[t] = detail::kNegInf;
        }
    }
    return true;
}

inline void UnifiedTenpaiDfaWorkspace::run_forward_all(const UnifiedTenpaiAutomaton& dfa) noexcept {
    for (int m = 0; m < 3; ++m) {
        dfa.suit().forward_dp(eff_cap_ + m * 9, b_pow_ + m * 9, rc_o_, suit_f_[m]);
    }
    dfa.honor().forward_dp(eff_cap_ + 27, b_pow_ + 27, rc_o_, hon_f_);
    run_group_dp(dfa);
    if (allow_special_) {
        run_kokushi_dp();
    } else {
        z_koku_hat_ = 0.0;
    }
    z_total_hat_ = z_std_chii_hat_ + z_koku_hat_;
}

inline bool UnifiedTenpaiDfaWorkspace::run_tropical_max_dp(
    const UnifiedTenpaiAutomaton& dfa,
    const u8 orig_cap[kTileFaces],
    const double lb[kTileFaces],
    u8 out_usable_cap[kTileFaces],
    double& out_max_log_w
) noexcept {
    double log_w[kTileFaces][5];
    for (int t = 0; t < kTileFaces; ++t) {
        log_w[t][0] = 0.0;
        const u8 a = avail_clamped_[t];
        for (int c = 1; c <= 4; ++c) {
            if (c <= static_cast<int>(orig_cap[t])) {
                log_w[t][c] = static_cast<double>(c) * lb[t] +
                    (include_copy_mult_ ? detail::kLogBinom[a][c] : 0.0);
            } else {
                log_w[t][c] = detail::kNegInf;
            }
        }
    }

    for (int m = 0; m < 3; ++m) {
        dfa.suit().forward_tropical_max(orig_cap + m * 9, log_w + m * 9, rc_o_, suit_f_[m]);
    }
    dfa.honor().forward_tropical_max(orig_cap + 27, log_w + 27, rc_o_, hon_f_);

    const int cmode = allow_special_ ? 1 : 0;
    for (int g = 0; g < 5; ++g) {
        for (u8 agg = 0U; agg < kNumLiveAgg; ++agg) {
            for (int t = 0; t <= rc_o_; ++t) {
                group_dp_[g][agg][t] = detail::kNegInf;
            }
        }
    }
    group_dp_[0][allow_special_ ? 0U : 2U][0] = 0.0;

    bool grp_possible = true;
    for (int g = 0; g < 4; ++g) {
        const double* const z_g = (g < 3) ? (suit_f_[g] + dfa.suit().layer_off[kSuitRanks])
                                          : (hon_f_ + dfa.honor().layer_off[kHonorFaces]);
        const TermInfo* const terms = (g < 3) ? dfa.suit().terms : dfa.honor().terms;
        const u16 q_end = (g < 3) ? dfa.suit().layer_tot_end[kSuitRanks][rc_o_]
                                  : dfa.honor().layer_tot_end[kHonorFaces][rc_o_];

        u8 active_q[kSuitTermCap] = {};
        u16 n_active = 0U;
        for (u16 q = 0U; q < q_end; ++q) {
            if (z_g[q] > detail::kNegInf) {
                active_q[n_active++] = static_cast<u8>(q);
            }
        }
        if (n_active == 0U) {
            grp_possible = false;
            break;
        }
        for (u8 agg = 0U; agg < kNumLiveAgg; ++agg) {
            if (!allow_special_ && (agg % 3U) != 2U) {
                continue;
            }
            for (int t = 0; t <= rc_o_; ++t) {
                const double base = group_dp_[g][agg][t];
                if (base == detail::kNegInf) {
                    continue;
                }
                for (u16 ai = 0U; ai < n_active; ++ai) {
                    const u8 q = active_q[ai];
                    const TermInfo ti = terms[q];
                    const int nt = t + static_cast<int>(ti.tot);
                    if (nt > rc_o_) {
                        break;
                    }
                    const u8 nagg = dfa.fwd_agg(cmode, agg, ti.std_cls, ti.chii_cls);
                    if (nagg != kAggBothDead) {
                        const double cand = base + z_g[q];
                        if (cand > group_dp_[g + 1][nagg][nt]) {
                            group_dp_[g + 1][nagg][nt] = cand;
                        }
                    }
                }
            }
        }
    }

    double max_std_chii = detail::kNegInf;
    if (grp_possible) {
        for (u8 agg = 0U; agg < kNumLiveAgg; ++agg) {
            if (detail::is_agg_accepting(agg, allow_special_) &&
                group_dp_[4][agg][rc_o_] > max_std_chii) {
                max_std_chii = group_dp_[4][agg][rc_o_];
            }
        }
    }

    double max_koku = detail::kNegInf;
    int koku_zero_cnt = 0;
    int koku_missing = -1;
    if (allow_special_) {
        for (int i = 0; i < 13; ++i) {
            if (orig_cap[kOrphanFaces[static_cast<std::size_t>(i)]] == 0U) {
                ++koku_zero_cnt;
                koku_missing = i;
            }
        }
        if (koku_zero_cnt == 1) {
            for (int p = 0; p < 13; ++p) {
                if (p == koku_missing) {
                    continue;
                }
                const int pf = kOrphanFaces[static_cast<std::size_t>(p)];
                if (orig_cap[pf] >= 2U) {
                    double s = log_w[pf][2];
                    for (int j = 0; j < 13; ++j) {
                        if (j != koku_missing && j != p) {
                            s += log_w[kOrphanFaces[static_cast<std::size_t>(j)]][1];
                        }
                    }
                    if (s > max_koku) {
                        max_koku = s;
                    }
                }
            }
        } else if (koku_zero_cnt == 0) {
            double s0 = 0.0;
            for (int i = 0; i < 13; ++i) {
                s0 += log_w[kOrphanFaces[static_cast<std::size_t>(i)]][1];
            }
            max_koku = s0;
            for (int m = 0; m < 13; ++m) {
                for (int p = 0; p < 13; ++p) {
                    if (p == m) {
                        continue;
                    }
                    const int pf = kOrphanFaces[static_cast<std::size_t>(p)];
                    if (orig_cap[pf] >= 2U) {
                        double s = log_w[pf][2];
                        for (int j = 0; j < 13; ++j) {
                            if (j != m && j != p) {
                                s += log_w[kOrphanFaces[static_cast<std::size_t>(j)]][1];
                            }
                        }
                        if (s > max_koku) {
                            max_koku = s;
                        }
                    }
                }
            }
        }
    }

    out_max_log_w = (max_std_chii > max_koku) ? max_std_chii : max_koku;
    if (!std::isfinite(out_max_log_w)) {
        return false;
    }

    std::memset(out_usable_cap, 0, kTileFaces);
    if (max_std_chii > detail::kNegInf) {
        bool grp_live[5][kNumLiveAgg][kMaxConcealed + 1] = {};
        for (u8 agg = 0U; agg < kNumLiveAgg; ++agg) {
            if (detail::is_agg_accepting(agg, allow_special_) &&
                group_dp_[4][agg][rc_o_] > detail::kNegInf) {
                grp_live[4][agg][rc_o_] = true;
            }
        }
        bool term_live[4][kSuitTermCap] = {};
        for (int g = 3; g >= 0; --g) {
            const double* const z_g = (g < 3) ? (suit_f_[g] + dfa.suit().layer_off[kSuitRanks])
                                              : (hon_f_ + dfa.honor().layer_off[kHonorFaces]);
            const TermInfo* const terms = (g < 3) ? dfa.suit().terms : dfa.honor().terms;
            const u16 q_end = (g < 3) ? dfa.suit().layer_tot_end[kSuitRanks][rc_o_]
                                      : dfa.honor().layer_tot_end[kHonorFaces][rc_o_];
            for (u8 cur_agg = 0U; cur_agg < kNumLiveAgg; ++cur_agg) {
                if (!allow_special_ && (cur_agg % 3U) != 2U) {
                    continue;
                }
                for (int cur_t = 0; cur_t <= rc_o_; ++cur_t) {
                    if (!grp_live[g + 1][cur_agg][cur_t]) {
                        continue;
                    }
                    for (u16 q = 0U; q < q_end; ++q) {
                        if (z_g[q] == detail::kNegInf) {
                            continue;
                        }
                        const TermInfo ti = terms[q];
                        const int prev_t = cur_t - static_cast<int>(ti.tot);
                        if (prev_t < 0) {
                            break;
                        }
                        u32 mask = dfa.rev_agg_mask(cmode, cur_agg, ti.std_cls, ti.chii_cls);
                        while (mask != 0U) {
                            const unsigned pa = static_cast<unsigned>(std::countr_zero(mask));
                            mask &= (mask - 1U);
                            if (group_dp_[g][pa][prev_t] > detail::kNegInf) {
                                grp_live[g][pa][prev_t] = true;
                                term_live[g][q] = true;
                            }
                        }
                    }
                }
            }
        }
        for (int m = 0; m < 3; ++m) {
            dfa.suit().backward_usable_caps(
                orig_cap + m * 9,
                suit_f_[m],
                term_live[m],
                rc_o_,
                out_usable_cap + m * 9
            );
        }
        dfa.honor()
            .backward_usable_caps(orig_cap + 27, hon_f_, term_live[3], rc_o_, out_usable_cap + 27);
    }

    if (max_koku > detail::kNegInf) {
        for (int i = 0; i < 13; ++i) {
            if (koku_zero_cnt == 1 && i == koku_missing) {
                continue;
            }
            const int f = kOrphanFaces[static_cast<std::size_t>(i)];
            const u8 c_need = (orig_cap[f] >= 2U) ? 2U : 1U;
            if (c_need > out_usable_cap[f]) {
                out_usable_cap[f] = c_need;
            }
        }
    }
    return true;
}

inline void UnifiedTenpaiDfaWorkspace::run_group_dp(const UnifiedTenpaiAutomaton& dfa) noexcept {
    std::memset(group_dp_, 0, sizeof(group_dp_));
    const int cmode = allow_special_ ? 1 : 0;
    group_dp_[0][allow_special_ ? 0U : 2U][0] = 1.0;

    for (int g = 0; g < 4; ++g) {
        const double* const z_g = (g < 3) ? (suit_f_[g] + dfa.suit().layer_off[kSuitRanks])
                                          : (hon_f_ + dfa.honor().layer_off[kHonorFaces]);
        const TermInfo* const terms = (g < 3) ? dfa.suit().terms : dfa.honor().terms;
        const u16 q_end = (g < 3) ? dfa.suit().layer_tot_end[kSuitRanks][rc_o_]
                                  : dfa.honor().layer_tot_end[kHonorFaces][rc_o_];

        u8 active_q[kSuitTermCap] = {};
        u16 n_active = 0U;
        for (u16 q = 0U; q < q_end; ++q) {
            if (z_g[q] > 0.0) {
                active_q[n_active++] = static_cast<u8>(q);
            }
        }
        if (n_active == 0U) {
            z_std_chii_hat_ = 0.0;
            return;
        }
        for (u8 agg = 0U; agg < kNumLiveAgg; ++agg) {
            if (!allow_special_ && (agg % 3U) != 2U) {
                continue;
            }
            for (int t = 0; t <= rc_o_; ++t) {
                const double base = group_dp_[g][agg][t];
                if (base == 0.0) {
                    continue;
                }
                for (u16 ai = 0U; ai < n_active; ++ai) {
                    const u8 q = active_q[ai];
                    const TermInfo ti = terms[q];
                    const int nt = t + static_cast<int>(ti.tot);
                    if (nt > rc_o_) {
                        break;
                    }
                    const u8 nagg = dfa.fwd_agg(cmode, agg, ti.std_cls, ti.chii_cls);
                    if (nagg != kAggBothDead) {
                        group_dp_[g + 1][nagg][nt] += base * z_g[q];
                    }
                }
            }
        }
    }

    double z_sc = 0.0;
    for (u8 agg = 0U; agg < kNumLiveAgg; ++agg) {
        if (detail::is_agg_accepting(agg, allow_special_)) {
            z_sc += group_dp_[4][agg][rc_o_];
        }
    }
    z_std_chii_hat_ = z_sc;
}
}  // namespace hydra3::v8_dfa
