#pragma once

namespace hydra3::v8_joint_dfa {
inline bool MarkedGenbutsuWorkspace::run_tropical_max_dp(
    const MarkedGenbutsuAutomaton& dfa,
    const u8 orig_cap[kTileFaces],
    const double lb[kTileFaces],
    u8 out_usable_cap[kTileFaces],
    double& out_max_log_w
) {
    u32 trop_off[5] = {};
    u32 trop_total = 0U;
    for (int g = 0; g < 4; ++g) {
        trop_off[g] = trop_total;
        const u16 n_st = group_uses_fast_[g]
            ? ((g < 3) ? fast_dfa_->suit().total_states : fast_dfa_->honor().total_states)
            : ((g < 3) ? dfa.suit().total_states : dfa.honor().total_states);
        trop_total += static_cast<u32>(n_st);
    }
    trop_off[4] = trop_total;
    if (f_buf_.size() < static_cast<std::size_t>(trop_total)) {
        f_buf_.resize(static_cast<std::size_t>(trop_total), 0.0);
    }
    auto trop_ptr = [&](int g) noexcept -> double* {
        return f_buf_.data() + trop_off[g];
    };

    double log_w[kTileFaces][5];
    for (int t = 0; t < kTileFaces; ++t) {
        log_w[t][0] = 0.0;
        const u8 a = avail_clamped_[t];
        for (int c = 1; c <= 4; ++c) {
            if (c <= static_cast<int>(orig_cap[t])) {
                log_w[t][c] = static_cast<double>(c) * lb[t] +
                    (include_copy_mult_ ? hydra3::v8_dfa::detail::kLogBinom[a][c] : 0.0);
            } else {
                log_w[t][c] = detail::kNegInf;
            }
        }
    }

    for (int m = 0; m < 3; ++m) {
        if (group_uses_fast_[m]) {
            fast_dfa_->suit()
                .forward_tropical_max(orig_cap + m * 9, log_w + m * 9, rc_o_, trop_ptr(m));
        } else {
            const u16 gm =
                static_cast<u16>((genbutsu_mask_ >> static_cast<unsigned>(m * 9)) & 0x1FFU);
            dfa.suit()
                .forward_tropical_max(orig_cap + m * 9, log_w + m * 9, gm, rc_o_, trop_ptr(m));
        }
    }
    if (group_uses_fast_[3]) {
        fast_dfa_->honor().forward_tropical_max(orig_cap + 27, log_w + 27, rc_o_, trop_ptr(3));
    } else {
        const u16 hgm = static_cast<u16>((genbutsu_mask_ >> 27U) & 0x7FU);
        dfa.honor().forward_tropical_max(orig_cap + 27, log_w + 27, hgm, rc_o_, trop_ptr(3));
    }

    const int cmode = allow_chii_ ? 1 : 0;
    for (int g = 0; g < 5; ++g) {
        for (u8 agg = 0U; agg < kMarkedNumLiveAgg; ++agg) {
            for (int t = 0; t <= rc_o_; ++t) {
                group_dp_[g][agg][t] = detail::kNegInf;
            }
        }
    }
    group_dp_[0][allow_chii_ ? 0U : 3U][0] = 0.0;

    bool grp_possible = true;
    for (int g = 0; g < 4; ++g) {
        const bool is_fast = group_uses_fast_[g];
        const double* const z_g = trop_ptr(g) + group_term_off(dfa, g);
        const hydra3::v8_dfa::TermInfo* const terms = group_terms(dfa, g);
        const u16 q_end = group_term_end(dfa, g, rc_o_);

        u8 active_scls[kMarkedSuitTermCap] = {};
        u8 active_ccls[kMarkedSuitTermCap] = {};
        u8 active_tot[kMarkedSuitTermCap] = {};
        double active_z[kMarkedSuitTermCap] = {};
        u16 n_active = 0U;
        for (u16 q = 0U; q < q_end; ++q) {
            if (z_g[q] > detail::kNegInf) {
                const hydra3::v8_dfa::TermInfo ti = terms[q];
                active_scls[n_active] =
                    is_fast ? detail::kFastToMarkedStdCls[ti.std_cls] : ti.std_cls;
                active_ccls[n_active] =
                    is_fast ? detail::kFastToMarkedChiiCls[ti.chii_cls] : ti.chii_cls;
                active_tot[n_active] = ti.tot;
                active_z[n_active] = z_g[q];
                ++n_active;
            }
        }
        if (n_active == 0U) {
            grp_possible = false;
            break;
        }
        for (u8 agg = 0U; agg < kMarkedNumLiveAgg; ++agg) {
            if (!allow_chii_ && (agg % 4U) != 3U) {
                continue;
            }
            for (int t = 0; t <= rc_o_; ++t) {
                const double base = group_dp_[g][agg][t];
                if (base == detail::kNegInf) {
                    continue;
                }
                for (u16 ai = 0U; ai < n_active; ++ai) {
                    const int nt = t + static_cast<int>(active_tot[ai]);
                    if (nt > rc_o_) {
                        break;
                    }
                    const u8 nagg = dfa.fwd_agg(cmode, agg, active_scls[ai], active_ccls[ai]);
                    if (nagg != kMarkedAggBothDead) {
                        const double cand = base + active_z[ai];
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
        for (u8 agg = 0U; agg < kMarkedNumLiveAgg; ++agg) {
            if (detail::is_marked_agg_accepting(agg, allow_chii_) &&
                group_dp_[4][agg][rc_o_] > max_std_chii) {
                max_std_chii = group_dp_[4][agg][rc_o_];
            }
        }
    }

    double max_koku = detail::kNegInf;
    bool koku_m_live[13] = {};
    bool koku_13_live = false;
    if (allow_koku_) {
        int zero_cnt = 0;
        int missing = -1;
        for (int i = 0; i < 13; ++i) {
            if (orig_cap[hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)]] == 0U) {
                ++zero_cnt;
                missing = i;
            }
        }
        if (zero_cnt == 0 && (genbutsu_mask_ & kOrphanBitMask) == 0ULL) {
            double s0 = 0.0;
            for (int i = 0; i < 13; ++i) {
                s0 += log_w[hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)]][1];
            }
            koku_13_live = true;
            max_koku = s0;
        }
        if (zero_cnt <= 1) {
            for (int m = 0; m < 13; ++m) {
                if (zero_cnt == 1 && m != missing) {
                    continue;
                }
                const int mf = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(m)];
                if (((genbutsu_mask_ >> static_cast<unsigned>(mf)) & 1ULL) != 0ULL) {
                    continue;
                }
                for (int p = 0; p < 13; ++p) {
                    if (p == m) {
                        continue;
                    }
                    const int pf = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(p)];
                    if (orig_cap[pf] >= 2U) {
                        double s = log_w[pf][2];
                        for (int j = 0; j < 13; ++j) {
                            if (j != m && j != p) {
                                s +=
                                    log_w[hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(j)]]
                                         [1];
                            }
                        }
                        koku_m_live[m] = true;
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
        bool grp_live[5][kMarkedNumLiveAgg][kMaxConcealed + 1] = {};
        for (u8 agg = 0U; agg < kMarkedNumLiveAgg; ++agg) {
            if (detail::is_marked_agg_accepting(agg, allow_chii_) &&
                group_dp_[4][agg][rc_o_] > detail::kNegInf) {
                grp_live[4][agg][rc_o_] = true;
            }
        }
        bool term_live[4][kMarkedSuitTermCap] = {};
        for (int g = 3; g >= 0; --g) {
            const bool is_fast = group_uses_fast_[g];
            const double* const z_g = trop_ptr(g) + group_term_off(dfa, g);
            const hydra3::v8_dfa::TermInfo* const terms = group_terms(dfa, g);
            const u16 q_end = group_term_end(dfa, g, rc_o_);
            for (u8 cur_agg = 0U; cur_agg < kMarkedNumLiveAgg; ++cur_agg) {
                if (!allow_chii_ && (cur_agg % 4U) != 3U) {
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
                        const hydra3::v8_dfa::TermInfo ti = terms[q];
                        const int prev_t = cur_t - static_cast<int>(ti.tot);
                        if (prev_t < 0) {
                            break;
                        }
                        const u8 scls =
                            is_fast ? detail::kFastToMarkedStdCls[ti.std_cls] : ti.std_cls;
                        const u8 ccls =
                            is_fast ? detail::kFastToMarkedChiiCls[ti.chii_cls] : ti.chii_cls;
                        u64 mask = dfa.rev_agg_mask(cmode, cur_agg, scls, ccls);
                        while (mask != 0ULL) {
                            const unsigned pa = static_cast<unsigned>(std::countr_zero(mask));
                            mask &= (mask - 1ULL);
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
            if (group_uses_fast_[m]) {
                fast_dfa_->suit().backward_usable_caps(
                    orig_cap + m * 9,
                    trop_ptr(m),
                    term_live[m],
                    rc_o_,
                    out_usable_cap + m * 9
                );
            } else {
                const u16 gm =
                    static_cast<u16>((genbutsu_mask_ >> static_cast<unsigned>(m * 9)) & 0x1FFU);
                dfa.suit().backward_usable_caps(
                    orig_cap + m * 9,
                    trop_ptr(m),
                    term_live[m],
                    gm,
                    rc_o_,
                    out_usable_cap + m * 9
                );
            }
        }
        if (group_uses_fast_[3]) {
            fast_dfa_->honor().backward_usable_caps(
                orig_cap + 27,
                trop_ptr(3),
                term_live[3],
                rc_o_,
                out_usable_cap + 27
            );
        } else {
            const u16 hgm = static_cast<u16>((genbutsu_mask_ >> 27U) & 0x7FU);
            dfa.honor().backward_usable_caps(
                orig_cap + 27,
                trop_ptr(3),
                term_live[3],
                hgm,
                rc_o_,
                out_usable_cap + 27
            );
        }
    }

    if (max_koku > detail::kNegInf) {
        if (koku_13_live) {
            for (int i = 0; i < 13; ++i) {
                const int f = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)];
                if (out_usable_cap[f] < 1U) {
                    out_usable_cap[f] = 1U;
                }
            }
        }
        for (int m = 0; m < 13; ++m) {
            if (!koku_m_live[m]) {
                continue;
            }
            for (int i = 0; i < 13; ++i) {
                if (i == m) {
                    continue;
                }
                const int f = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)];
                const u8 c_need = (orig_cap[f] >= 2U) ? 2U : 1U;
                if (c_need > out_usable_cap[f]) {
                    out_usable_cap[f] = c_need;
                }
            }
        }
    }
    return true;
}

inline void MarkedGenbutsuWorkspace::run_group_dp(const MarkedGenbutsuAutomaton& dfa) noexcept {
    std::memset(group_dp_, 0, sizeof(group_dp_));
    const int cmode = allow_chii_ ? 1 : 0;
    group_dp_[0][allow_chii_ ? 0U : 3U][0] = 1.0;

    for (int g = 0; g < 4; ++g) {
        const bool is_fast = group_uses_fast_[g];
        const double* const z_g = grp_term_ptr(g);
        const hydra3::v8_dfa::TermInfo* const terms = group_terms(dfa, g);
        const u16 q_end = group_term_end(dfa, g, rc_o_);

        u8 active_scls[kMarkedSuitTermCap] = {};
        u8 active_ccls[kMarkedSuitTermCap] = {};
        u8 active_tot[kMarkedSuitTermCap] = {};
        double active_z[kMarkedSuitTermCap] = {};
        u16 n_active = 0U;
        for (u16 q = 0U; q < q_end; ++q) {
            const double zq = z_g[q];
            if (zq > 0.0) {
                const hydra3::v8_dfa::TermInfo ti = terms[q];
                active_scls[n_active] =
                    is_fast ? detail::kFastToMarkedStdCls[ti.std_cls] : ti.std_cls;
                active_ccls[n_active] =
                    is_fast ? detail::kFastToMarkedChiiCls[ti.chii_cls] : ti.chii_cls;
                active_tot[n_active] = ti.tot;
                active_z[n_active] = zq;
                ++n_active;
            }
        }
        if (n_active == 0U) {
            z_std_chii_hat_ = 0.0;
            return;
        }
        for (u8 agg = 0U; agg < kMarkedNumLiveAgg; ++agg) {
            if (!allow_chii_ && (agg % 4U) != 3U) {
                continue;
            }
            for (int t = 0; t <= rc_o_; ++t) {
                const double base = group_dp_[g][agg][t];
                if (base == 0.0) {
                    continue;
                }
                for (u16 ai = 0U; ai < n_active; ++ai) {
                    const int nt = t + static_cast<int>(active_tot[ai]);
                    if (nt > rc_o_) {
                        break;
                    }
                    const u8 nagg = dfa.fwd_agg(cmode, agg, active_scls[ai], active_ccls[ai]);
                    if (nagg != kMarkedAggBothDead) {
                        group_dp_[g + 1][nagg][nt] += base * active_z[ai];
                    }
                }
            }
        }
    }

    double z_sc = 0.0;
    for (u8 agg = 0U; agg < kMarkedNumLiveAgg; ++agg) {
        if (detail::is_marked_agg_accepting(agg, allow_chii_)) {
            z_sc += group_dp_[4][agg][rc_o_];
        }
    }
    z_std_chii_hat_ = z_sc;
}

inline void MarkedGenbutsuWorkspace::run_kokushi_dp() noexcept {
    int zero_cnt = 0;
    int missing_idx = -1;
    double w1[13];
    for (int i = 0; i < 13; ++i) {
        const int f = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)];
        if (eff_cap_[f] == 0U || b_pow_[f][1] <= 0.0) {
            ++zero_cnt;
            missing_idx = i;
            w1[i] = 0.0;
        } else {
            w1[i] = b_pow_[f][1];
        }
    }
    if (zero_cnt >= 2) {
        z_koku_hat_ = 0.0;
        return;
    }
    std::memset(koku_w_, 0, sizeof(koku_w_));
    double total = 0.0;
    if (zero_cnt == 1) {
        const int mf = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(missing_idx)];
        if (((genbutsu_mask_ >> static_cast<unsigned>(mf)) & 1ULL) != 0ULL) {
            z_koku_hat_ = 0.0;
            return;
        }
        double pref[14];
        double suff[14];
        pref[0] = 1.0;
        for (int i = 0; i < 13; ++i) {
            pref[i + 1] = pref[i] * ((i == missing_idx) ? 1.0 : w1[i]);
        }
        suff[13] = 1.0;
        for (int i = 12; i >= 0; --i) {
            suff[i] = suff[i + 1] * ((i == missing_idx) ? 1.0 : w1[i]);
        }
        for (int p = 0; p < 13; ++p) {
            if (p == missing_idx) {
                continue;
            }
            const int pf = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(p)];
            if (eff_cap_[pf] >= 2U && b_pow_[pf][2] > 0.0) {
                const int p_slot = (p < missing_idx) ? p : (p - 1);
                const double w = pref[p] * suff[p + 1] * b_pow_[pf][2];
                koku_w_[1 + missing_idx * 12 + p_slot] = w;
                total += w;
            }
        }
        z_koku_hat_ = total;
        return;
    }

    if ((genbutsu_mask_ & kOrphanBitMask) == 0ULL) {
        double prod_all = 1.0;
        for (int i = 0; i < 13; ++i) {
            prod_all *= w1[i];
        }
        koku_w_[0] = prod_all;
        total += prod_all;
    }

    for (int m = 0; m < 13; ++m) {
        const int mf = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(m)];
        if (((genbutsu_mask_ >> static_cast<unsigned>(mf)) & 1ULL) != 0ULL) {
            continue;
        }
        double pref[14];
        double suff[14];
        pref[0] = 1.0;
        for (int i = 0; i < 13; ++i) {
            pref[i + 1] = pref[i] * ((i == m) ? 1.0 : w1[i]);
        }
        suff[13] = 1.0;
        for (int i = 12; i >= 0; --i) {
            suff[i] = suff[i + 1] * ((i == m) ? 1.0 : w1[i]);
        }
        int p_slot = 0;
        for (int p = 0; p < 13; ++p) {
            if (p == m) {
                continue;
            }
            const int pf = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(p)];
            if (eff_cap_[pf] >= 2U && b_pow_[pf][2] > 0.0) {
                const double w = pref[p] * suff[p + 1] * b_pow_[pf][2];
                koku_w_[1 + m * 12 + p_slot] = w;
                total += w;
            }
            ++p_slot;
        }
    }
    z_koku_hat_ = total;
}

inline void MarkedGenbutsuWorkspace::sample_kokushi(
    u64& rng,
    u8 out_h34[kTileFaces],
    double* out_log_q_fb
) const noexcept {
    std::memset(out_h34, 0, kTileFaces);
    const int chosen =
        hydra3::v8_dfa::detail::sample_discrete(koku_w_, kKokushiShapes, z_koku_hat_, rng);
    if (out_log_q_fb != nullptr) {
        *out_log_q_fb += std::log(koku_w_[chosen]) - std::log(z_koku_hat_);
    }
    if (chosen == 0) {
        for (int i = 0; i < 13; ++i) {
            out_h34[hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)]] = 1U;
        }
        return;
    }
    const int idx = chosen - 1;
    const int m = idx / 12;
    const int p_slot = idx % 12;
    const int p = (p_slot < m) ? p_slot : (p_slot + 1);
    for (int i = 0; i < 13; ++i) {
        if (i != m) {
            out_h34[hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)]] = (i == p) ? 2U : 1U;
        }
    }
}
}  // namespace hydra3::v8_joint_dfa
