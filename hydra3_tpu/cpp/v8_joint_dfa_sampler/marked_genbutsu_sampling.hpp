#pragma once

namespace hydra3::v8_joint_dfa {

inline double MarkedGenbutsuWorkspace::log_z_total() const noexcept {
    return (prepared_ && z_total_hat_ > 0.0)
        ? (log_z_total_hat_ + static_cast<double>(rc_o_) * log_scale_)
        : detail::kNegInf;
}

inline bool MarkedGenbutsuWorkspace::sample(
    const MarkedGenbutsuAutomaton& dfa,
    u64& rng,
    u8 out_h34[kTileFaces],
    double* out_log_q_fb
) const noexcept {
    if (!prepared_ || z_total_hat_ <= 0.0 || out_h34 == nullptr) {
        return false;
    }
    double log_q = 0.0;
    double* const lq_ptr = (out_log_q_fb != nullptr) ? &log_q : nullptr;
    if (z_koku_hat_ > 0.0) {
        const double u_branch = hydra3::v8_dfa::detail::uniform_unit(rng) * z_total_hat_;
        if (z_std_chii_hat_ <= 0.0 || u_branch >= z_std_chii_hat_) {
            if (out_log_q_fb != nullptr) {
                log_q += std::log(z_koku_hat_) - log_z_total_hat_;
            }
            sample_kokushi(rng, out_h34, lq_ptr);
            if (out_log_q_fb != nullptr) {
                *out_log_q_fb = log_q;
            }
            return true;
        }
        if (out_log_q_fb != nullptr) {
            log_q += std::log(z_std_chii_hat_) - log_z_total_hat_;
        }
    }

    u8 chosen_q[4] = {};
    sample_group_terminals(dfa, rng, chosen_q, lq_ptr);
    for (int m = 0; m < 3; ++m) {
        const double* const root_f = (root_cache_ != nullptr) ? root_cache_->grp_f_ptr(m) : nullptr;
        const u16* const root_lo =
            (root_cache_ != nullptr) ? root_cache_->grp_layer_off(m) : nullptr;
        if (group_uses_fast_[m]) {
            detail::fast_table_reverse_sample_split(
                fast_dfa_->suit(),
                eff_cap_ + m * 9,
                b_pow_ + m * 9,
                root_f,
                root_lo,
                grp_prefix_len_[m],
                grp_f_ptr(m),
                local_layer_off_[m],
                chosen_q[m],
                rng,
                out_h34 + m * 9,
                lq_ptr
            );
        } else {
            const u16 gm =
                static_cast<u16>((genbutsu_mask_ >> static_cast<unsigned>(m * 9)) & 0x1FFU);
            dfa.suit().reverse_sample_split(
                eff_cap_ + m * 9,
                b_pow_ + m * 9,
                root_f,
                root_lo,
                grp_prefix_len_[m],
                grp_f_ptr(m),
                local_layer_off_[m],
                gm,
                chosen_q[m],
                rng,
                out_h34 + m * 9,
                lq_ptr
            );
        }
    }
    const double* const root_hf = (root_cache_ != nullptr) ? root_cache_->grp_f_ptr(3) : nullptr;
    const u16* const root_hlo = (root_cache_ != nullptr) ? root_cache_->grp_layer_off(3) : nullptr;
    if (group_uses_fast_[3]) {
        detail::fast_table_reverse_sample_split(
            fast_dfa_->honor(),
            eff_cap_ + 27,
            b_pow_ + 27,
            root_hf,
            root_hlo,
            grp_prefix_len_[3],
            grp_f_ptr(3),
            local_layer_off_[3],
            chosen_q[3],
            rng,
            out_h34 + 27,
            lq_ptr
        );
    } else {
        const u16 hgm = static_cast<u16>((genbutsu_mask_ >> 27U) & 0x7FU);
        dfa.honor().reverse_sample_split(
            eff_cap_ + 27,
            b_pow_ + 27,
            root_hf,
            root_hlo,
            grp_prefix_len_[3],
            grp_f_ptr(3),
            local_layer_off_[3],
            hgm,
            chosen_q[3],
            rng,
            out_h34 + 27,
            lq_ptr
        );
    }
    if (out_log_q_fb != nullptr) {
        *out_log_q_fb = log_q;
    }
    return true;
}

inline double MarkedGenbutsuWorkspace::eval_log_q(
    const MarkedGenbutsuAutomaton& dfa,
    const u8 h34[kTileFaces]
) const noexcept {
    if (!prepared_ || z_total_hat_ <= 0.0 || h34 == nullptr) {
        return detail::kNegInf;
    }
    int tot = 0;
    double log_w_hat = 0.0;
    for (int t = 0; t < kTileFaces; ++t) {
        const u8 c = h34[t];
        if (c > eff_cap_[t]) {
            return detail::kNegInf;
        }
        tot += static_cast<int>(c);
        if (c > 0U) {
            if (b_pow_[t][c] <= 0.0 || !std::isfinite(b_pow_[t][c])) {
                return detail::kNegInf;
            }
            log_w_hat += log_b_pow_[t][c];
        }
    }
    if (tot != rc_o_) {
        return detail::kNegInf;
    }
    const bool ok = dfa.accepts_std_or_chii_checked(h34, rc_o_, genbutsu_mask_, allow_chii_) ||
        (allow_koku_ && detail::accepts_kokushi_genbutsu_checked(h34, genbutsu_mask_));
    return ok ? (log_w_hat - log_z_total_hat_) : detail::kNegInf;
}

inline bool MarkedGenbutsuWorkspace::compute_face_marginals(
    const MarkedGenbutsuAutomaton& dfa,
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
        double b_grp[5][kMarkedNumLiveAgg][kMaxConcealed + 1] = {};
        for (u8 agg = 0U; agg < kMarkedNumLiveAgg; ++agg) {
            if (detail::is_marked_agg_accepting(agg, allow_chii_) &&
                group_dp_[4][agg][rc_o_] > 0.0) {
                b_grp[4][agg][rc_o_] = inv_z;
            }
        }

        const int cmode = allow_chii_ ? 1 : 0;
        double b_term[4][kMarkedSuitTermCap] = {};
        for (int g = 3; g >= 0; --g) {
            const bool is_fast = group_uses_fast_[g];
            const double* const z_g = grp_term_ptr(g);
            const hydra3::v8_dfa::TermInfo* const terms = group_terms(dfa, g);
            const u16 q_end = group_term_end(dfa, g, rc_o_);

            u8 active_q[kMarkedSuitTermCap] = {};
            u8 active_scls[kMarkedSuitTermCap] = {};
            u8 active_ccls[kMarkedSuitTermCap] = {};
            u8 active_tot[kMarkedSuitTermCap] = {};
            u16 n_active = 0U;
            for (u16 q = 0U; q < q_end; ++q) {
                if (z_g[q] > 0.0) {
                    const hydra3::v8_dfa::TermInfo ti = terms[q];
                    active_q[n_active] = static_cast<u8>(q);
                    active_scls[n_active] =
                        is_fast ? detail::kFastToMarkedStdCls[ti.std_cls] : ti.std_cls;
                    active_ccls[n_active] =
                        is_fast ? detail::kFastToMarkedChiiCls[ti.chii_cls] : ti.chii_cls;
                    active_tot[n_active] = ti.tot;
                    ++n_active;
                }
            }
            for (u8 cur_agg = 0U; cur_agg < kMarkedNumLiveAgg; ++cur_agg) {
                if (!allow_chii_ && (cur_agg % 4U) != 3U) {
                    continue;
                }
                for (int cur_t = 0; cur_t <= rc_o_; ++cur_t) {
                    const double bg_next = b_grp[g + 1][cur_agg][cur_t];
                    if (bg_next == 0.0) {
                        continue;
                    }
                    for (u16 ai = 0U; ai < n_active; ++ai) {
                        const int prev_t = cur_t - static_cast<int>(active_tot[ai]);
                        if (prev_t < 0) {
                            break;
                        }
                        u64 mask =
                            dfa.rev_agg_mask(cmode, cur_agg, active_scls[ai], active_ccls[ai]);
                        if (mask == 0ULL) {
                            continue;
                        }
                        const u8 q = active_q[ai];
                        const double zq_bg = z_g[q] * bg_next;
                        double sum_f = 0.0;
                        while (mask != 0ULL) {
                            const unsigned pa = static_cast<unsigned>(std::countr_zero(mask));
                            mask &= (mask - 1ULL);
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
            const double* const root_f =
                (root_cache_ != nullptr) ? root_cache_->grp_f_ptr(m) : nullptr;
            const u16* const root_lo =
                (root_cache_ != nullptr) ? root_cache_->grp_layer_off(m) : nullptr;
            if (group_uses_fast_[m]) {
                detail::fast_table_backward_marginals_split(
                    fast_dfa_->suit(),
                    eff_cap_ + m * 9,
                    b_pow_ + m * 9,
                    root_f,
                    root_lo,
                    grp_prefix_len_[m],
                    grp_f_ptr(m),
                    local_layer_off_[m],
                    b_term[m],
                    rc_o_,
                    out_e_cnt + m * 9
                );
            } else {
                const u16 gm =
                    static_cast<u16>((genbutsu_mask_ >> static_cast<unsigned>(m * 9)) & 0x1FFU);
                dfa.suit().backward_marginals_split(
                    eff_cap_ + m * 9,
                    b_pow_ + m * 9,
                    root_f,
                    root_lo,
                    grp_prefix_len_[m],
                    grp_f_ptr(m),
                    local_layer_off_[m],
                    b_term[m],
                    gm,
                    rc_o_,
                    out_e_cnt + m * 9
                );
            }
        }
        const double* const root_hf =
            (root_cache_ != nullptr) ? root_cache_->grp_f_ptr(3) : nullptr;
        const u16* const root_hlo =
            (root_cache_ != nullptr) ? root_cache_->grp_layer_off(3) : nullptr;
        if (group_uses_fast_[3]) {
            detail::fast_table_backward_marginals_split(
                fast_dfa_->honor(),
                eff_cap_ + 27,
                b_pow_ + 27,
                root_hf,
                root_hlo,
                grp_prefix_len_[3],
                grp_f_ptr(3),
                local_layer_off_[3],
                b_term[3],
                rc_o_,
                out_e_cnt + 27
            );
        } else {
            const u16 hgm = static_cast<u16>((genbutsu_mask_ >> 27U) & 0x7FU);
            dfa.honor().backward_marginals_split(
                eff_cap_ + 27,
                b_pow_ + 27,
                root_hf,
                root_hlo,
                grp_prefix_len_[3],
                grp_f_ptr(3),
                local_layer_off_[3],
                b_term[3],
                hgm,
                rc_o_,
                out_e_cnt + 27
            );
        }
    }

    if (allow_koku_ && z_koku_hat_ > 0.0) {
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
            out_e_cnt[hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)]] += koku_e[i];
        }
    }
    return true;
}
}  // namespace hydra3::v8_joint_dfa
