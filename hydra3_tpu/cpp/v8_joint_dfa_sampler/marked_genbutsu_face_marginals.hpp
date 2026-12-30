#pragma once

namespace hydra3::v8_joint_dfa {
inline bool MarkedGenbutsuWorkspace::compute_face_marginals(
    double out_e_cnt[kTileFaces]
) const noexcept {
    if (!prepared_ || dfa_ == nullptr) {
        return false;
    }
    return compute_face_marginals(*dfa_, out_e_cnt);
}

inline double* MarkedGenbutsuWorkspace::grp_f_ptr(int g) noexcept {
    return f_buf_.data() + grp_off_[g];
}

inline const double* MarkedGenbutsuWorkspace::grp_f_ptr(int g) const noexcept {
    return f_buf_.data() + grp_off_[g];
}

inline const double* MarkedGenbutsuWorkspace::grp_term_ptr(int g) const noexcept {
    const int n_layers = (g < 3) ? kSuitRanks : kHonorFaces;
    if (root_cache_ != nullptr && grp_prefix_len_[g] >= n_layers) {
        return root_cache_->grp_f_ptr(g) + root_cache_->grp_layer_off(g)[n_layers];
    }
    return grp_f_ptr(g) + local_layer_off_[g][n_layers];
}

inline void MarkedGenbutsuWorkspace::configure_full_compact_layout(
    const MarkedGenbutsuAutomaton& dfa
) {
    u32 total = 0U;
    for (int g = 0; g < 3; ++g) {
        grp_off_[g] = total;
        u16 cur = 0U;
        const auto& suit_end =
            group_uses_fast_[g] ? fast_dfa_->suit().layer_tot_end : dfa.suit().layer_tot_end;
        for (int r = 0; r <= kSuitRanks; ++r) {
            local_layer_off_[g][r] = cur;
            cur = static_cast<u16>(cur + suit_end[r][rc_o_]);
        }
        local_layer_off_[g][kSuitRanks + 1] = cur;
        total += static_cast<u32>(cur);
    }
    {
        constexpr int g = 3;
        grp_off_[g] = total;
        u16 cur = 0U;
        const auto& hon_end =
            group_uses_fast_[g] ? fast_dfa_->honor().layer_tot_end : dfa.honor().layer_tot_end;
        for (int r = 0; r <= kHonorFaces; ++r) {
            local_layer_off_[g][r] = cur;
            cur = static_cast<u16>(cur + hon_end[r][rc_o_]);
        }
        local_layer_off_[g][kHonorFaces + 1] = cur;
        for (int r = kHonorFaces + 2; r < kSuitRanks + 2; ++r) {
            local_layer_off_[g][r] = 0U;
        }
        total += static_cast<u32>(cur);
    }
    grp_off_[4] = total;
    if (f_buf_.size() < static_cast<std::size_t>(total)) {
        f_buf_.resize(static_cast<std::size_t>(total), 0.0);
    }
}

inline void MarkedGenbutsuWorkspace::configure_suffix_compact_layout(
    const MarkedRootDpCache& cache
) {
    u32 total = 0U;
    for (int g = 0; g < 4; ++g) {
        const int n_layers = (g < 3) ? kSuitRanks : kHonorFaces;
        grp_off_[g] = total;
        const int p = grp_prefix_len_[g];
        if (p >= n_layers) {
            for (int r = 0; r < kSuitRanks + 2; ++r) {
                local_layer_off_[g][r] = 0U;
            }
            continue;
        }
        const int r_first = (p > 0) ? (p + 1) : 0;
        const u16 base = cache.layer_off[g][r_first];
        const u16 end = cache.layer_off[g][n_layers + 1];
        for (int r = 0; r < r_first; ++r) {
            local_layer_off_[g][r] = 0U;
        }
        for (int r = r_first; r <= n_layers + 1; ++r) {
            local_layer_off_[g][r] = static_cast<u16>(cache.layer_off[g][r] - base);
        }
        for (int r = n_layers + 2; r < kSuitRanks + 2; ++r) {
            local_layer_off_[g][r] = 0U;
        }
        total += static_cast<u32>(end - base);
    }
    grp_off_[4] = total;
    if (f_buf_.size() < static_cast<std::size_t>(total)) {
        f_buf_.resize(static_cast<std::size_t>(total), 0.0);
    }
}

inline u16 MarkedGenbutsuWorkspace::group_term_off(
    const MarkedGenbutsuAutomaton& dfa,
    int g
) const noexcept {
    if (group_uses_fast_[g]) {
        return (g < 3) ? fast_dfa_->suit().layer_off[kSuitRanks]
                       : fast_dfa_->honor().layer_off[kHonorFaces];
    }
    return (g < 3) ? dfa.suit().layer_off[kSuitRanks] : dfa.honor().layer_off[kHonorFaces];
}

inline const hydra3::v8_dfa::TermInfo* MarkedGenbutsuWorkspace::group_terms(
    const MarkedGenbutsuAutomaton& dfa,
    int g
) const noexcept {
    if (group_uses_fast_[g]) {
        return (g < 3) ? fast_dfa_->suit().terms : fast_dfa_->honor().terms;
    }
    return (g < 3) ? dfa.suit().terms : dfa.honor().terms;
}

inline u16 MarkedGenbutsuWorkspace::group_term_end(
    const MarkedGenbutsuAutomaton& dfa,
    int g,
    int max_tot
) const noexcept {
    if (group_uses_fast_[g]) {
        return (g < 3) ? fast_dfa_->suit().layer_tot_end[kSuitRanks][max_tot]
                       : fast_dfa_->honor().layer_tot_end[kHonorFaces][max_tot];
    }
    return (g < 3) ? dfa.suit().layer_tot_end[kSuitRanks][max_tot]
                   : dfa.honor().layer_tot_end[kHonorFaces][max_tot];
}

inline bool MarkedGenbutsuWorkspace::build_scaled_weights(
    const u8 cap_in[kTileFaces],
    const double lb[kTileFaces],
    bool same_lb
) noexcept {
    const double dbl_min = std::numeric_limits<double>::min();
    for (int t = 0; t < kTileFaces; ++t) {
        exact_lbh_[t] = detail::kNegInf;
        bh_pow_[t][0] = 1.0;
        b_pow_[t][0] = 1.0;
        log_b_pow_[t][0] = 0.0;
        for (int c = 1; c <= 4; ++c) {
            bh_pow_[t][c] = 0.0;
            b_pow_[t][c] = 0.0;
            log_b_pow_[t][c] = detail::kNegInf;
        }
        const u8 cap = cap_in[t];
        if (cap == 0U) {
            eff_cap_[t] = 0U;
            continue;
        }
        const double lbh = same_lb ? 0.0 : (lb[t] - log_scale_);
        const double bh = same_lb ? 1.0 : std::exp(lbh);
        if (!std::isfinite(bh)) {
            return false;
        }
        if (bh <= 0.0) {
            eff_cap_[t] = 0U;
            continue;
        }
        const double exact_lbh = (bh >= dbl_min) ? lbh : std::log(bh);
        exact_lbh_[t] = exact_lbh;
        const u8 a = avail_clamped_[t];
        double p = bh;
        u8 max_pos_c = 0U;
        for (u8 c = 1U; c <= cap; ++c) {
            bh_pow_[t][c] = p;
            const double mult = include_copy_mult_ ? hydra3::v8_dfa::detail::kBinom[a][c] : 1.0;
            const double w = p * mult;
            if (!std::isfinite(w)) {
                return false;
            }
            if (w > 0.0) {
                b_pow_[t][c] = w;
                if (w >= dbl_min) {
                    log_b_pow_[t][c] = static_cast<double>(c) * exact_lbh +
                        (include_copy_mult_ ? hydra3::v8_dfa::detail::kLogBinom[a][c] : 0.0);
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
    }
    return true;
}

inline void MarkedGenbutsuWorkspace::run_forward_all(const MarkedGenbutsuAutomaton& dfa) noexcept {
    for (int m = 0; m < 3; ++m) {
        if (group_uses_fast_[m]) {
            detail::fast_table_forward_dp_prefix(
                fast_dfa_->suit(),
                eff_cap_ + m * 9,
                b_pow_ + m * 9,
                rc_o_,
                nullptr,
                nullptr,
                0,
                grp_f_ptr(m),
                local_layer_off_[m]
            );
        } else {
            const u16 gm =
                static_cast<u16>((genbutsu_mask_ >> static_cast<unsigned>(m * 9)) & 0x1FFU);
            dfa.suit().forward_dp_prefix(
                eff_cap_ + m * 9,
                b_pow_ + m * 9,
                gm,
                rc_o_,
                nullptr,
                nullptr,
                0,
                grp_f_ptr(m),
                local_layer_off_[m]
            );
        }
    }
    if (group_uses_fast_[3]) {
        detail::fast_table_forward_dp_prefix(
            fast_dfa_->honor(),
            eff_cap_ + 27,
            b_pow_ + 27,
            rc_o_,
            nullptr,
            nullptr,
            0,
            grp_f_ptr(3),
            local_layer_off_[3]
        );
    } else {
        const u16 hgm = static_cast<u16>((genbutsu_mask_ >> 27U) & 0x7FU);
        dfa.honor().forward_dp_prefix(
            eff_cap_ + 27,
            b_pow_ + 27,
            hgm,
            rc_o_,
            nullptr,
            nullptr,
            0,
            grp_f_ptr(3),
            local_layer_off_[3]
        );
    }
    run_group_dp(dfa);
    if (allow_koku_) {
        run_kokushi_dp();
    } else {
        z_koku_hat_ = 0.0;
    }
    z_total_hat_ = z_std_chii_hat_ + z_koku_hat_;
}

inline void MarkedGenbutsuWorkspace::run_forward_all_cached(
    const MarkedGenbutsuAutomaton& dfa,
    const MarkedRootDpCache& cache
) noexcept {
    for (int m = 0; m < 3; ++m) {
        if (grp_prefix_len_[m] >= kSuitRanks) {
            continue;
        }
        if (group_uses_fast_[m]) {
            detail::fast_table_forward_dp_prefix(
                fast_dfa_->suit(),
                eff_cap_ + m * 9,
                b_pow_ + m * 9,
                rc_o_,
                cache.grp_f_ptr(m),
                cache.grp_layer_off(m),
                grp_prefix_len_[m],
                grp_f_ptr(m),
                local_layer_off_[m]
            );
        } else {
            const u16 gm =
                static_cast<u16>((genbutsu_mask_ >> static_cast<unsigned>(m * 9)) & 0x1FFU);
            dfa.suit().forward_dp_prefix(
                eff_cap_ + m * 9,
                b_pow_ + m * 9,
                gm,
                rc_o_,
                cache.grp_f_ptr(m),
                cache.grp_layer_off(m),
                grp_prefix_len_[m],
                grp_f_ptr(m),
                local_layer_off_[m]
            );
        }
    }
    if (grp_prefix_len_[3] < kHonorFaces) {
        if (group_uses_fast_[3]) {
            detail::fast_table_forward_dp_prefix(
                fast_dfa_->honor(),
                eff_cap_ + 27,
                b_pow_ + 27,
                rc_o_,
                cache.grp_f_ptr(3),
                cache.grp_layer_off(3),
                grp_prefix_len_[3],
                grp_f_ptr(3),
                local_layer_off_[3]
            );
        } else {
            const u16 hgm = static_cast<u16>((genbutsu_mask_ >> 27U) & 0x7FU);
            dfa.honor().forward_dp_prefix(
                eff_cap_ + 27,
                b_pow_ + 27,
                hgm,
                rc_o_,
                cache.grp_f_ptr(3),
                cache.grp_layer_off(3),
                grp_prefix_len_[3],
                grp_f_ptr(3),
                local_layer_off_[3]
            );
        }
    }
    run_group_dp(dfa);
    if (allow_koku_) {
        run_kokushi_dp();
    } else {
        z_koku_hat_ = 0.0;
    }
    z_total_hat_ = z_std_chii_hat_ + z_koku_hat_;
}
}  // namespace hydra3::v8_joint_dfa
