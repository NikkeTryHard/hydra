#pragma once

namespace hydra3::v8_joint_dfa {
inline bool MarkedWaitPartitionWorkspace::prepare_forced_wait(
    const MarkedGenbutsuAutomaton& aut,
    int rc_o,
    const u8 avail34[kTileFaces],
    const std::array<double, kTileFaces>& theta,
    u64 genbutsu_mask,
    u64 req_wait_mask,
    bool allow_chii,
    bool allow_koku,
    bool include_copy_mult
) {
    reset_state();
    if (!prepare_base_impl(
            aut,
            rc_o,
            avail34,
            theta,
            genbutsu_mask,
            allow_chii,
            allow_koku,
            include_copy_mult,
            true
        )) {
        return false;
    }

    const u64 req_eff = (req_wait_mask & detail_v8_mwd::kMask34) & ~genbutsu_mask_;
    req_eff_mask_ = req_eff;
    gp_mask_ = genbutsu_mask_ | req_eff;
    forced_prepared_ = true;
    prepared_for_mis_ = false;

    if (req_eff == 0ULL) {
        has_forced_ = false;
        log_z_forced_ = detail_v8_mwd::kNegInf;
        prob_forced_ = 0.0;
        return true;
    }

    n_target_ = 0;
    for (int g = 0; g < 4; ++g) {
        if (detail_v8_mwd::group_mask(req_eff, g) != 0U) {
            perm_[n_target_++] = g;
        }
    }
    int fill = n_target_;
    for (int g = 0; g < 4; ++g) {
        if (detail_v8_mwd::group_mask(req_eff, g) == 0U) {
            perm_[fill++] = g;
        }
    }
    assert(n_target_ >= 1 && fill == 4);

    log_scale_forced_ = log_scale_base_;
    forced_rescaled_ = false;
    std::memcpy(eff_cap_forced_, eff_cap_base_, sizeof(eff_cap_forced_));
    std::memcpy(b_pow_forced_, b_pow_base_, sizeof(b_pow_forced_));
    run_forced_forward_and_bwd(aut, false);

    const bool provably_empty =
        (z_forced_hat_ == 0.0) && (same_lb_ || (min_lb_ - log_scale_base_ >= -20.0));
    const bool needs_forced_tropical = !provably_empty &&
        (!std::isfinite(z_forced_hat_) || z_forced_hat_ < 1.0e-100 || z_forced_hat_ > 1.0e+100);
    if (needs_forced_tropical) {
        u8 usable_cap_f[kTileFaces] = {};
        double max_log_w_f = detail_v8_mwd::kNegInf;
        if (!run_forced_tropical_max_dp(aut, usable_cap_f, max_log_w_f)) {
            has_forced_ = false;
            z_sc_forced_hat_ = 0.0;
            z_koku_forced_hat_ = 0.0;
            z_forced_hat_ = 0.0;
            log_z_forced_ = detail_v8_mwd::kNegInf;
            prob_forced_ = 0.0;
            return true;
        }
        log_scale_forced_ = max_log_w_f / static_cast<double>(rc_o_);
        if (!build_scaled_weights(
                usable_cap_f,
                log_scale_forced_,
                false,
                eff_cap_forced_,
                b_pow_forced_
            )) {
            has_forced_ = false;
            z_sc_forced_hat_ = 0.0;
            z_koku_forced_hat_ = 0.0;
            z_forced_hat_ = 0.0;
            log_z_forced_ = detail_v8_mwd::kNegInf;
            prob_forced_ = 0.0;
            return true;
        }
        forced_rescaled_ = true;
        run_forced_forward_and_bwd(aut, true);
    }

    if (z_forced_hat_ > 0.0 && std::isfinite(z_forced_hat_)) {
        const double lzf_hat = std::log(z_forced_hat_);
        const double lzf = lzf_hat + static_cast<double>(rc_o_) * log_scale_forced_;
        if (std::isfinite(lzf)) {
            log_z_forced_hat_ = lzf_hat;
            log_z_forced_ = lzf;
            if (!forced_rescaled_) {
                prob_forced_ = detail_v8_mwd::clamp_prob01(z_forced_hat_ / z_base_total_hat_);
            } else {
                prob_forced_ = detail_v8_mwd::clamp_prob01(std::exp(lzf - log_z_base_));
            }
            has_forced_ = true;
            return true;
        }
    }

    has_forced_ = false;
    z_sc_forced_hat_ = 0.0;
    z_koku_forced_hat_ = 0.0;
    z_forced_hat_ = 0.0;
    log_z_forced_ = detail_v8_mwd::kNegInf;
    prob_forced_ = 0.0;
    return true;
}

inline bool MarkedWaitPartitionWorkspace::compute_two_action_4cell(
    const MarkedGenbutsuAutomaton& aut,
    int rc_o,
    const u8 avail34[kTileFaces],
    const std::array<double, kTileFaces>& theta,
    u64 genbutsu_mask,
    int face_f,
    int face_g,
    TwoActionFourCellResult& out,
    bool allow_chii,
    bool allow_koku,
    bool include_copy_mult
) {
    out = TwoActionFourCellResult{};
    reset_state();
    if (face_f < 0 || face_f >= kTileFaces || face_g < 0 || face_g >= kTileFaces) {
        return false;
    }
    if (!prepare_base_impl(
            aut,
            rc_o,
            avail34,
            theta,
            genbutsu_mask,
            allow_chii,
            allow_koku,
            include_copy_mult,
            false
        )) {
        return false;
    }

    const u64 bit_f = 1ULL << static_cast<unsigned>(face_f);
    const u64 bit_g = 1ULL << static_cast<unsigned>(face_g);
    const bool f_in_g = (genbutsu_mask_ & bit_f) != 0ULL;
    const bool g_in_g = (genbutsu_mask_ & bit_g) != 0ULL;
    const bool same_fg = (face_f == face_g);
    const int grp_f = detail_v8_mwd::face_to_group(face_f);
    const int grp_g = detail_v8_mwd::face_to_group(face_g);

    double k_fn_gn = 0.0;
    double k_fp_gn = 0.0;
    double k_fn_gp = 0.0;
    double k_fp_gp = 0.0;
    if (allow_koku_ && z_koku_base_hat_ > 0.0) {
        if (koku_w_base_[0] > 0.0) {
            const bool wf = (kOrphanBitMask & bit_f) != 0ULL;
            const bool wg = (kOrphanBitMask & bit_g) != 0ULL;
            if (!wf && !wg) {
                k_fn_gn += koku_w_base_[0];
            } else if (wf && !wg) {
                k_fp_gn += koku_w_base_[0];
            } else if (!wf && wg) {
                k_fn_gp += koku_w_base_[0];
            } else {
                k_fp_gp += koku_w_base_[0];
            }
        }
        for (int m = 0; m < 13; ++m) {
            const int mf = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(m)];
            const u64 wm = 1ULL << static_cast<unsigned>(mf);
            double row_w = 0.0;
            for (int p_slot = 0; p_slot < 12; ++p_slot) {
                row_w += koku_w_base_[1 + m * 12 + p_slot];
            }
            if (row_w == 0.0) {
                continue;
            }
            const bool wf = (wm & bit_f) != 0ULL;
            const bool wg = (wm & bit_g) != 0ULL;
            if (!wf && !wg) {
                k_fn_gn += row_w;
            } else if (wf && !wg) {
                k_fp_gn += row_w;
            } else if (!wf && wg) {
                k_fn_gp += row_w;
            } else {
                k_fp_gp += row_w;
            }
        }
    }
    const double k_11 = k_fn_gn;
    const double k_10 = k_fn_gn + k_fn_gp;
    const double k_01 = k_fn_gn + k_fp_gn;
    const double k_00 = k_fn_gn + k_fp_gn + k_fn_gp + k_fp_gp;

    const double* base_terms[4] = {
        suit_f_base_ptr(0) + aut.suit().layer_off[kSuitRanks],
        suit_f_base_ptr(1) + aut.suit().layer_off[kSuitRanks],
        suit_f_base_ptr(2) + aut.suit().layer_off[kSuitRanks],
        hon_f_base_ + aut.honor().layer_off[kHonorFaces],
    };

    double z_alt_f[kMarkedSuitTermCap] = {};
    double z_alt_g[kMarkedSuitTermCap] = {};
    double z_alt_fg[kMarkedSuitTermCap] = {};

    const double z_sc_00 = z_sc_base_hat_;
    double z_sc_10 = z_sc_00;
    if (!f_in_g && z_sc_00 > 0.0) {
        run_single_group_terms(aut, grp_f, genbutsu_mask_ | bit_f, z_alt_f);
        const double* terms10[4] = {
            base_terms[0],
            base_terms[1],
            base_terms[2],
            base_terms[3],
        };
        terms10[grp_f] = z_alt_f;
        z_sc_10 = detail_v8_mwd::eval_group_dp_scalar_only(aut, terms10, rc_o_, allow_chii_);
    }

    double z_sc_01 = z_sc_00;
    if (same_fg) {
        z_sc_01 = z_sc_10;
    } else if (!g_in_g && z_sc_00 > 0.0) {
        run_single_group_terms(aut, grp_g, genbutsu_mask_ | bit_g, z_alt_g);
        const double* terms01[4] = {
            base_terms[0],
            base_terms[1],
            base_terms[2],
            base_terms[3],
        };
        terms01[grp_g] = z_alt_g;
        z_sc_01 = detail_v8_mwd::eval_group_dp_scalar_only(aut, terms01, rc_o_, allow_chii_);
    }

    double z_sc_11 = 0.0;
    if (z_sc_00 == 0.0) {
        z_sc_11 = 0.0;
    } else if (f_in_g) {
        z_sc_11 = z_sc_01;
    } else if (g_in_g || same_fg) {
        z_sc_11 = z_sc_10;
    } else if (grp_f != grp_g) {
        const double* terms11[4] = {
            base_terms[0],
            base_terms[1],
            base_terms[2],
            base_terms[3],
        };
        terms11[grp_f] = z_alt_f;
        terms11[grp_g] = z_alt_g;
        z_sc_11 = detail_v8_mwd::eval_group_dp_scalar_only(aut, terms11, rc_o_, allow_chii_);
    } else {
        run_single_group_terms(aut, grp_f, genbutsu_mask_ | bit_f | bit_g, z_alt_fg);
        const double* terms11[4] = {
            base_terms[0],
            base_terms[1],
            base_terms[2],
            base_terms[3],
        };
        terms11[grp_f] = z_alt_fg;
        z_sc_11 = detail_v8_mwd::eval_group_dp_scalar_only(aut, terms11, rc_o_, allow_chii_);
    }

    const double sc_fn_gn = (z_sc_11 > 0.0) ? z_sc_11 : 0.0;
    const double sc_fp_gn = (f_in_g || same_fg) ? 0.0 : std::max(0.0, z_sc_01 - z_sc_11);
    const double sc_fn_gp = (g_in_g || same_fg) ? 0.0 : std::max(0.0, z_sc_10 - z_sc_11);
    const double sc_fp_gp = (f_in_g || g_in_g)
        ? 0.0
        : (same_fg ? std::max(0.0, z_sc_00 - z_sc_10)
                   : std::max(0.0, (z_sc_00 - z_sc_10) - (z_sc_01 - z_sc_11)));

    out.log_scale = log_scale_base_;
    out.z_00 = z_sc_00 + k_00;
    out.z_10 = z_sc_10 + k_10;
    out.z_01 = z_sc_01 + k_01;
    out.z_11 = z_sc_11 + k_11;
    out.z_fn_gn = sc_fn_gn + k_fn_gn;
    out.z_fp_gn = sc_fp_gn + k_fp_gn;
    out.z_fn_gp = sc_fn_gp + k_fn_gp;
    out.z_fp_gp = sc_fp_gp + k_fp_gp;

    const double cell_sum = out.z_fn_gn + out.z_fp_gn + out.z_fn_gp + out.z_fp_gp;
    if (cell_sum <= 0.0 || !std::isfinite(cell_sum)) {
        out = TwoActionFourCellResult{};
        return false;
    }
    const double inv_s = 1.0 / cell_sum;
    out.p_fn_gn = out.z_fn_gn * inv_s;
    out.p_fp_gn = out.z_fp_gn * inv_s;
    out.p_fn_gp = out.z_fn_gp * inv_s;
    out.p_fp_gp = out.z_fp_gp * inv_s;
    out.valid = true;
    return true;
}

inline double MarkedWaitPartitionWorkspace::log_z_base() const noexcept {
    return base_prepared_ ? log_z_base_ : detail_v8_mwd::kNegInf;
}

inline double MarkedWaitPartitionWorkspace::log_z_forced() const noexcept {
    return (forced_prepared_ && has_forced_) ? log_z_forced_ : detail_v8_mwd::kNegInf;
}

inline double MarkedWaitPartitionWorkspace::prob_forced() const noexcept {
    return (forced_prepared_ && has_forced_) ? prob_forced_ : 0.0;
}

inline bool MarkedWaitPartitionWorkspace::has_forced_hand() const noexcept {
    return forced_prepared_ && has_forced_;
}
}  // namespace hydra3::v8_joint_dfa
