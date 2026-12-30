#pragma once

namespace hydra3::v8_joint_dfa {
inline bool MarkedDoraWorkspace::prepare_forced_wait_hv(
    const MarkedGenbutsuAutomaton& aut,
    int rc_o,
    const u8 avail34[kTileFaces],
    const std::array<double, kTileFaces>& theta,
    u64 genbutsu_mask,
    u64 req_wait_mask,
    const u8 dora_mult34[kTileFaces],
    u8 d_meld,
    u8 red_unseen_mask3,
    bool allow_chii,
    bool allow_koku,
    bool include_copy_mult,
    double delta_red
) {
    reset_state();
    if (avail34 == nullptr || dora_mult34 == nullptr ||
        !hydra3::v8_dfa::detail::is_valid_rc_o(rc_o)) {
        return false;
    }
    if (!hydra3::v8_joint_dfa::detail::is_valid_theta_array(theta)) {
        return false;
    }
    if (std::isnan(delta_red) || (std::isinf(delta_red) && delta_red > 0.0)) {
        return false;
    }

    rc_o_ = rc_o;
    allow_chii_ = (rc_o == 13) && allow_chii;
    allow_koku_ = (rc_o == 13) && allow_koku;
    include_copy_mult_ = include_copy_mult;
    genbutsu_mask_ = genbutsu_mask & detail_v8_mwd::kMask34;
    req_eff_mask_ = (req_wait_mask & detail_v8_mwd::kMask34) & ~genbutsu_mask_;
    gp_mask_ = genbutsu_mask_ | req_eff_mask_;
    d_meld_ = d_meld;
    d_init_ = (static_cast<int>(d_meld) >= 3) ? 3 : static_cast<int>(d_meld);
    delta_red_ = delta_red;
    fast_dfa_ = &UnifiedTenpaiDfa::global();
    theta_ = theta;
    std::memcpy(dora_mult34_, dora_mult34, kTileFaces);

    double max_lb = detail_v8_mwd::kNegInf;
    min_lb_ = detail_v8_mwd::kPosInf;
    int usable_tiles = 0;
    for (int t = 0; t < kTileFaces; ++t) {
        const u8 cap = (avail34[t] > 4U) ? 4U : avail34[t];
        avail_clamped_[t] = cap;
        const double th = theta[static_cast<std::size_t>(t)];
        if (cap > 0U && std::isfinite(th)) {
            orig_cap_[t] = cap;
            lb_[t] = th;
            min_lb_ = (th < min_lb_) ? th : min_lb_;
            max_lb = (th > max_lb) ? th : max_lb;
            usable_tiles += static_cast<int>(cap);
        } else {
            orig_cap_[t] = 0U;
            lb_[t] = detail_v8_mwd::kNegInf;
        }
    }
    if (usable_tiles < rc_o_ || !std::isfinite(max_lb)) {
        return false;
    }

    eff_red_mask3_ = 0U;
    for (int m = 0; m < 3; ++m) {
        if (((red_unseen_mask3 >> static_cast<unsigned>(m)) & 1U) != 0U &&
            orig_cap_[detail_v8_mwd::kRedFaces[m]] > 0U) {
            eff_red_mask3_ = static_cast<u8>(eff_red_mask3_ | (1U << static_cast<unsigned>(m)));
        }
    }

    n_target_ = 0;
    for (int g = 0; g < 4; ++g) {
        if (detail_v8_mwd::group_mask(req_eff_mask_, g) != 0U) {
            perm_[n_target_++] = g;
        }
    }
    int fill = n_target_;
    for (int g = 0; g < 4; ++g) {
        if (detail_v8_mwd::group_mask(req_eff_mask_, g) == 0U) {
            perm_[fill++] = g;
        }
    }
    n_nontarget_suits_ = 0;
    suit_slot_.fill(-1);
    nontarget_uses_fast_.fill(false);
    for (int pos = n_target_; pos < 4; ++pos) {
        const int g = perm_[pos];
        if (g < 3) {
            suit_slot_[static_cast<std::size_t>(g)] = n_nontarget_suits_++;
        }
        nontarget_uses_fast_[static_cast<std::size_t>(g)] =
            (fast_dfa_ != nullptr && detail_v8_mwd::group_mask(genbutsu_mask_, g) == 0U);
    }

    const std::size_t need_suit_buf =
        static_cast<std::size_t>(n_nontarget_suits_) * kMarkedSuitStateCap;
    if (suit_f_dora_buf_.size() < need_suit_buf) {
        suit_f_dora_buf_.resize(need_suit_buf);
    }

    same_lb_ = (min_lb_ == max_lb) && (delta_red_ == 0.0);
    if (same_lb_) {
        log_scale_base_ = max_lb;
    } else {
        const double half_span = 0.5 * (max_lb - min_lb_);
        log_scale_base_ = max_lb - ((half_span < 48.0) ? half_span : 48.0);
    }

    bool weights_ok = build_dora_weights(orig_cap_, log_scale_base_, same_lb_);
    weights_ok_base_ = weights_ok;
    if (weights_ok) {
        run_dora_forward_all(aut, true);
    }

    const bool provably_empty = weights_ok && (z_base_total_hat_ == 0.0) &&
        (same_lb_ || (min_lb_ - log_scale_base_ >= -20.0 && delta_red_ >= -20.0));
    const bool needs_base_tropical = !provably_empty &&
        (!weights_ok || !std::isfinite(z_base_total_hat_) || z_base_total_hat_ < 1.0e-100 ||
         z_base_total_hat_ > 1.0e+100);
    if (needs_base_tropical) {
        weights_ok_base_ = false;
        u8 usable_cap_base[kTileFaces] = {};
        double max_log_w_base = detail_v8_mwd::kNegInf;
        if (!run_base_tropical_max_dp(aut, usable_cap_base, max_log_w_base)) {
            return false;
        }
        log_scale_base_ = max_log_w_base / static_cast<double>(rc_o_);
        if (!build_dora_weights(usable_cap_base, log_scale_base_, false)) {
            return false;
        }
        run_dora_forward_all(aut, true);
    }

    if (z_base_total_hat_ <= 0.0 || !std::isfinite(z_base_total_hat_)) {
        return false;
    }
    const double lzb_hat = std::log(z_base_total_hat_);
    const double lzb = lzb_hat + static_cast<double>(rc_o_) * log_scale_base_;
    if (!std::isfinite(lzb)) {
        return false;
    }
    log_z_base_total_ = lzb;
    prepared_ = true;

    if (req_eff_mask_ == 0ULL) {
        has_forced_hv_ = false;
        log_z_forced_hv_ = detail_v8_mwd::kNegInf;
        prob_forced_hv_ = 0.0;
        return true;
    }

    log_scale_forced_ = log_scale_base_;
    forced_rescaled_ = false;
    run_forced_hv_bwd(aut);

    const bool forced_provably_empty = (z_forced_hv_hat_ == 0.0) &&
        (same_lb_ || (min_lb_ - log_scale_base_ >= -20.0 && delta_red_ >= -20.0));
    const bool needs_forced_tropical = !forced_provably_empty &&
        (!std::isfinite(z_forced_hv_hat_) || z_forced_hv_hat_ < 1.0e-100 ||
         z_forced_hv_hat_ > 1.0e+100);
    if (needs_forced_tropical) {
        weights_ok_base_ = false;
        u8 usable_cap_hv[kTileFaces] = {};
        double max_log_w_hv = detail_v8_mwd::kNegInf;
        if (!run_forced_hv_tropical_max_dp(aut, usable_cap_hv, max_log_w_hv)) {
            has_forced_hv_ = false;
            z_sc_forced_hv_hat_ = 0.0;
            z_koku_forced_hv_hat_ = 0.0;
            z_forced_hv_hat_ = 0.0;
            log_z_forced_hv_ = detail_v8_mwd::kNegInf;
            prob_forced_hv_ = 0.0;
            return true;
        }
        log_scale_forced_ = max_log_w_hv / static_cast<double>(rc_o_);
        if (!build_dora_weights(usable_cap_hv, log_scale_forced_, false)) {
            has_forced_hv_ = false;
            z_sc_forced_hv_hat_ = 0.0;
            z_koku_forced_hv_hat_ = 0.0;
            z_forced_hv_hat_ = 0.0;
            log_z_forced_hv_ = detail_v8_mwd::kNegInf;
            prob_forced_hv_ = 0.0;
            return true;
        }
        forced_rescaled_ = true;
        run_dora_forward_all(aut, false);
        run_forced_hv_bwd(aut);
    }

    if (z_forced_hv_hat_ > 0.0 && std::isfinite(z_forced_hv_hat_)) {
        const double lzf_hat = std::log(z_forced_hv_hat_);
        const double lzf = lzf_hat + static_cast<double>(rc_o_) * log_scale_forced_;
        if (std::isfinite(lzf)) {
            log_z_forced_hv_hat_ = lzf_hat;
            log_z_forced_hv_ = lzf;
            if (!forced_rescaled_) {
                prob_forced_hv_ = detail_v8_mwd::clamp_prob01(z_forced_hv_hat_ / z_base_total_hat_);
            } else {
                prob_forced_hv_ = detail_v8_mwd::clamp_prob01(std::exp(lzf - log_z_base_total_));
            }
            has_forced_hv_ = true;
            return true;
        }
    }

    has_forced_hv_ = false;
    z_sc_forced_hv_hat_ = 0.0;
    z_koku_forced_hv_hat_ = 0.0;
    z_forced_hv_hat_ = 0.0;
    log_z_forced_hv_ = detail_v8_mwd::kNegInf;
    prob_forced_hv_ = 0.0;
    return true;
}

inline void MarkedDoraWorkspace::z_dora_buckets_base(double out_z4[4]) const noexcept {
    if (out_z4 == nullptr) {
        return;
    }
    if (!prepared_) {
        out_z4[0] = 0.0;
        out_z4[1] = 0.0;
        out_z4[2] = 0.0;
        out_z4[3] = 0.0;
        return;
    }
    const double shift = static_cast<double>(rc_o_) * log_scale_base_;
    if (shift == 0.0) {
        for (int d = 0; d < 4; ++d) {
            out_z4[d] = z_base_d_hat_[d];
        }
        return;
    }
    if (log_z_base_total_ >= -680.0 && log_z_base_total_ <= 680.0) {
        if (std::fabs(shift) <= 600.0) {
            const double scale = std::exp(shift);
            if (std::isfinite(scale) && scale > 0.0) {
                bool ok = true;
                double tmp[4];
                for (int d = 0; d < 4; ++d) {
                    tmp[d] = z_base_d_hat_[d] * scale;
                    if (!std::isfinite(tmp[d])) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    for (int d = 0; d < 4; ++d) {
                        out_z4[d] = tmp[d];
                    }
                    return;
                }
            }
        }
        for (int d = 0; d < 4; ++d) {
            out_z4[d] =
                (z_base_d_hat_[d] > 0.0) ? std::exp(std::log(z_base_d_hat_[d]) + shift) : 0.0;
        }
        return;
    }
    for (int d = 0; d < 4; ++d) {
        out_z4[d] = z_base_d_hat_[d];
    }
}

inline double MarkedDoraWorkspace::log_z_base_total() const noexcept {
    return prepared_ ? log_z_base_total_ : detail_v8_mwd::kNegInf;
}

inline double MarkedDoraWorkspace::log_z_forced_hv() const noexcept {
    return (prepared_ && has_forced_hv_) ? log_z_forced_hv_ : detail_v8_mwd::kNegInf;
}

inline double MarkedDoraWorkspace::prob_forced_hv() const noexcept {
    return (prepared_ && has_forced_hv_) ? prob_forced_hv_ : 0.0;
}

inline bool MarkedDoraWorkspace::has_forced_hv_hand() const noexcept {
    return prepared_ && has_forced_hv_;
}
}  // namespace hydra3::v8_joint_dfa
