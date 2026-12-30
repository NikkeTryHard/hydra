#pragma once

namespace hydra3::v8_joint_dfa {
inline bool MarkedGenbutsuWorkspace::prepare_from_root_cache(
    const MarkedGenbutsuAutomaton& dfa,
    const UnifiedTenpaiDfa& fast_dfa,
    int rc_o,
    const u8 avail34[kTileFaces],
    const std::array<double, kTileFaces>& theta,
    u64 genbutsu_mask,
    bool allow_chiitoi,
    bool allow_kokushi,
    bool include_copy_multiplicity,
    const MarkedRootDpCache& cache
) {
    if (!cache.valid || avail34 == nullptr || cache.rc_o != rc_o ||
        cache.genbutsu_mask != genbutsu_mask ||
        cache.include_copy_mult != include_copy_multiplicity ||
        std::memcmp(theta.data(), cache.theta.data(), sizeof(double) * kTileFaces) != 0) {
        return prepare(
            dfa,
            rc_o,
            avail34,
            theta,
            genbutsu_mask,
            allow_chiitoi,
            allow_kokushi,
            include_copy_multiplicity,
            &fast_dfa
        );
    }

    int usable_tiles = 0;
    for (int t = 0; t < kTileFaces; ++t) {
        const u8 a = (avail34[t] > 4U) ? 4U : avail34[t];
        if (a > cache.root_avail[t]) {
            return prepare(
                dfa,
                rc_o,
                avail34,
                theta,
                genbutsu_mask,
                allow_chiitoi,
                allow_kokushi,
                include_copy_multiplicity,
                &fast_dfa
            );
        }
        avail_clamped_[t] = a;
        if (a > 0U && cache.root_orig_cap[t] > 0U) {
            orig_cap_[t] = a;
            usable_tiles += static_cast<int>(a);
        } else {
            orig_cap_[t] = 0U;
        }
    }
    if (usable_tiles < rc_o) {
        dfa_ = nullptr;
        root_cache_ = nullptr;
        prepared_ = false;
        z_std_chii_hat_ = 0.0;
        z_koku_hat_ = 0.0;
        z_total_hat_ = 0.0;
        return false;
    }

    dfa_ = nullptr;
    fast_dfa_ = &fast_dfa;
    root_cache_ = &cache;
    theta_ = theta;
    prepared_ = false;
    used_tropical_ = false;
    rc_o_ = rc_o;
    allow_chii_ = (rc_o == 13) && allow_chiitoi;
    allow_koku_ = (rc_o == 13) && allow_kokushi;
    include_copy_mult_ = include_copy_multiplicity;
    same_lb_ = cache.same_lb;
    genbutsu_mask_ = genbutsu_mask;
    min_lb_ = cache.min_lb;
    log_scale_ = cache.log_scale;
    z_std_chii_hat_ = 0.0;
    z_koku_hat_ = 0.0;
    z_total_hat_ = 0.0;
    log_z_total_hat_ = detail::kNegInf;
    for (int g = 0; g < 4; ++g) {
        group_uses_fast_[g] = cache.group_uses_fast[g];
        grp_prefix_len_[g] = 0;
    }

    const double dbl_min = std::numeric_limits<double>::min();
    bool weights_ok = true;
    for (int g = 0; g < 4; ++g) {
        const int f_off = (g < 3) ? (g * 9) : 27;
        const int n_faces = (g < 3) ? kSuitRanks : kHonorFaces;
        int prefix = 0;
        bool prefix_open = true;
        for (int r = 0; r < n_faces; ++r) {
            const int t = f_off + r;
            const u8 a = avail_clamped_[t];
            const u8 ra = cache.root_avail[t];
            const u8 rcap = cache.root_eff_cap[t];
            if (a == ra || rcap == 0U) {
                eff_cap_[t] = rcap;
                std::memcpy(b_pow_[t], cache.root_b_pow[t], sizeof(double) * 5U);
                std::memcpy(log_b_pow_[t], cache.root_log_b_pow[t], sizeof(double) * 5U);
                if (prefix_open) {
                    ++prefix;
                }
            } else {
                prefix_open = false;
                b_pow_[t][0] = 1.0;
                log_b_pow_[t][0] = 0.0;
                for (int c = 1; c <= 4; ++c) {
                    b_pow_[t][c] = 0.0;
                    log_b_pow_[t][c] = detail::kNegInf;
                }
                if (a == 0U) {
                    eff_cap_[t] = 0U;
                    continue;
                }
                const u8 cap = (a < rcap) ? a : rcap;
                u8 max_pos_c = 0U;
                for (u8 c = 1U; c <= cap; ++c) {
                    const double mult =
                        include_copy_mult_ ? hydra3::v8_dfa::detail::kBinom[a][c] : 1.0;
                    const double w = cache.root_bh_pow[t][c] * mult;
                    if (!std::isfinite(w)) {
                        weights_ok = false;
                        break;
                    }
                    if (w > 0.0) {
                        b_pow_[t][c] = w;
                        if (w >= dbl_min) {
                            log_b_pow_[t][c] = static_cast<double>(c) * cache.root_exact_lbh[t] +
                                (include_copy_mult_ ? hydra3::v8_dfa::detail::kLogBinom[a][c]
                                                    : 0.0);
                        } else {
                            log_b_pow_[t][c] = std::log(w);
                        }
                        max_pos_c = c;
                    } else {
                        break;
                    }
                }
                eff_cap_[t] = max_pos_c;
                if (!weights_ok) {
                    break;
                }
            }
        }
        if (!weights_ok) {
            break;
        }
        grp_prefix_len_[g] = prefix;
    }

    if (weights_ok) {
        configure_suffix_compact_layout(cache);
        run_forward_all_cached(dfa, cache);
    }

    const bool provably_empty =
        weights_ok && (z_total_hat_ == 0.0) && (same_lb_ || (min_lb_ - log_scale_ >= -20.0));
    const bool needs_tropical = !provably_empty &&
        (!weights_ok || !std::isfinite(z_total_hat_) || z_total_hat_ < 1.0e-100 ||
         z_total_hat_ > 1.0e+100);
    if (needs_tropical) {
        return prepare(
            dfa,
            rc_o,
            avail34,
            theta,
            genbutsu_mask,
            allow_chiitoi,
            allow_kokushi,
            include_copy_multiplicity,
            &fast_dfa
        );
    }

    if (z_total_hat_ > 0.0 && std::isfinite(z_total_hat_)) {
        const double lzh = std::log(z_total_hat_);
        if (std::isfinite(lzh + static_cast<double>(rc_o_) * log_scale_)) {
            log_z_total_hat_ = lzh;
            dfa_ = &dfa;
            prepared_ = true;
            return true;
        }
    }
    root_cache_ = nullptr;
    z_std_chii_hat_ = 0.0;
    z_koku_hat_ = 0.0;
    z_total_hat_ = 0.0;
    return false;
}

inline bool MarkedGenbutsuWorkspace::has_valid_hand() const noexcept {
    return prepared_ && z_total_hat_ > 0.0;
}
}  // namespace hydra3::v8_joint_dfa
