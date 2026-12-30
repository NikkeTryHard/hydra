#pragma once

namespace hydra3::v8_joint_dfa {
inline bool MarkedWaitPartitionWorkspace::run_base_tropical_max_dp(
    const MarkedGenbutsuAutomaton& aut,
    u8 out_usable_cap[kTileFaces],
    double& out_max_log_w
) noexcept {
    double log_w[kTileFaces][5];
    for (int t = 0; t < kTileFaces; ++t) {
        log_w[t][0] = 0.0;
        const u8 a = avail_clamped_[t];
        for (int c = 1; c <= 4; ++c) {
            if (c <= static_cast<int>(orig_cap_[t])) {
                log_w[t][c] = static_cast<double>(c) * lb_[t] +
                    (include_copy_mult_ ? hydra3::v8_dfa::detail::kLogBinom[a][c] : 0.0);
            } else {
                log_w[t][c] = detail_v8_mwd::kNegInf;
            }
        }
    }

    for (int m = 0; m < 3; ++m) {
        const u16 gm = detail_v8_mwd::group_mask(genbutsu_mask_, m);
        aut.suit()
            .forward_tropical_max(orig_cap_ + m * 9, log_w + m * 9, gm, rc_o_, suit_f_base_ptr(m));
    }
    const u16 hgm = detail_v8_mwd::group_mask(genbutsu_mask_, 3);
    aut.honor().forward_tropical_max(orig_cap_ + 27, log_w + 27, hgm, rc_o_, hon_f_base_);

    const int cmode = allow_chii_ ? 1 : 0;
    double gdp[5][kMarkedNumLiveAgg][kMaxConcealed + 1];
    for (int g = 0; g < 5; ++g) {
        for (u8 agg = 0U; agg < kMarkedNumLiveAgg; ++agg) {
            for (int t = 0; t <= rc_o_; ++t) {
                gdp[g][agg][t] = detail_v8_mwd::kNegInf;
            }
        }
    }
    gdp[0][allow_chii_ ? 0U : 3U][0] = 0.0;

    bool grp_possible = true;
    for (int g = 0; g < 4; ++g) {
        const double* const z_g = (g < 3) ? (suit_f_base_ptr(g) + aut.suit().layer_off[kSuitRanks])
                                          : (hon_f_base_ + aut.honor().layer_off[kHonorFaces]);
        const hydra3::v8_dfa::TermInfo* const terms =
            (g < 3) ? aut.suit().terms : aut.honor().terms;
        const u16 q_end = (g < 3) ? aut.suit().layer_tot_end[kSuitRanks][rc_o_]
                                  : aut.honor().layer_tot_end[kHonorFaces][rc_o_];

        u8 active_q[kMarkedSuitTermCap] = {};
        u16 n_active = 0U;
        for (u16 q = 0U; q < q_end; ++q) {
            if (z_g[q] > detail_v8_mwd::kNegInf) {
                active_q[n_active++] = static_cast<u8>(q);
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
                const double base = gdp[g][agg][t];
                if (base == detail_v8_mwd::kNegInf) {
                    continue;
                }
                for (u16 ai = 0U; ai < n_active; ++ai) {
                    const u8 q = active_q[ai];
                    const hydra3::v8_dfa::TermInfo ti = terms[q];
                    const int nt = t + static_cast<int>(ti.tot);
                    if (nt > rc_o_) {
                        break;
                    }
                    const u8 nagg = aut.fwd_agg(cmode, agg, ti.std_cls, ti.chii_cls);
                    if (nagg != kMarkedAggBothDead) {
                        const double cand = base + z_g[q];
                        if (cand > gdp[g + 1][nagg][nt]) {
                            gdp[g + 1][nagg][nt] = cand;
                        }
                    }
                }
            }
        }
    }

    double max_sc = detail_v8_mwd::kNegInf;
    if (grp_possible) {
        for (u8 agg = 0U; agg < kMarkedNumLiveAgg; ++agg) {
            if (hydra3::v8_joint_dfa::detail::is_marked_agg_accepting(agg, allow_chii_) &&
                gdp[4][agg][rc_o_] > max_sc) {
                max_sc = gdp[4][agg][rc_o_];
            }
        }
    }

    double max_koku = detail_v8_mwd::kNegInf;
    bool koku_m_live[13] = {};
    bool koku_13_live = false;
    if (allow_koku_) {
        int zero_cnt = 0;
        int missing = -1;
        for (int i = 0; i < 13; ++i) {
            if (orig_cap_[hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)]] == 0U) {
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
                    if (orig_cap_[pf] >= 2U) {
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

    out_max_log_w = (max_sc > max_koku) ? max_sc : max_koku;
    if (!std::isfinite(out_max_log_w)) {
        return false;
    }

    std::memset(out_usable_cap, 0, kTileFaces);
    if (max_sc > detail_v8_mwd::kNegInf) {
        bool grp_live[5][kMarkedNumLiveAgg][kMaxConcealed + 1] = {};
        for (u8 agg = 0U; agg < kMarkedNumLiveAgg; ++agg) {
            if (hydra3::v8_joint_dfa::detail::is_marked_agg_accepting(agg, allow_chii_) &&
                gdp[4][agg][rc_o_] > detail_v8_mwd::kNegInf) {
                grp_live[4][agg][rc_o_] = true;
            }
        }
        bool term_live[4][kMarkedSuitTermCap] = {};
        for (int g = 3; g >= 0; --g) {
            const double* const z_g = (g < 3)
                ? (suit_f_base_ptr(g) + aut.suit().layer_off[kSuitRanks])
                : (hon_f_base_ + aut.honor().layer_off[kHonorFaces]);
            const hydra3::v8_dfa::TermInfo* const terms =
                (g < 3) ? aut.suit().terms : aut.honor().terms;
            const u16 q_end = (g < 3) ? aut.suit().layer_tot_end[kSuitRanks][rc_o_]
                                      : aut.honor().layer_tot_end[kHonorFaces][rc_o_];
            for (u8 cur_agg = 0U; cur_agg < kMarkedNumLiveAgg; ++cur_agg) {
                if (!allow_chii_ && (cur_agg % 4U) != 3U) {
                    continue;
                }
                for (int cur_t = 0; cur_t <= rc_o_; ++cur_t) {
                    if (!grp_live[g + 1][cur_agg][cur_t]) {
                        continue;
                    }
                    for (u16 q = 0U; q < q_end; ++q) {
                        if (z_g[q] == detail_v8_mwd::kNegInf) {
                            continue;
                        }
                        const hydra3::v8_dfa::TermInfo ti = terms[q];
                        const int prev_t = cur_t - static_cast<int>(ti.tot);
                        if (prev_t < 0) {
                            break;
                        }
                        u64 mask = aut.rev_agg_mask(cmode, cur_agg, ti.std_cls, ti.chii_cls);
                        while (mask != 0ULL) {
                            const unsigned pa = static_cast<unsigned>(std::countr_zero(mask));
                            mask &= (mask - 1ULL);
                            if (gdp[g][pa][prev_t] > detail_v8_mwd::kNegInf) {
                                grp_live[g][pa][prev_t] = true;
                                term_live[g][q] = true;
                            }
                        }
                    }
                }
            }
        }
        for (int m = 0; m < 3; ++m) {
            const u16 gm = detail_v8_mwd::group_mask(genbutsu_mask_, m);
            aut.suit().backward_usable_caps(
                orig_cap_ + m * 9,
                suit_f_base_ptr(m),
                term_live[m],
                gm,
                rc_o_,
                out_usable_cap + m * 9
            );
        }
        aut.honor().backward_usable_caps(
            orig_cap_ + 27,
            hon_f_base_,
            term_live[3],
            hgm,
            rc_o_,
            out_usable_cap + 27
        );
    }

    if (max_koku > detail_v8_mwd::kNegInf) {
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
                const u8 c_need = (orig_cap_[f] >= 2U) ? 2U : 1U;
                if (c_need > out_usable_cap[f]) {
                    out_usable_cap[f] = c_need;
                }
            }
        }
    }
    return true;
}

inline bool MarkedWaitPartitionWorkspace::prepare_base_impl(
    const MarkedGenbutsuAutomaton& aut,
    int rc_o,
    const u8 avail34[kTileFaces],
    const std::array<double, kTileFaces>& theta,
    u64 genbutsu_mask,
    bool allow_chii,
    bool allow_koku,
    bool include_copy_mult,
    bool save_group_dp
) {
    if (avail34 == nullptr || !hydra3::v8_dfa::detail::is_valid_rc_o(rc_o)) {
        return false;
    }
    if (!hydra3::v8_joint_dfa::detail::is_valid_theta_array(theta)) {
        return false;
    }
    rc_o_ = rc_o;
    allow_chii_ = (rc_o == 13) && allow_chii;
    allow_koku_ = (rc_o == 13) && allow_koku;
    include_copy_mult_ = include_copy_mult;
    genbutsu_mask_ = genbutsu_mask & detail_v8_mwd::kMask34;

    if (suit_f_base_.size() < static_cast<std::size_t>(3U * kMarkedSuitStateCap)) {
        suit_f_base_.resize(static_cast<std::size_t>(3U * kMarkedSuitStateCap), 0.0);
    }
    if (save_group_dp && group_dp_base_.size() < 5U * kGroupDpBaseStride) {
        group_dp_base_.resize(5U * kGroupDpBaseStride, 0.0);
    }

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

    same_lb_ = (min_lb_ == max_lb);
    if (same_lb_) {
        log_scale_base_ = max_lb;
    } else {
        const double half_span = 0.5 * (max_lb - min_lb_);
        log_scale_base_ = max_lb - ((half_span < 48.0) ? half_span : 48.0);
    }

    bool weights_ok =
        build_scaled_weights(orig_cap_, log_scale_base_, same_lb_, eff_cap_base_, b_pow_base_);
    if (weights_ok) {
        run_base_forward_all(aut, save_group_dp);
    }

    const bool provably_empty = weights_ok && (z_base_total_hat_ == 0.0) &&
        (same_lb_ || (min_lb_ - log_scale_base_ >= -20.0));
    const bool needs_tropical = !provably_empty &&
        (!weights_ok || !std::isfinite(z_base_total_hat_) || z_base_total_hat_ < 1.0e-100 ||
         z_base_total_hat_ > 1.0e+100);
    if (needs_tropical) {
        u8 usable_cap[kTileFaces] = {};
        double max_valid_log_w = detail_v8_mwd::kNegInf;
        if (!run_base_tropical_max_dp(aut, usable_cap, max_valid_log_w)) {
            return false;
        }
        log_scale_base_ = max_valid_log_w / static_cast<double>(rc_o_);
        if (!build_scaled_weights(usable_cap, log_scale_base_, false, eff_cap_base_, b_pow_base_)) {
            return false;
        }
        run_base_forward_all(aut, save_group_dp);
    }

    if (z_base_total_hat_ > 0.0 && std::isfinite(z_base_total_hat_)) {
        const double lzh = std::log(z_base_total_hat_);
        const double lz = lzh + static_cast<double>(rc_o_) * log_scale_base_;
        if (std::isfinite(lz)) {
            log_z_base_ = lz;
            base_prepared_ = true;
            return true;
        }
    }
    return false;
}

inline void MarkedWaitPartitionWorkspace::run_single_group_terms(
    const MarkedGenbutsuAutomaton& aut,
    int grp_id,
    u64 mask34,
    double out_terms[kMarkedSuitTermCap]
) {
    if (grp_id < 3) {
        if (tmp_suit_f_.size() < kMarkedSuitStateCap) {
            tmp_suit_f_.resize(kMarkedSuitStateCap, 0.0);
        }
        const u16 gm = detail_v8_mwd::group_mask(mask34, grp_id);
        aut.suit().forward_dp(
            eff_cap_base_ + grp_id * 9,
            b_pow_base_ + grp_id * 9,
            gm,
            rc_o_,
            tmp_suit_f_.data()
        );
        const u16 off = aut.suit().layer_off[kSuitRanks];
        const u16 cnt = aut.suit().layer_tot_end[kSuitRanks][rc_o_];
        std::memcpy(
            out_terms,
            tmp_suit_f_.data() + off,
            static_cast<std::size_t>(cnt) * sizeof(double)
        );
    } else {
        double tmp_hon[kMarkedHonorStateCap] = {};
        const u16 hgm = detail_v8_mwd::group_mask(mask34, 3);
        aut.honor().forward_dp(eff_cap_base_ + 27, b_pow_base_ + 27, hgm, rc_o_, tmp_hon);
        const u16 off = aut.honor().layer_off[kHonorFaces];
        const u16 cnt = aut.honor().layer_tot_end[kHonorFaces][rc_o_];
        std::memcpy(out_terms, tmp_hon + off, static_cast<std::size_t>(cnt) * sizeof(double));
    }
}

inline void MarkedWaitPartitionWorkspace::run_pair_dag_forward_scalar(int pos) {
    const auto& dag = active_dag(pos);
    auto& fw = target_fwd_w_[static_cast<std::size_t>(pos)];
    fw.assign(dag.num_states(), 0.0);
    fw[0] = 1.0;

    const int f_off = detail_v8_mwd::group_face_offset(dag.group_id);
    for (int r = 0; r < dag.n_layers; ++r) {
        const int face = f_off + r;
        const int cap = static_cast<int>(eff_cap_forced_[face]);
        const double* const wp = b_pow_forced_[face];
        const u32 u_beg = dag.layer_off[static_cast<std::size_t>(r)];
        const u32 u_end = dag.layer_off[static_cast<std::size_t>(r + 1)];
        for (u32 ui = u_beg; ui < u_end; ++ui) {
            const double fu = fw[ui];
            if (fu == 0.0) {
                continue;
            }
            const auto& row = dag.fwd[ui];
            for (int c = 0; c <= cap; ++c) {
                const u32 ni = row[static_cast<std::size_t>(c)];
                if (ni != detail_v8_mwd::kInvalidPair) {
                    fw[ni] += fu * wp[c];
                }
            }
        }
    }
}
}  // namespace hydra3::v8_joint_dfa
