#pragma once

namespace hydra3::v8_joint_dfa {
inline void MarkedDoraWorkspace::reset_state() noexcept {
    prepared_ = false;
    has_forced_hv_ = false;
    forced_rescaled_ = false;
    rc_o_ = 0;
    allow_chii_ = false;
    allow_koku_ = false;
    include_copy_mult_ = true;
    same_lb_ = false;
    genbutsu_mask_ = 0ULL;
    req_eff_mask_ = 0ULL;
    gp_mask_ = 0ULL;
    d_meld_ = 0U;
    d_init_ = 0;
    eff_red_mask3_ = 0U;
    delta_red_ = 0.0;
    min_lb_ = detail_v8_mwd::kPosInf;
    log_scale_base_ = 0.0;
    log_scale_forced_ = 0.0;
    std::memset(z_base_d_hat_, 0, sizeof(z_base_d_hat_));
    z_base_total_hat_ = 0.0;
    log_z_base_total_ = detail_v8_mwd::kNegInf;
    z_sc_forced_hv_hat_ = 0.0;
    z_koku_forced_hv_hat_ = 0.0;
    z_forced_hv_hat_ = 0.0;
    log_z_forced_hv_hat_ = detail_v8_mwd::kNegInf;
    log_z_forced_hv_ = detail_v8_mwd::kNegInf;
    prob_forced_hv_ = 0.0;
    n_target_ = 0;
    n_nontarget_suits_ = 0;
    suit_slot_.fill(-1);
    fast_dfa_ = nullptr;
    external_dags_ = nullptr;
    nontarget_uses_fast_.fill(false);
    weights_ok_base_ = false;
    theta_.fill(0.0);
}

inline detail_v8_mwd::DoraVec* MarkedDoraWorkspace::nontarget_f_dora_ptr(int g) noexcept {
    if (g < 3) {
        const int slot = suit_slot_[static_cast<std::size_t>(g)];
        assert(slot >= 0);
        return suit_f_dora_buf_.data() + static_cast<std::size_t>(slot) * kMarkedSuitStateCap;
    }
    return hon_f_dora_buf_.data();
}

inline const detail_v8_mwd::DoraVec* MarkedDoraWorkspace::nontarget_f_dora_ptr(
    int g
) const noexcept {
    if (g < 3) {
        const int slot = suit_slot_[static_cast<std::size_t>(g)];
        assert(slot >= 0);
        return suit_f_dora_buf_.data() + static_cast<std::size_t>(slot) * kMarkedSuitStateCap;
    }
    return hon_f_dora_buf_.data();
}

inline detail_v8_mwd::DoraVec& MarkedDoraWorkspace::d_grp_dora_at(
    int pos,
    int idx,
    int t
) noexcept {
    return d_grp_dora_
        [static_cast<std::size_t>(pos) * kDGrpPosStride +
         static_cast<std::size_t>(idx) * static_cast<std::size_t>(kMaxConcealed + 1) +
         static_cast<std::size_t>(t)];
}

inline const detail_v8_mwd::DoraVec& MarkedDoraWorkspace::d_grp_dora_at(
    int pos,
    int idx,
    int t
) const noexcept {
    return d_grp_dora_
        [static_cast<std::size_t>(pos) * kDGrpPosStride +
         static_cast<std::size_t>(idx) * static_cast<std::size_t>(kMaxConcealed + 1) +
         static_cast<std::size_t>(t)];
}

inline bool MarkedDoraWorkspace::build_dora_weights(
    const u8 cap_in[kTileFaces],
    double log_scale,
    bool same_lb
) noexcept {
    const double exp_dred =
        std::isfinite(delta_red_) ? ((delta_red_ == 0.0) ? 1.0 : std::exp(delta_red_)) : 0.0;
    const bool exp_dred_ok = std::isfinite(exp_dred);

    for (int t = 0; t < kTileFaces; ++t) {
        w0_[t][0] = 1.0;
        w1_[t][0] = 0.0;
        d0_[t][0] = 0U;
        d1_[t][0] = 0U;
        for (int c = 1; c <= 4; ++c) {
            w0_[t][c] = 0.0;
            w1_[t][c] = 0.0;
            d0_[t][c] = 0U;
            d1_[t][c] = 0U;
        }
        const u8 cap = cap_in[t];
        if (cap == 0U) {
            eff_cap_[t] = 0U;
            continue;
        }

        const int rsuit = detail_v8_mwd::red_suit_of_face(t);
        const bool unseen_red =
            (rsuit >= 0) && (((eff_red_mask3_ >> static_cast<unsigned>(rsuit)) & 1U) != 0U);
        const double lbh = same_lb ? 0.0 : (lb_[t] - log_scale);
        const double bh = same_lb ? 1.0 : std::exp(lbh);
        if (!std::isfinite(bh)) {
            return false;
        }
        const u8 a = avail_clamped_[t];
        const int dm = static_cast<int>(dora_mult34_[t]);

        if (!unseen_red) {
            if (bh <= 0.0) {
                eff_cap_[t] = 0U;
                continue;
            }
            double p = bh;
            u8 max_c = 0U;
            for (u8 c = 1U; c <= cap; ++c) {
                const double mult = include_copy_mult_ ? hydra3::v8_dfa::detail::kBinom[a][c] : 1.0;
                const double w = p * mult;
                if (!std::isfinite(w)) {
                    return false;
                }
                d0_[t][c] = static_cast<u8>(std::min(3, dm * static_cast<int>(c)));
                if (w > 0.0) {
                    w0_[t][c] = w;
                    max_c = c;
                } else {
                    break;
                }
                if (c < cap) {
                    p *= bh;
                }
            }
            eff_cap_[t] = max_c;
        } else {
            const int r_t = static_cast<int>(a);
            const double inv_r = 1.0 / static_cast<double>(r_t);
            double p = bh;
            u8 max_c = 0U;
            for (u8 c = 1U; c <= cap; ++c) {
                const int ci = static_cast<int>(c);
                d0_[t][c] = static_cast<u8>(std::min(3, dm * ci));
                d1_[t][c] = static_cast<u8>(std::min(3, dm * ci + 1));

                const double mult = include_copy_mult_ ? hydra3::v8_dfa::detail::kBinom[a][c] : 1.0;
                const double w_base = p * mult;
                if (!std::isfinite(w_base)) {
                    return false;
                }
                if (ci < r_t) {
                    w0_[t][c] = w_base * (static_cast<double>(r_t - ci) * inv_r);
                } else {
                    w0_[t][c] = 0.0;
                }

                if (delta_red_ == 0.0) {
                    w1_[t][c] = w_base * (static_cast<double>(ci) * inv_r);
                } else if (std::isfinite(delta_red_)) {
                    if (exp_dred_ok && w_base > 0.0 && exp_dred > 0.0) {
                        const double wt1 = w_base * (static_cast<double>(ci) * inv_r) * exp_dred;
                        if (!std::isfinite(wt1)) {
                            return false;
                        }
                        w1_[t][c] = wt1;
                    } else {
                        const double lw1 = static_cast<double>(ci) * lbh +
                            (include_copy_mult_ ? hydra3::v8_dfa::detail::kLogBinom[a][c] : 0.0) +
                            std::log(static_cast<double>(ci) * inv_r) + delta_red_;
                        if (lw1 > 700.0) {
                            return false;
                        }
                        w1_[t][c] = (lw1 < -745.0) ? 0.0 : std::exp(lw1);
                        if (!std::isfinite(w1_[t][c])) {
                            return false;
                        }
                    }
                } else {
                    w1_[t][c] = 0.0;
                }

                if (w0_[t][c] > 0.0 || w1_[t][c] > 0.0) {
                    max_c = c;
                }
                if (c < cap) {
                    p *= bh;
                }
            }
            eff_cap_[t] = max_c;
        }
    }
    return true;
}

inline void MarkedDoraWorkspace::run_pair_dag_forward_dora(int pos) {
    const auto& dag = active_dag(pos);
    const int f_off = detail_v8_mwd::group_face_offset(dag.group_id);
    const u32 n_states = dag.num_states();
    auto& fw = target_fwd_dora_[static_cast<std::size_t>(pos)];
    if (fw.size() < n_states) {
        fw.resize(n_states);
    }
    std::fill_n(
        fw.data(),
        static_cast<std::size_t>(n_states),
        detail_v8_mwd::DoraVec{{0.0, 0.0, 0.0, 0.0}}
    );
    fw[0] = detail_v8_mwd::DoraVec{{1.0, 0.0, 0.0, 0.0}};

    for (int r = 0; r < dag.n_layers; ++r) {
        const int face = f_off + r;
        const int cap = static_cast<int>(eff_cap_[face]);
        const double* const w0_r = w0_[face];
        const double* const w1_r = w1_[face];
        const u8* const d0_r = d0_[face];
        const u8* const d1_r = d1_[face];
        const bool has_w1 = (w1_r[1] > 0.0 || w1_r[2] > 0.0 || w1_r[3] > 0.0 || w1_r[4] > 0.0);
        const u32 u_beg = dag.layer_off[static_cast<std::size_t>(r)];
        const u32 u_end = dag.layer_off[static_cast<std::size_t>(r + 1)];

        for (u32 ui = u_beg; ui < u_end; ++ui) {
            const auto& fu = fw[ui];
            const double fu0 = fu[0];
            const double fu1 = fu[1];
            const double fu2 = fu[2];
            const double fu3 = fu[3];
            if (fu0 == 0.0 && fu1 == 0.0 && fu2 == 0.0 && fu3 == 0.0) {
                continue;
            }
            const double s23 = fu2 + fu3;
            const double s123 = fu1 + s23;
            const double s0123 = fu0 + s123;
            alignas(32) const double sh[4][4] = {
                {fu0, fu1, fu2, fu3},
                {0.0, fu0, fu1, s23},
                {0.0, 0.0, fu0, s123},
                {0.0, 0.0, 0.0, s0123},
            };
            const auto& row = dag.fwd[ui];
            for (int c = 0; c <= cap; ++c) {
                const u32 ni = row[static_cast<std::size_t>(c)];
                if (ni == detail_v8_mwd::kInvalidPair) {
                    continue;
                }
                double* const dst = fw[ni].data();
                const double wt0 = w0_r[c];
                if (wt0 > 0.0) {
                    assert(std::isfinite(wt0));
                    const double* const sv = sh[d0_r[c]];
                    for (int d = 0; d < detail_v8_mwd::kNumDoraStates; ++d) {
                        dst[d] += sv[d] * wt0;
                    }
                }
                if (has_w1) {
                    const double wt1 = w1_r[c];
                    if (wt1 > 0.0) {
                        assert(std::isfinite(wt1));
                        const double* const sv = sh[d1_r[c]];
                        for (int d = 0; d < detail_v8_mwd::kNumDoraStates; ++d) {
                            dst[d] += sv[d] * wt1;
                        }
                    }
                }
            }
        }
    }
}

inline void MarkedDoraWorkspace::run_dora_forward_all(
    const MarkedGenbutsuAutomaton& aut,
    bool compute_base_buckets
) {
    if (hon_f_dora_buf_.size() < kMarkedHonorStateCap) {
        hon_f_dora_buf_.resize(kMarkedHonorStateCap);
    }

    for (int pos = n_target_; pos < 4; ++pos) {
        const int g = perm_[pos];
        const int f_off = detail_v8_mwd::group_face_offset(g);
        if (nontarget_uses_fast_[static_cast<std::size_t>(g)]) {
            if (g < 3) {
                detail_v8_mwd::forward_dora_fast_table(
                    fast_dfa_->suit(),
                    eff_cap_ + f_off,
                    w0_ + f_off,
                    w1_ + f_off,
                    d0_ + f_off,
                    d1_ + f_off,
                    rc_o_,
                    nontarget_f_dora_ptr(g)
                );
            } else {
                detail_v8_mwd::forward_dora_fast_table(
                    fast_dfa_->honor(),
                    eff_cap_ + f_off,
                    w0_ + f_off,
                    w1_ + f_off,
                    d0_ + f_off,
                    d1_ + f_off,
                    rc_o_,
                    hon_f_dora_buf_.data()
                );
            }
        } else {
            const u16 gm = detail_v8_mwd::group_mask(genbutsu_mask_, g);
            if (g < 3) {
                detail_v8_mwd::forward_dora_table(
                    aut.suit(),
                    eff_cap_ + f_off,
                    w0_ + f_off,
                    w1_ + f_off,
                    d0_ + f_off,
                    d1_ + f_off,
                    gm,
                    rc_o_,
                    nontarget_f_dora_ptr(g)
                );
            } else {
                detail_v8_mwd::forward_dora_table(
                    aut.honor(),
                    eff_cap_ + f_off,
                    w0_ + f_off,
                    w1_ + f_off,
                    d0_ + f_off,
                    d1_ + f_off,
                    gm,
                    rc_o_,
                    hon_f_dora_buf_.data()
                );
            }
        }
    }

    for (int pos = 0; pos < n_target_; ++pos) {
        const int g = perm_[pos];
        const int f_off = detail_v8_mwd::group_face_offset(g);
        if (external_dags_ == nullptr) {
            target_dags_[static_cast<std::size_t>(pos)].build(
                aut,
                g,
                eff_cap_ + f_off,
                detail_v8_mwd::group_mask(genbutsu_mask_, g),
                detail_v8_mwd::group_mask(gp_mask_, g),
                rc_o_,
                pair_map_
            );
        }
        run_pair_dag_forward_dora(pos);
    }

    if (!compute_base_buckets) {
        return;
    }

    detail_v8_mwd::DoraVec z_term_base[4][kMarkedSuitTermCap] = {};
    bool grp_base_is_fast[4] = {};
    for (int pos = n_target_; pos < 4; ++pos) {
        const int g = perm_[pos];
        grp_base_is_fast[g] = nontarget_uses_fast_[static_cast<std::size_t>(g)];
        const auto* const f_grp = nontarget_f_dora_ptr(g);
        const u16 off = nontarget_term_off(aut, g);
        const u16 q_end = nontarget_term_end(aut, g, rc_o_);
        for (u16 q = 0U; q < q_end; ++q) {
            z_term_base[g][q] = f_grp[off + q];
        }
    }
    for (int pos = 0; pos < n_target_; ++pos) {
        const int g = perm_[pos];
        const auto& dag = active_dag(pos);
        const u32 t_beg = dag.term_begin();
        const u32 n_t = dag.num_terms();
        const auto* const zp = target_fwd_dora_[static_cast<std::size_t>(pos)].data() + t_beg;
        for (u32 li = 0U; li < n_t; ++li) {
            const u16 q_g = static_cast<u16>(dag.state_pairs[t_beg + li] >> 16U);
            for (int d = 0; d < detail_v8_mwd::kNumDoraStates; ++d) {
                z_term_base[g][q_g][static_cast<std::size_t>(d)] +=
                    zp[li][static_cast<std::size_t>(d)];
            }
        }
    }

    detail_v8_mwd::DoraVec dp[2][kMarkedNumLiveAgg][kMaxConcealed + 1] = {};
    const int cmode = allow_chii_ ? 1 : 0;
    dp[0][allow_chii_ ? 0U : 3U][0][static_cast<std::size_t>(d_init_)] = 1.0;

    bool sc_ok = true;
    for (int g = 0; g < 4; ++g) {
        const auto cur = static_cast<std::size_t>(g & 1);
        const auto nxt = static_cast<std::size_t>((g + 1) & 1);
        std::memset(dp[nxt], 0, sizeof(dp[nxt]));
        const bool is_fast = grp_base_is_fast[g];
        const hydra3::v8_dfa::TermInfo* const terms = is_fast
            ? ((g < 3) ? fast_dfa_->suit().terms : fast_dfa_->honor().terms)
            : ((g < 3) ? aut.suit().terms : aut.honor().terms);
        const u16 q_end = is_fast ? ((g < 3) ? fast_dfa_->suit().layer_tot_end[kSuitRanks][rc_o_]
                                             : fast_dfa_->honor().layer_tot_end[kHonorFaces][rc_o_])
                                  : ((g < 3) ? aut.suit().layer_tot_end[kSuitRanks][rc_o_]
                                             : aut.honor().layer_tot_end[kHonorFaces][rc_o_]);

        u8 active_q[kMarkedSuitTermCap] = {};
        u8 active_scls[kMarkedSuitTermCap] = {};
        u8 active_ccls[kMarkedSuitTermCap] = {};
        u8 active_tot[kMarkedSuitTermCap] = {};
        u16 n_active = 0U;
        for (u16 q = 0U; q < q_end; ++q) {
            const auto& zq = z_term_base[g][q];
            if (zq[0] > 0.0 || zq[1] > 0.0 || zq[2] > 0.0 || zq[3] > 0.0) {
                const hydra3::v8_dfa::TermInfo ti = terms[q];
                active_q[n_active] = static_cast<u8>(q);
                active_scls[n_active] = is_fast
                    ? hydra3::v8_joint_dfa::detail::kFastToMarkedStdCls[ti.std_cls]
                    : ti.std_cls;
                active_ccls[n_active] = is_fast
                    ? hydra3::v8_joint_dfa::detail::kFastToMarkedChiiCls[ti.chii_cls]
                    : ti.chii_cls;
                active_tot[n_active] = ti.tot;
                ++n_active;
            }
        }
        if (n_active == 0U) {
            sc_ok = false;
            break;
        }
        for (u8 agg = 0U; agg < kMarkedNumLiveAgg; ++agg) {
            if (!allow_chii_ && (agg % 4U) != 3U) {
                continue;
            }
            for (int t = 0; t <= rc_o_; ++t) {
                const auto& a = dp[cur][agg][t];
                if (a[0] == 0.0 && a[1] == 0.0 && a[2] == 0.0 && a[3] == 0.0) {
                    continue;
                }
                for (u16 ai = 0U; ai < n_active; ++ai) {
                    const int nt = t + static_cast<int>(active_tot[ai]);
                    if (nt > rc_o_) {
                        break;
                    }
                    const u8 nagg = aut.fwd_agg(cmode, agg, active_scls[ai], active_ccls[ai]);
                    if (nagg == kMarkedAggBothDead) {
                        continue;
                    }
                    const auto& b = z_term_base[g][active_q[ai]];
                    auto& dst = dp[nxt][nagg][nt];
                    dst[0] += a[0] * b[0];
                    dst[1] += a[0] * b[1] + a[1] * b[0];
                    dst[2] += a[0] * b[2] + a[1] * b[1] + a[2] * b[0];
                    dst[3] += a[0] * b[3] + a[1] * (b[2] + b[3]) + a[2] * (b[1] + b[2] + b[3]) +
                        a[3] * (b[0] + b[1] + b[2] + b[3]);
                }
            }
        }
    }

    std::memset(z_base_d_hat_, 0, sizeof(z_base_d_hat_));
    if (sc_ok) {
        for (u8 agg = 0U; agg < kMarkedNumLiveAgg; ++agg) {
            if (hydra3::v8_joint_dfa::detail::is_marked_agg_accepting(agg, allow_chii_)) {
                for (int d = 0; d < detail_v8_mwd::kNumDoraStates; ++d) {
                    z_base_d_hat_[d] += dp[0][agg][rc_o_][static_cast<std::size_t>(d)];
                }
            }
        }
    }

    if (allow_koku_) {
        double koku_w[kKokushiShapes];
        const double z_kk =
            detail_v8_mwd::compute_kokushi_weights_base(eff_cap_, w0_, genbutsu_mask_, koku_w);
        if (z_kk > 0.0) {
            int sum_all_dm = 0;
            int dm_o[13];
            for (int i = 0; i < 13; ++i) {
                dm_o[i] = static_cast<int>(
                    dora_mult34_[hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)]]
                );
                sum_all_dm += dm_o[i];
            }
            if (koku_w[0] > 0.0) {
                const int ds = std::min(3, static_cast<int>(d_meld_) + sum_all_dm);
                z_base_d_hat_[ds] += koku_w[0];
            }
            for (int m = 0; m < 13; ++m) {
                for (int p_slot = 0; p_slot < 12; ++p_slot) {
                    const double w = koku_w[1 + m * 12 + p_slot];
                    if (w == 0.0) {
                        continue;
                    }
                    const int p = (p_slot < m) ? p_slot : (p_slot + 1);
                    const int ds =
                        std::min(3, static_cast<int>(d_meld_) + sum_all_dm - dm_o[m] + dm_o[p]);
                    z_base_d_hat_[ds] += w;
                }
            }
        }
    }

    z_base_total_hat_ = z_base_d_hat_[0] + z_base_d_hat_[1] + z_base_d_hat_[2] + z_base_d_hat_[3];
}
}  // namespace hydra3::v8_joint_dfa
