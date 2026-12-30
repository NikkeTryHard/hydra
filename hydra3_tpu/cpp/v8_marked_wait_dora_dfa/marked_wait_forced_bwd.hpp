#pragma once

namespace hydra3::v8_joint_dfa {
inline void MarkedWaitPartitionWorkspace::run_forced_bwd_from_forward(
    const MarkedGenbutsuAutomaton& aut,
    bool rescaled
) {
    u32 max_dag_states = 0U;
    u32 max_terms = 0U;
    u32 max_in_deg = 0U;
    for (int pos = 0; pos < n_target_; ++pos) {
        const auto& dag = active_dag(pos);
        if (dag.num_states() > max_dag_states) {
            max_dag_states = dag.num_states();
        }
        if (dag.num_terms() > max_terms) {
            max_terms = dag.num_terms();
        }
        if (dag.max_rev_in_deg > max_in_deg) {
            max_in_deg = dag.max_rev_in_deg;
        }
    }
    if (!prepared_for_mis_ && scratch_bwd_.size() < max_dag_states) {
        scratch_bwd_.resize(max_dag_states, 0.0);
    }
    if (rev_term_ti_.size() < max_terms) {
        rev_term_ti_.resize(max_terms, 0U);
        rev_term_nidx_.resize(max_terms, 0U);
        rev_term_tot_.resize(max_terms, 0U);
        rev_term_w_.resize(max_terms, 0.0);
    }
    if (rev_edge_w_.size() < max_in_deg) {
        rev_edge_w_.resize(max_in_deg, 0.0);
        rev_edge_pe_.resize(max_in_deg, 0U);
    }

    if (d_grp_.size() < 5U * kDGrpPosStride) {
        d_grp_.resize(5U * kDGrpPosStride, 0.0);
    }
    std::fill(d_grp_.begin(), d_grp_.end(), 0.0);

    for (int idx = 0; idx < detail_v8_mwd::kNumAggFlip; ++idx) {
        const u8 ag = detail_v8_mwd::kAggFlip.agg_g[static_cast<std::size_t>(idx)];
        const u8 agp = detail_v8_mwd::kAggFlip.agg_gp[static_cast<std::size_t>(idx)];
        if (hydra3::v8_joint_dfa::detail::is_marked_agg_accepting(ag, allow_chii_) &&
            !hydra3::v8_joint_dfa::detail::is_marked_agg_accepting(agp, allow_chii_)) {
            d_grp_at(4, idx, rc_o_) = 1.0;
        }
    }

    const int cmode = allow_chii_ ? 1 : 0;
    const u8 init_agg = allow_chii_ ? 0U : 3U;
    const u8 init_idx = detail_v8_mwd::kAggFlip.to_idx[init_agg][0];

    for (int pos = 3; pos >= 0; --pos) {
        const int g = perm_[pos];
        const hydra3::v8_dfa::TermInfo* const terms =
            (g < 3) ? aut.suit().terms : aut.honor().terms;
        const int idx_beg = (pos == 0) ? static_cast<int>(init_idx) : 0;
        const int idx_end =
            (pos == 0) ? (static_cast<int>(init_idx) + 1) : detail_v8_mwd::kNumAggFlip;

        if (pos >= n_target_) {
            const bool is_fast = nontarget_uses_fast_[static_cast<std::size_t>(g)];
            const double* const f_grp = forced_nontarget_f_ptr(g);
            const double* const z_g = f_grp + nontarget_term_off(aut, g);
            const hydra3::v8_dfa::TermInfo* const nt_terms = nontarget_terms(aut, g);
            const u16 q_end = nontarget_term_end(aut, g, rc_o_);

            u8 active_scls[kMarkedSuitTermCap] = {};
            u8 active_ccls[kMarkedSuitTermCap] = {};
            u8 active_tot[kMarkedSuitTermCap] = {};
            double active_z[kMarkedSuitTermCap] = {};
            u16 n_active = 0U;
            for (u16 q = 0U; q < q_end; ++q) {
                if (z_g[q] > 0.0) {
                    const hydra3::v8_dfa::TermInfo ti = nt_terms[q];
                    active_scls[n_active] = is_fast
                        ? hydra3::v8_joint_dfa::detail::kFastToMarkedStdCls[ti.std_cls]
                        : ti.std_cls;
                    active_ccls[n_active] = is_fast
                        ? hydra3::v8_joint_dfa::detail::kFastToMarkedChiiCls[ti.chii_cls]
                        : ti.chii_cls;
                    active_tot[n_active] = ti.tot;
                    active_z[n_active] = z_g[q];
                    ++n_active;
                }
            }
            if (n_active == 0U) {
                continue;
            }
            for (int idx = idx_beg; idx < idx_end; ++idx) {
                if (detail_v8_mwd::kAggFlip.flipped[static_cast<std::size_t>(idx)] == 0U) {
                    continue;
                }
                const u8 agg_g = detail_v8_mwd::kAggFlip.agg_g[static_cast<std::size_t>(idx)];
                if (!allow_chii_ && (agg_g % 4U) != 3U) {
                    continue;
                }
                const u8 agg_gp = detail_v8_mwd::kAggFlip.agg_gp[static_cast<std::size_t>(idx)];
                for (u16 ai = 0U; ai < n_active; ++ai) {
                    const u8 na_g = aut.fwd_agg(cmode, agg_g, active_scls[ai], active_ccls[ai]);
                    if (na_g == kMarkedAggBothDead) {
                        continue;
                    }
                    const u8 na_gp = aut.fwd_agg(cmode, agg_gp, active_scls[ai], active_ccls[ai]);
                    const u8 nidx = detail_v8_mwd::lookup_agg_flip_idx(na_g, na_gp);
                    if (detail_v8_mwd::kAggFlip.flipped[nidx] == 0U) {
                        continue;
                    }
                    const int dt = static_cast<int>(active_tot[ai]);
                    if (dt > rc_o_) {
                        continue;
                    }
                    const double za = active_z[ai];
                    if (pos == 3) {
                        const double dn = d_grp_at(4, nidx, rc_o_);
                        if (dn > 0.0) {
                            d_grp_at(3, idx, rc_o_ - dt) += za * dn;
                        }
                    } else {
                        const int t_max = (pos == 0) ? 0 : (rc_o_ - dt);
                        for (int t = 0; t <= t_max; ++t) {
                            const double dn = d_grp_at(pos + 1, nidx, t + dt);
                            if (dn > 0.0) {
                                d_grp_at(pos, idx, t) += za * dn;
                            }
                        }
                    }
                }
            }
        } else {
            const auto& dag = active_dag(pos);
            const auto& fw = target_fwd_w_[static_cast<std::size_t>(pos)];
            const u32 t_beg = dag.term_begin();
            const u32 t_end = dag.term_end();

            for (int idx = idx_beg; idx < idx_end; ++idx) {
                const u8 agg_g = detail_v8_mwd::kAggFlip.agg_g[static_cast<std::size_t>(idx)];
                if (!allow_chii_ && (agg_g % 4U) != 3U) {
                    continue;
                }
                const u8 agg_gp = detail_v8_mwd::kAggFlip.agg_gp[static_cast<std::size_t>(idx)];
                for (u32 ti_idx = t_beg; ti_idx < t_end; ++ti_idx) {
                    const double zp = fw[ti_idx];
                    if (zp == 0.0) {
                        continue;
                    }
                    const u32 pk = dag.state_pairs[ti_idx];
                    const hydra3::v8_dfa::TermInfo ti_g = terms[static_cast<u16>(pk >> 16U)];
                    const int dt = static_cast<int>(ti_g.tot);
                    if (dt > rc_o_) {
                        continue;
                    }
                    const u8 na_g = aut.fwd_agg(cmode, agg_g, ti_g.std_cls, ti_g.chii_cls);
                    if (na_g == kMarkedAggBothDead) {
                        continue;
                    }
                    const hydra3::v8_dfa::TermInfo ti_gp = terms[static_cast<u16>(pk & 0xFFFFU)];
                    const u8 na_gp = aut.fwd_agg(cmode, agg_gp, ti_gp.std_cls, ti_gp.chii_cls);
                    const u8 nidx = detail_v8_mwd::lookup_agg_flip_idx(na_g, na_gp);
                    if (pos == 3) {
                        const double dn = d_grp_at(4, nidx, rc_o_);
                        if (dn > 0.0) {
                            d_grp_at(3, idx, rc_o_ - dt) += zp * dn;
                        }
                    } else {
                        const int t_max = (pos == 0) ? 0 : (rc_o_ - dt);
                        for (int t = 0; t <= t_max; ++t) {
                            const double dn = d_grp_at(pos + 1, nidx, t + dt);
                            if (dn > 0.0) {
                                d_grp_at(pos, idx, t) += zp * dn;
                            }
                        }
                    }
                }
            }
        }
    }

    z_sc_forced_hat_ = d_grp_at(0, init_idx, 0);

    std::memset(koku_w_forced_, 0, sizeof(koku_w_forced_));
    z_koku_forced_hat_ = 0.0;
    if (allow_koku_) {
        double tmp_kw[kKokushiShapes];
        const double* kw_src = koku_w_base_;
        if (rescaled || !base_prepared_) {
            detail_v8_mwd::compute_kokushi_weights_base(
                eff_cap_forced_,
                b_pow_forced_,
                genbutsu_mask_,
                tmp_kw
            );
            kw_src = tmp_kw;
        }
        if ((kOrphanBitMask & req_eff_mask_) != 0ULL && kw_src[0] > 0.0) {
            koku_w_forced_[0] = kw_src[0];
            z_koku_forced_hat_ += kw_src[0];
        }
        for (int m = 0; m < 13; ++m) {
            const int mf = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(m)];
            if (((req_eff_mask_ >> static_cast<unsigned>(mf)) & 1ULL) == 0ULL) {
                continue;
            }
            for (int p_slot = 0; p_slot < 12; ++p_slot) {
                const int s = 1 + m * 12 + p_slot;
                if (kw_src[s] > 0.0) {
                    koku_w_forced_[s] = kw_src[s];
                    z_koku_forced_hat_ += kw_src[s];
                }
            }
        }
    }
    z_forced_hat_ = z_sc_forced_hat_ + z_koku_forced_hat_;
}

inline void MarkedWaitPartitionWorkspace::run_forced_forward_and_bwd(
    const MarkedGenbutsuAutomaton& aut,
    bool rescaled
) {
    if (rescaled) {
        if (suit_f_forced_.size() < static_cast<std::size_t>(3U * kMarkedSuitStateCap)) {
            suit_f_forced_.resize(static_cast<std::size_t>(3U * kMarkedSuitStateCap), 0.0);
        }
        for (int pos = n_target_; pos < 4; ++pos) {
            const int g = perm_[pos];
            const int f_off = detail_v8_mwd::group_face_offset(g);
            if (nontarget_uses_fast_[static_cast<std::size_t>(g)]) {
                if (g < 3) {
                    fast_dfa_->suit().forward_dp(
                        eff_cap_forced_ + f_off,
                        b_pow_forced_ + f_off,
                        rc_o_,
                        suit_f_forced_.data() + static_cast<std::size_t>(g) * kMarkedSuitStateCap
                    );
                } else {
                    fast_dfa_->honor().forward_dp(
                        eff_cap_forced_ + f_off,
                        b_pow_forced_ + f_off,
                        rc_o_,
                        hon_f_forced_
                    );
                }
            } else {
                const u16 gm = detail_v8_mwd::group_mask(genbutsu_mask_, g);
                if (g < 3) {
                    aut.suit().forward_dp(
                        eff_cap_forced_ + f_off,
                        b_pow_forced_ + f_off,
                        gm,
                        rc_o_,
                        suit_f_forced_.data() + static_cast<std::size_t>(g) * kMarkedSuitStateCap
                    );
                } else {
                    aut.honor().forward_dp(
                        eff_cap_forced_ + f_off,
                        b_pow_forced_ + f_off,
                        gm,
                        rc_o_,
                        hon_f_forced_
                    );
                }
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
                eff_cap_forced_ + f_off,
                detail_v8_mwd::group_mask(genbutsu_mask_, g),
                detail_v8_mwd::group_mask(gp_mask_, g),
                rc_o_,
                pair_map_
            );
        }
        run_pair_dag_forward_scalar(pos);
    }

    run_forced_bwd_from_forward(aut, rescaled);
}
}  // namespace hydra3::v8_joint_dfa
