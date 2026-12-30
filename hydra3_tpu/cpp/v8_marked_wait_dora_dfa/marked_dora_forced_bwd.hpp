#pragma once

namespace hydra3::v8_joint_dfa {
inline void MarkedDoraWorkspace::run_forced_hv_bwd(const MarkedGenbutsuAutomaton& aut) {
    u32 max_terms = 0U;
    u32 max_in_deg = 0U;
    for (int pos = 0; pos < n_target_; ++pos) {
        const auto& dag = active_dag(pos);
        if (dag.num_terms() > max_terms) {
            max_terms = dag.num_terms();
        }
        if (dag.max_rev_in_deg > max_in_deg) {
            max_in_deg = dag.max_rev_in_deg;
        }
    }
    const std::size_t need_term_cands = static_cast<std::size_t>(max_terms) *
        static_cast<std::size_t>(detail_v8_mwd::kNumDoraStates);
    if (rev_term_ti_.size() < need_term_cands) {
        rev_term_ti_.resize(need_term_cands, 0U);
        rev_term_dg_.resize(need_term_cands, 0U);
        rev_term_nidx_.resize(need_term_cands, 0U);
        rev_term_tot_.resize(need_term_cands, 0U);
        rev_term_w_.resize(need_term_cands, 0.0);
    }
    if (rev_edge_w_.size() < max_in_deg) {
        rev_edge_w_.resize(max_in_deg, 0.0);
        rev_edge_pe_.resize(max_in_deg, 0U);
    }

    if (d_grp_dora_.size() < 5U * kDGrpPosStride) {
        d_grp_dora_.resize(5U * kDGrpPosStride);
    }
    std::fill_n(
        d_grp_dora_.data(),
        d_grp_dora_.size(),
        detail_v8_mwd::DoraVec{{0.0, 0.0, 0.0, 0.0}}
    );

    for (int idx = 0; idx < detail_v8_mwd::kNumAggFlip; ++idx) {
        const u8 ag = detail_v8_mwd::kAggFlip.agg_g[static_cast<std::size_t>(idx)];
        const u8 agp = detail_v8_mwd::kAggFlip.agg_gp[static_cast<std::size_t>(idx)];
        if (hydra3::v8_joint_dfa::detail::is_marked_agg_accepting(ag, allow_chii_) &&
            !hydra3::v8_joint_dfa::detail::is_marked_agg_accepting(agp, allow_chii_)) {
            d_grp_dora_at(4, idx, rc_o_)[3] = 1.0;
        }
    }

    auto pack_active_term = [](const detail_v8_mwd::DoraVec& zq,
                               u8 scls_g,
                               u8 ccls_g,
                               u8 scls_gp,
                               u8 ccls_gp,
                               u8 tot) noexcept -> ActiveDoraTerm {
        const double z0 = zq[0];
        const double z1 = zq[1];
        const double z2 = zq[2];
        const double z3 = zq[3];
        const double z23 = z2 + z3;
        const double z123 = z1 + z23;
        const double z0123 = z0 + z123;
        return ActiveDoraTerm{
            {z0, 0.0, 0.0, 0.0},
            {z1, z0, 0.0, 0.0},
            {z2, z1, z0, 0.0},
            {z3, z23, z123, z0123},
            scls_g,
            ccls_g,
            scls_gp,
            ccls_gp,
            tot,
        };
    };

    auto accum_bwd =
        [](double* dst, const ActiveDoraTerm& at, const detail_v8_mwd::DoraVec& dn) noexcept {
            const double dn0 = dn[0];
            const double dn1 = dn[1];
            const double dn2 = dn[2];
            const double dn3 = dn[3];
            const double dn_sum = dn0 + dn1 + dn2 + dn3;
            if (dn_sum == 0.0) {
                return;
            }
            if (std::isfinite(dn_sum)) {
                if (dn0 != 0.0) {
                    dst[0] += at.c0[0] * dn0;
                }
                if (dn1 != 0.0) {
                    dst[0] += at.c1[0] * dn1;
                    dst[1] += at.c1[1] * dn1;
                }
                if (dn2 != 0.0) {
                    dst[0] += at.c2[0] * dn2;
                    dst[1] += at.c2[1] * dn2;
                    dst[2] += at.c2[2] * dn2;
                }
                if (dn3 != 0.0) {
                    for (int d = 0; d < detail_v8_mwd::kNumDoraStates; ++d) {
                        dst[d] += at.c3[d] * dn3;
                    }
                }
            } else {
                auto acc_pos = [](double& acc, double a, double b) noexcept {
                    if (a > 0.0 && b > 0.0) {
                        acc += a * b;
                    }
                };
                acc_pos(dst[0], at.c0[0], dn0);
                acc_pos(dst[0], at.c1[0], dn1);
                acc_pos(dst[1], at.c1[1], dn1);
                acc_pos(dst[0], at.c2[0], dn2);
                acc_pos(dst[1], at.c2[1], dn2);
                acc_pos(dst[2], at.c2[2], dn2);
                for (int d = 0; d < detail_v8_mwd::kNumDoraStates; ++d) {
                    acc_pos(dst[d], at.c3[d], dn3);
                }
            }
        };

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

        active_dora_terms_.clear();
        if (pos >= n_target_) {
            const bool is_fast = nontarget_uses_fast_[static_cast<std::size_t>(g)];
            const auto* const f_grp = nontarget_f_dora_ptr(g);
            const auto* const z_g = f_grp + nontarget_term_off(aut, g);
            const hydra3::v8_dfa::TermInfo* const nt_terms = nontarget_terms(aut, g);
            const u16 q_end = nontarget_term_end(aut, g, rc_o_);

            for (u16 q = 0U; q < q_end; ++q) {
                const auto& zq = z_g[q];
                if (zq[0] == 0.0 && zq[1] == 0.0 && zq[2] == 0.0 && zq[3] == 0.0) {
                    continue;
                }
                const hydra3::v8_dfa::TermInfo ti = nt_terms[q];
                if (static_cast<int>(ti.tot) > rc_o_) {
                    continue;
                }
                const u8 scls = is_fast
                    ? hydra3::v8_joint_dfa::detail::kFastToMarkedStdCls[ti.std_cls]
                    : ti.std_cls;
                const u8 ccls = is_fast
                    ? hydra3::v8_joint_dfa::detail::kFastToMarkedChiiCls[ti.chii_cls]
                    : ti.chii_cls;
                active_dora_terms_.push_back(pack_active_term(zq, scls, ccls, scls, ccls, ti.tot));
            }
            if (active_dora_terms_.empty()) {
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
                for (const ActiveDoraTerm& at : active_dora_terms_) {
                    const u8 na_g = aut.fwd_agg(cmode, agg_g, at.scls_g, at.ccls_g);
                    if (na_g == kMarkedAggBothDead) {
                        continue;
                    }
                    const u8 na_gp = aut.fwd_agg(cmode, agg_gp, at.scls_gp, at.ccls_gp);
                    const u8 nidx = detail_v8_mwd::lookup_agg_flip_idx(na_g, na_gp);
                    if (detail_v8_mwd::kAggFlip.flipped[nidx] == 0U) {
                        continue;
                    }
                    const int dt = static_cast<int>(at.tot);
                    if (pos == 3) {
                        if (d_grp_dora_at(4, nidx, rc_o_)[3] != 0.0) {
                            double* const dst = d_grp_dora_at(3, idx, rc_o_ - dt).data();
                            for (int d = 0; d < detail_v8_mwd::kNumDoraStates; ++d) {
                                dst[d] += at.c3[d];
                            }
                        }
                    } else {
                        const int t_max = (pos == 0) ? 0 : (rc_o_ - dt);
                        for (int t = 0; t <= t_max; ++t) {
                            const auto& dn = d_grp_dora_at(pos + 1, nidx, t + dt);
                            accum_bwd(d_grp_dora_at(pos, idx, t).data(), at, dn);
                        }
                    }
                }
            }
        } else {
            const auto& dag = active_dag(pos);
            const u32 t_beg = dag.term_begin();
            const u32 n_t = dag.num_terms();
            const auto* const zp = target_fwd_dora_[static_cast<std::size_t>(pos)].data() + t_beg;
            for (u32 li = 0U; li < n_t; ++li) {
                const auto& zq = zp[li];
                if (zq[0] == 0.0 && zq[1] == 0.0 && zq[2] == 0.0 && zq[3] == 0.0) {
                    continue;
                }
                const u32 pk = dag.state_pairs[t_beg + li];
                const hydra3::v8_dfa::TermInfo ti_g = terms[static_cast<u16>(pk >> 16U)];
                if (static_cast<int>(ti_g.tot) > rc_o_) {
                    continue;
                }
                const hydra3::v8_dfa::TermInfo ti_gp = terms[static_cast<u16>(pk & 0xFFFFU)];
                active_dora_terms_.push_back(pack_active_term(
                    zq,
                    ti_g.std_cls,
                    ti_g.chii_cls,
                    ti_gp.std_cls,
                    ti_gp.chii_cls,
                    ti_g.tot
                ));
            }
            if (active_dora_terms_.empty()) {
                continue;
            }
            for (int idx = idx_beg; idx < idx_end; ++idx) {
                const u8 agg_g = detail_v8_mwd::kAggFlip.agg_g[static_cast<std::size_t>(idx)];
                if (!allow_chii_ && (agg_g % 4U) != 3U) {
                    continue;
                }
                const u8 agg_gp = detail_v8_mwd::kAggFlip.agg_gp[static_cast<std::size_t>(idx)];
                for (const ActiveDoraTerm& at : active_dora_terms_) {
                    const u8 na_g = aut.fwd_agg(cmode, agg_g, at.scls_g, at.ccls_g);
                    if (na_g == kMarkedAggBothDead) {
                        continue;
                    }
                    const u8 na_gp = aut.fwd_agg(cmode, agg_gp, at.scls_gp, at.ccls_gp);
                    const u8 nidx = detail_v8_mwd::lookup_agg_flip_idx(na_g, na_gp);
                    const int dt = static_cast<int>(at.tot);
                    if (pos == 3) {
                        if (d_grp_dora_at(4, nidx, rc_o_)[3] != 0.0) {
                            double* const dst = d_grp_dora_at(3, idx, rc_o_ - dt).data();
                            for (int d = 0; d < detail_v8_mwd::kNumDoraStates; ++d) {
                                dst[d] += at.c3[d];
                            }
                        }
                    } else {
                        const int t_max = (pos == 0) ? 0 : (rc_o_ - dt);
                        for (int t = 0; t <= t_max; ++t) {
                            const auto& dn = d_grp_dora_at(pos + 1, nidx, t + dt);
                            accum_bwd(d_grp_dora_at(pos, idx, t).data(), at, dn);
                        }
                    }
                }
            }
        }
    }

    z_sc_forced_hv_hat_ = d_grp_dora_at(0, init_idx, 0)[static_cast<std::size_t>(d_init_)];

    std::memset(koku_w_forced_hv_, 0, sizeof(koku_w_forced_hv_));
    z_koku_forced_hv_hat_ = 0.0;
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
            if (koku_w[0] > 0.0 && (kOrphanBitMask & req_eff_mask_) != 0ULL &&
                (static_cast<int>(d_meld_) + sum_all_dm) >= 3) {
                koku_w_forced_hv_[0] = koku_w[0];
                z_koku_forced_hv_hat_ += koku_w[0];
            }
            for (int m = 0; m < 13; ++m) {
                const int mf = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(m)];
                if (((req_eff_mask_ >> static_cast<unsigned>(mf)) & 1ULL) == 0ULL) {
                    continue;
                }
                for (int p_slot = 0; p_slot < 12; ++p_slot) {
                    const int s = 1 + m * 12 + p_slot;
                    const double w = koku_w[s];
                    if (w == 0.0) {
                        continue;
                    }
                    const int p = (p_slot < m) ? p_slot : (p_slot + 1);
                    if ((static_cast<int>(d_meld_) + sum_all_dm - dm_o[m] + dm_o[p]) >= 3) {
                        koku_w_forced_hv_[s] = w;
                        z_koku_forced_hv_hat_ += w;
                    }
                }
            }
        }
    }
    z_forced_hv_hat_ = z_sc_forced_hv_hat_ + z_koku_forced_hv_hat_;
}

inline void MarkedDoraWorkspace::build_unscaled_log_weights(
    double log_w0[kTileFaces][5],
    double log_w1[kTileFaces][5],
    u8 d0_u[kTileFaces][5],
    u8 d1_u[kTileFaces][5]
) const noexcept {
    for (int t = 0; t < kTileFaces; ++t) {
        log_w0[t][0] = 0.0;
        log_w1[t][0] = detail_v8_mwd::kNegInf;
        d0_u[t][0] = 0U;
        d1_u[t][0] = 0U;
        const u8 a = avail_clamped_[t];
        const int r_t = static_cast<int>(a);
        const int dm = static_cast<int>(dora_mult34_[t]);
        const int rsuit = detail_v8_mwd::red_suit_of_face(t);
        const bool unseen_red =
            (rsuit >= 0) && (((eff_red_mask3_ >> static_cast<unsigned>(rsuit)) & 1U) != 0U);
        for (int c = 1; c <= 4; ++c) {
            log_w0[t][c] = detail_v8_mwd::kNegInf;
            log_w1[t][c] = detail_v8_mwd::kNegInf;
            d0_u[t][c] = static_cast<u8>(std::min(3, dm * c));
            d1_u[t][c] = static_cast<u8>(std::min(3, dm * c + 1));
            if (c > static_cast<int>(orig_cap_[t])) {
                continue;
            }
            const double base_lw = static_cast<double>(c) * lb_[t] +
                (include_copy_mult_ ? hydra3::v8_dfa::detail::kLogBinom[a][c] : 0.0);
            if (!unseen_red) {
                log_w0[t][c] = base_lw;
            } else {
                if (c < r_t) {
                    log_w0[t][c] =
                        base_lw + std::log(static_cast<double>(r_t - c) / static_cast<double>(r_t));
                }
                if (std::isfinite(delta_red_)) {
                    log_w1[t][c] = base_lw +
                        std::log(static_cast<double>(c) / static_cast<double>(r_t)) + delta_red_;
                }
            }
        }
    }
}
}  // namespace hydra3::v8_joint_dfa
