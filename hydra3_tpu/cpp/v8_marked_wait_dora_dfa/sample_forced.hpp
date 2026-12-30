#pragma once

namespace hydra3::v8_joint_dfa {
inline bool MarkedWaitPartitionWorkspace::sample_forced(
    const MarkedGenbutsuAutomaton& aut,
    u64& rng,
    u8 out_h34[kTileFaces],
    double* out_log_q_fb
) const noexcept {
    if (!forced_prepared_ || !has_forced_ || out_h34 == nullptr) {
        return false;
    }
    double log_q = 0.0;
    double* const lq_ptr = (out_log_q_fb != nullptr) ? &log_q : nullptr;

    if (z_koku_forced_hat_ > 0.0) {
        const double u_branch = hydra3::v8_dfa::detail::uniform_unit(rng) * z_forced_hat_;
        if (z_sc_forced_hat_ <= 0.0 || u_branch >= z_sc_forced_hat_) {
            if (out_log_q_fb != nullptr) {
                log_q += std::log(z_koku_forced_hat_) - log_z_forced_hat_;
            }
            detail_v8_mwd::sample_kokushi_from_weights(
                koku_w_forced_,
                z_koku_forced_hat_,
                rng,
                out_h34,
                lq_ptr
            );
            if (out_log_q_fb != nullptr) {
                *out_log_q_fb = log_q;
            }
            return true;
        }
        if (out_log_q_fb != nullptr) {
            log_q += std::log(z_sc_forced_hat_) - log_z_forced_hat_;
        }
    }

    std::memset(out_h34, 0, kTileFaces);
    const int cmode = allow_chii_ ? 1 : 0;
    u8 cur_idx = detail_v8_mwd::kAggFlip.to_idx[static_cast<std::size_t>(allow_chii_ ? 0U : 3U)][0];
    int cur_t = 0;

    for (int pos = 0; pos < 4; ++pos) {
        const int g = perm_[pos];
        const int f_off = detail_v8_mwd::group_face_offset(g);
        const hydra3::v8_dfa::TermInfo* const terms =
            (g < 3) ? aut.suit().terms : aut.honor().terms;
        const u8 agg_g = detail_v8_mwd::kAggFlip.agg_g[cur_idx];
        const u8 agg_gp = detail_v8_mwd::kAggFlip.agg_gp[cur_idx];

        if (pos < n_target_) {
            const auto& dag = active_dag(pos);
            const auto& fw = target_fwd_w_[static_cast<std::size_t>(pos)];
            const u32 t_beg = dag.term_begin();
            const u32 t_end = dag.term_end();

            int n_cand = 0;
            double sum_w = 0.0;
            for (u32 ti_idx = t_beg; ti_idx < t_end; ++ti_idx) {
                const double zt = fw[ti_idx];
                if (zt == 0.0) {
                    continue;
                }
                const u32 pk = dag.state_pairs[ti_idx];
                const hydra3::v8_dfa::TermInfo ti_g = terms[static_cast<u16>(pk >> 16U)];
                const int nt = cur_t + static_cast<int>(ti_g.tot);
                if (nt > rc_o_) {
                    continue;
                }
                const u8 na_g = aut.fwd_agg(cmode, agg_g, ti_g.std_cls, ti_g.chii_cls);
                if (na_g == kMarkedAggBothDead) {
                    continue;
                }
                const hydra3::v8_dfa::TermInfo ti_gp = terms[static_cast<u16>(pk & 0xFFFFU)];
                const u8 na_gp = aut.fwd_agg(cmode, agg_gp, ti_gp.std_cls, ti_gp.chii_cls);
                const u8 nidx = detail_v8_mwd::lookup_agg_flip_idx(na_g, na_gp);
                const double d_nxt = d_grp_at(pos + 1, nidx, nt);
                if (d_nxt > 0.0) {
                    const double wc = zt * d_nxt;
                    if (wc > 0.0) {
                        rev_term_ti_[static_cast<std::size_t>(n_cand)] = ti_idx;
                        rev_term_nidx_[static_cast<std::size_t>(n_cand)] = nidx;
                        rev_term_tot_[static_cast<std::size_t>(n_cand)] = ti_g.tot;
                        rev_term_w_[static_cast<std::size_t>(n_cand)] = wc;
                        ++n_cand;
                        sum_w += wc;
                    }
                }
            }
            if (n_cand == 0 || !(sum_w > 0.0)) {
                return false;
            }
            const int ci = (n_cand == 1)
                ? 0
                : hydra3::v8_dfa::detail::sample_discrete(rev_term_w_.data(), n_cand, sum_w, rng);
            u32 v = rev_term_ti_[static_cast<std::size_t>(ci)];
            const u8 chosen_nidx = rev_term_nidx_[static_cast<std::size_t>(ci)];
            const u8 chosen_tot = rev_term_tot_[static_cast<std::size_t>(ci)];
            if (out_log_q_fb != nullptr) {
                log_q += std::log(rev_term_w_[static_cast<std::size_t>(ci)]) - std::log(sum_w);
            }

            for (int r = dag.n_layers - 1; r >= 0; --r) {
                const int face = f_off + r;
                const u8 cap = eff_cap_forced_[face];
                const double* const wp = b_pow_forced_[face];
                const u32 e_beg = dag.rev_offsets[v];
                const u32 e_end = dag.rev_offsets[v + 1U];

                int n_e = 0;
                double total_in = 0.0;
                for (u32 ei = e_beg; ei < e_end; ++ei) {
                    const u32 pe = dag.rev_edges[ei];
                    const u8 ec = detail_v8_mwd::TargetPairDag::unpack_rev_count(pe);
                    if (ec > cap) {
                        continue;
                    }
                    const u32 ep = detail_v8_mwd::TargetPairDag::unpack_rev_prev(pe);
                    const double ew = fw[ep] * wp[ec];
                    if (ew > 0.0) {
                        rev_edge_w_[static_cast<std::size_t>(n_e)] = ew;
                        rev_edge_pe_[static_cast<std::size_t>(n_e)] = pe;
                        ++n_e;
                        total_in += ew;
                    }
                }
                if (n_e == 0 || !(total_in > 0.0)) {
                    return false;
                }
                const int ei_pick = (n_e == 1) ? 0
                                               : hydra3::v8_dfa::detail::sample_discrete(
                                                     rev_edge_w_.data(),
                                                     n_e,
                                                     total_in,
                                                     rng
                                                 );
                const u32 chosen_pe = rev_edge_pe_[static_cast<std::size_t>(ei_pick)];
                out_h34[face] = detail_v8_mwd::TargetPairDag::unpack_rev_count(chosen_pe);
                if (out_log_q_fb != nullptr) {
                    log_q += std::log(rev_edge_w_[static_cast<std::size_t>(ei_pick)]) -
                        std::log(total_in);
                }
                v = detail_v8_mwd::TargetPairDag::unpack_rev_prev(chosen_pe);
            }
            assert(v == 0U);
            cur_idx = chosen_nidx;
            cur_t += static_cast<int>(chosen_tot);
        } else {
            const bool is_fast = nontarget_uses_fast_[static_cast<std::size_t>(g)];
            const double* const f_grp = forced_nontarget_f_ptr(g);
            const double* const z_g = f_grp + nontarget_term_off(aut, g);
            const hydra3::v8_dfa::TermInfo* const nt_terms = nontarget_terms(aut, g);
            const u16 q_end = nontarget_term_end(aut, g, rc_o_ - cur_t);

            u8 cand_q[kMarkedSuitTermCap] = {};
            u8 cand_nidx[kMarkedSuitTermCap] = {};
            double cand_w[kMarkedSuitTermCap] = {};
            int n_cand = 0;
            double sum_w = 0.0;
            for (u16 q = 0U; q < q_end; ++q) {
                const double zq = z_g[q];
                if (zq == 0.0) {
                    continue;
                }
                const hydra3::v8_dfa::TermInfo ti = nt_terms[q];
                const u8 scls = is_fast
                    ? hydra3::v8_joint_dfa::detail::kFastToMarkedStdCls[ti.std_cls]
                    : ti.std_cls;
                const u8 ccls = is_fast
                    ? hydra3::v8_joint_dfa::detail::kFastToMarkedChiiCls[ti.chii_cls]
                    : ti.chii_cls;
                const u8 na_g = aut.fwd_agg(cmode, agg_g, scls, ccls);
                if (na_g == kMarkedAggBothDead) {
                    continue;
                }
                const u8 na_gp = aut.fwd_agg(cmode, agg_gp, scls, ccls);
                const u8 nidx = detail_v8_mwd::lookup_agg_flip_idx(na_g, na_gp);
                const double d_nxt = d_grp_at(pos + 1, nidx, cur_t + static_cast<int>(ti.tot));
                if (d_nxt > 0.0) {
                    const double wc = zq * d_nxt;
                    if (wc > 0.0) {
                        cand_q[n_cand] = static_cast<u8>(q);
                        cand_nidx[n_cand] = nidx;
                        cand_w[n_cand] = wc;
                        ++n_cand;
                        sum_w += wc;
                    }
                }
            }
            if (n_cand == 0 || !(sum_w > 0.0)) {
                return false;
            }
            const int ci = hydra3::v8_dfa::detail::sample_discrete(cand_w, n_cand, sum_w, rng);
            const u8 q = cand_q[ci];
            if (out_log_q_fb != nullptr) {
                log_q += std::log(cand_w[ci]) - std::log(sum_w);
            }
            if (is_fast) {
                if (g < 3) {
                    fast_dfa_->suit().reverse_sample(
                        eff_cap_forced_ + f_off,
                        b_pow_forced_ + f_off,
                        f_grp,
                        q,
                        rng,
                        out_h34 + f_off,
                        lq_ptr
                    );
                } else {
                    fast_dfa_->honor().reverse_sample(
                        eff_cap_forced_ + f_off,
                        b_pow_forced_ + f_off,
                        f_grp,
                        q,
                        rng,
                        out_h34 + f_off,
                        lq_ptr
                    );
                }
            } else {
                const u16 gm = detail_v8_mwd::group_mask(genbutsu_mask_, g);
                if (g < 3) {
                    aut.suit().reverse_sample(
                        eff_cap_forced_ + f_off,
                        b_pow_forced_ + f_off,
                        f_grp,
                        gm,
                        q,
                        rng,
                        out_h34 + f_off,
                        lq_ptr
                    );
                } else {
                    aut.honor().reverse_sample(
                        eff_cap_forced_ + f_off,
                        b_pow_forced_ + f_off,
                        f_grp,
                        gm,
                        q,
                        rng,
                        out_h34 + f_off,
                        lq_ptr
                    );
                }
            }
            cur_idx = cand_nidx[ci];
            cur_t += static_cast<int>(nt_terms[q].tot);
        }
    }

    if (out_log_q_fb != nullptr) {
        *out_log_q_fb = log_q;
    }
    return true;
}

inline double MarkedWaitPartitionWorkspace::eval_log_q_forced(
    const MarkedGenbutsuAutomaton& aut,
    const u8 h34[kTileFaces]
) const noexcept {
    if (!forced_prepared_ || !has_forced_ || h34 == nullptr) {
        return detail_v8_mwd::kNegInf;
    }
    int tot = 0;
    double log_w_hat = 0.0;
    for (int t = 0; t < kTileFaces; ++t) {
        const u8 c = *(h34 + t);
        if (c > orig_cap_[t]) {
            return detail_v8_mwd::kNegInf;
        }
        tot += static_cast<int>(c);
        if (c > 0U) {
            log_w_hat += static_cast<double>(c) * (lb_[t] - log_scale_forced_) +
                (include_copy_mult_ ? hydra3::v8_dfa::detail::kLogBinom[avail_clamped_[t]][c]
                                    : 0.0);
        }
    }
    if (tot != rc_o_) {
        return detail_v8_mwd::kNegInf;
    }
    const bool in_g = aut.accepts_std_or_chii_checked(h34, rc_o_, genbutsu_mask_, allow_chii_) ||
        (allow_koku_ &&
         hydra3::v8_joint_dfa::detail::accepts_kokushi_genbutsu_checked(h34, genbutsu_mask_));
    if (!in_g) {
        return detail_v8_mwd::kNegInf;
    }
    const bool in_gp = aut.accepts_std_or_chii_checked(h34, rc_o_, gp_mask_, allow_chii_) ||
        (allow_koku_ &&
         hydra3::v8_joint_dfa::detail::accepts_kokushi_genbutsu_checked(h34, gp_mask_));
    if (in_gp) {
        return detail_v8_mwd::kNegInf;
    }
    return log_w_hat - log_z_forced_hat_;
}

inline bool MarkedWaitPartitionWorkspace::compute_forced_danger_grad(
    const MarkedGenbutsuAutomaton& aut,
    double out_grad_log_pf[kTileFaces]
) const noexcept {
    if (!forced_prepared_ || !has_forced_ || prepared_for_mis_ || !base_prepared_ ||
        out_grad_log_pf == nullptr) {
        return false;
    }
    double e_base[kTileFaces] = {};
    double e_forced[kTileFaces] = {};
    compute_base_marginals(aut, e_base);
    if (!compute_forced_marginals(aut, e_forced)) {
        return false;
    }
    for (int f = 0; f < kTileFaces; ++f) {
        out_grad_log_pf[f] = e_forced[f] - e_base[f];
    }
    return true;
}

inline const detail_v8_mwd::TargetPairDag& MarkedWaitPartitionWorkspace::active_dag(
    int pos
) const noexcept {
    return (external_dags_ != nullptr) ? external_dags_[static_cast<std::size_t>(pos)]
                                       : target_dags_[static_cast<std::size_t>(pos)];
}

inline u16 MarkedWaitPartitionWorkspace::nontarget_term_off(
    const MarkedGenbutsuAutomaton& aut,
    int g
) const noexcept {
    if (nontarget_uses_fast_[static_cast<std::size_t>(g)]) {
        return (g < 3) ? fast_dfa_->suit().layer_off[kSuitRanks]
                       : fast_dfa_->honor().layer_off[kHonorFaces];
    }
    return (g < 3) ? aut.suit().layer_off[kSuitRanks] : aut.honor().layer_off[kHonorFaces];
}

inline const hydra3::v8_dfa::TermInfo* MarkedWaitPartitionWorkspace::nontarget_terms(
    const MarkedGenbutsuAutomaton& aut,
    int g
) const noexcept {
    if (nontarget_uses_fast_[static_cast<std::size_t>(g)]) {
        return (g < 3) ? fast_dfa_->suit().terms : fast_dfa_->honor().terms;
    }
    return (g < 3) ? aut.suit().terms : aut.honor().terms;
}

inline u16 MarkedWaitPartitionWorkspace::nontarget_term_end(
    const MarkedGenbutsuAutomaton& aut,
    int g,
    int max_tot
) const noexcept {
    if (nontarget_uses_fast_[static_cast<std::size_t>(g)]) {
        return (g < 3) ? fast_dfa_->suit().layer_tot_end[kSuitRanks][max_tot]
                       : fast_dfa_->honor().layer_tot_end[kHonorFaces][max_tot];
    }
    return (g < 3) ? aut.suit().layer_tot_end[kSuitRanks][max_tot]
                   : aut.honor().layer_tot_end[kHonorFaces][max_tot];
}

inline void MarkedWaitPartitionWorkspace::reset_state() noexcept {
    base_prepared_ = false;
    forced_prepared_ = false;
    prepared_for_mis_ = false;
    has_forced_ = false;
    forced_rescaled_ = false;
    rc_o_ = 0;
    allow_chii_ = false;
    allow_koku_ = false;
    include_copy_mult_ = true;
    same_lb_ = false;
    genbutsu_mask_ = 0ULL;
    req_eff_mask_ = 0ULL;
    gp_mask_ = 0ULL;
    min_lb_ = detail_v8_mwd::kPosInf;
    log_scale_base_ = 0.0;
    log_scale_forced_ = 0.0;
    z_sc_base_hat_ = 0.0;
    z_koku_base_hat_ = 0.0;
    z_base_total_hat_ = 0.0;
    log_z_base_ = detail_v8_mwd::kNegInf;
    z_sc_forced_hat_ = 0.0;
    z_koku_forced_hat_ = 0.0;
    z_forced_hat_ = 0.0;
    log_z_forced_hat_ = detail_v8_mwd::kNegInf;
    log_z_forced_ = detail_v8_mwd::kNegInf;
    prob_forced_ = 0.0;
    n_target_ = 0;
    fast_dfa_ = nullptr;
    external_dags_ = nullptr;
    nontarget_uses_fast_.fill(false);
}

inline double* MarkedWaitPartitionWorkspace::suit_f_base_ptr(int m) noexcept {
    return suit_f_base_.data() + static_cast<std::size_t>(m) * kMarkedSuitStateCap;
}

inline const double* MarkedWaitPartitionWorkspace::suit_f_base_ptr(int m) const noexcept {
    return suit_f_base_.data() + static_cast<std::size_t>(m) * kMarkedSuitStateCap;
}

inline const double* MarkedWaitPartitionWorkspace::forced_nontarget_f_ptr(int g) const noexcept {
    if (!forced_rescaled_) {
        return (g < 3) ? suit_f_base_ptr(g) : hon_f_base_;
    }
    return (g < 3) ? (suit_f_forced_.data() + static_cast<std::size_t>(g) * kMarkedSuitStateCap)
                   : hon_f_forced_;
}

inline double& MarkedWaitPartitionWorkspace::d_grp_at(int pos, int idx, int t) noexcept {
    return d_grp_
        [static_cast<std::size_t>(pos) * kDGrpPosStride +
         static_cast<std::size_t>(idx) * static_cast<std::size_t>(kMaxConcealed + 1) +
         static_cast<std::size_t>(t)];
}

inline double MarkedWaitPartitionWorkspace::d_grp_at(int pos, int idx, int t) const noexcept {
    return d_grp_
        [static_cast<std::size_t>(pos) * kDGrpPosStride +
         static_cast<std::size_t>(idx) * static_cast<std::size_t>(kMaxConcealed + 1) +
         static_cast<std::size_t>(t)];
}

inline double MarkedWaitPartitionWorkspace::group_dp_base_at(int g, int agg, int t) const noexcept {
    return group_dp_base_
        [static_cast<std::size_t>(g) * kGroupDpBaseStride +
         static_cast<std::size_t>(agg) * static_cast<std::size_t>(kMaxConcealed + 1) +
         static_cast<std::size_t>(t)];
}

inline bool MarkedWaitPartitionWorkspace::build_scaled_weights(
    const u8 cap_in[kTileFaces],
    double log_scale,
    bool same_lb,
    u8 out_eff_cap[kTileFaces],
    double out_b_pow[kTileFaces][5]
) const noexcept {
    for (int t = 0; t < kTileFaces; ++t) {
        out_b_pow[t][0] = 1.0;
        for (int c = 1; c <= 4; ++c) {
            out_b_pow[t][c] = 0.0;
        }
        const u8 cap = cap_in[t];
        if (cap == 0U) {
            out_eff_cap[t] = 0U;
            continue;
        }
        const double bh = same_lb ? 1.0 : std::exp(lb_[t] - log_scale);
        if (!std::isfinite(bh)) {
            return false;
        }
        if (bh <= 0.0) {
            out_eff_cap[t] = 0U;
            continue;
        }
        const u8 a = avail_clamped_[t];
        double p = bh;
        u8 max_pos_c = 0U;
        for (u8 c = 1U; c <= cap; ++c) {
            const double mult = include_copy_mult_ ? hydra3::v8_dfa::detail::kBinom[a][c] : 1.0;
            const double w = p * mult;
            if (!std::isfinite(w)) {
                return false;
            }
            if (w > 0.0) {
                out_b_pow[t][c] = w;
                max_pos_c = c;
            } else {
                break;
            }
            if (c < cap) {
                p *= bh;
            }
        }
        out_eff_cap[t] = max_pos_c;
    }
    return true;
}

inline void MarkedWaitPartitionWorkspace::run_base_forward_all(
    const MarkedGenbutsuAutomaton& aut,
    bool save_group_dp
) noexcept {
    for (int m = 0; m < 3; ++m) {
        const u16 gm = detail_v8_mwd::group_mask(genbutsu_mask_, m);
        aut.suit()
            .forward_dp(eff_cap_base_ + m * 9, b_pow_base_ + m * 9, gm, rc_o_, suit_f_base_ptr(m));
    }
    const u16 hgm = detail_v8_mwd::group_mask(genbutsu_mask_, 3);
    aut.honor().forward_dp(eff_cap_base_ + 27, b_pow_base_ + 27, hgm, rc_o_, hon_f_base_);

    const double* terms[4] = {
        suit_f_base_ptr(0) + aut.suit().layer_off[kSuitRanks],
        suit_f_base_ptr(1) + aut.suit().layer_off[kSuitRanks],
        suit_f_base_ptr(2) + aut.suit().layer_off[kSuitRanks],
        hon_f_base_ + aut.honor().layer_off[kHonorFaces],
    };
    if (save_group_dp) {
        z_sc_base_hat_ = detail_v8_mwd::eval_group_dp_from_terms(
            aut,
            terms,
            rc_o_,
            allow_chii_,
            group_dp_base_.data()
        );
    } else {
        z_sc_base_hat_ = detail_v8_mwd::eval_group_dp_scalar_only(aut, terms, rc_o_, allow_chii_);
    }

    if (allow_koku_) {
        z_koku_base_hat_ = detail_v8_mwd::compute_kokushi_weights_base(
            eff_cap_base_,
            b_pow_base_,
            genbutsu_mask_,
            koku_w_base_
        );
    } else {
        z_koku_base_hat_ = 0.0;
    }
    z_base_total_hat_ = z_sc_base_hat_ + z_koku_base_hat_;
}
}  // namespace hydra3::v8_joint_dfa
