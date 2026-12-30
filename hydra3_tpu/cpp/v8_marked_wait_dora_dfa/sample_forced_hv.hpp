#pragma once

namespace hydra3::v8_joint_dfa {
inline bool MarkedDoraWorkspace::sample_forced_hv(
    const MarkedGenbutsuAutomaton& aut,
    u64& rng,
    u8 out_h34[kTileFaces],
    u8& out_red_mask3,
    double* out_log_q_fb
) const noexcept {
    out_red_mask3 = 0U;
    if (!prepared_ || !has_forced_hv_ || out_h34 == nullptr) {
        return false;
    }
    double log_q = 0.0;
    double* const lq_ptr = (out_log_q_fb != nullptr) ? &log_q : nullptr;

    if (z_koku_forced_hv_hat_ > 0.0) {
        const double u_branch = hydra3::v8_dfa::detail::uniform_unit(rng) * z_forced_hv_hat_;
        if (z_sc_forced_hv_hat_ <= 0.0 || u_branch >= z_sc_forced_hv_hat_) {
            if (out_log_q_fb != nullptr) {
                log_q += std::log(z_koku_forced_hv_hat_) - log_z_forced_hv_hat_;
            }
            detail_v8_mwd::sample_kokushi_from_weights(
                koku_w_forced_hv_,
                z_koku_forced_hv_hat_,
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
            log_q += std::log(z_sc_forced_hv_hat_) - log_z_forced_hv_hat_;
        }
    }

    std::memset(out_h34, 0, kTileFaces);
    const int cmode = allow_chii_ ? 1 : 0;
    u8 cur_idx = detail_v8_mwd::kAggFlip.to_idx[static_cast<std::size_t>(allow_chii_ ? 0U : 3U)][0];
    int cur_t = 0;
    int cur_d = d_init_;

    for (int pos = 0; pos < 4; ++pos) {
        const int g = perm_[pos];
        const int f_off = detail_v8_mwd::group_face_offset(g);
        const hydra3::v8_dfa::TermInfo* const terms =
            (g < 3) ? aut.suit().terms : aut.honor().terms;
        const u8 agg_g = detail_v8_mwd::kAggFlip.agg_g[cur_idx];
        const u8 agg_gp = detail_v8_mwd::kAggFlip.agg_gp[cur_idx];

        if (pos < n_target_) {
            const auto& dag = active_dag(pos);
            const auto& fw = target_fwd_dora_[static_cast<std::size_t>(pos)];
            const u32 t_beg = dag.term_begin();
            const u32 t_end = dag.term_end();

            int n_cand = 0;
            double sum_w = 0.0;
            for (u32 ti_idx = t_beg; ti_idx < t_end; ++ti_idx) {
                const detail_v8_mwd::DoraVec& zq = fw[ti_idx];
                if (zq[0] == 0.0 && zq[1] == 0.0 && zq[2] == 0.0 && zq[3] == 0.0) {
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
                const detail_v8_mwd::DoraVec& dn = d_grp_dora_at(pos + 1, nidx, nt);
                for (int dg = 0; dg < detail_v8_mwd::kNumDoraStates; ++dg) {
                    const double zd = zq[static_cast<std::size_t>(dg)];
                    if (zd == 0.0) {
                        continue;
                    }
                    const int nd = detail_v8_mwd::sat3_add(cur_d, dg);
                    const double d_nxt = dn[static_cast<std::size_t>(nd)];
                    if (d_nxt > 0.0) {
                        const double wc = zd * d_nxt;
                        if (wc > 0.0) {
                            rev_term_ti_[static_cast<std::size_t>(n_cand)] = ti_idx;
                            rev_term_dg_[static_cast<std::size_t>(n_cand)] = static_cast<u8>(dg);
                            rev_term_nidx_[static_cast<std::size_t>(n_cand)] = nidx;
                            rev_term_tot_[static_cast<std::size_t>(n_cand)] = ti_g.tot;
                            rev_term_w_[static_cast<std::size_t>(n_cand)] = wc;
                            ++n_cand;
                            sum_w += wc;
                        }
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
            const int chosen_dg = static_cast<int>(rev_term_dg_[static_cast<std::size_t>(ci)]);
            const u8 chosen_nidx = rev_term_nidx_[static_cast<std::size_t>(ci)];
            const u8 chosen_tot = rev_term_tot_[static_cast<std::size_t>(ci)];
            if (out_log_q_fb != nullptr) {
                log_q += std::log(rev_term_w_[static_cast<std::size_t>(ci)]) - std::log(sum_w);
            }

            int cur_dg = chosen_dg;
            for (int r = dag.n_layers - 1; r >= 0; --r) {
                const int face = f_off + r;
                const u8 cap = eff_cap_[face];
                const double* const w0_r = w0_[face];
                const double* const w1_r = w1_[face];
                const u8* const d0_r = d0_[face];
                const u8* const d1_r = d1_[face];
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
                    const detail_v8_mwd::DoraVec& fp = fw[ep];
                    double w_edge = 0.0;
                    const double wt0 = w0_r[ec];
                    if (wt0 > 0.0) {
                        w_edge +=
                            detail_v8_mwd::dora_pred_sum(fp, cur_dg, static_cast<int>(d0_r[ec])) *
                            wt0;
                    }
                    const double wt1 = w1_r[ec];
                    if (wt1 > 0.0) {
                        w_edge +=
                            detail_v8_mwd::dora_pred_sum(fp, cur_dg, static_cast<int>(d1_r[ec])) *
                            wt1;
                    }
                    if (w_edge > 0.0) {
                        rev_edge_w_[static_cast<std::size_t>(n_e)] = w_edge;
                        rev_edge_pe_[static_cast<std::size_t>(n_e)] = pe;
                        ++n_e;
                        total_in += w_edge;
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
                const u8 ec = detail_v8_mwd::TargetPairDag::unpack_rev_count(chosen_pe);
                const u32 ep = detail_v8_mwd::TargetPairDag::unpack_rev_prev(chosen_pe);
                const detail_v8_mwd::DoraVec& fp = fw[ep];

                double sub_w[8] = {};
                int sub_red[8] = {};
                int sub_dp[8] = {};
                int n_sub = 0;
                double sub_tot = 0.0;
                const double wt0 = w0_r[ec];
                if (wt0 > 0.0) {
                    const int del = static_cast<int>(d0_r[ec]);
                    for (int dp = 0; dp < detail_v8_mwd::kNumDoraStates; ++dp) {
                        if (detail_v8_mwd::sat3_add(dp, del) == cur_dg) {
                            const double fval = fp[static_cast<std::size_t>(dp)] * wt0;
                            if (fval > 0.0) {
                                sub_w[n_sub] = fval;
                                sub_red[n_sub] = 0;
                                sub_dp[n_sub] = dp;
                                ++n_sub;
                                sub_tot += fval;
                            }
                        }
                    }
                }
                const double wt1 = w1_r[ec];
                if (wt1 > 0.0) {
                    const int del = static_cast<int>(d1_r[ec]);
                    for (int dp = 0; dp < detail_v8_mwd::kNumDoraStates; ++dp) {
                        if (detail_v8_mwd::sat3_add(dp, del) == cur_dg) {
                            const double fval = fp[static_cast<std::size_t>(dp)] * wt1;
                            if (fval > 0.0) {
                                sub_w[n_sub] = fval;
                                sub_red[n_sub] = 1;
                                sub_dp[n_sub] = dp;
                                ++n_sub;
                                sub_tot += fval;
                            }
                        }
                    }
                }
                if (n_sub == 0 || !(sub_tot > 0.0)) {
                    return false;
                }

                const int si = (n_sub == 1)
                    ? 0
                    : hydra3::v8_dfa::detail::sample_discrete(sub_w, n_sub, sub_tot, rng);
                out_h34[face] = ec;
                if (sub_red[si] != 0) {
                    assert(g < 3 && r == 4);
                    out_red_mask3 =
                        static_cast<u8>(out_red_mask3 | (1U << static_cast<unsigned>(g)));
                }
                if (out_log_q_fb != nullptr) {
                    log_q += std::log(sub_w[si]) - std::log(total_in);
                }
                v = ep;
                cur_dg = sub_dp[si];
            }
            assert(v == 0U && cur_dg == 0);
            cur_idx = chosen_nidx;
            cur_t += static_cast<int>(chosen_tot);
            cur_d = detail_v8_mwd::sat3_add(cur_d, chosen_dg);
        } else {
            const bool is_fast = nontarget_uses_fast_[static_cast<std::size_t>(g)];
            const auto* const f_grp = nontarget_f_dora_ptr(g);
            const auto* const z_g = f_grp + nontarget_term_off(aut, g);
            const hydra3::v8_dfa::TermInfo* const nt_terms = nontarget_terms(aut, g);
            const u16 q_end = nontarget_term_end(aut, g, rc_o_ - cur_t);

            constexpr int kMaxDoraTermCands =
                static_cast<int>(kMarkedSuitTermCap) * detail_v8_mwd::kNumDoraStates;
            u8 cand_q[kMaxDoraTermCands] = {};
            u8 cand_dg[kMaxDoraTermCands] = {};
            u8 cand_nidx[kMaxDoraTermCands] = {};
            double cand_w[kMaxDoraTermCands] = {};
            int n_cand = 0;
            double sum_w = 0.0;

            for (u16 q = 0U; q < q_end; ++q) {
                const auto& zq = z_g[q];
                if (zq[0] == 0.0 && zq[1] == 0.0 && zq[2] == 0.0 && zq[3] == 0.0) {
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
                const int nt = cur_t + static_cast<int>(ti.tot);
                const auto& dn = d_grp_dora_at(pos + 1, nidx, nt);
                for (int dg = 0; dg < detail_v8_mwd::kNumDoraStates; ++dg) {
                    const double zd = zq[static_cast<std::size_t>(dg)];
                    if (zd == 0.0) {
                        continue;
                    }
                    const int nd = detail_v8_mwd::sat3_add(cur_d, dg);
                    const double d_nxt = dn[static_cast<std::size_t>(nd)];
                    if (d_nxt > 0.0) {
                        const double wc = zd * d_nxt;
                        if (wc > 0.0) {
                            cand_q[n_cand] = static_cast<u8>(q);
                            cand_dg[n_cand] = static_cast<u8>(dg);
                            cand_nidx[n_cand] = nidx;
                            cand_w[n_cand] = wc;
                            ++n_cand;
                            sum_w += wc;
                        }
                    }
                }
            }
            if (n_cand == 0 || !(sum_w > 0.0)) {
                return false;
            }

            const int ci = hydra3::v8_dfa::detail::sample_discrete(cand_w, n_cand, sum_w, rng);
            const u8 q = cand_q[ci];
            const int dg = static_cast<int>(cand_dg[ci]);
            if (out_log_q_fb != nullptr) {
                log_q += std::log(cand_w[ci]) - std::log(sum_w);
            }

            if (is_fast) {
                if (g < 3) {
                    detail_v8_mwd::reverse_sample_dora_fast_table(
                        fast_dfa_->suit(),
                        g,
                        eff_cap_ + f_off,
                        w0_ + f_off,
                        w1_ + f_off,
                        d0_ + f_off,
                        d1_ + f_off,
                        f_grp,
                        q,
                        dg,
                        rng,
                        out_h34 + f_off,
                        out_red_mask3,
                        lq_ptr
                    );
                } else {
                    detail_v8_mwd::reverse_sample_dora_fast_table(
                        fast_dfa_->honor(),
                        g,
                        eff_cap_ + f_off,
                        w0_ + f_off,
                        w1_ + f_off,
                        d0_ + f_off,
                        d1_ + f_off,
                        f_grp,
                        q,
                        dg,
                        rng,
                        out_h34 + f_off,
                        out_red_mask3,
                        lq_ptr
                    );
                }
            } else {
                const u16 gm = detail_v8_mwd::group_mask(genbutsu_mask_, g);
                if (g < 3) {
                    detail_v8_mwd::reverse_sample_dora_table(
                        aut.suit(),
                        g,
                        eff_cap_ + f_off,
                        w0_ + f_off,
                        w1_ + f_off,
                        d0_ + f_off,
                        d1_ + f_off,
                        f_grp,
                        gm,
                        q,
                        dg,
                        rng,
                        out_h34 + f_off,
                        out_red_mask3,
                        lq_ptr
                    );
                } else {
                    detail_v8_mwd::reverse_sample_dora_table(
                        aut.honor(),
                        g,
                        eff_cap_ + f_off,
                        w0_ + f_off,
                        w1_ + f_off,
                        d0_ + f_off,
                        d1_ + f_off,
                        f_grp,
                        gm,
                        q,
                        dg,
                        rng,
                        out_h34 + f_off,
                        out_red_mask3,
                        lq_ptr
                    );
                }
            }
            cur_idx = cand_nidx[ci];
            cur_t += static_cast<int>(nt_terms[q].tot);
            cur_d = detail_v8_mwd::sat3_add(cur_d, dg);
        }
    }

    if (out_log_q_fb != nullptr) {
        *out_log_q_fb = log_q;
    }
    return true;
}

inline double MarkedDoraWorkspace::eval_log_q_forced_hv(
    const MarkedGenbutsuAutomaton& aut,
    const u8 h34[kTileFaces],
    u8 red_mask3
) const noexcept {
    if (!prepared_ || !has_forced_hv_ || h34 == nullptr) {
        return detail_v8_mwd::kNegInf;
    }
    if ((red_mask3 & ~0x7U) != 0U) {
        return detail_v8_mwd::kNegInf;
    }

    int tot = 0;
    int d_tot = static_cast<int>(d_meld_);
    double log_w_hat = 0.0;
    for (int t = 0; t < kTileFaces; ++t) {
        const u8 c = h34[t];
        if (c > orig_cap_[t]) {
            return detail_v8_mwd::kNegInf;
        }
        tot += static_cast<int>(c);
        if (c > 0U) {
            d_tot += static_cast<int>(dora_mult34_[t]) * static_cast<int>(c);
            log_w_hat += static_cast<double>(c) * (lb_[t] - log_scale_forced_) +
                (include_copy_mult_ ? hydra3::v8_dfa::detail::kLogBinom[avail_clamped_[t]][c]
                                    : 0.0);
        }
    }
    if (tot != rc_o_) {
        return detail_v8_mwd::kNegInf;
    }

    for (int m = 0; m < 3; ++m) {
        const bool has_red = ((red_mask3 >> static_cast<unsigned>(m)) & 1U) != 0U;
        const bool unseen_red = ((eff_red_mask3_ >> static_cast<unsigned>(m)) & 1U) != 0U;
        const int f_m = detail_v8_mwd::kRedFaces[m];
        const int x = static_cast<int>(h34[f_m]);
        const int r_m = static_cast<int>(avail_clamped_[f_m]);
        if (!unseen_red) {
            if (has_red) {
                return detail_v8_mwd::kNegInf;
            }
            continue;
        }
        if (x == 0) {
            if (has_red) {
                return detail_v8_mwd::kNegInf;
            }
            continue;
        }
        if (has_red) {
            if (!std::isfinite(delta_red_)) {
                return detail_v8_mwd::kNegInf;
            }
            ++d_tot;
            log_w_hat += std::log(static_cast<double>(x) / static_cast<double>(r_m)) + delta_red_;
        } else {
            if (x >= r_m) {
                return detail_v8_mwd::kNegInf;
            }
            log_w_hat += std::log(static_cast<double>(r_m - x) / static_cast<double>(r_m));
        }
    }

    if (d_tot < 3) {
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
    return log_w_hat - log_z_forced_hv_hat_;
}

inline const detail_v8_mwd::TargetPairDag& MarkedDoraWorkspace::active_dag(int pos) const noexcept {
    return (external_dags_ != nullptr) ? external_dags_[static_cast<std::size_t>(pos)]
                                       : target_dags_[static_cast<std::size_t>(pos)];
}

inline u16 MarkedDoraWorkspace::nontarget_term_off(
    const MarkedGenbutsuAutomaton& aut,
    int g
) const noexcept {
    if (nontarget_uses_fast_[static_cast<std::size_t>(g)]) {
        return (g < 3) ? fast_dfa_->suit().layer_off[kSuitRanks]
                       : fast_dfa_->honor().layer_off[kHonorFaces];
    }
    return (g < 3) ? aut.suit().layer_off[kSuitRanks] : aut.honor().layer_off[kHonorFaces];
}

inline const hydra3::v8_dfa::TermInfo* MarkedDoraWorkspace::nontarget_terms(
    const MarkedGenbutsuAutomaton& aut,
    int g
) const noexcept {
    if (nontarget_uses_fast_[static_cast<std::size_t>(g)]) {
        return (g < 3) ? fast_dfa_->suit().terms : fast_dfa_->honor().terms;
    }
    return (g < 3) ? aut.suit().terms : aut.honor().terms;
}

inline u16 MarkedDoraWorkspace::nontarget_term_end(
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
}  // namespace hydra3::v8_joint_dfa
