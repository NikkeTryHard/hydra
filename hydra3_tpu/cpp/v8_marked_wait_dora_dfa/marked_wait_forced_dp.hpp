#pragma once

namespace hydra3::v8_joint_dfa {
inline bool MarkedWaitPartitionWorkspace::run_forced_tropical_max_dp(
    const MarkedGenbutsuAutomaton& aut,
    u8 out_usable_cap[kTileFaces],
    double& out_max_log_w
) {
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

    if (suit_f_forced_.size() < static_cast<std::size_t>(3U * kMarkedSuitStateCap)) {
        suit_f_forced_.resize(static_cast<std::size_t>(3U * kMarkedSuitStateCap), 0.0);
    }

    for (int pos = n_target_; pos < 4; ++pos) {
        const int g = perm_[pos];
        const int f_off = detail_v8_mwd::group_face_offset(g);
        if (nontarget_uses_fast_[static_cast<std::size_t>(g)]) {
            if (g < 3) {
                fast_dfa_->suit().forward_tropical_max(
                    orig_cap_ + f_off,
                    log_w + f_off,
                    rc_o_,
                    suit_f_forced_.data() + static_cast<std::size_t>(g) * kMarkedSuitStateCap
                );
            } else {
                fast_dfa_->honor()
                    .forward_tropical_max(orig_cap_ + f_off, log_w + f_off, rc_o_, hon_f_forced_);
            }
        } else {
            const u16 gm = detail_v8_mwd::group_mask(genbutsu_mask_, g);
            if (g < 3) {
                aut.suit().forward_tropical_max(
                    orig_cap_ + f_off,
                    log_w + f_off,
                    gm,
                    rc_o_,
                    suit_f_forced_.data() + static_cast<std::size_t>(g) * kMarkedSuitStateCap
                );
            } else {
                aut.honor().forward_tropical_max(
                    orig_cap_ + f_off,
                    log_w + f_off,
                    gm,
                    rc_o_,
                    hon_f_forced_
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
                orig_cap_ + f_off,
                detail_v8_mwd::group_mask(genbutsu_mask_, g),
                detail_v8_mwd::group_mask(gp_mask_, g),
                rc_o_,
                pair_map_
            );
        }
        const auto& dag = active_dag(pos);
        auto& fm = target_fwd_w_[static_cast<std::size_t>(pos)];
        fm.assign(dag.num_states(), detail_v8_mwd::kNegInf);
        fm[0] = 0.0;
        for (int r = 0; r < dag.n_layers; ++r) {
            const int face = f_off + r;
            const int cap = static_cast<int>(orig_cap_[face]);
            const u32 u_beg = dag.layer_off[static_cast<std::size_t>(r)];
            const u32 u_end = dag.layer_off[static_cast<std::size_t>(r + 1)];
            for (u32 ui = u_beg; ui < u_end; ++ui) {
                const double fu = fm[ui];
                if (fu == detail_v8_mwd::kNegInf) {
                    continue;
                }
                const auto& row = dag.fwd[ui];
                for (int c = 0; c <= cap; ++c) {
                    const u32 ni = row[static_cast<std::size_t>(c)];
                    if (ni != detail_v8_mwd::kInvalidPair &&
                        log_w[face][c] > detail_v8_mwd::kNegInf) {
                        const double cand = fu + log_w[face][c];
                        if (cand > fm[ni]) {
                            fm[ni] = cand;
                        }
                    }
                }
            }
        }
    }

    std::vector<double> f_trop(5U * kDGrpPosStride, detail_v8_mwd::kNegInf);
    auto ft_at = [&](int pos, int idx, int t) -> double& {
        return f_trop
            [static_cast<std::size_t>(pos) * kDGrpPosStride +
             static_cast<std::size_t>(idx) * static_cast<std::size_t>(kMaxConcealed + 1) +
             static_cast<std::size_t>(t)];
    };
    const u8 init_agg = allow_chii_ ? 0U : 3U;
    const u8 init_idx = detail_v8_mwd::kAggFlip.to_idx[init_agg][0];
    ft_at(0, init_idx, 0) = 0.0;

    const int cmode = allow_chii_ ? 1 : 0;
    for (int pos = 0; pos < 4; ++pos) {
        const int g = perm_[pos];
        const hydra3::v8_dfa::TermInfo* const terms =
            (g < 3) ? aut.suit().terms : aut.honor().terms;
        if (pos < n_target_) {
            const auto& dag = active_dag(pos);
            const auto& fm = target_fwd_w_[static_cast<std::size_t>(pos)];
            const u32 t_beg = dag.term_begin();
            const u32 t_end = dag.term_end();
            for (int idx = 0; idx < detail_v8_mwd::kNumAggFlip; ++idx) {
                const u8 agg_g = detail_v8_mwd::kAggFlip.agg_g[static_cast<std::size_t>(idx)];
                if (!allow_chii_ && (agg_g % 4U) != 3U) {
                    continue;
                }
                const u8 agg_gp = detail_v8_mwd::kAggFlip.agg_gp[static_cast<std::size_t>(idx)];
                for (int t = 0; t <= rc_o_; ++t) {
                    const double base = ft_at(pos, idx, t);
                    if (base == detail_v8_mwd::kNegInf) {
                        continue;
                    }
                    for (u32 ti_idx = t_beg; ti_idx < t_end; ++ti_idx) {
                        const double zv = fm[ti_idx];
                        if (zv == detail_v8_mwd::kNegInf) {
                            continue;
                        }
                        const u32 pk = dag.state_pairs[ti_idx];
                        const hydra3::v8_dfa::TermInfo ti_g = terms[static_cast<u16>(pk >> 16U)];
                        const int nt = t + static_cast<int>(ti_g.tot);
                        if (nt > rc_o_) {
                            continue;
                        }
                        const u8 na_g = aut.fwd_agg(cmode, agg_g, ti_g.std_cls, ti_g.chii_cls);
                        if (na_g == kMarkedAggBothDead) {
                            continue;
                        }
                        const hydra3::v8_dfa::TermInfo ti_gp =
                            terms[static_cast<u16>(pk & 0xFFFFU)];
                        const u8 na_gp = aut.fwd_agg(cmode, agg_gp, ti_gp.std_cls, ti_gp.chii_cls);
                        const u8 nidx = detail_v8_mwd::lookup_agg_flip_idx(na_g, na_gp);
                        const double cand = base + zv;
                        if (cand > ft_at(pos + 1, nidx, nt)) {
                            ft_at(pos + 1, nidx, nt) = cand;
                        }
                    }
                }
            }
        } else {
            const bool is_fast = nontarget_uses_fast_[static_cast<std::size_t>(g)];
            const double* const f_grp = (g < 3)
                ? (suit_f_forced_.data() + static_cast<std::size_t>(g) * kMarkedSuitStateCap)
                : hon_f_forced_;
            const double* const z_g = f_grp + nontarget_term_off(aut, g);
            const hydra3::v8_dfa::TermInfo* const nt_terms = nontarget_terms(aut, g);
            const u16 q_end = nontarget_term_end(aut, g, rc_o_);
            for (int idx = 0; idx < detail_v8_mwd::kNumAggFlip; ++idx) {
                if (detail_v8_mwd::kAggFlip.flipped[static_cast<std::size_t>(idx)] == 0U) {
                    continue;
                }
                const u8 agg_g = detail_v8_mwd::kAggFlip.agg_g[static_cast<std::size_t>(idx)];
                if (!allow_chii_ && (agg_g % 4U) != 3U) {
                    continue;
                }
                const u8 agg_gp = detail_v8_mwd::kAggFlip.agg_gp[static_cast<std::size_t>(idx)];
                for (int t = 0; t <= rc_o_; ++t) {
                    const double base = ft_at(pos, idx, t);
                    if (base == detail_v8_mwd::kNegInf) {
                        continue;
                    }
                    for (u16 q = 0U; q < q_end; ++q) {
                        if (z_g[q] == detail_v8_mwd::kNegInf) {
                            continue;
                        }
                        const hydra3::v8_dfa::TermInfo ti = nt_terms[q];
                        const int nt = t + static_cast<int>(ti.tot);
                        if (nt > rc_o_) {
                            break;
                        }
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
                        if (detail_v8_mwd::kAggFlip.flipped[nidx] != 0U) {
                            const double cand = base + z_g[q];
                            if (cand > ft_at(pos + 1, nidx, nt)) {
                                ft_at(pos + 1, nidx, nt) = cand;
                            }
                        }
                    }
                }
            }
        }
    }

    double max_sc = detail_v8_mwd::kNegInf;
    for (int idx = 0; idx < detail_v8_mwd::kNumAggFlip; ++idx) {
        const u8 ag = detail_v8_mwd::kAggFlip.agg_g[static_cast<std::size_t>(idx)];
        const u8 agp = detail_v8_mwd::kAggFlip.agg_gp[static_cast<std::size_t>(idx)];
        if (hydra3::v8_joint_dfa::detail::is_marked_agg_accepting(ag, allow_chii_) &&
            !hydra3::v8_joint_dfa::detail::is_marked_agg_accepting(agp, allow_chii_)) {
            const double v = ft_at(4, idx, rc_o_);
            if (v > max_sc) {
                max_sc = v;
            }
        }
    }

    double max_koku = detail_v8_mwd::kNegInf;
    bool koku_13_live = false;
    bool koku_m_live[13] = {};
    if (allow_koku_) {
        int zero_cnt = 0;
        int missing = -1;
        for (int i = 0; i < 13; ++i) {
            if (orig_cap_[hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)]] == 0U) {
                ++zero_cnt;
                missing = i;
            }
        }
        if (zero_cnt == 0 && (genbutsu_mask_ & kOrphanBitMask) == 0ULL &&
            (req_eff_mask_ & kOrphanBitMask) != 0ULL) {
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
                if (((genbutsu_mask_ >> static_cast<unsigned>(mf)) & 1ULL) != 0ULL ||
                    ((req_eff_mask_ >> static_cast<unsigned>(mf)) & 1ULL) == 0ULL) {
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
        std::vector<u8> grp_live(5U * kDGrpPosStride, 0U);
        auto gl_at = [&](int pos, int idx, int t) -> u8& {
            return grp_live
                [static_cast<std::size_t>(pos) * kDGrpPosStride +
                 static_cast<std::size_t>(idx) * static_cast<std::size_t>(kMaxConcealed + 1) +
                 static_cast<std::size_t>(t)];
        };
        for (int idx = 0; idx < detail_v8_mwd::kNumAggFlip; ++idx) {
            const u8 ag = detail_v8_mwd::kAggFlip.agg_g[static_cast<std::size_t>(idx)];
            const u8 agp = detail_v8_mwd::kAggFlip.agg_gp[static_cast<std::size_t>(idx)];
            if (hydra3::v8_joint_dfa::detail::is_marked_agg_accepting(ag, allow_chii_) &&
                !hydra3::v8_joint_dfa::detail::is_marked_agg_accepting(agp, allow_chii_) &&
                ft_at(4, idx, rc_o_) > detail_v8_mwd::kNegInf) {
                gl_at(4, idx, rc_o_) = 1U;
            }
        }

        for (int pos = 3; pos >= 0; --pos) {
            const int g = perm_[pos];
            const int f_off = detail_v8_mwd::group_face_offset(g);
            const hydra3::v8_dfa::TermInfo* const terms =
                (g < 3) ? aut.suit().terms : aut.honor().terms;
            if (pos >= n_target_) {
                const bool is_fast = nontarget_uses_fast_[static_cast<std::size_t>(g)];
                const double* const f_grp = (g < 3)
                    ? (suit_f_forced_.data() + static_cast<std::size_t>(g) * kMarkedSuitStateCap)
                    : hon_f_forced_;
                const double* const z_g = f_grp + nontarget_term_off(aut, g);
                const hydra3::v8_dfa::TermInfo* const nt_terms = nontarget_terms(aut, g);
                const u16 q_end = nontarget_term_end(aut, g, rc_o_);
                bool term_live[kMarkedSuitTermCap] = {};
                for (int idx = 0; idx < detail_v8_mwd::kNumAggFlip; ++idx) {
                    if (detail_v8_mwd::kAggFlip.flipped[static_cast<std::size_t>(idx)] == 0U) {
                        continue;
                    }
                    const u8 agg_g = detail_v8_mwd::kAggFlip.agg_g[static_cast<std::size_t>(idx)];
                    if (!allow_chii_ && (agg_g % 4U) != 3U) {
                        continue;
                    }
                    const u8 agg_gp = detail_v8_mwd::kAggFlip.agg_gp[static_cast<std::size_t>(idx)];
                    for (int t = 0; t <= rc_o_; ++t) {
                        if (ft_at(pos, idx, t) == detail_v8_mwd::kNegInf) {
                            continue;
                        }
                        for (u16 q = 0U; q < q_end; ++q) {
                            if (z_g[q] == detail_v8_mwd::kNegInf) {
                                continue;
                            }
                            const hydra3::v8_dfa::TermInfo ti = nt_terms[q];
                            const int nt = t + static_cast<int>(ti.tot);
                            if (nt > rc_o_) {
                                break;
                            }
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
                            if (gl_at(pos + 1, nidx, nt) != 0U) {
                                gl_at(pos, idx, t) = 1U;
                                term_live[q] = true;
                            }
                        }
                    }
                }
                if (is_fast) {
                    if (g < 3) {
                        fast_dfa_->suit().backward_usable_caps(
                            orig_cap_ + f_off,
                            f_grp,
                            term_live,
                            rc_o_,
                            out_usable_cap + f_off
                        );
                    } else {
                        fast_dfa_->honor().backward_usable_caps(
                            orig_cap_ + f_off,
                            f_grp,
                            term_live,
                            rc_o_,
                            out_usable_cap + f_off
                        );
                    }
                } else {
                    const u16 gm = detail_v8_mwd::group_mask(genbutsu_mask_, g);
                    if (g < 3) {
                        aut.suit().backward_usable_caps(
                            orig_cap_ + f_off,
                            f_grp,
                            term_live,
                            gm,
                            rc_o_,
                            out_usable_cap + f_off
                        );
                    } else {
                        aut.honor().backward_usable_caps(
                            orig_cap_ + f_off,
                            f_grp,
                            term_live,
                            gm,
                            rc_o_,
                            out_usable_cap + f_off
                        );
                    }
                }
            } else {
                const auto& dag = active_dag(pos);
                const auto& fm = target_fwd_w_[static_cast<std::size_t>(pos)];
                std::vector<u8> state_live(dag.num_states(), 0U);
                const u32 t_beg = dag.term_begin();
                const u32 t_end = dag.term_end();
                for (int idx = 0; idx < detail_v8_mwd::kNumAggFlip; ++idx) {
                    const u8 agg_g = detail_v8_mwd::kAggFlip.agg_g[static_cast<std::size_t>(idx)];
                    if (!allow_chii_ && (agg_g % 4U) != 3U) {
                        continue;
                    }
                    const u8 agg_gp = detail_v8_mwd::kAggFlip.agg_gp[static_cast<std::size_t>(idx)];
                    for (int t = 0; t <= rc_o_; ++t) {
                        if (ft_at(pos, idx, t) == detail_v8_mwd::kNegInf) {
                            continue;
                        }
                        for (u32 ti_idx = t_beg; ti_idx < t_end; ++ti_idx) {
                            if (fm[ti_idx] == detail_v8_mwd::kNegInf) {
                                continue;
                            }
                            const u32 pk = dag.state_pairs[ti_idx];
                            const hydra3::v8_dfa::TermInfo ti_g =
                                terms[static_cast<u16>(pk >> 16U)];
                            const int nt = t + static_cast<int>(ti_g.tot);
                            if (nt > rc_o_) {
                                continue;
                            }
                            const u8 na_g = aut.fwd_agg(cmode, agg_g, ti_g.std_cls, ti_g.chii_cls);
                            if (na_g == kMarkedAggBothDead) {
                                continue;
                            }
                            const hydra3::v8_dfa::TermInfo ti_gp =
                                terms[static_cast<u16>(pk & 0xFFFFU)];
                            const u8 na_gp =
                                aut.fwd_agg(cmode, agg_gp, ti_gp.std_cls, ti_gp.chii_cls);
                            const u8 nidx = detail_v8_mwd::lookup_agg_flip_idx(na_g, na_gp);
                            if (gl_at(pos + 1, nidx, nt) != 0U) {
                                gl_at(pos, idx, t) = 1U;
                                state_live[ti_idx] = 1U;
                            }
                        }
                    }
                }
                for (int r = dag.n_layers - 1; r >= 0; --r) {
                    const int face = f_off + r;
                    const int cap = static_cast<int>(orig_cap_[face]);
                    const u32 u_beg = dag.layer_off[static_cast<std::size_t>(r)];
                    const u32 u_end = dag.layer_off[static_cast<std::size_t>(r + 1)];
                    u8 max_c = out_usable_cap[face];
                    for (u32 ui = u_beg; ui < u_end; ++ui) {
                        if (fm[ui] == detail_v8_mwd::kNegInf) {
                            continue;
                        }
                        const auto& row = dag.fwd[ui];
                        u8 u_lv = 0U;
                        for (int c = 0; c <= cap; ++c) {
                            const u32 ni = row[static_cast<std::size_t>(c)];
                            if (ni != detail_v8_mwd::kInvalidPair && state_live[ni] != 0U) {
                                u_lv = 1U;
                                if (static_cast<u8>(c) > max_c) {
                                    max_c = static_cast<u8>(c);
                                }
                            }
                        }
                        state_live[ui] = u_lv;
                    }
                    out_usable_cap[face] = max_c;
                }
            }
        }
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
}  // namespace hydra3::v8_joint_dfa
