#pragma once

namespace hydra3::v8_joint_dfa {
inline bool MarkedDoraWorkspace::run_forced_hv_tropical_max_dp(
    const MarkedGenbutsuAutomaton& aut,
    u8 out_usable_cap[kTileFaces],
    double& out_max_log_w
) {
    constexpr detail_v8_mwd::DoraVec kNegVec = {{
        detail_v8_mwd::kNegInf,
        detail_v8_mwd::kNegInf,
        detail_v8_mwd::kNegInf,
        detail_v8_mwd::kNegInf,
    }};
    double log_w0[kTileFaces][5];
    double log_w1[kTileFaces][5];
    u8 d0_u[kTileFaces][5];
    u8 d1_u[kTileFaces][5];
    build_unscaled_log_weights(log_w0, log_w1, d0_u, d1_u);

    u8 eff_orig[kTileFaces] = {};
    for (int t = 0; t < kTileFaces; ++t) {
        u8 mc = 0U;
        for (int c = 1; c <= 4; ++c) {
            if (log_w0[t][c] > detail_v8_mwd::kNegInf || log_w1[t][c] > detail_v8_mwd::kNegInf) {
                mc = static_cast<u8>(c);
            }
        }
        eff_orig[t] = mc;
    }

    if (hon_f_dora_buf_.size() < kMarkedHonorStateCap) {
        hon_f_dora_buf_.resize(kMarkedHonorStateCap);
    }

    for (int pos = n_target_; pos < 4; ++pos) {
        const int g = perm_[pos];
        const int f_off = detail_v8_mwd::group_face_offset(g);
        if (nontarget_uses_fast_[static_cast<std::size_t>(g)]) {
            if (g < 3) {
                forward_tropical_dora_fast_table(
                    fast_dfa_->suit(),
                    eff_orig + f_off,
                    log_w0 + f_off,
                    log_w1 + f_off,
                    d0_u + f_off,
                    d1_u + f_off,
                    rc_o_,
                    nontarget_f_dora_ptr(g)
                );
            } else {
                forward_tropical_dora_fast_table(
                    fast_dfa_->honor(),
                    eff_orig + f_off,
                    log_w0 + f_off,
                    log_w1 + f_off,
                    d0_u + f_off,
                    d1_u + f_off,
                    rc_o_,
                    hon_f_dora_buf_.data()
                );
            }
        } else {
            const u16 gm = detail_v8_mwd::group_mask(genbutsu_mask_, g);
            if (g < 3) {
                forward_tropical_dora_table(
                    aut.suit(),
                    eff_orig + f_off,
                    log_w0 + f_off,
                    log_w1 + f_off,
                    d0_u + f_off,
                    d1_u + f_off,
                    gm,
                    rc_o_,
                    nontarget_f_dora_ptr(g)
                );
            } else {
                forward_tropical_dora_table(
                    aut.honor(),
                    eff_orig + f_off,
                    log_w0 + f_off,
                    log_w1 + f_off,
                    d0_u + f_off,
                    d1_u + f_off,
                    gm,
                    rc_o_,
                    hon_f_dora_buf_.data()
                );
            }
        }
    }

    std::array<std::vector<detail_v8_mwd::DoraVec>, 4> dag_trop{};
    for (int pos = 0; pos < n_target_; ++pos) {
        const int g = perm_[pos];
        const int f_off = detail_v8_mwd::group_face_offset(g);
        if (external_dags_ == nullptr) {
            target_dags_[static_cast<std::size_t>(pos)].build(
                aut,
                g,
                eff_orig + f_off,
                detail_v8_mwd::group_mask(genbutsu_mask_, g),
                detail_v8_mwd::group_mask(gp_mask_, g),
                rc_o_,
                pair_map_
            );
        }
        const auto& dag = active_dag(pos);
        auto& fm = dag_trop[static_cast<std::size_t>(pos)];
        fm.assign(dag.num_states(), kNegVec);
        fm[0] = detail_v8_mwd::DoraVec{
            {0.0, detail_v8_mwd::kNegInf, detail_v8_mwd::kNegInf, detail_v8_mwd::kNegInf}
        };
        for (int r = 0; r < dag.n_layers; ++r) {
            const int face = f_off + r;
            const int cap = static_cast<int>(eff_orig[face]);
            const u32 u_beg = dag.layer_off[static_cast<std::size_t>(r)];
            const u32 u_end = dag.layer_off[static_cast<std::size_t>(r + 1)];
            for (u32 ui = u_beg; ui < u_end; ++ui) {
                const auto& fu = fm[ui];
                if (fu[0] == detail_v8_mwd::kNegInf && fu[1] == detail_v8_mwd::kNegInf &&
                    fu[2] == detail_v8_mwd::kNegInf && fu[3] == detail_v8_mwd::kNegInf) {
                    continue;
                }
                const auto& row = dag.fwd[ui];
                for (int c = 0; c <= cap; ++c) {
                    const u32 ni = row[static_cast<std::size_t>(c)];
                    if (ni == detail_v8_mwd::kInvalidPair) {
                        continue;
                    }
                    if (log_w0[face][c] > detail_v8_mwd::kNegInf) {
                        const int del = static_cast<int>(d0_u[face][c]);
                        for (int d = 0; d < detail_v8_mwd::kNumDoraStates; ++d) {
                            if (fu[static_cast<std::size_t>(d)] > detail_v8_mwd::kNegInf) {
                                const int nd = detail_v8_mwd::sat3_add(d, del);
                                const double cand =
                                    fu[static_cast<std::size_t>(d)] + log_w0[face][c];
                                if (cand > fm[ni][static_cast<std::size_t>(nd)]) {
                                    fm[ni][static_cast<std::size_t>(nd)] = cand;
                                }
                            }
                        }
                    }
                    if (log_w1[face][c] > detail_v8_mwd::kNegInf) {
                        const int del = static_cast<int>(d1_u[face][c]);
                        for (int d = 0; d < detail_v8_mwd::kNumDoraStates; ++d) {
                            if (fu[static_cast<std::size_t>(d)] > detail_v8_mwd::kNegInf) {
                                const int nd = detail_v8_mwd::sat3_add(d, del);
                                const double cand =
                                    fu[static_cast<std::size_t>(d)] + log_w1[face][c];
                                if (cand > fm[ni][static_cast<std::size_t>(nd)]) {
                                    fm[ni][static_cast<std::size_t>(nd)] = cand;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    std::vector<detail_v8_mwd::DoraVec> f_trop(5U * kDGrpPosStride, kNegVec);
    auto ft_at = [&](int pos, int idx, int t) -> detail_v8_mwd::DoraVec& {
        return f_trop
            [static_cast<std::size_t>(pos) * kDGrpPosStride +
             static_cast<std::size_t>(idx) * static_cast<std::size_t>(kMaxConcealed + 1) +
             static_cast<std::size_t>(t)];
    };
    const u8 init_agg = allow_chii_ ? 0U : 3U;
    const u8 init_idx = detail_v8_mwd::kAggFlip.to_idx[init_agg][0];
    ft_at(0, init_idx, 0)[static_cast<std::size_t>(d_init_)] = 0.0;

    const int cmode = allow_chii_ ? 1 : 0;
    for (int pos = 0; pos < 4; ++pos) {
        const int g = perm_[pos];
        const hydra3::v8_dfa::TermInfo* const terms =
            (g < 3) ? aut.suit().terms : aut.honor().terms;
        if (pos < n_target_) {
            const auto& dag = active_dag(pos);
            const auto& fm = dag_trop[static_cast<std::size_t>(pos)];
            const u32 t_beg = dag.term_begin();
            const u32 t_end = dag.term_end();
            for (int idx = 0; idx < detail_v8_mwd::kNumAggFlip; ++idx) {
                const u8 agg_g = detail_v8_mwd::kAggFlip.agg_g[static_cast<std::size_t>(idx)];
                if (!allow_chii_ && (agg_g % 4U) != 3U) {
                    continue;
                }
                const u8 agg_gp = detail_v8_mwd::kAggFlip.agg_gp[static_cast<std::size_t>(idx)];
                for (int t = 0; t <= rc_o_; ++t) {
                    const auto& base = ft_at(pos, idx, t);
                    if (base[0] == detail_v8_mwd::kNegInf && base[1] == detail_v8_mwd::kNegInf &&
                        base[2] == detail_v8_mwd::kNegInf && base[3] == detail_v8_mwd::kNegInf) {
                        continue;
                    }
                    for (u32 ti_idx = t_beg; ti_idx < t_end; ++ti_idx) {
                        const auto& zv = fm[ti_idx];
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
                        auto& dst = ft_at(pos + 1, nidx, nt);
                        for (int d1 = 0; d1 < detail_v8_mwd::kNumDoraStates; ++d1) {
                            if (base[static_cast<std::size_t>(d1)] == detail_v8_mwd::kNegInf) {
                                continue;
                            }
                            for (int d2 = 0; d2 < detail_v8_mwd::kNumDoraStates; ++d2) {
                                if (zv[static_cast<std::size_t>(d2)] == detail_v8_mwd::kNegInf) {
                                    continue;
                                }
                                const int nd = detail_v8_mwd::sat3_add(d1, d2);
                                const double cand = base[static_cast<std::size_t>(d1)] +
                                    zv[static_cast<std::size_t>(d2)];
                                if (cand > dst[static_cast<std::size_t>(nd)]) {
                                    dst[static_cast<std::size_t>(nd)] = cand;
                                }
                            }
                        }
                    }
                }
            }
        } else {
            const bool is_fast = nontarget_uses_fast_[static_cast<std::size_t>(g)];
            const auto* const f_grp = nontarget_f_dora_ptr(g);
            const auto* const z_g = f_grp + nontarget_term_off(aut, g);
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
                    const auto& base = ft_at(pos, idx, t);
                    if (base[0] == detail_v8_mwd::kNegInf && base[1] == detail_v8_mwd::kNegInf &&
                        base[2] == detail_v8_mwd::kNegInf && base[3] == detail_v8_mwd::kNegInf) {
                        continue;
                    }
                    for (u16 q = 0U; q < q_end; ++q) {
                        const auto& zv = z_g[q];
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
                        if (detail_v8_mwd::kAggFlip.flipped[nidx] == 0U) {
                            continue;
                        }
                        auto& dst = ft_at(pos + 1, nidx, nt);
                        for (int d1 = 0; d1 < detail_v8_mwd::kNumDoraStates; ++d1) {
                            if (base[static_cast<std::size_t>(d1)] == detail_v8_mwd::kNegInf) {
                                continue;
                            }
                            for (int d2 = 0; d2 < detail_v8_mwd::kNumDoraStates; ++d2) {
                                if (zv[static_cast<std::size_t>(d2)] == detail_v8_mwd::kNegInf) {
                                    continue;
                                }
                                const int nd = detail_v8_mwd::sat3_add(d1, d2);
                                const double cand = base[static_cast<std::size_t>(d1)] +
                                    zv[static_cast<std::size_t>(d2)];
                                if (cand > dst[static_cast<std::size_t>(nd)]) {
                                    dst[static_cast<std::size_t>(nd)] = cand;
                                }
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
            const double v = ft_at(4, idx, rc_o_)[3];
            if (v > max_sc) {
                max_sc = v;
            }
        }
    }

    double max_koku = detail_v8_mwd::kNegInf;
    bool koku_13_live = false;
    bool koku_m_live[13] = {};
    if (allow_koku_) {
        int sum_all_dm = 0;
        int dm_o[13];
        int zero_cnt = 0;
        int missing = -1;
        for (int i = 0; i < 13; ++i) {
            const int f = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)];
            dm_o[i] = static_cast<int>(dora_mult34_[f]);
            sum_all_dm += dm_o[i];
            if (eff_orig[f] == 0U) {
                ++zero_cnt;
                missing = i;
            }
        }
        if (zero_cnt == 0 && (genbutsu_mask_ & kOrphanBitMask) == 0ULL &&
            (req_eff_mask_ & kOrphanBitMask) != 0ULL &&
            (static_cast<int>(d_meld_) + sum_all_dm) >= 3) {
            double s0 = 0.0;
            for (int i = 0; i < 13; ++i) {
                s0 += log_w0[hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)]][1];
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
                    if ((static_cast<int>(d_meld_) + sum_all_dm - dm_o[m] + dm_o[p]) < 3) {
                        continue;
                    }
                    const int pf = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(p)];
                    if (eff_orig[pf] >= 2U) {
                        double s = log_w0[pf][2];
                        for (int j = 0; j < 13; ++j) {
                            if (j != m && j != p) {
                                s += log_w0
                                    [hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(j)]][1];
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

    // Backward live-state sweep over (idx, t, d) to tighten out_usable_cap so unused
    // high-theta faces cannot overflow exp(lb - log_scale_forced_).
    std::memset(out_usable_cap, 0, kTileFaces);
    if (max_sc > detail_v8_mwd::kNegInf) {
        tighten_hv_usable_cap(
            aut,
            dag_trop,
            f_trop,
            log_w0,
            log_w1,
            d0_u,
            d1_u,
            eff_orig,
            out_usable_cap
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
                const u8 c_need = (eff_orig[f] >= 2U) ? 2U : 1U;
                if (c_need > out_usable_cap[f]) {
                    out_usable_cap[f] = c_need;
                }
            }
        }
    }
    return true;
}
}  // namespace hydra3::v8_joint_dfa
