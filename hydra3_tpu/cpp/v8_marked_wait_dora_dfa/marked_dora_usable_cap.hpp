#pragma once

namespace hydra3::v8_joint_dfa {
inline void MarkedDoraWorkspace::tighten_hv_usable_cap(
    const MarkedGenbutsuAutomaton& aut,
    const std::array<std::vector<detail_v8_mwd::DoraVec>, 4>& dag_trop,
    std::vector<detail_v8_mwd::DoraVec>& f_trop,
    const double log_w0[kTileFaces][5],
    const double log_w1[kTileFaces][5],
    const u8 d0_u[kTileFaces][5],
    const u8 d1_u[kTileFaces][5],
    const u8 eff_orig[kTileFaces],
    u8 out_usable_cap[kTileFaces]
) {
    auto ft_at = [&](int pos, int idx, int t) -> detail_v8_mwd::DoraVec& {
        return f_trop
            [static_cast<std::size_t>(pos) * kDGrpPosStride +
             static_cast<std::size_t>(idx) * static_cast<std::size_t>(kMaxConcealed + 1) +
             static_cast<std::size_t>(t)];
    };
    const int cmode = allow_chii_ ? 1 : 0;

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
            ft_at(4, idx, rc_o_)[3] > detail_v8_mwd::kNegInf) {
            gl_at(4, idx, rc_o_) = 8U;  // bit 3 -> d == 3
        }
    }

    for (int pos = 3; pos >= 0; --pos) {
        const int g = perm_[pos];
        const int f_off = detail_v8_mwd::group_face_offset(g);
        const hydra3::v8_dfa::TermInfo* const terms =
            (g < 3) ? aut.suit().terms : aut.honor().terms;
        if (pos >= n_target_) {
            const bool is_fast = nontarget_uses_fast_[static_cast<std::size_t>(g)];
            const auto* const f_grp = nontarget_f_dora_ptr(g);
            const auto* const z_g = f_grp + nontarget_term_off(aut, g);
            const hydra3::v8_dfa::TermInfo* const nt_terms = nontarget_terms(aut, g);
            const u16 q_end = nontarget_term_end(aut, g, rc_o_);
            u8 term_dmask[kMarkedSuitTermCap] = {};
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
                    for (u16 q = 0U; q < q_end; ++q) {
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
                        const u8 nxt_dm = gl_at(pos + 1, nidx, nt);
                        if (nxt_dm == 0U) {
                            continue;
                        }
                        const auto& zv = z_g[q];
                        for (int d1 = 0; d1 < detail_v8_mwd::kNumDoraStates; ++d1) {
                            if (base[static_cast<std::size_t>(d1)] == detail_v8_mwd::kNegInf) {
                                continue;
                            }
                            for (int d2 = 0; d2 < detail_v8_mwd::kNumDoraStates; ++d2) {
                                if (zv[static_cast<std::size_t>(d2)] == detail_v8_mwd::kNegInf) {
                                    continue;
                                }
                                const int nd = detail_v8_mwd::sat3_add(d1, d2);
                                if (((nxt_dm >> static_cast<unsigned>(nd)) & 1U) != 0U) {
                                    gl_at(pos, idx, t) = static_cast<u8>(
                                        gl_at(pos, idx, t) | (1U << static_cast<unsigned>(d1))
                                    );
                                    term_dmask[q] = static_cast<u8>(
                                        term_dmask[q] | (1U << static_cast<unsigned>(d2))
                                    );
                                }
                            }
                        }
                    }
                }
            }
            backward_usable_caps_dora_table(
                aut,
                g,
                eff_orig + f_off,
                log_w0 + f_off,
                log_w1 + f_off,
                d0_u + f_off,
                d1_u + f_off,
                f_grp,
                term_dmask,
                detail_v8_mwd::group_mask(genbutsu_mask_, g),
                out_usable_cap + f_off
            );
        } else {
            const auto& dag = active_dag(pos);
            const auto& fm = dag_trop[static_cast<std::size_t>(pos)];
            std::vector<u8> state_dmask(dag.num_states(), 0U);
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
                    for (u32 ti_idx = t_beg; ti_idx < t_end; ++ti_idx) {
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
                        const u8 nxt_dm = gl_at(pos + 1, nidx, nt);
                        if (nxt_dm == 0U) {
                            continue;
                        }
                        const auto& zv = fm[ti_idx];
                        for (int d1 = 0; d1 < detail_v8_mwd::kNumDoraStates; ++d1) {
                            if (base[static_cast<std::size_t>(d1)] == detail_v8_mwd::kNegInf) {
                                continue;
                            }
                            for (int d2 = 0; d2 < detail_v8_mwd::kNumDoraStates; ++d2) {
                                if (zv[static_cast<std::size_t>(d2)] == detail_v8_mwd::kNegInf) {
                                    continue;
                                }
                                const int nd = detail_v8_mwd::sat3_add(d1, d2);
                                if (((nxt_dm >> static_cast<unsigned>(nd)) & 1U) != 0U) {
                                    gl_at(pos, idx, t) = static_cast<u8>(
                                        gl_at(pos, idx, t) | (1U << static_cast<unsigned>(d1))
                                    );
                                    state_dmask[ti_idx] = static_cast<u8>(
                                        state_dmask[ti_idx] | (1U << static_cast<unsigned>(d2))
                                    );
                                }
                            }
                        }
                    }
                }
            }
            for (int r = dag.n_layers - 1; r >= 0; --r) {
                const int face = f_off + r;
                const int cap = static_cast<int>(eff_orig[face]);
                const u32 u_beg = dag.layer_off[static_cast<std::size_t>(r)];
                const u32 u_end = dag.layer_off[static_cast<std::size_t>(r + 1)];
                u8 max_c = out_usable_cap[face];
                for (u32 ui = u_beg; ui < u_end; ++ui) {
                    const auto& fu = fm[ui];
                    const auto& row = dag.fwd[ui];
                    u8 u_dm = 0U;
                    for (int c = 0; c <= cap; ++c) {
                        const u32 ni = row[static_cast<std::size_t>(c)];
                        if (ni == detail_v8_mwd::kInvalidPair || state_dmask[ni] == 0U) {
                            continue;
                        }
                        const u8 ndm = state_dmask[ni];
                        bool edge_live = false;
                        if (log_w0[face][c] > detail_v8_mwd::kNegInf) {
                            const int del = static_cast<int>(d0_u[face][c]);
                            for (int d = 0; d < detail_v8_mwd::kNumDoraStates; ++d) {
                                if (fu[static_cast<std::size_t>(d)] > detail_v8_mwd::kNegInf &&
                                    ((ndm >>
                                      static_cast<unsigned>(detail_v8_mwd::sat3_add(d, del))) &
                                     1U) != 0U) {
                                    u_dm = static_cast<u8>(u_dm | (1U << static_cast<unsigned>(d)));
                                    edge_live = true;
                                }
                            }
                        }
                        if (log_w1[face][c] > detail_v8_mwd::kNegInf) {
                            const int del = static_cast<int>(d1_u[face][c]);
                            for (int d = 0; d < detail_v8_mwd::kNumDoraStates; ++d) {
                                if (fu[static_cast<std::size_t>(d)] > detail_v8_mwd::kNegInf &&
                                    ((ndm >>
                                      static_cast<unsigned>(detail_v8_mwd::sat3_add(d, del))) &
                                     1U) != 0U) {
                                    u_dm = static_cast<u8>(u_dm | (1U << static_cast<unsigned>(d)));
                                    edge_live = true;
                                }
                            }
                        }
                        if (edge_live && static_cast<u8>(c) > max_c) {
                            max_c = static_cast<u8>(c);
                        }
                    }
                    state_dmask[ui] = u_dm;
                }
                out_usable_cap[face] = max_c;
            }
        }
    }
}

template <int kLayers, u16 kStateCap, u16 kFwdCap, u16 kMaxWidth, u16 kEdgeCap, u16 kTermCap>
inline void MarkedDoraWorkspace::backward_usable_caps_dora_impl(
    const hydra3::v8_joint_dfa::
        MarkedLayeredDfaTable<kLayers, kStateCap, kFwdCap, kMaxWidth, kEdgeCap, kTermCap>& tbl,
    const u8* cap_grp,
    const double (*lw0)[5],
    const double (*lw1)[5],
    const u8 (*d0_u)[5],
    const u8 (*d1_u)[5],
    const detail_v8_mwd::DoraVec* f_buf,
    const u8* term_dmask,
    u16 gm,
    u8* out_usable_cap
) const noexcept {
    u8 live[2][kMaxWidth] = {};
    const u16 term_end = tbl.layer_tot_end[kLayers][rc_o_];
    bool any_live = false;
    for (u16 q = 0U; q < term_end; ++q) {
        live[kLayers & 1][q] = term_dmask[q];
        if (term_dmask[q] != 0U) {
            any_live = true;
        }
    }
    if (!any_live) {
        return;
    }
    for (int r = kLayers - 1; r >= 0; --r) {
        const u16 prev_off = tbl.layer_off[r];
        const u16 prev_end = tbl.layer_tot_end[r][rc_o_];
        const u8* const curr_lv = live[(r + 1) & 1];
        u8* const prev_lv = live[r & 1];
        const detail_v8_mwd::DoraVec* const f_prev = f_buf + prev_off;
        const int cap = static_cast<int>(cap_grp[r]);
        const int g = static_cast<int>((gm >> static_cast<unsigned>(r)) & 1U);
        u8 max_c = out_usable_cap[r];
        for (u16 u = 0U; u < prev_end; ++u) {
            const auto& fu = f_prev[u];
            const int rem = rc_o_ - static_cast<int>(tbl.state_tot[prev_off + u]);
            const int cmax = (cap < rem) ? cap : rem;
            const u16* const row = tbl.fwd[prev_off + u][g];
            u8 u_dm = 0U;
            for (int c = 0; c <= cmax; ++c) {
                const u16 v = row[c];
                if (v == kMarkedDeadState || curr_lv[v] == 0U) {
                    continue;
                }
                const u8 ndm = curr_lv[v];
                bool edge_live = false;
                if (lw0[r][c] > detail_v8_mwd::kNegInf) {
                    const int del = static_cast<int>(d0_u[r][c]);
                    for (int d = 0; d < detail_v8_mwd::kNumDoraStates; ++d) {
                        if (fu[static_cast<std::size_t>(d)] > detail_v8_mwd::kNegInf &&
                            ((ndm >> static_cast<unsigned>(detail_v8_mwd::sat3_add(d, del))) &
                             1U) != 0U) {
                            u_dm = static_cast<u8>(u_dm | (1U << static_cast<unsigned>(d)));
                            edge_live = true;
                        }
                    }
                }
                if (lw1[r][c] > detail_v8_mwd::kNegInf) {
                    const int del = static_cast<int>(d1_u[r][c]);
                    for (int d = 0; d < detail_v8_mwd::kNumDoraStates; ++d) {
                        if (fu[static_cast<std::size_t>(d)] > detail_v8_mwd::kNegInf &&
                            ((ndm >> static_cast<unsigned>(detail_v8_mwd::sat3_add(d, del))) &
                             1U) != 0U) {
                            u_dm = static_cast<u8>(u_dm | (1U << static_cast<unsigned>(d)));
                            edge_live = true;
                        }
                    }
                }
                if (edge_live && static_cast<u8>(c) > max_c) {
                    max_c = static_cast<u8>(c);
                }
            }
            prev_lv[u] = u_dm;
        }
        out_usable_cap[r] = max_c;
    }
}

template <int kLayers, u16 kStateCap, u16 kFwdCap, u16 kEdgeCap, u16 kTermCap>
inline void MarkedDoraWorkspace::backward_usable_caps_dora_fast_impl(
    const hydra3::v8_dfa::LayeredDfaTable<kLayers, kStateCap, kFwdCap, kEdgeCap, kTermCap>& tbl,
    const u8* cap_grp,
    const double (*lw0)[5],
    const double (*lw1)[5],
    const u8 (*d0_u)[5],
    const u8 (*d1_u)[5],
    const detail_v8_mwd::DoraVec* f_buf,
    const u8* term_dmask,
    u8* out_usable_cap
) const noexcept {
    u8 live[2][256] = {};
    const u16 term_end = tbl.layer_tot_end[kLayers][rc_o_];
    bool any_live = false;
    for (u16 q = 0U; q < term_end; ++q) {
        live[kLayers & 1][q] = term_dmask[q];
        if (term_dmask[q] != 0U) {
            any_live = true;
        }
    }
    if (!any_live) {
        return;
    }
    for (int r = kLayers - 1; r >= 0; --r) {
        const u16 prev_off = tbl.layer_off[r];
        const u16 prev_end = tbl.layer_tot_end[r][rc_o_];
        const u8* const curr_lv = live[(r + 1) & 1];
        u8* const prev_lv = live[r & 1];
        const detail_v8_mwd::DoraVec* const f_prev = f_buf + prev_off;
        const int cap = static_cast<int>(cap_grp[r]);
        u8 max_c = out_usable_cap[r];
        for (u16 u = 0U; u < prev_end; ++u) {
            const auto& fu = f_prev[u];
            const int rem = rc_o_ - static_cast<int>(tbl.state_tot[prev_off + u]);
            const int cmax = (cap < rem) ? cap : rem;
            const u8* const row = tbl.fwd[prev_off + u];
            u8 u_dm = 0U;
            for (int c = 0; c <= cmax; ++c) {
                const u8 v = row[c];
                if (v == hydra3::v8_dfa::kDeadState || curr_lv[v] == 0U) {
                    continue;
                }
                const u8 ndm = curr_lv[v];
                bool edge_live = false;
                if (lw0[r][c] > detail_v8_mwd::kNegInf) {
                    const int del = static_cast<int>(d0_u[r][c]);
                    for (int d = 0; d < detail_v8_mwd::kNumDoraStates; ++d) {
                        if (fu[static_cast<std::size_t>(d)] > detail_v8_mwd::kNegInf &&
                            ((ndm >> static_cast<unsigned>(detail_v8_mwd::sat3_add(d, del))) &
                             1U) != 0U) {
                            u_dm = static_cast<u8>(u_dm | (1U << static_cast<unsigned>(d)));
                            edge_live = true;
                        }
                    }
                }
                if (lw1[r][c] > detail_v8_mwd::kNegInf) {
                    const int del = static_cast<int>(d1_u[r][c]);
                    for (int d = 0; d < detail_v8_mwd::kNumDoraStates; ++d) {
                        if (fu[static_cast<std::size_t>(d)] > detail_v8_mwd::kNegInf &&
                            ((ndm >> static_cast<unsigned>(detail_v8_mwd::sat3_add(d, del))) &
                             1U) != 0U) {
                            u_dm = static_cast<u8>(u_dm | (1U << static_cast<unsigned>(d)));
                            edge_live = true;
                        }
                    }
                }
                if (edge_live && static_cast<u8>(c) > max_c) {
                    max_c = static_cast<u8>(c);
                }
            }
            prev_lv[u] = u_dm;
        }
        out_usable_cap[r] = max_c;
    }
}

inline void MarkedDoraWorkspace::backward_usable_caps_dora_table(
    const MarkedGenbutsuAutomaton& aut,
    int grp_id,
    const u8* cap_grp,
    const double (*lw0)[5],
    const double (*lw1)[5],
    const u8 (*d0_u)[5],
    const u8 (*d1_u)[5],
    const detail_v8_mwd::DoraVec* f_buf,
    const u8* term_dmask,
    u16 gm,
    u8* out_usable_cap
) const noexcept {
    if (nontarget_uses_fast_[static_cast<std::size_t>(grp_id)]) {
        if (grp_id < 3) {
            backward_usable_caps_dora_fast_impl(
                fast_dfa_->suit(),
                cap_grp,
                lw0,
                lw1,
                d0_u,
                d1_u,
                f_buf,
                term_dmask,
                out_usable_cap
            );
        } else {
            backward_usable_caps_dora_fast_impl(
                fast_dfa_->honor(),
                cap_grp,
                lw0,
                lw1,
                d0_u,
                d1_u,
                f_buf,
                term_dmask,
                out_usable_cap
            );
        }
        return;
    }
    if (grp_id < 3) {
        backward_usable_caps_dora_impl(
            aut.suit(),
            cap_grp,
            lw0,
            lw1,
            d0_u,
            d1_u,
            f_buf,
            term_dmask,
            gm,
            out_usable_cap
        );
    } else {
        backward_usable_caps_dora_impl(
            aut.honor(),
            cap_grp,
            lw0,
            lw1,
            d0_u,
            d1_u,
            f_buf,
            term_dmask,
            gm,
            out_usable_cap
        );
    }
}
}  // namespace hydra3::v8_joint_dfa
