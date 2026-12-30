#pragma once

namespace hydra3::v8_joint_dfa {
inline void MarkedWaitPartitionWorkspace::compute_base_marginals(
    const MarkedGenbutsuAutomaton& aut,
    double out_e_cnt[kTileFaces]
) const noexcept {
    const double inv_z = 1.0 / z_base_total_hat_;
    if (z_sc_base_hat_ > 0.0) {
        double b_grp[5][kMarkedNumLiveAgg][kMaxConcealed + 1] = {};
        for (u8 agg = 0U; agg < kMarkedNumLiveAgg; ++agg) {
            if (hydra3::v8_joint_dfa::detail::is_marked_agg_accepting(agg, allow_chii_) &&
                group_dp_base_at(4, agg, rc_o_) > 0.0) {
                b_grp[4][agg][rc_o_] = inv_z;
            }
        }
        const int cmode = allow_chii_ ? 1 : 0;
        double b_term[4][kMarkedSuitTermCap] = {};
        for (int g = 3; g >= 0; --g) {
            const double* const z_g = (g < 3)
                ? (suit_f_base_ptr(g) + aut.suit().layer_off[kSuitRanks])
                : (hon_f_base_ + aut.honor().layer_off[kHonorFaces]);
            const hydra3::v8_dfa::TermInfo* const terms =
                (g < 3) ? aut.suit().terms : aut.honor().terms;
            const u16 q_end = (g < 3) ? aut.suit().layer_tot_end[kSuitRanks][rc_o_]
                                      : aut.honor().layer_tot_end[kHonorFaces][rc_o_];

            u8 active_q[kMarkedSuitTermCap] = {};
            u16 n_active = 0U;
            for (u16 q = 0U; q < q_end; ++q) {
                if (z_g[q] > 0.0) {
                    active_q[n_active++] = static_cast<u8>(q);
                }
            }
            for (u8 cur_agg = 0U; cur_agg < kMarkedNumLiveAgg; ++cur_agg) {
                if (!allow_chii_ && (cur_agg % 4U) != 3U) {
                    continue;
                }
                for (int cur_t = 0; cur_t <= rc_o_; ++cur_t) {
                    const double bg_next = b_grp[g + 1][cur_agg][cur_t];
                    if (bg_next == 0.0) {
                        continue;
                    }
                    for (u16 ai = 0U; ai < n_active; ++ai) {
                        const u8 q = active_q[ai];
                        const hydra3::v8_dfa::TermInfo ti = terms[q];
                        const int prev_t = cur_t - static_cast<int>(ti.tot);
                        if (prev_t < 0) {
                            break;
                        }
                        u64 mask = aut.rev_agg_mask(cmode, cur_agg, ti.std_cls, ti.chii_cls);
                        if (mask == 0ULL) {
                            continue;
                        }
                        const double zq_bg = z_g[q] * bg_next;
                        double sum_f = 0.0;
                        while (mask != 0ULL) {
                            const unsigned pa = static_cast<unsigned>(std::countr_zero(mask));
                            mask &= (mask - 1ULL);
                            const double fg = group_dp_base_at(g, static_cast<int>(pa), prev_t);
                            if (fg > 0.0) {
                                sum_f += fg;
                                if (g > 0) {
                                    b_grp[g][pa][prev_t] += zq_bg;
                                }
                            }
                        }
                        if (sum_f > 0.0) {
                            b_term[g][q] += sum_f * bg_next;
                        }
                    }
                }
            }
        }
        for (int m = 0; m < 3; ++m) {
            const u16 gm = detail_v8_mwd::group_mask(genbutsu_mask_, m);
            aut.suit().backward_marginals(
                eff_cap_base_ + m * 9,
                b_pow_base_ + m * 9,
                suit_f_base_ptr(m),
                b_term[m],
                gm,
                rc_o_,
                out_e_cnt + m * 9
            );
        }
        const u16 hgm = detail_v8_mwd::group_mask(genbutsu_mask_, 3);
        aut.honor().backward_marginals(
            eff_cap_base_ + 27,
            b_pow_base_ + 27,
            hon_f_base_,
            b_term[3],
            hgm,
            rc_o_,
            out_e_cnt + 27
        );
    }
    if (allow_koku_ && z_koku_base_hat_ > 0.0) {
        detail_v8_mwd::accumulate_kokushi_marginals(koku_w_base_, inv_z, out_e_cnt);
    }
}

inline bool MarkedWaitPartitionWorkspace::compute_forced_marginals(
    const MarkedGenbutsuAutomaton& aut,
    double out_e_cnt[kTileFaces]
) const noexcept {
    if (prepared_for_mis_ || !forced_prepared_ || !has_forced_ || out_e_cnt == nullptr) {
        return false;
    }
    const double inv_zf = 1.0 / z_forced_hat_;
    if (z_sc_forced_hat_ > 0.0) {
        double f_grp[5][detail_v8_mwd::kNumAggFlip][kMaxConcealed + 1] = {};
        const u8 init_agg = allow_chii_ ? 0U : 3U;
        const u8 init_idx = detail_v8_mwd::kAggFlip.to_idx[init_agg][0];
        f_grp[0][init_idx][0] = 1.0;

        const int cmode = allow_chii_ ? 1 : 0;
        for (int pos = 0; pos < 4; ++pos) {
            const int g = perm_[pos];
            const int f_off = detail_v8_mwd::group_face_offset(g);
            const hydra3::v8_dfa::TermInfo* const terms =
                (g < 3) ? aut.suit().terms : aut.honor().terms;

            if (pos < n_target_) {
                const auto& dag = active_dag(pos);
                const auto& fw = target_fwd_w_[static_cast<std::size_t>(pos)];
                const u32 t_beg = dag.term_begin();
                const u32 t_end = dag.term_end();
                double* const b_buf = scratch_bwd_.data();
                for (u32 ti_idx = t_beg; ti_idx < t_end; ++ti_idx) {
                    b_buf[ti_idx] = 0.0;
                }

                for (int idx = 0; idx < detail_v8_mwd::kNumAggFlip; ++idx) {
                    const u8 agg_g = detail_v8_mwd::kAggFlip.agg_g[static_cast<std::size_t>(idx)];
                    if (!allow_chii_ && (agg_g % 4U) != 3U) {
                        continue;
                    }
                    const u8 agg_gp = detail_v8_mwd::kAggFlip.agg_gp[static_cast<std::size_t>(idx)];
                    for (int t = 0; t <= rc_o_; ++t) {
                        const double fg = f_grp[pos][idx][t];
                        if (fg == 0.0) {
                            continue;
                        }
                        for (u32 ti_idx = t_beg; ti_idx < t_end; ++ti_idx) {
                            const double zp = fw[ti_idx];
                            if (zp == 0.0) {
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
                            if (pos < 3) {
                                f_grp[pos + 1][nidx][nt] += fg * zp;
                            }
                            const double dn = d_grp_at(pos + 1, nidx, nt);
                            if (dn > 0.0) {
                                b_buf[ti_idx] += fg * dn * inv_zf;
                            }
                        }
                    }
                }

                for (int r = dag.n_layers - 1; r >= 0; --r) {
                    const int face = f_off + r;
                    const int cap = static_cast<int>(eff_cap_forced_[face]);
                    const double* const wp = b_pow_forced_[face];
                    const u32 u_beg = dag.layer_off[static_cast<std::size_t>(r)];
                    const u32 u_end = dag.layer_off[static_cast<std::size_t>(r + 1)];
                    double e_face = 0.0;
                    for (u32 ui = u_beg; ui < u_end; ++ui) {
                        const double fu = fw[ui];
                        if (fu == 0.0) {
                            b_buf[ui] = 0.0;
                            continue;
                        }
                        const auto& row = dag.fwd[ui];
                        const u32 ni0 = row[0];
                        double bu = (ni0 != detail_v8_mwd::kInvalidPair) ? b_buf[ni0] : 0.0;
                        double fu_e = 0.0;
                        for (int c = 1; c <= cap; ++c) {
                            const u32 ni = row[static_cast<std::size_t>(c)];
                            if (ni != detail_v8_mwd::kInvalidPair) {
                                const double wb = wp[c] * b_buf[ni];
                                bu += wb;
                                fu_e += static_cast<double>(c) * wb;
                            }
                        }
                        if (fu_e > 0.0) {
                            e_face += fu * fu_e;
                        }
                        b_buf[ui] = bu;
                    }
                    out_e_cnt[face] = e_face;
                }
            } else {
                const double* const f_nt = forced_nontarget_f_ptr(g);
                const double* const z_g = (g < 3) ? (f_nt + aut.suit().layer_off[kSuitRanks])
                                                  : (f_nt + aut.honor().layer_off[kHonorFaces]);
                const u16 q_end = (g < 3) ? aut.suit().layer_tot_end[kSuitRanks][rc_o_]
                                          : aut.honor().layer_tot_end[kHonorFaces][rc_o_];

                double b_term[kMarkedSuitTermCap] = {};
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
                        const double fg = f_grp[pos][idx][t];
                        if (fg == 0.0) {
                            continue;
                        }
                        for (u16 q = 0U; q < q_end; ++q) {
                            const double zq = z_g[q];
                            if (zq == 0.0) {
                                continue;
                            }
                            const hydra3::v8_dfa::TermInfo ti = terms[q];
                            const int nt = t + static_cast<int>(ti.tot);
                            if (nt > rc_o_) {
                                break;
                            }
                            const u8 na_g = aut.fwd_agg(cmode, agg_g, ti.std_cls, ti.chii_cls);
                            if (na_g == kMarkedAggBothDead) {
                                continue;
                            }
                            const u8 na_gp = aut.fwd_agg(cmode, agg_gp, ti.std_cls, ti.chii_cls);
                            const u8 nidx = detail_v8_mwd::lookup_agg_flip_idx(na_g, na_gp);
                            if (detail_v8_mwd::kAggFlip.flipped[nidx] == 0U) {
                                continue;
                            }
                            if (pos < 3) {
                                f_grp[pos + 1][nidx][nt] += fg * zq;
                            }
                            const double dn = d_grp_at(pos + 1, nidx, nt);
                            if (dn > 0.0) {
                                b_term[q] += fg * dn * inv_zf;
                            }
                        }
                    }
                }

                const u16 gm = detail_v8_mwd::group_mask(genbutsu_mask_, g);
                if (g < 3) {
                    aut.suit().backward_marginals(
                        eff_cap_forced_ + f_off,
                        b_pow_forced_ + f_off,
                        f_nt,
                        b_term,
                        gm,
                        rc_o_,
                        out_e_cnt + f_off
                    );
                } else {
                    aut.honor().backward_marginals(
                        eff_cap_forced_ + f_off,
                        b_pow_forced_ + f_off,
                        f_nt,
                        b_term,
                        gm,
                        rc_o_,
                        out_e_cnt + f_off
                    );
                }
            }
        }
    }
    if (allow_koku_ && z_koku_forced_hat_ > 0.0) {
        detail_v8_mwd::accumulate_kokushi_marginals(koku_w_forced_, inv_zf, out_e_cnt);
    }
    return true;
}
}  // namespace hydra3::v8_joint_dfa
