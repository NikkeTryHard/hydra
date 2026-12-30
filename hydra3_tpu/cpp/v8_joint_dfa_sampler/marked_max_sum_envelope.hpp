#pragma once

namespace hydra3::v8_joint_dfa {
namespace detail {

inline double combine_4block_max_sum_marked_linear(
    const MarkedGenbutsuAutomaton& dfa,
    const std::vector<double> blk_term[4],
    const int blk_lmax[4],
    const int blk_sup[4],
    int rc_o,
    bool allow_chiitoi,
    int k_del
) {
    const bool allow_chii = (rc_o == 13) && allow_chiitoi;
    const int cmode = allow_chii ? 1 : 0;
    constexpr int kAgg = static_cast<int>(kMarkedNumLiveAgg);
    const std::size_t l_cols = static_cast<std::size_t>(k_del + 1);
    const std::size_t t_cols = static_cast<std::size_t>(rc_o + 1);
    const std::size_t slice_sz = static_cast<std::size_t>(kAgg) * t_cols;

    int suff_sup[4] = {};
    suff_sup[3] = 0;
    suff_sup[2] = blk_sup[3];
    suff_sup[1] = blk_sup[2] + blk_sup[3];
    suff_sup[0] = blk_sup[1] + blk_sup[2] + blk_sup[3];

    std::vector<double> g_prev(l_cols * slice_sz, 0.0);
    std::vector<double> g_curr(l_cols * slice_sz, 0.0);
    const u8 init_agg = allow_chii ? 0U : 3U;
    g_prev[static_cast<std::size_t>(init_agg) * t_cols] = 1.0;

    int ell_min_prev = 0;
    int ell_max_prev = 0;
    double tmp[kMarkedNumLiveAgg][kMaxConcealed + 1];

    for (int g = 0; g < 3; ++g) {
        const hydra3::v8_dfa::TermInfo* const terms = dfa.suit().terms;
        const u16 q_end = dfa.suit().layer_tot_end[kSuitRanks][rc_o];
        const std::size_t q_stride = static_cast<std::size_t>(q_end);
        const int ell_min_curr = (k_del > suff_sup[g]) ? (k_del - suff_sup[g]) : 0;
        const int ell_max_curr =
            (ell_max_prev + blk_lmax[g] < k_del) ? (ell_max_prev + blk_lmax[g]) : k_del;

        for (int ell = ell_min_curr; ell <= ell_max_curr; ++ell) {
            std::memset(
                g_curr.data() + static_cast<std::size_t>(ell) * slice_sz,
                0,
                slice_sz * sizeof(double)
            );
        }

        for (int ell = ell_min_curr; ell <= ell_max_curr; ++ell) {
            const int eg_lo = (ell - ell_max_prev > 0) ? (ell - ell_max_prev) : 0;
            const int eg_hi =
                (blk_lmax[g] < (ell - ell_min_prev)) ? blk_lmax[g] : (ell - ell_min_prev);
            double* const dst_ell = g_curr.data() + static_cast<std::size_t>(ell) * slice_sz;

            for (int eg = eg_lo; eg <= eg_hi; ++eg) {
                const int ep = ell - eg;
                const double* const z_g =
                    blk_term[g].data() + static_cast<std::size_t>(eg) * q_stride;
                u8 active_q[kMarkedSuitTermCap] = {};
                u16 n_active = 0U;
                for (u16 q = 0U; q < q_end; ++q) {
                    if (z_g[q] > 0.0) {
                        active_q[n_active++] = static_cast<u8>(q);
                    }
                }
                if (n_active == 0U) {
                    continue;
                }
                std::memset(tmp, 0, sizeof(tmp));
                const double* const src_ep =
                    g_prev.data() + static_cast<std::size_t>(ep) * slice_sz;
                bool any_out = false;
                for (u8 agg = 0U; agg < kMarkedNumLiveAgg; ++agg) {
                    if (!allow_chii && (agg % 4U) != 3U) {
                        continue;
                    }
                    const double* const src_row = src_ep + static_cast<std::size_t>(agg) * t_cols;
                    for (int t = 0; t <= rc_o; ++t) {
                        const double base = src_row[t];
                        if (base == 0.0) {
                            continue;
                        }
                        for (u16 ai = 0U; ai < n_active; ++ai) {
                            const u8 q = active_q[ai];
                            const hydra3::v8_dfa::TermInfo ti = terms[q];
                            const int nt = t + static_cast<int>(ti.tot);
                            if (nt > rc_o) {
                                break;
                            }
                            const u8 nagg = dfa.fwd_agg(cmode, agg, ti.std_cls, ti.chii_cls);
                            if (nagg != kMarkedAggBothDead) {
                                tmp[nagg][nt] += base * z_g[q];
                                any_out = true;
                            }
                        }
                    }
                }
                if (!any_out) {
                    continue;
                }
                for (u8 nagg = 0U; nagg < kMarkedNumLiveAgg; ++nagg) {
                    double* const drow = dst_ell + static_cast<std::size_t>(nagg) * t_cols;
                    for (int nt = 0; nt <= rc_o; ++nt) {
                        if (tmp[nagg][nt] > drow[nt]) {
                            drow[nt] = tmp[nagg][nt];
                        }
                    }
                }
            }
        }
        g_prev.swap(g_curr);
        ell_min_prev = ell_min_curr;
        ell_max_prev = ell_max_curr;
    }

    const hydra3::v8_dfa::TermInfo* const hterms = dfa.honor().terms;
    const u16 hq_end = dfa.honor().layer_tot_end[kHonorFaces][rc_o];
    const std::size_t hq_stride = static_cast<std::size_t>(hq_end);
    const int e3_lo = (k_del - ell_max_prev > 0) ? (k_del - ell_max_prev) : 0;
    const int e3_hi = (blk_lmax[3] < (k_del - ell_min_prev)) ? blk_lmax[3] : (k_del - ell_min_prev);
    double best = 0.0;
    for (int e3 = e3_lo; e3 <= e3_hi; ++e3) {
        const int ep = k_del - e3;
        const double* const z_h = blk_term[3].data() + static_cast<std::size_t>(e3) * hq_stride;
        const double* const src_ep = g_prev.data() + static_cast<std::size_t>(ep) * slice_sz;
        double sum_acc = 0.0;
        for (u16 q = 0U; q < hq_end; ++q) {
            const double zq = z_h[q];
            if (zq == 0.0) {
                continue;
            }
            const hydra3::v8_dfa::TermInfo ti = hterms[q];
            const int pt = rc_o - static_cast<int>(ti.tot);
            if (pt < 0) {
                break;
            }
            for (u8 agg = 0U; agg < kMarkedNumLiveAgg; ++agg) {
                if (!allow_chii && (agg % 4U) != 3U) {
                    continue;
                }
                const double base =
                    src_ep[static_cast<std::size_t>(agg) * t_cols + static_cast<std::size_t>(pt)];
                if (base == 0.0) {
                    continue;
                }
                const u8 nagg = dfa.fwd_agg(cmode, agg, ti.std_cls, ti.chii_cls);
                if (nagg != kMarkedAggBothDead && is_marked_agg_accepting(nagg, allow_chii)) {
                    sum_acc += base * zq;
                }
            }
        }
        if (sum_acc > best) {
            best = sum_acc;
        }
    }
    return best;
}

inline double combine_4block_max_sum_marked_log(
    const MarkedGenbutsuAutomaton& dfa,
    const std::vector<double> blk_term[4],
    const int blk_lmax[4],
    const int blk_sup[4],
    int rc_o,
    bool allow_chiitoi,
    int k_del
) {
    const bool allow_chii = (rc_o == 13) && allow_chiitoi;
    const int cmode = allow_chii ? 1 : 0;
    constexpr int kAgg = static_cast<int>(kMarkedNumLiveAgg);
    const std::size_t l_cols = static_cast<std::size_t>(k_del + 1);
    const std::size_t t_cols = static_cast<std::size_t>(rc_o + 1);
    const std::size_t slice_sz = static_cast<std::size_t>(kAgg) * t_cols;

    int suff_sup[4] = {};
    suff_sup[3] = 0;
    suff_sup[2] = blk_sup[3];
    suff_sup[1] = blk_sup[2] + blk_sup[3];
    suff_sup[0] = blk_sup[1] + blk_sup[2] + blk_sup[3];

    std::vector<double> g_prev(l_cols * slice_sz, kNegInf);
    std::vector<double> g_curr(l_cols * slice_sz, kNegInf);
    const u8 init_agg = allow_chii ? 0U : 3U;
    g_prev[static_cast<std::size_t>(init_agg) * t_cols] = 0.0;

    int ell_min_prev = 0;
    int ell_max_prev = 0;
    double tmp[kMarkedNumLiveAgg][kMaxConcealed + 1];

    for (int g = 0; g < 3; ++g) {
        const hydra3::v8_dfa::TermInfo* const terms = dfa.suit().terms;
        const u16 q_end = dfa.suit().layer_tot_end[kSuitRanks][rc_o];
        const std::size_t q_stride = static_cast<std::size_t>(q_end);
        const int ell_min_curr = (k_del > suff_sup[g]) ? (k_del - suff_sup[g]) : 0;
        const int ell_max_curr =
            (ell_max_prev + blk_lmax[g] < k_del) ? (ell_max_prev + blk_lmax[g]) : k_del;

        for (int ell = ell_min_curr; ell <= ell_max_curr; ++ell) {
            double* const dst_ell = g_curr.data() + static_cast<std::size_t>(ell) * slice_sz;
            for (std::size_t i = 0U; i < slice_sz; ++i) {
                dst_ell[i] = kNegInf;
            }
        }

        for (int ell = ell_min_curr; ell <= ell_max_curr; ++ell) {
            const int eg_lo = (ell - ell_max_prev > 0) ? (ell - ell_max_prev) : 0;
            const int eg_hi =
                (blk_lmax[g] < (ell - ell_min_prev)) ? blk_lmax[g] : (ell - ell_min_prev);
            double* const dst_ell = g_curr.data() + static_cast<std::size_t>(ell) * slice_sz;

            for (int eg = eg_lo; eg <= eg_hi; ++eg) {
                const int ep = ell - eg;
                const double* const z_g =
                    blk_term[g].data() + static_cast<std::size_t>(eg) * q_stride;
                u8 active_q[kMarkedSuitTermCap] = {};
                u16 n_active = 0U;
                for (u16 q = 0U; q < q_end; ++q) {
                    if (z_g[q] > kNegInf) {
                        active_q[n_active++] = static_cast<u8>(q);
                    }
                }
                if (n_active == 0U) {
                    continue;
                }
                for (u8 a = 0U; a < kMarkedNumLiveAgg; ++a) {
                    for (int t = 0; t <= rc_o; ++t) {
                        tmp[a][t] = kNegInf;
                    }
                }
                const double* const src_ep =
                    g_prev.data() + static_cast<std::size_t>(ep) * slice_sz;
                bool any_out = false;
                for (u8 agg = 0U; agg < kMarkedNumLiveAgg; ++agg) {
                    if (!allow_chii && (agg % 4U) != 3U) {
                        continue;
                    }
                    const double* const src_row = src_ep + static_cast<std::size_t>(agg) * t_cols;
                    for (int t = 0; t <= rc_o; ++t) {
                        const double base = src_row[t];
                        if (base == kNegInf) {
                            continue;
                        }
                        for (u16 ai = 0U; ai < n_active; ++ai) {
                            const u8 q = active_q[ai];
                            const hydra3::v8_dfa::TermInfo ti = terms[q];
                            const int nt = t + static_cast<int>(ti.tot);
                            if (nt > rc_o) {
                                break;
                            }
                            const u8 nagg = dfa.fwd_agg(cmode, agg, ti.std_cls, ti.chii_cls);
                            if (nagg != kMarkedAggBothDead) {
                                tmp[nagg][nt] = logaddexp(tmp[nagg][nt], base + z_g[q]);
                                any_out = true;
                            }
                        }
                    }
                }
                if (!any_out) {
                    continue;
                }
                for (u8 nagg = 0U; nagg < kMarkedNumLiveAgg; ++nagg) {
                    double* const drow = dst_ell + static_cast<std::size_t>(nagg) * t_cols;
                    for (int nt = 0; nt <= rc_o; ++nt) {
                        if (tmp[nagg][nt] > drow[nt]) {
                            drow[nt] = tmp[nagg][nt];
                        }
                    }
                }
            }
        }
        g_prev.swap(g_curr);
        ell_min_prev = ell_min_curr;
        ell_max_prev = ell_max_curr;
    }

    const hydra3::v8_dfa::TermInfo* const hterms = dfa.honor().terms;
    const u16 hq_end = dfa.honor().layer_tot_end[kHonorFaces][rc_o];
    const std::size_t hq_stride = static_cast<std::size_t>(hq_end);
    const int e3_lo = (k_del - ell_max_prev > 0) ? (k_del - ell_max_prev) : 0;
    const int e3_hi = (blk_lmax[3] < (k_del - ell_min_prev)) ? blk_lmax[3] : (k_del - ell_min_prev);
    double best = kNegInf;
    for (int e3 = e3_lo; e3 <= e3_hi; ++e3) {
        const int ep = k_del - e3;
        const double* const z_h = blk_term[3].data() + static_cast<std::size_t>(e3) * hq_stride;
        const double* const src_ep = g_prev.data() + static_cast<std::size_t>(ep) * slice_sz;
        double sum_acc = kNegInf;
        for (u16 q = 0U; q < hq_end; ++q) {
            const double zq = z_h[q];
            if (zq == kNegInf) {
                continue;
            }
            const hydra3::v8_dfa::TermInfo ti = hterms[q];
            const int pt = rc_o - static_cast<int>(ti.tot);
            if (pt < 0) {
                break;
            }
            for (u8 agg = 0U; agg < kMarkedNumLiveAgg; ++agg) {
                if (!allow_chii && (agg % 4U) != 3U) {
                    continue;
                }
                const double base =
                    src_ep[static_cast<std::size_t>(agg) * t_cols + static_cast<std::size_t>(pt)];
                if (base == kNegInf) {
                    continue;
                }
                const u8 nagg = dfa.fwd_agg(cmode, agg, ti.std_cls, ti.chii_cls);
                if (nagg != kMarkedAggBothDead && is_marked_agg_accepting(nagg, allow_chii)) {
                    sum_acc = logaddexp(sum_acc, base + zq);
                }
            }
        }
        if (sum_acc > best) {
            best = sum_acc;
        }
    }
    return best;
}
}  // namespace detail
}  // namespace hydra3::v8_joint_dfa
