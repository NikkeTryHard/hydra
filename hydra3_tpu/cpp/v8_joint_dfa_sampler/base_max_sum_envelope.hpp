#pragma once

namespace hydra3::v8_joint_dfa {
namespace detail {

inline double compute_kokushi_max_sum_log(
    const SeatSpec& seat,
    const std::array<u8, kTileFaces>& supply,
    const bool theta_ok[kTileFaces],
    const double log_w_dk[kTileFaces][5][5],
    const double neg_lp[kTileFaces],
    int k_del
) {
    if (seat.rc_o != 13 || !seat.allow_kokushi) {
        return kNegInf;
    }
    int s_orph = 0;
    double non_copies[kTileFaces * 4];
    int s_non = 0;
    for (int f = 0; f < kTileFaces; ++f) {
        const u8 cf = supply[static_cast<std::size_t>(f)];
        if (hydra3::v8_dfa::detail::is_orphan_face(f)) {
            s_orph += static_cast<int>(cf);
        } else {
            for (u8 c = 0U; c < cf; ++c) {
                non_copies[s_non++] = neg_lp[f];
            }
        }
    }
    if (s_orph < 13) {
        return kNegInf;
    }
    std::sort(non_copies, non_copies + s_non, std::greater<double>());
    const int max_non_del = (k_del < s_non) ? k_del : s_non;
    double non_pref[kTileFaces * 4 + 1];
    non_pref[0] = 0.0;
    for (int e = 1; e <= max_non_del; ++e) {
        non_pref[e] = non_pref[e - 1] + non_copies[e - 1];
    }

    const int l_orph = (k_del < s_orph) ? k_del : s_orph;
    const bool allow_13w = (seat.genbutsu_mask & kOrphanBitMask) == 0ULL;

    double k_prev[4][53];
    double k_curr[4][53];
    double k_final[53];
    for (int st = 0; st < 4; ++st) {
        for (int e = 0; e <= l_orph; ++e) {
            k_prev[st][e] = kNegInf;
            k_curr[st][e] = kNegInf;
        }
    }
    for (int e = 0; e <= l_orph; ++e) {
        k_final[e] = kNegInf;
    }
    k_prev[0][0] = 0.0;

    int prev_l = 0;
    for (int i = 0; i < 13; ++i) {
        const int f = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)];
        const int cf = static_cast<int>(supply[static_cast<std::size_t>(f)]);
        const int curr_l = (prev_l + cf < l_orph) ? (prev_l + cf) : l_orph;
        const bool th_ok = theta_ok[f];
        const bool forb = ((seat.genbutsu_mask >> static_cast<unsigned>(f)) & 1ULL) != 0ULL;

        if (i < 12) {
            for (int st = 0; st < 4; ++st) {
                for (int e = 0; e <= curr_l; ++e) {
                    k_curr[st][e] = kNegInf;
                }
            }
        } else {
            for (int e = 0; e <= curr_l; ++e) {
                k_final[e] = kNegInf;
            }
        }

        for (int ep = 0; ep <= prev_l; ++ep) {
            const double p0 = k_prev[0][ep];
            const double p1 = k_prev[1][ep];
            const double p2 = k_prev[2][ep];
            const double p3 = k_prev[3][ep];
            if (p0 == kNegInf && p1 == kNegInf && p2 == kNegInf && p3 == kNegInf) {
                continue;
            }
            const int dmax = (cf < (l_orph - ep)) ? cf : (l_orph - ep);
            for (int d = 0; d <= dmax; ++d) {
                const int ell = ep + d;
                const int rem = cf - d;
                const double d_nlp = static_cast<double>(d) * neg_lp[f];
                const bool ok0 = !forb;
                const bool ok1 = th_ok && (rem >= 1);
                const bool ok2 = th_ok && (rem >= 2);
                const double lw1 = ok1 ? log_w_dk[f][d][1] : kNegInf;
                const double lw2 = ok2 ? log_w_dk[f][d][2] : kNegInf;

                double s0 = (ok1 && p0 > kNegInf) ? (p0 + lw1) : kNegInf;
                double s1 = (ok1 && p1 > kNegInf) ? (p1 + lw1) : kNegInf;
                if (ok2 && p0 > kNegInf) {
                    s1 = logaddexp(s1, p0 + lw2);
                }
                double s2 = (ok0 && p0 > kNegInf) ? p0 : kNegInf;
                if (ok1 && p2 > kNegInf) {
                    s2 = logaddexp(s2, p2 + lw1);
                }
                double s3 = (ok0 && p1 > kNegInf) ? p1 : kNegInf;
                if (ok1 && p3 > kNegInf) {
                    s3 = logaddexp(s3, p3 + lw1);
                }
                if (ok2 && p2 > kNegInf) {
                    s3 = logaddexp(s3, p2 + lw2);
                }

                if (i < 12) {
                    if (s0 > kNegInf && d_nlp + s0 > k_curr[0][ell]) {
                        k_curr[0][ell] = d_nlp + s0;
                    }
                    if (s1 > kNegInf && d_nlp + s1 > k_curr[1][ell]) {
                        k_curr[1][ell] = d_nlp + s1;
                    }
                    if (s2 > kNegInf && d_nlp + s2 > k_curr[2][ell]) {
                        k_curr[2][ell] = d_nlp + s2;
                    }
                    if (s3 > kNegInf && d_nlp + s3 > k_curr[3][ell]) {
                        k_curr[3][ell] = d_nlp + s3;
                    }
                } else {
                    const double tot_s = allow_13w ? logaddexp(s0, s3) : s3;
                    if (tot_s > kNegInf && d_nlp + tot_s > k_final[ell]) {
                        k_final[ell] = d_nlp + tot_s;
                    }
                }
            }
        }
        if (i < 12) {
            for (int st = 0; st < 4; ++st) {
                std::memcpy(
                    k_prev[st],
                    k_curr[st],
                    static_cast<std::size_t>(curr_l + 1) * sizeof(double)
                );
            }
        }
        prev_l = curr_l;
    }

    const int lo_min = (k_del > s_non) ? (k_del - s_non) : 0;
    const int lo_max = (k_del < l_orph) ? k_del : l_orph;
    double best = kNegInf;
    for (int lo = lo_min; lo <= lo_max; ++lo) {
        if (k_final[lo] > kNegInf) {
            const int ln = k_del - lo;
            const double cand = k_final[lo] + non_pref[ln];
            if (cand > best) {
                best = cand;
            }
        }
    }
    return best;
}

inline double combine_4block_max_sum_base_linear(
    const hydra3::v8_dfa::UnifiedTenpaiAutomaton& dfa,
    const std::vector<double> blk_term[4],
    const int blk_lmax[4],
    const int blk_sup[4],
    int rc_o,
    int k_del
) {
    const bool allow_chii = (rc_o == 13);
    const int cmode = allow_chii ? 1 : 0;
    constexpr int kAgg = static_cast<int>(hydra3::v8_dfa::kNumLiveAgg);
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
    const u8 init_agg = allow_chii ? 0U : 2U;
    g_prev[static_cast<std::size_t>(init_agg) * t_cols] = 1.0;

    int ell_min_prev = 0;
    int ell_max_prev = 0;
    double tmp[hydra3::v8_dfa::kNumLiveAgg][kMaxConcealed + 1];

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
                u8 active_q[hydra3::v8_dfa::kSuitTermCap] = {};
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
                for (u8 agg = 0U; agg < hydra3::v8_dfa::kNumLiveAgg; ++agg) {
                    if (!allow_chii && (agg % 3U) != 2U) {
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
                            if (nagg != hydra3::v8_dfa::kAggBothDead) {
                                tmp[nagg][nt] += base * z_g[q];
                                any_out = true;
                            }
                        }
                    }
                }
                if (!any_out) {
                    continue;
                }
                for (u8 nagg = 0U; nagg < hydra3::v8_dfa::kNumLiveAgg; ++nagg) {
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
            for (u8 agg = 0U; agg < hydra3::v8_dfa::kNumLiveAgg; ++agg) {
                if (!allow_chii && (agg % 3U) != 2U) {
                    continue;
                }
                const double base =
                    src_ep[static_cast<std::size_t>(agg) * t_cols + static_cast<std::size_t>(pt)];
                if (base == 0.0) {
                    continue;
                }
                const u8 nagg = dfa.fwd_agg(cmode, agg, ti.std_cls, ti.chii_cls);
                if (nagg != hydra3::v8_dfa::kAggBothDead &&
                    hydra3::v8_dfa::detail::is_agg_accepting(nagg, allow_chii)) {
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

inline double combine_4block_max_sum_base_log(
    const hydra3::v8_dfa::UnifiedTenpaiAutomaton& dfa,
    const std::vector<double> blk_term[4],
    const int blk_lmax[4],
    const int blk_sup[4],
    int rc_o,
    int k_del
) {
    const bool allow_chii = (rc_o == 13);
    const int cmode = allow_chii ? 1 : 0;
    constexpr int kAgg = static_cast<int>(hydra3::v8_dfa::kNumLiveAgg);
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
    const u8 init_agg = allow_chii ? 0U : 2U;
    g_prev[static_cast<std::size_t>(init_agg) * t_cols] = 0.0;

    int ell_min_prev = 0;
    int ell_max_prev = 0;
    double tmp[hydra3::v8_dfa::kNumLiveAgg][kMaxConcealed + 1];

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
                u8 active_q[hydra3::v8_dfa::kSuitTermCap] = {};
                u16 n_active = 0U;
                for (u16 q = 0U; q < q_end; ++q) {
                    if (z_g[q] > kNegInf) {
                        active_q[n_active++] = static_cast<u8>(q);
                    }
                }
                if (n_active == 0U) {
                    continue;
                }
                for (u8 a = 0U; a < hydra3::v8_dfa::kNumLiveAgg; ++a) {
                    for (int t = 0; t <= rc_o; ++t) {
                        tmp[a][t] = kNegInf;
                    }
                }
                const double* const src_ep =
                    g_prev.data() + static_cast<std::size_t>(ep) * slice_sz;
                bool any_out = false;
                for (u8 agg = 0U; agg < hydra3::v8_dfa::kNumLiveAgg; ++agg) {
                    if (!allow_chii && (agg % 3U) != 2U) {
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
                            if (nagg != hydra3::v8_dfa::kAggBothDead) {
                                tmp[nagg][nt] = logaddexp(tmp[nagg][nt], base + z_g[q]);
                                any_out = true;
                            }
                        }
                    }
                }
                if (!any_out) {
                    continue;
                }
                for (u8 nagg = 0U; nagg < hydra3::v8_dfa::kNumLiveAgg; ++nagg) {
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
            for (u8 agg = 0U; agg < hydra3::v8_dfa::kNumLiveAgg; ++agg) {
                if (!allow_chii && (agg % 3U) != 2U) {
                    continue;
                }
                const double base =
                    src_ep[static_cast<std::size_t>(agg) * t_cols + static_cast<std::size_t>(pt)];
                if (base == kNegInf) {
                    continue;
                }
                const u8 nagg = dfa.fwd_agg(cmode, agg, ti.std_cls, ti.chii_cls);
                if (nagg != hydra3::v8_dfa::kAggBothDead &&
                    hydra3::v8_dfa::detail::is_agg_accepting(nagg, allow_chii)) {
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
