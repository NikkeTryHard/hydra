#pragma once

namespace hydra3::v8_joint_dfa {
namespace detail {

template <int kLayers, u16 kStateCap, u16 kFwdCap, u16 kEdgeCap, u16 kTermCap>
inline void compute_base_block_max_sum_linear(
    const hydra3::v8_dfa::LayeredDfaTable<kLayers, kStateCap, kFwdCap, kEdgeCap, kTermCap>& tbl,
    const u8* c_blk,
    const bool* theta_ok_blk,
    const double (*w_dk_blk)[5][5],
    const double (*inv_p_blk)[5],
    int rc_o,
    int max_blk_del,
    std::vector<double>& out_term
) {
    u16 prev_stride = tbl.layer_tot_end[0][rc_o];
    const u16 term_end = tbl.layer_tot_end[kLayers][rc_o];
    if (prev_stride == 0U || term_end == 0U) {
        out_term.assign(
            static_cast<std::size_t>(max_blk_del + 1) * static_cast<std::size_t>(term_end),
            0.0
        );
        return;
    }

    std::vector<double> b_prev(static_cast<std::size_t>(prev_stride), 0.0);
    std::vector<double> b_curr;
    b_prev[0] = 1.0;

    double g_acc[256][5];
    int prev_l = 0;
    for (int r = 0; r < kLayers; ++r) {
        const int cr = static_cast<int>(c_blk[r]);
        const int curr_l = (prev_l + cr < max_blk_del) ? (prev_l + cr) : max_blk_del;
        const u16 prev_off = tbl.layer_off[r];
        const u16 prev_end = tbl.layer_tot_end[r][rc_o];
        const u16 curr_end = tbl.layer_tot_end[r + 1][rc_o];
        const std::size_t curr_stride = static_cast<std::size_t>(curr_end);
        b_curr.assign(static_cast<std::size_t>(curr_l + 1) * curr_stride, 0.0);

        const int max_k_face = theta_ok_blk[r] ? cr : 0;
        for (int ep = 0; ep <= prev_l; ++ep) {
            const double* const src = b_prev.data() +
                static_cast<std::size_t>(ep) * static_cast<std::size_t>(prev_stride);
            std::memset(g_acc, 0, static_cast<std::size_t>(curr_end) * 5U * sizeof(double));
            bool any_pos = false;
            for (u16 u = 0U; u < prev_end; ++u) {
                const double bu = src[u];
                if (bu == 0.0) {
                    continue;
                }
                any_pos = true;
                const int rem = rc_o - static_cast<int>(tbl.state_tot[prev_off + u]);
                const int kmax = (max_k_face < rem) ? max_k_face : rem;
                const u8* const row = tbl.fwd[prev_off + u];
                for (int k = 0; k <= kmax; ++k) {
                    const u8 v = row[k];
                    if (v != hydra3::v8_dfa::kDeadState) {
                        g_acc[v][k] += bu;
                    }
                }
            }
            if (!any_pos) {
                continue;
            }
            const int dmax = (cr < (max_blk_del - ep)) ? cr : (max_blk_del - ep);
            for (int d = 0; d <= dmax; ++d) {
                const int ell = ep + d;
                const int kmax_d = theta_ok_blk[r] ? (cr - d) : 0;
                const double inv_pd = inv_p_blk[r][d];
                double* const dst = b_curr.data() + static_cast<std::size_t>(ell) * curr_stride;
                for (u16 v = 0U; v < curr_end; ++v) {
                    double s = g_acc[v][0];
                    for (int k = 1; k <= kmax_d; ++k) {
                        s += g_acc[v][k] * w_dk_blk[r][d][k];
                    }
                    const double cand = inv_pd * s;
                    if (cand > dst[v]) {
                        dst[v] = cand;
                    }
                }
            }
        }
        b_prev.swap(b_curr);
        prev_l = curr_l;
        prev_stride = curr_end;
    }
    out_term.swap(b_prev);
}

template <int kLayers, u16 kStateCap, u16 kFwdCap, u16 kEdgeCap, u16 kTermCap>
inline void compute_base_block_max_sum_log(
    const hydra3::v8_dfa::LayeredDfaTable<kLayers, kStateCap, kFwdCap, kEdgeCap, kTermCap>& tbl,
    const u8* c_blk,
    const bool* theta_ok_blk,
    const double (*log_w_dk_blk)[5][5],
    const double* neg_lp_blk,
    int rc_o,
    int max_blk_del,
    std::vector<double>& out_term
) {
    u16 prev_stride = tbl.layer_tot_end[0][rc_o];
    const u16 term_end = tbl.layer_tot_end[kLayers][rc_o];
    if (prev_stride == 0U || term_end == 0U) {
        out_term.assign(
            static_cast<std::size_t>(max_blk_del + 1) * static_cast<std::size_t>(term_end),
            kNegInf
        );
        return;
    }

    std::vector<double> b_prev(static_cast<std::size_t>(prev_stride), kNegInf);
    std::vector<double> b_curr;
    b_prev[0] = 0.0;

    double g_acc[256][5];
    int prev_l = 0;
    for (int r = 0; r < kLayers; ++r) {
        const int cr = static_cast<int>(c_blk[r]);
        const int curr_l = (prev_l + cr < max_blk_del) ? (prev_l + cr) : max_blk_del;
        const u16 prev_off = tbl.layer_off[r];
        const u16 prev_end = tbl.layer_tot_end[r][rc_o];
        const u16 curr_end = tbl.layer_tot_end[r + 1][rc_o];
        const std::size_t curr_stride = static_cast<std::size_t>(curr_end);
        b_curr.assign(static_cast<std::size_t>(curr_l + 1) * curr_stride, kNegInf);

        const int max_k_face = theta_ok_blk[r] ? cr : 0;
        for (int ep = 0; ep <= prev_l; ++ep) {
            const double* const src = b_prev.data() +
                static_cast<std::size_t>(ep) * static_cast<std::size_t>(prev_stride);
            for (u16 v = 0U; v < curr_end; ++v) {
                for (int k = 0; k <= 4; ++k) {
                    g_acc[v][k] = kNegInf;
                }
            }
            bool any_live = false;
            for (u16 u = 0U; u < prev_end; ++u) {
                const double bu = src[u];
                if (bu == kNegInf) {
                    continue;
                }
                any_live = true;
                const int rem = rc_o - static_cast<int>(tbl.state_tot[prev_off + u]);
                const int kmax = (max_k_face < rem) ? max_k_face : rem;
                const u8* const row = tbl.fwd[prev_off + u];
                for (int k = 0; k <= kmax; ++k) {
                    const u8 v = row[k];
                    if (v != hydra3::v8_dfa::kDeadState) {
                        g_acc[v][k] = logaddexp(g_acc[v][k], bu);
                    }
                }
            }
            if (!any_live) {
                continue;
            }
            const int dmax = (cr < (max_blk_del - ep)) ? cr : (max_blk_del - ep);
            for (int d = 0; d <= dmax; ++d) {
                const int ell = ep + d;
                const int kmax_d = theta_ok_blk[r] ? (cr - d) : 0;
                const double d_nlp = static_cast<double>(d) * neg_lp_blk[r];
                double* const dst = b_curr.data() + static_cast<std::size_t>(ell) * curr_stride;
                for (u16 v = 0U; v < curr_end; ++v) {
                    double s = g_acc[v][0];
                    for (int k = 1; k <= kmax_d; ++k) {
                        if (g_acc[v][k] > kNegInf && log_w_dk_blk[r][d][k] > kNegInf) {
                            s = logaddexp(s, g_acc[v][k] + log_w_dk_blk[r][d][k]);
                        }
                    }
                    if (s > kNegInf) {
                        const double cand = d_nlp + s;
                        if (cand > dst[v]) {
                            dst[v] = cand;
                        }
                    }
                }
            }
        }
        b_prev.swap(b_curr);
        prev_l = curr_l;
        prev_stride = curr_end;
    }
    out_term.swap(b_prev);
}

template <int kLayers, u16 kStateCap, u16 kFwdCap, u16 kMaxWidth, u16 kEdgeCap, u16 kTermCap>
inline void compute_marked_block_max_sum_linear(
    const MarkedLayeredDfaTable<kLayers, kStateCap, kFwdCap, kMaxWidth, kEdgeCap, kTermCap>& tbl,
    const u8* c_blk,
    const bool* theta_ok_blk,
    const double (*w_dk_blk)[5][5],
    const double (*inv_p_blk)[5],
    u16 group_g_mask,
    int rc_o,
    int max_blk_del,
    std::vector<double>& out_term
) {
    u16 prev_stride = tbl.layer_tot_end[0][rc_o];
    const u16 term_end = tbl.layer_tot_end[kLayers][rc_o];
    if (prev_stride == 0U || term_end == 0U) {
        out_term.assign(
            static_cast<std::size_t>(max_blk_del + 1) * static_cast<std::size_t>(term_end),
            0.0
        );
        return;
    }

    std::vector<double> b_prev(static_cast<std::size_t>(prev_stride), 0.0);
    std::vector<double> b_curr;
    b_prev[0] = 1.0;

    std::vector<std::array<double, 5>> g_acc(static_cast<std::size_t>(kMaxWidth));
    int prev_l = 0;
    for (int r = 0; r < kLayers; ++r) {
        const int cr = static_cast<int>(c_blk[r]);
        const int curr_l = (prev_l + cr < max_blk_del) ? (prev_l + cr) : max_blk_del;
        const u16 prev_off = tbl.layer_off[r];
        const u16 prev_end = tbl.layer_tot_end[r][rc_o];
        const u16 curr_end = tbl.layer_tot_end[r + 1][rc_o];
        const std::size_t curr_stride = static_cast<std::size_t>(curr_end);
        b_curr.assign(static_cast<std::size_t>(curr_l + 1) * curr_stride, 0.0);

        const int g = static_cast<int>((group_g_mask >> static_cast<unsigned>(r)) & 1U);
        const int max_k_face = theta_ok_blk[r] ? cr : 0;
        for (int ep = 0; ep <= prev_l; ++ep) {
            const double* const src = b_prev.data() +
                static_cast<std::size_t>(ep) * static_cast<std::size_t>(prev_stride);
            std::memset(
                g_acc.data(),
                0,
                static_cast<std::size_t>(curr_end) * sizeof(std::array<double, 5>)
            );
            bool any_pos = false;
            for (u16 u = 0U; u < prev_end; ++u) {
                const double bu = src[u];
                if (bu == 0.0) {
                    continue;
                }
                any_pos = true;
                const int rem = rc_o - static_cast<int>(tbl.state_tot[prev_off + u]);
                const int kmax = (max_k_face < rem) ? max_k_face : rem;
                const u16* const row = tbl.fwd[prev_off + u][g];
                for (int k = 0; k <= kmax; ++k) {
                    const u16 v = row[k];
                    if (v != kMarkedDeadState) {
                        g_acc[v][static_cast<std::size_t>(k)] += bu;
                    }
                }
            }
            if (!any_pos) {
                continue;
            }
            const int dmax = (cr < (max_blk_del - ep)) ? cr : (max_blk_del - ep);
            for (int d = 0; d <= dmax; ++d) {
                const int ell = ep + d;
                const int kmax_d = theta_ok_blk[r] ? (cr - d) : 0;
                const double inv_pd = inv_p_blk[r][d];
                double* const dst = b_curr.data() + static_cast<std::size_t>(ell) * curr_stride;
                for (u16 v = 0U; v < curr_end; ++v) {
                    double s = g_acc[v][0];
                    for (int k = 1; k <= kmax_d; ++k) {
                        s += g_acc[v][static_cast<std::size_t>(k)] * w_dk_blk[r][d][k];
                    }
                    const double cand = inv_pd * s;
                    if (cand > dst[v]) {
                        dst[v] = cand;
                    }
                }
            }
        }
        b_prev.swap(b_curr);
        prev_l = curr_l;
        prev_stride = curr_end;
    }
    out_term.swap(b_prev);
}

template <int kLayers, u16 kStateCap, u16 kFwdCap, u16 kMaxWidth, u16 kEdgeCap, u16 kTermCap>
inline void compute_marked_block_max_sum_log(
    const MarkedLayeredDfaTable<kLayers, kStateCap, kFwdCap, kMaxWidth, kEdgeCap, kTermCap>& tbl,
    const u8* c_blk,
    const bool* theta_ok_blk,
    const double (*log_w_dk_blk)[5][5],
    const double* neg_lp_blk,
    u16 group_g_mask,
    int rc_o,
    int max_blk_del,
    std::vector<double>& out_term
) {
    u16 prev_stride = tbl.layer_tot_end[0][rc_o];
    const u16 term_end = tbl.layer_tot_end[kLayers][rc_o];
    if (prev_stride == 0U || term_end == 0U) {
        out_term.assign(
            static_cast<std::size_t>(max_blk_del + 1) * static_cast<std::size_t>(term_end),
            kNegInf
        );
        return;
    }

    std::vector<double> b_prev(static_cast<std::size_t>(prev_stride), kNegInf);
    std::vector<double> b_curr;
    b_prev[0] = 0.0;

    std::vector<std::array<double, 5>> g_acc(static_cast<std::size_t>(kMaxWidth));
    int prev_l = 0;
    for (int r = 0; r < kLayers; ++r) {
        const int cr = static_cast<int>(c_blk[r]);
        const int curr_l = (prev_l + cr < max_blk_del) ? (prev_l + cr) : max_blk_del;
        const u16 prev_off = tbl.layer_off[r];
        const u16 prev_end = tbl.layer_tot_end[r][rc_o];
        const u16 curr_end = tbl.layer_tot_end[r + 1][rc_o];
        const std::size_t curr_stride = static_cast<std::size_t>(curr_end);
        b_curr.assign(static_cast<std::size_t>(curr_l + 1) * curr_stride, kNegInf);

        const int g = static_cast<int>((group_g_mask >> static_cast<unsigned>(r)) & 1U);
        const int max_k_face = theta_ok_blk[r] ? cr : 0;
        for (int ep = 0; ep <= prev_l; ++ep) {
            const double* const src = b_prev.data() +
                static_cast<std::size_t>(ep) * static_cast<std::size_t>(prev_stride);
            for (u16 v = 0U; v < curr_end; ++v) {
                g_acc[v].fill(kNegInf);
            }
            bool any_live = false;
            for (u16 u = 0U; u < prev_end; ++u) {
                const double bu = src[u];
                if (bu == kNegInf) {
                    continue;
                }
                any_live = true;
                const int rem = rc_o - static_cast<int>(tbl.state_tot[prev_off + u]);
                const int kmax = (max_k_face < rem) ? max_k_face : rem;
                const u16* const row = tbl.fwd[prev_off + u][g];
                for (int k = 0; k <= kmax; ++k) {
                    const u16 v = row[k];
                    if (v != kMarkedDeadState) {
                        auto& slot = g_acc[v][static_cast<std::size_t>(k)];
                        slot = logaddexp(slot, bu);
                    }
                }
            }
            if (!any_live) {
                continue;
            }
            const int dmax = (cr < (max_blk_del - ep)) ? cr : (max_blk_del - ep);
            for (int d = 0; d <= dmax; ++d) {
                const int ell = ep + d;
                const int kmax_d = theta_ok_blk[r] ? (cr - d) : 0;
                const double d_nlp = static_cast<double>(d) * neg_lp_blk[r];
                double* const dst = b_curr.data() + static_cast<std::size_t>(ell) * curr_stride;
                for (u16 v = 0U; v < curr_end; ++v) {
                    double s = g_acc[v][0];
                    for (int k = 1; k <= kmax_d; ++k) {
                        const double gv = g_acc[v][static_cast<std::size_t>(k)];
                        if (gv > kNegInf && log_w_dk_blk[r][d][k] > kNegInf) {
                            s = logaddexp(s, gv + log_w_dk_blk[r][d][k]);
                        }
                    }
                    if (s > kNegInf) {
                        const double cand = d_nlp + s;
                        if (cand > dst[v]) {
                            dst[v] = cand;
                        }
                    }
                }
            }
        }
        b_prev.swap(b_curr);
        prev_l = curr_l;
        prev_stride = curr_end;
    }
    out_term.swap(b_prev);
}

inline double compute_kokushi_max_sum_linear(
    const SeatSpec& seat,
    const std::array<u8, kTileFaces>& supply,
    const bool theta_ok[kTileFaces],
    const double w_dk[kTileFaces][5][5],
    const double inv_p_pow[kTileFaces][5],
    const double neg_lp_shifted[kTileFaces],
    int k_del
) {
    if (seat.rc_o != 13 || !seat.allow_kokushi) {
        return 0.0;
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
                non_copies[s_non++] = neg_lp_shifted[f];
            }
        }
    }
    if (s_orph < 13) {
        return 0.0;
    }
    std::sort(non_copies, non_copies + s_non, std::greater<double>());
    const int max_non_del = (k_del < s_non) ? k_del : s_non;
    double non_pow[kTileFaces * 4 + 1];
    non_pow[0] = 1.0;
    double pref_lp = 0.0;
    for (int e = 1; e <= max_non_del; ++e) {
        pref_lp += non_copies[e - 1];
        non_pow[e] = std::exp(pref_lp);
        if (!std::isfinite(non_pow[e])) {
            return kPosInf;
        }
    }

    const int l_orph = (k_del < s_orph) ? k_del : s_orph;
    const bool allow_13w = (seat.genbutsu_mask & kOrphanBitMask) == 0ULL;

    double k_prev[4][53] = {};
    double k_curr[4][53] = {};
    double k_final[53] = {};
    k_prev[0][0] = 1.0;

    int prev_l = 0;
    for (int i = 0; i < 13; ++i) {
        const int f = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)];
        const int cf = static_cast<int>(supply[static_cast<std::size_t>(f)]);
        const int curr_l = (prev_l + cf < l_orph) ? (prev_l + cf) : l_orph;
        const bool th_ok = theta_ok[f];
        const bool forb = ((seat.genbutsu_mask >> static_cast<unsigned>(f)) & 1ULL) != 0ULL;

        if (i < 12) {
            for (int st = 0; st < 4; ++st) {
                std::memset(k_curr[st], 0, static_cast<std::size_t>(curr_l + 1) * sizeof(double));
            }
        } else {
            std::memset(k_final, 0, static_cast<std::size_t>(curr_l + 1) * sizeof(double));
        }

        for (int ep = 0; ep <= prev_l; ++ep) {
            const double p0 = k_prev[0][ep];
            const double p1 = k_prev[1][ep];
            const double p2 = k_prev[2][ep];
            const double p3 = k_prev[3][ep];
            if (p0 == 0.0 && p1 == 0.0 && p2 == 0.0 && p3 == 0.0) {
                continue;
            }
            const int dmax = (cf < (l_orph - ep)) ? cf : (l_orph - ep);
            for (int d = 0; d <= dmax; ++d) {
                const int ell = ep + d;
                const int rem = cf - d;
                const double inv_pd = inv_p_pow[f][d];
                const bool ok0 = !forb;
                const bool ok1 = th_ok && (rem >= 1);
                const bool ok2 = th_ok && (rem >= 2);
                const double w1 = ok1 ? w_dk[f][d][1] : 0.0;
                const double w2 = ok2 ? w_dk[f][d][2] : 0.0;

                const double s0 = ok1 ? (p0 * w1) : 0.0;
                const double s1 = (ok1 ? (p1 * w1) : 0.0) + (ok2 ? (p0 * w2) : 0.0);
                const double s2 = (ok0 ? p0 : 0.0) + (ok1 ? (p2 * w1) : 0.0);
                const double s3 =
                    (ok0 ? p1 : 0.0) + (ok1 ? (p3 * w1) : 0.0) + (ok2 ? (p2 * w2) : 0.0);

                if (i < 12) {
                    const double c0 = inv_pd * s0;
                    const double c1 = inv_pd * s1;
                    const double c2 = inv_pd * s2;
                    const double c3 = inv_pd * s3;
                    if (c0 > k_curr[0][ell]) {
                        k_curr[0][ell] = c0;
                    }
                    if (c1 > k_curr[1][ell]) {
                        k_curr[1][ell] = c1;
                    }
                    if (c2 > k_curr[2][ell]) {
                        k_curr[2][ell] = c2;
                    }
                    if (c3 > k_curr[3][ell]) {
                        k_curr[3][ell] = c3;
                    }
                } else {
                    const double cf_val = inv_pd * ((allow_13w ? s0 : 0.0) + s3);
                    if (cf_val > k_final[ell]) {
                        k_final[ell] = cf_val;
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
    double best = 0.0;
    for (int lo = lo_min; lo <= lo_max; ++lo) {
        const int ln = k_del - lo;
        const double cand = k_final[lo] * non_pow[ln];
        if (cand > best) {
            best = cand;
        }
    }
    return best;
}
}  // namespace detail
}  // namespace hydra3::v8_joint_dfa
