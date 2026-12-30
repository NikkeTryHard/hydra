#pragma once

namespace hydra3::v8_joint_dfa {
namespace detail_v8_mwd {

// 2-stage reverse sampling from a 4-state saturating dora forward buffer for a non-target group.
template <int kLayers, u16 kStateCap, u16 kFwdCap, u16 kMaxWidth, u16 kEdgeCap, u16 kTermCap>
inline void reverse_sample_dora_table(
    const hydra3::v8_joint_dfa::
        MarkedLayeredDfaTable<kLayers, kStateCap, kFwdCap, kMaxWidth, kEdgeCap, kTermCap>& tbl,
    int group_id,
    const u8* eff_cap,
    const double (*w0)[5],
    const double (*w1)[5],
    const u8 (*d0)[5],
    const u8 (*d1)[5],
    const DoraVec* f_buf,
    u16 group_g_mask,
    u8 term_id,
    int init_grp_dora,
    u64& rng,
    u8* out_counts,
    u8& out_red_mask3,
    double* out_log_q_fb
) noexcept {
    u16 v = static_cast<u16>(term_id);
    int cur_dg = init_grp_dora;

    for (int r = kLayers - 1; r >= 0; --r) {
        const auto* const prev = f_buf + tbl.layer_off[r];
        const u8 cap = eff_cap[r];
        const double* const w0_r = w0[r];
        const double* const w1_r = w1[r];
        const u8* const d0_r = d0[r];
        const u8* const d1_r = d1[r];
        const int g = static_cast<int>((group_g_mask >> static_cast<unsigned>(r)) & 1U);
        const u16 base = tbl.rev_layer_off[r][g];
        const u16 e_beg = tbl.rev_offsets[base + v];
        const u16 e_end = tbl.rev_offsets[base + v + 1U];

        double edge_w[kMarkedMaxRevInDeg] = {};
        int n_cand = 0;
        double total_in = 0.0;
        for (u16 ei = e_beg; ei < e_end; ++ei) {
            const u16 pe = tbl.rev_edges[ei];
            const u8 ec = hydra3::v8_joint_dfa::detail::unpack_marked_rev_count(pe);
            if (ec > cap) {
                break;
            }
            const u16 ep = hydra3::v8_joint_dfa::detail::unpack_marked_rev_prev(pe);
            const auto& fp = prev[ep];
            double w_edge = 0.0;
            const double wt0 = w0_r[ec];
            if (wt0 > 0.0) {
                w_edge += dora_pred_sum(fp, cur_dg, static_cast<int>(d0_r[ec])) * wt0;
            }
            const double wt1 = w1_r[ec];
            if (wt1 > 0.0) {
                w_edge += dora_pred_sum(fp, cur_dg, static_cast<int>(d1_r[ec])) * wt1;
            }
            edge_w[n_cand++] = w_edge;
            total_in += w_edge;
        }

        const int ci = hydra3::v8_dfa::detail::sample_discrete(edge_w, n_cand, total_in, rng);
        const u16 chosen = tbl.rev_edges[e_beg + static_cast<u16>(ci)];
        const u8 ec = hydra3::v8_joint_dfa::detail::unpack_marked_rev_count(chosen);
        const u16 ep = hydra3::v8_joint_dfa::detail::unpack_marked_rev_prev(chosen);
        const auto& fp = prev[ep];

        double sub_w[8] = {};
        int sub_red[8] = {};
        int sub_dp[8] = {};
        int n_sub = 0;
        double sub_tot = 0.0;
        const double wt0 = w0_r[ec];
        if (wt0 > 0.0) {
            const int del = static_cast<int>(d0_r[ec]);
            for (int dp = 0; dp < kNumDoraStates; ++dp) {
                if (sat3_add(dp, del) == cur_dg) {
                    const double fw = fp[static_cast<std::size_t>(dp)] * wt0;
                    if (fw > 0.0) {
                        sub_w[n_sub] = fw;
                        sub_red[n_sub] = 0;
                        sub_dp[n_sub] = dp;
                        ++n_sub;
                        sub_tot += fw;
                    }
                }
            }
        }
        const double wt1 = w1_r[ec];
        if (wt1 > 0.0) {
            const int del = static_cast<int>(d1_r[ec]);
            for (int dp = 0; dp < kNumDoraStates; ++dp) {
                if (sat3_add(dp, del) == cur_dg) {
                    const double fw = fp[static_cast<std::size_t>(dp)] * wt1;
                    if (fw > 0.0) {
                        sub_w[n_sub] = fw;
                        sub_red[n_sub] = 1;
                        sub_dp[n_sub] = dp;
                        ++n_sub;
                        sub_tot += fw;
                    }
                }
            }
        }

        const int si = hydra3::v8_dfa::detail::sample_discrete(sub_w, n_sub, sub_tot, rng);
        out_counts[r] = ec;
        if (sub_red[si] != 0) {
            assert(group_id < 3 && r == 4);
            out_red_mask3 =
                static_cast<u8>(out_red_mask3 | (1U << static_cast<unsigned>(group_id)));
        }
        if (out_log_q_fb != nullptr) {
            *out_log_q_fb += std::log(sub_w[si]) - std::log(total_in);
        }
        v = ep;
        cur_dg = sub_dp[si];
    }
}

// 4-state saturating dora forward DP over the L1-resident UnifiedTenpaiAutomaton
// LayeredDfaTable for non-target groups with zero genbutsu bits.
template <int kLayers, u16 kStateCap, u16 kFwdCap, u16 kEdgeCap, u16 kTermCap>
inline void forward_dora_fast_table(
    const hydra3::v8_dfa::LayeredDfaTable<kLayers, kStateCap, kFwdCap, kEdgeCap, kTermCap>& tbl,
    const u8* eff_cap,
    const double (*w0)[5],
    const double (*w1)[5],
    const u8 (*d0)[5],
    const u8 (*d1)[5],
    int rc_o,
    DoraVec* f_buf
) noexcept {
    f_buf[0] = DoraVec{{1.0, 0.0, 0.0, 0.0}};
    for (int r = 0; r < kLayers; ++r) {
        const u16 prev_off = tbl.layer_off[r];
        const u16 curr_off = tbl.layer_off[r + 1];
        const u16 prev_end = tbl.layer_tot_end[r][rc_o];
        const u16 curr_end = tbl.layer_tot_end[r + 1][rc_o];
        auto* const curr = f_buf + curr_off;
        std::fill_n(curr, static_cast<std::size_t>(curr_end), DoraVec{{0.0, 0.0, 0.0, 0.0}});
        const auto* const prev = f_buf + prev_off;
        const int cap = static_cast<int>(eff_cap[r]);
        const double* const w0_r = w0[r];
        const double* const w1_r = w1[r];
        const u8* const d0_r = d0[r];
        const u8* const d1_r = d1[r];
        const bool has_w1 = (w1_r[1] > 0.0 || w1_r[2] > 0.0 || w1_r[3] > 0.0 || w1_r[4] > 0.0);

        for (u16 u = 0U; u < prev_end; ++u) {
            const double fu0 = prev[u][0];
            const double fu1 = prev[u][1];
            const double fu2 = prev[u][2];
            const double fu3 = prev[u][3];
            if (fu0 == 0.0 && fu1 == 0.0 && fu2 == 0.0 && fu3 == 0.0) {
                continue;
            }
            const double s23 = fu2 + fu3;
            const double s123 = fu1 + s23;
            const double s0123 = fu0 + s123;
            alignas(32) const double sh[4][4] = {
                {fu0, fu1, fu2, fu3},
                {0.0, fu0, fu1, s23},
                {0.0, 0.0, fu0, s123},
                {0.0, 0.0, 0.0, s0123},
            };
            const int rem = rc_o - static_cast<int>(tbl.state_tot[prev_off + u]);
            const int cmax = (cap < rem) ? cap : rem;
            const u8* const row = tbl.fwd[prev_off + u];
            for (int c = 0; c <= cmax; ++c) {
                const u8 v = row[c];
                if (v == hydra3::v8_dfa::kDeadState) {
                    continue;
                }
                double* const dst = curr[v].data();
                const double wt0 = w0_r[c];
                if (wt0 > 0.0) {
                    assert(std::isfinite(wt0));
                    const double* const sv = sh[d0_r[c]];
                    for (int d = 0; d < kNumDoraStates; ++d) {
                        dst[d] += sv[d] * wt0;
                    }
                }
                if (has_w1) {
                    const double wt1 = w1_r[c];
                    if (wt1 > 0.0) {
                        assert(std::isfinite(wt1));
                        const double* const sv = sh[d1_r[c]];
                        for (int d = 0; d < kNumDoraStates; ++d) {
                            dst[d] += sv[d] * wt1;
                        }
                    }
                }
            }
        }
    }
}

// 2-stage reverse sampling from a 4-state saturating dora forward buffer over the
// L1-resident UnifiedTenpaiAutomaton LayeredDfaTable.
template <int kLayers, u16 kStateCap, u16 kFwdCap, u16 kEdgeCap, u16 kTermCap>
inline void reverse_sample_dora_fast_table(
    const hydra3::v8_dfa::LayeredDfaTable<kLayers, kStateCap, kFwdCap, kEdgeCap, kTermCap>& tbl,
    int group_id,
    const u8* eff_cap,
    const double (*w0)[5],
    const double (*w1)[5],
    const u8 (*d0)[5],
    const u8 (*d1)[5],
    const DoraVec* f_buf,
    u8 term_id,
    int init_grp_dora,
    u64& rng,
    u8* out_counts,
    u8& out_red_mask3,
    double* out_log_q_fb
) noexcept {
    u8 v = term_id;
    int cur_dg = init_grp_dora;

    for (int r = kLayers - 1; r >= 0; --r) {
        const auto* const prev = f_buf + tbl.layer_off[r];
        const u8 cap = eff_cap[r];
        const double* const w0_r = w0[r];
        const double* const w1_r = w1[r];
        const u8* const d0_r = d0[r];
        const u8* const d1_r = d1[r];
        const u16 base = tbl.rev_layer_off[r];
        const u16 e_beg = tbl.rev_offsets[base + v];
        const u16 e_end = tbl.rev_offsets[base + v + 1U];

        double edge_w[hydra3::v8_dfa::kMaxRevInDeg] = {};
        int n_cand = 0;
        double total_in = 0.0;
        for (u16 ei = e_beg; ei < e_end; ++ei) {
            const hydra3::v8_dfa::RevEdge e = tbl.rev_edges[ei];
            if (e.count > cap) {
                break;
            }
            const auto& fp = prev[e.prev];
            double w_edge = 0.0;
            const double wt0 = w0_r[e.count];
            if (wt0 > 0.0) {
                w_edge += dora_pred_sum(fp, cur_dg, static_cast<int>(d0_r[e.count])) * wt0;
            }
            const double wt1 = w1_r[e.count];
            if (wt1 > 0.0) {
                w_edge += dora_pred_sum(fp, cur_dg, static_cast<int>(d1_r[e.count])) * wt1;
            }
            edge_w[n_cand++] = w_edge;
            total_in += w_edge;
        }

        const int ci = hydra3::v8_dfa::detail::sample_discrete(edge_w, n_cand, total_in, rng);
        const hydra3::v8_dfa::RevEdge chosen = tbl.rev_edges[e_beg + static_cast<u16>(ci)];
        const u8 ec = chosen.count;
        const u8 ep = chosen.prev;
        const auto& fp = prev[ep];

        double sub_w[8] = {};
        int sub_red[8] = {};
        int sub_dp[8] = {};
        int n_sub = 0;
        double sub_tot = 0.0;
        const double wt0 = w0_r[ec];
        if (wt0 > 0.0) {
            const int del = static_cast<int>(d0_r[ec]);
            for (int dp = 0; dp < kNumDoraStates; ++dp) {
                if (sat3_add(dp, del) == cur_dg) {
                    const double fw = fp[static_cast<std::size_t>(dp)] * wt0;
                    if (fw > 0.0) {
                        sub_w[n_sub] = fw;
                        sub_red[n_sub] = 0;
                        sub_dp[n_sub] = dp;
                        ++n_sub;
                        sub_tot += fw;
                    }
                }
            }
        }
        const double wt1 = w1_r[ec];
        if (wt1 > 0.0) {
            const int del = static_cast<int>(d1_r[ec]);
            for (int dp = 0; dp < kNumDoraStates; ++dp) {
                if (sat3_add(dp, del) == cur_dg) {
                    const double fw = fp[static_cast<std::size_t>(dp)] * wt1;
                    if (fw > 0.0) {
                        sub_w[n_sub] = fw;
                        sub_red[n_sub] = 1;
                        sub_dp[n_sub] = dp;
                        ++n_sub;
                        sub_tot += fw;
                    }
                }
            }
        }

        const int si = hydra3::v8_dfa::detail::sample_discrete(sub_w, n_sub, sub_tot, rng);
        out_counts[r] = ec;
        if (sub_red[si] != 0) {
            assert(group_id < 3 && r == 4);
            out_red_mask3 =
                static_cast<u8>(out_red_mask3 | (1U << static_cast<unsigned>(group_id)));
        }
        if (out_log_q_fb != nullptr) {
            *out_log_q_fb += std::log(sub_w[si]) - std::log(total_in);
        }
        v = ep;
        cur_dg = sub_dp[si];
    }
}
}  // namespace detail_v8_mwd
}  // namespace hydra3::v8_joint_dfa
