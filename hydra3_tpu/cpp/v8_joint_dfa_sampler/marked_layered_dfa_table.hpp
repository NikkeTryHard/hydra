#pragma once

namespace hydra3::v8_joint_dfa {
template <int kLayers, u16 kStateCap, u16 kFwdCap, u16 kMaxWidth, u16 kEdgeCap, u16 kTermCap>
struct MarkedLayeredDfaTable {
    u16 layer_off[kLayers + 2] = {};
    u16 layer_size[kLayers + 1] = {};
    u16 layer_tot_end[kLayers + 1][kMaxConcealed + 1] = {};
    u16 rev_layer_off[kLayers][2] = {};
    u32 raw_states = 0U;
    u16 total_states = 0U;
    u16 fwd_states = 0U;
    u16 max_layer_width = 0U;
    u16 total_edges = 0U;
    u16 num_terms = 0U;
    u16 max_in_deg = 0U;

    u16 fwd[kFwdCap][2][5] = {};
    u8 state_tot[kStateCap] = {};
    u16 rev_offsets[(kStateCap + kLayers) * 2U] = {};
    u16 rev_edges[kEdgeCap] = {};
    hydra3::v8_dfa::TermInfo terms[kTermCap] = {};

    std::size_t used_table_bytes() const noexcept {
        const std::size_t roff_cnt = 2U *
            (static_cast<std::size_t>(total_states - layer_size[0]) +
             static_cast<std::size_t>(kLayers));
        return static_cast<std::size_t>(fwd_states) * 10U * sizeof(u16) +
            static_cast<std::size_t>(total_states) * sizeof(u8) + roff_cnt * sizeof(u16) +
            static_cast<std::size_t>(total_edges) * sizeof(u16) +
            static_cast<std::size_t>(num_terms) * sizeof(hydra3::v8_dfa::TermInfo);
    }

    MarkedSuitDfaCensus census() const noexcept {
        return MarkedSuitDfaCensus{
            raw_states,
            static_cast<u32>(total_states),
            static_cast<u32>(fwd_states),
            static_cast<u32>(max_layer_width),
            static_cast<u32>(total_edges),
            static_cast<u32>(num_terms),
            used_table_bytes(),
        };
    }

    void build_from_raw(
        const std::vector<std::array<i32, 10>> raw_trans[kLayers],
        const std::vector<u8> raw_tot[kLayers + 1],
        const std::vector<i32>& raw_term_id,
        const std::vector<hydra3::v8_dfa::TermInfo>& raw_terms
    );

    void forward_dp_prefix(
        const u8* eff_cap,
        const double (*b_pow)[5],
        u16 group_g_mask,
        int rc_o,
        const double* root_f,
        const u16* root_layer_off,
        int prefix_len,
        double* local_f,
        const u16* local_layer_off
    ) const noexcept {
        assert(rc_o >= 0 && rc_o <= kMaxConcealed);
        const int eff_prefix =
            (root_f != nullptr && root_layer_off != nullptr && prefix_len > 0) ? prefix_len : 0;
        if (rc_o < 0 || rc_o > kMaxConcealed || eff_prefix >= kLayers) {
            return;
        }
        if (eff_prefix == 0) {
            local_f[local_layer_off[0]] = 1.0;
        }
        for (int r = eff_prefix; r < kLayers; ++r) {
            const u16 tbl_prev_off = layer_off[r];
            const u16 prev_end = layer_tot_end[r][rc_o];
            const u16 curr_end = layer_tot_end[r + 1][rc_o];
            double* const curr = local_f + local_layer_off[r + 1];
            if (curr_end > 0U) {
                std::memset(curr, 0, static_cast<std::size_t>(curr_end) * sizeof(double));
            }
            const double* const prev = (root_f != nullptr && root_layer_off != nullptr &&
                                        eff_prefix > 0 && r == eff_prefix)
                ? (root_f + root_layer_off[r])
                : (local_f + local_layer_off[r]);
            const int cap = static_cast<int>(eff_cap[r]);
            const double* const wp = b_pow[r];
            const int g = static_cast<int>((group_g_mask >> static_cast<unsigned>(r)) & 1U);
            for (u16 u = 0U; u < prev_end; ++u) {
                const double fu = prev[u];
                if (fu == 0.0) {
                    continue;
                }
                const int rem = rc_o - static_cast<int>(state_tot[tbl_prev_off + u]);
                const int cmax = (cap < rem) ? cap : rem;
                const u16* const row = fwd[tbl_prev_off + u][g];
                for (int c = 0; c <= cmax; ++c) {
                    const u16 v = row[c];
                    if (v != kMarkedDeadState) {
                        curr[v] += fu * wp[c];
                    }
                }
            }
        }
    }

    void forward_dp(
        const u8* eff_cap,
        const double (*b_pow)[5],
        u16 group_g_mask,
        int rc_o,
        double* f_buf
    ) const noexcept {
        forward_dp_prefix(
            eff_cap,
            b_pow,
            group_g_mask,
            rc_o,
            nullptr,
            nullptr,
            0,
            f_buf,
            layer_off
        );
    }

    void forward_tropical_max(
        const u8* eff_cap,
        const double (*log_w)[5],
        u16 group_g_mask,
        int rc_o,
        double* max_buf
    ) const noexcept {
        assert(rc_o >= 0 && rc_o <= kMaxConcealed);
        if (rc_o < 0 || rc_o > kMaxConcealed) {
            return;
        }
        max_buf[0] = 0.0;
        for (int r = 0; r < kLayers; ++r) {
            const u16 prev_off = layer_off[r];
            const u16 curr_off = layer_off[r + 1];
            const u16 prev_end = layer_tot_end[r][rc_o];
            const u16 curr_end = layer_tot_end[r + 1][rc_o];
            double* const curr = max_buf + curr_off;
            for (u16 v = 0U; v < curr_end; ++v) {
                curr[v] = detail::kNegInf;
            }
            const double* const prev = max_buf + prev_off;
            const int cap = static_cast<int>(eff_cap[r]);
            const double* const lw = log_w[r];
            const int g = static_cast<int>((group_g_mask >> static_cast<unsigned>(r)) & 1U);
            for (u16 u = 0U; u < prev_end; ++u) {
                const double fu = prev[u];
                if (fu == detail::kNegInf) {
                    continue;
                }
                const int rem = rc_o - static_cast<int>(state_tot[prev_off + u]);
                const int cmax = (cap < rem) ? cap : rem;
                const u16* const row = fwd[prev_off + u][g];
                for (int c = 0; c <= cmax; ++c) {
                    const u16 v = row[c];
                    if (v != kMarkedDeadState) {
                        const double cand = fu + lw[c];
                        if (cand > curr[v]) {
                            curr[v] = cand;
                        }
                    }
                }
            }
        }
    }

    void backward_usable_caps(
        const u8* orig_cap,
        const double* max_buf,
        const bool* term_live,
        u16 group_g_mask,
        int rc_o,
        u8* out_usable_cap
    ) const noexcept {
        assert(rc_o >= 0 && rc_o <= kMaxConcealed);
        if (rc_o < 0 || rc_o > kMaxConcealed) {
            return;
        }
        bool live[2][kMaxWidth] = {};
        const u16 term_off = layer_off[kLayers];
        const u16 term_end = layer_tot_end[kLayers][rc_o];
        bool any_live = false;
        for (u16 q = 0U; q < term_end; ++q) {
            const bool lv = term_live[q] && (max_buf[term_off + q] > detail::kNegInf);
            live[kLayers & 1][q] = lv;
            any_live = any_live || lv;
        }
        if (!any_live) {
            return;
        }
        for (int r = kLayers - 1; r >= 0; --r) {
            const u16 prev_off = layer_off[r];
            const u16 prev_end = layer_tot_end[r][rc_o];
            const bool* const curr_live = live[(r + 1) & 1];
            bool* const prev_live = live[r & 1];
            const double* const f_prev = max_buf + prev_off;
            const int cap = static_cast<int>(orig_cap[r]);
            const int g = static_cast<int>((group_g_mask >> static_cast<unsigned>(r)) & 1U);
            u8 max_c = out_usable_cap[r];
            for (u16 u = 0U; u < prev_end; ++u) {
                if (f_prev[u] == detail::kNegInf) {
                    prev_live[u] = false;
                    continue;
                }
                const int rem = rc_o - static_cast<int>(state_tot[prev_off + u]);
                const int cmax = (cap < rem) ? cap : rem;
                const u16* const row = fwd[prev_off + u][g];
                bool u_live = false;
                for (int c = 0; c <= cmax; ++c) {
                    const u16 v = row[c];
                    if (v != kMarkedDeadState && curr_live[v]) {
                        u_live = true;
                        if (static_cast<u8>(c) > max_c) {
                            max_c = static_cast<u8>(c);
                        }
                    }
                }
                prev_live[u] = u_live;
            }
            out_usable_cap[r] = max_c;
        }
    }

    void backward_marginals_split(
        const u8* eff_cap,
        const double (*b_pow)[5],
        const double* root_f,
        const u16* root_layer_off,
        int prefix_len,
        const double* local_f,
        const u16* local_layer_off,
        const double* b_term,
        u16 group_g_mask,
        int rc_o,
        double* out_e_cnt
    ) const noexcept {
        assert(rc_o >= 0 && rc_o <= kMaxConcealed);
        if (rc_o < 0 || rc_o > kMaxConcealed) {
            return;
        }
        const int eff_prefix =
            (root_f != nullptr && root_layer_off != nullptr && prefix_len > 0) ? prefix_len : 0;
        double b_layer[2][kMaxWidth];
        const u16 term_end = layer_tot_end[kLayers][rc_o];
        const double* const f_term =
            (root_f != nullptr && root_layer_off != nullptr && eff_prefix >= kLayers)
            ? (root_f + root_layer_off[kLayers])
            : (local_f + local_layer_off[kLayers]);
        double* const b_term_dst = b_layer[kLayers & 1];
        bool any_live = false;
        for (u16 q = 0U; q < term_end; ++q) {
            const double bt = (f_term[q] > 0.0) ? b_term[q] : 0.0;
            b_term_dst[q] = bt;
            if (bt > 0.0) {
                any_live = true;
            }
        }
        if (!any_live) {
            for (int r = 0; r < kLayers; ++r) {
                out_e_cnt[r] = 0.0;
            }
            return;
        }
        for (int r = kLayers - 1; r >= 0; --r) {
            const u16 tbl_prev_off = layer_off[r];
            const u16 prev_end = layer_tot_end[r][rc_o];
            const double* const b_curr = b_layer[(r + 1) & 1];
            double* const b_prev = b_layer[r & 1];
            const double* const f_prev = (root_f != nullptr && root_layer_off != nullptr &&
                                          eff_prefix > 0 && r <= eff_prefix)
                ? (root_f + root_layer_off[r])
                : (local_f + local_layer_off[r]);
            const int cap = static_cast<int>(eff_cap[r]);
            const double* const wp = b_pow[r];
            const int g = static_cast<int>((group_g_mask >> static_cast<unsigned>(r)) & 1U);
            double e_face = 0.0;
            for (u16 u = 0U; u < prev_end; ++u) {
                const double fu = f_prev[u];
                if (fu == 0.0) {
                    if (r > 0) {
                        b_prev[u] = 0.0;
                    }
                    continue;
                }
                const int rem = rc_o - static_cast<int>(state_tot[tbl_prev_off + u]);
                const int cmax = (cap < rem) ? cap : rem;
                const u16* const row = fwd[tbl_prev_off + u][g];
                const u16 v0 = row[0];
                double bu = (v0 != kMarkedDeadState) ? b_curr[v0] : 0.0;
                double fu_e = 0.0;
                for (int c = 1; c <= cmax; ++c) {
                    const u16 v = row[c];
                    if (v != kMarkedDeadState) {
                        const double wb = wp[c] * b_curr[v];
                        bu += wb;
                        fu_e += static_cast<double>(c) * wb;
                    }
                }
                if (fu_e > 0.0) {
                    e_face += fu * fu_e;
                }
                if (r > 0) {
                    b_prev[u] = bu;
                }
            }
            out_e_cnt[r] = e_face;
        }
    }

    void backward_marginals(
        const u8* eff_cap,
        const double (*b_pow)[5],
        const double* f_buf,
        const double* b_term,
        u16 group_g_mask,
        int rc_o,
        double* out_e_cnt
    ) const noexcept {
        backward_marginals_split(
            eff_cap,
            b_pow,
            nullptr,
            nullptr,
            0,
            f_buf,
            layer_off,
            b_term,
            group_g_mask,
            rc_o,
            out_e_cnt
        );
    }

    void reverse_sample_split(
        const u8* eff_cap,
        const double (*b_pow)[5],
        const double* root_f,
        const u16* root_layer_off,
        int prefix_len,
        const double* local_f,
        const u16* local_layer_off,
        u16 group_g_mask,
        u8 term_id,
        u64& rng,
        u8* out_counts,
        double* out_log_q_fb
    ) const noexcept {
        const int eff_prefix =
            (root_f != nullptr && root_layer_off != nullptr && prefix_len > 0) ? prefix_len : 0;
        u16 v = static_cast<u16>(term_id);
        for (int r = kLayers - 1; r >= 0; --r) {
            const double* const prev = (root_f != nullptr && root_layer_off != nullptr &&
                                        eff_prefix > 0 && r <= eff_prefix)
                ? (root_f + root_layer_off[r])
                : (local_f + local_layer_off[r]);
            const u8 cap = eff_cap[r];
            const double* const wp = b_pow[r];
            const int g = static_cast<int>((group_g_mask >> static_cast<unsigned>(r)) & 1U);
            const u16 base = rev_layer_off[r][g];
            const u16 e_beg = rev_offsets[base + v];
            const u16 e_end = rev_offsets[base + v + 1U];

            double edge_w[kMarkedMaxRevInDeg] = {};
            int n_cand = 0;
            double total_in = 0.0;
            for (u16 ei = e_beg; ei < e_end; ++ei) {
                const u16 pe = rev_edges[ei];
                const u8 ec = detail::unpack_marked_rev_count(pe);
                if (ec > cap) {
                    break;
                }
                const u16 ep = detail::unpack_marked_rev_prev(pe);
                const double w = prev[ep] * wp[ec];
                edge_w[n_cand++] = w;
                total_in += w;
            }
            const int ci = hydra3::v8_dfa::detail::sample_discrete(edge_w, n_cand, total_in, rng);
            const u16 chosen = rev_edges[e_beg + static_cast<u16>(ci)];
            out_counts[r] = detail::unpack_marked_rev_count(chosen);
            if (out_log_q_fb != nullptr) {
                *out_log_q_fb += std::log(edge_w[ci]) - std::log(total_in);
            }
            v = detail::unpack_marked_rev_prev(chosen);
        }
    }

    void reverse_sample(
        const u8* eff_cap,
        const double (*b_pow)[5],
        const double* f_buf,
        u16 group_g_mask,
        u8 term_id,
        u64& rng,
        u8* out_counts,
        double* out_log_q_fb
    ) const noexcept {
        reverse_sample_split(
            eff_cap,
            b_pow,
            nullptr,
            nullptr,
            0,
            f_buf,
            layer_off,
            group_g_mask,
            term_id,
            rng,
            out_counts,
            out_log_q_fb
        );
    }

    u16 trace_terminal(const u8* counts, u16 group_g_mask) const noexcept {
        u16 s = 0U;
        for (int r = 0; r < kLayers; ++r) {
            const u8 c = counts[r];
            if (c > 4U) {
                return kMarkedDeadState;
            }
            const int g = static_cast<int>((group_g_mask >> static_cast<unsigned>(r)) & 1U);
            s = fwd[layer_off[r] + s][g][c];
            if (s == kMarkedDeadState) {
                return kMarkedDeadState;
            }
        }
        return s;
    }
};
}  // namespace hydra3::v8_joint_dfa
