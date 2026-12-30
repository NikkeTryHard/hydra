#pragma once

namespace hydra3::v8_dfa {

template <int kLayers, u16 kStateCap, u16 kFwdCap, u16 kEdgeCap, u16 kTermCap>
struct LayeredDfaTable {
    u16 layer_off[kLayers + 2] = {};
    u16 layer_size[kLayers + 1] = {};
    u16 layer_tot_end[kLayers + 1][kMaxConcealed + 1] = {};
    u16 rev_layer_off[kLayers] = {};
    u16 total_states = 0U;
    u16 fwd_states = 0U;
    u16 total_edges = 0U;
    u16 num_terms = 0U;
    u16 max_in_deg = 0U;

    u8 fwd[kFwdCap][5] = {};
    u8 state_tot[kStateCap] = {};
    u16 rev_offsets[kStateCap + kLayers] = {};
    RevEdge rev_edges[kEdgeCap] = {};
    TermInfo terms[kTermCap] = {};

    std::size_t used_table_bytes() const noexcept {
        const std::size_t roff_cnt = static_cast<std::size_t>(total_states - layer_size[0]) +
            static_cast<std::size_t>(kLayers);
        return static_cast<std::size_t>(fwd_states) * 5U * sizeof(u8) +
            static_cast<std::size_t>(total_states) * sizeof(u8) + roff_cnt * sizeof(u16) +
            static_cast<std::size_t>(total_edges) * sizeof(RevEdge) +
            static_cast<std::size_t>(num_terms) * sizeof(TermInfo);
    }

    void build_from_raw(
        const std::vector<std::array<i32, 5>> raw_trans[kLayers],
        const std::vector<u8> raw_tot[kLayers + 1],
        const std::vector<i32>& raw_term_id,
        const std::vector<TermInfo>& raw_terms
    ) {
        const std::size_t n_terms = raw_terms.size();
        if (n_terms == 0U || n_terms > kTermCap || n_terms >= kDeadState) {
            std::abort();
        }

        std::vector<detail::SortKey> tkeys(n_terms);
        for (std::size_t i = 0U; i < n_terms; ++i) {
            tkeys[i] = detail::SortKey{
                raw_terms[i].tot,
                raw_terms[i].std_cls,
                raw_terms[i].chii_cls,
                static_cast<u16>(i),
            };
        }
        std::sort(tkeys.begin(), tkeys.end(), detail::sort_key_less);

        std::vector<u8> term_old_to_new(n_terms, kDeadState);
        num_terms = static_cast<u16>(n_terms);
        for (std::size_t i = 0U; i < n_terms; ++i) {
            const u16 old_i = tkeys[i].old_id;
            term_old_to_new[old_i] = static_cast<u8>(i);
            terms[i] = raw_terms[old_i];
        }

        std::vector<i32> min_id[kLayers + 1];
        min_id[kLayers].assign(raw_term_id.size(), -1);
        for (std::size_t sid = 0U; sid < raw_term_id.size(); ++sid) {
            if (raw_term_id[sid] >= 0) {
                const auto tidx = static_cast<std::size_t>(raw_term_id[sid]);
                min_id[kLayers][sid] = static_cast<i32>(term_old_to_new[tidx]);
            }
        }

        std::vector<std::array<u8, 5>> sorted_rows[kLayers];
        std::vector<u8> sorted_tot[kLayers + 1];
        sorted_tot[kLayers].resize(n_terms);
        for (std::size_t i = 0U; i < n_terms; ++i) {
            sorted_tot[kLayers][i] = terms[i].tot;
        }
        layer_size[kLayers] = static_cast<u16>(n_terms);

        // Backward Myhill-Nerode minimization pruning dead states, sorting each layer by tot.
        for (int r = kLayers - 1; r >= 0; --r) {
            const std::size_t raw_n = raw_trans[r].size();
            min_id[r].assign(raw_n, -1);
            std::unordered_map<u64, u16> sig_map;
            sig_map.reserve(raw_n * 2U + 16U);
            std::vector<std::array<u8, 5>> uniq_rows;
            std::vector<u8> uniq_tot;
            uniq_rows.reserve(raw_n);
            uniq_tot.reserve(raw_n);

            for (std::size_t sid = 0U; sid < raw_n; ++sid) {
                std::array<u8, 5> row = {
                    kDeadState,
                    kDeadState,
                    kDeadState,
                    kDeadState,
                    kDeadState,
                };
                bool any_live = false;
                for (int c = 0; c <= 4; ++c) {
                    const i32 raw_nxt = raw_trans[r][sid][static_cast<std::size_t>(c)];
                    if (raw_nxt >= 0) {
                        const i32 m_nxt = min_id[r + 1][static_cast<std::size_t>(raw_nxt)];
                        if (m_nxt >= 0) {
                            row[static_cast<std::size_t>(c)] = static_cast<u8>(m_nxt);
                            any_live = true;
                        }
                    }
                }
                if (!any_live) {
                    continue;
                }
                const u64 sig = detail::pack_sig5(row);
                const auto it = sig_map.find(sig);
                if (it == sig_map.end()) {
                    const u16 nid = static_cast<u16>(uniq_rows.size());
                    if (nid >= kDeadState) {
                        std::abort();
                    }
                    sig_map.emplace(sig, nid);
                    uniq_rows.push_back(row);
                    uniq_tot.push_back(raw_tot[r][sid]);
                    min_id[r][sid] = static_cast<i32>(nid);
                } else {
                    if (uniq_tot[it->second] != raw_tot[r][sid]) {
                        std::abort();
                    }
                    min_id[r][sid] = static_cast<i32>(it->second);
                }
            }

            const std::size_t m_n = uniq_rows.size();
            std::vector<detail::SortKey> skeys(m_n);
            for (std::size_t i = 0U; i < m_n; ++i) {
                skeys[i] = detail::SortKey{uniq_tot[i], 0U, 0U, static_cast<u16>(i)};
            }
            std::sort(skeys.begin(), skeys.end(), detail::sort_key_less);

            std::vector<u8> old_to_new(m_n, kDeadState);
            sorted_rows[r].resize(m_n);
            sorted_tot[r].resize(m_n);
            for (std::size_t i = 0U; i < m_n; ++i) {
                const u16 old_i = skeys[i].old_id;
                old_to_new[old_i] = static_cast<u8>(i);
                sorted_rows[r][i] = uniq_rows[old_i];
                sorted_tot[r][i] = uniq_tot[old_i];
            }
            for (std::size_t sid = 0U; sid < raw_n; ++sid) {
                if (min_id[r][sid] >= 0) {
                    const auto old_s = static_cast<std::size_t>(min_id[r][sid]);
                    min_id[r][sid] = static_cast<i32>(old_to_new[old_s]);
                }
            }
            layer_size[r] = static_cast<u16>(m_n);
        }

        if (layer_size[0] != 1U || sorted_tot[0][0] != 0U) {
            std::abort();
        }

        layer_off[0] = 0U;
        for (int r = 0; r <= kLayers; ++r) {
            layer_off[r + 1] = static_cast<u16>(layer_off[r] + layer_size[r]);
            for (u16 u = 0U; u < layer_size[r]; ++u) {
                state_tot[layer_off[r] + u] = sorted_tot[r][u];
            }
            for (int t = 0; t <= kMaxConcealed; ++t) {
                u16 end_u = 0U;
                while (end_u < layer_size[r] && static_cast<int>(sorted_tot[r][end_u]) <= t) {
                    ++end_u;
                }
                layer_tot_end[r][t] = end_u;
            }
        }
        fwd_states = layer_off[kLayers];
        total_states = layer_off[kLayers + 1];
        if (total_states > kStateCap || fwd_states > kFwdCap) {
            std::abort();
        }

        // Flatten forward dense transition table and build count-sorted Reverse-CSR.
        u16 rev_off_cursor = 0U;
        u16 edge_cursor = 0U;
        max_in_deg = 0U;
        for (int r = 0; r < kLayers; ++r) {
            const u16 u_cnt = layer_size[r];
            const u16 v_cnt = layer_size[r + 1];
            std::vector<u16> indeg(v_cnt, 0U);
            for (u16 u = 0U; u < u_cnt; ++u) {
                for (int c = 0; c <= 4; ++c) {
                    const u8 v = sorted_rows[r][u][static_cast<std::size_t>(c)];
                    fwd[layer_off[r] + u][c] = v;
                    if (v != kDeadState) {
                        ++indeg[v];
                    }
                }
            }
            rev_layer_off[r] = rev_off_cursor;
            std::vector<u16> write_pos(v_cnt, 0U);
            for (u16 v = 0U; v < v_cnt; ++v) {
                rev_offsets[rev_off_cursor + v] = edge_cursor;
                write_pos[v] = edge_cursor;
                if (indeg[v] > max_in_deg) {
                    max_in_deg = indeg[v];
                }
                edge_cursor = static_cast<u16>(edge_cursor + indeg[v]);
            }
            rev_offsets[rev_off_cursor + v_cnt] = edge_cursor;
            rev_off_cursor = static_cast<u16>(rev_off_cursor + v_cnt + 1U);
            if (edge_cursor > kEdgeCap || max_in_deg > kMaxRevInDeg) {
                std::abort();
            }

            // Outer loop over c=0..4 guarantees each target v's edge slice is count-sorted.
            for (u8 c = 0U; c <= 4U; ++c) {
                for (u16 u = 0U; u < u_cnt; ++u) {
                    const u8 v = sorted_rows[r][u][c];
                    if (v != kDeadState) {
                        rev_edges[write_pos[v]++] = RevEdge{static_cast<u8>(u), c};
                    }
                }
            }
        }
        total_edges = edge_cursor;
    }

    void forward_dp(
        const u8* eff_cap,
        const double (*b_pow)[5],
        int rc_o,
        double* f_buf
    ) const noexcept {
        assert(rc_o >= 0 && rc_o <= kMaxConcealed);
        if (rc_o < 0 || rc_o > kMaxConcealed) {
            return;
        }
        f_buf[0] = 1.0;
        for (int r = 0; r < kLayers; ++r) {
            const u16 prev_off = layer_off[r];
            const u16 curr_off = layer_off[r + 1];
            const u16 prev_end = layer_tot_end[r][rc_o];
            const u16 curr_end = layer_tot_end[r + 1][rc_o];
            double* const curr = f_buf + curr_off;
            std::memset(curr, 0, static_cast<std::size_t>(curr_end) * sizeof(double));
            const double* const prev = f_buf + prev_off;
            const int cap = static_cast<int>(eff_cap[r]);
            const double* const wp = b_pow[r];
            for (u16 u = 0U; u < prev_end; ++u) {
                const double fu = prev[u];
                if (fu == 0.0) {
                    continue;
                }
                const int rem = rc_o - static_cast<int>(state_tot[prev_off + u]);
                const int cmax = (cap < rem) ? cap : rem;
                const u8* const row = fwd[prev_off + u];
                for (int c = 0; c <= cmax; ++c) {
                    const u8 v = row[c];
                    if (v != kDeadState) {
                        curr[v] += fu * wp[c];
                    }
                }
            }
        }
    }

    void forward_tropical_max(
        const u8* eff_cap,
        const double (*log_w)[5],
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
            for (u16 u = 0U; u < prev_end; ++u) {
                const double fu = prev[u];
                if (fu == detail::kNegInf) {
                    continue;
                }
                const int rem = rc_o - static_cast<int>(state_tot[prev_off + u]);
                const int cmax = (cap < rem) ? cap : rem;
                const u8* const row = fwd[prev_off + u];
                for (int c = 0; c <= cmax; ++c) {
                    const u8 v = row[c];
                    if (v != kDeadState) {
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
        int rc_o,
        u8* out_usable_cap
    ) const noexcept {
        assert(rc_o >= 0 && rc_o <= kMaxConcealed);
        if (rc_o < 0 || rc_o > kMaxConcealed) {
            return;
        }
        bool live[2][256] = {};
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
            u8 max_c = out_usable_cap[r];
            for (u16 u = 0U; u < prev_end; ++u) {
                if (f_prev[u] == detail::kNegInf) {
                    prev_live[u] = false;
                    continue;
                }
                const int rem = rc_o - static_cast<int>(state_tot[prev_off + u]);
                const int cmax = (cap < rem) ? cap : rem;
                const u8* const row = fwd[prev_off + u];
                bool u_live = false;
                for (int c = 0; c <= cmax; ++c) {
                    const u8 v = row[c];
                    if (v != kDeadState && curr_live[v]) {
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

    void backward_marginals(
        const u8* eff_cap,
        const double (*b_pow)[5],
        const double* f_buf,
        const double* b_term,
        int rc_o,
        double* out_e_cnt
    ) const noexcept {
        assert(rc_o >= 0 && rc_o <= kMaxConcealed);
        if (rc_o < 0 || rc_o > kMaxConcealed) {
            return;
        }
        double b_layer[2][256];
        const u16 term_off = layer_off[kLayers];
        const u16 term_end = layer_tot_end[kLayers][rc_o];
        const double* const f_term = f_buf + term_off;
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
            const u16 prev_off = layer_off[r];
            const u16 prev_end = layer_tot_end[r][rc_o];
            const double* const b_curr = b_layer[(r + 1) & 1];
            double* const b_prev = b_layer[r & 1];
            const double* const f_prev = f_buf + prev_off;
            const int cap = static_cast<int>(eff_cap[r]);
            const double* const wp = b_pow[r];
            double e_face = 0.0;
            for (u16 u = 0U; u < prev_end; ++u) {
                const double fu = f_prev[u];
                if (fu == 0.0) {
                    if (r > 0) {
                        b_prev[u] = 0.0;
                    }
                    continue;
                }
                const int rem = rc_o - static_cast<int>(state_tot[prev_off + u]);
                const int cmax = (cap < rem) ? cap : rem;
                const u8* const row = fwd[prev_off + u];
                const u8 v0 = row[0];
                double bu = (v0 != kDeadState) ? b_curr[v0] : 0.0;
                double fu_e = 0.0;
                for (int c = 1; c <= cmax; ++c) {
                    const u8 v = row[c];
                    if (v != kDeadState) {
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

    void reverse_sample(
        const u8* eff_cap,
        const double (*b_pow)[5],
        const double* f_buf,
        u8 term_id,
        u64& rng,
        u8* out_counts,
        double* out_log_q_fb
    ) const noexcept {
        u8 v = term_id;
        for (int r = kLayers - 1; r >= 0; --r) {
            const double* const prev = f_buf + layer_off[r];
            const u8 cap = eff_cap[r];
            const double* const wp = b_pow[r];
            const u16 base = rev_layer_off[r];
            const u16 e_beg = rev_offsets[base + v];
            const u16 e_end = rev_offsets[base + v + 1U];

            double edge_w[kMaxRevInDeg] = {};
            int n_cand = 0;
            double total_in = 0.0;
            for (u16 ei = e_beg; ei < e_end; ++ei) {
                const RevEdge e = rev_edges[ei];
                if (e.count > cap) {
                    break;
                }
                const double w = prev[e.prev] * wp[e.count];
                edge_w[n_cand++] = w;
                total_in += w;
            }
            const int ci = detail::sample_discrete(edge_w, n_cand, total_in, rng);
            const RevEdge chosen = rev_edges[e_beg + static_cast<u16>(ci)];
            out_counts[r] = chosen.count;
            if (out_log_q_fb != nullptr) {
                *out_log_q_fb += std::log(edge_w[ci]) - std::log(total_in);
            }
            v = chosen.prev;
        }
    }

    u8 trace_terminal(const u8* counts) const noexcept {
        u8 s = 0U;
        for (int r = 0; r < kLayers; ++r) {
            const u8 c = counts[r];
            if (c > 4U) {
                return kDeadState;
            }
            s = fwd[layer_off[r] + s][c];
            if (s == kDeadState) {
                return kDeadState;
            }
        }
        return s;
    }
};

using SuitDfaTable =
    LayeredDfaTable<kSuitRanks, kSuitStateCap, kSuitFwdCap, kSuitEdgeCap, kSuitTermCap>;
using HonorDfaTable =
    LayeredDfaTable<kHonorFaces, kHonorStateCap, kHonorFwdCap, kHonorEdgeCap, kHonorTermCap>;
}  // namespace hydra3::v8_dfa
