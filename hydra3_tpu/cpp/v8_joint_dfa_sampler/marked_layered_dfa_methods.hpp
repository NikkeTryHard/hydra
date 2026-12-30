#pragma once

namespace hydra3::v8_joint_dfa {
template <int kLayers, u16 kStateCap, u16 kFwdCap, u16 kMaxWidth, u16 kEdgeCap, u16 kTermCap>
inline void MarkedLayeredDfaTable<kLayers, kStateCap, kFwdCap, kMaxWidth, kEdgeCap, kTermCap>::
    build_from_raw(
        const std::vector<std::array<i32, 10>> raw_trans[kLayers],
        const std::vector<u8> raw_tot[kLayers + 1],
        const std::vector<i32>& raw_term_id,
        const std::vector<hydra3::v8_dfa::TermInfo>& raw_terms
    ) {
    using hydra3::v8_dfa::detail::sort_key_less;
    using hydra3::v8_dfa::detail::SortKey;

    raw_states = 0U;
    for (int r = 0; r <= kLayers; ++r) {
        raw_states += static_cast<u32>(raw_tot[r].size());
    }

    const std::size_t n_terms = raw_terms.size();
    if (n_terms == 0U || n_terms > kTermCap || n_terms >= kMaxWidth) {
        std::abort();
    }

    std::vector<SortKey> tkeys(n_terms);
    for (std::size_t i = 0U; i < n_terms; ++i) {
        tkeys[i] = SortKey{
            raw_terms[i].tot,
            raw_terms[i].std_cls,
            raw_terms[i].chii_cls,
            static_cast<u16>(i),
        };
    }
    std::sort(tkeys.begin(), tkeys.end(), sort_key_less);

    std::vector<u16> term_old_to_new(n_terms, kMarkedDeadState);
    num_terms = static_cast<u16>(n_terms);
    for (std::size_t i = 0U; i < n_terms; ++i) {
        const u16 old_i = tkeys[i].old_id;
        term_old_to_new[old_i] = static_cast<u16>(i);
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

    std::vector<std::array<u16, 10>> sorted_rows[kLayers];
    std::vector<u8> sorted_tot[kLayers + 1];
    sorted_tot[kLayers].resize(n_terms);
    for (std::size_t i = 0U; i < n_terms; ++i) {
        sorted_tot[kLayers][i] = terms[i].tot;
    }
    layer_size[kLayers] = static_cast<u16>(n_terms);
    max_layer_width = layer_size[kLayers];

    for (int r = kLayers - 1; r >= 0; --r) {
        const std::size_t raw_n = raw_trans[r].size();
        min_id[r].assign(raw_n, -1);
        std::unordered_map<detail::Sig10, u16, detail::Sig10Hash> sig_map;
        sig_map.reserve(raw_n * 2U + 16U);
        std::vector<std::array<u16, 10>> uniq_rows;
        std::vector<u8> uniq_tot;
        uniq_rows.reserve(raw_n);
        uniq_tot.reserve(raw_n);

        for (std::size_t sid = 0U; sid < raw_n; ++sid) {
            detail::Sig10 sig;
            sig.row.fill(kMarkedDeadState);
            bool any_live = false;
            for (int sym = 0; sym < 10; ++sym) {
                const i32 raw_nxt = raw_trans[r][sid][static_cast<std::size_t>(sym)];
                if (raw_nxt >= 0) {
                    const i32 m_nxt = min_id[r + 1][static_cast<std::size_t>(raw_nxt)];
                    if (m_nxt >= 0) {
                        sig.row[static_cast<std::size_t>(sym)] = static_cast<u16>(m_nxt);
                        any_live = true;
                    }
                }
            }
            if (!any_live) {
                continue;
            }
            const auto it = sig_map.find(sig);
            if (it == sig_map.end()) {
                const u16 nid = static_cast<u16>(uniq_rows.size());
                if (nid >= kMaxWidth) {
                    std::abort();
                }
                sig_map.emplace(sig, nid);
                uniq_rows.push_back(sig.row);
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
        std::vector<SortKey> skeys(m_n);
        for (std::size_t i = 0U; i < m_n; ++i) {
            skeys[i] = SortKey{uniq_tot[i], 0U, 0U, static_cast<u16>(i)};
        }
        std::sort(skeys.begin(), skeys.end(), sort_key_less);

        std::vector<u16> old_to_new(m_n, kMarkedDeadState);
        sorted_rows[r].resize(m_n);
        sorted_tot[r].resize(m_n);
        for (std::size_t i = 0U; i < m_n; ++i) {
            const u16 old_i = skeys[i].old_id;
            old_to_new[old_i] = static_cast<u16>(i);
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
        if (layer_size[r] > max_layer_width) {
            max_layer_width = layer_size[r];
        }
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

    u16 rev_off_cursor = 0U;
    u32 edge_cursor = 0U;
    max_in_deg = 0U;
    for (int r = 0; r < kLayers; ++r) {
        const u16 u_cnt = layer_size[r];
        const u16 v_cnt = layer_size[r + 1];
        for (int g = 0; g < 2; ++g) {
            std::vector<u16> indeg(v_cnt, 0U);
            for (u16 u = 0U; u < u_cnt; ++u) {
                for (int c = 0; c <= 4; ++c) {
                    const u16 v = sorted_rows[r][u][static_cast<std::size_t>(g * 5 + c)];
                    fwd[layer_off[r] + u][g][c] = v;
                    if (v != kMarkedDeadState) {
                        ++indeg[v];
                    }
                }
            }
            rev_layer_off[r][g] = rev_off_cursor;
            std::vector<u16> write_pos(v_cnt, 0U);
            for (u16 v = 0U; v < v_cnt; ++v) {
                rev_offsets[rev_off_cursor + v] = static_cast<u16>(edge_cursor);
                write_pos[v] = static_cast<u16>(edge_cursor);
                if (indeg[v] > max_in_deg) {
                    max_in_deg = indeg[v];
                }
                edge_cursor += static_cast<u32>(indeg[v]);
            }
            if (edge_cursor > kEdgeCap || max_in_deg > kMarkedMaxRevInDeg) {
                std::abort();
            }
            rev_offsets[rev_off_cursor + v_cnt] = static_cast<u16>(edge_cursor);
            rev_off_cursor = static_cast<u16>(rev_off_cursor + v_cnt + 1U);

            for (u8 c = 0U; c <= 4U; ++c) {
                for (u16 u = 0U; u < u_cnt; ++u) {
                    const u16 v = sorted_rows[r][u][static_cast<std::size_t>(g * 5 + c)];
                    if (v != kMarkedDeadState) {
                        rev_edges[write_pos[v]++] = detail::pack_marked_rev_edge(u, c);
                    }
                }
            }
        }
    }
    total_edges = static_cast<u16>(edge_cursor);
}
}  // namespace hydra3::v8_joint_dfa
