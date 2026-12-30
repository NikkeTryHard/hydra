#pragma once

namespace hydra3::v8_joint_dfa {
namespace detail {

struct Sig10Hash {
    std::size_t operator()(const Sig10& s) const noexcept {
        u64 h = 0x9E3779B97F4A7C15ULL;
        for (int i = 0; i < 10; ++i) {
            h ^= static_cast<u64>(s.row[static_cast<std::size_t>(i)]) + 0x9E3779B97F4A7C15ULL +
                (h << 6U) + (h >> 2U);
        }
        return static_cast<std::size_t>(h);
    }
};

struct Sig5U16 {
    std::array<u16, 5> row{};

    bool operator==(const Sig5U16& other) const noexcept {
        return row == other.row;
    }
};

struct Sig5U16Hash {
    std::size_t operator()(const Sig5U16& s) const noexcept {
        u64 h = 0x517CC1B727220A95ULL;
        for (int i = 0; i < 5; ++i) {
            h ^= static_cast<u64>(s.row[static_cast<std::size_t>(i)]) + 0x9E3779B97F4A7C15ULL +
                (h << 6U) + (h >> 2U);
        }
        return static_cast<std::size_t>(h);
    }
};

inline u16 pack_marked_rev_edge(u16 prev, u8 count) noexcept {
    return static_cast<u16>(
        (static_cast<unsigned>(prev) & 0x0FFFU) | (static_cast<unsigned>(count) << 12U)
    );
}

inline u16 unpack_marked_rev_prev(u16 packed) noexcept {
    return static_cast<u16>(packed & 0x0FFFU);
}

inline u8 unpack_marked_rev_count(u16 packed) noexcept {
    return static_cast<u8>((packed >> 12U) & 0x07U);
}

inline i32 intern_marked_terminal(
    u8 scls,
    u8 ch,
    u8 tot,
    std::unordered_map<u32, i32>& tmap,
    std::vector<hydra3::v8_dfa::TermInfo>& terms
) {
    if (scls == kMStdDead && ch == kMChiiDead) {
        return -1;
    }
    const u32 tk =
        static_cast<u32>(scls) | (static_cast<u32>(ch) << 4U) | (static_cast<u32>(tot) << 8U);
    const auto it = tmap.find(tk);
    if (it != tmap.end()) {
        return it->second;
    }
    const i32 tid = static_cast<i32>(terms.size());
    tmap.emplace(tk, tid);
    terms.push_back(hydra3::v8_dfa::TermInfo{scls, ch, tot});
    return tid;
}

// Exact bijection mapping UnifiedTenpaiAutomaton (zero-genbutsu) terminal classes onto
// MarkedGenbutsuAutomaton terminal classes (forb_comp == 0 identically). Both arrays are
// strictly increasing, preserving the exact terminal sort order of both tables.
inline constexpr u8 kFastToMarkedStdCls[hydra3::v8_dfa::kNumStdCls] = {
    kMStdDead,
    kMStdC0,
    kMStdWpOk,
    kMStdCpOnly,
    kMStdW0Ok,
    kMStdCpW0Ok,
};

inline constexpr u8 kFastToMarkedChiiCls[hydra3::v8_dfa::kNumChiiCls] = {
    kMChiiAllPairs,
    kMChiiOneOk,
    kMChiiDead,
};

// Prefix-memoized forward DP on the L1-resident UnifiedTenpaiAutomaton LayeredDfaTable.
// Layers 0..prefix_len are reused directly from root_f (indexed by root_layer_off) without
// copying; layers prefix_len+1..kLayers are computed into local_f (indexed by local_layer_off).
// When root_f == nullptr or prefix_len <= 0, root_f is unused and all layers 0..kLayers live in
// local_f.
template <int kLayers, u16 kStateCap, u16 kFwdCap, u16 kEdgeCap, u16 kTermCap>
inline void fast_table_forward_dp_prefix(
    const hydra3::v8_dfa::LayeredDfaTable<kLayers, kStateCap, kFwdCap, kEdgeCap, kTermCap>& tbl,
    const u8* eff_cap,
    const double (*b_pow)[5],
    int rc_o,
    const double* root_f,
    const u16* root_layer_off,
    int prefix_len,
    double* local_f,
    const u16* local_layer_off
) noexcept {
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
        const u16 tbl_prev_off = tbl.layer_off[r];
        const u16 prev_end = tbl.layer_tot_end[r][rc_o];
        const u16 curr_end = tbl.layer_tot_end[r + 1][rc_o];
        double* const curr = local_f + local_layer_off[r + 1];
        if (curr_end > 0U) {
            std::memset(curr, 0, static_cast<std::size_t>(curr_end) * sizeof(double));
        }
        const double* const prev =
            (root_f != nullptr && root_layer_off != nullptr && eff_prefix > 0 && r == eff_prefix)
            ? (root_f + root_layer_off[r])
            : (local_f + local_layer_off[r]);
        const int cap = static_cast<int>(eff_cap[r]);
        const double* const wp = b_pow[r];
        for (u16 u = 0U; u < prev_end; ++u) {
            const double fu = prev[u];
            if (fu == 0.0) {
                continue;
            }
            const int rem = rc_o - static_cast<int>(tbl.state_tot[tbl_prev_off + u]);
            const int cmax = (cap < rem) ? cap : rem;
            const u8* const row = tbl.fwd[tbl_prev_off + u];
            for (int c = 0; c <= cmax; ++c) {
                const u8 v = row[c];
                if (v != hydra3::v8_dfa::kDeadState) {
                    curr[v] += fu * wp[c];
                }
            }
        }
    }
}

// Split-buffer backward marginals for UnifiedTenpaiAutomaton LayeredDfaTable matching
// fast_table_forward_dp_prefix (layers <= prefix_len read from root_f + root_layer_off[r],
// layers > prefix_len read from local_f + local_layer_off[r]).
template <int kLayers, u16 kStateCap, u16 kFwdCap, u16 kEdgeCap, u16 kTermCap>
inline void fast_table_backward_marginals_split(
    const hydra3::v8_dfa::LayeredDfaTable<kLayers, kStateCap, kFwdCap, kEdgeCap, kTermCap>& tbl,
    const u8* eff_cap,
    const double (*b_pow)[5],
    const double* root_f,
    const u16* root_layer_off,
    int prefix_len,
    const double* local_f,
    const u16* local_layer_off,
    const double* b_term,
    int rc_o,
    double* out_e_cnt
) noexcept {
    assert(rc_o >= 0 && rc_o <= kMaxConcealed);
    if (rc_o < 0 || rc_o > kMaxConcealed) {
        return;
    }
    const int eff_prefix =
        (root_f != nullptr && root_layer_off != nullptr && prefix_len > 0) ? prefix_len : 0;
    double b_layer[2][256];
    const u16 term_end = tbl.layer_tot_end[kLayers][rc_o];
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
        const u16 tbl_prev_off = tbl.layer_off[r];
        const u16 prev_end = tbl.layer_tot_end[r][rc_o];
        const double* const b_curr = b_layer[(r + 1) & 1];
        double* const b_prev = b_layer[r & 1];
        const double* const f_prev =
            (root_f != nullptr && root_layer_off != nullptr && eff_prefix > 0 && r <= eff_prefix)
            ? (root_f + root_layer_off[r])
            : (local_f + local_layer_off[r]);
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
            const int rem = rc_o - static_cast<int>(tbl.state_tot[tbl_prev_off + u]);
            const int cmax = (cap < rem) ? cap : rem;
            const u8* const row = tbl.fwd[tbl_prev_off + u];
            const u8 v0 = row[0];
            double bu = (v0 != hydra3::v8_dfa::kDeadState) ? b_curr[v0] : 0.0;
            double fu_e = 0.0;
            for (int c = 1; c <= cmax; ++c) {
                const u8 v = row[c];
                if (v != hydra3::v8_dfa::kDeadState) {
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

// Split-buffer reverse sampling for UnifiedTenpaiAutomaton LayeredDfaTable matching
// fast_table_forward_dp_prefix (layers <= prefix_len read from root_f + root_layer_off[r],
// layers > prefix_len read from local_f + local_layer_off[r]).
template <int kLayers, u16 kStateCap, u16 kFwdCap, u16 kEdgeCap, u16 kTermCap>
inline void fast_table_reverse_sample_split(
    const hydra3::v8_dfa::LayeredDfaTable<kLayers, kStateCap, kFwdCap, kEdgeCap, kTermCap>& tbl,
    const u8* eff_cap,
    const double (*b_pow)[5],
    const double* root_f,
    const u16* root_layer_off,
    int prefix_len,
    const double* local_f,
    const u16* local_layer_off,
    u8 term_id,
    u64& rng,
    u8* out_counts,
    double* out_log_q_fb
) noexcept {
    const int eff_prefix =
        (root_f != nullptr && root_layer_off != nullptr && prefix_len > 0) ? prefix_len : 0;
    u8 v = term_id;
    for (int r = kLayers - 1; r >= 0; --r) {
        const double* const prev =
            (root_f != nullptr && root_layer_off != nullptr && eff_prefix > 0 && r <= eff_prefix)
            ? (root_f + root_layer_off[r])
            : (local_f + local_layer_off[r]);
        const u8 cap = eff_cap[r];
        const double* const wp = b_pow[r];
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
            const double w = prev[e.prev] * wp[e.count];
            edge_w[n_cand++] = w;
            total_in += w;
        }
        const int ci = hydra3::v8_dfa::detail::sample_discrete(edge_w, n_cand, total_in, rng);
        const hydra3::v8_dfa::RevEdge chosen = tbl.rev_edges[e_beg + static_cast<u16>(ci)];
        out_counts[r] = chosen.count;
        if (out_log_q_fb != nullptr) {
            *out_log_q_fb += std::log(edge_w[ci]) - std::log(total_in);
        }
        v = chosen.prev;
    }
}
}  // namespace detail
}  // namespace hydra3::v8_joint_dfa
