#pragma once
// Exact Forward-Backward Unified Tenpai DFA for Hydra3 v8 (ADR-V8-SEPARATE-PERF-KERNELS).
//
// Implements the exact layered forward-backward tenpai sampler whose eight core theorems
// (partition identity, positivity/zero dead-end, telescoping log q(h), path-to-hand bijection
// with zero multi-wait or Ryanpeikou/Chiitoi overlap, tile & supply conservation, unbiased
// importance sampling, exact B1 odds absorption, and S_3 suit-symmetry 3x table compression)
// are machine-verified in experiments/lean/HydraProofs/V8UnifiedTenpaiDfa.lean.
//
// Architecture:
//   - Single minimal 9-face suit automaton (1,112 states / 4,367 edges, max layer width 239,
//     ~17.6 KiB L1-resident) reused 3x across man/pin/sou via S_3 symmetry, jointly tracking
//     exact standard-form tenpai classes (C0, WP, CP_ONLY, W0_ONLY, CP_W0 with 4-copy wait
//     exclusion) AND Chiitoitsu classes (ALL_PAIRS, ONE_SINGLE, DEAD) plus exact tile sum.
//   - Single minimal 7-face honor automaton (118 states / 274 edges, ~1.2 KiB).
//   - Exact 20-state inter-suit combination DP accepting Standard U Chiitoitsu with ZERO
//     double-counting on the 32,676 Ryanpeikou/Chiitoitsu overlap hands, plus exact disjoint
//     157-shape Kokushi enumeration when rc_o == 13.
//   - Zero external binary assets: tables build deterministically at startup in < 1 ms.

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <vector>

namespace hydra3::v8_dfa {

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using i32 = std::int32_t;

inline constexpr int kTileFaces = 34;
inline constexpr int kSuitRanks = 9;
inline constexpr int kHonorFaces = 7;
inline constexpr int kMaxConcealed = 13;
inline constexpr u8 kDeadState = 255U;

inline constexpr u16 kSuitStateCap = 1152U;
inline constexpr u16 kSuitFwdCap = 1088U;
inline constexpr u16 kSuitEdgeCap = 4480U;
inline constexpr u16 kSuitTermCap = 48U;

inline constexpr u16 kHonorStateCap = 128U;
inline constexpr u16 kHonorFwdCap = 104U;
inline constexpr u16 kHonorEdgeCap = 304U;
inline constexpr u16 kHonorTermCap = 32U;
static_assert(kHonorTermCap <= kSuitTermCap, "Suit term cap must bound honor term cap");

inline constexpr u16 kMaxRevInDeg = 96U;
inline constexpr int kMaxGroupCands = 512;
inline constexpr u8 kNumStdCls = 6U;
inline constexpr u8 kNumChiiCls = 3U;
inline constexpr u8 kNumLiveAgg = 20U;
inline constexpr u8 kAggBothDead = 20U;
inline constexpr int kKokushiShapes = 157;

inline constexpr std::array<int, 13> kOrphanFaces = {
    0,
    8,
    9,
    17,
    18,
    26,
    27,
    28,
    29,
    30,
    31,
    32,
    33,
};

inline constexpr u8 kStdDead = 0U;
inline constexpr u8 kStdC0 = 1U;
inline constexpr u8 kStdWp = 2U;
inline constexpr u8 kStdCpOnly = 3U;
inline constexpr u8 kStdW0Only = 4U;
inline constexpr u8 kStdCpW0 = 5U;

inline constexpr u8 kChiiAllPairs = 0U;
inline constexpr u8 kChiiOneSingle = 1U;
inline constexpr u8 kChiiDead = 2U;

struct RevEdge {
    u8 prev = 0U;
    u8 count = 0U;
};

static_assert(sizeof(RevEdge) == 2U, "RevEdge must be compact 2 bytes");

struct TermInfo {
    u8 std_cls = kStdDead;
    u8 chii_cls = kChiiDead;
    u8 tot = 0U;
};

namespace detail {

inline constexpr double kBinom[5][5] = {
    {1.0, 0.0, 0.0, 0.0, 0.0},
    {1.0, 1.0, 0.0, 0.0, 0.0},
    {1.0, 2.0, 1.0, 0.0, 0.0},
    {1.0, 3.0, 3.0, 1.0, 0.0},
    {1.0, 4.0, 6.0, 4.0, 1.0},
};

inline constexpr double kNegInf = -std::numeric_limits<double>::infinity();

inline constexpr double kLogBinom[5][5] = {
    {0.0, kNegInf, kNegInf, kNegInf, kNegInf},
    {0.0, 0.0, kNegInf, kNegInf, kNegInf},
    {0.0, 0.693147180559945309417232121458176568, 0.0, kNegInf, kNegInf},
    {
        0.0,
        1.098612288668109691395245236922525705,
        1.098612288668109691395245236922525705,
        0.0,
        kNegInf,
    },
    {
        0.0,
        1.386294361119890618834464242916353136,
        1.791759469228055000812477358380702273,
        1.386294361119890618834464242916353136,
        0.0,
    },
};

inline u64 splitmix64_next(u64& state) noexcept {
    state += 0x9E3779B97F4A7C15ULL;
    u64 z = state;
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31U);
}

inline double uniform_unit(u64& state) noexcept {
    return static_cast<double>(splitmix64_next(state) >> 11U) * 0x1.0p-53;
}

inline bool is_valid_rc_o(int rc_o) noexcept {
    return rc_o == 1 || rc_o == 4 || rc_o == 7 || rc_o == 10 || rc_o == 13;
}

inline int sample_discrete(const double* weights, int n, double total, u64& rng) noexcept {
    const double target = uniform_unit(rng) * total;
    double acc = 0.0;
    int chosen = 0;
    int last_pos = 0;
    bool picked = false;
    for (int i = 0; i < n; ++i) {
        const double w = weights[i];
        if (w > 0.0) {
            last_pos = i;
            acc += w;
            if (!picked && acc > target) {
                chosen = i;
                picked = true;
            }
        }
    }
    return picked ? chosen : last_pos;
}

// Advances a 9-bit meld-carry mask (a*3 + b, a,b in 0..2) after consuming `rem` tiles.
// Three identical sequences are multiset-equivalent to three triplets, so d = u % 3 is exact.
inline u16 step_melds_9(u16 mask, int rem) noexcept {
    if (mask == 0U || rem < 0) {
        return 0U;
    }
    u16 out = 0U;
    for (int k = 0; k < 9; ++k) {
        if (((mask >> static_cast<unsigned>(k)) & 1U) == 0U) {
            continue;
        }
        const int u = rem - (k / 3) - (k % 3);
        if (u >= 0) {
            out = static_cast<u16>(out | (1U << static_cast<unsigned>((k % 3) * 3 + (u % 3))));
        }
    }
    return out;
}

// Advances the 36-bit standard-form suit NFA state (m_c0 | m_cp<<9 | m_w0<<18 | m_wp<<27).
// Enforces the Riichi 4-copy ceiling: wait tiles can only be placed at ranks with c < 4.
inline u64 step_suit_std(u64 st, int c) noexcept {
    const u16 m_c0 = static_cast<u16>(st & 0x1FFULL);
    const u16 m_cp = static_cast<u16>((st >> 9U) & 0x1FFULL);
    const u16 m_w0 = static_cast<u16>((st >> 18U) & 0x1FFULL);
    const u16 m_wp = static_cast<u16>((st >> 27U) & 0x1FFULL);

    const u16 n_c0 = step_melds_9(m_c0, c);
    u16 n_cp = step_melds_9(m_cp, c);
    if (c >= 2) {
        n_cp = static_cast<u16>(n_cp | step_melds_9(m_c0, c - 2));
    }
    u16 n_w0 = step_melds_9(m_w0, c);
    if (c < 4) {
        n_w0 = static_cast<u16>(n_w0 | step_melds_9(m_c0, c + 1));
    }
    u16 n_wp = step_melds_9(m_wp, c);
    if (c >= 2) {
        n_wp = static_cast<u16>(n_wp | step_melds_9(m_w0, c - 2));
    }
    if (c < 4) {
        n_wp = static_cast<u16>(n_wp | step_melds_9(m_cp, c + 1));
    }
    if (c >= 1 && c <= 3) {
        n_wp = static_cast<u16>(n_wp | step_melds_9(m_c0, c - 1));
    }
    return static_cast<u64>(n_c0) | (static_cast<u64>(n_cp) << 9U) |
        (static_cast<u64>(n_w0) << 18U) | (static_cast<u64>(n_wp) << 27U);
}

inline u8 step_chii(u8 ch, int c) noexcept {
    if (ch == kChiiDead || c >= 3) {
        return kChiiDead;
    }
    if (c == 1) {
        return (ch == kChiiAllPairs) ? kChiiOneSingle : kChiiDead;
    }
    return ch;
}

// Honor standard-form state: 0=(n1=0,n2=0), 1=(n1=1,n2=0), 2=(n1=0,n2=1), 3=(n1=0,n2=2), 4=DEAD.
inline u8 step_hon_std(u8 sh, int c) noexcept {
    if (sh == 4U || c == 4) {
        return 4U;
    }
    if (c == 0 || c == 3) {
        return sh;
    }
    if (c == 1) {
        return (sh == 0U) ? 1U : 4U;
    }
    return (sh == 0U) ? 2U : ((sh == 2U) ? 3U : 4U);
}

inline u8 classify_suit_std(u64 st, u8 tot) noexcept {
    const bool c0 = (st & 1ULL) != 0ULL;
    const bool cp = ((st >> 9U) & 1ULL) != 0ULL;
    const bool w0 = ((st >> 18U) & 1ULL) != 0ULL;
    const bool wp = ((st >> 27U) & 1ULL) != 0ULL;
    const unsigned rm3 = static_cast<unsigned>(tot) % 3U;
    if (rm3 == 0U) {
        return c0 ? kStdC0 : kStdDead;
    }
    if (rm3 == 1U) {
        return wp ? kStdWp : kStdDead;
    }
    if (cp && w0) {
        return kStdCpW0;
    }
    return cp ? kStdCpOnly : (w0 ? kStdW0Only : kStdDead);
}

inline u8 classify_hon_std(u8 sh) noexcept {
    if (sh == 0U) {
        return kStdC0;
    }
    if (sh == 1U || sh == 3U) {
        return kStdWp;
    }
    return (sh == 2U) ? kStdCpW0 : kStdDead;
}

inline u8 merge_std_agg(u8 sa, u8 scls) noexcept {
    if (sa == 6U || scls == kStdDead) {
        return 6U;
    }
    if (scls == kStdC0) {
        return sa;
    }
    if (sa == 0U) {
        return static_cast<u8>(scls - 1U);  // WP->1, CP_ONLY->2, W0_ONLY->3, CP_W0->4
    }
    if (scls == kStdWp) {
        return 6U;
    }
    if (sa == 2U) {
        return (scls == kStdW0Only || scls == kStdCpW0) ? 5U : 6U;
    }
    if (sa == 3U) {
        return (scls == kStdCpOnly || scls == kStdCpW0) ? 5U : 6U;
    }
    if (sa == 4U) {
        return (scls >= kStdCpOnly) ? 5U : 6U;
    }
    return 6U;
}

inline u8 merge_agg(u8 agg, u8 scls, u8 ccls, bool allow_chii) noexcept {
    const u8 sa = static_cast<u8>(agg / 3U);
    const u8 ca = static_cast<u8>(agg % 3U);
    const u8 nsa = merge_std_agg(sa, scls);
    const u8 nca = (!allow_chii || ca == 2U || ccls == kChiiDead)
        ? 2U
        : ((static_cast<unsigned>(ca) + static_cast<unsigned>(ccls) <= 1U)
               ? static_cast<u8>(ca + ccls)
               : 2U);
    return static_cast<u8>(nsa * 3U + nca);
}

inline bool is_agg_accepting(u8 agg, bool allow_chii) noexcept {
    const u8 sa = static_cast<u8>(agg / 3U);
    const u8 ca = static_cast<u8>(agg % 3U);
    return sa == 1U || sa == 5U || (allow_chii && ca == 1U);
}

inline bool is_orphan_face(int t) noexcept {
    if (t >= 27) {
        return true;
    }
    const int r = t % 9;
    return r == 0 || r == 8;
}

inline bool accepts_kokushi_checked(const u8 h34[kTileFaces]) noexcept {
    int present = 0;
    int pairs = 0;
    int sum = 0;
    for (int t = 0; t < kTileFaces; ++t) {
        const int c = static_cast<int>(h34[t]);
        if (!is_orphan_face(t)) {
            if (c != 0) {
                return false;
            }
            continue;
        }
        if (c > 2) {
            return false;
        }
        sum += c;
        if (c > 0) {
            ++present;
            if (c == 2) {
                ++pairs;
            }
        }
    }
    return sum == 13 && ((present == 13 && pairs == 0) || (present == 12 && pairs == 1));
}

inline u64 pack_sig5(const std::array<u8, 5>& row) noexcept {
    return static_cast<u64>(row[0]) | (static_cast<u64>(row[1]) << 8U) |
        (static_cast<u64>(row[2]) << 16U) | (static_cast<u64>(row[3]) << 24U) |
        (static_cast<u64>(row[4]) << 32U);
}

struct SortKey {
    u8 tot = 0U;
    u8 std_cls = 0U;
    u8 chii_cls = 0U;
    u16 old_id = 0U;
};

inline bool sort_key_less(const SortKey& a, const SortKey& b) noexcept {
    if (a.tot != b.tot) {
        return a.tot < b.tot;
    }
    if (a.std_cls != b.std_cls) {
        return a.std_cls < b.std_cls;
    }
    if (a.chii_cls != b.chii_cls) {
        return a.chii_cls < b.chii_cls;
    }
    return a.old_id < b.old_id;
}

inline i32 intern_terminal(
    u8 scls,
    u8 ch,
    u8 tot,
    std::unordered_map<u32, i32>& tmap,
    std::vector<TermInfo>& terms
) {
    if (scls == kStdDead && ch == kChiiDead) {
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
    terms.push_back(TermInfo{scls, ch, tot});
    return tid;
}

}  // namespace detail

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

class UnifiedTenpaiAutomaton {
public:
    UnifiedTenpaiAutomaton() {
        build_suit_dfa();
        build_honor_dfa();
        build_agg_tables();
    }

    static const UnifiedTenpaiAutomaton& global() {
        static const UnifiedTenpaiAutomaton instance;
        return instance;
    }

    const SuitDfaTable& suit() const noexcept {
        return suit_;
    }

    const HonorDfaTable& honor() const noexcept {
        return honor_;
    }

    u8 fwd_agg(int cmode, u8 agg, u8 scls, u8 ccls) const noexcept {
        return fwd_agg_trans_[cmode][agg][scls][ccls];
    }

    u32 rev_agg_mask(int cmode, u8 next_agg, u8 scls, u8 ccls) const noexcept {
        return rev_agg_mask_[cmode][next_agg][scls][ccls];
    }

    std::size_t used_table_bytes() const noexcept {
        return suit_.used_table_bytes() + honor_.used_table_bytes() + sizeof(fwd_agg_trans_) +
            sizeof(rev_agg_mask_);
    }

    bool accepts_std_or_chii_checked(const u8 h34[kTileFaces], int rc_o) const noexcept {
        const bool allow_chii = (rc_o == 13);
        const int cmode = allow_chii ? 1 : 0;
        u8 agg = allow_chii ? 0U : 2U;
        for (int m = 0; m < 3; ++m) {
            const u8 tid = suit_.trace_terminal(h34 + m * 9);
            if (tid == kDeadState) {
                return false;
            }
            const TermInfo ti = suit_.terms[tid];
            agg = fwd_agg_trans_[cmode][agg][ti.std_cls][ti.chii_cls];
            if (agg == kAggBothDead) {
                return false;
            }
        }
        const u8 htid = honor_.trace_terminal(h34 + 27);
        if (htid == kDeadState) {
            return false;
        }
        const TermInfo hti = honor_.terms[htid];
        agg = fwd_agg_trans_[cmode][agg][hti.std_cls][hti.chii_cls];
        return agg != kAggBothDead && detail::is_agg_accepting(agg, allow_chii);
    }

    bool accepts(const u8 h34[kTileFaces], int rc_o) const noexcept {
        if (!detail::is_valid_rc_o(rc_o)) {
            return false;
        }
        int tot = 0;
        for (int t = 0; t < kTileFaces; ++t) {
            if (h34[t] > 4U) {
                return false;
            }
            tot += static_cast<int>(h34[t]);
        }
        if (tot != rc_o) {
            return false;
        }
        if (accepts_std_or_chii_checked(h34, rc_o)) {
            return true;
        }
        return (rc_o == 13) && detail::accepts_kokushi_checked(h34);
    }

private:
    SuitDfaTable suit_{};
    HonorDfaTable honor_{};
    u8 fwd_agg_trans_[2][kNumLiveAgg][kNumStdCls][kNumChiiCls] = {};
    u32 rev_agg_mask_[2][kNumLiveAgg][kNumStdCls][kNumChiiCls] = {};

    static u64 pack_suit_key(u64 st, u8 ch, u8 tot) noexcept {
        return st | (static_cast<u64>(ch) << 36U) | (static_cast<u64>(tot) << 38U);
    }

    void build_suit_dfa() {
        std::vector<u64> states[kSuitRanks + 1];
        std::vector<u8> raw_tot[kSuitRanks + 1];
        std::vector<std::array<i32, 5>> raw_trans[kSuitRanks];
        states[0].push_back(pack_suit_key(1ULL, kChiiAllPairs, 0U));
        raw_tot[0].push_back(0U);

        for (int r = 0; r < kSuitRanks; ++r) {
            const std::size_t n = states[r].size();
            raw_trans[r].resize(n);
            std::unordered_map<u64, i32> nxt_map;
            nxt_map.reserve(n * 4U + 32U);
            for (std::size_t sid = 0U; sid < n; ++sid) {
                const u64 packed = states[r][sid];
                const u64 st = packed & ((1ULL << 36U) - 1ULL);
                const u8 ch = static_cast<u8>((packed >> 36U) & 3U);
                const u8 tot = static_cast<u8>((packed >> 38U) & 15U);
                for (int c = 0; c <= 4; ++c) {
                    if (static_cast<int>(tot) + c > kMaxConcealed) {
                        raw_trans[r][sid][static_cast<std::size_t>(c)] = -1;
                        continue;
                    }
                    const u64 nst = detail::step_suit_std(st, c);
                    const u8 nch = detail::step_chii(ch, c);
                    if (nst == 0ULL && nch == kChiiDead) {
                        raw_trans[r][sid][static_cast<std::size_t>(c)] = -1;
                        continue;
                    }
                    const u8 ntot = static_cast<u8>(tot + c);
                    const u64 nkey = pack_suit_key(nst, nch, ntot);
                    const auto [it, ins] =
                        nxt_map.emplace(nkey, static_cast<i32>(states[r + 1].size()));
                    if (ins) {
                        states[r + 1].push_back(nkey);
                        raw_tot[r + 1].push_back(ntot);
                    }
                    raw_trans[r][sid][static_cast<std::size_t>(c)] = it->second;
                }
            }
        }

        const std::size_t fn = states[kSuitRanks].size();
        std::vector<i32> raw_term_id(fn, -1);
        std::vector<TermInfo> raw_terms;
        std::unordered_map<u32, i32> tmap;
        for (std::size_t sid = 0U; sid < fn; ++sid) {
            const u64 packed = states[kSuitRanks][sid];
            const u64 st = packed & ((1ULL << 36U) - 1ULL);
            const u8 ch = static_cast<u8>((packed >> 36U) & 3U);
            const u8 tot = static_cast<u8>((packed >> 38U) & 15U);
            raw_term_id[sid] = detail::intern_terminal(
                detail::classify_suit_std(st, tot),
                ch,
                tot,
                tmap,
                raw_terms
            );
        }
        suit_.build_from_raw(raw_trans, raw_tot, raw_term_id, raw_terms);
    }

    void build_honor_dfa() {
        std::vector<u16> states[kHonorFaces + 1];
        std::vector<u8> raw_tot[kHonorFaces + 1];
        std::vector<std::array<i32, 5>> raw_trans[kHonorFaces];
        states[0].push_back(0U);
        raw_tot[0].push_back(0U);

        for (int j = 0; j < kHonorFaces; ++j) {
            const std::size_t n = states[j].size();
            raw_trans[j].resize(n);
            std::unordered_map<u16, i32> nxt_map;
            nxt_map.reserve(n * 4U + 16U);
            for (std::size_t sid = 0U; sid < n; ++sid) {
                const u16 packed = states[j][sid];
                const u8 sh = static_cast<u8>(packed & 7U);
                const u8 ch = static_cast<u8>((packed >> 3U) & 3U);
                const u8 tot = static_cast<u8>((packed >> 5U) & 15U);
                for (int c = 0; c <= 4; ++c) {
                    if (static_cast<int>(tot) + c > kMaxConcealed) {
                        raw_trans[j][sid][static_cast<std::size_t>(c)] = -1;
                        continue;
                    }
                    const u8 nsh = detail::step_hon_std(sh, c);
                    const u8 nch = detail::step_chii(ch, c);
                    if (nsh == 4U && nch == kChiiDead) {
                        raw_trans[j][sid][static_cast<std::size_t>(c)] = -1;
                        continue;
                    }
                    const u8 ntot = static_cast<u8>(tot + c);
                    const u16 nkey = static_cast<u16>(
                        static_cast<unsigned>(nsh) | (static_cast<unsigned>(nch) << 3U) |
                        (static_cast<unsigned>(ntot) << 5U)
                    );
                    const auto [it, ins] =
                        nxt_map.emplace(nkey, static_cast<i32>(states[j + 1].size()));
                    if (ins) {
                        states[j + 1].push_back(nkey);
                        raw_tot[j + 1].push_back(ntot);
                    }
                    raw_trans[j][sid][static_cast<std::size_t>(c)] = it->second;
                }
            }
        }

        const std::size_t fn = states[kHonorFaces].size();
        std::vector<i32> raw_term_id(fn, -1);
        std::vector<TermInfo> raw_terms;
        std::unordered_map<u32, i32> tmap;
        for (std::size_t sid = 0U; sid < fn; ++sid) {
            const u16 packed = states[kHonorFaces][sid];
            const u8 sh = static_cast<u8>(packed & 7U);
            const u8 ch = static_cast<u8>((packed >> 3U) & 3U);
            const u8 tot = static_cast<u8>((packed >> 5U) & 15U);
            raw_term_id[sid] =
                detail::intern_terminal(detail::classify_hon_std(sh), ch, tot, tmap, raw_terms);
        }
        honor_.build_from_raw(raw_trans, raw_tot, raw_term_id, raw_terms);
    }

    void build_agg_tables() noexcept {
        std::memset(rev_agg_mask_, 0, sizeof(rev_agg_mask_));
        for (int cmode = 0; cmode < 2; ++cmode) {
            const bool allow_chii = (cmode == 1);
            for (u8 agg = 0U; agg < kNumLiveAgg; ++agg) {
                for (u8 sc = 0U; sc < kNumStdCls; ++sc) {
                    for (u8 cc = 0U; cc < kNumChiiCls; ++cc) {
                        const u8 nagg = detail::merge_agg(agg, sc, cc, allow_chii);
                        fwd_agg_trans_[cmode][agg][sc][cc] = nagg;
                        if (nagg < kNumLiveAgg && (allow_chii || (agg % 3U) == 2U)) {
                            rev_agg_mask_[cmode][nagg][sc][cc] |=
                                (1U << static_cast<unsigned>(agg));
                        }
                    }
                }
            }
        }
    }
};

class UnifiedTenpaiDfaWorkspace {
public:
    bool prepare(
        const UnifiedTenpaiAutomaton& dfa,
        int rc_o,
        const u8 avail34[kTileFaces],
        const double* odds34 = nullptr,
        bool include_copy_multiplicity = false
    ) noexcept {
        dfa_ = nullptr;
        prepared_ = false;
        rc_o_ = 0;
        allow_special_ = false;
        include_copy_mult_ = include_copy_multiplicity;
        log_scale_ = 0.0;
        z_std_chii_hat_ = 0.0;
        z_koku_hat_ = 0.0;
        z_total_hat_ = 0.0;
        log_z_total_hat_ = detail::kNegInf;
        if (avail34 == nullptr || !detail::is_valid_rc_o(rc_o)) {
            return false;
        }
        rc_o_ = rc_o;
        allow_special_ = (rc_o == 13);

        u8 orig_cap[kTileFaces] = {};
        double lb[kTileFaces];
        double min_lb = std::numeric_limits<double>::infinity();
        double max_lb = detail::kNegInf;
        int usable_tiles = 0;
        for (int t = 0; t < kTileFaces; ++t) {
            const double b = (odds34 != nullptr) ? odds34[t] : 1.0;
            if (!std::isfinite(b) || b < 0.0) {
                prepared_ = false;
                z_total_hat_ = 0.0;
                return false;
            }
            const u8 cap = (avail34[t] > 4U) ? 4U : avail34[t];
            avail_clamped_[t] = cap;
            if (cap > 0U && b > 0.0) {
                orig_cap[t] = cap;
                b_raw_[t] = b;
                const double lt = (odds34 != nullptr) ? std::log(b) : 0.0;
                lb[t] = lt;
                min_lb = (lt < min_lb) ? lt : min_lb;
                max_lb = (lt > max_lb) ? lt : max_lb;
                usable_tiles += static_cast<int>(cap);
            } else {
                orig_cap[t] = 0U;
                b_raw_[t] = 0.0;
                lb[t] = detail::kNegInf;
            }
        }
        if (usable_tiles < rc_o || !std::isfinite(max_lb)) {
            return false;
        }

        const bool same_lb = (min_lb == max_lb);
        if (same_lb) {
            log_scale_ = max_lb;
        } else {
            const double half_span = 0.5 * (max_lb - min_lb);
            log_scale_ = max_lb - ((half_span < 48.0) ? half_span : 48.0);
        }

        bool weights_ok = build_scaled_weights(orig_cap, lb, same_lb);
        if (weights_ok) {
            run_forward_all(dfa);
        }

        const bool provably_empty =
            weights_ok && (z_total_hat_ == 0.0) && (same_lb || (min_lb - log_scale_ >= -20.0));
        const bool needs_tropical = !provably_empty &&
            (!weights_ok || !std::isfinite(z_total_hat_) || z_total_hat_ < 1.0e-100 ||
             z_total_hat_ > 1.0e+100);
        if (needs_tropical) {
            u8 usable_cap[kTileFaces] = {};
            double max_valid_log_w = detail::kNegInf;
            if (!run_tropical_max_dp(dfa, orig_cap, lb, usable_cap, max_valid_log_w)) {
                z_std_chii_hat_ = 0.0;
                z_koku_hat_ = 0.0;
                z_total_hat_ = 0.0;
                return false;
            }
            log_scale_ = max_valid_log_w / static_cast<double>(rc_o_);
            if (!build_scaled_weights(usable_cap, lb, false)) {
                z_std_chii_hat_ = 0.0;
                z_koku_hat_ = 0.0;
                z_total_hat_ = 0.0;
                return false;
            }
            run_forward_all(dfa);
        }

        if (z_total_hat_ > 0.0 && std::isfinite(z_total_hat_)) {
            log_z_total_hat_ = std::log(z_total_hat_);
            dfa_ = &dfa;
            prepared_ = true;
            return true;
        }
        z_std_chii_hat_ = 0.0;
        z_koku_hat_ = 0.0;
        z_total_hat_ = 0.0;
        return false;
    }

    bool has_valid_hand() const noexcept {
        return prepared_ && z_total_hat_ > 0.0;
    }

    double log_z_total() const noexcept {
        return (prepared_ && z_total_hat_ > 0.0)
            ? (log_z_total_hat_ + static_cast<double>(rc_o_) * log_scale_)
            : detail::kNegInf;
    }

    double z_total_unscaled() const noexcept {
        return unscale_z(z_total_hat_);
    }

    double z_std_chii_unscaled() const noexcept {
        return unscale_z(z_std_chii_hat_);
    }

    double z_kokushi_unscaled() const noexcept {
        return unscale_z(z_koku_hat_);
    }

    bool sample(
        const UnifiedTenpaiAutomaton& dfa,
        u64& rng,
        u8 out_h34[kTileFaces],
        double* out_log_q_fb = nullptr
    ) const noexcept {
        if (!prepared_ || z_total_hat_ <= 0.0) {
            return false;
        }
        double log_q = 0.0;
        double* const lq_ptr = (out_log_q_fb != nullptr) ? &log_q : nullptr;
        if (z_koku_hat_ > 0.0) {
            const double u_branch = detail::uniform_unit(rng) * z_total_hat_;
            if (z_std_chii_hat_ <= 0.0 || u_branch >= z_std_chii_hat_) {
                if (out_log_q_fb != nullptr) {
                    log_q += std::log(z_koku_hat_) - log_z_total_hat_;
                }
                sample_kokushi(rng, out_h34, lq_ptr);
                if (out_log_q_fb != nullptr) {
                    *out_log_q_fb = log_q;
                }
                return true;
            }
            if (out_log_q_fb != nullptr) {
                log_q += std::log(z_std_chii_hat_) - log_z_total_hat_;
            }
        }

        u8 chosen_q[4] = {};
        sample_group_terminals(dfa, rng, chosen_q, lq_ptr);
        for (int m = 0; m < 3; ++m) {
            dfa.suit().reverse_sample(
                eff_cap_ + m * 9,
                b_pow_ + m * 9,
                suit_f_[m],
                chosen_q[m],
                rng,
                out_h34 + m * 9,
                lq_ptr
            );
        }
        dfa.honor().reverse_sample(
            eff_cap_ + 27,
            b_pow_ + 27,
            hon_f_,
            chosen_q[3],
            rng,
            out_h34 + 27,
            lq_ptr
        );
        if (out_log_q_fb != nullptr) {
            *out_log_q_fb = log_q;
        }
        return true;
    }

    double eval_log_q(const UnifiedTenpaiAutomaton& dfa, const u8 h34[kTileFaces]) const noexcept {
        if (!prepared_ || z_total_hat_ <= 0.0 || !detail::is_valid_rc_o(rc_o_)) {
            return detail::kNegInf;
        }
        int tot = 0;
        double log_w_hat = 0.0;
        for (int t = 0; t < kTileFaces; ++t) {
            const u8 c = h34[t];
            if (c > eff_cap_[t]) {
                return detail::kNegInf;
            }
            tot += static_cast<int>(c);
            if (c > 0U) {
                if (b_pow_[t][c] <= 0.0 || !std::isfinite(b_pow_[t][c])) {
                    return detail::kNegInf;
                }
                log_w_hat += log_b_pow_[t][c];
            }
        }
        if (tot != rc_o_) {
            return detail::kNegInf;
        }
        const bool ok = dfa.accepts_std_or_chii_checked(h34, rc_o_) ||
            (allow_special_ && detail::accepts_kokushi_checked(h34));
        return ok ? (log_w_hat - log_z_total_hat_) : detail::kNegInf;
    }

    bool compute_face_marginals(
        const UnifiedTenpaiAutomaton& dfa,
        double out_e_cnt[kTileFaces]
    ) const noexcept {
        if (!prepared_ || out_e_cnt == nullptr || z_total_hat_ <= 0.0) {
            return false;
        }
        for (int t = 0; t < kTileFaces; ++t) {
            out_e_cnt[t] = 0.0;
        }

        const double inv_z = 1.0 / z_total_hat_;
        if (z_std_chii_hat_ > 0.0) {
            double b_grp[5][kNumLiveAgg][kMaxConcealed + 1] = {};
            for (u8 agg = 0U; agg < kNumLiveAgg; ++agg) {
                if (detail::is_agg_accepting(agg, allow_special_) &&
                    group_dp_[4][agg][rc_o_] > 0.0) {
                    b_grp[4][agg][rc_o_] = inv_z;
                }
            }

            const int cmode = allow_special_ ? 1 : 0;
            double b_term[4][kSuitTermCap] = {};
            for (int g = 3; g >= 0; --g) {
                const double* const z_g = (g < 3) ? (suit_f_[g] + dfa.suit().layer_off[kSuitRanks])
                                                  : (hon_f_ + dfa.honor().layer_off[kHonorFaces]);
                const TermInfo* const terms = (g < 3) ? dfa.suit().terms : dfa.honor().terms;
                const u16 q_end = (g < 3) ? dfa.suit().layer_tot_end[kSuitRanks][rc_o_]
                                          : dfa.honor().layer_tot_end[kHonorFaces][rc_o_];

                u8 active_q[kSuitTermCap] = {};
                u16 n_active = 0U;
                for (u16 q = 0U; q < q_end; ++q) {
                    if (z_g[q] > 0.0) {
                        active_q[n_active++] = static_cast<u8>(q);
                    }
                }
                for (u8 cur_agg = 0U; cur_agg < kNumLiveAgg; ++cur_agg) {
                    if (!allow_special_ && (cur_agg % 3U) != 2U) {
                        continue;
                    }
                    for (int cur_t = 0; cur_t <= rc_o_; ++cur_t) {
                        const double bg_next = b_grp[g + 1][cur_agg][cur_t];
                        if (bg_next == 0.0) {
                            continue;
                        }
                        for (u16 ai = 0U; ai < n_active; ++ai) {
                            const u8 q = active_q[ai];
                            const TermInfo ti = terms[q];
                            const int prev_t = cur_t - static_cast<int>(ti.tot);
                            if (prev_t < 0) {
                                break;
                            }
                            u32 mask = dfa.rev_agg_mask(cmode, cur_agg, ti.std_cls, ti.chii_cls);
                            if (mask == 0U) {
                                continue;
                            }
                            const double zq_bg = z_g[q] * bg_next;
                            double sum_f = 0.0;
                            while (mask != 0U) {
                                const unsigned pa = static_cast<unsigned>(std::countr_zero(mask));
                                mask &= (mask - 1U);
                                const double fg = group_dp_[g][pa][prev_t];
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
                dfa.suit().backward_marginals(
                    eff_cap_ + m * 9,
                    b_pow_ + m * 9,
                    suit_f_[m],
                    b_term[m],
                    rc_o_,
                    out_e_cnt + m * 9
                );
            }
            dfa.honor().backward_marginals(
                eff_cap_ + 27,
                b_pow_ + 27,
                hon_f_,
                b_term[3],
                rc_o_,
                out_e_cnt + 27
            );
        }

        if (allow_special_ && z_koku_hat_ > 0.0) {
            double koku_e[13] = {};
            const double q0 = koku_w_[0] * inv_z;
            if (q0 > 0.0) {
                for (int i = 0; i < 13; ++i) {
                    koku_e[i] += q0;
                }
            }
            for (int m = 0; m < 13; ++m) {
                double row_sum = 0.0;
                for (int p_slot = 0; p_slot < 12; ++p_slot) {
                    const double q_mp = koku_w_[1 + m * 12 + p_slot] * inv_z;
                    if (q_mp == 0.0) {
                        continue;
                    }
                    const int p = (p_slot < m) ? p_slot : (p_slot + 1);
                    row_sum += q_mp;
                    koku_e[p] += q_mp;
                }
                if (row_sum > 0.0) {
                    for (int i = 0; i < 13; ++i) {
                        if (i != m) {
                            koku_e[i] += row_sum;
                        }
                    }
                }
            }
            for (int i = 0; i < 13; ++i) {
                out_e_cnt[kOrphanFaces[static_cast<std::size_t>(i)]] += koku_e[i];
            }
        }
        return true;
    }

    bool compute_face_marginals(double out_e_cnt[kTileFaces]) const noexcept {
        if (!prepared_ || dfa_ == nullptr) {
            return false;
        }
        return compute_face_marginals(*dfa_, out_e_cnt);
    }

private:
    const UnifiedTenpaiAutomaton* dfa_ = nullptr;
    bool prepared_ = false;
    int rc_o_ = 0;
    bool allow_special_ = false;
    bool include_copy_mult_ = false;
    double log_scale_ = 0.0;
    double z_std_chii_hat_ = 0.0;
    double z_koku_hat_ = 0.0;
    double z_total_hat_ = 0.0;
    double log_z_total_hat_ = detail::kNegInf;

    u8 avail_clamped_[kTileFaces] = {};
    u8 eff_cap_[kTileFaces] = {};
    double b_raw_[kTileFaces] = {};
    double b_hat_[kTileFaces] = {};
    double log_b_hat_[kTileFaces] = {};
    double b_pow_[kTileFaces][5] = {};
    double log_b_pow_[kTileFaces][5] = {};

    double suit_f_[3][kSuitStateCap] = {};
    double hon_f_[kHonorStateCap] = {};
    double group_dp_[5][kNumLiveAgg][kMaxConcealed + 1] = {};
    double koku_w_[kKokushiShapes] = {};

    double unscale_z(double z_hat) const noexcept {
        if (!prepared_ || z_hat <= 0.0) {
            return 0.0;
        }
        return (log_scale_ == 0.0)
            ? z_hat
            : std::exp(std::log(z_hat) + static_cast<double>(rc_o_) * log_scale_);
    }

    bool build_scaled_weights(
        const u8 cap_in[kTileFaces],
        const double lb[kTileFaces],
        bool same_lb
    ) noexcept {
        const double dbl_min = std::numeric_limits<double>::min();
        for (int t = 0; t < kTileFaces; ++t) {
            b_pow_[t][0] = 1.0;
            log_b_pow_[t][0] = 0.0;
            for (int c = 1; c <= 4; ++c) {
                b_pow_[t][c] = 0.0;
                log_b_pow_[t][c] = detail::kNegInf;
            }
            const u8 cap = cap_in[t];
            if (cap == 0U) {
                eff_cap_[t] = 0U;
                b_hat_[t] = 0.0;
                log_b_hat_[t] = detail::kNegInf;
                continue;
            }
            const double lbh = same_lb ? 0.0 : (lb[t] - log_scale_);
            const double bh = (log_scale_ == 0.0) ? b_raw_[t] : (same_lb ? 1.0 : std::exp(lbh));
            if (!std::isfinite(bh)) {
                return false;
            }
            if (bh <= 0.0) {
                eff_cap_[t] = 0U;
                b_hat_[t] = 0.0;
                log_b_hat_[t] = detail::kNegInf;
                continue;
            }
            b_hat_[t] = bh;
            const double exact_lbh = (bh >= dbl_min) ? lbh : std::log(bh);
            log_b_hat_[t] = exact_lbh;
            const u8 a = avail_clamped_[t];
            double p = bh;
            u8 max_pos_c = 0U;
            for (u8 c = 1U; c <= cap; ++c) {
                const double mult = include_copy_mult_ ? detail::kBinom[a][c] : 1.0;
                const double w = p * mult;
                if (!std::isfinite(w)) {
                    return false;
                }
                if (w > 0.0) {
                    b_pow_[t][c] = w;
                    if (w >= dbl_min) {
                        log_b_pow_[t][c] = static_cast<double>(c) * exact_lbh +
                            (include_copy_mult_ ? detail::kLogBinom[a][c] : 0.0);
                    } else {
                        log_b_pow_[t][c] = std::log(w);
                    }
                    max_pos_c = c;
                } else {
                    break;
                }
                if (c < cap) {
                    p *= bh;
                }
            }
            eff_cap_[t] = max_pos_c;
            if (max_pos_c == 0U) {
                b_hat_[t] = 0.0;
                log_b_hat_[t] = detail::kNegInf;
            }
        }
        return true;
    }

    void run_forward_all(const UnifiedTenpaiAutomaton& dfa) noexcept {
        for (int m = 0; m < 3; ++m) {
            dfa.suit().forward_dp(eff_cap_ + m * 9, b_pow_ + m * 9, rc_o_, suit_f_[m]);
        }
        dfa.honor().forward_dp(eff_cap_ + 27, b_pow_ + 27, rc_o_, hon_f_);
        run_group_dp(dfa);
        if (allow_special_) {
            run_kokushi_dp();
        } else {
            z_koku_hat_ = 0.0;
        }
        z_total_hat_ = z_std_chii_hat_ + z_koku_hat_;
    }

    bool run_tropical_max_dp(
        const UnifiedTenpaiAutomaton& dfa,
        const u8 orig_cap[kTileFaces],
        const double lb[kTileFaces],
        u8 out_usable_cap[kTileFaces],
        double& out_max_log_w
    ) noexcept {
        double log_w[kTileFaces][5];
        for (int t = 0; t < kTileFaces; ++t) {
            log_w[t][0] = 0.0;
            const u8 a = avail_clamped_[t];
            for (int c = 1; c <= 4; ++c) {
                if (c <= static_cast<int>(orig_cap[t])) {
                    log_w[t][c] = static_cast<double>(c) * lb[t] +
                        (include_copy_mult_ ? detail::kLogBinom[a][c] : 0.0);
                } else {
                    log_w[t][c] = detail::kNegInf;
                }
            }
        }

        for (int m = 0; m < 3; ++m) {
            dfa.suit().forward_tropical_max(orig_cap + m * 9, log_w + m * 9, rc_o_, suit_f_[m]);
        }
        dfa.honor().forward_tropical_max(orig_cap + 27, log_w + 27, rc_o_, hon_f_);

        const int cmode = allow_special_ ? 1 : 0;
        for (int g = 0; g < 5; ++g) {
            for (u8 agg = 0U; agg < kNumLiveAgg; ++agg) {
                for (int t = 0; t <= rc_o_; ++t) {
                    group_dp_[g][agg][t] = detail::kNegInf;
                }
            }
        }
        group_dp_[0][allow_special_ ? 0U : 2U][0] = 0.0;

        bool grp_possible = true;
        for (int g = 0; g < 4; ++g) {
            const double* const z_g = (g < 3) ? (suit_f_[g] + dfa.suit().layer_off[kSuitRanks])
                                              : (hon_f_ + dfa.honor().layer_off[kHonorFaces]);
            const TermInfo* const terms = (g < 3) ? dfa.suit().terms : dfa.honor().terms;
            const u16 q_end = (g < 3) ? dfa.suit().layer_tot_end[kSuitRanks][rc_o_]
                                      : dfa.honor().layer_tot_end[kHonorFaces][rc_o_];

            u8 active_q[kSuitTermCap] = {};
            u16 n_active = 0U;
            for (u16 q = 0U; q < q_end; ++q) {
                if (z_g[q] > detail::kNegInf) {
                    active_q[n_active++] = static_cast<u8>(q);
                }
            }
            if (n_active == 0U) {
                grp_possible = false;
                break;
            }
            for (u8 agg = 0U; agg < kNumLiveAgg; ++agg) {
                if (!allow_special_ && (agg % 3U) != 2U) {
                    continue;
                }
                for (int t = 0; t <= rc_o_; ++t) {
                    const double base = group_dp_[g][agg][t];
                    if (base == detail::kNegInf) {
                        continue;
                    }
                    for (u16 ai = 0U; ai < n_active; ++ai) {
                        const u8 q = active_q[ai];
                        const TermInfo ti = terms[q];
                        const int nt = t + static_cast<int>(ti.tot);
                        if (nt > rc_o_) {
                            break;
                        }
                        const u8 nagg = dfa.fwd_agg(cmode, agg, ti.std_cls, ti.chii_cls);
                        if (nagg != kAggBothDead) {
                            const double cand = base + z_g[q];
                            if (cand > group_dp_[g + 1][nagg][nt]) {
                                group_dp_[g + 1][nagg][nt] = cand;
                            }
                        }
                    }
                }
            }
        }

        double max_std_chii = detail::kNegInf;
        if (grp_possible) {
            for (u8 agg = 0U; agg < kNumLiveAgg; ++agg) {
                if (detail::is_agg_accepting(agg, allow_special_) &&
                    group_dp_[4][agg][rc_o_] > max_std_chii) {
                    max_std_chii = group_dp_[4][agg][rc_o_];
                }
            }
        }

        double max_koku = detail::kNegInf;
        int koku_zero_cnt = 0;
        int koku_missing = -1;
        if (allow_special_) {
            for (int i = 0; i < 13; ++i) {
                if (orig_cap[kOrphanFaces[static_cast<std::size_t>(i)]] == 0U) {
                    ++koku_zero_cnt;
                    koku_missing = i;
                }
            }
            if (koku_zero_cnt == 1) {
                for (int p = 0; p < 13; ++p) {
                    if (p == koku_missing) {
                        continue;
                    }
                    const int pf = kOrphanFaces[static_cast<std::size_t>(p)];
                    if (orig_cap[pf] >= 2U) {
                        double s = log_w[pf][2];
                        for (int j = 0; j < 13; ++j) {
                            if (j != koku_missing && j != p) {
                                s += log_w[kOrphanFaces[static_cast<std::size_t>(j)]][1];
                            }
                        }
                        if (s > max_koku) {
                            max_koku = s;
                        }
                    }
                }
            } else if (koku_zero_cnt == 0) {
                double s0 = 0.0;
                for (int i = 0; i < 13; ++i) {
                    s0 += log_w[kOrphanFaces[static_cast<std::size_t>(i)]][1];
                }
                max_koku = s0;
                for (int m = 0; m < 13; ++m) {
                    for (int p = 0; p < 13; ++p) {
                        if (p == m) {
                            continue;
                        }
                        const int pf = kOrphanFaces[static_cast<std::size_t>(p)];
                        if (orig_cap[pf] >= 2U) {
                            double s = log_w[pf][2];
                            for (int j = 0; j < 13; ++j) {
                                if (j != m && j != p) {
                                    s += log_w[kOrphanFaces[static_cast<std::size_t>(j)]][1];
                                }
                            }
                            if (s > max_koku) {
                                max_koku = s;
                            }
                        }
                    }
                }
            }
        }

        out_max_log_w = (max_std_chii > max_koku) ? max_std_chii : max_koku;
        if (!std::isfinite(out_max_log_w)) {
            return false;
        }

        std::memset(out_usable_cap, 0, kTileFaces);
        if (max_std_chii > detail::kNegInf) {
            bool grp_live[5][kNumLiveAgg][kMaxConcealed + 1] = {};
            for (u8 agg = 0U; agg < kNumLiveAgg; ++agg) {
                if (detail::is_agg_accepting(agg, allow_special_) &&
                    group_dp_[4][agg][rc_o_] > detail::kNegInf) {
                    grp_live[4][agg][rc_o_] = true;
                }
            }
            bool term_live[4][kSuitTermCap] = {};
            for (int g = 3; g >= 0; --g) {
                const double* const z_g = (g < 3) ? (suit_f_[g] + dfa.suit().layer_off[kSuitRanks])
                                                  : (hon_f_ + dfa.honor().layer_off[kHonorFaces]);
                const TermInfo* const terms = (g < 3) ? dfa.suit().terms : dfa.honor().terms;
                const u16 q_end = (g < 3) ? dfa.suit().layer_tot_end[kSuitRanks][rc_o_]
                                          : dfa.honor().layer_tot_end[kHonorFaces][rc_o_];
                for (u8 cur_agg = 0U; cur_agg < kNumLiveAgg; ++cur_agg) {
                    if (!allow_special_ && (cur_agg % 3U) != 2U) {
                        continue;
                    }
                    for (int cur_t = 0; cur_t <= rc_o_; ++cur_t) {
                        if (!grp_live[g + 1][cur_agg][cur_t]) {
                            continue;
                        }
                        for (u16 q = 0U; q < q_end; ++q) {
                            if (z_g[q] == detail::kNegInf) {
                                continue;
                            }
                            const TermInfo ti = terms[q];
                            const int prev_t = cur_t - static_cast<int>(ti.tot);
                            if (prev_t < 0) {
                                break;
                            }
                            u32 mask = dfa.rev_agg_mask(cmode, cur_agg, ti.std_cls, ti.chii_cls);
                            while (mask != 0U) {
                                const unsigned pa = static_cast<unsigned>(std::countr_zero(mask));
                                mask &= (mask - 1U);
                                if (group_dp_[g][pa][prev_t] > detail::kNegInf) {
                                    grp_live[g][pa][prev_t] = true;
                                    term_live[g][q] = true;
                                }
                            }
                        }
                    }
                }
            }
            for (int m = 0; m < 3; ++m) {
                dfa.suit().backward_usable_caps(
                    orig_cap + m * 9,
                    suit_f_[m],
                    term_live[m],
                    rc_o_,
                    out_usable_cap + m * 9
                );
            }
            dfa.honor().backward_usable_caps(
                orig_cap + 27,
                hon_f_,
                term_live[3],
                rc_o_,
                out_usable_cap + 27
            );
        }

        if (max_koku > detail::kNegInf) {
            for (int i = 0; i < 13; ++i) {
                if (koku_zero_cnt == 1 && i == koku_missing) {
                    continue;
                }
                const int f = kOrphanFaces[static_cast<std::size_t>(i)];
                const u8 c_need = (orig_cap[f] >= 2U) ? 2U : 1U;
                if (c_need > out_usable_cap[f]) {
                    out_usable_cap[f] = c_need;
                }
            }
        }
        return true;
    }

    void run_group_dp(const UnifiedTenpaiAutomaton& dfa) noexcept {
        std::memset(group_dp_, 0, sizeof(group_dp_));
        const int cmode = allow_special_ ? 1 : 0;
        group_dp_[0][allow_special_ ? 0U : 2U][0] = 1.0;

        for (int g = 0; g < 4; ++g) {
            const double* const z_g = (g < 3) ? (suit_f_[g] + dfa.suit().layer_off[kSuitRanks])
                                              : (hon_f_ + dfa.honor().layer_off[kHonorFaces]);
            const TermInfo* const terms = (g < 3) ? dfa.suit().terms : dfa.honor().terms;
            const u16 q_end = (g < 3) ? dfa.suit().layer_tot_end[kSuitRanks][rc_o_]
                                      : dfa.honor().layer_tot_end[kHonorFaces][rc_o_];

            u8 active_q[kSuitTermCap] = {};
            u16 n_active = 0U;
            for (u16 q = 0U; q < q_end; ++q) {
                if (z_g[q] > 0.0) {
                    active_q[n_active++] = static_cast<u8>(q);
                }
            }
            if (n_active == 0U) {
                z_std_chii_hat_ = 0.0;
                return;
            }
            for (u8 agg = 0U; agg < kNumLiveAgg; ++agg) {
                if (!allow_special_ && (agg % 3U) != 2U) {
                    continue;
                }
                for (int t = 0; t <= rc_o_; ++t) {
                    const double base = group_dp_[g][agg][t];
                    if (base == 0.0) {
                        continue;
                    }
                    for (u16 ai = 0U; ai < n_active; ++ai) {
                        const u8 q = active_q[ai];
                        const TermInfo ti = terms[q];
                        const int nt = t + static_cast<int>(ti.tot);
                        if (nt > rc_o_) {
                            break;
                        }
                        const u8 nagg = dfa.fwd_agg(cmode, agg, ti.std_cls, ti.chii_cls);
                        if (nagg != kAggBothDead) {
                            group_dp_[g + 1][nagg][nt] += base * z_g[q];
                        }
                    }
                }
            }
        }

        double z_sc = 0.0;
        for (u8 agg = 0U; agg < kNumLiveAgg; ++agg) {
            if (detail::is_agg_accepting(agg, allow_special_)) {
                z_sc += group_dp_[4][agg][rc_o_];
            }
        }
        z_std_chii_hat_ = z_sc;
    }

    void run_kokushi_dp() noexcept {
        int zero_cnt = 0;
        int missing_idx = -1;
        double w1[13];
        for (int i = 0; i < 13; ++i) {
            const int f = kOrphanFaces[static_cast<std::size_t>(i)];
            if (eff_cap_[f] == 0U || b_pow_[f][1] <= 0.0) {
                ++zero_cnt;
                missing_idx = i;
                w1[i] = 0.0;
            } else {
                w1[i] = b_pow_[f][1];
            }
        }
        if (zero_cnt >= 2) {
            z_koku_hat_ = 0.0;
            return;
        }
        std::memset(koku_w_, 0, sizeof(koku_w_));
        double total = 0.0;
        if (zero_cnt == 1) {
            double pref[14];
            double suff[14];
            pref[0] = 1.0;
            for (int i = 0; i < 13; ++i) {
                pref[i + 1] = pref[i] * ((i == missing_idx) ? 1.0 : w1[i]);
            }
            suff[13] = 1.0;
            for (int i = 12; i >= 0; --i) {
                suff[i] = suff[i + 1] * ((i == missing_idx) ? 1.0 : w1[i]);
            }
            for (int p = 0; p < 13; ++p) {
                if (p == missing_idx) {
                    continue;
                }
                const int pf = kOrphanFaces[static_cast<std::size_t>(p)];
                if (eff_cap_[pf] >= 2U && b_pow_[pf][2] > 0.0) {
                    const int p_slot = (p < missing_idx) ? p : (p - 1);
                    const double w = pref[p] * suff[p + 1] * b_pow_[pf][2];
                    koku_w_[1 + missing_idx * 12 + p_slot] = w;
                    total += w;
                }
            }
            z_koku_hat_ = total;
            return;
        }

        double pref_all[14];
        pref_all[0] = 1.0;
        for (int i = 0; i < 13; ++i) {
            pref_all[i + 1] = pref_all[i] * w1[i];
        }
        koku_w_[0] = pref_all[13];
        total += pref_all[13];

        for (int m = 0; m < 13; ++m) {
            double pref[14];
            double suff[14];
            pref[0] = 1.0;
            for (int i = 0; i < 13; ++i) {
                pref[i + 1] = pref[i] * ((i == m) ? 1.0 : w1[i]);
            }
            suff[13] = 1.0;
            for (int i = 12; i >= 0; --i) {
                suff[i] = suff[i + 1] * ((i == m) ? 1.0 : w1[i]);
            }
            int p_slot = 0;
            for (int p = 0; p < 13; ++p) {
                if (p == m) {
                    continue;
                }
                const int pf = kOrphanFaces[static_cast<std::size_t>(p)];
                if (eff_cap_[pf] >= 2U && b_pow_[pf][2] > 0.0) {
                    const double w = pref[p] * suff[p + 1] * b_pow_[pf][2];
                    koku_w_[1 + m * 12 + p_slot] = w;
                    total += w;
                }
                ++p_slot;
            }
        }
        z_koku_hat_ = total;
    }

    void sample_kokushi(u64& rng, u8 out_h34[kTileFaces], double* out_log_q_fb) const noexcept {
        std::memset(out_h34, 0, kTileFaces);
        const int chosen = detail::sample_discrete(koku_w_, kKokushiShapes, z_koku_hat_, rng);
        if (out_log_q_fb != nullptr) {
            *out_log_q_fb += std::log(koku_w_[chosen]) - std::log(z_koku_hat_);
        }
        if (chosen == 0) {
            for (int i = 0; i < 13; ++i) {
                out_h34[kOrphanFaces[static_cast<std::size_t>(i)]] = 1U;
            }
            return;
        }
        const int idx = chosen - 1;
        const int m = idx / 12;
        const int p_slot = idx % 12;
        const int p = (p_slot < m) ? p_slot : (p_slot + 1);
        for (int i = 0; i < 13; ++i) {
            if (i != m) {
                out_h34[kOrphanFaces[static_cast<std::size_t>(i)]] = (i == p) ? 2U : 1U;
            }
        }
    }

    void sample_group_terminals(
        const UnifiedTenpaiAutomaton& dfa,
        u64& rng,
        u8 out_q[4],
        double* out_log_q_fb
    ) const noexcept {
        const int cmode = allow_special_ ? 1 : 0;
        double final_w[kNumLiveAgg] = {};
        double total_final = 0.0;
        for (u8 agg = 0U; agg < kNumLiveAgg; ++agg) {
            const double w =
                detail::is_agg_accepting(agg, allow_special_) ? group_dp_[4][agg][rc_o_] : 0.0;
            final_w[agg] = w;
            total_final += w;
        }
        u8 cur_agg =
            static_cast<u8>(detail::sample_discrete(final_w, kNumLiveAgg, total_final, rng));
        if (out_log_q_fb != nullptr) {
            *out_log_q_fb += std::log(final_w[cur_agg]) - std::log(total_final);
        }

        int cur_t = rc_o_;
        for (int g = 3; g >= 0; --g) {
            const double* const z_g = (g < 3) ? (suit_f_[g] + dfa.suit().layer_off[kSuitRanks])
                                              : (hon_f_ + dfa.honor().layer_off[kHonorFaces]);
            const TermInfo* const terms = (g < 3) ? dfa.suit().terms : dfa.honor().terms;
            const u16 q_end = (g < 3) ? dfa.suit().layer_tot_end[kSuitRanks][cur_t]
                                      : dfa.honor().layer_tot_end[kHonorFaces][cur_t];

            u8 cand_pa[kMaxGroupCands] = {};
            u8 cand_q[kMaxGroupCands] = {};
            double cand_w[kMaxGroupCands] = {};
            int n_cand = 0;
            double total_in = 0.0;
            for (u16 q = 0U; q < q_end; ++q) {
                const double zq = z_g[q];
                if (zq == 0.0) {
                    continue;
                }
                const TermInfo ti = terms[q];
                const int prev_t = cur_t - static_cast<int>(ti.tot);
                u32 mask = dfa.rev_agg_mask(cmode, cur_agg, ti.std_cls, ti.chii_cls);
                while (mask != 0U) {
                    const unsigned pa = static_cast<unsigned>(std::countr_zero(mask));
                    mask &= (mask - 1U);
                    const double w = group_dp_[g][pa][prev_t] * zq;
                    if (w > 0.0) {
                        cand_pa[n_cand] = static_cast<u8>(pa);
                        cand_q[n_cand] = static_cast<u8>(q);
                        cand_w[n_cand] = w;
                        ++n_cand;
                        total_in += w;
                    }
                }
            }
            const int ci = detail::sample_discrete(cand_w, n_cand, total_in, rng);
            out_q[g] = cand_q[ci];
            if (out_log_q_fb != nullptr) {
                *out_log_q_fb += std::log(cand_w[ci]) - std::log(total_in);
            }
            cur_agg = cand_pa[ci];
            cur_t -= static_cast<int>(terms[out_q[g]].tot);
        }
    }
};

}  // namespace hydra3::v8_dfa
