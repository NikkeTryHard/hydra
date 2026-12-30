#pragma once

namespace hydra3::v8_dfa {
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
}  // namespace hydra3::v8_dfa
