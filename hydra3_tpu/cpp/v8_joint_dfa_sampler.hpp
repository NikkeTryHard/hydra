#pragma once
// Exact Structured Joint 3-Seat DFA Sampler, Blocked Gibbs, Exact Rejection,
// Independent Metropolis-Hastings, Maximum Pseudolikelihood Gradient,
// Marked-Completion Exact Genbutsu Exclusion Automaton, Scarcity-Price Tilted
// Proposals, Certified Max-Sum Deletion-Budget Envelopes, 29.30 KiB 4+5 Half-Suit
// Meet-in-the-Middle Genbutsu Witness, and One-Shot Filtered Gibbs for Hydra3 v8.
//
// Implements Deep Report #4 Part I (sections 1-5, Thms 71-74) and Deep Report #5
// (sections 10-14, Thms 91-96) backed by Lean 4 theorems in experiments/lean/HydraProofs/:
//   - Thm 71: Exact sequential binomial telescoping onto physical-copy joint
//             multiplicity prod_f c_f! / (w_f! * h0_f! * h1_f! * h2_f!).
//   - Thm 72: Exact blocked hand-vs-wall Gibbs conditional cancellation, detailed
//             balance, and stationary invariance for all 3 opponent seats.
//   - Thm 73: Exact sequential 3-seat partition-ratio weight R(H) = Z1(r1)*Z2(r2),
//             partition monotonicity Z_i(r') <= Z_i(r), exact global rejection
//             sampling (with optional tightened elementary-symmetric-polynomial
//             top-copy envelope), and exact Independent Metropolis-Hastings.
//   - Thm 74: Exact marked virtual completion for genbutsu / discard-furiten
//             exclusion (accepts iff AnyCompletion && !ForbiddenCompletion) across
//             the exact union Standard U Chiitoitsu U Kokushi.
//   - Thm 91: 29.30 KiB 4+5 half-suit meet-in-the-middle exact genbutsu witness
//             (5^4 + 5^5 = 3,750 64-bit seam-carry records, 0 external assets).
//   - Thm 92 & 94: Exact one-copy scarcity-price identity Z(r - e_f)/Z(r) = 1 - mu_f(r)/r_f,
//             reverse-order scarcity-tilted sequential proposals with cached seat 0,
//             exact tilted ratio correction, and scarcity-tilted Independent MH.
//   - Thm 95: Certified max-sum deletion-budget DFA envelope (4-block suits+honors +
//             Kokushi, plus unconstrained bag) with early-rejecting exact rejection.
//   - Thm 96: One-shot predicate-filtered Gibbs on the 22.09 KiB base DFA + half-suit
//             witness (exact invariant kernel, zero rejection loop, zero 264 KiB prepare).
//   - Exact Maximum Pseudolikelihood (L_PL) loss & analytical gradient
//             grad_theta[i][f] = E_{q_i}[H_{i,f} | H_{-i}] - h_{i,f}.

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

#include "v8_unified_tenpai_dfa.hpp"

namespace hydra3::v8_joint_dfa {

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using i32 = std::int32_t;

using UnifiedTenpaiDfa = hydra3::v8_dfa::UnifiedTenpaiAutomaton;

inline constexpr int kTileFaces = hydra3::v8_dfa::kTileFaces;
inline constexpr int kSuitRanks = hydra3::v8_dfa::kSuitRanks;
inline constexpr int kHonorFaces = hydra3::v8_dfa::kHonorFaces;
inline constexpr int kMaxConcealed = hydra3::v8_dfa::kMaxConcealed;
inline constexpr int kOpponents = 3;
inline constexpr int kKokushiShapes = hydra3::v8_dfa::kKokushiShapes;

inline constexpr u16 kMarkedDeadState = 0xFFFFU;
inline constexpr u16 kMarkedSuitStateCap = 5888U;
inline constexpr u16 kMarkedSuitFwdCap = 5760U;
inline constexpr u16 kMarkedSuitMaxWidth = 1408U;
inline constexpr u16 kMarkedSuitEdgeCap = 51200U;
inline constexpr u16 kMarkedSuitTermCap = 80U;

inline constexpr u16 kMarkedHonorStateCap = 224U;
inline constexpr u16 kMarkedHonorFwdCap = 160U;
inline constexpr u16 kMarkedHonorMaxWidth = 48U;
inline constexpr u16 kMarkedHonorEdgeCap = 1024U;
inline constexpr u16 kMarkedHonorTermCap = 48U;
static_assert(
    kMarkedHonorTermCap <= kMarkedSuitTermCap,
    "Marked suit term cap must bound marked honor term cap"
);
static_assert(
    kMarkedSuitMaxWidth < 4096U,
    "Marked suit width must fit in 12-bit packed reverse edge"
);

inline constexpr u16 kMarkedMaxRevInDeg = 448U;
inline constexpr int kMarkedMaxGroupCands = 2560;

// Marked standard-form terminal classes for a single suit or honor group.
inline constexpr u8 kMStdDead = 0U;
inline constexpr u8 kMStdC0 = 1U;
inline constexpr u8 kMStdWpOk = 2U;
inline constexpr u8 kMStdWpForb = 3U;
inline constexpr u8 kMStdCpOnly = 4U;
inline constexpr u8 kMStdW0Ok = 5U;
inline constexpr u8 kMStdW0Forb = 6U;
inline constexpr u8 kMStdCpW0Ok = 7U;
inline constexpr u8 kMStdCpW0Forb = 8U;
inline constexpr u8 kMarkedNumStdCls = 9U;

// Marked Chiitoitsu classes for a single group.
inline constexpr u8 kMChiiAllPairs = 0U;
inline constexpr u8 kMChiiOneOk = 1U;
inline constexpr u8 kMChiiOneForb = 2U;
inline constexpr u8 kMChiiDead = 3U;
inline constexpr u8 kMarkedNumChiiCls = 4U;

// Inter-group standard-form aggregate states (0..8) x Chiitoi states (0..3).
inline constexpr u8 kMSaC0 = 0U;
inline constexpr u8 kMSaDoneOk = 1U;
inline constexpr u8 kMSaDoneForb = 2U;
inline constexpr u8 kMSaCpOnly = 3U;
inline constexpr u8 kMSaW0Ok = 4U;
inline constexpr u8 kMSaW0Forb = 5U;
inline constexpr u8 kMSaCpW0Ok = 6U;
inline constexpr u8 kMSaCpW0Forb = 7U;
inline constexpr u8 kMSaDead = 8U;

inline constexpr u8 kMCaAllPairs = 0U;
inline constexpr u8 kMCaOneOk = 1U;
inline constexpr u8 kMCaOneForb = 2U;
inline constexpr u8 kMCaDead = 3U;

inline constexpr u8 kMarkedNumLiveAgg = 35U;
inline constexpr u8 kMarkedAggBothDead = 35U;

inline constexpr u64 kOrphanBitMask = (1ULL << 0U) | (1ULL << 8U) | (1ULL << 9U) | (1ULL << 17U) |
    (1ULL << 18U) | (1ULL << 26U) | (0x7FULL << 27U);

namespace detail {

inline constexpr double kNegInf = -std::numeric_limits<double>::infinity();
inline constexpr double kPosInf = std::numeric_limits<double>::infinity();
inline constexpr double kSharedNegZeroNonTenpaiTol = -1.0e-12;

inline constexpr double kLogFact[5] = {
    0.0,
    0.0,
    0.693147180559945309417232121458176568,
    1.791759469228055000812477358380702273,
    3.178053830347945619646941601297055409,
};

inline double logaddexp(double a, double b) noexcept {
    if (a == kNegInf) {
        return b;
    }
    if (b == kNegInf) {
        return a;
    }
    if (a == kPosInf || b == kPosInf) {
        return kPosInf;
    }
    if (a < b) {
        return b + std::log1p(std::exp(a - b));
    }
    return a + std::log1p(std::exp(b - a));
}

inline double log_expm1_pos(double b) noexcept {
    if (b <= 0.0) {
        return kNegInf;
    }
    if (b > 36.0) {
        return b + std::log1p(-std::exp(-b));
    }
    return std::log(std::expm1(b));
}

inline bool is_valid_bias(double b) noexcept {
    return !std::isnan(b) && !(std::isinf(b) && b > 0.0);
}

inline double dot_theta_hand(
    const std::array<double, kTileFaces>& theta,
    const u8 h34[kTileFaces]
) noexcept {
    double dot = 0.0;
    for (int t = 0; t < kTileFaces; ++t) {
        const u8 c = h34[t];
        if (c > 0U) {
            const double th = theta[static_cast<std::size_t>(t)];
            if (!std::isfinite(th)) {
                return kNegInf;
            }
            dot += static_cast<double>(c) * th;
        }
    }
    return dot;
}

inline bool is_valid_order(const std::array<u8, kOpponents>& order) noexcept {
    u8 mask = 0U;
    for (int i = 0; i < kOpponents; ++i) {
        if (order[static_cast<std::size_t>(i)] >= static_cast<u8>(kOpponents)) {
            return false;
        }
        mask = static_cast<u8>(mask | (1U << order[static_cast<std::size_t>(i)]));
    }
    return mask == 7U;
}

inline bool is_valid_theta_array(const std::array<double, kTileFaces>& theta) noexcept {
    for (int t = 0; t < kTileFaces; ++t) {
        const double v = theta[static_cast<std::size_t>(t)];
        if (std::isnan(v) || (std::isinf(v) && v > 0.0)) {
            return false;
        }
    }
    return true;
}

inline bool is_valid_supply(const std::array<u8, kTileFaces>& supply) noexcept {
    for (int t = 0; t < kTileFaces; ++t) {
        if (supply[static_cast<std::size_t>(t)] > 4U) {
            return false;
        }
    }
    return true;
}

inline bool theta_span_exceeds_odds_range(
    const std::array<double, kTileFaces>& theta,
    const u8 avail34[kTileFaces]
) noexcept {
    double min_th = kPosInf;
    double max_th = kNegInf;
    for (int t = 0; t < kTileFaces; ++t) {
        const double th = theta[static_cast<std::size_t>(t)];
        if (avail34[t] > 0U && std::isfinite(th)) {
            min_th = (th < min_th) ? th : min_th;
            max_th = (th > max_th) ? th : max_th;
        }
    }
    if (!std::isfinite(max_th)) {
        return false;
    }
    return !((max_th - min_th) <= 600.0);
}

inline bool shift_theta_to_odds(
    const std::array<double, kTileFaces>& theta,
    const u8 avail34[kTileFaces],
    double out_odds[kTileFaces],
    double& out_shift
) noexcept {
    double min_th = kPosInf;
    double max_th = kNegInf;
    for (int t = 0; t < kTileFaces; ++t) {
        const double th = theta[static_cast<std::size_t>(t)];
        if (std::isnan(th) || (std::isinf(th) && th > 0.0)) {
            return false;
        }
        if (avail34[t] > 0U && std::isfinite(th)) {
            min_th = (th < min_th) ? th : min_th;
            max_th = (th > max_th) ? th : max_th;
        }
    }
    if (!std::isfinite(max_th)) {
        out_shift = 0.0;
        for (int t = 0; t < kTileFaces; ++t) {
            out_odds[t] = 0.0;
        }
        return true;
    }
    double shift = 0.0;
    if (std::fabs(max_th) > 200.0 || std::fabs(min_th) > 200.0) {
        const double span = max_th - min_th;
        shift = (span <= 1200.0) ? (min_th + 0.5 * span) : (max_th - 600.0);
    }
    out_shift = shift;
    for (int t = 0; t < kTileFaces; ++t) {
        const double th = theta[static_cast<std::size_t>(t)];
        if (!std::isfinite(th)) {
            out_odds[t] = 0.0;
        } else {
            const double d = th - shift;
            out_odds[t] = (d < -745.0) ? 0.0 : std::exp(d);
            if (!std::isfinite(out_odds[t])) {
                return false;
            }
        }
    }
    return true;
}

inline u64 pack_marked_suit_key(
    u16 c0,
    u16 cp,
    u16 w0,
    u16 wp,
    u16 w0_f,
    u16 wp_f,
    u8 ch,
    u8 tot
) noexcept {
    return static_cast<u64>(c0) | (static_cast<u64>(cp) << 9U) | (static_cast<u64>(w0) << 18U) |
        (static_cast<u64>(wp) << 27U) | (static_cast<u64>(w0_f) << 36U) |
        (static_cast<u64>(wp_f) << 45U) | (static_cast<u64>(ch) << 54U) |
        (static_cast<u64>(tot) << 56U);
}

inline void step_marked_suit_std(
    u16 c0,
    u16 cp,
    u16 w0,
    u16 wp,
    u16 w0_f,
    u16 wp_f,
    int c,
    bool is_forb,
    u16& out_c0,
    u16& out_cp,
    u16& out_w0,
    u16& out_wp,
    u16& out_w0_f,
    u16& out_wp_f
) noexcept {
    using hydra3::v8_dfa::detail::step_melds_9;
    out_c0 = step_melds_9(c0, c);
    out_cp = step_melds_9(cp, c);
    if (c >= 2) {
        out_cp = static_cast<u16>(out_cp | step_melds_9(c0, c - 2));
    }

    out_w0 = step_melds_9(w0, c);
    out_w0_f = step_melds_9(w0_f, c);
    if (c < 4) {
        const u16 ins_w0 = step_melds_9(c0, c + 1);
        out_w0 = static_cast<u16>(out_w0 | ins_w0);
        if (is_forb) {
            out_w0_f = static_cast<u16>(out_w0_f | ins_w0);
        }
    }

    out_wp = step_melds_9(wp, c);
    out_wp_f = step_melds_9(wp_f, c);
    if (c >= 2) {
        out_wp = static_cast<u16>(out_wp | step_melds_9(w0, c - 2));
        out_wp_f = static_cast<u16>(out_wp_f | step_melds_9(w0_f, c - 2));
    }
    if (c < 4) {
        const u16 ins_wp_meld = step_melds_9(cp, c + 1);
        out_wp = static_cast<u16>(out_wp | ins_wp_meld);
        if (is_forb) {
            out_wp_f = static_cast<u16>(out_wp_f | ins_wp_meld);
        }
    }
    if (c >= 1 && c <= 3) {
        const u16 ins_wp_pair = step_melds_9(c0, c - 1);
        out_wp = static_cast<u16>(out_wp | ins_wp_pair);
        if (is_forb) {
            out_wp_f = static_cast<u16>(out_wp_f | ins_wp_pair);
        }
    }
}

inline u8 step_marked_chii(u8 ch, int c, bool is_forb) noexcept {
    if (ch == kMChiiDead || c >= 3) {
        return kMChiiDead;
    }
    if (c == 1) {
        if (ch == kMChiiAllPairs) {
            return is_forb ? kMChiiOneForb : kMChiiOneOk;
        }
        return kMChiiDead;
    }
    return ch;
}

// Marked honor standard state:
// 0=C0, 1=WP_OK (1 ok single or 2 ok pairs), 2=WP_FORB (1 forb single or 2 pairs >=1 forb),
// 3=CP_W0_OK (1 ok pair), 4=CP_W0_FORB (1 forb pair), 5=DEAD.
inline u8 step_marked_hon_std(u8 sh, int c, bool is_forb) noexcept {
    if (sh == 5U || c == 4) {
        return 5U;
    }
    if (c == 0 || c == 3) {
        return sh;
    }
    if (c == 1) {
        return (sh == 0U) ? (is_forb ? 2U : 1U) : 5U;
    }
    if (sh == 0U) {
        return is_forb ? 4U : 3U;
    }
    if (sh == 3U) {
        return is_forb ? 2U : 1U;
    }
    if (sh == 4U) {
        return 2U;
    }
    return 5U;
}

inline u8 classify_marked_suit_std(
    u16 c0,
    u16 cp,
    u16 w0,
    u16 wp,
    u16 w0_f,
    u16 wp_f,
    u8 tot
) noexcept {
    const bool b_c0 = (c0 & 1U) != 0U;
    const bool b_cp = (cp & 1U) != 0U;
    const bool b_w0 = (w0 & 1U) != 0U;
    const bool b_wp = (wp & 1U) != 0U;
    const bool b_w0f = (w0_f & 1U) != 0U;
    const bool b_wpf = (wp_f & 1U) != 0U;
    const unsigned rm3 = static_cast<unsigned>(tot) % 3U;
    if (rm3 == 0U) {
        return b_c0 ? kMStdC0 : kMStdDead;
    }
    if (rm3 == 1U) {
        if (!b_wp) {
            return kMStdDead;
        }
        return b_wpf ? kMStdWpForb : kMStdWpOk;
    }
    if (!b_cp && !b_w0) {
        return kMStdDead;
    }
    if (b_cp && !b_w0) {
        return kMStdCpOnly;
    }
    if (!b_cp) {
        return b_w0f ? kMStdW0Forb : kMStdW0Ok;
    }
    return b_w0f ? kMStdCpW0Forb : kMStdCpW0Ok;
}

inline u8 classify_marked_hon_std(u8 sh) noexcept {
    if (sh == 0U) {
        return kMStdC0;
    }
    if (sh == 1U) {
        return kMStdWpOk;
    }
    if (sh == 2U) {
        return kMStdWpForb;
    }
    if (sh == 3U) {
        return kMStdCpW0Ok;
    }
    if (sh == 4U) {
        return kMStdCpW0Forb;
    }
    return kMStdDead;
}

inline void decode_mod2_class(u8 cls, bool& cp, bool& w0_any, bool& w0_forb) noexcept {
    cp = (cls == kMStdCpOnly || cls == kMStdCpW0Ok || cls == kMStdCpW0Forb);
    w0_any = (cls == kMStdW0Ok || cls == kMStdW0Forb || cls == kMStdCpW0Ok || cls == kMStdCpW0Forb);
    w0_forb = (cls == kMStdW0Forb || cls == kMStdCpW0Forb);
}

inline u8 merge_marked_std_agg(u8 sa, u8 scls) noexcept {
    if (sa == kMSaDead || scls == kMStdDead) {
        return kMSaDead;
    }
    if (scls == kMStdC0) {
        return sa;
    }
    if (sa == kMSaC0) {
        if (scls == kMStdWpOk) {
            return kMSaDoneOk;
        }
        if (scls == kMStdWpForb) {
            return kMSaDoneForb;
        }
        return static_cast<u8>(scls - 1U);
    }
    if (sa == kMSaDoneOk || sa == kMSaDoneForb) {
        return kMSaDead;
    }
    if (scls == kMStdWpOk || scls == kMStdWpForb) {
        return kMSaDead;
    }
    bool cp1 = false;
    bool w0a1 = false;
    bool w0f1 = false;
    bool cp2 = false;
    bool w0a2 = false;
    bool w0f2 = false;
    decode_mod2_class(static_cast<u8>(sa + 1U), cp1, w0a1, w0f1);
    decode_mod2_class(scls, cp2, w0a2, w0f2);
    const bool any = (cp1 && w0a2) || (w0a1 && cp2);
    if (!any) {
        return kMSaDead;
    }
    const bool forb = (cp1 && w0f2) || (w0f1 && cp2);
    return forb ? kMSaDoneForb : kMSaDoneOk;
}

inline u8 merge_marked_chii_agg(u8 ca, u8 ccls, bool allow_chii) noexcept {
    if (!allow_chii || ca == kMCaDead || ccls == kMChiiDead) {
        return kMCaDead;
    }
    if (ccls == kMChiiAllPairs) {
        return ca;
    }
    if (ca == kMCaAllPairs) {
        return ccls;
    }
    return kMCaDead;
}

inline u8 merge_marked_agg(u8 agg, u8 scls, u8 ccls, bool allow_chii) noexcept {
    const u8 sa = static_cast<u8>(agg / 4U);
    const u8 ca = static_cast<u8>(agg % 4U);
    const u8 nsa = merge_marked_std_agg(sa, scls);
    const u8 nca = merge_marked_chii_agg(ca, ccls, allow_chii);
    return static_cast<u8>(nsa * 4U + nca);
}

inline bool is_marked_agg_accepting(u8 agg, bool allow_chii) noexcept {
    const u8 sa = static_cast<u8>(agg / 4U);
    const u8 ca = static_cast<u8>(agg % 4U);
    const bool std_any = (sa == kMSaDoneOk || sa == kMSaDoneForb);
    const bool std_forb = (sa == kMSaDoneForb);
    const bool chii_any = allow_chii && (ca == kMCaOneOk || ca == kMCaOneForb);
    const bool chii_forb = allow_chii && (ca == kMCaOneForb);
    return (std_any || chii_any) && !std_forb && !chii_forb;
}

inline bool accepts_kokushi_genbutsu_checked(const u8 h34[kTileFaces], u64 genbutsu_mask) noexcept {
    using hydra3::v8_dfa::detail::is_orphan_face;
    int present = 0;
    int pairs = 0;
    int sum = 0;
    int miss_face = -1;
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
        } else {
            miss_face = t;
        }
    }
    if (sum != 13) {
        return false;
    }
    if (present == 13 && pairs == 0) {
        return (genbutsu_mask & kOrphanBitMask) == 0ULL;
    }
    if (present == 12 && pairs == 1 && miss_face >= 0) {
        return ((genbutsu_mask >> static_cast<unsigned>(miss_face)) & 1ULL) == 0ULL;
    }
    return false;
}

struct Sig10 {
    std::array<u16, 10> row{};

    bool operator==(const Sig10& other) const noexcept {
        return row == other.row;
    }
};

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

struct SeatSpec {
    int rc_o = 13;
    std::array<double, kTileFaces> theta{};
    bool tenpai_required = true;
    bool allow_chiitoi = true;
    bool allow_kokushi = true;
    u64 genbutsu_mask = 0ULL;
    bool use_tenpai_mixture = false;
    bool mix_shared_theta = true;
    double mix_b0 = 0.0;
    double mix_b1 = 0.0;
    std::array<double, kTileFaces> theta_tenpai{};

    bool set_odds(const double odds34[kTileFaces]) noexcept {
        if (odds34 == nullptr) {
            theta.fill(0.0);
            return true;
        }
        for (int t = 0; t < kTileFaces; ++t) {
            const double b = odds34[t];
            if (!std::isfinite(b) || b < 0.0) {
                return false;
            }
            theta[static_cast<std::size_t>(t)] = (b > 0.0) ? std::log(b) : detail::kNegInf;
        }
        return true;
    }
};

struct JointTableSpec {
    std::array<u8, kTileFaces> supply{};
    std::array<SeatSpec, kOpponents> seats{};
};

using Joint3SeatSpec = JointTableSpec;

struct JointWorldSample {
    std::array<std::array<u8, kTileFaces>, kOpponents> hands{};
    std::array<u8, kTileFaces> wall{};
    std::array<u8, kOpponents> seat_order = {0U, 1U, 2U};
    double log_Z0_c = detail::kNegInf;
    double log_Z1_r1 = detail::kNegInf;
    double log_Z2_r2 = detail::kNegInf;
    double log_R = detail::kNegInf;
    double log_q_seq = detail::kNegInf;
    double log_weight = detail::kNegInf;
    bool valid = false;
    bool seq_stats_valid = false;
    u64 tilted_plan_tag = 0ULL;
    u8 tilted_dirty_mask = 0U;
};

struct RejectionSampleResult {
    JointWorldSample sample{};
    u64 attempts = 0ULL;
    u64 dead_ends = 0ULL;
    double log_U1 = detail::kNegInf;
    double log_U2 = detail::kNegInf;
    bool accepted = false;
};

struct PseudolikelihoodResult {
    double nll_pl = detail::kPosInf;
    std::array<double, kOpponents> seat_nll{};
    std::array<std::array<double, kTileFaces>, kOpponents> expected_counts{};
    std::array<std::array<double, kTileFaces>, kOpponents> grad_theta{};
    bool valid = false;
};

struct MarkedSuitDfaCensus {
    u32 raw_states = 0U;
    u32 min_states = 0U;
    u32 fwd_states = 0U;
    u32 max_layer_width = 0U;
    u32 total_edges = 0U;
    u32 num_terms = 0U;
    std::size_t lut_bytes = 0U;
};

struct BagRootDpCache {
    bool valid = false;
    int rc_o = 0;
    bool include_copy_mult = true;
    double log_scale = 0.0;
    u8 root_avail[kTileFaces] = {};
    u8 root_orig_cap[kTileFaces] = {};
    double theta[kTileFaces] = {};
    double root_bh_pow[kTileFaces][5] = {};
    double root_w_hat[kTileFaces][5] = {};
    double root_log_w[kTileFaces][5] = {};
    double root_dp[kTileFaces + 1][kMaxConcealed + 1] = {};
};

// Exact unconstrained multinomial/bag forward-backward DP over rc_o in [0..13] tiles with
// binomial copy multiplicities C(r_f, k) * exp(k * theta_f), fast shifted-double path, and
// overflow-proof log-space fallback.
class UnconstrainedBagWorkspace {
public:
    void capture_root_cache(BagRootDpCache& cache) const noexcept {
        cache.valid = false;
        if (!prepared_ || use_log_space_ || rc_o_ <= 0) {
            return;
        }
        cache.rc_o = rc_o_;
        cache.include_copy_mult = include_copy_mult_;
        cache.log_scale = log_scale_;
        std::memcpy(cache.root_avail, avail_clamped_, sizeof(cache.root_avail));
        std::memcpy(cache.root_orig_cap, orig_cap_, sizeof(cache.root_orig_cap));
        std::memcpy(cache.theta, theta_, sizeof(cache.theta));
        std::memcpy(cache.root_bh_pow, bh_pow_, sizeof(cache.root_bh_pow));
        std::memcpy(cache.root_w_hat, w_hat_, sizeof(cache.root_w_hat));
        std::memcpy(cache.root_log_w, log_w_, sizeof(cache.root_log_w));
        std::memcpy(cache.root_dp, dp_, sizeof(cache.root_dp));
        cache.valid = true;
    }

    bool prepare_from_root_cache(
        int rc_o,
        const u8 avail34[kTileFaces],
        const std::array<double, kTileFaces>& theta,
        bool include_copy_multiplicity,
        const BagRootDpCache& cache
    ) noexcept {
        if (!cache.valid || avail34 == nullptr || cache.rc_o != rc_o ||
            cache.include_copy_mult != include_copy_multiplicity ||
            std::memcmp(theta.data(), cache.theta, sizeof(double) * kTileFaces) != 0) {
            return prepare(rc_o, avail34, theta, include_copy_multiplicity);
        }
        prepared_ = false;
        use_log_space_ = false;
        rc_o_ = rc_o;
        include_copy_mult_ = include_copy_multiplicity;
        log_scale_ = cache.log_scale;
        z_hat_ = 0.0;
        log_z_total_ = detail::kNegInf;

        int usable_tiles = 0;
        int first_diff = kTileFaces;
        for (int t = 0; t < kTileFaces; ++t) {
            const u8 a = (avail34[t] > 4U) ? 4U : avail34[t];
            if (a > cache.root_avail[t]) {
                return prepare(rc_o, avail34, theta, include_copy_multiplicity);
            }
            avail_clamped_[t] = a;
            theta_[t] = cache.theta[t];
            const u8 rcap = cache.root_orig_cap[t];
            if (a == cache.root_avail[t] || rcap == 0U) {
                orig_cap_[t] = rcap;
                usable_tiles += static_cast<int>(rcap);
                std::memcpy(w_hat_[t], cache.root_w_hat[t], sizeof(double) * 5U);
                std::memcpy(log_w_[t], cache.root_log_w[t], sizeof(double) * 5U);
            } else {
                if (first_diff == kTileFaces) {
                    first_diff = t;
                }
                orig_cap_[t] = a;
                usable_tiles += static_cast<int>(a);
                w_hat_[t][0] = 1.0;
                log_w_[t][0] = 0.0;
                for (int c = 1; c <= 4; ++c) {
                    if (c <= static_cast<int>(a)) {
                        const double mult =
                            include_copy_mult_ ? hydra3::v8_dfa::detail::kBinom[a][c] : 1.0;
                        const double w = cache.root_bh_pow[t][c] * mult;
                        if (!std::isfinite(w) || w <= 0.0) {
                            return prepare(rc_o, avail34, theta, include_copy_multiplicity);
                        }
                        w_hat_[t][c] = w;
                        log_w_[t][c] = static_cast<double>(c) * theta_[t] +
                            (include_copy_mult_ ? hydra3::v8_dfa::detail::kLogBinom[a][c] : 0.0);
                    } else {
                        w_hat_[t][c] = 0.0;
                        log_w_[t][c] = detail::kNegInf;
                    }
                }
            }
        }
        if (usable_tiles < rc_o_) {
            return false;
        }

        const int copy_rows = (first_diff < kTileFaces) ? (first_diff + 1) : (kTileFaces + 1);
        std::memcpy(dp_, cache.root_dp, static_cast<std::size_t>(copy_rows) * sizeof(dp_[0]));
        if (first_diff < kTileFaces) {
            std::memset(
                dp_ + first_diff + 1,
                0,
                static_cast<std::size_t>(kTileFaces - first_diff) * sizeof(dp_[0])
            );
            for (int f = first_diff; f < kTileFaces; ++f) {
                const int cap = static_cast<int>(orig_cap_[f]);
                for (int t = 0; t <= rc_o_; ++t) {
                    const double ft = dp_[f][t];
                    if (ft == 0.0) {
                        continue;
                    }
                    const int rem = rc_o_ - t;
                    const int cmax = (cap < rem) ? cap : rem;
                    for (int c = 0; c <= cmax; ++c) {
                        dp_[f + 1][t + c] += ft * w_hat_[f][c];
                    }
                }
            }
        }
        z_hat_ = dp_[kTileFaces][rc_o_];
        if (std::isfinite(z_hat_) && z_hat_ >= 1.0e-100 && z_hat_ <= 1.0e+100) {
            const double lz = std::log(z_hat_) + static_cast<double>(rc_o_) * log_scale_;
            if (std::isfinite(lz)) {
                log_z_total_ = lz;
                prepared_ = true;
                return true;
            }
        }
        return prepare(rc_o, avail34, theta, include_copy_multiplicity);
    }

    bool prepare(
        int rc_o,
        const u8 avail34[kTileFaces],
        const std::array<double, kTileFaces>& theta,
        bool include_copy_multiplicity = true
    ) noexcept {
        prepared_ = false;
        use_log_space_ = false;
        rc_o_ = 0;
        include_copy_mult_ = include_copy_multiplicity;
        log_scale_ = 0.0;
        z_hat_ = 0.0;
        log_z_total_ = detail::kNegInf;

        if (avail34 == nullptr || rc_o < 0 || rc_o > kMaxConcealed) {
            return false;
        }
        if (!detail::is_valid_theta_array(theta)) {
            return false;
        }
        rc_o_ = rc_o;

        int usable_tiles = 0;
        double min_th = detail::kPosInf;
        double max_th = detail::kNegInf;
        for (int t = 0; t < kTileFaces; ++t) {
            const u8 a = (avail34[t] > 4U) ? 4U : avail34[t];
            avail_clamped_[t] = a;
            const double th = theta[static_cast<std::size_t>(t)];
            theta_[t] = th;
            if (a > 0U && std::isfinite(th)) {
                orig_cap_[t] = a;
                usable_tiles += static_cast<int>(a);
                min_th = (th < min_th) ? th : min_th;
                max_th = (th > max_th) ? th : max_th;
            } else {
                orig_cap_[t] = 0U;
            }
        }
        if (rc_o_ == 0) {
            log_z_total_ = 0.0;
            z_hat_ = 1.0;
            prepared_ = true;
            return true;
        }
        if (usable_tiles < rc_o_ || !std::isfinite(max_th)) {
            return false;
        }

        for (int t = 0; t < kTileFaces; ++t) {
            log_w_[t][0] = 0.0;
            const u8 a = avail_clamped_[t];
            for (int c = 1; c <= 4; ++c) {
                if (c <= static_cast<int>(orig_cap_[t])) {
                    log_w_[t][c] = static_cast<double>(c) * theta_[t] +
                        (include_copy_mult_ ? hydra3::v8_dfa::detail::kLogBinom[a][c] : 0.0);
                } else {
                    log_w_[t][c] = detail::kNegInf;
                }
            }
        }

        const bool same_th = (min_th == max_th);
        if (same_th) {
            log_scale_ = max_th;
        } else if (std::fabs(max_th) <= 100.0 && std::fabs(min_th) <= 100.0) {
            log_scale_ = 0.0;
        } else {
            const double half_span = 0.5 * (max_th - min_th);
            log_scale_ = max_th - ((half_span < 48.0) ? half_span : 48.0);
        }

        bool fast_ok = build_fast_weights(same_th);
        if (fast_ok) {
            run_fast_forward();
            if (std::isfinite(z_hat_) && z_hat_ >= 1.0e-100 && z_hat_ <= 1.0e+100) {
                const double lz = std::log(z_hat_) + static_cast<double>(rc_o_) * log_scale_;
                if (!std::isfinite(lz)) {
                    return false;
                }
                log_z_total_ = lz;
                prepared_ = true;
                return true;
            }
        }

        use_log_space_ = true;
        run_log_forward();
        if (std::isfinite(log_dp_[kTileFaces][rc_o_])) {
            log_z_total_ = log_dp_[kTileFaces][rc_o_];
            prepared_ = true;
            return true;
        }
        return false;
    }

    bool has_valid_hand() const noexcept {
        return prepared_ && std::isfinite(log_z_total_);
    }

    double log_z_total() const noexcept {
        return prepared_ ? log_z_total_ : detail::kNegInf;
    }

    bool sample(u64& rng, u8 out_h34[kTileFaces], double* out_log_q_fb = nullptr) const noexcept {
        if (!prepared_ || out_h34 == nullptr) {
            return false;
        }
        std::memset(out_h34, 0, kTileFaces);
        if (rc_o_ == 0) {
            if (out_log_q_fb != nullptr) {
                *out_log_q_fb = 0.0;
            }
            return true;
        }
        double log_q = 0.0;
        int cur_t = rc_o_;
        if (!use_log_space_) {
            for (int f = kTileFaces - 1; f >= 0; --f) {
                const int cmax = (static_cast<int>(orig_cap_[f]) < cur_t)
                    ? static_cast<int>(orig_cap_[f])
                    : cur_t;
                double w[5] = {};
                double tot = 0.0;
                for (int c = 0; c <= cmax; ++c) {
                    w[c] = dp_[f][cur_t - c] * w_hat_[f][c];
                    tot += w[c];
                }
                const int chosen = hydra3::v8_dfa::detail::sample_discrete(w, cmax + 1, tot, rng);
                out_h34[f] = static_cast<u8>(chosen);
                if (out_log_q_fb != nullptr) {
                    log_q += std::log(w[chosen]) - std::log(tot);
                }
                cur_t -= chosen;
            }
        } else {
            for (int f = kTileFaces - 1; f >= 0; --f) {
                const int cmax = (static_cast<int>(orig_cap_[f]) < cur_t)
                    ? static_cast<int>(orig_cap_[f])
                    : cur_t;
                double lw[5];
                double max_lw = detail::kNegInf;
                for (int c = 0; c <= cmax; ++c) {
                    const double a = log_dp_[f][cur_t - c];
                    const double b = log_w_[f][c];
                    lw[c] =
                        (a > detail::kNegInf && b > detail::kNegInf) ? (a + b) : detail::kNegInf;
                    if (lw[c] > max_lw) {
                        max_lw = lw[c];
                    }
                }
                double w[5] = {};
                double tot = 0.0;
                for (int c = 0; c <= cmax; ++c) {
                    if (lw[c] > detail::kNegInf) {
                        w[c] = std::exp(lw[c] - max_lw);
                        tot += w[c];
                    }
                }
                const int chosen = hydra3::v8_dfa::detail::sample_discrete(w, cmax + 1, tot, rng);
                out_h34[f] = static_cast<u8>(chosen);
                if (out_log_q_fb != nullptr) {
                    log_q += lw[chosen] - (max_lw + std::log(tot));
                }
                cur_t -= chosen;
            }
        }
        if (out_log_q_fb != nullptr) {
            *out_log_q_fb = log_q;
        }
        return true;
    }

    double eval_log_q(const u8 h34[kTileFaces]) const noexcept {
        if (!prepared_ || h34 == nullptr) {
            return detail::kNegInf;
        }
        int tot = 0;
        double lw = 0.0;
        for (int t = 0; t < kTileFaces; ++t) {
            const u8 c = h34[t];
            if (c > orig_cap_[t]) {
                return detail::kNegInf;
            }
            tot += static_cast<int>(c);
            if (c > 0U) {
                lw += log_w_[t][c];
            }
        }
        if (tot != rc_o_) {
            return detail::kNegInf;
        }
        return lw - log_z_total_;
    }

    bool compute_face_marginals(double out_e_cnt[kTileFaces]) const noexcept {
        if (!prepared_ || out_e_cnt == nullptr) {
            return false;
        }
        for (int t = 0; t < kTileFaces; ++t) {
            out_e_cnt[t] = 0.0;
        }
        if (rc_o_ == 0) {
            return true;
        }
        if (!use_log_space_) {
            double b_cur[kMaxConcealed + 1] = {};
            double b_prev[kMaxConcealed + 1] = {};
            b_cur[rc_o_] = 1.0 / z_hat_;
            for (int f = kTileFaces - 1; f >= 0; --f) {
                const int cap = static_cast<int>(orig_cap_[f]);
                double e_face = 0.0;
                for (int t = 0; t <= rc_o_; ++t) {
                    const double ft = dp_[f][t];
                    const int rem = rc_o_ - t;
                    const int cmax = (cap < rem) ? cap : rem;
                    double bt = b_cur[t];
                    double sum_e = 0.0;
                    for (int c = 1; c <= cmax; ++c) {
                        const double wb = w_hat_[f][c] * b_cur[t + c];
                        bt += wb;
                        sum_e += static_cast<double>(c) * wb;
                    }
                    b_prev[t] = bt;
                    if (ft > 0.0 && sum_e > 0.0) {
                        e_face += ft * sum_e;
                    }
                }
                out_e_cnt[f] = e_face;
                std::memcpy(b_cur, b_prev, sizeof(b_cur));
            }
        } else {
            double lb_cur[kMaxConcealed + 1];
            double lb_prev[kMaxConcealed + 1];
            for (int t = 0; t <= kMaxConcealed; ++t) {
                lb_cur[t] = detail::kNegInf;
            }
            lb_cur[rc_o_] = -log_z_total_;
            for (int f = kTileFaces - 1; f >= 0; --f) {
                const int cap = static_cast<int>(orig_cap_[f]);
                double e_face = 0.0;
                for (int t = 0; t <= rc_o_; ++t) {
                    const double lft = log_dp_[f][t];
                    const int rem = rc_o_ - t;
                    const int cmax = (cap < rem) ? cap : rem;
                    double lbt = lb_cur[t];
                    for (int c = 1; c <= cmax; ++c) {
                        if (log_w_[f][c] > detail::kNegInf && lb_cur[t + c] > detail::kNegInf) {
                            const double lwb = log_w_[f][c] + lb_cur[t + c];
                            lbt = detail::logaddexp(lbt, lwb);
                            if (lft > detail::kNegInf) {
                                e_face += static_cast<double>(c) * std::exp(lft + lwb);
                            }
                        }
                    }
                    lb_prev[t] = lbt;
                }
                out_e_cnt[f] = e_face;
                std::memcpy(lb_cur, lb_prev, sizeof(lb_cur));
            }
        }
        return true;
    }

private:
    bool prepared_ = false;
    bool use_log_space_ = false;
    int rc_o_ = 0;
    bool include_copy_mult_ = true;
    double log_scale_ = 0.0;
    double z_hat_ = 0.0;
    double log_z_total_ = detail::kNegInf;

    u8 avail_clamped_[kTileFaces] = {};
    u8 orig_cap_[kTileFaces] = {};
    double theta_[kTileFaces] = {};
    double bh_pow_[kTileFaces][5] = {};
    double w_hat_[kTileFaces][5] = {};
    double log_w_[kTileFaces][5] = {};
    double dp_[kTileFaces + 1][kMaxConcealed + 1] = {};
    double log_dp_[kTileFaces + 1][kMaxConcealed + 1] = {};

    bool build_fast_weights(bool same_th) noexcept {
        for (int t = 0; t < kTileFaces; ++t) {
            bh_pow_[t][0] = 1.0;
            w_hat_[t][0] = 1.0;
            for (int c = 1; c <= 4; ++c) {
                bh_pow_[t][c] = 0.0;
                w_hat_[t][c] = 0.0;
            }
            const u8 cap = orig_cap_[t];
            if (cap == 0U) {
                continue;
            }
            const double bh = same_th ? 1.0 : std::exp(theta_[t] - log_scale_);
            if (!std::isfinite(bh) || bh <= 0.0) {
                return false;
            }
            const u8 a = avail_clamped_[t];
            double p = bh;
            for (u8 c = 1U; c <= cap; ++c) {
                bh_pow_[t][c] = p;
                const double mult = include_copy_mult_ ? hydra3::v8_dfa::detail::kBinom[a][c] : 1.0;
                const double w = p * mult;
                if (!std::isfinite(w) || w <= 0.0) {
                    return false;
                }
                w_hat_[t][c] = w;
                if (c < cap) {
                    p *= bh;
                }
            }
        }
        return true;
    }

    void run_fast_forward() noexcept {
        std::memset(dp_, 0, sizeof(dp_));
        dp_[0][0] = 1.0;
        for (int f = 0; f < kTileFaces; ++f) {
            const int cap = static_cast<int>(orig_cap_[f]);
            for (int t = 0; t <= rc_o_; ++t) {
                const double ft = dp_[f][t];
                if (ft == 0.0) {
                    continue;
                }
                const int rem = rc_o_ - t;
                const int cmax = (cap < rem) ? cap : rem;
                for (int c = 0; c <= cmax; ++c) {
                    dp_[f + 1][t + c] += ft * w_hat_[f][c];
                }
            }
        }
        z_hat_ = dp_[kTileFaces][rc_o_];
    }

    void run_log_forward() noexcept {
        for (int f = 0; f <= kTileFaces; ++f) {
            for (int t = 0; t <= rc_o_; ++t) {
                log_dp_[f][t] = detail::kNegInf;
            }
        }
        log_dp_[0][0] = 0.0;
        for (int f = 0; f < kTileFaces; ++f) {
            const int cap = static_cast<int>(orig_cap_[f]);
            for (int t = 0; t <= rc_o_; ++t) {
                const double lft = log_dp_[f][t];
                if (lft == detail::kNegInf) {
                    continue;
                }
                const int rem = rc_o_ - t;
                const int cmax = (cap < rem) ? cap : rem;
                for (int c = 0; c <= cmax; ++c) {
                    if (log_w_[f][c] > detail::kNegInf) {
                        log_dp_[f + 1][t + c] =
                            detail::logaddexp(log_dp_[f + 1][t + c], lft + log_w_[f][c]);
                    }
                }
            }
        }
    }
};

// Universal 10-symbol (g in {0,1}, c in {0..4}) layered DFA table supporting all 2^34
// genbutsu masks with zero per-query automaton rebuild.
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

using MarkedSuitDfaTable = MarkedLayeredDfaTable<
    kSuitRanks,
    kMarkedSuitStateCap,
    kMarkedSuitFwdCap,
    kMarkedSuitMaxWidth,
    kMarkedSuitEdgeCap,
    kMarkedSuitTermCap>;

using MarkedHonorDfaTable = MarkedLayeredDfaTable<
    kHonorFaces,
    kMarkedHonorStateCap,
    kMarkedHonorFwdCap,
    kMarkedHonorMaxWidth,
    kMarkedHonorEdgeCap,
    kMarkedHonorTermCap>;

class MarkedGenbutsuAutomaton {
public:
    MarkedGenbutsuAutomaton() {
        build_suit_dfa();
        build_honor_dfa();
        build_agg_tables();
    }

    static const MarkedGenbutsuAutomaton& global() {
        static const MarkedGenbutsuAutomaton instance;
        return instance;
    }

    const MarkedSuitDfaTable& suit() const noexcept {
        return suit_;
    }

    const MarkedHonorDfaTable& honor() const noexcept {
        return honor_;
    }

    MarkedSuitDfaCensus suit_census() const noexcept {
        return suit_.census();
    }

    MarkedSuitDfaCensus honor_census() const noexcept {
        return honor_.census();
    }

    u8 fwd_agg(int cmode, u8 agg, u8 scls, u8 ccls) const noexcept {
        return fwd_agg_trans_[cmode][agg][scls][ccls];
    }

    u64 rev_agg_mask(int cmode, u8 next_agg, u8 scls, u8 ccls) const noexcept {
        return rev_agg_mask_[cmode][next_agg][scls][ccls];
    }

    std::size_t used_table_bytes() const noexcept {
        return suit_.used_table_bytes() + honor_.used_table_bytes() + sizeof(fwd_agg_trans_) +
            sizeof(rev_agg_mask_);
    }

    bool accepts_std_or_chii_checked(
        const u8 h34[kTileFaces],
        int rc_o,
        u64 genbutsu_mask,
        bool allow_chiitoi
    ) const noexcept {
        const bool allow_chii = (rc_o == 13) && allow_chiitoi;
        const int cmode = allow_chii ? 1 : 0;
        u8 agg = allow_chii ? 0U : 3U;
        for (int m = 0; m < 3; ++m) {
            const u16 gm =
                static_cast<u16>((genbutsu_mask >> static_cast<unsigned>(m * 9)) & 0x1FFU);
            const u16 tid = suit_.trace_terminal(h34 + m * 9, gm);
            if (tid == kMarkedDeadState) {
                return false;
            }
            const hydra3::v8_dfa::TermInfo ti = suit_.terms[tid];
            agg = fwd_agg_trans_[cmode][agg][ti.std_cls][ti.chii_cls];
            if (agg == kMarkedAggBothDead) {
                return false;
            }
        }
        const u16 hgm = static_cast<u16>((genbutsu_mask >> 27U) & 0x7FU);
        const u16 htid = honor_.trace_terminal(h34 + 27, hgm);
        if (htid == kMarkedDeadState) {
            return false;
        }
        const hydra3::v8_dfa::TermInfo hti = honor_.terms[htid];
        agg = fwd_agg_trans_[cmode][agg][hti.std_cls][hti.chii_cls];
        return agg != kMarkedAggBothDead && detail::is_marked_agg_accepting(agg, allow_chii);
    }

    bool accepts(
        const u8 h34[kTileFaces],
        int rc_o,
        u64 genbutsu_mask,
        bool allow_chiitoi = true,
        bool allow_kokushi = true
    ) const noexcept {
        if (!hydra3::v8_dfa::detail::is_valid_rc_o(rc_o)) {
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
        if (accepts_std_or_chii_checked(h34, rc_o, genbutsu_mask, allow_chiitoi)) {
            return true;
        }
        return (rc_o == 13) && allow_kokushi &&
            detail::accepts_kokushi_genbutsu_checked(h34, genbutsu_mask);
    }

private:
    MarkedSuitDfaTable suit_{};
    MarkedHonorDfaTable honor_{};
    u8 fwd_agg_trans_[2][kMarkedNumLiveAgg][kMarkedNumStdCls][kMarkedNumChiiCls] = {};
    u64 rev_agg_mask_[2][kMarkedNumLiveAgg][kMarkedNumStdCls][kMarkedNumChiiCls] = {};

    void build_suit_dfa() {
        std::vector<u64> states[kSuitRanks + 1];
        std::vector<u8> raw_tot[kSuitRanks + 1];
        std::vector<std::array<i32, 10>> raw_trans[kSuitRanks];
        states[0].push_back(
            detail::pack_marked_suit_key(1U, 0U, 0U, 0U, 0U, 0U, kMChiiAllPairs, 0U)
        );
        raw_tot[0].push_back(0U);

        for (int r = 0; r < kSuitRanks; ++r) {
            const std::size_t n = states[r].size();
            raw_trans[r].resize(n);
            std::unordered_map<u64, i32> nxt_map;
            nxt_map.reserve(n * 4U + 32U);
            for (std::size_t sid = 0U; sid < n; ++sid) {
                const u64 pk = states[r][sid];
                const u16 c0 = static_cast<u16>(pk & 0x1FFULL);
                const u16 cp = static_cast<u16>((pk >> 9U) & 0x1FFULL);
                const u16 w0 = static_cast<u16>((pk >> 18U) & 0x1FFULL);
                const u16 wp = static_cast<u16>((pk >> 27U) & 0x1FFULL);
                const u16 w0f = static_cast<u16>((pk >> 36U) & 0x1FFULL);
                const u16 wpf = static_cast<u16>((pk >> 45U) & 0x1FFULL);
                const u8 ch = static_cast<u8>((pk >> 54U) & 3U);
                const u8 tot = static_cast<u8>((pk >> 56U) & 15U);

                for (int g = 0; g < 2; ++g) {
                    const bool is_forb = (g == 1);
                    for (int c = 0; c <= 4; ++c) {
                        const auto sym = static_cast<std::size_t>(g * 5 + c);
                        if (static_cast<int>(tot) + c > kMaxConcealed) {
                            raw_trans[r][sid][sym] = -1;
                            continue;
                        }
                        u16 nc0 = 0U;
                        u16 ncp = 0U;
                        u16 nw0 = 0U;
                        u16 nwp = 0U;
                        u16 nw0f = 0U;
                        u16 nwpf = 0U;
                        detail::step_marked_suit_std(
                            c0,
                            cp,
                            w0,
                            wp,
                            w0f,
                            wpf,
                            c,
                            is_forb,
                            nc0,
                            ncp,
                            nw0,
                            nwp,
                            nw0f,
                            nwpf
                        );
                        const u8 nch = detail::step_marked_chii(ch, c, is_forb);
                        if (nc0 == 0U && ncp == 0U && nw0 == 0U && nwp == 0U && nw0f == 0U &&
                            nwpf == 0U && nch == kMChiiDead) {
                            raw_trans[r][sid][sym] = -1;
                            continue;
                        }
                        const u8 ntot = static_cast<u8>(tot + c);
                        const u64 nkey =
                            detail::pack_marked_suit_key(nc0, ncp, nw0, nwp, nw0f, nwpf, nch, ntot);
                        const auto [it, ins] =
                            nxt_map.emplace(nkey, static_cast<i32>(states[r + 1].size()));
                        if (ins) {
                            states[r + 1].push_back(nkey);
                            raw_tot[r + 1].push_back(ntot);
                        }
                        raw_trans[r][sid][sym] = it->second;
                    }
                }
            }
        }

        const std::size_t fn = states[kSuitRanks].size();
        std::vector<i32> raw_term_id(fn, -1);
        std::vector<hydra3::v8_dfa::TermInfo> raw_terms;
        std::unordered_map<u32, i32> tmap;
        for (std::size_t sid = 0U; sid < fn; ++sid) {
            const u64 pk = states[kSuitRanks][sid];
            const u16 c0 = static_cast<u16>(pk & 0x1FFULL);
            const u16 cp = static_cast<u16>((pk >> 9U) & 0x1FFULL);
            const u16 w0 = static_cast<u16>((pk >> 18U) & 0x1FFULL);
            const u16 wp = static_cast<u16>((pk >> 27U) & 0x1FFULL);
            const u16 w0f = static_cast<u16>((pk >> 36U) & 0x1FFULL);
            const u16 wpf = static_cast<u16>((pk >> 45U) & 0x1FFULL);
            const u8 ch = static_cast<u8>((pk >> 54U) & 3U);
            const u8 tot = static_cast<u8>((pk >> 56U) & 15U);
            raw_term_id[sid] = detail::intern_marked_terminal(
                detail::classify_marked_suit_std(c0, cp, w0, wp, w0f, wpf, tot),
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
        std::vector<std::array<i32, 10>> raw_trans[kHonorFaces];
        states[0].push_back(0U);
        raw_tot[0].push_back(0U);

        for (int j = 0; j < kHonorFaces; ++j) {
            const std::size_t n = states[j].size();
            raw_trans[j].resize(n);
            std::unordered_map<u16, i32> nxt_map;
            nxt_map.reserve(n * 4U + 16U);
            for (std::size_t sid = 0U; sid < n; ++sid) {
                const u16 pk = states[j][sid];
                const u8 sh = static_cast<u8>(pk & 7U);
                const u8 ch = static_cast<u8>((pk >> 3U) & 3U);
                const u8 tot = static_cast<u8>((pk >> 5U) & 15U);
                for (int g = 0; g < 2; ++g) {
                    const bool is_forb = (g == 1);
                    for (int c = 0; c <= 4; ++c) {
                        const auto sym = static_cast<std::size_t>(g * 5 + c);
                        if (static_cast<int>(tot) + c > kMaxConcealed) {
                            raw_trans[j][sid][sym] = -1;
                            continue;
                        }
                        const u8 nsh = detail::step_marked_hon_std(sh, c, is_forb);
                        const u8 nch = detail::step_marked_chii(ch, c, is_forb);
                        if (nsh == 5U && nch == kMChiiDead) {
                            raw_trans[j][sid][sym] = -1;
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
                        raw_trans[j][sid][sym] = it->second;
                    }
                }
            }
        }

        const std::size_t fn = states[kHonorFaces].size();
        std::vector<i32> raw_term_id(fn, -1);
        std::vector<hydra3::v8_dfa::TermInfo> raw_terms;
        std::unordered_map<u32, i32> tmap;
        for (std::size_t sid = 0U; sid < fn; ++sid) {
            const u16 pk = states[kHonorFaces][sid];
            const u8 sh = static_cast<u8>(pk & 7U);
            const u8 ch = static_cast<u8>((pk >> 3U) & 3U);
            const u8 tot = static_cast<u8>((pk >> 5U) & 15U);
            raw_term_id[sid] = detail::intern_marked_terminal(
                detail::classify_marked_hon_std(sh),
                ch,
                tot,
                tmap,
                raw_terms
            );
        }
        honor_.build_from_raw(raw_trans, raw_tot, raw_term_id, raw_terms);
    }

    void build_agg_tables() noexcept {
        std::memset(rev_agg_mask_, 0, sizeof(rev_agg_mask_));
        for (int cmode = 0; cmode < 2; ++cmode) {
            const bool allow_chii = (cmode == 1);
            for (u8 agg = 0U; agg < kMarkedNumLiveAgg; ++agg) {
                for (u8 sc = 0U; sc < kMarkedNumStdCls; ++sc) {
                    for (u8 cc = 0U; cc < kMarkedNumChiiCls; ++cc) {
                        const u8 nagg = detail::merge_marked_agg(agg, sc, cc, allow_chii);
                        fwd_agg_trans_[cmode][agg][sc][cc] = nagg;
                        if (nagg < kMarkedNumLiveAgg && (allow_chii || (agg % 4U) == 3U)) {
                            rev_agg_mask_[cmode][nagg][sc][cc] |=
                                (1ULL << static_cast<unsigned>(agg));
                        }
                    }
                }
            }
        }
    }
};

// Measures the exact minimized 5-symbol (c in 0..4) marked suit DFA state count & LUT size
// specialized to a single fixed 9-bit suit genbutsu mask (Report #4 section 4 census).
inline MarkedSuitDfaCensus measure_fixed_mask_marked_suit_dfa(u16 suit_g_mask) {
    std::vector<u64> states[kSuitRanks + 1];
    std::vector<u8> raw_tot[kSuitRanks + 1];
    std::vector<std::array<i32, 5>> raw_trans[kSuitRanks];
    states[0].push_back(detail::pack_marked_suit_key(1U, 0U, 0U, 0U, 0U, 0U, kMChiiAllPairs, 0U));
    raw_tot[0].push_back(0U);

    for (int r = 0; r < kSuitRanks; ++r) {
        const bool is_forb = ((suit_g_mask >> static_cast<unsigned>(r)) & 1U) != 0U;
        const std::size_t n = states[r].size();
        raw_trans[r].resize(n);
        std::unordered_map<u64, i32> nxt_map;
        nxt_map.reserve(n * 4U + 16U);
        for (std::size_t sid = 0U; sid < n; ++sid) {
            const u64 pk = states[r][sid];
            const u16 c0 = static_cast<u16>(pk & 0x1FFULL);
            const u16 cp = static_cast<u16>((pk >> 9U) & 0x1FFULL);
            const u16 w0 = static_cast<u16>((pk >> 18U) & 0x1FFULL);
            const u16 wp = static_cast<u16>((pk >> 27U) & 0x1FFULL);
            const u16 w0f = static_cast<u16>((pk >> 36U) & 0x1FFULL);
            const u16 wpf = static_cast<u16>((pk >> 45U) & 0x1FFULL);
            const u8 ch = static_cast<u8>((pk >> 54U) & 3U);
            const u8 tot = static_cast<u8>((pk >> 56U) & 15U);

            for (int c = 0; c <= 4; ++c) {
                if (static_cast<int>(tot) + c > kMaxConcealed) {
                    raw_trans[r][sid][static_cast<std::size_t>(c)] = -1;
                    continue;
                }
                u16 nc0 = 0U;
                u16 ncp = 0U;
                u16 nw0 = 0U;
                u16 nwp = 0U;
                u16 nw0f = 0U;
                u16 nwpf = 0U;
                detail::step_marked_suit_std(
                    c0,
                    cp,
                    w0,
                    wp,
                    w0f,
                    wpf,
                    c,
                    is_forb,
                    nc0,
                    ncp,
                    nw0,
                    nwp,
                    nw0f,
                    nwpf
                );
                const u8 nch = detail::step_marked_chii(ch, c, is_forb);
                if (nc0 == 0U && ncp == 0U && nw0 == 0U && nwp == 0U && nw0f == 0U && nwpf == 0U &&
                    nch == kMChiiDead) {
                    raw_trans[r][sid][static_cast<std::size_t>(c)] = -1;
                    continue;
                }
                const u8 ntot = static_cast<u8>(tot + c);
                const u64 nkey =
                    detail::pack_marked_suit_key(nc0, ncp, nw0, nwp, nw0f, nwpf, nch, ntot);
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

    u32 raw_total = 0U;
    for (int r = 0; r <= kSuitRanks; ++r) {
        raw_total += static_cast<u32>(states[r].size());
    }

    const std::size_t fn = states[kSuitRanks].size();
    std::vector<i32> raw_term_id(fn, -1);
    std::vector<hydra3::v8_dfa::TermInfo> raw_terms;
    std::unordered_map<u32, i32> tmap;
    for (std::size_t sid = 0U; sid < fn; ++sid) {
        const u64 pk = states[kSuitRanks][sid];
        const u16 c0 = static_cast<u16>(pk & 0x1FFULL);
        const u16 cp = static_cast<u16>((pk >> 9U) & 0x1FFULL);
        const u16 w0 = static_cast<u16>((pk >> 18U) & 0x1FFULL);
        const u16 wp = static_cast<u16>((pk >> 27U) & 0x1FFULL);
        const u16 w0f = static_cast<u16>((pk >> 36U) & 0x1FFULL);
        const u16 wpf = static_cast<u16>((pk >> 45U) & 0x1FFULL);
        const u8 ch = static_cast<u8>((pk >> 54U) & 3U);
        const u8 tot = static_cast<u8>((pk >> 56U) & 15U);
        raw_term_id[sid] = detail::intern_marked_terminal(
            detail::classify_marked_suit_std(c0, cp, w0, wp, w0f, wpf, tot),
            ch,
            tot,
            tmap,
            raw_terms
        );
    }

    std::vector<i32> min_id[kSuitRanks + 1];
    min_id[kSuitRanks] = raw_term_id;
    u32 layer_sizes[kSuitRanks + 1] = {};
    layer_sizes[kSuitRanks] = static_cast<u32>(raw_terms.size());
    u32 max_w = layer_sizes[kSuitRanks];
    u32 total_edges = 0U;

    for (int r = kSuitRanks - 1; r >= 0; --r) {
        const std::size_t raw_n = raw_trans[r].size();
        min_id[r].assign(raw_n, -1);
        std::unordered_map<detail::Sig5U16, u16, detail::Sig5U16Hash> sig_map;
        sig_map.reserve(raw_n * 2U + 16U);
        for (std::size_t sid = 0U; sid < raw_n; ++sid) {
            detail::Sig5U16 sig;
            sig.row.fill(kMarkedDeadState);
            u32 live_e = 0U;
            for (int c = 0; c <= 4; ++c) {
                const i32 rn = raw_trans[r][sid][static_cast<std::size_t>(c)];
                if (rn >= 0) {
                    const i32 mn = min_id[r + 1][static_cast<std::size_t>(rn)];
                    if (mn >= 0) {
                        sig.row[static_cast<std::size_t>(c)] = static_cast<u16>(mn);
                        ++live_e;
                    }
                }
            }
            if (live_e == 0U) {
                continue;
            }
            const auto [it, ins] = sig_map.emplace(sig, static_cast<u16>(sig_map.size()));
            if (ins) {
                total_edges += live_e;
            }
            min_id[r][sid] = static_cast<i32>(it->second);
        }
        layer_sizes[r] = static_cast<u32>(sig_map.size());
        if (layer_sizes[r] > max_w) {
            max_w = layer_sizes[r];
        }
    }

    u32 min_states = 0U;
    for (int r = 0; r <= kSuitRanks; ++r) {
        min_states += layer_sizes[r];
    }
    const u32 fwd_states = min_states - layer_sizes[kSuitRanks];
    const u32 num_terms = layer_sizes[kSuitRanks];
    const std::size_t fwd_elem_bytes = (max_w < 255U) ? sizeof(u8) : sizeof(u16);
    const std::size_t roff_cnt = static_cast<std::size_t>(min_states - layer_sizes[0]) +
        static_cast<std::size_t>(kSuitRanks);
    const std::size_t lut_bytes = static_cast<std::size_t>(fwd_states) * 5U * fwd_elem_bytes +
        static_cast<std::size_t>(min_states) * sizeof(u8) + roff_cnt * sizeof(u16) +
        static_cast<std::size_t>(total_edges) * sizeof(u16) +
        static_cast<std::size_t>(num_terms) * sizeof(hydra3::v8_dfa::TermInfo);

    return MarkedSuitDfaCensus{
        raw_total,
        min_states,
        fwd_states,
        max_w,
        total_edges,
        num_terms,
        lut_bytes,
    };
}

// Dense L1d-compact root forward DP cache for MarkedGenbutsuWorkspace.
// All 4 groups (3 suits + 1 honor) are packed contiguously into `f_buf` using per-group
// `grp_off[0..4]` and per-layer `layer_off[g][0..n_layers+1]` sized strictly to each group's
// active table (`fast_dfa_` when `group_uses_fast[g]`, else marked table) and active tile bound
// `[0 .. layer_tot_end[r][rc_o])` while preserving exact intra-layer DFA state IDs.
// For 3 fast suits + 1 fast honor at rc_o=13, active DP storage is 3,454 doubles (26.98 KiB),
// 5.18x smaller than fixed 3 * kMarkedSuitStateCap + kMarkedHonorStateCap (139.75 KiB).
struct MarkedRootDpCache {
    bool valid = false;
    int rc_o = 0;
    bool include_copy_mult = true;
    bool same_lb = false;
    u64 genbutsu_mask = 0ULL;
    double log_scale = 0.0;
    double min_lb = detail::kPosInf;
    bool group_uses_fast[4] = {};
    u32 grp_off[5] = {};
    u16 layer_off[4][kSuitRanks + 2] = {};
    std::array<double, kTileFaces> theta{};
    u8 root_avail[kTileFaces] = {};
    u8 root_orig_cap[kTileFaces] = {};
    u8 root_eff_cap[kTileFaces] = {};
    double root_exact_lbh[kTileFaces] = {};
    double root_bh_pow[kTileFaces][5] = {};
    double root_b_pow[kTileFaces][5] = {};
    double root_log_b_pow[kTileFaces][5] = {};
    std::vector<double> f_buf;

    const double* grp_f_ptr(int g) const noexcept {
        return f_buf.data() + grp_off[g];
    }

    double* grp_f_ptr(int g) noexcept {
        return f_buf.data() + grp_off[g];
    }

    const u16* grp_layer_off(int g) const noexcept {
        return layer_off[g];
    }

    const double* suit_f_ptr(int m) const noexcept {
        return grp_f_ptr(m);
    }

    double* suit_f_ptr(int m) noexcept {
        return grp_f_ptr(m);
    }

    const double* hon_f_ptr() const noexcept {
        return grp_f_ptr(3);
    }

    std::size_t active_f_doubles() const noexcept {
        return static_cast<std::size_t>(grp_off[4]);
    }
};

// Reusable exact forward-backward workspace for MarkedGenbutsuAutomaton with per-group
// L1-resident UnifiedTenpaiAutomaton selection (whenever group_g_mask == 0), root-level
// prefix/full-suit DP memoization, tropical (max, +) fallback, exact copy-multiplicity
// support, exact sampling, eval_log_q, and exact marginals.
class MarkedGenbutsuWorkspace {
public:
    bool prepare(
        const MarkedGenbutsuAutomaton& dfa,
        int rc_o,
        const u8 avail34[kTileFaces],
        const std::array<double, kTileFaces>& theta,
        u64 genbutsu_mask,
        bool allow_chiitoi = true,
        bool allow_kokushi = true,
        bool include_copy_multiplicity = true,
        const UnifiedTenpaiDfa* fast_dfa = &UnifiedTenpaiDfa::global()
    ) {
        dfa_ = nullptr;
        fast_dfa_ = fast_dfa;
        root_cache_ = nullptr;
        prepared_ = false;
        used_tropical_ = false;
        rc_o_ = 0;
        allow_chii_ = false;
        allow_koku_ = false;
        include_copy_mult_ = include_copy_multiplicity;
        same_lb_ = false;
        genbutsu_mask_ = genbutsu_mask;
        min_lb_ = detail::kPosInf;
        log_scale_ = 0.0;
        z_std_chii_hat_ = 0.0;
        z_koku_hat_ = 0.0;
        z_total_hat_ = 0.0;
        log_z_total_hat_ = detail::kNegInf;
        for (int g = 0; g < 4; ++g) {
            group_uses_fast_[g] = false;
            grp_prefix_len_[g] = 0;
        }

        if (avail34 == nullptr || !hydra3::v8_dfa::detail::is_valid_rc_o(rc_o)) {
            return false;
        }
        if (!detail::is_valid_theta_array(theta)) {
            return false;
        }
        theta_ = theta;
        rc_o_ = rc_o;
        allow_chii_ = (rc_o == 13) && allow_chiitoi;
        allow_koku_ = (rc_o == 13) && allow_kokushi;

        if (fast_dfa_ != nullptr) {
            for (int m = 0; m < 3; ++m) {
                const u16 gm =
                    static_cast<u16>((genbutsu_mask_ >> static_cast<unsigned>(m * 9)) & 0x1FFU);
                group_uses_fast_[m] = (gm == 0U);
            }
            const u16 hgm = static_cast<u16>((genbutsu_mask_ >> 27U) & 0x7FU);
            group_uses_fast_[3] = (hgm == 0U);
        }

        configure_full_compact_layout(dfa);

        double lb[kTileFaces];
        double min_lb = detail::kPosInf;
        double max_lb = detail::kNegInf;
        int usable_tiles = 0;
        for (int t = 0; t < kTileFaces; ++t) {
            const u8 cap = (avail34[t] > 4U) ? 4U : avail34[t];
            avail_clamped_[t] = cap;
            const double th = theta[static_cast<std::size_t>(t)];
            if (cap > 0U && std::isfinite(th)) {
                orig_cap_[t] = cap;
                lb[t] = th;
                min_lb = (th < min_lb) ? th : min_lb;
                max_lb = (th > max_lb) ? th : max_lb;
                usable_tiles += static_cast<int>(cap);
            } else {
                orig_cap_[t] = 0U;
                lb[t] = detail::kNegInf;
            }
        }
        if (usable_tiles < rc_o_ || !std::isfinite(max_lb)) {
            return false;
        }

        min_lb_ = min_lb;
        same_lb_ = (min_lb == max_lb);
        if (same_lb_) {
            log_scale_ = max_lb;
        } else {
            const double half_span = 0.5 * (max_lb - min_lb);
            log_scale_ = max_lb - ((half_span < 48.0) ? half_span : 48.0);
        }

        bool weights_ok = build_scaled_weights(orig_cap_, lb, same_lb_);
        if (weights_ok) {
            run_forward_all(dfa);
        }

        const bool provably_empty =
            weights_ok && (z_total_hat_ == 0.0) && (same_lb_ || (min_lb - log_scale_ >= -20.0));
        const bool needs_tropical = !provably_empty &&
            (!weights_ok || !std::isfinite(z_total_hat_) || z_total_hat_ < 1.0e-100 ||
             z_total_hat_ > 1.0e+100);
        if (needs_tropical) {
            used_tropical_ = true;
            u8 usable_cap[kTileFaces] = {};
            double max_valid_log_w = detail::kNegInf;
            if (!run_tropical_max_dp(dfa, orig_cap_, lb, usable_cap, max_valid_log_w)) {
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
            const double lzh = std::log(z_total_hat_);
            if (std::isfinite(lzh + static_cast<double>(rc_o_) * log_scale_)) {
                log_z_total_hat_ = lzh;
                dfa_ = &dfa;
                prepared_ = true;
                return true;
            }
        }
        z_std_chii_hat_ = 0.0;
        z_koku_hat_ = 0.0;
        z_total_hat_ = 0.0;
        return false;
    }

    void capture_root_cache(MarkedRootDpCache& cache) const {
        cache.valid = false;
        if (!prepared_ || used_tropical_ || dfa_ == nullptr || root_cache_ != nullptr) {
            return;
        }
        const std::size_t need = static_cast<std::size_t>(grp_off_[4]);
        if (cache.f_buf.size() < need) {
            cache.f_buf.resize(need, 0.0);
        }
        cache.rc_o = rc_o_;
        cache.include_copy_mult = include_copy_mult_;
        cache.same_lb = same_lb_;
        cache.genbutsu_mask = genbutsu_mask_;
        cache.log_scale = log_scale_;
        cache.min_lb = min_lb_;
        for (int g = 0; g < 4; ++g) {
            cache.group_uses_fast[g] = group_uses_fast_[g];
        }
        std::memcpy(cache.grp_off, grp_off_, sizeof(cache.grp_off));
        std::memcpy(cache.layer_off, local_layer_off_, sizeof(cache.layer_off));
        cache.theta = theta_;
        std::memcpy(cache.root_avail, avail_clamped_, sizeof(cache.root_avail));
        std::memcpy(cache.root_orig_cap, orig_cap_, sizeof(cache.root_orig_cap));
        std::memcpy(cache.root_eff_cap, eff_cap_, sizeof(cache.root_eff_cap));
        std::memcpy(cache.root_exact_lbh, exact_lbh_, sizeof(cache.root_exact_lbh));
        std::memcpy(cache.root_bh_pow, bh_pow_, sizeof(cache.root_bh_pow));
        std::memcpy(cache.root_b_pow, b_pow_, sizeof(cache.root_b_pow));
        std::memcpy(cache.root_log_b_pow, log_b_pow_, sizeof(cache.root_log_b_pow));
        if (need > 0U) {
            std::memcpy(cache.f_buf.data(), f_buf_.data(), need * sizeof(double));
        }
        cache.valid = true;
    }

    bool prepare_from_root_cache(
        const MarkedGenbutsuAutomaton& dfa,
        const UnifiedTenpaiDfa& fast_dfa,
        int rc_o,
        const u8 avail34[kTileFaces],
        const std::array<double, kTileFaces>& theta,
        u64 genbutsu_mask,
        bool allow_chiitoi,
        bool allow_kokushi,
        bool include_copy_multiplicity,
        const MarkedRootDpCache& cache
    ) {
        if (!cache.valid || avail34 == nullptr || cache.rc_o != rc_o ||
            cache.genbutsu_mask != genbutsu_mask ||
            cache.include_copy_mult != include_copy_multiplicity ||
            std::memcmp(theta.data(), cache.theta.data(), sizeof(double) * kTileFaces) != 0) {
            return prepare(
                dfa,
                rc_o,
                avail34,
                theta,
                genbutsu_mask,
                allow_chiitoi,
                allow_kokushi,
                include_copy_multiplicity,
                &fast_dfa
            );
        }

        int usable_tiles = 0;
        for (int t = 0; t < kTileFaces; ++t) {
            const u8 a = (avail34[t] > 4U) ? 4U : avail34[t];
            if (a > cache.root_avail[t]) {
                return prepare(
                    dfa,
                    rc_o,
                    avail34,
                    theta,
                    genbutsu_mask,
                    allow_chiitoi,
                    allow_kokushi,
                    include_copy_multiplicity,
                    &fast_dfa
                );
            }
            avail_clamped_[t] = a;
            if (a > 0U && cache.root_orig_cap[t] > 0U) {
                orig_cap_[t] = a;
                usable_tiles += static_cast<int>(a);
            } else {
                orig_cap_[t] = 0U;
            }
        }
        if (usable_tiles < rc_o) {
            dfa_ = nullptr;
            root_cache_ = nullptr;
            prepared_ = false;
            z_std_chii_hat_ = 0.0;
            z_koku_hat_ = 0.0;
            z_total_hat_ = 0.0;
            return false;
        }

        dfa_ = nullptr;
        fast_dfa_ = &fast_dfa;
        root_cache_ = &cache;
        theta_ = theta;
        prepared_ = false;
        used_tropical_ = false;
        rc_o_ = rc_o;
        allow_chii_ = (rc_o == 13) && allow_chiitoi;
        allow_koku_ = (rc_o == 13) && allow_kokushi;
        include_copy_mult_ = include_copy_multiplicity;
        same_lb_ = cache.same_lb;
        genbutsu_mask_ = genbutsu_mask;
        min_lb_ = cache.min_lb;
        log_scale_ = cache.log_scale;
        z_std_chii_hat_ = 0.0;
        z_koku_hat_ = 0.0;
        z_total_hat_ = 0.0;
        log_z_total_hat_ = detail::kNegInf;
        for (int g = 0; g < 4; ++g) {
            group_uses_fast_[g] = cache.group_uses_fast[g];
            grp_prefix_len_[g] = 0;
        }

        const double dbl_min = std::numeric_limits<double>::min();
        bool weights_ok = true;
        for (int g = 0; g < 4; ++g) {
            const int f_off = (g < 3) ? (g * 9) : 27;
            const int n_faces = (g < 3) ? kSuitRanks : kHonorFaces;
            int prefix = 0;
            bool prefix_open = true;
            for (int r = 0; r < n_faces; ++r) {
                const int t = f_off + r;
                const u8 a = avail_clamped_[t];
                const u8 ra = cache.root_avail[t];
                const u8 rcap = cache.root_eff_cap[t];
                if (a == ra || rcap == 0U) {
                    eff_cap_[t] = rcap;
                    std::memcpy(b_pow_[t], cache.root_b_pow[t], sizeof(double) * 5U);
                    std::memcpy(log_b_pow_[t], cache.root_log_b_pow[t], sizeof(double) * 5U);
                    if (prefix_open) {
                        ++prefix;
                    }
                } else {
                    prefix_open = false;
                    b_pow_[t][0] = 1.0;
                    log_b_pow_[t][0] = 0.0;
                    for (int c = 1; c <= 4; ++c) {
                        b_pow_[t][c] = 0.0;
                        log_b_pow_[t][c] = detail::kNegInf;
                    }
                    if (a == 0U) {
                        eff_cap_[t] = 0U;
                        continue;
                    }
                    const u8 cap = (a < rcap) ? a : rcap;
                    u8 max_pos_c = 0U;
                    for (u8 c = 1U; c <= cap; ++c) {
                        const double mult =
                            include_copy_mult_ ? hydra3::v8_dfa::detail::kBinom[a][c] : 1.0;
                        const double w = cache.root_bh_pow[t][c] * mult;
                        if (!std::isfinite(w)) {
                            weights_ok = false;
                            break;
                        }
                        if (w > 0.0) {
                            b_pow_[t][c] = w;
                            if (w >= dbl_min) {
                                log_b_pow_[t][c] =
                                    static_cast<double>(c) * cache.root_exact_lbh[t] +
                                    (include_copy_mult_ ? hydra3::v8_dfa::detail::kLogBinom[a][c]
                                                        : 0.0);
                            } else {
                                log_b_pow_[t][c] = std::log(w);
                            }
                            max_pos_c = c;
                        } else {
                            break;
                        }
                    }
                    eff_cap_[t] = max_pos_c;
                    if (!weights_ok) {
                        break;
                    }
                }
            }
            if (!weights_ok) {
                break;
            }
            grp_prefix_len_[g] = prefix;
        }

        if (weights_ok) {
            configure_suffix_compact_layout(cache);
            run_forward_all_cached(dfa, cache);
        }

        const bool provably_empty =
            weights_ok && (z_total_hat_ == 0.0) && (same_lb_ || (min_lb_ - log_scale_ >= -20.0));
        const bool needs_tropical = !provably_empty &&
            (!weights_ok || !std::isfinite(z_total_hat_) || z_total_hat_ < 1.0e-100 ||
             z_total_hat_ > 1.0e+100);
        if (needs_tropical) {
            return prepare(
                dfa,
                rc_o,
                avail34,
                theta,
                genbutsu_mask,
                allow_chiitoi,
                allow_kokushi,
                include_copy_multiplicity,
                &fast_dfa
            );
        }

        if (z_total_hat_ > 0.0 && std::isfinite(z_total_hat_)) {
            const double lzh = std::log(z_total_hat_);
            if (std::isfinite(lzh + static_cast<double>(rc_o_) * log_scale_)) {
                log_z_total_hat_ = lzh;
                dfa_ = &dfa;
                prepared_ = true;
                return true;
            }
        }
        root_cache_ = nullptr;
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

    bool sample(
        const MarkedGenbutsuAutomaton& dfa,
        u64& rng,
        u8 out_h34[kTileFaces],
        double* out_log_q_fb = nullptr
    ) const noexcept {
        if (!prepared_ || z_total_hat_ <= 0.0 || out_h34 == nullptr) {
            return false;
        }
        double log_q = 0.0;
        double* const lq_ptr = (out_log_q_fb != nullptr) ? &log_q : nullptr;
        if (z_koku_hat_ > 0.0) {
            const double u_branch = hydra3::v8_dfa::detail::uniform_unit(rng) * z_total_hat_;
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
            const double* const root_f =
                (root_cache_ != nullptr) ? root_cache_->grp_f_ptr(m) : nullptr;
            const u16* const root_lo =
                (root_cache_ != nullptr) ? root_cache_->grp_layer_off(m) : nullptr;
            if (group_uses_fast_[m]) {
                detail::fast_table_reverse_sample_split(
                    fast_dfa_->suit(),
                    eff_cap_ + m * 9,
                    b_pow_ + m * 9,
                    root_f,
                    root_lo,
                    grp_prefix_len_[m],
                    grp_f_ptr(m),
                    local_layer_off_[m],
                    chosen_q[m],
                    rng,
                    out_h34 + m * 9,
                    lq_ptr
                );
            } else {
                const u16 gm =
                    static_cast<u16>((genbutsu_mask_ >> static_cast<unsigned>(m * 9)) & 0x1FFU);
                dfa.suit().reverse_sample_split(
                    eff_cap_ + m * 9,
                    b_pow_ + m * 9,
                    root_f,
                    root_lo,
                    grp_prefix_len_[m],
                    grp_f_ptr(m),
                    local_layer_off_[m],
                    gm,
                    chosen_q[m],
                    rng,
                    out_h34 + m * 9,
                    lq_ptr
                );
            }
        }
        const double* const root_hf =
            (root_cache_ != nullptr) ? root_cache_->grp_f_ptr(3) : nullptr;
        const u16* const root_hlo =
            (root_cache_ != nullptr) ? root_cache_->grp_layer_off(3) : nullptr;
        if (group_uses_fast_[3]) {
            detail::fast_table_reverse_sample_split(
                fast_dfa_->honor(),
                eff_cap_ + 27,
                b_pow_ + 27,
                root_hf,
                root_hlo,
                grp_prefix_len_[3],
                grp_f_ptr(3),
                local_layer_off_[3],
                chosen_q[3],
                rng,
                out_h34 + 27,
                lq_ptr
            );
        } else {
            const u16 hgm = static_cast<u16>((genbutsu_mask_ >> 27U) & 0x7FU);
            dfa.honor().reverse_sample_split(
                eff_cap_ + 27,
                b_pow_ + 27,
                root_hf,
                root_hlo,
                grp_prefix_len_[3],
                grp_f_ptr(3),
                local_layer_off_[3],
                hgm,
                chosen_q[3],
                rng,
                out_h34 + 27,
                lq_ptr
            );
        }
        if (out_log_q_fb != nullptr) {
            *out_log_q_fb = log_q;
        }
        return true;
    }

    double eval_log_q(const MarkedGenbutsuAutomaton& dfa, const u8 h34[kTileFaces]) const noexcept {
        if (!prepared_ || z_total_hat_ <= 0.0 || h34 == nullptr) {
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
        const bool ok = dfa.accepts_std_or_chii_checked(h34, rc_o_, genbutsu_mask_, allow_chii_) ||
            (allow_koku_ && detail::accepts_kokushi_genbutsu_checked(h34, genbutsu_mask_));
        return ok ? (log_w_hat - log_z_total_hat_) : detail::kNegInf;
    }

    bool compute_face_marginals(
        const MarkedGenbutsuAutomaton& dfa,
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
            double b_grp[5][kMarkedNumLiveAgg][kMaxConcealed + 1] = {};
            for (u8 agg = 0U; agg < kMarkedNumLiveAgg; ++agg) {
                if (detail::is_marked_agg_accepting(agg, allow_chii_) &&
                    group_dp_[4][agg][rc_o_] > 0.0) {
                    b_grp[4][agg][rc_o_] = inv_z;
                }
            }

            const int cmode = allow_chii_ ? 1 : 0;
            double b_term[4][kMarkedSuitTermCap] = {};
            for (int g = 3; g >= 0; --g) {
                const bool is_fast = group_uses_fast_[g];
                const double* const z_g = grp_term_ptr(g);
                const hydra3::v8_dfa::TermInfo* const terms = group_terms(dfa, g);
                const u16 q_end = group_term_end(dfa, g, rc_o_);

                u8 active_q[kMarkedSuitTermCap] = {};
                u8 active_scls[kMarkedSuitTermCap] = {};
                u8 active_ccls[kMarkedSuitTermCap] = {};
                u8 active_tot[kMarkedSuitTermCap] = {};
                u16 n_active = 0U;
                for (u16 q = 0U; q < q_end; ++q) {
                    if (z_g[q] > 0.0) {
                        const hydra3::v8_dfa::TermInfo ti = terms[q];
                        active_q[n_active] = static_cast<u8>(q);
                        active_scls[n_active] =
                            is_fast ? detail::kFastToMarkedStdCls[ti.std_cls] : ti.std_cls;
                        active_ccls[n_active] =
                            is_fast ? detail::kFastToMarkedChiiCls[ti.chii_cls] : ti.chii_cls;
                        active_tot[n_active] = ti.tot;
                        ++n_active;
                    }
                }
                for (u8 cur_agg = 0U; cur_agg < kMarkedNumLiveAgg; ++cur_agg) {
                    if (!allow_chii_ && (cur_agg % 4U) != 3U) {
                        continue;
                    }
                    for (int cur_t = 0; cur_t <= rc_o_; ++cur_t) {
                        const double bg_next = b_grp[g + 1][cur_agg][cur_t];
                        if (bg_next == 0.0) {
                            continue;
                        }
                        for (u16 ai = 0U; ai < n_active; ++ai) {
                            const int prev_t = cur_t - static_cast<int>(active_tot[ai]);
                            if (prev_t < 0) {
                                break;
                            }
                            u64 mask =
                                dfa.rev_agg_mask(cmode, cur_agg, active_scls[ai], active_ccls[ai]);
                            if (mask == 0ULL) {
                                continue;
                            }
                            const u8 q = active_q[ai];
                            const double zq_bg = z_g[q] * bg_next;
                            double sum_f = 0.0;
                            while (mask != 0ULL) {
                                const unsigned pa = static_cast<unsigned>(std::countr_zero(mask));
                                mask &= (mask - 1ULL);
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
                const double* const root_f =
                    (root_cache_ != nullptr) ? root_cache_->grp_f_ptr(m) : nullptr;
                const u16* const root_lo =
                    (root_cache_ != nullptr) ? root_cache_->grp_layer_off(m) : nullptr;
                if (group_uses_fast_[m]) {
                    detail::fast_table_backward_marginals_split(
                        fast_dfa_->suit(),
                        eff_cap_ + m * 9,
                        b_pow_ + m * 9,
                        root_f,
                        root_lo,
                        grp_prefix_len_[m],
                        grp_f_ptr(m),
                        local_layer_off_[m],
                        b_term[m],
                        rc_o_,
                        out_e_cnt + m * 9
                    );
                } else {
                    const u16 gm =
                        static_cast<u16>((genbutsu_mask_ >> static_cast<unsigned>(m * 9)) & 0x1FFU);
                    dfa.suit().backward_marginals_split(
                        eff_cap_ + m * 9,
                        b_pow_ + m * 9,
                        root_f,
                        root_lo,
                        grp_prefix_len_[m],
                        grp_f_ptr(m),
                        local_layer_off_[m],
                        b_term[m],
                        gm,
                        rc_o_,
                        out_e_cnt + m * 9
                    );
                }
            }
            const double* const root_hf =
                (root_cache_ != nullptr) ? root_cache_->grp_f_ptr(3) : nullptr;
            const u16* const root_hlo =
                (root_cache_ != nullptr) ? root_cache_->grp_layer_off(3) : nullptr;
            if (group_uses_fast_[3]) {
                detail::fast_table_backward_marginals_split(
                    fast_dfa_->honor(),
                    eff_cap_ + 27,
                    b_pow_ + 27,
                    root_hf,
                    root_hlo,
                    grp_prefix_len_[3],
                    grp_f_ptr(3),
                    local_layer_off_[3],
                    b_term[3],
                    rc_o_,
                    out_e_cnt + 27
                );
            } else {
                const u16 hgm = static_cast<u16>((genbutsu_mask_ >> 27U) & 0x7FU);
                dfa.honor().backward_marginals_split(
                    eff_cap_ + 27,
                    b_pow_ + 27,
                    root_hf,
                    root_hlo,
                    grp_prefix_len_[3],
                    grp_f_ptr(3),
                    local_layer_off_[3],
                    b_term[3],
                    hgm,
                    rc_o_,
                    out_e_cnt + 27
                );
            }
        }

        if (allow_koku_ && z_koku_hat_ > 0.0) {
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
                out_e_cnt[hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)]] += koku_e[i];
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
    const MarkedGenbutsuAutomaton* dfa_ = nullptr;
    const UnifiedTenpaiDfa* fast_dfa_ = nullptr;
    const MarkedRootDpCache* root_cache_ = nullptr;
    bool prepared_ = false;
    bool used_tropical_ = false;
    int rc_o_ = 0;
    bool allow_chii_ = false;
    bool allow_koku_ = false;
    bool include_copy_mult_ = true;
    bool same_lb_ = false;
    u64 genbutsu_mask_ = 0ULL;
    double min_lb_ = detail::kPosInf;
    double log_scale_ = 0.0;
    double z_std_chii_hat_ = 0.0;
    double z_koku_hat_ = 0.0;
    double z_total_hat_ = 0.0;
    double log_z_total_hat_ = detail::kNegInf;
    bool group_uses_fast_[4] = {};
    int grp_prefix_len_[4] = {};

    u8 avail_clamped_[kTileFaces] = {};
    u8 orig_cap_[kTileFaces] = {};
    u8 eff_cap_[kTileFaces] = {};
    std::array<double, kTileFaces> theta_{};
    double exact_lbh_[kTileFaces] = {};
    double bh_pow_[kTileFaces][5] = {};
    double b_pow_[kTileFaces][5] = {};
    double log_b_pow_[kTileFaces][5] = {};

    std::vector<double> f_buf_;
    u32 grp_off_[5] = {};
    u16 local_layer_off_[4][kSuitRanks + 2] = {};
    double group_dp_[5][kMarkedNumLiveAgg][kMaxConcealed + 1] = {};
    double koku_w_[kKokushiShapes] = {};

    double* grp_f_ptr(int g) noexcept {
        return f_buf_.data() + grp_off_[g];
    }

    const double* grp_f_ptr(int g) const noexcept {
        return f_buf_.data() + grp_off_[g];
    }

    const double* grp_term_ptr(int g) const noexcept {
        const int n_layers = (g < 3) ? kSuitRanks : kHonorFaces;
        if (root_cache_ != nullptr && grp_prefix_len_[g] >= n_layers) {
            return root_cache_->grp_f_ptr(g) + root_cache_->grp_layer_off(g)[n_layers];
        }
        return grp_f_ptr(g) + local_layer_off_[g][n_layers];
    }

    void configure_full_compact_layout(const MarkedGenbutsuAutomaton& dfa) {
        u32 total = 0U;
        for (int g = 0; g < 3; ++g) {
            grp_off_[g] = total;
            u16 cur = 0U;
            const auto& suit_end =
                group_uses_fast_[g] ? fast_dfa_->suit().layer_tot_end : dfa.suit().layer_tot_end;
            for (int r = 0; r <= kSuitRanks; ++r) {
                local_layer_off_[g][r] = cur;
                cur = static_cast<u16>(cur + suit_end[r][rc_o_]);
            }
            local_layer_off_[g][kSuitRanks + 1] = cur;
            total += static_cast<u32>(cur);
        }
        {
            constexpr int g = 3;
            grp_off_[g] = total;
            u16 cur = 0U;
            const auto& hon_end =
                group_uses_fast_[g] ? fast_dfa_->honor().layer_tot_end : dfa.honor().layer_tot_end;
            for (int r = 0; r <= kHonorFaces; ++r) {
                local_layer_off_[g][r] = cur;
                cur = static_cast<u16>(cur + hon_end[r][rc_o_]);
            }
            local_layer_off_[g][kHonorFaces + 1] = cur;
            for (int r = kHonorFaces + 2; r < kSuitRanks + 2; ++r) {
                local_layer_off_[g][r] = 0U;
            }
            total += static_cast<u32>(cur);
        }
        grp_off_[4] = total;
        if (f_buf_.size() < static_cast<std::size_t>(total)) {
            f_buf_.resize(static_cast<std::size_t>(total), 0.0);
        }
    }

    // Pack only dirty suffix layers (r > prefix_len, or 0..n_layers when prefix_len == 0)
    // contiguously from f_buf_.data() + 0 so per-world writes stay L1d-resident.
    void configure_suffix_compact_layout(const MarkedRootDpCache& cache) {
        u32 total = 0U;
        for (int g = 0; g < 4; ++g) {
            const int n_layers = (g < 3) ? kSuitRanks : kHonorFaces;
            grp_off_[g] = total;
            const int p = grp_prefix_len_[g];
            if (p >= n_layers) {
                for (int r = 0; r < kSuitRanks + 2; ++r) {
                    local_layer_off_[g][r] = 0U;
                }
                continue;
            }
            const int r_first = (p > 0) ? (p + 1) : 0;
            const u16 base = cache.layer_off[g][r_first];
            const u16 end = cache.layer_off[g][n_layers + 1];
            for (int r = 0; r < r_first; ++r) {
                local_layer_off_[g][r] = 0U;
            }
            for (int r = r_first; r <= n_layers + 1; ++r) {
                local_layer_off_[g][r] = static_cast<u16>(cache.layer_off[g][r] - base);
            }
            for (int r = n_layers + 2; r < kSuitRanks + 2; ++r) {
                local_layer_off_[g][r] = 0U;
            }
            total += static_cast<u32>(end - base);
        }
        grp_off_[4] = total;
        if (f_buf_.size() < static_cast<std::size_t>(total)) {
            f_buf_.resize(static_cast<std::size_t>(total), 0.0);
        }
    }

    u16 group_term_off(const MarkedGenbutsuAutomaton& dfa, int g) const noexcept {
        if (group_uses_fast_[g]) {
            return (g < 3) ? fast_dfa_->suit().layer_off[kSuitRanks]
                           : fast_dfa_->honor().layer_off[kHonorFaces];
        }
        return (g < 3) ? dfa.suit().layer_off[kSuitRanks] : dfa.honor().layer_off[kHonorFaces];
    }

    const hydra3::v8_dfa::TermInfo* group_terms(
        const MarkedGenbutsuAutomaton& dfa,
        int g
    ) const noexcept {
        if (group_uses_fast_[g]) {
            return (g < 3) ? fast_dfa_->suit().terms : fast_dfa_->honor().terms;
        }
        return (g < 3) ? dfa.suit().terms : dfa.honor().terms;
    }

    u16 group_term_end(const MarkedGenbutsuAutomaton& dfa, int g, int max_tot) const noexcept {
        if (group_uses_fast_[g]) {
            return (g < 3) ? fast_dfa_->suit().layer_tot_end[kSuitRanks][max_tot]
                           : fast_dfa_->honor().layer_tot_end[kHonorFaces][max_tot];
        }
        return (g < 3) ? dfa.suit().layer_tot_end[kSuitRanks][max_tot]
                       : dfa.honor().layer_tot_end[kHonorFaces][max_tot];
    }

    bool build_scaled_weights(
        const u8 cap_in[kTileFaces],
        const double lb[kTileFaces],
        bool same_lb
    ) noexcept {
        const double dbl_min = std::numeric_limits<double>::min();
        for (int t = 0; t < kTileFaces; ++t) {
            exact_lbh_[t] = detail::kNegInf;
            bh_pow_[t][0] = 1.0;
            b_pow_[t][0] = 1.0;
            log_b_pow_[t][0] = 0.0;
            for (int c = 1; c <= 4; ++c) {
                bh_pow_[t][c] = 0.0;
                b_pow_[t][c] = 0.0;
                log_b_pow_[t][c] = detail::kNegInf;
            }
            const u8 cap = cap_in[t];
            if (cap == 0U) {
                eff_cap_[t] = 0U;
                continue;
            }
            const double lbh = same_lb ? 0.0 : (lb[t] - log_scale_);
            const double bh = same_lb ? 1.0 : std::exp(lbh);
            if (!std::isfinite(bh)) {
                return false;
            }
            if (bh <= 0.0) {
                eff_cap_[t] = 0U;
                continue;
            }
            const double exact_lbh = (bh >= dbl_min) ? lbh : std::log(bh);
            exact_lbh_[t] = exact_lbh;
            const u8 a = avail_clamped_[t];
            double p = bh;
            u8 max_pos_c = 0U;
            for (u8 c = 1U; c <= cap; ++c) {
                bh_pow_[t][c] = p;
                const double mult = include_copy_mult_ ? hydra3::v8_dfa::detail::kBinom[a][c] : 1.0;
                const double w = p * mult;
                if (!std::isfinite(w)) {
                    return false;
                }
                if (w > 0.0) {
                    b_pow_[t][c] = w;
                    if (w >= dbl_min) {
                        log_b_pow_[t][c] = static_cast<double>(c) * exact_lbh +
                            (include_copy_mult_ ? hydra3::v8_dfa::detail::kLogBinom[a][c] : 0.0);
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
        }
        return true;
    }

    void run_forward_all(const MarkedGenbutsuAutomaton& dfa) noexcept {
        for (int m = 0; m < 3; ++m) {
            if (group_uses_fast_[m]) {
                detail::fast_table_forward_dp_prefix(
                    fast_dfa_->suit(),
                    eff_cap_ + m * 9,
                    b_pow_ + m * 9,
                    rc_o_,
                    nullptr,
                    nullptr,
                    0,
                    grp_f_ptr(m),
                    local_layer_off_[m]
                );
            } else {
                const u16 gm =
                    static_cast<u16>((genbutsu_mask_ >> static_cast<unsigned>(m * 9)) & 0x1FFU);
                dfa.suit().forward_dp_prefix(
                    eff_cap_ + m * 9,
                    b_pow_ + m * 9,
                    gm,
                    rc_o_,
                    nullptr,
                    nullptr,
                    0,
                    grp_f_ptr(m),
                    local_layer_off_[m]
                );
            }
        }
        if (group_uses_fast_[3]) {
            detail::fast_table_forward_dp_prefix(
                fast_dfa_->honor(),
                eff_cap_ + 27,
                b_pow_ + 27,
                rc_o_,
                nullptr,
                nullptr,
                0,
                grp_f_ptr(3),
                local_layer_off_[3]
            );
        } else {
            const u16 hgm = static_cast<u16>((genbutsu_mask_ >> 27U) & 0x7FU);
            dfa.honor().forward_dp_prefix(
                eff_cap_ + 27,
                b_pow_ + 27,
                hgm,
                rc_o_,
                nullptr,
                nullptr,
                0,
                grp_f_ptr(3),
                local_layer_off_[3]
            );
        }
        run_group_dp(dfa);
        if (allow_koku_) {
            run_kokushi_dp();
        } else {
            z_koku_hat_ = 0.0;
        }
        z_total_hat_ = z_std_chii_hat_ + z_koku_hat_;
    }

    void run_forward_all_cached(
        const MarkedGenbutsuAutomaton& dfa,
        const MarkedRootDpCache& cache
    ) noexcept {
        for (int m = 0; m < 3; ++m) {
            if (grp_prefix_len_[m] >= kSuitRanks) {
                continue;
            }
            if (group_uses_fast_[m]) {
                detail::fast_table_forward_dp_prefix(
                    fast_dfa_->suit(),
                    eff_cap_ + m * 9,
                    b_pow_ + m * 9,
                    rc_o_,
                    cache.grp_f_ptr(m),
                    cache.grp_layer_off(m),
                    grp_prefix_len_[m],
                    grp_f_ptr(m),
                    local_layer_off_[m]
                );
            } else {
                const u16 gm =
                    static_cast<u16>((genbutsu_mask_ >> static_cast<unsigned>(m * 9)) & 0x1FFU);
                dfa.suit().forward_dp_prefix(
                    eff_cap_ + m * 9,
                    b_pow_ + m * 9,
                    gm,
                    rc_o_,
                    cache.grp_f_ptr(m),
                    cache.grp_layer_off(m),
                    grp_prefix_len_[m],
                    grp_f_ptr(m),
                    local_layer_off_[m]
                );
            }
        }
        if (grp_prefix_len_[3] < kHonorFaces) {
            if (group_uses_fast_[3]) {
                detail::fast_table_forward_dp_prefix(
                    fast_dfa_->honor(),
                    eff_cap_ + 27,
                    b_pow_ + 27,
                    rc_o_,
                    cache.grp_f_ptr(3),
                    cache.grp_layer_off(3),
                    grp_prefix_len_[3],
                    grp_f_ptr(3),
                    local_layer_off_[3]
                );
            } else {
                const u16 hgm = static_cast<u16>((genbutsu_mask_ >> 27U) & 0x7FU);
                dfa.honor().forward_dp_prefix(
                    eff_cap_ + 27,
                    b_pow_ + 27,
                    hgm,
                    rc_o_,
                    cache.grp_f_ptr(3),
                    cache.grp_layer_off(3),
                    grp_prefix_len_[3],
                    grp_f_ptr(3),
                    local_layer_off_[3]
                );
            }
        }
        run_group_dp(dfa);
        if (allow_koku_) {
            run_kokushi_dp();
        } else {
            z_koku_hat_ = 0.0;
        }
        z_total_hat_ = z_std_chii_hat_ + z_koku_hat_;
    }

    bool run_tropical_max_dp(
        const MarkedGenbutsuAutomaton& dfa,
        const u8 orig_cap[kTileFaces],
        const double lb[kTileFaces],
        u8 out_usable_cap[kTileFaces],
        double& out_max_log_w
    ) {
        u32 trop_off[5] = {};
        u32 trop_total = 0U;
        for (int g = 0; g < 4; ++g) {
            trop_off[g] = trop_total;
            const u16 n_st = group_uses_fast_[g]
                ? ((g < 3) ? fast_dfa_->suit().total_states : fast_dfa_->honor().total_states)
                : ((g < 3) ? dfa.suit().total_states : dfa.honor().total_states);
            trop_total += static_cast<u32>(n_st);
        }
        trop_off[4] = trop_total;
        if (f_buf_.size() < static_cast<std::size_t>(trop_total)) {
            f_buf_.resize(static_cast<std::size_t>(trop_total), 0.0);
        }
        auto trop_ptr = [&](int g) noexcept -> double* {
            return f_buf_.data() + trop_off[g];
        };

        double log_w[kTileFaces][5];
        for (int t = 0; t < kTileFaces; ++t) {
            log_w[t][0] = 0.0;
            const u8 a = avail_clamped_[t];
            for (int c = 1; c <= 4; ++c) {
                if (c <= static_cast<int>(orig_cap[t])) {
                    log_w[t][c] = static_cast<double>(c) * lb[t] +
                        (include_copy_mult_ ? hydra3::v8_dfa::detail::kLogBinom[a][c] : 0.0);
                } else {
                    log_w[t][c] = detail::kNegInf;
                }
            }
        }

        for (int m = 0; m < 3; ++m) {
            if (group_uses_fast_[m]) {
                fast_dfa_->suit()
                    .forward_tropical_max(orig_cap + m * 9, log_w + m * 9, rc_o_, trop_ptr(m));
            } else {
                const u16 gm =
                    static_cast<u16>((genbutsu_mask_ >> static_cast<unsigned>(m * 9)) & 0x1FFU);
                dfa.suit()
                    .forward_tropical_max(orig_cap + m * 9, log_w + m * 9, gm, rc_o_, trop_ptr(m));
            }
        }
        if (group_uses_fast_[3]) {
            fast_dfa_->honor().forward_tropical_max(orig_cap + 27, log_w + 27, rc_o_, trop_ptr(3));
        } else {
            const u16 hgm = static_cast<u16>((genbutsu_mask_ >> 27U) & 0x7FU);
            dfa.honor().forward_tropical_max(orig_cap + 27, log_w + 27, hgm, rc_o_, trop_ptr(3));
        }

        const int cmode = allow_chii_ ? 1 : 0;
        for (int g = 0; g < 5; ++g) {
            for (u8 agg = 0U; agg < kMarkedNumLiveAgg; ++agg) {
                for (int t = 0; t <= rc_o_; ++t) {
                    group_dp_[g][agg][t] = detail::kNegInf;
                }
            }
        }
        group_dp_[0][allow_chii_ ? 0U : 3U][0] = 0.0;

        bool grp_possible = true;
        for (int g = 0; g < 4; ++g) {
            const bool is_fast = group_uses_fast_[g];
            const double* const z_g = trop_ptr(g) + group_term_off(dfa, g);
            const hydra3::v8_dfa::TermInfo* const terms = group_terms(dfa, g);
            const u16 q_end = group_term_end(dfa, g, rc_o_);

            u8 active_scls[kMarkedSuitTermCap] = {};
            u8 active_ccls[kMarkedSuitTermCap] = {};
            u8 active_tot[kMarkedSuitTermCap] = {};
            double active_z[kMarkedSuitTermCap] = {};
            u16 n_active = 0U;
            for (u16 q = 0U; q < q_end; ++q) {
                if (z_g[q] > detail::kNegInf) {
                    const hydra3::v8_dfa::TermInfo ti = terms[q];
                    active_scls[n_active] =
                        is_fast ? detail::kFastToMarkedStdCls[ti.std_cls] : ti.std_cls;
                    active_ccls[n_active] =
                        is_fast ? detail::kFastToMarkedChiiCls[ti.chii_cls] : ti.chii_cls;
                    active_tot[n_active] = ti.tot;
                    active_z[n_active] = z_g[q];
                    ++n_active;
                }
            }
            if (n_active == 0U) {
                grp_possible = false;
                break;
            }
            for (u8 agg = 0U; agg < kMarkedNumLiveAgg; ++agg) {
                if (!allow_chii_ && (agg % 4U) != 3U) {
                    continue;
                }
                for (int t = 0; t <= rc_o_; ++t) {
                    const double base = group_dp_[g][agg][t];
                    if (base == detail::kNegInf) {
                        continue;
                    }
                    for (u16 ai = 0U; ai < n_active; ++ai) {
                        const int nt = t + static_cast<int>(active_tot[ai]);
                        if (nt > rc_o_) {
                            break;
                        }
                        const u8 nagg = dfa.fwd_agg(cmode, agg, active_scls[ai], active_ccls[ai]);
                        if (nagg != kMarkedAggBothDead) {
                            const double cand = base + active_z[ai];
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
            for (u8 agg = 0U; agg < kMarkedNumLiveAgg; ++agg) {
                if (detail::is_marked_agg_accepting(agg, allow_chii_) &&
                    group_dp_[4][agg][rc_o_] > max_std_chii) {
                    max_std_chii = group_dp_[4][agg][rc_o_];
                }
            }
        }

        double max_koku = detail::kNegInf;
        bool koku_m_live[13] = {};
        bool koku_13_live = false;
        if (allow_koku_) {
            int zero_cnt = 0;
            int missing = -1;
            for (int i = 0; i < 13; ++i) {
                if (orig_cap[hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)]] == 0U) {
                    ++zero_cnt;
                    missing = i;
                }
            }
            if (zero_cnt == 0 && (genbutsu_mask_ & kOrphanBitMask) == 0ULL) {
                double s0 = 0.0;
                for (int i = 0; i < 13; ++i) {
                    s0 += log_w[hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)]][1];
                }
                koku_13_live = true;
                max_koku = s0;
            }
            if (zero_cnt <= 1) {
                for (int m = 0; m < 13; ++m) {
                    if (zero_cnt == 1 && m != missing) {
                        continue;
                    }
                    const int mf = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(m)];
                    if (((genbutsu_mask_ >> static_cast<unsigned>(mf)) & 1ULL) != 0ULL) {
                        continue;
                    }
                    for (int p = 0; p < 13; ++p) {
                        if (p == m) {
                            continue;
                        }
                        const int pf = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(p)];
                        if (orig_cap[pf] >= 2U) {
                            double s = log_w[pf][2];
                            for (int j = 0; j < 13; ++j) {
                                if (j != m && j != p) {
                                    s += log_w[hydra3::v8_dfa::kOrphanFaces
                                                   [static_cast<std::size_t>(j)]][1];
                                }
                            }
                            koku_m_live[m] = true;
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
            bool grp_live[5][kMarkedNumLiveAgg][kMaxConcealed + 1] = {};
            for (u8 agg = 0U; agg < kMarkedNumLiveAgg; ++agg) {
                if (detail::is_marked_agg_accepting(agg, allow_chii_) &&
                    group_dp_[4][agg][rc_o_] > detail::kNegInf) {
                    grp_live[4][agg][rc_o_] = true;
                }
            }
            bool term_live[4][kMarkedSuitTermCap] = {};
            for (int g = 3; g >= 0; --g) {
                const bool is_fast = group_uses_fast_[g];
                const double* const z_g = trop_ptr(g) + group_term_off(dfa, g);
                const hydra3::v8_dfa::TermInfo* const terms = group_terms(dfa, g);
                const u16 q_end = group_term_end(dfa, g, rc_o_);
                for (u8 cur_agg = 0U; cur_agg < kMarkedNumLiveAgg; ++cur_agg) {
                    if (!allow_chii_ && (cur_agg % 4U) != 3U) {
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
                            const hydra3::v8_dfa::TermInfo ti = terms[q];
                            const int prev_t = cur_t - static_cast<int>(ti.tot);
                            if (prev_t < 0) {
                                break;
                            }
                            const u8 scls =
                                is_fast ? detail::kFastToMarkedStdCls[ti.std_cls] : ti.std_cls;
                            const u8 ccls =
                                is_fast ? detail::kFastToMarkedChiiCls[ti.chii_cls] : ti.chii_cls;
                            u64 mask = dfa.rev_agg_mask(cmode, cur_agg, scls, ccls);
                            while (mask != 0ULL) {
                                const unsigned pa = static_cast<unsigned>(std::countr_zero(mask));
                                mask &= (mask - 1ULL);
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
                if (group_uses_fast_[m]) {
                    fast_dfa_->suit().backward_usable_caps(
                        orig_cap + m * 9,
                        trop_ptr(m),
                        term_live[m],
                        rc_o_,
                        out_usable_cap + m * 9
                    );
                } else {
                    const u16 gm =
                        static_cast<u16>((genbutsu_mask_ >> static_cast<unsigned>(m * 9)) & 0x1FFU);
                    dfa.suit().backward_usable_caps(
                        orig_cap + m * 9,
                        trop_ptr(m),
                        term_live[m],
                        gm,
                        rc_o_,
                        out_usable_cap + m * 9
                    );
                }
            }
            if (group_uses_fast_[3]) {
                fast_dfa_->honor().backward_usable_caps(
                    orig_cap + 27,
                    trop_ptr(3),
                    term_live[3],
                    rc_o_,
                    out_usable_cap + 27
                );
            } else {
                const u16 hgm = static_cast<u16>((genbutsu_mask_ >> 27U) & 0x7FU);
                dfa.honor().backward_usable_caps(
                    orig_cap + 27,
                    trop_ptr(3),
                    term_live[3],
                    hgm,
                    rc_o_,
                    out_usable_cap + 27
                );
            }
        }

        if (max_koku > detail::kNegInf) {
            if (koku_13_live) {
                for (int i = 0; i < 13; ++i) {
                    const int f = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)];
                    if (out_usable_cap[f] < 1U) {
                        out_usable_cap[f] = 1U;
                    }
                }
            }
            for (int m = 0; m < 13; ++m) {
                if (!koku_m_live[m]) {
                    continue;
                }
                for (int i = 0; i < 13; ++i) {
                    if (i == m) {
                        continue;
                    }
                    const int f = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)];
                    const u8 c_need = (orig_cap[f] >= 2U) ? 2U : 1U;
                    if (c_need > out_usable_cap[f]) {
                        out_usable_cap[f] = c_need;
                    }
                }
            }
        }
        return true;
    }

    void run_group_dp(const MarkedGenbutsuAutomaton& dfa) noexcept {
        std::memset(group_dp_, 0, sizeof(group_dp_));
        const int cmode = allow_chii_ ? 1 : 0;
        group_dp_[0][allow_chii_ ? 0U : 3U][0] = 1.0;

        for (int g = 0; g < 4; ++g) {
            const bool is_fast = group_uses_fast_[g];
            const double* const z_g = grp_term_ptr(g);
            const hydra3::v8_dfa::TermInfo* const terms = group_terms(dfa, g);
            const u16 q_end = group_term_end(dfa, g, rc_o_);

            u8 active_scls[kMarkedSuitTermCap] = {};
            u8 active_ccls[kMarkedSuitTermCap] = {};
            u8 active_tot[kMarkedSuitTermCap] = {};
            double active_z[kMarkedSuitTermCap] = {};
            u16 n_active = 0U;
            for (u16 q = 0U; q < q_end; ++q) {
                const double zq = z_g[q];
                if (zq > 0.0) {
                    const hydra3::v8_dfa::TermInfo ti = terms[q];
                    active_scls[n_active] =
                        is_fast ? detail::kFastToMarkedStdCls[ti.std_cls] : ti.std_cls;
                    active_ccls[n_active] =
                        is_fast ? detail::kFastToMarkedChiiCls[ti.chii_cls] : ti.chii_cls;
                    active_tot[n_active] = ti.tot;
                    active_z[n_active] = zq;
                    ++n_active;
                }
            }
            if (n_active == 0U) {
                z_std_chii_hat_ = 0.0;
                return;
            }
            for (u8 agg = 0U; agg < kMarkedNumLiveAgg; ++agg) {
                if (!allow_chii_ && (agg % 4U) != 3U) {
                    continue;
                }
                for (int t = 0; t <= rc_o_; ++t) {
                    const double base = group_dp_[g][agg][t];
                    if (base == 0.0) {
                        continue;
                    }
                    for (u16 ai = 0U; ai < n_active; ++ai) {
                        const int nt = t + static_cast<int>(active_tot[ai]);
                        if (nt > rc_o_) {
                            break;
                        }
                        const u8 nagg = dfa.fwd_agg(cmode, agg, active_scls[ai], active_ccls[ai]);
                        if (nagg != kMarkedAggBothDead) {
                            group_dp_[g + 1][nagg][nt] += base * active_z[ai];
                        }
                    }
                }
            }
        }

        double z_sc = 0.0;
        for (u8 agg = 0U; agg < kMarkedNumLiveAgg; ++agg) {
            if (detail::is_marked_agg_accepting(agg, allow_chii_)) {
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
            const int f = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)];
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
            const int mf = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(missing_idx)];
            if (((genbutsu_mask_ >> static_cast<unsigned>(mf)) & 1ULL) != 0ULL) {
                z_koku_hat_ = 0.0;
                return;
            }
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
                const int pf = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(p)];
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

        if ((genbutsu_mask_ & kOrphanBitMask) == 0ULL) {
            double prod_all = 1.0;
            for (int i = 0; i < 13; ++i) {
                prod_all *= w1[i];
            }
            koku_w_[0] = prod_all;
            total += prod_all;
        }

        for (int m = 0; m < 13; ++m) {
            const int mf = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(m)];
            if (((genbutsu_mask_ >> static_cast<unsigned>(mf)) & 1ULL) != 0ULL) {
                continue;
            }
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
                const int pf = hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(p)];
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
        const int chosen =
            hydra3::v8_dfa::detail::sample_discrete(koku_w_, kKokushiShapes, z_koku_hat_, rng);
        if (out_log_q_fb != nullptr) {
            *out_log_q_fb += std::log(koku_w_[chosen]) - std::log(z_koku_hat_);
        }
        if (chosen == 0) {
            for (int i = 0; i < 13; ++i) {
                out_h34[hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)]] = 1U;
            }
            return;
        }
        const int idx = chosen - 1;
        const int m = idx / 12;
        const int p_slot = idx % 12;
        const int p = (p_slot < m) ? p_slot : (p_slot + 1);
        for (int i = 0; i < 13; ++i) {
            if (i != m) {
                out_h34[hydra3::v8_dfa::kOrphanFaces[static_cast<std::size_t>(i)]] =
                    (i == p) ? 2U : 1U;
            }
        }
    }

    void sample_group_terminals(
        const MarkedGenbutsuAutomaton& dfa,
        u64& rng,
        u8 out_q[4],
        double* out_log_q_fb
    ) const noexcept {
        const int cmode = allow_chii_ ? 1 : 0;
        double final_w[kMarkedNumLiveAgg] = {};
        double total_final = 0.0;
        for (u8 agg = 0U; agg < kMarkedNumLiveAgg; ++agg) {
            const double w =
                detail::is_marked_agg_accepting(agg, allow_chii_) ? group_dp_[4][agg][rc_o_] : 0.0;
            final_w[agg] = w;
            total_final += w;
        }
        u8 cur_agg = static_cast<u8>(
            hydra3::v8_dfa::detail::sample_discrete(final_w, kMarkedNumLiveAgg, total_final, rng)
        );
        if (out_log_q_fb != nullptr) {
            *out_log_q_fb += std::log(final_w[cur_agg]) - std::log(total_final);
        }

        int cur_t = rc_o_;
        for (int g = 3; g >= 0; --g) {
            const bool is_fast = group_uses_fast_[g];
            const double* const z_g = grp_term_ptr(g);
            const hydra3::v8_dfa::TermInfo* const terms = group_terms(dfa, g);
            const u16 q_end = group_term_end(dfa, g, cur_t);

            u8 cand_pa[kMarkedMaxGroupCands] = {};
            u8 cand_q[kMarkedMaxGroupCands] = {};
            double cand_w[kMarkedMaxGroupCands] = {};
            int n_cand = 0;
            double total_in = 0.0;
            for (u16 q = 0U; q < q_end; ++q) {
                const double zq = z_g[q];
                if (zq == 0.0) {
                    continue;
                }
                const hydra3::v8_dfa::TermInfo ti = terms[q];
                const int prev_t = cur_t - static_cast<int>(ti.tot);
                const u8 scls = is_fast ? detail::kFastToMarkedStdCls[ti.std_cls] : ti.std_cls;
                const u8 ccls = is_fast ? detail::kFastToMarkedChiiCls[ti.chii_cls] : ti.chii_cls;
                u64 mask = dfa.rev_agg_mask(cmode, cur_agg, scls, ccls);
                while (mask != 0ULL) {
                    const unsigned pa = static_cast<unsigned>(std::countr_zero(mask));
                    mask &= (mask - 1ULL);
                    const double w = group_dp_[g][pa][prev_t] * zq;
                    if (w > 0.0) {
                        assert(n_cand < kMarkedMaxGroupCands);
                        cand_pa[n_cand] = static_cast<u8>(pa);
                        cand_q[n_cand] = static_cast<u8>(q);
                        cand_w[n_cand] = w;
                        ++n_cand;
                        total_in += w;
                    }
                }
            }
            const int ci = hydra3::v8_dfa::detail::sample_discrete(cand_w, n_cand, total_in, rng);
            out_q[g] = cand_q[ci];
            if (out_log_q_fb != nullptr) {
                *out_log_q_fb += std::log(cand_w[ci]) - std::log(total_in);
            }
            cur_agg = cand_pa[ci];
            cur_t -= static_cast<int>(terms[out_q[g]].tot);
        }
    }
};

inline constexpr int kHalfSuitLeftCount = 625;
inline constexpr int kHalfSuitRightCount = 3125;

struct HalfSuitEntry {
    u16 c0 = 0U;
    u16 c1 = 0U;
    u16 w0 = 0U;
    u16 w1 = 0U;
};

static_assert(sizeof(HalfSuitEntry) == 8U, "HalfSuitEntry must be a 64-bit record");

struct SuitWitnessResult {
    bool has_complete_0 = false;
    bool has_complete_1 = false;
    bool has_any_wait_0 = false;
    bool has_any_wait_1 = false;
    bool has_forb_wait_0 = false;
    bool has_forb_wait_1 = false;
    u8 std_cls = kMStdDead;
};

namespace detail {

inline constexpr int kPow5[5] = {1, 5, 25, 125, 625};

inline u16 reverse_seam_mask_9(u16 mask) noexcept {
    u16 out = 0U;
    for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
            if (((mask >> static_cast<unsigned>(a * 3 + b)) & 1U) != 0U) {
                out = static_cast<u16>(out | (1U << static_cast<unsigned>(b * 3 + a)));
            }
        }
    }
    return out;
}

}  // namespace detail

// 29.30 KiB 4+5 half-suit meet-in-the-middle exact genbutsu witness (Report #5 section 13,
// Theorem 91): precomputes 5^4 = 625 left 4-rank and 5^5 = 3,125 right 5-rank 64-bit seam-carry
// records (30,000 bytes total, L1-resident, zero external binary assets) to evaluate exact
// non-furiten tenpai across Standard U Chiitoitsu U Kokushi in ~30-50 nanoseconds.
class HalfSuitGenbutsuWitness {
public:
    HalfSuitGenbutsuWitness() {
        build_tables();
    }

    static const HalfSuitGenbutsuWitness& global() {
        static const HalfSuitGenbutsuWitness instance;
        return instance;
    }

    std::size_t used_table_bytes() const noexcept {
        return sizeof(left_) + sizeof(right_);
    }

    SuitWitnessResult classify_suit(const u8 x9[kSuitRanks], u16 g_mask) const noexcept {
        SuitWitnessResult res{};
        if (x9 == nullptr) {
            return res;
        }
        int tot = 0;
        for (int r = 0; r < kSuitRanks; ++r) {
            if (x9[r] > 4U) {
                return res;
            }
            tot += static_cast<int>(x9[r]);
        }
        if (tot == 0) {
            res.has_complete_0 = true;
            res.std_cls = kMStdC0;
            return res;
        }

        const int idx_l = static_cast<int>(x9[0]) + 5 * static_cast<int>(x9[1]) +
            25 * static_cast<int>(x9[2]) + 125 * static_cast<int>(x9[3]);
        const int idx_r = static_cast<int>(x9[4]) + 5 * static_cast<int>(x9[5]) +
            25 * static_cast<int>(x9[6]) + 125 * static_cast<int>(x9[7]) +
            625 * static_cast<int>(x9[8]);
        const HalfSuitEntry& l = left_[static_cast<std::size_t>(idx_l)];
        const HalfSuitEntry& r = right_[static_cast<std::size_t>(idx_r)];

        res.has_complete_0 = (l.c0 & r.c0) != 0U;
        res.has_complete_1 = ((l.c0 & r.c1) | (l.c1 & r.c0)) != 0U;
        res.has_any_wait_0 = ((l.w0 & r.c0) | (l.c0 & r.w0)) != 0U;
        res.has_any_wait_1 = ((l.w0 & r.c1) | (l.w1 & r.c0) | (l.c0 & r.w1) | (l.c1 & r.w0)) != 0U;

        if (g_mask != 0U) {
            u16 fl0 = 0U;
            u16 fl1 = 0U;
            u32 gl = static_cast<u32>(g_mask & 0x0FU);
            while (gl != 0U) {
                const int rk = std::countr_zero(gl);
                gl &= (gl - 1U);
                if (x9[rk] < 4U) {
                    const HalfSuitEntry& e =
                        left_[static_cast<std::size_t>(idx_l + detail::kPow5[rk])];
                    fl0 = static_cast<u16>(fl0 | e.c0);
                    fl1 = static_cast<u16>(fl1 | e.c1);
                }
            }
            u16 fr0 = 0U;
            u16 fr1 = 0U;
            u32 gr = static_cast<u32>((g_mask >> 4U) & 0x1FU);
            while (gr != 0U) {
                const int j = std::countr_zero(gr);
                gr &= (gr - 1U);
                if (x9[4 + j] < 4U) {
                    const HalfSuitEntry& e =
                        right_[static_cast<std::size_t>(idx_r + detail::kPow5[j])];
                    fr0 = static_cast<u16>(fr0 | e.c0);
                    fr1 = static_cast<u16>(fr1 | e.c1);
                }
            }
            res.has_forb_wait_0 = ((fl0 & r.c0) | (l.c0 & fr0)) != 0U;
            res.has_forb_wait_1 = ((fl0 & r.c1) | (fl1 & r.c0) | (l.c0 & fr1) | (l.c1 & fr0)) != 0U;
        }

        const unsigned rm3 = static_cast<unsigned>(tot) % 3U;
        if (rm3 == 0U) {
            res.std_cls = res.has_complete_0 ? kMStdC0 : kMStdDead;
        } else if (rm3 == 1U) {
            if (!res.has_any_wait_1) {
                res.std_cls = kMStdDead;
            } else {
                res.std_cls = res.has_forb_wait_1 ? kMStdWpForb : kMStdWpOk;
            }
        } else {
            if (!res.has_complete_1 && !res.has_any_wait_0) {
                res.std_cls = kMStdDead;
            } else if (res.has_complete_1 && !res.has_any_wait_0) {
                res.std_cls = kMStdCpOnly;
            } else if (!res.has_complete_1) {
                res.std_cls = res.has_forb_wait_0 ? kMStdW0Forb : kMStdW0Ok;
            } else {
                res.std_cls = res.has_forb_wait_0 ? kMStdCpW0Forb : kMStdCpW0Ok;
            }
        }
        return res;
    }

    bool accepts(
        const u8 h34[kTileFaces],
        int rc_o,
        u64 genbutsu_mask,
        bool allow_chiitoi = true,
        bool allow_kokushi = true
    ) const noexcept {
        if (h34 == nullptr || !hydra3::v8_dfa::detail::is_valid_rc_o(rc_o)) {
            return false;
        }
        int total_tiles = 0;
        const bool track_chii = (rc_o == 13) && allow_chiitoi;
        int chii_pairs = 0;
        int chii_singles = 0;
        int chii_single_face = -1;
        bool chii_alive = track_chii;

        u8 sa = kMSaC0;
        for (int m = 0; m < 3; ++m) {
            const u8* const x9 = h34 + m * 9;
            int tot_m = 0;
            for (int r = 0; r < kSuitRanks; ++r) {
                const u8 c = x9[r];
                if (c > 4U) {
                    return false;
                }
                tot_m += static_cast<int>(c);
                if (chii_alive && c != 0U) {
                    if (c == 2U) {
                        ++chii_pairs;
                    } else if (c == 1U) {
                        ++chii_singles;
                        chii_single_face = m * 9 + r;
                        if (chii_singles > 1) {
                            chii_alive = false;
                        }
                    } else {
                        chii_alive = false;
                    }
                }
            }
            total_tiles += tot_m;
            if (sa == kMSaDead || tot_m == 0) {
                continue;
            }

            const int idx_l = static_cast<int>(x9[0]) + 5 * static_cast<int>(x9[1]) +
                25 * static_cast<int>(x9[2]) + 125 * static_cast<int>(x9[3]);
            const int idx_r = static_cast<int>(x9[4]) + 5 * static_cast<int>(x9[5]) +
                25 * static_cast<int>(x9[6]) + 125 * static_cast<int>(x9[7]) +
                625 * static_cast<int>(x9[8]);
            const HalfSuitEntry& l = left_[static_cast<std::size_t>(idx_l)];
            const HalfSuitEntry& r = right_[static_cast<std::size_t>(idx_r)];
            const u16 gm =
                static_cast<u16>((genbutsu_mask >> static_cast<unsigned>(m * 9)) & 0x1FFU);

            const unsigned rm3 = static_cast<unsigned>(tot_m) % 3U;
            u8 scls = kMStdDead;
            if (rm3 == 0U) {
                scls = ((l.c0 & r.c0) != 0U) ? kMStdC0 : kMStdDead;
            } else if (rm3 == 1U) {
                const bool has_w1 =
                    ((l.w0 & r.c1) | (l.w1 & r.c0) | (l.c0 & r.w1) | (l.c1 & r.w0)) != 0U;
                if (has_w1) {
                    bool has_forb_w1 = false;
                    if (gm != 0U) {
                        u16 fl0 = 0U;
                        u16 fl1 = 0U;
                        u32 gl = static_cast<u32>(gm & 0x0FU);
                        while (gl != 0U) {
                            const int rk = std::countr_zero(gl);
                            gl &= (gl - 1U);
                            if (x9[rk] < 4U) {
                                const HalfSuitEntry& e =
                                    left_[static_cast<std::size_t>(idx_l + detail::kPow5[rk])];
                                fl0 = static_cast<u16>(fl0 | e.c0);
                                fl1 = static_cast<u16>(fl1 | e.c1);
                            }
                        }
                        u16 fr0 = 0U;
                        u16 fr1 = 0U;
                        u32 gr = static_cast<u32>((gm >> 4U) & 0x1FU);
                        while (gr != 0U) {
                            const int j = std::countr_zero(gr);
                            gr &= (gr - 1U);
                            if (x9[4 + j] < 4U) {
                                const HalfSuitEntry& e =
                                    right_[static_cast<std::size_t>(idx_r + detail::kPow5[j])];
                                fr0 = static_cast<u16>(fr0 | e.c0);
                                fr1 = static_cast<u16>(fr1 | e.c1);
                            }
                        }
                        has_forb_w1 =
                            ((fl0 & r.c1) | (fl1 & r.c0) | (l.c0 & fr1) | (l.c1 & fr0)) != 0U;
                    }
                    scls = has_forb_w1 ? kMStdWpForb : kMStdWpOk;
                }
            } else {
                const bool has_c1 = ((l.c0 & r.c1) | (l.c1 & r.c0)) != 0U;
                const bool has_w0 = ((l.w0 & r.c0) | (l.c0 & r.w0)) != 0U;
                if (has_c1 && !has_w0) {
                    scls = kMStdCpOnly;
                } else if (has_w0) {
                    bool has_forb_w0 = false;
                    if (gm != 0U) {
                        u16 fl0 = 0U;
                        u32 gl = static_cast<u32>(gm & 0x0FU);
                        while (gl != 0U) {
                            const int rk = std::countr_zero(gl);
                            gl &= (gl - 1U);
                            if (x9[rk] < 4U) {
                                fl0 = static_cast<u16>(
                                    fl0 |
                                    left_[static_cast<std::size_t>(idx_l + detail::kPow5[rk])].c0
                                );
                            }
                        }
                        u16 fr0 = 0U;
                        u32 gr = static_cast<u32>((gm >> 4U) & 0x1FU);
                        while (gr != 0U) {
                            const int j = std::countr_zero(gr);
                            gr &= (gr - 1U);
                            if (x9[4 + j] < 4U) {
                                fr0 = static_cast<u16>(
                                    fr0 |
                                    right_[static_cast<std::size_t>(idx_r + detail::kPow5[j])].c0
                                );
                            }
                        }
                        has_forb_w0 = ((fl0 & r.c0) | (l.c0 & fr0)) != 0U;
                    }
                    if (!has_c1) {
                        scls = has_forb_w0 ? kMStdW0Forb : kMStdW0Ok;
                    } else {
                        scls = has_forb_w0 ? kMStdCpW0Forb : kMStdCpW0Ok;
                    }
                }
            }
            sa = detail::merge_marked_std_agg(sa, scls);
        }

        u8 sh = 0U;
        for (int h = 0; h < kHonorFaces; ++h) {
            const u8 c = h34[27 + h];
            if (c > 4U) {
                return false;
            }
            total_tiles += static_cast<int>(c);
            if (chii_alive && c != 0U) {
                if (c == 2U) {
                    ++chii_pairs;
                } else if (c == 1U) {
                    ++chii_singles;
                    chii_single_face = 27 + h;
                    if (chii_singles > 1) {
                        chii_alive = false;
                    }
                } else {
                    chii_alive = false;
                }
            }
            if (sa != kMSaDead && sh != 5U) {
                const bool is_forb =
                    ((genbutsu_mask >> static_cast<unsigned>(27 + h)) & 1ULL) != 0ULL;
                sh = detail::step_marked_hon_std(sh, static_cast<int>(c), is_forb);
            }
        }
        if (total_tiles != rc_o) {
            return false;
        }
        if (sa != kMSaDead) {
            sa = detail::merge_marked_std_agg(sa, detail::classify_marked_hon_std(sh));
        }

        const bool std_any = (sa == kMSaDoneOk || sa == kMSaDoneForb);
        const bool std_forb = (sa == kMSaDoneForb);
        const bool chii_any = chii_alive && (chii_pairs == 6) && (chii_singles == 1);
        const bool chii_forb = chii_any &&
            (((genbutsu_mask >> static_cast<unsigned>(chii_single_face)) & 1ULL) != 0ULL);

        if (std_any || chii_any) {
            return !std_forb && !chii_forb;
        }
        return (rc_o == 13) && allow_kokushi &&
            detail::accepts_kokushi_genbutsu_checked(h34, genbutsu_mask);
    }

private:
    std::array<HalfSuitEntry, kHalfSuitLeftCount> left_{};
    std::array<HalfSuitEntry, kHalfSuitRightCount> right_{};

    void build_tables() noexcept {
        using hydra3::v8_dfa::detail::step_melds_9;

        for (int idx = 0; idx < kHalfSuitLeftCount; ++idx) {
            int tmp = idx;
            int x[4];
            for (int r = 0; r < 4; ++r) {
                x[r] = tmp % 5;
                tmp /= 5;
            }
            u16 c0 = 1U;
            u16 c1 = 0U;
            for (int r = 0; r < 4; ++r) {
                const int c = x[r];
                const u16 nc0 = step_melds_9(c0, c);
                u16 nc1 = step_melds_9(c1, c);
                if (c >= 2) {
                    nc1 = static_cast<u16>(nc1 | step_melds_9(c0, c - 2));
                }
                c0 = nc0;
                c1 = nc1;
            }
            left_[static_cast<std::size_t>(idx)].c0 = c0;
            left_[static_cast<std::size_t>(idx)].c1 = c1;
        }

        for (int idx = 0; idx < kHalfSuitLeftCount; ++idx) {
            int tmp = idx;
            u16 w0 = 0U;
            u16 w1 = 0U;
            for (int r = 0; r < 4; ++r) {
                const int c = tmp % 5;
                tmp /= 5;
                if (c < 4) {
                    const HalfSuitEntry& e =
                        left_[static_cast<std::size_t>(idx + detail::kPow5[r])];
                    w0 = static_cast<u16>(w0 | e.c0);
                    w1 = static_cast<u16>(w1 | e.c1);
                }
            }
            left_[static_cast<std::size_t>(idx)].w0 = w0;
            left_[static_cast<std::size_t>(idx)].w1 = w1;
        }

        for (int idx = 0; idx < kHalfSuitRightCount; ++idx) {
            int tmp = idx;
            int x[5];
            for (int j = 0; j < 5; ++j) {
                x[j] = tmp % 5;
                tmp /= 5;
            }
            u16 c0 = 1U;
            u16 c1 = 0U;
            for (int j = 4; j >= 0; --j) {
                const int c = x[j];
                const u16 nc0 = step_melds_9(c0, c);
                u16 nc1 = step_melds_9(c1, c);
                if (c >= 2) {
                    nc1 = static_cast<u16>(nc1 | step_melds_9(c0, c - 2));
                }
                c0 = nc0;
                c1 = nc1;
            }
            right_[static_cast<std::size_t>(idx)].c0 = detail::reverse_seam_mask_9(c0);
            right_[static_cast<std::size_t>(idx)].c1 = detail::reverse_seam_mask_9(c1);
        }

        for (int idx = 0; idx < kHalfSuitRightCount; ++idx) {
            int tmp = idx;
            u16 w0 = 0U;
            u16 w1 = 0U;
            for (int j = 0; j < 5; ++j) {
                const int c = tmp % 5;
                tmp /= 5;
                if (c < 4) {
                    const HalfSuitEntry& e =
                        right_[static_cast<std::size_t>(idx + detail::kPow5[j])];
                    w0 = static_cast<u16>(w0 | e.c0);
                    w1 = static_cast<u16>(w1 | e.c1);
                }
            }
            right_[static_cast<std::size_t>(idx)].w0 = w0;
            right_[static_cast<std::size_t>(idx)].w1 = w1;
        }
    }
};

inline bool fast_exact_non_furiten_tenpai(
    const u8 h34[kTileFaces],
    int rc_o,
    u64 genbutsu_mask,
    bool allow_chiitoi = true,
    bool allow_kokushi = true
) noexcept {
    return HalfSuitGenbutsuWitness::global()
        .accepts(h34, rc_o, genbutsu_mask, allow_chiitoi, allow_kokushi);
}

// Exact log-potential log a_i(h) for standard bag/tenpai seats and Primitive A2 additive
// Bag+Tenpai mixtures (Report #6 section 4.1-4.2):
//   - Standard bag/tenpai: theta^T h (with T(h) gate if tenpai_required),
//   - Shared-theta mixture: theta^T h + mix_b1 * 1_{T(h)},
//   - Two-branch mixture: logaddexp(mix_b0 + theta^T h, mix_b1 + theta_tenpai^T h) if T(h)
//                         else mix_b0 + theta^T h.
// Returns -inf if h34 violates tile counts/size or structural/support constraints.
inline double seat_log_potential(const SeatSpec& s, const u8 h34[kTileFaces]) noexcept {
    if (h34 == nullptr || s.rc_o < 0 || s.rc_o > kMaxConcealed) {
        return detail::kNegInf;
    }
    if (!detail::is_valid_theta_array(s.theta)) {
        return detail::kNegInf;
    }
    int tot = 0;
    for (int t = 0; t < kTileFaces; ++t) {
        if (h34[t] > 4U) {
            return detail::kNegInf;
        }
        tot += static_cast<int>(h34[t]);
    }
    if (tot != s.rc_o) {
        return detail::kNegInf;
    }
    if (s.use_tenpai_mixture) {
        if (!detail::is_valid_bias(s.mix_b1)) {
            return detail::kNegInf;
        }
        const bool is_t =
            HalfSuitGenbutsuWitness::global()
                .accepts(h34, s.rc_o, s.genbutsu_mask, s.allow_chiitoi, s.allow_kokushi);
        if (s.mix_shared_theta) {
            const double dot0 = detail::dot_theta_hand(s.theta, h34);
            if (!std::isfinite(dot0)) {
                return detail::kNegInf;
            }
            if (!is_t) {
                return dot0;
            }
            return std::isfinite(s.mix_b1) ? (dot0 + s.mix_b1) : detail::kNegInf;
        }
        if (!detail::is_valid_bias(s.mix_b0) || !detail::is_valid_theta_array(s.theta_tenpai)) {
            return detail::kNegInf;
        }
        const double dot0 = detail::dot_theta_hand(s.theta, h34);
        const double term0 =
            (std::isfinite(s.mix_b0) && std::isfinite(dot0)) ? (s.mix_b0 + dot0) : detail::kNegInf;
        if (!is_t) {
            return term0;
        }
        const double dot1 = detail::dot_theta_hand(s.theta_tenpai, h34);
        const double term1 =
            (std::isfinite(s.mix_b1) && std::isfinite(dot1)) ? (s.mix_b1 + dot1) : detail::kNegInf;
        return detail::logaddexp(term0, term1);
    }
    const double dot0 = detail::dot_theta_hand(s.theta, h34);
    if (!std::isfinite(dot0)) {
        return detail::kNegInf;
    }
    if (!s.tenpai_required) {
        return dot0;
    }
    if (!HalfSuitGenbutsuWitness::global()
             .accepts(h34, s.rc_o, s.genbutsu_mask, s.allow_chiitoi, s.allow_kokushi)) {
        return detail::kNegInf;
    }
    return dot0;
}

inline bool seat_accepts(const SeatSpec& spec, const u8 h34[kTileFaces]) noexcept {
    return std::isfinite(seat_log_potential(spec, h34));
}

struct SeatRootDpCache {
    bool valid = false;
    bool has_bag = false;
    bool has_tenpai = false;
    bool tenpai_provably_empty = false;
    int mode = 0;
    int rc_o = 0;
    u64 genbutsu_mask = 0ULL;
    bool allow_chiitoi = true;
    bool allow_kokushi = true;
    bool mix_shared_theta = true;
    bool include_copy_mult = true;
    double mix_b1 = 0.0;
    std::array<double, kTileFaces> theta{};
    std::array<double, kTileFaces> theta_tenpai{};
    u8 root_avail[kTileFaces] = {};
    BagRootDpCache bag{};
    MarkedRootDpCache tenpai{};
};

// Unified single-seat workspace automatically dispatching to:
//   - UnconstrainedBagWorkspace when !use_tenpai_mixture && !tenpai_required,
//   - fast 22.09 KiB UnifiedTenpaiDfaWorkspace when tenpai_required without genbutsu/toggles,
//   - MarkedGenbutsuWorkspace when genbutsu_mask != 0 or custom chiitoi/kokushi toggles
//     (automatically using L1-resident UnifiedTenpaiAutomaton per group with group_g_mask == 0),
//   - exact additive Bag+Tenpai mixture (kModeMixture, Report #6 section 4) when use_tenpai_mixture.
class SeatModelWorkspace {
public:
    bool prepare(
        const SeatSpec& spec,
        const u8 avail34[kTileFaces],
        bool include_copy_multiplicity = true
    ) {
        return prepare_with_automata(
            UnifiedTenpaiDfa::global(),
            MarkedGenbutsuAutomaton::global(),
            spec,
            avail34,
            include_copy_multiplicity
        );
    }

    void capture_root_cache(
        const UnifiedTenpaiDfa& fast_dfa,
        const MarkedGenbutsuAutomaton& marked_aut,
        const SeatSpec& spec,
        const u8 root_avail34[kTileFaces],
        bool include_copy_multiplicity,
        SeatRootDpCache& cache
    ) {
        cache.valid = false;
        cache.has_bag = false;
        cache.has_tenpai = false;
        cache.tenpai_provably_empty = false;
        cache.bag.valid = false;
        cache.tenpai.valid = false;
        const bool mode_matches_spec = spec.use_tenpai_mixture
            ? (mode_ == kModeMixture)
            : (!spec.tenpai_required ? (mode_ == kModeBag)
                                     : (mode_ == kModeFastTenpai || mode_ == kModeMarkedTenpai));
        if (mode_ == kModeNone || !mode_matches_spec || root_avail34 == nullptr) {
            return;
        }
        cache.mode = mode_;
        cache.rc_o = spec.rc_o;
        cache.genbutsu_mask = spec.genbutsu_mask;
        cache.allow_chiitoi = spec.allow_chiitoi;
        cache.allow_kokushi = spec.allow_kokushi;
        cache.mix_shared_theta = spec.mix_shared_theta;
        cache.include_copy_mult = include_copy_multiplicity;
        cache.mix_b1 = spec.mix_b1;
        cache.theta = spec.theta;
        cache.theta_tenpai = spec.theta_tenpai;
        for (int t = 0; t < kTileFaces; ++t) {
            cache.root_avail[t] = (root_avail34[t] > 4U) ? 4U : root_avail34[t];
        }

        if (mode_ == kModeBag) {
            bag_ws_.capture_root_cache(cache.bag);
            cache.has_bag = cache.bag.valid;
            cache.valid = cache.has_bag;
            return;
        }
        if (mode_ == kModeMarkedTenpai) {
            marked_ws_.capture_root_cache(cache.tenpai);
            cache.has_tenpai = cache.tenpai.valid;
            cache.valid = cache.has_tenpai;
            return;
        }
        if (mode_ == kModeFastTenpai) {
            if (marked_ws_.prepare(
                    marked_aut,
                    spec.rc_o,
                    root_avail34,
                    spec.theta,
                    spec.genbutsu_mask,
                    spec.allow_chiitoi,
                    spec.allow_kokushi,
                    include_copy_multiplicity,
                    &fast_dfa
                )) {
                marked_ws_.capture_root_cache(cache.tenpai);
                cache.has_tenpai = cache.tenpai.valid;
            }
            cache.valid = cache.has_tenpai;
            return;
        }
        if (mode_ == kModeMixture) {
            if (mix_bag_valid_) {
                bag_ws_.capture_root_cache(cache.bag);
                cache.has_bag = cache.bag.valid;
            }
            if (mix_tenpai_valid_) {
                if (mix_tenpai_submode_ == kModeMarkedTenpai) {
                    marked_ws_.capture_root_cache(cache.tenpai);
                    cache.has_tenpai = cache.tenpai.valid;
                } else if (mix_tenpai_submode_ == kModeFastTenpai) {
                    const std::array<double, kTileFaces>& theta_t =
                        spec.mix_shared_theta ? spec.theta : spec.theta_tenpai;
                    if (marked_ws_.prepare(
                            marked_aut,
                            spec.rc_o,
                            root_avail34,
                            theta_t,
                            spec.genbutsu_mask,
                            spec.allow_chiitoi,
                            spec.allow_kokushi,
                            include_copy_multiplicity,
                            &fast_dfa
                        )) {
                        marked_ws_.capture_root_cache(cache.tenpai);
                        cache.has_tenpai = cache.tenpai.valid;
                    }
                }
            } else if (
                std::isfinite(spec.mix_b1) && hydra3::v8_dfa::detail::is_valid_rc_o(spec.rc_o)
            ) {
                const std::array<double, kTileFaces>& theta_t =
                    spec.mix_shared_theta ? spec.theta : spec.theta_tenpai;
                bool theta_reasonable = true;
                for (int t = 0; t < kTileFaces; ++t) {
                    const double th = theta_t[static_cast<std::size_t>(t)];
                    if (std::isfinite(th) && std::fabs(th) >= 1.0e6) {
                        theta_reasonable = false;
                        break;
                    }
                }
                if (theta_reasonable) {
                    cache.tenpai_provably_empty = true;
                }
            }
            cache.valid = cache.has_bag || cache.has_tenpai || cache.tenpai_provably_empty;
        }
    }

    bool prepare_with_root_cache(
        const UnifiedTenpaiDfa& fast_dfa,
        const MarkedGenbutsuAutomaton& marked_aut,
        const SeatSpec& spec,
        const u8 avail34[kTileFaces],
        bool include_copy_multiplicity,
        const SeatRootDpCache& cache
    ) {
        if (!matches_root_cache(spec, include_copy_multiplicity, cache) || avail34 == nullptr) {
            return prepare_with_automata(
                fast_dfa,
                marked_aut,
                spec,
                avail34,
                include_copy_multiplicity
            );
        }
        mode_ = kModeNone;
        rc_o_ = 0;
        theta_shift_ = 0.0;
        fast_dfa_ = &fast_dfa;
        marked_aut_ = &marked_aut;
        mix_bag_valid_ = false;
        mix_tenpai_valid_ = false;
        mix_tenpai_submode_ = kModeNone;
        mix_log_z_bag_ = detail::kNegInf;
        mix_log_z_tenpai_ = detail::kNegInf;
        mix_log_z_total_ = detail::kNegInf;

        if (!detail::is_valid_theta_array(spec.theta)) {
            return false;
        }
        if (spec.use_tenpai_mixture) {
            return prepare_mixture_with_root_cache(
                fast_dfa,
                marked_aut,
                spec,
                avail34,
                include_copy_multiplicity,
                cache
            );
        }
        if (!spec.tenpai_required) {
            const bool ok = cache.has_bag
                ? bag_ws_.prepare_from_root_cache(
                      spec.rc_o,
                      avail34,
                      spec.theta,
                      include_copy_multiplicity,
                      cache.bag
                  )
                : bag_ws_.prepare(spec.rc_o, avail34, spec.theta, include_copy_multiplicity);
            if (!ok) {
                return false;
            }
            mode_ = kModeBag;
            rc_o_ = spec.rc_o;
            return true;
        }
        if (!hydra3::v8_dfa::detail::is_valid_rc_o(spec.rc_o)) {
            return false;
        }
        if (cache.has_tenpai) {
            if (!marked_ws_.prepare_from_root_cache(
                    marked_aut,
                    fast_dfa,
                    spec.rc_o,
                    avail34,
                    spec.theta,
                    spec.genbutsu_mask,
                    spec.allow_chiitoi,
                    spec.allow_kokushi,
                    include_copy_multiplicity,
                    cache.tenpai
                )) {
                return false;
            }
            mode_ = kModeMarkedTenpai;
            rc_o_ = spec.rc_o;
            return true;
        }
        return prepare_with_automata(
            fast_dfa,
            marked_aut,
            spec,
            avail34,
            include_copy_multiplicity
        );
    }

    bool prepare_with_automata(
        const UnifiedTenpaiDfa& fast_dfa,
        const MarkedGenbutsuAutomaton& marked_aut,
        const SeatSpec& spec,
        const u8 avail34[kTileFaces],
        bool include_copy_multiplicity = true
    ) {
        mode_ = kModeNone;
        rc_o_ = 0;
        theta_shift_ = 0.0;
        fast_dfa_ = &fast_dfa;
        marked_aut_ = &marked_aut;
        mix_bag_valid_ = false;
        mix_tenpai_valid_ = false;
        mix_tenpai_submode_ = kModeNone;
        mix_log_z_bag_ = detail::kNegInf;
        mix_log_z_tenpai_ = detail::kNegInf;
        mix_log_z_total_ = detail::kNegInf;

        if (avail34 == nullptr || !detail::is_valid_theta_array(spec.theta)) {
            return false;
        }
        if (spec.use_tenpai_mixture) {
            return prepare_mixture(fast_dfa, marked_aut, spec, avail34, include_copy_multiplicity);
        }
        if (!spec.tenpai_required) {
            if (!bag_ws_.prepare(spec.rc_o, avail34, spec.theta, include_copy_multiplicity)) {
                return false;
            }
            mode_ = kModeBag;
            rc_o_ = spec.rc_o;
            return true;
        }
        if (!hydra3::v8_dfa::detail::is_valid_rc_o(spec.rc_o)) {
            return false;
        }
        const bool use_fast = (spec.genbutsu_mask == 0ULL) &&
            (spec.rc_o != 13 || (spec.allow_chiitoi && spec.allow_kokushi)) &&
            !detail::theta_span_exceeds_odds_range(spec.theta, avail34);
        if (use_fast) {
            double shifted_odds[kTileFaces] = {};
            double shift = 0.0;
            if (!detail::shift_theta_to_odds(spec.theta, avail34, shifted_odds, shift)) {
                return false;
            }
            if (!fast_ws_.prepare(
                    fast_dfa,
                    spec.rc_o,
                    avail34,
                    shifted_odds,
                    include_copy_multiplicity
                )) {
                return false;
            }
            const double lz = fast_ws_.log_z_total();
            if (!std::isfinite(lz + static_cast<double>(spec.rc_o) * shift)) {
                return false;
            }
            mode_ = kModeFastTenpai;
            rc_o_ = spec.rc_o;
            theta_shift_ = shift;
            return true;
        }
        if (!marked_ws_.prepare(
                marked_aut,
                spec.rc_o,
                avail34,
                spec.theta,
                spec.genbutsu_mask,
                spec.allow_chiitoi,
                spec.allow_kokushi,
                include_copy_multiplicity,
                &fast_dfa
            )) {
            return false;
        }
        mode_ = kModeMarkedTenpai;
        rc_o_ = spec.rc_o;
        return true;
    }

    bool has_valid_hand() const noexcept {
        if (mode_ == kModeBag) {
            return bag_ws_.has_valid_hand();
        }
        if (mode_ == kModeFastTenpai) {
            return fast_ws_.has_valid_hand();
        }
        if (mode_ == kModeMarkedTenpai) {
            return marked_ws_.has_valid_hand();
        }
        if (mode_ == kModeMixture) {
            return std::isfinite(mix_log_z_total_);
        }
        return false;
    }

    double log_z_total() const noexcept {
        if (mode_ == kModeBag) {
            return bag_ws_.log_z_total();
        }
        if (mode_ == kModeFastTenpai) {
            const double lz = fast_ws_.log_z_total();
            return std::isfinite(lz) ? (lz + static_cast<double>(rc_o_) * theta_shift_)
                                     : detail::kNegInf;
        }
        if (mode_ == kModeMarkedTenpai) {
            return marked_ws_.log_z_total();
        }
        if (mode_ == kModeMixture) {
            return mix_log_z_total_;
        }
        return detail::kNegInf;
    }

    bool sample(u64& rng, u8 out_h34[kTileFaces], double* out_log_q_fb = nullptr) const noexcept {
        if (mode_ == kModeBag) {
            return bag_ws_.sample(rng, out_h34, out_log_q_fb);
        }
        if (mode_ == kModeFastTenpai) {
            return fast_ws_.sample(*fast_dfa_, rng, out_h34, out_log_q_fb);
        }
        if (mode_ == kModeMarkedTenpai) {
            return marked_ws_.sample(*marked_aut_, rng, out_h34, out_log_q_fb);
        }
        if (mode_ == kModeMixture) {
            return sample_mixture(rng, out_h34, out_log_q_fb);
        }
        return false;
    }

    double eval_log_q(const u8 h34[kTileFaces]) const noexcept {
        if (mode_ == kModeBag) {
            return bag_ws_.eval_log_q(h34);
        }
        if (mode_ == kModeFastTenpai) {
            return fast_ws_.eval_log_q(*fast_dfa_, h34);
        }
        if (mode_ == kModeMarkedTenpai) {
            return marked_ws_.eval_log_q(*marked_aut_, h34);
        }
        if (mode_ == kModeMixture) {
            return eval_log_q_mixture(h34);
        }
        return detail::kNegInf;
    }

    bool compute_face_marginals(double out_e_cnt[kTileFaces]) const noexcept {
        if (mode_ == kModeBag) {
            return bag_ws_.compute_face_marginals(out_e_cnt);
        }
        if (mode_ == kModeFastTenpai) {
            return fast_ws_.compute_face_marginals(*fast_dfa_, out_e_cnt);
        }
        if (mode_ == kModeMarkedTenpai) {
            return marked_ws_.compute_face_marginals(*marked_aut_, out_e_cnt);
        }
        if (mode_ == kModeMixture) {
            return compute_face_marginals_mixture(out_e_cnt);
        }
        return false;
    }

    bool is_mixture_mode() const noexcept {
        return mode_ == kModeMixture;
    }

    bool mix_bag_valid() const noexcept {
        return mode_ == kModeMixture && mix_bag_valid_;
    }

    bool mix_tenpai_valid() const noexcept {
        return mode_ == kModeMixture && mix_tenpai_valid_;
    }

    double mix_log_z_bag() const noexcept {
        return (mode_ == kModeMixture && mix_bag_valid_) ? mix_log_z_bag_ : detail::kNegInf;
    }

    double mix_log_z_tenpai() const noexcept {
        return (mode_ == kModeMixture && mix_tenpai_valid_) ? mix_log_z_tenpai_ : detail::kNegInf;
    }

    bool compute_mix_bag_marginals(double out_e_cnt[kTileFaces]) const noexcept {
        if (mode_ != kModeMixture || !mix_bag_valid_) {
            return false;
        }
        return bag_ws_.compute_face_marginals(out_e_cnt);
    }

    bool compute_mix_tenpai_marginals(double out_e_cnt[kTileFaces]) const noexcept {
        if (mode_ != kModeMixture || !mix_tenpai_valid_) {
            return false;
        }
        return compute_tenpai_sub_marginals(out_e_cnt);
    }

private:
    static constexpr int kModeNone = 0;
    static constexpr int kModeBag = 1;
    static constexpr int kModeFastTenpai = 2;
    static constexpr int kModeMarkedTenpai = 3;
    static constexpr int kModeMixture = 4;

    bool prepare_mixture(
        const UnifiedTenpaiDfa& fast_dfa,
        const MarkedGenbutsuAutomaton& marked_aut,
        const SeatSpec& spec,
        const u8 avail34[kTileFaces],
        bool include_copy_multiplicity
    ) {
        if (spec.rc_o < 0 || spec.rc_o > kMaxConcealed || !detail::is_valid_bias(spec.mix_b1)) {
            return false;
        }
        if (!spec.mix_shared_theta &&
            (!detail::is_valid_bias(spec.mix_b0) ||
             !detail::is_valid_theta_array(spec.theta_tenpai))) {
            return false;
        }

        mix_spec_ = spec;
        mix_include_copy_mult_ = include_copy_multiplicity;
        for (int t = 0; t < kTileFaces; ++t) {
            mix_avail_[t] = (avail34[t] > 4U) ? 4U : avail34[t];
        }

        if (spec.mix_shared_theta || std::isfinite(spec.mix_b0)) {
            if (bag_ws_.prepare(spec.rc_o, avail34, spec.theta, include_copy_multiplicity)) {
                mix_bag_valid_ = true;
                mix_log_z_bag_ = bag_ws_.log_z_total();
            }
        }

        const bool want_tenpai = hydra3::v8_dfa::detail::is_valid_rc_o(spec.rc_o) &&
            (spec.mix_shared_theta ? mix_bag_valid_ : std::isfinite(spec.mix_b1));
        if (want_tenpai) {
            const std::array<double, kTileFaces>& theta_t =
                spec.mix_shared_theta ? spec.theta : spec.theta_tenpai;
            const bool use_fast = (spec.genbutsu_mask == 0ULL) &&
                (spec.rc_o != 13 || (spec.allow_chiitoi && spec.allow_kokushi)) &&
                !detail::theta_span_exceeds_odds_range(theta_t, avail34);
            if (use_fast) {
                double shifted_odds[kTileFaces] = {};
                double shift = 0.0;
                if (detail::shift_theta_to_odds(theta_t, avail34, shifted_odds, shift) &&
                    fast_ws_.prepare(
                        fast_dfa,
                        spec.rc_o,
                        avail34,
                        shifted_odds,
                        include_copy_multiplicity
                    )) {
                    const double lz =
                        fast_ws_.log_z_total() + static_cast<double>(spec.rc_o) * shift;
                    if (std::isfinite(lz)) {
                        mix_tenpai_valid_ = true;
                        mix_tenpai_submode_ = kModeFastTenpai;
                        theta_shift_ = shift;
                        mix_log_z_tenpai_ = lz;
                    }
                }
            } else if (
                marked_ws_.prepare(
                    marked_aut,
                    spec.rc_o,
                    avail34,
                    theta_t,
                    spec.genbutsu_mask,
                    spec.allow_chiitoi,
                    spec.allow_kokushi,
                    include_copy_multiplicity,
                    &fast_dfa
                )
            ) {
                const double lz = marked_ws_.log_z_total();
                if (std::isfinite(lz)) {
                    mix_tenpai_valid_ = true;
                    mix_tenpai_submode_ = kModeMarkedTenpai;
                    mix_log_z_tenpai_ = lz;
                }
            }
        }

        if (!spec.mix_shared_theta) {
            const double lt0 = mix_bag_valid_ ? (spec.mix_b0 + mix_log_z_bag_) : detail::kNegInf;
            const double lt1 =
                mix_tenpai_valid_ ? (spec.mix_b1 + mix_log_z_tenpai_) : detail::kNegInf;
            mix_log_z_total_ = detail::logaddexp(lt0, lt1);
        } else {
            if (!mix_bag_valid_) {
                return false;
            }
            if (!mix_tenpai_valid_ || spec.mix_b1 == 0.0) {
                mix_log_z_total_ = mix_log_z_bag_;
            } else if (spec.mix_b1 > 0.0) {
                mix_log_z_total_ = detail::logaddexp(
                    mix_log_z_bag_,
                    detail::log_expm1_pos(spec.mix_b1) + mix_log_z_tenpai_
                );
            } else {
                const double diff = mix_log_z_tenpai_ - mix_log_z_bag_;
                if (diff >= detail::kSharedNegZeroNonTenpaiTol) {
                    mix_log_z_total_ = std::isfinite(spec.mix_b1)
                        ? (mix_log_z_tenpai_ + spec.mix_b1)
                        : detail::kNegInf;
                } else {
                    const double log_z_nontenpai = mix_log_z_bag_ + std::log(-std::expm1(diff));
                    const double log_z_tenpai_scaled = std::isfinite(spec.mix_b1)
                        ? (mix_log_z_tenpai_ + spec.mix_b1)
                        : detail::kNegInf;
                    mix_log_z_total_ = detail::logaddexp(log_z_nontenpai, log_z_tenpai_scaled);
                }
            }
        }
        if (!std::isfinite(mix_log_z_total_)) {
            return false;
        }
        mode_ = kModeMixture;
        rc_o_ = spec.rc_o;
        return true;
    }

    static bool matches_root_cache(
        const SeatSpec& spec,
        bool include_copy_multiplicity,
        const SeatRootDpCache& cache
    ) noexcept {
        if (!cache.valid || cache.rc_o != spec.rc_o || cache.genbutsu_mask != spec.genbutsu_mask ||
            cache.allow_chiitoi != spec.allow_chiitoi ||
            cache.allow_kokushi != spec.allow_kokushi ||
            cache.include_copy_mult != include_copy_multiplicity ||
            std::memcmp(&spec.mix_b1, &cache.mix_b1, sizeof(double)) != 0 ||
            std::memcmp(spec.theta.data(), cache.theta.data(), sizeof(double) * kTileFaces) != 0 ||
            std::memcmp(
                spec.theta_tenpai.data(),
                cache.theta_tenpai.data(),
                sizeof(double) * kTileFaces
            ) != 0) {
            return false;
        }
        if (spec.use_tenpai_mixture) {
            return cache.mode == kModeMixture && cache.mix_shared_theta == spec.mix_shared_theta;
        }
        if (!spec.tenpai_required) {
            return cache.mode == kModeBag;
        }
        return (cache.mode == kModeFastTenpai) || (cache.mode == kModeMarkedTenpai);
    }

    bool prepare_mixture_with_root_cache(
        const UnifiedTenpaiDfa& fast_dfa,
        const MarkedGenbutsuAutomaton& marked_aut,
        const SeatSpec& spec,
        const u8 avail34[kTileFaces],
        bool include_copy_multiplicity,
        const SeatRootDpCache& cache
    ) {
        if (!matches_root_cache(spec, include_copy_multiplicity, cache) || avail34 == nullptr) {
            return prepare_with_automata(
                fast_dfa,
                marked_aut,
                spec,
                avail34,
                include_copy_multiplicity
            );
        }
        if (spec.rc_o < 0 || spec.rc_o > kMaxConcealed || !detail::is_valid_bias(spec.mix_b1)) {
            return false;
        }
        if (!spec.mix_shared_theta &&
            (!detail::is_valid_bias(spec.mix_b0) ||
             !detail::is_valid_theta_array(spec.theta_tenpai))) {
            return false;
        }

        mix_spec_ = spec;
        mix_include_copy_mult_ = include_copy_multiplicity;
        bool is_subset_of_root = true;
        for (int t = 0; t < kTileFaces; ++t) {
            const u8 a = (avail34[t] > 4U) ? 4U : avail34[t];
            mix_avail_[t] = a;
            if (a > cache.root_avail[t]) {
                is_subset_of_root = false;
            }
        }

        if (spec.mix_shared_theta || std::isfinite(spec.mix_b0)) {
            const bool bag_ok = cache.has_bag
                ? bag_ws_.prepare_from_root_cache(
                      spec.rc_o,
                      avail34,
                      spec.theta,
                      include_copy_multiplicity,
                      cache.bag
                  )
                : bag_ws_.prepare(spec.rc_o, avail34, spec.theta, include_copy_multiplicity);
            if (bag_ok) {
                mix_bag_valid_ = true;
                mix_log_z_bag_ = bag_ws_.log_z_total();
            }
        }

        const bool skip_empty_tenpai = is_subset_of_root && cache.tenpai_provably_empty;
        const bool want_tenpai = !skip_empty_tenpai &&
            hydra3::v8_dfa::detail::is_valid_rc_o(spec.rc_o) &&
            (spec.mix_shared_theta ? mix_bag_valid_ : std::isfinite(spec.mix_b1));
        if (want_tenpai) {
            const std::array<double, kTileFaces>& theta_t =
                spec.mix_shared_theta ? spec.theta : spec.theta_tenpai;
            if (cache.has_tenpai) {
                if (marked_ws_.prepare_from_root_cache(
                        marked_aut,
                        fast_dfa,
                        spec.rc_o,
                        avail34,
                        theta_t,
                        spec.genbutsu_mask,
                        spec.allow_chiitoi,
                        spec.allow_kokushi,
                        include_copy_multiplicity,
                        cache.tenpai
                    )) {
                    const double lz = marked_ws_.log_z_total();
                    if (std::isfinite(lz)) {
                        mix_tenpai_valid_ = true;
                        mix_tenpai_submode_ = kModeMarkedTenpai;
                        mix_log_z_tenpai_ = lz;
                    }
                }
            } else if (
                marked_ws_.prepare(
                    marked_aut,
                    spec.rc_o,
                    avail34,
                    theta_t,
                    spec.genbutsu_mask,
                    spec.allow_chiitoi,
                    spec.allow_kokushi,
                    include_copy_multiplicity,
                    &fast_dfa
                )
            ) {
                const double lz = marked_ws_.log_z_total();
                if (std::isfinite(lz)) {
                    mix_tenpai_valid_ = true;
                    mix_tenpai_submode_ = kModeMarkedTenpai;
                    mix_log_z_tenpai_ = lz;
                }
            }
        }

        if (!spec.mix_shared_theta) {
            const double lt0 = mix_bag_valid_ ? (spec.mix_b0 + mix_log_z_bag_) : detail::kNegInf;
            const double lt1 =
                mix_tenpai_valid_ ? (spec.mix_b1 + mix_log_z_tenpai_) : detail::kNegInf;
            mix_log_z_total_ = detail::logaddexp(lt0, lt1);
        } else {
            if (!mix_bag_valid_) {
                return false;
            }
            if (!mix_tenpai_valid_ || spec.mix_b1 == 0.0) {
                mix_log_z_total_ = mix_log_z_bag_;
            } else if (spec.mix_b1 > 0.0) {
                mix_log_z_total_ = detail::logaddexp(
                    mix_log_z_bag_,
                    detail::log_expm1_pos(spec.mix_b1) + mix_log_z_tenpai_
                );
            } else {
                const double diff = mix_log_z_tenpai_ - mix_log_z_bag_;
                if (diff >= detail::kSharedNegZeroNonTenpaiTol) {
                    mix_log_z_total_ = std::isfinite(spec.mix_b1)
                        ? (mix_log_z_tenpai_ + spec.mix_b1)
                        : detail::kNegInf;
                } else {
                    const double log_z_nontenpai = mix_log_z_bag_ + std::log(-std::expm1(diff));
                    const double log_z_tenpai_scaled = std::isfinite(spec.mix_b1)
                        ? (mix_log_z_tenpai_ + spec.mix_b1)
                        : detail::kNegInf;
                    mix_log_z_total_ = detail::logaddexp(log_z_nontenpai, log_z_tenpai_scaled);
                }
            }
        }
        if (!std::isfinite(mix_log_z_total_)) {
            return false;
        }
        mode_ = kModeMixture;
        rc_o_ = spec.rc_o;
        return true;
    }

    bool sample_tenpai_sub(u64& rng, u8 out_h34[kTileFaces]) const noexcept {
        if (mix_tenpai_submode_ == kModeFastTenpai) {
            return fast_ws_.sample(*fast_dfa_, rng, out_h34, nullptr);
        }
        if (mix_tenpai_submode_ == kModeMarkedTenpai) {
            return marked_ws_.sample(*marked_aut_, rng, out_h34, nullptr);
        }
        return false;
    }

    bool compute_tenpai_sub_marginals(double out_e_cnt[kTileFaces]) const noexcept {
        if (mix_tenpai_submode_ == kModeFastTenpai) {
            return fast_ws_.compute_face_marginals(*fast_dfa_, out_e_cnt);
        }
        if (mix_tenpai_submode_ == kModeMarkedTenpai) {
            return marked_ws_.compute_face_marginals(*marked_aut_, out_e_cnt);
        }
        return false;
    }

    double eval_log_q_mixture(const u8 h34[kTileFaces]) const noexcept {
        if (h34 == nullptr || !std::isfinite(mix_log_z_total_)) {
            return detail::kNegInf;
        }
        int tot = 0;
        double log_mult = 0.0;
        for (int t = 0; t < kTileFaces; ++t) {
            const u8 c = h34[t];
            if (c > mix_avail_[t]) {
                return detail::kNegInf;
            }
            tot += static_cast<int>(c);
            if (mix_include_copy_mult_ && c > 0U) {
                log_mult += hydra3::v8_dfa::detail::kLogBinom[mix_avail_[t]][c];
            }
        }
        if (tot != rc_o_) {
            return detail::kNegInf;
        }
        const double lp = seat_log_potential(mix_spec_, h34);
        if (!std::isfinite(lp)) {
            return detail::kNegInf;
        }
        return lp + log_mult - mix_log_z_total_;
    }

    bool sample_mixture(u64& rng, u8 out_h34[kTileFaces], double* out_log_q_fb) const noexcept {
        if (out_h34 == nullptr || !std::isfinite(mix_log_z_total_)) {
            return false;
        }
        bool ok = false;
        if (!mix_spec_.mix_shared_theta) {
            if (!mix_tenpai_valid_) {
                ok = bag_ws_.sample(rng, out_h34, nullptr);
            } else if (!mix_bag_valid_) {
                ok = sample_tenpai_sub(rng, out_h34);
            } else {
                const double pi_1 =
                    std::exp((mix_spec_.mix_b1 + mix_log_z_tenpai_) - mix_log_z_total_);
                const double u = hydra3::v8_dfa::detail::uniform_unit(rng);
                ok = (u < pi_1) ? sample_tenpai_sub(rng, out_h34)
                                : bag_ws_.sample(rng, out_h34, nullptr);
            }
        } else if (mix_spec_.mix_b1 >= 0.0) {
            if (!mix_tenpai_valid_ || mix_spec_.mix_b1 == 0.0) {
                ok = bag_ws_.sample(rng, out_h34, nullptr);
            } else {
                const double p_bonus = std::exp(
                    detail::log_expm1_pos(mix_spec_.mix_b1) + mix_log_z_tenpai_ - mix_log_z_total_
                );
                const double u = hydra3::v8_dfa::detail::uniform_unit(rng);
                ok = (u < p_bonus) ? sample_tenpai_sub(rng, out_h34)
                                   : bag_ws_.sample(rng, out_h34, nullptr);
            }
        } else {
            if (!mix_tenpai_valid_) {
                ok = bag_ws_.sample(rng, out_h34, nullptr);
            } else if ((mix_log_z_tenpai_ - mix_log_z_bag_) >= detail::kSharedNegZeroNonTenpaiTol) {
                ok = sample_tenpai_sub(rng, out_h34);
            } else {
                const double keep_prob =
                    std::isfinite(mix_spec_.mix_b1) ? std::exp(mix_spec_.mix_b1) : 0.0;
                constexpr int kMaxNegRetries = 1000000;
                for (int att = 0; att < kMaxNegRetries; ++att) {
                    if (!bag_ws_.sample(rng, out_h34, nullptr)) {
                        return false;
                    }
                    const bool is_t = HalfSuitGenbutsuWitness::global().accepts(
                        out_h34,
                        mix_spec_.rc_o,
                        mix_spec_.genbutsu_mask,
                        mix_spec_.allow_chiitoi,
                        mix_spec_.allow_kokushi
                    );
                    if (!is_t ||
                        (keep_prob > 0.0 &&
                         hydra3::v8_dfa::detail::uniform_unit(rng) < keep_prob)) {
                        ok = true;
                        break;
                    }
                }
            }
        }
        if (!ok) {
            return false;
        }
        if (out_log_q_fb != nullptr) {
            *out_log_q_fb = eval_log_q_mixture(out_h34);
        }
        return true;
    }

    bool compute_face_marginals_mixture(double out_e_cnt[kTileFaces]) const noexcept {
        if (out_e_cnt == nullptr || !std::isfinite(mix_log_z_total_)) {
            return false;
        }
        if (!mix_spec_.mix_shared_theta) {
            if (!mix_tenpai_valid_) {
                return bag_ws_.compute_face_marginals(out_e_cnt);
            }
            if (!mix_bag_valid_) {
                return compute_tenpai_sub_marginals(out_e_cnt);
            }
            double e_bag[kTileFaces] = {};
            double e_t[kTileFaces] = {};
            if (!bag_ws_.compute_face_marginals(e_bag) || !compute_tenpai_sub_marginals(e_t)) {
                return false;
            }
            const double pi_0 = std::exp((mix_spec_.mix_b0 + mix_log_z_bag_) - mix_log_z_total_);
            const double pi_1 = std::exp((mix_spec_.mix_b1 + mix_log_z_tenpai_) - mix_log_z_total_);
            for (int f = 0; f < kTileFaces; ++f) {
                out_e_cnt[f] = pi_0 * e_bag[f] + pi_1 * e_t[f];
            }
            return true;
        }
        if (!mix_tenpai_valid_ || mix_spec_.mix_b1 == 0.0) {
            return bag_ws_.compute_face_marginals(out_e_cnt);
        }
        double e_bag[kTileFaces] = {};
        double e_t[kTileFaces] = {};
        if (!bag_ws_.compute_face_marginals(e_bag) || !compute_tenpai_sub_marginals(e_t)) {
            return false;
        }
        if (mix_spec_.mix_b1 > 0.0) {
            const double w_bag = std::exp(mix_log_z_bag_ - mix_log_z_total_);
            const double w_bonus = std::exp(
                detail::log_expm1_pos(mix_spec_.mix_b1) + mix_log_z_tenpai_ - mix_log_z_total_
            );
            for (int f = 0; f < kTileFaces; ++f) {
                out_e_cnt[f] = w_bag * e_bag[f] + w_bonus * e_t[f];
            }
            return true;
        }
        if ((mix_log_z_tenpai_ - mix_log_z_bag_) >= detail::kSharedNegZeroNonTenpaiTol) {
            for (int f = 0; f < kTileFaces; ++f) {
                out_e_cnt[f] = e_t[f];
            }
            return true;
        }
        const double w_bag = std::exp(mix_log_z_bag_ - mix_log_z_total_);
        const double one_minus_eb =
            std::isfinite(mix_spec_.mix_b1) ? (-std::expm1(mix_spec_.mix_b1)) : 1.0;
        const double w_neg = one_minus_eb * std::exp(mix_log_z_tenpai_ - mix_log_z_total_);
        for (int f = 0; f < kTileFaces; ++f) {
            const double val = w_bag * e_bag[f] - w_neg * e_t[f];
            out_e_cnt[f] = (val > 0.0) ? val : 0.0;
        }
        return true;
    }

    int mode_ = kModeNone;
    int rc_o_ = 0;
    double theta_shift_ = 0.0;
    const UnifiedTenpaiDfa* fast_dfa_ = nullptr;
    const MarkedGenbutsuAutomaton* marked_aut_ = nullptr;
    SeatSpec mix_spec_{};
    u8 mix_avail_[kTileFaces] = {};
    bool mix_include_copy_mult_ = true;
    bool mix_bag_valid_ = false;
    bool mix_tenpai_valid_ = false;
    int mix_tenpai_submode_ = kModeNone;
    double mix_log_z_bag_ = detail::kNegInf;
    double mix_log_z_tenpai_ = detail::kNegInf;
    double mix_log_z_total_ = detail::kNegInf;
    UnconstrainedBagWorkspace bag_ws_{};
    hydra3::v8_dfa::UnifiedTenpaiDfaWorkspace fast_ws_{};
    MarkedGenbutsuWorkspace marked_ws_{};
};

// Exact single-seat mixture pseudolikelihood loss & analytical gradients (Report #6 §4.1-§4.2):
//   - Two-branch: grad_b0 = pi_0 - rho_0, grad_b1 = pi_1 - rho_1,
//                 grad_theta0 = pi_0 * E_bag[H] - rho_0 * h*,
//                 grad_theta1 = pi_1 * E_T[H] - rho_1 * h*.
//   - Shared-theta: grad_b0 = 0, grad_b1 = P(T | r) - 1_{T(h*)},
//                   grad_theta0 = E_mix[H] - h*, grad_theta1 = 0.
struct SeatMixturePlGrad {
    double nll = 0.0;
    double pi_tenpai_branch = 0.0;
    double rho_tenpai_branch = 0.0;
    double grad_b0 = 0.0;
    double grad_b1 = 0.0;
    std::array<double, kTileFaces> grad_theta0{};
    std::array<double, kTileFaces> grad_theta1{};
    bool valid = false;
};

inline bool eval_seat_mixture_pl_grad(
    const UnifiedTenpaiDfa& fast_dfa,
    const MarkedGenbutsuAutomaton& marked_aut,
    const SeatSpec& seat,
    const u8 r34[kTileFaces],
    const u8 h_true34[kTileFaces],
    SeatModelWorkspace& ws,
    SeatMixturePlGrad& out
) {
    out = SeatMixturePlGrad{};
    if (r34 == nullptr || h_true34 == nullptr) {
        return false;
    }
    if (!ws.prepare_with_automata(fast_dfa, marked_aut, seat, r34, true)) {
        return false;
    }
    const double log_q = ws.eval_log_q(h_true34);
    if (!std::isfinite(log_q)) {
        return false;
    }
    out.nll = -log_q;

    if (seat.use_tenpai_mixture && !seat.mix_shared_theta) {
        const double lzt = ws.log_z_total();
        const double pi_0 =
            ws.mix_bag_valid() ? std::exp((seat.mix_b0 + ws.mix_log_z_bag()) - lzt) : 0.0;
        const double pi_1 =
            ws.mix_tenpai_valid() ? std::exp((seat.mix_b1 + ws.mix_log_z_tenpai()) - lzt) : 0.0;

        const bool is_t = HalfSuitGenbutsuWitness::global().accepts(
            h_true34,
            seat.rc_o,
            seat.genbutsu_mask,
            seat.allow_chiitoi,
            seat.allow_kokushi
        );
        const double dot0 = detail::dot_theta_hand(seat.theta, h_true34);
        const double term0 = (std::isfinite(seat.mix_b0) && std::isfinite(dot0))
            ? (seat.mix_b0 + dot0)
            : detail::kNegInf;
        const double dot1 =
            is_t ? detail::dot_theta_hand(seat.theta_tenpai, h_true34) : detail::kNegInf;
        const double term1 = (is_t && std::isfinite(seat.mix_b1) && std::isfinite(dot1))
            ? (seat.mix_b1 + dot1)
            : detail::kNegInf;
        const double log_a = detail::logaddexp(term0, term1);
        const double rho_0 = std::isfinite(term0) ? std::exp(term0 - log_a) : 0.0;
        const double rho_1 = std::isfinite(term1) ? std::exp(term1 - log_a) : 0.0;

        double e_bag[kTileFaces] = {};
        double e_tenpai[kTileFaces] = {};
        if (ws.mix_bag_valid() && !ws.compute_mix_bag_marginals(e_bag)) {
            return false;
        }
        if (ws.mix_tenpai_valid() && !ws.compute_mix_tenpai_marginals(e_tenpai)) {
            return false;
        }
        out.pi_tenpai_branch = pi_1;
        out.rho_tenpai_branch = rho_1;
        out.grad_b0 = pi_0 - rho_0;
        out.grad_b1 = pi_1 - rho_1;
        for (int f = 0; f < kTileFaces; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            const double hf = static_cast<double>(h_true34[f]);
            out.grad_theta0[fi] = pi_0 * e_bag[f] - rho_0 * hf;
            out.grad_theta1[fi] = pi_1 * e_tenpai[f] - rho_1 * hf;
        }
        out.valid = true;
        return true;
    }

    if (seat.use_tenpai_mixture && seat.mix_shared_theta) {
        const bool is_t = HalfSuitGenbutsuWitness::global().accepts(
            h_true34,
            seat.rc_o,
            seat.genbutsu_mask,
            seat.allow_chiitoi,
            seat.allow_kokushi
        );
        double p_t = 0.0;
        if (ws.mix_tenpai_valid() && std::isfinite(seat.mix_b1)) {
            if (seat.mix_b1 < 0.0 && ws.mix_bag_valid() &&
                (ws.mix_log_z_tenpai() - ws.mix_log_z_bag()) >=
                    detail::kSharedNegZeroNonTenpaiTol) {
                p_t = 1.0;
            } else {
                p_t = std::exp((seat.mix_b1 + ws.mix_log_z_tenpai()) - ws.log_z_total());
                if (p_t < 0.0) {
                    p_t = 0.0;
                } else if (p_t > 1.0) {
                    p_t = 1.0;
                }
            }
        }
        double e_mix[kTileFaces] = {};
        if (!ws.compute_face_marginals(e_mix)) {
            return false;
        }
        out.pi_tenpai_branch = p_t;
        out.rho_tenpai_branch = is_t ? 1.0 : 0.0;
        out.grad_b0 = 0.0;
        out.grad_b1 = p_t - (is_t ? 1.0 : 0.0);
        for (int f = 0; f < kTileFaces; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            out.grad_theta0[fi] = e_mix[f] - static_cast<double>(h_true34[f]);
            out.grad_theta1[fi] = 0.0;
        }
        out.valid = true;
        return true;
    }

    double e_cnt[kTileFaces] = {};
    if (!ws.compute_face_marginals(e_cnt)) {
        return false;
    }
    out.pi_tenpai_branch = seat.tenpai_required ? 1.0 : 0.0;
    out.rho_tenpai_branch = seat.tenpai_required ? 1.0 : 0.0;
    out.grad_b0 = 0.0;
    out.grad_b1 = 0.0;
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        out.grad_theta0[fi] = e_cnt[f] - static_cast<double>(h_true34[f]);
        out.grad_theta1[fi] = 0.0;
    }
    out.valid = true;
    return true;
}

class JointDfaWorkspace {
public:
    SeatModelWorkspace& seat(int idx) noexcept {
        assert(idx >= 0 && idx < kOpponents);
        return seats_[static_cast<std::size_t>(idx)];
    }

    const SeatModelWorkspace& seat(int idx) const noexcept {
        assert(idx >= 0 && idx < kOpponents);
        return seats_[static_cast<std::size_t>(idx)];
    }

private:
    std::array<SeatModelWorkspace, kOpponents> seats_{};
};

// Exact unnormalized joint log-target:
//   log gamma(H) = sum_f log(c_f! / (w_f! * h0_f! * h1_f! * h2_f!)) + sum_i log a_i(h_i)
// Returns -inf if conservation or any seat predicate/potential fails.
inline double eval_joint_log_target(
    const JointTableSpec& spec,
    const std::array<std::array<u8, kTileFaces>, kOpponents>& hands
) noexcept {
    if (!detail::is_valid_supply(spec.supply)) {
        return detail::kNegInf;
    }
    double log_pot = 0.0;
    for (int i = 0; i < kOpponents; ++i) {
        const double lp = seat_log_potential(
            spec.seats[static_cast<std::size_t>(i)],
            hands[static_cast<std::size_t>(i)].data()
        );
        if (!std::isfinite(lp)) {
            return detail::kNegInf;
        }
        log_pot += lp;
    }
    double log_mult = 0.0;
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        const u8 c = spec.supply[fi];
        const u8 h0 = hands[0][fi];
        const u8 h1 = hands[1][fi];
        const u8 h2 = hands[2][fi];
        const int used = static_cast<int>(h0) + static_cast<int>(h1) + static_cast<int>(h2);
        if (used > static_cast<int>(c)) {
            return detail::kNegInf;
        }
        const u8 w = static_cast<u8>(static_cast<int>(c) - used);
        log_mult += detail::kLogFact[c] - detail::kLogFact[w] - detail::kLogFact[h0] -
            detail::kLogFact[h1] - detail::kLogFact[h2];
    }
    return log_mult + log_pot;
}

// Evaluates exact sequential proposal probability log_q_seq and exact partition-ratio weights
// (log_Z0_c, log_Z1_r1, log_Z2_r2, log_R, log_weight) for a given conserved 3-seat world H
// under the specified seat order (Theorems 71 & 73).
inline bool eval_3seat_sequential_stats(
    const JointTableSpec& spec,
    const std::array<std::array<u8, kTileFaces>, kOpponents>& hands,
    JointDfaWorkspace& ws,
    JointWorldSample& out,
    const std::array<u8, kOpponents>& order = {0U, 1U, 2U}
) {
    out = JointWorldSample{};
    out.seat_order = order;
    if (!detail::is_valid_supply(spec.supply) || !detail::is_valid_order(order)) {
        return false;
    }

    const int s0 = static_cast<int>(order[0]);
    const int s1 = static_cast<int>(order[1]);
    const int s2 = static_cast<int>(order[2]);

    std::array<u8, kTileFaces> r0 = spec.supply;
    std::array<u8, kTileFaces> r1{};
    std::array<u8, kTileFaces> r2{};
    std::array<u8, kTileFaces> w{};
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        const u8 h0 = hands[static_cast<std::size_t>(s0)][fi];
        const u8 h1 = hands[static_cast<std::size_t>(s1)][fi];
        const u8 h2 = hands[static_cast<std::size_t>(s2)][fi];
        if (static_cast<int>(h0) + static_cast<int>(h1) + static_cast<int>(h2) >
            static_cast<int>(r0[fi])) {
            return false;
        }
        r1[fi] = static_cast<u8>(r0[fi] - h0);
        r2[fi] = static_cast<u8>(r1[fi] - h1);
        w[fi] = static_cast<u8>(r2[fi] - h2);
    }

    if (!ws.seat(0).prepare(spec.seats[static_cast<std::size_t>(s0)], r0.data(), true)) {
        return false;
    }
    const double lq0 = ws.seat(0).eval_log_q(hands[static_cast<std::size_t>(s0)].data());
    if (!std::isfinite(lq0)) {
        return false;
    }
    const double lz0 = ws.seat(0).log_z_total();

    if (!ws.seat(1).prepare(spec.seats[static_cast<std::size_t>(s1)], r1.data(), true)) {
        return false;
    }
    const double lq1 = ws.seat(1).eval_log_q(hands[static_cast<std::size_t>(s1)].data());
    if (!std::isfinite(lq1)) {
        return false;
    }
    const double lz1 = ws.seat(1).log_z_total();

    if (!ws.seat(2).prepare(spec.seats[static_cast<std::size_t>(s2)], r2.data(), true)) {
        return false;
    }
    const double lq2 = ws.seat(2).eval_log_q(hands[static_cast<std::size_t>(s2)].data());
    if (!std::isfinite(lq2)) {
        return false;
    }
    const double lz2 = ws.seat(2).log_z_total();

    out.hands = hands;
    out.wall = w;
    out.log_Z0_c = lz0;
    out.log_Z1_r1 = lz1;
    out.log_Z2_r2 = lz2;
    out.log_R = lz1 + lz2;
    out.log_q_seq = lq0 + lq1 + lq2;
    out.log_weight = lz0 + out.log_R;
    out.valid = true;
    out.seq_stats_valid = true;
    return true;
}

// Exact Sequential 3-Seat DFA Sampler (Theorems 71 & 73):
// Samples h_s0 ~ q_s0(. | c), h_s1 ~ q_s1(. | c - h_s0), h_s2 ~ q_s2(. | c - h_s0 - h_s1)
// with include_copy_multiplicity = true, returning exact scalar partition-ratio
// log_R = log_Z1_r1 + log_Z2_r2 and exact importance log-weight log_Z0_c + log_R.
inline bool sample_3seat_sequential(
    const JointTableSpec& spec,
    JointDfaWorkspace& ws,
    u64& rng,
    JointWorldSample& out,
    const std::array<u8, kOpponents>& order = {0U, 1U, 2U}
) {
    out = JointWorldSample{};
    out.seat_order = order;
    if (!detail::is_valid_supply(spec.supply) || !detail::is_valid_order(order)) {
        return false;
    }

    const int s0 = static_cast<int>(order[0]);
    const int s1 = static_cast<int>(order[1]);
    const int s2 = static_cast<int>(order[2]);

    if (!ws.seat(0).prepare(spec.seats[static_cast<std::size_t>(s0)], spec.supply.data(), true)) {
        return false;
    }
    double lq0 = 0.0;
    if (!ws.seat(0).sample(rng, out.hands[static_cast<std::size_t>(s0)].data(), &lq0)) {
        return false;
    }
    const double lz0 = ws.seat(0).log_z_total();

    std::array<u8, kTileFaces> r1{};
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        r1[fi] = static_cast<u8>(spec.supply[fi] - out.hands[static_cast<std::size_t>(s0)][fi]);
    }
    if (!ws.seat(1).prepare(spec.seats[static_cast<std::size_t>(s1)], r1.data(), true)) {
        return false;
    }
    double lq1 = 0.0;
    if (!ws.seat(1).sample(rng, out.hands[static_cast<std::size_t>(s1)].data(), &lq1)) {
        return false;
    }
    const double lz1 = ws.seat(1).log_z_total();

    std::array<u8, kTileFaces> r2{};
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        r2[fi] = static_cast<u8>(r1[fi] - out.hands[static_cast<std::size_t>(s1)][fi]);
    }
    if (!ws.seat(2).prepare(spec.seats[static_cast<std::size_t>(s2)], r2.data(), true)) {
        return false;
    }
    double lq2 = 0.0;
    if (!ws.seat(2).sample(rng, out.hands[static_cast<std::size_t>(s2)].data(), &lq2)) {
        return false;
    }
    const double lz2 = ws.seat(2).log_z_total();

    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        out.wall[fi] = static_cast<u8>(r2[fi] - out.hands[static_cast<std::size_t>(s2)][fi]);
    }
    out.log_Z0_c = lz0;
    out.log_Z1_r1 = lz1;
    out.log_Z2_r2 = lz2;
    out.log_R = lz1 + lz2;
    out.log_q_seq = lq0 + lq1 + lq2;
    out.log_weight = lz0 + out.log_R;
    out.valid = true;
    out.seq_stats_valid = true;
    return true;
}

// Exact valid upper bound log e_{rc_o}(top remaining_copies physical tiles of supply) >= log Z_i(r)
// for every reservoir r <= supply with sum(r) == remaining_copies (Report #4 section 3).
// Guaranteed mathematically >= log Z_i(r) for both tenpai and unconstrained seats.
inline double compute_esym_top_copies_log_bound(
    const SeatSpec& seat,
    const std::array<u8, kTileFaces>& supply,
    int remaining_copies
) noexcept {
    if (seat.use_tenpai_mixture) {
        if (!detail::is_valid_bias(seat.mix_b1)) {
            return detail::kNegInf;
        }
        SeatSpec bag_only = seat;
        bag_only.use_tenpai_mixture = false;
        bag_only.tenpai_required = false;
        if (seat.mix_shared_theta) {
            const double b_bag =
                compute_esym_top_copies_log_bound(bag_only, supply, remaining_copies);
            if (!std::isfinite(b_bag)) {
                return detail::kNegInf;
            }
            return (seat.mix_b1 > 0.0) ? (b_bag + seat.mix_b1) : b_bag;
        }
        if (!detail::is_valid_bias(seat.mix_b0)) {
            return detail::kNegInf;
        }
        double lu0 = detail::kNegInf;
        if (std::isfinite(seat.mix_b0)) {
            const double b0 = compute_esym_top_copies_log_bound(bag_only, supply, remaining_copies);
            if (std::isfinite(b0)) {
                lu0 = seat.mix_b0 + b0;
            }
        }
        double lu1 = detail::kNegInf;
        if (std::isfinite(seat.mix_b1) && hydra3::v8_dfa::detail::is_valid_rc_o(seat.rc_o)) {
            SeatSpec tenpai_only = seat;
            tenpai_only.use_tenpai_mixture = false;
            tenpai_only.tenpai_required = true;
            tenpai_only.theta = seat.theta_tenpai;
            const double b1 =
                compute_esym_top_copies_log_bound(tenpai_only, supply, remaining_copies);
            if (std::isfinite(b1)) {
                lu1 = seat.mix_b1 + b1;
            }
        }
        return detail::logaddexp(lu0, lu1);
    }
    if (seat.rc_o == 0) {
        return 0.0;
    }
    if (seat.rc_o < 0 || seat.rc_o > kMaxConcealed || remaining_copies < seat.rc_o) {
        return detail::kNegInf;
    }
    if (!detail::is_valid_supply(supply) || !detail::is_valid_theta_array(seat.theta)) {
        return detail::kNegInf;
    }
    double copies[kTileFaces * 4];
    int n_copies = 0;
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        const u8 c = supply[fi];
        const double th = seat.theta[fi];
        if (c > 0U && std::isfinite(th)) {
            for (u8 k = 0U; k < c; ++k) {
                copies[n_copies++] = th;
            }
        }
    }
    const int pool = (n_copies < remaining_copies) ? n_copies : remaining_copies;
    if (pool < seat.rc_o) {
        return detail::kNegInf;
    }
    std::sort(copies, copies + n_copies, std::greater<double>());

    double log_dp[kMaxConcealed + 1];
    log_dp[0] = 0.0;
    for (int m = 1; m <= seat.rc_o; ++m) {
        log_dp[m] = detail::kNegInf;
    }
    for (int j = 0; j < pool; ++j) {
        const double th = copies[j];
        const int mmax = ((j + 1) < seat.rc_o) ? (j + 1) : seat.rc_o;
        for (int m = mmax; m >= 1; --m) {
            if (log_dp[m - 1] > detail::kNegInf) {
                log_dp[m] = detail::logaddexp(log_dp[m], log_dp[m - 1] + th);
            }
        }
    }
    return log_dp[seat.rc_o];
}

// Exact Global Rejection Sampler (Theorem 73(b)-(c)):
// Draws exact independent samples from P_joint(H) using upper bounds log_U1 >= log Z1(r1)
// and log_U2 >= log Z2(r2). Pre-prepares seat 0 on full supply once and applies exact
// early rejection after seat 1 when log(u) > log_Z1_r1 - log_U1.
inline bool sample_3seat_exact_rejection(
    const JointTableSpec& spec,
    JointDfaWorkspace& ws,
    u64& rng,
    RejectionSampleResult& out,
    u64 max_attempts = 1000000ULL,
    bool use_tight_bound = true,
    const std::array<u8, kOpponents>& order = {0U, 1U, 2U}
) {
    out = RejectionSampleResult{};
    if (!detail::is_valid_supply(spec.supply) || !detail::is_valid_order(order) ||
        max_attempts == 0ULL) {
        return false;
    }

    const int s0 = static_cast<int>(order[0]);
    const int s1 = static_cast<int>(order[1]);
    const int s2 = static_cast<int>(order[2]);
    const auto u0 = static_cast<std::size_t>(s0);
    const auto u1 = static_cast<std::size_t>(s1);
    const auto u2 = static_cast<std::size_t>(s2);

    int total_supply = 0;
    for (int f = 0; f < kTileFaces; ++f) {
        total_supply += static_cast<int>(spec.supply[static_cast<std::size_t>(f)]);
    }
    const int rem1 = total_supply - spec.seats[u0].rc_o;
    const int rem2 = rem1 - spec.seats[u1].rc_o;
    if (rem2 < spec.seats[u2].rc_o) {
        return false;
    }

    if (!ws.seat(1).prepare(spec.seats[u1], spec.supply.data(), true)) {
        return false;
    }
    const double log_Z1_c = ws.seat(1).log_z_total();
    if (!ws.seat(2).prepare(spec.seats[u2], spec.supply.data(), true)) {
        return false;
    }
    const double log_Z2_c = ws.seat(2).log_z_total();

    double log_U1 = log_Z1_c;
    double log_U2 = log_Z2_c;
    if (use_tight_bound) {
        const double b1 = compute_esym_top_copies_log_bound(spec.seats[u1], spec.supply, rem1);
        const double b2 = compute_esym_top_copies_log_bound(spec.seats[u2], spec.supply, rem2);
        if (b1 < log_U1) {
            log_U1 = b1;
        }
        if (b2 < log_U2) {
            log_U2 = b2;
        }
    }
    if (!std::isfinite(log_U1) || !std::isfinite(log_U2)) {
        return false;
    }
    out.log_U1 = log_U1;
    out.log_U2 = log_U2;

    if (!ws.seat(0).prepare(spec.seats[u0], spec.supply.data(), true)) {
        return false;
    }
    const double log_Z0_c = ws.seat(0).log_z_total();

    std::array<u8, kTileFaces> r1{};
    std::array<u8, kTileFaces> r2{};
    for (u64 att = 0ULL; att < max_attempts; ++att) {
        ++out.attempts;
        JointWorldSample cand{};
        cand.seat_order = order;

        double lq0 = 0.0;
        if (!ws.seat(0).sample(rng, cand.hands[u0].data(), &lq0)) {
            ++out.dead_ends;
            continue;
        }
        for (int f = 0; f < kTileFaces; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            r1[fi] = static_cast<u8>(spec.supply[fi] - cand.hands[u0][fi]);
        }
        if (!ws.seat(1).prepare(spec.seats[u1], r1.data(), true)) {
            ++out.dead_ends;
            continue;
        }
        const double log_Z1_r1 = ws.seat(1).log_z_total();
        const double log_a1 = log_Z1_r1 - log_U1;
        assert(log_a1 <= 1.0e-9);

        const double u_acc = hydra3::v8_dfa::detail::uniform_unit(rng);
        const double log_u = (u_acc > 0.0) ? std::log(u_acc) : detail::kNegInf;
        if (log_u > log_a1 + 1.0e-11) {
            continue;
        }

        double lq1 = 0.0;
        if (!ws.seat(1).sample(rng, cand.hands[u1].data(), &lq1)) {
            ++out.dead_ends;
            continue;
        }
        for (int f = 0; f < kTileFaces; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            r2[fi] = static_cast<u8>(r1[fi] - cand.hands[u1][fi]);
        }
        if (!ws.seat(2).prepare(spec.seats[u2], r2.data(), true)) {
            ++out.dead_ends;
            continue;
        }
        const double log_Z2_r2 = ws.seat(2).log_z_total();
        const double log_a2 = log_Z2_r2 - log_U2;
        assert(log_a2 <= 1.0e-9);
        const double log_acc = log_a1 + log_a2;
        if (log_u > log_acc) {
            continue;
        }

        double lq2 = 0.0;
        if (!ws.seat(2).sample(rng, cand.hands[u2].data(), &lq2)) {
            ++out.dead_ends;
            continue;
        }
        for (int f = 0; f < kTileFaces; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            cand.wall[fi] = static_cast<u8>(r2[fi] - cand.hands[u2][fi]);
        }
        cand.log_Z0_c = log_Z0_c;
        cand.log_Z1_r1 = log_Z1_r1;
        cand.log_Z2_r2 = log_Z2_r2;
        cand.log_R = log_Z1_r1 + log_Z2_r2;
        cand.log_q_seq = lq0 + lq1 + lq2;
        cand.log_weight = log_Z0_c + cand.log_R;
        cand.valid = true;
        cand.seq_stats_valid = true;

        out.sample = cand;
        out.accepted = true;
        return true;
    }
    return false;
}

// Exact Independent Metropolis-Hastings step (Theorem 73(d)):
// Proposes fresh sequential H' under `order` and accepts with probability
// min(1, exp(log_R(H') - log_R(H))). Zero envelope bound required.
// Automatically refreshes current.log_R if current came from Gibbs or another seat order.
inline bool indep_mh_3seat_step(
    const JointTableSpec& spec,
    JointDfaWorkspace& ws,
    u64& rng,
    JointWorldSample& current,
    const std::array<u8, kOpponents>& order = {0U, 1U, 2U}
) {
    if (!current.valid || !detail::is_valid_order(order)) {
        return false;
    }
    if (!current.seq_stats_valid || current.seat_order != order) {
        JointWorldSample refreshed{};
        if (!eval_3seat_sequential_stats(spec, current.hands, ws, refreshed, order)) {
            return false;
        }
        current = refreshed;
    }

    JointWorldSample prop{};
    if (!sample_3seat_sequential(spec, ws, rng, prop, order)) {
        return false;
    }

    const double log_alpha = prop.log_R - current.log_R;
    if (log_alpha >= 0.0) {
        current = prop;
        return true;
    }
    const double u = hydra3::v8_dfa::detail::uniform_unit(rng);
    if (u == 0.0 || std::log(u) < log_alpha) {
        current = prop;
        return true;
    }
    return false;
}

// Exact Blocked Hand-vs-Wall Gibbs update for one opponent seat (Theorem 72):
// Merges seat `seat_idx` with wall r_f = h_{i,f} + w_f, redraws exact conditional
// h_i' ~ P(h_i | H_{-i}, I) with include_copy_multiplicity = true, and sets w_f = r_f - h'_{i,f}.
inline bool gibbs_update_seat_hand_vs_wall(
    const JointTableSpec& spec,
    int seat_idx,
    JointDfaWorkspace& ws,
    u64& rng,
    JointWorldSample& state
) {
    if (!state.valid || seat_idx < 0 || seat_idx >= kOpponents) {
        return false;
    }
    const auto si = static_cast<std::size_t>(seat_idx);
    std::array<u8, kTileFaces> reservoir{};
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        const int r = static_cast<int>(state.hands[si][fi]) + static_cast<int>(state.wall[fi]);
        if (r > 4) {
            return false;
        }
        reservoir[fi] = static_cast<u8>(r);
    }

    if (!ws.seat(seat_idx).prepare(spec.seats[si], reservoir.data(), true)) {
        return false;
    }
    std::array<u8, kTileFaces> h_new{};
    if (!ws.seat(seat_idx).sample(rng, h_new.data(), nullptr)) {
        return false;
    }
    state.hands[si] = h_new;
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        state.wall[fi] = static_cast<u8>(reservoir[fi] - h_new[fi]);
    }
    state.seq_stats_valid = false;
    state.log_q_seq = detail::kNegInf;
    if (state.tilted_plan_tag != 0ULL) {
        if (state.seat_order[0] == static_cast<u8>(seat_idx)) {
            state.tilted_dirty_mask = static_cast<u8>(state.tilted_dirty_mask | 3U);
        } else if (state.seat_order[1] == static_cast<u8>(seat_idx)) {
            state.tilted_dirty_mask = static_cast<u8>(state.tilted_dirty_mask | 2U);
        }
    }
    return true;
}

// Exact 3-Seat Blocked Hand-vs-Wall Gibbs sweep (Theorem 72):
// Updates all 3 opponent seats against the residual wall in fixed or uniformly random order.
inline bool gibbs_sweep_hand_vs_wall(
    const JointTableSpec& spec,
    JointDfaWorkspace& ws,
    u64& rng,
    JointWorldSample& state,
    bool randomize_order = false
) {
    if (!state.valid) {
        return false;
    }
    std::array<int, kOpponents> perm = {0, 1, 2};
    if (randomize_order) {
        static constexpr int kPerms[6][3] = {
            {0, 1, 2},
            {0, 2, 1},
            {1, 0, 2},
            {1, 2, 0},
            {2, 0, 1},
            {2, 1, 0},
        };
        const u64 idx = hydra3::v8_dfa::detail::splitmix64_next(rng) % 6ULL;
        perm[0] = kPerms[idx][0];
        perm[1] = kPerms[idx][1];
        perm[2] = kPerms[idx][2];
    }
    bool any_ok = true;
    for (int k = 0; k < kOpponents; ++k) {
        if (!gibbs_update_seat_hand_vs_wall(
                spec,
                perm[static_cast<std::size_t>(k)],
                ws,
                rng,
                state
            )) {
            any_ok = false;
        }
    }
    return any_ok;
}

// Exact Maximum Pseudolikelihood (L_PL) loss & analytical gradient (Report #4 section 5):
// Given a conserved ground-truth table (h_0, h_1, h_2, w = c - sum_i h_i), merges each seat i
// with w and computes exact nll_pl = -sum_i log P_theta(h_i | H_{-i}, I) and exact gradient
// grad_theta[i][f] = E_{q_i}[H_{i,f} | H_{-i}] - h_{i,f}.
inline bool eval_3seat_pseudolikelihood_grad(
    const JointTableSpec& spec,
    const std::array<std::array<u8, kTileFaces>, kOpponents>& hands,
    JointDfaWorkspace& ws,
    PseudolikelihoodResult& out
) {
    out = PseudolikelihoodResult{};
    if (!detail::is_valid_supply(spec.supply)) {
        return false;
    }

    std::array<u8, kTileFaces> wall{};
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        const int used = static_cast<int>(hands[0][fi]) + static_cast<int>(hands[1][fi]) +
            static_cast<int>(hands[2][fi]);
        if (used > static_cast<int>(spec.supply[fi])) {
            return false;
        }
        wall[fi] = static_cast<u8>(static_cast<int>(spec.supply[fi]) - used);
    }

    double total_nll = 0.0;
    for (int i = 0; i < kOpponents; ++i) {
        const auto si = static_cast<std::size_t>(i);
        std::array<u8, kTileFaces> reservoir{};
        for (int f = 0; f < kTileFaces; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            reservoir[fi] = static_cast<u8>(hands[si][fi] + wall[fi]);
        }
        if (!ws.seat(i).prepare(spec.seats[si], reservoir.data(), true)) {
            return false;
        }
        const double log_p = ws.seat(i).eval_log_q(hands[si].data());
        if (!std::isfinite(log_p)) {
            return false;
        }
        if (!ws.seat(i).compute_face_marginals(out.expected_counts[si].data())) {
            return false;
        }
        out.seat_nll[si] = -log_p;
        total_nll += -log_p;
        for (int f = 0; f < kTileFaces; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            out.grad_theta[si][fi] =
                out.expected_counts[si][fi] - static_cast<double>(hands[si][fi]);
        }
    }
    out.nll_pl = total_nll;
    out.valid = true;
    return true;
}

namespace detail {

inline u64 mix_u64(u64 h, u64 v) noexcept {
    h ^= v + 0x9E3779B97F4A7C15ULL + (h << 6U) + (h >> 2U);
    return h;
}

inline u64 mix_double(u64 h, double x) noexcept {
    return mix_u64(h, std::bit_cast<u64>(x));
}

inline double compute_bag_max_sum_deletion_bound_linear(
    const SeatSpec& seat,
    const std::array<u8, kTileFaces>& supply,
    const bool theta_ok[kTileFaces],
    const double w_dk[kTileFaces][5][5],
    const double inv_p_pow[kTileFaces][5],
    int k_del
) {
    const int rc_o = seat.rc_o;
    const std::size_t cols = static_cast<std::size_t>(k_del + 1);
    const std::size_t sz = static_cast<std::size_t>(rc_o + 1) * cols;
    std::vector<double> b_prev(sz, 0.0);
    std::vector<double> b_curr(sz, 0.0);
    b_prev[0] = 1.0;

    int prev_l = 0;
    for (int f = 0; f < kTileFaces; ++f) {
        const int cf = static_cast<int>(supply[static_cast<std::size_t>(f)]);
        const int curr_l = (prev_l + cf < k_del) ? (prev_l + cf) : k_del;
        const bool th_ok = theta_ok[f];

        for (int t = 0; t <= rc_o; ++t) {
            double* const row = b_curr.data() + static_cast<std::size_t>(t) * cols;
            std::memset(row, 0, static_cast<std::size_t>(curr_l + 1) * sizeof(double));
        }

        for (int ep = 0; ep <= prev_l; ++ep) {
            const int dmax = (cf < (k_del - ep)) ? cf : (k_del - ep);
            for (int d = 0; d <= dmax; ++d) {
                const int ell = ep + d;
                const int kmax_d = th_ok ? (cf - d) : 0;
                const double inv_pd = inv_p_pow[f][d];
                for (int t = 0; t <= rc_o; ++t) {
                    double s =
                        b_prev[static_cast<std::size_t>(t) * cols + static_cast<std::size_t>(ep)];
                    const int khi = (kmax_d < t) ? kmax_d : t;
                    for (int k = 1; k <= khi; ++k) {
                        s += b_prev
                                 [static_cast<std::size_t>(t - k) * cols +
                                  static_cast<std::size_t>(ep)] *
                            w_dk[f][d][k];
                    }
                    const double cand = inv_pd * s;
                    double& dst =
                        b_curr[static_cast<std::size_t>(t) * cols + static_cast<std::size_t>(ell)];
                    if (cand > dst) {
                        dst = cand;
                    }
                }
            }
        }
        b_prev.swap(b_curr);
        prev_l = curr_l;
    }
    return b_prev[static_cast<std::size_t>(rc_o) * cols + static_cast<std::size_t>(k_del)];
}

inline double compute_bag_max_sum_deletion_bound_log(
    const SeatSpec& seat,
    const std::array<u8, kTileFaces>& supply,
    const bool theta_ok[kTileFaces],
    const double log_w_dk[kTileFaces][5][5],
    const double neg_lp[kTileFaces],
    int k_del
) {
    const int rc_o = seat.rc_o;
    const std::size_t cols = static_cast<std::size_t>(k_del + 1);
    const std::size_t sz = static_cast<std::size_t>(rc_o + 1) * cols;
    std::vector<double> b_prev(sz, kNegInf);
    std::vector<double> b_curr(sz, kNegInf);
    b_prev[0] = 0.0;

    int prev_l = 0;
    for (int f = 0; f < kTileFaces; ++f) {
        const int cf = static_cast<int>(supply[static_cast<std::size_t>(f)]);
        const int curr_l = (prev_l + cf < k_del) ? (prev_l + cf) : k_del;
        const bool th_ok = theta_ok[f];

        for (int t = 0; t <= rc_o; ++t) {
            double* const row = b_curr.data() + static_cast<std::size_t>(t) * cols;
            for (int ell = 0; ell <= curr_l; ++ell) {
                row[ell] = kNegInf;
            }
        }

        for (int ep = 0; ep <= prev_l; ++ep) {
            const int dmax = (cf < (k_del - ep)) ? cf : (k_del - ep);
            for (int d = 0; d <= dmax; ++d) {
                const int ell = ep + d;
                const int kmax_d = th_ok ? (cf - d) : 0;
                const double d_nlp = static_cast<double>(d) * neg_lp[f];
                for (int t = 0; t <= rc_o; ++t) {
                    double s =
                        b_prev[static_cast<std::size_t>(t) * cols + static_cast<std::size_t>(ep)];
                    const int khi = (kmax_d < t) ? kmax_d : t;
                    for (int k = 1; k <= khi; ++k) {
                        const double prev_v = b_prev
                            [static_cast<std::size_t>(t - k) * cols + static_cast<std::size_t>(ep)];
                        const double lw = log_w_dk[f][d][k];
                        if (prev_v > kNegInf && lw > kNegInf) {
                            s = logaddexp(s, prev_v + lw);
                        }
                    }
                    if (s > kNegInf) {
                        const double cand = d_nlp + s;
                        double& dst = b_curr
                            [static_cast<std::size_t>(t) * cols + static_cast<std::size_t>(ell)];
                        if (cand > dst) {
                            dst = cand;
                        }
                    }
                }
            }
        }
        b_prev.swap(b_curr);
        prev_l = curr_l;
    }
    return b_prev[static_cast<std::size_t>(rc_o) * cols + static_cast<std::size_t>(k_del)];
}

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

// Certified Max-Sum Deletion-Budget Envelope (Report #5 section 12, Theorem 95):
// Computes a mathematically certified upper bound
//   log_U >= max_{0 <= d <= supply, sum_f d_f == k_del} [ log Z_seat(supply - d) - sum_f d_f * log_p[f] ]
// for unconstrained bag seats, base 4-block tenpai+Kokushi DFA seats, marked genbutsu DFA seats,
// and additive Bag+Tenpai mixture seats.
// Uses shifted linear-space DP on the fast path and exact log-space fallback on extreme potentials.
inline double compute_max_sum_deletion_bound(
    const SeatSpec& seat,
    const std::array<u8, kTileFaces>& supply,
    const std::array<double, kTileFaces>& log_p,
    int k_del
) {
    if (seat.use_tenpai_mixture) {
        if (!detail::is_valid_bias(seat.mix_b1)) {
            return detail::kNegInf;
        }
        SeatSpec bag_only = seat;
        bag_only.use_tenpai_mixture = false;
        bag_only.tenpai_required = false;
        if (seat.mix_shared_theta) {
            const double lu_bag = compute_max_sum_deletion_bound(bag_only, supply, log_p, k_del);
            if (!std::isfinite(lu_bag)) {
                return detail::kNegInf;
            }
            if (!(seat.mix_b1 > 0.0) || !hydra3::v8_dfa::detail::is_valid_rc_o(seat.rc_o)) {
                return lu_bag;
            }
            SeatSpec tenpai_only = seat;
            tenpai_only.use_tenpai_mixture = false;
            tenpai_only.tenpai_required = true;
            const double lu_t = compute_max_sum_deletion_bound(tenpai_only, supply, log_p, k_del);
            if (!std::isfinite(lu_t)) {
                return lu_bag;
            }
            return detail::logaddexp(lu_bag, detail::log_expm1_pos(seat.mix_b1) + lu_t);
        }
        if (!detail::is_valid_bias(seat.mix_b0)) {
            return detail::kNegInf;
        }
        double lu0 = detail::kNegInf;
        if (std::isfinite(seat.mix_b0)) {
            const double b0 = compute_max_sum_deletion_bound(bag_only, supply, log_p, k_del);
            if (std::isfinite(b0)) {
                lu0 = seat.mix_b0 + b0;
            }
        }
        double lu1 = detail::kNegInf;
        if (std::isfinite(seat.mix_b1) && hydra3::v8_dfa::detail::is_valid_rc_o(seat.rc_o)) {
            SeatSpec tenpai_only = seat;
            tenpai_only.use_tenpai_mixture = false;
            tenpai_only.tenpai_required = true;
            tenpai_only.theta = seat.theta_tenpai;
            const double b1 = compute_max_sum_deletion_bound(tenpai_only, supply, log_p, k_del);
            if (std::isfinite(b1)) {
                lu1 = seat.mix_b1 + b1;
            }
        }
        return detail::logaddexp(lu0, lu1);
    }
    if (!detail::is_valid_supply(supply) || !detail::is_valid_theta_array(seat.theta)) {
        return detail::kNegInf;
    }
    if (seat.rc_o < 0 || seat.rc_o > kMaxConcealed || k_del < 0) {
        return detail::kNegInf;
    }
    if (seat.tenpai_required && !hydra3::v8_dfa::detail::is_valid_rc_o(seat.rc_o)) {
        return detail::kNegInf;
    }

    int total_supply = 0;
    int usable_tiles = 0;
    bool theta_ok[kTileFaces] = {};
    double neg_lp[kTileFaces] = {};
    double th_min = detail::kPosInf;
    double th_max = detail::kNegInf;
    double nlp_min = detail::kPosInf;
    double nlp_max = detail::kNegInf;

    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        const u8 cf = supply[fi];
        total_supply += static_cast<int>(cf);
        if (cf > 0U) {
            if (!std::isfinite(log_p[fi])) {
                return detail::kNegInf;
            }
            const double nlp = -log_p[fi];
            neg_lp[f] = nlp;
            if (nlp < nlp_min) {
                nlp_min = nlp;
            }
            if (nlp > nlp_max) {
                nlp_max = nlp;
            }
            const double th = seat.theta[fi];
            if (std::isfinite(th)) {
                theta_ok[f] = true;
                usable_tiles += static_cast<int>(cf);
                if (th < th_min) {
                    th_min = th;
                }
                if (th > th_max) {
                    th_max = th;
                }
            }
        }
    }

    if (k_del + seat.rc_o > total_supply) {
        return detail::kNegInf;
    }
    if (seat.rc_o == 0) {
        if (k_del == 0) {
            return 0.0;
        }
        double copies[kTileFaces * 4];
        int n_copies = 0;
        for (int f = 0; f < kTileFaces; ++f) {
            const u8 cf = supply[static_cast<std::size_t>(f)];
            for (u8 c = 0U; c < cf; ++c) {
                copies[n_copies++] = neg_lp[f];
            }
        }
        std::sort(copies, copies + n_copies, std::greater<double>());
        double sum = 0.0;
        for (int i = 0; i < k_del; ++i) {
            sum += copies[i];
        }
        return sum;
    }
    if (usable_tiles < seat.rc_o || !std::isfinite(th_max)) {
        return detail::kNegInf;
    }

    const double theta_shift = 0.5 * (th_min + th_max);
    const double nlp_shift = (k_del > 0) ? (0.5 * (nlp_min + nlp_max)) : 0.0;
    const double half_th = 0.5 * (th_max - th_min);
    const double half_nlp = (k_del > 0) ? (0.5 * (nlp_max - nlp_min)) : 0.0;
    const double worst_log_mag =
        static_cast<double>(seat.rc_o) * half_th + static_cast<double>(k_del) * half_nlp + 45.0;

    const bool use_base_dfa = seat.tenpai_required && (seat.genbutsu_mask == 0ULL) &&
        (seat.rc_o != 13 || (seat.allow_chiitoi && seat.allow_kokushi));

    int blk_sup[4] = {};
    int blk_lmax[4] = {};
    for (int m = 0; m < 3; ++m) {
        int s = 0;
        for (int r = 0; r < kSuitRanks; ++r) {
            s += static_cast<int>(supply[static_cast<std::size_t>(m * 9 + r)]);
        }
        blk_sup[m] = s;
        blk_lmax[m] = (k_del < s) ? k_del : s;
    }
    {
        int s = 0;
        for (int h = 0; h < kHonorFaces; ++h) {
            s += static_cast<int>(supply[static_cast<std::size_t>(27 + h)]);
        }
        blk_sup[3] = s;
        blk_lmax[3] = (k_del < s) ? k_del : s;
    }

    if (worst_log_mag < 520.0) {
        double w_dk[kTileFaces][5][5] = {};
        double inv_p_pow[kTileFaces][5] = {};
        double neg_lp_shifted[kTileFaces] = {};
        bool fast_weights_ok = true;

        for (int f = 0; f < kTileFaces; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            const int cf = static_cast<int>(supply[fi]);
            const double nlp_s = (cf > 0) ? (neg_lp[f] - nlp_shift) : 0.0;
            neg_lp_shifted[f] = nlp_s;
            inv_p_pow[f][0] = 1.0;
            if (cf > 0) {
                const double ip1 = std::exp(nlp_s);
                if (!std::isfinite(ip1) || ip1 <= 0.0) {
                    fast_weights_ok = false;
                    break;
                }
                double ip = ip1;
                for (int d = 1; d <= cf; ++d) {
                    inv_p_pow[f][d] = ip;
                    if (!std::isfinite(ip) || ip <= 0.0) {
                        fast_weights_ok = false;
                        break;
                    }
                    if (d < cf) {
                        ip *= ip1;
                    }
                }
                if (!fast_weights_ok) {
                    break;
                }
            }

            double b_pow[5] = {1.0, 0.0, 0.0, 0.0, 0.0};
            if (theta_ok[f]) {
                const double b1 = std::exp(seat.theta[fi] - theta_shift);
                if (!std::isfinite(b1) || b1 <= 0.0) {
                    fast_weights_ok = false;
                    break;
                }
                double bp = b1;
                for (int k = 1; k <= cf; ++k) {
                    b_pow[k] = bp;
                    if (!std::isfinite(bp) || bp <= 0.0) {
                        fast_weights_ok = false;
                        break;
                    }
                    if (k < cf) {
                        bp *= b1;
                    }
                }
                if (!fast_weights_ok) {
                    break;
                }
            }
            for (int d = 0; d <= cf; ++d) {
                const int rem = cf - d;
                w_dk[f][d][0] = 1.0;
                if (theta_ok[f]) {
                    for (int k = 1; k <= rem; ++k) {
                        w_dk[f][d][k] = hydra3::v8_dfa::detail::kBinom[rem][k] * b_pow[k];
                    }
                }
            }
        }

        if (fast_weights_ok) {
            double u_hat = 0.0;
            if (!seat.tenpai_required) {
                u_hat = detail::compute_bag_max_sum_deletion_bound_linear(
                    seat,
                    supply,
                    theta_ok,
                    w_dk,
                    inv_p_pow,
                    k_del
                );
            } else if (use_base_dfa) {
                const auto& dfa = hydra3::v8_dfa::UnifiedTenpaiAutomaton::global();
                std::vector<double> blk_term[4];
                for (int m = 0; m < 3; ++m) {
                    detail::compute_base_block_max_sum_linear(
                        dfa.suit(),
                        supply.data() + m * 9,
                        theta_ok + m * 9,
                        w_dk + m * 9,
                        inv_p_pow + m * 9,
                        seat.rc_o,
                        blk_lmax[m],
                        blk_term[m]
                    );
                }
                detail::compute_base_block_max_sum_linear(
                    dfa.honor(),
                    supply.data() + 27,
                    theta_ok + 27,
                    w_dk + 27,
                    inv_p_pow + 27,
                    seat.rc_o,
                    blk_lmax[3],
                    blk_term[3]
                );
                const double u_sc = detail::combine_4block_max_sum_base_linear(
                    dfa,
                    blk_term,
                    blk_lmax,
                    blk_sup,
                    seat.rc_o,
                    k_del
                );
                const double u_kk = detail::compute_kokushi_max_sum_linear(
                    seat,
                    supply,
                    theta_ok,
                    w_dk,
                    inv_p_pow,
                    neg_lp_shifted,
                    k_del
                );
                u_hat = u_sc + u_kk;
            } else {
                const auto& mdfa = MarkedGenbutsuAutomaton::global();
                std::vector<double> blk_term[4];
                for (int m = 0; m < 3; ++m) {
                    const u16 gm = static_cast<u16>(
                        (seat.genbutsu_mask >> static_cast<unsigned>(m * 9)) & 0x1FFU
                    );
                    detail::compute_marked_block_max_sum_linear(
                        mdfa.suit(),
                        supply.data() + m * 9,
                        theta_ok + m * 9,
                        w_dk + m * 9,
                        inv_p_pow + m * 9,
                        gm,
                        seat.rc_o,
                        blk_lmax[m],
                        blk_term[m]
                    );
                }
                const u16 hgm = static_cast<u16>((seat.genbutsu_mask >> 27U) & 0x7FU);
                detail::compute_marked_block_max_sum_linear(
                    mdfa.honor(),
                    supply.data() + 27,
                    theta_ok + 27,
                    w_dk + 27,
                    inv_p_pow + 27,
                    hgm,
                    seat.rc_o,
                    blk_lmax[3],
                    blk_term[3]
                );
                const double u_sc = detail::combine_4block_max_sum_marked_linear(
                    mdfa,
                    blk_term,
                    blk_lmax,
                    blk_sup,
                    seat.rc_o,
                    seat.allow_chiitoi,
                    k_del
                );
                const double u_kk = detail::compute_kokushi_max_sum_linear(
                    seat,
                    supply,
                    theta_ok,
                    w_dk,
                    inv_p_pow,
                    neg_lp_shifted,
                    k_del
                );
                u_hat = u_sc + u_kk;
            }

            if (std::isfinite(u_hat) && u_hat >= 1.0e-200 && u_hat <= 1.0e+200) {
                return std::log(u_hat) + static_cast<double>(seat.rc_o) * theta_shift +
                    static_cast<double>(k_del) * nlp_shift;
            }
            if (u_hat == 0.0 && worst_log_mag < 250.0) {
                return detail::kNegInf;
            }
        }
    }

    // Overflow/underflow-proof exact log-space fallback.
    double log_w_dk[kTileFaces][5][5];
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        const int cf = static_cast<int>(supply[fi]);
        for (int d = 0; d <= 4; ++d) {
            log_w_dk[f][d][0] = 0.0;
            for (int k = 1; k <= 4; ++k) {
                if (d <= cf && theta_ok[f] && k <= (cf - d)) {
                    log_w_dk[f][d][k] = static_cast<double>(k) * seat.theta[fi] +
                        hydra3::v8_dfa::detail::kLogBinom[cf - d][k];
                } else {
                    log_w_dk[f][d][k] = detail::kNegInf;
                }
            }
        }
    }

    if (!seat.tenpai_required) {
        return detail::compute_bag_max_sum_deletion_bound_log(
            seat,
            supply,
            theta_ok,
            log_w_dk,
            neg_lp,
            k_del
        );
    }
    if (use_base_dfa) {
        const auto& dfa = hydra3::v8_dfa::UnifiedTenpaiAutomaton::global();
        std::vector<double> blk_term[4];
        for (int m = 0; m < 3; ++m) {
            detail::compute_base_block_max_sum_log(
                dfa.suit(),
                supply.data() + m * 9,
                theta_ok + m * 9,
                log_w_dk + m * 9,
                neg_lp + m * 9,
                seat.rc_o,
                blk_lmax[m],
                blk_term[m]
            );
        }
        detail::compute_base_block_max_sum_log(
            dfa.honor(),
            supply.data() + 27,
            theta_ok + 27,
            log_w_dk + 27,
            neg_lp + 27,
            seat.rc_o,
            blk_lmax[3],
            blk_term[3]
        );
        const double lu_sc = detail::combine_4block_max_sum_base_log(
            dfa,
            blk_term,
            blk_lmax,
            blk_sup,
            seat.rc_o,
            k_del
        );
        const double lu_kk =
            detail::compute_kokushi_max_sum_log(seat, supply, theta_ok, log_w_dk, neg_lp, k_del);
        return detail::logaddexp(lu_sc, lu_kk);
    }

    const auto& mdfa = MarkedGenbutsuAutomaton::global();
    std::vector<double> blk_term[4];
    for (int m = 0; m < 3; ++m) {
        const u16 gm =
            static_cast<u16>((seat.genbutsu_mask >> static_cast<unsigned>(m * 9)) & 0x1FFU);
        detail::compute_marked_block_max_sum_log(
            mdfa.suit(),
            supply.data() + m * 9,
            theta_ok + m * 9,
            log_w_dk + m * 9,
            neg_lp + m * 9,
            gm,
            seat.rc_o,
            blk_lmax[m],
            blk_term[m]
        );
    }
    const u16 hgm = static_cast<u16>((seat.genbutsu_mask >> 27U) & 0x7FU);
    detail::compute_marked_block_max_sum_log(
        mdfa.honor(),
        supply.data() + 27,
        theta_ok + 27,
        log_w_dk + 27,
        neg_lp + 27,
        hgm,
        seat.rc_o,
        blk_lmax[3],
        blk_term[3]
    );
    const double lu_sc = detail::combine_4block_max_sum_marked_log(
        mdfa,
        blk_term,
        blk_lmax,
        blk_sup,
        seat.rc_o,
        seat.allow_chiitoi,
        k_del
    );
    const double lu_kk =
        detail::compute_kokushi_max_sum_log(seat, supply, theta_ok, log_w_dk, neg_lp, k_del);
    return detail::logaddexp(lu_sc, lu_kk);
}

// Root-level Scarcity-Price Tilted Sequential Plan (Report #5 sections 10-12, Thms 92 & 94).
// Prepared ONCE per search root in reverse seat order (s2 -> s1 -> s0); caches the prepared
// first-seat tilted workspace (seat0_ws) and optional certified max-sum rejection envelopes.
struct ScarcityPlan {
    std::array<u8, kOpponents> order = {0U, 1U, 2U};
    std::array<u8, kTileFaces> supply{};
    double delta = 0.05;

    std::array<double, kTileFaces> mu_1{};
    std::array<double, kTileFaces> mu_2{};
    std::array<double, kTileFaces> p1{};
    std::array<double, kTileFaces> p2{};
    std::array<double, kTileFaces> log_p1{};
    std::array<double, kTileFaces> log_p2{};

    SeatSpec seat0_tilted{};
    SeatSpec seat1_tilted{};
    SeatSpec seat2_orig{};
    SeatModelWorkspace seat0_ws{};

    double log_A0_c = detail::kNegInf;
    double log_A1_c = detail::kNegInf;
    double log_Z2_c = detail::kNegInf;

    double log_U1 = detail::kNegInf;
    double log_U2 = detail::kNegInf;
    bool envelope_valid = false;

    u64 plan_tag = 0ULL;
    bool valid = false;
};

namespace detail {

inline u64 hash_scarcity_plan(const ScarcityPlan& plan) noexcept {
    auto mix_seat_meta = [](u64 h, const SeatSpec& s) noexcept -> u64 {
        const u64 flags = (s.tenpai_required ? 1ULL : 0ULL) | (s.allow_chiitoi ? 2ULL : 0ULL) |
            (s.allow_kokushi ? 4ULL : 0ULL) | (s.use_tenpai_mixture ? 8ULL : 0ULL) |
            (s.mix_shared_theta ? 16ULL : 0ULL);
        h = mix_u64(h, static_cast<u64>(s.rc_o));
        h = mix_u64(h, flags);
        h = mix_u64(h, s.genbutsu_mask);
        if (s.use_tenpai_mixture) {
            h = mix_double(h, s.mix_b0);
            h = mix_double(h, s.mix_b1);
        }
        return h;
    };
    u64 h = 0xD1B54A32D192ED03ULL;
    for (int i = 0; i < kOpponents; ++i) {
        h = mix_u64(h, static_cast<u64>(plan.order[static_cast<std::size_t>(i)]));
    }
    h = mix_double(h, plan.delta);
    h = mix_double(h, plan.log_A0_c);
    h = mix_double(h, plan.log_A1_c);
    h = mix_double(h, plan.log_Z2_c);
    h = mix_seat_meta(h, plan.seat0_tilted);
    h = mix_seat_meta(h, plan.seat1_tilted);
    h = mix_seat_meta(h, plan.seat2_orig);
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        h = mix_u64(h, static_cast<u64>(plan.supply[fi]));
        h = mix_double(h, plan.log_p1[fi]);
        h = mix_double(h, plan.log_p2[fi]);
        h = mix_double(h, plan.seat0_tilted.theta[fi]);
        h = mix_double(h, plan.seat1_tilted.theta[fi]);
        h = mix_double(h, plan.seat2_orig.theta[fi]);
        if (plan.seat0_tilted.use_tenpai_mixture && !plan.seat0_tilted.mix_shared_theta) {
            h = mix_double(h, plan.seat0_tilted.theta_tenpai[fi]);
        }
        if (plan.seat1_tilted.use_tenpai_mixture && !plan.seat1_tilted.mix_shared_theta) {
            h = mix_double(h, plan.seat1_tilted.theta_tenpai[fi]);
        }
        if (plan.seat2_orig.use_tenpai_mixture && !plan.seat2_orig.mix_shared_theta) {
            h = mix_double(h, plan.seat2_orig.theta_tenpai[fi]);
        }
    }
    return h | 1ULL;
}

}  // namespace detail

inline bool prepare_scarcity_envelope(const JointTableSpec& spec, ScarcityPlan& plan) {
    plan.envelope_valid = false;
    plan.log_U1 = detail::kNegInf;
    plan.log_U2 = detail::kNegInf;
    if (!plan.valid || plan.supply != spec.supply) {
        return false;
    }
    const auto u0 = static_cast<std::size_t>(plan.order[0]);
    const auto u1 = static_cast<std::size_t>(plan.order[1]);
    const int k_del1 = spec.seats[u0].rc_o;
    const int k_del2 = k_del1 + spec.seats[u1].rc_o;

    const double lu1 =
        compute_max_sum_deletion_bound(plan.seat1_tilted, plan.supply, plan.log_p1, k_del1);
    const double lu2 =
        compute_max_sum_deletion_bound(plan.seat2_orig, plan.supply, plan.log_p2, k_del2);
    if (!std::isfinite(lu1) || !std::isfinite(lu2)) {
        return false;
    }
    plan.log_U1 = lu1;
    plan.log_U2 = lu2;
    plan.envelope_valid = true;
    return true;
}

// Prepares exact reverse-order scarcity prices (p2, p1) via exact face marginals (Theorem 92)
// and caches the prepared tilted seat-0 workspace ONCE per root (Report #5 section 11).
// Supports standard bag/tenpai seats and Primitive A2 additive Bag+Tenpai mixture seats.
inline bool prepare_scarcity_plan_with_automata(
    const UnifiedTenpaiDfa& fast_dfa,
    const MarkedGenbutsuAutomaton& marked_aut,
    const JointTableSpec& spec,
    JointDfaWorkspace& ws,
    ScarcityPlan& plan,
    const std::array<u8, kOpponents>& order = {0U, 1U, 2U},
    double delta = 0.05,
    bool compute_envelope = false
) {
    plan = ScarcityPlan{};
    if (!detail::is_valid_supply(spec.supply) || !detail::is_valid_order(order) ||
        !std::isfinite(delta) || delta <= 0.0 || delta > 1.0) {
        return false;
    }

    const auto u0 = static_cast<std::size_t>(order[0]);
    const auto u1 = static_cast<std::size_t>(order[1]);
    const auto u2 = static_cast<std::size_t>(order[2]);

    // Step 1: Prepare seat s2 on full supply c, extract exact face marginals mu_2, set p2.
    if (!ws.seat(2).prepare_with_automata(
            fast_dfa,
            marked_aut,
            spec.seats[u2],
            spec.supply.data(),
            true
        )) {
        return false;
    }
    if (!ws.seat(2).compute_face_marginals(plan.mu_2.data())) {
        return false;
    }
    plan.log_Z2_c = ws.seat(2).log_z_total();
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        const u8 cf = spec.supply[fi];
        if (cf == 0U) {
            plan.p2[fi] = 1.0;
            plan.log_p2[fi] = 0.0;
        } else {
            const double raw = 1.0 - plan.mu_2[fi] / static_cast<double>(cf);
            if (!std::isfinite(raw)) {
                return false;
            }
            const double clamped = (raw < delta) ? delta : ((raw > 1.0) ? 1.0 : raw);
            plan.p2[fi] = clamped;
            plan.log_p2[fi] = std::log(clamped);
        }
    }

    // Step 2: Tilt seat s1 by log_p2 (both theta and theta_tenpai for two-branch mixture),
    // prepare on full supply c, extract mu_1, set p1.
    plan.seat1_tilted = spec.seats[u1];
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        if (std::isfinite(plan.seat1_tilted.theta[fi])) {
            plan.seat1_tilted.theta[fi] += plan.log_p2[fi];
        }
        if (plan.seat1_tilted.use_tenpai_mixture && !plan.seat1_tilted.mix_shared_theta &&
            std::isfinite(plan.seat1_tilted.theta_tenpai[fi])) {
            plan.seat1_tilted.theta_tenpai[fi] += plan.log_p2[fi];
        }
    }
    if (!ws.seat(1).prepare_with_automata(
            fast_dfa,
            marked_aut,
            plan.seat1_tilted,
            spec.supply.data(),
            true
        )) {
        return false;
    }
    if (!ws.seat(1).compute_face_marginals(plan.mu_1.data())) {
        return false;
    }
    plan.log_A1_c = ws.seat(1).log_z_total();
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        const u8 cf = spec.supply[fi];
        if (cf == 0U) {
            plan.p1[fi] = 1.0;
            plan.log_p1[fi] = 0.0;
        } else {
            const double raw = 1.0 - plan.mu_1[fi] / static_cast<double>(cf);
            if (!std::isfinite(raw)) {
                return false;
            }
            const double clamped = (raw < delta) ? delta : ((raw > 1.0) ? 1.0 : raw);
            plan.p1[fi] = clamped;
            plan.log_p1[fi] = std::log(clamped);
        }
    }

    // Step 3: Tilt seat s0 by log_p1 + log_p2 and cache its prepared workspace ONCE per root.
    plan.seat0_tilted = spec.seats[u0];
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        const double tilt = plan.log_p1[fi] + plan.log_p2[fi];
        if (std::isfinite(plan.seat0_tilted.theta[fi])) {
            plan.seat0_tilted.theta[fi] += tilt;
        }
        if (plan.seat0_tilted.use_tenpai_mixture && !plan.seat0_tilted.mix_shared_theta &&
            std::isfinite(plan.seat0_tilted.theta_tenpai[fi])) {
            plan.seat0_tilted.theta_tenpai[fi] += tilt;
        }
    }
    if (!plan.seat0_ws.prepare_with_automata(
            fast_dfa,
            marked_aut,
            plan.seat0_tilted,
            spec.supply.data(),
            true
        )) {
        return false;
    }
    plan.log_A0_c = plan.seat0_ws.log_z_total();
    plan.seat2_orig = spec.seats[u2];
    plan.order = order;
    plan.supply = spec.supply;
    plan.delta = delta;
    plan.plan_tag = detail::hash_scarcity_plan(plan);
    plan.valid = true;

    if (compute_envelope) {
        return prepare_scarcity_envelope(spec, plan);
    }
    return true;
}

inline bool prepare_scarcity_plan(
    const JointTableSpec& spec,
    JointDfaWorkspace& ws,
    ScarcityPlan& plan,
    const std::array<u8, kOpponents>& order = {0U, 1U, 2U},
    double delta = 0.05,
    bool compute_envelope = false
) {
    return prepare_scarcity_plan_with_automata(
        UnifiedTenpaiDfa::global(),
        MarkedGenbutsuAutomaton::global(),
        spec,
        ws,
        plan,
        order,
        delta,
        compute_envelope
    );
}

// Evaluates exact scarcity-tilted proposal probability log_q_seq and exact tilted ratio
//   log_R = (log_A1_r1 - sum h0*log_p1) + (log_Z2_r2 - sum (h0+h1)*log_p2)
// satisfying gamma(H) / q_tilted(H) == exp(plan.log_A0_c + log_R) identically (Theorem 94).
inline bool eval_3seat_scarcity_stats(
    const JointTableSpec& spec,
    const ScarcityPlan& plan,
    const std::array<std::array<u8, kTileFaces>, kOpponents>& hands,
    JointDfaWorkspace& ws,
    JointWorldSample& out
) {
    out = JointWorldSample{};
    if (!plan.valid || !detail::is_valid_supply(spec.supply) || plan.supply != spec.supply) {
        return false;
    }
    out.seat_order = plan.order;

    const auto u0 = static_cast<std::size_t>(plan.order[0]);
    const auto u1 = static_cast<std::size_t>(plan.order[1]);
    const auto u2 = static_cast<std::size_t>(plan.order[2]);

    std::array<u8, kTileFaces> r1{};
    std::array<u8, kTileFaces> r2{};
    std::array<u8, kTileFaces> w{};
    double log_phi1_h0 = 0.0;
    double log_phi2_h01 = 0.0;
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        const u8 c = spec.supply[fi];
        const u8 h0 = hands[u0][fi];
        const u8 h1 = hands[u1][fi];
        const u8 h2 = hands[u2][fi];
        if (static_cast<int>(h0) + static_cast<int>(h1) + static_cast<int>(h2) >
            static_cast<int>(c)) {
            return false;
        }
        r1[fi] = static_cast<u8>(c - h0);
        r2[fi] = static_cast<u8>(r1[fi] - h1);
        w[fi] = static_cast<u8>(r2[fi] - h2);
        if (h0 > 0U) {
            log_phi1_h0 += static_cast<double>(h0) * plan.log_p1[fi];
        }
        if (h0 > 0U || h1 > 0U) {
            log_phi2_h01 += static_cast<double>(h0 + h1) * plan.log_p2[fi];
        }
    }

    const double lq0 = plan.seat0_ws.eval_log_q(hands[u0].data());
    if (!std::isfinite(lq0)) {
        return false;
    }

    if (!ws.seat(1).prepare(plan.seat1_tilted, r1.data(), true)) {
        return false;
    }
    const double lq1 = ws.seat(1).eval_log_q(hands[u1].data());
    if (!std::isfinite(lq1)) {
        return false;
    }
    const double log_a1_r1 = ws.seat(1).log_z_total();

    if (!ws.seat(2).prepare(plan.seat2_orig, r2.data(), true)) {
        return false;
    }
    const double lq2 = ws.seat(2).eval_log_q(hands[u2].data());
    if (!std::isfinite(lq2)) {
        return false;
    }
    const double log_z2_r2 = ws.seat(2).log_z_total();

    out.hands = hands;
    out.wall = w;
    out.log_Z0_c = plan.log_A0_c;
    out.log_Z1_r1 = log_a1_r1;
    out.log_Z2_r2 = log_z2_r2;
    out.log_R = (log_a1_r1 - log_phi1_h0) + (log_z2_r2 - log_phi2_h01);
    out.log_q_seq = lq0 + lq1 + lq2;
    out.log_weight = plan.log_A0_c + out.log_R;
    out.valid = true;
    out.seq_stats_valid = false;
    out.tilted_plan_tag = plan.plan_tag;
    out.tilted_dirty_mask = 0U;
    return true;
}

// Scarcity-Tilted Sequential 3-Seat Sampler (Report #5 section 11, Theorem 94):
// Draws h0 from cached plan.seat0_ws (~0.75 us), prepares tilted seat 1 on r1 = c - h0,
// prepares untitled seat 2 on r2 = r1 - h1, and returns exact scalar tilted correction log_R.
inline bool sample_3seat_scarcity_tilted(
    const JointTableSpec& spec,
    const ScarcityPlan& plan,
    JointDfaWorkspace& ws,
    u64& rng,
    JointWorldSample& out
) {
    out = JointWorldSample{};
    if (!plan.valid || plan.supply != spec.supply) {
        return false;
    }
    out.seat_order = plan.order;

    const auto u0 = static_cast<std::size_t>(plan.order[0]);
    const auto u1 = static_cast<std::size_t>(plan.order[1]);
    const auto u2 = static_cast<std::size_t>(plan.order[2]);

    double lq0 = 0.0;
    if (!plan.seat0_ws.sample(rng, out.hands[u0].data(), &lq0)) {
        return false;
    }

    std::array<u8, kTileFaces> r1{};
    double log_phi1_h0 = 0.0;
    double log_phi2_h0 = 0.0;
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        const u8 h0 = out.hands[u0][fi];
        r1[fi] = static_cast<u8>(plan.supply[fi] - h0);
        if (h0 > 0U) {
            log_phi1_h0 += static_cast<double>(h0) * plan.log_p1[fi];
            log_phi2_h0 += static_cast<double>(h0) * plan.log_p2[fi];
        }
    }

    if (!ws.seat(1).prepare(plan.seat1_tilted, r1.data(), true)) {
        return false;
    }
    double lq1 = 0.0;
    if (!ws.seat(1).sample(rng, out.hands[u1].data(), &lq1)) {
        return false;
    }
    const double log_a1_r1 = ws.seat(1).log_z_total();

    std::array<u8, kTileFaces> r2{};
    double log_phi2_h01 = log_phi2_h0;
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        const u8 h1 = out.hands[u1][fi];
        r2[fi] = static_cast<u8>(r1[fi] - h1);
        if (h1 > 0U) {
            log_phi2_h01 += static_cast<double>(h1) * plan.log_p2[fi];
        }
    }

    if (!ws.seat(2).prepare(plan.seat2_orig, r2.data(), true)) {
        return false;
    }
    double lq2 = 0.0;
    if (!ws.seat(2).sample(rng, out.hands[u2].data(), &lq2)) {
        return false;
    }
    const double log_z2_r2 = ws.seat(2).log_z_total();

    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        out.wall[fi] = static_cast<u8>(r2[fi] - out.hands[u2][fi]);
    }

    out.log_Z0_c = plan.log_A0_c;
    out.log_Z1_r1 = log_a1_r1;
    out.log_Z2_r2 = log_z2_r2;
    out.log_R = (log_a1_r1 - log_phi1_h0) + (log_z2_r2 - log_phi2_h01);
    out.log_q_seq = lq0 + lq1 + lq2;
    out.log_weight = plan.log_A0_c + out.log_R;
    out.valid = true;
    out.seq_stats_valid = false;
    out.tilted_plan_tag = plan.plan_tag;
    out.tilted_dirty_mask = 0U;
    return true;
}

// Scarcity-Tilted Exact Independent Metropolis-Hastings Step (Report #5 section 14.2):
// Proposes H' from the cached scarcity-tilted sequential proposal and accepts with exact
// probability min(1, exp(prop.log_R - current.log_R)). Dead-end proposals count as
// self-transitions (return false, retaining current). Auto-refreshes current if needed.
inline bool indep_mh_3seat_scarcity_step(
    const JointTableSpec& spec,
    const ScarcityPlan& plan,
    JointDfaWorkspace& ws,
    u64& rng,
    JointWorldSample& current
) {
    if (!current.valid || !plan.valid || plan.supply != spec.supply) {
        return false;
    }
    if (current.tilted_plan_tag != plan.plan_tag || current.seat_order != plan.order ||
        (current.tilted_dirty_mask & 1U) != 0U) {
        JointWorldSample refreshed{};
        if (!eval_3seat_scarcity_stats(spec, plan, current.hands, ws, refreshed)) {
            return false;
        }
        current = refreshed;
    } else if ((current.tilted_dirty_mask & 2U) != 0U) {
        // Only seat order[1] changed since last log_R evaluation: r1 and log_Z1_r1 are
        // unchanged, so only seat order[2] on r2 = c - h[u0] - h[u1] needs re-preparation.
        const auto u0 = static_cast<std::size_t>(plan.order[0]);
        const auto u1 = static_cast<std::size_t>(plan.order[1]);
        std::array<u8, kTileFaces> r2{};
        double log_phi1_h0 = 0.0;
        double log_phi2_h01 = 0.0;
        for (int f = 0; f < kTileFaces; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            const u8 h0 = current.hands[u0][fi];
            const u8 h1 = current.hands[u1][fi];
            const int used01 = static_cast<int>(h0) + static_cast<int>(h1);
            if (used01 > static_cast<int>(plan.supply[fi])) {
                return false;
            }
            r2[fi] = static_cast<u8>(static_cast<int>(plan.supply[fi]) - used01);
            if (h0 > 0U) {
                log_phi1_h0 += static_cast<double>(h0) * plan.log_p1[fi];
            }
            if (used01 > 0) {
                log_phi2_h01 += static_cast<double>(used01) * plan.log_p2[fi];
            }
        }
        if (!ws.seat(2).prepare(plan.seat2_orig, r2.data(), true)) {
            return false;
        }
        const double log_z2_r2 = ws.seat(2).log_z_total();
        current.log_Z2_r2 = log_z2_r2;
        current.log_R = (current.log_Z1_r1 - log_phi1_h0) + (log_z2_r2 - log_phi2_h01);
        current.log_weight = plan.log_A0_c + current.log_R;
        current.tilted_dirty_mask = 0U;
    }

    JointWorldSample prop{};
    if (!sample_3seat_scarcity_tilted(spec, plan, ws, rng, prop)) {
        return false;
    }

    const double log_alpha = prop.log_R - current.log_R;
    if (log_alpha >= 0.0) {
        current = prop;
        return true;
    }
    const double u = hydra3::v8_dfa::detail::uniform_unit(rng);
    if (u == 0.0 || std::log(u) < log_alpha) {
        current = prop;
        return true;
    }
    return false;
}

// Exact Scarcity-Tilted Rejection Sampler with Certified Max-Sum Deletion-Budget Envelope
// (Report #5 section 12.3, Theorems 94 & 95):
// Applies early rejection a_1 = exp(log_A1_r1 - log_phi1(h0) - log_U1) BEFORE sampling seat 1
// or preparing seat 2, then a_2 = exp(log_Z2_r2 - log_phi2(h0+h1) - log_U2) BEFORE sampling seat 2.
inline bool sample_3seat_scarcity_exact_rejection(
    const JointTableSpec& spec,
    const ScarcityPlan& plan,
    JointDfaWorkspace& ws,
    u64& rng,
    RejectionSampleResult& out,
    u64 max_attempts = 1000000ULL
) {
    out = RejectionSampleResult{};
    if (!plan.valid || plan.supply != spec.supply || max_attempts == 0ULL) {
        return false;
    }

    const auto u0 = static_cast<std::size_t>(plan.order[0]);
    const auto u1 = static_cast<std::size_t>(plan.order[1]);
    const auto u2 = static_cast<std::size_t>(plan.order[2]);

    double log_u1 = plan.log_U1;
    double log_u2 = plan.log_U2;
    if (!plan.envelope_valid) {
        const int k_del1 = spec.seats[u0].rc_o;
        const int k_del2 = k_del1 + spec.seats[u1].rc_o;
        log_u1 =
            compute_max_sum_deletion_bound(plan.seat1_tilted, plan.supply, plan.log_p1, k_del1);
        log_u2 = compute_max_sum_deletion_bound(plan.seat2_orig, plan.supply, plan.log_p2, k_del2);
    }
    if (!std::isfinite(log_u1) || !std::isfinite(log_u2)) {
        return false;
    }
    out.log_U1 = log_u1;
    out.log_U2 = log_u2;

    std::array<u8, kTileFaces> r1{};
    std::array<u8, kTileFaces> r2{};
    for (u64 att = 0ULL; att < max_attempts; ++att) {
        ++out.attempts;
        JointWorldSample cand{};
        cand.seat_order = plan.order;

        double lq0 = 0.0;
        if (!plan.seat0_ws.sample(rng, cand.hands[u0].data(), &lq0)) {
            ++out.dead_ends;
            continue;
        }
        double log_phi1_h0 = 0.0;
        double log_phi2_h0 = 0.0;
        for (int f = 0; f < kTileFaces; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            const u8 h0 = cand.hands[u0][fi];
            r1[fi] = static_cast<u8>(plan.supply[fi] - h0);
            if (h0 > 0U) {
                log_phi1_h0 += static_cast<double>(h0) * plan.log_p1[fi];
                log_phi2_h0 += static_cast<double>(h0) * plan.log_p2[fi];
            }
        }

        if (!ws.seat(1).prepare(plan.seat1_tilted, r1.data(), true)) {
            ++out.dead_ends;
            continue;
        }
        const double log_a1_r1 = ws.seat(1).log_z_total();
        const double log_r1 = log_a1_r1 - log_phi1_h0;
        const double log_acc1 = log_r1 - log_u1;
        assert(log_acc1 <= 1.0e-9);

        const double draw1 = hydra3::v8_dfa::detail::uniform_unit(rng);
        if (draw1 > 0.0 && std::log(draw1) > log_acc1) {
            continue;
        }

        double lq1 = 0.0;
        if (!ws.seat(1).sample(rng, cand.hands[u1].data(), &lq1)) {
            ++out.dead_ends;
            continue;
        }
        double log_phi2_h01 = log_phi2_h0;
        for (int f = 0; f < kTileFaces; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            const u8 h1 = cand.hands[u1][fi];
            r2[fi] = static_cast<u8>(r1[fi] - h1);
            if (h1 > 0U) {
                log_phi2_h01 += static_cast<double>(h1) * plan.log_p2[fi];
            }
        }

        if (!ws.seat(2).prepare(plan.seat2_orig, r2.data(), true)) {
            ++out.dead_ends;
            continue;
        }
        const double log_z2_r2 = ws.seat(2).log_z_total();
        const double log_r2 = log_z2_r2 - log_phi2_h01;
        const double log_acc2 = log_r2 - log_u2;
        assert(log_acc2 <= 1.0e-9);

        const double draw2 = hydra3::v8_dfa::detail::uniform_unit(rng);
        if (draw2 > 0.0 && std::log(draw2) > log_acc2) {
            continue;
        }

        double lq2 = 0.0;
        if (!ws.seat(2).sample(rng, cand.hands[u2].data(), &lq2)) {
            ++out.dead_ends;
            continue;
        }
        for (int f = 0; f < kTileFaces; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            cand.wall[fi] = static_cast<u8>(r2[fi] - cand.hands[u2][fi]);
        }

        cand.log_Z0_c = plan.log_A0_c;
        cand.log_Z1_r1 = log_a1_r1;
        cand.log_Z2_r2 = log_z2_r2;
        cand.log_R = log_r1 + log_r2;
        cand.log_q_seq = lq0 + lq1 + lq2;
        cand.log_weight = plan.log_A0_c + cand.log_R;
        cand.valid = true;
        cand.seq_stats_valid = false;
        cand.tilted_plan_tag = plan.plan_tag;
        cand.tilted_dirty_mask = 0U;

        out.sample = cand;
        out.accepted = true;
        return true;
    }
    return false;
}

// One-Shot Predicate-Filtered Gibbs Seat Step (Report #5 section 14.3, Theorem 96(a)):
// Draws ONE candidate from the fast 22.09 KiB base DFA (genbutsu_mask = 0) and checks
// fast_exact_non_furiten_tenpai in ~40 ns; replaces seat_idx iff valid, else retains current
// seat_idx (exact detailed balance and stationary invariance with ZERO rejection loop and
// ZERO 264 KiB marked-DFA preparation).
inline bool oneshot_filtered_gibbs_seat_step(
    const JointTableSpec& spec,
    int seat_idx,
    JointDfaWorkspace& ws,
    u64& rng,
    JointWorldSample& state,
    bool* out_accepted = nullptr
) {
    if (out_accepted != nullptr) {
        *out_accepted = false;
    }
    if (!state.valid || seat_idx < 0 || seat_idx >= kOpponents) {
        return false;
    }
    const auto si = static_cast<std::size_t>(seat_idx);
    const SeatSpec& sspec = spec.seats[si];

    std::array<u8, kTileFaces> reservoir{};
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        const int r = static_cast<int>(state.hands[si][fi]) + static_cast<int>(state.wall[fi]);
        if (r > 4) {
            return false;
        }
        reservoir[fi] = static_cast<u8>(r);
    }

    if (sspec.use_tenpai_mixture || !sspec.tenpai_required) {
        if (!ws.seat(seat_idx).prepare(sspec, reservoir.data(), true)) {
            return false;
        }
        std::array<u8, kTileFaces> h_new{};
        if (!ws.seat(seat_idx).sample(rng, h_new.data(), nullptr)) {
            return false;
        }
        state.hands[si] = h_new;
        for (int f = 0; f < kTileFaces; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            state.wall[fi] = static_cast<u8>(reservoir[fi] - h_new[fi]);
        }
        state.seq_stats_valid = false;
        state.log_q_seq = detail::kNegInf;
        if (state.tilted_plan_tag != 0ULL) {
            if (state.seat_order[0] == static_cast<u8>(seat_idx)) {
                state.tilted_dirty_mask = static_cast<u8>(state.tilted_dirty_mask | 3U);
            } else if (state.seat_order[1] == static_cast<u8>(seat_idx)) {
                state.tilted_dirty_mask = static_cast<u8>(state.tilted_dirty_mask | 2U);
            }
        }
        if (out_accepted != nullptr) {
            *out_accepted = true;
        }
        return true;
    }

    SeatSpec base_spec = sspec;
    base_spec.genbutsu_mask = 0ULL;
    base_spec.allow_chiitoi = true;
    base_spec.allow_kokushi = true;
    if (!ws.seat(seat_idx).prepare(base_spec, reservoir.data(), true)) {
        return false;
    }

    std::array<u8, kTileFaces> h_cand{};
    if (!ws.seat(seat_idx).sample(rng, h_cand.data(), nullptr)) {
        return false;
    }

    const bool needs_filter = (sspec.genbutsu_mask != 0ULL) ||
        (sspec.rc_o == 13 && (!sspec.allow_chiitoi || !sspec.allow_kokushi));
    const bool ok = !needs_filter ||
        fast_exact_non_furiten_tenpai(
            h_cand.data(),
            sspec.rc_o,
            sspec.genbutsu_mask,
            sspec.allow_chiitoi,
            sspec.allow_kokushi
        );
    if (ok) {
        state.hands[si] = h_cand;
        for (int f = 0; f < kTileFaces; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            state.wall[fi] = static_cast<u8>(reservoir[fi] - h_cand[fi]);
        }
        state.seq_stats_valid = false;
        state.log_q_seq = detail::kNegInf;
        if (state.tilted_plan_tag != 0ULL) {
            if (state.seat_order[0] == static_cast<u8>(seat_idx)) {
                state.tilted_dirty_mask = static_cast<u8>(state.tilted_dirty_mask | 3U);
            } else if (state.seat_order[1] == static_cast<u8>(seat_idx)) {
                state.tilted_dirty_mask = static_cast<u8>(state.tilted_dirty_mask | 2U);
            }
        }
        if (out_accepted != nullptr) {
            *out_accepted = true;
        }
    }
    return true;
}

inline bool oneshot_filtered_gibbs_sweep(
    const JointTableSpec& spec,
    JointDfaWorkspace& ws,
    u64& rng,
    JointWorldSample& state,
    bool randomize_order = false,
    int* out_accepted_count = nullptr
) {
    if (out_accepted_count != nullptr) {
        *out_accepted_count = 0;
    }
    if (!state.valid) {
        return false;
    }
    std::array<int, kOpponents> perm = {0, 1, 2};
    if (randomize_order) {
        static constexpr int kPerms[6][3] = {
            {0, 1, 2},
            {0, 2, 1},
            {1, 0, 2},
            {1, 2, 0},
            {2, 0, 1},
            {2, 1, 0},
        };
        const u64 idx = hydra3::v8_dfa::detail::splitmix64_next(rng) % 6ULL;
        perm[0] = kPerms[idx][0];
        perm[1] = kPerms[idx][1];
        perm[2] = kPerms[idx][2];
    }
    bool any_ok = true;
    int acc_cnt = 0;
    for (int k = 0; k < kOpponents; ++k) {
        bool acc = false;
        if (!oneshot_filtered_gibbs_seat_step(
                spec,
                perm[static_cast<std::size_t>(k)],
                ws,
                rng,
                state,
                &acc
            )) {
            any_ok = false;
        } else if (acc) {
            ++acc_cnt;
        }
    }
    if (out_accepted_count != nullptr) {
        *out_accepted_count = acc_cnt;
    }
    return any_ok;
}

}  // namespace hydra3::v8_joint_dfa
