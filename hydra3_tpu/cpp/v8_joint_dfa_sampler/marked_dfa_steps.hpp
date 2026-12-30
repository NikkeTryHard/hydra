#pragma once

namespace hydra3::v8_joint_dfa {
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
}  // namespace detail
}  // namespace hydra3::v8_joint_dfa
