#pragma once

#include <cstdint>

#include "mahcu/common.hpp"
#include "mahcu/yaku.hpp"

namespace hydra3::v72 {

// Exact mathematically certified Oorasu/endgame Agari ordering outcomes.
//   - CertTop:    Every combinatorially reachable ura-dora count ends the game with Hero in 1st.
//                 Valid on Tsumo (airtight) and Ron ONLY when double-ron is disabled (under
//                 double/triple-ron rules, non-dealer and dealer Ron can both be invalidated by
//                 Triple-Ron Sanchahou abort, Double-Ron Kamicha kyotaku/honba head-bump, or
//                 Dealer-Ron renchan).
//   - CertBottom: Every combinatorially reachable ura-dora count ends the game with Hero in 4th.
//                 STRICTLY Tsumo-only with live_wall > 0 (never on Ron due to Double-Ron and
//                 permanent pass-furiten asymmetry).
enum class AgariCert : std::uint8_t {
    None = 0U,
    CertTop = 1U,
    CertBottom = 2U,
};

struct AgariCertRuleParams {
    bool west_round_enabled = true;
    bool agariyame_enabled = true;
    bool tobi_enabled = true;
    bool kiriage_mangan = false;
    bool allow_double_ron = true;
    int round_limit = 7;
    int target_score = 30000;
};

struct AgariCertInput {
    std::int32_t scores[4] = {25000, 25000, 25000, 25000};  // actual points (e.g. 25000)
    std::uint8_t init_wind[4] = {0U, 1U, 2U, 3U};
    int hero_seat = 0;
    int dealer = 3;
    int round_num = 7;
    int honba = 0;
    int kyotaku = 0;
    int live_wall = 0;
    bool is_tsumo = false;
    int ron_target_seat = -1;
    int base_han = 0;  // 0-ura han (>= 1)
    int base_fu = 30;  // 0 for yakuman, else 20..110
    bool is_yakuman = false;
    std::uint32_t reachable_ura_mask = 1U;  // bits 0..20
    bool pao_active = false;  // true => sekinin-barai alters payment split; never certify
};

MAHCU_HD inline AgariCertRuleParams agari_cert_rules_from_rule_config(
    const mahcu::RuleConfig& rc,
    int round_limit = 7,
    int target_score = 30000
) noexcept {
    AgariCertRuleParams out{};
    out.west_round_enabled = rc.enable_west_round;
    out.agariyame_enabled = rc.enable_agariyame;
    out.tobi_enabled = rc.enable_tobi;
    out.kiriage_mangan = rc.enable_kiriage_mangan;
    out.allow_double_ron = rc.allow_double_ron;
    out.round_limit = (round_limit >= 0) ? round_limit : 0;
    out.target_score = target_score;
    return out;
}

inline mahcu::RuleConfig& active_agari_rule_config_tls_slot() noexcept {
    static thread_local mahcu::RuleConfig tls_rc = mahcu::RuleConfig::tenhou_houou();
    return tls_rc;
}

inline const mahcu::RuleConfig& get_active_agari_rule_config_tls() noexcept {
    return active_agari_rule_config_tls_slot();
}

inline void set_active_agari_rule_config_tls(const mahcu::RuleConfig& rc) noexcept {
    active_agari_rule_config_tls_slot() = rc;
}

struct ScopedActiveAgariRuleConfig {
    mahcu::RuleConfig prev{};

    explicit ScopedActiveAgariRuleConfig(const mahcu::RuleConfig& rc) noexcept
        : prev(get_active_agari_rule_config_tls()) {
        set_active_agari_rule_config_tls(rc);
    }

    ~ScopedActiveAgariRuleConfig() noexcept {
        set_active_agari_rule_config_tls(prev);
    }

    ScopedActiveAgariRuleConfig(const ScopedActiveAgariRuleConfig&) = delete;
    ScopedActiveAgariRuleConfig& operator=(const ScopedActiveAgariRuleConfig&) = delete;
    ScopedActiveAgariRuleConfig(ScopedActiveAgariRuleConfig&&) = delete;
    ScopedActiveAgariRuleConfig& operator=(ScopedActiveAgariRuleConfig&&) = delete;
};

MAHCU_HD inline int agari_dora_next_face(int ind_face) noexcept {
    if (ind_face < 27) {
        const int suit = ind_face / 9;
        const int rank = ind_face - suit * 9;
        return suit * 9 + ((rank == 8) ? 0 : (rank + 1));
    }
    if (ind_face < 31) {
        return 27 + ((ind_face - 27 + 1) & 3);
    }
    return 31 + ((ind_face - 31 + 1) % 3);
}

MAHCU_HD inline int agari_ceil100(int pts) noexcept {
    return ((pts + 99) / 100) * 100;
}

MAHCU_HD inline std::uint32_t agari_pack_init_wind(const std::uint8_t iw[4]) noexcept {
    return static_cast<std::uint32_t>(iw[0] & 3U) | (static_cast<std::uint32_t>(iw[1] & 3U) << 8U) |
        (static_cast<std::uint32_t>(iw[2] & 3U) << 16U) |
        (static_cast<std::uint32_t>(iw[3] & 3U) << 24U);
}

MAHCU_HD inline int agari_compute_rank(
    std::int32_t s0,
    std::int32_t s1,
    std::int32_t s2,
    std::int32_t s3,
    std::uint32_t iw_pack,
    int target
) noexcept {
    const int t = target & 3;
    const std::int32_t st = (t == 0) ? s0 : ((t == 1) ? s1 : ((t == 2) ? s2 : s3));
    const std::uint32_t wt = (iw_pack >> static_cast<std::uint32_t>(t * 8)) & 3U;
    int rk = 0;
    if (t != 0 && (s0 > st || (s0 == st && (iw_pack & 3U) < wt))) {
        ++rk;
    }
    if (t != 1 && (s1 > st || (s1 == st && ((iw_pack >> 8U) & 3U) < wt))) {
        ++rk;
    }
    if (t != 2 && (s2 > st || (s2 == st && ((iw_pack >> 16U) & 3U) < wt))) {
        ++rk;
    }
    if (t != 3 && (s3 > st || (s3 == st && ((iw_pack >> 24U) & 3U) < wt))) {
        ++rk;
    }
    return rk;
}

MAHCU_HD inline bool agari_game_ends(
    std::int32_t s0,
    std::int32_t s1,
    std::int32_t s2,
    std::int32_t s3,
    std::uint32_t iw_pack,
    int dealer,
    int round_num,
    bool dealer_continues,
    const AgariCertRuleParams& rules
) noexcept {
    const bool any_neg = (s0 < 0 || s1 < 0 || s2 < 0 || s3 < 0);
    if (rules.tobi_enabled && any_neg) {
        return true;
    }
    const bool final_round = (round_num >= rules.round_limit);
    const bool last_extra = (round_num >= rules.round_limit + mahcu::kSuddenDeathRounds);
    const int dlr = dealer & 3;
    const bool deal_passes = !dealer_continues ||
        (rules.agariyame_enabled && agari_compute_rank(s0, s1, s2, s3, iw_pack, dlr) == 0);
    const std::int32_t mx01 = (s0 > s1) ? s0 : s1;
    const std::int32_t mx23 = (s2 > s3) ? s2 : s3;
    const std::int32_t best_sc = (mx01 > mx23) ? mx01 : mx23;
    if (rules.west_round_enabled) {
        return (last_extra && !dealer_continues) ||
            (final_round && deal_passes && best_sc >= rules.target_score);
    }
    return final_round && deal_passes;
}

// Exact 32-bit reachable-ura bitmask DP (O(34 * U) <= 170 integer ops, zero FP rounding,
// register-only scalar bitmasks for guaranteed STACK: 0 on GPU).
// Bit k (0 <= k <= 20) of the returned mask is 1 iff exactly k ura-dora hits are combinatorially
// reachable when drawing `num_ura_slots` indicators without replacement from `unseen_face34[34]`.
MAHCU_HD inline std::uint32_t agari_reachable_ura_mask(
    const int unseen_face34[34],
    const int hero_hand_plus_melds_face34[34],
    bool hero_riichi,
    int num_ura_slots
) noexcept {
    if (!hero_riichi || num_ura_slots <= 0) {
        return 1U;
    }
    int total_unseen = 0;
    for (int f = 0; f < 34; ++f) {
        const int cf = unseen_face34[f];
        if (cf > 0) {
            total_unseen += (cf > 4) ? 4 : cf;
        }
    }
    int u_slots = (num_ura_slots > 5) ? 5 : num_ura_slots;
    if (total_unseen < u_slots) {
        u_slots = total_unseen;
    }
    if (u_slots <= 0) {
        return 1U;
    }

    constexpr std::uint32_t kMask21 = 0x1FFFFFU;
    std::uint32_t r0 = 1U;
    std::uint32_t r1 = 0U;
    std::uint32_t r2 = 0U;
    std::uint32_t r3 = 0U;
    std::uint32_t r4 = 0U;
    std::uint32_t r5 = 0U;

    for (int f = 0; f < 34; ++f) {
        const int raw_cf = unseen_face34[f];
        if (raw_cf <= 0) {
            continue;
        }
        const int cf = (raw_cf > 4) ? 4 : raw_cf;
        const int df = agari_dora_next_face(f);
        const int raw_wf = hero_hand_plus_melds_face34[df];
        const auto shift =
            static_cast<unsigned int>((raw_wf < 0) ? 0 : ((raw_wf > 20) ? 20 : raw_wf));
        for (int copy = 0; copy < cf; ++copy) {
            if (u_slots >= 5) {
                r5 |= (r4 << shift) & kMask21;
            }
            if (u_slots >= 4) {
                r4 |= (r3 << shift) & kMask21;
            }
            if (u_slots >= 3) {
                r3 |= (r2 << shift) & kMask21;
            }
            if (u_slots >= 2) {
                r2 |= (r1 << shift) & kMask21;
            }
            r1 |= (r0 << shift) & kMask21;
        }
    }

    const std::uint32_t out = (u_slots == 1)
        ? r1
        : ((u_slots == 2) ? r2 : ((u_slots == 3) ? r3 : ((u_slots == 4) ? r4 : r5)));
    return (out != 0U) ? out : 1U;
}

MAHCU_HD inline AgariCert agari_certify_win(
    const AgariCertInput& in,
    const AgariCertRuleParams& rules = AgariCertRuleParams{}
) noexcept {
    if (in.pao_active) {
        return AgariCert::None;
    }
    const std::uint32_t mask = in.reachable_ura_mask & 0x1FFFFFU;
    if (mask == 0U || in.base_han <= 0) {
        return AgariCert::None;
    }
    const int hero = in.hero_seat & 3;
    const int dlr = in.dealer & 3;
    if (!in.is_tsumo &&
        (in.ron_target_seat < 0 || in.ron_target_seat >= 4 || in.ron_target_seat == hero)) {
        return AgariCert::None;
    }

    const std::uint32_t iw_pack = agari_pack_init_wind(in.init_wind);
    const std::int32_t kyo_pts = static_cast<std::int32_t>(in.kyotaku) * 1000;
    const std::int32_t honba_ron = static_cast<std::int32_t>(in.honba) * 300;
    const std::int32_t honba_tsumo = static_cast<std::int32_t>(in.honba) * 100;
    const bool hero_is_dlr = (hero == dlr);
    const int ron_mult = hero_is_dlr ? 6 : 4;

    bool all_end_top = true;
    bool all_end_bottom = true;
    int checked = 0;

    for (int k = 0; k <= 20; ++k) {
        if (((mask >> static_cast<unsigned int>(k)) & 1U) == 0U) {
            continue;
        }
        ++checked;
        const int bp = in.is_yakuman
            ? (8000 * in.base_han)
            : mahcu::yaku_score(in.base_han + k, in.base_fu, rules.kiriage_mangan);
        std::int32_t s0 = in.scores[0];
        std::int32_t s1 = in.scores[1];
        std::int32_t s2 = in.scores[2];
        std::int32_t s3 = in.scores[3];

        if (in.is_tsumo) {
            std::int32_t gain = kyo_pts;
            for (int p = 0; p < 4; ++p) {
                if (p == hero) {
                    continue;
                }
                const int mult = (hero_is_dlr || p == dlr) ? 2 : 1;
                const std::int32_t pay = agari_ceil100(bp * mult) + honba_tsumo;
                if (p == 0) {
                    s0 -= pay;
                } else if (p == 1) {
                    s1 -= pay;
                } else if (p == 2) {
                    s2 -= pay;
                } else {
                    s3 -= pay;
                }
                gain += pay;
            }
            if (hero == 0) {
                s0 += gain;
            } else if (hero == 1) {
                s1 += gain;
            } else if (hero == 2) {
                s2 += gain;
            } else {
                s3 += gain;
            }
        } else {
            const std::int32_t pay = agari_ceil100(bp * ron_mult) + honba_ron;
            const int tgt = in.ron_target_seat;
            if (tgt == 0) {
                s0 -= pay;
            } else if (tgt == 1) {
                s1 -= pay;
            } else if (tgt == 2) {
                s2 -= pay;
            } else {
                s3 -= pay;
            }
            const std::int32_t gain = pay + kyo_pts;
            if (hero == 0) {
                s0 += gain;
            } else if (hero == 1) {
                s1 += gain;
            } else if (hero == 2) {
                s2 += gain;
            } else {
                s3 += gain;
            }
        }

        const bool ends =
            agari_game_ends(s0, s1, s2, s3, iw_pack, dlr, in.round_num, hero_is_dlr, rules);
        const int rk = agari_compute_rank(s0, s1, s2, s3, iw_pack, hero);
        all_end_top = all_end_top && ends && (rk == 0);
        all_end_bottom = all_end_bottom && ends && (rk == 3);
        if (!all_end_top && !all_end_bottom) {
            break;
        }
    }

    if (checked == 0) {
        return AgariCert::None;
    }
    if (in.is_tsumo) {
        if (all_end_top) {
            return AgariCert::CertTop;
        }
        if (all_end_bottom && in.live_wall > 0) {
            return AgariCert::CertBottom;
        }
        return AgariCert::None;
    }
    // Ron: CERT_TOP is gated strictly on !rules.allow_double_ron. When double/triple-ron is
    // enabled (e.g., Tenhou Houou), non-dealer and dealer Ron can both be invalidated by
    // Triple-Ron Sanchahou abort, Double-Ron Kamicha kyotaku/honba head-bump, or Dealer-Ron
    // renchan. NEVER certify CERT_BOTTOM on Ron due to Double-Ron / permanent pass-furiten!
    if (all_end_top && !rules.allow_double_ron) {
        return AgariCert::CertTop;
    }
    return AgariCert::None;
}

}  // namespace hydra3::v72
