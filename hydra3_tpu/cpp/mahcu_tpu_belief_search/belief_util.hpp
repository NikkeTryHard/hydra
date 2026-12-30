#pragma once

#include "mlp.hpp"

namespace hydra3::tpu_host {
namespace belief_detail {

inline constexpr int red_slot(int f) noexcept {
    return (f == 4) ? 34 : ((f == 13) ? 35 : ((f == 22) ? 36 : -1));
}

inline constexpr int red_suit(int f) noexcept {
    return (f == 4) ? 0 : ((f == 13) ? 1 : ((f == 22) ? 2 : -1));
}

inline float rng_u01(u64& st) noexcept {
    st = splitmix64(st);
    return static_cast<float>(st >> 40U) * (1.0F / 16777216.0F);
}

inline int fold34(const u8 w37[37], u8 h34[34]) noexcept {
    int tot = 0;
    for (int f = 0; f < 34; ++f) {
        const int rf = red_slot(f);
        h34[f] = static_cast<u8>(w37[f] + ((rf >= 0) ? w37[rf] : 0U));
        tot += h34[f];
    }
    return tot;
}

inline u64 kokushi_mask(const u8 h34[34]) noexcept {
    static constexpr int kOrph[13] = {0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33};
    int tot = 0, osum = 0, pres = 0, pairs = 0, miss = -1;
    for (int f = 0; f < 34; ++f) {
        tot += h34[f];
    }
    if (tot != 13) {
        return 0ULL;
    }
    for (int f : kOrph) {
        const int c = h34[f];
        osum += c;
        pres += (c > 0);
        pairs += (c == 2);
        miss = (c == 0) ? f : miss;
    }
    if (osum != 13) {
        return 0ULL;
    }
    if (pres == 13) {
        static constexpr u64 kOrphMask = (1ULL << 0U) | (1ULL << 8U) | (1ULL << 9U) |
            (1ULL << 17U) | (1ULL << 18U) | (1ULL << 26U) | (0x7FULL << 27U);
        return kOrphMask;
    }
    return (pres == 12 && pairs == 1 && miss >= 0) ? (1ULL << static_cast<u32>(miss)) : 0ULL;
}

inline u64 tenpai_mask_u8(const Tables& tb, const u8 h34[34], int mc) noexcept {
    u32 hm = 0U, hp = 0U, hs = 0U, hz = 0U, sm = 0U, sp = 0U, ss = 0U;
    for (int r = 0; r < 9; ++r) {
        hm |= static_cast<u32>(h34[r]) << static_cast<u32>(r * 3);
        hp |= static_cast<u32>(h34[9 + r]) << static_cast<u32>(r * 3);
        hs |= static_cast<u32>(h34[18 + r]) << static_cast<u32>(r * 3);
        sm += h34[r];
        sp += h34[9 + r];
        ss += h34[18 + r];
    }
    for (int h = 0; h < 7; ++h) {
        hz |= static_cast<u32>(h34[27 + h]) << static_cast<u32>(h * 3);
    }
    const u64 cw =
        swar::fast_can_win_mask(tb, hm | (sm << 27U), hp | (sp << 27U), hs | (ss << 27U), hz);
    return (mc == 0) ? (cw | kokushi_mask(h34)) : cw;
}

inline int shanten_u8(const Tables& tb, const u8 h34[34], int mc) noexcept {
    i8 c[34];
    for (int f = 0; f < 34; ++f) {
        c[f] = static_cast<i8>(h34[f]);
    }
    return vr2_detail::shanten_counts34_fast(tb, c, mc);
}

inline YakuValue eval_seat_yaku(
    const Tables& tb,
    const RuleConfig& rules,
    const State& s,
    int seat,
    const i8* h37,
    int tile,
    bool is_ron,
    const i8* dora,
    bool force_riichi = false
) noexcept {
    return yaku_evaluate(
        tb,
        h37,
        s.players.melds[seat],
        s.players.meld_counts[seat],
        tile,
        (s.players.riichi[seat] != 0) || force_riichi,
        is_ron,
        s.round.round / kPlayers,
        s.round.seat_wind[seat],
        dora,
        rules.use_red_fives,
        nullptr,
        rules.enable_single_double_yakuman
    );
}

using hydra3::tpu_host::for_each_river_overflow_discard;

// Exact analytical Ron payout settlement matching mahcu/rules.hpp:1022-1047,
// including Pao 50/50 split + honba on pao.liable (and per-yakuman Pao split
// when enabled). Returns exact raw points paid by loser (for expected_ron_pts
// accumulation).
inline int apply_analytical_ron_payment(
    const State& st,
    const RuleConfig& rules,
    int winner,
    int loser,
    int dlr,
    int score_pts,
    int hb_pts,
    int kyo_pts,
    bool is_yak,
    i32 yak_fan,
    i32 sc[4]
) noexcept {
    const PaoInfo pao = (is_yak && rules.enable_pao) ? pao_info(st, winner, rules) : PaoInfo{};
    sc[winner] += score_pts + hb_pts + kyo_pts;
    if (!pao.active) {
        const int loser_pay = score_pts + hb_pts;
        sc[loser] -= loser_pay;
        return loser_pay;
    }
    int liable_pay = 0;
    int discarder_pay = 0;
    if (rules.enable_per_yakuman_pao) {
        const i32 pao_mult = clamp_int(pao.pao_yakuman_mult, 0, yak_fan);
        const i32 non_pao_mult = yak_fan - pao_mult;
        const bool op_dlr = (winner == dlr);
        const int pao_pts = pao_mult > 0
            ? win_score(yaku_score(pao_mult, 0, rules.enable_kiriage_mangan), op_dlr) * 100
            : 0;
        const int non_pao_pts = non_pao_mult > 0
            ? win_score(yaku_score(non_pao_mult, 0, rules.enable_kiriage_mangan), op_dlr) * 100
            : 0;
        liable_pay = (pao_pts / 2) + hb_pts;
        discarder_pay = (pao_pts / 2) + non_pao_pts;
    } else {
        liable_pay = (score_pts / 2) + hb_pts;
        discarder_pay = score_pts / 2;
    }
    sc[pao.liable] -= liable_pay;
    sc[loser] -= discarder_pay;
    return discarder_pay + ((pao.liable == loser) ? liable_pay : 0);
}

inline void collect_public_unseen(
    const State& s,
    const RuleConfig& rules,
    int hero,
    int unseen[37],
    int zone_sz[4],
    u64 genbutsu[3],
    int& riichi_mask
) noexcept {
    std::fill_n(unseen, 34, 4);
    unseen[34] = unseen[35] = unseen[36] = 0;
    if (rules.use_red_fives) {
        unseen[4] = unseen[13] = unseen[22] = 3;
        unseen[34] = unseen[35] = unseen[36] = 1;
    }
    auto sub = [&](int t) {
        if (t >= 0 && t < 37 && unseen[t] > 0) {
            --unseen[t];
        }
    };
    for (int t = 0; t < 37; ++t) {
        unseen[t] = std::max(0, unseen[t] - static_cast<int>(s.players.hand_with_red[hero][t]));
    }
    for (int i = 0; i < kMaxDoraIndicators; ++i) {
        sub(s.round.dora_indicators[i]);
    }
    genbutsu[0] = genbutsu[1] = genbutsu[2] = 0ULL;
    for (int p = 0; p < kPlayers; ++p) {
        const int rel = (p - hero + 4) & 3;
        for (int i = 0; i < std::min<int>(s.players.discard_counts[p], kMaxRiverTiles); ++i) {
            const u16 e = s.players.river[p][i];
            if (e == kEmptyRiver) {
                continue;
            }
            const int t = static_cast<int>(e & kRiverTileMask);
            if (rel > 0 && t >= 0 && t < 37) {
                genbutsu[rel - 1] |= 1ULL << static_cast<u32>(to_tile_type(t));
            }
            if ((e & kRiverGrayBit) == 0U) {
                sub(t);
            }
        }
        for_each_river_overflow_discard(s, p, [&](int t, bool claimed) {
            if (rel > 0) {
                genbutsu[rel - 1] |= 1ULL << static_cast<u32>(to_tile_type(t));
            }
            if (!claimed) {
                sub(t);
            }
        });
        for (int m = 0; m < std::min<int>(s.players.meld_counts[p], kMaxMelds); ++m) {
            const u16 mw = s.players.melds[p][m];
            if (meld_is_empty(mw)) {
                continue;
            }
            const int tf = meld_target_type(mw);
            const bool red = rules.use_red_fives && meld_contains_red(mw);
            if (meld_is_chi(mw)) {
                const int lo = clamp_int(tf - chi_index(meld_action(mw)), 0, 31);
                for (int k = 0; k < 3; ++k) {
                    sub((red && is_five_type(lo + k)) ? to_red(lo + k) : (lo + k));
                }
            } else {
                for (int k = 0; k < (meld_is_kan(mw) ? 4 : 3); ++k) {
                    sub((k == 0 && red && is_five_type(tf)) ? to_red(tf) : tf);
                }
            }
        }
    }
    riichi_mask = 0;
    const int rstep = std::min<int>(s.round.round_step, kActionHistoryLength);
    const int h_lim =
        (s.round.target >= 0 && !s.round.kan_declared && rstep > 0) ? (rstep - 1) : rstep;
    int opp_sum = 0, tot_u = 0;
    for (int o = 0; o < 3; ++o) {
        const int op = (hero + 1 + o) & 3;
        zone_sz[o] = std::max(0, 13 - 3 * static_cast<int>(s.players.meld_counts[op]));
        opp_sum += zone_sz[o];
        if (s.players.riichi[op] || s.players.riichi_declared[op]) {
            riichi_mask |= 1 << o;
            bool seen = false;
            for (int hi = 0; hi < h_lim; ++hi) {
                const int ep = s.round.action_history[0][hi], ea = s.round.action_history[1][hi];
                if (!seen) {
                    seen = (ep == op && ea == kActionRiichi);
                } else if (ea >= 0 && ea < 37) {
                    genbutsu[o] |= 1ULL << static_cast<u32>(to_tile_type(ea));
                }
            }
        }
    }
    for (int t = 0; t < 37; ++t) {
        tot_u += unseen[t];
    }
    zone_sz[3] = std::max(0, tot_u - opp_sum);
}

inline void sinkhorn_6_4x37(
    const int ru[37],
    const int rc[4],
    const float w[4][37],
    float q[4][37]
) noexcept {
    const unsigned active_mask = ((rc[0] > 0) ? 1U : 0U) | ((rc[1] > 0) ? 2U : 0U) |
        ((rc[2] > 0) ? 4U : 0U) | ((rc[3] > 0) ? 8U : 0U);
    if ((active_mask & (active_mask - 1U)) == 0U) {
        std::memset(q, 0, 4U * 37U * sizeof(float));
        if (active_mask != 0U) {
            const int z_only = std::countr_zero(active_mask);
            for (int t = 0; t < 37; ++t) {
                q[z_only][t] = (ru[t] > 0) ? static_cast<float>(ru[t]) : 0.0F;
            }
        }
        return;
    }
    for (int z = 0; z < 4; ++z) {
        for (int t = 0; t < 37; ++t) {
            const float wt = std::isfinite(w[z][t]) ? std::max(w[z][t], 1.0e-12F) : 1.0e-6F;
            q[z][t] = (rc[z] > 0 && ru[t] > 0) ? wt : 0.0F;
        }
    }
    for (int it = 0; it < 12; ++it) {
        for (int t = 0; t < 37; ++t) {
            if (ru[t] <= 0) {
                continue;
            }
            const float cs = q[0][t] + q[1][t] + q[2][t] + q[3][t];
            if (cs > 1.0e-30F) {
                const float sc = static_cast<float>(ru[t]) / cs;
                for (int z = 0; z < 4; ++z) {
                    q[z][t] *= sc;
                }
            }
        }
        for (int z = 0; z < 4; ++z) {
            if (rc[z] <= 0) {
                continue;
            }
            float rs = 0.0F;
            for (int t = 0; t < 37; ++t) {
                rs += q[z][t];
            }
            if (rs > 1.0e-30F) {
                const float sc = static_cast<float>(rc[z]) / rs;
                for (int t = 0; t < 37; ++t) {
                    q[z][t] *= sc;
                }
            }
        }
    }
    for (int t = 0; t < 37; ++t) {
        if (ru[t] <= 0) {
            continue;
        }
        const float cs = q[0][t] + q[1][t] + q[2][t] + q[3][t];
        if (cs > 1.0e-30F) {
            const float sc = static_cast<float>(ru[t]) / cs;
            for (int z = 0; z < 4; ++z) {
                q[z][t] *= sc;
            }
        }
    }
}

}  // namespace belief_detail
}  // namespace hydra3::tpu_host
