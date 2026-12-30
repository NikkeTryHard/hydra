#pragma once

#include "extract_worlds.hpp"

namespace hydra3::tpu_host {

namespace lw3_detail {

inline int choose_endgame_le3_action(const Tables& tables, const State& s) noexcept {
    const int p = s.current_player & 3;
    int first_legal = 0;
    for (int a = 0; a < kMaxActions; ++a) {
        if (s.legal_action_mask[a] != 0U) {
            first_legal = a;
            break;
        }
    }
    if (s.legal_action_mask[kActionTsumo] != 0U) {
        return kActionTsumo;
    }
    if (s.legal_action_mask[kActionRon] != 0U) {
        return kActionRon;
    }
    u64 opp_rii_genb = ~0ULL;
    bool any_opp_rii = false;
    u64 any_river = 0ULL;
    const int rstep = std::min<int>(s.round.round_step, kActionHistoryLength);
    const int h_lim =
        (s.round.target >= 0 && !s.round.kan_declared && rstep > 0) ? (rstep - 1) : rstep;
    for (int o = 1; o <= 3; ++o) {
        const int op = (p + o) & 3;
        u64 rbits = 0ULL;
        for (int i = 0; i < std::min<int>(s.players.discard_counts[op], kMaxRiverTiles); ++i) {
            const u16 e = s.players.river[op][i];
            if (e != kEmptyRiver) {
                rbits |=
                    1ULL << static_cast<u32>(to_tile_type(static_cast<int>(e & kRiverTileMask)));
            }
        }
        belief_detail::for_each_river_overflow_discard(s, op, [&](int t, bool /*claimed*/) {
            rbits |= 1ULL << static_cast<u32>(to_tile_type(t));
        });
        any_river |= rbits;
        if (s.players.riichi[op] || s.players.riichi_declared[op]) {
            any_opp_rii = true;
            u64 gbits = rbits;
            bool seen_r = false;
            for (int hi = 0; hi < h_lim; ++hi) {
                const int ep = s.round.action_history[0][hi];
                const int ea = s.round.action_history[1][hi];
                if (!seen_r) {
                    seen_r = (ep == op && ea == kActionRiichi);
                } else if (ea >= 0 && ea < kTileTypesWithRed) {
                    gbits |= 1ULL << static_cast<u32>(to_tile_type(ea));
                }
            }
            opp_rii_genb &= gbits;
        }
    }
    if (!any_opp_rii) {
        opp_rii_genb = 0ULL;
    }
    if (s.round.target >= 0) {
        // Claim node with live_wall <= 3: call Chi/Pon ONLY if currently noten, the
        // call reaches immediate tenpai (Keiten +1500..+3000 swing), and against a
        // live Riichi the post-call tenpai discard is genbutsu; otherwise Pass.
        u8 h34[34];
        for (int f = 0; f < 34; ++f) {
            h34[f] = static_cast<u8>(std::max<i8>(0, s.players.hand[p][f]));
        }
        const int mc = static_cast<int>(s.players.meld_counts[p]);
        const int cur_sh = belief_detail::shanten_u8(tables, h34, mc);
        if (cur_sh > 0 && cur_sh <= 1) {
            const int tf = to_tile_type(s.round.target);
            if (s.legal_action_mask[kActionPon] != 0U || s.legal_action_mask[kActionPonRed] != 0U) {
                if (h34[tf] >= 2U) {
                    u8 tmp[34];
                    std::memcpy(tmp, h34, 34U);
                    tmp[tf] = static_cast<u8>(tmp[tf] - 2U);
                    for (int d = 0; d < 34; ++d) {
                        if (tmp[d] == 0U || d == tf) {
                            continue;
                        }
                        if (any_opp_rii && ((opp_rii_genb >> static_cast<u32>(d)) & 1ULL) == 0ULL) {
                            continue;
                        }
                        --tmp[d];
                        const bool ten =
                            (belief_detail::tenpai_mask_u8(tables, tmp, mc + 1) != 0ULL);
                        ++tmp[d];
                        if (ten) {
                            return (s.legal_action_mask[kActionPonRed] != 0U) ? kActionPonRed
                                                                              : kActionPon;
                        }
                    }
                }
            }
            for (int ca = kActionChiL; ca <= kActionChiRRed; ++ca) {
                if (s.legal_action_mask[ca] == 0U) {
                    continue;
                }
                const int ci = chi_index(ca);
                const int lo = tf - ci;
                if (lo < 0 || lo + 2 >= 27 || (lo / 9) != ((lo + 2) / 9)) {
                    continue;
                }
                u8 tmp[34];
                std::memcpy(tmp, h34, 34U);
                bool ok = true;
                for (int k = 0; k < 3; ++k) {
                    const int f = lo + k;
                    if (f == tf) {
                        continue;
                    }
                    if (tmp[f] == 0U) {
                        ok = false;
                        break;
                    }
                    --tmp[f];
                }
                if (!ok) {
                    continue;
                }
                for (int d = 0; d < 34; ++d) {
                    if (tmp[d] == 0U || d == tf) {
                        continue;
                    }
                    if (any_opp_rii && ((opp_rii_genb >> static_cast<u32>(d)) & 1ULL) == 0ULL) {
                        continue;
                    }
                    --tmp[d];
                    const bool ten = (belief_detail::tenpai_mask_u8(tables, tmp, mc + 1) != 0ULL);
                    ++tmp[d];
                    if (ten) {
                        return ca;
                    }
                }
            }
        }
        return (s.legal_action_mask[kActionPass] != 0U) ? kActionPass : first_legal;
    }

    // Discard node with live_wall <= 3: prefer tenpai-preserving safe discards
    // (Keiten), heavily penalizing unsafe non-genbutsu discards against a live
    // Riichi when not in Riichi.
    if (s.players.riichi[p] && s.legal_action_mask[kActionTsumogiri] != 0U) {
        return kActionTsumogiri;
    }
    u8 h34[34];
    for (int f = 0; f < 34; ++f) {
        h34[f] = static_cast<u8>(std::max<i8>(0, s.players.hand[p][f]));
    }
    const int mc = static_cast<int>(s.players.meld_counts[p]);
    int best_act = first_legal;
    int best_score = -1000000;
    auto eval_disc = [&](int act, int tile37) {
        const int f = to_tile_type(tile37);
        if (f < 0 || f >= 34 || h34[f] == 0U) {
            return;
        }
        --h34[f];
        const int sh = belief_detail::shanten_u8(tables, h34, mc);
        const bool ten = (sh == 0 && belief_detail::tenpai_mask_u8(tables, h34, mc) != 0ULL);
        ++h34[f];
        const u64 bit = 1ULL << static_cast<u32>(f);
        const int safe_rii = ((opp_rii_genb & bit) != 0ULL) ? 1 : 0;
        const int safe_riv = ((any_river & bit) != 0ULL) ? 1 : 0;
        const int is_term = (f >= 27 || (f % 9) == 0 || (f % 9) == 8) ? 1 : 0;
        const int rii_danger = (any_opp_rii && safe_rii == 0 && !s.players.riichi[p]) ? -1200 : 0;
        const int sc = (ten ? 1000 : (-sh * 40)) + safe_rii * 200 + rii_danger + safe_riv * 25 +
            is_term * 10 - (tile37 >= 34 ? 5 : 0);
        if (sc > best_score) {
            best_score = sc;
            best_act = act;
        }
    };
    for (int t = 0; t < kTileTypesWithRed; ++t) {
        if (s.legal_action_mask[t] != 0U) {
            eval_disc(t, t);
        }
    }
    if (s.legal_action_mask[kActionTsumogiri] != 0U && s.round.last_draw >= 0) {
        eval_disc(kActionTsumogiri, static_cast<int>(s.round.last_draw));
    }
    return best_act;
}

}  // namespace lw3_detail

}  // namespace hydra3::tpu_host
