#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

#include "wire_gpu_test_support.hpp"

namespace {

inline float bf_to_f(mahcu::u16 b) {
    return mahcu::v72_detail::bf16_bits_to_float(b);
}

inline mahcu::u16 f_to_bf(float v) {
    return mahcu::token_wire_detail::float_to_bfloat16_bits(v);
}

inline int perm_face34(int f, const int perm[3]) {
    return (f >= 0 && f < 27) ? (perm[f / 9] * 9 + (f % 9)) : f;
}

inline int perm_tile37(int t, const int perm[3]) {
    if (t >= 0 && t < 27) {
        return perm[t / 9] * 9 + (t % 9);
    }
    if (t >= 34 && t <= 36) {
        return 34 + perm[t - 34];
    }
    return t;
}

inline int perm_action_id(int act, const int perm[3]) {
    if (act >= 0 && act < mahcu::kTileTypesWithRed) {
        return perm_tile37(act, perm);
    }
    if (act >= mahcu::kTileTypesWithRed && act < mahcu::kActionTsumogiri) {
        return mahcu::kTileTypesWithRed + perm_face34(act - mahcu::kTileTypesWithRed, perm);
    }
    if (act >= mahcu::kActionRiichiDiscardFirst && act < mahcu::kActionRiichiTsumogiri) {
        return mahcu::kActionRiichiDiscardFirst +
            perm_tile37(act - mahcu::kActionRiichiDiscardFirst, perm);
    }
    return act;
}

inline void set_hand_v73_with_ts(
    const mahcu::TableSet& ts,
    mahcu::State& s,
    int p,
    const std::vector<int>& tiles37
) {
    std::memset(s.players.hand[p], 0, sizeof(s.players.hand[p]));
    std::memset(s.players.hand_with_red[p], 0, sizeof(s.players.hand_with_red[p]));
    std::memset(s.players.can_win[p], 0, sizeof(s.players.can_win[p]));
    for (int t : tiles37) {
        ++s.players.hand_with_red[p][t];
        ++s.players.hand[p][mahcu::to_tile_type(t)];
    }
    mahcu::hand_can_win_all(ts.view, s.players.hand_with_red[p], s.players.can_win[p]);
}

inline mahcu::State permute_state_s3(const mahcu::State& src, const int perm[3]) {
    mahcu::State dst = src;
    if (src.round.target >= 0 && src.round.target < mahcu::kTileTypesWithRed) {
        dst.round.target = static_cast<mahcu::i8>(perm_tile37(src.round.target, perm));
    }
    if (src.round.last_draw >= 0 && src.round.last_draw < mahcu::kTileTypesWithRed) {
        dst.round.last_draw = static_cast<mahcu::i8>(perm_tile37(src.round.last_draw, perm));
    }
    for (int i = 0; i < mahcu::kPhysicalTiles; ++i) {
        if (src.round.deck[i] >= 0 && src.round.deck[i] < mahcu::kTileTypesWithRed) {
            dst.round.deck[i] = static_cast<mahcu::i8>(perm_tile37(src.round.deck[i], perm));
        }
    }
    for (int d = 0; d < mahcu::kMaxDoraIndicators; ++d) {
        if (src.round.dora_indicators[d] >= 0) {
            dst.round.dora_indicators[d] =
                static_cast<mahcu::i8>(perm_tile37(src.round.dora_indicators[d], perm));
        }
        if (src.round.ura_dora_indicators[d] >= 0) {
            dst.round.ura_dora_indicators[d] =
                static_cast<mahcu::i8>(perm_tile37(src.round.ura_dora_indicators[d], perm));
        }
    }
    const int rstep =
        mahcu::clamp_int(static_cast<int>(src.round.round_step), 0, mahcu::kActionHistoryLength);
    for (int stp = 0; stp < rstep; ++stp) {
        const int act = static_cast<int>(src.round.action_history[1][stp]) & 0x7F;
        dst.round.action_history[1][stp] = static_cast<mahcu::i8>(perm_action_id(act, perm));
    }
    for (int p = 0; p < mahcu::kPlayers; ++p) {
        std::memset(dst.players.hand[p], 0, sizeof(dst.players.hand[p]));
        std::memset(dst.players.hand_with_red[p], 0, sizeof(dst.players.hand_with_red[p]));
        std::memset(dst.players.can_win[p], 0, sizeof(dst.players.can_win[p]));
        std::memset(dst.players.legal_action_mask[p], 0, sizeof(dst.players.legal_action_mask[p]));
        for (int f = 0; f < mahcu::kTileTypes; ++f) {
            dst.players.hand[p][perm_face34(f, perm)] = src.players.hand[p][f];
            dst.players.can_win[p][perm_face34(f, perm)] = src.players.can_win[p][f];
        }
        for (int t = 0; t < mahcu::kTileTypesWithRed; ++t) {
            dst.players.hand_with_red[p][perm_tile37(t, perm)] = src.players.hand_with_red[p][t];
        }
        for (int a = 0; a < mahcu::kMaxActions; ++a) {
            if (src.players.legal_action_mask[p][a] != 0U) {
                dst.players.legal_action_mask[p][perm_action_id(a, perm)] =
                    src.players.legal_action_mask[p][a];
            }
        }
        const int dc = static_cast<int>(src.players.discard_counts[p]);
        for (int s = 0; s < dc && s < mahcu::kMaxRiverTiles; ++s) {
            const mahcu::u16 rv = src.players.river[p][s];
            const int rt = mahcu::river_tile(rv);
            if (rt >= 0) {
                dst.players.river[p][s] = static_cast<mahcu::u16>(
                    (rv & static_cast<mahcu::u16>(~mahcu::kRiverTileMask)) |
                    (static_cast<mahcu::u16>(perm_tile37(rt, perm)) & mahcu::kRiverTileMask)
                );
            }
        }
        const int mc = static_cast<int>(src.players.meld_counts[p]);
        for (int m = 0; m < mc && m < mahcu::kMaxMelds; ++m) {
            const mahcu::u16 mw = src.players.melds[p][m];
            if (!mahcu::meld_is_empty(mw)) {
                const int ma = perm_action_id(mahcu::meld_action(mw), perm);
                dst.players.melds[p][m] = mahcu::meld_make(
                    ma,
                    perm_tile37(mahcu::meld_target_tile(mw), perm),
                    mahcu::meld_src(mw)
                );
            }
        }
    }
    std::memset(dst.legal_action_mask, 0, sizeof(dst.legal_action_mask));
    for (int a = 0; a < mahcu::kMaxActions; ++a) {
        if (src.legal_action_mask[a] != 0U) {
            dst.legal_action_mask[perm_action_id(a, perm)] = src.legal_action_mask[a];
        }
    }
    return dst;
}

}  // namespace
