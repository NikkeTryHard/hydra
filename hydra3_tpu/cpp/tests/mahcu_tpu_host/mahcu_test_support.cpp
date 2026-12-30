#include "tests/mahcu_tpu_host/host_tests.hpp"

namespace hydra3_tpu_tests::mahcu_tpu_host {

int t34_perm_face(int f, const int pi[3]) noexcept {
    return (f >= 0 && f < 27) ? (pi[f / 9] * 9 + (f % 9)) : f;
}

int t34_perm_t37(int t, const int pi[3]) noexcept {
    if (t >= 0 && t < 27) {
        return t34_perm_face(t, pi);
    }
    if (t >= 34 && t < 37) {
        return 34 + pi[t - 34];
    }
    return t;
}

int t34_perm_act(int a, const int pi[3]) noexcept {
    if (a >= 0 && a < 37) {
        return t34_perm_t37(a, pi);
    }
    if (a >= 37 && a < 71) {
        return 37 + t34_perm_face(a - 37, pi);
    }
    if (a >= 87 && a < 124) {
        return 87 + t34_perm_t37(a - 87, pi);
    }
    return a;
}

u16 t34_perm_meld(u16 mw, const int pi[3]) noexcept {
    if (meld_is_empty(mw)) {
        return mw;
    }
    const int act = meld_action(mw);
    const int tgt = meld_target_tile(mw);
    const int src = meld_src(mw);
    return meld_make(t34_perm_act(act, pi), t34_perm_t37(tgt, pi), src);
}

u16 t34_perm_river(u16 rv, const int pi[3]) noexcept {
    if (rv == kEmptyRiver) {
        return rv;
    }
    const int t = static_cast<int>(rv & kRiverTileMask);
    return static_cast<u16>((rv & ~kRiverTileMask) | static_cast<u16>(t34_perm_t37(t, pi)));
}

State t34_perm_state_full(const State& src, const int pi[3]) noexcept {
    State dst = src;
    std::memset(dst.legal_action_mask, 0, sizeof(dst.legal_action_mask));
    for (int a = 0; a < kMaxActions; ++a) {
        if (src.legal_action_mask[a] != 0U) {
            dst.legal_action_mask[t34_perm_act(a, pi)] = src.legal_action_mask[a];
        }
    }
    for (int p = 0; p < kPlayers; ++p) {
        i8 h37[kTileTypesWithRed] = {};
        for (int t = 0; t < kTileTypesWithRed; ++t) {
            h37[t34_perm_t37(t, pi)] = src.players.hand_with_red[p][t];
        }
        set_player_hand(dst.players, p, h37);
        std::memset(dst.players.legal_action_mask[p], 0, kMaxActions);
        for (int a = 0; a < kMaxActions; ++a) {
            if (src.players.legal_action_mask[p][a] != 0U) {
                dst.players.legal_action_mask[p][t34_perm_act(a, pi)] =
                    src.players.legal_action_mask[p][a];
            }
        }
        for (int f = 0; f < kTileTypes; ++f) {
            dst.players.can_win[p][t34_perm_face(f, pi)] = src.players.can_win[p][f];
            dst.players.pon[p][t34_perm_face(f, pi)] = src.players.pon[p][f];
        }
        for (int m = 0; m < kMaxMelds; ++m) {
            dst.players.melds[p][m] = t34_perm_meld(src.players.melds[p][m], pi);
        }
        for (int s = 0; s < kMaxRiverTiles; ++s) {
            dst.players.river[p][s] = t34_perm_river(src.players.river[p][s], pi);
        }
    }
    const int rstep = std::min<int>(src.round.round_step, kActionHistoryLength);
    for (int hi = 0; hi < rstep; ++hi) {
        if (src.round.action_history[0][hi] >= 0) {
            const int ea = static_cast<int>(src.round.action_history[1][hi]) & 0x7F;
            dst.round.action_history[1][hi] = static_cast<i8>(t34_perm_act(ea, pi));
        }
    }
    for (int ix = 0; ix < kPhysicalTiles; ++ix) {
        const int t = static_cast<int>(src.round.deck[ix]);
        if (t >= 0 && t < kTileTypesWithRed) {
            dst.round.deck[ix] = static_cast<i8>(t34_perm_t37(t, pi));
        }
    }
    if (src.round.last_draw >= 0 && src.round.last_draw < kTileTypesWithRed) {
        dst.round.last_draw = static_cast<i8>(t34_perm_t37(src.round.last_draw, pi));
    }
    if (src.round.target >= 0 && src.round.target < kTileTypesWithRed) {
        dst.round.target = static_cast<i8>(t34_perm_t37(src.round.target, pi));
    }
    for (int d = 0; d < kMaxDoraIndicators; ++d) {
        if (src.round.dora_indicators[d] >= 0 && src.round.dora_indicators[d] < kTileTypesWithRed) {
            dst.round.dora_indicators[d] =
                static_cast<i8>(t34_perm_t37(src.round.dora_indicators[d], pi));
        }
        if (src.round.ura_dora_indicators[d] >= 0 &&
            src.round.ura_dora_indicators[d] < kTileTypesWithRed) {
            dst.round.ura_dora_indicators[d] =
                static_cast<i8>(t34_perm_t37(src.round.ura_dora_indicators[d], pi));
        }
    }
    return dst;
}

void t34_set_hand_tiles(State& st, int p, const std::vector<int>& tiles) noexcept {
    i8 h[kTileTypesWithRed] = {};
    for (const int t : tiles) {
        ++h[t];
    }
    set_player_hand(st.players, p, h);
}

int ext_test_pick_det_cand_idx(
    const mahcu::State& st,
    const std::int32_t* cand_actions,
    int lc
) noexcept {
    if (lc <= 1) {
        return 0;
    }
    for (int i = 0; i < lc; ++i) {
        if (cand_actions[i] == mahcu::kActionTsumo || cand_actions[i] == mahcu::kActionRon) {
            return i;
        }
    }
    return (static_cast<int>(st.round.round_step) + (static_cast<int>(st.current_player) & 3)) % lc;
}

}  // namespace hydra3_tpu_tests::mahcu_tpu_host
