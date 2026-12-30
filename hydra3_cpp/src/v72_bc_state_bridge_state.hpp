#pragma once

#ifdef HYDRA3_HAS_BC_RUST

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "hydra3/hydra3_bc.h"
#include "mahcu/action.hpp"
#include "mahcu/common.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/river.hpp"
#include "mahcu/unseen_pool.hpp"
#include "v72_bc_state_bridge_hand.hpp"

namespace hydra3::v72::bc_bridge_detail {

inline void fold_hand34(mahcu::PlayerState& players, int p) noexcept {
    for (int f = 0; f < mahcu::kTileTypes; ++f) {
        players.hand[p][f] = players.hand_with_red[p][f];
    }
    players.hand[p][4] = static_cast<mahcu::i8>(players.hand[p][4] + players.hand_with_red[p][34]);
    players.hand[p][13] =
        static_cast<mahcu::i8>(players.hand[p][13] + players.hand_with_red[p][35]);
    players.hand[p][22] =
        static_cast<mahcu::i8>(players.hand[p][22] + players.hand_with_red[p][36]);
}

inline void populate_omniscient_hands_and_waits(
    const H3BcV72RawDecision& raw,
    int hero,
    mahcu::State& st
) noexcept {
    const H3MjaiPublicState& pub = raw.pub;
    for (int p = 0; p < mahcu::kPlayers; ++p) {
        for (int t = 0; t < mahcu::kTileTypesWithRed; ++t) {
            st.players.hand_with_red[p][t] = static_cast<mahcu::i8>(raw.all_hands_with_red[p][t]);
        }
        fold_hand34(st.players, p);

        mahcu::i8 h34[mahcu::kTileTypes];
        int tot = 0;
        for (int f = 0; f < mahcu::kTileTypes; ++f) {
            h34[f] = st.players.hand[p][f];
            tot += static_cast<int>(h34[f]);
        }
        if (p == hero && (tot % 3) == 2 && pub.last_draw >= 0 &&
            pub.last_draw < mahcu::kTileTypesWithRed) {
            const int ldf = mahcu::to_tile_type(static_cast<int>(pub.last_draw));
            if (h34[ldf] > 0) {
                h34[ldf] = static_cast<mahcu::i8>(h34[ldf] - 1);
            }
        }
        compute_can_win34(h34, st.players.can_win[p]);
    }
}

inline void populate_unseen_pool_and_dora(
    const H3BcV72RawDecision& raw,
    int total_kans,
    mahcu::State& st
) noexcept {
    const H3MjaiPublicState& pub = raw.pub;

    int unseen[mahcu::kTileTypesWithRed];
    std::fill_n(unseen, mahcu::kTileTypes, mahcu::kCopiesPerTile);
    unseen[4] = 3;
    unseen[13] = 3;
    unseen[22] = 3;
    unseen[34] = 1;
    unseen[35] = 1;
    unseen[36] = 1;

    for (int p = 0; p < mahcu::kPlayers; ++p) {
        for (int t = 0; t < mahcu::kTileTypesWithRed; ++t) {
            unseen[t] -= static_cast<int>(raw.all_hands_with_red[p][t]);
        }
        const int rl = std::clamp<int>(pub.river_len[p], 0, mahcu::kMaxRiverTiles);
        for (int r = 0; r < rl; ++r) {
            if ((pub.river_flags[p][r] & 4U) != 0U) {
                continue;
            }
            const int t37 =
                std::clamp<int>(pub.river_tile37[p][r], 0, mahcu::kTileTypesWithRed - 1);
            unseen[t37] -= 1;
        }
        const int ml = std::clamp<int>(pub.meld_len[p], 0, mahcu::kMaxMelds);
        for (int m = 0; m < ml; ++m) {
            const std::uint8_t kind = pub.meld_kind[p][m];
            if (kind < 4U || kind > 8U) {
                continue;
            }
            const int cnt = (kind == 4U || kind == 5U) ? 3 : 4;
            for (int k = 0; k < cnt; ++k) {
                const int f = std::clamp<int>(pub.meld_faces[p][m][k], 0, mahcu::kTileTypes - 1);
                const int t37 = (pub.meld_red[p][m][k] != 0U) ? mahcu::to_red(f) : f;
                unseen[t37] -= 1;
            }
        }
    }

    const int raw_dlen = std::clamp<int>(pub.dora_len, 0, mahcu::kMaxDoraIndicators);
    for (int i = 0; i < raw_dlen; ++i) {
        const int di = static_cast<int>(pub.dora[i]);
        if (di >= 0 && di < mahcu::kTileTypesWithRed) {
            unseen[di] -= 1;
        }
    }
    for (int t = 0; t < mahcu::kTileTypesWithRed; ++t) {
        unseen[t] = std::max(0, unseen[t]);
    }
    std::fill_n(st.round.deck, mahcu::kPhysicalTiles, static_cast<mahcu::i8>(-1));

    const int dlen = std::max(1, raw_dlen);
    st.round.n_kan_doras = static_cast<mahcu::i8>(std::max(0, dlen - 1));
    for (int i = 0; i < mahcu::kMaxDoraIndicators; ++i) {
        const int di = (i < raw_dlen) ? static_cast<int>(pub.dora[i]) : -1;
        st.round.dora_indicators[i] = static_cast<mahcu::i8>(di);
        st.round.ura_dora_indicators[i] = -1;
        if (i < raw_dlen && di >= 0 && di < mahcu::kTileTypesWithRed) {
            const int dix = mahcu::kFirstDoraIndicatorIndex - 2 * i;
            if (dix >= 0 && dix < mahcu::kPhysicalTiles) {
                st.round.deck[dix] = static_cast<mahcu::i8>(di);
            }
        }
    }

    const int capped_kans = std::clamp(total_kans, 0, mahcu::kMaxKansPerRound);
    const int last_ix = mahcu::kDeadWallTiles + capped_kans;
    const int next_ix = std::clamp(
        last_ix + static_cast<int>(pub.live_wall) - 1,
        mahcu::kDeadWallTiles - 1,
        mahcu::kPhysicalTiles - 1
    );
    st.round.last_deck_ix = static_cast<mahcu::i8>(last_ix);
    st.round.next_deck_ix = static_cast<mahcu::i32>(next_ix);

    const int hi_ix = std::min(next_ix, mahcu::kPhysicalTiles - 1);
    const int n_kan_doras = static_cast<int>(st.round.n_kan_doras);
    int cur_t = 0;
    for (int ix = 0; ix <= hi_ix; ++ix) {
        if (!mahcu::deck_slot_is_unseen(ix, hi_ix, n_kan_doras, capped_kans, true)) {
            continue;
        }
        while (cur_t < mahcu::kTileTypesWithRed && unseen[cur_t] <= 0) {
            ++cur_t;
        }
        if (cur_t >= mahcu::kTileTypesWithRed) {
            break;
        }
        st.round.deck[ix] = static_cast<mahcu::i8>(cur_t);
        --unseen[cur_t];
    }
}

inline void reconstruct_action_history_v72(
    const H3BcV72RawDecision& raw,
    mahcu::State& st
) noexcept {
    struct HistEvV72 {
        std::uint16_t pos = 0U;
        std::uint8_t ord = 0U;  // 0=riichi, 1=discard, 2=meld/orig_pon, 3=kakan
        std::int8_t player = 0;
        std::int8_t action = 0;
        std::int8_t tsumo = -1;
    };

    const H3MjaiPublicState& pub = raw.pub;
    std::array<HistEvV72, kMaxBridgeEvents> evs{};
    std::size_t n_evs = 0U;
    auto push_ev = [&](std::uint16_t pos, std::uint8_t ord, int p, int act, int tsumo) noexcept {
        if (n_evs < evs.size()) {
            evs[n_evs++] = {
                pos,
                ord,
                static_cast<std::int8_t>(p),
                static_cast<std::int8_t>(act),
                static_cast<std::int8_t>(tsumo)
            };
        }
    };

    for (int p = 0; p < mahcu::kPlayers; ++p) {
        const int rl = std::clamp<int>(pub.river_len[p], 0, mahcu::kMaxRiverTiles);
        for (int r = 0; r < rl; ++r) {
            const std::uint8_t fl = pub.river_flags[p][r];
            const std::uint16_t hp_pos = pub.river_pos[p][r];
            if ((fl & 2U) != 0U) {
                push_ev(hp_pos, 0U, p, mahcu::kActionRiichi, -1);
            }
            const int t37 =
                std::clamp<int>(pub.river_tile37[p][r], 0, mahcu::kTileTypesWithRed - 1);
            push_ev(hp_pos, 1U, p, t37, ((fl & 1U) != 0U) ? 1 : 0);
        }
        const int ml = std::clamp<int>(pub.meld_len[p], 0, mahcu::kMaxMelds);
        for (int m = 0; m < ml; ++m) {
            const mahcu::u16 mw = st.players.melds[p][m];
            if (mahcu::meld_is_empty(mw)) {
                continue;
            }
            const int mact = mahcu::meld_action(mw);
            if (pub.meld_kind[p][m] == 8U) {
                const bool has_exact_pon = (raw.pon_pos[p][m] >= 0);
                const std::uint16_t orig_pos = has_exact_pon
                    ? static_cast<std::uint16_t>(raw.pon_pos[p][m])
                    : find_kakan_pon_pos_fallback(pub, p, m);
                const bool has_red =
                    has_exact_pon ? (raw.pon_has_red[p][m] != 0U) : mahcu::meld_contains_red(mw);
                push_ev(orig_pos, 2U, p, has_red ? mahcu::kActionPonRed : mahcu::kActionPon, -1);
                push_ev(pub.meld_call_pos[p][m], 3U, p, mact, -1);
            } else {
                push_ev(pub.meld_call_pos[p][m], 2U, p, mact, -1);
            }
        }
    }

    std::sort(
        evs.begin(),
        evs.begin() + static_cast<std::ptrdiff_t>(n_evs),
        [](const HistEvV72& a, const HistEvV72& b) noexcept {
            return (a.pos != b.pos) ? (a.pos < b.pos) : (a.ord < b.ord);
        }
    );

    const auto cap = static_cast<std::size_t>(mahcu::kActionHistoryLength);
    const std::size_t n_hist = std::min(n_evs, cap);
    st.round.round_step = static_cast<mahcu::i32>(n_hist);
    st.round.history_overflow = (n_evs > cap);
    for (std::size_t i = 0U; i < n_hist; ++i) {
        st.round.action_history[0][i] = evs[i].player;
        st.round.action_history[1][i] = evs[i].action;
        st.round.action_history[2][i] = evs[i].tsumo;
    }
}

}  // namespace hydra3::v72::bc_bridge_detail

#endif
