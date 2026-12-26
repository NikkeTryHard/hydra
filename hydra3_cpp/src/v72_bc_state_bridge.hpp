#pragma once

#include "mahcu/action.hpp"
#include "mahcu/common.hpp"
#include "mahcu/evaluate.hpp"
#include "mahcu/state.hpp"
#include "mahcu/tables.hpp"

#ifdef HYDRA3_HAS_BC_RUST
#include "hydra3/hydra3_bc.h"
#endif

namespace hydra3::v72 {

// Populates hero's current-tile offered-win cache (`has_yaku`, `fan`, `fu` at `kWinCurrentTile`)
// using strictly public omote dora whenever Ron or Tsumo is legal. Matches `mahcu::yaku_lookahead`
// / `mahcu::judge_hand` identically without adding situational han (ippatsu, double riichi,
// rinshan, chankan, haitei/houtei, tenhou/chiihou), which downstream encoders and settlement
// paths add on top of the base cached hand score.
inline void populate_offered_win_yaku_for_hero(
    const mahcu::Tables& tables,
    const mahcu::RuleConfig& rules,
    mahcu::State& st
) noexcept {
    if (tables.yaku == nullptr) {
        return;
    }
    const bool can_tsumo = (st.legal_action_mask[mahcu::kActionTsumo] != 0U);
    const bool can_ron = (st.legal_action_mask[mahcu::kActionRon] != 0U);
    if (!can_tsumo && !can_ron) {
        return;
    }

    const int hero = static_cast<int>(st.current_player) & 3;
    mahcu::i8 omote_dora[mahcu::kTileTypes] = {};
    for (int d = 0; d < mahcu::kMaxDoraIndicators; ++d) {
        const int ind = static_cast<int>(st.round.dora_indicators[d]);
        if (ind >= 0 && ind < mahcu::kTileTypesWithRed) {
            omote_dora[mahcu::dora_of_indicator(mahcu::to_tile_type(ind))] += 1;
        }
    }

    const int prev_wind = (static_cast<int>(st.round.round) / mahcu::kPlayers) & 3;
    const int seat_wind = static_cast<int>(st.round.seat_wind[hero]) & 3;
    const bool riichi = (st.players.riichi[hero] != 0);

    if (can_tsumo) {
        const int win_tile = static_cast<int>(st.round.last_draw);
        if (win_tile < 0 || win_tile >= mahcu::kTileTypesWithRed) {
            return;
        }
        mahcu::i8 h37[mahcu::kTileTypesWithRed] = {};
        int tot = 0;
        for (int t = 0; t < mahcu::kTileTypesWithRed; ++t) {
            h37[t] = st.players.hand_with_red[hero][t];
            tot += static_cast<int>(h37[t]);
        }
        if ((tot % 3) == 2) {
            if (h37[win_tile] > 0) {
                h37[win_tile] = static_cast<mahcu::i8>(h37[win_tile] - 1);
            } else if (mahcu::is_red_tile(win_tile) && h37[mahcu::to_tile_type(win_tile)] > 0) {
                const int tf = mahcu::to_tile_type(win_tile);
                h37[tf] = static_cast<mahcu::i8>(h37[tf] - 1);
            } else if (mahcu::is_five_type(win_tile) && h37[mahcu::to_red(win_tile)] > 0) {
                const int rt = mahcu::to_red(win_tile);
                h37[rt] = static_cast<mahcu::i8>(h37[rt] - 1);
            }
        }
        const mahcu::YakuValue yv = mahcu::yaku_evaluate(
            tables,
            h37,
            st.players.melds[hero],
            st.players.meld_counts[hero],
            win_tile,
            riichi,
            false,
            prev_wind,
            seat_wind,
            omote_dora,
            rules.use_red_fives,
            nullptr,
            rules.enable_single_double_yakuman
        );
        st.players.has_yaku[hero][mahcu::kWinCurrentTile] = yv.has_yaku ? 1 : 0;
        st.players.fan[hero][mahcu::kWinCurrentTile] = yv.fan;
        st.players.fu[hero][mahcu::kWinCurrentTile] = yv.fu;
        return;
    }

    const int win_tile = static_cast<int>(st.round.target);
    if (win_tile < 0 || win_tile >= mahcu::kTileTypesWithRed) {
        return;
    }
    const mahcu::YakuValue yv = mahcu::yaku_evaluate(
        tables,
        st.players.hand_with_red[hero],
        st.players.melds[hero],
        st.players.meld_counts[hero],
        win_tile,
        riichi,
        true,
        prev_wind,
        seat_wind,
        omote_dora,
        rules.use_red_fives,
        nullptr,
        rules.enable_single_double_yakuman
    );
    st.players.has_yaku[hero][mahcu::kWinCurrentTile] = yv.has_yaku ? 1 : 0;
    st.players.fan[hero][mahcu::kWinCurrentTile] = yv.fan;
    st.players.fu[hero][mahcu::kWinCurrentTile] = yv.fu;
}

int run_bc_v72_cli(int argc, char** argv);

#ifdef HYDRA3_HAS_BC_RUST
void v72_bc_raw_to_mahcu_state(
    const H3BcV72RawDecision& raw,
    mahcu::State& st_out,
    const mahcu::Tables* tables = nullptr,
    const mahcu::RuleConfig& rules = mahcu::RuleConfig::tenhou_houou()
);
#endif

}  // namespace hydra3::v72
