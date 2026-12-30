#pragma once

#include "mahcu/wire_v72/encode_context.hpp"

namespace mahcu {

inline void v72_encode_stage2b_offered(
    V72EncodeContext& c,
    const AgariCertRuleParams& cert_rules,
    bool can_tsumo,
    bool can_ron,
    int actor_mc,
    const int* live_or_unseen
) {
    using namespace token_wire_detail;

    const State& state = *c.state;
    const RuleConfig& rules = *c.rules;
    const int actor = c.actor;
    const int dealer = c.dealer;
    const int round_idx = c.round_idx;
    const int wall_rem = c.wall_rem;
    auto put = [&](int row, int col, float v) {
        c.put(row, col, v);
    };

    // 4b. Offered-win value/post-rank/CertBottom/CertTop (Seat[34] 112..115, Match[38] 112..116).
    if (can_ron || can_tsumo) {
        int hero_full[kTileTypes];
        for (int f = 0; f < kTileTypes; ++f) {
            hero_full[f] = static_cast<int>(state.players.hand[actor][f]);
        }
        v72_detail::v72_add_melds_face34(state.players.melds[actor], actor_mc, hero_full);
        const int target_t = static_cast<int>(state.round.target);
        const int win_face =
            (target_t >= 0 && target_t < kTileTypesWithRed) ? to_tile_type(target_t) : -1;
        if (!can_tsumo && win_face >= 0 && win_face < kTileTypes) {
            ++hero_full[win_face];
        }

        const bool actor_rii = (state.players.riichi[actor] != 0);
        int num_omote_dora = 0;
        int obs_ura_k = 0;
        for (int d = 0; d < kMaxDoraIndicators; ++d) {
            const int di = static_cast<int>(state.round.dora_indicators[d]);
            if (di >= 0 && di < kTileTypesWithRed) {
                ++num_omote_dora;
                if (actor_rii && rules.enable_ura_dora) {
                    const int ui = static_cast<int>(state.round.ura_dora_indicators[d]);
                    if (ui >= 0 && ui < kTileTypesWithRed) {
                        const int df = v72_detail::dora_next_face(to_tile_type(ui));
                        obs_ura_k += hero_full[df];
                    }
                }
            }
        }

        int total_melds = 0;
        for (int p = 0; p < kPlayers; ++p) {
            total_melds += static_cast<int>(state.players.meld_counts[p]);
        }
        const int live_draws_made = kFirstDrawIndex - static_cast<int>(state.round.next_deck_ix);
        const bool pure_first_turn = (live_draws_made <= kPlayers) && (total_melds == 0);

        OfferedWinV72In ow_in{};
        for (int p = 0; p < kPlayers; ++p) {
            ow_in.scores_pts[p] = static_cast<std::int32_t>(state.round.score[p]) * 100;
            ow_in.init_wind[p] = static_cast<std::uint8_t>(state.round.init_wind[p] & 3);
        }
        ow_in.actor = actor;
        ow_in.dealer = dealer;
        ow_in.round_num = round_idx;
        ow_in.honba = static_cast<int>(state.round.honba);
        ow_in.kyotaku = static_cast<int>(state.round.kyotaku);
        ow_in.live_wall = wall_rem;
        ow_in.can_ron = can_ron;
        ow_in.can_tsumo = can_tsumo;
        ow_in.ron_target_seat = static_cast<int>(state.round.last_player);
        ow_in.fan_raw = static_cast<int>(state.players.fan[actor][kWinCurrentTile]);
        ow_in.fu_raw = static_cast<int>(state.players.fu[actor][kWinCurrentTile]);
        ow_in.obs_ura_k = obs_ura_k;
        ow_in.actor_riichi = actor_rii;
        ow_in.actor_ippatsu = (state.players.ippatsu[actor] != 0);
        ow_in.actor_double_riichi = (state.players.double_riichi[actor] != 0);
        ow_in.after_kan = (state.round.can_after_kan != 0);
        ow_in.robbing_kan = (state.round.kan_declared != 0);
        ow_in.is_haitei = (state.round.is_haitei != 0);
        ow_in.pure_first_turn = pure_first_turn;
        ow_in.pao_active =
            v72_detail::v72_pao_active_from_melds(state.players.melds[actor], actor_mc, rules);
        ow_in.num_ura_slots = rules.enable_ura_dora ? num_omote_dora : 0;
        ow_in.cert_rules = cert_rules;

        const OfferedWinV72Out ow =
            compute_v72_offered_win_features(ow_in, live_or_unseen, hero_full);
        put(34, 112, ow.seat34_112_han_norm);
        put(34, 113, ow.seat34_113_pts_norm);
        put(34, 114, ow.seat34_114_post_rank);
        put(34, 115, ow.seat34_115_rank_gain);
        put(38, 112, ow.match38_112_ends_game);
        put(38, 113, ow.match38_113_escapes_4th);
        put(38, 114, ow.match38_114_is_cert_bottom);
        put(38, 115, ow.match38_115_wins_1st);
        put(38, 116, ow.match38_116_still_4th_ends);
    }
}

}  // namespace mahcu
