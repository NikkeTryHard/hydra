#include "v72_search_r34_detail.cuh"

namespace hydra3::v72 {

bool rollback_public_state_to(
    const mahcu::State& root_state,
    int rollback_idx,
    mahcu::State& out
) noexcept {
    const int rstep = static_cast<int>(root_state.round.round_step);
    if (root_state.round.history_overflow || rollback_idx < 0 || rollback_idx >= rstep ||
        rstep > mahcu::kActionHistoryLength) {
        return false;
    }
    int disc_pop[4] = {0, 0, 0, 0};
    int meld_pop[4] = {0, 0, 0, 0};
    int kan_pop[4] = {0, 0, 0, 0};
    bool riichi_pop[4] = {false, false, false, false};
    int extra_draws = 0;
    // If rollback_idx starts on kActionRiichi, rollback_idx + 1 is the same-turn Riichi discard
    // (zero additional draw between rollback_idx and rollback_idx + 1).
    const int first_disc_idx =
        (static_cast<int>(root_state.round.action_history[1][rollback_idx]) == mahcu::kActionRiichi)
        ? (rollback_idx + 1)
        : rollback_idx;

    for (int j = rollback_idx; j < rstep; ++j) {
        const int p = static_cast<int>(root_state.round.action_history[0][j]);
        const int act = static_cast<int>(root_state.round.action_history[1][j]);
        const int tsu = static_cast<int>(root_state.round.action_history[2][j]);
        if (p < 0 || p >= 4) {
            return false;
        }
        if (tsu >= 0) {
            ++disc_pop[p];
            if (j > first_disc_idx) {
                ++extra_draws;
            }
        } else if (act == mahcu::kActionRiichi) {
            riichi_pop[p] = true;
        } else if (act >= mahcu::kActionPon && act <= mahcu::kActionChiRRed) {
            ++meld_pop[p];
            if (act == mahcu::kActionOpenKan) {
                ++kan_pop[p];
            }
            // Calls precede their own discard in action_history and replace one normal draw;
            // keep signed so Call (-1) cancels its subsequent discard (+1) cleanly.
            --extra_draws;
        } else if (act >= mahcu::kTileTypesWithRed && act < mahcu::kActionTsumogiri) {
            // Self-kan: reject Kakan (would require restoring Pon meld word cleanly)
            const int kf = act - mahcu::kTileTypesWithRed;
            const int mc = static_cast<int>(root_state.players.meld_counts[p]);
            bool found_ankan = false;
            for (int m = mc - 1; m >= 0; --m) {
                const mahcu::u16 mw = root_state.players.melds[p][m];
                if (!mahcu::meld_is_empty(mw) && mahcu::meld_target_type(mw) == kf &&
                    mahcu::meld_is_closed_kan(mw)) {
                    found_ankan = true;
                    break;
                }
            }
            if (!found_ankan) {
                return false;
            }
            ++meld_pop[p];
            ++kan_pop[p];
        } else {
            return false;
        }
    }
    // Account for Hero's pending turn draw at root_state (not yet recorded in action_history;
    // also cancels -1 from OpenKan+Rinshan and restores +1 on Ankan+Rinshan).
    if (root_state.round.target < 0 && root_state.round.last_draw >= 0) {
        ++extra_draws;
    }

    for (int p = 0; p < 4; ++p) {
        if (disc_pop[p] > static_cast<int>(root_state.players.discard_counts[p]) ||
            meld_pop[p] > static_cast<int>(root_state.players.meld_counts[p]) ||
            kan_pop[p] > static_cast<int>(root_state.players.n_kan[p])) {
            return false;
        }
    }

    out = root_state;
    const int root_hero = static_cast<int>(root_state.current_player) & 3;
    int total_kan_pop = 0;
    for (int p = 0; p < 4; ++p) {
        // NEVER leak ground-truth future furiten/waits or hidden opponent hands from root_state!
        out.players.furiten_by_discard[p] = false;
        out.players.furiten_by_pass[p] = false;
        for (int f = 0; f < mahcu::kTileTypes; ++f) {
            out.players.can_win[p][f] = false;
        }
        if (p != root_hero) {
            mahcu::i8 zero37[mahcu::kTileTypesWithRed]{};
            mahcu::set_player_hand(out.players, p, zero37);
        }

        const int old_dc = static_cast<int>(out.players.discard_counts[p]);
        const int new_dc = old_dc - disc_pop[p];
        for (int i = new_dc; i < old_dc && i < mahcu::kMaxRiverTiles; ++i) {
            out.players.river[p][i] = mahcu::kEmptyRiver;
        }
        out.players.discard_counts[p] = static_cast<mahcu::i8>(new_dc);

        const int old_mc = static_cast<int>(out.players.meld_counts[p]);
        const int new_mc = old_mc - meld_pop[p];
        for (int m = new_mc; m < old_mc && m < mahcu::kMaxMelds; ++m) {
            out.players.melds[p][m] = mahcu::kEmptyMeld;
        }
        out.players.meld_counts[p] = static_cast<mahcu::i8>(new_mc);
        out.players.n_kan[p] =
            static_cast<mahcu::i8>(static_cast<int>(out.players.n_kan[p]) - kan_pop[p]);
        total_kan_pop += kan_pop[p];

        bool concealed = true;
        for (int m = 0; m < new_mc && m < mahcu::kMaxMelds; ++m) {
            if (!mahcu::meld_is_empty(out.players.melds[p][m]) &&
                !mahcu::meld_is_closed_kan(out.players.melds[p][m])) {
                concealed = false;
                break;
            }
        }
        out.players.is_hand_concealed[p] = concealed;

        if (riichi_pop[p]) {
            if (out.players.riichi[p]) {
                out.round.score[p] += mahcu::kRiichiBetScore;
                if (out.round.kyotaku > 0) {
                    out.round.kyotaku = static_cast<mahcu::i8>(out.round.kyotaku - 1);
                }
            }
            out.players.riichi[p] = false;
            out.players.riichi_declared[p] = false;
            out.players.ippatsu[p] = false;
            out.players.double_riichi[p] = false;
        }
    }

    if (total_kan_pop > 0) {
        const int old_kd = static_cast<int>(out.round.n_kan_doras);
        const int new_kd = std::max(0, old_kd - total_kan_pop);
        for (int d = new_kd + 1; d < mahcu::kMaxDoraIndicators; ++d) {
            out.round.dora_indicators[d] = -1;
            out.round.ura_dora_indicators[d] = -1;
        }
        out.round.n_kan_doras = static_cast<mahcu::i8>(new_kd);
        out.round.last_deck_ix = static_cast<mahcu::i8>(
            std::max<int>(mahcu::kDeadWallTiles, out.round.last_deck_ix - total_kan_pop)
        );
    }
    out.round.next_deck_ix = std::min<mahcu::i32>(
        mahcu::kFirstDrawIndex,
        out.round.next_deck_ix + std::max(0, extra_draws)
    );
    for (int j = rollback_idx; j < rstep; ++j) {
        out.round.action_history[0][j] = -1;
        out.round.action_history[1][j] = -1;
        out.round.action_history[2][j] = -1;
    }
    out.round.round_step = rollback_idx;
    out.round.target = -1;
    out.round.draw_next = false;
    out.round.kan_declared = false;
    out.round.can_after_kan = false;
    out.round.can_robbing_kan = false;
    out.round.is_haitei = false;
    out.terminated = false;
    out.truncated = false;
    return true;
}

void build_bayes_post_event_state(
    const BayesCritEvent& ev,
    const mahcu::State& root_state,
    mahcu::State& post_out
) noexcept {
    post_out = ev.pre_state;
    const int opp = ev.opp & 3;
    if (ev.is_riichi_decl) {
        if (post_out.round.round_step < mahcu::kActionHistoryLength) {
            const int rs = post_out.round.round_step++;
            post_out.round.action_history[0][rs] = static_cast<mahcu::i8>(opp);
            post_out.round.action_history[1][rs] = static_cast<mahcu::i8>(mahcu::kActionRiichi);
            post_out.round.action_history[2][rs] = -1;
        }
        if (root_state.players.riichi[opp]) {
            post_out.round.score[opp] -= mahcu::kRiichiBetScore;
            post_out.round.kyotaku = static_cast<mahcu::i8>(post_out.round.kyotaku + 1);
            post_out.players.riichi[opp] = true;
            post_out.players.riichi_declared[opp] = false;
        } else {
            post_out.players.riichi[opp] = false;
            post_out.players.riichi_declared[opp] = true;
        }
        post_out.players.double_riichi[opp] = root_state.players.double_riichi[opp];
        post_out.players.ippatsu[opp] = true;
    }
    const int dc = static_cast<int>(post_out.players.discard_counts[opp]);
    if (dc >= 0 && dc < mahcu::kMaxRiverTiles && ev.tile37 >= 0 &&
        ev.tile37 < mahcu::kTileTypesWithRed) {
        post_out.players.river[opp][dc] =
            mahcu::river_pack_discard(ev.tile37, ev.is_tsumogiri, ev.is_riichi_decl);
        post_out.players.discard_counts[opp] = static_cast<mahcu::i8>(dc + 1);
    }
    if (post_out.round.round_step < mahcu::kActionHistoryLength && ev.tile37 >= 0 &&
        ev.tile37 < mahcu::kTileTypesWithRed) {
        const int rs = post_out.round.round_step++;
        post_out.round.action_history[0][rs] = static_cast<mahcu::i8>(opp);
        post_out.round.action_history[1][rs] = static_cast<mahcu::i8>(ev.tile37);
        post_out.round.action_history[2][rs] = ev.is_tsumogiri ? 1 : 0;
    }
}

void prepare_bayes_hero_public_state(mahcu::State& st, int hero_seat) noexcept {
    const int hero = hero_seat & 3;
    st.current_player = static_cast<mahcu::i8>(hero);
    st.round.target = -1;
    st.round.last_draw = -1;
    for (int a = 0; a < mahcu::kMaxActions; ++a) {
        st.legal_action_mask[a] = 0U;
        st.players.legal_action_mask[hero][a] = 0U;
    }
    st.legal_action_mask[mahcu::kActionPass] = 1U;
    st.players.legal_action_mask[hero][mahcu::kActionPass] = 1U;
}

std::vector<BayesCritEvent> select_causal_bayes_events(
    const mahcu::State& root_state,
    int hero_seat,
    int max_events
) {
    std::vector<BayesCritEvent> out;
    const int rstep = static_cast<int>(root_state.round.round_step);
    const int cap_ev = std::clamp(max_events, 1, 3);
    if (root_state.round.history_overflow || rstep <= 0 || rstep > mahcu::kActionHistoryLength) {
        return out;
    }
    for (int rel = 1; rel <= 3; ++rel) {
        const int opp = (hero_seat + rel) & 3;
        bool added = false;

        // Priority 1: Riichi declaration discard (100% frozen concealed hand since declaration!).
        if (root_state.players.riichi[opp] && root_state.players.meld_counts[opp] == 0) {
            int i_r = -1;
            for (int j = 0; j + 1 < rstep; ++j) {
                if (static_cast<int>(root_state.round.action_history[0][j]) == opp &&
                    static_cast<int>(root_state.round.action_history[1][j]) ==
                        mahcu::kActionRiichi) {
                    i_r = j;
                    break;
                }
            }
            if (i_r >= 0 && i_r + 1 < rstep &&
                static_cast<int>(root_state.round.action_history[0][i_r + 1]) == opp &&
                static_cast<int>(root_state.round.action_history[2][i_r + 1]) >= 0) {
                const int tile_d = static_cast<int>(root_state.round.action_history[1][i_r + 1]);
                const bool tsu =
                    (static_cast<int>(root_state.round.action_history[2][i_r + 1]) == 1);
                bool frozen_ok = (tile_d >= 0 && tile_d < mahcu::kTileTypesWithRed);
                for (int j = i_r + 2; j < rstep && frozen_ok; ++j) {
                    if (static_cast<int>(root_state.round.action_history[0][j]) == opp) {
                        if (static_cast<int>(root_state.round.action_history[2][j]) != 1) {
                            frozen_ok = false;
                        }
                    }
                }
                if (frozen_ok) {
                    BayesCritEvent ev{};
                    ev.opp = opp;
                    ev.hist_idx = i_r;
                    ev.tile37 = tile_d;
                    ev.is_riichi_decl = true;
                    ev.is_tsumogiri = tsu;
                    ev.target_mahcu_act = tsu ? mahcu::kActionRiichiTsumogiri
                                              : (mahcu::kActionRiichiDiscardFirst + tile_d);
                    ev.priority = 300;
                    if (rollback_public_state_to(root_state, i_r, ev.pre_state)) {
                        out.push_back(std::move(ev));
                        added = true;
                    }
                }
            }
        }

        // Priority 2: Non-Riichi opponent's most recent discard (0 intermediate draws, <=12 plies).
        if (!added && !root_state.players.riichi[opp]) {
            int i_last = -1;
            for (int j = rstep - 1; j >= 0; --j) {
                if (static_cast<int>(root_state.round.action_history[0][j]) == opp) {
                    i_last = j;
                    break;
                }
            }
            if (i_last >= 0 && (rstep - 1 - i_last) <= 12 &&
                static_cast<int>(root_state.round.action_history[2][i_last]) >= 0) {
                const int tile_d = static_cast<int>(root_state.round.action_history[1][i_last]);
                const bool tsu =
                    (static_cast<int>(root_state.round.action_history[2][i_last]) == 1);
                const bool just_riichi =
                    (i_last > 0 &&
                     static_cast<int>(root_state.round.action_history[0][i_last - 1]) == opp &&
                     static_cast<int>(root_state.round.action_history[1][i_last - 1]) ==
                         mahcu::kActionRiichi);
                if (tile_d >= 0 && tile_d < mahcu::kTileTypesWithRed) {
                    BayesCritEvent ev{};
                    ev.opp = opp;
                    ev.hist_idx = just_riichi ? (i_last - 1) : i_last;
                    ev.tile37 = tile_d;
                    ev.is_riichi_decl = just_riichi;
                    ev.is_tsumogiri = tsu;
                    if (just_riichi) {
                        ev.target_mahcu_act = tsu ? mahcu::kActionRiichiTsumogiri
                                                  : (mahcu::kActionRiichiDiscardFirst + tile_d);
                        ev.priority = 280;
                    } else {
                        ev.target_mahcu_act = tsu ? mahcu::kActionTsumogiri : tile_d;
                        ev.priority =
                            tsu ? (100 - (rstep - 1 - i_last)) : (200 - (rstep - 1 - i_last));
                    }
                    if (rollback_public_state_to(root_state, ev.hist_idx, ev.pre_state)) {
                        out.push_back(std::move(ev));
                    }
                }
            }
        }
    }
    std::sort(out.begin(), out.end(), [](const BayesCritEvent& a, const BayesCritEvent& b) {
        return a.priority > b.priority;
    });
    if (static_cast<int>(out.size()) > cap_ev) {
        out.resize(static_cast<Sz>(cap_ev));
    }
    return out;
}

void populate_bayes_pre_event_world_state(
    const BayesCritEvent& ev,
    const std::uint8_t* world_4x37,
    int hero_seat,
    const mahcu::Tables& tables,
    mahcu::State& st_out
) noexcept {
    st_out = ev.pre_state;
    const int opp = ev.opp & 3;
    const int rel_z = ((opp - (hero_seat & 3) + 4) & 3) - 1;
    st_out.current_player = static_cast<mahcu::i8>(opp);

    // Zero all furiten/can_win flags so no ground-truth future state can ever leak into opp view.
    for (int p = 0; p < 4; ++p) {
        st_out.players.furiten_by_discard[p] = false;
        st_out.players.furiten_by_pass[p] = false;
        for (int f = 0; f < mahcu::kTileTypes; ++f) {
            st_out.players.can_win[p][f] = false;
        }
    }

    mahcu::i8 h13[mahcu::kTileTypesWithRed]{};
    if (rel_z >= 0 && rel_z < 3 && world_4x37 != nullptr) {
        const std::uint8_t* wz = world_4x37 + static_cast<Sz>(rel_z) * 37U;
        for (int f = 0; f < mahcu::kTileTypesWithRed; ++f) {
            h13[f] = static_cast<mahcu::i8>(wz[f]);
        }
    }
    // Reconstruct rolled-back opponent waits and furiten strictly from counterfactual world +
    // rolled-back public river & action_history (zero leakage from root_state!).
    bool cw[mahcu::kTileTypes]{};
    mahcu::hand_can_win_all(tables, h13, cw);
    for (int f = 0; f < mahcu::kTileTypes; ++f) {
        st_out.players.can_win[opp][f] = cw[f];
    }
    bool fur_disc = false;
    const int opp_dc =
        std::clamp(static_cast<int>(st_out.players.discard_counts[opp]), 0, mahcu::kMaxRiverTiles);
    for (int slot = 0; slot < opp_dc; ++slot) {
        const int rt = mahcu::river_tile(st_out.players.river[opp][slot]);
        if (rt >= 0 && cw[mahcu::to_tile_type(rt)]) {
            fur_disc = true;
            break;
        }
    }
    st_out.players.furiten_by_discard[opp] = fur_disc;

    // Non-Riichi pass-furiten clears on draw/call (rules.hpp:123-125); reconstruct permanent
    // post-Riichi pass-furiten strictly from rolled-back action_history when opp is in Riichi.
    bool fur_pass = false;
    if (st_out.players.riichi[opp]) {
        const int pre_rstep =
            std::clamp(static_cast<int>(st_out.round.round_step), 0, mahcu::kActionHistoryLength);
        int rii_idx = -1;
        for (int hi = 0; hi < pre_rstep; ++hi) {
            if (static_cast<int>(st_out.round.action_history[0][hi]) == opp &&
                static_cast<int>(st_out.round.action_history[1][hi]) == mahcu::kActionRiichi) {
                rii_idx = hi;
                break;
            }
        }
        if (rii_idx >= 0) {
            for (int hi = rii_idx + 2; hi < pre_rstep; ++hi) {
                const int ep = static_cast<int>(st_out.round.action_history[0][hi]);
                const int ea = static_cast<int>(st_out.round.action_history[1][hi]);
                const int etsu = static_cast<int>(st_out.round.action_history[2][hi]);
                if (ep != opp && etsu >= 0 && ea >= 0 && ea < mahcu::kTileTypesWithRed &&
                    cw[mahcu::to_tile_type(ea)]) {
                    fur_pass = true;
                    break;
                }
            }
        }
    }
    st_out.players.furiten_by_pass[opp] = fur_pass;

    // Reconstruct exact pre-discard 14-tile hand = world_hand[k, opp] + discarded_tile.
    mahcu::i8 h37[mahcu::kTileTypesWithRed]{};
    mahcu::copy_hand37(h13, h37);
    const int t37 = ev.tile37;
    if (t37 >= 0 && t37 < mahcu::kTileTypesWithRed) {
        const int face = mahcu::to_tile_type(t37);
        const int rf = (face == 4) ? 34 : ((face == 13) ? 35 : ((face == 22) ? 36 : -1));
        const int cur_face_cnt =
            static_cast<int>(h37[face]) + ((rf >= 0) ? static_cast<int>(h37[rf]) : 0);
        if (cur_face_cnt < 4 && (t37 < 34 || h37[t37] == 0)) {
            h37[t37] = static_cast<mahcu::i8>(h37[t37] + 1);
        }
    }

    mahcu::u8 mask[mahcu::kMaxActions]{};
    const mahcu::RuleConfig rcfg = get_active_agari_rule_config_tls();
    // rollback_public_state_to restores next_deck_ix to opp's post-draw value, so live draws
    // remaining after this draw is (next_deck_ix - last_deck_ix + 1), matching rules.hpp:235.
    const int live_draws_left = std::max(
        0,
        static_cast<int>(st_out.round.next_deck_ix) - static_cast<int>(st_out.round.last_deck_ix) +
            1
    );
    st_out.round.is_haitei = (live_draws_left == 0);
    if (ev.is_tsumogiri && t37 >= 0 && t37 < mahcu::kTileTypesWithRed && h37[t37] > 0) {
        st_out.round.last_draw = static_cast<mahcu::i8>(t37);
        mahcu::mask_after_draw(tables, st_out, h37, opp, t37, rcfg, live_draws_left, mask);
    } else {
        st_out.round.last_draw = -1;
        for (int f = 0; f < mahcu::kTileTypesWithRed; ++f) {
            mask[f] = (h37[f] > 0) ? 1U : 0U;
        }
        const bool cannot_kan = mahcu::kan_limit_reached(st_out);
        if (!st_out.round.is_haitei && !cannot_kan) {
            for (int type = 0; type < mahcu::kTileTypes; ++type) {
                const bool can_kan = mahcu::hand_can_closed_kan(h37, type) ||
                    (st_out.players.pon[opp][type] > 0 && mahcu::hand_can_added_kan(h37, type));
                mask[mahcu::kTileTypesWithRed + type] = can_kan ? 1U : 0U;
            }
        }
        const bool can_riichi = !st_out.players.riichi[opp] &&
            st_out.players.is_hand_concealed[opp] &&
            live_draws_left >= mahcu::kMinLiveDrawsForRiichi &&
            st_out.round.score[opp] >= mahcu::kRiichiBetScore &&
            mahcu::hand_can_riichi(tables, h37);
        mask[mahcu::kActionRiichi] = can_riichi ? 1U : 0U;
    }
    mahcu::set_player_hand(st_out.players, opp, h37);
    for (int a = 0; a < mahcu::kMaxActions; ++a) {
        st_out.players.legal_action_mask[opp][a] = mask[a];
        st_out.legal_action_mask[a] = mask[a];
    }
}

}  // namespace hydra3::v72
