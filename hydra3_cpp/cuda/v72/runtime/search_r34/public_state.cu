#include "v72_search_r34_detail.cuh"

namespace hydra3::v72 {

void v72_extract_public_search_state(
    const mahcu::State& st,
    const mahcu::Tables& host_tables,
    V72OorasuState& oo,
    float row_sums_4_out[4],
    float col_sums_37_out[37]
) {
    oo = {};
    const int hero = static_cast<int>(st.current_player) & 3;
    oo.hero_seat = static_cast<std::uint8_t>(hero);
    oo.dealer = static_cast<std::uint8_t>(st.round.dealer & 3);
    oo.round_num = static_cast<std::uint8_t>(std::max(0, static_cast<int>(st.round.round)));
    oo.kyotaku = static_cast<std::uint8_t>(std::max(0, static_cast<int>(st.round.kyotaku)));
    oo.honba = static_cast<std::uint8_t>(std::max(0, static_cast<int>(st.round.honba)));
    const int live_w = std::clamp(
        static_cast<int>(st.round.next_deck_ix) - static_cast<int>(st.round.last_deck_ix) + 1,
        0,
        70
    );
    oo.live_wall = static_cast<std::uint8_t>(live_w);
    for (int p = 0; p < 4; ++p) {
        oo.scores[p] = st.round.score[p] * 100;
        oo.init_wind[p] = static_cast<std::uint8_t>(st.round.init_wind[p] & 3);
    }
    oo.can_ron = (st.legal_action_mask[mahcu::kActionRon] != 0U) ? 1U : 0U;
    oo.can_tsumo = (st.legal_action_mask[mahcu::kActionTsumo] != 0U) ? 1U : 0U;
    // Public omote dora counts ONLY (never reads hidden ura_dora_indicators!).
    mahcu::i8 omote_dora[mahcu::kTileTypes]{};
    int n_dora_ind = 0;
    for (int d = 0; d < mahcu::kMaxDoraIndicators; ++d) {
        const int ind = static_cast<int>(st.round.dora_indicators[d]);
        if (ind >= 0 && ind < mahcu::kTileTypesWithRed) {
            omote_dora[mahcu::dora_of_indicator(mahcu::to_tile_type(ind))] += 1;
            ++n_dora_ind;
        }
    }
    const mahcu::RuleConfig active_rules = get_active_agari_rule_config_tls();
    const bool hero_riichi = (st.players.riichi[hero] != 0);
    oo.hero_riichi = hero_riichi ? 1U : 0U;
    oo.num_ura_slots = active_rules.enable_ura_dora
        ? static_cast<std::uint8_t>(std::clamp(n_dora_ind, 0, 5))
        : static_cast<std::uint8_t>(0U);
    oo.ura_hit_probs[0] = 1.0F;
    const bool hero_ippatsu =
        active_rules.enable_ippatsu && (st.players.ippatsu[hero] != 0) && hero_riichi;
    const bool hero_dbl_riichi = (st.players.double_riichi[hero] != 0);
    int ron_base_fan = 0;
    int ron_base_fu = 30;
    bool ron_is_ym = false;
    int tsumo_base_fan = 0;
    int tsumo_base_fu = 30;
    bool tsumo_is_ym = false;
    if (oo.can_ron != 0U && st.round.last_player >= 0 && st.round.last_player < 4) {
        oo.ron_target_seat = static_cast<std::uint8_t>(st.round.last_player);
        const bool robbing = (st.round.kan_declared != 0);
        const bool houtei = (st.round.is_haitei != 0) && !robbing;
        const int sit_han = (hero_ippatsu ? 1 : 0) + (hero_dbl_riichi ? 1 : 0) + (robbing ? 1 : 0) +
            (houtei ? 1 : 0);
        if (host_tables.yaku != nullptr && st.round.target >= 0 &&
            st.round.target < mahcu::kTileTypesWithRed) {
            const mahcu::YakuValue yv = mahcu::yaku_evaluate(
                host_tables,
                st.players.hand_with_red[hero],
                st.players.melds[hero],
                st.players.meld_counts[hero],
                st.round.target,
                hero_riichi,
                true,
                st.round.round / mahcu::kPlayers,
                st.round.seat_wind[hero],
                omote_dora,
                active_rules.use_red_fives,
                nullptr,
                active_rules.enable_single_double_yakuman
            );
            const bool is_ym = yv.has_yaku && (yv.fu == 0);
            if (is_ym || yv.has_yaku || sit_han > 0) {
                const int fan = is_ym ? std::max(1, static_cast<int>(yv.fan))
                                      : std::max(1, static_cast<int>(yv.fan) + sit_han);
                const int fu = is_ym ? 0 : std::max(20, static_cast<int>(yv.fu));
                ron_base_fan = fan;
                ron_base_fu = fu;
                ron_is_ym = is_ym;
                const int bp = mahcu::yaku_score(fan, fu, active_rules.enable_kiriage_mangan);
                oo.ron_pts = ceil100_hd(bp * ((hero == static_cast<int>(oo.dealer)) ? 6 : 4));
            }
        } else {
            const int fan = std::max(1, 1 + sit_han);
            ron_base_fan = fan;
            ron_base_fu = 30;
            const int bp = mahcu::yaku_score(fan, 30, active_rules.enable_kiriage_mangan);
            oo.ron_pts = ceil100_hd(bp * ((hero == static_cast<int>(oo.dealer)) ? 6 : 4));
        }
    }
    if (oo.can_tsumo != 0U) {
        const bool after_kan = (st.round.can_after_kan != 0);
        const bool is_haitei = (st.round.is_haitei != 0) && !after_kan;
        const bool pure_first = mahcu::is_uninterrupted_first_turn(st, st.round.next_deck_ix);
        const int sit_han = (after_kan ? 1 : 0) + (hero_ippatsu ? 1 : 0) +
            (hero_dbl_riichi ? 1 : 0) + (is_haitei ? 1 : 0);
        if (host_tables.yaku != nullptr && st.round.last_draw >= 0 &&
            st.round.last_draw < mahcu::kTileTypesWithRed) {
            mahcu::i8 h37[mahcu::kTileTypesWithRed]{};
            for (int t = 0; t < mahcu::kTileTypesWithRed; ++t) {
                h37[t] = st.players.hand_with_red[hero][t];
            }
            if (h37[st.round.last_draw] > 0) {
                --h37[st.round.last_draw];
            }
            const mahcu::YakuValue yv = mahcu::yaku_evaluate(
                host_tables,
                h37,
                st.players.melds[hero],
                st.players.meld_counts[hero],
                st.round.last_draw,
                hero_riichi,
                false,
                st.round.round / mahcu::kPlayers,
                st.round.seat_wind[hero],
                omote_dora,
                active_rules.use_red_fives,
                nullptr,
                active_rules.enable_single_double_yakuman
            );
            const bool hand_ym = yv.has_yaku && (yv.fu == 0);
            const bool is_ym = hand_ym || pure_first;
            if (is_ym || yv.has_yaku || sit_han > 0) {
                int fan = static_cast<int>(yv.fan);
                if (hand_ym) {
                    fan = std::max(1, fan + (pure_first ? 1 : 0));
                } else if (pure_first) {
                    fan = 1;
                } else {
                    fan = std::max(1, fan + sit_han);
                }
                const int fu = is_ym ? 0 : std::max(20, static_cast<int>(yv.fu));
                tsumo_base_fan = fan;
                tsumo_base_fu = fu;
                tsumo_is_ym = is_ym;
                oo.tsumo_basic_pts = mahcu::yaku_score(fan, fu, active_rules.enable_kiriage_mangan);
            }
        } else {
            const int fan = pure_first ? 1 : std::max(1, 1 + sit_han);
            const int fu = pure_first ? 0 : 30;
            tsumo_base_fan = fan;
            tsumo_base_fu = fu;
            tsumo_is_ym = pure_first;
            oo.tsumo_basic_pts = mahcu::yaku_score(fan, fu, active_rules.enable_kiriage_mangan);
        }
    }

    // Hero discard tenpai check (purely from hero's own hand_with_red[37], never hand[34]!).
    // Using hand_can_win_all prevents false tenpai on 4-in-hand sole waits (empty tenpai).
    mahcu::i32 h34[34]{};
    int htot = 0;
    for (int f = 0; f < 34; ++f) {
        h34[f] = static_cast<mahcu::i32>(st.players.hand[hero][f]);
        htot += h34[f];
    }
    const bool has_can_win_tbl =
        (host_tables.hand_bits != nullptr && host_tables.suit_flags != nullptr);
    auto hand37_has_wait = [&](const mahcu::i8 h37_in[mahcu::kTileTypesWithRed]) -> bool {
        bool cw[mahcu::kTileTypes]{};
        mahcu::hand_can_win_all(host_tables, h37_in, cw);
        for (int w = 0; w < mahcu::kTileTypes; ++w) {
            if (cw[w]) {
                return true;
            }
        }
        return false;
    };
    if (has_can_win_tbl) {
        if (htot % 3 == 2) {
            mahcu::i8 h37[mahcu::kTileTypesWithRed]{};
            mahcu::copy_hand37(st.players.hand_with_red[hero], h37);
            for (int f = 0; f < 34; ++f) {
                if (h34[f] > 0) {
                    const int rf = (f == 4) ? 34 : ((f == 13) ? 35 : ((f == 22) ? 36 : -1));
                    const int rem_slot = (h37[f] > 0) ? f : rf;
                    if (rem_slot >= 0 && h37[rem_slot] > 0) {
                        --h37[rem_slot];
                        oo.disc_keeps_tenpai[f] = hand37_has_wait(h37) ? 1U : 0U;
                        ++h37[rem_slot];
                    }
                }
            }
        } else {
            oo.is_currently_tenpai = hand37_has_wait(st.players.hand_with_red[hero]) ? 1U : 0U;
        }
    } else if (host_tables.shanten != nullptr) {
        if (htot % 3 == 2) {
            for (int f = 0; f < 34; ++f) {
                if (h34[f] > 0) {
                    --h34[f];
                    oo.disc_keeps_tenpai[f] =
                        (mahcu::shanten_number(host_tables, h34) == 0) ? 1U : 0U;
                    ++h34[f];
                }
            }
        } else {
            oo.is_currently_tenpai = (mahcu::shanten_number(host_tables, h34) == 0) ? 1U : 0U;
        }
    }

    // Exact public-only unseen tile counts across all 37 faces (0..33 black + 34..36 red5)
    int vis37[37]{};
    // 1. Hero's own hand
    for (int f = 0; f < 37; ++f) {
        vis37[f] += static_cast<int>(st.players.hand_with_red[hero][f]);
    }
    // 2. All 4 rivers (excluding called-away tiles, matching mahcu::observation) + all 4 melds
    for (int p = 0; p < 4; ++p) {
        const int rc = static_cast<int>(st.players.discard_counts[p]);
        for (int i = 0; i < rc && i < mahcu::kMaxRiverTiles; ++i) {
            const mahcu::u16 rv = st.players.river[p][i];
            if (mahcu::river_is_called_away(rv)) {
                continue;
            }
            const int t = mahcu::river_tile(rv);
            if (t >= 0 && t < 37) {
                ++vis37[t];
            }
        }
        const int mc = static_cast<int>(st.players.meld_counts[p]);
        for (int m = 0; m < mc && m < mahcu::kMaxMelds; ++m) {
            const mahcu::u16 mw = st.players.melds[p][m];
            if (mahcu::meld_is_empty(mw)) {
                continue;
            }
            const int target = mahcu::meld_target_type(mw);
            const bool has_red = mahcu::meld_contains_red(mw);
            if (mahcu::meld_is_chi(mw)) {
                const int low =
                    std::clamp(target - mahcu::chi_index(mahcu::meld_action(mw)), 0, 31);
                for (int k = 0; k < 3; ++k) {
                    int tf = low + k;
                    if (has_red && (tf == 4 || tf == 13 || tf == 22)) {
                        tf = 34 + tf / 9;
                    }
                    if (tf >= 0 && tf < 37) {
                        ++vis37[tf];
                    }
                }
            } else {
                const int nm = mahcu::meld_is_kan(mw) ? 4 : 3;
                const bool five_red = has_red && (target == 4 || target == 13 || target == 22);
                const int blk_n = five_red ? (nm - 1) : nm;
                if (target >= 0 && target < 34) {
                    vis37[target] += blk_n;
                    if (five_red) {
                        ++vis37[34 + target / 9];
                    }
                }
            }
        }
    }
    // 3. Visible dora indicators (unrevealed slots stay -1)
    for (int d = 0; d < mahcu::kMaxDoraIndicators; ++d) {
        const int di_t = static_cast<int>(st.round.dora_indicators[d]);
        if (di_t >= 0 && di_t < 37) {
            ++vis37[di_t];
        }
    }

    int sum_col = 0;
    for (int f = 0; f < 37; ++f) {
        const int cap = (f >= 34) ? 1 : ((f == 4 || f == 13 || f == 22) ? 3 : 4);
        const int rem = std::clamp(cap - vis37[f], 0, cap);
        col_sums_37_out[f] = static_cast<float>(rem);
        sum_col += rem;
    }
    int opp_sum = 0;
    for (int r = 0; r < 3; ++r) {
        const int opp = (hero + 1 + r) & 3;
        const int hsz = std::max(1, 13 - 3 * static_cast<int>(st.players.meld_counts[opp]));
        row_sums_4_out[r] = static_cast<float>(hsz);
        opp_sum += hsz;
    }
    // Exact residual unseen wall + unseen dead wall slots guarantees sum(row_sums) == sum(col_sums)!
    row_sums_4_out[3] = static_cast<float>(std::max(0, sum_col - opp_sum));

    // Exact 32-bit reachable-ura bitmask DP, AgariOrder.CERTIFIED, and generating-function DP
    // whenever hero can win (purely public unseen pool + hero's own hand & melds — zero leakage!).
    oo.reachable_ura_mask = 1U;
    oo.ron_cert = 0U;
    oo.tsumo_cert = 0U;
    if (oo.can_ron != 0U || oo.can_tsumo != 0U) {
        int unseen34[34]{};
        for (int f = 0; f < 34; ++f) {
            unseen34[f] = static_cast<int>(col_sums_37_out[f] + 0.5F);
        }
        unseen34[4] += static_cast<int>(col_sums_37_out[34] + 0.5F);
        unseen34[13] += static_cast<int>(col_sums_37_out[35] + 0.5F);
        unseen34[22] += static_cast<int>(col_sums_37_out[36] + 0.5F);

        int hero_full34[34]{};
        for (int f = 0; f < 34; ++f) {
            hero_full34[f] = static_cast<int>(st.players.hand[hero][f]);
        }
        if (oo.can_ron != 0U && st.round.target >= 0 &&
            st.round.target < mahcu::kTileTypesWithRed) {
            ++hero_full34[mahcu::to_tile_type(st.round.target)];
        }
        // Include all hero melds (Chi/Pon/Kan) for exact dora-copy accounting.
        const int hmc = static_cast<int>(st.players.meld_counts[hero]);
        for (int m = 0; m < hmc && m < mahcu::kMaxMelds; ++m) {
            const mahcu::u16 mw = st.players.melds[hero][m];
            if (mahcu::meld_is_empty(mw)) {
                continue;
            }
            const int tf = mahcu::meld_target_type(mw);
            if (mahcu::meld_is_chi(mw)) {
                const int low = std::clamp(tf - mahcu::chi_index(mahcu::meld_action(mw)), 0, 31);
                for (int k = 0; k < 3; ++k) {
                    if (low + k >= 0 && low + k < 34) {
                        hero_full34[low + k] = std::min(4, hero_full34[low + k] + 1);
                    }
                }
            } else if (tf >= 0 && tf < 34) {
                const int nm = mahcu::meld_is_kan(mw) ? 4 : 3;
                hero_full34[tf] = std::min(4, hero_full34[tf] + nm);
            }
        }

        oo.reachable_ura_mask = agari_reachable_ura_mask(
            unseen34,
            hero_full34,
            hero_riichi,
            static_cast<int>(oo.num_ura_slots)
        );

        const AgariCertRuleParams cert_rules = agari_cert_rules_from_rule_config(
            active_rules,
            std::max(0, static_cast<int>(st.round.round_limit))
        );
        // Active pao (sekinin-barai) alters score transfers and can trigger Tobi or shift rank;
        // never issue CertTop/CertBottom when mahcu::pao_info indicates liability.
        const bool hero_pao_active =
            active_rules.enable_pao && mahcu::pao_info(st, hero, active_rules).active;
        if (oo.can_ron != 0U && ron_base_fan > 0 && oo.ron_target_seat < 4U) {
            AgariCertInput ci{};
            for (int p = 0; p < 4; ++p) {
                ci.scores[p] = oo.scores[p];
                ci.init_wind[p] = oo.init_wind[p];
            }
            ci.hero_seat = hero;
            ci.dealer = static_cast<int>(oo.dealer);
            ci.round_num = static_cast<int>(oo.round_num);
            ci.honba = static_cast<int>(oo.honba);
            ci.kyotaku = static_cast<int>(oo.kyotaku);
            ci.live_wall = static_cast<int>(oo.live_wall);
            ci.is_tsumo = false;
            ci.ron_target_seat = static_cast<int>(oo.ron_target_seat);
            ci.base_han = ron_base_fan;
            ci.base_fu = ron_base_fu;
            ci.is_yakuman = ron_is_ym;
            ci.reachable_ura_mask = oo.reachable_ura_mask;
            ci.pao_active = hero_pao_active;
            oo.ron_cert = static_cast<std::uint8_t>(agari_certify_win(ci, cert_rules));
        }
        if (oo.can_tsumo != 0U && tsumo_base_fan > 0) {
            AgariCertInput ci{};
            for (int p = 0; p < 4; ++p) {
                ci.scores[p] = oo.scores[p];
                ci.init_wind[p] = oo.init_wind[p];
            }
            ci.hero_seat = hero;
            ci.dealer = static_cast<int>(oo.dealer);
            ci.round_num = static_cast<int>(oo.round_num);
            ci.honba = static_cast<int>(oo.honba);
            ci.kyotaku = static_cast<int>(oo.kyotaku);
            ci.live_wall = static_cast<int>(oo.live_wall);
            ci.is_tsumo = true;
            ci.ron_target_seat = -1;
            ci.base_han = tsumo_base_fan;
            ci.base_fu = tsumo_base_fu;
            ci.is_yakuman = tsumo_is_ym;
            ci.reachable_ura_mask = oo.reachable_ura_mask;
            ci.pao_active = hero_pao_active;
            oo.tsumo_cert = static_cast<std::uint8_t>(agari_certify_win(ci, cert_rules));
        }

        if (hero_riichi && oo.num_ura_slots > 0U) {
            double probs21[21]{};
            v72_exact_uradora_hit_dist(
                unseen34,
                hero_full34,
                static_cast<int>(oo.num_ura_slots),
                probs21
            );
            for (int k = 0; k < 8; ++k) {
                oo.ura_hit_probs[k] = static_cast<float>(probs21[k]);
            }
            double tail = 0.0;
            for (int k = 8; k < 21; ++k) {
                tail += probs21[k];
            }
            oo.ura_hit_probs[8] = static_cast<float>(tail);
            const int ron_mult = (hero == static_cast<int>(oo.dealer)) ? 6 : 4;
            for (int k = 0; k < 9; ++k) {
                if (ron_base_fan > 0) {
                    const int bp = ron_is_ym
                        ? mahcu::yaku_score(ron_base_fan, 0, active_rules.enable_kiriage_mangan)
                        : mahcu::yaku_score(
                              ron_base_fan + k,
                              ron_base_fu,
                              active_rules.enable_kiriage_mangan
                          );
                    oo.ron_pts_by_ura[k] = ceil100_hd(bp * ron_mult);
                }
                if (tsumo_base_fan > 0) {
                    oo.tsumo_bp_by_ura[k] = tsumo_is_ym
                        ? mahcu::yaku_score(tsumo_base_fan, 0, active_rules.enable_kiriage_mangan)
                        : mahcu::yaku_score(
                              tsumo_base_fan + k,
                              tsumo_base_fu,
                              active_rules.enable_kiriage_mangan
                          );
                }
            }
        }
    }
}

}  // namespace hydra3::v72
