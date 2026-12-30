#include "test_core_support.hpp"

namespace mahcu_selftest {

// v8 multi-ruleset tests: defaults, Majsoul triple-ron, 4x single-double yakuman,
// per-yakuman ron & tsumo pao (incl. Daisuushii 2x), Kokushi ankan chankan,
// M-League rules, 12+5 rule vector, and A-03 B2_pub zero-private-leak swap.
void run_core_rulesets(const mahcu::Tables& tables) {
    const std::vector<int> orphans = {0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33};
    const mahcu::RuleConfig tenhou = mahcu::RuleConfig::tenhou_houou();
    const mahcu::RuleConfig majsoul = mahcu::RuleConfig::majsoul_throne();
    const mahcu::RuleConfig mleague = mahcu::RuleConfig::mleague();
    check(tenhou.enable_triple_ron_abort && !tenhou.enable_single_double_yakuman, "tenhou flags");
    check(
        !majsoul.enable_triple_ron_abort && majsoul.enable_single_double_yakuman &&
            majsoul.enable_per_yakuman_pao && majsoul.enable_kokushi_ankan_chankan &&
            !majsoul.multi_ron_all_honba && !majsoul.enable_suukantsu_pao &&
            !majsoul.enable_kiriage_mangan,
        "majsoul flags"
    );
    check(
        !mleague.allow_double_ron && !mleague.enable_special_abortive_draw &&
            !mleague.enable_triple_ron_abort && mleague.enable_per_yakuman_pao &&
            mleague.enable_kiriage_mangan && !mleague.enable_tobi && !mleague.enable_west_round &&
            !mleague.enable_agariyame && !mleague.enable_nagashi_mangan &&
            mleague.enable_kokushi_ankan_chankan,
        "mleague flags"
    );

    // 1) Kiriage Mangan scoring (runtime table keeps static analyzers from folding).
    struct ScoreCase {
        mahcu::i32 fan;
        mahcu::i32 fu;
        bool kiriage;
        mahcu::i32 expected;
        const char* label;
    };

    const ScoreCase score_cases[] = {
        {4, 30, false, 1920, "4-30 no kiriage"},
        {4, 30, true, 2000, "4-30 kiriage mangan"},
        {3, 60, false, 1920, "3-60 no kiriage"},
        {3, 60, true, 2000, "3-60 kiriage mangan"},
        {3, 50, true, 1600, "3-50 stays 1600 under kiriage"},
    };
    for (const ScoreCase& sc : score_cases) {
        check(mahcu::yaku_score(sc.fan, sc.fu, sc.kiriage) == sc.expected, sc.label);
    }

    // 2) All 4 single-double yakuman hands (Tenhou=1 vs Majsoul=2) + non-double controls.
    const mahcu::u16 empty_melds[mahcu::kMaxMelds] = {
        mahcu::kEmptyMeld,
        mahcu::kEmptyMeld,
        mahcu::kEmptyMeld,
        mahcu::kEmptyMeld,
    };
    const mahcu::i8 zero_dora[mahcu::kTileTypes] = {};
    auto eval_ym = [&](const std::vector<int>& tiles,
                       const mahcu::u16* melds,
                       int n_meld,
                       int win_tile,
                       bool is_ron,
                       bool dbl) {
        mahcu::i8 h[mahcu::kTileTypesWithRed];
        hand_from_tiles(tiles, h);
        return mahcu::yaku_evaluate(
            tables,
            h,
            melds,
            n_meld,
            win_tile,
            false,
            is_ron,
            0,
            1,
            zero_dora,
            true,
            nullptr,
            dbl
        );
    };
    // 2a) Suuankou Tanki vs standard Suuankou shanpon tsumo (use simples so not Chinroutou).
    const auto suu_tanki_1 =
        eval_ym({1, 1, 1, 7, 7, 7, 10, 10, 10, 16, 16, 16, 19}, empty_melds, 0, 19, true, false);
    const auto suu_tanki_2 =
        eval_ym({1, 1, 1, 7, 7, 7, 10, 10, 10, 16, 16, 16, 19}, empty_melds, 0, 19, true, true);
    const auto suu_shanpon_2 =
        eval_ym({1, 1, 1, 7, 7, 7, 10, 10, 10, 16, 16, 19, 19}, empty_melds, 0, 16, false, true);
    check(suu_tanki_1.fu == 0 && suu_tanki_1.fan == 1, "suuankou tanki single on tenhou");
    check(suu_tanki_2.fu == 0 && suu_tanki_2.fan == 2, "suuankou tanki double on majsoul");
    check(suu_shanpon_2.fu == 0 && suu_shanpon_2.fan == 1, "suuankou shanpon stays single");

    // 2b) Junsei Chuuren (9-wait) vs standard Chuuren.
    const auto chuuren9_1 =
        eval_ym({0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 8}, empty_melds, 0, 4, true, false);
    const auto chuuren9_2 =
        eval_ym({0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 8}, empty_melds, 0, 4, true, true);
    const auto chuuren1_2 =
        eval_ym({0, 0, 0, 1, 1, 2, 3, 4, 5, 6, 7, 8, 8}, empty_melds, 0, 8, true, true);
    check(chuuren9_1.fu == 0 && chuuren9_1.fan == 1, "junsei chuuren single on tenhou");
    check(chuuren9_2.fu == 0 && chuuren9_2.fan == 2, "junsei chuuren double on majsoul");
    check(chuuren1_2.fu == 0 && chuuren1_2.fan == 1, "standard chuuren stays single");

    // 2c) Kokushi 13-wait vs single-wait Kokushi.
    const auto kok13_1 = eval_ym(orphans, empty_melds, 0, 0, true, false);
    const auto kok13_2 = eval_ym(orphans, empty_melds, 0, 0, true, true);
    const auto kok1_2 =
        eval_ym({0, 0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32}, empty_melds, 0, 33, true, true);
    check(kok13_1.fu == 0 && kok13_1.fan == 1, "kokushi 13-wait single on tenhou");
    check(kok13_2.fu == 0 && kok13_2.fan == 2, "kokushi 13-wait double on majsoul");
    check(kok1_2.fu == 0 && kok1_2.fan == 1, "kokushi 1-wait stays single");

    // 2d) Daisuushii vs Shousuushii (with open wind pons to isolate from Suuankou/Tsuuiisou).
    const mahcu::u16 wind_melds[mahcu::kMaxMelds] = {
        mahcu::meld_make(mahcu::kActionPon, 27, 1),
        mahcu::meld_make(mahcu::kActionPon, 28, 2),
        mahcu::meld_make(mahcu::kActionPon, 29, 3),
        mahcu::kEmptyMeld,
    };
    const auto daisuu_1 = eval_ym({30, 30, 30, 0}, wind_melds, 3, 0, true, false);
    const auto daisuu_2 = eval_ym({30, 30, 30, 0}, wind_melds, 3, 0, true, true);
    const auto shousuu_2 = eval_ym({30, 30, 0, 1}, wind_melds, 3, 2, true, true);
    check(daisuu_1.fu == 0 && daisuu_1.fan == 1, "daisuushii single on tenhou");
    check(daisuu_2.fu == 0 && daisuu_2.fan == 2, "daisuushii double on majsoul");
    check(shousuu_2.fu == 0 && shousuu_2.fan == 1, "shousuushii stays single");

    // 3) Triple-ron abort (Tenhou) vs triple-ron paid (Majsoul) + Atamahane (M-League).
    auto make_multi_ron_state = [](int num_winners) {
        mahcu::State st{};
        mahcu::reset_state(st);
        st.round.dealer = 0;
        st.round.last_player = 0;
        st.round.honba = 1;
        st.round.kyotaku = 2;
        st.current_player = 1;
        for (int p = 1; p <= num_winners; ++p) {
            st.players.legal_action_mask[p][mahcu::kActionRon] = 1;
            st.players.has_yaku[p][mahcu::kWinCurrentTile] = 1;
            st.players.fan[p][mahcu::kWinCurrentTile] = 1;
            st.players.fu[p][mahcu::kWinCurrentTile] = 30;
        }
        st.players.legal_action_mask[1][mahcu::kActionPass] = 1;
        mahcu::sync_env_mask(st);
        return st;
    };
    {
        mahcu::State st = make_multi_ron_state(3);
        mahcu::ron(st, tenhou);
        mahcu::ron(st, tenhou);
        mahcu::ron(st, tenhou);
        check(
            st.round.terminated_round == 0 && st.legal_action_mask[mahcu::kActionKyuushu] != 0,
            "tenhou triple ron aborts"
        );
    }
    {
        mahcu::State st = make_multi_ron_state(3);
        mahcu::ron(st, majsoul);
        mahcu::ron(st, majsoul);
        mahcu::ron(st, majsoul);
        check(st.round.terminated_round == 1, "majsoul triple ron settles");
        check(
            st.players.has_won[1] != 0 && st.players.has_won[2] != 0 && st.players.has_won[3] != 0,
            "majsoul triple ron all three win"
        );
        // Non-dealer 1-30 = 10; seat 1 gets 10 + 3 (honba) + 20 (kyotaku) = 33;
        // seats 2 & 3 get 10 each (Atamahane honba -> multi_ron_all_honba == false).
        check(
            st.rewards[0] == -33.0F && st.rewards[1] == 33.0F && st.rewards[2] == 10.0F &&
                st.rewards[3] == 10.0F,
            "majsoul triple ron atamahane honba & kyotaku payout"
        );
    }
    {
        mahcu::State st = make_multi_ron_state(2);
        mahcu::ron(st, mleague);
        check(
            st.round.terminated_round == 1 && st.players.has_won[1] != 0 &&
                st.players.has_won[2] == 0,
            "mleague atamahane settles immediately on first ron"
        );
    }

    // 4) Per-yakuman pao on BOTH ron() and tsumo(), incl. Daisuushii 2x pao.
    auto make_pao_state = [](bool daisuushii, int fan, bool is_tsumo) {
        mahcu::State st{};
        mahcu::reset_state(st);
        st.round.dealer = 0;
        st.current_player = 1;
        st.round.last_player = 3;
        st.round.honba = 1;
        st.round.kyotaku = 0;
        if (daisuushii) {
            st.round.honba = 0;
            st.players.meld_counts[1] = 4;
            st.players.melds[1][0] = mahcu::meld_make(mahcu::kActionPon, 27, 2);
            st.players.melds[1][1] = mahcu::meld_make(mahcu::kActionPon, 28, 3);
            st.players.melds[1][2] = mahcu::meld_make(mahcu::kActionPon, 29, 2);
            // Confirming 4th wind from relative +1 -> (1 + 1) % 4 == seat 2.
            st.players.melds[1][3] = mahcu::meld_make(mahcu::kActionPon, 30, 1);
        } else {
            st.players.meld_counts[1] = 3;
            st.players.melds[1][0] = mahcu::meld_make(mahcu::kActionPon, 31, 2);
            st.players.melds[1][1] = mahcu::meld_make(mahcu::kActionPon, 32, 3);
            // Confirming 3rd dragon from relative +1 -> (1 + 1) % 4 == seat 2.
            st.players.melds[1][2] = mahcu::meld_make(mahcu::kActionPon, 33, 1);
        }
        st.players.has_yaku[1][mahcu::kWinCurrentTile] = 1;
        st.players.fan[1][mahcu::kWinCurrentTile] = fan;
        st.players.fu[1][mahcu::kWinCurrentTile] = 0;
        if (!is_tsumo) {
            st.players.legal_action_mask[1][mahcu::kActionRon] = 1;
        }
        mahcu::sync_env_mask(st);
        return st;
    };
    {
        // Daisangen + Tsuuiisou (2x yakuman), honba=1 (3 pts): ron.
        mahcu::State st_t = make_pao_state(false, 2, false);
        mahcu::ron(st_t, tenhou);
        check(
            st_t.rewards[1] == 643.0F && st_t.rewards[2] == -323.0F && st_t.rewards[3] == -320.0F &&
                st_t.rewards[0] == 0.0F,
            "tenhou full pao ron on 2x yakuman"
        );

        mahcu::State st_m = make_pao_state(false, 2, false);
        mahcu::ron(st_m, majsoul);
        check(
            st_m.rewards[1] == 643.0F && st_m.rewards[2] == -163.0F && st_m.rewards[3] == -480.0F &&
                st_m.rewards[0] == 0.0F,
            "majsoul per-yakuman pao ron on daisangen+tsuuiisou"
        );

        // Daisangen + Tsuuiisou (2x yakuman), honba=1: tsumo.
        mahcu::State st_tt = make_pao_state(false, 2, true);
        mahcu::tsumo(st_tt, tenhou);
        check(
            st_tt.rewards[1] == 643.0F && st_tt.rewards[2] == -643.0F && st_tt.rewards[0] == 0.0F &&
                st_tt.rewards[3] == 0.0F,
            "tenhou full pao tsumo on 2x yakuman"
        );

        mahcu::State st_mt = make_pao_state(false, 2, true);
        mahcu::tsumo(st_mt, majsoul);
        check(
            st_mt.rewards[1] == 643.0F && st_mt.rewards[0] == -160.0F &&
                st_mt.rewards[2] == -403.0F && st_mt.rewards[3] == -80.0F,
            "majsoul per-yakuman pao tsumo exact zero-sum"
        );

        // Daisuushii (2x pao) + Tsuuiisou (3x yakuman total) under Majsoul.
        mahcu::State st_dr = make_pao_state(true, 3, false);
        const mahcu::PaoInfo pi = mahcu::pao_info(st_dr, 1, majsoul);
        check(pi.active && pi.liable == 2 && pi.pao_yakuman_mult == 2, "daisuushii 2x pao info");
        mahcu::ron(st_dr, majsoul);
        check(
            st_dr.rewards[1] == 960.0F && st_dr.rewards[2] == -320.0F &&
                st_dr.rewards[3] == -640.0F && st_dr.rewards[0] == 0.0F,
            "majsoul daisuushii 2x pao + tsuuiisou ron"
        );

        mahcu::State st_dt = make_pao_state(true, 3, true);
        mahcu::tsumo(st_dt, majsoul);
        check(
            st_dt.rewards[1] == 960.0F && st_dt.rewards[0] == -160.0F &&
                st_dt.rewards[2] == -720.0F && st_dt.rewards[3] == -80.0F,
            "majsoul daisuushii 2x pao + tsuuiisou tsumo"
        );
    }

    // 5) Kokushi Ankan Chankan (enabled vs disabled, normal tenpai excluded, pass rollback).
    auto make_ankan_chankan_state = [&]() {
        mahcu::State st{};
        mahcu::reset_state(st);
        st.current_player = 0;
        st.round.dealer = 0;
        st.round.dora_indicators[0] = 5;
        st.round.deck[mahcu::kRinshanIndex] = 6;
        mahcu::i8 h0[mahcu::kTileTypesWithRed];
        hand_from_tiles({0, 0, 0, 0, 3, 4, 5, 11, 12, 13, 20, 21, 22, 31}, h0);
        mahcu::set_player_hand(st.players, 0, h0);
        // Seat 1: ordinary tenpai waiting on 1m (face 0) - MUST NOT rob closed kan!
        mahcu::i8 h1[mahcu::kTileTypesWithRed];
        hand_from_tiles({1, 2, 12, 13, 14, 21, 22, 23, 24, 25, 26, 10, 10}, h1);
        mahcu::set_player_hand(st.players, 1, h1);
        mahcu::hand_can_win_all(tables, st.players.hand_with_red[1], st.players.can_win[1]);
        // Seat 2: Kokushi single-wait on 1m (face 0) - MAY rob closed kan when enabled!
        mahcu::i8 h2[mahcu::kTileTypesWithRed];
        hand_from_tiles({8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33, 33}, h2);
        mahcu::set_player_hand(st.players, 2, h2);
        mahcu::hand_can_win_all(tables, st.players.hand_with_red[2], st.players.can_win[2]);
        return st;
    };
    {
        mahcu::State st_off = make_ankan_chankan_state();
        const mahcu::i8 init_last_ix = st_off.round.last_deck_ix;
        mahcu::kan(st_off, mahcu::kTileTypesWithRed + 0, tables, tenhou);
        check(
            st_off.current_player == 0 &&
                st_off.players.legal_action_mask[2][mahcu::kActionRon] == 0 &&
                st_off.round.last_deck_ix == init_last_ix + 1,
            "tenhou default forbids kokushi ankan chankan"
        );

        mahcu::State st_on = make_ankan_chankan_state();
        mahcu::kan(st_on, mahcu::kTileTypesWithRed + 0, tables, majsoul);
        check(
            st_on.current_player == 2 &&
                st_on.players.legal_action_mask[2][mahcu::kActionRon] == 1 &&
                st_on.players.legal_action_mask[1][mahcu::kActionRon] == 0 &&
                st_on.round.last_deck_ix == init_last_ix,
            "majsoul offers kokushi ankan chankan strictly to kokushi waiter"
        );

        mahcu::State st_ron = st_on;
        mahcu::ron(st_ron, majsoul);
        check(
            st_ron.round.terminated_round == 1 && st_ron.rewards[2] == 320.0F &&
                st_ron.rewards[0] == -320.0F,
            "kokushi ankan chankan ron pays yakuman"
        );

        mahcu::State st_pass = st_on;
        mahcu::pass(st_pass, majsoul);
        mahcu::advance_to_next_decision(st_pass, tables, majsoul);
        check(
            st_pass.current_player == 0 && st_pass.round.last_deck_ix == init_last_ix + 1 &&
                st_pass.players.n_kan[0] == 1,
            "kokushi ankan chankan pass draws rinshan with exact single last_deck_ix increment"
        );
    }

    // 6) M-League game-end, nagashi, and kyuushu switches.
    {
        mahcu::State st{};
        mahcu::reset_state(st);
        st.round.round = 4;
        st.round.round_limit = 7;
        st.round.dealer = 0;
        st.round.score[0] = 400;
        st.round.score[1] = 350;
        st.round.score[2] = 300;
        st.round.score[3] = -50;
        check(mahcu::is_game_end(st, false, tenhou), "tenhou ends on tobi");
        check(!mahcu::is_game_end(st, false, mleague), "mleague disables tobi");

        st.round.round = 7;
        st.round.score[0] = 280;
        st.round.score[1] = 260;
        st.round.score[2] = 240;
        st.round.score[3] = 220;
        check(!mahcu::is_game_end(st, false, tenhou), "tenhou enters west round < 30000");
        check(mahcu::is_game_end(st, false, mleague), "mleague ends after south-4 with no west");

        st.round.score[0] = 350;
        st.round.score[1] = 250;
        st.round.score[2] = 200;
        st.round.score[3] = 200;
        check(mahcu::is_game_end(st, true, tenhou), "tenhou ends on dealer agariyame");
        check(!mahcu::is_game_end(st, true, mleague), "mleague disables agariyame");

        mahcu::State nag{};
        mahcu::reset_state(nag);
        nag.players.has_nagashi_mangan[0] = 1;
        nag.players.has_nagashi_mangan[1] = 0;
        nag.players.has_nagashi_mangan[2] = 0;
        nag.players.has_nagashi_mangan[3] = 0;
        mahcu::State nag_m = nag;
        mahcu::abortive_draw_normal(nag, tenhou);
        mahcu::abortive_draw_normal(nag_m, mleague);
        check(nag.rewards[0] == 120.0F, "tenhou pays nagashi mangan");
        check(nag_m.rewards[0] == 0.0F, "mleague disables nagashi mangan");

        mahcu::State ky{};
        mahcu::reset_state(ky);
        mahcu::i8 h9[mahcu::kTileTypesWithRed];
        hand_from_tiles({0, 8, 9, 17, 18, 26, 27, 28, 29, 1, 2, 3, 4, 5}, h9);
        mahcu::u8 m_t[mahcu::kMaxActions] = {};
        mahcu::u8 m_ml[mahcu::kMaxActions] = {};
        mahcu::mask_after_draw(tables, ky, h9, 0, 5, tenhou, -1, m_t);
        mahcu::mask_after_draw(tables, ky, h9, 0, 5, mleague, -1, m_ml);
        check(m_t[mahcu::kActionKyuushu] == 1, "tenhou offers kyuushu");
        check(m_ml[mahcu::kActionKyuushu] == 0, "mleague disables kyuushu");
    }
}

}  // namespace mahcu_selftest
