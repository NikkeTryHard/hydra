#include "test_core_support.hpp"

namespace mahcu_selftest {

void run_core_stage2b_plus(const mahcu::Tables& tables) {
    const mahcu::RuleConfig rules = mahcu::RuleConfig::tenhou_houou();
    const mahcu::V72EncodeMeta meta{};
    auto bf = [](mahcu::u16 bits) {
        return mahcu::v72_detail::bf16_bits_to_float(bits);
    };
    const mahcu::u16 bf0 = mahcu::token_wire_detail::float_to_bfloat16_bits(0.0F);
    const mahcu::u16 bf1 = mahcu::token_wire_detail::float_to_bfloat16_bits(1.0F);

    // Case E: Stage 2B+ FS1 (Dama-vs-Riichi rank gain, stick risk, hit_within_{1,3}).
    mahcu::State st_s1{};
    mahcu::reset_state(st_s1);
    st_s1.current_player = 0;
    st_s1.round.dealer = 3;
    st_s1.round.round = 7;
    st_s1.round.round_limit = 7;
    st_s1.round.next_deck_ix = 40;
    st_s1.round.last_deck_ix = 14;  // live_wall = 27 -> k_draws = 3
    st_s1.round.score[0] = 275;  // 27,500 (2nd); -1,000 stick drops to 26,500 (4th -> +2/3)
    st_s1.round.score[1] = 270;
    st_s1.round.score[2] = 270;
    st_s1.round.score[3] = 310;  // 31,000 (1st)
    st_s1.round.dora_indicators[0] = 27;  // East -> South
    mahcu::i8 h_s1[mahcu::kTileTypesWithRed];
    // 123m 456m 123p 99p 79s + North(30): discard 30 -> no-yaku kanchan waiting 8s(25).
    hand_from_tiles({0, 1, 2, 3, 4, 5, 9, 10, 11, 17, 17, 24, 26, 30}, h_s1);
    mahcu::set_player_hand(st_s1.players, 0, h_s1);
    st_s1.legal_action_mask[30] = 1;
    st_s1.legal_action_mask[mahcu::kActionTsumogiri] = 1;
    st_s1.players.legal_action_mask[0][30] = 1;
    st_s1.players.legal_action_mask[0][mahcu::kActionTsumogiri] = 1;
    std::vector<mahcu::u16> tok_s1(static_cast<std::size_t>(mahcu::kTokenFloatsV72), 0U);
    mahcu::encode_actor_tokens_v72(tables, st_s1, rules, meta, false, tok_s1.data());
    check(
        tok_s1[30 * mahcu::kTokenWidthV72 + 115] == bf0,
        "Stage2B+ no-yaku dama_ron_avg_rank_gain == 0"
    );
    check(
        tok_s1[30 * mahcu::kTokenWidthV72 + 116] == bf0,
        "Stage2B+ dama_tsumo stays 2nd (rank_gain == 0)"
    );
    check(
        std::fabs(bf(tok_s1[30 * mahcu::kTokenWidthV72 + 117]) - (1.0F / 6.0F)) < 1e-2F,
        "Stage2B+ riichi_minus_dama_rank_gain == +1/6"
    );
    check(
        tok_s1[30 * mahcu::kTokenWidthV72 + 118] == bf1,
        "Stage2B+ dama_win_ends_game_frac == 1.0 in South-4"
    );
    check(
        tok_s1[30 * mahcu::kTokenWidthV72 + 119] == bf0,
        "Stage2B+ dama_win_still_4th_ends_frac == 0.0 when 2nd"
    );
    check(
        std::fabs(bf(tok_s1[30 * mahcu::kTokenWidthV72 + 120]) - (2.0F / 3.0F)) < 1e-2F,
        "Stage2B+ riichi_stick_rank_risk == 2/3"
    );
    const float p1_s1 = bf(tok_s1[30 * mahcu::kTokenWidthV72 + 121]);
    const float p3_s1 = bf(tok_s1[30 * mahcu::kTokenWidthV72 + 122]);
    check(std::fabs(p1_s1 - (4.0F / 121.0F)) < 1e-3F, "Stage2B+ hit_within_1_draw == 4/121");
    check(
        p3_s1 > p1_s1 && std::fabs(p3_s1 - (1.0F - std::pow(1.0F - 4.0F / 121.0F, 3.0F))) < 2e-3F,
        "Stage2B+ hit_within_3_draws == 1-(1-p1)^3"
    );

    // P2-06 live_wall == 0 guard: zero remaining live draws MUST zero hit_within_{1,3}.
    mahcu::State st_s1_lw0 = st_s1;
    st_s1_lw0.round.next_deck_ix = 13;
    st_s1_lw0.round.last_deck_ix = 14;  // live_wall = 0
    std::vector<mahcu::u16> tok_lw0(static_cast<std::size_t>(mahcu::kTokenFloatsV72), 0U);
    mahcu::encode_actor_tokens_v72(tables, st_s1_lw0, rules, meta, false, tok_lw0.data());
    check(
        tok_lw0[30 * mahcu::kTokenWidthV72 + 121] == bf0 &&
            tok_lw0[30 * mahcu::kTokenWidthV72 + 122] == bf0,
        "Stage2B+ live_wall == 0 zeroes both hit_within_1_draw and hit_within_3_draws"
    );

    // P2-06 concealed Pinfu Tsumo 20 fu (both Dama Tsumo and Riichi Tsumo).
    mahcu::State st_pf{};
    mahcu::reset_state(st_pf);
    st_pf.current_player = 0;
    st_pf.round.dealer = 3;
    st_pf.round.round = 7;
    st_pf.round.round_limit = 7;
    st_pf.round.next_deck_ix = 40;
    st_pf.round.last_deck_ix = 14;
    st_pf.round.dora_indicators[0] = 27;  // East -> dora South (0 copies in hand)
    // 123m 456m 123p 99p 78s + North(30): discard 30 -> pure Pinfu waiting 6s(23)/9s(26).
    mahcu::i8 h_pf[mahcu::kTileTypesWithRed];
    hand_from_tiles({0, 1, 2, 3, 4, 5, 9, 10, 11, 17, 17, 24, 25, 30}, h_pf);
    mahcu::set_player_hand(st_pf.players, 0, h_pf);
    st_pf.legal_action_mask[30] = 1;
    st_pf.legal_action_mask[mahcu::kActionTsumogiri] = 1;
    st_pf.players.legal_action_mask[0][30] = 1;
    st_pf.players.legal_action_mask[0][mahcu::kActionTsumogiri] = 1;
    // Dama Tsumo 2 han 20 fu = +1500 (-400 non-dlr) -> 21500 < 21800 (stays 4th),
    // whereas buggy 30 fu = +2000 (-500 non-dlr) -> 22000 > 21700 (falsely jumps to 3rd).
    st_pf.round.score[0] = 200;
    st_pf.round.score[1] = 222;
    st_pf.round.score[2] = 268;
    st_pf.round.score[3] = 310;
    std::vector<mahcu::u16> tok_pf(static_cast<std::size_t>(mahcu::kTokenFloatsV72), 0U);
    mahcu::encode_actor_tokens_v72(tables, st_pf, rules, meta, false, tok_pf.data());
    check(
        tok_pf[30 * mahcu::kTokenWidthV72 + 116] == bf0 &&
            tok_pf[30 * mahcu::kTokenWidthV72 + 119] == bf1,
        "Stage2B+ concealed Pinfu Dama Tsumo uses 20 fu (stays 4th at 200 vs 222)"
    );
    // Riichi Tsumo 3 han 20 fu = +2700 (-700 non-dlr) -> 22700 < 23800 (stays 4th, diff=0),
    // whereas buggy 30 fu = +4000 (-1000 non-dlr) -> 24000 > 23500 (falsely jumps to 3rd).
    st_pf.round.score[0] = 200;
    st_pf.round.score[1] = 245;
    st_pf.round.score[2] = 255;
    st_pf.round.score[3] = 300;
    mahcu::encode_actor_tokens_v72(tables, st_pf, rules, meta, false, tok_pf.data());
    check(
        tok_pf[30 * mahcu::kTokenWidthV72 + 117] == bf0,
        "Stage2B+ concealed Pinfu Riichi Tsumo uses 20 fu (riichi_minus_dama == 0)"
    );

    // Case F: Stage 2B+ FS2 (Ryukyoku 1v3/2v2/3v1 + noten_ends_4th + noten_locks_1st + opps).
    mahcu::State st_ry{};
    mahcu::reset_state(st_ry);
    st_ry.current_player = 0;
    st_ry.round.dealer = 3;
    st_ry.round.round = 7;
    st_ry.round.round_limit = 7;
    st_ry.round.score[0] = 210;  // 4th
    st_ry.round.score[1] = 235;  // 3rd (opp0: drops below hero on hero +3000/-1000!)
    st_ry.round.score[2] = 260;  // 2nd
    st_ry.round.score[3] = 350;  // 1st + dealer (opp2: renchan risk + agariyame!)
    std::vector<mahcu::u16> tok_ry(static_cast<std::size_t>(mahcu::kTokenFloatsV72), 0U);
    mahcu::encode_actor_tokens_v72(tables, st_ry, rules, meta, false, tok_ry.data());
    check(
        std::fabs(bf(tok_ry[38 * mahcu::kTokenWidthV72 + 118]) - (1.0F / 3.0F)) < 1e-2F,
        "Stage2B+ ryuk_tenpai_1v3_rank_gain == +1/3"
    );
    check(
        tok_ry[38 * mahcu::kTokenWidthV72 + 123] == bf0,
        "Stage2B+ ryuk_noten_3v1_rank_loss == 0 when already 4th"
    );
    check(tok_ry[38 * mahcu::kTokenWidthV72 + 124] == bf1, "Stage2B+ noten_ends_game_4th == 1.0");
    check(
        tok_ry[38 * mahcu::kTokenWidthV72 + 125] == bf0,
        "Stage2B+ noten_locks_1st_ends == 0.0 when 4th"
    );
    check(
        tok_ry[35 * mahcu::kTokenWidthV72 + 112] == bf1,
        "Stage2B+ opp0_noten_drops_below_hero == 1.0"
    );
    check(
        tok_ry[36 * mahcu::kTokenWidthV72 + 112] == bf0,
        "Stage2B+ opp1_noten_drops_below_hero == 0.0"
    );
    check(
        tok_ry[37 * mahcu::kTokenWidthV72 + 114] == bf1,
        "Stage2B+ opp2_is_dealer_renchan_risk == 1.0 in South-4"
    );

    // Locks 1st on worst-case -3000 noten vs passing risk when closer.
    st_ry.round.score[0] = 360;
    st_ry.round.score[1] = 310;
    st_ry.round.score[2] = 200;
    st_ry.round.score[3] = 130;
    mahcu::encode_actor_tokens_v72(tables, st_ry, rules, meta, false, tok_ry.data());
    check(
        tok_ry[38 * mahcu::kTokenWidthV72 + 124] == bf0 &&
            tok_ry[38 * mahcu::kTokenWidthV72 + 125] == bf1,
        "Stage2B+ noten_locks_1st_ends == 1.0 when safe 1st"
    );
    st_ry.round.score[0] = 340;
    mahcu::encode_actor_tokens_v72(tables, st_ry, rules, meta, false, tok_ry.data());
    check(
        tok_ry[35 * mahcu::kTokenWidthV72 + 113] == bf1 &&
            tok_ry[38 * mahcu::kTokenWidthV72 + 125] == bf0 &&
            std::fabs(bf(tok_ry[38 * mahcu::kTokenWidthV72 + 123]) + (1.0F / 3.0F)) < 1e-2F,
        "Stage2B+ opp0_tenpai_passes_hero == 1.0 and noten_3v1 == -1/3"
    );

    // Case G: Stage 2B+ FS3 (13-tile Pon/Chi lookahead, kuikae exclusion, yaku readiness,
    // and strict public_view zeroing across all cols 112..127).
    mahcu::State st_pon{};
    mahcu::reset_state(st_pon);
    st_pon.current_player = 0;
    st_pon.round.dealer = 0;
    st_pon.round.last_player = 1;
    st_pon.round.target = 31;  // Haku
    st_pon.round.dora_indicators[0] = 27;
    mahcu::i8 h_pon[mahcu::kTileTypesWithRed];
    // 234m 56p 123s 77s Haku Haku 9m(8): 1-shanten -> Pon Haku + drop 9m -> tenpai 4p/7p!
    hand_from_tiles({1, 2, 3, 13, 14, 18, 19, 20, 24, 24, 31, 31, 8}, h_pon);
    mahcu::set_player_hand(st_pon.players, 0, h_pon);
    st_pon.players.river[1][0] = mahcu::river_pack_discard(31, false, false);
    st_pon.players.discard_counts[1] = 1;
    st_pon.legal_action_mask[mahcu::kActionPon] = 1;
    st_pon.legal_action_mask[mahcu::kActionPass] = 1;
    st_pon.players.legal_action_mask[0][mahcu::kActionPon] = 1;
    st_pon.players.legal_action_mask[0][mahcu::kActionPass] = 1;
    std::vector<mahcu::u16> tok_pon(static_cast<std::size_t>(mahcu::kTokenFloatsV72), 0U);
    mahcu::encode_actor_tokens_v72(tables, st_pon, rules, meta, false, tok_pon.data());
    check(
        std::fabs(bf(tok_pon[34 * mahcu::kTokenWidthV72 + 116]) - 0.5F) < 1e-3F,
        "Stage2B+ Pon Haku shanten_gain == +0.5 (1 -> 0)"
    );
    check(
        std::fabs(bf(tok_pon[34 * mahcu::kTokenWidthV72 + 117]) - 0.25F) < 1e-3F,
        "Stage2B+ Pon Haku best_ukeire_norm == 8/32"
    );
    check(
        tok_pon[34 * mahcu::kTokenWidthV72 + 118] == bf1,
        "Stage2B+ Pon Haku tenpai yaku_ready == 1.0"
    );
    check(
        tok_pon[8 * mahcu::kTokenWidthV72 + 123] == bf1 &&
            std::fabs(bf(tok_pon[8 * mahcu::kTokenWidthV72 + 125]) - 0.25F) < 1e-3F,
        "Stage2B+ Pon Haku best_pon_d == 9m(8) with col 125 == 0.25"
    );

    // Chi-L on 2m(1) with suji-kuikae forbidding 5m(4) + pure Tanyao 1-shanten (0.6F).
    mahcu::State st_chi{};
    mahcu::reset_state(st_chi);
    st_chi.current_player = 0;
    st_chi.round.dealer = 0;
    st_chi.round.last_player = 3;
    st_chi.round.target = 1;  // 2m
    st_chi.round.dora_indicators[0] = 27;
    mahcu::i8 h_chi[mahcu::kTileTypesWithRed];
    // 345m 234p 56p 34s 677s: Chi-L on 2m consumes 3m/4m; kuikae forbids 2m & 5m(4)!
    hand_from_tiles({2, 3, 4, 10, 11, 12, 13, 14, 20, 21, 23, 24, 24}, h_chi);
    mahcu::set_player_hand(st_chi.players, 0, h_chi);
    st_chi.players.river[3][0] = mahcu::river_pack_discard(1, false, false);
    st_chi.players.discard_counts[3] = 1;
    st_chi.legal_action_mask[mahcu::kActionChiL] = 1;
    st_chi.legal_action_mask[mahcu::kActionPass] = 1;
    st_chi.players.legal_action_mask[0][mahcu::kActionChiL] = 1;
    st_chi.players.legal_action_mask[0][mahcu::kActionPass] = 1;
    std::vector<mahcu::u16> tok_chi(static_cast<std::size_t>(mahcu::kTokenFloatsV72), 0U);
    mahcu::encode_actor_tokens_v72(tables, st_chi, rules, meta, false, tok_chi.data());
    check(
        tok_chi[34 * mahcu::kTokenWidthV72 + 119] == bf0 &&
            bf(tok_chi[34 * mahcu::kTokenWidthV72 + 120]) > 0.0F &&
            std::fabs(bf(tok_chi[34 * mahcu::kTokenWidthV72 + 121]) - 0.6F) < 1e-2F,
        "Stage2B+ Chi-L Tanyao 1-shanten yaku_ready == 0.6F"
    );
    check(
        tok_chi[4 * mahcu::kTokenWidthV72 + 124] == bf0 &&
            tok_chi[4 * mahcu::kTokenWidthV72 + 125] == bf0,
        "Stage2B+ Chi-L suji-kuikae excludes 5m(4) from best_chi_d & ukeire"
    );
    int chi_flag_cnt = 0;
    for (int f = 0; f < mahcu::kTileTypes; ++f) {
        if (tok_chi[static_cast<std::size_t>(f * mahcu::kTokenWidthV72 + 124)] == bf1) {
            ++chi_flag_cnt;
        }
    }
    check(chi_flag_cnt == 1, "Stage2B+ exactly one non-kuikae best_chi_d marked in col 124");

    // P2-07 equal-ukeire yaku_ready tie-break: Pon 5p(13) with 2p(10) vs 9p(17) both
    // tenpai tanki uke=3; dropping 9p(17) keeps Tanyao (yaku_ready=1) over 2p(10) (0).
    mahcu::State st_tie{};
    mahcu::reset_state(st_tie);
    st_tie.current_player = 0;
    st_tie.round.dealer = 0;
    st_tie.round.last_player = 1;
    st_tie.round.target = 13;  // 5p
    st_tie.round.dora_indicators[0] = 27;
    mahcu::i8 h_tie[mahcu::kTileTypesWithRed];
    hand_from_tiles({1, 2, 3, 20, 21, 22, 23, 24, 25, 13, 13, 10, 17}, h_tie);
    mahcu::set_player_hand(st_tie.players, 0, h_tie);
    st_tie.players.river[1][0] = mahcu::river_pack_discard(13, false, false);
    st_tie.players.discard_counts[1] = 1;
    st_tie.legal_action_mask[mahcu::kActionPon] = 1;
    st_tie.legal_action_mask[mahcu::kActionPass] = 1;
    st_tie.players.legal_action_mask[0][mahcu::kActionPon] = 1;
    st_tie.players.legal_action_mask[0][mahcu::kActionPass] = 1;
    std::vector<mahcu::u16> tok_tie(static_cast<std::size_t>(mahcu::kTokenFloatsV72), 0U);
    mahcu::encode_actor_tokens_v72(tables, st_tie, rules, meta, false, tok_tie.data());
    check(
        tok_tie[34 * mahcu::kTokenWidthV72 + 118] == bf1 &&
            tok_tie[17 * mahcu::kTokenWidthV72 + 123] == bf1 &&
            tok_tie[10 * mahcu::kTokenWidthV72 + 123] == bf0,
        "Stage2B+ equal-ukeire tie-break picks yaku-ready discard 9p(17) over 2p(10)"
    );

    // P2-07 best_tile_sh guard on col 125: Pon 3p(11) reaches tenpai (sh=0, uke=3) on
    // discard 9m(8), while Chi-L 3p(11) only reaches 1-shanten (sh=1, uke=33) on 9m(8);
    // worse-shanten Chi-L MUST NOT overwrite tenpai Pon ukeire (3/32) in col 125!
    mahcu::State st_shg{};
    mahcu::reset_state(st_shg);
    st_shg.current_player = 0;
    st_shg.round.dealer = 0;
    st_shg.round.last_player = 3;
    st_shg.round.target = 11;  // 3p
    st_shg.round.dora_indicators[0] = 27;
    mahcu::i8 h_shg[mahcu::kTileTypesWithRed];
    hand_from_tiles({1, 2, 3, 19, 20, 21, 11, 11, 12, 13, 14, 25, 8}, h_shg);
    mahcu::set_player_hand(st_shg.players, 0, h_shg);
    st_shg.players.river[3][0] = mahcu::river_pack_discard(11, false, false);
    st_shg.players.discard_counts[3] = 1;
    st_shg.legal_action_mask[mahcu::kActionPon] = 1;
    st_shg.legal_action_mask[mahcu::kActionChiL] = 1;
    st_shg.legal_action_mask[mahcu::kActionPass] = 1;
    st_shg.players.legal_action_mask[0][mahcu::kActionPon] = 1;
    st_shg.players.legal_action_mask[0][mahcu::kActionChiL] = 1;
    st_shg.players.legal_action_mask[0][mahcu::kActionPass] = 1;
    std::vector<mahcu::u16> tok_shg(static_cast<std::size_t>(mahcu::kTokenFloatsV72), 0U);
    mahcu::encode_actor_tokens_v72(tables, st_shg, rules, meta, false, tok_shg.data());
    check(
        std::fabs(bf(tok_shg[8 * mahcu::kTokenWidthV72 + 125]) - (3.0F / 32.0F)) < 1e-3F,
        "Stage2B+ best_tile_sh guard keeps tenpai Pon col 125 (3/32) over 1-shanten Chi-L"
    );

    // public_view == true must STILL zero ALL cols 112..127 across ALL 39 rows!
    std::vector<mahcu::u16> tok_pon_pub(static_cast<std::size_t>(mahcu::kTokenFloatsV72), 0U);
    mahcu::encode_actor_tokens_v72(tables, st_pon, rules, meta, true, tok_pon_pub.data());
    bool stage2bp_pub_zero = true;
    for (int r = 0; r < mahcu::kTokenCountV72; ++r) {
        for (int c = 112; c < mahcu::kTokenWidthV72; ++c) {
            if (tok_pon_pub[static_cast<std::size_t>(r * mahcu::kTokenWidthV72 + c)] != 0U) {
                stage2bp_pub_zero = false;
            }
        }
    }
    check(stage2bp_pub_zero, "Stage2B+ public_view zeros all cols 112..127 on claim node");
}

}  // namespace mahcu_selftest
