
#include "test_core_support.hpp"

namespace mahcu_selftest {

void run_core_wire_contracts(const mahcu::Tables& tables) {
    const mahcu::RuleConfig mleague = mahcu::RuleConfig::mleague();
    // 7) 12+5 Match rule vector & TokenExtV8 sideband + legacy 2-arg parity.
    {
        mahcu::RuleMeta meta{};
        meta.is_tenhou = false;
        meta.raw_score_weight = 0.25F;
        meta.uma_norm[0] = 0.45F;
        meta.uma_norm[1] = 0.15F;
        meta.uma_norm[2] = -0.15F;
        meta.uma_norm[3] = -0.45F;
        meta.lobby_skill_tier = 0.85F;
        meta.era_year_norm = 0.7F;
        meta.human_vs_selfplay = 1.0F;
        float r12[mahcu::kRuleVector12Width] = {};
        float r5[mahcu::kRuleVectorExt5Width] = {};
        mahcu::encode_rule_vector_12(mleague, meta, r12);
        mahcu::encode_rule_vector_ext5(mleague, r5);
        check(r12[0] == 0.0F && r12[1] == 1.0F && r12[2] == 0.0F && r12[3] == 0.0F, "rule12 core");
        check(
            r5[0] == 0.0F && r5[1] == 0.0F && r5[2] == 0.0F && r5[3] == 0.0F && r5[4] == 0.0F,
            "rule_ext5 mleague flags"
        );

        mahcu::State st{};
        mahcu::reset_state(st);
        std::vector<float> leg(static_cast<std::size_t>(mahcu::kTokenFloats), -1.0F);
        std::vector<float> v8_null(static_cast<std::size_t>(mahcu::kTokenFloats), -2.0F);
        mahcu::encode_actor_tokens(st, leg.data());
        mahcu::encode_actor_tokens_v8(st, nullptr, v8_null.data());
        check(leg == v8_null, "encode_actor_tokens_v8(nullptr) matches legacy bit-for-bit");

        float seat_ext[4 * 27] = {};
        seat_ext[0 * 27 + 0] = 0.125F;
        seat_ext[3 * 27 + 26] = 0.875F;
        const float phase8[8] = {0.1F, 0.2F, 0.3F, 0.4F, 0.5F, 0.6F, 0.7F, 0.8F};
        mahcu::TokenExtV8 ext{};
        ext.seat_ext_4x27 = seat_ext;
        ext.rule_vec_12 = r12;
        ext.phase_vec_8 = phase8;
        ext.rule_ext_5 = r5;
        ext.public_observer_view = false;
        std::vector<float> v8(static_cast<std::size_t>(mahcu::kTokenFloats), 0.0F);
        mahcu::encode_actor_tokens_v8(st, &ext, v8.data());
        check(v8[34 * mahcu::kTokenWidth + 21] == 0.125F, "v8 seat0 ext col21");
        check(v8[37 * mahcu::kTokenWidth + 47] == 0.875F, "v8 seat3 ext col47");
        check(v8[38 * mahcu::kTokenWidth + 17] == 1.0F, "v8 match col17 kiriage");
        check(v8[38 * mahcu::kTokenWidth + 28] == 0.1F, "v8 match col28 phase0");
        check(v8[38 * mahcu::kTokenWidth + 36] == 0.0F, "v8 match col36 private view");
        check(v8[38 * mahcu::kTokenWidth + 37] == 0.0F, "v8 match col37 ext5[0]");
        check(v8[38 * mahcu::kTokenWidth + 47] == 0.0F, "v8 match col47 zero pad");
    }

    // 8) A-03 B2_pub zero-private-leak secret-hand swap test (float + bf16).
    {
        mahcu::State pub_a{};
        mahcu::reset_state(pub_a);
        pub_a.current_player = 0;
        pub_a.round.dealer = 0;
        pub_a.round.dora_indicators[0] = 10;
        // Public river contains 1m (face 0) and 5m (face 4) to catch copy_records slot shift!
        pub_a.players.discard_counts[1] = 2;
        pub_a.players.river[1][0] = mahcu::river_pack_discard(0, false, false);
        pub_a.players.river[1][1] = mahcu::river_pack_discard(4, true, false);
        pub_a.round.action_history[0][0] = 1;
        pub_a.round.action_history[1][0] = 0;
        pub_a.round.action_history[2][0] = 0;
        pub_a.round.action_history[0][1] = 1;
        pub_a.round.action_history[1][1] = 4;
        pub_a.round.action_history[2][1] = 1;
        pub_a.round.round_step = 2;

        mahcu::State pub_b = pub_a;

        // pub_a private state: 3x 1m + red 5m drawn, furiten by discard & pass, can tsumo & riichi.
        mahcu::i8 ha[mahcu::kTileTypesWithRed];
        hand_from_tiles({0, 0, 0, 34, 4, 5, 6, 7, 8, 9, 10, 11, 27, 27}, ha);
        mahcu::set_player_hand(pub_a.players, 0, ha);
        pub_a.round.last_draw = 34;
        pub_a.players.furiten_by_discard[0] = 1;
        pub_a.players.furiten_by_pass[0] = 1;
        pub_a.legal_action_mask[mahcu::kActionTsumogiri] = 1;
        pub_a.legal_action_mask[mahcu::kActionTsumo] = 1;
        pub_a.legal_action_mask[mahcu::kActionRiichi] = 1;

        // pub_b private state: completely disjoint tiles, non-furiten, no tsumo/riichi.
        mahcu::i8 hb[mahcu::kTileTypesWithRed];
        hand_from_tiles({12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 31, 32}, hb);
        mahcu::set_player_hand(pub_b.players, 0, hb);
        pub_b.round.last_draw = 12;
        pub_b.players.furiten_by_discard[0] = 0;
        pub_b.players.furiten_by_pass[0] = 0;
        pub_b.legal_action_mask[mahcu::kActionTsumogiri] = 1;
        pub_b.legal_action_mask[mahcu::kActionTsumo] = 0;
        pub_b.legal_action_mask[mahcu::kActionRiichi] = 0;

        mahcu::TokenExtV8 pub_ext{};
        pub_ext.public_observer_view = true;
        std::vector<float> fa(static_cast<std::size_t>(mahcu::kTokenFloats), -1.0F);
        std::vector<float> fb(static_cast<std::size_t>(mahcu::kTokenFloats), -2.0F);
        mahcu::encode_actor_tokens_v8(pub_a, &pub_ext, fa.data());
        mahcu::encode_actor_tokens_v8(pub_b, &pub_ext, fb.data());
        check(fa == fb, "B2_pub f32 zero private leak across secret hand swap");

        std::vector<std::uint16_t> ba(static_cast<std::size_t>(mahcu::kTokenFloats), 0U);
        std::vector<std::uint16_t> bb(static_cast<std::size_t>(mahcu::kTokenFloats), 1U);
        mahcu::encode_actor_tokens_v8_bf16(pub_a, &pub_ext, ba.data());
        mahcu::encode_actor_tokens_v8_bf16(pub_b, &pub_ext, bb.data());
        check(ba == bb, "B2_pub bf16 zero private leak across secret hand swap");

        // Public discard of 1m MUST pack at copy_records[0] (offset 11), NOT shifted by held=3!
        check(fa[0 * mahcu::kTokenWidth + 0] == 0.0F, "B2_pub zeros own hand_count");
        check(fa[0 * mahcu::kTokenWidth + 11] == 1.0F, "B2_pub public copy packed at slot 0");
        check(fa[0 * mahcu::kTokenWidth + 12] == 3.0F, "B2_pub slot 0 origin is river (3)");
        check(fa[34 * mahcu::kTokenWidth + 15] == 0.0F, "B2_pub zeros seat34 col15 furiten");
        check(fa[34 * mahcu::kTokenWidth + 16] == 0.0F, "B2_pub zeros seat34 col16 can_tsumo");
        check(fa[34 * mahcu::kTokenWidth + 17] == 0.0F, "B2_pub zeros seat34 col17 can_riichi");
        check(fa[38 * mahcu::kTokenWidth + 36] == 1.0F, "B2_pub sets match col36 == 1.0");
    }

    // 9) S1-B1 regression: extract_priv_and_belief_v71 uses 37-face hand_with_red[p]
    // during kan_declared, not 34-face hand[p] (which previously read into hand[p+1][0..2]
    // or past hand[3][33] into hand_with_red[0][0..2]).
    {
        // Case A: p == 3 holds red-5s (34, 35, 36) and waits solely on 27 (East), while
        // seat 0 holds 1m/2m/3m at hand_with_red[0][0..2] directly after hand[3][33].
        mahcu::State ks3{};
        mahcu::reset_state(ks3);
        ks3.current_player = 0;
        ks3.round.dealer = 0;
        ks3.round.kan_declared = 1;
        ks3.round.last_player = 3;
        mahcu::i8 h0[mahcu::kTileTypesWithRed];
        hand_from_tiles({0, 0, 1, 1, 2, 2, 6, 7, 8, 9, 10, 11, 12}, h0);
        mahcu::set_player_hand(ks3.players, 0, h0);
        mahcu::i8 h3[mahcu::kTileTypesWithRed];
        // 1m2m3m, 4m-0m(34)-6m, 4p-0p(35)-6p, 4s-0s(36)-6s, East -> tanki wait on East (27).
        hand_from_tiles({0, 1, 2, 3, 34, 5, 12, 35, 14, 21, 36, 23, 27}, h3);
        mahcu::set_player_hand(ks3.players, 3, h3);

        float priv[mahcu::kPrivFeatDimV71] = {};
        mahcu::BeliefTargetsV71 belief{};
        mahcu::extract_priv_and_belief_v71(ks3, priv, &belief, &tables);
        // Relative seat for p=3 when actor=0 is rel = (3 - 0) % 4 = 3 -> index 2.
        check(belief.b2a_tenpai[2] == 1U, "S1-B1 p=3 red5 kan_declared tenpai");
        check(belief.b2b_waits[2] == (1ULL << 27U), "S1-B1 p=3 red5 kan_declared exact East wait");

        // Case B: p == 1 holds red-5m (34) waiting on 3m (2) and 6m (5), while p+1 (seat 2)
        // holds 1m/2m/3m at hand[2][0..2] (which previously corrupted hand[1][34..36]).
        mahcu::State ks1{};
        mahcu::reset_state(ks1);
        ks1.current_player = 0;
        ks1.round.dealer = 0;
        ks1.round.kan_declared = 1;
        ks1.round.last_player = 1;
        mahcu::i8 h1[mahcu::kTileTypesWithRed];
        // 4m-0m(34), 1p2p3p, 4p5p6p, 7s8s9s, East-East -> ryanmen wait on 3m(2) and 6m(5).
        hand_from_tiles({3, 34, 9, 10, 11, 12, 13, 14, 24, 25, 26, 27, 27}, h1);
        mahcu::set_player_hand(ks1.players, 1, h1);
        mahcu::i8 h2[mahcu::kTileTypesWithRed];
        hand_from_tiles({0, 0, 0, 1, 1, 1, 2, 2, 2, 18, 19, 20, 28}, h2);
        mahcu::set_player_hand(ks1.players, 2, h2);

        mahcu::BeliefTargetsV71 belief1{};
        mahcu::extract_priv_and_belief_v71(ks1, priv, &belief1, &tables);
        // Relative seat for p=1 when actor=0 is rel = 1 -> index 0.
        check(belief1.b2a_tenpai[0] == 1U, "S1-B1 p=1 red5 kan_declared tenpai");
        check(
            belief1.b2b_waits[0] == ((1ULL << 2U) | (1ULL << 5U)),
            "S1-B1 p=1 red5 kan_declared exact 3m/6m waits"
        );
    }

    // 10) S1-B3 regression: illegal actions at Step 0 (target=-1, last_player=-1),
    // claim turns (last_draw=-1), and 5th-kan (meld_counts==4) must stay UB/ASan-clean,
    // keep non-negative hand counts, and match MahJax Euclidean modulo rules.
    {
        check(mahcu::is_terminal_or_honor(-1), "S1-B3 is_terminal_or_honor(-1) matches MahJax");

        auto verify_non_negative_hands = [&](const mahcu::State& st, const char* label) {
            bool ok = true;
            for (int p = 0; p < mahcu::kPlayers; ++p) {
                for (int f = 0; f < mahcu::kTileTypes; ++f) {
                    if (st.players.hand[p][f] < 0) {
                        ok = false;
                    }
                }
                for (int f = 0; f < mahcu::kTileTypesWithRed; ++f) {
                    if (st.players.hand_with_red[p][f] < 0) {
                        ok = false;
                    }
                }
            }
            check(ok, label);
        };

        const int illegal_actions[] = {
            71,
            72,
            73,
            74,
            75,
            76,
            77,
            79,
            80,
            81,
            82,
            83,
            84,
        };

        // Regime A: Step 0 (target == -1, last_player == -1).
        mahcu::State step0_base{};
        mahcu::u32 step0_deal = 0U;
        mahcu::EngineConfig cfg{};
        mahcu::reset_with_seed(tables, step0_base, 0x12345678ULL, step0_deal, cfg);
        check(
            step0_base.round.target == -1 && step0_base.round.last_player == -1,
            "S1-B3 step0 has target==-1 and last_player==-1"
        );
        for (const int act : illegal_actions) {
            if (step0_base.legal_action_mask[act] != 0) {
                continue;
            }
            mahcu::State st = step0_base;
            mahcu::u32 deal = step0_deal;
            const int loser = st.current_player;
            mahcu::step_with_seed(tables, st, act, 0x12345678ULL, deal, cfg);
            check(st.terminated, "S1-B3 step0 illegal terminates");
            check(st.rewards[loser] == -1.0F, "S1-B3 step0 illegal loser penalty");
            verify_non_negative_hands(st, "S1-B3 step0 illegal non-negative hand");
        }

        // Regime B: Claim turn (last_draw == -1, target >= 0, last_player >= 0).
        mahcu::State claim_base = step0_base;
        claim_base.round.last_draw = -1;
        claim_base.round.last_player =
            static_cast<mahcu::i8>((claim_base.current_player + 3) % mahcu::kPlayers);
        claim_base.round.target = 0;
        for (int a = 0; a < mahcu::kMaxActions; ++a) {
            claim_base.legal_action_mask[a] = 0;
            claim_base.players.legal_action_mask[claim_base.current_player][a] = 0;
        }
        claim_base.legal_action_mask[mahcu::kActionPass] = 1;
        claim_base.players.legal_action_mask[claim_base.current_player][mahcu::kActionPass] = 1;
        for (const int act : illegal_actions) {
            if (act == mahcu::kActionPass) {
                continue;
            }
            mahcu::State st = claim_base;
            mahcu::u32 deal = step0_deal;
            const int loser = st.current_player;
            mahcu::step_with_seed(tables, st, act, 0x12345678ULL, deal, cfg);
            check(st.terminated, "S1-B3 claim illegal terminates");
            check(st.rewards[loser] == -1.0F, "S1-B3 claim illegal loser penalty");
            verify_non_negative_hands(st, "S1-B3 claim illegal non-negative hand");
        }

        // Regime C: 5th kan when meld_counts[cur] == 4 (exercises yaku.hpp:647 loop bound).
        mahcu::State kan5_base = step0_base;
        const int cur5 = kan5_base.current_player;
        kan5_base.players.meld_counts[cur5] = mahcu::kMaxMelds;
        for (int slot = 0; slot < mahcu::kMaxMelds; ++slot) {
            kan5_base.players.melds[cur5][slot] = mahcu::meld_make(mahcu::kActionPonRed, 34, 1);
        }
        kan5_base.players.is_hand_concealed[cur5] = 0;
        for (const int act : {37, static_cast<int>(mahcu::kActionOpenKan)}) {
            mahcu::State st = kan5_base;
            mahcu::u32 deal = step0_deal;
            st.legal_action_mask[act] = 0;
            st.players.legal_action_mask[cur5][act] = 0;
            mahcu::step_with_seed(tables, st, act, 0x12345678ULL, deal, cfg);
            check(st.terminated, "S1-B3 5th-kan illegal terminates");
            check(st.rewards[cur5] == -1.0F, "S1-B3 5th-kan illegal loser penalty");
            verify_non_negative_hands(st, "S1-B3 5th-kan illegal non-negative hand");
        }
    }
}

}  // namespace mahcu_selftest
