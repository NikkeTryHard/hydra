#include "test_core_support.hpp"

namespace mahcu_selftest {

// 11) Stage 2B (wire_version=6, 128-wide public / 144-wide priv) contract checks.
void run_core_stage2b_offer(const mahcu::Tables& tables) {
    static_assert(mahcu::kWireVersionV72 == 6, "Stage2B kWireVersionV72 == 6");
    static_assert(mahcu::kTokenWidthV72 == 128, "Stage2B kTokenWidthV72 == 128");
    static_assert(mahcu::kPrivTokenWidthV72 == 144, "Stage2B kPrivTokenWidthV72 == 144");

    const mahcu::RuleConfig rules = mahcu::RuleConfig::tenhou_houou();
    const mahcu::V72EncodeMeta meta{};
    auto bf = [](mahcu::u16 bits) {
        return mahcu::v72_detail::bf16_bits_to_float(bits);
    };
    const mahcu::u16 bf0 = mahcu::token_wire_detail::float_to_bfloat16_bits(0.0F);
    const mahcu::u16 bf1 = mahcu::token_wire_detail::float_to_bfloat16_bits(1.0F);

    // Case A: Offered Riichi Tsumo in All-Last (Oorasu), 4th place -> CertBottom + ura invariance.
    mahcu::State st_cb{};
    mahcu::reset_state(st_cb);
    st_cb.current_player = 0;
    st_cb.round.dealer = 3;
    st_cb.round.round = 7;
    st_cb.round.round_limit = 7;
    st_cb.round.next_deck_ix = 40;
    st_cb.round.last_deck_ix = 14;
    st_cb.round.score[0] = 100;  // 10,000 pts (4th, far behind 3rd)
    st_cb.round.score[1] = 280;
    st_cb.round.score[2] = 300;
    st_cb.round.score[3] = 360;  // >=30,000 even after Mangan (ura=2) so game always ends!
    st_cb.round.dora_indicators[0] = 0;  // 1m -> dora 2m
    st_cb.round.ura_dora_indicators[0] = 27;  // East -> ura South (0 copies in hero hand)
    mahcu::i8 h_cb[mahcu::kTileTypesWithRed];
    // 234m 234p 678p 234s 77s (no 2m, no South; 2x 7s)
    hand_from_tiles({1, 2, 3, 10, 11, 12, 14, 15, 16, 19, 20, 21, 24, 24}, h_cb);
    mahcu::set_player_hand(st_cb.players, 0, h_cb);
    st_cb.players.riichi[0] = 1;
    st_cb.legal_action_mask[mahcu::kActionTsumogiri] = 1;
    st_cb.legal_action_mask[mahcu::kActionTsumo] = 1;
    st_cb.players.legal_action_mask[0][mahcu::kActionTsumogiri] = 1;
    st_cb.players.legal_action_mask[0][mahcu::kActionTsumo] = 1;
    st_cb.players.fan[0][0] = 3;  // Riichi + Tsumo + Tanyao (0 ura)
    st_cb.players.fu[0][0] = 20;

    std::vector<mahcu::u16> tok_u0(static_cast<std::size_t>(mahcu::kTokenFloatsV72), 0U);
    mahcu::encode_actor_tokens_v72(tables, st_cb, rules, meta, false, tok_u0.data());

    // Change ura indicator to 6s(23) -> ura 7s(24) (2 copies in hand) and bump cached fan +2.
    mahcu::State st_cb_u2 = st_cb;
    st_cb_u2.round.ura_dora_indicators[0] = 23;
    st_cb_u2.players.fan[0][0] = 5;
    std::vector<mahcu::u16> tok_u2(static_cast<std::size_t>(mahcu::kTokenFloatsV72), 0U);
    mahcu::encode_actor_tokens_v72(tables, st_cb_u2, rules, meta, false, tok_u2.data());
    check(tok_u0 == tok_u2, "Stage2B leak-free ura subtraction gives bit-exact public wire");
    check(
        std::fabs(bf(tok_u0[34 * mahcu::kTokenWidthV72 + 112]) - 0.375F) < 1e-4F,
        "Stage2B offered_win_han_norm = 3/8"
    );
    check(tok_u0[38 * mahcu::kTokenWidthV72 + 112] == bf1, "Stage2B ends_game == 1");
    check(tok_u0[38 * mahcu::kTokenWidthV72 + 113] == bf0, "Stage2B escapes_4th == 0");
    check(tok_u0[38 * mahcu::kTokenWidthV72 + 114] == bf1, "Stage2B is_cert_bottom == 1");
    check(tok_u0[38 * mahcu::kTokenWidthV72 + 115] == bf0, "Stage2B wins_1st == 0");
    check(tok_u0[38 * mahcu::kTokenWidthV72 + 116] == bf1, "Stage2B still_4th_ends == 1");

    // Public observer view must zero ALL cols 112..127 across all 39 rows.
    std::vector<mahcu::u16> tok_pub(static_cast<std::size_t>(mahcu::kTokenFloatsV72), 0U);
    mahcu::encode_actor_tokens_v72(tables, st_cb, rules, meta, true, tok_pub.data());
    bool pub_cols_zero = true;
    for (int r = 0; r < mahcu::kTokenCountV72; ++r) {
        for (int c = 112; c < mahcu::kTokenWidthV72; ++c) {
            if (tok_pub[static_cast<std::size_t>(r * mahcu::kTokenWidthV72 + c)] != 0U) {
                pub_cols_zero = false;
            }
        }
    }
    check(pub_cols_zero, "Stage2B public_view zeros all cols 112..127");

    // Case B: Discard node dama-yaku + red-5 discard convention (black 5p dropped before red 0p).
    mahcu::State st_dm{};
    mahcu::reset_state(st_dm);
    st_dm.current_player = 0;
    st_dm.round.dealer = 0;
    st_dm.round.dora_indicators[0] = 27;  // East -> dora South (not in hand)
    mahcu::i8 h_dm[mahcu::kTileTypesWithRed];
    // 234m 4p 5p(13) 0p(35) 6p 23s 678s 77p: discarding 5p drops black 5p, keeps 0p(35),
    // leaving waits 1s (Pinfu+Red = 2 han) & 4s (Pinfu+Tanyao+Red = 3 han), avg = 2.5/8.
    hand_from_tiles({1, 2, 3, 12, 13, 35, 14, 19, 20, 23, 24, 25, 15, 15}, h_dm);
    mahcu::set_player_hand(st_dm.players, 0, h_dm);
    st_dm.legal_action_mask[13] = 1;
    st_dm.legal_action_mask[35] = 1;
    st_dm.legal_action_mask[mahcu::kActionTsumogiri] = 1;
    st_dm.players.legal_action_mask[0][13] = 1;
    st_dm.players.legal_action_mask[0][35] = 1;
    st_dm.players.legal_action_mask[0][mahcu::kActionTsumogiri] = 1;
    std::vector<mahcu::u16> tok_dm(static_cast<std::size_t>(mahcu::kTokenFloatsV72), 0U);
    mahcu::encode_actor_tokens_v72(tables, st_dm, rules, meta, false, tok_dm.data());
    check(tok_dm[13 * mahcu::kTokenWidthV72 + 112] == bf1, "Stage2B discard 5p dama_yaku=1");
    check(
        std::fabs(bf(tok_dm[13 * mahcu::kTokenWidthV72 + 113]) - 0.3125F) < 1e-3F,
        "Stage2B discard 5p keeps red 0p (dama_han_avg = 2.5/8)"
    );
    check(
        std::fabs(bf(tok_dm[13 * mahcu::kTokenWidthV72 + 114]) - 0.4375F) < 1e-3F,
        "Stage2B discard 5p riichi_han_avg = 3.5/8"
    );
    check(
        tok_dm[38 * mahcu::kTokenWidthV72 + 117] == tok_dm[13 * mahcu::kTokenWidthV72 + 113],
        "Stage2B hero_best_dama_han_norm matches best discard"
    );

    // Case B2: Open-hand discard node -> dama_yaku active, riichi_han_live_avg == 0.0.
    mahcu::State st_open{};
    mahcu::reset_state(st_open);
    st_open.current_player = 0;
    st_open.round.dealer = 0;
    st_open.round.dora_indicators[0] = 27;  // East -> dora South
    st_open.players.is_hand_concealed[0] = 0;
    st_open.players.meld_counts[0] = 1;
    st_open.players.melds[0][0] = mahcu::meld_make(mahcu::kActionPon, 31, 1);  // Pon Haku
    mahcu::i8 h_op[mahcu::kTileTypesWithRed];
    // Open Pon Haku + 234m 456p 23s 77p + extra 9m(8) -> discard 9m leaves waits 1s & 4s (1 han Haku).
    hand_from_tiles({1, 2, 3, 12, 13, 14, 19, 20, 15, 15, 8}, h_op);
    mahcu::set_player_hand(st_open.players, 0, h_op);
    st_open.legal_action_mask[8] = 1;
    st_open.legal_action_mask[mahcu::kActionTsumogiri] = 1;
    st_open.players.legal_action_mask[0][8] = 1;
    st_open.players.legal_action_mask[0][mahcu::kActionTsumogiri] = 1;
    std::vector<mahcu::u16> tok_op(static_cast<std::size_t>(mahcu::kTokenFloatsV72), 0U);
    mahcu::encode_actor_tokens_v72(tables, st_open, rules, meta, false, tok_op.data());
    check(tok_op[8 * mahcu::kTokenWidthV72 + 112] == bf1, "Stage2B open hand dama_yaku=1");
    check(
        std::fabs(bf(tok_op[8 * mahcu::kTokenWidthV72 + 113]) - 0.125F) < 1e-3F,
        "Stage2B open hand dama_han = 1/8 (Haku)"
    );
    check(
        tok_op[8 * mahcu::kTokenWidthV72 + 114] == bf0,
        "Stage2B open hand riichi_han_live_avg == 0"
    );

    // Case C: 13-tile claim node with 4th-copy Ron (seen[w] == 4) still yields exact 1/0 yaku!
    mahcu::State st_cl{};
    mahcu::reset_state(st_cl);
    st_cl.current_player = 0;
    st_cl.round.dealer = 0;
    st_cl.round.last_player = 1;
    st_cl.round.target = 21;  // 4s (4th copy!)
    st_cl.round.dora_indicators[0] = 27;  // East -> dora South
    mahcu::i8 h_cl[mahcu::kTileTypesWithRed];
    // 234m 456p 23s 678s 77p (13 tiles, waiting on 1s(18) and 4s(21))
    hand_from_tiles({1, 2, 3, 12, 13, 14, 19, 20, 23, 24, 25, 15, 15}, h_cl);
    mahcu::set_player_hand(st_cl.players, 0, h_cl);
    // Put all 4 copies of 4s(21) in public rivers so seen[21] == 4.
    st_cl.players.discard_counts[1] = 4;
    for (int s = 0; s < 4; ++s) {
        st_cl.players.river[1][s] = mahcu::river_pack_discard(21, false, false);
    }
    st_cl.legal_action_mask[mahcu::kActionRon] = 1;
    st_cl.legal_action_mask[mahcu::kActionPass] = 1;
    st_cl.players.legal_action_mask[0][mahcu::kActionRon] = 1;
    st_cl.players.legal_action_mask[0][mahcu::kActionPass] = 1;
    st_cl.players.fan[0][0] = 2;
    st_cl.players.fu[0][0] = 30;
    std::vector<mahcu::u16> tok_cl(static_cast<std::size_t>(mahcu::kTokenFloatsV72), 0U);
    mahcu::encode_actor_tokens_v72(tables, st_cl, rules, meta, false, tok_cl.data());
    check(
        tok_cl[21 * mahcu::kTokenWidthV72 + 112] == bf1,
        "Stage2B claim-node 4th-copy wait 4s still evaluates dama_yaku == 1"
    );
    check(
        std::fabs(bf(tok_cl[21 * mahcu::kTokenWidthV72 + 113]) - 0.25F) < 1e-3F,
        "Stage2B claim-node 4th-copy wait 4s dama_han = 2/8"
    );
    // P2-06/07 unit_yaku_weight: 4th-copy 4s has 0 live draws, while live 1s(18) has 4/118.
    check(
        tok_cl[21 * mahcu::kTokenWidthV72 + 121] == bf0 &&
            tok_cl[21 * mahcu::kTokenWidthV72 + 122] == bf0,
        "Stage2B+ claim-node 4th-copy wait 4s emits 0/u hit_within_{1,3}_draws"
    );
    const float p1_1s = bf(tok_cl[18 * mahcu::kTokenWidthV72 + 121]);
    const float p3_1s = bf(tok_cl[18 * mahcu::kTokenWidthV72 + 122]);
    check(
        std::fabs(p1_1s - (4.0F / 118.0F)) < 1e-3F &&
            std::fabs(p3_1s - (1.0F - std::pow(1.0F - 4.0F / 118.0F, 3.0F))) < 2e-3F,
        "Stage2B+ claim-node live wait 1s emits true 4/118 hit_within_{1,3}_draws"
    );

    // Case D: Priv token shift (0..127 == pub, 128..143 == priv extra).
    std::vector<mahcu::u16> priv_cl(static_cast<std::size_t>(mahcu::kPrivTokenFloatsV72), 0U);
    mahcu::encode_priv_tokens_v72(tables, st_cl, rules, meta, priv_cl.data());
    bool pub_prefix_exact = true;
    for (int r = 0; r < mahcu::kTokenCountV72; ++r) {
        if (std::memcmp(
                priv_cl.data() + static_cast<std::size_t>(r * mahcu::kPrivTokenWidthV72),
                tok_cl.data() + static_cast<std::size_t>(r * mahcu::kTokenWidthV72),
                static_cast<std::size_t>(mahcu::kTokenWidthV72) * sizeof(mahcu::u16)
            ) != 0) {
            pub_prefix_exact = false;
        }
    }
    check(pub_prefix_exact, "Stage2B priv[0..127] equals pub[0..127] bit-for-bit");
    // Match col 130 (kP + 2 = wall_rem / 70) must be 1.0F (fresh wall_rem == 70).
    check(
        priv_cl[38 * mahcu::kPrivTokenWidthV72 + 130] == bf1,
        "Stage2B priv Match col 130 == wall_rem/70 == 1.0"
    );
}

}  // namespace mahcu_selftest
