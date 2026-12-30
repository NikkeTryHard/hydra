#include "tests/mahcu_tpu_host/host_tests.hpp"

namespace hydra3_tpu_tests::mahcu_tpu_host {

bool test_stage2b_wire128_parity_and_dama_yaku(
    const std::string& tables_dir,
    MahCuTpuPool& pool,
    int B,
    std::vector<u16>& ref_pub,
    std::vector<u16>& ref_priv
) {
    (void)tables_dir;
    (void)pool;
    (void)B;
    (void)ref_pub;
    (void)ref_priv;
    return [&]() -> int {
        // 23. Stage 2B (wire_version=6, 128-wide Public / 144-wide PrivQ): bit-exact 39x128 parity,
        //     South-4 CertBottom / CertTop / ends_game, zero face-down ura-dora leakage, and
        //     per-discard / 13-tile claim-wait dama-yaku exactness.
        {
            static_assert(kWireVersionV72 == 6, "Stage 2B requires kWireVersionV72 == 6");
            static_assert(kTpuTokenWidthV72 == 128, "Stage 2B requires 128-wide public wire");
            static_assert(kTpuPrivTokenWidthV72 == 144, "Stage 2B requires 144-wide priv wire");

            auto set_hand_tiles = [](State& s, int p, const std::vector<int>& tiles37) {
                std::memset(s.players.hand[p], 0, sizeof(s.players.hand[p]));
                std::memset(s.players.hand_with_red[p], 0, sizeof(s.players.hand_with_red[p]));
                for (int t : tiles37) {
                    ++s.players.hand_with_red[p][t];
                    ++s.players.hand[p][to_tile_type(t)];
                }
            };

            auto encode_and_check_parity = [&](const State& s,
                                               bool pub_view,
                                               std::vector<u16>& out_tpu,
                                               const char* tag) -> bool {
                std::vector<u16> out_ref(static_cast<std::size_t>(kTokenFloatsV72), 0U);
                out_tpu.assign(static_cast<std::size_t>(kTpuTokenFloatsV72), 0U);
                encode_actor_tokens_v72(
                    pool.tables(),
                    s,
                    pool.rules(),
                    pool.meta(),
                    pub_view,
                    out_ref.data()
                );
                encode_actor_tokens_v72_fast(
                    pool.tables(),
                    s,
                    pool.rules(),
                    pool.meta(),
                    pub_view,
                    out_tpu.data()
                );
                if (std::memcmp(
                        out_ref.data(),
                        out_tpu.data(),
                        static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16)
                    ) != 0) {
                    std::fprintf(
                        stderr,
                        "FAIL: TEST 23 (%s) 39x128 parity mismatch vs ref!\n",
                        tag
                    );
                    return false;
                }
                for (int r = 0; r < 39; ++r) {
                    const int zero_c0 = pub_view
                        ? 112
                        : ((r < 34) ? 126 : ((r == 34) ? 128 : ((r < 38) ? 115 : 126)));
                    for (int c = zero_c0; c < 128; ++c) {
                        if (out_tpu[static_cast<std::size_t>(r * kTpuTokenWidthV72 + c)] != 0U) {
                            std::fprintf(
                                stderr,
                                "FAIL: TEST 23 (%s) non-zero reserved/pub col r=%d c=%d!\n",
                                tag,
                                r,
                                c
                            );
                            return false;
                        }
                    }
                }
                return true;
            };

            auto at128 = [](const std::vector<u16>& tok, int r, int c) -> float {
                return v72_detail::bf16_bits_to_float(
                    tok[static_cast<std::size_t>(r * kTpuTokenWidthV72 + c)]
                );
            };

            // 23a. South-4 Tsumo CertBottom (4th-place game-ending Tsumo with live_wall > 0)
            {
                State st{};
                reset_state(st);
                st.current_player = 0;
                st.round.round = 7;
                st.round.round_limit = 7;
                st.round.dealer = 3;
                st.round.score[0] = 120;
                st.round.score[1] = 260;
                st.round.score[2] = 310;
                st.round.score[3] = 310;
                st.round.dora_indicators[0] = 27;
                st.round.next_deck_ix = kDeadWallTiles + 19;  // live_wall = 20
                st.players.riichi[0] = false;
                st.players.fan[0][kWinCurrentTile] = 2;
                st.players.fu[0][kWinCurrentTile] = 30;
                st.legal_action_mask[kActionTsumo] = 1;

                std::vector<u16> tok;
                if (!encode_and_check_parity(st, false, tok, "23a-cert-bottom")) {
                    return 1;
                }
                const bool ok_23a = (at128(tok, 34, 112) == 0.25F) &&
                    (at128(tok, 34, 113) == 0.125F) && (at128(tok, 34, 114) == 1.0F) &&
                    (at128(tok, 34, 115) == 0.0F) && (at128(tok, 38, 112) == 1.0F) &&
                    (at128(tok, 38, 113) == 0.0F) && (at128(tok, 38, 114) == 1.0F) &&
                    (at128(tok, 38, 115) == 0.0F) && (at128(tok, 38, 116) == 1.0F);
                if (!ok_23a) {
                    std::fprintf(stderr, "FAIL: TEST 23a South-4 CertBottom values mismatch!\n");
                    return 1;
                }

                // 23b. South-4 Mangan Tsumo escaping 4th to 1st (wins_1st=1, escapes_4th=1, cert_bottom=0)
                st.round.score[0] = 240;
                st.round.score[1] = 250;
                st.round.score[2] = 255;
                st.round.score[3] = 255;
                st.players.fan[0][kWinCurrentTile] = 4;
                st.players.fu[0][kWinCurrentTile] = 40;
                if (!encode_and_check_parity(st, false, tok, "23b-wins-1st")) {
                    return 1;
                }
                const bool ok_23b = (at128(tok, 34, 112) == 0.5F) &&
                    (at128(tok, 34, 113) == 0.5F) && (at128(tok, 34, 114) == 0.0F) &&
                    (at128(tok, 34, 115) == 1.0F) && (at128(tok, 38, 112) == 1.0F) &&
                    (at128(tok, 38, 113) == 1.0F) && (at128(tok, 38, 114) == 0.0F) &&
                    (at128(tok, 38, 115) == 1.0F) && (at128(tok, 38, 116) == 0.0F);
                if (!ok_23b) {
                    std::fprintf(stderr, "FAIL: TEST 23b South-4 wins_1st values mismatch!\n");
                    return 1;
                }

                // 23b2. Tenhou (allow_double_ron=true) South-4 4th-place non-Riichi Ron must still
                // set Match[38, 116] (still_4th_ends=1.0), while keeping Match[38, 115] (wins_1st=0.0)
                // conservative on a 1st-place Ron.
                State st_ron{};
                reset_state(st_ron);
                st_ron.current_player = 0;
                st_ron.round.round = 7;
                st_ron.round.round_limit = 7;
                st_ron.round.dealer = 3;
                st_ron.round.last_player = 1;
                st_ron.round.target = 0;
                st_ron.round.score[0] = 120;
                st_ron.round.score[1] = 260;
                st_ron.round.score[2] = 310;
                st_ron.round.score[3] = 310;
                st_ron.round.dora_indicators[0] = 27;
                st_ron.round.next_deck_ix = kDeadWallTiles + 19;
                st_ron.players.riichi[0] = false;
                st_ron.players.fan[0][kWinCurrentTile] = 2;
                st_ron.players.fu[0][kWinCurrentTile] = 30;
                st_ron.legal_action_mask[kActionRon] = 1;
                if (!encode_and_check_parity(st_ron, false, tok, "23b2-tenhou-ron-still4th")) {
                    return 1;
                }
                if (at128(tok, 38, 112) != 1.0F || at128(tok, 38, 113) != 0.0F ||
                    at128(tok, 38, 114) != 0.0F || at128(tok, 38, 115) != 0.0F ||
                    at128(tok, 38, 116) != 1.0F) {
                    std::fprintf(
                        stderr,
                        "FAIL: TEST 23b2 Tenhou South-4 4th-place Ron still_4th_ends mismatch!\n"
                    );
                    return 1;
                }
                st_ron.round.score[0] = 240;
                st_ron.round.score[1] = 250;
                st_ron.round.score[2] = 255;
                st_ron.round.score[3] = 255;
                st_ron.players.fan[0][kWinCurrentTile] = 4;
                st_ron.players.fu[0][kWinCurrentTile] = 40;
                if (!encode_and_check_parity(st_ron, false, tok, "23b2-tenhou-ron-wins1st")) {
                    return 1;
                }
                if (at128(tok, 38, 112) != 1.0F || at128(tok, 38, 113) != 1.0F ||
                    at128(tok, 38, 115) != 0.0F || at128(tok, 38, 116) != 0.0F) {
                    std::fprintf(
                        stderr,
                        "FAIL: TEST 23b2 Tenhou South-4 1st-place Ron wins_1st must stay "
                        "conservative!\n"
                    );
                    return 1;
                }
            }

            // 23c. Zero face-down ura-dora leakage on Riichi Ron when flipping ura_dora_indicators
            {
                auto make_riichi_ron_state = [&](i8 ura_ind) -> State {
                    State s{};
                    reset_state(s);
                    s.current_player = 0;
                    s.round.round = 0;
                    s.round.dealer = 0;
                    s.round.last_player = 1;
                    s.round.target = 0;  // 1m Ron
                    s.round.dora_indicators[0] = 10;  // 2p -> omote dora 3p (1 copy in hand)
                    s.round.ura_dora_indicators[0] = ura_ind;
                    s.round.next_deck_ix = kDeadWallTiles + 30;
                    // 13-tile concealed hand waiting on 1m/4m/7m (Ittsuu 2 + Riichi 1 + Pinfu 1 + 1 omote dora = 5 han)
                    set_hand_tiles(s, 0, {0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12});
                    s.players.riichi[0] = true;
                    s.players.is_hand_concealed[0] = true;
                    s.players.river[1][0] =
                        river_pack_discard(0, false, false);  // 1m discard by seat 1
                    s.players.discard_counts[1] = 1;
                    s.legal_action_mask[kActionRon] = 1;

                    i8 ind[kMaxDoraIndicators];
                    i8 ura[kMaxDoraIndicators];
                    dora_indicators_for_state(s, ind, ura);
                    i8 rows[2][kTileTypes] = {};
                    dora_rows(pool.rules(), ind, ura, rows);
                    i8 dora_sel[kTileTypes] = {};
                    select_dora(rows, true, dora_sel);
                    const YakuValue yv =
                        judge_hand(pool.tables(), s, pool.rules(), 0, true, 0, dora_sel);
                    s.players.has_yaku[0][kWinCurrentTile] = yv.has_yaku;
                    s.players.fan[0][kWinCurrentTile] = yv.fan;
                    s.players.fu[0][kWinCurrentTile] = yv.fu;
                    return s;
                };
                const State su0 = make_riichi_ron_state(27);  // ura=South (0 hits -> fan_raw=4)
                const State su3 = make_riichi_ron_state(8);  // ura=1m (3 hits -> fan_raw=7)
                if (su3.players.fan[0][kWinCurrentTile] !=
                    su0.players.fan[0][kWinCurrentTile] + 3) {
                    std::fprintf(stderr, "FAIL: TEST 23c setup expected +3 ura dora delta!\n");
                    return 1;
                }
                std::vector<u16> tok_u0;
                std::vector<u16> tok_u3;
                std::vector<u16> tok_pub;
                if (!encode_and_check_parity(su0, false, tok_u0, "23c-ura0") ||
                    !encode_and_check_parity(su3, false, tok_u3, "23c-ura3") ||
                    !encode_and_check_parity(su3, true, tok_pub, "23c-public-view")) {
                    return 1;
                }
                if (std::memcmp(
                        tok_u0.data(),
                        tok_u3.data(),
                        static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16)
                    ) != 0) {
                    std::fprintf(
                        stderr,
                        "FAIL: TEST 23c face-down ura_dora_indicators leaked into public wire!\n"
                    );
                    return 1;
                }
                if (at128(tok_u0, 34, 112) != 0.625F) {
                    std::fprintf(
                        stderr,
                        "FAIL: TEST 23c expected pre-ura 5 han (0.625F), got %.4f!\n",
                        static_cast<double>(at128(tok_u0, 34, 112))
                    );
                    return 1;
                }
            }

            // 23d. Dama-yaku exactness: Pinfu+Tanyao vs No-Yaku vs Open Yakuhai vs 13-tile claim (seen=4)
            {
                // Case 1: Concealed 14-tile Pinfu+Tanyao (discard 9s=26 -> waits 3s/6s, 2 han dama / 3 han riichi)
                State sd1{};
                reset_state(sd1);
                sd1.current_player = 0;
                sd1.round.round = 0;
                sd1.round.dealer = 0;
                sd1.round.dora_indicators[0] = 27;
                sd1.round.next_deck_ix = kDeadWallTiles + 40;
                set_hand_tiles(sd1, 0, {1, 2, 3, 4, 5, 6, 10, 11, 12, 14, 14, 21, 22, 26});
                sd1.legal_action_mask[26] = 1;
                std::vector<u16> tok;
                if (!encode_and_check_parity(sd1, false, tok, "23d-pinfu-tanyao")) {
                    return 1;
                }
                if (at128(tok, 26, 112) != 1.0F || at128(tok, 26, 113) != 0.25F ||
                    at128(tok, 26, 114) != 0.375F || at128(tok, 38, 117) != 0.25F) {
                    std::fprintf(stderr, "FAIL: TEST 23d Pinfu+Tanyao dama-yaku mismatch!\n");
                    return 1;
                }

                // Case 2: Concealed 14-tile No-Yaku (discard North=30 -> kanchan 79s waiting 8s, 0 dama / 1 riichi)
                State sd2{};
                reset_state(sd2);
                sd2.current_player = 0;
                sd2.round.round = 0;
                sd2.round.dealer = 0;
                sd2.round.dora_indicators[0] = 27;
                sd2.round.next_deck_ix = kDeadWallTiles + 40;
                set_hand_tiles(sd2, 0, {0, 1, 2, 3, 4, 5, 9, 10, 11, 17, 17, 24, 26, 30});
                sd2.legal_action_mask[30] = 1;
                if (!encode_and_check_parity(sd2, false, tok, "23d-no-yaku")) {
                    return 1;
                }
                if (at128(tok, 30, 112) != 0.0F || at128(tok, 30, 113) != 0.0F ||
                    at128(tok, 30, 114) != 0.125F || at128(tok, 38, 117) != 0.0F) {
                    std::fprintf(stderr, "FAIL: TEST 23d No-Yaku dama-yaku mismatch!\n");
                    return 1;
                }

                // Case 3: Open hand Yakuhai Pon (Haku=31, discard 9m=8 -> 1 han dama, 0 riichi)
                State sd3{};
                reset_state(sd3);
                sd3.current_player = 0;
                sd3.round.round = 0;
                sd3.round.dealer = 0;
                sd3.round.dora_indicators[0] = 27;
                sd3.round.next_deck_ix = kDeadWallTiles + 40;
                sd3.players.melds[0][0] = meld_make(kActionPon, 31, 1);
                sd3.players.meld_counts[0] = 1;
                sd3.players.is_hand_concealed[0] = false;
                set_hand_tiles(sd3, 0, {0, 1, 2, 12, 13, 14, 19, 19, 24, 25, 8});
                sd3.legal_action_mask[8] = 1;
                if (!encode_and_check_parity(sd3, false, tok, "23d-open-yakuhai")) {
                    return 1;
                }
                if (at128(tok, 8, 112) != 1.0F || at128(tok, 8, 113) != 0.125F ||
                    at128(tok, 8, 114) != 0.0F || at128(tok, 38, 117) != 0.125F) {
                    std::fprintf(stderr, "FAIL: TEST 23d Open Yakuhai dama-yaku mismatch!\n");
                    return 1;
                }

                // Case 4: 13-tile claim node with 4th-copy Ron wait (seen[3s=20] == 4 -> still exact 1/0 yaku & han)
                State sd4{};
                reset_state(sd4);
                sd4.current_player = 0;
                sd4.round.round = 0;
                sd4.round.dealer = 0;
                sd4.round.dora_indicators[0] = 27;
                sd4.round.next_deck_ix = kDeadWallTiles + 40;
                set_hand_tiles(sd4, 0, {1, 2, 3, 4, 5, 6, 10, 11, 12, 14, 14, 21, 22});
                for (int i = 0; i < 4; ++i) {
                    sd4.players.river[1][i] =
                        river_pack_discard(20, false, false);  // 4x 3s visible
                }
                sd4.players.discard_counts[1] = 4;
                sd4.legal_action_mask[kActionPass] = 1;
                if (!encode_and_check_parity(sd4, false, tok, "23d-claim-seen4")) {
                    return 1;
                }
                if (at128(tok, 20, 112) != 1.0F || at128(tok, 20, 113) != 0.25F ||
                    at128(tok, 20, 114) != 0.375F || at128(tok, 23, 112) != 1.0F ||
                    at128(tok, 23, 113) != 0.25F || at128(tok, 23, 114) != 0.375F ||
                    at128(tok, 38, 117) != 0.25F) {
                    std::fprintf(stderr, "FAIL: TEST 23d 13-tile claim-wait dama-yaku mismatch!\n");
                    return 1;
                }
            }

            std::printf(
                "[TEST 23] Stage 2B 128-Wide Wire OK: 39x128 parity + CertBottom/CertTop + "
                "0%% ura leakage + Pinfu/Tanyao/Yakuhai/No-Yaku/Claim4 dama-yaku!\n"
            );
        }
        return 0;
    }() == 0;
}

}  // namespace hydra3_tpu_tests::mahcu_tpu_host
