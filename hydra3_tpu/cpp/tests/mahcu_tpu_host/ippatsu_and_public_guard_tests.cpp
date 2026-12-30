#include "tests/mahcu_tpu_host/host_tests.hpp"

namespace hydra3_tpu_tests::mahcu_tpu_host {

bool test_b2a_ippatsu_river_and_draw_order(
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
        // 18. B-2a same-turn ippatsu push + Pon-desynchronized river + dealer-order fallback parity
        {
            auto check_pub_parity =
                [&](const State& st, std::vector<u16>& out_ref, std::vector<u16>& out_tpu) {
                    out_ref.assign(static_cast<std::size_t>(kTokenFloatsV72), 0U);
                    out_tpu.assign(static_cast<std::size_t>(kTpuTokenFloatsV72), 0U);
                    encode_actor_tokens_v72(
                        pool.tables(),
                        st,
                        pool.rules(),
                        pool.meta(),
                        false,
                        out_ref.data()
                    );
                    encode_actor_tokens_v72_fast(
                        pool.tables(),
                        st,
                        pool.rules(),
                        pool.meta(),
                        false,
                        out_tpu.data()
                    );
                    const int cmp_cols = std::min(kTokenWidthV72, kTpuTokenWidthV72);
                    for (int r = 0; r < 39; ++r) {
                        if (std::memcmp(
                                out_ref.data() + static_cast<std::size_t>(r) * kTokenWidthV72,
                                out_tpu.data() + static_cast<std::size_t>(r) * kTpuTokenWidthV72,
                                static_cast<std::size_t>(cmp_cols) * sizeof(u16)
                            ) != 0) {
                            return false;
                        }
                    }
                    return true;
                };

            auto append_disc = [](State& st, int p, int tile, bool tsumo, bool riichi) {
                const int slot = static_cast<int>(st.players.discard_counts[p]);
                st.players.river[p][slot] = river_pack_discard(tile, tsumo, riichi);
                st.players.discard_counts[p] = static_cast<i8>(slot + 1);
                const int h = st.round.round_step++;
                st.round.action_history[0][h] = static_cast<i8>(p);
                st.round.action_history[1][h] = static_cast<i8>(tile);
                st.round.action_history[2][h] = static_cast<i8>(tsumo ? 1 : 0);
            };
            auto append_riichi = [](State& st, int p) {
                const int h = st.round.round_step++;
                st.round.action_history[0][h] = static_cast<i8>(p);
                st.round.action_history[1][h] = static_cast<i8>(kActionRiichi);
                st.round.action_history[2][h] = -1;
                st.players.riichi[p] = true;
            };

            // 18a. Same-turn ippatsu push: turn 2 seat 0 discards pre-riichi (slot 2), seat 1 declares
            // Riichi + discards (slot 2), seat 2 tedashi-discards 5m (slot 2, SAME-TURN IPPATSU PUSH!),
            // seat 3 tsumogiri-discards 6m (slot 2, SAME-TURN IPPATSU TSUMOGIRI!).
            State st_ipp{};
            reset_state(st_ipp);
            st_ipp.current_player = 0;
            st_ipp.round.dealer = 0;
            st_ipp.round.dora_indicators[0] = 0;
            for (int s = 0; s < 2; ++s) {
                for (int p = 0; p < kPlayers; ++p) {
                    append_disc(st_ipp, p, 27 + p, false, false);
                }
            }
            append_disc(st_ipp, 0, 1, false, false);  // seat 0 slot 2: pre-riichi
            append_riichi(st_ipp, 1);
            append_disc(st_ipp, 1, 2, false, true);  // seat 1 slot 2: riichi declaration (excluded)
            append_disc(
                st_ipp,
                2,
                4,
                false,
                false
            );  // seat 2 slot 2: same-turn ippatsu tedashi push (5m)
            append_disc(
                st_ipp,
                3,
                5,
                true,
                false
            );  // seat 3 slot 2: same-turn ippatsu tsumogiri (6m)

            std::vector<u16> p_ref;
            std::vector<u16> p_tpu;
            const bool par_18a = check_pub_parity(st_ipp, p_ref, p_tpu);
            const u16 bf_0 = token_wire_detail::float_to_bfloat16_bits(0.0F);
            const u16 bf_1_6 = token_wire_detail::float_to_bfloat16_bits(1.0F / 6.0F);
            const u16 bf_025 = token_wire_detail::float_to_bfloat16_bits(0.25F);
            // Seat rows: actor=0 -> row 34=seat0, 35=seat1, 36=seat2, 37=seat3; col 63 = post_riichi_push/6
            // Tile rows: opp o=0(seat1), o=1(seat2), o=2(seat3); cols 70+2*o (ted), 71+2*o (tsumo)
            const bool ok_18a = par_18a && p_ref[34 * kTokenWidthV72 + 63] == bf_0 &&
                p_ref[35 * kTokenWidthV72 + 63] == bf_0 &&
                p_ref[36 * kTokenWidthV72 + 63] == bf_1_6 &&
                p_ref[37 * kTokenWidthV72 + 63] == bf_0 &&
                p_ref[4 * kTokenWidthV72 + 72] == bf_025 &&  // opp1 (seat 2) tedashi 5m post-riichi
                p_ref[5 * kTokenWidthV72 + 75] ==
                    bf_025 &&  // opp2 (seat 3) tsumogiri 6m post-riichi
                p_ref[2 * kTokenWidthV72 + 70] == bf_0;  // opp0 (seat 1) own riichi decl excluded

            // 18b. Pon-desynchronized rivers: seat 0 already has 4 discards (slot 0..3) BEFORE seat 1's
            // riichi at slot 2, while seat 2 was skipped earlier and has only 1 discard before riichi ->
            // seat 2's post-riichi push lands at slot 1 (< 2!), yet MUST still be counted while seat 0's
            // pre-riichi slot 3 (> 2!) MUST NOT be counted!
            State st_desync{};
            reset_state(st_desync);
            st_desync.current_player = 0;
            st_desync.round.dealer = 0;
            st_desync.round.dora_indicators[0] = 0;
            append_disc(st_desync, 0, 27, false, false);  // seat 0 slot 0
            append_disc(st_desync, 1, 28, false, false);  // seat 1 slot 0
            append_disc(st_desync, 0, 29, false, false);  // seat 0 slot 1 (extra via Pon)
            append_disc(st_desync, 1, 30, false, false);  // seat 1 slot 1
            append_disc(st_desync, 0, 31, false, false);  // seat 0 slot 2
            append_disc(st_desync, 0, 32, false, false);  // seat 0 slot 3 (pre-riichi, s=3 > 2!)
            append_disc(st_desync, 2, 33, false, false);  // seat 2 slot 0 (pre-riichi)
            append_riichi(st_desync, 1);
            append_disc(st_desync, 1, 3, false, true);  // seat 1 slot 2 (riichi decl)
            append_disc(
                st_desync,
                2,
                6,
                false,
                false
            );  // seat 2 slot 1 (post-riichi push at s=1 < 2!)
            const bool par_18b = check_pub_parity(st_desync, p_ref, p_tpu);
            const bool ok_18b = par_18b &&
                p_ref[34 * kTokenWidthV72 + 63] == bf_0 &&  // seat 0 slot 3 NOT falsely counted!
                p_ref[35 * kTokenWidthV72 + 63] == bf_0 &&
                p_ref[36 * kTokenWidthV72 + 63] == bf_1_6 &&  // seat 2 slot 1 (<2) IS counted!
                p_ref[6 * kTokenWidthV72 + 72] == bf_025;

            // 18c. Synthetic state with round_step==0 (no action_history): dealer-order fallback MUST
            // capture same-turn ippatsu push for seats after riichi seat in dealer order.
            State st_syn{};
            reset_state(st_syn);
            st_syn.current_player = 0;
            st_syn.round.dealer = 0;
            st_syn.round.dora_indicators[0] = 0;
            st_syn.round.round_step = 0;
            for (int p = 0; p < kPlayers; ++p) {
                st_syn.players.discard_counts[p] = 3;
                st_syn.players.river[p][0] = river_pack_discard(27, false, false);
                st_syn.players.river[p][1] = river_pack_discard(28, false, false);
            }
            st_syn.players.river[0][2] = river_pack_discard(1, false, false);  // before seat 1
            st_syn.players.river[1][2] = river_pack_discard(2, false, true);  // riichi decl
            st_syn.players.river[2][2] =
                river_pack_discard(7, false, false);  // same-turn push (8m)
            st_syn.players.river[3][2] =
                river_pack_discard(8, true, false);  // same-turn tsumo (9m)
            st_syn.players.riichi[1] = true;
            const bool par_18c = check_pub_parity(st_syn, p_ref, p_tpu);
            const bool ok_18c = par_18c && p_ref[34 * kTokenWidthV72 + 63] == bf_0 &&
                p_ref[35 * kTokenWidthV72 + 63] == bf_0 &&
                p_ref[36 * kTokenWidthV72 + 63] == bf_1_6 &&
                p_ref[37 * kTokenWidthV72 + 63] == bf_0 &&
                p_ref[7 * kTokenWidthV72 + 72] == bf_025 &&
                p_ref[8 * kTokenWidthV72 + 75] == bf_025;

            // 18d. P1 #13 hero_draws_left on discard vs claim turns (next_draw_seat = (actor+1)&3 on
            // discard turns): wall_rem=3 on discard -> 0 draws left (old bug gave 1!), wall_rem=4 -> 1;
            // claim turn as shimocha with wall_rem=1 -> 1 draw left, as toimen with wall_rem=1 -> 0.
            auto check_hero_draws =
                [&](int wall_rem_v, int actor_v, int target_v, int last_p_v, int exp_d) {
                    State sd{};
                    reset_state(sd);
                    sd.current_player = static_cast<i8>(actor_v);
                    sd.round.dealer = 0;
                    sd.round.dora_indicators[0] = 0;
                    sd.round.last_deck_ix = kDeadWallTiles;
                    sd.round.next_deck_ix = kDeadWallTiles + wall_rem_v - 1;
                    sd.round.target = static_cast<i8>(target_v);
                    sd.round.last_player = static_cast<i8>(last_p_v);
                    std::vector<u16> r1, t1;
                    if (!check_pub_parity(sd, r1, t1)) {
                        return false;
                    }
                    const u16 exp_bf = token_wire_detail::float_to_bfloat16_bits(
                        v71_detail::clampf(static_cast<float>(exp_d) / 18.0F, 0.0F, 1.0F)
                    );
                    return r1[34 * kTokenWidthV72 + 96] == exp_bf &&
                        r1[38 * kTokenWidthV72 + 96] == exp_bf;
                };
            const bool ok_18d = check_hero_draws(0, 0, -1, -1, 0) &&
                check_hero_draws(1, 0, -1, -1, 0) && check_hero_draws(2, 0, -1, -1, 0) &&
                check_hero_draws(3, 0, -1, -1, 0) && check_hero_draws(4, 0, -1, -1, 1) &&
                check_hero_draws(7, 2, -1, -1, 1) && check_hero_draws(8, 2, -1, -1, 2) &&
                check_hero_draws(1, 1, 5, 0, 1) && check_hero_draws(1, 2, 5, 0, 0) &&
                check_hero_draws(2, 2, 5, 0, 1);

            std::printf(
                "[TEST 18] B-2a same-turn ippatsu push & desync + P1#13 hero_draws_left parity: "
                "18a=%d 18b=%d 18c=%d 18d=%d\n",
                ok_18a ? 1 : 0,
                ok_18b ? 1 : 0,
                ok_18c ? 1 : 0,
                ok_18d ? 1 : 0
            );
            if (!ok_18a || !ok_18b || !ok_18c || !ok_18d) {
                std::fprintf(stderr, "FAIL: TEST 18 B-2a / hero_draws_left check failed!\n");
                return 1;
            }
        }
        return 0;
    }() == 0;
}

bool test_b2b_opponent_meld_dora_and_red5(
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
        // 19. B-2b opponent open/closed melds dora, ura-dora, and red-5 parity (fact_a=false & true)
        {
            State st_md{};
            reset_state(st_md);
            st_md.current_player = 0;
            st_md.round.dealer = 0;
            st_md.round.dora_indicators[0] = 0;  // 1m -> dora = 2m (face 1)
            st_md.round.ura_dora_indicators[0] = 12;  // 4p -> ura = 5p (face 13)
            st_md.round.n_kan_doras = 0;
            // Seat 1 (opp o=0 -> row 35):
            //   Concealed hand: 1x 2m (1 omote dora) + 3x 1s (0 dora), 0 concealed red-5s.
            //   Meld 0: Pon 2m (face 1) -> +3 omote dora.
            //   Meld 1: ChiLRed on 4p (face 12 -> 4p,5p(red),6p) -> +1 ura dora (5p), +1 red-5.
            //   Meld 2: Ankan 5m (face 4, src=0, act=kTileTypesWithRed+4) -> +1 red-5.
            // Expected totals: opp_dora = 1 + 3 = 4, opp_red = 0 + 1 + 1 = 2, opp_ura = 1 (0 under fact_a).
            st_md.players.hand[1][1] = 1;
            st_md.players.hand_with_red[1][1] = 1;
            st_md.players.hand[1][18] = 3;
            st_md.players.hand_with_red[1][18] = 3;
            st_md.players.melds[1][0] = meld_make(kActionPon, 1, 3);
            st_md.players.melds[1][1] = meld_make(kActionChiLRed, 12, 3);
            st_md.players.melds[1][2] = meld_make(kTileTypesWithRed + 4, 4, 0);
            st_md.players.meld_counts[1] = 3;
            st_md.players.is_hand_concealed[1] = false;

            int mm_b2b = 0;
            for (int fa = 0; fa < 2; ++fa) {
                V72EncodeMeta m = pool.meta();
                m.privq_factorization_a = (fa != 0);
                std::vector<u16> ref_p(static_cast<std::size_t>(kPrivTokenFloatsV72), 0U);
                std::vector<u16> tpu_ext(
                    static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
                    0U
                );
                encode_priv_tokens_v72(pool.tables(), st_md, pool.rules(), m, ref_p.data());
                encode_priv_extra_v72(
                    pool.tables(),
                    st_md,
                    tpu_ext.data(),
                    nullptr,
                    nullptr,
                    nullptr,
                    &pool.rules(),
                    m.privq_factorization_a
                );
                const int cmp_ext = std::min(kPrivExtraColsV72, kTpuPrivExtraColsV72);
                for (int r = 0; r < 39; ++r) {
                    if (std::memcmp(
                            tpu_ext.data() + static_cast<std::size_t>(r) * kTpuPrivExtraColsV72,
                            ref_p.data() + static_cast<std::size_t>(r) * kPrivTokenWidthV72 +
                                kTokenWidthV72,
                            static_cast<std::size_t>(cmp_ext) * sizeof(u16)
                        ) != 0) {
                        ++mm_b2b;
                    }
                }
                const u16 exp_red = token_wire_detail::float_to_bfloat16_bits(2.0F / 3.0F);
                const u16 exp_dora = token_wire_detail::float_to_bfloat16_bits(4.0F * 0.125F);
                const u16 exp_ura =
                    token_wire_detail::float_to_bfloat16_bits(fa != 0 ? 0.0F : (1.0F * 0.125F));
                const u16 exp_dr = token_wire_detail::float_to_bfloat16_bits(6.0F * 0.125F);
                const u16* r35_ext = tpu_ext.data() + 35U * kTpuPrivExtraColsV72;
                if (r35_ext[4] != exp_red || r35_ext[5] != exp_dora || r35_ext[6] != exp_ura ||
                    r35_ext[11] != exp_dr) {
                    ++mm_b2b;
                }
            }
            std::printf(
                "[TEST 19] B-2b opp_dora/ura/red open melds parity: mismatches=%d\n",
                mm_b2b
            );
            if (mm_b2b != 0) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 19 B-2b opp_dora/ura/red open melds check failed!\n"
                );
                return 1;
            }
        }
        return 0;
    }() == 0;
}

bool test_b2c_public_ryuuiisou_guard(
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
        // 20. B-2c strictly public Ryuuiisou guard v72_s3_full_perm_allowed (zero hidden-hand leak)
        {
            State st_g{};
            reset_state(st_g);
            st_g.current_player = 0;
            const bool base_ok = v72_s3_full_perm_allowed(st_g);

            // Stuff 12 green tiles into opponent seat 1's HIDDEN hand -> MUST NOT affect result!
            st_g.players.hand[1][19] = 4;  // 2s
            st_g.players.hand[1][20] = 4;  // 3s
            st_g.players.hand[1][32] = 4;  // Hatsu
            const bool hidden_opp_no_leak = v72_s3_full_perm_allowed(st_g);

            // 6 green tiles in HERO seat 0's hand -> MUST restrict (false)!
            st_g.players.hand[0][19] = 3;
            st_g.players.hand[0][20] = 3;
            const bool hero_blocked = !v72_s3_full_perm_allowed(st_g);
            st_g.players.hand[0][19] = 0;
            st_g.players.hand[0][20] = 0;

            // 2 green public melds (6 green tiles) on opponent seat 2 -> MUST restrict (false)!
            st_g.players.melds[2][0] = meld_make(kActionPon, 19, 3);  // Pon 2s (3 green)
            st_g.players.melds[2][1] = meld_make(kActionPon, 32, 3);  // Pon Hatsu (3 green)
            st_g.players.meld_counts[2] = 2;
            const bool opp_2meld_blocked = !v72_s3_full_perm_allowed(st_g);
            st_g.players.meld_counts[2] = 0;
            st_g.players.melds[2][0] = kEmptyMeld;
            st_g.players.melds[2][1] = kEmptyMeld;

            // 1 pure-green meld + 6 exclusively non-green river discards on opponent seat 3 -> false;
            // once seat 3 discards a green tile (2s) into their river -> true!
            st_g.players.melds[3][0] = meld_make(kActionPon, 32, 3);  // Pon Hatsu (3 green)
            st_g.players.meld_counts[3] = 1;
            for (int s = 0; s < 6; ++s) {
                st_g.players.river[3][s] =
                    river_pack_discard(s, false, false);  // 1m..6m (non-green)
            }
            st_g.players.discard_counts[3] = 6;
            const bool opp_river_tell_blocked = !v72_s3_full_perm_allowed(st_g);
            st_g.players.river[3][6] = river_pack_discard(19, false, false);  // 2s (green discard)
            st_g.players.discard_counts[3] = 7;
            const bool opp_green_disc_unblocked = v72_s3_full_perm_allowed(st_g);

            std::printf(
                "[TEST 20] B-2c public v72_s3_full_perm_allowed: base=%d no_leak=%d hero=%d "
                "opp2m=%d tell=%d unblock=%d\n",
                base_ok ? 1 : 0,
                hidden_opp_no_leak ? 1 : 0,
                hero_blocked ? 1 : 0,
                opp_2meld_blocked ? 1 : 0,
                opp_river_tell_blocked ? 1 : 0,
                opp_green_disc_unblocked ? 1 : 0
            );
            if (!base_ok || !hidden_opp_no_leak || !hero_blocked || !opp_2meld_blocked ||
                !opp_river_tell_blocked || !opp_green_disc_unblocked) {
                std::fprintf(stderr, "FAIL: TEST 20 B-2c public Ryuuiisou guard check failed!\n");
                return 1;
            }
        }
        return 0;
    }() == 0;
}

bool test_tpu_def3_workpool_reentrancy_guard(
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
        // 21. TPU-DEF-3 WorkPool::busy_ fail-fast nested & concurrent reentrancy guard
        {
            WorkPool wp_single(1);
            bool single_nested_threw = false;
            wp_single.parallel_for_dynamic(8, 8, [&](int, int) {
                single_nested_threw = expect_throws<std::logic_error>(
                    [&] {
                        wp_single.parallel_for_dynamic(4, 4, [&](int, int) {});
                    },
                    "WorkPool(1) nested reentrancy"
                );
            });

            WorkPool wp(4);
            std::atomic<int> nested_throws{0};
            wp.parallel_for_dynamic(64, 4, [&](int lo, int) {
                if (lo == 0) {
                    if (expect_throws<std::logic_error>(
                            [&] {
                                wp.parallel_for_dynamic(8, 4, [&](int, int) {});
                            },
                            "WorkPool(4) nested reentrancy"
                        )) {
                        nested_throws.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            });

            std::atomic<bool> in_outer{false};
            std::atomic<bool> release_outer{false};
            std::thread outer_thr([&] {
                wp.parallel_for_dynamic(64, 8, [&](int lo, int) {
                    if (lo == 0) {
                        in_outer.store(true, std::memory_order_release);
                        while (!release_outer.load(std::memory_order_acquire)) {
                            std::this_thread::yield();
                        }
                    }
                });
            });
            while (!in_outer.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            const bool concurrent_threw = expect_throws<std::logic_error>(
                [&] {
                    wp.parallel_for_dynamic(16, 4, [&](int, int) {});
                },
                "WorkPool(4) concurrent reentrancy"
            );
            release_outer.store(true, std::memory_order_release);
            outer_thr.join();

            // Subsequent call after outer finishes must succeed (RAII released busy_ cleanly)
            std::atomic<int> post_sum{0};
            wp.parallel_for_dynamic(32, 4, [&](int lo, int hi) {
                post_sum.fetch_add(hi - lo, std::memory_order_relaxed);
            });
            const bool post_ok = (post_sum.load() == 32);

            std::printf(
                "[TEST 21] TPU-DEF-3 WorkPool::busy_ guard: single_nested=%d multi_nested=%d "
                "concurrent=%d post_ok=%d\n",
                single_nested_threw ? 1 : 0,
                nested_throws.load(),
                concurrent_threw ? 1 : 0,
                post_ok ? 1 : 0
            );
            if (!single_nested_threw || nested_throws.load() != 1 || !concurrent_threw ||
                !post_ok) {
                std::fprintf(stderr, "FAIL: TEST 21 TPU-DEF-3 WorkPool::busy_ guard failed!\n");
                return 1;
            }
        }
        return 0;
    }() == 0;
}

}  // namespace hydra3_tpu_tests::mahcu_tpu_host
