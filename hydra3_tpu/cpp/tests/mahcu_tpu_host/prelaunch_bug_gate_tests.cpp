#include "tests/mahcu_tpu_host/host_tests.hpp"

namespace hydra3_tpu_tests::mahcu_tpu_host {

bool test_prelaunch_bug_gate_regressions(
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
        // 22. Pre-Launch Bug Gate regression suite: P0-R2B-02, P1-02, P1-03, P1-16, P1-30
        {
            auto bf16_to_f32 = [](u16 b) -> float {
                const u32 u = static_cast<u32>(b) << 16U;
                float f = 0.0F;
                std::memcpy(&f, &u, sizeof(float));
                return f;
            };

            // 22a. P0-R2B-02: peek_seat_draw_ix Kan last_deck_ix clamp + !fact_a wall_bag sum == wall_rem
            {
                i8 deck[kPhysicalTiles];
                for (int i = 0; i < kPhysicalTiles; ++i) {
                    deck[i] = static_cast<i8>(i % kTileTypes);
                }
                for (int ix = 16; ix <= 82; ++ix) {
                    deck[ix] = static_cast<i8>(kDrawnDeckSentinel);
                }
                deck[14] = 0;
                deck[15] = 1;
                deck[83] = 2;
                const u8 cnt4[4] =
                    {0U, 17U, 0U, 0U};  // primary for seat 1 (dealer=0): 83-(68+1)=14 < 16
                const int ix_live = peek_seat_draw_ix(deck, cnt4, 0, 1, 16);
                deck[83] = static_cast<i8>(kDrawnDeckSentinel);
                const int ix_exhaust = peek_seat_draw_ix(deck, cnt4, 0, 1, 16);
                if (ix_live != 83 || ix_exhaust != 15) {
                    std::fprintf(
                        stderr,
                        "FAIL: TEST 22a peek_seat_draw_ix Kan clamp got (%d, %d), expected (83, "
                        "15)\n",
                        ix_live,
                        ix_exhaust
                    );
                    return 1;
                }

                // !fact_a wall_bag under per_seat_queues=1, n_kan=4 (ld=18, nd=18 -> wall_rem=1),
                // where [14..17] were drawn prior to Kans leaving 5 undrawn tiles in [18..83].
                State sw{};
                reset_state(sw);
                sw.round.per_seat_queues = 1U;
                sw.round.last_deck_ix = 18;
                sw.round.next_deck_ix = 18;
                sw.players.n_kan[0] = 4;
                for (int ix = 14; ix <= 83; ++ix) {
                    sw.round.deck[ix] = static_cast<i8>(kDrawnDeckSentinel);
                }
                // Leave 5 undrawn slots in [18..83]; only the highest 1 (wall_rem=1) may enter wall_bag.
                sw.round.deck[18] = 0;
                sw.round.deck[20] = 1;
                sw.round.deck[25] = 2;
                sw.round.deck[30] = 3;
                sw.round.deck[80] = 4;
                V72EncodeMeta meta_no_fa = pool.meta();
                meta_no_fa.privq_factorization_a = false;
                std::vector<u16> ref_priv(static_cast<std::size_t>(kPrivTokenFloatsV72), 0U);
                std::vector<u16> tpu_ext(
                    static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
                    0U
                );
                encode_priv_tokens_v72(
                    pool.tables(),
                    sw,
                    pool.rules(),
                    meta_no_fa,
                    ref_priv.data()
                );
                encode_priv_extra_v72(
                    pool.tables(),
                    sw,
                    tpu_ext.data(),
                    nullptr,
                    nullptr,
                    nullptr,
                    &pool.rules(),
                    false
                );
                float bag_sum = 0.0F;
                for (int f = 0; f < kTileTypes; ++f) {
                    bag_sum += bf16_to_f32(
                                   tpu_ext[static_cast<std::size_t>(f * kTpuPrivExtraColsV72 + 3)]
                               ) *
                        4.0F;
                }
                bool priv_parity = true;
                for (int r = 0; r < kTpuTokenCountV72; ++r) {
                    if (std::memcmp(
                            tpu_ext.data() + static_cast<std::size_t>(r * kTpuPrivExtraColsV72),
                            ref_priv.data() +
                                static_cast<std::size_t>(r * kPrivTokenWidthV72 + kTokenWidthV72),
                            static_cast<std::size_t>(kTpuPrivExtraColsV72) * sizeof(u16)
                        ) != 0) {
                        priv_parity = false;
                        break;
                    }
                }
                if (bag_sum != 1.0F || !priv_parity) {
                    std::fprintf(
                        stderr,
                        "FAIL: TEST 22a !fact_a wall_bag sum=%.2f (expected 1.0) parity=%d\n",
                        bag_sum,
                        priv_parity ? 1 : 0
                    );
                    return 1;
                }
            }

            // 22b. P1-02: Claim-window PASSED_THIS_CYCLE (downstream Ron seat) + is_self_kan_action
            {
                auto push_act = [](State& s, int p, int act, int tg) {
                    const int stp = s.round.round_step++;
                    s.round.action_history[0][stp] = static_cast<i8>(p);
                    s.round.action_history[1][stp] = static_cast<i8>(act);
                    s.round.action_history[2][stp] = static_cast<i8>(tg);
                };
                auto push_disc_s = [&](State& s, int p, int tile37, bool tsumo, bool rii) {
                    const int slot = static_cast<int>(s.players.discard_counts[p]);
                    s.players.river[p][slot] = river_pack_discard(tile37, tsumo, rii);
                    s.players.discard_counts[p] = static_cast<i8>(slot + 1);
                    push_act(s, p, tile37, tsumo ? 1 : 0);
                };

                // Claim window: last_player=0 discards 5m(4), actor=2 (Hero), seat 1 strictly between,
                // seat 3 downstream & in Riichi (can still Ron/Double-Ron 5m!).
                State sc{};
                reset_state(sc);
                sc.current_player = 2;
                sc.round.last_player = 0;
                sc.round.target = 4;
                sc.round.kan_declared = false;
                push_act(sc, 3, kActionRiichi, -1);
                push_disc_s(sc, 3, 27, false, true);
                sc.players.riichi[3] = true;
                push_disc_s(sc, 0, 4, false, false);

                std::vector<u16> ref_p(static_cast<std::size_t>(kTokenFloatsV72), 0U);
                std::vector<u16> tpu_p(static_cast<std::size_t>(kTpuTokenFloatsV72), 0U);
                encode_actor_tokens_v72(
                    pool.tables(),
                    sc,
                    pool.rules(),
                    pool.meta(),
                    false,
                    ref_p.data()
                );
                encode_actor_tokens_v72_fast(
                    pool.tables(),
                    sc,
                    pool.rules(),
                    pool.meta(),
                    false,
                    tpu_p.data()
                );
                auto atc = [&](int r, int c) -> float {
                    return bf16_to_f32(tpu_p[static_cast<std::size_t>(r * kTpuTokenWidthV72 + c)]);
                };
                // Relative to actor=2: o=0 is seat 3 (downstream), o=1 is seat 0 (discarder), o=2 is seat 1 (between)
                const bool claim_ok = (atc(4, 96) == 0.0F) && (atc(4, 97) == 0.0F) &&
                    (atc(4, 98) == 1.0F) && (atc(4, 108) == 1.0F) &&
                    (std::memcmp(ref_p.data(), tpu_p.data(), tpu_p.size() * sizeof(u16)) == 0);
                if (!claim_ok) {
                    std::fprintf(
                        stderr,
                        "FAIL: TEST 22b claim-window PASSED_THIS_CYCLE failed (c96=%.2f c97=%.2f "
                        "c98=%.2f c108=%.2f)\n",
                        atc(4, 96),
                        atc(4, 97),
                        atc(4, 98),
                        atc(4, 108)
                    );
                    return 1;
                }

                // Self-kan action (Ankan 3m = kTileTypesWithRed + 2) must terminate BOTH:
                // (a) passed_mask immediately on the Chankan turn (before any post-kan discard), and
                // (b) pc_tsumo_streak after a post-kan tsumogiri so pre-kan tsumogiris do not leak.
                State sk_ch{};
                reset_state(sk_ch);
                sk_ch.current_player = 0;
                sk_ch.round.last_player = 1;
                sk_ch.round.target = 2;
                sk_ch.round.kan_declared = true;
                push_disc_s(
                    sk_ch,
                    2,
                    26,
                    false,
                    false
                );  // pre-kan discard by seat 2 (must NOT leak!)
                push_act(sk_ch, 1, kTileTypesWithRed + 2, -1);  // seat 1 Ankan 3m
                encode_actor_tokens_v72(
                    pool.tables(),
                    sk_ch,
                    pool.rules(),
                    pool.meta(),
                    false,
                    ref_p.data()
                );
                encode_actor_tokens_v72_fast(
                    pool.tables(),
                    sk_ch,
                    pool.rules(),
                    pool.meta(),
                    false,
                    tpu_p.data()
                );
                const bool chankan_ok = (atc(26, 96) == 0.0F) &&
                    (std::memcmp(ref_p.data(), tpu_p.data(), tpu_p.size() * sizeof(u16)) == 0);
                if (!chankan_ok) {
                    std::fprintf(
                        stderr,
                        "FAIL: TEST 22b self-kan Chankan passed_mask leaked (c96_9s=%.2f)\n",
                        atc(26, 96)
                    );
                    return 1;
                }

                State sk{};
                reset_state(sk);
                sk.current_player = 0;
                sk.players.melds[1][0] = meld_make(kActionPon, 27, 3);
                sk.players.meld_counts[1] = 1;
                push_disc_s(sk, 1, 9, true, false);  // pre-kan tsumogiri (must NOT leak!)
                push_disc_s(sk, 2, 26, false, false);
                push_act(sk, 1, kTileTypesWithRed + 2, -1);  // seat 1 Ankan 3m
                push_disc_s(sk, 1, 15, true, false);  // 1 post-kan tsumogiri
                encode_actor_tokens_v72(
                    pool.tables(),
                    sk,
                    pool.rules(),
                    pool.meta(),
                    false,
                    ref_p.data()
                );
                encode_actor_tokens_v72_fast(
                    pool.tables(),
                    sk,
                    pool.rules(),
                    pool.meta(),
                    false,
                    tpu_p.data()
                );
                const float exp_streak =
                    bf16_to_f32(token_wire_detail::float_to_bfloat16_bits(1.0F / 12.0F));
                const bool kan_ok = (atc(26, 96) == 0.0F) && (atc(35, 105) == exp_streak) &&
                    (std::memcmp(ref_p.data(), tpu_p.data(), tpu_p.size() * sizeof(u16)) == 0);
                if (!kan_ok) {
                    std::fprintf(
                        stderr,
                        "FAIL: TEST 22b self-kan streak reset failed (c96_9s=%.2f streak=%.4f "
                        "exp=%.4f)\n",
                        atc(26, 96),
                        atc(35, 105),
                        exp_streak
                    );
                    return 1;
                }
            }

            // 22c. P1-03: Honor danger scaling, 1/9/3/7 Kabe, and threatening-only Early Sotogawa
            {
                auto push_disc_k = [](State& s, int p, int tile37) {
                    const int slot = static_cast<int>(s.players.discard_counts[p]);
                    s.players.river[p][slot] = river_pack_discard(tile37, false, false);
                    s.players.discard_counts[p] = static_cast<i8>(slot + 1);
                    const int stp = s.round.round_step++;
                    s.round.action_history[0][stp] = static_cast<i8>(p);
                    s.round.action_history[1][stp] = static_cast<i8>(tile37);
                    s.round.action_history[2][stp] = 0;
                };
                State sk{};
                reset_state(sk);
                sk.current_player = 0;
                sk.players.riichi[1] =
                    true;  // threatening seat 1 (has empty river -> honors not genbutsu)
                // Place honors in Hero's hand + seat 2 river (not seat 1's river):
                // 27 (East): seen=4 -> 0.0; 28 (South): seen=3 -> 0.15; 29 (West): seen=2 -> 0.5; 30 (North): seen=1 -> 1.0
                sk.players.hand[0][27] = 4;
                sk.players.hand_with_red[0][27] = 4;
                sk.players.hand[0][28] = 3;
                sk.players.hand_with_red[0][28] = 3;
                sk.players.hand[0][29] = 2;
                sk.players.hand_with_red[0][29] = 2;
                sk.players.hand[0][30] = 1;
                sk.players.hand_with_red[0][30] = 1;
                // 1/9/3/7 Kabe:
                //   4x 3m (face 2) -> 1m (face 0) NO_CHANCE via max(seen[1], seen[2])==4!
                //   3x 7s (face 24) -> 9s (face 26) ONE_CHANCE via max(seen[25], seen[24])==3!
                //   4x 4p (face 12) alone -> 3p (face 11) STILL live 1p-2p penchan -> NO_CHANCE=0, ONE_CHANCE=0!
                sk.players.hand[0][2] = 4;
                sk.players.hand_with_red[0][2] = 4;
                for (int i = 0; i < 3; ++i) {
                    push_disc_k(sk, 2, 24);
                }
                for (int i = 0; i < 4; ++i) {
                    push_disc_k(sk, 3, 12);
                }
                // Non-threatening seat 2 early 6s (23) -> 7s/8s/9s sotogawa must stay 0.0!
                push_disc_k(sk, 2, 23);

                std::vector<u16> ref_p(static_cast<std::size_t>(kTokenFloatsV72), 0U);
                std::vector<u16> tpu_p(static_cast<std::size_t>(kTpuTokenFloatsV72), 0U);
                encode_actor_tokens_v72(
                    pool.tables(),
                    sk,
                    pool.rules(),
                    pool.meta(),
                    false,
                    ref_p.data()
                );
                encode_actor_tokens_v72_fast(
                    pool.tables(),
                    sk,
                    pool.rules(),
                    pool.meta(),
                    false,
                    tpu_p.data()
                );
                auto atk = [&](int r, int c) -> float {
                    return bf16_to_f32(tpu_p[static_cast<std::size_t>(r * kTpuTokenWidthV72 + c)]);
                };
                const float bf_015 = bf16_to_f32(token_wire_detail::float_to_bfloat16_bits(0.15F));
                const bool k1_ok = (atk(27, 108) == 0.0F) && (atk(28, 108) == bf_015) &&
                    (atk(29, 108) == 0.5F) && (atk(30, 108) == 1.0F) && (atk(0, 100) == 1.0F) &&
                    (atk(0, 101) == 0.0F) && (atk(26, 100) == 0.0F) && (atk(26, 101) == 1.0F) &&
                    (atk(11, 100) == 0.0F) && (atk(11, 101) == 0.0F) && (atk(25, 102) == 0.0F) &&
                    (std::memcmp(ref_p.data(), tpu_p.data(), tpu_p.size() * sizeof(u16)) == 0);
                if (!k1_ok) {
                    std::fprintf(stderr, "FAIL: TEST 22c P1-03 phase-1 check failed!\n");
                    return 1;
                }
                // Now block 1p-2p penchan (4x 1p in river) AND make seat 2 threatening (2 open melds):
                // 3p (11) becomes NO_CHANCE=1.0 and 8s (25) EARLY_SOTOGAWA becomes 1.0!
                for (int i = 0; i < 4; ++i) {
                    push_disc_k(sk, 3, 9);
                }
                sk.players.melds[2][0] = meld_make(kActionPon, 31, 3);
                sk.players.melds[2][1] = meld_make(kActionPon, 32, 3);
                sk.players.meld_counts[2] = 2;
                encode_actor_tokens_v72(
                    pool.tables(),
                    sk,
                    pool.rules(),
                    pool.meta(),
                    false,
                    ref_p.data()
                );
                encode_actor_tokens_v72_fast(
                    pool.tables(),
                    sk,
                    pool.rules(),
                    pool.meta(),
                    false,
                    tpu_p.data()
                );
                const bool k2_ok = (atk(11, 100) == 1.0F) && (atk(11, 101) == 0.0F) &&
                    (atk(25, 102) == 1.0F) &&
                    (std::memcmp(ref_p.data(), tpu_p.data(), tpu_p.size() * sizeof(u16)) == 0);
                if (!k2_ok) {
                    std::fprintf(stderr, "FAIL: TEST 22c P1-03 phase-2 check failed!\n");
                    return 1;
                }
            }

            // 22d. P1-30 (no_red_4p 5-tile Ankan + b1_cd1) & P1-16 (AlignedSlab shared_ptr lifetime)
            {
                i8 h37[kTileTypesWithRed] = {};
                h37[4] = 4;  // 4 black 5m, 0 red 5m (no_red_4p)
                if (!hand_can_closed_kan(h37, 4)) {
                    std::fprintf(
                        stderr,
                        "FAIL: TEST 22d no_red_4p hand_can_closed_kan(5m) false!\n"
                    );
                    return 1;
                }
                hand_closed_kan(h37, 4);
                if (h37[4] != 0 || h37[34] != 0) {
                    std::fprintf(
                        stderr,
                        "FAIL: TEST 22d no_red_4p hand_closed_kan corrupted counts (%d, %d)\n",
                        static_cast<int>(h37[4]),
                        static_cast<int>(h37[34])
                    );
                    return 1;
                }

                State snr{};
                reset_state(snr);
                RuleConfig nr_rules = pool.rules();
                nr_rules.use_red_fives = false;
                std::vector<u16> nr_ext(
                    static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
                    0U
                );
                std::vector<u8> b1_cd1(4U * 37U, 0xFFU);
                encode_priv_extra_v72(
                    pool.tables(),
                    snr,
                    nr_ext.data(),
                    b1_cd1.data(),
                    nullptr,
                    nullptr,
                    &nr_rules,
                    true
                );
                bool nr_ok = (b1_cd1[3 * 37 + 4] == 4U) && (b1_cd1[3 * 37 + 13] == 4U) &&
                    (b1_cd1[3 * 37 + 22] == 4U);
                for (int z = 0; z < 4; ++z) {
                    for (int r = 34; r < 37; ++r) {
                        if (b1_cd1[static_cast<std::size_t>(z * 37 + r)] != 0U) {
                            nr_ok = false;
                        }
                    }
                }
                if (!nr_ok) {
                    std::fprintf(stderr, "FAIL: TEST 22d no_red_4p b1_cd1 hallucinated red-5s!\n");
                    return 1;
                }

                AlignedSlab<u32> slab(16U);
                slab.ptr[0] = 0xDEADBEEFU;
                std::shared_ptr<void> hold = slab.owner;
                const u32* old_ptr = slab.ptr;
                slab.allocate(2048U);  // force reallocation
                slab.reset();
                if (!hold || hold.use_count() != 1L || *old_ptr != 0xDEADBEEFU) {
                    std::fprintf(
                        stderr,
                        "FAIL: TEST 22d AlignedSlab shared_ptr lifetime failed!\n"
                    );
                    return 1;
                }
            }

            std::printf(
                "[TEST 22] Pre-Launch Bug Gate OK: P0-R2B-02 + P1-02 + P1-03 + P1-16 + P1-30!\n"
            );
        }
        return 0;
    }() == 0;
}

}  // namespace hydra3_tpu_tests::mahcu_tpu_host
