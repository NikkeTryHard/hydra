#include "tests/mahcu_tpu_host/host_tests.hpp"

namespace hydra3_tpu_tests::mahcu_tpu_host {

bool test_wire_expansion_score_ladder_and_features(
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
        // 11. [39, 128] Public & [39, 144] Privileged Wire Expansion: ScoreLadder, PASSED_THIS_CYCLE,
        //     Kabe/Sotogawa/Suji-Danger, pad128 full 128-col mirror, and Fact-A safety of extra 8..15
        {
            auto bf16_to_f32 = [](u16 b) -> float {
                const u32 u = static_cast<u32>(b) << 16U;
                float f = 0.0F;
                std::memcpy(&f, &u, sizeof(float));
                return f;
            };

            // 11a. ScoreLadder exact grades (direct ron, other ron, tsumo, passed_by_ron, passed_by_tsumo)
            RoundState rd{};
            rd.dealer = 1;  // seat 1 is dealer
            rd.kyotaku = 1;  // +1000
            rd.honba = 1;  // +300 ron / +400 tsumo swing
            for (int p = 0; p < 4; ++p) {
                rd.init_wind[p] = static_cast<i8>(p);
            }
            rd.score[0] = 200;  // 20000 (non-dealer, init_wind=0)
            rd.score[1] = 280;  // 28000 (dealer, init_wind=1): gap_ho = 8000 (tb=0 since 0<1)
            rd.score[2] =
                200;  // 20000 (tied with hero, init_wind=2): hero ahead by tie-break -> grade 0!
            rd.score[3] = 950;  // 95000 (non-dealer): huge gap -> other_ron > 64000 -> grade 13!

            const auto g01 =
                v72_detail::compute_score_ladder(rd.score, rd.init_wind, 1, 1, 1, 0, 1);
            // gap_ho = 8000.
            // BY_DIRECT_RON: req = (8000 - 1000 - 600 + 1)/2 = 3200 -> grade 3 (non-dealer tbl[3]=3200)
            // BY_OTHER_RON:  req = 8000 - 1000 - 300 = 6700 -> grade 7 (non-dealer tbl[7]=8000)
            // BY_TSUMO (non-dealer vs dealer): 2*ceil100(2B) + 2*ceil100(B) + 1400 >= 8000 -> g=5
            // PASSED_BY_RON / PASSED_BY_TSUMO: seat 1 already ahead of seat 0 -> 0, 0
            if (g01.by_direct_ron != 3 || g01.by_other_ron != 7 || g01.by_tsumo != 5 ||
                g01.passed_by_ron != 0 || g01.passed_by_tsumo != 0) {
                std::fprintf(
                    stderr,
                    "FAIL: ScoreLadder g01 mismatch: got (%d,%d,%d,%d,%d), expected (3,7,5,0,0)\n",
                    g01.by_direct_ron,
                    g01.by_other_ron,
                    g01.by_tsumo,
                    g01.passed_by_ron,
                    g01.passed_by_tsumo
                );
                return 1;
            }
            const auto g02 =
                v72_detail::compute_score_ladder(rd.score, rd.init_wind, 1, 1, 1, 0, 2);
            // Hero ahead of seat 2 via init_wind tie-break (0 < 2): g02[0..2] == 0;
            // seat 2 gap_oh=100 > 0, kyotaku=1000 >= gap -> MUST return grade 1 (any minimum Ron/Tsumo),
            // never grade 0 ("already ahead")!
            if (g02.by_direct_ron != 0 || g02.by_other_ron != 0 || g02.by_tsumo != 0 ||
                g02.passed_by_ron != 1 || g02.passed_by_tsumo != 1) {
                std::fprintf(
                    stderr,
                    "FAIL: ScoreLadder tie-break g02 mismatch: got (%d,%d,%d,%d,%d), expected "
                    "(0,0,0,1,1)\n",
                    g02.by_direct_ron,
                    g02.by_other_ron,
                    g02.by_tsumo,
                    g02.passed_by_ron,
                    g02.passed_by_tsumo
                );
                return 1;
            }
            // Trailing with kyotaku/honba >= gap_ho MUST return grade 1 (never 0) for direct & other Ron!
            const auto g20 =
                v72_detail::compute_score_ladder(rd.score, rd.init_wind, 1, 1, 1, 2, 0);
            if (g20.by_direct_ron != 1 || g20.by_other_ron != 1 || g20.by_tsumo != 1 ||
                g20.passed_by_ron != 0 || g20.passed_by_tsumo != 0) {
                std::fprintf(
                    stderr,
                    "FAIL: ScoreLadder trailing-with-kyotaku g20 mismatch: got (%d,%d,%d,%d,%d), "
                    "expected (1,1,1,0,0)\n",
                    g20.by_direct_ron,
                    g20.by_other_ron,
                    g20.by_tsumo,
                    g20.passed_by_ron,
                    g20.passed_by_tsumo
                );
                return 1;
            }
            // passed_by_ron MUST compute side-Ron (not direct-Ron): Hero=0 (30,000) ahead of non-dealer
            // Opp=2 (22,000), dealer=1, kyotaku=0, honba=0 -> gap_oh=8100 -> side-Ron req=8100 -> grade 8
            // (12000 haneman; old direct-Ron bug returned grade 5 for req=4050!).
            const i32 sc_side[4] = {300, 250, 220, 230};
            const auto g_side =
                v72_detail::compute_score_ladder(sc_side, rd.init_wind, 1, 0, 0, 0, 2);
            if (g_side.by_direct_ron != 0 || g_side.by_other_ron != 0 || g_side.by_tsumo != 0 ||
                g_side.passed_by_ron != 8) {
                std::fprintf(
                    stderr,
                    "FAIL: ScoreLadder side-Ron passed_by_ron mismatch: got (%d,%d,%d,%d), "
                    "expected "
                    "(0,0,0,8)\n",
                    g_side.by_direct_ron,
                    g_side.by_other_ron,
                    g_side.by_tsumo,
                    g_side.passed_by_ron
                );
                return 1;
            }
            const auto g03 =
                v72_detail::compute_score_ladder(rd.score, rd.init_wind, 1, 1, 1, 0, 3);
            // gap_ho = 75000 -> BY_OTHER_RON req = 73700 > 64000 -> grade 13!
            if (g03.by_other_ron != 13) {
                std::fprintf(
                    stderr,
                    "FAIL: ScoreLadder unreachable g03.by_other_ron=%d (expected 13)\n",
                    g03.by_other_ron
                );
                return 1;
            }

            // 11b. PASSED_THIS_CYCLE + Kabe + Early Sotogawa + Dora Proximity + Suji Danger synthetic check
            State st{};
            reset_state(st);
            st.current_player = 0;
            st.round.round = 7;  // South-4 (All-Last)
            st.round.round_limit = 7;
            st.round.dealer = 0;
            st.round.dora_indicators[0] = 3;  // 4m indicator -> 5m (face 4) is dora!
            st.round.score[0] = 240;
            st.round.score[1] = 260;
            st.round.score[2] = 250;
            st.round.score[3] = 250;
            // Build rivers & action_history:
            // Step 0: seat 1 discards 4m (face 3) -> early sotogawa marks 1m,2m,3m!
            // Step 1: seat 2 discards 9p (face 17)
            // Step 2: seat 3 discards 6s (face 23) -> early sotogawa marks 7s,8s,9s!
            // Step 3: seat 0 discards 2p (face 10)
            // Step 4: seat 1 discards 8m (face 7) (seat 1 stops here -> seat 1 passed ONLY nothing after step 4? No, step 5 is after!)
            // Step 5: seat 2 discards 7p (face 15) (passed by seat 1 & seat 3, NOT seat 2!)
            // Step 6: seat 3 discards 3s (face 20) (passed by seat 1 & seat 2, NOT seat 3!)
            // Add 4 copies of 2m (face 1) to public rivers so 1m (face 0) has NO_CHANCE_OUTER_KABE=1.0!
            auto push_disc = [&](int p, int tile37, bool tsumo, bool rii) {
                const int slot = static_cast<int>(st.players.discard_counts[p]);
                st.players.river[p][slot] = river_pack_discard(tile37, tsumo, rii);
                st.players.discard_counts[p] = static_cast<i8>(slot + 1);
                const int stp = st.round.round_step++;
                st.round.action_history[0][stp] = static_cast<i8>(p);
                st.round.action_history[1][stp] = static_cast<i8>(tile37);
                st.round.action_history[2][stp] = static_cast<i8>(tsumo ? 1 : 0);
            };
            push_disc(0, 1, false, false);  // 2m #1
            push_disc(1, 1, false, false);  // 2m #2
            push_disc(2, 1, false, false);  // 2m #3
            push_disc(3, 1, false, false);  // 2m #4 -> pub_cnt[1] == 4!
            push_disc(1, 3, false, false);  // seat 1 early 4m -> sotogawa 1m,2m,3m
            push_disc(2, 17, false, false);  // seat 2 9p
            push_disc(3, 23, false, false);  // seat 3 early 6s -> sotogawa 7s,8s,9s
            push_disc(0, 10, false, false);  // hero 2p
            push_disc(1, 7, false, true);  // seat 1 riichi decl 8m (tedashi!)
            st.players.riichi[1] = true;
            push_disc(
                2,
                15,
                true,
                false
            );  // seat 2 7p -> passed_this_cycle for opp0(seat1) & opp2(seat3)
            push_disc(
                3,
                20,
                false,
                false
            );  // seat 3 3s -> passed_this_cycle for opp0(seat1) & opp1(seat2)

            std::vector<u16> tok112(static_cast<std::size_t>(kTpuTokenFloatsV72), 0U);
            encode_actor_tokens_v72_fast(
                pool.tables(),
                st,
                pool.rules(),
                pool.meta(),
                false,
                tok112.data()
            );
            auto at112 = [&](int r, int c) -> float {
                return bf16_to_f32(tok112[static_cast<std::size_t>(r * kTpuTokenWidthV72 + c)]);
            };
            // PASSED_THIS_CYCLE:
            // opp0 (seat 1, col 96): 7p(15)=1, 3s(20)=1, 8m(7)=0 (own discard), 2p(10)=0 (before seat 1's discard)
            // opp1 (seat 2, col 97): 3s(20)=1, 7p(15)=0 (own discard)
            // opp2 (seat 3, col 98): 3s(20)=0 (own discard), 7p(15)=0 (before seat 3's discard)
            if (at112(15, 96) != 1.0F || at112(20, 96) != 1.0F || at112(7, 96) != 0.0F ||
                at112(10, 96) != 0.0F || at112(20, 97) != 1.0F || at112(15, 97) != 0.0F ||
                at112(20, 98) != 0.0F || at112(15, 98) != 0.0F) {
                std::fprintf(stderr, "FAIL: PASSED_THIS_CYCLE mismatch!\n");
                return 1;
            }
            // NO_CHANCE_OUTER_KABE on 1m (face 0, neighbor 2m has pub_cnt=4)
            if (at112(0, 100) != 1.0F || at112(0, 101) != 0.0F) {
                std::fprintf(stderr, "FAIL: NO_CHANCE_OUTER_KABE on 1m failed!\n");
                return 1;
            }
            // EARLY_SOTOGAWA (restricted to threatening opponents: riichi || open_mc >= 2):
            // seat 1 is in Riichi (early 4m -> 1m(0)=1, 3m(2)=1, 4m(3)=0);
            // seat 3 is non-threatening (early 6s -> 8s(25)=0, 6s(23)=0).
            if (at112(0, 102) != 1.0F || at112(2, 102) != 1.0F || at112(3, 102) != 0.0F ||
                at112(25, 102) != 0.0F || at112(23, 102) != 0.0F) {
                std::fprintf(stderr, "FAIL: EARLY_SOTOGAWA mismatch!\n");
                return 1;
            }
            // TILE_DORA_PROXIMITY: 5m(4)=1.0, 4m(3)=0.5, 6m(5)=0.5, 1m(0)=0.0
            if (at112(4, 107) != 1.0F || at112(3, 107) != 0.5F || at112(5, 107) != 0.5F ||
                at112(0, 107) != 0.0F) {
                std::fprintf(stderr, "FAIL: TILE_DORA_PROXIMITY mismatch!\n");
                return 1;
            }
            // OPP_SUJI_DANGER_MAX (seat 1 is riichi with 8m(7) & 4m(3) & 2m(1) in river):
            //   8m(7) -> genbutsu -> 0.0; 7p(15) -> passed_this_cycle -> 0.0;
            //   1m(0) -> suji of 4m(3) -> 0.25; 5m(4) -> half-suji of 2m(1) & 8m(7) -> BOTH safe -> 0.25;
            //   6m(5) -> neither 3m nor 9m safe -> live 1.0!
            if (at112(7, 108) != 0.0F || at112(15, 108) != 0.0F || at112(0, 108) != 0.25F ||
                at112(4, 108) != 0.25F || at112(5, 108) != 1.0F) {
                std::fprintf(stderr, "FAIL: OPP_SUJI_DANGER_MAX mismatch!\n");
                return 1;
            }
            // Opp0 (seat 1, row 35) riichi decl is tedashi -> col 102 == +1.0F; west_extension_possible (row 38, col 97) == 1.0F
            if (at112(35, 102) != 1.0F || at112(38, 97) != 1.0F || at112(38, 107) != 1.0F ||
                at112(38, 108) != 1.0F) {
                std::fprintf(stderr, "FAIL: Seat/Match extended cols mismatch!\n");
                return 1;
            }

            // 11c. Verify tok_pub_pad128 matches tok_pub across ALL 128 cols + reserved cols==0 & Fact-A invariance
            static_assert(kTpuTokenWidthV72 == 128, "TEST 11c expects 128-wide public wire");
            const auto& bf0 = pool.buffers(0);
            for (int g = 0; g < 16; ++g) {
                const u16* tp = bf0.tok_pub.ptr +
                    static_cast<std::size_t>(g) * static_cast<std::size_t>(kTpuTokenFloatsV72);
                const u16* t128 = bf0.tok_pub_pad128.ptr + static_cast<std::size_t>(g) * 39U * 128U;
                if (std::memcmp(t128, tp, 39U * 128U * sizeof(u16)) != 0) {
                    std::fprintf(stderr, "FAIL: tok_pub_pad128[:, :128] mismatch vs tok_pub!\n");
                    return 1;
                }
                for (int r = 0; r < 39; ++r) {
                    const int zero_c0 = (r < 34) ? 126 : ((r == 34) ? 128 : ((r < 38) ? 115 : 126));
                    for (int c = zero_c0; c < 128; ++c) {
                        if (t128
                                [static_cast<std::size_t>(r) * 128U +
                                 static_cast<std::size_t>(c)] != 0U) {
                            std::fprintf(
                                stderr,
                                "FAIL: tok_pub_pad128 reserved row=%d col=%d non-zero!\n",
                                r,
                                c
                            );
                            return 1;
                        }
                    }
                }
            }
            // Fact-A invariance test: changing face-down ura_dora_indicators must leave ALL 16 priv_extra cols bit-exact!
            State s_fa1 = pool.state(0, 0);
            State s_fa2 = s_fa1;
            for (int d = 0; d < kMaxDoraIndicators; ++d) {
                s_fa2.round.ura_dora_indicators[d] = static_cast<i8>((d * 7 + 5) % 34);
            }
            std::vector<u16> pe1(
                static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
                0U
            );
            std::vector<u16> pe2(
                static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
                0U
            );
            encode_priv_extra_v72(
                pool.tables(),
                s_fa1,
                pe1.data(),
                nullptr,
                nullptr,
                nullptr,
                &pool.rules(),
                true
            );
            encode_priv_extra_v72(
                pool.tables(),
                s_fa2,
                pe2.data(),
                nullptr,
                nullptr,
                nullptr,
                &pool.rules(),
                true
            );
            if (std::memcmp(pe1.data(), pe2.data(), pe1.size() * sizeof(u16)) != 0) {
                std::fprintf(
                    stderr,
                    "FAIL: Fact-A priv_extra[0..15] leaked face-down ura_dora_indicators!\n"
                );
                return 1;
            }
            std::printf(
                "[TEST 11] [39,128]/[39,144] Wire OK: ScoreLadder + PASSED_THIS_CYCLE + "
                "Kabe/Sotogawa/Suji + pad128==tok_pub (128 cols) + Fact-A 16-col invariance!\n"
            );
        }
        return 0;
    }() == 0;
}

bool test_tpu4_clone_crn_pairs_stale_reset_guards(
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
        // 12. TPU-4 regression: clone_crn_pairs clears stale termination/done flags and enforces alias/bounds guards
        {
            auto& bf2 = pool.buffers(2);
            // Freeze all cohort 2 lanes first, then seed stale term_done/kyoku_done flags.
            pool.clone_crn_pairs(0, 2, nullptr, 0, 1ULL);
            if (bf2.is_terminated.ptr[0] != 1U || bf2.is_terminated.ptr[1] != 1U) {
                std::fprintf(stderr, "FAIL: expected terminated cohort 2 lanes before TEST 12!\n");
                return 1;
            }
            for (int g = 0; g < 12; ++g) {
                bf2.term_done.ptr[g] = 1U;
                bf2.kyoku_done.ptr[g] = 1U;
            }
            std::vector<i32> t4_src = {0, 1, 2, 3};
            pool.clone_crn_pairs(0, 2, t4_src.data(), 4, 0x11223344ULL);
            for (int d = 0; d < 8; ++d) {
                if (pool.state(2, d).terminated || bf2.is_terminated.ptr[d] != 0U ||
                    bf2.term_done.ptr[d] != 0U || bf2.kyoku_done.ptr[d] != 0U ||
                    bf2.legal_counts.ptr[d] <= 0) {
                    std::fprintf(
                        stderr,
                        "FAIL: TPU-4 cloned lane %d has stale flags (state_term=%d is_term=%u "
                        "term_done=%u kyoku_done=%u lc=%d)\n",
                        d,
                        pool.state(2, d).terminated ? 1 : 0,
                        static_cast<unsigned>(bf2.is_terminated.ptr[d]),
                        static_cast<unsigned>(bf2.term_done.ptr[d]),
                        static_cast<unsigned>(bf2.kyoku_done.ptr[d]),
                        bf2.legal_counts.ptr[d]
                    );
                    return 1;
                }
            }
            for (int g = 8; g < B; ++g) {
                if (!pool.state(2, g).terminated || bf2.is_terminated.ptr[g] != 1U ||
                    bf2.term_done.ptr[g] != 0U || bf2.kyoku_done.ptr[g] != 0U ||
                    bf2.legal_counts.ptr[g] != 0) {
                    std::fprintf(stderr, "FAIL: TPU-4 unused lane %d not cleanly frozen!\n", g);
                    return 1;
                }
            }
            std::vector<i32> t4_acts(B, 0);
            for (int d = 0; d < 8; ++d) {
                t4_acts[d] = static_cast<i32>(bf2.cand_action_id.ptr[bf2.cand_offsets.ptr[d]]);
            }
            const int tc_after_step = pool.step_and_encode(2, t4_acts.data(), false, false);
            if (tc_after_step <= 0) {
                std::fprintf(
                    stderr,
                    "FAIL: TPU-4 cloned live lanes did not produce legal actions after step!\n"
                );
                return 1;
            }

            const i32 bad_neg[1] = {-1};
            const i32 bad_hi[1] = {B};
            bool bounds_ok = true;
            bounds_ok &= expect_throws<std::invalid_argument>(
                [&] {
                    pool.clone_crn_pairs(0, 0, t4_src.data(), 1, 1ULL);
                },
                "clone_crn_pairs src==dst"
            );
            bounds_ok &= expect_throws<std::out_of_range>(
                [&] {
                    pool.clone_crn_pairs(-1, 2, t4_src.data(), 1, 1ULL);
                },
                "clone_crn_pairs src<0"
            );
            bounds_ok &= expect_throws<std::out_of_range>(
                [&] {
                    pool.clone_crn_pairs(0, 3, t4_src.data(), 1, 1ULL);
                },
                "clone_crn_pairs dst>=C"
            );
            bounds_ok &= expect_throws<std::invalid_argument>(
                [&] {
                    pool.clone_crn_pairs(0, 2, t4_src.data(), -1, 1ULL);
                },
                "clone_crn_pairs num_pairs<0"
            );
            bounds_ok &= expect_throws<std::invalid_argument>(
                [&] {
                    pool.clone_crn_pairs(0, 2, t4_src.data(), B / 2 + 1, 1ULL);
                },
                "clone_crn_pairs 2*num_pairs>B"
            );
            bounds_ok &= expect_throws<std::invalid_argument>(
                [&] {
                    pool.clone_crn_pairs(0, 2, nullptr, 1, 1ULL);
                },
                "clone_crn_pairs null src_indices"
            );
            bounds_ok &= expect_throws<std::out_of_range>(
                [&] {
                    pool.clone_crn_pairs(0, 2, bad_neg, 1, 1ULL);
                },
                "clone_crn_pairs sg<0"
            );
            bounds_ok &= expect_throws<std::out_of_range>(
                [&] {
                    pool.clone_crn_pairs(0, 2, bad_hi, 1, 1ULL);
                },
                "clone_crn_pairs sg>=B"
            );
            bounds_ok &= expect_throws<std::out_of_range>(
                [&] {
                    pool.save_fork_snaps(-1, t4_src.data(), 0, 1);
                },
                "save_fork_snaps cohort<0"
            );
            bounds_ok &= expect_throws<std::invalid_argument>(
                [&] {
                    pool.save_fork_snaps(0, t4_src.data(), -1, 1);
                },
                "save_fork_snaps dst_offset<0"
            );
            bounds_ok &= expect_throws<std::invalid_argument>(
                [&] {
                    pool.save_fork_snaps(0, t4_src.data(), 0, -1);
                },
                "save_fork_snaps count<0"
            );
            bounds_ok &= expect_throws<std::invalid_argument>(
                [&] {
                    pool.save_fork_snaps(0, nullptr, 0, 1);
                },
                "save_fork_snaps null src_indices"
            );
            bounds_ok &= expect_throws<std::out_of_range>(
                [&] {
                    pool.save_fork_snaps(0, bad_neg, 0, 1);
                },
                "save_fork_snaps sg<0"
            );
            bounds_ok &= expect_throws<std::out_of_range>(
                [&] {
                    pool.save_fork_snaps(0, bad_hi, 0, 1);
                },
                "save_fork_snaps sg>=B"
            );
            bounds_ok &= expect_throws<std::invalid_argument>(
                [&] {
                    MahCuTpuPool bad_b(tables_dir, 0, 2, 1, 1ULL, 0, 16);
                },
                "ctor batch<=0"
            );
            bounds_ok &= expect_throws<std::invalid_argument>(
                [&] {
                    MahCuTpuPool bad_c(tables_dir, 8, 0, 1, 1ULL, 0, 16);
                },
                "ctor num_cohorts<=0"
            );
            bounds_ok &= expect_throws<std::invalid_argument>(
                [&] {
                    MahCuTpuPool bad_tc(tables_dir, 8, 2, 1, 1ULL, 0, 0);
                },
                "ctor tc_mult<=0"
            );
            if (!bounds_ok) {
                return 1;
            }
            std::printf("[TEST 12] TPU-4 clone_crn_pairs reset & alias/bounds guards OK\n");
        }
        return 0;
    }() == 0;
}

}  // namespace hydra3_tpu_tests::mahcu_tpu_host
