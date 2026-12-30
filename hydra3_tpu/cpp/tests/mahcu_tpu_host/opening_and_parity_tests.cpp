#include "tests/mahcu_tpu_host/host_tests.hpp"

namespace hydra3_tpu_tests::mahcu_tpu_host {

bool test_opening_hand_shared_tiles(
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
        // 1. Adjacent-game opening hand independence check (Commit A)
        double shared_sum = 0.0;
        for (int g = 0; g + 1 < B; ++g) {
            const auto& s0 = pool.state(0, g);
            const auto& s1 = pool.state(0, g + 1);
            int sh = 0;
            for (int f = 0; f < kTileTypes; ++f) {
                sh += std::min(
                    static_cast<int>(s0.players.hand[0][f]),
                    static_cast<int>(s1.players.hand[0][f])
                );
            }
            shared_sum += static_cast<double>(sh);
        }
        const double mean_shared = shared_sum / static_cast<double>(B - 1);
        std::printf(
            "[TEST 1] Adjacent opening-hand shared tiles: %.3f (expect ~3.87)\n",
            mean_shared
        );
        if (mean_shared < 3.0 || mean_shared > 5.0) {
            std::fprintf(stderr, "FAIL: Correlated opening hands detected!\n");
            return 1;
        }
        return 0;
    }() == 0;
}

bool test_wire_bit_parity_v72(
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
        // 2. Bit-exact parity vs reference token_wire_v72 across 64 mixed steps
        std::vector<i32> acts(B, 0);
        int total_mismatches = 0;
        int total_overflows = 0;
        int max_tc_seen = 0;

        const auto t0 = std::chrono::steady_clock::now();
        for (int step = 0; step < 64; ++step) {
            const int c = step & 1;
            const auto& bf = pool.buffers(c);
            if (bf.actual_tc > max_tc_seen) {
                max_tc_seen = bf.actual_tc;
            }
            total_overflows += bf.overflow_count;

            // Spot-check bit-exact wire parity on 8 games per tick (512 mixed states)
            for (int g = 0; g < 8; ++g) {
                const State& s = pool.state(c, g);
                encode_actor_tokens_v72(
                    pool.tables(),
                    s,
                    pool.rules(),
                    pool.meta(),
                    false,
                    ref_pub.data()
                );
                // Normalize ref_pub's meld has_red slot to meld_contains_red(mw) (P0 fix in mahcu_tpu_wire.hpp:972)
                // so parity passes both before and after mahcu/include/mahcu/token_wire_v72.hpp lands the sibling fix.
                const int actor = static_cast<int>(s.current_player);
                for (int rel = 0; rel < kPlayers; ++rel) {
                    const int p = (actor + rel) % kPlayers;
                    const int mc = static_cast<int>(s.players.meld_counts[p]);
                    const int row = kTileTypes + rel;
                    for (int m = 0; m < kMaxMelds; ++m) {
                        if (m >= mc || meld_is_empty(s.players.melds[p][m])) {
                            continue;
                        }
                        const u16 mw = s.players.melds[p][m];
                        ref_pub[static_cast<std::size_t>(row * kTokenWidthV72 + 65 + m * 6 + 3)] =
                            meld_contains_red(mw) ? static_cast<u16>(0x3F80U)
                                                  : static_cast<u16>(0x0000U);
                    }
                }
                encode_priv_tokens_v72(
                    pool.tables(),
                    s,
                    pool.rules(),
                    pool.meta(),
                    ref_priv.data()
                );
                const u16* got_pub = bf.tok_pub.ptr +
                    static_cast<std::size_t>(g) * static_cast<std::size_t>(kTpuTokenFloatsV72);
                const u16* got_ext = bf.priv_extra.ptr +
                    static_cast<std::size_t>(g) *
                        static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72);
                const int cmp_pub_cols = std::min(kTokenWidthV72, kTpuTokenWidthV72);
                const int cmp_ext_cols = std::min(kPrivExtraColsV72, kTpuPrivExtraColsV72);
                for (int r = 0; r < 39; ++r) {
                    if (std::memcmp(
                            got_pub + static_cast<std::size_t>(r) * kTpuTokenWidthV72,
                            ref_pub.data() + static_cast<std::size_t>(r) * kTokenWidthV72,
                            static_cast<std::size_t>(cmp_pub_cols) * sizeof(u16)
                        ) != 0) {
                        ++total_mismatches;
                        break;
                    }
                }
                for (int r = 0; r < 39; ++r) {
                    if (std::memcmp(
                            got_ext + static_cast<std::size_t>(r) * kTpuPrivExtraColsV72,
                            ref_priv.data() + static_cast<std::size_t>(r) * kPrivTokenWidthV72 +
                                kTokenWidthV72,
                            static_cast<std::size_t>(cmp_ext_cols) * sizeof(u16)
                        ) != 0) {
                        ++total_mismatches;
                        break;
                    }
                }
            }

            // Pick first legal action (prefer Tsumo/Ron if available via last compact candidate)
            for (int g = 0; g < B; ++g) {
                const int off = bf.cand_offsets.ptr[g];
                const int lc = bf.legal_counts.ptr[g];
                acts[g] = (lc > 0) ? static_cast<i32>(bf.cand_action_id.ptr[off + (step % lc)]) : 0;
            }
            pool.step_and_encode(c, acts.data(), true, true);
        }
        const double dt =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf(
            "[TEST 2] Parity mismatches=%d | overflows=%d | max_TC=%d/%d (%.2f*B) | 64x512 in "
            "%.3fs "
            "(%.0f dec/s w/ ref checks)\n",
            total_mismatches,
            total_overflows,
            max_tc_seen,
            B * 16,
            static_cast<double>(max_tc_seen) / static_cast<double>(B),
            dt,
            (64.0 * B) / dt
        );
        if (total_mismatches != 0 || total_overflows != 0) {
            std::fprintf(stderr, "FAIL: parity or overflow failure!\n");
            return 1;
        }
        return 0;
    }() == 0;
}

bool test_crn_fork_wall_pairing(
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
        // 3. Cross-kyoku CRN fork wall pairing (Commit E P0.1)
        std::vector<i32> fork_src(32);
        for (int p = 0; p < 32; ++p) {
            fork_src[p] = p;
        }
        pool.clone_crn_pairs(0, 2, fork_src.data(), 32, 0xCAFEBABE1234ULL);
        int kyoku_transitions = 0;
        int crn_divergences = 0;
        for (int step = 0; step < 300; ++step) {
            const auto& bf2 = pool.buffers(2);
            std::vector<i32> facts(B, 0);
            for (int p = 0; p < 32; ++p) {
                const int d0 = 2 * p;
                const int d1 = 2 * p + 1;
                const int o0 = bf2.cand_offsets.ptr[d0];
                const int lc0 = bf2.legal_counts.ptr[d0];
                const i32 a = (lc0 > 0) ? static_cast<i32>(bf2.cand_action_id.ptr[o0]) : 0;
                facts[d0] = a;
                facts[d1] = a;
            }
            pool.step_and_encode(2, facts.data(), false, false);
            for (int p = 0; p < 32; ++p) {
                const int d0 = 2 * p;
                const int d1 = 2 * p + 1;
                if (bf2.kyoku_done.ptr[d0] != 0U) {
                    ++kyoku_transitions;
                }
                const auto& s0 = pool.state(2, d0);
                const auto& s1 = pool.state(2, d1);
                if (std::memcmp(s0.round.deck, s1.round.deck, sizeof(s0.round.deck)) != 0 ||
                    std::memcmp(s0.players.hand, s1.players.hand, sizeof(s0.players.hand)) != 0) {
                    ++crn_divergences;
                }
            }
        }
        std::printf(
            "[TEST 3] Cross-kyoku CRN fork transitions=%d | wall/hand divergences=%d\n",
            kyoku_transitions,
            crn_divergences
        );
        if (kyoku_transitions == 0 || crn_divergences != 0) {
            std::fprintf(stderr, "FAIL: CRN cross-kyoku pairing failed!\n");
            return 1;
        }
        return 0;
    }() == 0;
}

bool test_multi_wave_fork_snap_freeze(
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
        // 4. Multi-wave save_fork_snaps + materialize_crn_forks + reset_eval_quads + auto_reset=false freeze
        std::vector<i32> wave_a(16), wave_b(16);
        for (int i = 0; i < 16; ++i) {
            wave_a[i] = i;
            wave_b[i] = 100 + i;
        }
        pool.save_fork_snaps(0, wave_a.data(), 0, 16);
        pool.save_fork_snaps(1, wave_b.data(), 16, 16);
        pool.materialize_crn_forks(2, 32, 0xDEADBEEF42ULL, true);
        for (int p = 0; p < 32; ++p) {
            const auto& s0 = pool.state(2, 2 * p);
            const auto& s1 = pool.state(2, 2 * p + 1);
            if (std::memcmp(s0.round.deck, s1.round.deck, sizeof(s0.round.deck)) != 0) {
                std::fprintf(stderr, "FAIL: materialize_crn_forks pair %d diverged!\n", p);
                return 1;
            }
        }
        // Verify reset_eval_quads shares exact deck across 4 games in each quad + freezes terminated lanes
        pool.reset_eval_quads(2, 81000ULL, 0ULL, false);
        for (int q = 0; q < B / 4; ++q) {
            const auto& sq0 = pool.state(2, 4 * q);
            for (int k = 1; k < 4; ++k) {
                const auto& sqk = pool.state(2, 4 * q + k);
                if (std::memcmp(sq0.round.deck, sqk.round.deck, sizeof(sq0.round.deck)) != 0) {
                    std::fprintf(stderr, "FAIL: eval quad %d seat %d deck mismatch!\n", q, k);
                    return 1;
                }
            }
        }
        int term_seen = 0;
        int style_seen = 0;
        for (int step = 0; step < 2500; ++step) {
            const auto& bf2 = pool.buffers(2);
            std::vector<i32> eacts(B, 0);
            int alive = 0;
            for (int g = 0; g < B; ++g) {
                if (bf2.is_terminated.ptr[g] == 0U && bf2.legal_counts.ptr[g] > 0) {
                    eacts[g] = static_cast<i32>(bf2.cand_action_id.ptr[bf2.cand_offsets.ptr[g]]);
                    ++alive;
                }
            }
            if (alive == 0) {
                break;
            }
            pool.step_and_encode(2, eacts.data(), false, false);
            for (int g = 0; g < B; ++g) {
                term_seen += static_cast<int>(bf2.term_done.ptr[g]);
                style_seen += static_cast<int>(bf2.step_call_opp.ptr[g]) +
                    static_cast<int>(bf2.step_win_legal.ptr[g]);
            }
        }
        std::printf(
            "[TEST 4] Multi-wave CRN forks + eval quads OK | term_seen=%d/%d | style_opps=%d\n",
            term_seen,
            B,
            style_seen
        );
        if (term_seen != B || style_seen == 0) {
            std::fprintf(stderr, "FAIL: expected exactly %d terminations, got %d!\n", B, term_seen);
            return 1;
        }
        return 0;
    }() == 0;
}

bool test_factorization_a_privq_parity(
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
        // 5. VR-1B Factorization-A PrivQ bit-exact parity across 256 mixed states
        {
            constexpr int BF = 256;
            MahCuTpuPool pool_fa(tables_dir, BF, 2, 8, 77777ULL, 0, 16, true);
            MahCuTpuPool pool_leg(tables_dir, BF, 2, 8, 77777ULL, 0, 16, false);
            if (!pool_fa.privq_factorization_a() || pool_leg.privq_factorization_a()) {
                std::fprintf(stderr, "FAIL: privq_factorization_a constructor flag mismatch!\n");
                return 1;
            }
            pool_fa.reset_cohort(0, true);
            pool_leg.reset_cohort(0, true);

            std::vector<i32> fa_acts(BF, 0);
            for (int step = 0; step < 30; ++step) {
                const auto& bfa = pool_fa.buffers(0);
                for (int g = 0; g < BF; ++g) {
                    const int off = bfa.cand_offsets.ptr[g];
                    const int lc = bfa.legal_counts.ptr[g];
                    fa_acts[g] =
                        (lc > 0) ? static_cast<i32>(bfa.cand_action_id.ptr[off + (step % lc)]) : 0;
                }
                pool_fa.step_and_encode(0, fa_acts.data(), true, true);
                pool_leg.step_and_encode(0, fa_acts.data(), true, true);
            }

            V72EncodeMeta meta_fa = pool_fa.meta();
            V72EncodeMeta meta_leg = pool_leg.meta();
            if (!meta_fa.privq_factorization_a || meta_leg.privq_factorization_a) {
                std::fprintf(stderr, "FAIL: V72EncodeMeta privq_factorization_a mismatch!\n");
                return 1;
            }

            int fa_mismatches = 0;
            int leg_mismatches = 0;
            int ura_nonzero = 0;
            int fa_vs_leg_diffs = 0;
            const auto& bfa = pool_fa.buffers(0);
            const auto& bleg = pool_leg.buffers(0);
            const int cmp_ext_cols = std::min(kPrivExtraColsV72, kTpuPrivExtraColsV72);
            for (int g = 0; g < BF; ++g) {
                const State& s_fa = pool_fa.state(0, g);
                const State& s_leg = pool_leg.state(0, g);
                encode_priv_tokens_v72(
                    pool_fa.tables(),
                    s_fa,
                    pool_fa.rules(),
                    meta_fa,
                    ref_priv.data()
                );
                const u16* got_fa = bfa.priv_extra.ptr +
                    static_cast<std::size_t>(g) *
                        static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72);
                for (int r = 0; r < 39; ++r) {
                    if (std::memcmp(
                            got_fa + static_cast<std::size_t>(r) * kTpuPrivExtraColsV72,
                            ref_priv.data() + static_cast<std::size_t>(r) * kPrivTokenWidthV72 +
                                kTokenWidthV72,
                            static_cast<std::size_t>(cmp_ext_cols) * sizeof(u16)
                        ) != 0) {
                        ++fa_mismatches;
                        break;
                    }
                }
                for (int f = 0; f < kTileTypes; ++f) {
                    if (got_fa[f * kTpuPrivExtraColsV72 + 7] != 0U) {
                        ++ura_nonzero;
                    }
                }
                for (int o = 0; o < 3; ++o) {
                    if (got_fa[(35 + o) * kTpuPrivExtraColsV72 + 6] != 0U) {
                        ++ura_nonzero;
                    }
                }

                encode_priv_tokens_v72(
                    pool_leg.tables(),
                    s_leg,
                    pool_leg.rules(),
                    meta_leg,
                    ref_priv.data()
                );
                const u16* got_leg = bleg.priv_extra.ptr +
                    static_cast<std::size_t>(g) *
                        static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72);
                for (int r = 0; r < 39; ++r) {
                    if (std::memcmp(
                            got_leg + static_cast<std::size_t>(r) * kTpuPrivExtraColsV72,
                            ref_priv.data() + static_cast<std::size_t>(r) * kPrivTokenWidthV72 +
                                kTokenWidthV72,
                            static_cast<std::size_t>(cmp_ext_cols) * sizeof(u16)
                        ) != 0) {
                        ++leg_mismatches;
                        break;
                    }
                }
                if (std::memcmp(
                        got_fa,
                        got_leg,
                        static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72) *
                            sizeof(u16)
                    ) != 0) {
                    ++fa_vs_leg_diffs;
                }
            }

            // Also verify encode_priv_only forwards meta_.privq_factorization_a identically
            std::memset(
                pool_fa.buffers(0).priv_extra.ptr,
                0xFF,
                static_cast<std::size_t>(BF) *
                    static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72) * sizeof(u16)
            );
            pool_fa.encode_priv_only(0);
            int fa_only_mismatches = 0;
            for (int g = 0; g < BF; ++g) {
                const State& s_fa = pool_fa.state(0, g);
                encode_priv_tokens_v72(
                    pool_fa.tables(),
                    s_fa,
                    pool_fa.rules(),
                    meta_fa,
                    ref_priv.data()
                );
                const u16* got_fa = bfa.priv_extra.ptr +
                    static_cast<std::size_t>(g) *
                        static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72);
                for (int r = 0; r < 39; ++r) {
                    if (std::memcmp(
                            got_fa + static_cast<std::size_t>(r) * kTpuPrivExtraColsV72,
                            ref_priv.data() + static_cast<std::size_t>(r) * kPrivTokenWidthV72 +
                                kTokenWidthV72,
                            static_cast<std::size_t>(cmp_ext_cols) * sizeof(u16)
                        ) != 0) {
                        ++fa_only_mismatches;
                        break;
                    }
                }
            }

            std::printf(
                "[TEST 5] VR-1B Factorization-A parity (256 states): fa_mm=%d | fa_only_mm=%d | "
                "leg_mm=%d | ura_nz=%d | fa_vs_leg_diffs=%d/256\n",
                fa_mismatches,
                fa_only_mismatches,
                leg_mismatches,
                ura_nonzero,
                fa_vs_leg_diffs
            );
            if (fa_mismatches != 0 || fa_only_mismatches != 0 || leg_mismatches != 0 ||
                ura_nonzero != 0 || fa_vs_leg_diffs == 0) {
                std::fprintf(stderr, "FAIL: VR-1B Factorization-A parity check failed!\n");
                return 1;
            }
        }
        return 0;
    }() == 0;
}

}  // namespace hydra3_tpu_tests::mahcu_tpu_host
