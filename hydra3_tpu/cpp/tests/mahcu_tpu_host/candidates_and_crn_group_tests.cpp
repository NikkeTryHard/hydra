#include "tests/mahcu_tpu_host/host_tests.hpp"

namespace hydra3_tpu_tests::mahcu_tpu_host {

bool test_oversampled_candidates_and_indexed_forks(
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
        // 7. Bet #2 ASI oversampled candidates (1200 snaps) + get_fork_snap_live_walls +
        //    materialize_crn_forks_indexed (k_branches=2 and k_branches=3)
        {
            pool.clear_fork_snaps();
            if (pool.fork_snap_count() != 0) {
                std::fprintf(stderr, "FAIL: clear_fork_snaps did not zero count!\n");
                return 1;
            }
            // Stage 4 waves x 300 candidates = 1200 snapshots across cohorts 0 & 1 at varying live walls
            constexpr int kWaveN = 300;
            constexpr int kTotalSnaps = 4 * kWaveN;
            std::vector<i32> expected_lw(kTotalSnaps, 0);
            std::vector<i32> expected_cohort(kTotalSnaps, 0);
            std::vector<i32> expected_gid(kTotalSnaps, 0);
            std::vector<i32> expected_tick(kTotalSnaps, 0);
            std::vector<State> expected_states(kTotalSnaps);

            std::vector<i32> wave_sel(kWaveN);
            for (int w = 0; w < 4; ++w) {
                const int c = w & 1;
                // Advance cohort by a few steps so live wall counts vary across waves
                for (int s = 0; s < 7; ++s) {
                    const auto& bfc = pool.buffers(c);
                    std::vector<i32> wacts(B, 0);
                    for (int g = 0; g < B; ++g) {
                        const int lc = bfc.legal_counts.ptr[g];
                        wacts[g] = (lc > 0) ? bfc.cand_action_id_bk.ptr[g * 32] : 0;
                    }
                    pool.step_and_encode(c, wacts.data(), false, true, true, false);
                }
                const int dst_off = w * kWaveN;
                const int tick_id = 100 + w * 7;
                for (int i = 0; i < kWaveN; ++i) {
                    const int gid = (i * 3 + w * 11) % B;
                    wave_sel[i] = gid;
                    const State& st = pool.state(c, gid);
                    expected_states[dst_off + i] = st;
                    expected_lw[dst_off + i] = static_cast<i32>(clamp_int(
                        static_cast<int>(st.round.next_deck_ix) -
                            static_cast<int>(st.round.last_deck_ix) + 1,
                        0,
                        70
                    ));
                    expected_cohort[dst_off + i] = c;
                    expected_gid[dst_off + i] = gid;
                    expected_tick[dst_off + i] = tick_id;
                }
                pool.save_fork_snaps(c, wave_sel.data(), dst_off, kWaveN, tick_id);
            }

            if (pool.fork_snap_count() != kTotalSnaps) {
                std::fprintf(
                    stderr,
                    "FAIL: expected %d buffered snapshots, got %d!\n",
                    kTotalSnaps,
                    pool.fork_snap_count()
                );
                return 1;
            }
            const auto t_lw0 = std::chrono::steady_clock::now();
            const std::vector<i32> got_lw = pool.get_fork_snap_live_walls();
            const double lw_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_lw0)
                    .count();
            const auto& got_meta = pool.fork_snap_meta();
            if (static_cast<int>(got_lw.size()) != kTotalSnaps ||
                static_cast<int>(got_meta.size()) != kTotalSnaps * 4) {
                std::fprintf(stderr, "FAIL: snapshot live_wall/meta size mismatch!\n");
                return 1;
            }
            int lw_mm = 0;
            for (int i = 0; i < kTotalSnaps; ++i) {
                if (got_lw[i] != expected_lw[i] || got_meta[i * 4 + 0] != expected_cohort[i] ||
                    got_meta[i * 4 + 1] != expected_gid[i] ||
                    got_meta[i * 4 + 2] != expected_tick[i] ||
                    got_meta[i * 4 + 3] != expected_lw[i]) {
                    ++lw_mm;
                }
            }
            if (lw_mm != 0) {
                std::fprintf(
                    stderr,
                    "FAIL: get_fork_snap_live_walls/meta had %d mismatches!\n",
                    lw_mm
                );
                return 1;
            }

            auto verify_indexed_k = [&](int k_branches, int n_roots, u64 seed_base) -> bool {
                std::vector<i32> idx(n_roots);
                for (int i = 0; i < n_roots; ++i) {
                    idx[i] = (kTotalSnaps - 1 - i * 7) % kTotalSnaps;
                    if (idx[i] < 0) {
                        idx[i] += kTotalSnaps;
                    }
                }
                // Deliberately dirty fork_frozen on cohort 2 first to prove materialize clears all lanes
                std::memset(pool.buffers(2).fork_frozen.ptr, 1, static_cast<std::size_t>(B));

                pool.materialize_crn_forks_indexed(
                    2,
                    idx.data(),
                    n_roots,
                    k_branches,
                    seed_base,
                    true,
                    false
                );
                const auto& bf2 = pool.buffers(2);

                for (int g = 0; g < B; ++g) {
                    if (bf2.fork_frozen.ptr[g] != 0U) {
                        std::fprintf(
                            stderr,
                            "FAIL: k=%d fork_frozen[%d] not cleared!\n",
                            k_branches,
                            g
                        );
                        return false;
                    }
                }
                for (int i = 0; i < n_roots; ++i) {
                    const int lane0 = i * k_branches;
                    const std::size_t l0 = static_cast<std::size_t>(lane0);
                    State exp_st = expected_states[idx[i]];
                    vr2_detail::enable_per_seat_queues_on_state(
                        pool.tables(),
                        pool.rules(),
                        exp_st
                    );
                    if (pool.state(2, lane0).round.per_seat_queues != 1U ||
                        std::memcmp(&pool.state(2, lane0), &exp_st, sizeof(State)) != 0) {
                        std::fprintf(
                            stderr,
                            "FAIL: k=%d root %d state mismatch vs per-seat-converted snapshot!\n",
                            k_branches,
                            i
                        );
                        return false;
                    }
                    for (int b = 1; b < k_branches; ++b) {
                        const int lane = lane0 + b;
                        const std::size_t lu = static_cast<std::size_t>(lane);
                        if (std::memcmp(
                                &pool.state(2, lane0),
                                &pool.state(2, lane),
                                sizeof(State)
                            ) != 0 ||
                            bf2.actor_seat.ptr[l0] != bf2.actor_seat.ptr[lu] ||
                            bf2.event_lens.ptr[l0] != bf2.event_lens.ptr[lu] ||
                            bf2.legal_counts.ptr[l0] != bf2.legal_counts.ptr[lu] ||
                            std::memcmp(
                                bf2.scores4.ptr + l0 * 4U,
                                bf2.scores4.ptr + lu * 4U,
                                4U * sizeof(i32)
                            ) != 0 ||
                            std::memcmp(
                                bf2.tok_pub.ptr + l0 * static_cast<std::size_t>(kTpuTokenFloatsV72),
                                bf2.tok_pub.ptr + lu * static_cast<std::size_t>(kTpuTokenFloatsV72),
                                static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16)
                            ) != 0 ||
                            std::memcmp(
                                bf2.tok_pub_pad128.ptr + l0 * 39U * 128U,
                                bf2.tok_pub_pad128.ptr + lu * 39U * 128U,
                                39U * 128U * sizeof(u16)
                            ) != 0 ||
                            std::memcmp(
                                bf2.priv_extra.ptr +
                                    l0 *
                                        static_cast<std::size_t>(
                                            kTpuTokenCountV72 * kTpuPrivExtraColsV72
                                        ),
                                bf2.priv_extra.ptr +
                                    lu *
                                        static_cast<std::size_t>(
                                            kTpuTokenCountV72 * kTpuPrivExtraColsV72
                                        ),
                                static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72) *
                                    sizeof(u16)
                            ) != 0 ||
                            std::memcmp(
                                bf2.events_u32.ptr + l0 * 72U,
                                bf2.events_u32.ptr + lu * 72U,
                                72U * sizeof(u32)
                            ) != 0 ||
                            std::memcmp(
                                bf2.desc_bk.ptr + l0 * 32U * 16U,
                                bf2.desc_bk.ptr + lu * 32U * 16U,
                                32U * 16U
                            ) != 0 ||
                            std::memcmp(
                                bf2.cand_action_id_bk.ptr + l0 * 32U,
                                bf2.cand_action_id_bk.ptr + lu * 32U,
                                32U * sizeof(i32)
                            ) != 0) {
                            std::fprintf(
                                stderr,
                                "FAIL: k=%d root %d branch %d encoded obs mismatch!\n",
                                k_branches,
                                i,
                                b
                            );
                            return false;
                        }
                    }
                }
                for (int g = n_roots * k_branches; g < B; ++g) {
                    if (bf2.is_terminated.ptr[g] != 1U || bf2.legal_counts.ptr[g] != 0) {
                        std::fprintf(
                            stderr,
                            "FAIL: k=%d unused lane %d not terminated!\n",
                            k_branches,
                            g
                        );
                        return false;
                    }
                }
                // Step all k_branches identically across kyoku boundaries to prove locked CRN seed
                int k_kyoku_trans = 0;
                int k_div = 0;
                for (int step = 0; step < 220; ++step) {
                    std::vector<i32> kacts(B, 0);
                    for (int i = 0; i < n_roots; ++i) {
                        const int l0 = i * k_branches;
                        const int lc0 = bf2.legal_counts.ptr[l0];
                        const i32 a = (lc0 > 0) ? bf2.cand_action_id_bk.ptr[l0 * 32] : 0;
                        for (int b = 0; b < k_branches; ++b) {
                            kacts[l0 + b] = a;
                        }
                    }
                    pool.step_and_encode(2, kacts.data(), false, false, true, false);
                    for (int i = 0; i < n_roots; ++i) {
                        const int l0 = i * k_branches;
                        if (bf2.kyoku_done.ptr[l0] != 0U) {
                            ++k_kyoku_trans;
                        }
                        const State& s0 = pool.state(2, l0);
                        for (int b = 1; b < k_branches; ++b) {
                            const State& sb = pool.state(2, l0 + b);
                            if (std::memcmp(s0.round.deck, sb.round.deck, sizeof(s0.round.deck)) !=
                                    0 ||
                                std::memcmp(
                                    s0.players.hand,
                                    sb.players.hand,
                                    sizeof(s0.players.hand)
                                ) != 0) {
                                ++k_div;
                            }
                        }
                    }
                }
                std::printf(
                    "[TEST 7.%d] Indexed CRN forks (k=%d, N=%d/%d snaps): kyoku_trans=%d | "
                    "divergences=%d\n",
                    k_branches,
                    k_branches,
                    n_roots,
                    kTotalSnaps,
                    k_kyoku_trans,
                    k_div
                );
                return k_kyoku_trans > 0 && k_div == 0;
            };

            if (!verify_indexed_k(2, 64, 0x11223344ULL) ||
                !verify_indexed_k(3, 128, 0x55667788ULL)) {
                return 1;
            }

            // Verify bounds checks throw on OOB index or N * k_branches > B
            bool caught_cap = false;
            try {
                std::vector<i32> too_many(200, 0);
                pool.materialize_crn_forks_indexed(2, too_many.data(), 200, 3, 1ULL);
            } catch (const std::invalid_argument&) {
                caught_cap = true;
            }
            bool caught_oob = false;
            try {
                i32 bad_idx[2] = {0, kTotalSnaps};
                pool.materialize_crn_forks_indexed(2, bad_idx, 2, 2, 1ULL);
            } catch (const std::out_of_range&) {
                caught_oob = true;
            }
            bool caught_neg = false;
            try {
                i32 neg_idx[2] = {-1, 0};
                pool.materialize_crn_forks_indexed(2, neg_idx, 2, 2, 1ULL);
            } catch (const std::out_of_range&) {
                caught_neg = true;
            }
            std::printf(
                "[TEST 7] ASI snaps=%d | live_wall_query=%.4fms | bounds_checks=(%d,%d,%d)\n",
                kTotalSnaps,
                lw_ms,
                caught_cap ? 1 : 0,
                caught_oob ? 1 : 0,
                caught_neg ? 1 : 0
            );
            if (!caught_cap || !caught_oob || !caught_neg) {
                std::fprintf(stderr, "FAIL: materialize_crn_forks_indexed bounds check failed!\n");
                return 1;
            }
        }
        return 0;
    }() == 0;
}

bool test_crn_group_shared_quad_wall_and_reset_parity(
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
        // 9. P0 Pillar: crn_group=4 shared quad wall seed, rotated starting dealer, and auto-reset parity
        {
            constexpr int BC = 128;
            MahCuTpuPool crn_pool(tables_dir, BC, 2, 4, 424242ULL, 0, 16, false, 4);
            if (crn_pool.crn_group() != 4) {
                std::fprintf(stderr, "FAIL: crn_group() property != 4\n");
                return 1;
            }
            crn_pool.reset_cohort(0, false);
            const auto& bfc = crn_pool.buffers(0);
            for (int q = 0; q < BC / 4; ++q) {
                const int g0 = 4 * q;
                const auto& s0 = crn_pool.state(0, g0);
                const u64 seed0 = bfc.game_wall_seed.ptr[g0];
                const int d0 = bfc.init_dealer.ptr[g0];
                if (d0 != static_cast<int>(s0.round.dealer) || bfc.quad_gen.ptr[g0] != 1) {
                    std::fprintf(
                        stderr,
                        "FAIL: crn_group=4 quad %d init_dealer/quad_gen mismatch!\n",
                        q
                    );
                    return 1;
                }
                for (int k = 1; k < 4; ++k) {
                    const int gk = g0 + k;
                    const auto& sk = crn_pool.state(0, gk);
                    if (bfc.game_wall_seed.ptr[gk] != seed0 ||
                        std::memcmp(s0.round.deck, sk.round.deck, sizeof(s0.round.deck)) != 0 ||
                        bfc.init_dealer.ptr[gk] != d0 || static_cast<int>(sk.round.dealer) != d0) {
                        std::fprintf(
                            stderr,
                            "FAIL: crn_group=4 quad %d lane %d wall/dealer mismatch!\n",
                            q,
                            k
                        );
                        return 1;
                    }
                }
            }
            // Adjacent quads must still have independent walls
            double adj_q_shared = 0.0;
            for (int q = 0; q + 1 < BC / 4; ++q) {
                const auto& sq0 = crn_pool.state(0, 4 * q);
                const auto& sq1 = crn_pool.state(0, 4 * (q + 1));
                int sh = 0;
                for (int f = 0; f < kTileTypes; ++f) {
                    sh += std::min(
                        static_cast<int>(sq0.players.hand[0][f]),
                        static_cast<int>(sq1.players.hand[0][f])
                    );
                }
                adj_q_shared += static_cast<double>(sh);
            }
            const double mean_q_shared = adj_q_shared / static_cast<double>(BC / 4 - 1);
            // Step until multiple quads complete hanchan 1 and auto-reset into quad_gen == 2
            std::vector<i32> cacts(BC, 0);
            int gen2_checked = 0;
            std::vector<u64> seen_gen2_seed(static_cast<std::size_t>(BC / 4), 0ULL);
            for (int step = 0; step < 2000 && gen2_checked < 64; ++step) {
                for (int g = 0; g < BC; ++g) {
                    const int lc = bfc.legal_counts.ptr[g];
                    cacts[g] = (lc > 0) ? bfc.cand_action_id_bk.ptr[g * 32 + (step % lc)] : 0;
                }
                crn_pool.step_and_encode(0, cacts.data(), false, true, true);
                for (int q = 0; q < BC / 4; ++q) {
                    for (int k = 0; k < 4; ++k) {
                        const int gk = 4 * q + k;
                        if (bfc.quad_gen.ptr[gk] == 2) {
                            if (seen_gen2_seed[q] == 0ULL) {
                                seen_gen2_seed[q] = bfc.game_wall_seed.ptr[gk];
                            } else if (seen_gen2_seed[q] != bfc.game_wall_seed.ptr[gk]) {
                                std::fprintf(
                                    stderr,
                                    "FAIL: crn_group=4 quad %d gen=2 seed mismatch!\n",
                                    q
                                );
                                return 1;
                            }
                            ++gen2_checked;
                        }
                    }
                }
            }
            std::printf(
                "[TEST 9] crn_group=4 OK: adj_quad_shared=%.3f | gen2_seed_checks=%d\n",
                mean_q_shared,
                gen2_checked
            );
            if (mean_q_shared < 2.5 || mean_q_shared > 5.5 || gen2_checked == 0) {
                std::fprintf(
                    stderr,
                    "FAIL: crn_group=4 independence or auto-reset check failed!\n"
                );
                return 1;
            }
        }
        return 0;
    }() == 0;
}

bool test_chankan_red_safety_and_eval_quad_seed_parity(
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
        // 10. W-01 P0 Chankan hand_with_red[op] safety & CUDA eval_quad_seed parity
        {
            State st = pool.state(0, 0);
            st.current_player = 0;
            st.round.kan_declared = 1;
            st.round.last_player =
                3;  // highest seat index: hand[3] + 3 bytes would read past hand[3][33]!
            std::memset(st.players.hand[3], 0, sizeof(st.players.hand[3]));
            std::memset(st.players.hand_with_red[3], 0, sizeof(st.players.hand_with_red[3]));
            // Set up a valid 13-tile tenpai hand for seat 3 waiting on 1m (face 0) with red 5m in hand_with_red[3][34]=1
            st.players.hand[3][0] = 1;  // single 1m waiting for pair
            st.players.hand[3][1] = 3;
            st.players.hand[3][2] = 3;
            st.players.hand[3][3] = 3;
            st.players.hand[3][4] = 3;
            for (int f = 0; f < kTileTypes; ++f) {
                st.players.hand_with_red[3][f] = st.players.hand[3][f];
            }
            st.players.hand_with_red[3][4] = 2;
            st.players.hand_with_red[3][34] = 1;  // red 5m
            st.players.meld_counts[3] = 0;
            std::vector<u16> priv_ex(
                static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
                0U
            );
            std::vector<u8> b1(4U * 37U, 0U);
            u64 b2w[3] = {};
            u64 b2d[3] = {};
            encode_priv_extra_v72(
                pool.tables(),
                st,
                priv_ex.data(),
                b1.data(),
                b2w,
                b2d,
                &pool.rules(),
                false
            );
            // Seat 3 is rel opp o=2 from actor=0; waiting on 1m (bit 0) -> priv_ex[0*16 + 4 + 2] == 1.0F (0x3f80)
            const u16 got_wait = priv_ex[0U * static_cast<std::size_t>(kTpuPrivExtraColsV72) + 6U];
            if (got_wait != static_cast<u16>(0x3F80U)) {
                std::fprintf(
                    stderr,
                    "FAIL: Chankan hand_with_red wait encoding mismatch: 0x%04x\n",
                    got_wait
                );
                return 1;
            }
            // Verify eval_quad_seed parity: indep_dir_seeds=true gives distinct seeds for swap_seats=false vs true
            pool.reset_eval_quads(2, 81000ULL, 0ULL, false, true, false, true);
            const u64 s_1v3 = pool.buffers(2).game_wall_seed.ptr[0];
            pool.reset_eval_quads(2, 81000ULL, 0ULL, false, true, true, true);
            const u64 s_3v1 = pool.buffers(2).game_wall_seed.ptr[0];
            pool.reset_eval_quads(2, 81000ULL, 0ULL, false, true, true, false);
            const u64 s_coupled = pool.buffers(2).game_wall_seed.ptr[0];
            const u64 exp_1v3 = lane_seed(mix_u64(81000ULL ^ 0x00000000E7A172D1ULL), 1);
            const u64 exp_3v1 = lane_seed(mix_u64(81000ULL ^ 0x3F1B72D19E3779B9ULL), 1);
            std::printf(
                "[TEST 10] W-01 Chankan hand_with_red OK (0x%04x) | eval_quad_seed CUDA parity OK "
                "(1v3!=3v1: %d)\n",
                static_cast<unsigned>(got_wait),
                (s_1v3 != s_3v1) ? 1 : 0
            );
            if (s_1v3 != exp_1v3 || s_3v1 != exp_3v1 || s_coupled != exp_1v3 || s_1v3 == s_3v1) {
                std::fprintf(stderr, "FAIL: eval_quad_seed CUDA parity failed!\n");
                return 1;
            }
        }
        return 0;
    }() == 0;
}

}  // namespace hydra3_tpu_tests::mahcu_tpu_host
