#include "tests/mahcu_tpu_host/host_tests.hpp"

namespace hydra3_tpu_tests::mahcu_tpu_host {

bool test_tpu5_compact_descriptors_overflow_tail_zeroing(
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
        // 13. TPU-5 regression: compact_descriptors overflow keeps offsets in [0, max_tc] & zeroes stale tail
        {
            constexpr int kTightB = 8;
            constexpr int kTightMult = 4;
            MahCuTpuPool tight_pool(tables_dir, kTightB, 1, 2, 77777ULL, 0, kTightMult);
            auto& tbf = tight_pool.buffers(0);
            std::memset(tbf.desc_compact.ptr, 0x5A, static_cast<std::size_t>(tbf.max_tc) * 16U);
            std::memset(tbf.cand_action_id.ptr, 0x5A, static_cast<std::size_t>(tbf.max_tc));
            for (int i = 0; i < tbf.max_tc; ++i) {
                tbf.cand_game_id.ptr[i] = -7;
            }
            tight_pool.reset_cohort(0, false);

            int written = 0;
            for (int g = 0; g < kTightB; ++g) {
                const int off = tbf.cand_offsets.ptr[g];
                const int lc = tbf.legal_counts.ptr[g];
                if (off < 0 || off > tbf.max_tc || lc < 0 || off + lc > tbf.max_tc) {
                    std::fprintf(
                        stderr,
                        "FAIL: TPU-5 Case A OOB offset/count for g=%d (off=%d lc=%d max_tc=%d)\n",
                        g,
                        off,
                        lc,
                        tbf.max_tc
                    );
                    return 1;
                }
                for (int k = 0; k < lc; ++k) {
                    if (tbf.cand_game_id.ptr[off + k] != g) {
                        std::fprintf(
                            stderr,
                            "FAIL: TPU-5 Case A wrong cand_game_id at slot %d\n",
                            off + k
                        );
                        return 1;
                    }
                }
                if (lc == 0) {
                    const i8* bk = tbf.desc_bk.ptr + static_cast<std::size_t>(g) * 32U * 16U;
                    for (std::size_t b = 0; b < 32U * 16U; ++b) {
                        if (bk[b] != 0) {
                            std::fprintf(
                                stderr,
                                "FAIL: TPU-5 Case A non-zero desc_bk on dropped game %d\n",
                                g
                            );
                            return 1;
                        }
                    }
                }
                written += lc;
            }
            if (tbf.overflow_count <= 0 || tbf.actual_tc <= tbf.max_tc || written <= 0 ||
                written >= tbf.max_tc) {
                std::fprintf(
                    stderr,
                    "FAIL: TPU-5 Case A expected partial overflow (overflows=%d actual_tc=%d "
                    "written=%d max_tc=%d)\n",
                    tbf.overflow_count,
                    tbf.actual_tc,
                    written,
                    tbf.max_tc
                );
                return 1;
            }
            for (int i = written; i < tbf.max_tc; ++i) {
                if (tbf.cand_game_id.ptr[i] != kTightB || tbf.cand_action_id.ptr[i] != 0U) {
                    std::fprintf(
                        stderr,
                        "FAIL: TPU-5 Case A stale tail slot %d (gid=%d aid=%u)\n",
                        i,
                        tbf.cand_game_id.ptr[i],
                        static_cast<unsigned>(tbf.cand_action_id.ptr[i])
                    );
                    return 1;
                }
                for (int b = 0; b < 16; ++b) {
                    if (tbf.desc_compact.ptr[static_cast<std::size_t>(i) * 16U + b] != 0) {
                        std::fprintf(
                            stderr,
                            "FAIL: TPU-5 Case A stale desc_compact tail at slot %d\n",
                            i
                        );
                        return 1;
                    }
                }
            }

            MahCuTpuPool zero_pool(tables_dir, kTightB, 1, 2, 77777ULL, 0, 1);
            auto& zbf = zero_pool.buffers(0);
            std::memset(zbf.desc_compact.ptr, 0x3C, static_cast<std::size_t>(zbf.max_tc) * 16U);
            std::memset(zbf.cand_action_id.ptr, 0x3C, static_cast<std::size_t>(zbf.max_tc));
            for (int i = 0; i < zbf.max_tc; ++i) {
                zbf.cand_game_id.ptr[i] = -9;
            }
            zero_pool.reset_cohort(0, false);
            if (zbf.overflow_count != kTightB || zbf.actual_tc <= zbf.max_tc) {
                std::fprintf(
                    stderr,
                    "FAIL: TPU-5 Case B expected %d overflows, got %d\n",
                    kTightB,
                    zbf.overflow_count
                );
                return 1;
            }
            for (int g = 0; g < kTightB; ++g) {
                if (zbf.cand_offsets.ptr[g] != 0 || zbf.legal_counts.ptr[g] != 0) {
                    std::fprintf(stderr, "FAIL: TPU-5 Case B non-zero offset/lc for g=%d\n", g);
                    return 1;
                }
            }
            for (int i = 0; i < zbf.max_tc; ++i) {
                if (zbf.cand_game_id.ptr[i] != kTightB || zbf.cand_action_id.ptr[i] != 0U) {
                    std::fprintf(stderr, "FAIL: TPU-5 Case B stale slot %d not cleared\n", i);
                    return 1;
                }
                for (int b = 0; b < 16; ++b) {
                    if (zbf.desc_compact.ptr[static_cast<std::size_t>(i) * 16U + b] != 0) {
                        std::fprintf(
                            stderr,
                            "FAIL: TPU-5 Case B stale desc_compact at slot %d\n",
                            i
                        );
                        return 1;
                    }
                }
            }
            std::printf(
                "[TEST 13] TPU-5 compact_descriptors overflow OK | CaseA written=%d/%d "
                "overflows=%d "
                "actual_tc=%d | CaseB overflows=%d/%d\n",
                written,
                tbf.max_tc,
                tbf.overflow_count,
                tbf.actual_tc,
                zbf.overflow_count,
                kTightB
            );
        }
        return 0;
    }() == 0;
}

bool test_per_seat_queues_draw_sync(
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
        // 14. Per-seat draw queues on CRN fork cohorts: 100.00% Chi/Pon non-caller draw-sync +
        //     zero alteration on main rollout cohorts (0..1 keep per_seat_queues == 0)
        {
            constexpr int BP = 512;
            MahCuTpuPool ps_pool(tables_dir, BP, 4, 8, 20261216ULL, 0, 16, true, 1, true, false);
            if (!ps_pool.fork_per_seat_draw_queues() || ps_pool.enable_aivat_vr2()) {
                std::fprintf(stderr, "FAIL: TEST 14 default constructor flags unexpected!\n");
                return 1;
            }
            ps_pool.reset_cohort(0, false, true);
            ps_pool.reset_cohort(1, false, true);
            for (int g = 0; g < BP; ++g) {
                if (ps_pool.state(0, g).round.per_seat_queues != 0U ||
                    ps_pool.state(1, g).round.per_seat_queues != 0U) {
                    std::fprintf(
                        stderr,
                        "FAIL: TEST 14 main cohort %d has per_seat_queues != 0!\n",
                        g
                    );
                    return 1;
                }
            }

            // Collect >= 128 Chi and >= 128 Pon fork root snapshots from linear main cohort 0
            constexpr int kTargetPerKind = 128;
            std::vector<int> snap_call_act;
            std::vector<u8> snap_is_pon;
            std::vector<int> snap_caller;
            ps_pool.clear_fork_snaps();
            int n_chi_snaps = 0;
            int n_pon_snaps = 0;
            std::vector<i32> pacts(BP, 0);
            for (int step = 0;
                 step < 300 && (n_chi_snaps < kTargetPerKind || n_pon_snaps < kTargetPerKind);
                 ++step) {
                const auto& bf0 = ps_pool.buffers(0);
                std::vector<i32> cap_gids;
                for (int g = 0; g < BP; ++g) {
                    const State& st = ps_pool.state(0, g);
                    if (st.round.per_seat_queues != 0U) {
                        std::fprintf(stderr, "FAIL: TEST 14 main cohort drifted to per_seat=1!\n");
                        return 1;
                    }
                    if (!st.terminated && st.round.next_deck_ix >= st.round.last_deck_ix + 24 &&
                        st.legal_action_mask[kActionPass] != 0U) {
                        int pon_a = -1;
                        if (st.legal_action_mask[kActionPon] != 0U) {
                            pon_a = kActionPon;
                        } else if (st.legal_action_mask[kActionPonRed] != 0U) {
                            pon_a = kActionPonRed;
                        }
                        int chi_a = -1;
                        for (int a = kActionChiL; a <= kActionChiRRed; ++a) {
                            if (st.legal_action_mask[a] != 0U) {
                                chi_a = a;
                                break;
                            }
                        }
                        if (pon_a >= 0 && n_pon_snaps < kTargetPerKind) {
                            cap_gids.push_back(g);
                            snap_call_act.push_back(pon_a);
                            snap_is_pon.push_back(1U);
                            snap_caller.push_back(static_cast<int>(st.current_player));
                            ++n_pon_snaps;
                        } else if (chi_a >= 0 && n_chi_snaps < kTargetPerKind) {
                            cap_gids.push_back(g);
                            snap_call_act.push_back(chi_a);
                            snap_is_pon.push_back(0U);
                            snap_caller.push_back(static_cast<int>(st.current_player));
                            ++n_chi_snaps;
                        }
                    }
                    // Main cohort plays Pass/Tsumogiri/discard to keep wall clean and generate calls
                    int a = 0;
                    if (st.legal_action_mask[kActionPass] != 0U) {
                        a = kActionPass;
                    } else if (st.legal_action_mask[kActionTsumogiri] != 0U) {
                        a = kActionTsumogiri;
                    } else {
                        const int lc = bf0.legal_counts.ptr[g];
                        a = (lc > 0) ? bf0.cand_action_id_bk.ptr[g * 32] : 0;
                    }
                    pacts[g] = a;
                }
                if (!cap_gids.empty()) {
                    ps_pool.save_fork_snaps(
                        0,
                        cap_gids.data(),
                        ps_pool.fork_snap_count(),
                        static_cast<int>(cap_gids.size()),
                        step
                    );
                }
                ps_pool.step_and_encode(0, pacts.data(), false, true, true, false);
            }

            const int n_forks = std::min(static_cast<int>(snap_call_act.size()), BP / 2);
            if (n_chi_snaps < kTargetPerKind || n_pon_snaps < kTargetPerKind) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 14 insufficient chi/pon snapshots (%d/%d)\n",
                    n_chi_snaps,
                    n_pon_snaps
                );
                return 1;
            }

            struct SyncMeasure {
                u64 chi_draws = 0;
                u64 chi_matches = 0;
                u64 pon_draws = 0;
                u64 pon_matches = 0;
            };

            auto run_fork_sync = [&](int ps_override) -> SyncMeasure {
                ps_pool
                    .materialize_crn_forks(2, n_forks, 0x99887766ULL, false, 0, true, ps_override);
                for (int p = 0; p < n_forks; ++p) {
                    const u8 exp_ps = (ps_override == 0) ? 0U : 1U;
                    if (ps_pool.state(2, 2 * p).round.per_seat_queues != exp_ps ||
                        ps_pool.state(2, 2 * p + 1).round.per_seat_queues != exp_ps) {
                        std::fprintf(
                            stderr,
                            "FAIL: TEST 14 unexpected fork per_seat_queues flag!\n"
                        );
                        std::exit(1);
                    }
                }
                std::vector<std::vector<int>> draws_call(static_cast<std::size_t>(n_forks) * 4U);
                std::vector<std::vector<int>> draws_pass(static_cast<std::size_t>(n_forks) * 4U);
                std::vector<int> prev_nd(static_cast<std::size_t>(2 * n_forks), 0);
                for (int l = 0; l < 2 * n_forks; ++l) {
                    prev_nd[static_cast<std::size_t>(l)] = ps_pool.state(2, l).round.next_deck_ix;
                }
                std::vector<i32> facts(BP, 0);
                for (int s = 0; s < 28; ++s) {
                    if (s == 0) {
                        for (int p = 0; p < n_forks; ++p) {
                            facts[2 * p] = snap_call_act[static_cast<std::size_t>(p)];
                            facts[2 * p + 1] = kActionPass;
                        }
                    } else {
                        for (int l = 0; l < 2 * n_forks; ++l) {
                            const State& st = ps_pool.state(2, l);
                            int a = kActionDummy;
                            if (st.legal_action_mask[kActionPass] != 0U) {
                                a = kActionPass;
                            } else if (st.legal_action_mask[kActionTsumogiri] != 0U) {
                                a = kActionTsumogiri;
                            } else {
                                for (int t = 0; t < kTileTypesWithRed; ++t) {
                                    if (st.legal_action_mask[t] != 0U) {
                                        a = t;
                                        break;
                                    }
                                }
                                if (a == kActionDummy) {
                                    for (int t = 0; t < kMaxActions; ++t) {
                                        if (st.legal_action_mask[t] != 0U) {
                                            a = t;
                                            break;
                                        }
                                    }
                                }
                            }
                            facts[l] = a;
                        }
                    }
                    ps_pool.step_and_encode(2, facts.data(), false, false, true, false);
                    for (int p = 0; p < n_forks; ++p) {
                        const int lc = 2 * p;
                        const int lp = 2 * p + 1;
                        const State& sc = ps_pool.state(2, lc);
                        const State& sp = ps_pool.state(2, lp);
                        if (!sc.round.terminated_round &&
                            sc.round.next_deck_ix == prev_nd[static_cast<std::size_t>(lc)] - 1 &&
                            sc.round.last_draw >= 0) {
                            draws_call
                                [static_cast<std::size_t>(p) * 4U +
                                 static_cast<std::size_t>(sc.current_player)]
                                    .push_back(static_cast<int>(sc.round.last_draw));
                        }
                        if (!sp.round.terminated_round &&
                            sp.round.next_deck_ix == prev_nd[static_cast<std::size_t>(lp)] - 1 &&
                            sp.round.last_draw >= 0) {
                            draws_pass
                                [static_cast<std::size_t>(p) * 4U +
                                 static_cast<std::size_t>(sp.current_player)]
                                    .push_back(static_cast<int>(sp.round.last_draw));
                        }
                        prev_nd[static_cast<std::size_t>(lc)] = sc.round.next_deck_ix;
                        prev_nd[static_cast<std::size_t>(lp)] = sp.round.next_deck_ix;
                    }
                }
                SyncMeasure sm{};
                for (int p = 0; p < n_forks; ++p) {
                    const int caller = snap_caller[static_cast<std::size_t>(p)];
                    const bool is_pon = snap_is_pon[static_cast<std::size_t>(p)] != 0U;
                    for (int seat = 0; seat < 4; ++seat) {
                        if (seat == caller) {
                            continue;
                        }
                        const auto& dc = draws_call
                            [static_cast<std::size_t>(p) * 4U + static_cast<std::size_t>(seat)];
                        const auto& dp = draws_pass
                            [static_cast<std::size_t>(p) * 4U + static_cast<std::size_t>(seat)];
                        const std::size_t k = std::min(dc.size(), dp.size());
                        for (std::size_t j = 0; j < k; ++j) {
                            if (is_pon) {
                                ++sm.pon_draws;
                                if (dc[j] == dp[j]) {
                                    ++sm.pon_matches;
                                }
                            } else {
                                ++sm.chi_draws;
                                if (dc[j] == dp[j]) {
                                    ++sm.chi_matches;
                                }
                            }
                        }
                    }
                }
                return sm;
            };

            const SyncMeasure lin = run_fork_sync(0);
            const SyncMeasure ps = run_fork_sync(-1);
            const double lin_chi = (lin.chi_draws > 0U)
                ? 100.0 * static_cast<double>(lin.chi_matches) / lin.chi_draws
                : 0.0;
            const double lin_pon = (lin.pon_draws > 0U)
                ? 100.0 * static_cast<double>(lin.pon_matches) / lin.pon_draws
                : 0.0;
            const double ps_chi = (ps.chi_draws > 0U)
                ? 100.0 * static_cast<double>(ps.chi_matches) / ps.chi_draws
                : 0.0;
            const double ps_pon = (ps.pon_draws > 0U)
                ? 100.0 * static_cast<double>(ps.pon_matches) / ps.pon_draws
                : 0.0;
            std::printf(
                "[TEST 14] Per-seat fork draw-sync (n=%d): linear(chi=%.2f%% pon=%.2f%%) -> "
                "per_seat(chi=%.2f%% [%llu/%llu] pon=%.2f%% [%llu/%llu])\n",
                n_forks,
                lin_chi,
                lin_pon,
                ps_chi,
                static_cast<unsigned long long>(ps.chi_matches),
                static_cast<unsigned long long>(ps.chi_draws),
                ps_pon,
                static_cast<unsigned long long>(ps.pon_matches),
                static_cast<unsigned long long>(ps.pon_draws)
            );
            if (ps.chi_draws == 0U || ps.pon_draws == 0U || ps.chi_matches != ps.chi_draws ||
                ps.pon_matches != ps.pon_draws || lin_chi > 10.0 || lin_pon > 10.0) {
                std::fprintf(
                    stderr,
                    "FAIL: TEST 14 per-seat Chi/Pon draw-sync verification failed!\n"
                );
                return 1;
            }
        }
        return 0;
    }() == 0;
}

}  // namespace hydra3_tpu_tests::mahcu_tpu_host
