#include "tests/mahcu_tpu_host/host_tests.hpp"

namespace hydra3_tpu_tests::mahcu_tpu_host {

bool verify_wave143a_ext_eval_pause_resume(
    const std::string& tables_dir,
    std::vector<u64>& base_uids,
    int& total_pauses,
    int& max_hold_seen
) {
    using hydra3::tpu_ext::ExtCohort;

    using hydra3::tpu_ext::ExtEvalPool;

    using hydra3::tpu_ext::ExtHarvestResult;

    using hydra3::tpu_ext::ExtOppKind;

    // Part A: ExtEvalPool hard-root pausing (1..8 ticks), all-paused non-deadlock guard,
    // unpause_lanes_with_actions, and get_hero_root_uids determinism/uniqueness.
    constexpr int kB = 8;

    constexpr u64 kEvalSeed = 84301ULL;

    const std::vector<int> buckets = {kB};

    ExtEvalPool pool_base(
        tables_dir,
        kB,
        1,
        2,
        "v72",
        true,
        false,
        mahcu::kWireVersionV72,
        mahcu::kWireVersionV72
    );

    pool_base.reset_ext_eval(kEvalSeed, kB, false, true, false, "v72");

    pool_base.prepare_cohort_initial(0, buckets, buckets);

    std::vector<std::int32_t> h_idx(kB, 0);

    std::vector<std::int32_t> o_idx(kB, 0);

    std::vector<std::int32_t> h_slots(kB, 0);

    std::vector<u64> uid_buf(kB, 0ULL);

    for (int t = 0; t < 12000; ++t) {
        const ExtCohort& coh = pool_base.cohort(0);
        if (coh.cohort_done) {
            break;
        }
        if (coh.n_hero > 0) {
            for (int slot = 0; slot < coh.n_hero; ++slot) {
                h_slots[static_cast<std::size_t>(slot)] = slot;
            }
            pool_base.get_hero_root_uids(0, h_slots.data(), coh.n_hero, uid_buf.data());
            for (int slot = 0; slot < coh.n_hero; ++slot) {
                const auto su = static_cast<std::size_t>(slot);
                const int g = coh.hero_nn_lanes[su];
                const auto gu = static_cast<std::size_t>(g);
                const u64 exp_uid = (static_cast<u64>(coh.lane_quad[gu]) << 24U) |
                    (static_cast<u64>(coh.lane_dir[gu] & 1) << 23U) |
                    (static_cast<u64>(coh.lane_seat[gu] & 3) << 20U) |
                    (static_cast<u64>(coh.lane_step_count[gu]) & 0xFFFFFULL);
                if (uid_buf[su] != exp_uid) {
                    std::fprintf(stderr, "FAIL[TEST 42a]: root_uid bit-packing mismatch\n");
                    return false;
                }
                base_uids.push_back(uid_buf[su]);
                const int lc = coh.hero_legal_counts.ptr[su];
                h_idx[su] = ext_test_pick_det_cand_idx(
                    coh.states[gu],
                    coh.hero_cand_actions.data() + su * 32U,
                    lc
                );
            }
        }
        for (int slot = 0; slot < coh.n_opp; ++slot) {
            const auto su = static_cast<std::size_t>(slot);
            const int g = coh.opp_nn_lanes[su];
            const auto gu = static_cast<std::size_t>(g);
            const int lc = coh.opp_v72_legal_counts.ptr[su];
            o_idx[su] = ext_test_pick_det_cand_idx(
                coh.states[gu],
                coh.opp_v72_cand_actions.data() + su * 32U,
                lc
            );
        }
        pool_base.step_and_prepare_indexed(
            0,
            ExtOppKind::kV72,
            h_idx.data(),
            coh.n_hero,
            o_idx.data(),
            coh.n_opp,
            buckets,
            buckets
        );
    }

    if (!pool_base.cohort(0).cohort_done || base_uids.empty()) {
        std::fprintf(stderr, "FAIL[TEST 42a]: baseline ExtEvalPool did not finish cleanly\n");
        return false;
    }

    const ExtHarvestResult base_harv = pool_base.get_finished_quad_aivat_and_combat();

    std::array<mahcu::State, kB> base_final_states{};

    for (int g = 0; g < kB; ++g) {
        base_final_states[static_cast<std::size_t>(g)] =
            pool_base.cohort(0).states[static_cast<std::size_t>(g)];
    }

    std::sort(base_uids.begin(), base_uids.end());

    for (std::size_t i = 1U; i < base_uids.size(); ++i) {
        if (base_uids[i] == base_uids[i - 1U]) {
            std::fprintf(stderr, "FAIL[TEST 42a]: duplicate root_uid detected\n");
            return false;
        }
    }

    ExtEvalPool pool_p(
        tables_dir,
        kB,
        1,
        2,
        "v72",
        true,
        false,
        mahcu::kWireVersionV72,
        mahcu::kWireVersionV72
    );

    pool_p.reset_ext_eval(kEvalSeed, kB, false, true, false, "v72");

    pool_p.prepare_cohort_initial(0, buckets, buckets);

    std::vector<u64> paused_uids;

    std::array<int, kB> pause_rem{};

    std::array<std::int32_t, kB> paused_act{};

    paused_act.fill(-1);

    bool tested_error_guards = false;

    bool in_all_pause_phase = false;

    bool tested_all_paused = false;

    for (int t = 0; t < 24000; ++t) {
        const ExtCohort& coh = pool_p.cohort(0);
        if (coh.cohort_done) {
            break;
        }
        if (!tested_error_guards && coh.n_hero > 0) {
            const std::int32_t bad_slot = coh.n_hero;
            u64 tmp_u = 0ULL;
            const std::int32_t lane0 = coh.hero_nn_lanes[0];
            const std::int32_t act0 = 0;
            const std::int32_t oob_lane = kB;
            if (!expect_throws<std::out_of_range>(
                    [&] {
                        pool_p.get_hero_root_uids(0, &bad_slot, 1, &tmp_u);
                    },
                    "TEST 42a get_hero_root_uids OOB"
                ) ||
                !expect_throws<std::invalid_argument>(
                    [&] {
                        pool_p.unpause_lanes_with_actions(0, &lane0, &act0, 1);
                    },
                    "TEST 42a unpause non-paused lane"
                ) ||
                !expect_throws<std::out_of_range>(
                    [&] {
                        pool_p.unpause_lanes_with_actions(0, &oob_lane, &act0, 1);
                    },
                    "TEST 42a unpause OOB lane"
                )) {
                return false;
            }
            tested_error_guards = true;
        }
        if (!tested_all_paused && !in_all_pause_phase && t >= 12 && coh.n_hero > 0) {
            in_all_pause_phase = true;
        }

        // All-paused tick check (proves prepare_cohort_loop_locked exits cleanly with 0 deadlock).
        if (coh.n_hero == 0 && coh.n_opp == 0 && coh.n_paused > 0) {
            if (coh.n_quick_bypass != 0 || coh.n_paused != coh.n_alive) {
                std::fprintf(
                    stderr,
                    "FAIL[TEST 42a]: unexpected all-paused state (qb=%d paused=%d alive=%d)\n",
                    coh.n_quick_bypass,
                    coh.n_paused,
                    coh.n_alive
                );
                return false;
            }
            std::vector<std::int32_t> ulanes;
            std::vector<std::int32_t> uacts;
            for (int g = 0; g < kB; ++g) {
                const auto gu = static_cast<std::size_t>(g);
                if (coh.lane_paused[gu] != 0U) {
                    ulanes.push_back(g);
                    uacts.push_back(paused_act[gu]);
                    pause_rem[gu] = 0;
                    paused_act[gu] = -1;
                }
            }
            if (!tested_all_paused && ulanes.size() >= 1U) {
                const std::int32_t dup_l[2] = {ulanes[0], ulanes[0]};
                const std::int32_t dup_a[2] = {uacts[0], uacts[0]};
                const std::int32_t neg_a = -1;
                if (!expect_throws<std::invalid_argument>(
                        [&] {
                            pool_p.unpause_lanes_with_actions(0, dup_l, dup_a, 2);
                        },
                        "TEST 42a unpause duplicate lane"
                    ) ||
                    !expect_throws<std::invalid_argument>(
                        [&] {
                            pool_p.unpause_lanes_with_actions(0, &ulanes[0], &neg_a, 1);
                        },
                        "TEST 42a unpause negative action"
                    )) {
                    return false;
                }
                tested_all_paused = true;
                in_all_pause_phase = false;
            }
            pool_p.unpause_lanes_with_actions(
                0,
                ulanes.data(),
                uacts.data(),
                static_cast<int>(ulanes.size())
            );
            pool_p.step_and_prepare_indexed(
                0,
                ExtOppKind::kV72,
                nullptr,
                0,
                nullptr,
                0,
                buckets,
                buckets,
                true
            );
            continue;
        }

        // Release paused lanes whose 1..8 tick hold expired (unless collecting an all-paused tick).
        if (!in_all_pause_phase) {
            std::vector<std::int32_t> ulanes;
            std::vector<std::int32_t> uacts;
            for (int g = 0; g < kB; ++g) {
                const auto gu = static_cast<std::size_t>(g);
                if (coh.lane_paused[gu] != 0U) {
                    if (pause_rem[gu] > 0) {
                        --pause_rem[gu];
                    }
                    if (pause_rem[gu] <= 0) {
                        ulanes.push_back(g);
                        uacts.push_back(paused_act[gu]);
                        paused_act[gu] = -1;
                    }
                }
            }
            if (!ulanes.empty()) {
                pool_p.unpause_lanes_with_actions(
                    0,
                    ulanes.data(),
                    uacts.data(),
                    static_cast<int>(ulanes.size())
                );
            }
        }

        if (coh.n_hero > 0) {
            for (int slot = 0; slot < coh.n_hero; ++slot) {
                h_slots[static_cast<std::size_t>(slot)] = slot;
            }
            pool_p.get_hero_root_uids(0, h_slots.data(), coh.n_hero, uid_buf.data());
            for (int slot = 0; slot < coh.n_hero; ++slot) {
                const auto su = static_cast<std::size_t>(slot);
                const int g = coh.hero_nn_lanes[su];
                const auto gu = static_cast<std::size_t>(g);
                paused_uids.push_back(uid_buf[su]);
                const int lc = coh.hero_legal_counts.ptr[su];
                const int ci = ext_test_pick_det_cand_idx(
                    coh.states[gu],
                    coh.hero_cand_actions.data() + su * 32U,
                    lc
                );
                const bool want_pause = in_all_pause_phase || (((g + t) % 3) == 0);
                if (want_pause && lc > 0) {
                    const int hold = 1 + ((g + t) % 8);
                    h_idx[su] = -1;
                    paused_act[gu] = coh.hero_cand_actions[su * 32U + static_cast<std::size_t>(ci)];
                    pause_rem[gu] = hold;
                    ++total_pauses;
                    max_hold_seen = std::max(max_hold_seen, hold);
                } else {
                    h_idx[su] = ci;
                }
            }
        }
        for (int slot = 0; slot < coh.n_opp; ++slot) {
            const auto su = static_cast<std::size_t>(slot);
            const int g = coh.opp_nn_lanes[su];
            const auto gu = static_cast<std::size_t>(g);
            const int lc = coh.opp_v72_legal_counts.ptr[su];
            o_idx[su] = ext_test_pick_det_cand_idx(
                coh.states[gu],
                coh.opp_v72_cand_actions.data() + su * 32U,
                lc
            );
        }
        pool_p.step_and_prepare_indexed(
            0,
            ExtOppKind::kV72,
            h_idx.data(),
            coh.n_hero,
            o_idx.data(),
            coh.n_opp,
            buckets,
            buckets,
            true
        );
    }

    if (!pool_p.cohort(0).cohort_done || !tested_error_guards || !tested_all_paused ||
        total_pauses <= 0 || max_hold_seen < 8) {
        std::fprintf(
            stderr,
            "FAIL[TEST 42a]: paused run incomplete (done=%d guards=%d allp=%d cnt=%d maxh=%d)\n",
            pool_p.cohort(0).cohort_done ? 1 : 0,
            tested_error_guards ? 1 : 0,
            tested_all_paused ? 1 : 0,
            total_pauses,
            max_hold_seen
        );
        return false;
    }

    const ExtHarvestResult p_harv = pool_p.get_finished_quad_aivat_and_combat();

    if (p_harv.games_finished != base_harv.games_finished ||
        p_harv.n_quads_1v3 != base_harv.n_quads_1v3 || p_harv.combat_1v3 != base_harv.combat_1v3 ||
        p_harv.combat_3v1 != base_harv.combat_3v1 ||
        p_harv.quads_1v3_p.size() != base_harv.quads_1v3_p.size() ||
        p_harv.quads_1v3_score.size() != base_harv.quads_1v3_score.size() ||
        p_harv.quads_1v3_cv.size() != base_harv.quads_1v3_cv.size() ||
        std::memcmp(
            p_harv.quads_1v3_p.data(),
            base_harv.quads_1v3_p.data(),
            base_harv.quads_1v3_p.size() * sizeof(double)
        ) != 0 ||
        std::memcmp(
            p_harv.quads_1v3_score.data(),
            base_harv.quads_1v3_score.data(),
            base_harv.quads_1v3_score.size() * sizeof(double)
        ) != 0 ||
        std::memcmp(
            p_harv.quads_1v3_cv.data(),
            base_harv.quads_1v3_cv.data(),
            base_harv.quads_1v3_cv.size() * sizeof(double)
        ) != 0) {
        std::fprintf(stderr, "FAIL[TEST 42a]: harvest qseats/combat bit mismatch vs baseline\n");
        return false;
    }

    for (int g = 0; g < kB; ++g) {
        const auto gu = static_cast<std::size_t>(g);
        if (std::memcmp(
                &pool_p.cohort(0).states[gu],
                &base_final_states[gu],
                sizeof(mahcu::State)
            ) != 0) {
            std::fprintf(stderr, "FAIL[TEST 42a]: lane %d final State bit mismatch\n", g);
            return false;
        }
    }

    std::sort(paused_uids.begin(), paused_uids.end());

    if (paused_uids != base_uids) {
        std::fprintf(stderr, "FAIL[TEST 42a]: paused root_uid multiset diverged from baseline\n");
        return false;
    }

    // Mortal split-step pause/unpause smoke verification (phase1_nonp2 + phase2_finish).
    {
        constexpr int kBm = 4;
        const std::vector<int> mb = {kBm};
        ExtEvalPool mp(
            tables_dir,
            kBm,
            1,
            2,
            "mortal0308",
            false,
            true,
            mahcu::kWireVersionV72,
            mahcu::kWireVersionV72
        );
        mp.reset_ext_eval(84302ULL, kBm, false, true, false, "mortal0308");
        mp.prepare_cohort_initial(0, mb, mb);
        std::vector<std::int32_t> mh(kBm, -1);
        std::vector<std::int32_t> mp1(kBm, 0);
        std::vector<std::int32_t> mp2(kBm, 0);
        bool saw_mortal_pause = false;
        for (int t = 0; t < 24 && !mp.cohort(0).cohort_done; ++t) {
            const ExtCohort& mc = mp.cohort(0);
            if (mc.n_paused > 0) {
                saw_mortal_pause = true;
                std::vector<std::int32_t> ul;
                std::vector<std::int32_t> ua;
                for (int g = 0; g < kBm; ++g) {
                    const auto gu = static_cast<std::size_t>(g);
                    if (mc.lane_paused[gu] != 0U) {
                        ul.push_back(g);
                        int a_leg = 0;
                        for (int a = 0; a < kMaxActions; ++a) {
                            if (mc.states[gu].legal_action_mask[a] != 0U) {
                                a_leg = a;
                                break;
                            }
                        }
                        ua.push_back(a_leg);
                    }
                }
                mp.unpause_lanes_with_actions(0, ul.data(), ua.data(), static_cast<int>(ul.size()));
            }
            for (int s = 0; s < mc.n_opp; ++s) {
                const auto su = static_cast<std::size_t>(s);
                const std::uint8_t* m46 = mc.mortal_mask46.ptr + su * 46U;
                mp1[su] = 0;
                for (int a = 0; a < 46; ++a) {
                    if (m46[a] != 0U) {
                        mp1[su] = a;
                        break;
                    }
                }
            }
            if (mc.n_opp > 0) {
                (void)mp.check_mortal_pass2(0, mp1.data(), nullptr, mc.n_opp, mb);
            }
            std::fill(mh.begin(), mh.end(), -1);
            mp.step_mortal_phase1_nonp2(
                0,
                mh.data(),
                mc.n_hero,
                mp1.data(),
                nullptr,
                mc.n_opp,
                true
            );
            const int np2 = mp.cohort(0).n_pass2;
            for (int i = 0; i < np2; ++i) {
                const auto iu = static_cast<std::size_t>(i);
                const std::uint8_t* m46 = mp.cohort(0).p2_mask46.ptr + iu * 46U;
                mp2[iu] = 0;
                for (int a = 0; a < 46; ++a) {
                    if (m46[a] != 0U) {
                        mp2[iu] = a;
                        break;
                    }
                }
            }
            mp.step_mortal_phase2_finish(0, mp2.data(), nullptr, np2, mb, mb);
        }
        if (!saw_mortal_pause) {
            std::fprintf(stderr, "FAIL[TEST 42a]: Mortal split-step never observed paused lane\n");
            return false;
        }
    }
    return true;
}

}  // namespace hydra3_tpu_tests::mahcu_tpu_host
