#include "tests/mahcu_tpu_host/host_tests.hpp"

namespace hydra3_tpu_tests::mahcu_tpu_host {

bool test_ext_eval_hanchan_snap_exact_resume(const std::string& tables_dir) {
    using hydra3::tpu_ext::ExtCohort;
    using hydra3::tpu_ext::ExtCohortTerminalResults;
    using hydra3::tpu_ext::ExtEvalPool;
    using hydra3::tpu_ext::ExtOppKind;

    constexpr int kB = 8;
    constexpr int kSnapTick = 15;
    ExtEvalPool pool(
        tables_dir,
        kB,
        1,
        2,
        "v72",
        false,
        false,
        mahcu::kWireVersionV72,
        mahcu::kWireVersionV72
    );
    pool.reset_ext_eval(77777ULL, kB, true, true, false, "v72");
    const std::vector<int> buckets = {kB};
    pool.prepare_cohort_initial(0, buckets, buckets);

    std::array<std::int32_t, kB> lanes8 = {0, 1, 2, 3, 4, 5, 6, 7};
    std::array<std::int32_t, kB> snap_ids8 = {0, 1, 2, 3, 4, 5, 6, 7};
    std::array<std::int32_t, kB> snap_quad{};
    std::array<std::int32_t, kB> snap_dir{};
    std::array<std::int32_t, kB> snap_seat{};
    std::array<std::int32_t, kB> tick15_forced_act{};
    tick15_forced_act.fill(-1);
    bool snapped = false;

    auto run_to_done = [&](bool capture_at_snap_tick) -> int {
        std::vector<std::int32_t> h_idx(kB, 0);
        std::vector<std::int32_t> o_idx(kB, 0);
        int t = 0;
        for (; t < 8000; ++t) {
            const ExtCohort& coh = pool.cohort(0);
            if (coh.cohort_done) {
                break;
            }
            const bool do_snap = capture_at_snap_tick && (t == kSnapTick);
            if (do_snap) {
                for (int g = 0; g < kB; ++g) {
                    const auto gu = static_cast<std::size_t>(g);
                    snap_quad[gu] = coh.lane_quad[gu];
                    snap_dir[gu] = coh.lane_dir[gu];
                    snap_seat[gu] = coh.lane_seat[gu];
                    tick15_forced_act[gu] = coh.lane_action[gu];
                }
                pool.save_hanchan_snaps(0, lanes8.data(), snap_ids8.data(), kB);
                snapped = true;
            }
            for (int slot = 0; slot < coh.n_hero; ++slot) {
                const auto su = static_cast<std::size_t>(slot);
                const int g = coh.hero_nn_lanes[su];
                const auto gu = static_cast<std::size_t>(g);
                const int lc = coh.hero_legal_counts.ptr[su];
                const int ci = ext_test_pick_det_cand_idx(
                    coh.states[gu],
                    coh.hero_cand_actions.data() + su * 32U,
                    lc
                );
                h_idx[su] = ci;
                if (do_snap && lc > 0) {
                    tick15_forced_act[gu] =
                        coh.hero_cand_actions[su * 32U + static_cast<std::size_t>(ci)];
                }
            }
            for (int slot = 0; slot < coh.n_opp; ++slot) {
                const auto su = static_cast<std::size_t>(slot);
                const int g = coh.opp_nn_lanes[su];
                const auto gu = static_cast<std::size_t>(g);
                const int lc = coh.opp_v72_legal_counts.ptr[su];
                const int ci = ext_test_pick_det_cand_idx(
                    coh.states[gu],
                    coh.opp_v72_cand_actions.data() + su * 32U,
                    lc
                );
                o_idx[su] = ci;
                if (do_snap && lc > 0) {
                    tick15_forced_act[gu] =
                        coh.opp_v72_cand_actions[su * 32U + static_cast<std::size_t>(ci)];
                }
            }
            pool.step_and_prepare_indexed(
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
        return t;
    };

    const int base_ticks = run_to_done(true);
    if (!snapped || !pool.cohort(0).cohort_done) {
        std::fprintf(
            stderr,
            "FAIL[TEST 39]: baseline did not finish cleanly (snapped=%d ticks=%d)\n",
            static_cast<int>(snapped),
            base_ticks
        );
        return false;
    }
    const ExtCohortTerminalResults base_res = pool.get_cohort_terminal_results(0);
    for (int g = 0; g < kB; ++g) {
        const auto gu = static_cast<std::size_t>(g);
        if (base_res.terminated[gu] != 1U || base_res.lane_step_count[gu] <= kSnapTick) {
            std::fprintf(
                stderr,
                "FAIL[TEST 39]: baseline lane %d invalid terminal state (term=%u steps=%d)\n",
                g,
                static_cast<unsigned int>(base_res.terminated[gu]),
                base_res.lane_step_count[gu]
            );
            return false;
        }
    }

    // Resume A: exact restore of all 8 snapshots without forced first action.
    pool.load_hanchan_snaps(0, snap_ids8.data(), kB, nullptr, 0, kB, kB);
    if (!pool.disable_refill()) {
        std::fprintf(
            stderr,
            "FAIL[TEST 39]: disable_refill not enabled after load_hanchan_snaps\n"
        );
        return false;
    }
    const int res_a_ticks = run_to_done(false);
    const ExtCohortTerminalResults res_a = pool.get_cohort_terminal_results(0);
    int exact_a = 0;
    int meta_mm = 0;
    for (int g = 0; g < kB; ++g) {
        const auto gu = static_cast<std::size_t>(g);
        bool match = (res_a.terminated[gu] == 1U && res_a.lane_step_count[gu] > 0);
        for (int p = 0; p < 4; ++p) {
            const auto idx = gu * 4U + static_cast<std::size_t>(p);
            if (res_a.rank4[idx] != base_res.rank4[idx] ||
                res_a.score4[idx] != base_res.score4[idx]) {
                match = false;
            }
        }
        if (match) {
            ++exact_a;
        }
        if (res_a.lane_quad[gu] != snap_quad[gu] || res_a.lane_dir[gu] != snap_dir[gu] ||
            res_a.lane_seat[gu] != snap_seat[gu]) {
            ++meta_mm;
        }
    }

    // Resume B: exact restore with `force_first_actions` matching tick-15 baseline actions.
    pool.load_hanchan_snaps(0, snap_ids8.data(), kB, tick15_forced_act.data(), kB, kB, kB);
    const int res_b_ticks = run_to_done(false);
    const ExtCohortTerminalResults res_b = pool.get_cohort_terminal_results(0);
    int exact_b = 0;
    for (int g = 0; g < kB; ++g) {
        const auto gu = static_cast<std::size_t>(g);
        bool match = (res_b.terminated[gu] == 1U && res_b.lane_step_count[gu] > 0);
        for (int p = 0; p < 4; ++p) {
            const auto idx = gu * 4U + static_cast<std::size_t>(p);
            if (res_b.rank4[idx] != base_res.rank4[idx] ||
                res_b.score4[idx] != base_res.score4[idx]) {
                match = false;
            }
        }
        if (match) {
            ++exact_b;
        }
    }

    // Resume C: partial batch (count = 4 < B = 8) ensures inactive tail lanes [4..7] stay idle.
    pool.load_hanchan_snaps(0, snap_ids8.data(), 4, nullptr, 0, 4, 4);
    (void)run_to_done(false);
    const ExtCohortTerminalResults res_c = pool.get_cohort_terminal_results(0);
    int exact_c = 0;
    int tail_mm = 0;
    for (int g = 0; g < 4; ++g) {
        const auto gu = static_cast<std::size_t>(g);
        bool match = (res_c.terminated[gu] == 1U && res_c.lane_step_count[gu] > 0);
        for (int p = 0; p < 4; ++p) {
            const auto idx = gu * 4U + static_cast<std::size_t>(p);
            if (res_c.rank4[idx] != base_res.rank4[idx] ||
                res_c.score4[idx] != base_res.score4[idx]) {
                match = false;
            }
        }
        if (match) {
            ++exact_c;
        }
    }
    for (int g = 4; g < kB; ++g) {
        const auto gu = static_cast<std::size_t>(g);
        if (res_c.terminated[gu] != 1U || res_c.lane_quad[gu] != -1 ||
            res_c.lane_step_count[gu] != 0) {
            ++tail_mm;
        }
    }

    pool.clear_hanchan_snaps();
    const bool clear_throws = expect_throws<std::out_of_range>(
        [&]() {
            pool.load_hanchan_snaps(0, snap_ids8.data(), 1, nullptr, 0, kB, kB);
        },
        "load_hanchan_snaps after clear_hanchan_snaps"
    );

    // Verify `epsilon_force_max_bucket` forces early-kyoku low-event Epsilon-760 cohorts
    // (c0 > 0, c1 == 0, c2 == 0) onto Bucket 2 with zero straggler split.
    const bool eps_fmb_default = pool.epsilon_force_max_bucket();
    pool.reset_ext_eval(77777ULL, kB, true, true, false, "epsilon760", -1, 1);
    pool.prepare_cohort_initial(0, buckets, buckets);
    const int eps_n_opp_dyn = pool.cohort(0).n_opp;
    const int eps_b_dyn = pool.cohort(0).eps_active_bucket;
    pool.set_epsilon_force_max_bucket(true);
    pool.reset_ext_eval(77777ULL, kB, true, true, false, "epsilon760", -1, 1);
    pool.prepare_cohort_initial(0, buckets, buckets);
    const ExtCohort& eps_coh = pool.cohort(0);
    const bool eps_fmb_ok = !eps_fmb_default && pool.epsilon_force_max_bucket() &&
        eps_n_opp_dyn > 0 && eps_b_dyn == 0 && eps_coh.n_opp > 0 &&
        eps_coh.eps_active_bucket == 2 && eps_coh.n_opp_strag == 0 &&
        eps_coh.eps_strag_bucket == -1 && eps_coh.n_opp_main == eps_coh.n_opp;

    std::printf(
        "[TEST 39] ExtEvalPool hanchan_snap_exact_resume OK: "
        "exact_resume=%d/8 exact_forced=%d/8 partial4=%d/4 tail_mm=%d meta_mm=%d "
        "ticks=(base=%d,resA=%d,resB=%d) eps_fmb=(dyn=%d,forced=%d,n_opp=%d,strag=%d,sb=%d)\n",
        exact_a,
        exact_b,
        exact_c,
        tail_mm,
        meta_mm,
        base_ticks,
        res_a_ticks,
        res_b_ticks,
        eps_b_dyn,
        eps_coh.eps_active_bucket,
        eps_coh.n_opp,
        eps_coh.n_opp_strag,
        eps_coh.eps_strag_bucket
    );
    if (exact_a != kB || exact_b != kB || exact_c != 4 || tail_mm != 0 || meta_mm != 0 ||
        pool.hanchan_snap_count() != 0 || !clear_throws || !eps_fmb_ok) {
        std::fprintf(stderr, "FAIL[TEST 39]: hanchan_snap_exact_resume check failed!\n");
        return false;
    }
    return true;
}

}  // namespace hydra3_tpu_tests::mahcu_tpu_host
