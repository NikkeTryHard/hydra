#include "tests/joint_dfa_sampler_host/host_tests.hpp"

namespace hydra3_tpu_tests::joint_dfa_sampler_host {

bool test_8_wave41a_lean_conformance_regressions() {
    // (8a) [P0-1] (+inf) * 0.0 = NaN in backward_marginals & prepare_scarcity_plan:
    // Construct a table where isolated +250 faces form unreachable (+inf) Chiitoi partial
    // paths when allow_chiitoi=false (and when rc_o=10 on UnifiedTenpaiDfaWorkspace), while
    // accepting standard tenpai hands use <= 2 of those faces + remaining -50 souzu faces.
    {
        JointTableSpec spec{};
        for (int f = 0; f < kTileFaces; ++f) {
            spec.supply[static_cast<std::size_t>(f)] = 0U;
        }
        static constexpr int kHiFaces[7] = {0, 3, 6, 9, 12, 15, 27};
        for (const int f : kHiFaces) {
            spec.supply[static_cast<std::size_t>(f)] = 2U;
        }
        for (int f = 18; f <= 26; ++f) {
            spec.supply[static_cast<std::size_t>(f)] = 3U;
        }
        for (int i = 0; i < kOpponents; ++i) {
            const auto si = static_cast<std::size_t>(i);
            spec.seats[si].rc_o = (i == 2) ? 13 : 4;
            spec.seats[si].tenpai_required = (i == 2);
            spec.seats[si].allow_chiitoi = false;
            spec.seats[si].allow_kokushi = false;
            for (int f = 0; f < kTileFaces; ++f) {
                spec.seats[si].theta[static_cast<std::size_t>(f)] = -50.0;
            }
            for (const int f : kHiFaces) {
                // Valid 4-tile shanpon + 9 souzu has per-suit log weights +/-526 (finite in f64),
                // while dead 6-tile Chiitoi branch (11m 44m 77m) reaches exp(+789) == +inf!
                spec.seats[si].theta[static_cast<std::size_t>(f)] = 140.0;
            }
        }

        SeatModelWorkspace sws;
        if (!sws.prepare(spec.seats[2], spec.supply.data(), true) || !sws.has_valid_hand() ||
            !std::isfinite(sws.log_z_total())) {
            std::fprintf(stderr, "FAIL: Test 8a MarkedGenbutsuWorkspace prepare failed\n");
            return false;
        }
        double mu_marked[kTileFaces] = {};
        if (!sws.compute_face_marginals(mu_marked)) {
            std::fprintf(stderr, "FAIL: Test 8a MarkedGenbutsuWorkspace marginals failed\n");
            return false;
        }
        double sum_marked = 0.0;
        for (int f = 0; f < kTileFaces; ++f) {
            if (!std::isfinite(mu_marked[f]) || mu_marked[f] < -1.0e-12 ||
                mu_marked[f] >
                    static_cast<double>(spec.supply[static_cast<std::size_t>(f)]) + 1.0e-9) {
                std::fprintf(
                    stderr,
                    "FAIL: Test 8a MarkedGenbutsuWorkspace non-finite/oob marginal f=%d mu=%.6g\n",
                    f,
                    mu_marked[f]
                );
                return false;
            }
            sum_marked += mu_marked[f];
        }
        if (std::fabs(sum_marked - 13.0) > 1.0e-7) {
            std::fprintf(
                stderr,
                "FAIL: Test 8a MarkedGenbutsuWorkspace marginal sum=%.9f != 13\n",
                sum_marked
            );
            return false;
        }

        JointDfaWorkspace jws;
        ScarcityPlan plan;
        if (!hydra3::v8_joint_dfa::prepare_scarcity_plan(spec, jws, plan) || !plan.valid) {
            std::fprintf(stderr, "FAIL: Test 8a prepare_scarcity_plan failed\n");
            return false;
        }
        for (int f = 0; f < kTileFaces; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            if (!std::isfinite(plan.p2[fi]) || !std::isfinite(plan.p1[fi]) ||
                !std::isfinite(plan.mu_2[fi]) || !std::isfinite(plan.mu_1[fi])) {
                std::fprintf(stderr, "FAIL: Test 8a ScarcityPlan non-finite entry at f=%d\n", f);
                return false;
            }
        }

        // Same (+inf) * 0.0 trigger on fast LayeredDfaTable::backward_marginals (rc_o=10,
        // where Chiitoi is disabled and 2*1m + 2*4m overflows forward DP on a dead branch).
        SeatSpec fast_spec{};
        fast_spec.rc_o = 10;
        fast_spec.tenpai_required = true;
        for (int f = 0; f < kTileFaces; ++f) {
            fast_spec.theta[static_cast<std::size_t>(f)] = -50.0;
        }
        for (const int f : kHiFaces) {
            fast_spec.theta[static_cast<std::size_t>(f)] = 140.0;
        }
        if (!sws.prepare(fast_spec, spec.supply.data(), true) || !sws.has_valid_hand() ||
            !std::isfinite(sws.log_z_total())) {
            std::fprintf(
                stderr,
                "FAIL: Test 8a UnifiedTenpaiDfaWorkspace rc_o=10 prepare failed\n"
            );
            return false;
        }
        double mu_fast[kTileFaces] = {};
        if (!sws.compute_face_marginals(mu_fast)) {
            std::fprintf(stderr, "FAIL: Test 8a UnifiedTenpaiDfaWorkspace marginals failed\n");
            return false;
        }
        double sum_fast = 0.0;
        for (int f = 0; f < kTileFaces; ++f) {
            if (!std::isfinite(mu_fast[f]) || mu_fast[f] < -1.0e-12) {
                std::fprintf(
                    stderr,
                    "FAIL: Test 8a UnifiedTenpaiDfaWorkspace non-finite marginal f=%d mu=%.6g\n",
                    f,
                    mu_fast[f]
                );
                return false;
            }
            sum_fast += mu_fast[f];
        }
        if (std::fabs(sum_fast - 10.0) > 1.0e-7) {
            std::fprintf(
                stderr,
                "FAIL: Test 8a UnifiedTenpaiDfaWorkspace marginal sum=%.9f != 10\n",
                sum_fast
            );
            return false;
        }
    }

    // (8b) [P1-1] shift_theta_to_odds premature truncation (theta=+1000 unusable tile vs -400
    // usable tenpai tiles): exact fallback to log-space MarkedGenbutsuWorkspace in both
    // SeatModelWorkspace::prepare and oneshot_filtered_gibbs_seat_step.
    {
        std::array<u8, kTileFaces> avail{};
        avail[18] = 3U;
        avail[20] = 3U;
        avail[22] = 3U;
        avail[24] = 2U;
        avail[26] = 2U;
        avail[27] = 1U;  // Strictly unusable in any 13-tile tenpai hand under this supply.

        SeatSpec s{};
        s.rc_o = 13;
        s.tenpai_required = true;
        s.genbutsu_mask = 0ULL;
        s.allow_chiitoi = true;
        s.allow_kokushi = true;
        for (int f = 0; f < kTileFaces; ++f) {
            s.theta[static_cast<std::size_t>(f)] = -400.0;
        }
        s.theta[27] = 1000.0;

        SeatModelWorkspace sws;
        if (!sws.prepare(s, avail.data(), true) || !sws.has_valid_hand()) {
            std::fprintf(
                stderr,
                "FAIL: Test 8b SeatModelWorkspace failed on theta=+1000/-400 span>1200\n"
            );
            return false;
        }
        if (std::fabs(sws.log_z_total() - (-5200.0)) > 1.0e-9) {
            std::fprintf(
                stderr,
                "FAIL: Test 8b log_z_total=%.6f expected -5200.0\n",
                sws.log_z_total()
            );
            return false;
        }
        double mu[kTileFaces] = {};
        if (!sws.compute_face_marginals(mu) || std::fabs(mu[18] - 3.0) > 1.0e-9 ||
            std::fabs(mu[20] - 3.0) > 1.0e-9 || std::fabs(mu[22] - 3.0) > 1.0e-9 ||
            std::fabs(mu[24] - 2.0) > 1.0e-9 || std::fabs(mu[26] - 2.0) > 1.0e-9 ||
            std::fabs(mu[27]) > 1.0e-12) {
            std::fprintf(stderr, "FAIL: Test 8b marginals mismatch on theta=+1000/-400\n");
            return false;
        }
        u64 rng = 0x51A7BEEF12345678ULL;
        u8 h_out[kTileFaces] = {};
        if (!sws.sample(rng, h_out, nullptr) || h_out[18] != 3U || h_out[20] != 3U ||
            h_out[22] != 3U || h_out[24] != 2U || h_out[26] != 2U || h_out[27] != 0U) {
            std::fprintf(stderr, "FAIL: Test 8b sample mismatch on theta=+1000/-400\n");
            return false;
        }

        JointTableSpec jspec{};
        jspec.supply = avail;
        jspec.supply[0] = 2U;
        jspec.supply[1] = 2U;
        jspec.seats[0] = s;
        jspec.seats[1].rc_o = 1;
        jspec.seats[1].tenpai_required = false;
        jspec.seats[2].rc_o = 1;
        jspec.seats[2].tenpai_required = false;

        JointWorldSample st{};
        st.valid = true;
        st.seq_stats_valid = true;
        st.log_q_seq = -1.25;
        st.hands[0][18] = 3U;
        st.hands[0][20] = 3U;
        st.hands[0][22] = 3U;
        st.hands[0][24] = 2U;
        st.hands[0][26] = 2U;
        st.hands[1][0] = 1U;
        st.hands[2][1] = 1U;
        st.wall[0] = 1U;
        st.wall[1] = 1U;
        st.wall[27] = 1U;

        JointDfaWorkspace jws;
        bool acc = false;
        if (!hydra3::v8_joint_dfa::oneshot_filtered_gibbs_seat_step(jspec, 0, jws, rng, st, &acc) ||
            !acc) {
            std::fprintf(
                stderr,
                "FAIL: Test 8b oneshot_filtered_gibbs_seat_step failed on theta=+1000/-400\n"
            );
            return false;
        }
        if (st.seq_stats_valid || std::isfinite(st.log_q_seq)) {
            std::fprintf(
                stderr,
                "FAIL: Test 8b oneshot_filtered_gibbs_seat_step left stale log_q_seq=%.6g\n",
                st.log_q_seq
            );
            return false;
        }
    }

    // (8c) [P2-1] theta=+1e308 bag/seat non-finite log_z_total guard + stale log_q_seq cleared
    // on gibbs_update_seat_hand_vs_wall and oneshot_filtered_gibbs_seat_step (bag & tenpai).
    {
        std::array<u8, kTileFaces> avail{};
        for (int f = 0; f < 16; ++f) {
            avail[static_cast<std::size_t>(f)] = 4U;
        }
        std::array<double, kTileFaces> huge_th{};
        huge_th.fill(1.0e308);

        hydra3::v8_joint_dfa::UnconstrainedBagWorkspace bws;
        if (bws.prepare(13, avail.data(), huge_th, true) || bws.has_valid_hand() ||
            std::isfinite(bws.log_z_total())) {
            std::fprintf(
                stderr,
                "FAIL: Test 8c UnconstrainedBagWorkspace accepted theta=+1e308 (log_z=%.6g)\n",
                bws.log_z_total()
            );
            return false;
        }

        SeatSpec huge_seat{};
        huge_seat.rc_o = 13;
        huge_seat.tenpai_required = true;
        huge_seat.theta = huge_th;
        SeatModelWorkspace sws;
        if (sws.prepare(huge_seat, avail.data(), true) || sws.has_valid_hand() ||
            std::isfinite(sws.log_z_total())) {
            std::fprintf(stderr, "FAIL: Test 8c SeatModelWorkspace fast accepted theta=+1e308\n");
            return false;
        }
        huge_seat.allow_chiitoi = false;
        if (sws.prepare(huge_seat, avail.data(), true) || sws.has_valid_hand() ||
            std::isfinite(sws.log_z_total())) {
            std::fprintf(stderr, "FAIL: Test 8c SeatModelWorkspace marked accepted theta=+1e308\n");
            return false;
        }

        JointTableSpec spec{};
        for (int f = 0; f < 18; ++f) {
            spec.supply[static_cast<std::size_t>(f)] = 2U;
        }
        for (int i = 0; i < kOpponents; ++i) {
            spec.seats[static_cast<std::size_t>(i)].rc_o = 4;
            spec.seats[static_cast<std::size_t>(i)].tenpai_required = (i == 0);
        }
        JointDfaWorkspace jws;
        u64 rng = 0xDEADBEEF41A00001ULL;
        JointWorldSample st{};
        if (!hydra3::v8_joint_dfa::sample_3seat_sequential(spec, jws, rng, st) ||
            !st.seq_stats_valid || !std::isfinite(st.log_q_seq)) {
            std::fprintf(stderr, "FAIL: Test 8c baseline sequential sample failed\n");
            return false;
        }
        if (!hydra3::v8_joint_dfa::gibbs_update_seat_hand_vs_wall(spec, 0, jws, rng, st) ||
            st.seq_stats_valid || std::isfinite(st.log_q_seq)) {
            std::fprintf(
                stderr,
                "FAIL: Test 8c gibbs_update_seat_hand_vs_wall left stale log_q_seq=%.6g\n",
                st.log_q_seq
            );
            return false;
        }
        if (!hydra3::v8_joint_dfa::sample_3seat_sequential(spec, jws, rng, st) ||
            !st.seq_stats_valid || !std::isfinite(st.log_q_seq)) {
            std::fprintf(stderr, "FAIL: Test 8c second sequential sample failed\n");
            return false;
        }
        bool acc_bag = false;
        if (!hydra3::v8_joint_dfa::oneshot_filtered_gibbs_seat_step(
                spec,
                1,
                jws,
                rng,
                st,
                &acc_bag
            ) ||
            !acc_bag || st.seq_stats_valid || std::isfinite(st.log_q_seq)) {
            std::fprintf(
                stderr,
                "FAIL: Test 8c oneshot_filtered_gibbs_seat_step (bag) left stale log_q_seq=%.6g\n",
                st.log_q_seq
            );
            return false;
        }
    }

    std::printf(
        "[TEST 8] Wave-41A Lean-conformance regressions (P0-1 +inf*0, P1-1 span>1200, "
        "P2-1 +1e308/stale log_q_seq) OK\n"
    );
    return true;
}

}  // namespace hydra3_tpu_tests::joint_dfa_sampler_host
