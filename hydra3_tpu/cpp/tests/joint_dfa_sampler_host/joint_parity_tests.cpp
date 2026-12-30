#include "tests/joint_dfa_sampler_host/host_tests.hpp"

namespace hydra3_tpu_tests::joint_dfa_sampler_host {

bool run_joint_parity_case(
    const char* name,
    const mahcu::Tables& tb,
    const JointTableSpec& spec,
    bool test_gibbs_tv,
    bool expect_dead_ends,
    u64& rng
) {
    // 1. Brute-force enumerate all conserved 3-seat worlds.
    std::vector<BruteWorld> worlds;
    std::unordered_map<WorldKey, std::size_t, WorldKeyHash> world_to_idx;

    const auto h0_list = enumerate_valid_hands(tb, spec.seats[0], spec.supply.data());
    for (const auto& h0 : h0_list) {
        std::array<u8, kTileFaces> r1{};
        for (int f = 0; f < kTileFaces; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            r1[fi] = static_cast<u8>(spec.supply[fi] - h0[fi]);
        }
        const auto h1_list = enumerate_valid_hands(tb, spec.seats[1], r1.data());
        for (const auto& h1 : h1_list) {
            std::array<u8, kTileFaces> r2{};
            for (int f = 0; f < kTileFaces; ++f) {
                const auto fi = static_cast<std::size_t>(f);
                r2[fi] = static_cast<u8>(r1[fi] - h1[fi]);
            }
            const auto h2_list = enumerate_valid_hands(tb, spec.seats[2], r2.data());
            for (const auto& h2 : h2_list) {
                BruteWorld bw;
                bw.key.hands[0] = h0;
                bw.key.hands[1] = h1;
                bw.key.hands[2] = h2;
                double log_mult = 0.0;
                double log_pot = 0.0;
                for (int f = 0; f < kTileFaces; ++f) {
                    const auto fi = static_cast<std::size_t>(f);
                    const u8 c = spec.supply[fi];
                    const u8 w = static_cast<u8>(r2[fi] - h2[fi]);
                    bw.wall[fi] = w;
                    log_mult += hydra3::v8_joint_dfa::detail::kLogFact[c] -
                        hydra3::v8_joint_dfa::detail::kLogFact[w] -
                        hydra3::v8_joint_dfa::detail::kLogFact[h0[fi]] -
                        hydra3::v8_joint_dfa::detail::kLogFact[h1[fi]] -
                        hydra3::v8_joint_dfa::detail::kLogFact[h2[fi]];
                    log_pot += static_cast<double>(h0[fi]) * spec.seats[0].theta[fi] +
                        static_cast<double>(h1[fi]) * spec.seats[1].theta[fi] +
                        static_cast<double>(h2[fi]) * spec.seats[2].theta[fi];
                }
                bw.log_gamma = log_mult + log_pot;
                bw.gamma = std::exp(bw.log_gamma);
                world_to_idx.emplace(bw.key, worlds.size());
                worlds.push_back(bw);
            }
        }
    }
    if (worlds.empty()) {
        std::fprintf(stderr, "FAIL[1/%s]: enumerated 0 valid worlds\n", name);
        return false;
    }

    double z_joint = 0.0;
    for (const BruteWorld& bw : worlds) {
        z_joint += bw.gamma;
    }
    double brute_marg[kOpponents][kTileFaces] = {};
    for (BruteWorld& bw : worlds) {
        bw.exact_p = bw.gamma / z_joint;
        for (int i = 0; i < kOpponents; ++i) {
            const auto si = static_cast<std::size_t>(i);
            for (int f = 0; f < kTileFaces; ++f) {
                brute_marg[i][f] +=
                    bw.exact_p * static_cast<double>(bw.key.hands[si][static_cast<std::size_t>(f)]);
            }
        }
    }

    // 2. Verify Thm 71 & Thm 73(a)-(c) identities on EVERY single legal world to < 1e-12.
    JointDfaWorkspace ws;
    if (!ws.seat(1).prepare(spec.seats[1], spec.supply.data(), true) ||
        !ws.seat(2).prepare(spec.seats[2], spec.supply.data(), true)) {
        std::fprintf(stderr, "FAIL[1/%s]: upper-bound prepare failed\n", name);
        return false;
    }
    const double log_Z1_c = ws.seat(1).log_z_total();
    const double log_Z2_c = ws.seat(2).log_z_total();
    int total_supply = 0;
    for (int f = 0; f < kTileFaces; ++f) {
        total_supply += static_cast<int>(spec.supply[static_cast<std::size_t>(f)]);
    }
    const double log_U1 = std::min(
        log_Z1_c,
        hydra3::v8_joint_dfa::compute_esym_top_copies_log_bound(
            spec.seats[1],
            spec.supply,
            total_supply - spec.seats[0].rc_o
        )
    );
    const double log_U2 = std::min(
        log_Z2_c,
        hydra3::v8_joint_dfa::compute_esym_top_copies_log_bound(
            spec.seats[2],
            spec.supply,
            total_supply - spec.seats[0].rc_o - spec.seats[1].rc_o
        )
    );

    double max_ratio_err = 0.0;
    double sum_is_w = 0.0;
    double is_marg[kOpponents][kTileFaces] = {};
    double sum_qa_tight = 0.0;
    std::vector<double> qa_tight(worlds.size(), 0.0);

    for (std::size_t wi = 0U; wi < worlds.size(); ++wi) {
        const BruteWorld& bw = worlds[wi];
        const double lg = hydra3::v8_joint_dfa::eval_joint_log_target(spec, bw.key.hands);
        if (std::fabs(lg - bw.log_gamma) > 1.0e-12) {
            std::fprintf(
                stderr,
                "FAIL[1/%s]: eval_joint_log_target mismatch %.15f vs %.15f\n",
                name,
                lg,
                bw.log_gamma
            );
            return false;
        }
        JointWorldSample st{};
        if (!hydra3::v8_joint_dfa::eval_3seat_sequential_stats(spec, bw.key.hands, ws, st)) {
            std::fprintf(stderr, "FAIL[1/%s]: eval_3seat_sequential_stats failed\n", name);
            return false;
        }
        const double lhs = bw.log_gamma - st.log_q_seq;
        const double rhs = st.log_Z0_c + st.log_Z1_r1 + st.log_Z2_r2;
        const double err = std::fabs(lhs - rhs);
        if (err > max_ratio_err) {
            max_ratio_err = err;
        }
        if (std::fabs(st.log_weight - rhs) > 1.0e-13 ||
            std::fabs(st.log_R - (st.log_Z1_r1 + st.log_Z2_r2)) > 1.0e-13) {
            std::fprintf(stderr, "FAIL[1/%s]: log_weight/log_R consistency error\n", name);
            return false;
        }
        if (st.log_Z1_r1 > log_U1 + 1.0e-11 || st.log_Z2_r2 > log_U2 + 1.0e-11) {
            std::fprintf(
                stderr,
                "FAIL[1/%s]: upper bound violated Z1=%.9f U1=%.9f Z2=%.9f U2=%.9f\n",
                name,
                st.log_Z1_r1,
                log_U1,
                st.log_Z2_r2,
                log_U2
            );
            return false;
        }

        const double q_h = std::exp(st.log_q_seq);
        const double w_is = q_h * std::exp(st.log_weight);
        sum_is_w += w_is;
        for (int i = 0; i < kOpponents; ++i) {
            const auto si = static_cast<std::size_t>(i);
            for (int f = 0; f < kTileFaces; ++f) {
                is_marg[i][f] +=
                    w_is * static_cast<double>(bw.key.hands[si][static_cast<std::size_t>(f)]);
            }
        }
        const double a_tight = std::exp((st.log_Z1_r1 - log_U1) + (st.log_Z2_r2 - log_U2));
        qa_tight[wi] = q_h * a_tight;
        sum_qa_tight += qa_tight[wi];
    }

    const double is_z_rel_err = std::fabs(sum_is_w - z_joint) / z_joint;
    double max_is_marg_err = 0.0;
    for (int i = 0; i < kOpponents; ++i) {
        for (int f = 0; f < kTileFaces; ++f) {
            const double err = std::fabs((is_marg[i][f] / sum_is_w) - brute_marg[i][f]);
            if (err > max_is_marg_err) {
                max_is_marg_err = err;
            }
        }
    }
    double max_rej_exact_err = 0.0;
    for (std::size_t wi = 0U; wi < worlds.size(); ++wi) {
        const double err = std::fabs((qa_tight[wi] / sum_qa_tight) - worlds[wi].exact_p);
        if (err > max_rej_exact_err) {
            max_rej_exact_err = err;
        }
    }
    if (max_ratio_err > 1.0e-12 || is_z_rel_err > 1.0e-12 || max_is_marg_err > 1.0e-12 ||
        max_rej_exact_err > 1.0e-12) {
        std::fprintf(
            stderr,
            "FAIL[1/%s]: exact identity errs ratio=%.3e z_rel=%.3e is_marg=%.3e rej_p=%.3e\n",
            name,
            max_ratio_err,
            is_z_rel_err,
            max_is_marg_err,
            max_rej_exact_err
        );
        return false;
    }

    // 3. Empirical TV checks @ 150,000 samples: Global Rejection, Independent MH, Blocked Gibbs.
    constexpr int kSamples = 150000;
    std::vector<u64> counts_rej(worlds.size(), 0ULL);
    u64 total_rej_attempts = 0ULL;
    u64 total_rej_deads = 0ULL;
    for (int s = 0; s < kSamples; ++s) {
        RejectionSampleResult rr{};
        if (!hydra3::v8_joint_dfa::sample_3seat_exact_rejection(
                spec,
                ws,
                rng,
                rr,
                100000ULL,
                true
            ) ||
            !check_world_conserved(spec, rr.sample, tb)) {
            std::fprintf(stderr, "FAIL[1/%s]: exact rejection failed at s=%d\n", name, s);
            return false;
        }
        total_rej_attempts += rr.attempts;
        total_rej_deads += rr.dead_ends;
        WorldKey wk;
        wk.hands = rr.sample.hands;
        const auto it = world_to_idx.find(wk);
        if (it == world_to_idx.end()) {
            std::fprintf(stderr, "FAIL[1/%s]: rejection produced unknown world\n", name);
            return false;
        }
        ++counts_rej[it->second];
    }
    if (expect_dead_ends && total_rej_deads == 0ULL) {
        std::fprintf(stderr, "FAIL[1/%s]: expected sequential dead ends > 0\n", name);
        return false;
    }

    double tv_rej = 0.0;
    for (std::size_t wi = 0U; wi < worlds.size(); ++wi) {
        const double emp = static_cast<double>(counts_rej[wi]) / static_cast<double>(kSamples);
        tv_rej += 0.5 * std::fabs(emp - worlds[wi].exact_p);
    }

    // Independent MH chain (200 burn-in + 50,000 steps).
    JointWorldSample mh_state{};
    for (int init = 0; init < 1000 && !mh_state.valid; ++init) {
        hydra3::v8_joint_dfa::sample_3seat_sequential(spec, ws, rng, mh_state);
    }
    if (!check_world_conserved(spec, mh_state, tb)) {
        std::fprintf(stderr, "FAIL[1/%s]: MH init failed\n", name);
        return false;
    }
    for (int b = 0; b < 200; ++b) {
        hydra3::v8_joint_dfa::indep_mh_3seat_step(spec, ws, rng, mh_state);
    }
    std::vector<u64> counts_mh(worlds.size(), 0ULL);
    u64 mh_accepts = 0ULL;
    for (int s = 0; s < kSamples; ++s) {
        if (hydra3::v8_joint_dfa::indep_mh_3seat_step(spec, ws, rng, mh_state)) {
            ++mh_accepts;
        }
        if (!check_world_conserved(spec, mh_state, tb)) {
            std::fprintf(stderr, "FAIL[1/%s]: MH conservation violated\n", name);
            return false;
        }
        WorldKey wk;
        wk.hands = mh_state.hands;
        const auto it = world_to_idx.find(wk);
        if (it == world_to_idx.end()) {
            std::fprintf(stderr, "FAIL[1/%s]: MH produced unknown world\n", name);
            return false;
        }
        ++counts_mh[it->second];
    }
    double tv_mh = 0.0;
    for (std::size_t wi = 0U; wi < worlds.size(); ++wi) {
        const double emp = static_cast<double>(counts_mh[wi]) / static_cast<double>(kSamples);
        tv_mh += 0.5 * std::fabs(emp - worlds[wi].exact_p);
    }

    // Blocked Hand-vs-Wall Gibbs (or Hybrid Gibbs + IM on disconnected-support tables).
    JointWorldSample g_state = mh_state;
    for (int b = 0; b < 200; ++b) {
        hydra3::v8_joint_dfa::gibbs_sweep_hand_vs_wall(spec, ws, rng, g_state, true);
        if (!test_gibbs_tv) {
            hydra3::v8_joint_dfa::indep_mh_3seat_step(spec, ws, rng, g_state);
        }
    }
    std::vector<u64> counts_gibbs(worlds.size(), 0ULL);
    for (int s = 0; s < kSamples; ++s) {
        if (!hydra3::v8_joint_dfa::gibbs_sweep_hand_vs_wall(spec, ws, rng, g_state, true) ||
            !check_world_conserved(spec, g_state, tb)) {
            std::fprintf(stderr, "FAIL[1/%s]: Gibbs conservation violated\n", name);
            return false;
        }
        if (!test_gibbs_tv) {
            hydra3::v8_joint_dfa::indep_mh_3seat_step(spec, ws, rng, g_state);
        }
        WorldKey wk;
        wk.hands = g_state.hands;
        const auto it = world_to_idx.find(wk);
        if (it == world_to_idx.end()) {
            std::fprintf(stderr, "FAIL[1/%s]: Gibbs produced unknown world\n", name);
            return false;
        }
        ++counts_gibbs[it->second];
    }
    double tv_gibbs = 0.0;
    for (std::size_t wi = 0U; wi < worlds.size(); ++wi) {
        const double emp = static_cast<double>(counts_gibbs[wi]) / static_cast<double>(kSamples);
        tv_gibbs += 0.5 * std::fabs(emp - worlds[wi].exact_p);
    }

    if (tv_rej >= 0.015 || tv_mh >= 0.015 || tv_gibbs >= 0.015) {
        std::fprintf(
            stderr,
            "FAIL[1/%s]: TV threshold (>=0.015) exceeded rej=%.5f mh=%.5f %s=%.5f\n",
            name,
            tv_rej,
            tv_mh,
            test_gibbs_tv ? "gibbs" : "hybrid",
            tv_gibbs
        );
        return false;
    }

    const double rej_acc_pct =
        100.0 * static_cast<double>(kSamples) / static_cast<double>(total_rej_attempts);
    const double mh_acc_pct =
        100.0 * static_cast<double>(mh_accepts) / static_cast<double>(kSamples);
    std::printf(
        "PASS[1/%s]: M=%zu worlds | ratio_err=%.2e is_marg_err=%.2e | "
        "TV(rej=%.5f acc=%.1f%% dead=%llu, mh=%.5f acc=%.1f%%, %s=%.5f)\n",
        name,
        worlds.size(),
        max_ratio_err,
        max_is_marg_err,
        tv_rej,
        rej_acc_pct,
        static_cast<unsigned long long>(total_rej_deads),
        tv_mh,
        mh_acc_pct,
        test_gibbs_tv ? "gibbs" : "hybrid",
        tv_gibbs
    );
    return true;
}

bool test_1_exact_bruteforce_joint_parity(const mahcu::Tables& tb) {
    u64 rng = 0x1A2B3C4D5E6F7788ULL;

    // Case 1A: All-tenpai conserved table (rc = 4T, 1T, 1T; wall = 3; M = 69).
    JointTableSpec spec_a;
    spec_a.supply[0] = 3U;
    spec_a.supply[1] = 3U;
    spec_a.supply[2] = 3U;
    spec_a.seats[0].rc_o = 4;
    spec_a.seats[1].rc_o = 1;
    spec_a.seats[2].rc_o = 1;
    spec_a.seats[0].theta[0] = 0.65;
    spec_a.seats[0].theta[1] = -0.35;
    spec_a.seats[0].theta[2] = 0.15;
    spec_a.seats[1].theta[0] = -0.50;
    spec_a.seats[1].theta[1] = 0.70;
    spec_a.seats[1].theta[2] = 0.10;
    spec_a.seats[2].theta[0] = 0.25;
    spec_a.seats[2].theta[1] = -0.60;
    spec_a.seats[2].theta[2] = 0.80;
    if (!run_joint_parity_case("1A_all_tenpai_411", tb, spec_a, true, false, rng)) {
        return false;
    }

    // Case 1B: Mixed tenpai + unconstrained bag (rc = 4T, 2U, 1U; wall = 2; M = 87).
    JointTableSpec spec_b = spec_a;
    spec_b.seats[1].rc_o = 2;
    spec_b.seats[1].tenpai_required = false;
    spec_b.seats[2].rc_o = 1;
    spec_b.seats[2].tenpai_required = false;
    if (!run_joint_parity_case("1B_mixed_tenpai_bag_421", tb, spec_b, true, false, rng)) {
        return false;
    }

    // Case 1C: Genbutsu-constrained tenpai seat 0 (G0={3m}) + tenpai seats 1,2 (M = 52).
    JointTableSpec spec_c;
    spec_c.supply[1] = 2U;
    spec_c.supply[2] = 2U;
    spec_c.supply[3] = 2U;
    spec_c.supply[27] = 2U;
    spec_c.seats[0].rc_o = 4;
    spec_c.seats[0].genbutsu_mask = (1ULL << 2U);
    spec_c.seats[1].rc_o = 1;
    spec_c.seats[2].rc_o = 1;
    spec_c.seats[0].theta[1] = 0.45;
    spec_c.seats[0].theta[2] = -0.30;
    spec_c.seats[0].theta[3] = 0.55;
    spec_c.seats[0].theta[27] = -0.40;
    spec_c.seats[1].theta[1] = -0.25;
    spec_c.seats[1].theta[2] = 0.65;
    spec_c.seats[1].theta[3] = 0.15;
    spec_c.seats[1].theta[27] = 0.40;
    spec_c.seats[2].theta[1] = 0.30;
    spec_c.seats[2].theta[2] = -0.45;
    spec_c.seats[2].theta[3] = -0.20;
    spec_c.seats[2].theta[27] = 0.70;
    if (!run_joint_parity_case("1C_genbutsu_G3m_411", tb, spec_c, true, false, rng)) {
        return false;
    }

    // Case 1D: Sequential dead-end table (rc = 4T, 4T, 1T; M = 48; ~20% dead-ends).
    JointTableSpec spec_d;
    spec_d.supply[0] = 3U;
    spec_d.supply[27] = 3U;
    spec_d.supply[28] = 1U;
    spec_d.supply[29] = 1U;
    spec_d.supply[30] = 1U;
    spec_d.supply[31] = 1U;
    spec_d.seats[0].rc_o = 4;
    spec_d.seats[1].rc_o = 4;
    spec_d.seats[2].rc_o = 1;
    spec_d.seats[0].theta[0] = 0.40;
    spec_d.seats[0].theta[27] = -0.20;
    spec_d.seats[0].theta[28] = 0.35;
    spec_d.seats[0].theta[29] = -0.45;
    spec_d.seats[1].theta[0] = -0.30;
    spec_d.seats[1].theta[27] = 0.50;
    spec_d.seats[1].theta[30] = 0.40;
    spec_d.seats[1].theta[31] = -0.25;
    spec_d.seats[2].theta[28] = 0.60;
    spec_d.seats[2].theta[29] = -0.20;
    spec_d.seats[2].theta[30] = 0.15;
    spec_d.seats[2].theta[31] = -0.50;
    if (!run_joint_parity_case("1D_dead_ends_441", tb, spec_d, false, true, rng)) {
        return false;
    }
    return true;
}

}  // namespace hydra3_tpu_tests::joint_dfa_sampler_host
