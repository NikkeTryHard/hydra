#include "tests/joint_dfa_sampler_host/host_tests.hpp"

namespace hydra3_tpu_tests::joint_dfa_sampler_host {

bool run_scarcity_bruteforce_case(
    const char* name,
    const mahcu::Tables& tb,
    const JointTableSpec& spec,
    const std::array<u8, kOpponents>& order,
    bool test_pure_oneshot_gibbs,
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
        std::fprintf(stderr, "FAIL[5/%s]: enumerated 0 valid worlds\n", name);
        return false;
    }
    double z_joint = 0.0;
    for (const BruteWorld& bw : worlds) {
        z_joint += bw.gamma;
    }
    for (BruteWorld& bw : worlds) {
        bw.exact_p = bw.gamma / z_joint;
    }

    // 2. Prepare ScarcityPlan with certified max-sum deletion-budget envelope.
    JointDfaWorkspace ws;
    ScarcityPlan plan;
    if (!hydra3::v8_joint_dfa::prepare_scarcity_plan(spec, ws, plan, order, 0.05, true) ||
        !plan.valid || !plan.envelope_valid) {
        std::fprintf(stderr, "FAIL[5/%s]: prepare_scarcity_plan failed\n", name);
        return false;
    }

    // Compute untitled Z(c) acceptance rate for comparison.
    const auto u0 = static_cast<std::size_t>(order[0]);
    const auto u1 = static_cast<std::size_t>(order[1]);
    const auto u2 = static_cast<std::size_t>(order[2]);
    if (!ws.seat(0).prepare(spec.seats[u0], spec.supply.data(), true) ||
        !ws.seat(1).prepare(spec.seats[u1], spec.supply.data(), true) ||
        !ws.seat(2).prepare(spec.seats[u2], spec.supply.data(), true)) {
        std::fprintf(stderr, "FAIL[5/%s]: untitled prepare failed\n", name);
        return false;
    }
    const double untitled_denom =
        std::exp(ws.seat(0).log_z_total() + ws.seat(1).log_z_total() + ws.seat(2).log_z_total());
    const double untitled_exact_acc = z_joint / untitled_denom;
    const double tilted_exact_acc = z_joint / std::exp(plan.log_A0_c + plan.log_U1 + plan.log_U2);

    // 3. Verify Theorem 94 identity & Theorem 95 dominance on EVERY single legal world!
    double max_ratio_err = 0.0;
    double sum_is_w = 0.0;
    double sum_qa = 0.0;
    std::vector<double> qa(worlds.size(), 0.0);

    for (std::size_t wi = 0U; wi < worlds.size(); ++wi) {
        const BruteWorld& bw = worlds[wi];
        JointWorldSample st{};
        if (!hydra3::v8_joint_dfa::eval_3seat_scarcity_stats(spec, plan, bw.key.hands, ws, st)) {
            std::fprintf(stderr, "FAIL[5/%s]: eval_3seat_scarcity_stats failed\n", name);
            return false;
        }
        const double lhs = bw.log_gamma - st.log_q_seq;
        const double rhs = plan.log_A0_c + st.log_R;
        const double err = std::fabs(lhs - rhs);
        if (err > max_ratio_err) {
            max_ratio_err = err;
        }

        double log_phi1 = 0.0;
        double log_phi2 = 0.0;
        for (int f = 0; f < kTileFaces; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            log_phi1 += static_cast<double>(bw.key.hands[u0][fi]) * plan.log_p1[fi];
            log_phi2 +=
                static_cast<double>(bw.key.hands[u0][fi] + bw.key.hands[u1][fi]) * plan.log_p2[fi];
        }
        const double log_r1 = st.log_Z1_r1 - log_phi1;
        const double log_r2 = st.log_Z2_r2 - log_phi2;
        if (log_r1 > plan.log_U1 + 1.0e-11 || log_r2 > plan.log_U2 + 1.0e-11) {
            std::fprintf(
                stderr,
                "FAIL[5/%s]: certified max-sum envelope underestimated! r1=%.9f U1=%.9f r2=%.9f "
                "U2=%.9f\n",
                name,
                log_r1,
                plan.log_U1,
                log_r2,
                plan.log_U2
            );
            return false;
        }

        const double q_h = std::exp(st.log_q_seq);
        sum_is_w += q_h * std::exp(st.log_weight);
        const double a_h = std::exp((log_r1 - plan.log_U1) + (log_r2 - plan.log_U2));
        qa[wi] = q_h * a_h;
        sum_qa += qa[wi];
    }

    const double is_z_rel_err = std::fabs(sum_is_w - z_joint) / z_joint;
    double max_rej_p_err = 0.0;
    for (std::size_t wi = 0U; wi < worlds.size(); ++wi) {
        const double err = std::fabs((qa[wi] / sum_qa) - worlds[wi].exact_p);
        if (err > max_rej_p_err) {
            max_rej_p_err = err;
        }
    }
    if (max_ratio_err > 1.0e-12 || is_z_rel_err > 1.0e-12 || max_rej_p_err > 1.0e-12) {
        std::fprintf(
            stderr,
            "FAIL[5/%s]: tilted parity errs ratio=%.3e z_rel=%.3e rej_p=%.3e\n",
            name,
            max_ratio_err,
            is_z_rel_err,
            max_rej_p_err
        );
        return false;
    }

    // 4. Empirical TV checks @ 150,000 samples:
    //    (a) Scarcity-tilted exact rejection,
    //    (b) Scarcity-tilted IMH,
    //    (c) One-shot predicate-filtered Gibbs (or hybrid with scarcity IMH on disconnected 1D).
    constexpr int kSamples = 150000;
    std::vector<u64> counts_rej(worlds.size(), 0ULL);
    u64 total_rej_attempts = 0ULL;
    for (int s = 0; s < kSamples; ++s) {
        RejectionSampleResult rr{};
        if (!hydra3::v8_joint_dfa::sample_3seat_scarcity_exact_rejection(
                spec,
                plan,
                ws,
                rng,
                rr,
                100000ULL
            ) ||
            !check_world_conserved(spec, rr.sample, tb)) {
            std::fprintf(stderr, "FAIL[5/%s]: scarcity exact rejection failed at s=%d\n", name, s);
            return false;
        }
        total_rej_attempts += rr.attempts;
        WorldKey wk;
        wk.hands = rr.sample.hands;
        const auto it = world_to_idx.find(wk);
        if (it == world_to_idx.end()) {
            std::fprintf(stderr, "FAIL[5/%s]: scarcity rejection produced unknown world\n", name);
            return false;
        }
        ++counts_rej[it->second];
    }
    double tv_rej = 0.0;
    for (std::size_t wi = 0U; wi < worlds.size(); ++wi) {
        const double emp = static_cast<double>(counts_rej[wi]) / static_cast<double>(kSamples);
        tv_rej += 0.5 * std::fabs(emp - worlds[wi].exact_p);
    }

    JointWorldSample mh_state{};
    for (int init = 0; init < 1000 && !mh_state.valid; ++init) {
        hydra3::v8_joint_dfa::sample_3seat_scarcity_tilted(spec, plan, ws, rng, mh_state);
    }
    if (!check_world_conserved(spec, mh_state, tb)) {
        std::fprintf(stderr, "FAIL[5/%s]: scarcity MH init failed\n", name);
        return false;
    }
    for (int b = 0; b < 200; ++b) {
        hydra3::v8_joint_dfa::indep_mh_3seat_scarcity_step(spec, plan, ws, rng, mh_state);
    }
    std::vector<u64> counts_mh(worlds.size(), 0ULL);
    u64 mh_acc = 0ULL;
    for (int s = 0; s < kSamples; ++s) {
        if (hydra3::v8_joint_dfa::indep_mh_3seat_scarcity_step(spec, plan, ws, rng, mh_state)) {
            ++mh_acc;
        }
        if (!check_world_conserved(spec, mh_state, tb)) {
            std::fprintf(stderr, "FAIL[5/%s]: scarcity MH conservation violated\n", name);
            return false;
        }
        WorldKey wk;
        wk.hands = mh_state.hands;
        const auto it = world_to_idx.find(wk);
        if (it == world_to_idx.end()) {
            std::fprintf(stderr, "FAIL[5/%s]: scarcity MH produced unknown world\n", name);
            return false;
        }
        ++counts_mh[it->second];
    }
    double tv_mh = 0.0;
    for (std::size_t wi = 0U; wi < worlds.size(); ++wi) {
        const double emp = static_cast<double>(counts_mh[wi]) / static_cast<double>(kSamples);
        tv_mh += 0.5 * std::fabs(emp - worlds[wi].exact_p);
    }

    JointWorldSample g_state = mh_state;
    for (int b = 0; b < 200; ++b) {
        hydra3::v8_joint_dfa::oneshot_filtered_gibbs_sweep(spec, ws, rng, g_state, true);
        if (!test_pure_oneshot_gibbs) {
            hydra3::v8_joint_dfa::indep_mh_3seat_scarcity_step(spec, plan, ws, rng, g_state);
        }
    }
    std::vector<u64> counts_fg(worlds.size(), 0ULL);
    u64 fg_seat_acc = 0ULL;
    for (int s = 0; s < kSamples; ++s) {
        int acc_sw = 0;
        if (!hydra3::v8_joint_dfa::oneshot_filtered_gibbs_sweep(
                spec,
                ws,
                rng,
                g_state,
                true,
                &acc_sw
            ) ||
            !check_world_conserved(spec, g_state, tb)) {
            std::fprintf(stderr, "FAIL[5/%s]: one-shot filtered Gibbs violated\n", name);
            return false;
        }
        fg_seat_acc += static_cast<u64>(acc_sw);
        if (!test_pure_oneshot_gibbs) {
            hydra3::v8_joint_dfa::indep_mh_3seat_scarcity_step(spec, plan, ws, rng, g_state);
        }
        WorldKey wk;
        wk.hands = g_state.hands;
        const auto it = world_to_idx.find(wk);
        if (it == world_to_idx.end()) {
            std::fprintf(stderr, "FAIL[5/%s]: one-shot Gibbs produced unknown world\n", name);
            return false;
        }
        ++counts_fg[it->second];
    }
    double tv_fg = 0.0;
    for (std::size_t wi = 0U; wi < worlds.size(); ++wi) {
        const double emp = static_cast<double>(counts_fg[wi]) / static_cast<double>(kSamples);
        tv_fg += 0.5 * std::fabs(emp - worlds[wi].exact_p);
    }

    if (tv_rej >= 0.015 || tv_mh >= 0.015 || tv_fg >= 0.015) {
        std::fprintf(
            stderr,
            "FAIL[5/%s]: TV >= 0.015 rej=%.5f mh=%.5f fg=%.5f\n",
            name,
            tv_rej,
            tv_mh,
            tv_fg
        );
        return false;
    }

    const double emp_rej_acc_pct =
        100.0 * static_cast<double>(kSamples) / static_cast<double>(total_rej_attempts);
    const double mh_acc_pct = 100.0 * static_cast<double>(mh_acc) / static_cast<double>(kSamples);
    const double fg_acc_pct =
        100.0 * static_cast<double>(fg_seat_acc) / static_cast<double>(kSamples * kOpponents);
    std::printf(
        "PASS[5/%s]: M=%zu | ratio=%.2e | rej_acc(untitled=%.1f%% -> scarcity=%.1f%% emp=%.1f%%) "
        "| TV(rej=%.5f, sc_mh=%.5f acc=%.1f%%, %s=%.5f seat_acc=%.1f%%)\n",
        name,
        worlds.size(),
        max_ratio_err,
        100.0 * untitled_exact_acc,
        100.0 * tilted_exact_acc,
        emp_rej_acc_pct,
        tv_rej,
        tv_mh,
        mh_acc_pct,
        test_pure_oneshot_gibbs ? "1shot_gibbs" : "1shot_hybrid",
        tv_fg,
        fg_acc_pct
    );
    return true;
}

}  // namespace hydra3_tpu_tests::joint_dfa_sampler_host
