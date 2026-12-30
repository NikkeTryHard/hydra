#include "tests/joint_dfa_sampler_host/host_tests.hpp"

namespace hydra3_tpu_tests::joint_dfa_sampler_host {

bool bench_scenario(
    const char* name,
    const JointTableSpec& spec,
    int n_seq,
    int n_mh,
    int n_gibbs,
    int n_pl,
    u64& rng
) {
    using Clock = std::chrono::steady_clock;
    JointDfaWorkspace ws;

    // Precompute naive Z(c) and tightened min(Z(c), e_k) bounds for empirical acceptance rate.
    if (!ws.seat(1).prepare(spec.seats[1], spec.supply.data(), true) ||
        !ws.seat(2).prepare(spec.seats[2], spec.supply.data(), true)) {
        std::fprintf(stderr, "FAIL[4/%s]: upper bound prepare failed\n", name);
        return false;
    }
    const double log_Z1_c = ws.seat(1).log_z_total();
    const double log_Z2_c = ws.seat(2).log_z_total();
    int tot_sup = 0;
    for (int f = 0; f < kTileFaces; ++f) {
        tot_sup += static_cast<int>(spec.supply[static_cast<std::size_t>(f)]);
    }
    const double log_U1 = std::min(
        log_Z1_c,
        hydra3::v8_joint_dfa::compute_esym_top_copies_log_bound(
            spec.seats[1],
            spec.supply,
            tot_sup - spec.seats[0].rc_o
        )
    );
    const double log_U2 = std::min(
        log_Z2_c,
        hydra3::v8_joint_dfa::compute_esym_top_copies_log_bound(
            spec.seats[2],
            spec.supply,
            tot_sup - spec.seats[0].rc_o - spec.seats[1].rc_o
        )
    );

    // 1. Sequential 3-seat exact sampling + log_R benchmark + expected acceptance rates.
    double sum_acc_naive = 0.0;
    double sum_acc_tight = 0.0;
    int valid_seq = 0;
    JointWorldSample last_valid{};
    const auto t0 = Clock::now();
    for (int i = 0; i < n_seq; ++i) {
        JointWorldSample s{};
        if (hydra3::v8_joint_dfa::sample_3seat_sequential(spec, ws, rng, s)) {
            ++valid_seq;
            sum_acc_naive += std::exp((s.log_Z1_r1 - log_Z1_c) + (s.log_Z2_r2 - log_Z2_c));
            sum_acc_tight += std::exp((s.log_Z1_r1 - log_U1) + (s.log_Z2_r2 - log_U2));
            last_valid = s;
        }
    }
    const auto t1 = Clock::now();
    if (valid_seq == 0) {
        std::fprintf(stderr, "FAIL[4/%s]: 0 valid sequential samples\n", name);
        return false;
    }
    const double seq_us =
        std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(n_seq);
    const double naive_acc_pct = 100.0 * sum_acc_naive / static_cast<double>(n_seq);
    const double tight_acc_pct = 100.0 * sum_acc_tight / static_cast<double>(n_seq);

    // 2. Independent MH benchmark.
    JointWorldSample mh_cur = last_valid;
    int mh_acc = 0;
    const auto m0 = Clock::now();
    for (int i = 0; i < n_mh; ++i) {
        if (hydra3::v8_joint_dfa::indep_mh_3seat_step(spec, ws, rng, mh_cur)) {
            ++mh_acc;
        }
    }
    const auto m1 = Clock::now();
    const double mh_us =
        std::chrono::duration<double, std::micro>(m1 - m0).count() / static_cast<double>(n_mh);
    const double mh_acc_pct = 100.0 * static_cast<double>(mh_acc) / static_cast<double>(n_mh);

    // 3. 1-sweep Blocked Hand-vs-Wall Gibbs benchmark.
    JointWorldSample g_cur = last_valid;
    const auto g0 = Clock::now();
    for (int i = 0; i < n_gibbs; ++i) {
        if (!hydra3::v8_joint_dfa::gibbs_sweep_hand_vs_wall(spec, ws, rng, g_cur, false)) {
            std::fprintf(stderr, "FAIL[4/%s]: gibbs sweep failed\n", name);
            return false;
        }
    }
    const auto g1 = Clock::now();
    const double gibbs_us =
        std::chrono::duration<double, std::micro>(g1 - g0).count() / static_cast<double>(n_gibbs);

    // 4. Maximum Pseudolikelihood L_PL + gradient benchmark.
    PseudolikelihoodResult plr{};
    const auto p0 = Clock::now();
    for (int i = 0; i < n_pl; ++i) {
        if (!hydra3::v8_joint_dfa::eval_3seat_pseudolikelihood_grad(
                spec,
                last_valid.hands,
                ws,
                plr
            )) {
            std::fprintf(stderr, "FAIL[4/%s]: eval_3seat_pseudolikelihood_grad failed\n", name);
            return false;
        }
    }
    const auto p1 = Clock::now();
    const double pl_us =
        std::chrono::duration<double, std::micro>(p1 - p0).count() / static_cast<double>(n_pl);

    std::printf(
        "BENCH[4/%-22s]: seq=%.1f us/w | rej_acc naive=%.4f%% tight=%.4f%% | "
        "IM=%.1f us/step (acc=%.1f%%) | gibbs=%.1f us/sweep | L_PL=%.1f us\n",
        name,
        seq_us,
        naive_acc_pct,
        tight_acc_pct,
        mh_us,
        mh_acc_pct,
        gibbs_us,
        pl_us
    );
    return true;
}

bool test_4_realistic_mahjong_3seat_benchmark() {
    u64 rng = 0xCAFEBABE12345678ULL;
    // Realistic mid-game supply: ~76 unseen physical tiles across 34 faces (remaining wall ~37).
    JointTableSpec base;
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        base.supply[fi] = static_cast<u8>(2U + (splitmix64_next(rng) % 2U));  // 2..3 copies
    }
    for (int i = 0; i < kOpponents; ++i) {
        const auto si = static_cast<std::size_t>(i);
        base.seats[si].rc_o = 13;
        base.seats[si].tenpai_required = true;
        for (int f = 0; f < kTileFaces; ++f) {
            base.seats[si].theta[static_cast<std::size_t>(f)] = (uniform_unit(rng) - 0.5) * 1.4;
        }
    }

    if (!bench_scenario("3xTenpai_13_13_13", base, 200, 200, 200, 100, rng)) {
        return false;
    }

    JointTableSpec s_riichi = base;
    s_riichi.seats[1].tenpai_required = false;
    s_riichi.seats[2].tenpai_required = false;
    if (!bench_scenario("1xRiichi+2xBag_13", s_riichi, 400, 400, 400, 200, rng)) {
        return false;
    }

    JointTableSpec s_open = base;
    s_open.seats[0].rc_o = 13;
    s_open.seats[1].rc_o = 10;
    s_open.seats[2].rc_o = 7;
    if (!bench_scenario("OpenTenpai_13_10_7", s_open, 250, 250, 250, 120, rng)) {
        return false;
    }

    JointTableSpec s_gen = s_riichi;
    // 6 discarded genbutsu faces for Riichi seat 0: 1m, 3m, 6m, 2p, 5s, 1z.
    s_gen.seats[0].genbutsu_mask =
        (1ULL << 0U) | (1ULL << 2U) | (1ULL << 5U) | (1ULL << 10U) | (1ULL << 22U) | (1ULL << 27U);
    if (!bench_scenario("GenbutsuRiichi+2xBag", s_gen, 80, 80, 80, 40, rng)) {
        return false;
    }
    return true;
}

}  // namespace hydra3_tpu_tests::joint_dfa_sampler_host
