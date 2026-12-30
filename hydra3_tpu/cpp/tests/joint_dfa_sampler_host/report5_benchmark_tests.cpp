#include "tests/joint_dfa_sampler_host/host_tests.hpp"

namespace hydra3_tpu_tests::joint_dfa_sampler_host {

double compute_chain_tau_int(const std::vector<double>& trace) noexcept {
    const std::size_t n = trace.size();
    if (n < 16U) {
        return 1.0;
    }
    double mean = 0.0;
    for (double x : trace) {
        mean += x;
    }
    mean /= static_cast<double>(n);
    double var = 0.0;
    for (double x : trace) {
        const double d = x - mean;
        var += d * d;
    }
    if (var <= 1.0e-18) {
        return static_cast<double>(n);
    }
    const std::size_t max_lag = std::min<std::size_t>(25U, n / 4U);
    double tau = 1.0;
    for (std::size_t lag = 1U; lag <= max_lag; ++lag) {
        double cov = 0.0;
        for (std::size_t i = 0U; i + lag < n; ++i) {
            cov += (trace[i] - mean) * (trace[i + lag] - mean);
        }
        const double rho = cov / var;
        if (rho <= 0.0) {
            break;
        }
        tau += 2.0 * rho;
    }
    return (tau < 1.0) ? 1.0 : tau;
}

bool bench_report5_regime(
    const char* name,
    const JointTableSpec& spec,
    int n_steps,
    int n_mt_props,
    u64& rng
) {
    using Clock = std::chrono::steady_clock;
    JointDfaWorkspace ws;

    // 1. Root setup timing: ScarcityPlan (without envelope) + certified max-sum envelope.
    ScarcityPlan plan;
    const auto tp0 = Clock::now();
    if (!hydra3::v8_joint_dfa::prepare_scarcity_plan(spec, ws, plan, {0U, 1U, 2U}, 0.05, false)) {
        std::fprintf(stderr, "FAIL[7/%s]: prepare_scarcity_plan failed\n", name);
        return false;
    }
    const auto tp1 = Clock::now();
    if (!hydra3::v8_joint_dfa::prepare_scarcity_envelope(spec, plan)) {
        std::fprintf(stderr, "FAIL[7/%s]: prepare_scarcity_envelope failed\n", name);
        return false;
    }
    const auto tp2 = Clock::now();
    const double plan_us = std::chrono::duration<double, std::micro>(tp1 - tp0).count();
    const double env_us = std::chrono::duration<double, std::micro>(tp2 - tp1).count();

    // Baseline untitled Z(c) bounds for direct acceptance comparison.
    if (!ws.seat(1).prepare(spec.seats[1], spec.supply.data(), true) ||
        !ws.seat(2).prepare(spec.seats[2], spec.supply.data(), true)) {
        std::fprintf(stderr, "FAIL[7/%s]: untitled prepare failed\n", name);
        return false;
    }
    const double log_z1_c = ws.seat(1).log_z_total();
    const double log_z2_c = ws.seat(2).log_z_total();

    // 2. N independent scarcity-tilted proposals: estimate rejection acceptance, certified
    //    Mengersen-Tweedie TV bound (99% empirical Bernstein LCB), and early-reject cost.
    double sum_a = 0.0;
    double sum_a2 = 0.0;
    double sum_a_untitled = 0.0;
    JointWorldSample seed_world{};
    const double log_m_cert = plan.log_U1 + plan.log_U2;
    for (int i = 0; i < n_mt_props; ++i) {
        JointWorldSample s{};
        double a_val = 0.0;
        if (hydra3::v8_joint_dfa::sample_3seat_scarcity_tilted(spec, plan, ws, rng, s)) {
            const double log_a = s.log_R - log_m_cert;
            if (log_a > 1.0e-9) {
                std::fprintf(
                    stderr,
                    "FAIL[7/%s]: certified envelope violated! log_R=%.9f > log_M=%.9f\n",
                    name,
                    s.log_R,
                    log_m_cert
                );
                return false;
            }
            a_val = (log_a >= 0.0) ? 1.0 : std::exp(log_a);
            if (!seed_world.valid) {
                seed_world = s;
            }
        }
        sum_a += a_val;
        sum_a2 += a_val * a_val;
    }
    if (!seed_world.valid) {
        std::fprintf(stderr, "FAIL[7/%s]: no valid scarcity proposal\n", name);
        return false;
    }
    for (int i = 0; i < 200; ++i) {
        JointWorldSample su{};
        if (hydra3::v8_joint_dfa::sample_3seat_sequential(spec, ws, rng, su)) {
            sum_a_untitled += std::exp((su.log_Z1_r1 - log_z1_c) + (su.log_Z2_r2 - log_z2_c));
        }
    }
    const double untitled_rej_pct = 100.0 * sum_a_untitled / 200.0;
    const double a_hat = sum_a / static_cast<double>(n_mt_props);
    const double sample_var = std::max(
        0.0,
        (sum_a2 - static_cast<double>(n_mt_props) * a_hat * a_hat) /
            static_cast<double>(n_mt_props - 1)
    );
    // Maurer & Pontil (2009) Theorem 4 empirical Bernstein 99% lower confidence bound (delta=0.01).
    const double ln_2_over_alpha = std::log(200.0);
    const double bern_rad =
        std::sqrt(2.0 * sample_var * ln_2_over_alpha / static_cast<double>(n_mt_props)) +
        7.0 * ln_2_over_alpha / (3.0 * static_cast<double>(n_mt_props - 1));
    const double a_lcb99 = std::max(0.0, a_hat - bern_rad);
    const double tv12_hat = std::pow(1.0 - a_hat, 12.0);
    const double tv12_lcb = std::pow(1.0 - a_lcb99, 12.0);
    const int n_1pct = (a_hat >= 0.99)
        ? 1
        : ((a_hat > 1.0e-12) ? static_cast<int>(std::ceil(std::log(0.01) / std::log(1.0 - a_hat)))
                             : 999999);

    // 3. Measure actual early-reject scarcity rejection throughput (20 accepted or capped attempts).
    const int rej_target = (a_hat >= 0.02) ? 40 : ((a_hat >= 0.002) ? 10 : 3);
    int rej_got = 0;
    u64 rej_tot_att = 0ULL;
    const auto tr0 = Clock::now();
    for (int i = 0; i < rej_target; ++i) {
        RejectionSampleResult rr{};
        if (hydra3::v8_joint_dfa::sample_3seat_scarcity_exact_rejection(
                spec,
                plan,
                ws,
                rng,
                rr,
                5000ULL
            )) {
            ++rej_got;
        }
        rej_tot_att += rr.attempts;
    }
    const auto tr1 = Clock::now();
    const double rej_tot_us = std::chrono::duration<double, std::micro>(tr1 - tr0).count();
    const double rej_us_per_att =
        rej_tot_us / static_cast<double>(std::max<u64>(1ULL, rej_tot_att));
    const double rej_us_per_acc = (rej_got > 0) ? (rej_tot_us / static_cast<double>(rej_got))
                                                : (rej_us_per_att / std::max(a_hat, 1.0e-9));
    const double rej_ess_ms = 1000.0 / std::max(rej_us_per_acc, 0.01);

    // 4. Untiled IMH benchmark (record hands during timed loop, score trace outside timer).
    using Hands3 = std::array<std::array<u8, kTileFaces>, kOpponents>;
    JointWorldSample u_cur = seed_world;
    for (int b = 0; b < 20; ++b) {
        hydra3::v8_joint_dfa::indep_mh_3seat_step(spec, ws, rng, u_cur);
    }
    int u_acc = 0;
    std::vector<Hands3> u_hands(static_cast<std::size_t>(n_steps));
    const auto tu0 = Clock::now();
    for (int i = 0; i < n_steps; ++i) {
        if (hydra3::v8_joint_dfa::indep_mh_3seat_step(spec, ws, rng, u_cur)) {
            ++u_acc;
        }
        u_hands[static_cast<std::size_t>(i)] = u_cur.hands;
    }
    const auto tu1 = Clock::now();
    std::vector<double> u_trace(static_cast<std::size_t>(n_steps));
    for (int i = 0; i < n_steps; ++i) {
        u_trace[static_cast<std::size_t>(i)] =
            hydra3::v8_joint_dfa::eval_joint_log_target(spec, u_hands[static_cast<std::size_t>(i)]);
    }
    const double u_us =
        std::chrono::duration<double, std::micro>(tu1 - tu0).count() / static_cast<double>(n_steps);
    const double u_acc_pct = 100.0 * static_cast<double>(u_acc) / static_cast<double>(n_steps);
    const double u_ess_ms = (1000.0 / u_us) / compute_chain_tau_int(u_trace);

    // 5. Scarcity-Tilted IMH benchmark.
    JointWorldSample s_cur = seed_world;
    for (int b = 0; b < 20; ++b) {
        hydra3::v8_joint_dfa::indep_mh_3seat_scarcity_step(spec, plan, ws, rng, s_cur);
    }
    int s_acc = 0;
    std::vector<Hands3> s_hands(static_cast<std::size_t>(n_steps));
    const auto ts0 = Clock::now();
    for (int i = 0; i < n_steps; ++i) {
        if (hydra3::v8_joint_dfa::indep_mh_3seat_scarcity_step(spec, plan, ws, rng, s_cur)) {
            ++s_acc;
        }
        s_hands[static_cast<std::size_t>(i)] = s_cur.hands;
    }
    const auto ts1 = Clock::now();
    std::vector<double> s_trace(static_cast<std::size_t>(n_steps));
    for (int i = 0; i < n_steps; ++i) {
        s_trace[static_cast<std::size_t>(i)] =
            hydra3::v8_joint_dfa::eval_joint_log_target(spec, s_hands[static_cast<std::size_t>(i)]);
    }
    const double s_us =
        std::chrono::duration<double, std::micro>(ts1 - ts0).count() / static_cast<double>(n_steps);
    const double s_acc_pct = 100.0 * static_cast<double>(s_acc) / static_cast<double>(n_steps);
    const double s_ess_ms = (1000.0 / s_us) / compute_chain_tau_int(s_trace);

    // 6. Schedule B: 1 Scarcity-Tilted IMH + 1 rotating one-shot filtered Gibbs refresh.
    JointWorldSample b_cur = seed_world;
    int b_imh_acc = 0;
    int b_fg_acc = 0;
    std::vector<Hands3> b_hands(static_cast<std::size_t>(n_steps));
    const auto tb0 = Clock::now();
    for (int i = 0; i < n_steps; ++i) {
        if (hydra3::v8_joint_dfa::indep_mh_3seat_scarcity_step(spec, plan, ws, rng, b_cur)) {
            ++b_imh_acc;
        }
        bool fg_ok = false;
        if (!hydra3::v8_joint_dfa::oneshot_filtered_gibbs_seat_step(
                spec,
                i % kOpponents,
                ws,
                rng,
                b_cur,
                &fg_ok
            )) {
            std::fprintf(stderr, "FAIL[7/%s]: Schedule B one-shot Gibbs failed\n", name);
            return false;
        }
        if (fg_ok) {
            ++b_fg_acc;
        }
        b_hands[static_cast<std::size_t>(i)] = b_cur.hands;
    }
    const auto tb1 = Clock::now();
    std::vector<double> b_trace(static_cast<std::size_t>(n_steps));
    for (int i = 0; i < n_steps; ++i) {
        b_trace[static_cast<std::size_t>(i)] =
            hydra3::v8_joint_dfa::eval_joint_log_target(spec, b_hands[static_cast<std::size_t>(i)]);
    }
    const double b_us =
        std::chrono::duration<double, std::micro>(tb1 - tb0).count() / static_cast<double>(n_steps);
    const double b_imh_pct = 100.0 * static_cast<double>(b_imh_acc) / static_cast<double>(n_steps);
    const double b_fg_pct = 100.0 * static_cast<double>(b_fg_acc) / static_cast<double>(n_steps);
    const double b_ess_ms = (1000.0 / b_us) / compute_chain_tau_int(b_trace);

    // 7. Schedule C: 1 Scarcity-Tilted IMH + 1 rotating one-shot filtered Gibbs every 2nd step.
    JointWorldSample c_cur = seed_world;
    int c_imh_acc = 0;
    std::vector<Hands3> c_hands(static_cast<std::size_t>(n_steps));
    const auto tc0 = Clock::now();
    for (int i = 0; i < n_steps; ++i) {
        if (hydra3::v8_joint_dfa::indep_mh_3seat_scarcity_step(spec, plan, ws, rng, c_cur)) {
            ++c_imh_acc;
        }
        if ((i & 1) == 1) {
            if (!hydra3::v8_joint_dfa::oneshot_filtered_gibbs_seat_step(
                    spec,
                    (i / 2) % kOpponents,
                    ws,
                    rng,
                    c_cur,
                    nullptr
                )) {
                std::fprintf(stderr, "FAIL[7/%s]: Schedule C one-shot Gibbs failed\n", name);
                return false;
            }
        }
        c_hands[static_cast<std::size_t>(i)] = c_cur.hands;
    }
    const auto tc1 = Clock::now();
    std::vector<double> c_trace(static_cast<std::size_t>(n_steps));
    for (int i = 0; i < n_steps; ++i) {
        c_trace[static_cast<std::size_t>(i)] =
            hydra3::v8_joint_dfa::eval_joint_log_target(spec, c_hands[static_cast<std::size_t>(i)]);
    }
    const double c_us =
        std::chrono::duration<double, std::micro>(tc1 - tc0).count() / static_cast<double>(n_steps);
    const double c_imh_pct = 100.0 * static_cast<double>(c_imh_acc) / static_cast<double>(n_steps);
    const double c_ess_ms = (1000.0 / c_us) / compute_chain_tau_int(c_trace);

    // 8. 1-sweep One-Shot Filtered Gibbs vs exact Marked-DFA Gibbs sweep.
    JointWorldSample fg_cur = seed_world;
    const int g_iters = std::min(200, n_steps);
    int fg_tot_acc = 0;
    const auto tf0 = Clock::now();
    for (int i = 0; i < g_iters; ++i) {
        int acc_sw = 0;
        if (!hydra3::v8_joint_dfa::oneshot_filtered_gibbs_sweep(
                spec,
                ws,
                rng,
                fg_cur,
                false,
                &acc_sw
            )) {
            std::fprintf(stderr, "FAIL[7/%s]: one-shot filtered Gibbs sweep failed\n", name);
            return false;
        }
        fg_tot_acc += acc_sw;
    }
    const auto tf1 = Clock::now();
    const double fg_us =
        std::chrono::duration<double, std::micro>(tf1 - tf0).count() / static_cast<double>(g_iters);
    const double fg_sw_pct =
        100.0 * static_cast<double>(fg_tot_acc) / static_cast<double>(g_iters * kOpponents);

    std::printf(
        "BENCH[7/%-20s]: setup(plan=%.1f us, env=%.1f us) | "
        "Rej(naive=%.3f%% -> sc_cert=%.2f%%, %.1f us/att, %.1f us/w, ESS=%.2f/ms)\n",
        name,
        plan_us,
        env_us,
        untitled_rej_pct,
        100.0 * a_hat,
        rej_us_per_att,
        rej_us_per_acc,
        rej_ess_ms
    );
    std::printf(
        "  IMH(untitled=%.1f us acc=%.1f%% ESS=%.1f/ms | scarcity=%.1f us acc=%.1f%% "
        "ESS=%.1f/ms)\n",
        u_us,
        u_acc_pct,
        u_ess_ms,
        s_us,
        s_acc_pct,
        s_ess_ms
    );
    std::printf(
        "  SchedB=%.1f us (imh=%.1f%% fg=%.1f%% ESS=%.1f/ms) | "
        "SchedC=%.1f us (imh=%.1f%% ESS=%.1f/ms) | 1shotGibbs=%.1f us/sw (acc=%.1f%%)\n",
        b_us,
        b_imh_pct,
        b_fg_pct,
        b_ess_ms,
        c_us,
        c_imh_pct,
        c_ess_ms,
        fg_us,
        fg_sw_pct
    );
    std::printf(
        "  MT-Cert(N=%d): a_hat=%.4f a_lcb99=%.4f | TV_12(hat=%.3e, lcb99=%.3e) | n_1pct=%d\n",
        n_mt_props,
        a_hat,
        a_lcb99,
        tv12_hat,
        tv12_lcb,
        n_1pct
    );
    return true;
}

bool test_7_report5_head_to_head_benchmark() {
    u64 rng = 0xCAFEBABE12345678ULL;
    JointTableSpec base;
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        base.supply[fi] = static_cast<u8>(2U + (splitmix64_next(rng) % 2U));
    }
    for (int i = 0; i < kOpponents; ++i) {
        const auto si = static_cast<std::size_t>(i);
        base.seats[si].rc_o = 13;
        base.seats[si].tenpai_required = true;
        for (int f = 0; f < kTileFaces; ++f) {
            base.seats[si].theta[static_cast<std::size_t>(f)] = (uniform_unit(rng) - 0.5) * 1.4;
        }
    }

    if (!bench_report5_regime("3xTenpai_13_13_13", base, 300, 1000, rng)) {
        return false;
    }

    JointTableSpec s_riichi = base;
    s_riichi.seats[1].tenpai_required = false;
    s_riichi.seats[2].tenpai_required = false;
    if (!bench_report5_regime("1xRiichi+2xBag_13", s_riichi, 500, 1000, rng)) {
        return false;
    }

    JointTableSpec s_open = base;
    s_open.seats[0].rc_o = 13;
    s_open.seats[1].rc_o = 10;
    s_open.seats[2].rc_o = 7;
    if (!bench_report5_regime("OpenTenpai_13_10_7", s_open, 350, 1000, rng)) {
        return false;
    }

    JointTableSpec s_gen = s_riichi;
    s_gen.seats[0].genbutsu_mask =
        (1ULL << 0U) | (1ULL << 2U) | (1ULL << 5U) | (1ULL << 10U) | (1ULL << 22U) | (1ULL << 27U);
    if (!bench_report5_regime("GenbutsuRiichi+2xBag", s_gen, 300, 1000, rng)) {
        return false;
    }
    return true;
}

}  // namespace hydra3_tpu_tests::joint_dfa_sampler_host
