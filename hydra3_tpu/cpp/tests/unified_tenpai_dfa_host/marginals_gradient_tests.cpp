#include "tests/unified_tenpai_dfa_host/host_tests.hpp"

namespace hydra3_tpu_tests::unified_tenpai_dfa_host {

bool verify_marginals_and_grad_case(
    const char* name,
    const UnifiedTenpaiAutomaton& dfa,
    const mahcu::Tables& tb,
    int rc_o,
    const std::uint8_t avail[kTileFaces],
    const double odds[kTileFaces],
    bool include_copy_mult,
    std::uint64_t& rng
) {
    // 1. Exact brute-force enumeration ground truth.
    EnumContext ctx;
    ctx.dfa = &dfa;
    ctx.tb = &tb;
    ctx.rc_o = rc_o;
    ctx.avail = avail;
    ctx.odds = odds;
    for (int t = 0; t < kTileFaces; ++t) {
        if (avail[t] > 0U && odds[t] > 0.0) {
            ctx.active_faces[ctx.n_active++] = t;
        }
    }
    ctx.suffix_cap[ctx.n_active] = 0;
    for (int i = ctx.n_active - 1; i >= 0; --i) {
        ctx.suffix_cap[i] = ctx.suffix_cap[i + 1] + static_cast<int>(avail[ctx.active_faces[i]]);
    }
    enumerate_rec(ctx, 0, rc_o, 1.0);
    if (ctx.fp != 0 || ctx.fn != 0 || ctx.tenpai_hands.empty()) {
        std::fprintf(stderr, "FAIL[4B/%s]: enumeration error\n", name);
        return false;
    }

    double brute_z = 0.0;
    double brute_e[kTileFaces] = {};
    for (const BruteHand& bh : ctx.tenpai_hands) {
        double w = bh.boltz_w;
        if (include_copy_mult) {
            for (int t = 0; t < kTileFaces; ++t) {
                const std::uint8_t c = bh.key.h[static_cast<std::size_t>(t)];
                if (c > 0U) {
                    const std::uint8_t a = (avail[t] > 4U) ? 4U : avail[t];
                    w *= hydra3::v8_dfa::detail::kBinom[a][c];
                }
            }
        }
        brute_z += w;
        for (int t = 0; t < kTileFaces; ++t) {
            brute_e[t] += w * static_cast<double>(bh.key.h[static_cast<std::size_t>(t)]);
        }
    }
    for (int t = 0; t < kTileFaces; ++t) {
        brute_e[t] /= brute_z;
    }

    UnifiedTenpaiDfaWorkspace ws;
    if (!ws.prepare(dfa, rc_o, avail, odds, include_copy_mult)) {
        std::fprintf(stderr, "FAIL[4B/%s/m=%d]: prepare failed\n", name, include_copy_mult ? 1 : 0);
        return false;
    }
    const double log_z_err = std::fabs(ws.log_z_total() - std::log(brute_z));
    if (log_z_err > 1.0e-12) {
        std::fprintf(
            stderr,
            "FAIL[4B/%s/m=%d]: log_z_err=%.3e\n",
            name,
            include_copy_mult ? 1 : 0,
            log_z_err
        );
        return false;
    }

    // Verify sample log_q_fb == eval_log_q under both mult=false and mult=true.
    for (int s = 0; s < 50; ++s) {
        std::uint8_t h34[kTileFaces] = {};
        double lq_fb = 0.0;
        if (!ws.sample(dfa, rng, h34, &lq_fb) ||
            std::fabs(lq_fb - ws.eval_log_q(dfa, h34)) > 1.0e-12) {
            std::fprintf(
                stderr,
                "FAIL[4B/%s/m=%d]: sample log_q mismatch\n",
                name,
                include_copy_mult ? 1 : 0
            );
            return false;
        }
    }

    // 2. Exact forward-backward marginals vs brute force + sum == rc_o.
    double e_cnt[kTileFaces] = {};
    double e_cnt_dfa[kTileFaces] = {};
    if (!ws.compute_face_marginals(e_cnt) || !ws.compute_face_marginals(dfa, e_cnt_dfa)) {
        std::fprintf(
            stderr,
            "FAIL[4B/%s/m=%d]: compute_face_marginals failed\n",
            name,
            include_copy_mult ? 1 : 0
        );
        return false;
    }
    double max_bf_err = 0.0;
    double sum_e = 0.0;
    for (int t = 0; t < kTileFaces; ++t) {
        const double cap = static_cast<double>(std::min<int>(avail[t], 4));
        if (e_cnt[t] < 0.0 || e_cnt[t] > cap + 1.0e-12 || e_cnt[t] != e_cnt_dfa[t]) {
            std::fprintf(
                stderr,
                "FAIL[4B/%s/m=%d]: bounds/overload mismatch t=%d\n",
                name,
                include_copy_mult ? 1 : 0,
                t
            );
            return false;
        }
        sum_e += e_cnt[t];
        const double err = std::fabs(e_cnt[t] - brute_e[t]);
        if (err > max_bf_err) {
            max_bf_err = err;
        }
    }
    const double sum_err = std::fabs(sum_e - static_cast<double>(rc_o));
    if (max_bf_err > 1.0e-12 || sum_err > 1.0e-12) {
        std::fprintf(
            stderr,
            "FAIL[4B/%s/m=%d]: max_bf_err=%.3e sum_err=%.3e\n",
            name,
            include_copy_mult ? 1 : 0,
            max_bf_err,
            sum_err
        );
        return false;
    }

    // 3. Central finite-difference derivative check across all 34 faces.
    constexpr double kEps = 1.0e-5;
    double max_fd_err = 0.0;
    UnifiedTenpaiDfaWorkspace ws_fd;
    for (int t = 0; t < kTileFaces; ++t) {
        if (avail[t] == 0U || odds[t] <= 0.0) {
            if (e_cnt[t] != 0.0) {
                std::fprintf(
                    stderr,
                    "FAIL[4B/%s/m=%d]: inactive face %d marginal=%.3e\n",
                    name,
                    include_copy_mult ? 1 : 0,
                    t,
                    e_cnt[t]
                );
                return false;
            }
            continue;
        }
        double odds_p[kTileFaces];
        double odds_m[kTileFaces];
        std::memcpy(odds_p, odds, sizeof(odds_p));
        std::memcpy(odds_m, odds, sizeof(odds_m));
        odds_p[t] = odds[t] * std::exp(kEps);
        odds_m[t] = odds[t] * std::exp(-kEps);
        if (!ws_fd.prepare(dfa, rc_o, avail, odds_p, include_copy_mult)) {
            std::fprintf(stderr, "FAIL[4B/%s]: FD+ prepare failed\n", name);
            return false;
        }
        const double lz_p = ws_fd.log_z_total();
        if (!ws_fd.prepare(dfa, rc_o, avail, odds_m, include_copy_mult)) {
            std::fprintf(stderr, "FAIL[4B/%s]: FD- prepare failed\n", name);
            return false;
        }
        const double lz_m = ws_fd.log_z_total();
        const double fd = (lz_p - lz_m) / (2.0 * kEps);
        const double err = std::fabs(e_cnt[t] - fd);
        if (err > max_fd_err) {
            max_fd_err = err;
        }
    }
    if (max_fd_err > 1.0e-8) {
        std::fprintf(
            stderr,
            "FAIL[4B/%s/m=%d]: max_fd_err=%.3e\n",
            name,
            include_copy_mult ? 1 : 0,
            max_fd_err
        );
        return false;
    }

    // 4. 10-step damped-Newton structured NLL fit L(theta) = log Z(theta) - <theta, P>.
    const int n_act = ctx.n_active;
    if (n_act > 16) {
        std::fprintf(stderr, "FAIL[4B/%s]: unexpected n_act=%d\n", name, n_act);
        return false;
    }
    double theta_star[kTileFaces] = {};
    double odds_star[kTileFaces] = {};
    for (int i = 0; i < n_act; ++i) {
        const int f = ctx.active_faces[i];
        const double frac =
            (n_act > 1) ? (static_cast<double>(i) / static_cast<double>(n_act - 1)) : 0.0;
        theta_star[f] = -0.8 + 1.6 * frac;
        odds_star[f] = std::exp(theta_star[f]);
    }
    UnifiedTenpaiDfaWorkspace ws_opt;
    if (!ws_opt.prepare(dfa, rc_o, avail, odds_star, include_copy_mult)) {
        std::fprintf(stderr, "FAIL[4B/%s]: target prepare failed\n", name);
        return false;
    }
    double target_p[kTileFaces] = {};
    if (!ws_opt.compute_face_marginals(target_p)) {
        std::fprintf(stderr, "FAIL[4B/%s]: target marginals failed\n", name);
        return false;
    }

    auto eval_nll = [&](const double th[kTileFaces], double& out_loss, double out_e[kTileFaces]) {
        double od[kTileFaces] = {};
        for (int i = 0; i < n_act; ++i) {
            const int f = ctx.active_faces[i];
            od[f] = std::exp(th[f]);
        }
        if (!ws_opt.prepare(dfa, rc_o, avail, od, include_copy_mult) ||
            !ws_opt.compute_face_marginals(out_e)) {
            return false;
        }
        double dot_tp = 0.0;
        for (int i = 0; i < n_act; ++i) {
            const int f = ctx.active_faces[i];
            dot_tp += th[f] * target_p[f];
        }
        out_loss = ws_opt.log_z_total() - dot_tp;
        return std::isfinite(out_loss);
    };

    double theta[kTileFaces] = {};
    double loss = 0.0;
    double cur_e[kTileFaces] = {};
    if (!eval_nll(theta, loss, cur_e)) {
        std::fprintf(stderr, "FAIL[4B/%s]: init eval_nll failed\n", name);
        return false;
    }
    const double init_loss = loss;
    double final_err = 0.0;
    int steps_taken = 0;
    constexpr double kHessEps = 1.0e-5;

    for (int step = 0; step < 10; ++step) {
        double g[16] = {};
        double neg_g[16] = {};
        double g_norm2 = 0.0;
        double max_g = 0.0;
        for (int i = 0; i < n_act; ++i) {
            const int f = ctx.active_faces[i];
            g[i] = cur_e[f] - target_p[f];
            neg_g[i] = -g[i];
            g_norm2 += g[i] * g[i];
            const double ag = std::fabs(g[i]);
            if (ag > max_g) {
                max_g = ag;
            }
        }
        final_err = max_g;
        if (max_g < 1.0e-12) {
            break;
        }

        double hess[16][16] = {};
        for (int j = 0; j < n_act; ++j) {
            const int fj = ctx.active_faces[j];
            const double saved = theta[fj];
            double e_p[kTileFaces] = {};
            double e_m[kTileFaces] = {};
            double dummy_l = 0.0;
            theta[fj] = saved + kHessEps;
            const bool ok_p = eval_nll(theta, dummy_l, e_p);
            theta[fj] = saved - kHessEps;
            const bool ok_m = eval_nll(theta, dummy_l, e_m);
            theta[fj] = saved;
            if (!ok_p || !ok_m) {
                std::fprintf(stderr, "FAIL[4B/%s]: Hessian FD failed\n", name);
                return false;
            }
            for (int i = 0; i < n_act; ++i) {
                const int fi = ctx.active_faces[i];
                hess[i][j] = (e_p[fi] - e_m[fi]) / (2.0 * kHessEps);
            }
        }
        const double lam = std::max(1.0e-6, 1.0e-2 * std::sqrt(g_norm2));
        for (int i = 0; i < n_act; ++i) {
            for (int j = i + 1; j < n_act; ++j) {
                const double sym = 0.5 * (hess[i][j] + hess[j][i]);
                hess[i][j] = sym;
                hess[j][i] = sym;
            }
            hess[i][i] += lam;
        }

        double dx[16] = {};
        double slope = 0.0;
        if (solve_linear_system(n_act, hess, neg_g, dx)) {
            for (int i = 0; i < n_act; ++i) {
                slope += g[i] * dx[i];
            }
        }
        if (!std::isfinite(slope) || slope >= 0.0) {
            for (int i = 0; i < n_act; ++i) {
                dx[i] = neg_g[i];
            }
            slope = -g_norm2;
        }

        double alpha = 1.0;
        double next_loss = loss;
        double next_e[kTileFaces] = {};
        double next_theta[kTileFaces] = {};
        bool accepted = false;
        for (int ls = 0; ls < 24; ++ls) {
            std::memset(next_theta, 0, sizeof(next_theta));
            double mean_th = 0.0;
            for (int i = 0; i < n_act; ++i) {
                const int f = ctx.active_faces[i];
                next_theta[f] = theta[f] + alpha * dx[i];
                mean_th += next_theta[f];
            }
            mean_th /= static_cast<double>(n_act);
            for (int i = 0; i < n_act; ++i) {
                next_theta[ctx.active_faces[i]] -= mean_th;
            }
            if (eval_nll(next_theta, next_loss, next_e)) {
                double next_max_g = 0.0;
                for (int i = 0; i < n_act; ++i) {
                    const int f = ctx.active_faces[i];
                    const double ag = std::fabs(next_e[f] - target_p[f]);
                    if (ag > next_max_g) {
                        next_max_g = ag;
                    }
                }
                const bool armijo_ok = (next_loss <= loss + 1.0e-4 * alpha * slope);
                const bool polish_ok = (next_loss <= loss + 1.0e-12) && (next_max_g < 0.5 * max_g);
                if (armijo_ok || polish_ok) {
                    accepted = true;
                    break;
                }
            }
            alpha *= 0.5;
        }
        if (!accepted || next_loss > loss + 1.0e-12) {
            std::fprintf(
                stderr,
                "FAIL[4B/%s/m=%d]: Newton line search failed at step=%d (loss=%.12f next=%.12f)\n",
                name,
                include_copy_mult ? 1 : 0,
                step,
                loss,
                next_loss
            );
            return false;
        }
        std::memcpy(theta, next_theta, sizeof(theta));
        std::memcpy(cur_e, next_e, sizeof(cur_e));
        loss = next_loss;
        ++steps_taken;
    }

    final_err = 0.0;
    for (int t = 0; t < kTileFaces; ++t) {
        const double err = std::fabs(cur_e[t] - target_p[t]);
        if (err > final_err) {
            final_err = err;
        }
    }
    if (!(loss < init_loss) || final_err > 1.0e-8) {
        std::fprintf(
            stderr,
            "FAIL[4B/%s/m=%d]: NLL fit did not converge (init=%.9f final=%.9f max_err=%.3e)\n",
            name,
            include_copy_mult ? 1 : 0,
            init_loss,
            loss,
            final_err
        );
        return false;
    }

    std::printf(
        "PASS[4B/%s/m=%d]: bf_err=%.2e sum_err=%.2e fd_err=%.2e NLL=%.6f->%.6f "
        "(%d steps, fit_err=%.2e)\n",
        name,
        include_copy_mult ? 1 : 0,
        max_bf_err,
        sum_err,
        max_fd_err,
        init_loss,
        loss,
        steps_taken,
        final_err
    );
    return true;
}

bool test_4_stress_and_exact_marginals(const UnifiedTenpaiAutomaton& dfa, const mahcu::Tables& tb) {
    if (!test_4a_wave29a_stress_cases(dfa, tb)) {
        return false;
    }

    std::uint64_t rng = 0x517CC1B727220A95ULL;
    double odds[kTileFaces];
    for (int t = 0; t < kTileFaces; ++t) {
        odds[t] = 0.35 + 2.65 * uniform_unit(rng);
    }

    std::uint8_t av_a[kTileFaces] = {};
    av_a[0] = 2U;
    av_a[1] = 2U;
    av_a[2] = 2U;
    av_a[12] = 2U;
    av_a[13] = 2U;
    av_a[14] = 2U;
    av_a[24] = 2U;
    av_a[25] = 2U;
    av_a[26] = 2U;
    av_a[27] = 2U;
    av_a[28] = 2U;

    std::uint8_t av_b[kTileFaces] = {};
    av_b[0] = 3U;
    av_b[1] = 2U;
    av_b[2] = 2U;
    av_b[3] = 2U;
    av_b[4] = 2U;
    av_b[5] = 2U;
    av_b[6] = 1U;
    av_b[7] = 2U;
    av_b[8] = 3U;

    std::uint8_t av_c[kTileFaces] = {};
    for (int f : kOrphanFaces) {
        av_c[f] = 1U;
    }
    av_c[0] = 2U;
    av_c[17] = 2U;
    av_c[33] = 2U;

    std::uint8_t av_d[kTileFaces] = {};
    av_d[0] = 2U;
    av_d[1] = 2U;
    av_d[2] = 2U;
    av_d[3] = 2U;
    av_d[4] = 2U;
    av_d[27] = 2U;
    av_d[28] = 2U;
    av_d[29] = 2U;

    for (int mult = 0; mult < 2; ++mult) {
        const bool cm = (mult == 1);
        if (!verify_marginals_and_grad_case(
                "2A_ryanpeikou_chii_std",
                dfa,
                tb,
                13,
                av_a,
                odds,
                cm,
                rng
            ) ||
            !verify_marginals_and_grad_case(
                "2B_chuuren9_multiwait",
                dfa,
                tb,
                13,
                av_b,
                odds,
                cm,
                rng
            ) ||
            !verify_marginals_and_grad_case(
                "2C_kokushi_13w_1w",
                dfa,
                tb,
                13,
                av_c,
                odds,
                cm,
                rng
            ) ||
            !verify_marginals_and_grad_case(
                "2D_open_rc7_honors",
                dfa,
                tb,
                7,
                av_d,
                odds,
                cm,
                rng
            )) {
            return false;
        }
    }

    // Benchmark compute_face_marginals latency in us.
    using Clock = std::chrono::steady_clock;
    std::uint8_t bench_av[kTileFaces];
    double bench_odds[kTileFaces];
    for (int t = 0; t < kTileFaces; ++t) {
        bench_av[t] = static_cast<std::uint8_t>(2U + (splitmix64_next(rng) % 3U));
        bench_odds[t] = std::exp((uniform_unit(rng) - 0.5) * 3.0);
    }

    UnifiedTenpaiDfaWorkspace ws_bench;
    constexpr int kBenchIters = 1000;
    static constexpr int kBenchRcos[2] = {13, 7};
    volatile double bench_sink = 0.0;
    for (int ri = 0; ri < 2; ++ri) {
        const int rc_o = kBenchRcos[ri];
        if (!ws_bench.prepare(dfa, rc_o, bench_av, bench_odds, true)) {
            std::fprintf(stderr, "FAIL[4C]: bench prepare failed for rc_o=%d\n", rc_o);
            return false;
        }
        double e_out[kTileFaces] = {};
        const auto m0 = Clock::now();
        for (int it = 0; it < kBenchIters; ++it) {
            if (!ws_bench.compute_face_marginals(e_out)) {
                std::fprintf(stderr, "FAIL[4C]: bench marginals failed\n");
                return false;
            }
            bench_sink += e_out[it % kTileFaces];
        }
        const auto m1 = Clock::now();
        const double marg_us =
            std::chrono::duration<double, std::micro>(m1 - m0).count() / kBenchIters;
        double sum_e = 0.0;
        for (int t = 0; t < kTileFaces; ++t) {
            sum_e += e_out[t];
        }
        if (std::fabs(sum_e - static_cast<double>(rc_o)) > 1.0e-12 ||
            !std::isfinite(static_cast<double>(bench_sink))) {
            std::fprintf(stderr, "FAIL[4C]: bench marginal sum mismatch\n");
            return false;
        }
        std::printf(
            "BENCH[4C]: rc_o=%2d | compute_face_marginals=%.2f us (sum=%.12f)\n",
            rc_o,
            marg_us,
            sum_e
        );
    }
    return true;
}

}  // namespace hydra3_tpu_tests::unified_tenpai_dfa_host
