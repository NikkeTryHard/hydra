#include "tests/v8_report6_phase_a_host/host_tests.hpp"

namespace hydra3_tpu_tests::v8_report6_phase_a_host {

bool run_a2_mixture_case(
    const char* name,
    const UnifiedTenpaiDfa& fast_dfa,
    const MarkedGenbutsuAutomaton& marked_aut,
    const HalfSuitGenbutsuWitness& witness,
    const SeatSpec& spec,
    const std::array<u8, kTileFaces>& supply,
    u64& rng
) {
    struct EnumHand {
        std::array<u8, kTileFaces> h{};
        bool is_tenpai = false;
        double log_w = 0.0;
        double w = 0.0;
        double exact_p = 0.0;
    };

    std::vector<EnumHand> hands;
    std::unordered_map<Hand34Key, std::size_t, Hand34KeyHash> hand_idx;
    double z_enum = 0.0;
    double z_bag_enum = 0.0;
    double z_t_enum = 0.0;
    int tenpai_cnt = 0;
    int non_tenpai_cnt = 0;
    int first_tenpai_idx = -1;
    int first_non_tenpai_idx = -1;

    for_each_hand_on_supply(supply.data(), spec.rc_o, [&](const std::array<u8, kTileFaces>& h) {
        bool is_t = false;
        const double log_a = seat_mixture_log_a(witness, spec, h.data(), &is_t);
        if (!std::isfinite(log_a)) {
            return;
        }
        const double lm = hand_log_mult(supply.data(), h.data(), true);
        const double lw = lm + log_a;
        const double w = std::exp(lw);
        if (is_t) {
            if (first_tenpai_idx < 0) {
                first_tenpai_idx = static_cast<int>(hands.size());
            }
            ++tenpai_cnt;
        } else {
            if (first_non_tenpai_idx < 0) {
                first_non_tenpai_idx = static_cast<int>(hands.size());
            }
            ++non_tenpai_cnt;
        }
        const double lp0 = dot_theta(spec.theta, h.data());
        if (std::isfinite(lp0)) {
            z_bag_enum += std::exp(lm + lp0);
        }
        if (is_t) {
            const double lpt = spec.mix_shared_theta ? lp0 : dot_theta(spec.theta_tenpai, h.data());
            if (std::isfinite(lpt)) {
                z_t_enum += std::exp(lm + lpt);
            }
        }
        hand_idx.emplace(Hand34Key{h}, hands.size());
        hands.push_back(EnumHand{h, is_t, lw, w, 0.0});
        z_enum += w;
    });

    if (tenpai_cnt == 0 || non_tenpai_cnt == 0 || z_enum <= 0.0) {
        std::fprintf(
            stderr,
            "FAIL[1/%s]: need both tenpai (%d) and non-tenpai (%d) hands\n",
            name,
            tenpai_cnt,
            non_tenpai_cnt
        );
        return false;
    }

    const double expected_z_formula = spec.mix_shared_theta
        ? (z_bag_enum + (std::exp(spec.mix_b1) - 1.0) * z_t_enum)
        : (std::exp(spec.mix_b0) * z_bag_enum + std::exp(spec.mix_b1) * z_t_enum);
    if (std::fabs(z_enum - expected_z_formula) / z_enum > 1.0e-12) {
        std::fprintf(stderr, "FAIL[1/%s]: enumerated mixture Z formula mismatch\n", name);
        return false;
    }

    const double log_z_enum = std::log(z_enum);
    std::array<double, kTileFaces> enum_marg{};
    for (EnumHand& eh : hands) {
        eh.exact_p = eh.w / z_enum;
        for (int f = 0; f < kTileFaces; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            enum_marg[fi] += eh.exact_p * static_cast<double>(eh.h[fi]);
        }
    }

    SeatModelWorkspace ws;
    if (!ws.prepare(spec, supply.data(), true) || !ws.has_valid_hand()) {
        std::fprintf(stderr, "FAIL[1/%s]: SeatModelWorkspace::prepare failed\n", name);
        return false;
    }
    const double log_z_err = std::fabs(ws.log_z_total() - log_z_enum);
    if (log_z_err > 1.0e-12) {
        std::fprintf(
            stderr,
            "FAIL[1/%s]: log_z_total mismatch got=%.15f enum=%.15f err=%.3e\n",
            name,
            ws.log_z_total(),
            log_z_enum,
            log_z_err
        );
        return false;
    }

    double max_logq_err = 0.0;
    for (const EnumHand& eh : hands) {
        const double lq = ws.eval_log_q(eh.h.data());
        const double err = std::fabs(lq - (eh.log_w - log_z_enum));
        if (!std::isfinite(lq) || err > max_logq_err) {
            max_logq_err = err;
        }
    }
    if (max_logq_err > 1.0e-12) {
        std::fprintf(
            stderr,
            "FAIL[1/%s]: point-by-point eval_log_q max_err=%.3e > 1e-12\n",
            name,
            max_logq_err
        );
        return false;
    }

    double got_marg[kTileFaces] = {};
    if (!ws.compute_face_marginals(got_marg)) {
        std::fprintf(stderr, "FAIL[1/%s]: compute_face_marginals failed\n", name);
        return false;
    }
    double max_marg_err = 0.0;
    for (int f = 0; f < kTileFaces; ++f) {
        const double err = std::fabs(got_marg[f] - enum_marg[static_cast<std::size_t>(f)]);
        if (err > max_marg_err) {
            max_marg_err = err;
        }
    }
    if (max_marg_err > 1.0e-12) {
        std::fprintf(
            stderr,
            "FAIL[1/%s]: compute_face_marginals max_err=%.3e > 1e-12\n",
            name,
            max_marg_err
        );
        return false;
    }

    // Theorem 92 exact scarcity ratio: Z(r - e_f) / Z(r) == 1 - mu_f(r) / r_f.
    double max_scarcity_err = 0.0;
    SeatModelWorkspace ws_sub;
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        if (supply[fi] == 0U) {
            continue;
        }
        std::array<u8, kTileFaces> r_minus = supply;
        r_minus[fi] = static_cast<u8>(r_minus[fi] - 1U);
        const double rhs = 1.0 - got_marg[f] / static_cast<double>(supply[fi]);
        double lhs = 0.0;
        if (ws_sub.prepare(spec, r_minus.data(), true) && ws_sub.has_valid_hand()) {
            lhs = std::exp(ws_sub.log_z_total() - ws.log_z_total());
        }
        const double err = std::fabs(lhs - rhs);
        if (err > max_scarcity_err) {
            max_scarcity_err = err;
        }
    }
    if (max_scarcity_err > 1.0e-12) {
        std::fprintf(
            stderr,
            "FAIL[1/%s]: Theorem 92 scarcity ratio max_err=%.3e > 1e-12\n",
            name,
            max_scarcity_err
        );
        return false;
    }

    // Sampling check: 20,000 draws verify log_q_fb identity (< 1e-12) and empirical TV (< 0.02).
    constexpr int kSamples = 20000;
    std::vector<u64> counts(hands.size(), 0ULL);
    for (int s = 0; s < kSamples; ++s) {
        std::array<u8, kTileFaces> h{};
        double log_q_fb = 0.0;
        if (!ws.sample(rng, h.data(), &log_q_fb)) {
            std::fprintf(stderr, "FAIL[1/%s]: ws.sample failed at s=%d\n", name, s);
            return false;
        }
        const auto it = hand_idx.find(Hand34Key{h});
        if (it == hand_idx.end()) {
            std::fprintf(stderr, "FAIL[1/%s]: ws.sample emitted out-of-support hand\n", name);
            return false;
        }
        const double lq_eval = ws.eval_log_q(h.data());
        if (std::fabs(log_q_fb - lq_eval) > 1.0e-12) {
            std::fprintf(
                stderr,
                "FAIL[1/%s]: sample log_q_fb=%.15f != eval_log_q=%.15f\n",
                name,
                log_q_fb,
                lq_eval
            );
            return false;
        }
        ++counts[it->second];
    }
    double tv = 0.0;
    double expected_tv = 0.0;
    double emp_tenpai = 0.0;
    double exact_tenpai = 0.0;
    constexpr double kInvSqrtTwoPi = 0.3989422804014327;
    for (std::size_t i = 0U; i < hands.size(); ++i) {
        const double p = hands[i].exact_p;
        const double emp = static_cast<double>(counts[i]) / static_cast<double>(kSamples);
        tv += 0.5 * std::fabs(emp - p);
        expected_tv +=
            kInvSqrtTwoPi * std::sqrt(std::max(0.0, p * (1.0 - p)) / static_cast<double>(kSamples));
        if (hands[i].is_tenpai) {
            emp_tenpai += emp;
            exact_tenpai += p;
        }
    }
    const double tv_limit = std::max(0.02, expected_tv + 0.015);
    const double tenpai_se = std::sqrt(
        std::max(1.0e-12, exact_tenpai * (1.0 - exact_tenpai)) / static_cast<double>(kSamples)
    );
    if (tv > tv_limit || std::fabs(emp_tenpai - exact_tenpai) > 4.0 * tenpai_se) {
        std::fprintf(
            stderr,
            "FAIL[1/%s]: M=%zu empirical TV=%.5f (E[TV]=%.5f lim=%.5f) "
            "tenpai(emp=%.5f exact=%.5f se=%.5f)\n",
            name,
            hands.size(),
            tv,
            expected_tv,
            tv_limit,
            emp_tenpai,
            exact_tenpai,
            tenpai_se
        );
        return false;
    }

    // Central FD verification of eval_seat_mixture_pl_grad on BOTH a tenpai and a non-tenpai hand.
    const int obs_indices[2] = {first_tenpai_idx, first_non_tenpai_idx};
    double max_fd_err = 0.0;
    constexpr double kEps = 1.0e-6;
    for (int oi = 0; oi < 2; ++oi) {
        const EnumHand& obs = hands[static_cast<std::size_t>(obs_indices[oi])];
        SeatMixturePlGrad g{};
        if (!eval_seat_mixture_pl_grad(
                fast_dfa,
                marked_aut,
                spec,
                supply.data(),
                obs.h.data(),
                ws,
                g
            ) ||
            !g.valid) {
            std::fprintf(stderr, "FAIL[1/%s]: eval_seat_mixture_pl_grad failed\n", name);
            return false;
        }
        const double expected_nll = -(obs.log_w - log_z_enum);
        if (std::fabs(g.nll - expected_nll) > 1.0e-12) {
            std::fprintf(
                stderr,
                "FAIL[1/%s]: PL nll mismatch got=%.15f exp=%.15f\n",
                name,
                g.nll,
                expected_nll
            );
            return false;
        }
        if (spec.mix_shared_theta) {
            const double exp_pi = (std::exp(spec.mix_b1) * z_t_enum) / z_enum;
            const double exp_rho = obs.is_tenpai ? 1.0 : 0.0;
            if (std::fabs(g.pi_tenpai_branch - exp_pi) > 1.0e-12 ||
                std::fabs(g.rho_tenpai_branch - exp_rho) > 1.0e-12 ||
                std::fabs(g.grad_b0) > 1.0e-12) {
                std::fprintf(
                    stderr,
                    "FAIL[1/%s]: shared-theta pi/rho/grad_b0 mismatch pi=%.12f(%.12f) "
                    "rho=%.12f(%.12f) gb0=%.3e\n",
                    name,
                    g.pi_tenpai_branch,
                    exp_pi,
                    g.rho_tenpai_branch,
                    exp_rho,
                    g.grad_b0
                );
                return false;
            }
        } else {
            const double exp_pi = (std::exp(spec.mix_b1) * z_t_enum) / z_enum;
            const double a0 = std::exp(spec.mix_b0 + dot_theta_arr(spec.theta, obs.h));
            const double a1 = obs.is_tenpai
                ? std::exp(spec.mix_b1 + dot_theta_arr(spec.theta_tenpai, obs.h))
                : 0.0;
            const double exp_rho = a1 / (a0 + a1);
            if (std::fabs(g.pi_tenpai_branch - exp_pi) > 1.0e-12 ||
                std::fabs(g.rho_tenpai_branch - exp_rho) > 1.0e-12 ||
                std::fabs(g.grad_b0 + g.grad_b1) > 1.0e-12) {
                std::fprintf(stderr, "FAIL[1/%s]: 2-branch pi/rho/grad_b sum mismatch\n", name);
                return false;
            }
        }

        auto eval_nll_only = [&](const SeatSpec& sp) -> double {
            SeatMixturePlGrad tmp{};
            if (!eval_seat_mixture_pl_grad(
                    fast_dfa,
                    marked_aut,
                    sp,
                    supply.data(),
                    obs.h.data(),
                    ws,
                    tmp
                ) ||
                !tmp.valid) {
                return std::numeric_limits<double>::quiet_NaN();
            }
            return tmp.nll;
        };

        auto check_fd = [&](double analytic, const SeatSpec& sp_p, const SeatSpec& sp_m) -> bool {
            const double fd = (eval_nll_only(sp_p) - eval_nll_only(sp_m)) / (2.0 * kEps);
            const double err = std::fabs(analytic - fd);
            if (!std::isfinite(fd) || err > max_fd_err) {
                max_fd_err = err;
            }
            return std::isfinite(fd) && err < 1.0e-7;
        };

        {
            SeatSpec sp_p = spec;
            SeatSpec sp_m = spec;
            sp_p.mix_b0 += kEps;
            sp_m.mix_b0 -= kEps;
            if (!check_fd(g.grad_b0, sp_p, sp_m)) {
                std::fprintf(stderr, "FAIL[1/%s]: grad_b0 FD mismatch\n", name);
                return false;
            }
        }
        {
            SeatSpec sp_p = spec;
            SeatSpec sp_m = spec;
            sp_p.mix_b1 += kEps;
            sp_m.mix_b1 -= kEps;
            if (!check_fd(g.grad_b1, sp_p, sp_m)) {
                std::fprintf(stderr, "FAIL[1/%s]: grad_b1 FD mismatch\n", name);
                return false;
            }
        }
        for (int f = 0; f < kTileFaces; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            if (supply[fi] == 0U) {
                continue;
            }
            SeatSpec sp_p = spec;
            SeatSpec sp_m = spec;
            sp_p.theta[fi] += kEps;
            sp_m.theta[fi] -= kEps;
            if (!check_fd(g.grad_theta0[fi], sp_p, sp_m)) {
                std::fprintf(stderr, "FAIL[1/%s]: grad_theta0[%d] FD mismatch\n", name, f);
                return false;
            }
            if (!spec.mix_shared_theta) {
                SeatSpec sp1_p = spec;
                SeatSpec sp1_m = spec;
                sp1_p.theta_tenpai[fi] += kEps;
                sp1_m.theta_tenpai[fi] -= kEps;
                if (!check_fd(g.grad_theta1[fi], sp1_p, sp1_m)) {
                    std::fprintf(stderr, "FAIL[1/%s]: grad_theta1[%d] FD mismatch\n", name, f);
                    return false;
                }
            }
        }
    }

    std::printf(
        "  [1/%s] hands=%zu (T=%d, NT=%d) logZ_err=%.2e logQ_err=%.2e marg_err=%.2e "
        "scarcity_err=%.2e fd_err=%.2e TV=%.4f OK\n",
        name,
        hands.size(),
        tenpai_cnt,
        non_tenpai_cnt,
        log_z_err,
        max_logq_err,
        max_marg_err,
        max_scarcity_err,
        max_fd_err,
        tv
    );
    return true;
}

}  // namespace hydra3_tpu_tests::v8_report6_phase_a_host
