#include "v72_search_r34_state.cuh"

namespace hydra3::v72 {

void SearchR34Run::run_halving() {
    flat_single_wave = cfg.ataraxos_core && (m0 * K_eff <= max_roll_lanes_);
    eff_sparta_z = cfg.ataraxos_core ? 0.0F : cfg.sparta_z;
    total_rounds_est = 1;
    if (!flat_single_wave) {
        for (int tmp_m = m0; tmp_m > 2; tmp_m = std::max(2, tmp_m / 2)) {
            ++total_rounds_est;
        }
    }
    world_cursor = 0;
    round_idx = 0;
    last_prior_se = 0.0;
    last_prior_z_raw = 0.0F;
    while (surv.size() >= 2U) {
        const int M = static_cast<int>(surv.size());
        const int rounds_left = std::max(1, total_rounds_est - round_idx);
        const int cap_k = std::max(1, max_roll_lanes_ / M);
        int world_offset = 0;
        int Kr = 1;
        if (world_cursor < K_eff) {
            const int rem_k = K_eff - world_cursor;
            const int slice_target = (rounds_left > 1) ? std::max(1, rem_k / rounds_left) : rem_k;
            Kr = std::max(1, std::min({cap_k, rem_k, slice_target}));
            world_offset = world_cursor;
            world_cursor += Kr;
        } else {
            Kr = std::max(1, std::min(K_eff, cap_k));
            world_offset = 0;
        }

        // Optional Executable Continuation Policy Portfolio on final top-2 round (Frontier §2.3)
        const int n_pol = (cfg.enable_policy_portfolio && M == 2) ? 3 : 1;
        std::vector<double> world_u(static_cast<Sz>(M) * static_cast<Sz>(Kr), 0.0);
        std::vector<double> world_g(static_cast<Sz>(M) * static_cast<Sz>(Kr), 0.0);
        std::vector<int> s_idx_round(static_cast<Sz>(Kr), 0);
        std::vector<int> orig_wk_round(static_cast<Sz>(Kr), 0);
        for (int k = 0; k < Kr; ++k) {
            s_idx_round[static_cast<Sz>(k)] = world_perm_compact[static_cast<Sz>(world_offset + k)];
            orig_wk_round[static_cast<Sz>(k)] = world_perm_orig[static_cast<Sz>(world_offset + k)];
        }
        double best_pol_ev = -1.0e30;
        int best_pol = 0;
        for (int pol = 0; pol < n_pol; ++pol) {
            run_rollout_wave(surv, world_offset, Kr, pol, orig_wk_round.data());
            std::vector<double> pol_world_u(static_cast<Sz>(M) * static_cast<Sz>(Kr), 0.0);
            std::vector<double> pol_world_g(static_cast<Sz>(M) * static_cast<Sz>(Kr), 0.0);
            std::vector<double> pol_q(static_cast<Sz>(M), 0.0);
            for (int m = 0; m < M; ++m) {
                const int orig_idx = surv[static_cast<Sz>(m)];
                std::vector<double> g_vec(static_cast<Sz>(Kr), 0.0);
                double s = 0.0;
                for (int k = 0; k < Kr; ++k) {
                    const int orig_wk = orig_wk_round[static_cast<Sz>(k)];
                    double u_k = static_cast<double>(h_leaf_util_pin_[m * Kr + k]);
                    g_vec[static_cast<Sz>(k)] = u_k;
                    pol_world_g[static_cast<Sz>(m) * static_cast<Sz>(Kr) + static_cast<Sz>(k)] =
                        u_k;
                    if (use_cv) {
                        const double q_wk =
                            static_cast<double>(h_q_kxa_pin_
                                                    [static_cast<Sz>(orig_wk) * static_cast<Sz>(A) +
                                                     static_cast<Sz>(orig_idx)]);
                        u_k = q_cheap_mean[static_cast<Sz>(orig_idx)] + (u_k - q_wk);
                    }
                    // Bug 3A: under Ataraxos-Core, use exact per-world rollout u_k directly in
                    // Oorasu instead of smearing 50/50 with Rung-3 q_r3.
                    if (is_oorasu && !cfg.ataraxos_core) {
                        u_k = 0.5 * u_k + 0.5 * static_cast<double>(res.q_r3[orig_idx]);
                    }
                    pol_world_u[static_cast<Sz>(m) * static_cast<Sz>(Kr) + static_cast<Sz>(k)] =
                        u_k;
                    s += u_k;
                }
                if (use_strat) {
                    std::vector<double> c_all(static_cast<Sz>(K_eff), 0.0);
                    for (int j = 0; j < K_eff; ++j) {
                        const int orig_w = valid_worlds[static_cast<Sz>(j)];
                        c_all[static_cast<Sz>(j)] =
                            static_cast<double>(h_q_kxa_pin_
                                                    [static_cast<Sz>(orig_w) * static_cast<Sz>(A) +
                                                     static_cast<Sz>(orig_idx)]);
                    }
                    double est = v72_stratified_residual_mean(
                        c_all.data(),
                        K_eff,
                        strat_of.data(),
                        2,
                        s_idx_round.data(),
                        g_vec.data(),
                        Kr
                    );
                    if (is_oorasu && !cfg.ataraxos_core) {
                        est = 0.5 * est + 0.5 * static_cast<double>(res.q_r3[orig_idx]);
                    }
                    pol_q[static_cast<Sz>(m)] = est;
                } else {
                    pol_q[static_cast<Sz>(m)] = s / static_cast<double>(Kr);
                }
            }
            const double mx_ev = *std::max_element(pol_q.begin(), pol_q.end());
            if (pol == 0 || mx_ev > best_pol_ev) {
                best_pol_ev = mx_ev;
                best_pol = pol;
                world_u = std::move(pol_world_u);
                world_g = std::move(pol_world_g);
                for (int m = 0; m < M; ++m) {
                    res.q_r4[surv[static_cast<Sz>(m)]] =
                        static_cast<float>(pol_q[static_cast<Sz>(m)]);
                }
            }
        }
        res.best_continuation_policy = best_pol;

        auto god_score_of = [&](int idx) -> double {
            return use_tau ? (static_cast<double>(log_pi[static_cast<Sz>(idx)]) +
                              static_cast<double>(res.q_r4[idx]) * static_cast<double>(inv_eff_tau))
                           : static_cast<double>(res.q_r4[idx]);
        };

        std::vector<int> order(static_cast<Sz>(M));
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int x, int y) {
            return god_score_of(surv[static_cast<Sz>(x)]) > god_score_of(surv[static_cast<Sz>(y)]);
        });

        // Signed Paired-CRN Welch z (or matching Stratified Residual z when use_strat is active)
        // on both raw Q difference and the God-Equation objective difference:
        //   d = eff_tau * (log_pi[a1] - log_pi[a2]) + (Q_hat(a1) - Q_hat(a2))
        // NEVER uses std::fabs(md): negative md MUST NOT trigger early stopping or SPARTA pass!
        auto paired_stats = [&](int m1,
                                int m2,
                                double& se_out,
                                float& z_raw_out,
                                float& z_god_out) {
            se_out = 0.0;
            z_raw_out = 0.0F;
            z_god_out = 0.0F;
            if (Kr < 2 || m1 == m2) {
                return;
            }
            const int a1 = surv[static_cast<Sz>(m1)];
            const int a2 = surv[static_cast<Sz>(m2)];
            const double prior_delta = use_tau
                ? (static_cast<double>(eff_tb) *
                   (static_cast<double>(log_pi[static_cast<Sz>(a1)]) -
                    static_cast<double>(log_pi[static_cast<Sz>(a2)])))
                : 0.0;
            auto ratio_clamp = [](double num, double se) -> float {
                if (se > 1.0e-7) {
                    return std::clamp(static_cast<float>(num / se), -20.0F, 20.0F);
                }
                return (num > 1.0e-7) ? 20.0F : ((num < -1.0e-7) ? -20.0F : 0.0F);
            };
            if (use_strat) {
                const double q_diff =
                    static_cast<double>(res.q_r4[a1]) - static_cast<double>(res.q_r4[a2]);
                const double md = prior_delta + q_diff;
                std::vector<double> c_diff_all(static_cast<Sz>(K_eff), 0.0);
                for (int j = 0; j < K_eff; ++j) {
                    const int orig_w = valid_worlds[static_cast<Sz>(j)];
                    c_diff_all[static_cast<Sz>(j)] =
                        static_cast<double>(
                            h_q_kxa_pin_
                                [static_cast<Sz>(orig_w) * static_cast<Sz>(A) + static_cast<Sz>(a1)]
                        ) -
                        static_cast<double>(
                            h_q_kxa_pin_
                                [static_cast<Sz>(orig_w) * static_cast<Sz>(A) + static_cast<Sz>(a2)]
                        );
                }
                std::vector<double> g_diff_s(static_cast<Sz>(Kr), 0.0);
                for (int k = 0; k < Kr; ++k) {
                    g_diff_s[static_cast<Sz>(k)] =
                        world_g[static_cast<Sz>(m1) * static_cast<Sz>(Kr) + static_cast<Sz>(k)] -
                        world_g[static_cast<Sz>(m2) * static_cast<Sz>(Kr) + static_cast<Sz>(k)];
                }
                se_out = ((is_oorasu && !cfg.ataraxos_core) ? 0.5 : 1.0) *
                    v72_stratified_paired_se(
                             c_diff_all.data(),
                             K_eff,
                             strat_of.data(),
                             2,
                             s_idx_round.data(),
                             g_diff_s.data(),
                             Kr
                    );
                z_raw_out = ratio_clamp(q_diff, se_out);
                z_god_out = ratio_clamp(md, se_out);
                return;
            }
            double md_raw = 0.0;
            for (int k = 0; k < Kr; ++k) {
                md_raw +=
                    (world_u[static_cast<Sz>(m1) * static_cast<Sz>(Kr) + static_cast<Sz>(k)] -
                     world_u[static_cast<Sz>(m2) * static_cast<Sz>(Kr) + static_cast<Sz>(k)]);
            }
            md_raw /= static_cast<double>(Kr);
            double var = 0.0;
            for (int k = 0; k < Kr; ++k) {
                const double d =
                    (world_u[static_cast<Sz>(m1) * static_cast<Sz>(Kr) + static_cast<Sz>(k)] -
                     world_u[static_cast<Sz>(m2) * static_cast<Sz>(Kr) + static_cast<Sz>(k)]) -
                    md_raw;
                var += d * d;
            }
            se_out = std::sqrt(var / (static_cast<double>(Kr) * static_cast<double>(Kr - 1)));
            z_raw_out = ratio_clamp(md_raw, se_out);
            z_god_out = ratio_clamp(prior_delta + md_raw, se_out);
        };

        double se_top2 = 0.0;
        float z_raw_top2 = 0.0F;
        float z_pair = 0.0F;
        if (M >= 2) {
            paired_stats(order[0], order[1], se_top2, z_raw_top2, z_pair);
        }
        res.sparta_z_top2 = z_pair;

        // Track exact signed z(rank-1, prior_best) whenever prior_best is in the active set!
        int prior_m = -1;
        for (int m = 0; m < M; ++m) {
            if (surv[static_cast<Sz>(m)] == prior_best) {
                prior_m = m;
                break;
            }
        }
        if (prior_m >= 0) {
            // Strictly measure challenger evidence against prior_best; report 0 when prior wins
            // so confident agreements never inflate override z diagnostics (use sparta_z_top2).
            if (order[0] == prior_m) {
                last_prior_se = 0.0;
                last_prior_z_raw = 0.0F;
                res.sparta_z_vs_prior = 0.0F;
            } else {
                paired_stats(
                    order[0],
                    prior_m,
                    last_prior_se,
                    last_prior_z_raw,
                    res.sparta_z_vs_prior
                );
            }
        }

        ++round_idx;
        res.rounds_run = round_idx;

        // Bonferroni / multiple-testing adjustment across halving checks (M > 2)
        const float stop_z =
            eff_sparta_z * std::sqrt(1.0F + 0.25F * static_cast<float>(std::max(0, round_idx - 1)));
        if (flat_single_wave || M <= 2 || (eff_sparta_z > 0.0F && z_pair >= stop_z)) {
            break;
        }
        const int next_m = std::max(2, M / 2);
        std::vector<int> next_surv;
        next_surv.reserve(static_cast<Sz>(next_m));
        for (int i = 0; i < next_m; ++i) {
            next_surv.push_back(surv[static_cast<Sz>(order[static_cast<Sz>(i)])]);
        }
        if (cfg.use_sparta_guard &&
            std::find(next_surv.begin(), next_surv.end(), prior_best) == next_surv.end()) {
            next_surv.back() = prior_best;
        }
        surv = std::move(next_surv);
    }
}

}  // namespace hydra3::v72
