#include "tests/v8_report6_phase_a_host/host_tests.hpp"

namespace hydra3_tpu_tests::v8_report6_phase_a_host {

bool run_a5_mis_unbiased_case(
    const char* name,
    const UnifiedTenpaiDfa& fast_dfa,
    const MarkedGenbutsuAutomaton& marked_aut,
    const HalfSuitGenbutsuWitness& witness,
    const Joint3SeatSpec& spec,
    const DefensiveMisConfig& cfg,
    u64& rng
) {
    double i_tot = 0.0;
    double i_e = 0.0;
    double i_v = 0.0;
    u64 worlds34 = 0ULL;
    enumerate_3seat_37_integrals(spec, cfg, witness, i_tot, i_e, i_v, worlds34);
    if (worlds34 == 0ULL || i_tot <= 0.0 || i_e <= 0.0 || i_v <= 0.0 || !(i_v < i_e) ||
        !(i_e < i_tot)) {
        std::fprintf(
            stderr,
            "FAIL[7/%s]: degenerate 3-seat enumeration worlds=%llu I=(%.3e,%.3e,%.3e)\n",
            name,
            static_cast<unsigned long long>(worlds34),
            i_tot,
            i_e,
            i_v
        );
        return false;
    }

    constexpr int kBatches = 200;
    std::vector<double> est_tot(kBatches, 0.0);
    std::vector<double> est_e(kBatches, 0.0);
    std::vector<double> est_v(kBatches, 0.0);
    DefensiveMisWorkspace ws;
    std::vector<DefensiveMisSample> samples;
    u64 total_valid = 0ULL;
    u64 total_dead = 0ULL;
    double max_ratio_err = 0.0;
    double max_logw_err = 0.0;

    for (int b = 0; b < kBatches; ++b) {
        DefensiveMisBatchSummary sum{};
        if (!sample_3seat_defensive_mis_batch(
                fast_dfa,
                marked_aut,
                spec,
                cfg,
                ws,
                rng,
                samples,
                sum
            ) ||
            !sum.ok) {
            std::fprintf(stderr, "FAIL[7/%s]: MIS batch %d failed\n", name, b);
            return false;
        }
        const int k_tot = sum.k_eff[0] + sum.k_eff[1] + sum.k_eff[2];
        if (k_tot <= 0 || static_cast<int>(samples.size()) != k_tot ||
            sum.valid_count + sum.dead_end_count != k_tot || sum.k_eff[1] <= 0 ||
            sum.k_eff[2] <= 0) {
            std::fprintf(
                stderr,
                "FAIL[7/%s]: batch %d count mismatch k_tot=%d samples=%zu valid=%d dead=%d\n",
                name,
                b,
                k_tot,
                samples.size(),
                sum.valid_count,
                sum.dead_end_count
            );
            return false;
        }
        total_valid += static_cast<u64>(sum.valid_count);
        total_dead += static_cast<u64>(sum.dead_end_count);

        double bt = 0.0;
        double be = 0.0;
        double bv = 0.0;
        for (const DefensiveMisSample& s : samples) {
            if (!s.valid) {
                if (std::isfinite(s.log_w_mis)) {
                    std::fprintf(
                        stderr,
                        "FAIL[7/%s]: dead-end sample has finite log_w_mis\n",
                        name
                    );
                    return false;
                }
                continue;
            }
            bool exact_e = false;
            bool exact_v = false;
            if (!check_mis_sample_conserved_37(spec, cfg, witness, s, exact_e, exact_v)) {
                std::fprintf(stderr, "FAIL[7/%s]: 37-tile conservation/legality violation\n", name);
                return false;
            }
            if (s.in_e != exact_e || s.in_v != exact_v) {
                std::fprintf(
                    stderr,
                    "FAIL[7/%s]: event flag mismatch in_e=%d(%d) in_v=%d(%d)\n",
                    name,
                    s.in_e ? 1 : 0,
                    exact_e ? 1 : 0,
                    s.in_v ? 1 : 0,
                    exact_v ? 1 : 0
                );
                return false;
            }
            if ((s.branch_id == 1U && !s.in_e) || (s.branch_id == 2U && !s.in_v)) {
                std::fprintf(
                    stderr,
                    "FAIL[7/%s]: targeted branch %u violated forced event\n",
                    name,
                    static_cast<unsigned>(s.branch_id)
                );
                return false;
            }
            if (s.ratio_rmix_over_r0 < sum.lam[0] - 1.0e-12) {
                std::fprintf(
                    stderr,
                    "FAIL[7/%s]: defensive bound violated ratio=%.12f < lam0=%.12f\n",
                    name,
                    s.ratio_rmix_over_r0,
                    sum.lam[0]
                );
                return false;
            }
            const double exp_ratio = sum.lam[0] +
                ((s.in_e && sum.k_eff[1] > 0) ? (sum.lam[1] / sum.p_e) : 0.0) +
                ((s.in_v && sum.k_eff[2] > 0) ? (sum.lam[2] / sum.p_v) : 0.0);
            const double rerr = std::fabs(s.ratio_rmix_over_r0 - exp_ratio);
            if (rerr > max_ratio_err) {
                max_ratio_err = rerr;
            }
            const double exp_lw = s.log_w_base - std::log(s.ratio_rmix_over_r0);
            const double lwerr = std::fabs(s.log_w_mis - exp_lw);
            if (!std::isfinite(s.log_w_mis) || lwerr > max_logw_err) {
                max_logw_err = lwerr;
            }

            const double w = std::exp(s.log_w_mis);
            bt += w;
            if (s.in_e) {
                be += w;
            }
            if (s.in_v) {
                bv += w;
            }
        }
        const double inv_k = 1.0 / static_cast<double>(k_tot);
        est_tot[static_cast<std::size_t>(b)] = bt * inv_k;
        est_e[static_cast<std::size_t>(b)] = be * inv_k;
        est_v[static_cast<std::size_t>(b)] = bv * inv_k;
    }

    if (total_dead == 0ULL) {
        std::fprintf(
            stderr,
            "FAIL[7/%s]: expected non-zero dead-end count to test zero-retry rule\n",
            name
        );
        return false;
    }
    if (max_ratio_err > 1.0e-12 || max_logw_err > 1.0e-12) {
        std::fprintf(
            stderr,
            "FAIL[7/%s]: MIS identity mismatch ratio_err=%.3e logw_err=%.3e\n",
            name,
            max_ratio_err,
            max_logw_err
        );
        return false;
    }

    auto mean_se = [](const std::vector<double>& v, double& out_mean, double& out_se) {
        double s = 0.0;
        for (double x : v) {
            s += x;
        }
        out_mean = s / static_cast<double>(v.size());
        double var = 0.0;
        for (double x : v) {
            const double d = x - out_mean;
            var += d * d;
        }
        var /= static_cast<double>(v.size() - 1U);
        out_se = std::sqrt(var / static_cast<double>(v.size()));
    };

    double m_tot = 0.0;
    double se_tot = 0.0;
    double m_e = 0.0;
    double se_e = 0.0;
    double m_v = 0.0;
    double se_v = 0.0;
    mean_se(est_tot, m_tot, se_tot);
    mean_se(est_e, m_e, se_e);
    mean_se(est_v, m_v, se_v);

    const double z_tot = std::fabs(m_tot - i_tot) / se_tot;
    const double z_e = std::fabs(m_e - i_e) / se_e;
    const double z_v = std::fabs(m_v - i_v) / se_v;
    if (!(se_tot > 0.0 && se_e > 0.0 && se_v > 0.0) || z_tot > 3.5 || z_e > 3.5 || z_v > 3.5) {
        std::fprintf(
            stderr,
            "FAIL[7/%s]: unbiasedness gate failed z=(%.2f, %.2f, %.2f) "
            "est=(%.4e,%.4e,%.4e) true=(%.4e,%.4e,%.4e)\n",
            name,
            z_tot,
            z_e,
            z_v,
            m_tot,
            m_e,
            m_v,
            i_tot,
            i_e,
            i_v
        );
        return false;
    }

    std::printf(
        "  [7/%s] worlds34=%llu valid=%llu dead=%llu z=(%.2f,%.2f,%.2f) ratio_err=%.2e "
        "logw_err=%.2e OK\n",
        name,
        static_cast<unsigned long long>(worlds34),
        static_cast<unsigned long long>(total_valid),
        static_cast<unsigned long long>(total_dead),
        z_tot,
        z_e,
        z_v,
        max_ratio_err,
        max_logw_err
    );
    return true;
}

bool test_7_a5_defensive_mis_unbiasedness(
    const UnifiedTenpaiDfa& fast_dfa,
    const MarkedGenbutsuAutomaton& marked_aut,
    const HalfSuitGenbutsuWitness& witness,
    u64& rng
) {
    // 8-face 14-tile supply (rc_o = 4, 4, 4, wall = 2): guaranteed sequential dead-ends at seat 2
    // when seats 0+1 consume 4m/5m/6m leaving only honor singletons.
    Joint3SeatSpec spec{};
    spec.supply[3] = 2U;
    spec.supply[4] = 2U;
    spec.supply[5] = 2U;
    spec.supply[27] = 2U;
    spec.supply[28] = 2U;
    spec.supply[29] = 2U;
    spec.supply[30] = 1U;
    spec.supply[31] = 1U;

    for (int i = 0; i < kOpponents; ++i) {
        SeatSpec& sp = spec.seats[static_cast<std::size_t>(i)];
        sp.rc_o = 4;
        sp.tenpai_required = true;
        sp.allow_chiitoi = true;
        sp.allow_kokushi = true;
        for (int f = 0; f < kTileFaces; ++f) {
            sp.theta[static_cast<std::size_t>(f)] =
                0.18 * std::sin(static_cast<double>((i + 1) * (f + 2)));
        }
    }
    spec.seats[0].genbutsu_mask = (1ULL << 27U);

    DefensiveMisConfig cfg{};
    cfg.target_seat = 0;
    cfg.req_wait_mask = (1ULL << 4U) | (1ULL << 28U);
    cfg.dora_mult34[4] = 1U;
    cfg.dora_mult34[28] = 1U;
    cfg.d_meld = 0U;
    cfg.red_unseen_mask3 = 1U;  // red 0m flips 4m5m6m+S between E\V (2 dora) and V (3 dora)
    cfg.k_ordinary = 128;
    cfg.k_marked_ron = 32;
    cfg.k_marked_hv = 32;
    cfg.scarcity_delta = 0.25;

    // 7a: Pure-tenpai target_seat.
    if (!run_a5_mis_unbiased_case("pure_tenpai", fast_dfa, marked_aut, witness, spec, cfg, rng)) {
        return false;
    }

    // 7b: A2 shared-theta mixture target_seat.
    Joint3SeatSpec spec_mix = spec;
    spec_mix.seats[0].tenpai_required = false;
    spec_mix.seats[0].use_tenpai_mixture = true;
    spec_mix.seats[0].mix_shared_theta = true;
    spec_mix.seats[0].mix_b0 = 0.0;
    spec_mix.seats[0].mix_b1 = 0.85;
    if (!run_a5_mis_unbiased_case(
            "a2_shared_mixture",
            fast_dfa,
            marked_aut,
            witness,
            spec_mix,
            cfg,
            rng
        )) {
        return false;
    }

    // 7c: A2 two-branch distinct-theta mixture target_seat.
    Joint3SeatSpec spec_2b = spec_mix;
    spec_2b.seats[0].mix_shared_theta = false;
    spec_2b.seats[0].mix_b0 = -0.30;
    spec_2b.seats[0].mix_b1 = 0.75;
    for (int f = 0; f < kTileFaces; ++f) {
        spec_2b.seats[0].theta_tenpai[static_cast<std::size_t>(f)] =
            0.24 * std::cos(static_cast<double>(f + 5));
    }
    if (!run_a5_mis_unbiased_case(
            "a2_two_branch_mixture",
            fast_dfa,
            marked_aut,
            witness,
            spec_2b,
            cfg,
            rng
        )) {
        return false;
    }

    std::printf("[TEST 7] A5 3-seat 128/32/32 defensive MIS balance heuristic & unbiasedness OK\n");
    return true;
}

}  // namespace hydra3_tpu_tests::v8_report6_phase_a_host
