#include "tests/v8_report6_phase_a_host/host_tests.hpp"

namespace hydra3_tpu_tests::v8_report6_phase_a_host {

bool test_8_a5_realistic_13tile_benchmark_and_collapse(
    const UnifiedTenpaiDfa& fast_dfa,
    const MarkedGenbutsuAutomaton& marked_aut,
    const HalfSuitGenbutsuWitness& witness,
    u64& rng
) {
    // Realistic late-game 34-face unseen supply (72 unseen tiles, rc_o = 13/13/13, 33 wall tiles).
    static constexpr u8 kLateSupply[kTileFaces] = {
        2, 2, 3, 2, 3, 2, 2, 2, 2,  // man (5m = 3 incl 0m)
        2, 3, 2, 3, 3, 2, 2, 2, 1,  // pin (5p = 3 incl 0p)
        2, 2, 3, 2, 3, 2, 3, 2, 1,  // sou (5s = 3 incl 0s)
        2, 2, 2, 2, 2, 1, 1,  // honors
    };

    Joint3SeatSpec spec{};
    for (int f = 0; f < kTileFaces; ++f) {
        spec.supply[static_cast<std::size_t>(f)] = kLateSupply[f];
    }
    for (int i = 0; i < kOpponents; ++i) {
        SeatSpec& sp = spec.seats[static_cast<std::size_t>(i)];
        sp.rc_o = 13;
        sp.allow_chiitoi = true;
        sp.allow_kokushi = true;
        for (int f = 0; f < kTileFaces; ++f) {
            sp.theta[static_cast<std::size_t>(f)] =
                0.22 * std::cos(static_cast<double>((i + 1) * (f + 3)) * 0.71);
        }
    }
    // Seat 0: Riichi target with 5 genbutsu discards.
    spec.seats[0].tenpai_required = true;
    spec.seats[0].genbutsu_mask =
        (1ULL << 0U) | (1ULL << 8U) | (1ULL << 27U) | (1ULL << 32U) | (1ULL << 33U);
    // Seat 1: Non-Riichi A2 mixture opponent.
    spec.seats[1].tenpai_required = false;
    spec.seats[1].use_tenpai_mixture = true;
    spec.seats[1].mix_shared_theta = true;
    spec.seats[1].mix_b0 = 0.0;
    spec.seats[1].mix_b1 = 0.50;
    spec.seats[1].genbutsu_mask = (1ULL << 17U) | (1ULL << 26U);
    // Seat 2: Unconstrained bag opponent.
    spec.seats[2].tenpai_required = false;

    DefensiveMisWorkspace ws;
    std::vector<DefensiveMisSample> samples;

    // 8a: Zero-V auto-collapse check (zero dora indicators, zero unseen reds, d_meld = 0).
    {
        DefensiveMisConfig cfg_zero_v{};
        cfg_zero_v.target_seat = 0;
        cfg_zero_v.req_wait_mask = (1ULL << 3U) | (1ULL << 12U) | (1ULL << 21U);
        cfg_zero_v.d_meld = 0U;
        cfg_zero_v.red_unseen_mask3 = 0U;
        cfg_zero_v.k_ordinary = 128;
        cfg_zero_v.k_marked_ron = 32;
        cfg_zero_v.k_marked_hv = 32;
        cfg_zero_v.scarcity_delta = 0.25;

        DefensiveMisBatchSummary sum{};
        if (!sample_3seat_defensive_mis_batch(
                fast_dfa,
                marked_aut,
                spec,
                cfg_zero_v,
                ws,
                rng,
                samples,
                sum
            ) ||
            !sum.ok) {
            std::fprintf(stderr, "FAIL[8a]: zero-V auto-collapse batch failed\n");
            return false;
        }
        if (sum.k_eff[2] != 0 || sum.lam[2] != 0.0 || sum.p_v != 0.0 ||
            std::fabs((sum.lam[0] + sum.lam[1] + sum.lam[2]) - 1.0) > 1.0e-12) {
            std::fprintf(
                stderr,
                "FAIL[8a]: zero-V did not auto-collapse cleanly k_eff=(%d,%d,%d) "
                "lam=(%.4f,%.4f,%.4f) p_v=%.3e\n",
                sum.k_eff[0],
                sum.k_eff[1],
                sum.k_eff[2],
                sum.lam[0],
                sum.lam[1],
                sum.lam[2],
                sum.p_v
            );
            return false;
        }
        for (const DefensiveMisSample& s : samples) {
            if (s.branch_id == 2U) {
                std::fprintf(stderr, "FAIL[8a]: emitted branch 2 sample despite zero-V collapse\n");
                return false;
            }
            if (!s.valid) {
                continue;
            }
            bool exact_e = false;
            bool exact_v = false;
            if (!check_mis_sample_conserved_37(spec, cfg_zero_v, witness, s, exact_e, exact_v) ||
                s.in_e != exact_e || s.in_v || exact_v) {
                std::fprintf(stderr, "FAIL[8a]: conservation/furiten/V error in zero-V collapse\n");
                return false;
            }
        }
        std::printf(
            "  [8a/zero_V_collapse] k_eff=(%d,%d,%d) lam=(%.3f,%.3f,%.3f) valid=%d/%zu OK\n",
            sum.k_eff[0],
            sum.k_eff[1],
            sum.k_eff[2],
            sum.lam[0],
            sum.lam[1],
            sum.lam[2],
            sum.valid_count,
            samples.size()
        );
    }

    // 8b: Full realistic 13-tile 3-seat 128/32/32 benchmark.
    DefensiveMisConfig cfg{};
    cfg.target_seat = 0;
    cfg.req_wait_mask = (1ULL << 3U) | (1ULL << 12U) | (1ULL << 21U);
    cfg.dora_mult34[4] = 1U;
    cfg.dora_mult34[13] = 1U;
    cfg.d_meld = 0U;
    cfg.red_unseen_mask3 = 7U;
    cfg.k_ordinary = 128;
    cfg.k_marked_ron = 32;
    cfg.k_marked_hv = 32;
    cfg.scarcity_delta = 0.25;

    // Warmup 2 roots.
    for (int w = 0; w < 2; ++w) {
        DefensiveMisBatchSummary warm{};
        if (!sample_3seat_defensive_mis_batch(
                fast_dfa,
                marked_aut,
                spec,
                cfg,
                ws,
                rng,
                samples,
                warm
            ) ||
            !warm.ok) {
            std::fprintf(stderr, "FAIL[8b]: warmup root %d failed\n", w);
            return false;
        }
    }

    // Verify 10 full roots for 0 conservation errors and 0 furiten/event violations.
    constexpr int kVerifyRoots = 10;
    u64 valid_tot = 0ULL;
    u64 dead_tot = 0ULL;
    DefensiveMisBatchSummary last_sum{};
    for (int r = 0; r < kVerifyRoots; ++r) {
        if (!sample_3seat_defensive_mis_batch(
                fast_dfa,
                marked_aut,
                spec,
                cfg,
                ws,
                rng,
                samples,
                last_sum
            ) ||
            !last_sum.ok) {
            std::fprintf(stderr, "FAIL[8b]: verify root %d failed\n", r);
            return false;
        }
        valid_tot += static_cast<u64>(last_sum.valid_count);
        dead_tot += static_cast<u64>(last_sum.dead_end_count);
        for (const DefensiveMisSample& s : samples) {
            if (!s.valid) {
                continue;
            }
            bool exact_e = false;
            bool exact_v = false;
            if (!check_mis_sample_conserved_37(spec, cfg, witness, s, exact_e, exact_v) ||
                s.in_e != exact_e || s.in_v != exact_v || (s.branch_id == 1U && !s.in_e) ||
                (s.branch_id == 2U && !s.in_v) ||
                s.ratio_rmix_over_r0 < last_sum.lam[0] - 1.0e-12 || !std::isfinite(s.log_w_mis)) {
                std::fprintf(
                    stderr,
                    "FAIL[8b]: invariant violation on realistic 13-tile root %d\n",
                    r
                );
                return false;
            }
        }
    }

    // Pure untimed-overhead benchmark over 20 roots.
    constexpr int kBenchRoots = 20;
    const auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < kBenchRoots; ++r) {
        if (!sample_3seat_defensive_mis_batch(
                fast_dfa,
                marked_aut,
                spec,
                cfg,
                ws,
                rng,
                samples,
                last_sum
            ) ||
            !last_sum.ok) {
            std::fprintf(stderr, "FAIL[8b]: bench root %d failed\n", r);
            return false;
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double us_per_root = std::chrono::duration<double, std::micro>(t1 - t0).count() /
        static_cast<double>(kBenchRoots);

    if (last_sum.k_eff[1] != 32 || last_sum.k_eff[2] != 32 || valid_tot == 0ULL) {
        std::fprintf(stderr, "FAIL[8b]: expected active 128/32/32 branches on realistic supply\n");
        return false;
    }

    std::printf(
        "[TEST 8] A5 realistic 13-tile 3-seat 128/32/32 bench: %.1f us/root "
        "(valid=%llu, dead=%llu, p_e=%.4f, p_v=%.4f, k_eff=%d/%d/%d) OK\n",
        us_per_root,
        static_cast<unsigned long long>(valid_tot),
        static_cast<unsigned long long>(dead_tot),
        last_sum.p_e,
        last_sum.p_v,
        last_sum.k_eff[0],
        last_sum.k_eff[1],
        last_sum.k_eff[2]
    );
    return true;
}

}  // namespace hydra3_tpu_tests::v8_report6_phase_a_host
