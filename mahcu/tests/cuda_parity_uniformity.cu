#include "cuda_parity_support.cuh"

namespace cuda_parity_test {

bool run_zero_call_identity_test(const mahcu::Tables& tables) {
    const int games = 128;
    const int steps = 160;
    const mahcu::u64 base_seed = 0x77777777ULL;
    mahcu::EngineConfig cfg_lin{};
    cfg_lin.per_seat_draw_queues = false;
    mahcu::EngineConfig cfg_ps{};
    cfg_ps.per_seat_draw_queues = true;

    for (int g = 0; g < games; ++g) {
        const mahcu::u64 seed = mahcu::lane_seed(base_seed, g);
        mahcu::u32 d_lin = 0U;
        mahcu::u32 d_ps = 0U;
        mahcu::State s_lin{};
        mahcu::State s_ps{};
        mahcu::reset_with_seed(tables, s_lin, seed, d_lin, cfg_lin);
        mahcu::reset_with_seed(tables, s_ps, seed, d_ps, cfg_ps);
        mahcu::WallRng rng{seed ^ 0x111122223333ULL};
        for (int s = 0; s < steps; ++s) {
            if (s_lin.terminated || s_lin.truncated) {
                mahcu::reset_with_seed(tables, s_lin, seed, d_lin, cfg_lin);
                mahcu::reset_with_seed(tables, s_ps, seed, d_ps, cfg_ps);
            }
            const int act = choose_no_call_action(s_lin, rng);
            mahcu::step_with_seed(tables, s_lin, act, seed, d_lin, cfg_lin);
            mahcu::step_with_seed(tables, s_ps, act, seed, d_ps, cfg_ps);
            if (s_lin.current_player != s_ps.current_player ||
                s_lin.round.last_draw != s_ps.round.last_draw ||
                s_lin.round.next_deck_ix != s_ps.round.next_deck_ix ||
                std::memcmp(
                    s_lin.players.hand_with_red,
                    s_ps.players.hand_with_red,
                    sizeof(s_lin.players.hand_with_red)
                ) != 0 ||
                std::memcmp(s_lin.round.score, s_ps.round.score, sizeof(s_lin.round.score)) != 0 ||
                std::memcmp(
                    s_lin.legal_action_mask,
                    s_ps.legal_action_mask,
                    sizeof(s_lin.legal_action_mask)
                ) != 0) {
                fail_msg(g, s, "zero_call_identity");
                return false;
            }
        }
    }
    std::printf(
        "PASS [1C]: zero-call exact identity verified (%d games x %d steps: "
        "per_seat == standard bit-for-bit)\n",
        games,
        steps
    );
    return true;
}

bool run_marginal_uniformity_100k(const mahcu::Tables& tables) {
    // Collect >= 120,000 live-wall draws under aggressive call-heavy play with
    // per_seat_draw_queues=true and test Pearson chi-squared across all 37
    // physical faces (expected 4/136 for non-5s, 3/136 for black 5s, 1/136 for red 5s).
    mahcu::EngineConfig cfg{};
    cfg.per_seat_draw_queues = true;

    std::array<std::uint64_t, mahcu::kTileTypesWithRed> total_counts{};
    std::array<std::array<std::uint64_t, mahcu::kTileTypesWithRed>, mahcu::kPlayers> seat_counts{};
    std::uint64_t total_draws = 0;
    std::uint64_t overflow_draws = 0;

    const std::uint64_t target_draws = 120000;
    for (int g = 0; total_draws < target_draws; ++g) {
        const mahcu::u64 seed = mahcu::lane_seed(0x9876543210ULL, g);
        mahcu::u32 deal = 0U;
        mahcu::State st{};
        mahcu::reset_with_seed(tables, st, seed, deal, cfg);
        mahcu::WallRng rng{seed ^ 0xABCDEF01ULL};
        // Record dealer's opening draw.
        if (st.round.last_draw >= 0 && st.round.last_draw < mahcu::kTileTypesWithRed) {
            const auto face = static_cast<std::size_t>(st.round.last_draw);
            const auto seat = static_cast<std::size_t>(st.current_player);
            ++total_counts[face];
            ++seat_counts[seat][face];
            ++total_draws;
        }
        for (int s = 0; s < 300 && total_draws < target_draws; ++s) {
            if (st.terminated || st.truncated) {
                mahcu::reset_with_seed(tables, st, seed, deal, cfg);
                if (st.round.last_draw >= 0 && st.round.last_draw < mahcu::kTileTypesWithRed) {
                    const auto face = static_cast<std::size_t>(st.round.last_draw);
                    const auto seat = static_cast<std::size_t>(st.current_player);
                    ++total_counts[face];
                    ++seat_counts[seat][face];
                    ++total_draws;
                }
            }
            const int prev_nd = st.round.next_deck_ix;
            const mahcu::u8 prev_cnt[4] = {
                st.round.seat_draw_cnt[0],
                st.round.seat_draw_cnt[1],
                st.round.seat_draw_cnt[2],
                st.round.seat_draw_cnt[3],
            };
            const int prev_dealer = st.round.dealer;
            const int act = choose_call_heavy_action(st, rng);
            mahcu::step_with_seed(tables, st, act, seed, deal, cfg);
            // Detect a live-wall draw (not a round reset or rinshan draw).
            if (st.round.next_deck_ix == prev_nd - 1 && st.round.last_draw >= 0 &&
                st.round.last_draw < mahcu::kTileTypesWithRed) {
                const auto face = static_cast<std::size_t>(st.round.last_draw);
                const auto seat = static_cast<std::size_t>(st.current_player);
                ++total_counts[face];
                ++seat_counts[seat][face];
                ++total_draws;
                const int rel = (st.current_player - prev_dealer) & 3;
                const int prim_ix =
                    mahcu::kFirstDrawIndex - (4 * static_cast<int>(prev_cnt[seat]) + rel);
                if (prim_ix < mahcu::kDeadWallTiles) {
                    ++overflow_draws;
                }
            }
        }
    }

    auto expected_copies = [](int face) -> double {
        if (face >= mahcu::kTileTypes) {
            return 1.0;
        }
        if (mahcu::is_five_type(face)) {
            return 3.0;
        }
        return 4.0;
    };

    auto compute_chi2 = [&](const std::array<std::uint64_t, mahcu::kTileTypesWithRed>& counts) {
        double n_tot = 0.0;
        for (const auto c : counts) {
            n_tot += static_cast<double>(c);
        }
        double chi2 = 0.0;
        for (int f = 0; f < mahcu::kTileTypesWithRed; ++f) {
            const double exp_f = n_tot * (expected_copies(f) / 136.0);
            const double diff = static_cast<double>(counts[static_cast<std::size_t>(f)]) - exp_f;
            chi2 += (diff * diff) / exp_f;
        }
        return chi2;
    };

    const double chi2_all = compute_chi2(total_counts);
    double max_seat_chi2 = 0.0;
    for (int p = 0; p < mahcu::kPlayers; ++p) {
        const double sc = compute_chi2(seat_counts[static_cast<std::size_t>(p)]);
        max_seat_chi2 = std::max(max_seat_chi2, sc);
    }

    // df = 36: critical value at p = 0.001 is 67.985; mean = 36.0, std = 8.49.
    if (chi2_all > 68.0 || max_seat_chi2 > 75.0) {
        std::printf(
            "FAIL [2]: marginal uniformity chi2 too high: all=%.2f max_seat=%.2f (draws=%llu)\n",
            chi2_all,
            max_seat_chi2,
            static_cast<unsigned long long>(total_draws)
        );
        ++g_failures;
        return false;
    }
    std::printf(
        "PASS [2]: 120k-draw marginal uniformity (per_seat_draw_queues=true, call-heavy): "
        "draws=%llu overflow_draws=%llu chi2_all=%.2f/36 max_seat_chi2=%.2f/36\n",
        static_cast<unsigned long long>(total_draws),
        static_cast<unsigned long long>(overflow_draws),
        chi2_all,
        max_seat_chi2
    );
    return true;
}

}  // namespace cuda_parity_test
