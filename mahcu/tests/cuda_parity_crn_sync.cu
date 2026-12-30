#include "cuda_parity_support.cuh"

namespace cuda_parity_test {

struct ForkSyncStats {
    std::uint64_t chi_forks = 0;
    std::uint64_t chi_noncaller_draws = 0;
    std::uint64_t chi_noncaller_matches = 0;
    std::uint64_t pon_forks = 0;
    std::uint64_t pon_noncaller_draws = 0;
    std::uint64_t pon_noncaller_matches = 0;
};

// Collect paired (Call vs Pass) forks on both CPU and GPU and measure the exact
// draw-stream match rate on non-calling seats over the next K draws per seat.
ForkSyncStats measure_fork_sync(const mahcu::Tables& tables, bool per_seat_queues) {
    mahcu::EngineConfig cfg{};
    cfg.per_seat_draw_queues = per_seat_queues;

    const std::size_t target_per_kind = 256;
    std::vector<mahcu::State> fork_states;
    std::vector<int> fork_call_actions;
    std::vector<bool> fork_is_pon;
    std::vector<int> fork_callers;
    fork_states.reserve(target_per_kind * 2);
    fork_call_actions.reserve(target_per_kind * 2);
    fork_is_pon.reserve(target_per_kind * 2);
    fork_callers.reserve(target_per_kind * 2);

    std::size_t n_chi = 0;
    std::size_t n_pon = 0;
    for (int g = 0; (n_chi < target_per_kind || n_pon < target_per_kind) && g < 2000; ++g) {
        const mahcu::u64 seed = mahcu::lane_seed(0xF02C0DEULL, g);
        mahcu::u32 deal = 0U;
        mahcu::State st{};
        mahcu::reset_with_seed(tables, st, seed, deal, cfg);
        mahcu::WallRng rng{seed ^ 0x33334444ULL};
        for (int s = 0; s < 160 && (n_chi < target_per_kind || n_pon < target_per_kind); ++s) {
            if (st.terminated || st.truncated ||
                st.round.next_deck_ix < st.round.last_deck_ix + 24) {
                break;
            }
            if (st.legal_action_mask[mahcu::kActionPass] != 0U) {
                int pon_act = -1;
                if (st.legal_action_mask[mahcu::kActionPon] != 0U) {
                    pon_act = mahcu::kActionPon;
                } else if (st.legal_action_mask[mahcu::kActionPonRed] != 0U) {
                    pon_act = mahcu::kActionPonRed;
                }
                int chi_act = -1;
                for (int a = mahcu::kActionChiL; a <= mahcu::kActionChiRRed; ++a) {
                    if (st.legal_action_mask[a] != 0U) {
                        chi_act = a;
                        break;
                    }
                }
                if (pon_act >= 0 && n_pon < target_per_kind) {
                    fork_states.push_back(st);
                    fork_call_actions.push_back(pon_act);
                    fork_is_pon.push_back(true);
                    fork_callers.push_back(st.current_player);
                    ++n_pon;
                } else if (chi_act >= 0 && n_chi < target_per_kind) {
                    fork_states.push_back(st);
                    fork_call_actions.push_back(chi_act);
                    fork_is_pon.push_back(false);
                    fork_callers.push_back(st.current_player);
                    ++n_chi;
                }
            }
            const int act = choose_no_call_action(st, rng);
            mahcu::step_with_seed(tables, st, act, seed, deal, cfg);
        }
    }

    const int n_forks = static_cast<int>(fork_states.size());
    const int total_lanes = n_forks * 2;
    // Upload paired states [0..n_forks-1] = Call, [n_forks..2*n_forks-1] = Pass
    // into CudaBatch so the sync measurement also exercises GPU fast_hot/fast_cold!
    std::vector<mahcu::State> paired(static_cast<std::size_t>(total_lanes));
    for (int i = 0; i < n_forks; ++i) {
        paired[static_cast<std::size_t>(i)] = fork_states[static_cast<std::size_t>(i)];
        paired[static_cast<std::size_t>(n_forks + i)] = fork_states[static_cast<std::size_t>(i)];
    }

    mahcu::CudaBatch gpu(tables, cfg, total_lanes, 0xABCDULL);
    gpu.upload_states_async(paired.data(), total_lanes);
    gpu.synchronize();

    std::vector<mahcu::i32> step_acts(static_cast<std::size_t>(total_lanes), 0);
    std::vector<mahcu::State> cur_states(static_cast<std::size_t>(total_lanes));
    std::vector<std::array<std::vector<int>, mahcu::kPlayers>> draws_call(
        static_cast<std::size_t>(n_forks)
    );
    std::vector<std::array<std::vector<int>, mahcu::kPlayers>> draws_pass(
        static_cast<std::size_t>(n_forks)
    );
    std::vector<int> prev_nd(static_cast<std::size_t>(total_lanes), 0);
    for (int l = 0; l < total_lanes; ++l) {
        prev_nd[static_cast<std::size_t>(l)] =
            paired[static_cast<std::size_t>(l)].round.next_deck_ix;
    }

    // Step 0: fork (Call vs Pass); Steps 1..28: deterministic tsumogiri / first
    // discard and always Pass on any further claims so we observe clean streams.
    const int rollout_steps = 28;
    for (int s = 0; s < rollout_steps; ++s) {
        if (s == 0) {
            for (int i = 0; i < n_forks; ++i) {
                step_acts[static_cast<std::size_t>(i)] =
                    fork_call_actions[static_cast<std::size_t>(i)];
                step_acts[static_cast<std::size_t>(n_forks + i)] = mahcu::kActionPass;
            }
        } else {
            for (int l = 0; l < total_lanes; ++l) {
                const mahcu::State& st = cur_states[static_cast<std::size_t>(l)];
                int act = mahcu::kActionDummy;
                if (st.legal_action_mask[mahcu::kActionPass] != 0U) {
                    act = mahcu::kActionPass;
                } else if (st.legal_action_mask[mahcu::kActionTsumogiri] != 0U) {
                    act = mahcu::kActionTsumogiri;
                } else {
                    for (int a = 0; a < mahcu::kTileTypesWithRed; ++a) {
                        if (st.legal_action_mask[a] != 0U) {
                            act = a;
                            break;
                        }
                    }
                    if (act == mahcu::kActionDummy) {
                        for (int a = 0; a < mahcu::kMaxActions; ++a) {
                            if (st.legal_action_mask[a] != 0U) {
                                act = a;
                                break;
                            }
                        }
                    }
                }
                step_acts[static_cast<std::size_t>(l)] = act;
            }
        }

        gpu.step(step_acts.data());
        gpu.download_states(cur_states.data());

        for (int i = 0; i < n_forks; ++i) {
            const auto ui = static_cast<std::size_t>(i);
            const auto pi = static_cast<std::size_t>(n_forks + i);
            const mahcu::State& sc = cur_states[ui];
            const mahcu::State& sp = cur_states[pi];
            if (!sc.round.terminated_round && sc.round.next_deck_ix == prev_nd[ui] - 1 &&
                sc.round.last_draw >= 0) {
                draws_call[ui][static_cast<std::size_t>(sc.current_player)].push_back(
                    sc.round.last_draw
                );
            }
            if (!sp.round.terminated_round && sp.round.next_deck_ix == prev_nd[pi] - 1 &&
                sp.round.last_draw >= 0) {
                draws_pass[ui][static_cast<std::size_t>(sp.current_player)].push_back(
                    sp.round.last_draw
                );
            }
            prev_nd[ui] = sc.round.next_deck_ix;
            prev_nd[pi] = sp.round.next_deck_ix;
        }
    }

    ForkSyncStats stats{};
    for (int i = 0; i < n_forks; ++i) {
        const auto ui = static_cast<std::size_t>(i);
        const int caller = fork_callers[ui];
        const bool is_pon = fork_is_pon[ui];
        if (is_pon) {
            ++stats.pon_forks;
        } else {
            ++stats.chi_forks;
        }
        for (int p = 0; p < mahcu::kPlayers; ++p) {
            if (p == caller) {
                continue;
            }
            const auto& dc = draws_call[ui][static_cast<std::size_t>(p)];
            const auto& dp = draws_pass[ui][static_cast<std::size_t>(p)];
            const std::size_t k = std::min(dc.size(), dp.size());
            for (std::size_t j = 0; j < k; ++j) {
                if (is_pon) {
                    ++stats.pon_noncaller_draws;
                    if (dc[j] == dp[j]) {
                        ++stats.pon_noncaller_matches;
                    }
                } else {
                    ++stats.chi_noncaller_draws;
                    if (dc[j] == dp[j]) {
                        ++stats.chi_noncaller_matches;
                    }
                }
            }
        }
    }
    return stats;
}

bool run_chi_pon_crn_sync_test(const mahcu::Tables& tables) {
    const ForkSyncStats lin = measure_fork_sync(tables, false);
    const ForkSyncStats ps = measure_fork_sync(tables, true);

    const double lin_chi = lin.chi_noncaller_draws > 0
        ? static_cast<double>(lin.chi_noncaller_matches) /
            static_cast<double>(lin.chi_noncaller_draws)
        : 0.0;
    const double lin_pon = lin.pon_noncaller_draws > 0
        ? static_cast<double>(lin.pon_noncaller_matches) /
            static_cast<double>(lin.pon_noncaller_draws)
        : 0.0;
    const double ps_chi = ps.chi_noncaller_draws > 0
        ? static_cast<double>(ps.chi_noncaller_matches) /
            static_cast<double>(ps.chi_noncaller_draws)
        : 0.0;
    const double ps_pon = ps.pon_noncaller_draws > 0
        ? static_cast<double>(ps.pon_noncaller_matches) /
            static_cast<double>(ps.pon_noncaller_draws)
        : 0.0;

    if (ps.chi_forks < 128 || ps.pon_forks < 128 ||
        ps.chi_noncaller_matches != ps.chi_noncaller_draws ||
        ps.pon_noncaller_matches != ps.pon_noncaller_draws || lin_chi > 0.10 || lin_pon > 0.10) {
        std::printf(
            "FAIL [3]: CRN fork draw sync failed! "
            "linear(chi=%.4f pon=%.4f) per_seat(chi=%.4f [%llu/%llu] pon=%.4f [%llu/%llu])\n",
            lin_chi,
            lin_pon,
            ps_chi,
            static_cast<unsigned long long>(ps.chi_noncaller_matches),
            static_cast<unsigned long long>(ps.chi_noncaller_draws),
            ps_pon,
            static_cast<unsigned long long>(ps.pon_noncaller_matches),
            static_cast<unsigned long long>(ps.pon_noncaller_draws)
        );
        ++g_failures;
        return false;
    }

    std::printf(
        "PASS [3]: Paired Chi/Pon CRN fork draw-sync (GPU CudaBatch): "
        "linear wall non-caller match chi=%.2f%% pon=%.2f%% -> "
        "per_seat_draw_queues chi=%.2f%% (%llu/%llu across %llu forks) "
        "pon=%.2f%% (%llu/%llu across %llu forks)\n",
        100.0 * lin_chi,
        100.0 * lin_pon,
        100.0 * ps_chi,
        static_cast<unsigned long long>(ps.chi_noncaller_matches),
        static_cast<unsigned long long>(ps.chi_noncaller_draws),
        static_cast<unsigned long long>(ps.chi_forks),
        100.0 * ps_pon,
        static_cast<unsigned long long>(ps.pon_noncaller_matches),
        static_cast<unsigned long long>(ps.pon_noncaller_draws),
        static_cast<unsigned long long>(ps.pon_forks)
    );
    return true;
}

}  // namespace cuda_parity_test
