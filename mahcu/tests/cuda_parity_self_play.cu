#include "cuda_parity_support.cuh"

namespace cuda_parity_test {

bool run_self_play_2048_parity(const mahcu::Tables& tables) {
    const int games = 2048;
    const mahcu::u64 base_seed = 0x20260702ULL;
    mahcu::EngineConfig cfg{};
    cfg.per_seat_draw_queues = true;

    mahcu::CudaBatch gpu(tables, cfg, games, base_seed);
    std::vector<mahcu::State> gpu_states(static_cast<std::size_t>(games));
    std::vector<mahcu::Observation> gpu_obs(static_cast<std::size_t>(games));
    std::vector<std::uint16_t> gpu_tok(
        static_cast<std::size_t>(games) * static_cast<std::size_t>(mahcu::kTokenFloats)
    );
    std::vector<std::int32_t> gpu_desc(
        static_cast<std::size_t>(games) * static_cast<std::size_t>(mahcu::kActionDescriptorInts)
    );
    std::vector<std::uint16_t> cpu_tok(static_cast<std::size_t>(mahcu::kTokenFloats));
    std::vector<std::int32_t> cpu_desc(static_cast<std::size_t>(mahcu::kActionDescriptorInts));

    const int horizons[] = {64, 512};
    for (const int horizon : horizons) {
        gpu.reset();
        gpu.self_play(horizon);
        gpu.observe(gpu_obs.data());
        gpu.encode_packet();
        gpu.download_packet(gpu_tok.data(), gpu_desc.data());
        gpu.download_states(gpu_states.data());

        for (int g = 0; g < games; ++g) {
            const auto idx = static_cast<std::size_t>(g);
            const mahcu::u64 seed = mahcu::lane_seed(base_seed, g);
            mahcu::u32 deal = 0U;
            mahcu::State cpu{};
            mahcu::reset_with_seed(tables, cpu, seed, deal, cfg);
            mahcu::WallRng pol{seed ^ 0xC0FFEE123456789ULL};
            for (int d = 0; d < horizon; ++d) {
                if (cpu.terminated || cpu.truncated) {
                    mahcu::reset_with_seed(tables, cpu, seed, deal, cfg);
                }
                const int act = mahcu::choose_self_play_action(cpu, pol);
                mahcu::step_with_seed(tables, cpu, act, seed, deal, cfg);
            }
            compare_states_exact(g, horizon, cpu, gpu_states[idx], false);
            verify_deck_invariants(g, horizon, gpu_states[idx]);

            mahcu::Observation cpu_obs{};
            mahcu::observe(tables, cpu, cpu_obs);
            if (std::memcmp(&cpu_obs, &gpu_obs[idx], sizeof(mahcu::Observation)) != 0) {
                fail_msg(g, horizon, "observation");
            }
            mahcu::encode_actor_tokens_bf16(cpu, cpu_tok.data());
            mahcu::encode_action_descriptors(cpu, cpu_desc.data());
            if (std::memcmp(
                    cpu_tok.data(),
                    gpu_tok.data() + idx * static_cast<std::size_t>(mahcu::kTokenFloats),
                    static_cast<std::size_t>(mahcu::kTokenFloats) * sizeof(std::uint16_t)
                ) != 0) {
                fail_msg(g, horizon, "packet_tokens");
            }
            if (std::memcmp(
                    cpu_desc.data(),
                    gpu_desc.data() + idx * static_cast<std::size_t>(mahcu::kActionDescriptorInts),
                    static_cast<std::size_t>(mahcu::kActionDescriptorInts) * sizeof(std::int32_t)
                ) != 0) {
                fail_msg(g, horizon, "packet_descriptors");
            }
        }
        if (g_failures != 0) {
            return false;
        }
    }
    std::printf(
        "PASS [1A]: 2048 games x {64,512} self_play bit-exact CPU == CUDA "
        "(per_seat_draw_queues=true, state+deck+cnt+obs+packet)\n"
    );
    return true;
}

bool run_forced_meld_kan_overflow_stress(const mahcu::Tables& tables) {
    const int games = 256;
    const int steps = 260;
    const mahcu::u64 base_seed = 0xCAFEBABE1234ULL;
    mahcu::EngineConfig cfg{};
    cfg.per_seat_draw_queues = true;

    mahcu::CudaBatch gpu(tables, cfg, games, base_seed);
    gpu.reset();

    const auto n = static_cast<std::size_t>(games);
    std::vector<mahcu::State> cpu_states(n);
    std::vector<mahcu::u32> cpu_deals(n, 0U);
    std::vector<mahcu::WallRng> policy(n);
    for (int g = 0; g < games; ++g) {
        const auto idx = static_cast<std::size_t>(g);
        const mahcu::u64 seed = mahcu::lane_seed(base_seed, g);
        mahcu::reset_with_seed(tables, cpu_states[idx], seed, cpu_deals[idx], cfg);
        policy[idx] = mahcu::WallRng{seed ^ 0x5A5A5A5A5A5AULL};
    }

    std::vector<mahcu::i32> actions(n);
    std::vector<mahcu::State> gpu_states(n);
    std::uint64_t total_pon_chi = 0;
    std::uint64_t total_kans = 0;
    std::uint64_t max_round_kans = 0;
    std::uint64_t overflow_draws = 0;
    std::uint64_t haitei_discards_zero_kan = 0;
    std::uint64_t haitei_discards_with_kan = 0;

    for (int s = 0; s < steps; ++s) {
        for (int g = 0; g < games; ++g) {
            const auto idx = static_cast<std::size_t>(g);
            mahcu::State& st = cpu_states[idx];
            if (st.terminated || st.truncated) {
                mahcu::reset_with_seed(
                    tables,
                    st,
                    mahcu::lane_seed(base_seed, g),
                    cpu_deals[idx],
                    cfg
                );
            }
            int act = choose_call_heavy_action(st, policy[idx]);
            // Inject deliberate illegal actions on 3 lanes at step 40 to cover
            // cold penalty handling under per_seat_draw_queues=true.
            if (s == 40 && g < 3) {
                act = (g == 0) ? mahcu::kActionDummy : ((g == 1) ? -1 : 99);
            }
            if (act == mahcu::kActionOpenKan ||
                (act >= mahcu::kTileTypesWithRed && act < mahcu::kActionTsumogiri)) {
                ++total_kans;
            } else if (
                act == mahcu::kActionPon || act == mahcu::kActionPonRed ||
                (act >= mahcu::kActionChiL && act <= mahcu::kActionChiRRed)
            ) {
                ++total_pon_chi;
            }
            if (st.round.is_haitei != 0 &&
                (act < mahcu::kTileTypesWithRed || act == mahcu::kActionTsumogiri)) {
                int nk = 0;
                for (int p = 0; p < mahcu::kPlayers; ++p) {
                    nk += static_cast<int>(st.players.n_kan[p]);
                }
                if (nk == 0) {
                    ++haitei_discards_zero_kan;
                } else {
                    ++haitei_discards_with_kan;
                }
            }
            // Check if the impending draw for next seat hits the overflow branch.
            if (act < mahcu::kTileTypesWithRed || act == mahcu::kActionTsumogiri) {
                const int next_p = mahcu::next_seat(st.current_player);
                const int rel = (next_p - st.round.dealer) & 3;
                const int prim_ix = mahcu::kFirstDrawIndex -
                    (4 * static_cast<int>(st.round.seat_draw_cnt[next_p]) + rel);
                if (st.round.next_deck_ix >= st.round.last_deck_ix &&
                    (prim_ix < mahcu::kDeadWallTiles ||
                     static_cast<mahcu::u8>(st.round.deck[prim_ix]) >=
                         static_cast<mahcu::u8>(mahcu::kTileTypesWithRed))) {
                    ++overflow_draws;
                }
            }
            actions[idx] = act;
        }

        gpu.step(actions.data());
        for (int g = 0; g < games; ++g) {
            const auto idx = static_cast<std::size_t>(g);
            mahcu::step_with_seed(
                tables,
                cpu_states[idx],
                actions[idx],
                mahcu::lane_seed(base_seed, g),
                cpu_deals[idx],
                cfg
            );
            int nk = 0;
            for (int p = 0; p < mahcu::kPlayers; ++p) {
                nk += static_cast<int>(cpu_states[idx].players.n_kan[p]);
            }
            if (static_cast<std::uint64_t>(nk) > max_round_kans) {
                max_round_kans = static_cast<std::uint64_t>(nk);
            }
        }
        // Check full state parity every 10 steps and on the final step + step 40/41.
        if ((s % 10 == 0) || s == 40 || s == 41 || s == steps - 1) {
            gpu.download_states(gpu_states.data());
            for (int g = 0; g < games; ++g) {
                const auto idx = static_cast<std::size_t>(g);
                compare_states_exact(g, s, cpu_states[idx], gpu_states[idx], false);
                verify_deck_invariants(g, s, gpu_states[idx]);
            }
            if (g_failures != 0) {
                return false;
            }
        }
    }

    if (total_pon_chi < 1000 || total_kans < 50 || overflow_draws == 0) {
        std::printf(
            "FAIL [1B]: insufficient stress coverage (pon_chi=%llu kans=%llu overflow=%llu)\n",
            static_cast<unsigned long long>(total_pon_chi),
            static_cast<unsigned long long>(total_kans),
            static_cast<unsigned long long>(overflow_draws)
        );
        ++g_failures;
        return false;
    }
    std::printf(
        "PASS [1B]: forced high-meld/kan overflow stress (%d games x %d steps): "
        "pon_chi=%llu kans=%llu max_round_kans=%llu overflow_draws=%llu "
        "haitei(0kan=%llu,>0kan=%llu) bit-exact CPU == CUDA\n",
        games,
        steps,
        static_cast<unsigned long long>(total_pon_chi),
        static_cast<unsigned long long>(total_kans),
        static_cast<unsigned long long>(max_round_kans),
        static_cast<unsigned long long>(overflow_draws),
        static_cast<unsigned long long>(haitei_discards_zero_kan),
        static_cast<unsigned long long>(haitei_discards_with_kan)
    );
    return true;
}

}  // namespace cuda_parity_test
