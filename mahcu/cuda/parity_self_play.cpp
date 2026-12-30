
#include "parity_support.hpp"

namespace mahcu_parity_test {

bool run_self_play_parity(const mahcu::TableSet& tables, const mahcu::EngineConfig& config) {
    std::vector<std::uint16_t> cpu_tok(static_cast<std::size_t>(mahcu::kTokenFloats));
    std::vector<std::int32_t> cpu_desc(static_cast<std::size_t>(mahcu::kActionDescriptorInts));

    // Verify the AoSoA fast self-play path (hot + cold wavefront + straggler drain),
    // direct fast-view observe/packet encoders, legacy state-view observe/packet encoders,
    // and per-decision timed self-play with observe+packet bit-for-bit against CPU.
    const int sp_games = 256;
    const mahcu::u64 sp_seed = 20261123ULL;
    const int horizons[] = {1, 7, 16, 64, 256, 1024};
    mahcu::CudaBatch sp_gpu(tables.view, config, sp_games, sp_seed);
    mahcu::CudaBatch sp_legacy(tables.view, config, sp_games, sp_seed, true);
    std::vector<mahcu::State> sp_gpu_states(static_cast<std::size_t>(sp_games));
    std::vector<mahcu::Observation> sp_gpu_obs(static_cast<std::size_t>(sp_games));
    std::vector<mahcu::Observation> sp_leg_obs(static_cast<std::size_t>(sp_games));
    std::vector<std::uint16_t> sp_gpu_tok(
        static_cast<std::size_t>(sp_games) * static_cast<std::size_t>(mahcu::kTokenFloats)
    );
    std::vector<std::int32_t> sp_gpu_desc(
        static_cast<std::size_t>(sp_games) * static_cast<std::size_t>(mahcu::kActionDescriptorInts)
    );
    std::vector<std::uint16_t> sp_leg_tok(
        static_cast<std::size_t>(sp_games) * static_cast<std::size_t>(mahcu::kTokenFloats)
    );
    std::vector<std::int32_t> sp_leg_desc(
        static_cast<std::size_t>(sp_games) * static_cast<std::size_t>(mahcu::kActionDescriptorInts)
    );
    for (int horizon : horizons) {
        sp_gpu.reset();
        sp_gpu.self_play(horizon);
        // Exercise direct FastViewLoader observe + packet BEFORE download_states unpack.
        sp_gpu.observe(sp_gpu_obs.data());
        sp_gpu.encode_packet();
        sp_gpu.download_packet(sp_gpu_tok.data(), sp_gpu_desc.data());
        sp_gpu.download_states(sp_gpu_states.data());

        // Exercise StateViewLoader observe + packet on the exact same post-horizon states.
        sp_legacy.reset();
        sp_legacy.self_play(horizon);
        sp_legacy.observe(sp_leg_obs.data());
        sp_legacy.encode_packet();
        sp_legacy.download_packet(sp_leg_tok.data(), sp_leg_desc.data());

        for (int game = 0; game < sp_games; ++game) {
            const mahcu::u64 seed = mahcu::lane_seed(sp_seed, game);
            mahcu::u32 deal = 0U;
            mahcu::State cpu_state{};
            mahcu::reset_with_seed(tables.view, cpu_state, seed, deal, config);
            mahcu::WallRng sp_policy{seed ^ 0xC0FFEE123456789ULL};
            for (int d = 0; d < horizon; ++d) {
                if (cpu_state.terminated || cpu_state.truncated) {
                    mahcu::reset_with_seed(tables.view, cpu_state, seed, deal, config);
                }
                const int act = mahcu::choose_self_play_action(cpu_state, sp_policy);
                mahcu::step_with_seed(tables.view, cpu_state, act, seed, deal, config);
            }
            compare_state(
                game,
                horizon,
                cpu_state,
                sp_gpu_states[static_cast<std::size_t>(game)],
                false
            );
            mahcu::Observation cpu_obs{};
            mahcu::observe(tables.view, cpu_state, cpu_obs);
            compare_observation(game, horizon, cpu_obs, sp_gpu_obs[static_cast<std::size_t>(game)]);
            compare_observation(game, horizon, cpu_obs, sp_leg_obs[static_cast<std::size_t>(game)]);
            mahcu::encode_actor_tokens_bf16(cpu_state, cpu_tok.data());
            mahcu::encode_action_descriptors(cpu_state, cpu_desc.data());
            const auto tok_off =
                static_cast<std::size_t>(game) * static_cast<std::size_t>(mahcu::kTokenFloats);
            const auto desc_off = static_cast<std::size_t>(game) *
                static_cast<std::size_t>(mahcu::kActionDescriptorInts);
            compare_packet(
                game,
                horizon,
                cpu_tok.data(),
                sp_gpu_tok.data() + tok_off,
                cpu_desc.data(),
                sp_gpu_desc.data() + desc_off,
                "fast"
            );
            compare_packet(
                game,
                horizon,
                cpu_tok.data(),
                sp_leg_tok.data() + tok_off,
                cpu_desc.data(),
                sp_leg_desc.data() + desc_off,
                "state"
            );
        }
        if (failures != 0) {
            return false;
        }
    }
    std::printf(
        "OK: CUDA fast+state observe/packet match CPU for %d games across "
        "{1,7,16,64,256,1024}\n",
        sp_games
    );

    // Also verify per-decision time_self_play(observe_each=1, packet_each=1).
    const int pd_decisions = 32;
    (void)sp_gpu.time_self_play(pd_decisions, 0, 1, 1, nullptr);
    sp_gpu.download_states(sp_gpu_states.data());
    sp_gpu.download_packet(sp_gpu_tok.data(), sp_gpu_desc.data());
    for (int game = 0; game < sp_games; ++game) {
        const mahcu::u64 seed = mahcu::lane_seed(sp_seed, game);
        mahcu::u32 deal = 0U;
        mahcu::State cpu_state{};
        mahcu::reset_with_seed(tables.view, cpu_state, seed, deal, config);
        mahcu::WallRng sp_policy{seed ^ 0xC0FFEE123456789ULL};
        for (int d = 0; d < pd_decisions; ++d) {
            if (cpu_state.terminated || cpu_state.truncated) {
                mahcu::reset_with_seed(tables.view, cpu_state, seed, deal, config);
            }
            const int act = mahcu::choose_self_play_action(cpu_state, sp_policy);
            mahcu::step_with_seed(tables.view, cpu_state, act, seed, deal, config);
        }
        compare_state(
            game,
            pd_decisions,
            cpu_state,
            sp_gpu_states[static_cast<std::size_t>(game)],
            false
        );
        mahcu::encode_actor_tokens_bf16(cpu_state, cpu_tok.data());
        mahcu::encode_action_descriptors(cpu_state, cpu_desc.data());
        const auto tok_off =
            static_cast<std::size_t>(game) * static_cast<std::size_t>(mahcu::kTokenFloats);
        const auto desc_off =
            static_cast<std::size_t>(game) * static_cast<std::size_t>(mahcu::kActionDescriptorInts);
        compare_packet(
            game,
            pd_decisions,
            cpu_tok.data(),
            sp_gpu_tok.data() + tok_off,
            cpu_desc.data(),
            sp_gpu_desc.data() + desc_off,
            "per-dec"
        );
    }
    if (failures != 0) {
        return false;
    }
    std::printf(
        "OK: CUDA per-decision self_play(observe+packet) matches CPU for %d games x %d\n",
        sp_games,
        pd_decisions
    );

    // 1. Tail-shaped batches. 1, 3, 5 and 13 lanes are not a multiple of the
    // 8-warp block width of the legacy block-cooperative kernels, nor of the
    // 32-lane fast warp width, so every tail-block __syncthreads() and
    // __syncwarp() path is exercised.
    {
        const int tail_sizes[] = {1, 3, 5, 13};
        const int tail_decisions = 24;
        for (const int tail_games : tail_sizes) {
            mahcu::CudaBatch tail_gpu(tables.view, config, tail_games, sp_seed);
            tail_gpu.reset();
            tail_gpu.self_play(tail_decisions);
            const auto tail_count = static_cast<std::size_t>(tail_games);
            std::vector<mahcu::State> tail_states(tail_count);
            std::vector<mahcu::Observation> tail_obs(tail_count);
            std::vector<std::uint16_t> tail_tok(
                tail_count * static_cast<std::size_t>(mahcu::kTokenFloats)
            );
            std::vector<std::int32_t> tail_desc(
                tail_count * static_cast<std::size_t>(mahcu::kActionDescriptorInts)
            );
            tail_gpu.observe(tail_obs.data());
            tail_gpu.encode_packet();
            tail_gpu.download_packet(tail_tok.data(), tail_desc.data());
            tail_gpu.download_states(tail_states.data());
            for (int game = 0; game < tail_games; ++game) {
                const auto index = static_cast<std::size_t>(game);
                const mahcu::u64 seed = mahcu::lane_seed(sp_seed, game);
                mahcu::u32 deal = 0U;
                mahcu::State cpu_state{};
                mahcu::reset_with_seed(tables.view, cpu_state, seed, deal, config);
                mahcu::WallRng tail_policy{seed ^ 0xC0FFEE123456789ULL};
                for (int d = 0; d < tail_decisions; ++d) {
                    if (cpu_state.terminated || cpu_state.truncated) {
                        mahcu::reset_with_seed(tables.view, cpu_state, seed, deal, config);
                    }
                    const int act = mahcu::choose_self_play_action(cpu_state, tail_policy);
                    mahcu::step_with_seed(tables.view, cpu_state, act, seed, deal, config);
                }
                compare_state(game, tail_decisions, cpu_state, tail_states[index], false);
                mahcu::Observation cpu_obs{};
                mahcu::observe(tables.view, cpu_state, cpu_obs);
                compare_observation(game, tail_decisions, cpu_obs, tail_obs[index]);
                mahcu::encode_actor_tokens_bf16(cpu_state, cpu_tok.data());
                mahcu::encode_action_descriptors(cpu_state, cpu_desc.data());
                compare_packet(
                    game,
                    tail_decisions,
                    cpu_tok.data(),
                    tail_tok.data() + index * static_cast<std::size_t>(mahcu::kTokenFloats),
                    cpu_desc.data(),
                    tail_desc.data() +
                        index * static_cast<std::size_t>(mahcu::kActionDescriptorInts),
                    "tail"
                );
            }
            if (failures != 0) {
                return false;
            }
        }
        std::printf("OK: CUDA fast path matches CPU for tail batch sizes {1,3,5,13}\n");
    }

    // 2. Fast reset plus the three hot-word metadata reads, all taken BEFORE
    // download_states() forces an unpack.
    {
        const int meta_games = 512;
        mahcu::CudaBatch meta_gpu(tables.view, config, meta_games, sp_seed);
        meta_gpu.reset();
        const auto meta_count = static_cast<std::size_t>(meta_games);
        std::vector<mahcu::u8> meta_masks(
            meta_count * static_cast<std::size_t>(mahcu::kMaxActions)
        );
        std::vector<mahcu::i8> meta_players(meta_count);
        std::vector<mahcu::u8> meta_terminated(meta_count);
        meta_gpu.download_legal_masks(meta_masks.data());
        meta_gpu.download_current_players(meta_players.data());
        meta_gpu.download_terminated(meta_terminated.data());
        std::vector<mahcu::State> meta_states(meta_count);
        meta_gpu.download_states(meta_states.data());
        for (int game = 0; game < meta_games; ++game) {
            const auto index = static_cast<std::size_t>(game);
            const mahcu::u64 seed = mahcu::lane_seed(sp_seed, game);
            mahcu::u32 deal = 0U;
            mahcu::State cpu_state{};
            mahcu::reset_with_seed(tables.view, cpu_state, seed, deal, config);
            compare_state(game, 0, cpu_state, meta_states[index]);
            compare_metadata(
                game,
                0,
                cpu_state,
                meta_masks.data() + index * static_cast<std::size_t>(mahcu::kMaxActions),
                meta_players[index],
                meta_terminated[index]
            );
        }
        if (failures != 0) {
            return false;
        }
        std::printf("OK: CUDA fast reset + metadata reads match CPU for %d games\n", meta_games);
    }
    return true;
}

}  // namespace mahcu_parity_test
