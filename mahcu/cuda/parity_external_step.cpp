
#include "parity_support.hpp"

namespace mahcu_parity_test {

bool run_external_step_parity(
    const mahcu::TableSet& tables,
    const mahcu::EngineConfig& config,
    mahcu::u64 sp_seed
) {
    std::vector<std::uint16_t> cpu_tok(static_cast<std::size_t>(mahcu::kTokenFloats));
    std::vector<std::int32_t> cpu_desc(static_cast<std::size_t>(mahcu::kActionDescriptorInts));

    // 3. Fast external step: host-chosen actions, including three deliberately
    // illegal ones at step 20 (negative, out of range, and an in-range zero
    // bit). Step 21 then exercises the terminated-lane auto-reset path.
    {
        const int ext_games = 256;
        const int ext_steps = 80;
        const int ext_illegal_step = 20;
        mahcu::CudaBatch ext_gpu(tables.view, config, ext_games, sp_seed);
        ext_gpu.reset();
        const auto ext_count = static_cast<std::size_t>(ext_games);
        std::vector<mahcu::State> cpu_states(ext_count);
        std::vector<mahcu::u32> cpu_deals(ext_count, 0U);
        std::vector<mahcu::WallRng> ext_policy(ext_count);
        for (int game = 0; game < ext_games; ++game) {
            const auto index = static_cast<std::size_t>(game);
            const mahcu::u64 seed = mahcu::lane_seed(sp_seed, game);
            mahcu::reset_with_seed(tables.view, cpu_states[index], seed, cpu_deals[index], config);
            ext_policy[index] =
                mahcu::WallRng{0x1234567890ABCDEFULL + static_cast<mahcu::u64>(game)};
        }
        std::vector<mahcu::i32> ext_actions(ext_count);
        std::vector<mahcu::u8> ext_masks(ext_count * static_cast<std::size_t>(mahcu::kMaxActions));
        std::vector<mahcu::i8> ext_players(ext_count);
        std::vector<mahcu::u8> ext_terminated(ext_count);
        std::vector<mahcu::State> ext_states(ext_count);
        std::vector<mahcu::Observation> ext_obs(ext_count);
        std::vector<std::uint16_t> ext_tok(
            ext_count * static_cast<std::size_t>(mahcu::kTokenFloats)
        );
        std::vector<std::int32_t> ext_desc(
            ext_count * static_cast<std::size_t>(mahcu::kActionDescriptorInts)
        );
        for (int s = 0; s < ext_steps; ++s) {
            for (int game = 0; game < ext_games; ++game) {
                const auto index = static_cast<std::size_t>(game);
                mahcu::State& state = cpu_states[index];
                if (state.terminated || state.truncated) {
                    mahcu::reset_with_seed(
                        tables.view,
                        state,
                        mahcu::lane_seed(sp_seed, game),
                        cpu_deals[index],
                        config
                    );
                }
                int act = mahcu::choose_self_play_action(state, ext_policy[index]);
                if (s == ext_illegal_step) {
                    if (game == 0) {
                        act = mahcu::kActionDummy;
                    } else if (game == 1 && state.legal_action_mask[mahcu::kActionPass] == 0) {
                        act = mahcu::kActionPass;
                    } else if (game == 2) {
                        for (int candidate = mahcu::kMaxActions - 1;
                             candidate >= mahcu::kActionRiichi;
                             --candidate) {
                            if (state.legal_action_mask[candidate] == 0) {
                                act = candidate;
                                break;
                            }
                        }
                    }
                }
                ext_actions[index] = act;
            }
            ext_gpu.step(ext_actions.data());
            for (int game = 0; game < ext_games; ++game) {
                const auto index = static_cast<std::size_t>(game);
                mahcu::step_with_seed(
                    tables.view,
                    cpu_states[index],
                    ext_actions[index],
                    mahcu::lane_seed(sp_seed, game),
                    cpu_deals[index],
                    config
                );
            }
            ext_gpu.download_legal_masks(ext_masks.data());
            ext_gpu.download_current_players(ext_players.data());
            ext_gpu.download_terminated(ext_terminated.data());
            ext_gpu.observe(ext_obs.data());
            ext_gpu.encode_packet();
            ext_gpu.download_packet(ext_tok.data(), ext_desc.data());
            ext_gpu.download_states(ext_states.data());
            for (int game = 0; game < ext_games; ++game) {
                const auto index = static_cast<std::size_t>(game);
                compare_state(game, s, cpu_states[index], ext_states[index], false);
                compare_metadata(
                    game,
                    s,
                    cpu_states[index],
                    ext_masks.data() + index * static_cast<std::size_t>(mahcu::kMaxActions),
                    ext_players[index],
                    ext_terminated[index]
                );
                mahcu::Observation cpu_obs{};
                mahcu::observe(tables.view, cpu_states[index], cpu_obs);
                compare_observation(game, s, cpu_obs, ext_obs[index]);
                mahcu::encode_actor_tokens_bf16(cpu_states[index], cpu_tok.data());
                mahcu::encode_action_descriptors(cpu_states[index], cpu_desc.data());
                compare_packet(
                    game,
                    s,
                    cpu_tok.data(),
                    ext_tok.data() + index * static_cast<std::size_t>(mahcu::kTokenFloats),
                    cpu_desc.data(),
                    ext_desc.data() +
                        index * static_cast<std::size_t>(mahcu::kActionDescriptorInts),
                    "step"
                );
            }
            if (failures != 0) {
                return false;
            }
        }
        std::printf(
            "OK: CUDA fast step(actions) matches CPU for %d games x %d steps "
            "(illegal actions at step %d)\n",
            ext_games,
            ext_steps,
            ext_illegal_step
        );
    }

    return true;
}

}  // namespace mahcu_parity_test
