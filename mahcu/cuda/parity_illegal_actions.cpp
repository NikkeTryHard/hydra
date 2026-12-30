
#include "parity_support.hpp"

namespace mahcu_parity_test {

bool run_illegal_action_parity(
    const mahcu::TableSet& tables,
    const mahcu::EngineConfig& config,
    mahcu::u64 sp_seed
) {
    std::vector<std::uint16_t> cpu_tok(static_cast<std::size_t>(mahcu::kTokenFloats));
    std::vector<std::int32_t> cpu_desc(static_cast<std::size_t>(mahcu::kActionDescriptorInts));

    // 3b. Illegal-action regression. A stale or out-of-range action must leave
    // both engines in the same state, and must never fold a negative tile count
    // into the packed SWAR hand: that used to index `hand_bits` far past the
    // end of the table and fault every lane on the device.
    //
    // Each round replays the exact reproducer: reset, one mask-derived legal
    // step, then an illegal step that either reuses the step-0 mask or names an
    // action the player cannot take. Discard ids the player does not hold (0, 1,
    // 20, 40, 60) are the cases that matter, so they are cycled alongside
    // out-of-range ids. Both engines are re-reset between rounds, which keeps a
    // terminated lane out of the picture.
    {
        const int ill_games = 256;
        const int ill_constant[] = {0, 1, 20, 40, 60, 33, 34, 36, 78, 86, -1, 99};
        const int ill_rounds = static_cast<int>(sizeof(ill_constant) / sizeof(int));
        mahcu::CudaBatch ill_gpu(tables.view, config, ill_games, sp_seed);
        const auto ill_count = static_cast<std::size_t>(ill_games);
        std::vector<mahcu::State> ill_states(ill_count);
        std::vector<mahcu::u32> ill_deals(ill_count, 0U);
        std::vector<mahcu::i32> ill_actions(ill_count);
        std::vector<mahcu::i32> ill_stale(ill_count);
        std::vector<mahcu::u8> ill_masks(ill_count * static_cast<std::size_t>(mahcu::kMaxActions));
        std::vector<mahcu::i8> ill_players(ill_count);
        std::vector<mahcu::u8> ill_terminated(ill_count);
        std::vector<mahcu::State> ill_device(ill_count);
        std::vector<mahcu::Observation> ill_obs(ill_count);
        std::vector<std::uint16_t> ill_tok(
            ill_count * static_cast<std::size_t>(mahcu::kTokenFloats)
        );
        std::vector<std::int32_t> ill_desc(
            ill_count * static_cast<std::size_t>(mahcu::kActionDescriptorInts)
        );

        for (int round = 0; round < ill_rounds; ++round) {
            ill_gpu.reset();
            std::fill(ill_deals.begin(), ill_deals.end(), 0U);
            for (int game = 0; game < ill_games; ++game) {
                const auto index = static_cast<std::size_t>(game);
                mahcu::reset_with_seed(
                    tables.view,
                    ill_states[index],
                    mahcu::lane_seed(sp_seed, game),
                    ill_deals[index],
                    config
                );
            }
            // The mask of step 0: its first legal action is the action a caller
            // that caches masks would replay later, after the state has moved on.
            ill_gpu.download_legal_masks(ill_masks.data());
            for (int game = 0; game < ill_games; ++game) {
                const auto index = static_cast<std::size_t>(game);
                const mahcu::u8* row =
                    ill_masks.data() + index * static_cast<std::size_t>(mahcu::kMaxActions);
                mahcu::i32 stale = 0;
                for (mahcu::i32 action = 0; action < mahcu::kMaxActions; ++action) {
                    if (row[action] != 0) {
                        stale = action;
                        break;
                    }
                }
                ill_stale[index] = stale;
            }
            for (int variant = 0; variant < 2; ++variant) {
                const int step = round * 2 + variant;
                for (int game = 0; game < ill_games; ++game) {
                    const auto index = static_cast<std::size_t>(game);
                    // Step 0 of every round is the legal replay; step 1 reuses
                    // that same mask or supplies a constant illegal action.
                    ill_actions[index] = variant == 0
                        ? ill_stale[index]
                        : ((round % 2) == 0 ? ill_stale[index]
                                            : ill_constant[(round + game) % ill_rounds]);
                }
                ill_gpu.step(ill_actions.data());
                for (int game = 0; game < ill_games; ++game) {
                    const auto index = static_cast<std::size_t>(game);
                    mahcu::step_with_seed(
                        tables.view,
                        ill_states[index],
                        ill_actions[index],
                        mahcu::lane_seed(sp_seed, game),
                        ill_deals[index],
                        config
                    );
                }
                ill_gpu.download_legal_masks(ill_masks.data());
                ill_gpu.download_current_players(ill_players.data());
                ill_gpu.download_terminated(ill_terminated.data());
                ill_gpu.observe(ill_obs.data());
                ill_gpu.encode_packet();
                ill_gpu.download_packet(ill_tok.data(), ill_desc.data());
                ill_gpu.download_states(ill_device.data());
                for (int game = 0; game < ill_games; ++game) {
                    const auto index = static_cast<std::size_t>(game);
                    compare_state(game, step, ill_states[index], ill_device[index], false);
                    compare_metadata(
                        game,
                        step,
                        ill_states[index],
                        ill_masks.data() + index * static_cast<std::size_t>(mahcu::kMaxActions),
                        ill_players[index],
                        ill_terminated[index]
                    );
                    mahcu::Observation cpu_obs{};
                    mahcu::observe(tables.view, ill_states[index], cpu_obs);
                    compare_observation(game, step, cpu_obs, ill_obs[index]);
                    mahcu::encode_actor_tokens_bf16(ill_states[index], cpu_tok.data());
                    mahcu::encode_action_descriptors(ill_states[index], cpu_desc.data());
                    compare_packet(
                        game,
                        step,
                        cpu_tok.data(),
                        ill_tok.data() + index * static_cast<std::size_t>(mahcu::kTokenFloats),
                        cpu_desc.data(),
                        ill_desc.data() +
                            index * static_cast<std::size_t>(mahcu::kActionDescriptorInts),
                        "illegal"
                    );
                }
                if (failures != 0) {
                    return false;
                }
            }
        }
        std::printf(
            "OK: CUDA fast step matches CPU on stale/illegal actions for %d games x %d "
            "rounds\n",
            ill_games,
            ill_rounds
        );
    }

    return true;
}

}  // namespace mahcu_parity_test
