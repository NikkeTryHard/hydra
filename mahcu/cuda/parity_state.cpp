
#include "parity_support.hpp"

namespace mahcu_parity_test {

bool run_state_parity(const mahcu::Tables& tables, const mahcu::EngineConfig& config) {
    const int games = 4;
    const int steps = 240;
    mahcu::BatchEngine cpu(tables, config, games);
    mahcu::CudaBatch gpu(tables, config, games, 20261123);

    std::mt19937_64 rng(0x5EED5EEDULL);
    std::vector<mahcu::u8> first(static_cast<std::size_t>(games) * mahcu::kPhysicalTiles);
    std::vector<int> dealers(games);
    for (int game = 0; game < games; ++game) {
        const auto wall = random_wall(rng);
        std::memcpy(
            first.data() + static_cast<std::size_t>(game) * mahcu::kPhysicalTiles,
            wall.data(),
            wall.size()
        );
        dealers[static_cast<std::size_t>(game)] = static_cast<int>(rng() % mahcu::kPlayers);
    }
    cpu.reset(first.data(), dealers.data());
    gpu.reset_with_ids(first.data(), dealers.data());

    std::vector<mahcu::WallRng> policy(static_cast<std::size_t>(games));
    for (int game = 0; game < games; ++game) {
        policy[static_cast<std::size_t>(game)] =
            mahcu::WallRng{0x1234567890ABCDEFULL + static_cast<mahcu::u64>(game)};
    }

    std::vector<mahcu::i32> actions(games);
    std::vector<mahcu::State> device_states(games);
    for (int step_index = 0; step_index < steps; ++step_index) {
        for (int game = 0; game < games; ++game) {
            actions[static_cast<std::size_t>(game)] = mahcu::choose_self_play_action(
                cpu.state(static_cast<std::size_t>(game)),
                policy[static_cast<std::size_t>(game)]
            );
        }
        std::vector<mahcu::u8> next(static_cast<std::size_t>(games) * mahcu::kPhysicalTiles);
        for (int game = 0; game < games; ++game) {
            const auto wall = random_wall(rng);
            std::memcpy(
                next.data() + static_cast<std::size_t>(game) * mahcu::kPhysicalTiles,
                wall.data(),
                wall.size()
            );
        }
        cpu.step(actions.data(), next.data());
        gpu.step_with_ids(actions.data(), next.data());
        gpu.download_states(device_states.data());
        for (int game = 0; game < games; ++game) {
            compare_state(
                game,
                step_index,
                cpu.state(static_cast<std::size_t>(game)),
                device_states[static_cast<std::size_t>(game)]
            );
        }
        if (failures != 0) {
            return false;
        }
    }

    std::vector<mahcu::Observation> cpu_observations(games);
    std::vector<mahcu::Observation> gpu_observations(games);
    std::vector<std::uint16_t> cpu_tok(static_cast<std::size_t>(mahcu::kTokenFloats));
    std::vector<std::int32_t> cpu_desc(static_cast<std::size_t>(mahcu::kActionDescriptorInts));
    std::vector<std::uint16_t> gpu_tok(
        static_cast<std::size_t>(games) * static_cast<std::size_t>(mahcu::kTokenFloats)
    );
    std::vector<std::int32_t> gpu_desc(
        static_cast<std::size_t>(games) * static_cast<std::size_t>(mahcu::kActionDescriptorInts)
    );
    for (int game = 0; game < games; ++game) {
        mahcu::observe(
            tables,
            cpu.state(static_cast<std::size_t>(game)),
            cpu_observations[static_cast<std::size_t>(game)]
        );
    }
    gpu.observe(gpu_observations.data());
    gpu.encode_packet();
    gpu.download_packet(gpu_tok.data(), gpu_desc.data());
    for (int game = 0; game < games; ++game) {
        compare_observation(
            game,
            steps,
            cpu_observations[static_cast<std::size_t>(game)],
            gpu_observations[static_cast<std::size_t>(game)]
        );
        mahcu::encode_actor_tokens_bf16(cpu.state(static_cast<std::size_t>(game)), cpu_tok.data());
        mahcu::encode_action_descriptors(
            cpu.state(static_cast<std::size_t>(game)),
            cpu_desc.data()
        );
        compare_packet(
            game,
            steps,
            cpu_tok.data(),
            gpu_tok.data() +
                static_cast<std::size_t>(game) * static_cast<std::size_t>(mahcu::kTokenFloats),
            cpu_desc.data(),
            gpu_desc.data() +
                static_cast<std::size_t>(game) *
                    static_cast<std::size_t>(mahcu::kActionDescriptorInts),
            "state"
        );
    }
    if (failures != 0) {
        return false;
    }

    std::printf(
        "OK: CUDA matches the CPU reference for %d games x %d steps (state+obs+packet)\n",
        games,
        steps
    );
    return true;
}

}  // namespace mahcu_parity_test
