// Device/host differential test for the rule core.
//
// Both engines receive the same physical walls and the same actions. A single
// field difference is a rule bug, not an RNG difference, which is exactly what
// the CUDA port needs checked after every change.
#include "h3sim/batch.hpp"
#include "h3sim/common.hpp"
#include "h3sim/cuda_batch.hpp"
#include "h3sim/engine.hpp"
#include "h3sim/observation.hpp"
#include "h3sim/state.hpp"
#include "h3sim/tables_io.hpp"
#include "h3sim/wall.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

int failures = 0;

void fail_state(int game, int step, const char *field) {
    std::printf("MISMATCH game=%d step=%d field=%s\n", game, step, field);
    ++failures;
}

#define CHECK_ARRAY(game, step, left, right, member)                                               \
    do {                                                                                           \
        if (std::memcmp(left.member, right.member, sizeof(left.member)) != 0) {                    \
            fail_state(game, step, #member);                                                       \
        }                                                                                          \
    } while (false)

#define CHECK_SCALAR(game, step, left, right, member)                                              \
    do {                                                                                           \
        if (left.member != right.member) {                                                         \
            fail_state(game, step, #member);                                                       \
        }                                                                                          \
    } while (false)

void compare_state(int game, int step, const h3sim::State &cpu, const h3sim::State &gpu,
                   bool check_yaku = true) {
    CHECK_SCALAR(game, step, cpu, gpu, current_player);
    CHECK_ARRAY(game, step, cpu, gpu, legal_action_mask);
    CHECK_SCALAR(game, step, cpu, gpu, step_count);
    CHECK_ARRAY(game, step, cpu, gpu, rewards);
    CHECK_ARRAY(game, step, cpu, gpu, pending_rewards);
    CHECK_ARRAY(game, step, cpu, gpu, pending_winners);
    CHECK_SCALAR(game, step, cpu, gpu, terminated);
    CHECK_SCALAR(game, step, cpu, gpu, truncated);

    const h3sim::PlayerState &c = cpu.players;
    const h3sim::PlayerState &g = gpu.players;
    CHECK_ARRAY(game, step, c, g, hand);
    CHECK_ARRAY(game, step, c, g, hand_with_red);
    CHECK_ARRAY(game, step, c, g, hand_ids);
    CHECK_ARRAY(game, step, c, g, legal_action_mask);
    CHECK_ARRAY(game, step, c, g, can_win);
    if (check_yaku) {
        CHECK_ARRAY(game, step, c, g, has_yaku);
        CHECK_ARRAY(game, step, c, g, fan);
        CHECK_ARRAY(game, step, c, g, fu);
    }
    CHECK_ARRAY(game, step, c, g, melds);
    CHECK_ARRAY(game, step, c, g, meld_counts);
    CHECK_ARRAY(game, step, c, g, river);
    CHECK_ARRAY(game, step, c, g, discard_counts);
    CHECK_ARRAY(game, step, c, g, riichi);
    CHECK_ARRAY(game, step, c, g, riichi_declared);
    CHECK_ARRAY(game, step, c, g, double_riichi);
    CHECK_ARRAY(game, step, c, g, ippatsu);
    CHECK_ARRAY(game, step, c, g, furiten_by_discard);
    CHECK_ARRAY(game, step, c, g, furiten_by_pass);
    CHECK_ARRAY(game, step, c, g, is_hand_concealed);
    CHECK_ARRAY(game, step, c, g, pon);
    CHECK_ARRAY(game, step, c, g, has_won);
    CHECK_ARRAY(game, step, c, g, n_kan);
    CHECK_ARRAY(game, step, c, g, has_nagashi_mangan);

    const h3sim::RoundState &cr = cpu.round;
    const h3sim::RoundState &gr = gpu.round;
    CHECK_ARRAY(game, step, cr, gr, action_history);
    CHECK_SCALAR(game, step, cr, gr, round_step);
    CHECK_SCALAR(game, step, cr, gr, history_overflow);
    CHECK_SCALAR(game, step, cr, gr, round);
    CHECK_SCALAR(game, step, cr, gr, round_limit);
    CHECK_SCALAR(game, step, cr, gr, terminated_round);
    CHECK_SCALAR(game, step, cr, gr, honba);
    CHECK_SCALAR(game, step, cr, gr, kyotaku);
    CHECK_ARRAY(game, step, cr, gr, init_wind);
    CHECK_ARRAY(game, step, cr, gr, seat_wind);
    CHECK_SCALAR(game, step, cr, gr, dealer);
    CHECK_ARRAY(game, step, cr, gr, order_points);
    CHECK_ARRAY(game, step, cr, gr, score);
    CHECK_ARRAY(game, step, cr, gr, deck);
    CHECK_SCALAR(game, step, cr, gr, next_deck_ix);
    CHECK_SCALAR(game, step, cr, gr, last_deck_ix);
    CHECK_SCALAR(game, step, cr, gr, draw_next);
    CHECK_SCALAR(game, step, cr, gr, last_draw);
    CHECK_SCALAR(game, step, cr, gr, last_player);
    CHECK_ARRAY(game, step, cr, gr, dora_indicators);
    CHECK_ARRAY(game, step, cr, gr, ura_dora_indicators);
    CHECK_SCALAR(game, step, cr, gr, is_abortive_draw_normal);
    CHECK_SCALAR(game, step, cr, gr, dummy_count);
    CHECK_SCALAR(game, step, cr, gr, is_haitei);
    CHECK_SCALAR(game, step, cr, gr, target);
    CHECK_SCALAR(game, step, cr, gr, n_kan_doras);
    CHECK_SCALAR(game, step, cr, gr, kan_declared);
    CHECK_SCALAR(game, step, cr, gr, can_after_kan);
    CHECK_SCALAR(game, step, cr, gr, can_robbing_kan);
}

void compare_observation(int game, int step, const h3sim::Observation &cpu,
                         const h3sim::Observation &gpu) {
    CHECK_ARRAY(game, step, cpu, gpu, hand);
    CHECK_ARRAY(game, step, cpu, gpu, is_red);
    CHECK_SCALAR(game, step, cpu, gpu, last_draw);
    CHECK_SCALAR(game, step, cpu, gpu, shanten_count);
    CHECK_ARRAY(game, step, cpu, gpu, discard_shanten);
    CHECK_ARRAY(game, step, cpu, gpu, can_win);
    CHECK_ARRAY(game, step, cpu, gpu, discard_can_win);
    CHECK_SCALAR(game, step, cpu, gpu, furiten);
    CHECK_SCALAR(game, step, cpu, gpu, is_discard_node);
    CHECK_ARRAY(game, step, cpu, gpu, melds);
    CHECK_ARRAY(game, step, cpu, gpu, action_history);
    CHECK_ARRAY(game, step, cpu, gpu, scores);
    CHECK_SCALAR(game, step, cpu, gpu, round);
    CHECK_SCALAR(game, step, cpu, gpu, round_limit);
    CHECK_SCALAR(game, step, cpu, gpu, honba);
    CHECK_SCALAR(game, step, cpu, gpu, kyotaku);
    CHECK_SCALAR(game, step, cpu, gpu, prevalent_wind);
    CHECK_SCALAR(game, step, cpu, gpu, seat_wind);
    CHECK_ARRAY(game, step, cpu, gpu, dora_indicators);
    CHECK_ARRAY(game, step, cpu, gpu, ippatsu);
    CHECK_ARRAY(game, step, cpu, gpu, riichi);
    CHECK_ARRAY(game, step, cpu, gpu, is_hand_concealed);
    CHECK_SCALAR(game, step, cpu, gpu, wall_remaining);
    CHECK_ARRAY(game, step, cpu, gpu, tiles_seen);
    CHECK_SCALAR(game, step, cpu, gpu, target);
    CHECK_SCALAR(game, step, cpu, gpu, last_player);
}

std::vector<h3sim::u8> random_wall(std::mt19937_64 &rng) {
    std::vector<h3sim::u8> ids(h3sim::kPhysicalTiles);
    for (int id = 0; id < h3sim::kPhysicalTiles; ++id) {
        ids[static_cast<std::size_t>(id)] = static_cast<h3sim::u8>(id);
    }
    std::shuffle(ids.begin(), ids.end(), rng);
    return ids;
}

} // namespace

int main(int argc, char **argv) {
    const std::string tables_dir = argc > 1 ? argv[1] : "sim/assets";
    const int games = 4;
    const int steps = 240;
    h3sim::TableSet tables;
    std::string error;
    if (!h3sim::load_tables(tables_dir, tables, error)) {
        std::printf("tables: %s\n", error.c_str());
        return 1;
    }
    h3sim::EngineConfig config;
    h3sim::BatchEngine cpu(tables.view, config, games);
    h3sim::CudaBatch gpu(tables.view, config, games, 20261123);

    std::mt19937_64 rng(0x5EED5EEDULL);
    std::vector<h3sim::u8> first(static_cast<std::size_t>(games) * h3sim::kPhysicalTiles);
    std::vector<int> dealers(games);
    for (int game = 0; game < games; ++game) {
        const auto wall = random_wall(rng);
        std::memcpy(first.data() + static_cast<std::size_t>(game) * h3sim::kPhysicalTiles,
                    wall.data(), wall.size());
        dealers[static_cast<std::size_t>(game)] = static_cast<int>(rng() % h3sim::kPlayers);
    }
    cpu.reset(first.data(), dealers.data());
    gpu.reset_with_ids(first.data(), dealers.data());

    std::vector<h3sim::WallRng> policy(static_cast<std::size_t>(games));
    for (int game = 0; game < games; ++game) {
        policy[static_cast<std::size_t>(game)] =
                h3sim::WallRng{0x1234567890ABCDEFULL + static_cast<h3sim::u64>(game)};
    }

    std::vector<h3sim::i32> actions(games);
    std::vector<h3sim::State> device_states(games);
    for (int step_index = 0; step_index < steps; ++step_index) {
        for (int game = 0; game < games; ++game) {
            actions[static_cast<std::size_t>(game)] =
                    h3sim::choose_self_play_action(cpu.state(static_cast<std::size_t>(game)),
                                                   policy[static_cast<std::size_t>(game)]);
        }
        std::vector<h3sim::u8> next(static_cast<std::size_t>(games) * h3sim::kPhysicalTiles);
        for (int game = 0; game < games; ++game) {
            const auto wall = random_wall(rng);
            std::memcpy(next.data() + static_cast<std::size_t>(game) * h3sim::kPhysicalTiles,
                        wall.data(), wall.size());
        }
        cpu.step(actions.data(), next.data());
        gpu.step_with_ids(actions.data(), next.data());
        gpu.download_states(device_states.data());
        for (int game = 0; game < games; ++game) {
            compare_state(game, step_index, cpu.state(static_cast<std::size_t>(game)),
                          device_states[static_cast<std::size_t>(game)]);
        }
        if (failures != 0) {
            return 1;
        }
    }

    std::vector<h3sim::Observation> cpu_observations(games);
    std::vector<h3sim::Observation> gpu_observations(games);
    for (int game = 0; game < games; ++game) {
        h3sim::observe(tables.view, cpu.state(static_cast<std::size_t>(game)),
                       cpu_observations[static_cast<std::size_t>(game)]);
    }
    gpu.observe(gpu_observations.data());
    for (int game = 0; game < games; ++game) {
        compare_observation(game, steps, cpu_observations[static_cast<std::size_t>(game)],
                            gpu_observations[static_cast<std::size_t>(game)]);
    }
    if (failures != 0) {
        return 1;
    }

    std::printf("OK: CUDA matches the CPU reference for %d games x %d steps\n", games, steps);

    // Verify the AoSoA fast self-play path (hot + cold wavefront + straggler drain)
    // bit-for-bit against CPU `reset_with_seed` + `choose_self_play_action` + `step_with_seed`.
    const int sp_games = 256;
    const h3sim::u64 sp_seed = 20261123ULL;
    const int horizons[] = {1, 7, 16, 64, 256};
    h3sim::CudaBatch sp_gpu(tables.view, config, sp_games, sp_seed);
    std::vector<h3sim::State> sp_gpu_states(static_cast<std::size_t>(sp_games));
    std::vector<h3sim::Observation> sp_gpu_obs(static_cast<std::size_t>(sp_games));
    for (int horizon : horizons) {
        sp_gpu.reset();
        sp_gpu.self_play(horizon);
        sp_gpu.download_states(sp_gpu_states.data());
        sp_gpu.observe(sp_gpu_obs.data());
        for (int game = 0; game < sp_games; ++game) {
            const h3sim::u64 seed = h3sim::lane_seed(sp_seed, game);
            h3sim::u32 deal = 0U;
            h3sim::State cpu_state{};
            h3sim::reset_with_seed(tables.view, cpu_state, seed, deal, config);
            h3sim::WallRng sp_policy{seed ^ 0xC0FFEE123456789ULL};
            for (int d = 0; d < horizon; ++d) {
                if (cpu_state.terminated || cpu_state.truncated) {
                    h3sim::reset_with_seed(tables.view, cpu_state, seed, deal, config);
                }
                const int act = h3sim::choose_self_play_action(cpu_state, sp_policy);
                h3sim::step_with_seed(tables.view, cpu_state, act, seed, deal, config);
            }
            compare_state(game, horizon, cpu_state,
                          sp_gpu_states[static_cast<std::size_t>(game)], false);
            h3sim::Observation cpu_obs{};
            h3sim::observe(tables.view, cpu_state, cpu_obs);
            compare_observation(game, horizon, cpu_obs,
                                sp_gpu_obs[static_cast<std::size_t>(game)]);
        }
        if (failures != 0) {
            return 1;
        }
    }
    std::printf("OK: CUDA fast self-play matches CPU for %d games across horizons {1,7,16,64,256}\n",
                sp_games);
    return 0;
}
