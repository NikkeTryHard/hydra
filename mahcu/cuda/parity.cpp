// Device/host differential test for the rule core.
//
// Both engines receive the same physical walls and the same actions. A single
// field difference is a rule bug, not an RNG difference, which is exactly what
// the CUDA port needs checked after every change.
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "mahcu/batch.hpp"
#include "mahcu/common.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/engine.hpp"
#include "mahcu/evaluate.hpp"
#include "mahcu/hand.hpp"
#include "mahcu/mask.hpp"
#include "mahcu/observation.hpp"
#include "mahcu/state.hpp"
#include "mahcu/tables_io.hpp"
#include "mahcu/token_wire.hpp"
#include "mahcu/wall.hpp"

namespace {

int failures = 0;

void fail_state(int game, int step, const char* field) {
    std::printf("MISMATCH game=%d step=%d field=%s\n", game, step, field);
    ++failures;
}

#define CHECK_ARRAY(game, step, left, right, member)                            \
    do {                                                                        \
        if (std::memcmp(left.member, right.member, sizeof(left.member)) != 0) { \
            fail_state(game, step, #member);                                    \
        }                                                                       \
    } while (false)

#define CHECK_SCALAR(game, step, left, right, member) \
    do {                                              \
        if (left.member != right.member) {            \
            fail_state(game, step, #member);          \
        }                                             \
    } while (false)

void compare_state(
    int game,
    int step,
    const mahcu::State& cpu,
    const mahcu::State& gpu,
    bool check_yaku = true
) {
    CHECK_SCALAR(game, step, cpu, gpu, current_player);
    CHECK_ARRAY(game, step, cpu, gpu, legal_action_mask);
    CHECK_SCALAR(game, step, cpu, gpu, step_count);
    CHECK_ARRAY(game, step, cpu, gpu, rewards);
    CHECK_ARRAY(game, step, cpu, gpu, pending_rewards);
    CHECK_ARRAY(game, step, cpu, gpu, pending_winners);
    CHECK_SCALAR(game, step, cpu, gpu, terminated);
    CHECK_SCALAR(game, step, cpu, gpu, truncated);

    const mahcu::PlayerState& c = cpu.players;
    const mahcu::PlayerState& g = gpu.players;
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

    const mahcu::RoundState& cr = cpu.round;
    const mahcu::RoundState& gr = gpu.round;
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

void compare_observation(
    int game,
    int step,
    const mahcu::Observation& cpu,
    const mahcu::Observation& gpu
) {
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

void compare_packet(
    int game,
    int step,
    const std::uint16_t* cpu_tok,
    const std::uint16_t* gpu_tok,
    const std::int32_t* cpu_desc,
    const std::int32_t* gpu_desc,
    const char* tag
) {
    if (std::memcmp(
            cpu_tok,
            gpu_tok,
            static_cast<std::size_t>(mahcu::kTokenFloats) * sizeof(std::uint16_t)
        ) != 0) {
        for (int i = 0; i < mahcu::kTokenFloats; ++i) {
            if (cpu_tok[i] != gpu_tok[i]) {
                std::printf(
                    "MISMATCH [%s] game=%d step=%d token row=%d col=%d cpu=0x%04x gpu=0x%04x\n",
                    tag,
                    game,
                    step,
                    i / mahcu::kTokenWidth,
                    i % mahcu::kTokenWidth,
                    static_cast<unsigned int>(cpu_tok[i]),
                    static_cast<unsigned int>(gpu_tok[i])
                );
                ++failures;
                break;
            }
        }
    }
    if (std::memcmp(
            cpu_desc,
            gpu_desc,
            static_cast<std::size_t>(mahcu::kActionDescriptorInts) * sizeof(std::int32_t)
        ) != 0) {
        for (int i = 0; i < mahcu::kActionDescriptorInts; ++i) {
            if (cpu_desc[i] != gpu_desc[i]) {
                std::printf(
                    "MISMATCH [%s] game=%d step=%d desc action=%d col=%d cpu=%d gpu=%d\n",
                    tag,
                    game,
                    step,
                    i / mahcu::kActionDescriptorWidth,
                    i % mahcu::kActionDescriptorWidth,
                    cpu_desc[i],
                    gpu_desc[i]
                );
                ++failures;
                break;
            }
        }
    }
}

// The three fast-view metadata reads exist only as packed hot words, so their
// host copies are compared against the same unpacked CPU state fields they
// stand in for.
void compare_metadata(
    int game,
    int step,
    const mahcu::State& cpu,
    const mahcu::u8* mask_row,
    mahcu::i8 player,
    mahcu::u8 terminated
) {
    if (std::memcmp(cpu.legal_action_mask, mask_row, sizeof(cpu.legal_action_mask)) != 0) {
        fail_state(game, step, "legal_action_mask (fast)");
    }
    if (cpu.current_player != player) {
        fail_state(game, step, "current_player (fast)");
    }
    if (cpu.terminated != (terminated != 0)) {
        fail_state(game, step, "terminated (fast)");
    }
}

std::vector<mahcu::u8> random_wall(std::mt19937_64& rng) {
    std::vector<mahcu::u8> ids(mahcu::kPhysicalTiles);
    for (int id = 0; id < mahcu::kPhysicalTiles; ++id) {
        ids[static_cast<std::size_t>(id)] = static_cast<mahcu::u8>(id);
    }
    std::shuffle(ids.begin(), ids.end(), rng);
    return ids;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string tables_dir = argc > 1 ? argv[1] : "mahcu/assets";
    const int games = 4;
    const int steps = 240;
    mahcu::TableSet tables;
    std::string error;
    if (!mahcu::load_tables(tables_dir, tables, error)) {
        std::printf("tables: %s\n", error.c_str());
        return 1;
    }
    mahcu::EngineConfig config;
    mahcu::BatchEngine cpu(tables.view, config, games);
    mahcu::CudaBatch gpu(tables.view, config, games, 20261123);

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
            return 1;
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
            tables.view,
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
        return 1;
    }

    std::printf(
        "OK: CUDA matches the CPU reference for %d games x %d steps (state+obs+packet)\n",
        games,
        steps
    );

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
            return 1;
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
        return 1;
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
                return 1;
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
            return 1;
        }
        std::printf("OK: CUDA fast reset + metadata reads match CPU for %d games\n", meta_games);
    }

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
                return 1;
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
                    return 1;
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

    // 4. lookahead(): waits, the eight yaku caches and the four claim rows.
    {
        const int la_games = 64;
        const int la_steps = 24;
        mahcu::CudaBatch la_gpu(tables.view, config, la_games, sp_seed);
        la_gpu.reset();
        la_gpu.self_play(la_steps);
        la_gpu.lookahead();
        const auto la_count = static_cast<std::size_t>(la_games);
        std::vector<mahcu::State> la_states(la_count);
        la_gpu.download_states(la_states.data());
        for (int game = 0; game < la_games; ++game) {
            const auto index = static_cast<std::size_t>(game);
            const mahcu::u64 seed = mahcu::lane_seed(sp_seed, game);
            mahcu::u32 deal = 0U;
            mahcu::State cpu_state{};
            mahcu::reset_with_seed(tables.view, cpu_state, seed, deal, config);
            mahcu::WallRng la_policy{seed ^ 0xC0FFEE123456789ULL};
            for (int d = 0; d < la_steps; ++d) {
                if (cpu_state.terminated || cpu_state.truncated) {
                    mahcu::reset_with_seed(tables.view, cpu_state, seed, deal, config);
                }
                const int act = mahcu::choose_self_play_action(cpu_state, la_policy);
                mahcu::step_with_seed(tables.view, cpu_state, act, seed, deal, config);
            }
            const mahcu::State& gpu_state = la_states[index];
            const int current = cpu_state.current_player;
            bool expected_win[mahcu::kTileTypes] = {};
            mahcu::hand_can_win_all(
                tables.view,
                cpu_state.players.hand_with_red[current],
                expected_win
            );
            // The claim lanes run after the judging lanes, so they read the
            // refreshed look-ahead caches. Mirror that by judging against the
            // pre-lookahead state and then writing the results into a copy.
            mahcu::State ref_state = cpu_state;
            for (int type = 0; type < mahcu::kTileTypes; ++type) {
                ref_state.players.can_win[current][type] = expected_win[type];
                if ((gpu_state.players.can_win[current][type] != 0) != expected_win[type]) {
                    fail_state(game, la_steps, "can_win (lookahead)");
                    break;
                }
            }
            mahcu::i8 indicators[mahcu::kMaxDoraIndicators];
            mahcu::i8 ura[mahcu::kMaxDoraIndicators];
            mahcu::dora_indicators_for_state(cpu_state, indicators, ura);
            mahcu::i8 rows[2][mahcu::kTileTypes] = {};
            mahcu::dora_rows(config.rules, indicators, ura, rows);
            for (int player = 0; player < mahcu::kPlayers; ++player) {
                mahcu::i8 dora[mahcu::kTileTypes];
                mahcu::select_dora(rows, cpu_state.players.riichi[player] != 0, dora);
                for (int is_ron = 0; is_ron < 2; ++is_ron) {
                    int tile = static_cast<int>(cpu_state.round.deck[cpu_state.round.next_deck_ix]);
                    if (is_ron != 0) {
                        tile = (cpu_state.round.target >= 0)
                            ? static_cast<int>(cpu_state.round.target)
                            : static_cast<int>(cpu_state.round.last_draw);
                    }
                    const mahcu::YakuValue value = mahcu::judge_hand(
                        tables.view,
                        cpu_state,
                        config.rules,
                        player,
                        is_ron != 0,
                        tile,
                        dora
                    );
                    const int column = is_ron != 0 ? mahcu::kWinCurrentTile : mahcu::kWinNextDraw;
                    ref_state.players.has_yaku[player][column] = value.has_yaku ? 1 : 0;
                    ref_state.players.fan[player][column] = value.fan;
                    ref_state.players.fu[player][column] = value.fu;
                    const int gpu_yaku = gpu_state.players.has_yaku[player][column] ? 1 : 0;
                    if (gpu_yaku != (value.has_yaku ? 1 : 0) ||
                        gpu_state.players.fan[player][column] != value.fan ||
                        gpu_state.players.fu[player][column] != value.fu) {
                        fail_state(game, la_steps, "lookahead_yaku");
                    }
                }
            }
            if (cpu_state.round.target >= 0) {
                for (int player = 0; player < mahcu::kPlayers; ++player) {
                    mahcu::u8 expected[mahcu::kMaxActions];
                    for (int action = 0; action < mahcu::kMaxActions; ++action) {
                        expected[action] = ref_state.players.legal_action_mask[player][action];
                    }
                    mahcu::mask_after_discard_no_chi(
                        ref_state,
                        ref_state.players.hand_with_red[player],
                        player,
                        ref_state.round.target,
                        config.rules,
                        expected
                    );
                    if (std::memcmp(
                            expected,
                            gpu_state.players.legal_action_mask[player],
                            static_cast<std::size_t>(mahcu::kMaxActions)
                        ) != 0) {
                        fail_state(game, la_steps, "lookahead_claim_mask");
                    }
                }
            }
        }
        if (failures != 0) {
            return 1;
        }
        std::printf("OK: CUDA lookahead() matches CPU waits/yaku/claims for %d games\n", la_games);
    }
    return 0;
}
