
#pragma once

#include <algorithm>
#include <cstdint>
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
#include "mahcu/tables.hpp"
#include "mahcu/tables_io.hpp"
#include "mahcu/token_wire.hpp"
#include "mahcu/wall.hpp"

namespace mahcu_parity_test {

inline int failures = 0;

inline void fail_state(int game, int step, const char* field) {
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

inline void compare_state(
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

inline void compare_observation(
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

inline void compare_packet(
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
inline void compare_metadata(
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

inline std::vector<mahcu::u8> random_wall(std::mt19937_64& rng) {
    std::vector<mahcu::u8> ids(mahcu::kPhysicalTiles);
    for (int id = 0; id < mahcu::kPhysicalTiles; ++id) {
        ids[static_cast<std::size_t>(id)] = static_cast<mahcu::u8>(id);
    }
    std::shuffle(ids.begin(), ids.end(), rng);
    return ids;
}

bool run_state_parity(const mahcu::Tables& tables, const mahcu::EngineConfig& config);
bool run_self_play_parity(const mahcu::TableSet& tables, const mahcu::EngineConfig& config);
bool run_external_step_parity(
    const mahcu::TableSet& tables,
    const mahcu::EngineConfig& config,
    mahcu::u64 sp_seed
);
bool run_illegal_action_parity(
    const mahcu::TableSet& tables,
    const mahcu::EngineConfig& config,
    mahcu::u64 sp_seed
);
bool run_lookahead_parity(
    const mahcu::TableSet& tables,
    const mahcu::EngineConfig& config,
    mahcu::u64 sp_seed
);

}  // namespace mahcu_parity_test
