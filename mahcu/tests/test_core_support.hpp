#pragma once

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "mahcu/engine.hpp"
#include "mahcu/hand.hpp"
#include "mahcu/rules.hpp"
#include "mahcu/shanten.hpp"
#include "mahcu/swar_hand.hpp"
#include "mahcu/tables.hpp"
#include "mahcu/tables_io.hpp"
#include "mahcu/token_wire.hpp"
#include "mahcu/token_wire_v71.hpp"
#include "mahcu/token_wire_v72.hpp"
#include "mahcu/yaku.hpp"

namespace mahcu_selftest {

inline int failures = 0;

inline void check(bool condition, const char* label) {
    if (!condition) {
        std::printf("FAIL %s\n", label);
        ++failures;
    }
}

// Builds a 37-face count vector from 0-33 faces; 34-36 are red fives.
inline void hand_from_tiles(const std::vector<int>& tiles, mahcu::i8* hand) {
    for (int face = 0; face < mahcu::kTileTypesWithRed; ++face) {
        hand[face] = 0;
    }
    for (const int tile : tiles) {
        hand[tile] = static_cast<mahcu::i8>(hand[tile] + 1);
    }
}

// `State` has padding bytes after RoundState.dealer and after its trailing
// bools. Assignments may copy indeterminate padding, so zero only the padding
// before a byte comparison; every semantic field still participates.
inline void clear_state_padding(mahcu::State& state) {
    auto* round = reinterpret_cast<unsigned char*>(&state.round);
    constexpr std::size_t dealer_end =
        offsetof(mahcu::RoundState, dealer) + sizeof(mahcu::RoundState::dealer);
    constexpr std::size_t order_points = offsetof(mahcu::RoundState, order_points);
    std::memset(round + dealer_end, 0, order_points - dealer_end);
    constexpr std::size_t last_field =
        offsetof(mahcu::RoundState, can_robbing_kan) + sizeof(mahcu::RoundState::can_robbing_kan);
    std::memset(round + last_field, 0, sizeof(mahcu::RoundState) - last_field);
    auto* raw = reinterpret_cast<unsigned char*>(&state);
    constexpr std::size_t used_end =
        offsetof(mahcu::State, truncated) + sizeof(mahcu::State::truncated);
    for (std::size_t i = used_end; i < sizeof(mahcu::State); ++i) {
        raw[i] = 0U;
    }
}

inline bool states_identical(mahcu::State left, mahcu::State right) {
    clear_state_padding(left);
    clear_state_padding(right);
    return std::memcmp(&left, &right, sizeof(mahcu::State)) == 0;
}

// The production path prepares a wall only when a step actually transitions.
// Build the same wall for the reference step on every decision and compare the
// full state, including the deal counter, for a long self-play run.
inline void check_lazy_wall_path(const mahcu::Tables& tables) {
    mahcu::EngineConfig config;
    constexpr mahcu::u64 seed = 0x51A7E5C3D2B1F009ULL;
    mahcu::State lazy{};
    mahcu::State prepared{};
    mahcu::u32 lazy_deal = 0;
    mahcu::u32 prepared_deal = 0;
    mahcu::reset_with_seed(tables, lazy, seed, lazy_deal, config);
    mahcu::reset_with_seed(tables, prepared, seed, prepared_deal, config);
    mahcu::WallRng policy{0xC0FFEE123456789ULL};
    for (int step = 0; step < 500; ++step) {
        if (!states_identical(lazy, prepared)) {
            const auto* left = reinterpret_cast<const unsigned char*>(&lazy);
            const auto* right = reinterpret_cast<const unsigned char*>(&prepared);
            std::size_t offset = 0;
            while (offset < sizeof(mahcu::State) && left[offset] == right[offset]) {
                ++offset;
            }
            std::printf(
                "lazy mismatch step=%d deal_lazy=%u deal_prepared=%u first_byte=%zu\n",
                step,
                lazy_deal,
                prepared_deal,
                offset
            );
            std::printf(
                "  lazy current_player=%d step_count=%d round=%d\n",
                lazy.current_player,
                lazy.step_count,
                lazy.round.round
            );
            std::printf(
                "  prep current_player=%d step_count=%d round=%d\n",
                prepared.current_player,
                prepared.step_count,
                prepared.round.round
            );
            check(false, "lazy wall path matches prepared step");
            return;
        }
        if (lazy.terminated || lazy.truncated) {
            mahcu::reset_with_seed(tables, lazy, seed, lazy_deal, config);
            mahcu::reset_with_seed(tables, prepared, seed, prepared_deal, config);
        }
        const int action = mahcu::choose_self_play_action(lazy, policy);
        mahcu::WallSlot slot;
        mahcu::prepare_next_wall(tables, config.rules, seed, prepared_deal, slot);
        mahcu::step(tables, prepared, action, slot.round, config);
        mahcu::step_with_seed(tables, lazy, action, seed, lazy_deal, config);
        prepared_deal = lazy_deal;
    }
    check(true, "lazy wall path matches prepared step");
}

inline bool is_tenpai(const mahcu::Tables& tables, const std::vector<int>& tiles) {
    mahcu::i8 hand[mahcu::kTileTypesWithRed];
    hand_from_tiles(tiles, hand);
    return mahcu::hand_is_tenpai(tables, hand);
}

void run_core_basics(const mahcu::Tables& tables);
void run_core_rulesets(const mahcu::Tables& tables);
void run_core_wire_contracts(const mahcu::Tables& tables);
void run_core_stage2b_offer(const mahcu::Tables& tables);
void run_core_stage2b_plus(const mahcu::Tables& tables);

}  // namespace mahcu_selftest
