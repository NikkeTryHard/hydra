// Minimal self-test for the core: table loading, hand predicates and shanten.
// The real behavioural gate is tests/parity_mahjax.py; this binary exists so
// the C++ build fails loudly before a Python process is involved.
#include "h3sim/engine.hpp"
#include "h3sim/hand.hpp"
#include "h3sim/shanten.hpp"
#include "h3sim/tables.hpp"
#include "h3sim/tables_io.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool condition, const char *label) {
    if (!condition) {
        std::printf("FAIL %s\n", label);
        ++failures;
    }
}

// Builds a 37-face count vector from 0-33 faces; 34-36 are red fives.
void hand_from_tiles(const std::vector<int> &tiles, h3sim::i8 *hand) {
    for (int face = 0; face < h3sim::kTileTypesWithRed; ++face) {
        hand[face] = 0;
    }
    for (const int tile : tiles) {
        hand[tile] = static_cast<h3sim::i8>(hand[tile] + 1);
    }
}

// `State` has padding bytes after RoundState.dealer and after its trailing
// bools. Assignments may copy indeterminate padding, so zero only the padding
// before a byte comparison; every semantic field still participates.
void clear_state_padding(h3sim::State &state) {
    auto *round = reinterpret_cast<unsigned char *>(&state.round);
    constexpr std::size_t dealer_end =
            offsetof(h3sim::RoundState, dealer) + sizeof(h3sim::RoundState::dealer);
    constexpr std::size_t order_points = offsetof(h3sim::RoundState, order_points);
    std::memset(round + dealer_end, 0, order_points - dealer_end);
    constexpr std::size_t last_field =
            offsetof(h3sim::RoundState, can_robbing_kan) + sizeof(h3sim::RoundState::can_robbing_kan);
    std::memset(round + last_field, 0, sizeof(h3sim::RoundState) - last_field);
}

bool states_identical(h3sim::State left, h3sim::State right) {
    clear_state_padding(left);
    clear_state_padding(right);
    return std::memcmp(&left, &right, sizeof(h3sim::State)) == 0;
}

// The production path prepares a wall only when a step actually transitions.
// Build the same wall for the reference step on every decision and compare the
// full state, including the deal counter, for a long self-play run.
void check_lazy_wall_path(const h3sim::Tables &tables) {
    h3sim::EngineConfig config;
    constexpr h3sim::u64 seed = 0x51A7E5C3D2B1F009ULL;
    h3sim::State lazy{};
    h3sim::State prepared{};
    h3sim::u32 lazy_deal = 0;
    h3sim::u32 prepared_deal = 0;
    h3sim::reset_with_seed(tables, lazy, seed, lazy_deal, config);
    h3sim::reset_with_seed(tables, prepared, seed, prepared_deal, config);
    h3sim::WallRng policy{0xC0FFEE123456789ULL};
    for (int step = 0; step < 500; ++step) {
        if (!states_identical(lazy, prepared)) {
            const auto *left = reinterpret_cast<const unsigned char *>(&lazy);
            const auto *right = reinterpret_cast<const unsigned char *>(&prepared);
            std::size_t offset = 0;
            while (offset < sizeof(h3sim::State) && left[offset] == right[offset]) {
                ++offset;
            }
            std::printf("lazy mismatch step=%d deal_lazy=%u deal_prepared=%u first_byte=%zu\n",
                        step, lazy_deal, prepared_deal, offset);
            std::printf("  lazy current_player=%d step_count=%d round=%d\n", lazy.current_player,
                        lazy.step_count, lazy.round.round);
            std::printf("  prep current_player=%d step_count=%d round=%d\n", prepared.current_player,
                        prepared.step_count, prepared.round.round);
            check(false, "lazy wall path matches prepared step");
            return;
        }
        if (lazy.terminated || lazy.truncated) {
            h3sim::reset_with_seed(tables, lazy, seed, lazy_deal, config);
            h3sim::reset_with_seed(tables, prepared, seed, prepared_deal, config);
        }
        const int action = h3sim::choose_self_play_action(lazy, policy);
        h3sim::WallSlot slot;
        h3sim::prepare_next_wall(tables, config.rules, seed, prepared_deal, slot);
        h3sim::step(tables, prepared, action, slot.round, config);
        h3sim::step_with_seed(tables, lazy, action, seed, lazy_deal, config);
        prepared_deal = lazy_deal;
    }
    check(true, "lazy wall path matches prepared step");
}

bool is_tenpai(const h3sim::Tables &tables, const std::vector<int> &tiles) {
    h3sim::i8 hand[h3sim::kTileTypesWithRed];
    hand_from_tiles(tiles, hand);
    return h3sim::hand_is_tenpai(tables, hand);
}

} // namespace

int main(int argc, char **argv) {
    const std::string directory = argc > 1 ? argv[1] : "sim/assets";
    h3sim::TableSet set;
    std::string error;
    if (!h3sim::load_tables(directory, set, error)) {
        std::printf("FAIL tables: %s\n", error.c_str());
        return 1;
    }
    const h3sim::Tables &tables = set.view;

    // 8m/8p/8s are simples; a rank-7 bound regression silently adds
    // AllTerminalsAndHonors to hands whose winning tile is an eight.
    check(h3sim::is_tanyao_tile(6), "7m is a simple");
    check(h3sim::is_tanyao_tile(7), "8m is a simple");
    check(h3sim::is_tanyao_tile(16), "8p is a simple");
    check(h3sim::is_tanyao_tile(25), "8s is a simple");
    check(!h3sim::is_tanyao_tile(0), "1m is not a simple");
    check(!h3sim::is_tanyao_tile(8), "9m is not a simple");
    check(!h3sim::is_tanyao_tile(27), "honours are not simples");

    check_lazy_wall_path(tables);

    check(is_tenpai(tables, {9, 10, 11, 12, 13, 14, 18, 19, 20, 27, 27, 3, 5}),
          "tenpai on a standard wait");
    check(!is_tenpai(tables, {0, 0, 0, 0, 9, 10, 11, 12, 13, 14, 18, 19, 20}),
          "four copies are not a wait");
    check(!is_tenpai(tables, {30, 30, 30, 30, 27, 27, 27, 28, 28, 28, 29, 29, 29}),
          "four winds plus triplets is not tenpai");
    check(is_tenpai(tables, {4, 34, 0, 0, 8, 8, 9, 9, 17, 17, 18, 18, 33}), "red five wait");
    const std::vector<int> orphans = {0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33};
    check(is_tenpai(tables, orphans), "thirteen orphans wait");

    h3sim::i8 complete[h3sim::kTileTypesWithRed];
    hand_from_tiles({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 4, 4}, complete);
    h3sim::i32 counts[h3sim::kTileTypes];
    h3sim::hand_to_34(complete, counts);
    check(h3sim::shanten_number(tables, counts) == -1, "complete hand is -1 shanten");
    check(h3sim::hand_can_tsumo(tables, complete), "complete hand wins");

    if (failures == 0) {
        std::printf("OK: core self-test passed\n");
        return 0;
    }
    return 1;
}
