// Minimal self-test for the core: table loading, hand predicates and shanten.
// The real behavioural gate is tests/parity_mahjax.py; this binary exists so
// the C++ build fails loudly before a Python process is involved.
#include "h3sim/hand.hpp"
#include "h3sim/shanten.hpp"
#include "h3sim/tables.hpp"
#include "h3sim/tables_io.hpp"

#include <cstdio>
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
