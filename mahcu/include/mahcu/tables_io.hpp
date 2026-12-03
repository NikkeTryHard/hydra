// Host-side ownership of the lookup tables. Device code only ever sees the
// pointer bundle in tables.hpp; keep the STL out of that header.
#pragma once

#include <string>
#include <vector>

#include "mahcu/tables.hpp"

namespace mahcu {

struct TableSet {
    std::vector<u32> hand;
    std::vector<u32> yaku;
    std::vector<u32> shanten;
    std::vector<u8> suit_flags;
    Tables view{};
};

// Reads the three .bin files produced by tools/prepare_tables.py.
bool load_tables(const std::string& directory, TableSet& set, std::string& error);

}  // namespace mahcu
