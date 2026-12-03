// Cache table loading and the derived one-byte suit flags.
#include "mahcu/tables.hpp"

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

#include "mahcu/common.hpp"
#include "mahcu/tables_io.hpp"

namespace mahcu {
namespace {

template <typename T>
bool read_binary(const std::string& path, std::size_t count, std::vector<T>& out) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) {
        return false;
    }
    const std::streamsize size = stream.tellg();
    if (size < 0 || static_cast<std::size_t>(size) != count * sizeof(T)) {
        return false;
    }
    stream.seekg(0);
    out.resize(count);
    stream.read(reinterpret_cast<char*>(out.data()), size);
    return stream.good();
}

bool shape_is_melds(const std::vector<u32>& bits, int code) {
    const std::size_t word = static_cast<std::size_t>(code) >> 5;
    if (code < 0 || word >= bits.size()) {
        return false;
    }
    return ((bits[word] >> (static_cast<u32>(code) & 31U)) & 1U) != 0;
}

void derive_suit_flags(const std::vector<u32>& bits, std::vector<u8>& flags) {
    flags.assign(kSuitFlagsBytes, 0);
    std::vector<u8> raw(kSuitCodeCount, 0);
    // Pass 1: complete and one-draw bits for every shape.
    for (std::size_t code = 0; code < kSuitCodeCount; ++code) {
        const auto value = static_cast<int>(code);
        u8 entry = 0;
        if (shape_is_melds(bits, value)) {
            entry |= kSuitComplete;
        }
        int remaining = value;
        for (int rank = 8; rank >= 0; --rank) {
            const int digit = remaining % 5;
            remaining /= 5;
            if (digit < 4 && shape_is_melds(bits, value + pow5(8 - rank))) {
                entry |= kSuitOneDraw;
            }
        }
        raw[code] = entry;
    }
    // Pass 2: discard-to-complete and discard-to-one-draw need all raw entries.
    for (std::size_t code = 0; code < kSuitCodeCount; ++code) {
        u8 entry = raw[code];
        int remaining = static_cast<int>(code);
        for (int rank = 8; rank >= 0; --rank) {
            const int digit = remaining % 5;
            remaining /= 5;
            if (digit == 0) {
                continue;
            }
            const u8 prev = raw[code - static_cast<std::size_t>(pow5(rank))];
            if ((prev & kSuitComplete) != 0U) {
                entry |= kSuitOneDiscardComplete;
            }
            if ((prev & kSuitOneDraw) != 0U) {
                entry |= kSuitOneDiscardOneDraw;
            }
        }
        flags[code >> 1U] = static_cast<u8>(flags[code >> 1U] | (entry << ((code & 1U) * 4U)));
    }
}

bool pack_shanten(const std::vector<u32>& raw, std::vector<u32>& packed) {
    packed.assign(kShantenRowCount, 0);
    for (std::size_t row = 0; row < kShantenRowCount; ++row) {
        u32 word = 0;
        const std::size_t base = row * 9U;
        for (std::size_t col = 0; col < 9U; ++col) {
            const u32 val = raw[base + col];
            if (val > 3U) {
                return false;
            }
            word |= val << (col * 2U);
        }
        packed[row] = word;
    }
    return true;
}

}  // namespace

bool load_tables(const std::string& directory, TableSet& set, std::string& error) {
    const std::string hand_path = directory + "/hand_cache.bin";
    const std::string yaku_path = directory + "/yaku_cache.bin";
    const std::string shanten_path = directory + "/shanten_cache.bin";
    if (!read_binary(hand_path, 61036, set.hand)) {
        error = "cannot read " + hand_path;
        return false;
    }
    if (!read_binary(yaku_path, kSuitCodeCount * 3, set.yaku)) {
        error = "cannot read " + yaku_path;
        return false;
    }
    std::vector<u32> raw_shanten;
    if (!read_binary(shanten_path, kShantenRowCount * 9, raw_shanten)) {
        error = "cannot read " + shanten_path;
        return false;
    }
    if (!pack_shanten(raw_shanten, set.shanten)) {
        error = "shanten table value exceeds 2-bit packing range";
        return false;
    }
    derive_suit_flags(set.hand, set.suit_flags);
    set.view.hand_bits = set.hand.data();
    set.view.suit_flags = set.suit_flags.data();
    set.view.yaku = set.yaku.data();
    set.view.shanten = set.shanten.data();
    return true;
}

}  // namespace mahcu
