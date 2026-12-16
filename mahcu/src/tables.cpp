// Cache table loading and the derived one-byte suit flags.
#include "mahcu/tables.hpp"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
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
            if (digit < 4 && shape_is_melds(bits, value + pow5(rank))) {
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

struct FileStamp {
    std::uintmax_t size = 0U;
    std::int64_t mtime_ns = 0;

    bool operator==(const FileStamp&) const noexcept = default;
};

struct CachedTables {
    std::array<FileStamp, 3U> stamps{};
    std::vector<u32> hand;
    std::vector<u32> yaku;
    std::vector<u32> shanten;
    std::vector<u8> suit_flags;
};

struct TableHostCache {
    std::mutex mu;
    std::unordered_map<std::string, std::shared_ptr<const CachedTables>> entries;
};

TableHostCache& host_table_cache() {
    static TableHostCache cache;
    return cache;
}

bool stat_file_stamp(const std::string& path, FileStamp& out) noexcept {
    std::error_code ec;
    const std::uintmax_t sz = std::filesystem::file_size(path, ec);
    if (ec) {
        return false;
    }
    const auto mt = std::filesystem::last_write_time(path, ec);
    if (ec) {
        return false;
    }
    out.size = sz;
    out.mtime_ns = static_cast<std::int64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(mt.time_since_epoch()).count()
    );
    return true;
}

bool probe_table_stamps(
    const std::string& hand_path,
    const std::string& yaku_path,
    const std::string& shanten_path,
    std::array<FileStamp, 3U>& out
) noexcept {
    return stat_file_stamp(hand_path, out[0]) && stat_file_stamp(yaku_path, out[1]) &&
        stat_file_stamp(shanten_path, out[2]);
}

std::string canonical_dir_key(const std::string& directory) {
    std::error_code ec;
    const auto canon = std::filesystem::canonical(directory, ec);
    return ec ? directory : canon.string();
}

void bind_table_view(TableSet& set) noexcept {
    set.view.hand_bits = set.hand.data();
    set.view.suit_flags = set.suit_flags.data();
    set.view.yaku = set.yaku.data();
    set.view.shanten = set.shanten.data();
}

void invalidate_cache_key(const std::string& dir_key) {
    auto& cache = host_table_cache();
    std::scoped_lock lk(cache.mu);
    cache.entries.erase(dir_key);
}

}  // namespace

bool load_tables(const std::string& directory, TableSet& set, std::string& error) {
    const std::string hand_path = directory + "/hand_cache.bin";
    const std::string yaku_path = directory + "/yaku_cache.bin";
    const std::string shanten_path = directory + "/shanten_cache.bin";

    std::array<FileStamp, 3U> cur_stamps{};
    const bool stamps_ok = probe_table_stamps(hand_path, yaku_path, shanten_path, cur_stamps);
    const std::string dir_key = canonical_dir_key(directory);

    if (stamps_ok) {
        std::shared_ptr<const CachedTables> hit;
        {
            auto& cache = host_table_cache();
            std::scoped_lock lk(cache.mu);
            const auto it = cache.entries.find(dir_key);
            if (it != cache.entries.end() && it->second != nullptr &&
                it->second->stamps == cur_stamps) {
                hit = it->second;
            }
        }
        if (hit != nullptr) {
            set.hand = hit->hand;
            set.yaku = hit->yaku;
            set.shanten = hit->shanten;
            set.suit_flags = hit->suit_flags;
            bind_table_view(set);
            return true;
        }
    } else {
        invalidate_cache_key(dir_key);
    }

    if (!read_binary(hand_path, 61036, set.hand)) {
        invalidate_cache_key(dir_key);
        error = "cannot read " + hand_path;
        return false;
    }
    if (!read_binary(yaku_path, kSuitCodeCount * 3, set.yaku)) {
        invalidate_cache_key(dir_key);
        error = "cannot read " + yaku_path;
        return false;
    }
    std::vector<u32> raw_shanten;
    if (!read_binary(shanten_path, kShantenRowCount * 9, raw_shanten)) {
        invalidate_cache_key(dir_key);
        error = "cannot read " + shanten_path;
        return false;
    }
    if (!pack_shanten(raw_shanten, set.shanten)) {
        invalidate_cache_key(dir_key);
        error = "shanten table value exceeds 2-bit packing range";
        return false;
    }
    derive_suit_flags(set.hand, set.suit_flags);
    bind_table_view(set);

    if (stamps_ok) {
        std::array<FileStamp, 3U> post_stamps{};
        if (probe_table_stamps(hand_path, yaku_path, shanten_path, post_stamps) &&
            post_stamps == cur_stamps) {
            auto entry = std::make_shared<CachedTables>();
            entry->stamps = cur_stamps;
            entry->hand = set.hand;
            entry->yaku = set.yaku;
            entry->shanten = set.shanten;
            entry->suit_flags = set.suit_flags;
            auto& cache = host_table_cache();
            std::scoped_lock lk(cache.mu);
            constexpr std::size_t kMaxCachedDirs = 4U;
            if (cache.entries.size() >= kMaxCachedDirs && !cache.entries.contains(dir_key)) {
                cache.entries.clear();
            }
            cache.entries[dir_key] = std::move(entry);
        }
    }
    return true;
}

}  // namespace mahcu
