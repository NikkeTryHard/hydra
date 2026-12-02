#include "hydra3/seed.hpp"

#include <array>
#include <cstddef>
#include <vector>

namespace hydra3 {
namespace {

constexpr std::uint32_t kInitA = 0x43b0d7e5U;
constexpr std::uint32_t kMultA = 0x931e8875U;
constexpr std::uint32_t kInitB = 0x8b51f9ddU;
constexpr std::uint32_t kMultB = 0x58f38dedU;
constexpr std::uint32_t kMixMultL = 0xca01f9ddU;
constexpr std::uint32_t kMixMultR = 0x4973f715U;

constexpr std::uint32_t hashmix(std::uint32_t value, std::uint32_t &hash_const) noexcept {
    value ^= hash_const;
    hash_const *= kMultA;
    value *= hash_const;
    value ^= value >> 16U;
    return value;
}

constexpr std::uint32_t mix(std::uint32_t x, std::uint32_t y) noexcept {
    std::uint32_t result = kMixMultL * x - kMixMultR * y;
    result ^= result >> 16U;
    return result;
}

} // namespace

std::uint64_t derive_seed(std::uint64_t root, std::string_view purpose,
                          std::uint64_t index) noexcept {
    std::vector<std::uint32_t> entropy;
    entropy.reserve(5U + (purpose.size() + 3U) / 4U);
    entropy.push_back(static_cast<std::uint32_t>(root & 0xffffffffULL));
    entropy.push_back(static_cast<std::uint32_t>(root >> 32U));
    entropy.push_back(static_cast<std::uint32_t>(index & 0xffffffffULL));
    entropy.push_back(static_cast<std::uint32_t>(index >> 32U));
    entropy.push_back(static_cast<std::uint32_t>(purpose.size()));

    for (std::size_t i = 0; i < purpose.size(); i += 4U) {
        std::uint32_t word = 0U;
        for (std::size_t byte = 0; byte < 4U && i + byte < purpose.size(); ++byte) {
            const auto ch = static_cast<std::uint8_t>(purpose[i + byte]);
            word |= static_cast<std::uint32_t>(ch) << (8U * byte);
        }
        entropy.push_back(word);
    }

    std::array<std::uint32_t, 4> pool{0U, 0U, 0U, 0U};
    std::uint32_t hash_const = kInitA;
    for (std::size_t i = 0; i < 4U; ++i) {
        const std::uint32_t w = (i < entropy.size()) ? entropy[i] : 0U;
        pool[i] = hashmix(w, hash_const);
    }
    for (std::size_t src = 0; src < 4U; ++src) {
        for (std::size_t dst = 0; dst < 4U; ++dst) {
            if (src != dst) {
                pool[dst] = mix(pool[dst], hashmix(pool[src], hash_const));
            }
        }
    }
    for (std::size_t src = 4U; src < entropy.size(); ++src) {
        for (std::size_t dst = 0; dst < 4U; ++dst) {
            pool[dst] = mix(pool[dst], hashmix(entropy[src], hash_const));
        }
    }

    hash_const = kInitB;
    std::array<std::uint32_t, 2> words{0U, 0U};
    for (std::size_t i = 0; i < 2U; ++i) {
        std::uint32_t data = pool[i];
        data ^= hash_const;
        hash_const *= kMultB;
        data *= hash_const;
        data ^= data >> 16U;
        words[i] = data;
    }
    return static_cast<std::uint64_t>(words[0]) | (static_cast<std::uint64_t>(words[1]) << 32U);
}

} // namespace hydra3
