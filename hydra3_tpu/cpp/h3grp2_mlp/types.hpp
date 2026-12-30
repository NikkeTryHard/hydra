#pragma once
#include <bit>
#include <cstddef>
#include <cstdint>

namespace hydra3::vgrp {

inline constexpr float kDefaultPayoffPl120[4] = {
    0.75F,
    5.0F / 12.0F,
    -1.0F / 12.0F,
    -13.0F / 12.0F,
};
inline constexpr std::uint8_t kMagic[8] = {'H', '3', 'G', 'R', 'P', '2', 0U, 0U};
inline constexpr std::uint32_t kHdr[5] = {1U, 25U, 128U, 128U, 24U};
inline constexpr std::size_t kHeaderBytes = 28U;
inline constexpr std::size_t kPayloadFloats = 22936U;
inline constexpr std::size_t kTotalBytes = kHeaderBytes + kPayloadFloats * 4U;
static_assert(kTotalBytes == 91772U && std::endian::native == std::endian::little);

// Lexicographic S_4 permutations matching
// hydra3_cpp/src/v71_grp_markov.cpp:33-39.
inline constexpr std::uint8_t kPerms24[24][4] = {
    {0, 1, 2, 3}, {0, 1, 3, 2}, {0, 2, 1, 3}, {0, 2, 3, 1}, {0, 3, 1, 2}, {0, 3, 2, 1},
    {1, 0, 2, 3}, {1, 0, 3, 2}, {1, 2, 0, 3}, {1, 2, 3, 0}, {1, 3, 0, 2}, {1, 3, 2, 0},
    {2, 0, 1, 3}, {2, 0, 3, 1}, {2, 1, 0, 3}, {2, 1, 3, 0}, {2, 3, 0, 1}, {2, 3, 1, 0},
    {3, 0, 1, 2}, {3, 0, 2, 1}, {3, 1, 0, 2}, {3, 1, 2, 0}, {3, 2, 0, 1}, {3, 2, 1, 0},
};

struct RuleParams {
    bool west_round_enabled = true;
    bool agariyame_enabled = true;
    bool tobi_enabled = true;
    int round_limit = 7;
    int target_score = 30000;
    int sudden_death_rounds = 4;
};

struct GrpEvalResult {
    float probs[4][4] = {};
    float util[4] = {};
    bool ended = false;
};

}  // namespace hydra3::vgrp
