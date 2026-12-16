#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "hydra3/v71/rung1_search.hpp"

namespace hydra3::v71::detail {

inline constexpr int kFaces = mahcu::kTileTypes;  // 34
inline constexpr std::array<int, 3> kRed5Face{4, 13, 22};

struct FastRng {
    std::uint64_t state = 1ULL;

    [[nodiscard]] std::uint64_t next_u64() noexcept {
        state += 0x9E3779B97F4A7C15ULL;
        std::uint64_t z = state;
        z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31U);
    }

    [[nodiscard]] float next_f01() noexcept {
        return static_cast<float>(next_u64() >> 40U) * (1.0F / 16777216.0F);
    }
};

[[nodiscard]] inline float sigmoid_f(float x) noexcept {
    if (x >= 0.0F) {
        const float e = std::exp(-x);
        return 1.0F / (1.0F + e);
    }
    const float e = std::exp(x);
    return e / (1.0F + e);
}

[[nodiscard]] inline int sample_discrete(const float* weights, int n, FastRng& rng) noexcept {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        if (weights[i] > 0.0F && std::isfinite(weights[i])) {
            sum += static_cast<double>(weights[i]);
        }
    }
    if (sum <= 0.0) {
        return -1;
    }
    double target = static_cast<double>(rng.next_f01()) * sum;
    int last_pos = -1;
    for (int i = 0; i < n; ++i) {
        if (weights[i] > 0.0F && std::isfinite(weights[i])) {
            last_pos = i;
            target -= static_cast<double>(weights[i]);
            if (target <= 0.0) {
                return i;
            }
        }
    }
    return last_pos;
}

[[nodiscard]] inline int first_available_cap_slot(const std::array<int, 4>& cap) noexcept {
    for (int c = 0; c < 4; ++c) {
        if (cap[static_cast<std::size_t>(c)] > 0) {
            return c;
        }
    }
    return -1;
}

struct PublicTileCounts {
    std::array<int, kFaces> vis{};
    std::array<int, 3> vis_aka{};
    std::array<int, kFaces> unseen{};
    std::array<int, 3> unseen_aka{};
    std::array<int, 3> opp_need{};
    std::array<std::uint64_t, 3> opp_river_mask{};
    int total_unseen = 0;
    int expected_wall_bag = 0;
    int n_visible_dora = 0;
    int total_kans = 0;
};

[[nodiscard]] PublicTileCounts collect_public_tile_counts(
    const mahcu::State& root,
    int hero_seat
) noexcept;

[[nodiscard]] bool try_construct_tenpai_hand(
    int wait_f,
    int need,
    const std::array<float, kFaces>& w_b1,
    std::array<int, kFaces>& rem,
    std::array<std::uint8_t, kFaces>& hand_out,
    FastRng& rng
) noexcept;

[[nodiscard]] int construct_shanten_matched_blocks(
    int need,
    int opp_discards,
    int opp_melds,
    const std::array<float, kFaces>& w_b1,
    std::array<int, kFaces>& rem,
    std::array<std::uint8_t, kFaces>& hand_out,
    FastRng& rng
) noexcept;

void sinkhorn_project_6(
    const std::array<int, kFaces>& rem,
    const std::array<int, 4>& cap,
    const std::array<std::array<float, 4>, kFaces>& b1_prob,
    std::array<std::array<float, 4>, kFaces>& q
) noexcept;

}  // namespace hydra3::v71::detail
