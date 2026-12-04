#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string_view>

namespace hydra3 {

inline constexpr int kWireVersion = 3;
inline constexpr int kTileFaces = 34;
inline constexpr int kSeatTokens = 4;
inline constexpr int kSelfSeatToken = 34;
inline constexpr int kMatchToken = 38;
inline constexpr int kTokenCount = 39;
inline constexpr int kTokenWidth = 48;
inline constexpr int kActionWidth = 16;
inline constexpr int kActionKindCount = 13;
inline constexpr int kMaxActions = 87;
inline constexpr int kMaxOwnCount = 4;

enum class ScorerKind : std::uint8_t {
    Edit = 0,
    Plain = 1,
};

struct ModelConfig {
    int width = 128;
    int depth = 4;
    int heads = 4;
    int ff = 384;
    ScorerKind scorer = ScorerKind::Edit;

    [[nodiscard]] int head_dim() const {
        return width / heads;
    }

    void validate() const {
        if (width <= 0 || depth <= 0 || heads <= 0 || ff <= 0) {
            throw std::invalid_argument("ModelConfig dimensions must be positive");
        }
        if ((width % heads) != 0) {
            throw std::invalid_argument("ModelConfig width must be divisible by heads");
        }
    }

    [[nodiscard]] std::size_t parameter_count() const {
        const auto w = static_cast<std::size_t>(width);
        const auto f = static_cast<std::size_t>(ff);
        const auto l = static_cast<std::size_t>(depth);
        const std::size_t per_block = 4U * w * w + 2U * w * f + 9U * w + f;
        if (scorer == ScorerKind::Edit) {
            return l * per_block + 15U * w * w + 128U * w + 2U;
        }
        return l * per_block + 10U * w * w + 118U * w + 2U;
    }

    [[nodiscard]] std::string_view scorer_name() const noexcept {
        return scorer == ScorerKind::Edit ? "edit" : "plain";
    }
};

}  // namespace hydra3
