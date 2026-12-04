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
    int critic_classes = 1;  // 1 = scalar value, 4 = Tenhou placement logits {1st..4th}
    bool gated_attn = false;  // G1 head-specific post-SDPA sigmoid gate (arXiv:2505.06708)
    bool attn_res = false;  // Block AttnRes depth aggregation (arXiv:2603.15031)

    [[nodiscard]] int head_dim() const noexcept {
        return width / heads;
    }

    [[nodiscard]] int attn_res_segments() const noexcept {
        return attn_res ? ((depth < 4) ? depth : 4) : 1;
    }

    [[nodiscard]] int attn_res_seg_len() const noexcept {
        const int segs = attn_res_segments();
        return (depth + segs - 1) / segs;
    }

    void validate() const {
        if (width <= 0 || depth <= 0 || heads <= 0 || ff <= 0) {
            throw std::invalid_argument("ModelConfig dimensions must be positive");
        }
        if ((width % heads) != 0) {
            throw std::invalid_argument("ModelConfig width must be divisible by heads");
        }
        if (critic_classes != 1 && critic_classes != 4) {
            throw std::invalid_argument("ModelConfig critic_classes must be 1 or 4");
        }
    }

    [[nodiscard]] std::size_t parameter_count() const {
        const auto w = static_cast<std::size_t>(width);
        const auto f = static_cast<std::size_t>(ff);
        const auto l = static_cast<std::size_t>(depth);
        const auto h = static_cast<std::size_t>(heads);
        const auto c = static_cast<std::size_t>(critic_classes);
        const std::size_t per_block =
            4U * w * w + 2U * w * f + 9U * w + f + (gated_attn ? (h * w + h) : 0U);
        const std::size_t attn_res_params = attn_res ? ((l + 1U) * w) : 0U;
        const std::size_t critic_out_params = c * (w + 1U);
        const std::size_t base_rest = (scorer == ScorerKind::Edit) ? (15U * w * w + 127U * w + 1U)
                                                                   : (10U * w * w + 117U * w + 1U);
        return l * per_block + attn_res_params + base_rest + critic_out_params;
    }

    [[nodiscard]] std::string_view scorer_name() const noexcept {
        return scorer == ScorerKind::Edit ? "edit" : "plain";
    }
};

}  // namespace hydra3
