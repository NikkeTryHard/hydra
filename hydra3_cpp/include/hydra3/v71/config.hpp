#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string_view>

namespace hydra3::v71 {

inline constexpr int kWireVersionV71 = 4;
inline constexpr int kTileFaces = 34;
inline constexpr int kSeatTokens = 4;
inline constexpr int kSelfSeatToken = 34;
inline constexpr int kMatchToken = 38;
inline constexpr int kTokenCount = 39;
inline constexpr int kTokenWidth = 64;
inline constexpr int kActionWidth = 16;
inline constexpr int kActionKindCount = 13;
inline constexpr int kActionRiichiLegacy = 72;
inline constexpr int kActionRiichiDiscardFirst = 87;
inline constexpr int kActionRiichiTsumogiri = 124;
inline constexpr int kNumActionsV71 = 125;
inline constexpr int kMaxLegalCandsV71 = 40;
inline constexpr int kPmaSeeds = 4;
inline constexpr int kHlGaussBins = 21;
inline constexpr int kPrivFeatDim = 160;

enum class PrecisionMode : std::uint8_t {
    Fp32 = 0,
    Tf32 = 1,
    Bf16Sr = 2,
};

[[nodiscard]] inline constexpr const char* precision_mode_name(PrecisionMode m) noexcept {
    switch (m) {
        case PrecisionMode::Fp32:
            return "fp32";
        case PrecisionMode::Tf32:
            return "tf32";
        case PrecisionMode::Bf16Sr:
            return "bf16_sr";
    }
    return "fp32";
}

enum class OptimizerKind : std::uint8_t {
    CautiousAdamW = 0,
    MuonClipPion = 1,
};

enum class LrGroup : std::uint8_t {
    Encoder = 0,
    Scorer = 1,
    Critic = 2,
};

struct V71ModelConfig {
    int width = 512;
    int depth = 8;
    int heads = 8;
    int ff = 1408;
    int token_width = kTokenWidth;
    int num_actions = kNumActionsV71;
    int critic_classes = 4;
    int pma_seeds = kPmaSeeds;
    int hl_gauss_bins = kHlGaussBins;
    int belief_rank = 128;
    int b3_outcome_classes = 4;
    int priv_feat_dim = kPrivFeatDim;
    float logit_softcap = 18.0F;
    float rms_eps = 1.0e-6F;
    bool enable_belief_heads = true;
    bool is_priv_critic = false;

    [[nodiscard]] constexpr int head_dim() const noexcept {
        return width / heads;
    }

    [[nodiscard]] constexpr int sublayer_count() const noexcept {
        return 2 * depth;
    }

    [[nodiscard]] constexpr int attnres_queries() const noexcept {
        return 2 * depth + 1;
    }

    void validate() const {
        if (width <= 0 || depth <= 0 || heads <= 0 || ff <= 0) {
            throw std::invalid_argument("V71ModelConfig dimensions must be positive");
        }
        if ((width % heads) != 0) {
            throw std::invalid_argument("V71ModelConfig width must be divisible by heads");
        }
        if (token_width != kTokenWidth && token_width != 48) {
            throw std::invalid_argument("V71ModelConfig token_width must be 64 or 48");
        }
        if (critic_classes != 4) {
            throw std::invalid_argument("V71ModelConfig critic_classes must be 4");
        }
        if (pma_seeds <= 0 || pma_seeds > 8) {
            throw std::invalid_argument("V71ModelConfig pma_seeds must be in [1, 8]");
        }
        if (hl_gauss_bins <= 0 || hl_gauss_bins > 32) {
            throw std::invalid_argument("V71ModelConfig hl_gauss_bins must be in [1, 32]");
        }
        if (logit_softcap <= 0.0F) {
            throw std::invalid_argument("V71ModelConfig logit_softcap must be positive");
        }
        if (enable_belief_heads && belief_rank <= 0) {
            throw std::invalid_argument("V71ModelConfig belief_rank must be positive");
        }
        if (is_priv_critic && priv_feat_dim <= 0) {
            throw std::invalid_argument("V71ModelConfig priv_feat_dim must be positive");
        }
    }

    [[nodiscard]] std::size_t parameter_count() const {
        validate();
        const auto w = static_cast<std::size_t>(width);
        const auto d = static_cast<std::size_t>(depth);
        const auto f = static_cast<std::size_t>(ff);
        const auto tw = static_cast<std::size_t>(token_width);
        const auto c = static_cast<std::size_t>(critic_classes);
        const auto ps = static_cast<std::size_t>(pma_seeds);
        const auto hb = static_cast<std::size_t>(hl_gauss_bins);
        const auto r = static_cast<std::size_t>(belief_rank);
        const auto bo = static_cast<std::size_t>(b3_outcome_classes);
        const auto pd = static_cast<std::size_t>(priv_feat_dim);

        // Stem: features.weight [W, TW] + features.bias [W] + roles (39*W) + stem_norm [W]
        const std::size_t p_stem = w * tw + w + static_cast<std::size_t>(kTokenCount) * w + w;
        // Per block (Peri-LN + fused QGKV [4W, W] no bias + QK-RMSNorm [2*W] + O [W, W] no bias
        //            + FFN up [F, W] + bias [F] + FFN down [W, F] no bias + 4 RMSNorms [4*W])
        const std::size_t p_block = 4U * w * w + w * w + 2U * w + 2U * w * f + f + 4U * w;
        // Full 16-sublayer AttnRes queries: (2D + 1) * W + final RMSNorm [W]
        const std::size_t p_attnres = (2U * d + 1U) * w + w;
        const std::size_t p_enc = p_stem + d * p_block + p_attnres;

        // PMA-4 + SimBaV2 critic head (shared by actor value head and C1 privileged critic):
        //   pma_queries [ps, W] + pma_k [W, W] + pma_v [W, W] + pma_out [W, ps*W] + pma_out_b [W]
        //   + simbav2 block: w1 [W, W] + w2 [W, W] + alpha [W]
        //   + critic_out_4c [c, W] + [c] + critic_hl [hb, W] + [hb]
        const std::size_t p_pma = ps * w + 2U * w * w + ps * w * w + w;
        const std::size_t p_simba = 2U * w * w + w + (c + hb) * (w + 1U);
        const std::size_t p_critic = p_pma + p_simba;

        if (is_priv_critic) {
            // C1 Separate Privileged Critic: encoder + zero-init priv_proj [W, pd] + critic +
            // zero-init residual delta head [c, W] (no bias)
            const std::size_t p_priv = w * pd + c * w;
            return p_enc + p_critic + p_priv;
        }

        // Cleaned v7.1 Edit Scorer (deleted edit2_b, score3_b, null_seat):
        //   kind_emb [13, W] + null_tile [W] + edit0 [W, 6W]+b + edit2 [W, W] (no b)
        //   + desc_proj [W, 4W]+b + score1 [W, W]+b + score3 [W] (no b)
        const std::size_t p_scorer = static_cast<std::size_t>(kActionKindCount) * w + w +
            6U * w * w + w + w * w + 4U * w * w + w + w * w + w + w;

        std::size_t p_belief = 0U;
        if (enable_belief_heads) {
            // Separate-bilinear MEAN-reduced B1/B2a/B2b/B3:
            //   B1: tile_proj [r, W] + seat_proj [r, W] + own_bias [4]
            //   B2a: tenpai [W] + [1] (applied per opponent seat rel 1..3)
            //   B2b: wait_tile_proj [r, W] + wait_seat_proj [r, W] + wait_bias [1]
            //   B3: h_in [2W -> 256]+b + hl [hb, 256]+b + outcome [bo, 256]+b
            const std::size_t p_b1 = 2U * r * w + 4U;
            const std::size_t p_b2 = (w + 1U) + (2U * r * w + 1U);
            const std::size_t p_b3 = 2U * w * 256U + 256U + (hb + bo) * (256U + 1U);
            p_belief = p_b1 + p_b2 + p_b3;
        }
        return p_enc + p_scorer + p_critic + p_belief;
    }

    [[nodiscard]] static constexpr V71ModelConfig v71_default_24m() noexcept {
        return V71ModelConfig{};
    }

    [[nodiscard]] static constexpr V71ModelConfig v71_tiny_test(bool priv_critic = false) noexcept {
        V71ModelConfig c{};
        c.width = 64;
        c.depth = 2;
        c.heads = 4;
        c.ff = 192;
        c.belief_rank = 32;
        c.is_priv_critic = priv_critic;
        c.enable_belief_heads = !priv_critic;
        return c;
    }
};

}  // namespace hydra3::v71
