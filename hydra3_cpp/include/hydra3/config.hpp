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
inline constexpr std::size_t kPackedTokenBytesV7 = 816U;
inline constexpr std::size_t kPackedTokenBytesV8 = 1104U;
inline constexpr std::size_t kPackedTokenUint4sV8 = kPackedTokenBytesV8 / 16U;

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

    // Hydra-Omega v8 architectural switches (all default-off -> 100% v7 bit-identical):
    int kv_heads = 0;  // 0 -> equals `heads`; v8 Diff-V2 uses heads=24, kv_heads=12
    bool diff_attn_v2 = false;  // 2:1 GQA Diff-Attn V2 + QK-RMSNorm + token-head sigmoid(lambda)
    bool use_swiglu = false;  // Plain batch-invariant SwiGLU (3 linear matrices)
    bool smolgen = false;  // Tile-Smolgen + phase-locked B_graph[H_kv, 16]
    bool simbav2_critic = false;  // SimBaV2 hyperspherical critic MLP
    int hl_gauss_bins = 0;  // 0 -> disabled; v8 -> 31 bins terminal margin (+ 21 B3 kyoku)
    int moe_experts = 0;  // 0 -> dense; v8 Det-PhaseMoE -> 4 public-phase experts
    int moe_shared_ff = 0;  // v8 Det-PhaseMoE -> 1024
    int moe_expert_ff = 0;  // v8 Det-PhaseMoE -> 512
    int moe_start_layer = 4;  // L0..L3 dense shared; L4..L11 67/33 Det-PhaseMoE
    bool enable_m2_deltanet = false;  // 3-opponent 16x16 MIRAS-Yaad/LaCT DeltaNet (50,944 params)
    int prefix_exit_layer = 0;  // 0 -> disabled; 4 -> Stop-Grad Cascade-Adapter-L4 (608,256)
    bool enable_h9_draft = false;  // Gate G5 EAGLE-3 ponder draft head (693,376; default false)
    bool v8_heads = false;  // V8 soft-policy + B1..B4 belief + B3 CIF/kyoku heads

    [[nodiscard]] int effective_kv_heads() const noexcept {
        return (kv_heads > 0) ? kv_heads : heads;
    }

    [[nodiscard]] int head_dim() const noexcept {
        return width / effective_kv_heads();
    }

    [[nodiscard]] bool is_v8_architecture() const noexcept {
        return diff_attn_v2 || use_swiglu || smolgen || simbav2_critic || v8_heads ||
            (kv_heads > 0) || (hl_gauss_bins > 0) || (moe_experts > 0) || enable_m2_deltanet ||
            (prefix_exit_layer > 0) || enable_h9_draft;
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
        const int kv = effective_kv_heads();
        if (kv <= 0 || (width % kv) != 0) {
            throw std::invalid_argument("ModelConfig width must be divisible by kv_heads");
        }
        if (diff_attn_v2 && heads != 2 * kv) {
            throw std::invalid_argument("ModelConfig Diff-Attn V2 requires heads == 2 * kv_heads");
        }
        if (critic_classes != 1 && critic_classes != 4) {
            throw std::invalid_argument("ModelConfig critic_classes must be 1 or 4");
        }
        if (moe_experts < 0 || moe_shared_ff < 0 || moe_expert_ff < 0 || moe_start_layer < 0) {
            throw std::invalid_argument("ModelConfig MoE dimensions must be non-negative");
        }
    }

    [[nodiscard]] std::size_t parameter_count(bool include_train_only = false) const {
        const auto w = static_cast<std::size_t>(width);
        const auto f = static_cast<std::size_t>(ff);
        const auto l = static_cast<std::size_t>(depth);
        const auto h = static_cast<std::size_t>(effective_kv_heads());
        const auto c = static_cast<std::size_t>(critic_classes);
        if (!is_v8_architecture()) {
            const std::size_t per_block =
                4U * w * w + 2U * w * f + 9U * w + f + (gated_attn ? (h * w + h) : 0U);
            const std::size_t attn_res_params = attn_res ? ((l + 1U) * w) : 0U;
            const std::size_t critic_out_params = c * (w + 1U);
            const std::size_t base_rest = (scorer == ScorerKind::Edit)
                ? (15U * w * w + 127U * w + 1U)
                : (10U * w * w + 117U * w + 1U);
            return l * per_block + attn_res_params + base_rest + critic_out_params;
        }
        const std::size_t hd = w / h;
        const auto t = static_cast<std::size_t>(kTokenCount);
        const std::size_t p_stem = w * static_cast<std::size_t>(kTokenWidth) + w + 24U * w + 2U * w;
        const std::size_t p_m2 = enable_m2_deltanet ? (66U * w + 256U) : 0U;
        const std::size_t p_qkv = (diff_attn_v2 ? 4U : 3U) * w * w;
        const std::size_t p_o = w * w;
        const std::size_t p_diff_lam = diff_attn_v2 ? (w * h) : 0U;
        const std::size_t p_g1 = gated_attn ? (w * h + h) : 0U;
        const std::size_t p_qknorm = diff_attn_v2 ? (3U * h * hd) : (2U * h * hd);
        const std::size_t p_graph = 16U * h;
        const std::size_t p_smol_layer = smolgen
            ? (w * 16U + (t * 16U) * 192U + 2U * 192U + 192U * (h * 64U) + 2U * (h * 64U))
            : 0U;
        const std::size_t p_smol_shared = smolgen ? (64U * t * t) : 0U;
        const std::size_t p_res = attn_res ? ((l + 1U) * w) : 0U;
        const std::size_t ffn_mats = use_swiglu ? 3U : 2U;
        std::size_t total = p_stem + p_m2 + p_smol_shared + p_res + 2U * w;
        for (int layer = 0; layer < depth; ++layer) {
            const std::size_t p_attn =
                p_qkv + p_o + p_diff_lam + p_g1 + p_qknorm + 4U * w + p_graph + p_smol_layer;
            std::size_t p_ffn = ffn_mats * w * f;
            if (moe_experts > 0 && layer >= moe_start_layer) {
                p_ffn = ffn_mats * w *
                    (static_cast<std::size_t>(moe_shared_ff) +
                     static_cast<std::size_t>(moe_experts) *
                         static_cast<std::size_t>(moe_expert_ff));
            }
            total += p_attn + p_ffn;
        }
        const std::size_t p_scorer = (scorer == ScorerKind::Edit) ? (13U * w * w + 45U * w + 1U)
                                                                  : (8U * w * w + 35U * w + 1U);
        const std::size_t p_soft_policy = v8_heads ? (w + 1U) : 0U;
        const std::size_t c_out = c + static_cast<std::size_t>(hl_gauss_bins);
        const std::size_t p_critic = simbav2_critic
            ? ((2U * w * w + 2U * w) + (w * w + 2U * w) + c_out * (w + 1U))
            : (c * (w + 1U));
        std::size_t p_belief = 0U;
        if (v8_heads) {
            constexpr std::size_t r = 128U;
            const std::size_t p_b1 = w * r + w * r + r * 4U + (3U * 4U * w + 12U);
            const std::size_t p_b2 = w * r + w * r + 8U * (w + 1U);
            const std::size_t p_b3 = 2U * w * 256U + 256U + 256U * 33U + 33U;
            const std::size_t p_b4 = 3U * (w + 1U);
            p_belief = p_b1 + p_b2 + p_b3 + p_b4;
        }
        const std::size_t p_draft = enable_h9_draft
            ? (3U * w * 256U + 256U + 256U * 256U + 256U + 256U * 128U + 37U * 128U)
            : 0U;
        const std::size_t p_prefix =
            (prefix_exit_layer > 0) ? (w * 256U + 256U * 37U + 2U * w * 256U + 256U * 35U) : 0U;
        const std::size_t p_priv = include_train_only
            ? (136U * 256U + 256U + (2U * w + 256U) * 512U + 512U + 512U * 35U + 35U)
            : 0U;
        return total + p_scorer + p_soft_policy + p_critic + p_belief + p_draft + p_prefix + p_priv;
    }

    [[nodiscard]] static constexpr ModelConfig v8_dense_93m(
        bool include_h9 = false,
        bool include_prefix_exit = false
    ) noexcept {
        ModelConfig c{};
        c.width = 768;
        c.depth = 12;
        c.heads = 24;
        c.ff = 1536;
        c.scorer = ScorerKind::Edit;
        c.critic_classes = 4;
        c.gated_attn = true;
        c.attn_res = true;
        c.kv_heads = 12;
        c.diff_attn_v2 = true;
        c.use_swiglu = true;
        c.smolgen = true;
        c.simbav2_critic = true;
        c.hl_gauss_bins = 31;
        c.enable_m2_deltanet = true;
        c.prefix_exit_layer = include_prefix_exit ? 4 : 0;
        c.enable_h9_draft = include_h9;
        c.v8_heads = true;
        return c;
    }

    [[nodiscard]] static constexpr ModelConfig v8_leaf_38m() noexcept {
        ModelConfig c = v8_dense_93m(false, false);
        c.depth = 4;
        return c;
    }

    [[nodiscard]] static constexpr ModelConfig v8_det_phasemoe_122m(
        bool include_h9 = false,
        bool include_prefix_exit = false
    ) noexcept {
        ModelConfig c = v8_dense_93m(include_h9, include_prefix_exit);
        c.moe_experts = 4;
        c.moe_shared_ff = 1024;
        c.moe_expert_ff = 512;
        c.moe_start_layer = 4;
        return c;
    }

    [[nodiscard]] std::string_view scorer_name() const noexcept {
        return scorer == ScorerKind::Edit ? "edit" : "plain";
    }
};

}  // namespace hydra3
