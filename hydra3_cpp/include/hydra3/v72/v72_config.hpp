#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace hydra3::v72 {

// Canonical Hydra3 v7.2 architecture presets (§2.2 of HYDRA3_V72_MASTER_PLAN.md).
inline constexpr int kV72SeqLen = 39;
inline constexpr int kV72PublicWireWidth = 128;
inline constexpr int kV72PrivWireWidth = 144;
inline constexpr int kV72PublicWireFloats = kV72SeqLen * kV72PublicWireWidth;  // 4992
inline constexpr int kV72PrivWireFloats = kV72SeqLen * kV72PrivWireWidth;  // 5616
inline constexpr int kV72MaxEvents = 72;
inline constexpr int kV72EventDim = 128;
inline constexpr int kV72EventConvKernel = 5;
inline constexpr int kV72GraphEdgeTypes = 16;
inline constexpr int kV72LambdaSlots = 5;
// Canonical 21-bin kyoku point-delta HL-Gauss support (symmetric [-24k, +24k] pts,
// matching v7.1's [-1, +1] * 24000 pts and sigma = 0.075 * 24000 = 1800 pts).
inline constexpr float kV72HlGaussMin = -24000.0F;
inline constexpr float kV72HlGaussMax = 24000.0F;
inline constexpr float kV72HlGaussSigma = 1800.0F;
// MahCu stores scores in hundreds of points (kStartingScore = 250 -> 25,000 pts).
inline constexpr float kV72ScoreUnitPts = 100.0F;
inline constexpr int kV72MaxRecLoops = 4;

// Placement utility objective mode (explicitly separated per Frontier Research Brief §0.2):
//   - TenhouUma:         {+1.0, +0.5, 0.0, -uma_lambda / 6.0} (default lambda=8.5 -> -1.4167)
//   - ArenaPlackettLuce: {+1.0, +0.6, 0.0, -1.2} (exact equal-field Plackett-Luce local utility)
//   - MeanRank:          {+1.0, +1/3, -1/3, -1.0} (linear in placement rank)
enum class V72UtilityMode : std::uint8_t {
    TenhouUma = 0,
    ArenaPlackettLuce = 1,
    MeanRank = 2,
};

struct V72PayoffVec {
    float u[4] = {1.0F, 0.5F, 0.0F, -8.5F / 6.0F};
};

constexpr V72PayoffVec v72_payoff_vec(V72UtilityMode mode, float uma_lambda = 8.5F) noexcept {
    if (mode == V72UtilityMode::ArenaPlackettLuce) {
        return V72PayoffVec{{1.0F, 0.6F, 0.0F, -1.2F}};
    }
    if (mode == V72UtilityMode::MeanRank) {
        return V72PayoffVec{{1.0F, 1.0F / 3.0F, -1.0F / 3.0F, -1.0F}};
    }
    return V72PayoffVec{{1.0F, 0.5F, 0.0F, -(uma_lambda / 6.0F)}};
}

// Raw equal-field Plackett-Luce log-likelihood derivative s_h(rank) = (3/4, 5/12, -1/12, -13/12).
constexpr V72PayoffVec v72_plackett_luce_raw_scores() noexcept {
    return V72PayoffVec{{0.75F, 5.0F / 12.0F, -1.0F / 12.0F, -13.0F / 12.0F}};
}

inline V72UtilityMode v72_utility_mode_from_name(std::string_view s) {
    if (s.empty() || s == "tenhou" || s == "uma") {
        return V72UtilityMode::TenhouUma;
    }
    if (s == "arena" || s == "pl" || s == "plackett_luce" || s == "riichidev") {
        return V72UtilityMode::ArenaPlackettLuce;
    }
    if (s == "mean_rank" || s == "mr") {
        return V72UtilityMode::MeanRank;
    }
    throw std::invalid_argument(
        "unknown v7.2 utility mode '" + std::string(s) + "' (expected: tenhou|arena|mean_rank)"
    );
}

inline const char* v72_utility_mode_name(V72UtilityMode m) noexcept {
    if (m == V72UtilityMode::ArenaPlackettLuce) {
        return "arena";
    }
    if (m == V72UtilityMode::MeanRank) {
        return "mean_rank";
    }
    return "tenhou";
}

struct V72ModelConfig {
    int width = 640;
    int depth = 10;
    int heads = 10;
    int head_dim = 64;
    int swiglu_ff = 1280;  // 3 * W * 1280 SwiGLU
    int wire_width = kV72PublicWireWidth;
    int event_dim = kV72EventDim;
    int event_conv_k = kV72EventConvKernel;
    int pma_seeds = 4;
    int critic_seats = 4;  // simultaneous 4-seat [4, 4] value head
    int critic_classes = 4;
    int hl_gauss_bins = 21;
    bool enable_event_gru = true;
    bool enable_graph_bias = true;
    bool enable_smolgen = false;  // gated in Phase-0 Gate 0B (>= 0.002 val_ce)
    bool enable_attn_res = true;
    bool is_priv_qcritic = false;
    bool privq_factorization_a = false;  // Fact-A PrivQ: conceal wall/ura cols in search & eval
    bool enable_dist_q_rank4 = false;  // Per-action 4-class hero rank dist P(rank | w, a)
    // Optional recurrent-depth shared core (e.g., 14m_rec: 2 opening + 3x2 shared + 1 exit = 9).
    int rec_core_start = 0;
    int rec_core_len = 0;
    int rec_loops = 1;
    float logit_softcap = 18.0F;
    float rms_eps = 1.0e-6F;

    [[nodiscard]] constexpr int effective_depth() const noexcept {
        return (rec_core_len > 0 && rec_loops > 1) ? (depth + (rec_loops - 1) * rec_core_len)
                                                   : depth;
    }

    [[nodiscard]] constexpr int phys_layer_for_exec(int exec_l) const noexcept {
        if (rec_core_len <= 0 || rec_loops <= 1) {
            return exec_l;
        }
        if (exec_l < rec_core_start) {
            return exec_l;
        }
        const int core_span = rec_loops * rec_core_len;
        if (exec_l < rec_core_start + core_span) {
            return rec_core_start + ((exec_l - rec_core_start) % rec_core_len);
        }
        return rec_core_start + rec_core_len + (exec_l - (rec_core_start + core_span));
    }

    [[nodiscard]] constexpr int loop_pass_for_exec(int exec_l) const noexcept {
        if (rec_core_len <= 0 || rec_loops <= 1) {
            return 0;
        }
        if (exec_l < rec_core_start || exec_l >= rec_core_start + rec_loops * rec_core_len) {
            return 0;
        }
        return (exec_l - rec_core_start) / rec_core_len;
    }
};

constexpr V72ModelConfig v72_actor_54m_config() noexcept {
    return V72ModelConfig{};
}

constexpr V72ModelConfig v72_priv_qcritic_config() noexcept {
    V72ModelConfig c{};
    c.wire_width = kV72PrivWireWidth;
    c.is_priv_qcritic = true;
    return c;
}

// Minimal-viable v7.2 Actor (~13.7M params, 27.4 MB BF16, fits 2x inside 50 MB L2).
// Retains the full v7.2 feature set (Event-GRU, 16-edge Graph-Bias, Block AttnRes,
// QK-Norm, Gated SDPA, SwiGLU, Cleaned Edit Scorer, PMA-4 SimBaV2, B1/B2 heads).
constexpr V72ModelConfig v72_actor_14m_config() noexcept {
    V72ModelConfig c{};
    c.width = 384;
    c.depth = 6;
    c.heads = 6;
    c.head_dim = 64;
    c.swiglu_ff = 1024;
    c.enable_attn_res = true;
    return c;
}

// FLOP-matched 9-layer recurrent 14M candidate (2 opening + 3x2 shared + 1 exit = 9 effective,
// 1.263 core GFLOP/state vs 21m's 1.246 — matched within 1.4% at ~13.7M L2-resident params).
constexpr V72ModelConfig v72_actor_14m_rec_config() noexcept {
    V72ModelConfig c = v72_actor_14m_config();
    c.rec_core_start = 2;
    c.rec_core_len = 3;
    c.rec_loops = 2;
    return c;
}

// Scale-up ladder presets (zero kernel changes; one `--arch` flag bump from 14m):
//   18m: W=384, D=8, H=6, F=1024 (~17.5M, 35.1 MB BF16)
//   21m: W=512, D=6, H=8, F=1024 (~20.9M, 41.8 MB BF16, fits 50 MB L2)
//   27m: W=512, D=8, H=8, F=1024 (~26.7M, 53.4 MB BF16)
constexpr V72ModelConfig v72_actor_18m_config() noexcept {
    V72ModelConfig c = v72_actor_14m_config();
    c.depth = 8;
    return c;
}

constexpr V72ModelConfig v72_actor_21m_config() noexcept {
    V72ModelConfig c{};
    c.width = 512;
    c.depth = 6;
    c.heads = 8;
    c.head_dim = 64;
    c.swiglu_ff = 1024;
    c.enable_attn_res = true;
    return c;
}

constexpr V72ModelConfig v72_actor_27m_config() noexcept {
    V72ModelConfig c = v72_actor_21m_config();
    c.depth = 8;
    return c;
}

constexpr V72ModelConfig v72_fast_12m_config() noexcept {
    V72ModelConfig c{};
    c.width = 384;
    c.depth = 6;
    c.heads = 6;
    c.head_dim = 64;
    c.swiglu_ff = 1024;
    c.enable_attn_res = false;
    return c;
}

constexpr V72ModelConfig v72_make_priv_qcritic_for(const V72ModelConfig& base) noexcept {
    V72ModelConfig c = base;
    c.wire_width = kV72PrivWireWidth;
    c.is_priv_qcritic = true;
    return c;
}

// Compact PrivQCritic (~13.6M params): 3.9x faster than 50M critic in RL and Rung 1..5 search.
constexpr V72ModelConfig v72_priv_qcritic_14m_config() noexcept {
    return v72_make_priv_qcritic_for(v72_actor_14m_config());
}

inline V72ModelConfig v72_actor_config_from_name(std::string_view arch) {
    if (arch == "14m" || arch == "mvp") {
        return v72_actor_14m_config();
    }
    if (arch == "14m_rec" || arch == "14m-rec" || arch == "rec9") {
        return v72_actor_14m_rec_config();
    }
    if (arch == "18m") {
        return v72_actor_18m_config();
    }
    if (arch == "21m") {
        return v72_actor_21m_config();
    }
    if (arch == "27m") {
        return v72_actor_27m_config();
    }
    if (arch == "54m") {
        return v72_actor_54m_config();
    }
    if (arch == "fast12m") {
        return v72_fast_12m_config();
    }
    throw std::invalid_argument(
        "unknown v7.2 actor arch '" + std::string(arch) +
        "' (expected: 14m|14m_rec|mvp|18m|21m|27m|54m|fast12m)"
    );
}

inline V72ModelConfig v72_distill_config_from_name(std::string_view arch) {
    if (arch == "privq") {
        return v72_priv_qcritic_config();
    }
    if (arch == "privq14m") {
        return v72_priv_qcritic_14m_config();
    }
    return v72_actor_config_from_name(arch);
}

inline V72ModelConfig v72_privq_config_from_names(
    std::string_view critic_arch,
    std::string_view actor_arch
) {
    if (critic_arch.empty() || critic_arch == "auto") {
        if (actor_arch == "54m") {
            return v72_priv_qcritic_config();
        }
        if (actor_arch == "fast12m") {
            return v72_make_priv_qcritic_for(v72_fast_12m_config());
        }
        // Compact 13.6M PrivQCritic is the default critic for 14m/mvp/18m/21m/27m actors.
        return v72_priv_qcritic_14m_config();
    }
    if (critic_arch == "privq") {
        return v72_priv_qcritic_config();
    }
    if (critic_arch == "privq14m") {
        return v72_priv_qcritic_14m_config();
    }
    return v72_make_priv_qcritic_for(v72_actor_config_from_name(critic_arch));
}

inline V72ModelConfig v72_fast_config_from_names(
    std::string_view fast_arch,
    const V72ModelConfig& actor_cfg,
    bool same_ckpt_as_actor
) {
    if (fast_arch.empty() || fast_arch == "auto") {
        if (same_ckpt_as_actor) {
            return actor_cfg;
        }
        return v72_fast_12m_config();
    }
    return v72_actor_config_from_name(fast_arch);
}

// Exact parameter budget accounting matching build_layout() in v72_model_params.cu.
constexpr std::size_t v72_estimate_param_count(const V72ModelConfig& c) noexcept {
    const auto w = static_cast<std::size_t>(c.width);
    const auto d = static_cast<std::size_t>(c.depth);
    const auto h = static_cast<std::size_t>(c.heads);
    const auto f = static_cast<std::size_t>(c.swiglu_ff);
    const auto ed = static_cast<std::size_t>(c.event_dim);
    const auto hlb = static_cast<std::size_t>(c.hl_gauss_bins);

    // Stem linear [W, wire_width] + pos_emb [39, W] + stem_norm [W]
    std::size_t total = w * static_cast<std::size_t>(c.wire_width) + 39U * w + w;

    // Causal Depthwise-Conv1d(k=5, d=128) + GRU(d=128) + scatter proj [W, 2*128]
    if (c.enable_event_gru) {
        const std::size_t emb_p = (4U + 10U + 38U + 8U + 2U + 4U) * ed;  // kEventEmbTotalRows = 66
        const std::size_t conv_p = 2U * (static_cast<std::size_t>(c.event_conv_k) * ed + ed);
        const std::size_t gru_p = 3U * ed * ed + 3U * ed * ed + 6U * ed;
        const std::size_t proj_p = w * (2U * ed);
        total += emb_p + conv_p + gru_p + proj_p;
    }

    // Backbone blocks: qgkv [4W, W] + o_proj [W, W] + SwiGLU [3 * W * F] + norms + graph bias
    const std::size_t per_blk = (4U * w * w) + (w * w) + (3U * w * f) + (4U * w) +
        (c.enable_graph_bias ? (h * static_cast<std::size_t>(kV72GraphEdgeTypes)) : 0U);
    total += d * per_blk + w;  // + final_norm

    // AttnRes queries (2*eff_D + 1) * W + optional loop embeddings
    const auto edepth = static_cast<std::size_t>(c.effective_depth());
    if (c.enable_attn_res) {
        total += (2U * edepth + 1U) * w;
    }
    if (c.rec_core_len > 0 && c.rec_loops > 1) {
        total += static_cast<std::size_t>(c.rec_loops - 1) * w;
    }

    // Scorer Muon (5*W^2) + Critic Muon (4*W^2 + 2*W^2) + Scorer/Critic AdamW
    total += 11U * w * w + (37U + 4U + 1U + 16U + hlb) * w + 19U + hlb;
    if (c.is_priv_qcritic && c.enable_dist_q_rank4) {
        total += 4U * w + 4U;
    }

    // Public Actor B1_CD1 + B2a + B2b belief heads (rank = kV72BeliefRank = 128)
    if (!c.is_priv_qcritic) {
        total += (128U + 128U + 384U + 3U + 3U) * w + (4U * 37U) + 6U;
    }
    return total;
}

}  // namespace hydra3::v72
