#pragma once

#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>

#include "hydra3/arena.hpp"
#include "hydra3/v71/model.hpp"

namespace hydra3::v71 {

// Canonical 12-tier CUDA Graph batch-size buckets for RTX 5070 (48 SM / 12 GiB)
// and G4 rollout/league inference (zero dynamic allocation per turn).
inline constexpr std::size_t kV71RolloutGraphTierCount = 12U;
inline constexpr std::array<int, kV71RolloutGraphTierCount> kV71RolloutGraphTiers = {
    1,
    2,
    4,
    8,
    16,
    32,
    64,
    128,
    256,
    512,
    768,
    1024,
};

// Conservative per-decision candidate multiplier for bucketed graph capture.
inline constexpr int kV71GraphCandsPerDecision = 20;

// RTX 5070 Phase-6 VRAM ceiling (7.5 GiB across actor + EMA + anchor + league + priv critic + ws).
inline constexpr std::size_t kV71Rtx5070VramBudgetBytes =
    7ULL * 1024ULL * 1024ULL * 1024ULL + 512ULL * 1024ULL * 1024ULL;

[[nodiscard]] constexpr int rollout_graph_tier_for_batch(int batch) noexcept {
    if (batch <= 0) {
        return -1;
    }
    for (std::size_t i = 0U; i < kV71RolloutGraphTierCount; ++i) {
        if (batch <= kV71RolloutGraphTiers[i]) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

[[nodiscard]] constexpr int rollout_graph_bucket_batch(int tier) noexcept {
    constexpr int kCount = static_cast<int>(kV71RolloutGraphTierCount);
    if (tier < 0 || tier >= kCount) {
        return 0;
    }
    return kV71RolloutGraphTiers[static_cast<std::size_t>(tier)];
}

[[nodiscard]] constexpr int rollout_graph_bucket_cands(int tier) noexcept {
    const int b = rollout_graph_bucket_batch(tier);
    return (b > 0) ? std::max(b * kV71GraphCandsPerDecision, kMaxLegalCandsV71) : 0;
}

struct V71VramBudgetBreakdown {
    std::size_t param_sets_bytes = 0U;
    std::size_t shared_fwd_ws_bytes = 0U;
    std::size_t rollout_staging_bytes = 0U;
    std::size_t train_ws_bytes = 0U;
    std::size_t optim_state_bytes = 0U;
    std::size_t cublas_ws_bytes = 0U;

    [[nodiscard]] std::size_t total_bytes() const noexcept {
        return param_sets_bytes + shared_fwd_ws_bytes + rollout_staging_bytes + train_ws_bytes +
            optim_state_bytes + cublas_ws_bytes;
    }

    [[nodiscard]] bool within_rtx5070_budget() const noexcept {
        return total_bytes() <= kV71Rtx5070VramBudgetBytes;
    }
};

// Computes exact Phase-6 RTX 5070 Stage-2 RL VRAM footprint when aliasing one
// V71SharedForwardWorkspace across actor, EMA, BC anchor, league opponents, and
// privileged critic, and reusing one V71TrainWorkspace sequentially.
[[nodiscard]] V71VramBudgetBreakdown estimate_v71_rtx5070_rl_vram(
    const V71ModelConfig& cfg,
    int max_rollout_batch,
    int train_minibatch,
    int league_loaded_opps,
    PrecisionMode precision
);

// Single aliased forward workspace + fixed-address graph staging buffers shared
// sequentially across actor, EMA, anchor, league opponents, and priv critic.
class V71SharedForwardWorkspace {
public:
    V71SharedForwardWorkspace(
        V71ModelConfig cfg,
        int max_batch,
        int max_cands,
        PrecisionMode precision = PrecisionMode::Fp32,
        bool support_priv_critic = true,
        bool prefer_bf16_vbank_inference = false
    );

    [[nodiscard]] const V71ModelConfig& config() const noexcept {
        return cfg_;
    }

    [[nodiscard]] PrecisionMode precision() const noexcept {
        return precision_;
    }

    [[nodiscard]] int max_batch() const noexcept {
        return max_batch_;
    }

    [[nodiscard]] int max_cands() const noexcept {
        return max_cands_;
    }

    [[nodiscard]] V71ForwardWorkspace& workspace() noexcept {
        return *ws_;
    }

    [[nodiscard]] const V71ForwardWorkspace& workspace() const noexcept {
        return *ws_;
    }

    [[nodiscard]] std::size_t workspace_bytes() const noexcept {
        return ws_->f32_arena.bytes() + ws_->bf16_arena.bytes() + priv_proj_arena_.bytes();
    }

    [[nodiscard]] std::size_t staging_bytes() const noexcept {
        return stage_arena_.bytes();
    }

    [[nodiscard]] std::size_t total_bytes() const noexcept {
        return workspace_bytes() + staging_bytes();
    }

    // Prepares the aliased workspace for either actor/league or privileged-critic forward.
    void bind_for(const V71PolicyParams& params);

    // Fixed-address device staging pointers for CUDA Graph capture/replay.
    [[nodiscard]] float* stage_tokens_f32() noexcept {
        return stg_tokens_;
    }

    [[nodiscard]] std::int8_t* stage_desc_i8() noexcept {
        return stg_desc_;
    }

    [[nodiscard]] std::uint32_t* stage_offsets() noexcept {
        return stg_offsets_;
    }

    [[nodiscard]] std::uint8_t* stage_legal_count() noexcept {
        return stg_lc_;
    }

    [[nodiscard]] float* stage_priv_f32() noexcept {
        return stg_priv_;
    }

    [[nodiscard]] float* stage_logits_out() noexcept {
        return stg_logits_;
    }

    [[nodiscard]] float* stage_value_4c_out() noexcept {
        return stg_v4_;
    }

    [[nodiscard]] float* stage_value_hl_out() noexcept {
        return stg_vhl_;
    }

private:
    V71ModelConfig cfg_{};
    PrecisionMode precision_ = PrecisionMode::Fp32;
    int max_batch_ = 0;
    int max_cands_ = 0;
    bool support_priv_critic_ = true;
    std::unique_ptr<V71ForwardWorkspace> ws_;
    GpuArena priv_proj_arena_;
    float* priv_proj_buf_ = nullptr;
    GpuArena stage_arena_;
    float* stg_tokens_ = nullptr;
    std::int8_t* stg_desc_ = nullptr;
    std::uint32_t* stg_offsets_ = nullptr;
    std::uint8_t* stg_lc_ = nullptr;
    float* stg_priv_ = nullptr;
    float* stg_logits_ = nullptr;
    float* stg_v4_ = nullptr;
    float* stg_vhl_ = nullptr;
};

struct V71RolloutGraphStats {
    std::uint64_t graph_captures = 0U;
    std::uint64_t graph_replays = 0U;
    std::uint64_t eager_fallbacks = 0U;
};

// 12-tier CUDA Graph capture/replay runner over V71PolicyRunner + V71SharedForwardWorkspace.
// Captures per-(params_base, tier, has_hl_out) graphs on fixed-address staging buffers
// and transparently falls back to eager when batch > max_batch, total_cands > bucket_cands,
// or graphs are disabled.
class V71RolloutGraphRunner {
public:
    explicit V71RolloutGraphRunner(bool enable_graphs = true);
    ~V71RolloutGraphRunner();

    V71RolloutGraphRunner(const V71RolloutGraphRunner&) = delete;
    V71RolloutGraphRunner& operator=(const V71RolloutGraphRunner&) = delete;
    V71RolloutGraphRunner(V71RolloutGraphRunner&&) = delete;
    V71RolloutGraphRunner& operator=(V71RolloutGraphRunner&&) = delete;

    void forward(
        V71PolicyRunner& runner,
        const V71PolicyParams& params,
        V71SharedForwardWorkspace& shared_ws,
        const V71ForwardInputs& in,
        const V71ForwardOutputs& out,
        cudaStream_t stream = nullptr
    );

    void invalidate_all();
    void invalidate_params(const V71PolicyParams& params);

    [[nodiscard]] const V71RolloutGraphStats& stats() const noexcept {
        return stats_;
    }

    [[nodiscard]] std::size_t cached_graph_count() const noexcept {
        return cache_.size();
    }

private:
    struct CacheKey {
        std::uintptr_t params_ptr = 0U;
        std::uintptr_t params_bf16_ptr = 0U;
        std::uintptr_t cublas_ptr = 0U;
        std::uintptr_t ws_ptr = 0U;
        std::uintptr_t ws_tok_ptr = 0U;
        std::uintptr_t ws_vbank_ptr = 0U;
        int device_id = 0;
        int tier = 0;
        int cand_bucket = 0;
        std::uint32_t logit_softcap_bits = 0U;
        std::uint32_t rms_eps_bits = 0U;
        std::uint8_t flags = 0U;  // bit0: is_priv, bit1: want_hl, bit2: want_v4, bits3..5: prec

        bool operator==(const CacheKey& o) const noexcept = default;
    };

    struct CacheKeyHash {
        std::size_t operator()(const CacheKey& k) const noexcept {
            std::size_t h = k.params_ptr ^ (k.params_bf16_ptr * std::size_t{0x9E3779B97F4A7C15ULL});
            h ^= (k.cublas_ptr * std::size_t{0xBF58476D1CE4E5B9ULL});
            h ^= (k.ws_ptr * std::size_t{0x94D049BB133111EBULL});
            h ^= (k.ws_tok_ptr * std::size_t{0x517CC1B727220A95ULL});
            h ^= (k.ws_vbank_ptr * std::size_t{0x2545F4914F6CDD1DULL});
            h ^=
                (static_cast<std::size_t>(static_cast<std::uint32_t>(k.device_id)) *
                 std::size_t{0xD6E8FEB86659FD93ULL});
            h ^=
                (static_cast<std::size_t>(k.logit_softcap_bits) *
                 std::size_t{0xA0761D6478BD642FULL});
            h ^= (static_cast<std::size_t>(k.rms_eps_bits) * std::size_t{0xE7037ED1A0B428DBULL});
            h ^= (static_cast<std::size_t>(static_cast<std::uint32_t>(k.tier)) << 1U) ^
                (static_cast<std::size_t>(static_cast<std::uint32_t>(k.cand_bucket)) << 16U) ^
                (static_cast<std::size_t>(k.flags) << 8U);
            return h;
        }
    };

    struct GraphEntry {
        cudaGraphExec_t exec = nullptr;
    };

    bool enable_graphs_ = true;
    V71RolloutGraphStats stats_{};
    std::unordered_map<CacheKey, GraphEntry, CacheKeyHash> cache_;
};

}  // namespace hydra3::v71
