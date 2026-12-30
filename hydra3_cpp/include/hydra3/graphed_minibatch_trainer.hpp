#pragma once

#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdint>

#include "hydra3/arena.hpp"
#include "hydra3/kernels.cuh"
#include "hydra3/model.hpp"
#include "hydra3/policy_trainer.hpp"
#include "hydra3/slot_layout.hpp"
#include "hydra3/trainer_config.hpp"
#include "hydra3/trainer_workspace.hpp"

namespace hydra3 {

// Minibatch PPO and behaviour-cloning trainer with three graphed candidate buckets:
// fast (8,320), mid (8,960), and full (12,288). Each CUDA Graph captures the whole
// minibatch update: gather, forward, loss, backward, gradient norm, AdamW, and pack.
// The graphs replay across an entire epoch with no per-minibatch host
// synchronisation, and a trailing slice smaller than batch_size, or one larger than
// cand_cap, falls back to the eager path.
class GraphedMinibatchTrainer {
public:
    explicit GraphedMinibatchTrainer(
        const ModelConfig& cfg,
        int batch_size = 1024,
        int cand_cap = 12288,
        bool enable_fp8 = false
    );
    ~GraphedMinibatchTrainer();

    GraphedMinibatchTrainer(const GraphedMinibatchTrainer&) = delete;
    GraphedMinibatchTrainer& operator=(const GraphedMinibatchTrainer&) = delete;
    GraphedMinibatchTrainer(GraphedMinibatchTrainer&&) = delete;
    GraphedMinibatchTrainer& operator=(GraphedMinibatchTrainer&&) = delete;

    struct EpochStats {
        int minibatches = 0;
        std::uint64_t decisions_processed = 0U;
        std::uint64_t trainable_decisions = 0U;
        std::uint32_t nonfinite_skips = 0U;
        double policy_loss = 0.0;
        double value_loss = 0.0;
        double entropy = 0.0;
        double approx_kl = 0.0;
        double clip_fraction = 0.0;
        double clip_hi_fraction = 0.0;
        double clip_lo_fraction = 0.0;
        double ratio_min = 0.0;
        double ratio_max = 0.0;
        double elapsed_ms = 0.0;
        double dec_per_sec = 0.0;
        float last_grad_norm = 0.0f;
        double grad_norm_mean = 0.0;
        double grad_norm_max = 0.0;
        double grad_clip_frac = 0.0;
        double grad_norm_enc_mean = 0.0;
        double grad_norm_actor_mean = 0.0;
        double grad_norm_critic_mean = 0.0;
        double first_mb_kl = 0.0;
        double exact_anchor_kl = 0.0;
        double exact_anchor_kl_gt01 = 0.0;
        double exact_anchor_kl_gt05 = 0.0;
        double exact_anchor_kl_max = 0.0;
        std::uint32_t opt_step = 0U;
    };

    // Run one full epoch over total_decisions items, shuffled by the host permutation
    // perm, whose length must be at least total_decisions. When h_legal_count is
    // provided, each minibatch is routed on the host to the tightest tier graph
    // (tier0, tier1, or tier2), with no GPU synchronisation.
    EpochStats run_epoch_bf16(
        PolicyParams& params,
        PolicyOptimState& optim,
        PolicyTrainer& trainer,
        const kernels::ArchiveGatherSrc& archive,
        const std::uint32_t* h_perm,
        int total_decisions,
        const PpoConfig& ppo_cfg,
        const OptimizerConfig& opt_cfg,
        cudaStream_t stream,
        const std::uint8_t* h_legal_count = nullptr,
        bool include_tail = false
    );

    [[nodiscard]] std::size_t workspace_bytes() const noexcept {
        return ws_.bf16_arena_bytes();
    }

    [[nodiscard]] const kernels::Fp8DelayedScaleState& fp8_scales() const noexcept {
        return ws_.fp8_scales;
    }

    struct EpochSummaryBuf {
        float metrics6[slot_idx(LossMetricSlot::Count)]{};
        // [sum_norm, max_norm, clip_hits, finite_steps, enc, actor, critic]
        float grad_stats7[slot_idx(EpochGradStatSlot::Total)]{};
        float first_mb_kl2[2]{};  // [kl_sum, actor_rows]
        float exact_kl_stats4[slot_idx(ExactKlStatSlot::Count)]{};
        float last_sum_sq = 0.0f;
        std::uint32_t nonfinite = 0U;
        std::uint32_t opt_step = 0U;
        std::uint64_t actor_rows = 0U;
    };

private:
    void destroy_graphs() noexcept;
    void destroy_slot(int slot_idx) noexcept;
    void ensure_perm_capacity(std::size_t count);

    static constexpr int kTiers = 3;
    static constexpr int kArchiveSlots = 2;

    struct EpochPinnedHost {
        EpochSummaryBuf summary{};
        float opt_dyn_full[3]{};  // [lr, min_lr, grad_scale]
        std::uint32_t total_decisions = 0U;
        float anchor_kl_coef = 0.0f;
        float opt_dyn_tail[3]{};
    };

    struct ArchiveGraphSlot {
        std::array<cudaGraphExec_t, kTiers> graphs{nullptr, nullptr, nullptr};
        std::array<cudaGraphExec_t, kTiers> acc_graphs{nullptr, nullptr, nullptr};
        cudaGraphExec_t opt_graph = nullptr;
        kernels::ArchiveGatherSrc cap_arch{};
        std::uint32_t cap_warmup = 0U;
        std::uint32_t cap_total_steps = 0U;
        int cap_grad_accum = 1;
        bool cap_bc = false;
        bool cap_run_critic = false;
        bool cap_critic_only = false;
        bool cap_chord = false;
        bool cap_has_adv = false;
        float cap_lambda = 0.0F;
        float cap_clip = 0.2f;
        float cap_value_coef = 0.5f;
        float cap_entropy_coef = 0.01f;
        float cap_beta1 = 0.9f;
        float cap_beta2 = 0.999f;
        float cap_eps = 1e-8f;
        float cap_weight_decay = 1e-2f;
        float cap_max_grad_norm = 1.0f;
        bool cap_detach_critic_enc = false;
        const void* cap_optim_grad = nullptr;
        const void* cap_optim_m = nullptr;
        const void* cap_optim_v = nullptr;
        float cap_enc_lr_scale = 1.0f;
        float cap_anchor_wd = 0.0f;
        const float* cap_anchor_fp32 = nullptr;
        bool cap_selective_wd = true;
        AnchorKlMode cap_anchor_kl_mode = AnchorKlMode::Reverse;
    };

    ModelConfig cfg_;
    int batch_size_ = 1024;
    int cand_cap_ = 12288;
    std::array<int, kTiers> tier_caps_{8320, 8960, 12288};
    PolicyTrainWorkspace ws_;
    GpuArena mb_arena_;

    std::byte* d_epoch_zero_base_ = nullptr;
    std::size_t epoch_zero_bytes_ = 0U;
    std::uint32_t* d_mb_cursor_ =
        nullptr;  // 1 u32 incremented in-graph (zero inter-graph D2D copy!)
    kernels::MinibatchDst mb_dst_{};
    float* d_epoch_metrics6_ = nullptr;
    float* d_epoch_grad_stats_ = nullptr;
    float* d_epoch_first_mb_ = nullptr;
    float* d_epoch_exact_kl_ = nullptr;
    std::uint64_t* d_epoch_actor_rows_ = nullptr;
    float* d_opt_dyn_ =
        nullptr;  // Contiguous [lr, min_lr, grad_scale] + d_total_decisions_ + d_anchor_kl_coef_
    std::uint32_t* d_total_decisions_ = nullptr;
    float* d_anchor_kl_coef_ = nullptr;
    EpochSummaryBuf* d_epoch_summary_ = nullptr;
    EpochPinnedHost* h_pinned_ = nullptr;

    std::uint32_t* d_perm_ = nullptr;
    std::size_t d_perm_cap_ = 0U;

    cudaStream_t own_stream_ = nullptr;
    std::array<ArchiveGraphSlot, kArchiveSlots> graph_slots_{};
    int next_evict_slot_ = 0;
    const void* cap_params_ = nullptr;
    const void* cap_trainer_ = nullptr;
    const void* cap_perm_ = nullptr;
    bool cap_fp8_ = false;
};

}  // namespace hydra3
