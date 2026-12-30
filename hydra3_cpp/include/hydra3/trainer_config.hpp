#pragma once

#include <cstdint>

namespace hydra3 {

struct OptimizerConfig {
    float lr = 3e-4f;
    float beta1 = 0.9f;
    float beta2 = 0.999f;
    float eps = 1e-8f;
    float weight_decay = 1e-2f;
    float max_grad_norm = 1.0f;
    float min_lr = 0.0f;
    std::uint32_t warmup_steps = 0U;
    std::uint32_t total_steps = 0U;  // 0 => constant lr (legacy behavior)
    int grad_accum = 1;
    float enc_lr_scale = 1.0f;
    float anchor_wd = 0.0f;
    const float* d_anchor_fp32 = nullptr;
    bool selective_wd = true;
};

enum class AnchorKlMode : std::uint8_t {
    Reverse = 0U,
    Forward = 1U,
    Symmetric = 2U,
};

struct PpoConfig {
    float clip = 0.2f;
    float value_coef = 0.5f;
    float entropy_coef = 0.01f;
    bool bc_mode = false;
    bool train_value_in_bc = false;
    bool critic_only = false;  // Frozen-actor critic warmup (Three Regimes O2O, 2510.01460)
    bool chord_parabolic = false;  // CHORD parabolic 4*p*(1-p) BC weighting (2508.11408)
    float ppo_lambda = 12.0F;
    float anchor_kl_coef = 0.0F;  // Direct analytic anchor KL loss coefficient
    bool detach_critic_encoder = false;  // Stop critic backward at encoder output
    AnchorKlMode anchor_kl_mode = AnchorKlMode::Reverse;

    [[nodiscard]] bool run_critic() const noexcept {
        return critic_only || !bc_mode || (train_value_in_bc && value_coef > 0.0f);
    }
};

struct TrainStepMetrics {
    float loss = 0.0f;
    float policy_sum = 0.0f;
    float entropy_sum = 0.0f;
    float value_sum = 0.0f;
    float kl_sum = 0.0f;
    float clip_hits = 0.0f;
    float clip_hi_hits = 0.0f;
    float clip_lo_hits = 0.0f;
    float ratio_max = 0.0f;
    float ratio_min = 0.0f;
};

}  // namespace hydra3
