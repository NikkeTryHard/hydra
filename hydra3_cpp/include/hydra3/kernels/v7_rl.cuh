#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace hydra3::kernels {

inline constexpr std::size_t kAdvScratchDoubles = 128U;

struct PpoAdvConfig {
    int games = 0;
    int num_dec = 0;
    int critic_classes = 4;
    int crn_group = 1;  // 1 = independent games, 4 = 4-game duplicate-wall CRN blocks
    float ppo_lambda = 12.0f;
    float gamma = 1.0f;  // Episodic hanchan discount (1.0 exact for Tenhou)
    float gae_lambda = 0.98f;  // GAE lambda (1.0 recovers exact Monte Carlo)
    float kl_coef = 0.0f;  // Own-BC anchor reverse-KL penalty coef
    float actor_keep_frac = 1.0f;  // Ataraxos top-k actor-only keep fraction in (0, 1]
    bool adv_norm = false;  // Normalize actor advantages to mean 0, std 1
    bool easyppo_norm = false;  // EasyPPO CRN-std noise-normalized critic weights
};

struct PpoAdvStats {
    double critic_ev = 0.0;
    double adv_mean = 0.0;
    double adv_std = 0.0;
    double mean_kl_anchor = 0.0;
    double actor_kept_frac = 1.0;
    double critic_weight_min = 1.0;
    double critic_weight_max = 1.0;
    std::uint64_t actor_total = 0U;
    std::uint64_t actor_kept = 0U;
};

// Computes chronological per-trajectory GAE advantages, optional own-BC anchor
// reverse-KL reward shaping, critic explained variance (EV), EasyPPO CRN-std
// critic sample weights, and Ataraxos top-k actor-only advantage filtering.
// `d_stats_scratch` must hold at least `kAdvScratchDoubles` doubles.
PpoAdvStats launch_prepare_ppo_advantages_and_weights(
    const PpoAdvConfig& cfg,
    const std::uint16_t* d_slot,
    const std::uint8_t* d_seat,
    const std::uint8_t* d_legal_count,
    const std::uint8_t* d_round_id,
    const std::uint8_t* d_step_flags,
    const std::int32_t* d_prev_dec,
    const std::int32_t* d_traj_head,
    const std::uint8_t* d_ranks4,
    const float* d_old_logp,
    const float* d_old_value,
    const float* d_anchor_logp,
    float* d_target,
    float* d_adv,
    float* d_actor_weight,
    float* d_critic_weight,
    float* d_traj_critic_w,
    double* d_stats_scratch,
    cudaStream_t stream
);

// Computes log pi(chosen | s) for frozen own-BC anchor KL regularization.
void launch_compute_anchor_logp(
    const float* logits_f32,
    const std::uint32_t* offsets,
    const std::uint8_t* legal_count,
    const std::uint8_t* chosen_idx,
    float* out_logp,
    int batch,
    cudaStream_t stream
);

// Accumulates exact validation BC metrics into `d_metrics7` (7 doubles):
// [ce_sum, top1_hits, ent_sum, val_loss_sum, val_brier_sum, actor_rows, total_rows].
void launch_bc_eval_metrics(
    const float* logits_f32,
    const float* value_f32,
    const std::uint32_t* offsets,
    const std::uint8_t* legal_count,
    const std::uint8_t* chosen_idx,
    const float* target,
    int batch,
    int critic_classes,
    double* d_metrics7,
    cudaStream_t stream
);

}  // namespace hydra3::kernels
