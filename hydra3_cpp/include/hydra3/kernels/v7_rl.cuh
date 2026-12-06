#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

#include "hydra3/slot_layout.hpp"

namespace hydra3::kernels {

inline constexpr std::size_t kAdvScratchDoubles = 128U;
inline constexpr std::size_t kBcRichMetricsCount = slot_idx(BcRichMetricSlot::Count);

struct PpoAdvConfig {
    int games = 0;
    int sp_games = 0;  // 0 = single-regime global normalization; (0, games) = split SP vs league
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
    double mean_kl_anchor_abs = 0.0;
    double actor_kept_frac = 1.0;
    double critic_weight_min = 1.0;
    double critic_weight_max = 1.0;
    std::uint64_t actor_total = 0U;
    std::uint64_t actor_kept = 0U;
    bool has_regime_stats = false;
    double sp_adv_mean = 0.0;
    double sp_adv_std = 0.0;
    double lg_adv_mean = 0.0;
    double lg_adv_std = 0.0;
    double sp_critic_bias = 0.0;
    double lg_critic_bias = 0.0;
};

struct PpoRolloutDiagConfig {
    int total_games = 0;
    int sp_games = 0;
    int num_dec = 0;
    int critic_classes = 4;
    float ppo_lambda = 12.0f;
};

struct PpoRolloutDiagViews {
    const std::int8_t* desc_i8 = nullptr;
    const std::uint32_t* offsets = nullptr;
    const std::uint8_t* legal_count = nullptr;
    const std::uint8_t* chosen_idx = nullptr;
    const std::uint16_t* slot = nullptr;
    const std::uint8_t* seat = nullptr;
    const float* old_value = nullptr;
    const float* old_logp = nullptr;
    const float* anchor_logp = nullptr;
    const float* adv = nullptr;
    const std::int32_t* scores4 = nullptr;
    const std::uint8_t* ranks4 = nullptr;
    double* scratch_doubles = nullptr;  // must hold >= 90 doubles (fits in kAdvScratchDoubles)
    const std::uint8_t* step_flags = nullptr;
    double* h_pinned_scratch = nullptr;  // optional pinned host mirror (>= 90 doubles)
    const std::uint8_t* round_id = nullptr;
    const float* actor_weight = nullptr;
};

struct PpoRolloutDiagStats {
    std::uint64_t total_dec = 0U;
    std::uint64_t actor_dec = 0U;
    double mean_legal_actions = 0.0;
    double sp_dec_per_game = 0.0;

    // Mahjong behavioral action mix on actor decisions (lc > 1) and conditional take rates.
    double act_tedashi_rate = 0.0;
    double act_tsumogiri_rate = 0.0;
    double act_riichi_rate = 0.0;
    double act_chi_rate = 0.0;
    double act_pon_rate = 0.0;
    double act_kan_rate = 0.0;
    double act_ron_rate = 0.0;
    double act_tsumo_rate = 0.0;
    double act_pass_rate = 0.0;
    double call_take_rate = 0.0;
    double riichi_take_rate = 0.0;
    double kan_take_rate = 0.0;
    std::uint64_t call_opps = 0U;
    std::uint64_t riichi_opps = 0U;
    std::uint64_t kan_opps = 0U;

    // Advantage & anchor-KL drift diagnostics.
    double adv_abs_mean = 0.0;
    double adv_max_abs = 0.0;
    double adv_min = 0.0;
    double adv_max = 0.0;
    double adv_skew = 0.0;
    double adv_frac_pos = 0.0;
    double anchor_kl_abs_mean = 0.0;
    double anchor_kl_max_abs = 0.0;
    double anchor_kl_clip_frac = 0.0;
    double anchor_kl_pos_frac = 0.0;

    // Critic calibration & self-play outcome spread.
    double pred_u_mean = 0.0;
    double pred_u_std = 0.0;
    double real_u_mean = 0.0;
    double real_u_std = 0.0;
    double critic_bias = 0.0;
    double critic_mse = 0.0;
    double sp_score_std = 0.0;
    double sp_bust_rate = 0.0;
    double sp_fourth_rate = 0.0;
    double sp_draw_rate = 0.0;
    double mean_rounds_per_game = 0.0;
    double sp_first_score_mean = 0.0;
    double sp_fourth_score_mean = 0.0;

    // Per-action policy entropy & own-BC anchor KL split (discard / call / riichi).
    double disc_entropy = 0.0;
    double call_entropy = 0.0;
    double riichi_entropy = 0.0;
    double disc_anchor_kl = 0.0;
    double call_anchor_kl = 0.0;
    double riichi_anchor_kl = 0.0;
    double disc_anchor_kl_abs = 0.0;
    double call_anchor_kl_abs = 0.0;
    double riichi_anchor_kl_abs = 0.0;

    // Self-play combat rates (per seat-round) & behavior under opponent riichi.
    double sp_win_rate = 0.0;
    double sp_tsumo_rate = 0.0;
    double sp_houjuu_rate = 0.0;
    double sp_riichi_rate = 0.0;
    std::uint64_t opp_riichi_dec = 0U;
    double opp_riichi_call_take_rate = 0.0;
    double opp_riichi_riichi_take_rate = 0.0;
    double opp_riichi_tedashi_frac = 0.0;
    double opp_riichi_anchor_kl_abs = 0.0;

    // Per-phase critic calibration (East 0..3, South 4..6, South4+ >=7) & kept adv health.
    double critic_ev_east = 0.0;
    double critic_ev_south = 0.0;
    double critic_ev_s4 = 0.0;
    double critic_bias_east = 0.0;
    double critic_bias_south = 0.0;
    double critic_bias_s4 = 0.0;
    double adv_kept_mean = 0.0;
    double adv_kept_std = 0.0;
};

// Collects full behavioral action mix, advantage/anchor-KL distribution, critic
// calibration, and self-play point spread statistics across the rollout archive.
PpoRolloutDiagStats launch_collect_ppo_rollout_diag(
    const PpoRolloutDiagConfig& cfg,
    const PpoRolloutDiagViews& views,
    cudaStream_t stream
);

struct RegimeAdvPtrs {
    const std::uint16_t* d_slot = nullptr;
    const std::uint8_t* d_seat = nullptr;
    const std::uint8_t* d_legal_count = nullptr;
    const std::uint8_t* d_ranks4 = nullptr;
    const float* d_old_value = nullptr;
    float* d_adv = nullptr;
    double* d_stats_out = nullptr;
};

void launch_collect_regime_adv_stats(
    const PpoAdvConfig& cfg,
    const RegimeAdvPtrs& ptrs,
    cudaStream_t stream
);
void populate_regime_adv_stats(const double* h_regime10, PpoAdvStats& stats) noexcept;
void launch_apply_regime_adv_norm(
    const RegimeAdvPtrs& ptrs,
    const PpoAdvConfig& cfg,
    const PpoAdvStats& stats,
    const double* h_regime10,
    cudaStream_t stream
);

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
    cudaStream_t stream,
    double* h_pinned_scratch = nullptr
);

// Computes log pi(chosen | s) for frozen own-BC anchor KL regularization.
// When `scatter_idx` is non-null, writes result for row `b` to `out_logp[scatter_idx[b]]`.
void launch_compute_anchor_logp(
    const float* logits_f32,
    const std::uint32_t* offsets,
    const std::uint8_t* legal_count,
    const std::uint8_t* chosen_idx,
    float* out_logp,
    int batch,
    cudaStream_t stream,
    const std::uint32_t* scatter_idx = nullptr,
    const std::uint32_t* dst_arch_offsets = nullptr,
    __half* out_cand_logp = nullptr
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

// Accumulates fixed-slice rich per-action BC validation metrics into `d_metrics29`:
//   [0..4]   overall:  ce, top1, top3, entropy, actor_rows
//   [5..8]   discard:  ce, top1, top3, discard_rows
//   [9..14]  call:     ce, top1, tp, fp, fn, call_rows
//   [15..20] riichi:   ce, top1, tp, fp, fn, riichi_rows
//   [21..28] value:    loss, brier, top1, p0_sum, p1_sum, p2_sum, p3_sum, total_rows
void launch_bc_eval_metrics_rich(
    const float* logits_f32,
    const float* value_f32,
    const std::int8_t* desc_i8,
    const std::uint32_t* offsets,
    const std::uint8_t* legal_count,
    const std::uint8_t* chosen_idx,
    const float* target,
    int batch,
    int critic_classes,
    double* d_metrics29,
    cudaStream_t stream
);

}  // namespace hydra3::kernels
