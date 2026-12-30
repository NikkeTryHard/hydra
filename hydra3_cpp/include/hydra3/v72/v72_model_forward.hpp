
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

#include "hydra3/v72/v72_config.hpp"
#include "hydra3/v72/v72_model_optim.hpp"
#include "hydra3/v72/v72_model_types.hpp"
#include "hydra3/v72/v72_model_workspace.hpp"

namespace hydra3::v72 {

struct V72ForwardInput {
    int batch = 0;
    int total_cands = 0;
    const __nv_bfloat16* tokens_bf16 = nullptr;  // [B, 39, wire_width]
    const __nv_bfloat16* tok_ext_bf16 = nullptr;  // optional [B, 39, 16] (wire_version >= 7)
    const __nv_bfloat16* cand_feat_bf16 =
        nullptr;  // optional [total_cands, 16] (wire_version >= 7)
    const std::int8_t* desc_i8 = nullptr;  // [total_cands, 16]
    const std::uint32_t* offsets = nullptr;  // [B]
    const std::uint8_t* legal_count = nullptr;  // [B]
    // Optional Event-GRU stream (when cfg.enable_event_gru && events != nullptr)
    const std::uint32_t* events_u32 =
        nullptr;  // [B, event_stride] (default stride = event_seq_len)
    const std::int32_t* event_lens = nullptr;  // [B]
    int event_seq_len = 0;
    int event_stride =
        0;  // 0 => event_seq_len; set kV72MaxEvents (72) for MahCu packet_v72 buffers
    // Optional CD1 conservation row/col sums (Actor only)
    const float* cd1_row_sums_4 = nullptr;  // [B, 4]
    const float* cd1_col_sums_37 = nullptr;  // [B, 37]
    // Inference-only head-skip flags (default false: zero effect on training/existing callers)
    bool skip_value_head = false;
    bool skip_belief_heads = false;
    bool skip_q_pub_head = false;  // ABC-1b: skip Q_pub_rank4 head during rollout/eval (0.0 ms)
    // Optional dedicated Decision-Regret head output D(w, a) via scorer.w_out when dist_q_rank4
    bool emit_regret_head = false;
    // Payoff vector for distributional PrivQCritic repricing (P(rank | w, a) . q_payoff.u)
    V72PayoffVec q_payoff = v72_payoff_vec(V72UtilityMode::TenhouUma, 8.5F);
    // R-01: optional per-lane lambda [B] for --multi-lambda + --dist-q-rank4 repricing
    const float* q_lane_lambda_opt = nullptr;
    V72UtilityMode q_utility_mode = V72UtilityMode::TenhouUma;
};

struct V72ForwardOutput {
    const __nv_bfloat16* encoded_bf16 = nullptr;  // [B, 39, W] detached post-final-RMSNorm
    const float* action_logits = nullptr;  // [total_cands] (softcapped policy or linear/repriced Q)
    const float* q_rank4_logits = nullptr;  // [total_cands, 4] (when enable_dist_q_rank4)
    const float* q_rank4_opp_logits = nullptr;  // [total_cands, 12] (when enable_qboost_4seat)
    const float* action_q4_rel = nullptr;  // [total_cands, 4] (when enable_qboost_4seat)
    const float* regret_logits = nullptr;  // [total_cands] (when dist_q_rank4 && emit_regret_head)
    const float* rank4_logits = nullptr;  // [B, 4, 4]
    const float* hlgauss_logits = nullptr;  // [B, 21]
    const float* b1_probs = nullptr;  // [B, 4, 37] (Actor only, if cd1 sums given)
    const float* b1_logits = nullptr;  // [B, 4, 37]
    const float* b2_wait_logits = nullptr;  // [B, 3, 34]
    const float* b2_danger_logits = nullptr;  // [B, 3, 34]
    const float* cand_target_logits = nullptr;  // optional [total_cands, 4] (M4c)
    const float* actor_q_pub_rank4_logits = nullptr;  // optional [total_cands, 4] (ABC-1b)
    const float* read_opp_logits = nullptr;  // optional [B, 3, 8]
    const float* read_tile_logits = nullptr;  // optional [B, 34, 3]
};

struct V72LossTargets {
    // Policy distillation / external policy gradient (Stage-2A All-Actions QPriv + DAPO)
    const float* teacher_logits = nullptr;  // [total_cands]
    const float* external_d_logits_f32 = nullptr;  // [total_cands]
    // Privileged Q-critic candidate regression & distributional 4-rank soft-CE targets
    const float* q_targets = nullptr;  // [total_cands]
    const float* q_mask = nullptr;  // [total_cands] (nullable)
    const float* q_rank4_soft_targets = nullptr;  // [total_cands, 4]
    const float* q_rank4_mask = nullptr;  // [total_cands] (nullable; falls back to q_mask)
    // VR-1C: optional 3-opponent relative-seat (rel=1..3) 4-rank soft-CE targets [total_cands, 12]
    const float* q_rank4_opp_soft_targets = nullptr;  // [total_cands, 12]
    const float* q_rank4_opp_mask = nullptr;  // [total_cands] (chosen-only; nullable)
    // Optional external dL/dQ_u (fork pair-contrast) and dL/dD_regret (G1-DR)
    const float* q_pair_grad_in = nullptr;  // [total_cands]
    const float* regret_grad_in = nullptr;  // [total_cands]
    // 4-seat simultaneous rank targets: hard (0..3, 255=ignore) OR soft [B, 4, 4] probs
    const std::uint8_t* rank4_targets = nullptr;  // [B, 4]
    const float* rank4_soft_targets = nullptr;  // optional [B, 4, 4] (takes precedence if non-null)
    // HL-Gauss 21-bin kyoku point delta target (symmetric [-24000, +24000] pts)
    const float* hlgauss_targets = nullptr;  // [B]
    const float* hlgauss_mask = nullptr;  // optional [B] (1.0=supervise, 0.0=ignore)
    // Belief B1_CD1 true hidden-tile counts [B, 4, 37] and B2 wait/danger [B, 3, 34]
    const float* b1_target_counts = nullptr;  // [B, 4, 37]
    const float* b2_wait_targets = nullptr;
    const float* b2_danger_targets = nullptr;
    // Optional M4c CandTarget [total_cands, 4], ABC-1b Q_pub [total_cands, 4], & ReadingTarget
    const float* cand_target_targets = nullptr;  // [total_cands, 4]
    const float* cand_target_mask = nullptr;  // optional [total_cands]
    const float* d_actor_q_pub_rank4_logits = nullptr;  // optional [total_cands, 4] (ABC-1b)
    const __nv_bfloat16* hlgauss_soft_blend_bf16 = nullptr;  // optional [B, hl_bins] (ABC-2)
    float hlgauss_soft_blend_beta = 0.0F;  // ABC-2: 0 => exact standard HL-Gauss path
    const float* read_opp_targets = nullptr;  // [B, 3, 8]
    const float* read_tile_targets = nullptr;  // [B, 34, 3]
    // Scalar loss weights & hyperparameters (grouped after pointers for minimal padding)
    float distill_temp = 1.5F;
    float distill_weight = 1.0F;
    float q_weight = 0.0F;
    float q_rank4_weight = 0.0F;
    float q_huber_delta = 0.0F;  // >0 => Huber(delta) on primary q_mse (Tier-A VRPO)
    float rank4_weight = 0.5F;
    float hlgauss_weight = 0.25F;
    float b1_weight = 0.2F;
    float b2_wait_weight = 0.1F;
    float b2_danger_weight = 0.1F;
    float b2_pos_weight = 1.0F;  // positive-class BCE weight on sparse B2 targets
    float cand_target_weight = 0.0F;  // M4c CandTarget aux weight
    float read_target_weight = 0.0F;  // ReadingTarget aux weight
    bool cand_target_stop_grad = false;  // true => stop-grad into EditScorer sc_mid_act
    // VR-1D: fix softmax Jacobian vanishing on scalar q_mse / q_pair_grad_in
    bool fix_qmse_jacobian = false;
    // R-01: optional per-lane lambda [B] override for --multi-lambda + --dist-q-rank4
    const float* q_lane_lambda_opt = nullptr;
    V72UtilityMode q_utility_mode = V72UtilityMode::TenhouUma;
};

struct V72StepMetrics {
    float distill_kl_loss = 0.0F;
    float q_mse_loss = 0.0F;
    float rank4_ce_loss = 0.0F;
    float hlgauss_loss = 0.0F;
    float b1_kl_loss = 0.0F;
    float b2_wait_loss = 0.0F;
    float b2_danger_loss = 0.0F;
    float grad_norm = 0.0F;
    bool nonfinite_skipped = false;
};

void v72_model_forward(
    const V72ModelParams& params,
    V72ModelWorkspace& ws,
    const V72ForwardInput& in,
    V72ForwardOutput& out,
    bool train_mode,
    cudaStream_t stream
);

void v72_model_backward_and_loss(
    V72ModelParams& params,
    V72ModelWorkspace& ws,
    const V72ForwardInput& in,
    const V72LossTargets& tgt,
    float* d_loss_slots7,  // [7] device FP32 accumulators (caller zeroes)
    cudaStream_t stream
);

void v72_model_optimizer_step(
    V72ModelParams& params,
    V72OptState& opt,
    V72ModelWorkspace& ws,
    const V72OptConfig& ocfg,
    cudaStream_t stream
);

// Option S3-C: exact 6x suit-symmetry parameter projection across the 4 Region-B suit tensors
// (stem.pos_emb[0..26], stem.w[:, 45..47], event_gru.emb_table[14..40], b_graph).
void v72_project_s3_equiv(V72ModelParams& params, cudaStream_t stream);

// Option S3-C projection applied directly to an auxiliary flat FP32 parameter buffer
// (e.g., Smooth GPA z or recovered primal x) sharing `ref_params.cfg` layout.
void v72_project_s3_equiv_flat(
    const V72ModelParams& ref_params,
    float* flat_f32,
    cudaStream_t stream
);

}  // namespace hydra3::v72
