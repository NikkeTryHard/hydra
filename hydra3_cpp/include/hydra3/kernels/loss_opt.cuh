#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

#include "hydra3/slot_layout.hpp"

namespace hydra3::kernels {

// Ragged rollout sampling, archive append, evaluation partitioning, PPO/BC loss,
// minibatch gather, and zero-sync AdamW optimizer kernels.

inline constexpr std::size_t kPackedTokenBytes = 816U;

void launch_reset_turn_stage(
    std::uint32_t* d_turn_dec,
    std::uint32_t* d_turn_act,
    std::uint32_t* d_turn_active,
    std::uint8_t* turn_legal_count,
    int games,
    cudaStream_t stream
);

void launch_ragged_sample_or_argmax_f32(
    const float* logits_f32,
    const float* values_f32,
    const std::int8_t* desc_i8,
    const std::uint32_t* offsets,
    const std::uint8_t* legal_count,
    const std::int32_t* turn_dec_map,
    std::int32_t* out_ext_actions,
    std::uint8_t* out_chosen_idx,
    float* out_old_logp,
    float* out_old_value,
    const std::uint64_t* d_rng_seed,
    std::uint32_t* d_step_counter,
    bool greedy,
    int games,
    cudaStream_t stream,
    int critic_classes = 1,
    float ppo_lambda = 12.0F
);

struct TurnStageViews {
    const std::uint16_t* tokens = nullptr;
    const std::int8_t* desc_i8 = nullptr;
    const std::uint32_t* offsets = nullptr;
    const std::uint8_t* legal_count = nullptr;
    const std::uint16_t* slot = nullptr;
    const std::uint8_t* seat = nullptr;
    const std::uint8_t* round_id = nullptr;
    const std::uint8_t* step_flags = nullptr;
    const std::uint8_t* max_readout = nullptr;
    const std::uint8_t* chosen_idx = nullptr;
    const float* old_logp = nullptr;
    const float* old_value = nullptr;
    const std::uint32_t* d_dec_count = nullptr;
    const std::uint32_t* d_act_count = nullptr;
};

struct EpisodeAppendViews {
    std::uint16_t* tokens = nullptr;
    std::uint8_t* tokens_packed = nullptr;
    std::int8_t* desc_i8 = nullptr;
    std::uint32_t* offsets = nullptr;
    std::uint8_t* legal_count = nullptr;
    std::uint16_t* slot = nullptr;
    std::uint8_t* seat = nullptr;
    std::uint8_t* round_id = nullptr;
    std::uint8_t* step_flags = nullptr;
    std::uint8_t* max_readout = nullptr;
    std::uint8_t* chosen_idx = nullptr;
    float* old_logp = nullptr;
    float* old_value = nullptr;
    std::uint32_t* d_dec_cursor = nullptr;
    std::uint32_t* d_act_cursor = nullptr;
    std::uint32_t* d_scratch_bases = nullptr;
    std::uint32_t cap_dec = 0U;
    std::uint32_t cap_act = 0U;
    std::int32_t* prev_dec = nullptr;
    std::int32_t* d_traj_head = nullptr;
    std::uint16_t slot_offset = 0U;

    [[nodiscard]] const void* token_base() const noexcept {
        return (tokens_packed != nullptr) ? static_cast<const void*>(tokens_packed)
                                          : static_cast<const void*>(tokens);
    }
};

void launch_append_turn_to_archive(
    const TurnStageViews& src,
    const EpisodeAppendViews& dst,
    int max_games,
    int max_turn_acts,
    cudaStream_t stream
);

void launch_eval_partition_turn(
    const std::uint16_t* turn_slot,
    const std::uint8_t* turn_seat,
    const std::uint8_t* turn_legal,
    const std::uint32_t* d_turn_dec,
    std::int32_t* cand_dec_ids,
    std::uint32_t* cand_offsets,
    std::uint8_t* cand_legal,
    std::uint32_t* d_cand_counts,
    std::int32_t* ref_dec_ids,
    std::uint32_t* ref_offsets,
    std::uint8_t* ref_legal,
    std::uint32_t* d_ref_counts,
    int max_games,
    cudaStream_t stream
);

void launch_eval_gather_subset(
    const std::uint16_t* turn_tokens,
    const std::int8_t* turn_desc_i8,
    const std::uint32_t* turn_offsets,
    const std::int32_t* sub_dec_ids,
    const std::uint32_t* sub_offsets,
    const std::uint8_t* sub_legal,
    std::uint16_t* sub_tokens,
    std::int8_t* sub_desc_i8,
    int sub_n,
    cudaStream_t stream
);

inline constexpr std::size_t kEvalSideStatsCount = slot_idx(EvalSideStatSlot::Count);

void launch_eval_partition_turn_bypass_forced(
    const std::uint16_t* turn_slot,
    const std::uint8_t* turn_seat,
    const std::uint8_t* turn_legal,
    const std::uint32_t* turn_offsets,
    const std::int8_t* turn_desc_i8,
    const std::uint32_t* d_turn_dec,
    std::int32_t* cand_dec_ids,
    std::uint32_t* cand_offsets,
    std::uint8_t* cand_legal,
    std::uint32_t* d_cand_counts,
    std::int32_t* ref_dec_ids,
    std::uint32_t* ref_offsets,
    std::uint8_t* ref_legal,
    std::uint32_t* d_ref_counts,
    std::int32_t* out_ext_actions,
    std::uint32_t bypass_flags,
    int max_games,
    cudaStream_t stream,
    std::uint32_t* d_cand_stats = nullptr,
    std::uint32_t* d_ref_stats = nullptr
);

void launch_eval_gather_subset_device(
    const std::uint16_t* turn_tokens,
    const std::int8_t* turn_desc_i8,
    const std::uint32_t* turn_offsets,
    const std::int32_t* sub_dec_ids,
    std::uint32_t* sub_offsets,
    std::uint8_t* sub_legal,
    const std::uint32_t* d_sub_count,
    std::uint16_t* sub_tokens,
    std::int8_t* sub_desc_i8,
    int b_buck,
    int max_acts,
    cudaStream_t stream
);

void launch_eval_argmax_scatter_device(
    const float* sub_logits,
    const std::int8_t* sub_desc_i8,
    const std::int32_t* sub_dec_ids,
    const std::uint32_t* sub_offsets,
    const std::uint8_t* sub_legal,
    const std::uint16_t* turn_slot,
    const std::uint32_t* d_sub_count,
    std::int32_t* out_ext_actions,
    int b_buck,
    cudaStream_t stream,
    std::uint32_t* d_side_stats = nullptr,
    const std::uint8_t* turn_seat = nullptr,
    std::uint32_t* d_other_stats = nullptr
);

void launch_eval_argmax_scatter(
    const float* sub_logits,
    const std::int8_t* sub_desc_i8,
    const std::int32_t* sub_dec_ids,
    const std::uint32_t* sub_offsets,
    const std::uint8_t* sub_legal,
    const std::uint16_t* turn_slot,
    std::int32_t* out_ext_actions,
    int sub_n,
    cudaStream_t stream
);

void launch_ppo_or_bc_loss_bwd(
    const float* logits_f32,
    const float* value_f32,
    const std::uint32_t* offsets,
    const std::uint8_t* legal_count,
    const std::uint8_t* chosen_idx,
    const float* target,
    const float* old_logp,
    const float* old_value,
    float* d_logits_f32,
    float* d_value_f32,
    float* d_metrics6,
    std::uint32_t* d_actor_rows,
    int batch,
    int total_cand_rows,
    bool bc_mode,
    float ppo_clip,
    float value_coef,
    float entropy_coef,
    cudaStream_t stream,
    int critic_classes = 1,
    float ppo_lambda = 12.0F,
    const float* precomputed_adv = nullptr,
    const float* actor_weight = nullptr,
    const float* critic_weight = nullptr,
    bool chord_parabolic = false,
    bool critic_only = false,
    const __half* anchor_cand_logp = nullptr,
    float anchor_kl_coef = 0.0f,
    float* d_exact_kl_sum = nullptr,
    const float* d_anchor_kl_coef = nullptr,
    std::uint32_t anchor_kl_mode = 0U
);

struct ArchiveGatherSrc {
    const std::uint16_t* tokens = nullptr;
    const std::uint8_t* tokens_packed = nullptr;
    const std::int8_t* desc_i8 = nullptr;
    const std::uint32_t* offsets = nullptr;
    const std::uint8_t* legal_count = nullptr;
    const std::uint8_t* chosen_idx = nullptr;
    const float* target = nullptr;
    const float* old_logp = nullptr;
    const float* old_value = nullptr;
    const float* adv = nullptr;
    const float* actor_weight = nullptr;
    const float* critic_weight = nullptr;
    const __half* anchor_cand_logp = nullptr;

    [[nodiscard]] const void* token_base() const noexcept {
        return (tokens_packed != nullptr) ? static_cast<const void*>(tokens_packed)
                                          : static_cast<const void*>(tokens);
    }
};

struct MinibatchDst {
    std::uint16_t* tokens = nullptr;
    std::int8_t* desc_i8 = nullptr;
    std::uint32_t* offsets = nullptr;
    std::uint8_t* legal_count = nullptr;
    std::uint8_t* chosen_idx = nullptr;
    float* target = nullptr;
    float* old_logp = nullptr;
    float* old_value = nullptr;
    std::uint32_t* d_total_cands = nullptr;
    float* adv = nullptr;
    float* actor_weight = nullptr;
    float* critic_weight = nullptr;
    __half* anchor_cand_logp = nullptr;
};

void launch_gather_minibatch_bf16(
    const ArchiveGatherSrc& src,
    const std::uint32_t* mb_indices,
    const MinibatchDst& dst,
    int batch,
    int cand_cap,
    cudaStream_t stream,
    const std::uint32_t* d_mb_cursor = nullptr,
    const std::uint32_t* d_total_decisions = nullptr
);

void launch_fill_terminal_targets_f32(
    const std::uint16_t* d_slot,
    const std::uint8_t* d_seat,
    const std::uint8_t* d_ranks4,
    float* d_target,
    int num_dec,
    cudaStream_t stream
);

void launch_accum_epoch_metrics(
    const float* d_mb_metrics6,
    const std::uint32_t* d_mb_actor_rows,
    float* d_epoch_metrics6,
    std::uint64_t* d_epoch_actor_rows,
    cudaStream_t stream,
    std::uint32_t* d_mb_cursor = nullptr,
    float* d_first_mb_kl2 = nullptr,
    const float* d_mb_exact_kl = nullptr,
    float* d_epoch_exact_kl = nullptr
);

void launch_gradnorm_and_adamw_vec4(
    float* fp32_master,
    float* adam_m,
    float* adam_v,
    const float* grad_fp32,
    __nv_bfloat16* bf16_compute,
    std::size_t padded_numel,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float max_grad_norm,
    float* d_sum_sq,
    std::uint32_t* d_step_nonfinite,
    std::uint32_t* d_epoch_nonfinite,
    std::uint32_t* d_step_t,
    cudaStream_t stream,
    float min_lr = 0.0f,
    std::uint32_t warmup_steps = 0U,
    std::uint32_t total_steps = 0U,
    std::size_t start_elem = 0U,
    float grad_scale = 1.0f,
    const float* d_opt_dyn = nullptr,
    float* d_epoch_grad_stats = nullptr,
    float* d_sum_sq_parts = nullptr,
    std::size_t actor_elem = 0U,
    std::size_t critic_elem = 0U,
    float enc_lr_scale = 1.0f,
    float anchor_wd = 0.0f,
    const float* d_anchor_fp32 = nullptr,
    const std::uint32_t* d_wd_mask = nullptr
);

}  // namespace hydra3::kernels
