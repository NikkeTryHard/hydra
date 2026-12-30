#pragma once

#include "v72_rl_ops_detail.cuh"

namespace hydra3::v72 {
using namespace rl_ops_detail;

__global__ void v72_logsoftmax_sample_kernel(RlSampleV72Config cfg, RlSampleV72Views v);
__global__ void v72_rl_reg_loss_bwd_kernel(RlRegV72Config cfg, RlRegV72Views v);
__global__ void v72_compute_v_exp_kernel(int batch, RlExpectedValViews v);
__global__ void v72_compute_v_state_from_rk4_kernel(
    int batch,
    const float* __restrict__ v_rk4_act_b4,
    const float* __restrict__ lane_lambda_opt,
    V72UtilityMode utility_mode,
    float default_lambda,
    float* __restrict__ v_exp_out
);
__global__ void v72_compute_boot_v_exp4_kernel(RlBootVExpArgs a);
__global__ void v72_gae_expected_sarsa_kernel(RlGaeV72Config cfg, RlGaeV72Views v);
__global__ void v72_scatter_chosen_q_targets_kernel(int batch, RlScatterChosenQViews v);
__global__ void v72_extract_boot_rank4_probs_kernel(
    int games,
    const float* rank4_logits_rel,
    const std::uint8_t* cur_player_b,
    float* boot_rank4_abs_out
);
__global__ void v72_extract_act_rank4_probs_kernel(
    int games,
    const float* rank4_logits_rel,
    float* act_rank4_out
);
__global__ void v72_rl_cautious_adamw_anchor_kernel(RlAdamWAnchorConfig cfg, RlAdamWAnchorViews vw);
__global__ void v72_stage2b_revkl_bwd_kernel(RlStage2BRevKlConfig cfg, RlStage2BRevKlViews v);
__global__ void v72_sparse_contrast_bwd_kernel(RlSparseContrastConfig cfg, RlSparseContrastViews v);
__global__ void v72_gae_4seat_semimdp_kernel(RlSeatGaeV72Config cfg, RlSeatGaeV72Views v);
__global__ void v72_opp_cv_unit_trace_kernel(RlSeatGaeV72Config cfg, RlSeatGaeV72Views v);
__global__ void v72_public_entropy_stats_kernel(int games, RlPublicCritStatsViews v);
__global__ void v72_fork_select_wave_kernel(RlForkSelectWaveArgs a);
__global__ void v72_fork_sample_alt_kernel(RlForkSampleAltArgs a);
__global__ void v72_fork_step_accum_kernel(RlForkStepAccumArgs a);
__global__ void v72_fork_finalize_returns_kernel(RlForkFinalizeArgs a);
__global__ void v72_fork_scatter_critic_pair_kernel(RlForkScatterCriticArgs a);
__global__ void v72_regret_gauge_grad_kernel(RlRegretGaugeArgs a);
__global__ void v72_fork_scatter_regret_pair_kernel(RlForkRegretPairArgs a);
__global__ void v72_fork_extract_regret_kernel(RlForkExtractRegretArgs a);
__global__ void v72_blend_f32_kernel(RlBlendF32Args a);
__global__ void v72_tv_capture_step_kernel(RlTvCaptureArgs a, RlTvV73CaptureExt ext);
__global__ void v72_tv_commit_completed_kernel(RlTvCommitArgs a, RlTvV73CommitExt ext);
__global__ void v72_tv_gather_minibatch_kernel(RlTvGatherArgs a, RlTvV73GatherExt ext);
__global__ void v72_tv_finalize_save_top_kernel(RlTvBatchedConfig cfg, RlTvBatchedViews v);
__global__ void v72_tv_plan_batched_kernel(RlTvBatchedConfig cfg, RlTvBatchedViews v);
__global__ void v72_tv_exec_commit_uint4_kernel(RlTvBatchedConfig cfg, RlTvBatchedViews v);
__global__ void v72_tv_exec_save_uint4_kernel(RlTvBatchedConfig cfg, RlTvBatchedViews v);
__global__ void v72_grad_snr_dot4_kernel(RlGradSnrDotArgs a);
__global__ void v72_rl_extract_cur_player_kernel(
    const mahcu::LaneRolloutMeta* meta,
    std::uint8_t* cur_player_out,
    int games
);
__global__ void v72_aivat_rl_accum_gram_kernel(RlAivatGramArgs a);
__global__ void v72_imag_deal_stamp_lambda_kernel(RlImagDealStampLambdaArgs a);
__global__ void v72_imag_deal_accum_val_kernel(RlImagDealAccumValArgs a);
__global__ void v72_imag_deal_scatter_cv_kernel(RlImagDealScatterCvArgs a);
__global__ void v72_ema_update_f32_kernel(
    Sz numel,
    const float* src_f32,
    float* ema_f32,
    float beta
);
__global__ void v72_mask_tv_heldout_critic_targets_kernel(
    int horizon,
    int games,
    float* rank4_soft_tb16,
    float* hlgauss_mask_tb,
    bool do_tv_heldout,
    const std::uint8_t* hero_mask_tb,
    std::uint8_t* chosen_idx_tb
);
__global__ void v72_mask_nonhero_actor_aux_kernel(RlMaskNonHeroActorAuxArgs a);
__global__ void v72_count_hero_per_tick_kernel(CountHeroPerTickArgs a);
__global__ void v72_accum_decoupled_cstar_kernel(RlDecoupledCstarArgs a);
__global__ void v72_league_slice_pack_cands_kernel(RlLeagueSlicePackArgs a);
__global__ void v72_extract_q_rank4_probs_bf16_kernel(RlExtractQRank4ProbsArgs a);
__global__ void v72_q_pub_rank4_distill_bwd_kernel(RlQPubRank4DistillBwdArgs a);
__global__ void v72_extract_priv_vh_probs_bf16_kernel(RlExtractPrivVhProbsArgs a);
__global__ void v72_blend_actor_vh_rank4_kernel(RlBlendActorVhRank4Args a);
__global__ void v72_accum_hero_style_stats_kernel(RlHeroStyleArgs a);
__global__ void v72_critic_ev_stats_kernel(
    int n,
    const float* pred_v,
    const float* target_ret,
    const std::uint8_t* valid_opt,
    const std::uint8_t* hero_mask_opt,
    double* stats6_out
);
__global__ void v72_param_rel_diff2_kernel(
    Sz numel,
    const float* param_f32,
    const float* ema_f32,
    double* diff_norm2_out
);
__global__ void v72_smooth_gpa_eq12_kernel(RlSmoothGpaEq12KernelArgs ka);
__global__ void v72_recover_gpa_primal_x_kernel(RlRecoverGpaPrimalXArgs a);
__global__ void v72_cap_l2_norm_f32_kernel(RlCapL2NormArgs a);

}  // namespace hydra3::v72
