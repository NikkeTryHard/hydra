#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#include "hydra3/v72/v72_config.hpp"

namespace mahcu {
struct LaneRolloutMeta;
}  // namespace mahcu

namespace hydra3::v72 {

struct RlLeagueMergeArgs {
    const mahcu::LaneRolloutMeta* meta_pre = nullptr;
    const std::uint8_t* opp_seat_model = nullptr;  // [B, 4] model idx per seat (255 = __self__)
    const std::uint32_t* offsets = nullptr;  // [B]
    const std::uint8_t* lc = nullptr;  // [B]
    const float* actor_logp = nullptr;  // [TC] live actor log-probs
    const float* opp_logp = nullptr;  // [TC] frozen opponent model_idx log-probs
    const std::uint8_t* opp_chosen_idx = nullptr;  // [B] frozen opp executed candidate idx
    const std::int32_t* opp_actions = nullptr;  // [B] frozen opp executed engine action id
    std::int32_t* actions_io = nullptr;  // [B] executed engine action id
    std::uint8_t* chosen_idx_io = nullptr;  // [B] executed candidate idx (critic & replay)
    float* beh_logp_io = nullptr;  // [TC] actual behavior policy log-probs (V_exp & fork)
    std::uint8_t* hero_mask_out = nullptr;  // [B] written on pass_idx == 0 (1 = live actor)
    int games = 0;
    int model_idx = 0;
    int pass_idx = 0;
};

void launch_v72_rl_league_merge(const RlLeagueMergeArgs& a, cudaStream_t stream);

struct RlGradSnrDotArgs {
    const float* g_a = nullptr;  // [numel]
    const float* g_b = nullptr;  // [numel]
    double* out_dot4 = nullptr;  // [4] atomicAdd {dot(a,b), ||a||^2, ||b||^2, ||a-b||^2}
    std::size_t numel = 0U;
};

void launch_v72_grad_snr_dot4(const RlGradSnrDotArgs& a, cudaStream_t stream);

void launch_v72_extract_cur_player(
    const mahcu::LaneRolloutMeta* meta,
    std::uint8_t* cur_player_out,
    int games,
    cudaStream_t stream
);

// ADR-V72-038 VR-2: GPU Tier-0++ AIVAT-in-RL + Zero-Bias Imaginary-Deal CV (Unified 21x21 Ridge)

inline constexpr int kV72AivatChannels = 20;
inline constexpr int kV72AivatGramDoubles = 421;  // 20x20 XtX + 20 Xty + 1 count
inline constexpr int kV72Vr2RidgeDim = 21;  // 20 AIVAT + Ch 20 imag_deal raw CV
inline constexpr int kV72Vr2GramDoubles = 463;  // 21x21 XtX + 21 Xty + 1 count

struct RlAivatGramArgs {
    const std::uint8_t* actor_seat_tb = nullptr;  // [T, B] acting seat in 0..3
    const std::uint8_t* valid_tb = nullptr;  // [T, B] 1 if mp.done == 0
    const std::uint8_t* term_done_tb = nullptr;  // [T, B] 1 if hanchan terminated on step t
    const std::uint8_t* hero_mask_tb = nullptr;  // optional [T, B] 1 if live actor (league mode)
    const float* delta_ch_tb4x20 = nullptr;  // [T, B, 4, num_channels] scaled step chance deltas
    const float* adv_out_tb = nullptr;  // [T, B] GAE actor adv (includes deal_cv + w_lag^T X)
    const float* w_lag20_cur =
        nullptr;  // optional [num_channels] current lagged w (subtracted to fit target)
    double* out_gram421 = nullptr;  // [K*K + K + 1] atomicAdd {XtX, Xt(-y), sum_omega}
    int horizon = 0;
    int games = 0;
    float gamma = 1.0F;
    float gae_lambda = 0.95F;
    // Optional DR residual adjustment (fits w_lag to adv_td - w_q * a_q_ch when dr_control_variate)
    const float* q_chosen_tb = nullptr;  // optional [T, B] Q_priv(w_t, A_t)
    const float* v_exp_tb = nullptr;  // optional [T, B] V_exp(w_t)
    const std::uint8_t* cat_win_tb = nullptr;  // optional [T, B] for adaptive cstar category
    float dr_alpha_q = 0.0F;  // >0 when dr_control_variate active
    float dr_adv_clip = 5.0F;
    bool dr_use_cstar = false;
    float dr_cstar_cat[4] = {1.0F, 1.0F, 1.0F, 1.0F};
    int num_channels = kV72AivatChannels;  // 20 (legacy) or 21 (unified VR-2 with imag_deal ch20)
    const float* score_wt_tb = nullptr;  // optional [T, B] VR2-2 actor score variance omega_t
};

void launch_v72_aivat_rl_accum_gram(const RlAivatGramArgs& a, cudaStream_t stream);

// Scale-invariant FP64 Correlation-Cholesky Ridge solver for arbitrary dim <= 21:
// normalizes active cols (A_ff > 1e-12) by d_f = sqrt(A_ff), solves (R + corr_ridge*I) y = b_norm
// via Cholesky, unscales w_f = clamp(y_f / d_f, -max_abs_w, +max_abs_w). Returns ||w||_2.
float v72_solve_vr2_ridge_corr(
    const double* gram,
    int dim,
    float* w_out,
    float max_abs_w = 4.0F,
    double corr_ridge = 0.002
);

// 20-channel Correlation-Cholesky Ridge wrapper (calls v72_solve_vr2_ridge_corr).
float v72_solve_aivat_ridge_20(
    const double gram421[kV72AivatGramDoubles],
    float w_out[kV72AivatChannels],
    float max_abs_w = 4.0F
);

struct RlImagDealStampLambdaArgs {
    std::uint16_t* tok_priv_bf16 = nullptr;  // [count, 39, 144]
    const int* kd_g = nullptr;  // [count] source game lane in [0..B-1]
    const std::uint8_t* lane_lid_b = nullptr;  // [B]
    const float* lane_lambda_b = nullptr;  // [B]
    int count = 0;
};

struct RlImagDealAccumValArgs {
    const float* rank4_logits = nullptr;  // [chunk, 4, 4] relative to kd_dealer
    const std::uint8_t* kd_dealer = nullptr;  // [N_kd]
    const int* kd_g = nullptr;  // [N_kd]
    const float* lane_lambda_b = nullptr;  // optional [B]
    float* v_real_out = nullptr;  // [N_kd, 4] abs-seat V(s_real) when is_real
    float* v_imag_sum_io = nullptr;  // [N_kd, 4] additive abs-seat sum V(s_imag)
    int offset = 0;
    int chunk = 0;
    float uma_lambda = 8.5F;
    V72UtilityMode utility_mode = V72UtilityMode::TenhouUma;
    bool is_real = true;
};

struct RlImagDealScatterCvArgs {
    const int* kd_t = nullptr;  // [N_kd]
    const int* kd_g = nullptr;  // [N_kd]
    const float* v_real = nullptr;  // [N_kd, 4]
    const float* v_imag_sum = nullptr;  // [N_kd, 4]
    float* chance_cv4_tb_io = nullptr;  // [T, B, 4] additive actor-only CV
    int count = 0;
    int games = 0;
    int imag_m = 0;
    float gamma = 1.0F;  // VR2-5 discount alignment: raw_cv = gamma * (mean(V_imag) - V_real)
    float* delta_ch_tb4x21_io = nullptr;  // optional [T, B, 4, 21] writes unscaled raw_cv into ch20
    const float* w_lag21_opt = nullptr;  // optional [21] applies w_lag[20] * raw_cv when non-null
};

void launch_v72_imag_deal_stamp_lambda(const RlImagDealStampLambdaArgs& a, cudaStream_t stream);
void launch_v72_imag_deal_accum_val(const RlImagDealAccumValArgs& a, cudaStream_t stream);
void launch_v72_imag_deal_scatter_cv(const RlImagDealScatterCvArgs& a, cudaStream_t stream);

// Vectorized FP32 EMA update: ema = beta * ema + (1 - beta) * src (for decoupled eval EMA).
void launch_v72_ema_update_f32(
    std::size_t numel,
    const float* src_f32,
    float* ema_f32,
    float beta,
    cudaStream_t stream
);

struct V72ModelParams;

// Zeroes state-level PrivQCritic targets (rank4_soft_tb16 & hlgauss_mask_tb) on held-out TV
// calibration lanes ((g & 7) == 0 for B >= 8, or g == 0 for 2 <= B < 8) and/or non-hero turns
// (hero_mask_tb == 0) so neither leaks into Online TD or Critic Replay Ring gradients.
void launch_v72_mask_tv_heldout_critic_targets(
    int horizon,
    int games,
    float* rank4_soft_tb16,
    float* hlgauss_mask_tb,
    cudaStream_t stream,
    bool mask_tv_heldout = true,
    const std::uint8_t* hero_mask_tb = nullptr,
    std::uint8_t* chosen_idx_tb = nullptr
);

// Masks non-hero league turns (hero_mask_tb == 0) out of Actor auxiliary head targets (B1 CD1,
// B2 wait/danger BCE via -1.0F sentinel, and optional ValueHead rank4/hlgauss targets).
struct RlMaskNonHeroActorAuxArgs {
    const std::uint8_t* hero_mask_tb = nullptr;  // [T, B]
    float* b1_counts_tb148 = nullptr;  // optional [T, B, 148]
    float* b1_rows_tb4 = nullptr;  // optional [T, B, 4]
    float* b1_cols_tb37 = nullptr;  // optional [T, B, 37]
    float* b2_wait_tb102 = nullptr;  // optional [T, B, 102]
    float* b2_danger_tb102 = nullptr;  // optional [T, B, 102]
    float* rank4_soft_tb16 = nullptr;  // optional [T, B, 16]
    float* hlgauss_mask_tb = nullptr;  // optional [T, B]
    int horizon = 0;
    int games = 0;
};

void launch_v72_mask_nonhero_actor_aux(const RlMaskNonHeroActorAuxArgs& a, cudaStream_t stream);

// Counts active hero turns per rollout tick (`hero_cnt_t_out[t] = sum_g (hero_mask_tb[t,g] != 0)`)
// so league PG and KL normalize by max(n_hero, 1) matching B1/B2 and TPU rl_loss.py (P1-20).
void launch_v72_count_hero_per_tick(
    const std::uint8_t* hero_mask_tb,
    int horizon,
    int games,
    std::uint32_t* hero_cnt_t_out,
    cudaStream_t stream
);

// Decoupled-DR-c*: accumulates on-policy c* covariance numerator using action-independent V_state
// (u_est = -(R_t - V_state)(e_A - pi)) and denominator ||v||^2 into cstar_stats8_out[0..7],
// eliminating the +0.50 pure-noise PrivQ bias (exact c*_noise = 0.000).
struct RlDecoupledCstarArgs {
    const std::uint32_t* offsets_tb = nullptr;  // [T, B]
    const std::uint8_t* lc_tb = nullptr;  // [T, B]
    const std::uint8_t* chosen_idx_tb = nullptr;  // [T, B]
    const std::uint8_t* cat_win_tb = nullptr;  // [T, B]
    const std::uint8_t* valid_tb = nullptr;  // optional [T, B]
    const std::uint8_t* hero_mask_tb = nullptr;  // optional [T, B]
    const float* old_logp_tc = nullptr;  // [T, cap_cands]
    const float* q_priv_tc = nullptr;  // [T, cap_cands] (dr_src)
    const float* adv_tb = nullptr;  // [T, B]
    const float* v_exp_tb = nullptr;  // [T, B]
    const float* v_rk4_act_tb4 = nullptr;  // [T, B, 4] action-independent ValueHead probs
    const float* lane_lambda_b = nullptr;  // optional [B]
    float* cstar_stats8_out = nullptr;  // [8] atomicAdd {cov_num[0..3], var_den[0..3]}
    int horizon = 0;
    int games = 0;
    std::uint32_t cap_cands = 0U;
    float uma_lambda = 8.5F;
    V72UtilityMode utility_mode = V72UtilityMode::TenhouUma;
    float adv_clip = 5.0F;
    float adv_scale = 1.0F;
};

void launch_v72_accum_decoupled_cstar(const RlDecoupledCstarArgs& a, cudaStream_t stream);

// Accumulates exact hero-only playstyle counters {dec, win_ch, riichi_ch, meld_ch, meld_opp,
// riichi_opp, win_opp} over [T, B] so win_chosen and win_legal share the exact same hero_mask
// denominator (fixes win_take_ratio mismatch in league mode & critic_only gens).
struct RlHeroStyleArgs {
    const std::int8_t* desc_compact = nullptr;  // [T, cap_cands, 16]
    const std::uint32_t* offsets = nullptr;  // [T, B]
    const std::uint8_t* lc = nullptr;  // [T, B]
    const std::uint8_t* chosen_idx = nullptr;  // [T, B]
    const std::uint8_t* cat_win = nullptr;  // [T, B]
    const std::uint8_t* valid_step = nullptr;  // optional [T, B]
    const std::uint8_t* hero_mask = nullptr;  // optional [T, B]
    std::uint32_t* style_stats7_out = nullptr;  // [7] atomicAdd
    int horizon = 0;
    int games = 0;
    std::uint32_t cap_cands = 0U;
};

void launch_v72_accum_hero_style_stats(const RlHeroStyleArgs& a, cudaStream_t stream);

// Accumulates FP64 {sum_y, sum_y2, sum_p, sum_e, sum_e2, count} (e = p - y) for critic_ev/bias.
void launch_v72_critic_ev_stats(
    int n,
    const float* pred_v,
    const float* target_ret,
    const std::uint8_t* valid_opt,
    double* stats6_out,
    cudaStream_t stream,
    const std::uint8_t* hero_mask_opt = nullptr
);

// Accumulates FP64 {sum((w - ema)^2), sum(w^2)} for actor_ema_rel_diff = ||w - ema|| / ||w||.
void launch_v72_param_rel_diff2(
    std::size_t numel,
    const float* param_f32,
    const float* ema_f32,
    double* diff_norm2_out,
    cudaStream_t stream
);

struct RlSmoothGpaEq12Args;

// MRG-2 Smooth GPA Eq. 12 launcher with explicit cautious_wd gating (defined in v72_rl_ops.cu).
void launch_v72_smooth_gpa_eq12(
    const RlSmoothGpaEq12Args& a,
    bool cautious_wd,
    cudaStream_t stream
);

// Builds per-element WD eligibility mask [total_numel] for Cautious-AdamW:
// kRlAdamWdApply (1) for 2D weights & scorer.w_out, kRlAdamWdExempt (0) for *.gamma*, biases,
// attnres.q.*, rec.loop_emb.*, 1D vectors, and kRlAdamPadMask (2) for alignment gaps.
std::vector<std::uint8_t> v72_build_adam_wd_mask(const V72ModelParams& model);

// Builds [games, 4] league seat assignment table (255 = __self__, 0..n_opp-1 = frozen opp).
// When balanced_tables == true, assigns exact balanced 4x-self / 3v1 / 2v2 / 1v3 table counts
// with fraction `frac_1v3` of 1v3 tables (default 0.25 -> 25% each).
std::vector<std::uint8_t> v72_build_league_seat_table(
    int games,
    int n_opp_models,
    const std::vector<std::uint8_t>& slot_model,
    bool balanced_tables,
    float frac_1v3,
    std::uint64_t seed,
    float frac_self = -1.0F
);

// Returns the largest multiple of 256 in [0, games) such that every lane g < slice_start
// has all 4 seats == 255 (__self__) and (games - slice_start) >= 256; returns 0 if none.
int v72_league_active_slice_start(const std::vector<std::uint8_t>& h_osm, int games) noexcept;

struct RlLeagueSlicePackArgs {
    const std::int8_t* desc_compact_in = nullptr;  // [cap_cands, 16]
    const std::uint16_t* cand_feat_in = nullptr;  // optional [cap_cands, 16] (wire v7)
    const std::uint32_t* offsets_in = nullptr;  // [games]
    const std::uint8_t* lc_in = nullptr;  // [games]
    std::int8_t* opp_desc_out = nullptr;  // [opp_cap_cands, 16]
    std::uint16_t* opp_cand_feat_out = nullptr;  // optional [opp_cap_cands, 16]
    std::uint32_t* opp_offsets_out = nullptr;  // [slice_len]
    std::uint32_t* d_tc_opp_out = nullptr;  // [1]
    int slice_start = 0;
    int slice_len = 0;
    std::uint32_t opp_cap_cands = 0U;
};

void launch_v72_league_slice_pack_cands(const RlLeagueSlicePackArgs& a, cudaStream_t stream);

}  // namespace hydra3::v72
