#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "hydra3/v72/v72_config.hpp"

namespace mahcu {
struct LaneRolloutMeta;
}  // namespace mahcu

namespace hydra3::v72 {

// -----------------------------------------------------------------------------
// Stage-2A GPU RL Kernel Configs & Views (Zero-Spill, <= 10 Params via Structs)
// -----------------------------------------------------------------------------

struct RlSampleV72Config {
    int batch = 0;
    float inv_temp = 1.0F;  // 0.0F => greedy argmax
    std::uint64_t rng_step = 0ULL;
    std::uint64_t rng_seed = 0ULL;
    std::uint32_t rng_stream_id = 0U;
};

struct RlSampleV72Views {
    const float* logits = nullptr;  // [TC]
    const std::int8_t* desc_i8 = nullptr;  // [TC, 16]
    const std::uint32_t* offsets = nullptr;  // [B]
    const std::uint8_t* legal_count = nullptr;  // [B]
    float* logp_out = nullptr;  // [TC] exact log pi(a) for all legal actions (nullable)
    std::uint8_t* chosen_idx_out = nullptr;  // [B] chosen index in [0..lc-1] (nullable)
    std::int32_t* action_id_out = nullptr;  // [B] MahCu fused action ID (nullable)
    std::uint8_t* cat_win_out = nullptr;  // [B] bits[0..1]=cat(0..3), bit[7]=win_legal (nullable)
    std::uint32_t* style_stats_out =
        nullptr;  // optional [6] {dec, win_ch, riichi_ch, meld_ch, meld_opp, riichi_opp}
};

// Dual-Anchor Reverse KL (EMA + BC) + ADR-026 Win-Masked 4-Category Fixed Entropy
// + exact ep0_init_kl telemetry. Adds directly into `d_logits_io`!
struct RlRegV72Config {
    int batch = 0;
    float kl_ema_beta = 0.04F;
    float kl_bc_beta = 0.015F;
    float kl_old_beta = 0.0F;  // explicit VRPO/MMD KL(pi_theta || pi_old) trust-region gradient
    float kl_unif_beta = 0.0F;  // explicit VRPO KL(pi_theta || Uniform) penalty (non-win states)
    float ent_alpha0 = 4.0e-4F;  // discard
    float ent_alpha1 = 4.0e-4F;  // riichi choice
    float ent_alpha2 = 6.0e-4F;  // meld call
    float ent_alpha3 = 2.0e-4F;  // other / forced
    float loss_scale = 1.0F;  // 1 / total_decisions
};

struct RlRegV72Views {
    const std::uint32_t* offsets = nullptr;  // [B]
    const std::uint8_t* legal_count = nullptr;  // [B]
    const std::uint8_t* cat_win = nullptr;  // [B]
    const float* logits = nullptr;  // [TC] current actor logits
    const float* old_logp = nullptr;  // [TC] behavior log pi_old(a)
    const float* ema_logp = nullptr;  // [TC] frozen EMA anchor log pi_ema(a) (nullable)
    const float* bc_logp = nullptr;  // [TC] frozen BC/Distill anchor log pi_bc(a) (nullable)
    float* d_logits_io = nullptr;  // [TC] additive output dL/dlogits
    float* metrics_out6 = nullptr;  // [6] atomicAdd {kl_ema, kl_bc, ent, kl_old, n_non_lc1, sum_w}
    const std::uint8_t* hero_mask = nullptr;  // optional [B] skip non-hero seats in league mode
};

// Stage-2 RL Cautious-AdamW with Anchor Weight Decay (NO Muon in RL per §2.4 Caution #4)
struct RlAdamWAnchorConfig {
    std::size_t numel = 0U;
    float lr = 3.0e-5F;
    float beta1 = 0.9F;
    float beta2 = 0.95F;
    float eps = 1.0e-8F;
    float anchor_wd = 0.01F;  // pulls w toward w_anchor (or 0 if w_anchor == nullptr)
    float max_grad_norm = 0.5F;
    float bc1_inv = 1.0F;
    float bc2_inv = 1.0F;
    bool cautious_mask = true;
};

struct RlAdamWAnchorViews {
    float* param_f32 = nullptr;
    __nv_bfloat16* param_bf16 = nullptr;  // nullable
    const float* anchor_f32 = nullptr;  // nullable (falls back to decoupled WD toward 0)
    float* m_f32 = nullptr;
    float* v_f32 = nullptr;
    const float* grad_f32 = nullptr;
    const float* d_grad_norm_sq = nullptr;  // [4] from v8_component_gradnorm3 (nullable)
    const std::uint32_t* d_nonfinite = nullptr;  // [1] skip step if != 0 (nullable)
};

// Semi-MDP GAE + Expected-SARSA(lambda) across [T, B] rollout buffer
struct RlGaeV72Config {
    int horizon = 0;  // T steps
    int games = 0;  // B parallel games
    float gamma = 0.995F;
    float gae_lambda = 0.95F;
};

struct RlGaeV72Views {
    const float* rewards_tb = nullptr;  // [T, B] immediate reward at step t
    const std::uint8_t* dones_tb = nullptr;  // [T, B] 1 if kyoku/match ended after step t
    const float* v_exp_tb = nullptr;  // [T, B] V_exp(w_t) = sum_a pi_old(a) Q_priv_ema(w_t, a)
    const float* v_bootstrap_b = nullptr;  // [B] V_exp(w_T) at horizon end
    float* adv_out_tb = nullptr;  // [T, B] A_td = G_gae - V_exp
    float* ret_out_tb = nullptr;  // [T, B] G_gae return target for PrivQCritic
};

struct RlExpectedValViews {
    const std::uint32_t* offsets = nullptr;  // [B]
    const std::uint8_t* legal_count = nullptr;  // [B]
    const float* old_logp = nullptr;  // [TC]
    const float* q_priv = nullptr;  // [TC]
    float* v_exp_out = nullptr;  // [B]
    const std::uint8_t* chosen_idx = nullptr;  // optional [B] for Q-boosting
    float* q_chosen_out = nullptr;  // optional [B] Q_priv(w_t, A_t)
    // Optional VR-1C 4-seat Q-Boosting outputs (all nullable for 100% backwards compat)
    const float* q_priv4_rel = nullptr;  // optional [TC, 4] repriced Q for rel=0..3
    float* v_exp4_rel_out = nullptr;  // optional [B, 4] expected Q for rel=0..3
    float* q_chosen4_rel_out = nullptr;  // optional [B, 4] chosen Q for rel=0..3
};

struct RlBootVExpArgs {
    const std::uint32_t* offsets = nullptr;  // [B]
    const std::uint8_t* legal_count = nullptr;  // [B]
    const std::uint8_t* cur_player = nullptr;  // [B]
    const float* beh_logp = nullptr;  // [TC]
    const float* q_priv = nullptr;  // [TC] acting-seat repriced Q
    const float* q_priv4_rel =
        nullptr;  // optional [TC, 4] all-4-seat repriced Q (when qboost_4seat)
    const float* boot_rank4_abs = nullptr;  // [B, 4, 4] fallback V_state placement probs
    const float* lane_lambda = nullptr;  // optional [B] per-lane uma_lambda
    float* boot_v_exp_abs_out = nullptr;  // [B, 4] unified truncation bootstrap values (abs seat)
    int games = 0;
    float uma_lambda = 8.5F;
    V72UtilityMode utility_mode = V72UtilityMode::TenhouUma;
};

struct RlScatterChosenQViews {
    const std::uint32_t* offsets = nullptr;  // [B]
    const std::uint8_t* legal_count = nullptr;  // [B]
    const std::uint8_t* chosen_idx = nullptr;  // [B]
    const float* ret_b = nullptr;  // [B] G_gae target
    float* q_targets_out = nullptr;  // [TC] (caller zeroes or overwrites chosen)
    float* q_mask_out = nullptr;  // [TC] 1.0 on chosen, 0.0 elsewhere
    const float* rank4_soft_tb = nullptr;  // optional [B, 4, 4] actor-relative placement targets
    float* q_rank4_tgt_out = nullptr;  // optional [TC, 4] per-action 4-rank targets
    float* q_rank4_mask_out = nullptr;  // optional [TC] 1.0 on chosen, 0.0 elsewhere
    float* q_rank4_opp_tgt_out = nullptr;  // optional [TC, 12] VR-1C opp seats (rel=1..3) x 4
    float* q_rank4_opp_mask_out = nullptr;  // optional [TC] 1.0 on chosen only (never fork alts)
};

// Exact 4-Seat Semi-MDP GAE + Post-Horizon Truncation Bootstrap + Terminal/Bootstrapped
// Soft 4-Seat Placement Targets + True End-of-Kyoku HL-Gauss Point-Delta Backfill
// + Fan & Farina (arXiv:2605.19235) Q-Boosting + Arena Plackett-Luce Utility Mode.
struct RlSeatGaeV72Config {
    int horizon = 0;
    int games = 0;
    float gamma = 0.995F;
    float gae_lambda = 0.95F;
    float uma_lambda = 8.5F;
    V72UtilityMode utility_mode = V72UtilityMode::TenhouUma;
    bool use_q_boost = false;
    bool qboost_4seat = false;  // VR-1C: cancel opponent action-sampling variance on all 4 seats
};

struct RlSeatGaeV72Views {
    const std::uint8_t* actor_seat_tb = nullptr;  // [T, B] acting seat in 0..3
    const std::uint8_t* valid_tb = nullptr;  // [T, B] 1 if mp.done == 0
    const float* rewards4_tb = nullptr;  // [T, B, 4] per-seat score shaping or terminal uma
    const float* ds4_pts_tb = nullptr;  // [T, B, 4] per-seat raw point delta (scores * 100)
    const std::uint8_t* term_done_tb = nullptr;  // [T, B] 1 iff match terminated on step t
    const std::uint8_t* kyoku_done_tb = nullptr;  // [T, B] 1 iff kyoku ended on step t
    const std::uint8_t* term_rank4_abs_tb = nullptr;  // [T, B, 4] abs-seat terminal rank 0..3
    const float* v_exp_tb = nullptr;  // [T, B] acting seat's V_exp(w_t)
    const float* boot_rank4_abs_b = nullptr;  // [B, 4, 4] abs-seat post-T placement probs
    const float* lane_lambda_b = nullptr;  // optional [B] per-lane uma_lambda
    float* adv_out_tb = nullptr;  // [T, B]
    float* ret_out_tb = nullptr;  // [T, B]
    float* rank4_soft_out_tb = nullptr;  // [T, B, 4, 4] actor-relative placement probs
    float* hlgauss_pts_out_tb = nullptr;  // [T, B] actor's end-of-kyoku point delta
    float* hlgauss_mask_out_tb = nullptr;  // [T, B] 1.0 if kyoku completed, else 0.0
    const float* q_chosen_tb = nullptr;  // optional [T, B] Q_priv(w_t, A_t) for Q-boosting
    const float* v_rk4_act_tb = nullptr;  // optional [T, B, 4] acting-seat (rel=0) rank4 probs
    const float* boot_v_exp_abs_b = nullptr;  // optional [B, 4] VR-1C unified Q_scorer bootstrap
    const float* v_exp4_rel_tb = nullptr;  // optional [T, B, 4] VR-1C 4-seat expected Q
    const float* q_chosen4_rel_tb = nullptr;  // optional [T, B, 4] VR-1C 4-seat chosen Q
};

// Doubly-Robust 1-Alternative Sparse Counterfactual Contrast Correction (Frontier Theorem F2).
// Adds -scale * pi_k * (1_{k=b} - pi_b) * ((G_b - G_a) - (C_b - C_a)) / (fork_prob * q_b)
// directly into `d_logits_io` so E[critic_grad + correction] == exact dense softmax gradient!
struct RlSparseContrastConfig {
    int num_forks = 0;
    int src_offset = 0;
    float inv_fork_prob = 1.0F;
    float grad_scale = 1.0F;
    float clip_residual = 10.0F;  // <= 0 disables clipping (exact unbiased mode)
    int cur_t0 = -1;  // >= 0 => filter fork_src_t == cur_t0 (or cur_t1 when pair2 active)
    int cur_t1 = -1;
    int games = 0;
};

struct RlSparseContrastViews {
    const std::uint32_t* offsets = nullptr;  // [B] (or [2B] when pair2)
    const std::uint8_t* legal_count = nullptr;  // [B] (or [2B] when pair2)
    const float* logits = nullptr;  // [TC]
    const std::uint8_t* fork_valid = nullptr;  // [F]
    const std::uint8_t* fork_alt_idx = nullptr;  // [F]
    const float* fork_alt_qprob = nullptr;  // [F]
    const float* fork_g_a = nullptr;  // [F] measured factual return
    const float* fork_g_b = nullptr;  // [F] measured counterfactual return
    const float* fork_c_a = nullptr;  // [F] critic predicted factual Q
    const float* fork_c_b = nullptr;  // [F] critic predicted alt Q
    float* d_logits_io = nullptr;  // [TC] additive output
    const int* fork_src_lane = nullptr;  // optional [F] randomized source lane in [0..B-1]
    const int* fork_src_t = nullptr;  // optional [F] source rollout timestep
};

// Stage-2B Strictly Public-Information Criticality Selector (Policy Entropy from old_logp)
// + Information-Respecting Privileged Reverse-KL Update:
//   d KL(p_cur || p_w) / dz_i = p_cur_i * ((log p_cur_i - l_w_i) - E_{p_cur}[log p_cur - l_w])
// whose exact unconstrained optimum over unbiased worlds w ~ P(w | o_t) is belief-pooled p_*.
struct RlPublicCritStatsViews {
    const std::uint32_t* offsets = nullptr;  // [B]
    const std::uint8_t* legal_count = nullptr;  // [B]
    const std::uint8_t* hero_mask = nullptr;  // optional [B]
    const float* old_logp = nullptr;  // [TC] strictly public behavior log-probs
    float* crit_out = nullptr;  // [B] public policy entropy H(pi_old(. | o_t))
    float* stats3_out = nullptr;  // [3] {sum_h, sum_h_sq, valid_cnt}
};

struct RlStage2BRevKlConfig {
    int games = 0;
    float z_cut = 1.645F;
    float inv_tau = 6.6667F;
    float weight_scale = 0.0F;
    int fallback_stride = 20;
};

struct RlStage2BRevKlViews {
    const std::uint32_t* offsets = nullptr;  // [B]
    const std::uint8_t* legal_count = nullptr;  // [B]
    const std::uint8_t* hero_mask = nullptr;  // optional [B]
    const float* logits = nullptr;  // [TC] current actor logits
    const float* old_logp = nullptr;  // [TC] behavior log pi_old
    const float* q_priv = nullptr;  // [TC] PrivQ EMA in realized world w
    const float* crit = nullptr;  // [B] strictly public criticality score
    const float* stats3 = nullptr;  // [3] batch criticality mean/var
    float* d_logits_io = nullptr;  // [TC] additive reverse-KL gradient
    std::uint32_t* sd_count_out = nullptr;  // optional [1]
};

void launch_v72_logsoftmax_sample(
    const RlSampleV72Config& cfg,
    const RlSampleV72Views& v,
    cudaStream_t stream
);

void launch_v72_rl_reg_loss_bwd(
    const RlRegV72Config& cfg,
    const RlRegV72Views& v,
    cudaStream_t stream
);

void launch_v72_rl_cautious_adamw_anchor(
    const RlAdamWAnchorConfig& cfg,
    const RlAdamWAnchorViews& v,
    cudaStream_t stream
);

void launch_v72_compute_v_exp(int batch, const RlExpectedValViews& v, cudaStream_t stream);

void launch_v72_compute_boot_v_exp4(const RlBootVExpArgs& a, cudaStream_t stream);

void launch_v72_gae_expected_sarsa(
    const RlGaeV72Config& cfg,
    const RlGaeV72Views& v,
    cudaStream_t stream
);

void launch_v72_scatter_chosen_q_targets(
    int batch,
    const RlScatterChosenQViews& v,
    cudaStream_t stream
);

void launch_v72_extract_boot_rank4_probs(
    int games,
    const float* rank4_logits_rel,  // [B, 4, 4] relative to cur_player
    const std::uint8_t* cur_player_b,  // [B] acting seat at post-T state
    float* boot_rank4_abs_out,  // [B, 4, 4] absolute seat 0..3 placement probs
    cudaStream_t stream
);

void launch_v72_extract_act_rank4_probs(
    int games,
    const float* rank4_logits_rel,  // [B, 4, 4] relative to cur_player
    float* act_rank4_out,  // [B, 4] acting seat (rel=0) placement probs
    cudaStream_t stream
);

void launch_v72_gae_4seat_semimdp(
    const RlSeatGaeV72Config& cfg,
    const RlSeatGaeV72Views& v,
    cudaStream_t stream
);

void launch_v72_public_entropy_stats(
    int games,
    const RlPublicCritStatsViews& v,
    cudaStream_t stream
);

void launch_v72_stage2b_revkl_bwd(
    const RlStage2BRevKlConfig& cfg,
    const RlStage2BRevKlViews& v,
    cudaStream_t stream
);

void launch_v72_sparse_contrast_bwd(
    const RlSparseContrastConfig& cfg,
    const RlSparseContrastViews& v,
    cudaStream_t stream
);

// Shared Counterfactual 1-Alternative Fork Kernels (1-GPU & Multi-GPU DDP Parity, STACK: 0)
struct RlForkSelectWaveArgs {
    const mahcu::LaneRolloutMeta* meta_pre = nullptr;  // [B]
    const std::uint8_t* lc = nullptr;  // [B]
    const std::uint8_t* cat_win = nullptr;  // [B]
    float* scratch_keys_b = nullptr;  // [B] scratch priority keys
    int* fork_src_lane = nullptr;  // [F] selected lane indices in [0..B-1] (or -1)
    int* fork_src_t = nullptr;  // [F] recorded timestep cur_t
    std::uint8_t* fork_is_unif = nullptr;  // [F] 1 = uniform calibration, 0 = strategic
    int games = 0;
    int cur_t = 0;
    int slot_base = 0;
    int n_unif = 0;
    int n_strat = 0;
    std::uint64_t rng_seed = 0ULL;
    std::uint64_t rng_step = 0ULL;
    std::uint32_t rng_stream_id = 0U;
    float* out_q_rk4_opp_soft = nullptr;  // optional [B_tv, 12] VR-1C one-hot opp final ranks
};

struct RlForkSampleAltArgs {
    const std::uint8_t* actor_seat_tb = nullptr;  // [T, B] acting seat (or [B] if fork_src_t==null)
    const std::uint8_t* valid_tb = nullptr;  // [T, B] 1 if mp.done==0 (nullable if meta_pre used)
    const mahcu::LaneRolloutMeta* meta_pre = nullptr;  // optional [B] legacy single-step fallback
    const std::int8_t* desc_compact = nullptr;  // [T, cap_cands, 16]
    const std::uint32_t* offsets = nullptr;  // [T, B]
    const std::uint8_t* lc = nullptr;  // [T, B]
    const std::uint8_t* chosen_idx = nullptr;  // [T, B]
    const float* old_logp = nullptr;  // [T, cap_cands]
    const float* q_priv = nullptr;  // [T, cap_cands]
    const int* fork_src_lane = nullptr;  // optional [F] selected lane in [0..B-1]
    const int* fork_src_t = nullptr;  // optional [F] selected timestep in [0..T-1]
    std::uint8_t* fork_valid = nullptr;  // [F]
    std::uint8_t* fork_alt_idx = nullptr;  // [F]
    float* fork_alt_qprob = nullptr;  // [F]
    std::uint8_t* fork_root_seat = nullptr;  // [F]
    float* fork_c_a = nullptr;  // [F]
    float* fork_c_b = nullptr;  // [F]
    std::int32_t* fork_actions_2f = nullptr;  // [2F]
    std::uint8_t* fork_done_2f = nullptr;  // [2F]
    float* fork_acc_r_2f = nullptr;  // [2F]
    std::uint8_t* fork_steps_2f = nullptr;  // [2F]
    int src_offset = 0;
    int num_forks = 0;
    int games = 0;
    std::uint32_t cap_cands = 0U;
    std::uint64_t rng_seed = 0ULL;
    std::uint64_t rng_step = 0ULL;
    std::uint32_t rng_stream_id = 0U;
    float* out_q_rk4_opp_soft = nullptr;  // optional [B_tv, 12] VR-1C one-hot opp final ranks
};

struct RlForkStepAccumArgs {
    const mahcu::LaneRolloutMeta* pre = nullptr;  // [2F]
    const mahcu::LaneRolloutMeta* post = nullptr;  // [2F]
    const std::uint8_t* root_seat_f = nullptr;  // [F]
    std::uint8_t* done_2f = nullptr;  // [2F]
    float* acc_r_2f = nullptr;  // [2F]
    std::uint8_t* steps_2f = nullptr;  // [2F]
    float* term_rk4_2f = nullptr;  // [2F, 4]
    int num_forks = 0;
    float gamma_pow = 1.0F;
    float uma_lambda = 8.5F;
    V72UtilityMode utility_mode = V72UtilityMode::TenhouUma;
    float score_shaping_weight = 1.0F;
};

struct RlForkFinalizeArgs {
    const std::uint8_t* root_seat_f = nullptr;  // [F]
    const std::uint8_t* done_2f = nullptr;  // [2F]
    const float* acc_r_2f = nullptr;  // [2F]
    const std::uint8_t* steps_2f = nullptr;  // [2F]
    const float* term_rk4_2f = nullptr;  // [2F, 4]
    const float* boot_rk4_abs_2f = nullptr;  // [2F, 4, 4]
    float* g_a_out = nullptr;  // [F]
    float* g_b_out = nullptr;  // [F]
    float* rk4_a_out = nullptr;  // [F, 4]
    float* rk4_b_out = nullptr;  // [F, 4]
    int num_forks = 0;
    float gamma = 1.0F;
    float uma_lambda = 8.5F;
    V72UtilityMode utility_mode = V72UtilityMode::TenhouUma;
};

struct RlForkScatterCriticArgs {
    const std::uint32_t* offsets = nullptr;  // [B] (or [2B] when pair2)
    const std::uint8_t* lc = nullptr;  // [B] (or [2B] when pair2)
    const std::uint8_t* chosen_idx = nullptr;  // [B] (or [2B] when pair2)
    const std::uint8_t* fork_valid = nullptr;  // [F]
    const std::uint8_t* fork_alt_idx = nullptr;  // [F]
    const float* fork_g_a = nullptr;  // [F]
    const float* fork_g_b = nullptr;  // [F]
    const float* fork_rk4_b = nullptr;  // [F, 4]
    const float* q_pred = nullptr;  // [TC]
    float* q_tgt_io = nullptr;  // [TC]
    float* q_mask_io = nullptr;  // [TC]
    float* q_rk4_tgt_io = nullptr;  // optional [TC, 4]
    float* q_rk4_mask_io = nullptr;  // optional [TC]
    float* q_pair_grad_io = nullptr;  // optional [TC]
    const int* fork_src_lane = nullptr;  // optional [F] randomized source lane in [0..B-1]
    const int* fork_src_t = nullptr;  // optional [F] source rollout timestep
    int src_offset = 0;
    int num_forks = 0;
    int cur_t0 = -1;
    int cur_t1 = -1;
    int games = 0;
    float pair_weight = 0.0F;
};

void launch_v72_fork_select_wave(const RlForkSelectWaveArgs& a, cudaStream_t stream);
void launch_v72_fork_sample_alt(const RlForkSampleAltArgs& a, cudaStream_t stream);
void launch_v72_fork_step_accum(const RlForkStepAccumArgs& a, cudaStream_t stream);
void launch_v72_fork_finalize_returns(const RlForkFinalizeArgs& a, cudaStream_t stream);
void launch_v72_fork_scatter_critic_pair(const RlForkScatterCriticArgs& a, cudaStream_t stream);

// -----------------------------------------------------------------------------
// Frontier G1-DR: Dedicated Decision-Regret Critic Head (`--regret-head`)
// -----------------------------------------------------------------------------

struct RlRegretGaugeArgs {
    const std::uint32_t* offsets = nullptr;  // [B]
    const std::uint8_t* lc = nullptr;  // [B]
    const float* old_logp = nullptr;  // [TC]
    const float* regret_pred = nullptr;  // [TC]
    float* regret_grad_out = nullptr;  // [TC] overwritten with gauge gradient (or 0)
    int batch = 0;
    float gauge_weight = 0.05F;
};

struct RlForkRegretPairArgs {
    const std::uint32_t* offsets = nullptr;  // [B] (or [2B] when pair2)
    const std::uint8_t* lc = nullptr;  // [B] (or [2B] when pair2)
    const std::uint8_t* chosen_idx = nullptr;  // [B] (or [2B] when pair2)
    const std::uint8_t* fork_valid = nullptr;  // [F]
    const std::uint8_t* fork_alt_idx = nullptr;  // [F]
    const float* fork_g_a = nullptr;  // [F]
    const float* fork_g_b = nullptr;  // [F]
    const float* regret_pred = nullptr;  // [TC]
    float* regret_grad_io = nullptr;  // [TC] additive Huber/MSE pair gradient
    float* metrics2_io = nullptr;  // optional [2] atomicAdd {sum_pair_mse, valid_cnt}
    const int* fork_src_lane = nullptr;  // [F]
    const int* fork_src_t = nullptr;  // [F]
    int num_forks = 0;
    int cur_t0 = -1;
    int cur_t1 = -1;
    int games = 0;
    float regret_weight = 1.0F;
    float huber_delta = 1.0F;
};

struct RlForkExtractRegretArgs {
    const std::uint32_t* offsets = nullptr;  // [T, B]
    const std::uint8_t* lc = nullptr;  // [T, B]
    const std::uint8_t* chosen_idx = nullptr;  // [T, B]
    const float* regret_priv = nullptr;  // [T, cap_cands]
    const int* fork_src_lane = nullptr;  // [F]
    const int* fork_src_t = nullptr;  // [F]
    const std::uint8_t* fork_valid = nullptr;  // [F]
    const std::uint8_t* fork_alt_idx = nullptr;  // [F]
    float* fork_d_a_out = nullptr;  // [F]
    float* fork_d_b_out = nullptr;  // [F]
    int num_forks = 0;
    int games = 0;
    std::uint32_t cap_cands = 0U;
};

struct RlBlendF32Args {
    const float* a = nullptr;
    const float* b = nullptr;
    float* out = nullptr;
    int n = 0;
    float weight_b = 0.0F;
};

void launch_v72_regret_gauge_grad(const RlRegretGaugeArgs& a, cudaStream_t stream);
void launch_v72_fork_scatter_regret_pair(const RlForkRegretPairArgs& a, cudaStream_t stream);
void launch_v72_fork_extract_regret(const RlForkExtractRegretArgs& a, cudaStream_t stream);
void launch_v72_blend_f32(const RlBlendF32Args& a, cudaStream_t stream);

// -----------------------------------------------------------------------------
// Frontier G1-TV: Delayed Terminal-Verified Critic Ring (`--tv-critic-slots`)
// -----------------------------------------------------------------------------

struct RlTvCaptureArgs {
    const std::uint16_t* tok_priv_b = nullptr;  // [B, 39, 104]
    const std::uint32_t* events_b = nullptr;  // optional [B, 72]
    const std::int32_t* event_lens_b = nullptr;  // optional [B]
    const std::int8_t* desc_compact_c = nullptr;  // [cap_cands, 16]
    const std::uint32_t* offsets_b = nullptr;  // [B]
    const std::uint8_t* lc_b = nullptr;  // [B]
    const std::uint8_t* chosen_idx_b = nullptr;  // [B]
    const std::uint8_t* cat_win_b = nullptr;  // [B]
    const float* beh_logp_c = nullptr;  // [cap_cands]
    const float* q_priv_c = nullptr;  // optional [cap_cands] for actor-critic disagreement bonus
    const mahcu::LaneRolloutMeta* meta_pre_b = nullptr;  // [B]
    std::uint16_t* pend_tok_priv = nullptr;  // [B, S, 39, 104]
    std::uint32_t* pend_events = nullptr;  // optional [B, S, 72]
    std::int32_t* pend_event_lens = nullptr;  // optional [B, S]
    std::int8_t* pend_desc16 = nullptr;  // [B, S, 16]
    std::uint8_t* pend_seat = nullptr;  // [B, S]
    std::uint8_t* pend_unif_flag = nullptr;  // [B, S]
    std::uint8_t* pend_valid = nullptr;  // [B, S]
    float* pend_prio_key = nullptr;  // [B, S]
    std::uint32_t* lane_unif_seen = nullptr;  // [B]
    int games = 0;
    int slots_per_game = 0;
    std::uint64_t rng_seed = 0ULL;
    std::uint64_t rng_step = 0ULL;
    std::uint32_t rng_stream_id = 0U;
    float* out_q_rk4_opp_soft = nullptr;  // optional [B_tv, 12] VR-1C one-hot opp final ranks
};

struct RlTvCommitArgs {
    const std::uint8_t* term_done_b = nullptr;  // [B] 1 iff hanchan completed on this step
    const std::uint8_t* term_rank4_abs_b = nullptr;  // [B, 4] exact abs-seat final ranks 0..3
    const std::uint16_t* pend_tok_priv = nullptr;  // [B, S, 39, 104]
    const std::uint32_t* pend_events = nullptr;  // optional [B, S, 72]
    const std::int32_t* pend_event_lens = nullptr;  // optional [B, S]
    const std::int8_t* pend_desc16 = nullptr;  // [B, S, 16]
    const std::uint8_t* pend_seat = nullptr;  // [B, S]
    const std::uint8_t* pend_unif_flag = nullptr;  // [B, S]
    std::uint8_t* pend_valid = nullptr;  // [B, S] cleared on commit
    float* pend_prio_key = nullptr;  // [B, S] reset on commit
    std::uint32_t* lane_unif_seen = nullptr;  // [B] cleared on commit
    std::uint16_t* ring_tok_priv = nullptr;  // [cap, 39, 104]
    std::uint32_t* ring_events = nullptr;  // optional [cap, 72]
    std::int32_t* ring_event_lens = nullptr;  // optional [cap]
    std::int8_t* ring_desc16 = nullptr;  // [cap, 16]
    std::uint8_t* ring_rank4_rel = nullptr;  // [cap, 4] exact actor-relative final ranks
    float* ring_hero_u = nullptr;  // [cap] exact payoff[final_rank[actor_seat]]
    std::uint8_t* ring_unif_flag = nullptr;  // [cap]
    std::uint32_t* ring_write_cursor = nullptr;  // [1] atomicAdd
    std::uint32_t* gen_verified_cnt = nullptr;  // [1] atomicAdd
    int games = 0;
    int slots_per_game = 0;
    int ring_cap = 0;
    float uma_lambda = 8.5F;
    V72UtilityMode utility_mode = V72UtilityMode::TenhouUma;
};

struct RlTvGatherArgs {
    const std::uint16_t* ring_tok_priv = nullptr;  // [cap, 39, 104]
    const std::uint32_t* ring_events = nullptr;  // optional [cap, 72]
    const std::int32_t* ring_event_lens = nullptr;  // optional [cap]
    const std::int8_t* ring_desc16 = nullptr;  // [cap, 16]
    const std::uint8_t* ring_rank4_rel = nullptr;  // [cap, 4]
    const float* ring_hero_u = nullptr;  // [cap]
    std::uint16_t* out_tok_priv = nullptr;  // [B_tv, 39, 104]
    std::uint32_t* out_events = nullptr;  // optional [B_tv, 72]
    std::int32_t* out_event_lens = nullptr;  // optional [B_tv]
    std::int8_t* out_desc16 = nullptr;  // [B_tv, 16]
    std::uint32_t* out_offsets = nullptr;  // [B_tv] = i
    std::uint8_t* out_lc = nullptr;  // [B_tv] = 1
    std::uint8_t* out_rank4_hard = nullptr;  // [B_tv, 4]
    float* out_q_tgt = nullptr;  // [B_tv]
    float* out_q_mask = nullptr;  // [B_tv] = 1.0F
    float* out_q_rk4_soft = nullptr;  // optional [B_tv, 4] one-hot hero final rank
    const std::uint8_t* ring_unif_flag = nullptr;  // optional [cap] 1 = strictly uniform slot
    std::uint8_t* out_unif_flag = nullptr;  // optional [B_tv]
    bool uniform_only = false;  // true => probe strictly uniform slots for unbiased held-out eval
    int batch_tv = 0;
    int filled_verified = 0;
    int ring_cap = 0;
    std::uint64_t rng_seed = 0ULL;
    std::uint64_t rng_step = 0ULL;
    std::uint32_t rng_stream_id = 0U;
    float* out_q_rk4_opp_soft = nullptr;  // optional [B_tv, 12] VR-1C one-hot opp final ranks
};

void launch_v72_tv_capture_step(const RlTvCaptureArgs& a, cudaStream_t stream);
void launch_v72_tv_commit_completed(const RlTvCommitArgs& a, cudaStream_t stream);
void launch_v72_tv_gather_minibatch(const RlTvGatherArgs& a, cudaStream_t stream);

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

// -----------------------------------------------------------------------------
// Stage-2A Full GPU RL Trainer Config & Entrypoints (`hydra3 ppo-v72`)
// -----------------------------------------------------------------------------

struct V72RlConfig {
    std::string
        init_actor_ckpt;  // Optional actor safetensors (empty/"__scratch__" => Pure Zero-RL)
    std::string init_privq_ckpt;  // Optional PrivQCritic ckpt (empty => fresh zero-init Q-head)
    bool from_scratch = false;  // Pure Zero-RL tabula-rasa mode (no BC/distill, skip actor_bc!)
    std::string assets_dir = "mahcu/assets";
    std::string out_dir = "v7/v7.2/runs/stage2a_rl_dev";
    std::string arch = "54m";  // "14m"|"mvp"|"18m"|"21m"|"27m"|"54m"|"fast12m"
    std::string critic_arch =
        "auto";  // "auto" (14m compact for compact actors, 54m for 54m) or explicit preset

    int gens = 100;
    int games = 128;  // parallel GPU games per rollout
    int horizon = 16;  // rollout turns per gen
    int ppo_epochs = 2;
    int critic_epochs = 2;
    int minibatch_steps = 4;  // horizon ticks per actor/critic minibatch
    int rollout_accum =
        1;  // >1 => accumulate K on-policy rollout waves per optimizer step (requires ppo_epochs=1)
    int critic_replay_gens =
        0;  // >0 => on-GPU FIFO ring buffer of R rollout waves for decorrelated PrivQCritic replay
    int critic_replay_passes =
        0;  // >0 => extra shuffled minibatch PrivQCritic optimizer steps from replay ring per gen
    float alpha_q_start = 0.0F;
    float alpha_q_end = 0.50F;
    int alpha_q_warmup_gens = 20;
    int critic_warmup_gens = 0;  // freeze actor for first N gens to calibrate PrivQCritic first
    float critic_warmup_lr = 0.0F;  // optional faster PrivQCritic LR during warmup (0 => critic_lr)
    float privq_ema_beta = 0.95F;  // faster bootstrap EMA than actor (10x faster TD propagation)
    bool gate_alpha_q_on_calib = false;  // gate alpha_q on fork calibration (never feed random Q)
    float calib_min_sign = 0.505F;  // min fork sign accuracy alongside slope >= 0.25 for calib gate

    float actor_lr = 3.0e-5F;
    float critic_lr = 4.0e-5F;  // ADR-027 guarded
    int lr_warmup_gens = 0;  // linear RL warmup gens (0 => immediate constant/cosine)
    float lr_min_ratio = 1.0F;  // cosine decay floor ratio (1.0 => constant LR; e.g. 0.10 Zero-RL)
    float actor_anchor_wd = 0.01F;
    float critic_wd = 0.03F;  // ADR-027 guarded
    float max_grad_norm = 0.5F;
    float clip_lo = 0.20F;
    float clip_hi = 0.28F;
    float dual_clip = 2.0F;
    float adv_clip = 5.0F;
    float kl_ema_beta = 0.04F;
    float kl_bc_beta = 0.015F;
    float kl_old_beta = 0.0F;  // explicit KL(pi_theta || pi_old) penalty (VRPO / MMD-PPO)
    float kl_unif_beta = 0.0F;  // explicit KL(pi_theta || Uniform) penalty (VRPO alpha_base)
    float kl_unif_end = -1.0F;  // <0 => constant kl_unif_beta; >=0 => cosine decay to kl_unif_end
    float ent_scale = 1.0F;  // multiplier on win-masked 4-cat entropy bonus (1.0 = ADR-026 default)
    float ent_scale_end = -1.0F;  // <0 => constant ent_scale; >=0 => cosine anneal to ent_scale_end
    float rollout_temp = 1.0F;
    float ema_beta = 0.995F;
    float gamma = -1.0F;  // <0 => auto (1.0F for undiscounted dist_q_rank4, else 0.995F)
    float gae_lambda = 0.95F;  // Semi-MDP GAE / Q-Boosted Expected-SARSA(lambda) trace decay
    float q_rk4_weight = 0.25F;  // dist-q-rank4 CE weight (rebalanced so Q-Boosting MSE dominates)
    float q_mse_weight = 1.50F;  // dist-q-rank4 Expected-SARSA scalar utility MSE weight
    bool use_muon =
        false;  // Polar-Express BF16 MuonV72 on 2D matrices + Cautious-AdamW on 1D/heads
    float muon_lr_ratio = 3.0F;  // lr_muon = lr * muon_lr_ratio when use_muon is active
    float muon_wd = 0.01F;  // cautious weight decay for Muon 2D matrices
    int ref_reset_every =
        0;  // NashPG periodic hard ref snapshot cadence in RL gens (0 => cont EMA)
    float b1_weight = 0.10F;
    float b2_weight = 0.05F;
    float rank4_weight = 0.25F;
    float hlgauss_weight = 0.15F;  // ADR-027 guarded
    float uma_lambda = 8.5F;  // 90/45/0/-127.5 (7d=9.0->-135, 9d=11.0->-165, 10d=12.0->-180)
    V72UtilityMode utility_mode = V72UtilityMode::TenhouUma;  // tenhou | arena | mean_rank
    bool dist_q_rank4 =
        false;  // distributional per-action 4-rank PrivQCritic (zero-retrain reprice)
    bool use_q_boost = true;  // Fan & Farina (arXiv:2605.19235) Q-boosted Semi-MDP advantage trace
    bool dr_control_variate =
        false;  // Frontier §4.2 exact zero-bias DR PG (replaces biased alpha_q blend)
    float score_shaping_weight =
        1.0F;  // 0.0 => pure terminal placement + bootstrap (Frontier §3.3)
    float fork_audit_prob = 0.0F;  // randomized 1-alt counterfactual fork rate (e.g. 0.004 = 1/256)
    int fork_max_count = 256;  // max counterfactual forks per GPU per gen (capped at <= games / 2)
    int fork_horizon = 8;  // paired CRN rollout plies for counterfactual branch
    float fork_pair_weight = 0.25F;  // direct counterfactual pair-contrast loss weight on PrivQ
    bool fork_apply_dr_contrast = false;  // apply Theorem F2 doubly-robust contrast to actor PG

    // Frontier G1-DR: Dedicated Decision-Regret Critic Head (scorer.w_out under dist-q-rank4)
    bool regret_head =
        false;  // train dedicated zero-mean D(w, a) on paired CRN counterfactual forks
    float regret_weight = 1.0F;  // Huber/MSE pair-regret loss weight on D(alt) - D(ch)
    float regret_gauge_weight = 0.05F;  // policy-weighted zero-mean gauge anchor (E_pi[D] = 0)
    float regret_huber_delta = 1.0F;  // Huber delta for pair regret residual
    bool regret_use_for_dr = false;  // feed D_regret into zero-bias DR PG control variate
    float regret_dr_blend = 0.0F;  // 0=Q_abs only, 1=D_regret only, (0,1)=linear blend for DR CV

    // Frontier G1-TV: Delayed Terminal-Verified Critic Ring (zero extra simulation rollouts)
    int tv_critic_slots = 0;  // >0 => per-lane pending snapshot slots (slot 0 unif, 1..S-1 prio)
    int tv_critic_cap = 16384;  // ring capacity of verified terminal-stamped decisions
    int tv_critic_passes = 1;  // extra zero-bootstrap terminal-verified critic passes per gen
    float tv_critic_weight = 1.0F;  // loss weight multiplier for terminal-verified updates

    bool bc_transfer_to_ema =
        false;  // smooth BC->EMA weight transfer keeping beta_ema+beta_bc const
    float bc_transfer_max = 1.0F;  // max fraction of kl_bc transferred to kl_ema (1.0 => full 0)
    int kl_bc_decay_gens = 0;  // linear BC->EMA release gens (0 => legacy 0.02/gen when calib)

    // Stage-2B Batched Critical-State Search-Distill (0 => disabled, Stage-2A untouched)
    int search_distill_every = 0;  // e.g. 5 => run VoI search-distill every 5 gens
    float search_distill_frac = 0.05F;  // top 1.5%-5% highest-VoI states
    float search_distill_weight = 0.25F;  // soft-KL pull toward God-Equation sigma*
    float search_distill_tau = 0.15F;  // God-Equation temperature tau_s

    // Stage-2C Discrete Multi-Lambda Conditioning ({2.5, 7.4, 8.5, 10.0, 12.0}, 50% on 8.5)
    bool multi_lambda = false;

    // Phase-4 Heterogeneous Per-Seat Opponent League (3 independent opponents per table seat)
    // Pass 1..4 v7.2 actor ckpts (or "__synthetic_league__" for 3 distinct seeded opponents).
    std::vector<std::string> league_ckpts;

    // ADR-V72-038 Tier-1 Training Variance Reduction (all default OFF for 100% backwards compat!)
    bool privq_factorization_a = false;  // VR-1B: strip ura_dora & unify live+dead wall U
    bool live_vpi = false;  // VR-1C: live stop-grad V^{pi_theta} baseline in All-Actions DR
    bool unify_trunc_head = false;  // VR-1C: Q_scorer V_exp truncation bootstrap at t=T
    bool qboost_4seat = false;  // VR-1C: 4-seat all-ply Q-Boosting (+[12, W] opp Q-rank4 head)
    bool adaptive_dr_cstar = false;  // VR-1D: lagged-EMA 4-category c*_kappa in DR PG
    bool kuba_baseline = false;  // VR-1D: Kuba optimal discrete baseline in actor DR
    bool fix_qmse_jacobian = false;  // VR-1D: non-vanishing straight-through softmax Jacobian
    int bench_grad_snr = 0;  // VR-1E: >0 => frozen split-batch Gradient SNR bench for K waves

    int log_every = 1;
    int save_every = 25;
    int eval_every = 0;  // pause after save every N gens for external AIVAT handshake (0 => off)
    int gpus = 1;  // > 1 => multi-GPU NCCL DDP via V71DdpCollective
    std::uint64_t seed = 72201ULL;
};

struct V72RlSummary {
    int gens_done = 0;
    std::uint64_t total_decisions = 0ULL;
    float max_ep0_init_kl = 0.0F;
    float last_kl_ema = 0.0F;
    float last_kl_bc = 0.0F;
    float last_entropy = 0.0F;
    float last_q_mse = 0.0F;
    float last_q_mse_pure = 0.0F;
    float last_q_act_rk4_ce = 0.0F;
    double decisions_per_sec = 0.0;
    std::uint64_t search_distill_states = 0ULL;
    std::uint64_t fork_pairs_run = 0ULL;
    float last_fork_gap_slope = 0.0F;
    float last_fork_sign_acc = 0.0F;
    float last_strat_fork_sign_acc = 0.0F;
    float last_valid_forks_per_mdec = 0.0F;
    float last_regret_sign_acc = 0.0F;
    float last_regret_gap_slope = 0.0F;
    float last_regret_strat_sign_acc = 0.0F;
    float last_regret_pair_mse = 0.0F;
    int last_regret_pool_n = 0;
    float last_regret_pred_rms = 0.0F;
    float last_regret_pool_slope = 0.0F;
    float last_regret_pool_slope_se = 0.0F;
    float last_regret_pool_corr = 0.0F;
    float last_regret_pool_sign_acc = 0.0F;
    std::uint64_t tv_verified_total = 0ULL;
    float last_tv_q_mse = 0.0F;
    float last_tv_rk4_ce = 0.0F;
    float last_tv_unif_q_mse = 0.0F;
    float last_tv_unif_rk4_ce = 0.0F;
    int last_tv_unif_n = 0;
    std::uint64_t actor_opt_steps = 0ULL;
    std::uint64_t critic_opt_steps = 0ULL;
    float last_eff_kl_bc = 0.0F;
    int league_models_loaded = 0;
    bool multi_lambda_active = false;
    bool bc_anchor_allocated = false;
    float last_clip_frac = 0.0F;
    float last_actor_grad_norm = 0.0F;
    float last_critic_grad_norm = 0.0F;
    std::uint64_t nonfinite_steps = 0ULL;
    float last_cstar[4] = {1.0F, 1.0F, 1.0F, 1.0F};
    float bench_snr_rho = 0.0F;
    float bench_snr_b = 0.0F;
    float bench_snr_per_sec = 0.0F;
};

V72RlSummary run_v72_stage2a_ppo(const V72RlConfig& cfg);

int cmd_ppo_v72(const std::vector<std::string>& args);

}  // namespace hydra3::v72
