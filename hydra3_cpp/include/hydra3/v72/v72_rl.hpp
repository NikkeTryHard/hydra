#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

#include "hydra3/v72/v72_config.hpp"

namespace mahcu {
struct LaneRolloutMeta;
}  // namespace mahcu

namespace hydra3::v72 {

// Stage-2A GPU RL Kernel Configs & Views (Zero-Spill, <= 10 Params via Structs)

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
    float* score_wt_out = nullptr;  // optional [B] VR2-2 actor score variance (1 - sum p^2)
    const std::uint64_t* slot_rng_keys_opt = nullptr;  // optional [B] ES-02 per-slot RNG keys
    const std::uint32_t* slot_rng_steps_opt = nullptr;  // optional [B] ES-02 per-slot RNG steps
    const __nv_bfloat16* tok_pub_bf16_opt =
        nullptr;  // optional [B, 39, 128] for CertBottom win-mask
};

// Dual-Anchor KL (EMA Forward/Reverse + BC Reverse) + ADR-026 Win-Masked 4-Category Fixed Entropy
// + opt-in win-masked Forward-KL KL(U||pi) + one-sided Tenpai Dama-vs-Riichi KL.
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
    float kl_unif_fwd_w[4] = {0.0F, 0.0F, 0.0F, 0.0F};  // win-masked Forward-KL KL(U || pi)
    float kl_riichi_dama_beta = 0.0F;  // conditional tenpai Dama-vs-Riichi KL
    float p_dama_target = 0.25F;
    float loss_scale = 1.0F;  // 1 / total_decisions
    bool kl_ema_forward = false;  // true => EMAgnet Forward-KL KL(pi_ema || pi_theta)
    bool kl_riichi_dama_one_sided = false;  // gate on dama_yaku_live >= 0.5 + one-sided ReLU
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
    const std::int8_t* desc_i8_opt = nullptr;  // optional [TC, 16] for kl_riichi_dama
    const __nv_bfloat16* tok_pub_bf16_opt = nullptr;  // optional [B, 39, 128] for kl_riichi_dama
};

// Stage-2 RL Cautious-AdamW with Anchor Weight Decay (NO Muon in RL per §2.4 Caution #4)
inline constexpr std::uint8_t kRlAdamWdExempt = 0U;  // valid param, WD exempt (norms/biases/1D)
inline constexpr std::uint8_t kRlAdamWdApply = 1U;  // valid param, WD eligible (2D weights)
inline constexpr std::uint8_t kRlAdamPadMask = 2U;  // alignment pad hole (excluded from phi & WD)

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
    bool cautious_mask = false;  // Clean decoupled AdamW default (cautious opt-in via flag)
    bool cautious_wd = false;  // Cautious WD (arXiv:2510.12402): opt-in; default clean decoupled WD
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
    const std::uint8_t* wd_mask = nullptr;  // optional [numel] kRlAdamWd{Exempt,Apply}/PadMask
    const std::uint8_t* live_mask4_opt = nullptr;  // optional [numel/4] packed 4-lane live mask
    const std::uint8_t* wd_mask4_opt = nullptr;  // optional [numel/4] packed 4-lane WD mask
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
    int games_stride = 0;  // >0 when batch == 2*B (pair2): lane index is g % games_stride
    bool mask_tv_heldout =
        false;  // when true, leave held-out TV lanes (g_lane & 7) == 0 masked out
    const std::uint8_t* hero_mask = nullptr;  // optional [B] mask non-hero turns out of PrivQCritic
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
    float opp_cv_scale = 0.0F;  // [P0-4] lagged cstar_opp gate (0.0 during critic_only warmup!)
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
    const float* chance_cv4_tb = nullptr;  // optional [T, B, 4] VR-2 actor-only zero-mean chance CV
    float* adv_raw_out_tb = nullptr;  // optional [T, B] un-CV'd actor advantage
    float* opp_cv_unit_out_tb = nullptr;  // optional [T, B] unit opp CV trace for lagged cstar_opp
    const std::uint8_t* legal_count_tb = nullptr;  // optional [T, B] lc<=1 forced turns skip GAE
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

// Pure V_head state value: v_exp_out[i] = dot(v_rk4_act[i, 0..3], u4(utility_mode, lane_lambda)).
void launch_v72_compute_v_state_from_rk4(
    int batch,
    const float* v_rk4_act_b4,
    const float* lane_lambda_opt,
    V72UtilityMode utility_mode,
    float default_lambda,
    float* v_exp_out,
    cudaStream_t stream
);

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
    const std::uint8_t* hero_mask = nullptr;  // optional [B] restrict forks strictly to hero turns
    bool mask_tv_heldout = false;  // exclude 1/8 TV-heldout lanes when TV ring is enabled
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
    const std::uint8_t* hero_mask = nullptr;  // optional [B] restrict forks strictly to hero turns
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
    const float* lane_lambda_b = nullptr;  // optional [B] R-01 per-lane uma_lambda
    const int* fork_src_lane = nullptr;  // optional [F] source lane in [0..B-1]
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
    const float* lane_lambda_b = nullptr;  // optional [B] R-01 per-lane uma_lambda
    const int* fork_src_lane = nullptr;  // optional [F] source lane in [0..B-1]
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
    int num_mb_critic = 1;  // scales pair grad by num_mb_critic / num_forks (fixes 16x dilution)
    bool mask_tv_heldout = false;  // when true, skip held-out TV lanes (g_lane & 7) == 0
};

void launch_v72_fork_select_wave(const RlForkSelectWaveArgs& a, cudaStream_t stream);
void launch_v72_fork_sample_alt(const RlForkSampleAltArgs& a, cudaStream_t stream);
void launch_v72_fork_step_accum(const RlForkStepAccumArgs& a, cudaStream_t stream);
void launch_v72_fork_finalize_returns(const RlForkFinalizeArgs& a, cudaStream_t stream);
void launch_v72_fork_scatter_critic_pair(const RlForkScatterCriticArgs& a, cudaStream_t stream);

// Frontier G1-DR: Dedicated Decision-Regret Critic Head (`--regret-head`)

struct RlRegretGaugeArgs {
    const std::uint32_t* offsets = nullptr;  // [B]
    const std::uint8_t* lc = nullptr;  // [B]
    const float* old_logp = nullptr;  // [TC]
    const float* regret_pred = nullptr;  // [TC]
    float* regret_grad_out = nullptr;  // [TC] overwritten with gauge gradient (or 0)
    int batch = 0;
    float gauge_weight = 0.05F;
    int games_stride = 0;  // >0 when batch == 2*B (pair2): lane index is b % games_stride
    bool mask_tv_heldout = false;  // when true, zero gauge grad on held-out TV lanes
    const std::uint8_t* hero_mask = nullptr;  // optional [B] zero gauge grad on non-hero turns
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
    int num_mb_critic = 1;  // scales pair grad by num_mb_critic / num_forks (matches regret_gauge)
    bool mask_tv_heldout = false;  // when true, skip held-out TV lanes (g_lane & 7) == 0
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

// Frontier G1-TV: Lock-Free Flat-Pool Horizon-Independent Bernoulli TV Critic Ring
// (`--tv-critic-slots`): zero per-lane truncation bias, physically split train/calib rings.

struct RlTvCaptureArgs {
    const std::uint16_t* tok_priv_b = nullptr;  // [B, 39, 144]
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
    const float* lane_lambda_b = nullptr;  // optional [B] R-01 per-lane uma_lambda
    std::uint16_t* pend_tok_priv = nullptr;  // [pend_cap, 39, 144]
    std::uint32_t* pend_events = nullptr;  // optional [pend_cap, 72]
    std::int32_t* pend_event_lens = nullptr;  // optional [pend_cap]
    std::int8_t* pend_desc16 = nullptr;  // [pend_cap, 16]
    std::uint8_t* pend_seat = nullptr;  // [pend_cap]
    float* pend_lambda = nullptr;  // optional [pend_cap]
    int* pend_head = nullptr;  // [B] per-lane linked-list head (-1 = empty)
    int* pend_next = nullptr;  // [pend_cap] linked-list next (-1 = tail)
    int* free_stack = nullptr;  // [train_pend_cap or pend_cap] lock-free pool stack
    int* d_free_top = nullptr;  // [1] stack top in [0..train_pend_cap]
    int* calib_free_stack = nullptr;  // optional [calib_pend_cap] held-out ((g&7)==0) pool stack
    int* d_calib_free_top = nullptr;  // optional [1] held-out stack top in [0..calib_pend_cap]
    std::uint32_t* d_pend_overflow = nullptr;  // [1] atomicAdd overflow counter
    int games = 0;
    int pend_cap = 0;  // total flat pending pool capacity (train_pend_cap + calib_pend_cap)
    int calib_pend_cap = 0;  // >0 when calib_free_stack is split from train free_stack
    float c_tv = 0.0012F;  // training lane Bernoulli base rate (p_t = min(1, c_tv * w_t))
    float p_calib = 0.0075F;  // constant held-out ((g&7)==0) Bernoulli capture rate
    float default_lambda = 8.5F;
    std::uint64_t rng_seed = 0ULL;
    std::uint64_t rng_step = 0ULL;
    std::uint32_t rng_stream_id = 0U;
    const std::uint8_t* hero_mask_b = nullptr;  // optional [B] skip non-hero turns in league mode
    bool uniform_train = false;  // true => constant p_cap = c_tv on train lanes (no w_t skew)
};

struct RlTvCommitArgs {
    const std::uint8_t* term_done_b = nullptr;  // [B] 1 iff hanchan completed on this step
    const std::uint8_t* term_rank4_abs_b = nullptr;  // [B, 4] exact abs-seat final ranks 0..3
    const std::uint16_t* pend_tok_priv = nullptr;  // [pend_cap, 39, 144]
    const std::uint32_t* pend_events = nullptr;  // optional [pend_cap, 72]
    const std::int32_t* pend_event_lens = nullptr;  // optional [pend_cap]
    const std::int8_t* pend_desc16 = nullptr;  // [pend_cap, 16]
    const std::uint8_t* pend_seat = nullptr;  // [pend_cap]
    const float* pend_lambda = nullptr;  // optional [pend_cap]
    int* pend_head = nullptr;  // [B] reset to -1 on commit
    int* pend_next = nullptr;  // [pend_cap]
    int* free_stack = nullptr;  // [train_pend_cap or pend_cap] freed slots pushed back
    int* d_free_top = nullptr;  // [1] atomicAdd
    int* calib_free_stack = nullptr;  // optional [calib_pend_cap] freed held-out slots pushed back
    int* d_calib_free_top = nullptr;  // optional [1] atomicAdd for held-out stack
    std::uint16_t* ring_tok_priv = nullptr;  // [ring_cap, 39, 144] training ring ((g&7)!=0)
    std::uint32_t* ring_events = nullptr;  // optional [ring_cap, 72]
    std::int32_t* ring_event_lens = nullptr;  // optional [ring_cap]
    std::int8_t* ring_desc16 = nullptr;  // [ring_cap, 16]
    std::uint8_t* ring_rank4_rel = nullptr;  // [ring_cap, 4] exact actor-relative final ranks
    float* ring_hero_u = nullptr;  // [ring_cap] exact payoff[final_rank[actor_seat]]
    float* ring_lambda = nullptr;  // optional [ring_cap]
    std::uint32_t* ring_write_cursor = nullptr;  // [1] atomicAdd
    std::uint16_t* calib_tok_priv = nullptr;  // [calib_cap, 39, 144] held-out ring ((g&7)==0)
    std::uint32_t* calib_events = nullptr;  // optional [calib_cap, 72]
    std::int32_t* calib_event_lens = nullptr;  // optional [calib_cap]
    std::int8_t* calib_desc16 = nullptr;  // [calib_cap, 16]
    std::uint8_t* calib_rank4_rel = nullptr;  // [calib_cap, 4]
    float* calib_hero_u = nullptr;  // [calib_cap]
    float* calib_lambda = nullptr;  // optional [calib_cap]
    std::uint32_t* calib_write_cursor = nullptr;  // [1] atomicAdd
    std::uint32_t* gen_verified_cnt = nullptr;  // [1] atomicAdd
    int games = 0;
    int pend_cap = 0;
    int calib_pend_cap = 0;  // >0 when calib_free_stack is split from train free_stack
    int ring_cap = 0;
    int calib_cap = 0;
    float uma_lambda = 8.5F;
    V72UtilityMode utility_mode = V72UtilityMode::TenhouUma;
    bool has_multi_lambda = false;
};

struct RlTvGatherArgs {
    const std::uint16_t* ring_tok_priv = nullptr;  // [cap, 39, 144]
    const std::uint32_t* ring_events = nullptr;  // optional [cap, 72]
    const std::int32_t* ring_event_lens = nullptr;  // optional [cap]
    const std::int8_t* ring_desc16 = nullptr;  // [cap, 16]
    const std::uint8_t* ring_rank4_rel = nullptr;  // [cap, 4]
    const float* ring_hero_u = nullptr;  // [cap]
    const float* ring_lambda = nullptr;  // optional [cap]
    std::uint16_t* out_tok_priv = nullptr;  // [B_tv, 39, 144]
    std::uint32_t* out_events = nullptr;  // optional [B_tv, 72]
    std::int32_t* out_event_lens = nullptr;  // optional [B_tv]
    std::int8_t* out_desc16 = nullptr;  // [B_tv, 16]
    std::uint32_t* out_offsets = nullptr;  // [B_tv] = i
    std::uint8_t* out_lc = nullptr;  // [B_tv] = 1
    std::uint8_t* out_rank4_hard = nullptr;  // [B_tv, 4]
    float* out_q_tgt = nullptr;  // [B_tv]
    float* out_q_mask = nullptr;  // [B_tv] = 1.0F
    float* out_q_rk4_soft = nullptr;  // optional [B_tv, 4] one-hot hero final rank
    float* out_q_rk4_opp_soft = nullptr;  // optional [B_tv, 12] VR-1C one-hot opp final ranks
    float* out_lambda = nullptr;  // optional [B_tv]
    int batch_tv = 0;
    int filled_verified = 0;
    int ring_cap = 0;
    float default_lambda = 8.5F;
    std::uint64_t rng_seed = 0ULL;
    std::uint64_t rng_step = 0ULL;
    std::uint32_t rng_stream_id = 0U;
};

void launch_v72_tv_capture_step(const RlTvCaptureArgs& a, cudaStream_t stream);
void launch_v72_tv_commit_completed(const RlTvCommitArgs& a, cudaStream_t stream);
void launch_v72_tv_gather_minibatch(const RlTvGatherArgs& a, cudaStream_t stream);

// Batched 4-kernel race-free GPU uint4 TV Capture + Commit worklist API (STACK: 0):
//   Pass A  (v72_tv_plan_batched_kernel): 1 thread/lane scans t=0..T-1, emits commit & save jobs.
//   Pass B1 (v72_tv_exec_commit_uint4_kernel): warps copy pend/rb -> ring/calib via uint4 + free.
//   Pass B2 (v72_tv_exec_save_uint4_kernel): zero-atomic pop-only uint4 rb -> pend copy + link.
//   Pass B3 (v72_tv_finalize_save_top_kernel): 1-thread free_stack top decrement.
struct RlTvCommitJob {
    std::uint32_t src_idx = 0U;  // src_is_rb==0: flat pend slot; src_is_rb==1: rb row t*B + g
    std::uint32_t dst_pos = 0U;  // monotonic ring write cursor (wrapped idx = dst_pos % dst_cap)
    std::uint32_t cand_src_idx = 0U;  // src_is_rb==1: t*cap_cands + offsets[t,g] + chosen[t,g]
    std::uint32_t rk4_packed = 0U;  // 4x uint8 actor-relative final ranks packed little-endian
    float hero_u = 0.0F;  // exact terminal payoff for actor seat
    float lambda_val = 8.5F;  // exact per-decision uma_lambda
    std::uint8_t src_is_rb = 0U;  // 0 = pre-existing pend pool, 1 = direct rb->ring shortcut
    std::uint8_t dst_is_calib = 0U;  // 0 = train ring, 1 = held-out calib ring
    std::uint8_t skip_ring_write = 0U;  // 1 if dst ring unavailable (still frees pend slot)
    std::uint8_t pad0 = 0U;
    std::uint32_t pad1 = 0U;
};

static_assert(sizeof(RlTvCommitJob) == 32U, "RlTvCommitJob must be 32 bytes");

struct RlTvSaveJob {
    std::uint32_t rb_idx = 0U;  // rollout row t*B + g
    std::uint32_t cand_src_idx = 0U;  // t*cap_cands + offsets[t,g] + chosen[t,g]
    std::uint32_t pool_rank = 0U;  // unique pop index into train (or calib) free_stack
    std::uint32_t lane_g = 0U;  // game lane index g in [0..B-1]
    std::uint8_t actor_seat = 0U;  // acting seat in 0..3
    std::uint8_t is_calib = 0U;  // 1 if held-out lane, else 0
    std::uint16_t pad0 = 0U;
    std::uint32_t pad1 = 0U;
};

static_assert(sizeof(RlTvSaveJob) == 24U, "RlTvSaveJob must be 24 bytes");

struct RlTvBatchedConfig {
    int games = 0;  // B parallel games
    int horizon = 0;  // T rollout steps
    std::uint32_t cap_cands = 0U;  // per-step compact candidate stride in rollout buffer
    int pend_cap = 0;  // total flat pending pool capacity (train_pend_cap + calib_pend_cap)
    int calib_pend_cap = 0;  // >0 when calib_free_stack is split from train free_stack
    int ring_cap = 0;  // train_ring capacity
    int calib_cap = 0;  // calib_ring capacity
    int max_events = kV72MaxEvents;  // 72 (v6) or 96 (v7)
    int max_commit_jobs = 0;  // capacity of commit_jobs worklist (>= pend_cap + B * T)
    int max_save_jobs = 0;  // capacity of save_jobs worklist (>= B * T)
    float c_tv = 0.0012F;  // train lane Bernoulli base capture rate
    float p_calib = 0.0075F;  // constant held-out ((g&7)==0) Bernoulli capture rate
    float default_lambda = 8.5F;  // fallback lambda written to pend_lambda when lane_lambda==null
    float uma_lambda = 8.5F;  // payoff lambda when has_multi_lambda == false
    V72UtilityMode utility_mode = V72UtilityMode::TenhouUma;
    std::uint64_t rng_seed = 0ULL;
    std::uint64_t rng_step_base = 0ULL;  // step t uses rng_step = rng_step_base + t
    std::uint32_t rng_stream_id = 0U;
    bool uniform_train = false;  // true => constant p_cap = c_tv on train lanes
    bool has_multi_lambda = false;  // true => use per-decision lambda in payoff calculation
};

struct RlTvBatchedViews {
    // Rollout buffer inputs ([T, B, ...] and [T, cap_cands, ...])
    const std::uint16_t* tok_priv_tb = nullptr;  // [T * B, 39 * 144]
    const std::uint16_t* tok_ext_tb = nullptr;  // optional [T * B, 39 * 16] (wire v7)
    const std::uint32_t* events_tb = nullptr;  // optional [T * B, max_events]
    const std::int32_t* event_lens_tb = nullptr;  // optional [T * B]
    const std::int8_t* desc_compact_tc = nullptr;  // [T * cap_cands, 16]
    const std::uint16_t* cand_feat_tc = nullptr;  // optional [T * cap_cands, 16] (wire v7)
    const std::uint32_t* offsets_tb = nullptr;  // [T * B]
    const std::uint8_t* lc_tb = nullptr;  // [T * B]
    const std::uint8_t* chosen_idx_tb = nullptr;  // [T * B]
    const std::uint8_t* cat_win_tb = nullptr;  // optional [T * B]
    const mahcu::LaneRolloutMeta* meta_pre_tb = nullptr;  // [T * B]
    const std::uint8_t* valid_step_tb = nullptr;  // optional [T * B] (0 skips step/lane)
    const std::uint8_t* hero_mask_tb = nullptr;  // optional [T * B] (0 skips capture in league)
    const std::uint8_t* term_done_tb = nullptr;  // [T * B] 1 iff hanchan completed on step t
    const std::uint8_t* term_rank4_abs_tb = nullptr;  // [T * B, 4] abs-seat final ranks 0..3
    const float* lane_lambda_b = nullptr;  // optional [B] R-01 per-lane uma_lambda

    // Lock-free flat global pending pool + split free stacks
    std::uint16_t* pend_tok_priv = nullptr;  // [pend_cap, 39 * 144]
    std::uint16_t* pend_tok_ext = nullptr;  // optional [pend_cap, 39 * 16]
    std::uint32_t* pend_events = nullptr;  // optional [pend_cap, max_events]
    std::int32_t* pend_event_lens = nullptr;  // optional [pend_cap]
    std::int8_t* pend_desc16 = nullptr;  // [pend_cap, 16]
    std::uint16_t* pend_cand_feat16 = nullptr;  // optional [pend_cap, 16]
    std::uint8_t* pend_seat = nullptr;  // [pend_cap]
    float* pend_lambda = nullptr;  // optional [pend_cap]
    int* pend_head = nullptr;  // [B]
    int* pend_next = nullptr;  // [pend_cap]
    int* free_stack = nullptr;  // [train_pend_cap or pend_cap]
    int* d_free_top = nullptr;  // [1]
    int* calib_free_stack = nullptr;  // optional [calib_pend_cap]
    int* d_calib_free_top = nullptr;  // optional [1]
    std::uint32_t* d_pend_overflow = nullptr;  // optional [1]

    // Physically split train ((g&7)!=0) and held-out calib ((g&7)==0) rings
    std::uint16_t* ring_tok_priv = nullptr;  // [ring_cap, 39 * 144]
    std::uint16_t* ring_tok_ext = nullptr;  // optional [ring_cap, 39 * 16]
    std::uint32_t* ring_events = nullptr;  // optional [ring_cap, max_events]
    std::int32_t* ring_event_lens = nullptr;  // optional [ring_cap]
    std::int8_t* ring_desc16 = nullptr;  // [ring_cap, 16]
    std::uint16_t* ring_cand_feat16 = nullptr;  // optional [ring_cap, 16]
    std::uint8_t* ring_rank4_rel = nullptr;  // [ring_cap, 4]
    float* ring_hero_u = nullptr;  // [ring_cap]
    float* ring_lambda = nullptr;  // optional [ring_cap]
    std::uint32_t* ring_write_cursor = nullptr;  // [1]
    std::uint16_t* calib_tok_priv = nullptr;  // [calib_cap, 39 * 144]
    std::uint16_t* calib_tok_ext = nullptr;  // optional [calib_cap, 39 * 16]
    std::uint32_t* calib_events = nullptr;  // optional [calib_cap, max_events]
    std::int32_t* calib_event_lens = nullptr;  // optional [calib_cap]
    std::int8_t* calib_desc16 = nullptr;  // [calib_cap, 16]
    std::uint16_t* calib_cand_feat16 = nullptr;  // optional [calib_cap, 16]
    std::uint8_t* calib_rank4_rel = nullptr;  // [calib_cap, 4]
    float* calib_hero_u = nullptr;  // [calib_cap]
    float* calib_lambda = nullptr;  // optional [calib_cap]
    std::uint32_t* calib_write_cursor = nullptr;  // [1]
    std::uint32_t* gen_verified_cnt = nullptr;  // optional [1]

    // Pre-allocated GPU staging & worklists (zero local arrays -> STACK: 0)
    std::uint32_t* stage_t_seat = nullptr;  // [T * B] coalesced [k, g] packed (t << 2) | seat
    RlTvCommitJob* commit_jobs = nullptr;  // [max_commit_jobs]
    RlTvSaveJob* save_jobs = nullptr;  // [max_save_jobs]
    std::uint32_t* d_job_counts =
        nullptr;  // [4] {num_commit, num_save, num_train_save, num_calib_save} (zeroed by launcher)
};

void launch_v72_tv_capture_and_commit_batched(
    const RlTvBatchedConfig& cfg,
    const RlTvBatchedViews& v,
    cudaStream_t stream
);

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

// Canonical __metadata__ provenance payload embedded in every CUDA v7.2 safetensors checkpoint
// (V72-DEF-5 / Audit #1 §6 P0).
struct V72CkptMetaInfo {
    std::string arch = "v72";
    std::string utility_mode = "tenhou";
    int gen = 0;
    std::uint64_t total_decisions = 0ULL;
    int wire_cols = kV72PublicWireWidth;
    int wire_version = 6;
    int max_events = kV72MaxEvents;
    bool is_ema = false;
    bool privq_factorization_a = false;
    bool enable_event_gru = true;
    bool enable_s3_equiv = false;
    bool directed_graph_bias = false;
    bool enable_cand_direct = false;
    std::string ema_kind;
    float edm2_sigma_rel = 0.0F;
    int edm2_step = 0;
};

[[nodiscard]] inline std::map<std::string, std::string> build_v72_ckpt_metadata(
    const V72CkptMetaInfo& info
) {
    const char* env_sha = std::getenv("HYDRA3_GIT_SHA");
    const std::string git_sha =
        (env_sha != nullptr && env_sha[0] != '\0') ? std::string(env_sha) : std::string("unknown");
    std::map<std::string, std::string> meta = {
        {"backend", "cuda"},
        {"arch", info.arch.empty() ? std::string("v72") : info.arch},
        {"git_sha", git_sha},
        {"is_ema", info.is_ema ? "true" : "false"},
        {"gen", std::to_string(info.gen)},
        {"total_decisions", std::to_string(info.total_decisions)},
        {"utility_mode", info.utility_mode.empty() ? std::string("tenhou") : info.utility_mode},
        {"privq_factorization_a", info.privq_factorization_a ? "true" : "false"},
        {"wire_cols", std::to_string(info.wire_cols)},
        {"wire_version", std::to_string(info.wire_version)},
        {"max_events", std::to_string(info.max_events)},
        {"enable_event_gru", info.enable_event_gru ? "true" : "false"},
        {"enable_s3_equiv", info.enable_s3_equiv ? "true" : "false"},
        {"directed_graph_bias", info.directed_graph_bias ? "true" : "false"},
        {"enable_cand_direct", info.enable_cand_direct ? "true" : "false"},
        {"wire_features_v2", "true"},
    };
    if (!info.ema_kind.empty()) {
        meta["ema_kind"] = info.ema_kind;
    }
    if (info.edm2_sigma_rel > 0.0F) {
        meta["edm2_sigma_rel"] = std::to_string(info.edm2_sigma_rel);
    }
    if (info.edm2_step > 0) {
        meta["edm2_step"] = std::to_string(info.edm2_step);
    }
    return meta;
}

// Stage-2A Full GPU RL Trainer Config & Entrypoints (`hydra3 ppo-v72`)

struct V72RlConfig {
    std::string
        init_actor_ckpt;  // Optional actor safetensors (empty/"__scratch__" => Pure Zero-RL)
    std::string init_privq_ckpt;  // Optional PrivQCritic ckpt (empty => fresh zero-init Q-head)
    std::string init_actor_ema_ckpt;  // Optional separate actor EMA ckpt (preserves EMA on resume)
    std::string
        init_actor_eval_ema_ckpt;  // Optional separate slow Eval EMA ckpt (preserves eval_ema on resume)
    std::string init_privq_ema_ckpt;  // Optional separate PrivQ EMA ckpt (preserves EMA on resume)
    std::string resume_opt_state_path;  // Optional atomic opt_state.bin path for optimizer resume
    std::string assets_dir = "mahcu/assets";
    std::string out_dir = "v7/v7.2/runs/stage2a_rl_dev";
    std::string arch = "54m";  // "14m"|"mvp"|"18m"|"21m"|"27m"|"54m"|"fast12m"
    std::string critic_arch =
        "auto";  // "auto" (14m compact for compact actors, 54m for 54m) or explicit preset
    std::string ns_mode = "pion";  // "polar5" | "pion" | "pion32" | "pion23"
    // Phase-4 Heterogeneous Per-Seat Opponent League (3 independent opponents per table seat)
    // Pass 1..4 v7.2 actor ckpts (or "__synthetic_league__" for 3 distinct seeded opponents).
    std::vector<std::string> league_ckpts;
    std::uint64_t seed = 72201ULL;

    int gens = 100;
    int start_gen = 1;  // starting generation index (1-based) for seamless preemption resume
    int games = 128;  // parallel GPU games per rollout
    int horizon = 16;  // rollout turns per gen
    int ppo_epochs = 1;
    int critic_epochs = 1;
    int minibatch_steps = 4;  // horizon ticks per actor/critic minibatch
    int rollout_accum =
        1;  // >1 => accumulate K on-policy rollout waves per optimizer step (requires ppo_epochs=1)
    int critic_replay_gens =
        0;  // >0 => on-GPU FIFO ring buffer of R rollout waves for decorrelated PrivQCritic replay
    int critic_replay_passes =
        1;  // >0 => extra shuffled minibatch PrivQCritic optimizer steps (active iff replay_gens>0)
    float alpha_q_start = 0.0F;
    float alpha_q_end = 1.0F;
    int alpha_q_warmup_gens = 20;
    int critic_warmup_gens = 0;  // freeze actor for first N gens to calibrate PrivQCritic first
    float critic_warmup_lr = 0.0F;  // optional faster PrivQCritic LR during warmup (0 => critic_lr)
    float privq_ema_beta = 0.95F;  // faster bootstrap EMA than actor (10x faster TD propagation)
    float calib_min_sign = 0.505F;  // min fork sign accuracy alongside slope >= 0.25 for calib gate

    float actor_lr = 3.0e-5F;
    float critic_lr = 4.0e-5F;  // ADR-027 guarded
    float critic_lr_exp = 1.0F;  // VRPO v2 two-timescale exponent (0.5 => slower critic decay)
    int lr_warmup_gens = 0;  // linear RL warmup gens (0 => immediate constant/cosine)
    float lr_min_ratio = 1.0F;  // cosine decay floor ratio (1.0 => constant LR; e.g. 0.10 Zero-RL)
    float actor_anchor_wd = 0.01F;
    float adam_wd =
        0.01F;  // Decoupled Actor Region-B / Clean AdamW WD (never zeroed by anchor_wd=0)
    float adam_beta2 = 0.95F;  // Clean decoupled AdamW beta2 default for RL
    float critic_wd = 0.03F;  // ADR-027 guarded
    float max_grad_norm = 0.5F;
    float clip_lo = 0.20F;
    float clip_hi = 0.28F;
    float dual_clip = 2.0F;
    float adv_clip = 5.0F;
    float adv_fixed_scale = 0.0F;  // 0.0 => unscaled/dynamic; >0 => divide adv by physical scale
    float kl_ema_beta = 0.04F;
    float kl_bc_beta = 0.015F;
    float kl_old_beta = 0.0F;  // explicit KL(pi_theta || pi_old) penalty (VRPO / MMD-PPO)
    float kl_unif_beta = 0.0F;  // explicit KL(pi_theta || Uniform) penalty (VRPO alpha_base)
    float kl_unif_end = -1.0F;  // <0 => constant kl_unif_beta; >=0 => cosine decay to kl_unif_end
    float ent_scale = 1.0F;  // multiplier on win-masked 4-cat entropy bonus (1.0 = ADR-026 default)
    float ent_scale_end = -1.0F;  // <0 => constant ent_scale; >=0 => cosine anneal to ent_scale_end
    float rollout_temp = 1.0F;
    float ema_beta = 0.995F;
    float eval_ema_beta = 0.0F;  // >0 => decoupled slower Eval EMA saved to actor.ema*.safetensors
    float gamma = -1.0F;  // <0 => auto (1.0F for undiscounted dist_q_rank4, else 0.995F)
    float gae_lambda = 0.95F;  // Semi-MDP GAE / Q-Boosted Expected-SARSA(lambda) trace decay
    float q_rk4_weight = 0.25F;  // dist-q-rank4 CE weight (rebalanced so Q-Boosting MSE dominates)
    float q_mse_weight = 1.50F;  // dist-q-rank4 Expected-SARSA scalar utility MSE weight
    float muon_lr_ratio = 3.0F;  // lr_muon = lr * muon_lr_ratio when use_muon is active
    float muon_wd = 0.01F;  // cautious weight decay for Muon 2D matrices
    float critic_muon_wd = 0.03F;  // <0 => inherit muon_wd; >=0 => dedicated PrivQ Muon WD
    int ref_reset_every =
        0;  // NashPG periodic hard ref snapshot cadence in RL gens (0 => cont EMA)
    float b1_weight = 0.10F;
    float b2_weight = 0.05F;
    float rank4_weight = 0.25F;
    float hlgauss_weight = 0.15F;  // ADR-027 guarded
    float uma_lambda = 8.5F;  // 90/45/0/-127.5 (7d=9.0->-135, 9d=11.0->-165, 10d=12.0->-180)
    float score_shaping_weight =
        0.0F;  // 0.0 => pure terminal placement + bootstrap (matches TPU default)
    float fork_audit_prob = 0.0F;  // randomized 1-alt counterfactual fork rate (e.g. 0.004 = 1/256)
    int fork_max_count = 256;  // max counterfactual forks per GPU per gen (capped at <= games / 2)
    int fork_horizon = 8;  // paired CRN rollout plies for counterfactual branch
    float fork_pair_weight = 0.25F;  // direct counterfactual pair-contrast loss weight on PrivQ

    // Frontier G1-DR: Dedicated Decision-Regret Critic Head (scorer.w_out under dist-q-rank4)
    float regret_weight = 1.0F;  // Huber/MSE pair-regret loss weight on D(alt) - D(ch)
    float regret_gauge_weight = 0.05F;  // policy-weighted zero-mean gauge anchor (E_pi[D] = 0)
    float regret_huber_delta = 1.0F;  // Huber delta for pair regret residual
    float regret_dr_blend = 0.0F;  // 0=Q_abs only, 1=D_regret only, (0,1)=linear blend for DR CV

    // Frontier G1-TV: Lock-Free Flat-Pool Horizon-Independent Bernoulli TV Critic Ring
    int tv_critic_slots = 0;  // >0 enables G1-TV lock-free flat-pool Bernoulli capture
    int tv_critic_cap = 16384;  // ring capacity of verified terminal-stamped training decisions
    int tv_critic_passes = 1;  // extra zero-bootstrap terminal-verified critic passes per gen
    int tv_min_fill = 0;  // 0 => legacy min(2048, cap/4); >0 => min train ring fill to activate TV
    int tv_batch_size = 0;  // 0 => legacy min(games, 1024); >0 => explicit TV batch size
    float tv_critic_weight = 1.0F;  // loss weight multiplier for terminal-verified updates
    float tv_c_scale = 0.0012F;  // horizon-independent Bernoulli base capture rate on train lanes
    float tv_p_calib = 0.0075F;  // constant Bernoulli capture rate on held-out (g&7)==0 lanes
    float critic_rollout_weight = 1.0F;  // <=0 => 100% terminal-only TV critic once tv_active
    bool tv_every_mb = false;  // true => run TV on every critic (ep, mb); false => single-pass
    bool tv_uniform_train = false;  // true => uniform p=tv_c_scale capture on train lanes
    bool cand_target_stop_grad =
        false;  // true => stop-grad before cand_target head (protects scorer)

    float bc_transfer_max = 1.0F;  // max fraction of kl_bc transferred to kl_ema (1.0 => full 0)
    int kl_bc_decay_gens = 0;  // linear BC->EMA release gens (0 => legacy 0.02/gen when calib)

    // Stage-2B Batched Critical-State Search-Distill (0 => disabled, Stage-2A untouched)
    int search_distill_every = 0;  // e.g. 5 => run VoI search-distill every 5 gens
    float search_distill_frac = 0.05F;  // top 1.5%-5% highest-VoI states
    float search_distill_weight = 0.25F;  // soft-KL pull toward God-Equation sigma*
    float search_distill_tau = 0.15F;  // God-Equation temperature tau_s

    float league_1v3_frac = 0.25F;  // fraction of 1v3 tables when league_balanced_tables=true
    float league_self_frac = -1.0F;  // >=0 => explicit 4x-self fraction (rest split 1v3 / 3v1)
    int bench_grad_snr = 0;  // VR-1E: >0 => frozen split-batch Gradient SNR bench for K waves
    int imag_deal_m = 0;  // VR-2B: >0 => M i.i.d. imaginary opening deals at kyoku boundaries

    int log_every = 1;
    int save_every = 25;
    int eval_every = 0;  // pause after save every N gens for external AIVAT handshake (0 => off)
    int gpus = 1;  // > 1 => multi-GPU NCCL DDP via V71DdpCollective

    // Byte-sized flags grouped together to keep struct padding minimal.
    V72UtilityMode utility_mode = V72UtilityMode::TenhouUma;  // tenhou | arena | mean_rank
    bool from_scratch = false;  // Pure Zero-RL tabula-rasa mode (no BC/distill, skip actor_bc!)
    bool gate_alpha_q_on_calib = false;  // gate alpha_q on fork calibration (never feed random Q)
    bool decay_clip = false;  // VRPO v2 decaying clip (scales clip_lo/hi with lr_ratio, min 0.015)
    bool kl_ema_forward = true;  // EMAgnet Forward-KL KL(pi_ema || pi_theta) default ON
    bool use_muon =
        false;  // Polar-Express / Pion MuonV72 on 2D matrices + Cautious-AdamW on 1D/heads
    bool bf16_ns = false;  // FP32 NS default (false); true => BF16 TensorCore NS
    bool enable_hyperball = false;  // Frobenius-sphere Hyperball projection + Muown on w_sb1/2
    bool dist_q_rank4 =
        false;  // distributional per-action 4-rank PrivQCritic (zero-retrain reprice)
    bool use_q_boost = true;  // Fan & Farina (arXiv:2605.19235) Q-boosted Semi-MDP advantage trace
    bool dr_control_variate =
        false;  // Frontier §4.2 exact zero-bias DR PG (replaces biased alpha_q blend)
    bool fork_apply_dr_contrast = false;  // apply Theorem F2 doubly-robust contrast to actor PG
    bool regret_head =
        false;  // train dedicated zero-mean D(w, a) on paired CRN counterfactual forks
    bool regret_use_for_dr = false;  // feed D_regret into zero-bias DR PG control variate
    bool bc_transfer_to_ema =
        false;  // smooth BC->EMA weight transfer keeping beta_ema+beta_bc const
    // Stage-2C Discrete Multi-Lambda Conditioning ({2.5, 7.4, 8.5, 10.0, 12.0}, 50% on 8.5)
    bool multi_lambda = false;
    bool league_balanced_tables = false;  // opt-in balanced 4x-self/3v1/2v2/1v3 table mix
    // ADR-V72-038 Tier-1 Training Variance Reduction (all default OFF for 100% backwards compat!)
    bool privq_factorization_a = false;  // VR-1B: strip ura_dora & unify live+dead wall U
    bool live_vpi = false;  // VR-1C: live stop-grad V^{pi_theta} baseline in All-Actions DR
    bool unify_trunc_head = false;  // VR-1C: Q_scorer V_exp truncation bootstrap at t=T
    bool qboost_4seat = false;  // VR-1C: 4-seat all-ply Q-Boosting (+[12, W] opp Q-rank4 head)
    bool adaptive_dr_cstar = false;  // VR-1D: lagged-EMA 4-category c*_kappa in DR PG
    bool kuba_baseline = false;  // VR-1D: Kuba optimal discrete baseline in actor DR
    bool fix_qmse_jacobian = false;  // VR-1D: non-vanishing straight-through softmax Jacobian
    // ADR-V72-038 Tier-2 Chance-Luck Variance Reduction (all default OFF for 100% backwards compat!)
    bool aivat_in_rl = false;  // VR-2A: lagged-ridge GPU Tier-0++ chance CV inside actor GAE
    bool cautious_adamw = false;  // Opt-in Cautious-AdamW masking (default false = Clean AdamW)
    bool cautious_wd = false;  // Opt-in Cautious WD (default false = Clean decoupled WD)
    bool skip_actor_value_head =
        true;  // Skip unread Actor ValueHead when separate PrivQCritic is active

    // Hydra 7.3-Mini (+7.4) & Wave-3 Pure Self-Play Mega-Push Extensions (all default-OFF -> v7.2 exact):
    int wire_version = 6;  // 0/6 = v7.2, 7 = v7.3 (auto-set to 7 for 5m/5m_clean/4m/6m)
    int max_events = 0;  // 0 => auto (72 for v6, 96 for v7)
    bool directed_graph_bias = false;  // M4a 24-edge directed graph bias
    bool enable_s3_equiv = false;  // M1 Option S3-C 6x suit symmetry
    bool enable_cand_direct = false;  // M4b FP32 [13, 16] cand_feat skip
    float cand_target_weight = 0.0F;  // M4c [4, W] candidate kyoku-outcome aux weight
    float actor_rank4_weight = -1.0F;  // >=0 => decoupled Actor ValueHead rank4 weight (M4c)
    float actor_hlgauss_weight = -1.0F;  // >=0 => decoupled Actor ValueHead hlgauss weight (M4c)
    float reading_target_weight = 0.0F;  // Actor ReadingTarget aux weight
    float reading_target_end = -1.0F;  // >=0 => cosine anneal reading_target_weight -> end
    float b2_pos_weight = 4.0F;  // positive-class BCE weight on sparse B2 wait/danger
    float dr_p_gate_p0 = 0.0F;  // 0.0 default (Wave-3 verified: >0 starves rare call DR!)
    float q_huber_delta = 0.0F;  // >0 (1.0) => Huber loss on primary q_mse (Tier-A VRPO)
    float critic_l2_init_wd = 0.0F;  // >0 (0.015) => 48h PrivQ L2-Init plasticity guard
    float actor_l2_init_wd = 0.0F;  // >0 (0.005) => optional 48h Actor L2-Init guard
    float v73_new_layer_lr_mult = 1.0F;  // 4.5 => wakes up zero-init v7.3 layers
    float event_gru_dw_lr_mult = 5.0F;  // fan-in-matched LR mult on Event-GRU dw1_w/dw2_w
    float kl_unif_fwd_w[4] = {0.0F, 0.0F, 0.0F, 0.0F};  // win-masked Forward-KL KL(U || pi)
    float kl_unif_power = 0.0F;  // >0 => Ataraxos power-law decay on kl_unif_fwd
    float kl_unif_fwd_scale_end = 1.0F;  // floor scale on kl_unif_fwd
    float kl_riichi_dama_beta = 0.0F;  // conditional tenpai Dama-vs-Riichi KL
    float p_dama_target = 0.25F;
    bool kl_riichi_dama_one_sided = false;
    float clip_power = 0.0F;  // >0 => Ataraxos post-warmup power-law clip decay
    float clip_min = 0.015F;
    float kl_ema_end = -1.0F;  // >=0 => anneal kl_ema_beta -> kl_ema_end
    float kl_ema_power = 0.0F;  // >0 => power-law kl_ema decay
    float wsd_stable_frac = 0.0F;  // >0 (e.g. 0.90) => WSD stable plateau + decay cooldown
    bool enable_edm2_ema = false;  // Rank-0 in-run EDM2 dual power-function EMA trackers
    float edm2_sigma0 = 0.03F;
    float edm2_sigma1 = 0.075F;
    int edm2_start_step = 0;  // resumed step counter for EDM2 power-function schedules
    bool shuffle_mb_ticks = false;  // host-shuffled tick permutation perm_t[0..T-1] for mb>=2
    std::string init_privq_init_ckpt;  // persisted L2-Init W_0 snapshot for PrivQ resume
    std::string init_actor_init_ckpt;  // persisted L2-Init W_0 snapshot for Actor resume
    std::string init_actor_edm2_0_ckpt;  // persisted EDM2 sigma0 tracker for resume
    std::string init_actor_edm2_1_ckpt;  // persisted EDM2 sigma1 tracker for resume
    // Wave-4 Swarm Cleared Upgrades (all default-OFF -> exact v7.3-Mini backwards compat):
    int edm2_snap_every = 0;  // >0 => persist step-tagged EDM2 snapshots for post-hoc synthesis
    int edm2_max_snaps = 16;  // ring cap on persisted EDM2 step snapshots
    float actor_qpub_rank4_weight = 0.0F;  // ABC-1b: on-policy Q_pub rank4 aux head weight
    float actor_qpub_p0 = 0.05F;  // ABC-1b: soft behavior tail gate p0
    float actor_vh_priv_blend = 0.0F;  // ABC-2: 50/50 soft PrivV_ema distill into ActorVH
    bool imag_deal_anti = false;  // VR-3: 68-swap antithetic paired ImagDeal reshuffle
    float actor_gpa_mu_x = 0.0F;  // MRG-2: Smooth GPA outer x-mixing (0 => off)
    float actor_gpa_mu_y = 0.0F;  // MRG-2: Smooth GPA outer y-mixing (0 => off)
    bool use_hbspo = false;  // D2: coupled asymmetric Huber-bounded SPO (mb >= 2)
    float hbspo_eps_mult = 1.4F;  // D2: SPO epsilon multiplier vs PPO clip
    float hbspo_r_max = 2.0F;  // D2: upper ratio clamp for bounded SPO
    float ema_beta_start = -1.0F;  // >=0 => ramp actor ema_beta_start -> ema_beta over ramp gens
    int ema_beta_ramp_gens = 640;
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
    std::uint64_t tv_pend_overflow = 0ULL;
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
    float last_aivat_w_l2 = 0.0F;
    int last_imag_deal_n = 0;
    float last_actor_loss_b1 = 0.0F;
    float last_actor_loss_b2a = 0.0F;
    float last_actor_loss_b2b = 0.0F;
    float last_actor_loss_rk4 = 0.0F;
    float last_actor_loss_hlg = 0.0F;
    float last_actor_grad_norm_a = 0.0F;
    float last_actor_grad_norm_b = 0.0F;
    float last_critic_grad_norm_a = 0.0F;
    float last_critic_grad_norm_b = 0.0F;
    float last_critic_ev = 0.0F;
    float last_critic_bias = 0.0F;
    float last_actor_ema_rel_diff = 0.0F;
    float last_win_take_ratio = 1.0F;
    float last_critic_ev_east = 0.0F;
    float last_critic_ev_south = 0.0F;
    float last_critic_ev_s4 = 0.0F;
    float last_critic_bias_east = 0.0F;
    float last_critic_bias_south = 0.0F;
    float last_critic_bias_s4 = 0.0F;
    float last_ent_disc = 0.0F;
    float last_ent_riichi = 0.0F;
    float last_ent_meld = 0.0F;
    float last_ent_other = 0.0F;
    float last_event_gru_norm = 0.0F;
    bool preempted = false;
};

V72RlSummary run_v72_stage2a_ppo(const V72RlConfig& cfg);

int cmd_ppo_v72(const std::vector<std::string>& args);

}  // namespace hydra3::v72
