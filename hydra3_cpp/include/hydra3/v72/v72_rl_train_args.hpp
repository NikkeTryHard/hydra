#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

#include "hydra3/v72/v72_config.hpp"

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

}  // namespace hydra3::v72
