#pragma once

#include <cstdint>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

#include "hydra3/v72/v72_config.hpp"

namespace hydra3::v72 {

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
