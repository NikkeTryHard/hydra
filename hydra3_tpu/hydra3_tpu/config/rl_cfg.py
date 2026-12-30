from __future__ import annotations

from dataclasses import dataclass

from .constants import UtilityMode
from .rl_validation import _RlValidationMixin


@dataclass(frozen=True)
class V72RlConfig(_RlValidationMixin):
    """Exact Hydra3 v7.2 Pure Zero-RL hyperparameters (v72_rl.hpp:635-700)."""

    gens: int = 1280
    batch_per_cohort: int = 512
    num_cohorts: int = 2
    horizon: int = 64
    tc_mult: int = 16
    utility_mode: UtilityMode = "arena"
    lambda_4th: float = 8.5
    entropic_risk_beta: float = 0.0
    multi_utility_mix: str = ""
    ctde_priv_u4: bool = True

    # Optimization (Pion / MuonV72 / Clean AdamW / optional Cautious-AdamW + optional Hyperball)
    use_muon: bool = True
    opt_mode: str = "auto"  # "auto", "pion", "muon", "adamw", "clean_adamw", "cautious_adamw"
    cautious_adam_mask: bool = False
    cautious_wd: bool | None = None
    skip_actor_value_head: bool = True
    pion_start_gen: int = 0  # >0 => Clean AdamW warmup for gens 1..pion_start_gen, then Pion
    enable_hyperball: bool = False
    hyperball_start_gen: int = 0  # >0 => snapshot target R_l once after hyperball_start_gen
    hyperball_muon_lr_ratio: float = 4.2  # Region-A Pion LR ratio when Soft-Hyperball is active
    hyperball_lr_scale: float = 0.2
    actor_lr: float = 1.0e-4
    critic_lr: float = 1.0e-4
    critic_lr_exp: float = (
        1.0  # 1.0 => matched critic decay (v7.2.1); 0.5 => legacy two-timescale (actor_ratio^0.5)
    )
    lr_min_ratio: float = 0.25
    lr_warmup_gens: int = 40
    critic_warmup_gens: int = 15
    critic_warmup_lr: float = 0.0
    muon_lr_ratio: float = 3.0
    muon_wd: float = 0.01
    critic_muon_wd: float = 0.03  # <0 => inherit muon_wd; >=0 => PrivQ Region-A WD
    muon_beta1: float = 0.95
    muon_ns_iters: int = 5
    muon_rms_scale: float = 0.2
    muon_bf16_ns: bool = False  # FP32 NS default (eliminates 9.5%-12.6% spiked-RL BF16 error)
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    adam_eps: float = 1.0e-8
    event_gru_dw_lr_mult: float = 5.0  # Fan-in-matched Region-B AdamW LR mult on dw1_w/dw2_w
    actor_anchor_wd: float = 0.0  # Pure Zero-RL anchor decay (--from-scratch => 0.0)
    region_b_wd: float = 0.01  # Decoupled Actor Region-B / full-AdamW WD (--adam-wd)
    critic_wd: float = 0.03
    critic_l2_init_wd: float = (
        0.0  # >0 => decoupled L2-Init decay toward privq_init (exempts w_sb1/2)
    )
    actor_l2_init_wd: float = 0.0  # >0 => decoupled L2-Init decay toward actor_init
    max_grad_norm: float = 0.5
    nap_w_out_cap: float = 0.0  # >0 => SwiGLU-safe NaP 1-sided L2 ball cap on actor scorer.w_out
    nap_gamma_decay: float = 0.0  # >0 => soft RMSNorm gamma_* decay toward 1.0 past drift thr
    nap_gamma_drift_thr: float = 0.03  # RMS drift threshold before NaP gamma decay triggers
    nap_every: int = 0  # >0 => periodic NaP 2D trunk Frobenius projection every K gens pre-EOG
    nap_target: str = "actor"  # "actor" | "critic" | "both"
    nap_shrink_beta: float = 0.0  # [0, 1) => optional Soft Shrink-and-Perturb during NaP
    nap_start_gen: int = 0  # >=0 => delay NaP norm snapshot & projection until stage_gen > start
    singular_clip_every: int = (
        0  # >0 => periodic SVD SingularClip every K gens pre-EOG (arXiv:2608.18319)
    )
    singular_clip_cmax: float = 2.0  # >=1.0 => clamp singular values into [1/c_max, c_max]
    pion_s1_guard_beta: float = (
        0.0  # >0 => 2-step power-iter leading-singular-value guard on w_o/w_down
    )

    # PPO / Coupled-Clipping DR / VRPO
    ppo_epochs: int = 1
    critic_epochs: int = (
        0  # 0 => match ppo_epochs; >0 => independent critic epoch count (CUDA parity)
    )
    num_minibatches: int = 1
    rollout_accum_gens: int = 1
    actor_accum_gens: int = 1  # >1 => accumulate exact 1-step on-policy actor grads across K gens
    clip_lo: float = 0.20
    clip_hi: float = 0.28
    decay_clip: bool = False  # VRPO v2 decaying clip proportional to actor_lr / base_actor_lr
    clip_power: float = 0.0  # >0 => Ataraxos independent post-warmup power-law clip decay
    clip_min: float = 0.015  # Minimum clip floor for decay_clip / clip_power (legacy default 0.015)
    cispo_weight: float = 0.0  # [0, 1] => 0.0 pure PPO/DAPO, 1.0 pure CISPO, (0, 1) blend
    cispo_eps_lo: float = -1.0  # <0 => inherit clip_lo; >=0 => strict (0, 1) CISPO lower clip
    cispo_eps_hi: float = -1.0  # <0 => inherit clip_hi; >=0 => CISPO upper clip
    dual_clip: float = 2.0
    adv_clip: float = 5.0
    adv_fixed_scale: float = 0.0  # >0.0 (e.g. 0.24) => divide adv_td & a_q by fixed physical scale
    dr_control_variate: bool = True
    alpha_q_start: float = 0.0
    alpha_q_end: float = 1.0
    alpha_q_warmup_gens: int = 40
    kl_ema_beta: float = 0.005
    kl_ema_end: float = -1.0  # >= 0.0 => cosine-anneal kl_ema_beta -> kl_ema_end over stage gens
    kl_ema_power: float = (
        0.0  # >0 => Ataraxos post-warmup power-law kl_ema decay (floored at kl_ema_end)
    )
    kl_ema_g0: float = (
        0.0  # >0 (with kl_ema_power > 0) => v8 power-law alpha_0 / (1 + g_post / g_0)^p
    )
    kl_ema_forward: bool = True  # Forward-KL EMAgnet (arXiv:2606.23995); False => legacy Reverse-KL
    kl_ref_frozen_bc: bool = (
        False  # True => permanently lock KL ref to frozen BC ckpt (Reverse-KL only)
    )
    kl_bc_beta: float = 0.0  # Pure Zero-RL
    kl_old_beta: float = 0.0
    max_cohort_kl_rollback: float = (
        0.0  # >0 => rollback actor step & halve LR once when cohort KL exceeds threshold
    )
    # Opt-in KL-Cov / Clip-Cov surgical entropy-collapse guard (Cui et al., May 2025, arXiv:2505.22617).
    # Active iff BOTH kl_cov_frac > 0.0 and kl_cov_coef > 0.0 (0.00% overhead when disabled).
    # Penalty/damping is normalized by pg_denom in actor_minibatch_loss (matching l_pg and l_reg).
    kl_cov_frac: float = 0.0
    kl_cov_coef: float = 0.0
    kl_cov_mode: str = "clip_cov"  # "clip_cov" (1-step PG damping), "ema" (D_KL(pi_ema||pi)), or "old" (multi-mb D_KL(pi_old||pi))
    kl_unif_beta: float = 0.0
    kl_unif_end: float = -1.0
    ent_scale_start: float = 1.0
    ent_scale_end: float = 1.0
    ent_cat_weights: tuple[float, float, float, float] = (4.0e-4, 4.0e-4, 6.0e-4, 2.0e-4)
    # Opt-in win-masked Forward-KL KL(U || pi) per category (disc, riichi, meld, other);
    # bounded non-vanishing gradient (pi_a - 1/K) revives collapsed meld/dama actions (P2-NEW-01).
    kl_unif_fwd_cat_weights: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    kl_unif_fwd_scale_end: float = (
        1.0  # != 1.0 => anneal Forward-KL category multiplier 1.0 -> kl_unif_fwd_scale_end
    )
    # Conditional log-space binary Tenpai-Dama-vs-Riichi FKL (exact 0.0 grad on junk folds/wins)
    kl_riichi_dama_beta: float = 0.0
    p_dama_target: float = 0.25
    kl_riichi_dama_one_sided: bool = (
        False  # True => gate on dama_yaku_live_frac >= 0.5 + one-sided relu(log(p_t) - log_p_d)
    )
    dr_p_gate_p0: float = (
        0.0  # >0 (e.g. 0.05) => symmetric per-action DR weight min(1, p_old_bk / dr_p_gate_p0)
    )
    q_beh_commit_floor: float = (
        0.0  # >0 (e.g. 0.025) => decoupled off-policy q_beh commitment-gate exploration floor
    )

    # Single-Intervention Pure-V PPO & Natural-Gradient RB Gate (Report #5 §§2-5, default OFF)
    single_interv_eps: float = 0.0
    single_interv_eps_cats: tuple[float, float, float, float] | None = None
    single_interv_hazards: tuple[float, float, float, float] = (0.25, 0.25, 0.25, 0.50)
    single_interv_min_gate_mass: float = 0.05
    single_interv_min_arm_prob: float = 1.0e-4
    single_interv_require_dama_yaku: bool = True
    single_interv_push_late_only: bool = False
    rb_gate_kappa: float = 0.0
    rb_gate_c_scale: float = 0.25
    rb_gate_delta_z_max: float = 0.25

    # GAE / Q-Boosting / CRN Wall-Luck LOO / Stationary Kyoku-End V_GRP
    gamma: float = 1.0
    gae_lambda: float = 0.95
    gae_lambda_critic: float = 1.0
    gae_lam_inter_start: float = 0.98
    gae_lam_inter_end: float = 0.98
    gae_lam_inter_anneal_gens: int = 320
    use_q_boost: bool = True
    score_shaping_weight: float = 0.0
    open_win_bonus: float = (
        0.0  # Per-kyoku bonus for open (fuuro) agari (0.0 => off, zero overhead)
    )
    dama_win_bonus: float = 0.0  # Per-kyoku bonus for closed non-riichi (dama) agari
    riichi_penalty: float = (
        0.0  # Zero-sum actor-only penalty per Riichi decl (0.0 => off; Dama-Sniper exploiter)
    )
    crn_group: int = 1  # 1 = independent games; 4 = 4-lane CRN quads with exact LOO subtraction
    crn_loo_shrink: bool = (
        True  # True = optimal clipped cov/var shrinkage in [0, 1]; False = exact 1.0 LOO
    )
    use_vgrp: bool = False  # Stationary kyoku-end V_GRP bootstrap for GAE & leak-free kyoku forks
    vgrp_for_forks: bool = (
        False  # Decoupled fork-leaf V_GRP valuation (keeps online rollout GAE/VR-2 pure)
    )
    vgrp_min_round: int = 0  # Minimum grand_kyoku round (0..15) for online GAE V_GRP truncation
    vgrp_ckpt: str = ""  # Optional path to H3GRP1 binary (e.g. v7/v7.1/assets/grp_v71.bin)
    vgrp_blend: float = (
        1.0  # Blend weight for kyoku-end V_GRP (1.0 = full stationary kyoku truncation)
    )

    # Auxiliary & PrivQCritic loss weights
    b1_weight: float = 0.10
    b2_weight: float = 0.05
    b2_pos_weight: float = 4.0  # Positive-class BCE weight for sparse b2_wait/b2_danger targets
    rank4_weight: float = 0.25
    hlgauss_weight: float = 0.15
    actor_rank4_weight: float = -1.0
    actor_hlgauss_weight: float = -1.0
    cand_target_weight: float = 0.0
    q_rk4_weight: float = 0.25
    q_mse_weight: float = 1.50
    q_huber_delta: float = 0.0  # >0 => smooth Huber(delta) on Q MSE (0.0 => exact 0.5 * err^2)
    fork_pair_weight: float = 0.25
    regret_head: bool = False
    regret_weight: float = 1.0
    regret_huber_delta: float = 1.0
    regret_gauge_weight: float = 0.05
    privq_tql_attn_ent_beta: float = (
        0.0  # TQL attention-entropy control weight on PrivQ L2..L5 (arXiv:2602.01439v1)
    )
    privq_tql_attn_ent_target: float = 0.45  # Target normalized attention entropy H_l / ln(39)
    privq_tql_batch_size: int = 64  # Subsample batch size for pure-JAX PrivQ TQL probe
    reading_target_weight: float = (
        0.0  # Actor ReadingTarget aux head loss weight (zero inference cost)
    )
    reading_target_end: float = (
        -1.0  # >= 0.0 => cosine-anneal reading_target_weight -> reading_target_end over stage gens
    )

    # EMA
    ema_beta: float = 0.995
    eval_ema_beta: float = 0.0  # >0.0 (e.g. 0.996) => decoupled slow eval/checkpoint EMA
    privq_ema_beta: float = 0.95
    ref_reset_every: int = 0
    ref_reset_early_every: int = 0
    ref_reset_early_until_gen: int = 0
    enable_edm2_ema: bool = False  # EDM2 dual power-function EMA profiles (arXiv:2312.02696)
    edm2_sigmas: tuple[float, ...] = (0.05, 0.10)
    edm2_snap_every: int = 0  # MRG-0: >0 => persist step-tagged EDM2 snapshots for post-hoc synth
    edm2_max_snaps: int = 16  # MRG-0: ring cap on step-tagged EDM2 snapshots

    # Wave-4 Swarm Cleared Upgrades (all default-OFF => 100% bit-identical to A1c..A5 when unset)
    # ABC-1b / ABC-2: Zero-eval-tax Actor-Critic coupling
    actor_qpub_rank4_weight: float = 0.0  # >0 (e.g. 0.05) => ABC-1b Q_pub_rank4 off w_head_8[1:5]
    actor_qpub_p0: float = 0.05  # Soft behavior tail gate min(1, pi_old / p0)
    actor_qpub_mode: str = "beh_p0"  # "beh_p0" (Rao-Blackwellized) | "taken_only"
    actor_vh_priv_blend: float = 0.0  # >0 (e.g. 0.50) => ABC-2 soft PrivV_ema blend into ActorVH
    # VR-3: Strictly zero-bias variance/luck reduction stack (A6a / A6b / A6c)
    imag_deal_anti: bool = (
        False  # 68-swap antithetic paired opening-deal reshuffle (M=8 -> M_eff~11)
    )
    aivat_v28: bool = False  # Pruned collinear 7d/Mr + 9 O(37) Red-5/shanten-neutral/genbutsu cols
    aivat_use_vgrp: bool = False  # Strictly G^-_k-measurable H3GRP2 dV_grp/d_pts Oorasu Jacobian
    aivat_vgrp_ckpt: str = ""  # Optional path to H3GRP2 binary for aivat_use_vgrp
    aivat_oos_shrink: bool = False  # Split lagged OOS shrinkage gate (gamma_chance vs gamma_state)
    vr3_opp_cv_4cat: bool = False  # 4-category joint score-weighted opp_cv inside VR-2 Ridge
    vr3_otb_baseline: bool = False  # Opt-in OTB (2602.07078) post-scan state/Kuba baseline
    draw_cv37_weight: float = 0.0  # >0 (e.g. 0.25) => A6c DrawCV-37 detached next-draw CV head
    draw_cv37_lr_mult: float = 2.0  # Region-B LR mult on detached DrawCV-37 head
    # D3: South-3/4 Oorasu start-state replay (non-heldout lanes, crn_group == 1)
    s34_reset_prob: float = 0.0  # >0 (e.g. 0.50) => seed completed non-heldout lanes from S3/4 pool
    s34_archive_cap: int = 8192
    # MRG-2: Smooth GPA outer Nesterov momentum wrapping Pion (arXiv:2512.17131 Eq. 12)
    actor_gpa_mu_x: float = (
        0.0  # >0 (e.g. 0.9866) => Smooth GPA active iff both mu_x, mu_y in (0,1)
    )
    actor_gpa_mu_y: float = 0.0  # >0 (e.g. 0.65)
    # D2: Coupled asymmetric Huber-bounded SPO (mb >= 2) + dynamic ema_beta ramp
    use_hbspo: bool = False
    hbspo_eps_mult: float = 1.4
    hbspo_r_max: float = 2.0
    ema_beta_start: float = -1.0  # >=0 (e.g. 0.9606) => ramp actor ema_beta_start -> ema_beta
    ema_beta_ramp_gens: int = 640

    # Post-Round-2.5 Production Features (Replay, Frozen League, CRN Forks, G1-TV)
    critic_replay_gens: int = 0  # 0 = off; 4..8 = on-HBM shuffled critic replay ring
    critic_replay_passes: int = 1  # Active iff critic_replay_gens > 0 (v7.2.1 1/1 critic)
    s3_privq_replay: bool = (
        False  # Option S3-B: multi-view online S_3 suit symmetry on PrivQ pass/replay
    )
    frozen_league_frac: float = (
        0.0  # 0.0 = pure self-play; 0.25 = 1/4 frozen opponent seat (Commit-A)
    )
    league_table_mix: tuple[float, float, float, float] | None = (
        None  # (4x-self, 3v1, 2v2, 1v3) hanchan mix
    )
    league_rotate_gens: int = (
        64  # Gens between drain-gated PFSP cohort opponent slot draws (drains at term_done)
    )
    league_pfsp_mode: str = "adaptive"  # "adaptive" (EB-shrunk PL120 hard-first) or "static"
    league_mixed_table_frac: float = 0.50
    league_pfsp_prior_n: float = 50.0
    league_pfsp_eff_n_cap: float = 600.0
    league_pfsp_t_pl: float = 5.5
    league_pfsp_power: float = 3.0
    league_pfsp_c_ucb: float = 0.25
    league_pfsp_lam_shor_start: float = 0.75
    league_pfsp_lam_shor_end: float = 0.95
    league_min_anchor_weight: float = 0.04
    league_min_dynamic_weight: float = 0.0
    league_deficit_draw_prob: float = 0.50
    fork_max_count: int = 0  # 0 = off; 256 = rollout-wide cross-kyoku CRN paired forks (Commit-B+E)
    fork_horizon: int = 16  # Continuation steps per fork branch
    fork_waves: int = 8  # Number of rollout waves across horizon to sample fork roots
    fork_start_gen: int = 0
    fork_ramp_gens: int = 0
    fork_min_critic_ev: float = 0.0
    fork_ban_rii_dama: bool = False
    critic_rollout_weight: float = (
        1.0  # Weight on rollout critic slab once TV is active (0.0 => pure TV terminal critic!)
    )
    tv_every_mb: bool = False  # Run TV terminal critic grad on every (ep, mb), not just last mb
    tv_uniform_train: bool = (
        False  # Uniform p=c_tv training ring capture (zero stratification skew)
    )
    cand_target_stop_grad: bool = False  # Stop-grad CandidateTarget before EditScorer trunk
    tv_critic_slots: int = 0  # 0 = off; 4 = G1-TV pending snapshots/lane (1 unif + 3 priority)
    tv_critic_cap: int = 16384  # Verified terminal ring capacity in host RAM
    tv_batch_size: int = 2048  # Fixed TV microbatch size, strictly decoupled from pack_steps!
    tv_min_fill: int = 2048  # Fixed TV activation threshold, strictly decoupled from pack_steps!
    tv_critic_weight: float = 0.25  # Co-accumulated gradient weight before optimizer
    tv_critic_passes: int = 1  # Co-accumulated microbatches per critic minibatch
    tv_p_calib: float = 0.0075  # Held-out (g&7)==0 constant-p horizon-independent Bernoulli rate
    tv_c_train: float = (
        0.0012  # Training stratified Bernoulli base rate p_t = min(1, c_tv * w_t), w in [1,8]
    )

    # Wave-9 Algorithmic Breakthrough Pack (VR-1 Core + Bet #1 4D Δp Fork + Ataraxos §2.3/§2.4)
    privq_factorization_a: bool = False
    live_vpi: bool = False
    kuba_baseline: bool = False
    adaptive_dr_cstar: bool = False
    fix_qmse_jacobian: bool = False
    unify_trunc_head: bool = False
    fork_delta_p: bool = False
    fork_prism_regime_splits: bool = False
    fork_delta_p_weight: float = 1.0
    fork_delta_u_weight: float = 0.5
    fork_triangle_k3: bool = False
    fork_stop_at_kyoku: bool = False
    fork_asi_ppi: bool = False
    fork_asi_cand_cap: int = 1024
    fork_asi_unif_frac: float = 0.25
    schedule_mode: str = "cosine"  # "cosine", "powerlaw", or "wsd"
    stage_start_gen: int = 0  # Stage-relative WSD clock start gen (P2-08)
    stage_target_gens: int = 0  # Stage-relative WSD duration (0 => fall back to gens)
    wsd_stable_frac: float = 0.82  # Fraction of post-warmup WSD stage held at peak LR
    lr_power: float = 0.5
    kl_unif_power: float = 0.3
    adv_spread_filter_q: float = (
        0.0  # 0.0 => disabled; e.g. 0.50 => mask bottom 50% S_spread in l_pg ONLY
    )
    adv_spread_filter_floor: float = 0.0  # weight floor for masked states (0.0 or 0.1)
    adv_spread_min: float = 0.0

    # VR-2 21x21 Correlation-Cholesky AIVAT-in-RL + Opening-Deal Reshuffle + Per-Seat Fork Queues
    aivat_in_rl: bool = False
    imag_deal_m: int = 4  # 0 disables Ch 20 opening-deal reshuffle; active iff aivat_in_rl=True
    aivat_ridge: float = 0.002  # Exact CUDA v72_solve_vr2_ridge_corr default correlation ridge
    aivat_ema_beta: float = 0.85  # Exact CUDA v72_rl_trainer.cu Gram EMA decay
    aivat_max_abs_w: float = 4.0  # Exact CUDA v72_solve_vr2_ridge_corr weight clamp
    fork_per_seat_draw_queues: bool = True  # Call-resilient per-seat draw queues on CRN forks

    # Phase 4C Online K=1 On-Policy Distillation (OPD) — 0 overhead when opd_mode == "off"
    opd_mode: str = "off"  # "off", "1ply", or "hybrid_4ply"
    allow_biased_1ply_opd: bool = (
        False  # P0-07: opt-in guard for biased 1ply OPD (tests/debug only)
    )
    opd_ts_override_fkl: bool = True  # Optional TS-OPD override Forward-KL knob
    opd_lambda: float = 0.70  # Hard-turn blend: (1-lam)*DR-PPO + lam*w_surp*(0.85 SRKL + 0.15 SKL)
    opd_loss_scale: float = (
        0.04  # P0-02: advantage-matched OPD loss scale (||g_opd|| / ||g_pg|| in [0.3, 1.0])
    )
    opd_tau: float = 0.10  # Dual-KL God Equation tau_opd
    opd_beta_eq: float = 0.02  # Dual-KL equilibrium anchor beta_eq
    opd_c_q: float = 0.45  # Dual-KL God Equation c_q multiplier
    opd_hard_margin_thr: float = 1.40  # Strictly public VoI top-2 logit margin threshold
    opd_k_worlds: int = 32  # Belief-sampled worlds per hard root in hybrid_4ply
    opd_shortlist_m: int = 4  # Stage-2 shortlist width in hybrid_4ply
    opd_rollout_depth: int = 4  # Stage-2 paired-CRN rollout depth in hybrid_4ply
    opd_purif_z0: float = 1.25  # Obscuro soft margin purification welch_z0
    opd_max_roots: int = 256  # Hard-root cap per generation in hybrid_4ply
    opd_defensive_anchor_frac: float = 0.15  # Minimum defensive anchor fraction during OPD
    opd_srkl_weight: float = 0.85  # Skew Reverse KL weight
    opd_skl_weight: float = 0.15  # Skew Forward KL weight
    opd_skew_alpha: float = 0.10  # Skew KL mixture alpha
    bnet_ckpt: str = ""  # Optional B-Net v7.3 checkpoint path for hybrid_4ply

    # Stage S3 Periodic-Refresh Semi-Online Buffer-OPD consumer knobs (0 overhead when dir == "")
    opd_buffer_dir: str = ""
    opd_buffer_batch_size: int = 512
    opd_buffer_override_frac: float = 0.50
    opd_buffer_max_passes: float = 5.5
    opd_buffer_anchor_weight: float = 0.35
    opd_buffer_grad_ratio_target: float = 0.35
    opd_buffer_lr_scale: float = 1.0

    # Stage S4 Zero-Init v7.3 wire & new-layer LR warmup knobs (0 overhead when wire_version == 6)
    wire_version: int = 6
    packed_tok_pub: bool = False  # Opt-in Wave-145 bit-packed tok_pub wire (wire_version in (6, 8))
    v73_new_layer_lr_mult: float = 1.0
    v73_new_layer_warmup_gens: int = 320

    # Frontier Looped Transformer RLTT self-distillation & tied-core Muon LR scaling (default-OFF)
    core_muon_lr_mult: float = 0.0  # 0.0 => auto 1/sqrt(rec_loops) when looped, else 1.0
    loop_kd_weight: float = (
        0.0  # >0 => RLTT intermediate loop self-distillation KL(sg(pi^K) || pi^k)
    )

    # Online Forward-KL Kickstarting from frozen Hydra 7.1.1 teacher (0 overhead when off)
    kickstart_teacher_ckpt: str = ""
    kickstart_beta_start: float = 0.0
    kickstart_temp: float = 1.75
    kickstart_decay_gens: int = 1280
    kickstart_schedule: str = "linear"  # "linear" or "cosine"
    kickstart_suppress_kl_ema: bool = True
