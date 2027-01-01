"""Utility, regularization, variance-reduction, and eval CLI argument definitions."""

from __future__ import annotations

import argparse

from hydra3_tpu.runtime_env import DEFAULT_V6E_SCOPED_VMEM_KIB as _DEFAULT_SCOPED_VMEM_KIB


def add_vr_and_runtime_args(p: argparse.ArgumentParser) -> None:
    """Add utility, optimizer, VR/fork, eval, and runtime options to `p`."""

    p.add_argument(
        "--utility-mode",
        default="arena",
        choices=("arena", "tenhou", "mean_rank", "chase1", "avoid4"),
    )
    p.add_argument("--lambda-4th", type=float, default=8.5)
    p.add_argument(
        "--entropic-risk-beta",
        type=float,
        default=0.0,
        help=(
            "Optional entropic risk-aversion payoff tilt beta in [-5.0, 5.0] "
            "(0.0 => bit-exact base utility; <0 => stronger 4th-avoidance, >0 => 1st-chasing; "
            "mutually exclusive with --multi-utility-mix)"
        ),
    )
    p.add_argument(
        "--multi-utility-mix",
        type=str,
        default="",
        help=(
            "Optional multi-utility profile mix (e.g. 'arena:0.5,miai_a:0.2,miai_b:0.15,avoid4:0.15'; "
            "empty => single --utility-mode)"
        ),
    )
    p.add_argument(
        "--ctde-priv-u4",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Expose per-seat utility context to CTDE PrivQCritic when --multi-utility-mix is active (default True)",
    )
    p.add_argument("--score-shaping-weight", type=float, default=0.0)
    p.add_argument(
        "--open-win-bonus",
        type=float,
        default=0.0,
        help="Per-kyoku bonus for open (fuuro) agari (0.0 => disabled; Speed-Fuuro exploiter)",
    )
    p.add_argument(
        "--dama-win-bonus",
        type=float,
        default=0.0,
        help="Per-kyoku bonus for closed non-riichi (dama) agari (0.0 => disabled)",
    )
    p.add_argument(
        "--riichi-penalty",
        type=float,
        default=0.0,
        help="Zero-sum actor-only penalty per Riichi declaration (0.0 => disabled; Dama-Sniper exploiter)",
    )
    p.add_argument("--critic-muon-wd", type=float, default=0.03)
    # Optimizer & Regularization (Clean Pure Zero-RL v7.2.1)
    p.add_argument(
        "--opt-mode",
        default="pion",
        choices=("pion", "adamw", "clean_adamw", "cautious_adamw", "muon"),
    )
    p.add_argument(
        "--pion-start-gen",
        type=int,
        default=0,
        help="Gens 1..pion_start_gen use Clean AdamW before handing off to Split Pion (v7.2.1 S1: 256)",
    )
    p.add_argument(
        "--no-muon",
        action="store_true",
        help="Run full-network Clean AdamW across BOTH Region A & B",
    )
    p.add_argument("--adam-beta2", type=float, default=0.95)
    p.add_argument(
        "--event-gru-dw-lr-mult",
        type=float,
        default=5.0,
        help="Fan-in-matched Region-B AdamW LR multiplier on event_gru.dw1_w/dw2_w (default 5.0)",
    )
    p.add_argument(
        "--cautious-adamw",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable Cautious-AdamW gradient sign masking (default False => Clean AdamW)",
    )
    p.add_argument(
        "--cautious-wd",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable Cautious weight decay masking (default False => standard decoupled WD)",
    )
    p.add_argument(
        "--skip-actor-value-head",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip dead unread Actor ValueHead when PrivQCritic is active (default True)",
    )
    p.add_argument(
        "--bf16-ns",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use BF16 NS (default False => FP32)",
    )
    p.add_argument(
        "--enable-hyperball",
        action="store_true",
        help="Radius-preserving Soft-Hyperball constraint on 2D matrices (default False on scratch)",
    )
    p.add_argument(
        "--hyperball-start-gen",
        type=int,
        default=0,
        help="Snapshot target Soft-Hyperball R_l once after hyperball_start_gen (S0-B: 256)",
    )
    p.add_argument(
        "--hyperball-muon-lr-ratio",
        type=float,
        default=4.2,
        help="Region-A Pion LR ratio when Soft-Hyperball is active (default 4.2)",
    )
    p.add_argument("--hyperball-lr-scale", type=float, default=1.0)
    p.add_argument(
        "--adam-wd", type=float, default=0.01, help="Decoupled Region-B Cautious-AdamW weight decay"
    )
    p.add_argument("--critic-wd", type=float, default=0.03)
    p.add_argument(
        "--critic-l2-init-wd",
        type=float,
        default=0.0,
        help=">0 => decoupled L2-Init decay on PrivQCritic toward privq_init.safetensors (exempts w_sb1/2)",
    )
    p.add_argument(
        "--actor-l2-init-wd",
        type=float,
        default=0.0,
        help=">0 => decoupled L2-Init decay on Actor toward actor_init.safetensors",
    )
    p.add_argument(
        "--q-huber-delta",
        type=float,
        default=0.0,
        help=">0 => smooth Huber(delta) on PrivQ Q-MSE & TV Q-MSE (0.0 => exact 0.5*err^2)",
    )
    p.add_argument(
        "--q-rk4-weight",
        type=float,
        default=0.25,
        help="PrivQ distributional rank-4 CE loss weight (default: 0.25)",
    )
    p.add_argument(
        "--q-mse-weight",
        type=float,
        default=1.50,
        help="PrivQ scalar Q-MSE/Huber loss weight (default: 1.50)",
    )
    p.add_argument(
        "--actor-anchor-wd",
        type=float,
        default=0.0,
        help="Explicit actor anchor WD (decoupled from --adam-wd)",
    )
    p.add_argument(
        "--nap-w-out-cap",
        type=float,
        default=0.0,
        help=">0 => SwiGLU-safe NaP 1-sided L2 ball cap on actor scorer.w_out (0.0 => off)",
    )
    p.add_argument(
        "--nap-gamma-decay",
        type=float,
        default=0.0,
        help=">0 => soft RMSNorm gamma_* decay toward 1.0 past --nap-gamma-drift-thr (0.0 => off)",
    )
    p.add_argument(
        "--nap-gamma-drift-thr",
        type=float,
        default=0.03,
        help="RMS drift threshold before NaP RMSNorm gamma decay triggers (default 0.03)",
    )
    p.add_argument(
        "--nap-every",
        type=int,
        default=0,
        help=">0 => periodic NaP 2D trunk Frobenius projection every K gens right before EOG finalize (0 => off)",
    )
    p.add_argument(
        "--nap-target",
        type=str,
        default="actor",
        choices=("actor", "critic", "both"),
        help="Target network(s) for periodic NaP 2D trunk projection (actor | critic | both, default actor)",
    )
    p.add_argument(
        "--nap-shrink-beta",
        type=float,
        default=0.0,
        help="Optional NaP Soft Shrink-and-Perturb beta in [0.0, 1.0) (default 0.0 => deterministic projection)",
    )
    p.add_argument(
        "--nap-start-gen",
        type=int,
        default=0,
        help="Delay periodic NaP norm snapshot & projection until stage_gen > nap_start_gen (default 0)",
    )
    p.add_argument(
        "--singular-clip-every",
        type=int,
        default=0,
        help=">0 => periodic SVD SingularClip every K gens pre-EOG (arXiv:2608.18319, 0 => off)",
    )
    p.add_argument(
        "--singular-clip-cmax",
        type=float,
        default=2.0,
        help="SingularClip upper bound c_max >= 1.0 clamping singular values into [1/c_max, c_max] (default 2.0)",
    )
    p.add_argument(
        "--qboost-4seat", action="store_true", help="Enable 4-seat QBoost head on PrivQCritic"
    )
    # Variance Reduction Pillars (v7.1.1 crn_group=4 & stationary V_GRP)
    p.add_argument(
        "--crn-group", type=int, default=1, choices=(1, 4), help="4 => exact quad wall-luck LOO"
    )
    p.add_argument("--no-crn-loo-shrink", action="store_true")
    p.add_argument(
        "--use-vgrp", action="store_true", help="Enable stationary kyoku-end V_GRP Markov valuation"
    )
    p.add_argument(
        "--vgrp-for-forks",
        action="store_true",
        help="Enable leak-free V_GRP valuation on kyoku-stop fork leaves without changing online GAE/VR-2",
    )
    p.add_argument(
        "--vgrp-min-round",
        type=int,
        default=0,
        help="Minimum grand_kyoku round (0..15) for online GAE V_GRP truncation (e.g. 7 => South-4 only)",
    )
    p.add_argument(
        "--vgrp-ckpt",
        default="",
        help=(
            "Path to H3GRP2 binary (empty => auto-detect vgrp_h3grp2_v2_21m_s1.bin for 21m "
            "in /content/assets and v7/v7.2/assets before vgrp_h3grp2.bin)"
        ),
    )
    p.add_argument("--vgrp-blend", type=float, default=1.0)
    # Production Critic Signal, Replay, & Flat-Pool Stratified Bernoulli G1-TV
    p.add_argument("--critic-replay-gens", type=int, default=4)
    p.add_argument("--critic-replay-passes", type=int, default=1)
    p.add_argument(
        "--s3-privq-replay",
        action="store_true",
        help="Option S3-B: multi-view online S_3 suit symmetry on PrivQ training/replay passes",
    )
    p.add_argument("--fork-max-count", type=int, default=256)
    p.add_argument("--fork-horizon", type=int, default=16)
    p.add_argument(
        "--fork-waves",
        type=int,
        default=8,
        help="Number of rollout waves across horizon to sample CRN fork roots (e.g. 9 for P=72)",
    )
    p.add_argument("--fork-pair-weight", type=float, default=0.25)
    p.add_argument(
        "--fork-start-gen",
        type=int,
        default=0,
        help="Delay CRN forks until gen >= fork_start_gen (0 => immediate)",
    )
    p.add_argument(
        "--fork-ramp-gens",
        type=int,
        default=0,
        help="Linearly ramp fork loss weight over fork_ramp_gens after fork_start_gen (0 => instant)",
    )
    p.add_argument(
        "--fork-min-critic-ev",
        type=float,
        default=0.0,
        help="Gate CRN forks on rolling critic explained variance >= threshold (0.0 => off)",
    )
    p.add_argument(
        "--fork-ban-rii-dama",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Ban Riichi on continuation plies of tenpai-preserving Dama CRN fork branches (default False; True biases Dama down by -902 pts/ky)",
    )
    p.add_argument(
        "--use-q-boost",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use Q_priv Q-boosting in Semi-MDP GAE (default True; --no-use-q-boost uses pure state-value V_head GAE)",
    )
    p.add_argument(
        "--critic-rollout-weight",
        type=float,
        default=1.0,
        help="Weight on rollout critic slab once TV ring is active (default 1.0; 0.0 skips self-bootstrapped rollout critic and trains 100%% on TV terminals)",
    )
    p.add_argument(
        "--tv-every-mb",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Run TV terminal critic update on every critic (epoch, minibatch), not only the final minibatch (default False)",
    )
    p.add_argument(
        "--tv-uniform-train",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Capture training TV ring uniformly at p=tv_c_train with zero stratification skew (default False)",
    )
    p.add_argument(
        "--cand-target-stop-grad",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Stop-gradient CandidateTarget head before policy EditScorer trunk (default False)",
    )
    p.add_argument("--tv-critic-slots", type=int, default=4)
    p.add_argument("--tv-critic-cap", type=int, default=16384)
    p.add_argument("--tv-batch-size", type=int, default=2048)
    p.add_argument("--tv-min-fill", type=int, default=2048)
    p.add_argument("--tv-critic-weight", type=float, default=0.25)
    p.add_argument("--tv-critic-passes", type=int, default=1)
    p.add_argument(
        "--tv-p-calib",
        type=float,
        default=0.0075,
        help="Constant Bernoulli p on 1/8 held-out lanes",
    )
    p.add_argument(
        "--tv-c-train",
        type=float,
        default=0.0012,
        help="Stratified Bernoulli base c_tv on training lanes (CUDA parity w in [1,8])",
    )
    # Inline fast TPU H2H eval & checkpointing
    p.add_argument("--eval-every", type=int, default=320)
    p.add_argument("--eval-quads-per-dir", type=int, default=256)
    p.add_argument("--eval-seed", type=int, default=81000)
    p.add_argument("--indep-dir-seeds", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--save-every", type=int, default=160)
    p.add_argument(
        "--pin-resume-gens",
        type=str,
        default="",
        help=(
            "Comma-separated positive gens to pin as immutable full resume_bundle_genXXXXX/ "
            "snapshots via atomic hardlinks/copies (empty => disabled, 0%% overhead)"
        ),
    )
    p.add_argument(
        "--soup-save-every",
        type=int,
        default=0,
        help=(
            "Optional endgame raw actor.latest.genXXXX.safetensors snapshot cadence in gens "
            "for model soup (0 disables)"
        ),
    )
    p.add_argument(
        "--soup-start-frac",
        type=float,
        default=0.75,
        help="Fraction of --gens at which --soup-save-every begins saving endgame actor snapshots",
    )
    # Empirical Zen-4 / Colab TPU v6e-1 WorkPool optimum (16 threads = ~1.25 ms/step while
    # leaving 6 physical Zen-4 cores dedicated to 8.18 MB/tick PJRT H2D DMA + _tv_worker,
    # avoiding 22-thread SMT thrashing; override via --cpu-threads).
    p.add_argument(
        "--cpu-threads",
        type=int,
        default=16,
        help="MahCuTpuPool C++ WorkPool threads (default 16 = Zen-4/Colab v6e-1 rollout optimum)",
    )
    p.add_argument("--seed", type=int, default=301000)
    p.add_argument("--scoped-vmem-kib", type=int, default=_DEFAULT_SCOPED_VMEM_KIB)
    # Wave-9 / VR-2 Algorithmic Flags (unablated regressions OFF by default!)
    p.add_argument(
        "--aivat-in-rl",
        action="store_true",
        help="VR-2: enable 21x21 Correlation-Cholesky AIVAT-in-RL actor CV",
    )
    p.add_argument(
        "--imag-deal-m",
        type=int,
        default=4,
        help="VR-2 Ch20 i.i.d. imaginary opening deals per kyoku (0 disables Ch20; active iff --aivat-in-rl)",
    )
    p.add_argument(
        "--aivat-ridge",
        type=float,
        default=0.002,
        help="VR-2 correlation-matrix Cholesky ridge (exact CUDA default 0.002)",
    )
    p.add_argument(
        "--aivat-ema-beta",
        type=float,
        default=0.85,
        help="VR-2 running Gram EMA decay (exact CUDA default 0.85)",
    )
    p.add_argument(
        "--fork-per-seat-draw-queues",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable call-resilient per-seat draw queues on CRN forks (default True)",
    )
