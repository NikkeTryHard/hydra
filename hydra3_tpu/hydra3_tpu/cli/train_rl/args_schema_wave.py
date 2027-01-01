"""Wave-9, OPD, kickstart, and profiling CLI argument definitions."""

from __future__ import annotations

import argparse


def add_wave9_and_opd_args(p: argparse.ArgumentParser) -> None:
    """Add wave-9, OPD, kickstart, and profiling options to `p`."""

    p.add_argument(
        "--wave9-vr-pack",
        action="store_true",
        help="Enable proven unbiased VR-2 + VR-1/Bet#1 bundle (excludes broken Kuba/K=3/ASI-PPI)",
    )
    p.add_argument(
        "--privq-factorization-a",
        action="store_true",
        help="Enable PrivQ Factorization-A opp-hand encoding",
    )
    p.add_argument(
        "--live-vpi",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="VR-1A: live pi_theta expectation baseline for DR CV",
    )
    p.add_argument(
        "--kuba-baseline",
        action="store_true",
        help="VR-1B: Kuba baseline (auto-disabled under DR!)",
    )
    p.add_argument(
        "--adaptive-dr-cstar",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="VR-1D: TETHER Empirical-Bayes c*_kappa",
    )
    p.add_argument(
        "--fix-qmse-jacobian",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="2C: safe_clamped_st non-vanishing rank4 Jacobian",
    )
    p.add_argument(
        "--unify-trunc-head",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="VR-1C: unify horizon truncation bootstrap with Q_priv",
    )
    p.add_argument(
        "--fork-delta-p",
        action="store_true",
        help="Bet #1: 4D zero-sum delta-p CRN fork supervision",
    )
    p.add_argument(
        "--fork-prism-regime-splits",
        action="store_true",
        help="Stage 2C PRISM 4-regime forced bifurcation splits (Call/Pass, Riichi/Dama, Kan/NoKan)",
    )
    p.add_argument("--fork-delta-p-weight", type=float, default=1.0)
    p.add_argument("--fork-delta-u-weight", type=float, default=0.5)
    p.add_argument(
        "--fork-triangle-k3", action="store_true", help="Bet #1: 3-action triangle (K=3) CRN forks"
    )
    p.add_argument(
        "--fork-stop-at-kyoku",
        action="store_true",
        help="Bet #1: freeze fork lanes at kyoku boundary",
    )
    p.add_argument(
        "--fork-asi-ppi",
        action="store_true",
        help="Bet #2: two-stage cost-aware ASI/PPI Madow PPS forks",
    )
    p.add_argument("--fork-asi-cand-cap", type=int, default=1024)
    p.add_argument("--fork-asi-unif-frac", type=float, default=0.25)
    p.add_argument("--schedule-mode", default="wsd", choices=("cosine", "powerlaw", "wsd"))
    p.add_argument(
        "--wsd-stable-frac",
        type=float,
        default=0.82,
        help="Fraction of post-warmup stage gens held at peak LR under WSD (default 0.82)",
    )
    p.add_argument(
        "--stage-target-gens",
        type=int,
        default=0,
        help="Stage-relative schedule duration in gens (0 => auto max(1, gens - stage_start_gen))",
    )
    p.add_argument(
        "--new-stage",
        action="store_true",
        help="Start a new stage (resets stage-relative WSD clock + ProRL opt/EMA reset; preemption resumes remain bit-exact)",
    )
    p.add_argument(
        "--allow-horizon-extend",
        action="store_true",
        default=False,
        help=(
            "Explicitly authorize extending saved stage_target_gens on non---new-stage resume "
            "(default False: fail closed to prevent silent WSD LR-schedule drift / 5x LR jump)"
        ),
    )
    p.add_argument("--lr-power", type=float, default=0.5)
    p.add_argument("--kl-unif-power", type=float, default=0.3)
    p.add_argument("--adv-spread-filter-q", type=float, default=0.0)
    p.add_argument("--adv-spread-filter-floor", type=float, default=0.0)
    p.add_argument("--adv-spread-min", type=float, default=0.0)
    # Phase 4C Online K=1 On-Policy Distillation (OPD) — 0 overhead when --opd-mode off
    p.add_argument(
        "--opd-mode",
        default="off",
        choices=("off", "1ply", "hybrid_4ply"),
        help="Phase-4C online K=1 OPD mode (off | 1ply | hybrid_4ply)",
    )
    p.add_argument(
        "--allow-biased-1ply-opd",
        action="store_true",
        default=False,
        help="P0-07: opt-in override allowing biased --opd-mode 1ply strictly for unit tests/debugging",
    )
    p.add_argument("--opd-lambda", type=float, default=0.70)
    p.add_argument(
        "--opd-loss-scale",
        type=float,
        default=0.04,
        help="P0-02: advantage-matched global OPD loss scale (default 0.04)",
    )
    p.add_argument(
        "--opd-ts-override-fkl",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="P2-01: enable TS-OPD override Forward-KL weighting on search overrides (default True)",
    )
    p.add_argument("--opd-tau", type=float, default=0.10)
    p.add_argument("--opd-beta-eq", type=float, default=0.02)
    p.add_argument("--opd-c-q", type=float, default=0.45)
    p.add_argument("--opd-hard-margin-thr", type=float, default=1.40)
    p.add_argument("--opd-k-worlds", type=int, default=32)
    p.add_argument("--opd-shortlist-m", type=int, default=4)
    p.add_argument("--opd-rollout-depth", type=int, default=4)
    p.add_argument("--opd-purif-z0", type=float, default=1.25)
    p.add_argument("--opd-max-roots", type=int, default=256)
    p.add_argument("--opd-defensive-anchor-frac", type=float, default=0.15)
    p.add_argument("--bnet-ckpt", default="", help="Optional B-Net v7.3 checkpoint for hybrid_4ply")
    # Stage S3 Periodic-Refresh Semi-Online Buffer-OPD consumer (0 overhead when --opd-buffer-dir "")
    p.add_argument(
        "--opd-buffer-dir",
        default="",
        help="Stage S3 directory containing atomic OpdShardWriter shard_*.npz files (empty => off)",
    )
    p.add_argument(
        "--opd-buffer-batch-size",
        type=int,
        default=512,
        help="Stage S3 Buffer-OPD dense microbatch size per generation (default 512)",
    )
    p.add_argument(
        "--opd-buffer-override-frac",
        type=float,
        default=0.50,
        help="Stage S3 Buffer-OPD override stratification fraction (default 0.50)",
    )
    p.add_argument(
        "--opd-buffer-max-passes",
        type=float,
        default=5.5,
        help="Stage S3 Buffer-OPD per-shard pass retirement cap (default 5.5)",
    )
    p.add_argument(
        "--opd-buffer-anchor-weight",
        type=float,
        default=0.35,
        help="Stage S3 Buffer-OPD non-override anchor SRKL/SKL weight (default 0.35)",
    )
    p.add_argument(
        "--opd-buffer-grad-ratio-target",
        type=float,
        default=0.35,
        help="Stage S3 Buffer-OPD target global RMS ||g_opd|| / ||g_pg|| inside [0.25, 0.50]",
    )
    p.add_argument(
        "--opd-buffer-lr-scale",
        type=float,
        default=1.0,
        help="Stage S3 Buffer-OPD actor LR scale multiplier (default 1.0)",
    )
    # Online Forward-KL Kickstarting (teacher -> fresh random actor; 0 overhead when beta_start == 0)
    p.add_argument(
        "--kickstart-teacher-ckpt",
        type=str,
        default="",
        help="Teacher checkpoint path for online Forward-KL kickstarting (empty => disabled)",
    )
    p.add_argument(
        "--kickstart-beta-start",
        type=float,
        default=0.0,
        help="Initial Forward-KL kickstarting weight beta_0 (0.0 => disabled)",
    )
    p.add_argument(
        "--kickstart-temp",
        type=float,
        default=1.75,
        help="Teacher/student softmax temperature T for online Forward-KL kickstarting (default 1.75)",
    )
    p.add_argument(
        "--kickstart-decay-gens",
        type=int,
        default=1280,
        help="Number of RL gens over which kickstart beta decays to 0.0 (default 1280)",
    )
    p.add_argument(
        "--kickstart-schedule",
        type=str,
        default="linear",
        choices=("linear", "cosine"),
        help="Annealing schedule for online Forward-KL kickstarting beta (linear | cosine)",
    )
    p.add_argument(
        "--kickstart-suppress-kl-ema",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Suppress kl_ema anchor while kickstart_beta > 0 (default True)",
    )
    p.add_argument("--xprof-dir", default="", help="Optional JAX XProf trace output directory")
    p.add_argument("--xprof-start-gen", type=int, default=22)
    p.add_argument("--xprof-end-gen", type=int, default=24)
    p.add_argument(
        "--r12-dashboard-panel",
        type=str,
        default="",
        help="Report #12 fixed internal panel .npz path (empty => dashboard disabled, 0%% overhead)",
    )
    p.add_argument(
        "--r12-dashboard-bc-logits",
        type=str,
        default="",
        help="Optional frozen BC panel logits .npz path for Report #12 dashboard Part (1)/(4)",
    )
    p.add_argument(
        "--r12-dashboard-bc-ckpt",
        type=str,
        default="",
        help="Optional frozen BC actor checkpoint path for Report #12 dashboard reference logits",
    )
    p.add_argument(
        "--r12-dashboard-every",
        type=int,
        default=0,
        help="Periodic generation cadence for Report #12 dashboard cuts (0 => explicit --r12-dashboard-gens only)",
    )
    p.add_argument(
        "--r12-dashboard-gens",
        type=str,
        default="256,512,1024,2048,4096,8192,16384,32768",
        help="Comma-separated explicit generation numbers for Report #12 dashboard cuts",
    )
    p.add_argument(
        "--r12-dashboard-rank-rows",
        type=int,
        default=2048,
        help="Maximum panel rows probed per cut for Part (3) layerwise effective rank and FFN dormancy",
    )
    p.add_argument(
        "--r12-dashboard-credit-audit",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run Part (2) 3-way GAE credit quality & split-half gradient audit on dashboard gens (default True)",
    )
