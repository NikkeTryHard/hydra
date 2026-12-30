"""Model, checkpoint, data, and league CLI argument definitions."""

from __future__ import annotations

import argparse

from hydra3_tpu.cli.train_rl.ckpt_resume import _PRESET_CHOICES
from hydra3_tpu.config import READOUT_MODE_EDIT, READOUT_MODE_PER_TILE


def add_model_and_league_args(p: argparse.ArgumentParser) -> None:
    """Add architecture, checkpoint, data, and league options to `p`."""

    p.add_argument("--preset", default="14m", choices=_PRESET_CHOICES)
    p.add_argument(
        "--privq-preset",
        type=str,
        default="",
        help=(
            "Optional independent V72ModelConfig preset for PrivQCritic "
            "(empty => match --preset; enables asymmetric Actor/PrivQ configs)."
        ),
    )
    p.add_argument(
        "--no-event-gru",
        action="store_true",
        default=False,
        help="Disable Event-GRU on Actor and PrivQCritic for 1-var ablations on any preset.",
    )
    p.add_argument(
        "--s3-equiv",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override preset Option S3-C exact 6x suit-equivariance on Actor and PrivQCritic (default: inherit preset).",
    )
    p.add_argument(
        "--directed-graph-bias",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override preset 24-edge directed S_3-equivariant attention graph bias (default: inherit preset).",
    )
    p.add_argument(
        "--enable-boardmix",
        action="store_true",
        default=False,
        help="Enable suit-equivariant 4-stage BoardMix(C=64) stem enhancer.",
    )
    p.add_argument(
        "--cand-direct",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override preset 208-param FP32 direct cand_feat linear bypass in Actor EditScorer (default: inherit preset).",
    )
    p.add_argument(
        "--critic-perm24",
        action="store_true",
        default=False,
        help="Replace PrivQ ValueHead rank4 [16, W] with standalone 24-perm Birkhoff head [24, W] (doubly-stochastic marginals + 24-way joint terminal CE).",
    )
    p.add_argument(
        "--critic-assign4x4",
        action="store_true",
        default=False,
        help=(
            "Enable opt-in 4x4 permanent assignment-family terminal critic on existing PrivQ "
            "critic.{w,b}_rank4 head (Lean 4 Thm 90; zero new params; mutually exclusive with "
            "--critic-perm24)."
        ),
    )
    p.add_argument(
        "--retro-event-pool",
        action="store_true",
        default=False,
        help="Enable Breakthrough #4 Retrospective Event Pooling on Event-GRU tile tokens 0..33.",
    )
    p.add_argument(
        "--retro-event-residual",
        action="store_true",
        default=False,
        help=(
            "Enable Report #5 §§7.1-7.2 residual retro_alpha + right-censoring C_f * w_censor "
            "Retrospective Event Pooling on Event-GRU tile tokens 0..33 (exact 0.0 step-0 warm-start)."
        ),
    )
    p.add_argument(
        "--readout-mode",
        default="auto",
        choices=("auto", READOUT_MODE_EDIT, READOUT_MODE_PER_TILE),
        help=(
            "Actor action readout head: 'auto' infers from --init-actor/resume checkpoint "
            "(defaulting to 'edit_scorer' from scratch), or explicit 'edit_scorer'/'per_tile'."
        ),
    )
    p.add_argument(
        "--readout-tile-slots",
        type=int,
        default=20,
        choices=(16, 20),
        help="Per-tile readout slot count K_tile when readout_mode='per_tile' (16 or 20).",
    )
    p.add_argument(
        "--scorer-pre-rmsnorm",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Apply parameter-free RMSNorm on Actor EditScorer pre-L1 features "
            "(default: auto-inherit from --init-actor/--resume-dir, else False; "
            "incompatible with --readout-mode per_tile)."
        ),
    )
    p.add_argument(
        "--scorer-fp32-head",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Compute Actor EditScorer L2/output head in FP32 with valid-logit centering "
            "(default: auto-inherit from --init-actor/--resume-dir, else False; "
            "incompatible with --readout-mode per_tile)."
        ),
    )
    p.add_argument(
        "--wire-version",
        type=int,
        default=None,
        choices=(6, 7, 8),
        help=(
            "Override preset observation/event wire version: 6=v7.2 (72 events), "
            "7=v7.3 (96 events + tok_ext/cand_feat), or 8=v6_ext16 (72 events + 16-col S3-equiv tok_ext)."
        ),
    )
    p.add_argument(
        "--packed-tok-pub",
        action="store_true",
        default=False,
        help=(
            "Opt-in Wave-145 bit-packed public token wire (tok_tile_u32 + tok_meta_u16, "
            "3.38x smaller H2D & -2.48 GB TPU HBM; requires --wire-version in (6, 8))."
        ),
    )
    p.add_argument(
        "--v73-new-layer-lr-mult",
        type=float,
        default=1.0,
        help="Initial LR multiplier for the 4 v7.3 zero-init tensors (linearly decays to 1.0 over warmup gens)",
    )
    p.add_argument(
        "--v73-new-layer-warmup-gens",
        type=int,
        default=320,
        help="Stage generations over which --v73-new-layer-lr-mult linearly decays to 1.0",
    )
    p.add_argument(
        "--v73-scratch-init",
        action="store_true",
        default=False,
        help="Use native non-zero scratch init (instead of warm-start zero-init) for the 4 v7.3 layers on --from-scratch runs",
    )
    p.add_argument("--backend", default="tier2", choices=("xla", "tier15", "tier2"))
    p.add_argument("--tables-dir", required=True, help="Path to mahcu/assets")
    p.add_argument(
        "--out-dir", required=True, help="Output directory for metrics, alerts, evals, checkpoints"
    )
    p.add_argument("--init-actor", default="", help="Initial actor F32 safetensors")
    p.add_argument("--init-privq", default="", help="Initial privq F32 safetensors")
    p.add_argument("--init-actor-ema", default="", help="Optional separate actor EMA safetensors")
    p.add_argument("--init-privq-ema", default="", help="Optional separate privq EMA safetensors")
    p.add_argument(
        "--init-eval-ema", default="", help="Optional separate decoupled eval EMA safetensors"
    )
    p.add_argument(
        "--init-actor-opt", default="", help="Optional actor optimizer state safetensors"
    )
    p.add_argument(
        "--init-privq-opt", default="", help="Optional privq optimizer state safetensors"
    )
    p.add_argument(
        "--resume-dir",
        default="",
        help="Preemption-proof resume directory (overrides init-* / start-gen)",
    )
    p.add_argument(
        "--from-scratch",
        action="store_true",
        help="Pure Zero-RL from random init (start with empty league_pool; never pin Gen-0 weights)",
    )
    p.add_argument(
        "--league-ckpt", default="", help="Frozen anchor opponent safetensors (e.g. zero_rl_s1_14m)"
    )
    p.add_argument(
        "--league-ckpts",
        default="",
        help="Optional comma-separated multi-anchor style opponent safetensors list",
    )
    p.add_argument(
        "--league-opp-weights",
        type=str,
        default="",
        help=(
            "Optional comma-separated non-negative finite floats (one per --league-ckpts entry); "
            "when non-empty, normalizes to sum 1.0 and overrides PFSP weights"
        ),
    )
    p.add_argument(
        "--league-anchor-weight",
        type=float,
        default=-1.0,
        help="Total PFSP probability mass for pinned anchors (<0 => 0.65 if >=2 anchors else 0.35)",
    )
    p.add_argument(
        "--eval-ref-ckpt",
        default="",
        help="Explicit pinned evaluation reference safetensors (excluded from league_pool)",
    )
    p.add_argument(
        "--eval-ref-label",
        default="",
        help="Optional ClearML opp_type label for inline H2H eval (empty => auto: champ_h2h / gen0_ref_h2h / s1_h2h)",
    )
    p.add_argument("--frozen-league-frac", type=float, default=0.375)
    p.add_argument(
        "--league-table-mix",
        default="",
        help="4self,3v1,2v2,1v3 mix (empty => respect --frozen-league-frac; never silently override 0.0)",
    )
    p.add_argument("--league-rotate-gens", type=int, default=24)
    p.add_argument(
        "--league-pfsp-mode",
        default="adaptive",
        choices=("adaptive", "static"),
        help="PFSP opponent weighting mode: adaptive SHOR-PSRO/AlphaStar PFSP or static recency",
    )
    p.add_argument("--league-mixed-table-frac", type=float, default=0.50)
    p.add_argument("--league-pfsp-prior-n", type=float, default=50.0)
    p.add_argument("--league-pfsp-eff-n-cap", type=float, default=600.0)
    p.add_argument("--league-pfsp-t-pl", type=float, default=5.5)
    p.add_argument("--league-pfsp-power", type=float, default=3.0)
    p.add_argument("--league-pfsp-c-ucb", type=float, default=0.25)
    p.add_argument("--league-pfsp-lam-shor-start", type=float, default=0.75)
    p.add_argument("--league-pfsp-lam-shor-end", type=float, default=0.95)
    p.add_argument("--league-min-anchor-weight", type=float, default=0.04)
    p.add_argument("--league-min-dynamic-weight", type=float, default=0.0)
    p.add_argument(
        "--league-anchor-relax-pl",
        type=float,
        default=25.0,
        help="Anchor PL120 threshold above which adaptive PFSP relaxes pinned anchor mass (default 25.0)",
    )
    p.add_argument(
        "--league-anchor-weight-floor",
        type=float,
        default=0.40,
        help="Minimum pinned anchor probability mass after adaptive PFSP relaxation (default 0.40)",
    )
    p.add_argument("--league-deficit-draw-prob", type=float, default=0.50)
    p.add_argument("--league-snapshot-every", type=int, default=160)
    p.add_argument("--league-max-pool", type=int, default=8)
    p.add_argument(
        "--league-min-gen",
        type=int,
        default=320,
        help=(
            "Minimum gen before admitting self-play snapshots on --from-scratch "
            "(defaults to 1280 when --from-scratch is set without explicit --league-min-gen; "
            "requires win_take_ratio >= 0.85, hero_call_rate <= 0.55, hero_riichi_rate >= 0.15)"
        ),
    )
