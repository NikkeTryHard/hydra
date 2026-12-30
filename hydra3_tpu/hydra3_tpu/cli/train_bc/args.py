"""CLI argument parsing for the Hydra3 Human BC trainer."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from hydra3_tpu.config import PRESETS, READOUT_MODE_EDIT, READOUT_MODE_PER_TILE
from hydra3_tpu.runtime_env import (
    DEFAULT_V6E_SCOPED_VMEM_KIB as _DEFAULT_SCOPED_VMEM_KIB,
)


def _split_dir_args(items: Sequence[str] | None) -> list[str]:
    out: list[str] = []
    if not items:
        return out
    for raw in items:
        for tok in str(raw).split(","):
            s = tok.strip()
            if s:
                out.append(s)
    return out


def _parse_profile_steps(spec: str) -> tuple[int, int] | None:
    s = str(spec).strip()
    if not s:
        return None
    parts = [tok.strip() for tok in s.split(",") if tok.strip()]
    if len(parts) != 2:
        raise ValueError(f"--profile-steps expects 'start,end' (e.g. '20,26'), got {spec!r}")
    start_s, end_s = int(parts[0]), int(parts[1])
    if start_s < 1 or end_s < start_s:
        raise ValueError(f"--profile-steps requires 1 <= start <= end, got {(start_s, end_s)}")
    return (start_s, end_s)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Hydra3 v7.2/v7.3/v7.4 Human BC Trainer on TPU v6e-1")

    # Data & I/O
    p.add_argument("--tables-dir", "--assets-dir", dest="tables_dir", default="mahcu/assets")
    p.add_argument("--train-dirs", "--dirs", dest="train_dirs", nargs="+", default=None)
    p.add_argument("--val-dirs", dest="val_dirs", nargs="+", default=None)
    p.add_argument("--manifest-cache", default="")
    p.add_argument("--out-dir", default="v7/v7.2/runs/bc_tpu_v72")
    p.add_argument(
        "--no-write-exitcode",
        action="store_true",
        default=False,
        help=(
            "Skip writing <out-dir>/train.exitcode in finally: "
            "(used when an outer multi-stage wrapper owns the exit marker)."
        ),
    )
    p.add_argument("--init-actor", default="")
    p.add_argument("--init-privq", default="")
    p.add_argument(
        "--init-privq-from-actor",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Warm-start PrivQ from --init-actor when --init-privq is omitted.",
    )

    # Architecture
    p.add_argument("--preset", "--arch", dest="preset", default="5m_clean", choices=sorted(PRESETS))
    p.add_argument("--critic-preset", "--critic-arch", dest="critic_preset", default="auto")
    p.add_argument("--wire-version", type=int, default=None, choices=(6, 7, 8))
    p.add_argument("--max-events", type=int, default=0, help="0=auto (72 v6/v8, 96 v7)")
    p.add_argument("--s3-equiv", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--directed-graph-bias", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--cand-direct", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument(
        "--critic-perm24",
        action="store_true",
        default=False,
        help="Replace PrivQ ValueHead rank4 [16, W] with standalone 24-perm Birkhoff head [24, W].",
    )
    p.add_argument(
        "--critic-assign4x4",
        action="store_true",
        default=False,
        help=(
            "Use 4x4 assignment-family permanent PrivQ ValueHead over critic.{w,b}_rank4 "
            "(Lean 4 Thm 90)."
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
            "Enable residual retro_alpha + right-censoring w_censor Event-GRU pooling "
            "(Report #5 §7.1-7.2)."
        ),
    )
    p.add_argument(
        "--readout-mode",
        default=READOUT_MODE_EDIT,
        choices=(READOUT_MODE_EDIT, READOUT_MODE_PER_TILE),
        help="Actor action readout head: 'edit_scorer' (default) or 'per_tile' (Mikiri shared readout).",
    )
    p.add_argument(
        "--readout-tile-slots",
        type=int,
        default=20,
        choices=(16, 20),
        help="Per-tile readout slot count K_tile when --readout-mode=per_tile (16 or 20).",
    )
    p.add_argument(
        "--augment-mode",
        type=int,
        default=0,
        choices=(0, 1, 2),
        help="0=Off, 1=MpOnly 2x, 2=Ryuuiisou-guarded S3 6x",
    )
    p.add_argument("--privq-factorization-a", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--backend", default="tier2", choices=("tier2", "tier15", "xla"))
    p.add_argument("--scoped-vmem-kib", type=int, default=_DEFAULT_SCOPED_VMEM_KIB)

    # Batch, Prefetcher & Schedule
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument(
        "--privq-batch-size",
        type=int,
        default=2048,
        help=(
            "Dense compacted PrivQ batch size when train_privq and critic_subsample_kyoku are "
            "enabled (<=0 falls back to legacy inline mode)."
        ),
    )
    p.add_argument(
        "--drop-forced",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Drop forced (lc <= 1) zero-gradient rows in training prefetcher (never in val).",
    )
    p.add_argument(
        "--sched-total-steps",
        type=int,
        default=0,
        help="Explicit WSD schedule total steps override (0=auto from --max-steps or corpus).",
    )
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--val-max-decisions", type=int, default=262144)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--val-every", type=int, default=250)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--reservoir-decisions", type=int, default=2097152)
    p.add_argument("--chunk-decisions", type=int, default=65536)
    p.add_argument(
        "--rust-workers",
        type=int,
        default=6,
        help="Rust replay worker threads (default 6; <=0 auto-tunes reserving 6 vCPUs for PJRT + main).",
    )
    p.add_argument(
        "--encode-workers",
        type=int,
        default=10,
        help="C++ feature encode worker threads (default 10; <=0 auto-tunes reserving 6 vCPUs for PJRT + main).",
    )
    p.add_argument("--tenhou-00a9-only", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--critic-subsample-kyoku", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--seed", type=int, default=742026)

    # Optimizer & LR
    p.add_argument("--opt-mode", default="adamw", choices=("adamw", "muon", "pion"))
    p.add_argument("--actor-lr", type=float, default=3.0e-4)
    p.add_argument("--critic-lr", type=float, default=3.0e-4)
    p.add_argument("--lr-min-ratio", type=float, default=0.10)
    p.add_argument("--warmup-frac", type=float, default=0.05)
    p.add_argument("--wsd-stable-frac", type=float, default=0.80)
    p.add_argument("--adam-beta1", type=float, default=0.9)
    p.add_argument("--adam-beta2", type=float, default=0.95)
    p.add_argument("--adam-wd", type=float, default=0.01)
    p.add_argument("--muon-lr-ratio", type=float, default=2.0)
    p.add_argument("--muon-wd", type=float, default=0.01)
    p.add_argument("--muon-beta1", type=float, default=0.95)
    p.add_argument("--muon-bf16-ns", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--critic-wd", type=float, default=0.02)
    p.add_argument("--critic-muon-wd", type=float, default=0.02)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--event-gru-dw-lr-mult", type=float, default=1.0)
    p.add_argument("--ema-beta", type=float, default=0.995)
    p.add_argument("--privq-ema-beta", type=float, default=0.99)

    # Losses
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--b1-weight", type=float, default=0.0)
    p.add_argument("--b2-weight", type=float, default=0.0)
    p.add_argument("--b2-pos-weight", type=float, default=4.0)
    p.add_argument("--cand-target-weight", type=float, default=0.0)
    p.add_argument("--cand-target-stop-grad", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--actor-rank4-weight", type=float, default=0.0)
    p.add_argument("--actor-hlgauss-weight", type=float, default=0.0)

    p.add_argument("--train-privq", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--q-rk4-weight", type=float, default=1.0)
    p.add_argument("--q-mse-weight", type=float, default=0.50)
    p.add_argument("--q-huber-delta", type=float, default=0.0)
    p.add_argument("--critic-rank4-weight", type=float, default=0.50)
    p.add_argument("--critic-hlgauss-weight", type=float, default=0.15)
    p.add_argument(
        "--utility-mode",
        default="arena",
        choices=("arena", "tenhou", "mean_rank"),
    )
    p.add_argument("--uma-lambda", type=float, default=8.5)

    # Profiling & Synthetic Benchmark
    p.add_argument(
        "--profile-steps", default="", help="Optional XProf window 'start,end' (e.g. 20,26)"
    )
    p.add_argument("--synthetic-bench", action="store_true")
    args = p.parse_args(argv)
    if bool(args.critic_perm24) and bool(args.critic_assign4x4):
        raise ValueError("--critic-perm24 and --critic-assign4x4 are mutually exclusive.")
    if (
        float(args.cand_target_weight) > 0.0
        and str(args.readout_mode).strip().lower() == READOUT_MODE_PER_TILE
    ):
        raise ValueError(
            "--cand-target-weight > 0 is incompatible with --readout-mode per_tile "
            "(CandTarget requires EditScorer candidate features)."
        )
    return args
