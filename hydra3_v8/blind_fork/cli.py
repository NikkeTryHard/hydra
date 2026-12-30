"""CLI argument parser and entrypoint for blind-fork evaluation subcommands."""

from __future__ import annotations

import argparse

from hydra3_v8.blind_fork.calibrate_sb import run_calibrate_sb
from hydra3_v8.blind_fork.collect import run_collect
from hydra3_v8.blind_fork.common import _VALID_OPP_TYPES
from hydra3_v8.blind_fork.compare import run_compare
from hydra3_v8.blind_fork.diagnose_gap import run_diagnose_gap
from hydra3_v8.joint_dfa_proposal import (
    VALID_JOINT_DFA_MODES,
    VALID_PROPOSAL_MODES,
    VALID_RESAMPLERS,
)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser for `collect`, `compare`, `calibrate-sb`, and `diagnose-gap`."""
    ap = argparse.ArgumentParser(
        description="Hydra3 v8 Offline Blind-Fork Evaluator & Calibration."
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_col, p_cmp, p_cal, p_gap = (
        sub.add_parser("collect"),
        sub.add_parser("compare"),
        sub.add_parser("calibrate-sb"),
        sub.add_parser("diagnose-gap"),
    )
    for p in (p_col, p_cmp, p_cal, p_gap):
        p.add_argument("--cand-ckpt", required=True)
        p.add_argument("--tables", dest="tables_dir", default="mahcu/assets")
        p.add_argument("--wire-version", type=int, default=6, choices=(6, 7, 8))
        p.add_argument("--num-threads", type=int, default=16)

    p_col.add_argument("--opp-type", default="mortal0308", choices=_VALID_OPP_TYPES)
    p_col.add_argument("--opp-ckpt", required=True)
    p_col.add_argument("--out", required=True)
    p_col.add_argument("--games", type=int, default=256)
    p_col.add_argument("--cohort-batch", type=int, default=256)
    p_col.add_argument("--num-roots", type=int, default=2048)
    p_col.add_argument("--inside-frac", type=float, default=0.625)
    p_col.add_argument("--margin-thr", type=float, default=2.0)
    p_col.add_argument("--seed", type=int, default=95000)

    p_cmp.add_argument("--bank", required=True)
    p_cmp.add_argument("--config-a", default="{}")
    p_cmp.add_argument("--config-b", default="{}")
    p_cmp.add_argument("--rollout-ckpts", default="")
    p_cmp.add_argument(
        "--eval-rollout-ckpts",
        default="",
        help="Arm-independent rollout portfolio for H_real grading (defaults to --cand-ckpt).",
    )
    p_cmp.add_argument("--vgrp-ckpt", default="")
    p_cmp.add_argument("--k-eval", type=int, default=16)
    p_cmp.add_argument("--eval-seed", type=int, default=99001)
    p_cmp.add_argument("--margin-thr", type=float, default=2.0)
    p_cmp.add_argument("--max-rollout-ply", type=int, default=256)
    p_cmp.add_argument("--json-out", default="")

    for p in (p_cmp, p_cal, p_gap):
        p.add_argument("--proposal-mode", default="", choices=VALID_PROPOSAL_MODES)
        p.add_argument("--resampler", default="", choices=VALID_RESAMPLERS)
        p.add_argument("--lpl-calib-json", default="")
        p.add_argument("--joint-dfa-mode", default="scarcity_imh", choices=VALID_JOINT_DFA_MODES)

    for p in (p_cmp, p_gap):
        p.add_argument("--bernoulli-ep-tau", type=float, default=0.0)
        p.add_argument("--bernoulli-ep-eta", type=float, default=0.70)
        p.add_argument(
            "--bernoulli-ep-include-tenpai",
            action=argparse.BooleanOptionalAction,
            default=False,
        )

    p_cal.add_argument("--bank", required=True)
    p_cal.add_argument("--infonce-ckpt", required=True)
    p_cal.add_argument("--k-prop", type=int, default=192)
    p_cal.add_argument(
        "--constructive-tenpai", action=argparse.BooleanOptionalAction, default=False
    )
    p_cal.add_argument("--safebayes-eta", type=float, default=None)
    p_cal.add_argument("--safebayes-eps", type=float, default=1.0e-4)
    p_cal.add_argument("--seed", type=int, default=95001)
    p_cal.add_argument("--json-out", default="")

    p_gap.add_argument("--bank", required=True)
    p_gap.add_argument("--config", default="{}")
    p_gap.add_argument("--rollout-ckpts", default="")
    p_gap.add_argument(
        "--eval-rollout-ckpts",
        default="",
        help="Arm-independent rollout portfolio for Stage-1 H_real grading (defaults to --cand-ckpt).",
    )
    p_gap.add_argument("--vgrp-ckpt", default="")
    p_gap.add_argument("--k-eval", type=int, default=16)
    p_gap.add_argument("--seed", type=int, default=95002)
    p_gap.add_argument("--margin-thr", type=float, default=2.0)
    p_gap.add_argument("--max-rollout-ply", type=int, default=256)
    p_gap.add_argument("--run-telescopic", action=argparse.BooleanOptionalAction, default=False)
    p_gap.add_argument("--json-out", default="")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    {
        "collect": run_collect,
        "compare": run_compare,
        "calibrate-sb": run_calibrate_sb,
        "diagnose-gap": run_diagnose_gap,
    }[args.cmd](args)
    return 0
