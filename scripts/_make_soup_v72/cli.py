"""Command-line interface for Hydra3 v7.2 model-soup building."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .checks import compute_basin_diagnostics
from .make_soup import average_v72_checkpoints, run_greedy_soup
from .soup_io import (
    DEFAULT_BASIN_STEP_COS_MAX,
    DEFAULT_MIN_GAIN,
    DEFAULT_SNAPSHOT_GLOB,
    discover_snapshots,
    validate_v72_candidates,
)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Build FP64 uniform or Wortsman greedy model soup for Hydra3 v7.2 checkpoints."
    )
    ap.add_argument("checkpoints", nargs="*", help="Explicit checkpoint paths to soup")
    ap.add_argument(
        "--snapshot-dir", type=Path, default=None, help="Directory to scan for snapshots"
    )
    ap.add_argument(
        "--glob",
        default=DEFAULT_SNAPSHOT_GLOB,
        help=f"Glob within --snapshot-dir (default: {DEFAULT_SNAPSHOT_GLOB})",
    )
    ap.add_argument("--last-n", type=int, default=9, help="Last N matching snapshots to include")
    ap.add_argument("--out", type=Path, default=None, help="Output .safetensors path")
    ap.add_argument(
        "--weights",
        default="",
        help="Optional comma-separated weights (non-negative unless --allow-negative-weights)",
    )
    ap.add_argument(
        "--allow-negative-weights",
        action="store_true",
        help="Allow signed affine weights summing to 1.0 within 1e-6 (e.g. EDM2 synthesis)",
    )
    ap.add_argument(
        "--allow-mixed-ema",
        action="store_true",
        help="Allow mixing checkpoints with differing ema_kind/is_ema metadata",
    )
    ap.add_argument(
        "--allow-eval-ema",
        action="store_true",
        help="Explicitly override the safety ban on souping eval_ema checkpoints",
    )
    ap.add_argument(
        "--renorm-simbav2-rows",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "L2-renormalize critic.w_sb1/critic.w_sb2 rows to unit norm "
            "(default: auto whenever critic.w_sb1/critic.w_sb2 is present with non-zero rows)"
        ),
    )
    ap.add_argument("--greedy", action="store_true", help="Run Wortsman greedy soup selection")
    ap.add_argument(
        "--eval-cmd",
        default="",
        help="Shell command template with {ckpt} and {json_out} placeholders for --greedy",
    )
    ap.add_argument(
        "--min-gain",
        type=float,
        default=DEFAULT_MIN_GAIN,
        help=f"Minimum PL120 gain to accept a greedy candidate (default: {DEFAULT_MIN_GAIN})",
    )
    ap.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Working directory for temporary greedy trial checkpoints (default: <out.parent>/.soup_work)",
    )
    ap.add_argument(
        "--check-distances",
        action="store_true",
        help="Print consecutive rel_l2, raw_param_cos, and step_delta_cos basin diagnostics",
    )
    ap.add_argument(
        "--max-step-delta-cos",
        type=float,
        default=DEFAULT_BASIN_STEP_COS_MAX,
        help=f"Basin gate upper bound on mean_step_delta_cos (default: {DEFAULT_BASIN_STEP_COS_MAX})",
    )
    ap.add_argument(
        "--require-basin-gate",
        action="store_true",
        help="Abort with non-zero exit if step_delta_cos basin gate does not PASS",
    )
    ap.add_argument("--dry-run", action="store_true", help="Validate inputs without writing output")
    ap.add_argument("--json-report", type=Path, default=None, help="Optional JSON summary output")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    paths: list[Path] = [Path(p) for p in args.checkpoints]
    if args.snapshot_dir is not None:
        paths.extend(discover_snapshots(args.snapshot_dir, args.glob, args.last_n))
    if not paths:
        raise SystemExit("Provide explicit checkpoint paths or --snapshot-dir")

    metas, ref_specs = validate_v72_candidates(
        paths,
        allow_mixed_ema=args.allow_mixed_ema,
        allow_eval_ema=args.allow_eval_ema,
    )
    print(
        f"[SOUP-V72] Validated {len(paths)} v7.2 checkpoints "
        f"({len(ref_specs)} tensors, arch={metas[0].get('arch', '?')}, "
        f"ema_kind={metas[0].get('ema_kind', '?')}): {[p.name for p in paths]}",
        flush=True,
    )

    basin_diag: dict[str, Any] | None = None
    if args.check_distances or args.dry_run or args.require_basin_gate:
        basin_diag = compute_basin_diagnostics(paths, max_step_delta_cos=args.max_step_delta_cos)
        for row in basin_diag["pairs"]:
            print(
                f"  [BASIN-PAIR] {row['from']} -> {row['to']}: "
                f"rel_l2={row['rel_l2']:.5f} raw_param_cos={row['raw_param_cos']:.6f}",
                flush=True,
            )
        for row in basin_diag["step_deltas"]:
            print(
                f"  [BASIN-STEP] {row['prev']} -> {row['mid']} -> {row['next']}: "
                f"step_delta_cos={row['step_delta_cos']:+.5f} "
                f"(|d1|={row['prev_delta_l2']:.4f}, |d2|={row['next_delta_l2']:.4f})",
                flush=True,
            )
        mean_c = basin_diag["mean_step_delta_cos"]
        if mean_c is None:
            print(
                f"  [BASIN-GATE] {basin_diag['status']}: {basin_diag['warning']}",
                flush=True,
            )
        else:
            print(
                f"  [BASIN-GATE] {basin_diag['status']} | "
                f"mean_step_delta_cos={mean_c:+.5f} "
                f"(min={basin_diag['min_step_delta_cos']:+.5f}, "
                f"max={basin_diag['max_step_delta_cos']:+.5f}, "
                f"threshold<{basin_diag['threshold']:.2f})",
                flush=True,
            )
            if basin_diag["warning"]:
                print(f"  [BASIN-WARN] {basin_diag['warning']}", flush=True)
        if args.require_basin_gate and not basin_diag["basin_gate_passed"]:
            raise SystemExit(f"Basin gate failed ({basin_diag['status']}): {basin_diag['warning']}")

    if args.dry_run:
        if args.json_report is not None and basin_diag is not None:
            args.json_report.parent.mkdir(parents=True, exist_ok=True)
            args.json_report.write_text(
                json.dumps({"basin_diagnostics": basin_diag}, indent=2) + "\n",
                encoding="utf-8",
            )
        return 0
    if args.out is None:
        raise SystemExit("--out is required unless --dry-run is set")

    if args.greedy:
        if not args.eval_cmd:
            raise SystemExit("--eval-cmd with {ckpt} and {json_out} is required for --greedy")
        summary = run_greedy_soup(
            paths,
            args.out,
            args.eval_cmd,
            min_gain=args.min_gain,
            work_dir=args.work_dir,
            allow_mixed_ema=args.allow_mixed_ema,
            allow_eval_ema=args.allow_eval_ema,
            renorm_simbav2_rows=args.renorm_simbav2_rows,
        )
    else:
        weights = (
            [float(tok.strip()) for tok in args.weights.split(",") if tok.strip()]
            if args.weights.strip()
            else None
        )
        summary = average_v72_checkpoints(
            paths,
            args.out,
            weights=weights,
            allow_negative_weights=args.allow_negative_weights,
            allow_mixed_ema=args.allow_mixed_ema,
            allow_eval_ema=args.allow_eval_ema,
            renorm_simbav2_rows=args.renorm_simbav2_rows,
        )

    if basin_diag is not None:
        summary["basin_diagnostics"] = basin_diag
    if args.json_report is not None:
        args.json_report.parent.mkdir(parents=True, exist_ok=True)
        args.json_report.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[SOUP-V72 DONE] wrote {summary['out_path']} "
        f"(count={summary['count']}, max_gen={summary['max_gen']}, sha={summary['out_sha256'][:12]})",
        flush=True,
    )
    return 0
