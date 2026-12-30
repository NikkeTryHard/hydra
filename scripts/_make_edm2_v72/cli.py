from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from .common import DEFAULT_EDM2_GLOB, DEFAULT_MAX_W_L2, discover_snapshots
from .synthesis import synthesize_edm2_v72


def _parse_float_list(raw: str) -> list[float]:
    vals = [float(tok.strip()) for tok in raw.split(",") if tok.strip()]
    if not vals:
        raise ValueError(f"expected comma-separated floats, got {raw!r}")
    return vals


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Synthesize post-hoc EDM2 power-EMA v7.2 checkpoints (Karras et al.)."
    )
    ap.add_argument("checkpoints", nargs="*", help="Explicit source EDM2 safetensors checkpoints")
    ap.add_argument(
        "--snapshot-dir",
        type=Path,
        default=None,
        help="Optional directory to scan for source EDM2 snapshots",
    )
    ap.add_argument(
        "--glob",
        default=DEFAULT_EDM2_GLOB,
        help=f"Glob within --snapshot-dir (default: {DEFAULT_EDM2_GLOB})",
    )
    ap.add_argument(
        "--last-n",
        type=int,
        default=64,
        help="Maximum naturally sorted matching snapshots from --snapshot-dir",
    )
    ap.add_argument(
        "--src-sigmas",
        default="",
        help="Optional comma-separated source sigma_rel values (auto-inferred if omitted)",
    )
    ap.add_argument(
        "--src-steps",
        default="",
        help="Optional comma-separated positive step offsets (auto-inferred if omitted)",
    )
    ap.add_argument(
        "--target-sigmas",
        default="",
        help="Comma-separated target sigma_rel values to synthesize (e.g. '0.03,0.05,0.075,0.10')",
    )
    ap.add_argument(
        "--dual-sigma",
        default="",
        help="Optional 'body_sig,head_sig' pair (e.g. '0.10,0.04') routing backbone vs head weights",
    )
    ap.add_argument(
        "--dual-out",
        type=Path,
        default=None,
        help="Optional explicit output .safetensors path for --dual-sigma",
    )
    ap.add_argument(
        "--dual-out-prefix",
        default="actor.edm2_dual",
        help="Filename prefix inside --out-dir for --dual-sigma (default: actor.edm2_dual)",
    )
    ap.add_argument(
        "--max-w-l2",
        type=float,
        default=DEFAULT_MAX_W_L2,
        help=(
            f"Upper L2-norm cap on synthesis weight vectors via affine KKT trust-region ridge "
            f"(default: {DEFAULT_MAX_W_L2:.2f}; set <= 0 to disable)"
        ),
    )
    ap.add_argument(
        "--target-step",
        type=float,
        default=None,
        help="Optional target step offset (default: max source step)",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for synthesized checkpoints (<out-prefix>_<sigma>.safetensors)",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Explicit output .safetensors path (valid only when synthesizing 1 target sigma)",
    )
    ap.add_argument(
        "--out-prefix",
        default="actor.edm2_posthoc",
        help="Filename prefix inside --out-dir (default: actor.edm2_posthoc)",
    )
    ap.add_argument(
        "--method",
        default="constrained",
        choices=("constrained", "karras"),
        help="Weight solver: 'constrained' (exact affine KKT L2) or 'karras' (EDM2 Alg. 3)",
    )
    ap.add_argument(
        "--renorm-simbav2-rows",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "L2-renormalize critic.w_sb1/critic.w_sb2 rows "
            "(default: auto whenever critic.w_sb1/critic.w_sb2 is present with non-zero rows)"
        ),
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and print synthesis weights without writing checkpoints",
    )
    ap.add_argument(
        "--json-report",
        type=Path,
        default=None,
        help="Optional JSON report path",
    )
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    paths: list[Path] = [Path(p) for p in args.checkpoints]
    if args.snapshot_dir is not None:
        paths.extend(discover_snapshots(args.snapshot_dir, args.glob, args.last_n))
    if len(paths) < 2:
        raise SystemExit(
            "Provide >= 2 source EDM2 checkpoints via positional args or --snapshot-dir"
        )

    src_sigmas = _parse_float_list(args.src_sigmas) if args.src_sigmas.strip() else None
    src_steps = _parse_float_list(args.src_steps) if args.src_steps.strip() else None
    target_sigmas = _parse_float_list(args.target_sigmas) if args.target_sigmas.strip() else []
    dual_sigma: tuple[float, float] | None = None
    if args.dual_sigma.strip():
        dual_vals = _parse_float_list(args.dual_sigma)
        if len(dual_vals) != 2:
            raise SystemExit(
                f"--dual-sigma expects exactly 2 comma-separated floats, got {args.dual_sigma!r}"
            )
        dual_sigma = (dual_vals[0], dual_vals[1])
    if (not target_sigmas) and (dual_sigma is None):
        raise SystemExit("Provide --target-sigmas and/or --dual-sigma")
    max_w_l2 = float(args.max_w_l2) if float(args.max_w_l2) > 0.0 else None

    summary = synthesize_edm2_v72(
        paths,
        target_sigmas,
        out_dir=args.out_dir,
        out_path=args.out,
        out_prefix=args.out_prefix,
        dual_sigma=dual_sigma,
        dual_out_path=args.dual_out,
        dual_out_prefix=args.dual_out_prefix,
        src_sigmas=src_sigmas,
        src_steps=src_steps,
        target_step=args.target_step,
        method=args.method,
        max_w_l2=max_w_l2,
        renorm_simbav2_rows=args.renorm_simbav2_rows,
        dry_run=args.dry_run,
    )

    for warn in summary.get("diagnostics", {}).get("warnings", []):
        print(f"[EDM2-WARN] {warn}", flush=True)

    for rec in summary["outputs"]:
        w_fmt = ", ".join(f"{w:+.5f}" for w in rec["weights"])
        if args.dry_run:
            print(
                f"[EDM2-DRY] sigma={rec['target_sigma_rel']:.4g} ({rec['ema_kind']}) | "
                f"weights=[{w_fmt}] | rel_l2={rec['rel_l2_error']:.4f} "
                f"| ||w||2={rec['weight_l2_norm']:.3f} | anchor={rec['anchor_file']}",
                flush=True,
            )
        else:
            print(
                f"[EDM2-V72] sigma={rec['target_sigma_rel']:.4g} -> {rec['out_path']} | "
                f"weights=[{w_fmt}] | rel_l2={rec['rel_l2_error']:.4f} "
                f"| ||w||2={rec['weight_l2_norm']:.3f} | sha={rec['out_sha256'][:12]} "
                f"| anchor={rec['anchor_file']}",
                flush=True,
            )

    dual_rec = summary.get("dual_output")
    if dual_rec is not None:
        for warn in dual_rec.get("warnings", []):
            print(f"[EDM2-WARN] dual: {warn}", flush=True)
        b_s, h_s = dual_rec["dual_sigma"]
        if args.dry_run:
            print(
                f"[EDM2-DUAL-DRY] body={b_s:.4g} head={h_s:.4g} ({dual_rec['ema_kind']}) | "
                f"keys={dual_rec['body_key_count']}/{dual_rec['head_key_count']} | "
                f"||w||2=({dual_rec['weight_l2_norm_body']:.3f},{dual_rec['weight_l2_norm_head']:.3f}) | "
                f"anchor={dual_rec['anchor_file']}",
                flush=True,
            )
        else:
            print(
                f"[EDM2-DUAL-V72] body={b_s:.4g} head={h_s:.4g} -> {dual_rec['out_path']} | "
                f"keys={dual_rec['body_key_count']}/{dual_rec['head_key_count']} | "
                f"||w||2=({dual_rec['weight_l2_norm_body']:.3f},{dual_rec['weight_l2_norm_head']:.3f}) | "
                f"sha={dual_rec['out_sha256'][:12]} | anchor={dual_rec['anchor_file']}",
                flush=True,
            )

    if args.json_report is not None:
        args.json_report.parent.mkdir(parents=True, exist_ok=True)
        args.json_report.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0
