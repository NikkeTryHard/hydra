"""Argument parsing and CLI entrypoint for merge_v72_branches (MRG-3)."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from make_soup_v72 import _load_f32_tensors, _norm_meta_val

from .io import (
    _finalize_and_write_merged,
    _load_npz_dict,
    validate_branch_ancestry,
)
from .merge_ops import (
    DEFAULT_MIN_ANCHOR_GEN,
    DEFAULT_REGMEAN_ALPHA,
    DEFAULT_S3_TOL,
    merge_bone_tensors,
    merge_slerp_tensors,
    solve_bone_soup_weights,
)
from .stats import (
    _build_cal_prefix_stats_fn,
    _build_npz_gram_stats_fn,
    compute_task_vector_diagnostics,
    merge_regmean_tensors,
)


def _parse_float_list(raw: str) -> list[float]:
    vals = [float(tok.strip()) for tok in raw.split(",") if tok.strip()]
    if not vals:
        raise ValueError(f"expected comma-separated floats, got {raw!r}")
    return vals


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Merge Hydra3 v7.2 / 7.3-Mini sibling branches (SLERP+LITI, Bone Soups, RegMean++)."
    )
    ap.add_argument(
        "--mode",
        required=True,
        choices=("slerp", "bone", "bone_soup", "regmean", "regmean_pp"),
        help="Merge algorithm: 'slerp', 'bone' (Bone Soups), or 'regmean' (RegMean++)",
    )
    ap.add_argument("--anchor", type=Path, required=True, help="Shared ancestor checkpoint path")
    ap.add_argument(
        "--branches",
        type=Path,
        nargs="+",
        required=True,
        help="Two or more sibling branch checkpoint paths descending from --anchor",
    )
    ap.add_argument("--out", type=Path, required=True, help="Output merged .safetensors path")
    ap.add_argument("--weights", default="", help="Optional comma-separated branch weights")
    ap.add_argument(
        "--liti-alpha",
        "--liti-eta",
        dest="liti_alpha",
        type=float,
        default=1.0,
        help="LITI outer task-vector step scale (default: 1.0; e.g. 0.85)",
    )
    ap.add_argument(
        "--bone-beta",
        type=float,
        default=0.70,
        help="Circulant Bone Soups diagonal dominance beta (default: 0.70)",
    )
    ap.add_argument(
        "--target-pref",
        default="",
        help="Comma-separated Bone Soups target preference vector mu (default: 1,0,...,0)",
    )
    ap.add_argument(
        "--convex-control-out",
        type=Path,
        default=None,
        help="Optional path to also export Bone Soups conservative convex control checkpoint",
    )
    ap.add_argument(
        "--alpha",
        "--regmean-alpha",
        dest="alpha",
        type=float,
        default=DEFAULT_REGMEAN_ALPHA,
        help=f"RegMean++ Gram shrinkage alpha in [0.50, 0.98] (default: {DEFAULT_REGMEAN_ALPHA})",
    )
    ap.add_argument(
        "--gram-npz",
        type=Path,
        nargs="+",
        default=None,
        help="Per-branch precomputed Gram+mean .npz archives for --mode regmean",
    )
    ap.add_argument(
        "--cal-npz",
        type=Path,
        nargs="+",
        default=None,
        help="Per-branch on-policy calibration state .npz files for sequential --mode regmean",
    )
    ap.add_argument(
        "--min-anchor-gen",
        type=int,
        default=DEFAULT_MIN_ANCHOR_GEN,
        help=f"Minimum anchor generation to guard against from-scratch collapse (default: {DEFAULT_MIN_ANCHOR_GEN})",
    )
    ap.add_argument(
        "--force-early-anchor",
        action="store_true",
        help="Override min-anchor-gen guard (for controlled synthetic tests only)",
    )
    ap.add_argument(
        "--project-s3",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Project suit-indexed parameters onto S3-equivariant subspace (default: auto from metadata)",
    )
    ap.add_argument(
        "--verify-s3-equiv",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Run built-in S3 equivariance check (< 1e-5) before export (default: auto from metadata)",
    )
    ap.add_argument(
        "--s3-tol",
        type=float,
        default=DEFAULT_S3_TOL,
        help=f"Max allowed S3 equivariance error (default: {DEFAULT_S3_TOL:.1e})",
    )
    ap.add_argument(
        "--renorm-simbav2-rows",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="L2-renormalize critic.w_sb1/critic.w_sb2 rows to unit norm (default: auto when non-zero)",
    )
    ap.add_argument(
        "--nap-w-out-cap",
        type=float,
        default=None,
        help="Optional NaP L2 ball cap on scorer.w_out",
    )
    ap.add_argument("--json-report", type=Path, default=None, help="Optional JSON report path")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    mode = (
        "bone"
        if args.mode == "bone_soup"
        else ("regmean" if args.mode == "regmean_pp" else args.mode)
    )

    anchor_meta, branch_metas, _ref_specs = validate_branch_ancestry(
        args.anchor,
        args.branches,
        mode=mode,
        min_anchor_gen=args.min_anchor_gen,
        force_early_anchor=args.force_early_anchor,
    )
    assert anchor_meta is not None

    anchor_tensors = _load_f32_tensors(args.anchor)
    branch_tensors_list = [_load_f32_tensors(p) for p in args.branches]
    branch_names = [p.name for p in args.branches]
    tv_diag = compute_task_vector_diagnostics(anchor_tensors, branch_tensors_list, branch_names)

    meta_s3 = _norm_meta_val("enable_s3_equiv", anchor_meta.get("enable_s3_equiv", "")) == "true"
    do_project_s3 = meta_s3 if args.project_s3 is None else bool(args.project_s3)
    do_verify_s3 = do_project_s3 if args.verify_s3_equiv is None else bool(args.verify_s3_equiv)
    weights = _parse_float_list(args.weights) if args.weights.strip() else None

    mode_diag: dict[str, Any] = {}
    extra_meta: dict[str, str] = {"merge_mode": mode}
    convex_summary: dict[str, Any] | None = None

    if mode == "slerp":
        merged_f64 = merge_slerp_tensors(
            anchor_tensors,
            branch_tensors_list,
            weights=weights,
            liti_alpha=args.liti_alpha,
        )
        mode_diag = {"liti_alpha": float(args.liti_alpha), "weights": weights}
        extra_meta["merge_liti_alpha"] = f"{float(args.liti_alpha):.6g}"
        merge_kind = "merge_slerp_liti"
    elif mode == "bone":
        target_pref = _parse_float_list(args.target_pref) if args.target_pref.strip() else None
        lam_bone, lam_convex, bone_b = solve_bone_soup_weights(
            len(args.branches),
            beta=args.bone_beta,
            target_pref=target_pref,
        )
        merged_f64 = merge_bone_tensors(
            anchor_tensors,
            branch_tensors_list,
            lam_bone,
            liti_alpha=args.liti_alpha,
        )
        mode_diag = {
            "bone_beta": float(args.bone_beta),
            "liti_alpha": float(args.liti_alpha),
            "lambda_bone": lam_bone.tolist(),
            "lambda_bone_l2": float(np.linalg.norm(lam_bone)),
            "lambda_convex": lam_convex.tolist(),
            "bone_matrix": bone_b.tolist(),
        }
        extra_meta["merge_bone_weights"] = json.dumps(
            [round(float(x), 8) for x in lam_bone.tolist()], separators=(",", ":")
        )
        merge_kind = "merge_bone_soup"
        if args.convex_control_out is not None:
            conv_f64 = merge_bone_tensors(
                anchor_tensors,
                branch_tensors_list,
                lam_convex,
                liti_alpha=args.liti_alpha,
            )
            convex_summary = _finalize_and_write_merged(
                conv_f64,
                args.convex_control_out,
                anchor_meta=anchor_meta,
                branch_metas=branch_metas,
                anchor_path=args.anchor,
                branch_paths=args.branches,
                merge_kind="merge_bone_convex_control",
                project_s3=do_project_s3,
                verify_s3=do_verify_s3,
                s3_tol=args.s3_tol,
                renorm_simbav2_rows=args.renorm_simbav2_rows,
                nap_w_out_cap=args.nap_w_out_cap,
                extra_meta={
                    "merge_mode": "bone_convex_control",
                    "merge_bone_weights": json.dumps(
                        [round(float(x), 8) for x in lam_convex.tolist()], separators=(",", ":")
                    ),
                },
            )
    else:
        if args.gram_npz is not None:
            if len(args.gram_npz) != len(args.branches):
                raise SystemExit("--gram-npz count must match --branches count")
            gram_dicts = [_load_npz_dict(p) for p in args.gram_npz]
            stats_fn = _build_npz_gram_stats_fn(gram_dicts)
        elif args.cal_npz is not None:
            if len(args.cal_npz) != len(args.branches):
                raise SystemExit("--cal-npz count must match --branches count")
            cal_batches = [_load_npz_dict(p) for p in args.cal_npz]
            stats_fn = _build_cal_prefix_stats_fn(cal_batches)
        else:
            raise SystemExit("--mode regmean requires per-branch --gram-npz or --cal-npz inputs")
        merged_f64, mode_diag = merge_regmean_tensors(
            anchor_tensors,
            branch_tensors_list,
            stats_fn,
            weights=weights,
            alpha=args.alpha,
            project_s3=do_project_s3,
        )
        extra_meta["merge_regmean_alpha"] = f"{float(args.alpha):.4f}"
        extra_meta["merge_regmean_layers"] = str(len(mode_diag["merged_linear_layers"]))
        merge_kind = "merge_regmean_pp"

    summary = _finalize_and_write_merged(
        merged_f64,
        args.out,
        anchor_meta=anchor_meta,
        branch_metas=branch_metas,
        anchor_path=args.anchor,
        branch_paths=args.branches,
        merge_kind=merge_kind,
        project_s3=do_project_s3,
        verify_s3=do_verify_s3,
        s3_tol=args.s3_tol,
        renorm_simbav2_rows=args.renorm_simbav2_rows,
        nap_w_out_cap=args.nap_w_out_cap,
        extra_meta=extra_meta,
    )
    summary["mode"] = mode
    summary["mode_diagnostics"] = mode_diag
    summary["task_vector_diagnostics"] = tv_diag
    if convex_summary is not None:
        summary["convex_control"] = convex_summary

    if args.json_report is not None:
        args.json_report.parent.mkdir(parents=True, exist_ok=True)
        args.json_report.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    s3_txt = (
        f"s3_err={summary['s3_verification']['max_err']:.2e}"
        if summary["s3_verification"] is not None
        else "s3_check=off"
    )
    print(
        f"[MERGE-V72] mode={mode} -> {summary['out_path']} | branches={len(args.branches)} "
        f"| {s3_txt} | sha={summary['out_sha256'][:12]}",
        flush=True,
    )
    return 0
