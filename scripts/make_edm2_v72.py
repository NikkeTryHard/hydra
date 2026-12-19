#!/usr/bin/env python3
"""Post-hoc power-function EMA synthesis for Hydra3 v7.2 checkpoints (Karras et al., EDM2).

Implements Karras et al. (arXiv:2312.02696v2, Sec. 3.1-3.2 Eqs. 1-2 & Appendix Eqs. 121-127,
151, Algorithms 2-3) in pure Python stdlib + NumPy using shared safetensors validation and
FP64 accumulation helpers from ``scripts/make_soup_v72.py``.

Given K >= 2 power-EMA snapshots recorded at step t (e.g. sigma_rel = 0.05, 0.10) or across
multiple training steps, solves exact affine synthesis weights (sum(w) == 1.0, allowing signed
negative weights for sharper profiles such as sigma_rel = 0.03) and atomically writes
C-contiguous FP32 safetensors checkpoints for arbitrary target sigma_rel values.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from make_soup_v72 import (  # noqa: E402
    _extract_gen,
    average_v72_checkpoints,
    discover_snapshots,
    validate_v72_candidates,
)

MAX_SIGMA_REL: float = math.sqrt(1.0 / 12.0)
DEFAULT_EDM2_GLOB: str = "actor.edm2_*.safetensors"
_SIGMA_DEC_RE = re.compile(r"edm2_(?:posthoc_)?(\d+\.\d+)")
_SIGMA_COMPACT_RE = re.compile(r"edm2_(?:posthoc_)?(0\d+)")


def edm2_sigma_str(sigma_rel: float) -> str:
    """Format canonical EDM2 sigma suffix matching trainer._edm2_key_for_sigma.

    Examples: 0.03 -> '003', 0.05 -> '005', 0.075 -> '0075', 0.10 -> '010'.
    """
    s = float(sigma_rel)
    if (not math.isfinite(s)) or not (0.0 < s < MAX_SIGMA_REL):
        raise ValueError(
            f"sigma_rel must be finite and in (0, sqrt(1/12)≈{MAX_SIGMA_REL:.6f}), got {sigma_rel!r}"
        )
    scaled = s * 100.0
    if abs(scaled - round(scaled)) < 1.0e-6:
        return f"{round(scaled):03d}"
    return f"{s:.4f}".rstrip("0").replace(".", "")


def parse_sigma_from_label(label: str) -> float | None:
    """Extract sigma_rel float from an ema_kind tag or checkpoint filename."""
    s = label.strip()
    if not s:
        return None
    m_dec = _SIGMA_DEC_RE.search(s)
    if m_dec:
        val = float(m_dec.group(1))
        return val if 0.0 < val < MAX_SIGMA_REL else None
    m_cmp = _SIGMA_COMPACT_RE.search(s)
    if m_cmp:
        digits = m_cmp.group(1)
        val = float(f"{digits[0]}.{digits[1:]}")
        return val if 0.0 < val < MAX_SIGMA_REL else None
    return None


def infer_source_sigma(path: Path, meta: dict[str, str]) -> float:
    """Infer recorded EDM2 sigma_rel from checkpoint metadata or filename."""
    for meta_key in ("edm2_sigma_rel", "edm2_target_sigma_rel"):
        raw = meta.get(meta_key, "").strip()
        if raw:
            val = float(raw)
            if not (0.0 < val < MAX_SIGMA_REL):
                raise ValueError(f"{path}: invalid {meta_key}={raw!r}")
            return val
    for text in (meta.get("ema_kind", ""), path.name):
        parsed = parse_sigma_from_label(text)
        if parsed is not None:
            return parsed
    raise ValueError(
        f"{path}: could not infer EDM2 sigma_rel from metadata or filename; "
        "pass --src-sigmas explicitly"
    )


def infer_source_steps(paths: Sequence[Path], metas: Sequence[dict[str, str]]) -> list[float]:
    """Infer consistent positive training step offsets for all source checkpoints."""
    decs: list[float] = []
    for meta in metas:
        raw = meta.get("total_decisions", "").strip()
        try:
            decs.append(float(raw) if raw else 0.0)
        except ValueError:
            decs.append(0.0)
    if all(d > 0.0 for d in decs):
        return decs

    gens = [float(_extract_gen(p, m)) for p, m in zip(paths, metas)]
    if all(g > 0.0 for g in gens):
        return gens
    if all(g == 0.0 for g in gens) and all(d == 0.0 for d in decs):
        return [1.0 for _ in paths]

    raise ValueError(
        "Inconsistent step metadata (total_decisions/gen) across EDM2 source checkpoints; "
        "pass --src-steps explicitly"
    )


def edm2_exp_to_sigma_rel(gamma: float) -> float:
    """Convert EDM2 power-function exponent gamma >= 0 to relative width sigma_rel (Eq. 123)."""
    g = float(gamma)
    if (not math.isfinite(g)) or g < 0.0:
        raise ValueError(f"gamma must be finite and >= 0, got {gamma!r}")
    return math.sqrt((g + 1.0) / (((g + 2.0) ** 2) * (g + 3.0)))


def edm2_sigma_rel_to_gamma(sigma_rel: float) -> float:
    """Convert EDM2 relative width sigma_rel to power-function exponent gamma (Eq. 126 / Alg. 2)."""
    s = float(sigma_rel)
    if (not math.isfinite(s)) or not (0.0 < s < MAX_SIGMA_REL):
        raise ValueError(
            f"sigma_rel must be finite and in (0, sqrt(1/12)≈{MAX_SIGMA_REL:.6f}), got {sigma_rel!r}"
        )
    t = 1.0 / (s * s)
    roots = np.roots([1.0, 7.0, 16.0 - t, 12.0 - t])
    real_roots = roots[np.abs(roots.imag) < 1.0e-7].real
    gamma = float(np.max(real_roots)) if real_roots.size > 0 else float(np.max(roots.real))
    return max(0.0, gamma)


def edm2_power_ema_beta(step: int, gamma: float) -> float:
    """Return EDM2 power-function EMA decay beta_t = (1 - 1/t)^(gamma + 1) (Eq. 127)."""
    t = max(1, int(step))
    if t <= 1:
        return 0.0
    return float((1.0 - 1.0 / float(t)) ** (float(gamma) + 1.0))


def power_function_response(ofs: float, sigma_rel: float, length: int) -> np.ndarray:
    """Construct normalized discrete power-EMA temporal response over t in [0, length) (Eq. 121)."""
    if ofs <= 0.0 or length <= 0:
        raise ValueError(f"ofs and length must be positive, got ofs={ofs}, length={length}")
    gamma = edm2_sigma_rel_to_gamma(sigma_rel)
    t = np.arange(length, dtype=np.float64)
    ratio = np.clip(t / float(ofs), 0.0, 1.0)
    resp = np.where(t <= float(ofs), np.power(ratio, gamma), 0.0) * (gamma + 1.0) / float(ofs)
    total = float(np.sum(resp))
    if total <= 0.0:
        raise ValueError(f"degenerate power-function response for ofs={ofs}, length={length}")
    return resp / total


def power_function_correlation(
    a_ofs: np.ndarray,
    a_std: np.ndarray,
    b_ofs: np.ndarray,
    b_std: np.ndarray,
) -> np.ndarray:
    """Compute exact analytical L2 inner products between power-EMA profiles (Eq. 151 / Alg. 3)."""
    a_ofs_f, a_std_f, b_ofs_f, b_std_f = np.broadcast_arrays(
        np.asarray(a_ofs, dtype=np.float64),
        np.asarray(a_std, dtype=np.float64),
        np.asarray(b_ofs, dtype=np.float64),
        np.asarray(b_std, dtype=np.float64),
    )
    a_exp = np.array(
        [edm2_sigma_rel_to_gamma(float(v)) for v in a_std_f.ravel()],
        dtype=np.float64,
    ).reshape(a_std_f.shape)
    b_exp = np.array(
        [edm2_sigma_rel_to_gamma(float(v)) for v in b_std_f.ravel()],
        dtype=np.float64,
    ).reshape(b_std_f.shape)
    t_ratio = a_ofs_f / b_ofs_f
    t_exp = np.where(a_ofs_f < b_ofs_f, b_exp, -a_exp)
    t_max = np.maximum(a_ofs_f, b_ofs_f)
    # Safe log-exp power: t_exp * log(t_ratio) <= 0 everywhere, preventing overflow at high gamma.
    pow_term = np.exp(t_exp * np.log(t_ratio))
    num = (a_exp + 1.0) * (b_exp + 1.0) * pow_term
    den = (a_exp + b_exp + 1.0) * t_max
    return num / den


def solve_edm2_posthoc_weights(
    src_sigmas: Sequence[float],
    target_sigmas: Sequence[float],
    *,
    src_steps: Sequence[float] | None = None,
    target_step: float | None = None,
    method: str = "constrained",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Solve affine synthesis weights W[K, M] reconstructing target power-EMA profiles.

    Parameters
    ----------
    src_sigmas:
        Relative widths sigma_rel for K >= 2 recorded power-EMA snapshots.
    target_sigmas:
        Desired target sigma_rel values (length M >= 1).
    src_steps:
        Optional positive step offsets for each source snapshot (defaults to equal steps = 1.0).
    target_step:
        Optional target step offset (defaults to max(src_steps)).
    method:
        ``"constrained"`` (default): exact KKT affine-constrained L2 projection minimizing
        ``||sum_i w_i p_i - p_target||_2^2`` subject to ``sum_i w_i = 1``.
        ``"karras"``: exact NVlabs/edm2 Algorithm 3 (``solve(A, B)`` followed by ``X / sum(X)``).
    """
    k = len(src_sigmas)
    m = len(target_sigmas)
    if k < 2:
        raise ValueError(f"EDM2 post-hoc synthesis requires K >= 2 source snapshots, got {k}")
    if m < 1:
        raise ValueError("at least one target sigma_rel is required")
    if method not in ("constrained", "karras"):
        raise ValueError(
            f"unsupported solver method {method!r}; expected 'constrained' or 'karras'"
        )

    s_in = np.asarray([float(s) for s in src_sigmas], dtype=np.float64)
    s_out = np.asarray([float(s) for s in target_sigmas], dtype=np.float64)
    for s in (*s_in.tolist(), *s_out.tolist()):
        if (not math.isfinite(s)) or not (0.0 < s < MAX_SIGMA_REL):
            raise ValueError(
                f"sigma_rel must be finite and in (0, sqrt(1/12)≈{MAX_SIGMA_REL:.6f}), got {s!r}"
            )

    if src_steps is None:
        t_in = np.ones((k,), dtype=np.float64)
    else:
        if len(src_steps) != k:
            raise ValueError(f"src_steps length {len(src_steps)} != src_sigmas length {k}")
        t_in = np.asarray([float(t) for t in src_steps], dtype=np.float64)
        if np.any(~np.isfinite(t_in)) or np.any(t_in <= 0.0):
            raise ValueError(f"src_steps must be finite and positive, got {src_steps}")

    t_out_scalar = float(np.max(t_in)) if target_step is None else float(target_step)
    if (not math.isfinite(t_out_scalar)) or t_out_scalar <= 0.0:
        raise ValueError(f"target_step must be finite and positive, got {target_step!r}")
    t_out = np.full((m,), t_out_scalar, dtype=np.float64)

    for i in range(k):
        for j in range(i + 1, k):
            if abs(t_in[i] - t_in[j]) <= 1.0e-12 * max(t_in[i], t_in[j], 1.0) and (
                abs(s_in[i] - s_in[j]) <= 1.0e-12
            ):
                raise ValueError(
                    f"duplicate EDM2 source profile at indices {i} and {j}: "
                    f"(step={t_in[i]}, sigma={s_in[i]})"
                )

    A = power_function_correlation(
        t_in[:, None],
        s_in[:, None],
        t_in[None, :],
        s_in[None, :],
    )
    B = power_function_correlation(
        t_in[:, None],
        s_in[:, None],
        t_out[None, :],
        s_out[None, :],
    )
    tt = power_function_correlation(t_out, s_out, t_out, s_out)

    if method == "constrained":
        ones = np.ones((k, 1), dtype=np.float64)
        kkt = np.block([[A, ones], [ones.T, np.zeros((1, 1), dtype=np.float64)]])
        rhs = np.vstack([B, np.ones((1, m), dtype=np.float64)])
        try:
            sol = np.linalg.solve(kkt, rhs)
        except np.linalg.LinAlgError:
            sol, *_ = np.linalg.lstsq(kkt, rhs, rcond=None)
        weights = sol[:k, :]
    else:
        try:
            raw = np.linalg.solve(A, B)
        except np.linalg.LinAlgError:
            raw, *_ = np.linalg.lstsq(A, B, rcond=None)
        col_sums = np.sum(raw, axis=0, keepdims=True)
        if np.any(np.abs(col_sums) < 1.0e-12):
            raise ValueError("degenerate Karras synthesis weights summed to zero")
        weights = raw / col_sums

    if not np.all(np.isfinite(weights)):
        raise ValueError("non-finite EDM2 synthesis weights computed")
    col_sums_check = np.sum(weights, axis=0)
    if np.any(np.abs(col_sums_check - 1.0) > 1.0e-9):
        raise ValueError(f"affine sum-to-1 check failed: sums={col_sums_check.tolist()}")

    rel_l2_errors: list[float] = []
    weight_l2_norms: list[float] = []
    for idx in range(m):
        w_col = weights[:, idx]
        b_col = B[:, idx]
        quad = float(w_col @ A @ w_col - 2.0 * (w_col @ b_col) + tt[idx])
        rel_err = math.sqrt(max(0.0, quad) / max(float(tt[idx]), 1.0e-30))
        rel_l2_errors.append(rel_err)
        weight_l2_norms.append(float(np.linalg.norm(w_col)))

    diag = {
        "method": method,
        "src_sigmas": s_in.tolist(),
        "src_steps": t_in.tolist(),
        "target_sigmas": s_out.tolist(),
        "target_step": t_out_scalar,
        "cond_A": float(np.linalg.cond(A)),
        "rel_l2_errors": rel_l2_errors,
        "weight_l2_norms": weight_l2_norms,
    }
    return weights, diag


def _select_anchor_index(
    src_steps: Sequence[float],
    src_sigmas: Sequence[float],
    target_step: float,
    target_sigma: float,
) -> int:
    """Select closest-step, closest-sigma source (tie-breaking toward highest sigma)."""
    return min(
        range(len(src_sigmas)),
        key=lambda i: (
            round(abs(float(src_steps[i]) - float(target_step)), 9),
            round(abs(float(src_sigmas[i]) - float(target_sigma)), 9),
            -float(src_sigmas[i]),
        ),
    )


def synthesize_edm2_v72(
    paths: Sequence[Path],
    target_sigmas: Sequence[float],
    *,
    out_dir: Path | None = None,
    out_path: Path | None = None,
    out_prefix: str = "actor.edm2_posthoc",
    src_sigmas: Sequence[float] | None = None,
    src_steps: Sequence[float] | None = None,
    target_step: float | None = None,
    method: str = "constrained",
    renorm_simbav2_rows: bool | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Validate source EDM2 checkpoints and synthesize arbitrary target power-EMA profiles."""
    if len(paths) < 2:
        raise ValueError(f"EDM2 post-hoc synthesis requires >= 2 checkpoints, got {len(paths)}")
    metas, _ref_specs = validate_v72_candidates(
        paths,
        allow_mixed_ema=True,
        allow_eval_ema=False,
    )

    resolved_src_sigmas = (
        [float(s) for s in src_sigmas]
        if src_sigmas is not None
        else [infer_source_sigma(p, m) for p, m in zip(paths, metas)]
    )
    resolved_src_steps = (
        [float(t) for t in src_steps] if src_steps is not None else infer_source_steps(paths, metas)
    )
    eff_target_step = float(max(resolved_src_steps)) if target_step is None else float(target_step)

    weights_mat, diag = solve_edm2_posthoc_weights(
        resolved_src_sigmas,
        target_sigmas,
        src_steps=resolved_src_steps,
        target_step=eff_target_step,
        method=method,
    )

    if not dry_run:
        if out_path is not None and len(target_sigmas) != 1:
            raise ValueError("--out can only be used with a single target sigma; use --out-dir")
        if out_path is None and out_dir is None:
            raise ValueError("either out_path or out_dir is required unless dry_run=True")

    outputs: list[dict[str, Any]] = []
    for m_idx, raw_tgt in enumerate(target_sigmas):
        sigma_t = float(raw_tgt)
        sigma_str = edm2_sigma_str(sigma_t)
        w_vec = [float(x) for x in weights_mat[:, m_idx].tolist()]
        rel_l2 = float(diag["rel_l2_errors"][m_idx])
        w_norm = float(diag["weight_l2_norms"][m_idx])
        anchor_idx = _select_anchor_index(
            resolved_src_steps,
            resolved_src_sigmas,
            eff_target_step,
            sigma_t,
        )
        synthesis_sources = [
            {
                "file": p.name,
                "step": resolved_src_steps[i],
                "sigma_rel": resolved_src_sigmas[i],
                "weight": round(w_vec[i], 10),
            }
            for i, p in enumerate(paths)
        ]
        if dry_run:
            outputs.append(
                {
                    "target_sigma_rel": sigma_t,
                    "ema_kind": f"edm2_posthoc_{sigma_str}",
                    "anchor_file": paths[anchor_idx].name,
                    "weights": w_vec,
                    "rel_l2_error": rel_l2,
                    "weight_l2_norm": w_norm,
                    "sources": synthesis_sources,
                }
            )
            continue

        if out_path is not None:
            dst = out_path
        else:
            assert out_dir is not None
            dst = out_dir / f"{out_prefix}_{sigma_str}.safetensors"

        extra_meta = {
            "edm2_sigma_rel": f"{sigma_t:.6g}",
            "edm2_target_sigma_rel": f"{sigma_t:.6g}",
            "edm2_target_gamma": f"{edm2_sigma_rel_to_gamma(sigma_t):.8f}",
            "edm2_synthesis_weights": json.dumps(
                [round(w, 10) for w in w_vec],
                separators=(",", ":"),
            ),
            "edm2_synthesis_sources_json": json.dumps(synthesis_sources, separators=(",", ":")),
            "edm2_synthesis_method": method,
            "edm2_profile_rel_l2_err": f"{rel_l2:.6f}",
        }
        res = average_v72_checkpoints(
            paths,
            dst,
            weights=w_vec,
            allow_negative_weights=True,
            allow_mixed_ema=True,
            allow_eval_ema=False,
            renorm_simbav2_rows=renorm_simbav2_rows,
            anchor_index=anchor_idx,
            soup_kind=f"edm2_posthoc_{sigma_str}",
            extra_meta=extra_meta,
        )
        res["target_sigma_rel"] = sigma_t
        res["weights"] = w_vec
        res["rel_l2_error"] = rel_l2
        res["weight_l2_norm"] = w_norm
        res["edm2_sources"] = synthesis_sources
        outputs.append(res)

    return {
        "diagnostics": diag,
        "outputs": outputs,
    }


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
        required=True,
        help="Comma-separated target sigma_rel values to synthesize (e.g. '0.03,0.05,0.075,0.10')",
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
        help="L2-renormalize critic.w_sb1/critic.w_sb2 rows (default: auto on PrivQ, off on Actor)",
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
    target_sigmas = _parse_float_list(args.target_sigmas)

    summary = synthesize_edm2_v72(
        paths,
        target_sigmas,
        out_dir=args.out_dir,
        out_path=args.out,
        out_prefix=args.out_prefix,
        src_sigmas=src_sigmas,
        src_steps=src_steps,
        target_step=args.target_step,
        method=args.method,
        renorm_simbav2_rows=args.renorm_simbav2_rows,
        dry_run=args.dry_run,
    )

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
                f"| sha={rec['out_sha256'][:12]} | anchor={rec['anchor_file']}",
                flush=True,
            )

    if args.json_report is not None:
        args.json_report.parent.mkdir(parents=True, exist_ok=True)
        args.json_report.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
