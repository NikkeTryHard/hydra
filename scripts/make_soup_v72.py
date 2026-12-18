#!/usr/bin/env python3
"""FP64 uniform and Wortsman greedy model-soup builder for Hydra3 v7.2 checkpoints.

Uses pure Python stdlib + NumPy via ``scripts/_common/safetensors_io.py`` so it runs
identically on local workstations, DeltaAI GH200, and Google Colab TPU v6e-1.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shlex
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from _common.safetensors_io import (  # noqa: E402
    read_safetensors_header,
    read_tensor_f32,
    sha256_file,
    write_safetensors_atomic,
)

INCOMPATIBLE_FORMATS: frozenset[str] = frozenset({"hydra3.policy.v71"})
COMPAT_META_KEYS: tuple[str, ...] = (
    "arch",
    "privq_factorization_a",
    "wire_version",
    "wire_features_v2",
)
PRESERVE_META_KEYS: tuple[str, ...] = (
    "arch",
    "backend",
    "b1_norm_unseen",
    "b1_norm_90",
    "git_sha",
    "opt_mode",
    "privq_factorization_a",
    "use_muon",
    "wire_version",
    "wire_features_v2",
)
STRIP_META_KEYS: frozenset[str] = frozenset({"canary_logit_hash"})


def _natural_sort_key(path: Path) -> list[tuple[int, int | str]]:
    parts = re.split(r"(\d+)", path.name)
    return [(0, int(tok)) if tok.isdigit() else (1, tok) for tok in parts if tok]


def _extract_gen(path: Path, meta: dict[str, str]) -> int:
    raw = meta.get("gen", "").strip()
    if raw:
        try:
            return int(float(raw))
        except ValueError:
            pass
    m = re.search(r"gen(\d+)", path.name)
    return int(m.group(1)) if m else 0


def discover_snapshots(snapshot_dir: Path, glob_pattern: str, last_n: int) -> list[Path]:
    """Return the last N naturally sorted checkpoint files matching ``glob_pattern``."""
    if last_n <= 0:
        raise ValueError(f"--last-n must be positive, got {last_n}")
    if not snapshot_dir.is_dir():
        raise ValueError(f"snapshot directory does not exist: {snapshot_dir}")
    matched = sorted(
        (p for p in snapshot_dir.glob(glob_pattern) if p.is_file()),
        key=_natural_sort_key,
    )
    if not matched:
        raise ValueError(f"no snapshots matched {glob_pattern!r} in {snapshot_dir}")
    return matched[-last_n:]


def _inspect_checkpoint(
    path: Path,
) -> tuple[dict[str, str], dict[str, tuple[tuple[int, ...], str]], int]:
    tensors_info, meta, data_start = read_safetensors_header(path)
    fmt = meta.get("format", "")
    if fmt in INCOMPATIBLE_FORMATS or meta.get("arch_version") == "v7.1":
        raise ValueError(f"{path}: incompatible legacy checkpoint format ({fmt or 'v7.1'})")
    specs: dict[str, tuple[tuple[int, ...], str]] = {
        key: (tuple(int(d) for d in entry["shape"]), str(entry["dtype"]))
        for key, entry in tensors_info.items()
    }
    if not specs:
        raise ValueError(f"{path}: checkpoint contains zero tensors")
    return meta, specs, data_start


def validate_v72_candidates(
    paths: Sequence[Path],
) -> tuple[list[dict[str, str]], dict[str, tuple[tuple[int, ...], str]]]:
    """Validate that all candidate v7.2 checkpoints share identical tensor keys, shapes, and arch."""
    if not paths:
        raise ValueError("at least one checkpoint is required")
    metas: list[dict[str, str]] = []
    ref_specs: dict[str, tuple[tuple[int, ...], str]] | None = None
    ref_compat: dict[str, str] = {}
    ref_path = paths[0]

    for p in paths:
        meta, specs, _ = _inspect_checkpoint(p)
        metas.append(meta)
        if ref_specs is None:
            ref_specs = specs
            for k in COMPAT_META_KEYS:
                if k in meta and meta[k] != "":
                    ref_compat[k] = meta[k]
            continue
        if specs.keys() != ref_specs.keys():
            missing = sorted(set(ref_specs) - set(specs))[:5]
            extra = sorted(set(specs) - set(ref_specs))[:5]
            raise ValueError(
                f"{p}: tensor key mismatch vs {ref_path.name} (missing={missing}, extra={extra})"
            )
        for k, (shape, _dt) in specs.items():
            ref_shape, _ = ref_specs[k]
            if shape != ref_shape:
                raise ValueError(
                    f"{p}: tensor {k!r} shape {shape} != {ref_shape} in {ref_path.name}"
                )
        for ck, ref_v in ref_compat.items():
            cur_v = meta.get(ck, "")
            if cur_v and cur_v != ref_v:
                raise ValueError(f"{p}: metadata {ck}={cur_v!r} != {ref_v!r} in {ref_path.name}")

    assert ref_specs is not None
    return metas, ref_specs


def _load_f32_tensors(path: Path) -> dict[str, np.ndarray]:
    tensors_info, _meta, data_start = read_safetensors_header(path)
    out: dict[str, np.ndarray] = {}
    with path.open("rb") as fh:
        for key, entry in tensors_info.items():
            arr = read_tensor_f32(fh, data_start, entry, key, path)
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{path}: non-finite values detected in tensor {key!r}")
            out[key] = arr
    return out


def compute_basin_diagnostics(paths: Sequence[Path]) -> list[dict[str, Any]]:
    """Compute consecutive relative L2 movement and cosine similarity across candidates."""
    if len(paths) < 2:
        return []
    prev_t = _load_f32_tensors(paths[0])
    keys = sorted(prev_t.keys())
    rows: list[dict[str, Any]] = []
    for idx in range(1, len(paths)):
        cur_t = _load_f32_tensors(paths[idx])
        diff_sq = 0.0
        prev_sq = 0.0
        cur_sq = 0.0
        dot = 0.0
        for k in keys:
            a = prev_t[k].astype(np.float64, copy=False).ravel()
            b = cur_t[k].astype(np.float64, copy=False).ravel()
            d = b - a
            diff_sq += float(np.dot(d, d))
            prev_sq += float(np.dot(a, a))
            cur_sq += float(np.dot(b, b))
            dot += float(np.dot(a, b))
        rel_l2 = math.sqrt(diff_sq / max(prev_sq, 1.0e-30))
        cos_sim = dot / max(math.sqrt(prev_sq * cur_sq), 1.0e-30)
        rows.append(
            {
                "from": paths[idx - 1].name,
                "to": paths[idx].name,
                "rel_l2": rel_l2,
                "cosine": cos_sim,
            }
        )
        prev_t = cur_t
    return rows


def average_v72_checkpoints(
    paths: Sequence[Path],
    out_path: Path,
    *,
    weights: Sequence[float] | None = None,
    soup_kind: str = "soup_uniform",
    extra_meta: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Average v7.2 checkpoints in FP64 and atomically write C-contiguous F32 safetensors."""
    metas, ref_specs = validate_v72_candidates(paths)
    n = len(paths)
    if weights is None:
        w_arr = np.full((n,), 1.0 / float(n), dtype=np.float64)
    else:
        if len(weights) != n:
            raise ValueError(f"weights length {len(weights)} != checkpoints length {n}")
        w_arr = np.asarray(weights, dtype=np.float64)
        if np.any(w_arr < 0.0) or not np.all(np.isfinite(w_arr)):
            raise ValueError(f"weights must be finite and non-negative, got {weights}")
        w_sum = float(np.sum(w_arr))
        if w_sum <= 0.0:
            raise ValueError("weights sum must be positive")
        w_arr /= w_sum

    keys = sorted(ref_specs.keys())
    accum: dict[str, np.ndarray] = {k: np.zeros(ref_specs[k][0], dtype=np.float64) for k in keys}
    sources: list[dict[str, Any]] = []
    max_gen = 0
    max_decs = 0
    for idx, p in enumerate(paths):
        wi = float(w_arr[idx])
        meta = metas[idx]
        g = _extract_gen(p, meta)
        max_gen = max(max_gen, g)
        if meta.get("total_decisions"):
            try:
                max_decs = max(max_decs, int(float(meta["total_decisions"])))
            except ValueError:
                pass
        sources.append(
            {
                "file": p.name,
                "gen": g,
                "weight": round(wi, 8),
                "sha256": sha256_file(p),
            }
        )
        if wi == 0.0:
            continue
        tensors = _load_f32_tensors(p)
        for k in keys:
            accum[k] += wi * tensors[k].astype(np.float64, copy=False)

    out_tensors: dict[str, np.ndarray] = {}
    digest = hashlib.sha256()
    for k in keys:
        arr_f32 = np.ascontiguousarray(accum[k], dtype=np.float32)
        if not np.all(np.isfinite(arr_f32)):
            raise ValueError(f"non-finite value produced while averaging tensor {k!r}")
        out_tensors[k] = arr_f32
        digest.update(k.encode("utf-8"))
        digest.update(arr_f32.tobytes())

    out_meta: dict[str, str] = {}
    last_meta = metas[-1]
    for k in PRESERVE_META_KEYS:
        if k in last_meta and last_meta[k] != "" and k not in STRIP_META_KEYS:
            out_meta[k] = last_meta[k]
    out_meta["is_ema"] = "true"
    out_meta["ema_kind"] = soup_kind
    out_meta["gen"] = str(max_gen)
    if max_decs > 0:
        out_meta["total_decisions"] = str(max_decs)
    out_meta["soup_count"] = str(n)
    out_meta["soup_tensor_sha256"] = digest.hexdigest()[:16]
    out_meta["soup_sources_json"] = json.dumps(sources, separators=(",", ":"))
    if extra_meta:
        for k, v in extra_meta.items():
            if k not in STRIP_META_KEYS:
                out_meta[str(k)] = str(v)

    write_safetensors_atomic(out_path, out_tensors, out_meta)
    return {
        "out_path": str(out_path),
        "out_sha256": sha256_file(out_path),
        "soup_kind": soup_kind,
        "count": n,
        "max_gen": max_gen,
        "sources": sources,
    }


def _run_eval_cmd(eval_cmd_template: str, ckpt_path: Path, json_out: Path) -> tuple[float, float]:
    cmd_str = eval_cmd_template.replace("{ckpt}", shlex.quote(str(ckpt_path))).replace(
        "{json_out}", shlex.quote(str(json_out))
    )
    res = subprocess.run(cmd_str, shell=True, text=True, capture_output=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(
            f"eval command failed (rc={res.returncode}) for {ckpt_path.name}:\n"
            f"{res.stderr[-800:] or res.stdout[-800:]}"
        )
    if not json_out.exists():
        raise RuntimeError(f"eval command did not produce {json_out}")
    rec = json.loads(json_out.read_text(encoding="utf-8"))
    if "arena_pl120" in rec and rec["arena_pl120"] is not None:
        pl = float(rec["arena_pl120"])
        se = float(rec.get("arena_pl120_se") or (float(rec.get("arena_pl_raw_se") or 0.0) * 120.0))
    elif "arena_pl_raw" in rec and rec["arena_pl_raw"] is not None:
        pl = float(rec["arena_pl_raw"]) * 120.0
        se = float(rec.get("arena_pl_raw_se") or 0.0) * 120.0
    else:
        raise ValueError(f"{json_out}: missing arena_pl120 / arena_pl_raw")
    return pl, se


def run_greedy_soup(
    paths: Sequence[Path],
    out_path: Path,
    eval_cmd_template: str,
    *,
    min_gain: float = 0.0,
    work_dir: Path | None = None,
) -> dict[str, Any]:
    """Run Wortsman greedy soup selection over v7.2 checkpoints using ``eval_cmd_template``."""
    validate_v72_candidates(paths)
    with tempfile.TemporaryDirectory(prefix="hydra3_soup_v72_", dir=work_dir) as td:
        tmp_dir = Path(td)
        ranked: list[tuple[float, float, Path]] = []
        for idx, p in enumerate(paths):
            j_out = tmp_dir / f"indiv_{idx:02d}_{p.stem}.json"
            pl, se = _run_eval_cmd(eval_cmd_template, p, j_out)
            ranked.append((pl, se, p))
            print(f"[SOUP-INDIV] {p.name:34s} | PL120={pl:+7.2f}±{se:4.2f}", flush=True)

        ranked.sort(key=lambda item: item[0], reverse=True)
        best_pl, best_se, best_p = ranked[0]
        selected: list[Path] = [best_p]
        history: list[dict[str, Any]] = [
            {
                "step": 0,
                "candidate": best_p.name,
                "accepted": True,
                "pl120": best_pl,
                "se": best_se,
                "selected_count": 1,
            }
        ]
        print(
            f"[SOUP-SEED]  {best_p.name:34s} | best PL120={best_pl:+7.2f}±{best_se:4.2f}",
            flush=True,
        )

        for step, (_cand_pl, _cand_se, cand_p) in enumerate(ranked[1:], start=1):
            trial_paths = [*selected, cand_p]
            trial_ckpt = tmp_dir / f"trial_step_{step:02d}.safetensors"
            trial_json = tmp_dir / f"trial_step_{step:02d}.json"
            average_v72_checkpoints(trial_paths, trial_ckpt, soup_kind="soup_greedy_trial")
            pl, se = _run_eval_cmd(eval_cmd_template, trial_ckpt, trial_json)
            accepted = (pl - best_pl) >= min_gain
            if accepted:
                selected.append(cand_p)
                best_pl, best_se = pl, se
            tag = "ACCEPT" if accepted else "REJECT"
            print(
                f"[SOUP-{tag}] +{cand_p.name:32s} | PL120={pl:+7.2f}±{se:4.2f} "
                f"(best={best_pl:+7.2f}, k={len(selected)})",
                flush=True,
            )
            history.append(
                {
                    "step": step,
                    "candidate": cand_p.name,
                    "accepted": accepted,
                    "pl120": pl,
                    "se": se,
                    "best_pl120": best_pl,
                    "selected_count": len(selected),
                }
            )

        summary = average_v72_checkpoints(
            selected,
            out_path,
            soup_kind="soup_greedy",
            extra_meta={
                "soup_greedy_pl120": f"{best_pl:.4f}",
                "soup_greedy_se": f"{best_se:.4f}",
            },
        )
        summary["greedy_pl120"] = best_pl
        summary["greedy_se"] = best_se
        summary["individual_scores"] = [
            {"file": p.name, "pl120": pl, "se": se} for pl, se, p in ranked
        ]
        summary["greedy_history"] = history
        return summary


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Build FP64 uniform or Wortsman greedy model soup for Hydra3 v7.2 checkpoints."
    )
    ap.add_argument("checkpoints", nargs="*", help="Explicit checkpoint paths to soup")
    ap.add_argument(
        "--snapshot-dir", type=Path, default=None, help="Directory to scan for snapshots"
    )
    ap.add_argument(
        "--glob", default="actor.ema.gen*.safetensors", help="Glob within --snapshot-dir"
    )
    ap.add_argument("--last-n", type=int, default=9, help="Last N matching snapshots to include")
    ap.add_argument("--out", type=Path, default=None, help="Output .safetensors path")
    ap.add_argument("--weights", default="", help="Optional comma-separated non-negative weights")
    ap.add_argument("--greedy", action="store_true", help="Run Wortsman greedy soup selection")
    ap.add_argument(
        "--eval-cmd",
        default="",
        help="Shell command template with {ckpt} and {json_out} placeholders for --greedy",
    )
    ap.add_argument("--min-gain", type=float, default=0.0, help="Minimum PL120 gain to accept")
    ap.add_argument(
        "--check-distances", action="store_true", help="Print consecutive L2/cosine stats"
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

    metas, ref_specs = validate_v72_candidates(paths)
    print(
        f"[SOUP-V72] Validated {len(paths)} v7.2 checkpoints "
        f"({len(ref_specs)} tensors, arch={metas[-1].get('arch', '?')}): "
        f"{[p.name for p in paths]}",
        flush=True,
    )

    dists = compute_basin_diagnostics(paths) if (args.check_distances or args.dry_run) else []
    for row in dists:
        print(
            f"  [BASIN] {row['from']} -> {row['to']}: "
            f"rel_l2={row['rel_l2']:.5f} cos={row['cosine']:.6f}",
            flush=True,
        )

    if args.dry_run:
        return 0
    if args.out is None:
        raise SystemExit("--out is required unless --dry-run is set")

    if args.greedy:
        if not args.eval_cmd:
            raise SystemExit("--eval-cmd with {ckpt} and {json_out} is required for --greedy")
        summary = run_greedy_soup(paths, args.out, args.eval_cmd, min_gain=args.min_gain)
    else:
        weights = (
            [float(tok.strip()) for tok in args.weights.split(",") if tok.strip()]
            if args.weights.strip()
            else None
        )
        summary = average_v72_checkpoints(paths, args.out, weights=weights)

    if dists:
        summary["basin_diagnostics"] = dists
    if args.json_report is not None:
        args.json_report.parent.mkdir(parents=True, exist_ok=True)
        args.json_report.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[SOUP-V72 DONE] wrote {summary['out_path']} "
        f"(count={summary['count']}, max_gen={summary['max_gen']}, sha={summary['out_sha256'][:12]})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
