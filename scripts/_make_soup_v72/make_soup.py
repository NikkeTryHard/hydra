"""FP64 checkpoint averaging, SimBaV2 row renormalization, and Wortsman greedy soup selection."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import shlex
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .soup_io import (
    DEFAULT_MIN_GAIN,
    PRESERVE_META_KEYS,
    SIMBAV2_RMS_EPS,
    SIMBAV2_ROW_UNIT_KEYS,
    STRIP_META_KEYS,
    _extract_gen,
    _load_f32_tensors,
    _norm_meta_val,
    sha256_file,
    validate_v72_candidates,
    write_safetensors_atomic,
)


def _has_nonzero_simbav2_rows(arr: np.ndarray) -> bool:
    """Return True iff a 2D+ SimBaV2 weight matrix has at least one non-zero row."""
    if arr.ndim < 2 or arr.size == 0:
        return False
    return bool(np.any(np.sum(arr * arr, axis=-1) > 0.0))


def _renorm_simbav2_rows_f64(arr: np.ndarray, eps: float = SIMBAV2_RMS_EPS) -> np.ndarray:
    """Re-project non-zero SimBaV2 Hyper-MLP weight rows onto the unit L2 sphere in FP64."""
    row_sq = np.sum(arr * arr, axis=-1, keepdims=True)
    nonzero = row_sq > 0.0
    row_inv = 1.0 / np.sqrt(row_sq + float(eps))
    return np.where(nonzero, arr * row_inv, arr)


def average_v72_checkpoints(
    paths: Sequence[Path],
    out_path: Path,
    *,
    weights: Sequence[float] | None = None,
    allow_negative_weights: bool = False,
    allow_mixed_ema: bool = False,
    allow_eval_ema: bool = False,
    renorm_simbav2_rows: bool | None = None,
    anchor_index: int = 0,
    soup_kind: str = "soup_uniform",
    extra_meta: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Average v7.2 checkpoints in FP64 and atomically write C-contiguous F32 safetensors."""
    metas, ref_specs = validate_v72_candidates(
        paths,
        allow_mixed_ema=allow_mixed_ema,
        allow_eval_ema=allow_eval_ema,
    )
    n = len(paths)
    if not (0 <= anchor_index < n):
        raise ValueError(f"anchor_index {anchor_index} out of range for {n} checkpoints")

    if weights is None:
        w_arr = np.full((n,), 1.0 / float(n), dtype=np.float64)
    else:
        if len(weights) != n:
            raise ValueError(f"weights length {len(weights)} != checkpoints length {n}")
        w_arr = np.asarray(weights, dtype=np.float64)
        if not np.all(np.isfinite(w_arr)):
            raise ValueError(f"weights must be finite, got {weights}")
        w_sum = float(np.sum(w_arr))
        if allow_negative_weights:
            if abs(w_sum - 1.0) >= 1.0e-6:
                raise ValueError(
                    "affine weights with allow_negative_weights=True must sum to 1.0 "
                    f"within 1e-6, got sum={w_sum:.10f}"
                )
        else:
            if np.any(w_arr < 0.0):
                raise ValueError(
                    f"weights must be finite and non-negative, got {weights} "
                    "(pass --allow-negative-weights for signed affine synthesis)"
                )
            if w_sum <= 0.0:
                raise ValueError("weights sum must be positive")
            w_arr = w_arr / w_sum

    keys = sorted(ref_specs)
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
                "weight": round(wi, 10),
                "sha256": sha256_file(p),
            }
        )
        if wi == 0.0:
            continue
        tensors = _load_f32_tensors(p)
        for k in keys:
            accum[k] += wi * tensors[k].astype(np.float64, copy=False)

    anchor_meta = metas[anchor_index]
    has_simbav2 = any(
        (sb_key in accum) and _has_nonzero_simbav2_rows(accum[sb_key])
        for sb_key in SIMBAV2_ROW_UNIT_KEYS
    )
    do_renorm_sb = has_simbav2 if renorm_simbav2_rows is None else bool(renorm_simbav2_rows)
    renormed_sb_keys: list[str] = []
    if do_renorm_sb:
        for sb_key in SIMBAV2_ROW_UNIT_KEYS:
            if (sb_key in accum) and _has_nonzero_simbav2_rows(accum[sb_key]):
                accum[sb_key] = _renorm_simbav2_rows_f64(accum[sb_key], eps=SIMBAV2_RMS_EPS)
                renormed_sb_keys.append(sb_key)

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
    for k in PRESERVE_META_KEYS:
        if k in anchor_meta and anchor_meta[k] != "" and k not in STRIP_META_KEYS:
            out_meta[k] = _norm_meta_val(k, anchor_meta[k])
    out_meta["is_ema"] = "true"
    out_meta["ema_kind"] = soup_kind
    out_meta["gen"] = str(max_gen)
    if max_decs > 0:
        out_meta["total_decisions"] = str(max_decs)
    out_meta["soup_count"] = str(n)
    out_meta["soup_tensor_sha256"] = digest.hexdigest()[:16]
    out_meta["soup_sources_json"] = json.dumps(sources, separators=(",", ":"))
    if renormed_sb_keys:
        out_meta["soup_renorm_simbav2_rows"] = "true"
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
        "anchor_file": paths[anchor_index].name,
        "renorm_simbav2_keys": renormed_sb_keys,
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
    if not (math.isfinite(pl) and math.isfinite(se)):
        raise ValueError(f"{json_out}: non-finite eval score pl120={pl!r}, se={se!r}")
    return pl, se


def run_greedy_soup(
    paths: Sequence[Path],
    out_path: Path,
    eval_cmd_template: str,
    *,
    min_gain: float = DEFAULT_MIN_GAIN,
    work_dir: Path | None = None,
    allow_mixed_ema: bool = False,
    allow_eval_ema: bool = False,
    renorm_simbav2_rows: bool | None = None,
) -> dict[str, Any]:
    """Run Wortsman greedy soup selection over v7.2 checkpoints using ``eval_cmd_template``."""
    if "{ckpt}" not in eval_cmd_template or "{json_out}" not in eval_cmd_template:
        raise ValueError("--eval-cmd must contain both {ckpt} and {json_out} placeholders")
    validate_v72_candidates(
        paths,
        allow_mixed_ema=allow_mixed_ema,
        allow_eval_ema=allow_eval_ema,
    )

    if work_dir is not None:
        base_work_dir = Path(work_dir)
        created_default_work_dir = False
    else:
        base_work_dir = out_path.parent / ".soup_work"
        created_default_work_dir = not base_work_dir.exists()
    base_work_dir.mkdir(parents=True, exist_ok=True)

    try:
        with tempfile.TemporaryDirectory(prefix="hydra3_soup_v72_", dir=base_work_dir) as td:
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
                try:
                    average_v72_checkpoints(
                        trial_paths,
                        trial_ckpt,
                        allow_mixed_ema=allow_mixed_ema,
                        allow_eval_ema=allow_eval_ema,
                        renorm_simbav2_rows=renorm_simbav2_rows,
                        soup_kind="soup_greedy_trial",
                    )
                    pl, se = _run_eval_cmd(eval_cmd_template, trial_ckpt, trial_json)
                finally:
                    trial_ckpt.unlink(missing_ok=True)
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
                allow_mixed_ema=allow_mixed_ema,
                allow_eval_ema=allow_eval_ema,
                renorm_simbav2_rows=renorm_simbav2_rows,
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
    finally:
        if created_default_work_dir and base_work_dir.exists():
            with contextlib.suppress(OSError):
                base_work_dir.rmdir()
