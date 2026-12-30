"""FP64 basin diagnostics for checkpoint trajectories."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .soup_io import (
    DEFAULT_BASIN_STEP_COS_MAX,
    _extract_gen,
    _inspect_checkpoint,
    _load_f32_tensors,
)


def compute_basin_diagnostics(
    paths: Sequence[Path],
    *,
    max_step_delta_cos: float = DEFAULT_BASIN_STEP_COS_MAX,
    sort_by_gen: bool = True,
) -> dict[str, Any]:
    """Compute FP64 raw parameter cosine and consecutive step-delta cosine basin diagnostics.

    For ordered checkpoints ``theta_0, ..., theta_{n-1}`` (sorted stably by gen metadata when
    ``sort_by_gen=True``), computes both:
      - ``raw_param_cos`` = ``cos(theta_{i-1}, theta_i)`` (visibility / backward compatibility)
      - ``step_delta_cos`` = ``cos(theta_i - theta_{i-1}, theta_{i+1} - theta_i)`` across triples

    The basin gate requires ``len(paths) >= 3`` and ``mean_step_delta_cos < max_step_delta_cos``.
    """
    if not paths:
        return {
            "ordered_files": [],
            "ordered_gens": [],
            "pairs": [],
            "step_deltas": [],
            "step_delta_cos_values": [],
            "mean_step_delta_cos": None,
            "min_step_delta_cos": None,
            "max_step_delta_cos": None,
            "threshold": float(max_step_delta_cos),
            "basin_gate_passed": False,
            "status": "INSUFFICIENT_CHECKPOINTS",
            "warning": "Basin gate requires >= 3 ordered checkpoints; got 0.",
        }

    indexed_items: list[tuple[int, int, Path]] = []
    for idx, p in enumerate(paths):
        meta, _specs, _ = _inspect_checkpoint(p)
        indexed_items.append((_extract_gen(p, meta), idx, p))
    if sort_by_gen:
        indexed_items.sort(key=lambda item: (item[0], item[1]))

    ordered_paths = [p for _g, _i, p in indexed_items]
    ordered_gens = [g for g, _i, _p in indexed_items]
    ordered_files = [p.name for p in ordered_paths]

    pairs: list[dict[str, Any]] = []
    step_deltas: list[dict[str, Any]] = []
    step_delta_cos_values: list[float] = []
    has_zero_step = False

    if len(ordered_paths) >= 2:
        prev_prev_t: dict[str, np.ndarray] | None = None
        prev_t = _load_f32_tensors(ordered_paths[0])
        keys = sorted(prev_t)
        for idx in range(1, len(ordered_paths)):
            cur_t = _load_f32_tensors(ordered_paths[idx])
            diff_sq = 0.0
            prev_sq = 0.0
            cur_sq = 0.0
            dot = 0.0
            d1_sq = 0.0
            d2_sq = 0.0
            d12_dot = 0.0
            for k in keys:
                a = prev_t[k].astype(np.float64, copy=False).ravel()
                b = cur_t[k].astype(np.float64, copy=False).ravel()
                d2 = b - a
                diff_sq += float(np.dot(d2, d2))
                prev_sq += float(np.dot(a, a))
                cur_sq += float(np.dot(b, b))
                dot += float(np.dot(a, b))
                if prev_prev_t is not None:
                    z = prev_prev_t[k].astype(np.float64, copy=False).ravel()
                    d1 = a - z
                    d1_sq += float(np.dot(d1, d1))
                    d2_sq += float(np.dot(d2, d2))
                    d12_dot += float(np.dot(d1, d2))

            rel_l2 = math.sqrt(diff_sq / max(prev_sq, 1.0e-30))
            raw_cos = max(-1.0, min(1.0, dot / max(math.sqrt(prev_sq * cur_sq), 1.0e-30)))
            pairs.append(
                {
                    "from": ordered_paths[idx - 1].name,
                    "to": ordered_paths[idx].name,
                    "from_gen": ordered_gens[idx - 1],
                    "to_gen": ordered_gens[idx],
                    "rel_l2": rel_l2,
                    "raw_param_cos": raw_cos,
                    "cosine": raw_cos,
                }
            )
            if prev_prev_t is not None:
                norm_d1 = math.sqrt(max(d1_sq, 0.0))
                norm_d2 = math.sqrt(max(d2_sq, 0.0))
                denom = norm_d1 * norm_d2
                if denom <= 1.0e-30:
                    has_zero_step = True
                    delta_cos = 1.0
                else:
                    delta_cos = max(-1.0, min(1.0, d12_dot / denom))
                step_delta_cos_values.append(delta_cos)
                step_deltas.append(
                    {
                        "prev": ordered_paths[idx - 2].name,
                        "mid": ordered_paths[idx - 1].name,
                        "next": ordered_paths[idx].name,
                        "prev_gen": ordered_gens[idx - 2],
                        "mid_gen": ordered_gens[idx - 1],
                        "next_gen": ordered_gens[idx],
                        "step_delta_cos": delta_cos,
                        "prev_delta_l2": norm_d1,
                        "next_delta_l2": norm_d2,
                    }
                )
            prev_prev_t = prev_t
            prev_t = cur_t

    if len(ordered_paths) < 3:
        return {
            "ordered_files": ordered_files,
            "ordered_gens": ordered_gens,
            "pairs": pairs,
            "step_deltas": step_deltas,
            "step_delta_cos_values": step_delta_cos_values,
            "mean_step_delta_cos": None,
            "min_step_delta_cos": None,
            "max_step_delta_cos": None,
            "threshold": float(max_step_delta_cos),
            "basin_gate_passed": False,
            "status": "INSUFFICIENT_CHECKPOINTS",
            "warning": (
                "Basin gate requires >= 3 ordered checkpoints to compute step_delta_cos; "
                f"got {len(ordered_paths)}."
            ),
        }

    mean_cos = float(sum(step_delta_cos_values) / len(step_delta_cos_values))
    min_cos = float(min(step_delta_cos_values))
    max_cos = float(max(step_delta_cos_values))
    passed = (not has_zero_step) and (mean_cos < float(max_step_delta_cos))
    warning: str | None = None
    if has_zero_step:
        warning = (
            "Zero parameter movement detected between consecutive checkpoints; "
            "step_delta_cos is degenerate and basin gate failed."
        )
    elif not passed:
        warning = (
            f"mean_step_delta_cos={mean_cos:.5f} >= {max_step_delta_cos:.2f} "
            "(trajectory is still moving linearly; avoid souping until basin curvature settles)."
        )
    return {
        "ordered_files": ordered_files,
        "ordered_gens": ordered_gens,
        "pairs": pairs,
        "step_deltas": step_deltas,
        "step_delta_cos_values": step_delta_cos_values,
        "mean_step_delta_cos": mean_cos,
        "min_step_delta_cos": min_cos,
        "max_step_delta_cos": max_cos,
        "threshold": float(max_step_delta_cos),
        "basin_gate_passed": passed,
        "status": "PASS" if passed else "FAIL",
        "warning": warning,
    }
