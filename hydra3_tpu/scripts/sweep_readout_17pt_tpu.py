"""Phase B2 17-Point BF16-Quantized Readout Sweep with Trajectory-Class Reuse on TPU.

Implements Report #6.1 (#7) Phase B2 (§1.3–§1.6, §9):
  - Stage 0 (FAIL-CLOSED): 100% bit-exact multi-head row-0 parity vs deployed single-head
    greedy eval AND 100.0% bit-identical mid-hanchan snapshot/restore resume identity gate
    (`256/256` deals matching exact `rank4` and `score4`, plus forced-first-action check).
  - Stage 1 (Pass 1): Full incumbent match (`w_0`, row 0 of `W_M`) evaluating all `M <= 24`
    BF16-quantized readouts in ONE fused 24-ch VMEM MXU matmul via
    `edit_scorer_all_k_multihead_vmem`, tracking earliest disagreement tick/action per
    candidate and saving at most ONE `ExtEvalPool` snapshot per unique `(deal, tick)`.
  - Stage 2 (Pass 2): Unbiased trajectory-class reuse continuation sampling one divergent
    candidate `i_star ~ Uniform(D_omega)` per divergent deal, resuming from its exact
    first-disagreement snapshot with `force_first_actions`, tracking exact class membership
    `k = |C|` along the continuation, and forming the exact unbiased estimator:
        Delta_hat_i = (d_omega / k) * 1_{i in C} * (Y_C - Y_0).
  - Quad-clustered SEs, Report #7 §9 efficiency metric `eff = 1 / (Var * wall_s)` vs naive
    16-pass paired evaluation, fragmentation kill-criterion (`mean_k_class < 1.5`), and
    optional bit-preserving `.safetensors` export modifying ONLY `scorer.w_out`.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import itertools
import json
import math
import os
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_GRID_SCALES_STR: str = (
    "0.0,-0.35,-0.25,-0.18,-0.12,-0.08,-0.04,-0.02,-0.01,0.01,0.02,0.04,0.08,0.12,0.18,0.25,0.35"
)
MAX_MULTIHEAD_M: int = 24
U_PL120: np.ndarray = np.array([90.0, 50.0, -10.0, -130.0], dtype=np.float64)
RESERVED_NON_SELECTION_SEEDS: frozenset[int] = frozenset({71000, 91000})
K_Z95: float = 1.9599639845400542


def _parse_int_tuple(raw: str) -> tuple[int, ...]:
    s = raw.strip()
    if not s:
        return ()
    return tuple(int(tok.strip()) for tok in s.split(",") if tok.strip())


def parse_and_normalize_grid_scales(raw: str | Sequence[float]) -> np.ndarray:
    """Parse grid scales, forcing index `0` to be `0.0` (incumbent) with `2 <= M <= 24`."""
    if isinstance(raw, str):
        tokens = [tok.strip() for tok in raw.split(",") if tok.strip()]
        vals = [float(tok) for tok in tokens]
    else:
        vals = [float(v) for v in raw]
    if not vals:
        raise ValueError("grid_scales must not be empty")
    if any(not math.isfinite(v) for v in vals):
        raise ValueError(f"grid_scales contains non-finite values: {vals!r}")

    nonzero: list[float] = []
    for v in vals:
        if abs(v) <= 1.0e-12:
            continue
        nonzero.append(float(v))
    nonzero.sort()

    for idx in range(1, len(nonzero)):
        if abs(nonzero[idx] - nonzero[idx - 1]) <= 1.0e-12:
            raise ValueError(
                f"grid_scales contains duplicate non-zero scale {nonzero[idx]!r}: {vals!r}"
            )

    grid = np.array([0.0, *nonzero], dtype=np.float64)
    m_heads = int(grid.size)
    if not (2 <= m_heads <= MAX_MULTIHEAD_M):
        raise ValueError(
            f"Normalized grid size M={m_heads} (including index-0 incumbent 0.0) must be "
            f"in [2, {MAX_MULTIHEAD_M}]"
        )
    return grid


def round_f32_to_bf16_f32(arr: np.ndarray) -> np.ndarray:
    """Exact IEEE-754 round-to-nearest-even FP32 -> BF16 -> FP32 quantization in pure NumPy."""
    f32 = np.ascontiguousarray(np.asarray(arr, dtype=np.float32))
    if not bool(np.all(np.isfinite(f32))):
        raise ValueError("Cannot BF16-quantize non-finite float32 array")
    u32 = f32.view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = (u32 + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32).copy()


def build_bf16_readout_grid(
    w0: np.ndarray,
    direction: np.ndarray,
    grid_scales: np.ndarray,
    *,
    normalize_dir_to_w0: bool = False,
) -> tuple[np.ndarray, dict[str, float | int]]:
    """Build `[M, W]` BF16-quantized readout matrix stored as FP32 with row `0 == bf16(w_0)`."""
    w0_f32 = np.ascontiguousarray(np.asarray(w0, dtype=np.float32).reshape(-1))
    d_f32 = np.ascontiguousarray(np.asarray(direction, dtype=np.float32).reshape(-1))
    if w0_f32.shape != d_f32.shape:
        raise ValueError(f"w0 shape {w0_f32.shape} != direction shape {d_f32.shape}")
    if not bool(np.all(np.isfinite(w0_f32))) or not bool(np.all(np.isfinite(d_f32))):
        raise ValueError("w0 and direction must be finite")

    norm_w0 = float(np.linalg.norm(w0_f32.astype(np.float64)))
    norm_d_raw = float(np.linalg.norm(d_f32.astype(np.float64)))
    if norm_d_raw <= 0.0:
        raise ValueError("Direction vector has zero norm")

    if normalize_dir_to_w0 and norm_w0 > 0.0:
        d_eff = (d_f32.astype(np.float64) * (norm_w0 / norm_d_raw)).astype(np.float32)
    else:
        d_eff = d_f32
    norm_d_eff = float(np.linalg.norm(d_eff.astype(np.float64)))
    cos_w0_d = (
        float(np.dot(w0_f32.astype(np.float64), d_eff.astype(np.float64)) / (norm_w0 * norm_d_eff))
        if (norm_w0 > 0.0 and norm_d_eff > 0.0)
        else 0.0
    )

    scales = np.asarray(grid_scales, dtype=np.float64).reshape(-1)
    if scales.size < 2 or abs(float(scales[0])) > 1.0e-12:
        raise ValueError("grid_scales[0] must be 0.0 (incumbent)")

    m_heads = int(scales.size)
    width = int(w0_f32.size)
    w_grid = np.empty((m_heads, width), dtype=np.float32)
    w_grid[0] = round_f32_to_bf16_f32(w0_f32)
    for i in range(1, m_heads):
        cand_f32 = (w0_f32.astype(np.float64) + float(scales[i]) * d_eff.astype(np.float64)).astype(
            np.float32
        )
        w_grid[i] = round_f32_to_bf16_f32(cand_f32)

    distinct_rows = int(np.unique(w_grid.view(np.uint32), axis=0).shape[0])
    meta: dict[str, float | int] = {
        "norm_w0": norm_w0,
        "norm_d_raw": norm_d_raw,
        "norm_d_eff": norm_d_eff,
        "cos_w0_d": cos_w0_d,
        "n_heads": m_heads,
        "n_distinct_bf16_rows": distinct_rows,
    }
    return w_grid, meta


_DIRECTION_ARRAY_KEYS: tuple[str, ...] = (
    "directions",
    "directions_perp_matched",
    "directions_perp",
    "directions_raw",
)


def load_directions_npz(
    npz_path: str | Path,
    direction_name: str,
    *,
    expected_width: int,
) -> tuple[np.ndarray | None, np.ndarray | None, list[tuple[str, np.ndarray]]]:
    """Load `w0`, `b_out`, and selected `(name, d [W])` pairs from `diag_readout_geom_tpu.py`."""
    p = Path(npz_path)
    if not p.is_file():
        raise FileNotFoundError(f"directions-npz not found: {p}")

    with np.load(str(p), allow_pickle=False) as data:
        keys = set(data.files)
        dir_key = next((k for k in _DIRECTION_ARRAY_KEYS if k in keys), None)
        if dir_key is None or "direction_names" not in keys:
            raise KeyError(
                f"{p} must contain 'direction_names' and one of {list(_DIRECTION_ARRAY_KEYS)}, "
                f"got keys={sorted(keys)}"
            )
        dirs_arr = np.asarray(data[dir_key], dtype=np.float32)
        names_raw = np.asarray(data["direction_names"]).reshape(-1)
        w0_arr = np.asarray(data["w0"], dtype=np.float32).reshape(-1) if "w0" in keys else None
        b_out_arr = (
            np.asarray(data["b_out"], dtype=np.float32).reshape(-1) if "b_out" in keys else None
        )

    if dirs_arr.ndim != 2 or int(dirs_arr.shape[1]) != int(expected_width):
        raise ValueError(f"Expected directions shape [D, {expected_width}], got {dirs_arr.shape}")
    if int(names_raw.size) != int(dirs_arr.shape[0]):
        raise ValueError(
            f"direction_names length {names_raw.size} != directions rows {dirs_arr.shape[0]}"
        )
    if w0_arr is not None and int(w0_arr.size) != int(expected_width):
        raise ValueError(f"Expected w0 length {expected_width}, got {w0_arr.size}")

    names: list[str] = []
    for item in names_raw:
        if isinstance(item, (bytes, np.bytes_)):
            names.append(item.decode("utf-8"))
        else:
            names.append(str(item))

    req = direction_name.strip()
    if not req or req.lower() == "all":
        selected = [(names[i], dirs_arr[i].copy()) for i in range(len(names))]
    else:
        wanted = [tok.strip() for tok in req.split(",") if tok.strip()]
        exact_map = {nm: idx for idx, nm in enumerate(names)}
        lower_map = {nm.lower(): idx for idx, nm in enumerate(names)}
        selected = []
        seen_idx: set[int] = set()
        for tok in wanted:
            idx = exact_map.get(tok)
            if idx is None:
                idx = lower_map.get(tok.lower())
            if idx is None:
                raise ValueError(
                    f"Requested --direction-name {tok!r} not found in {p}; available={names}"
                )
            if idx not in seen_idx:
                seen_idx.add(idx)
                selected.append((names[idx], dirs_arr[idx].copy()))

    if not selected:
        raise ValueError(f"No directions selected from {p}")
    return w0_arr, b_out_arr, selected


def save_tuned_readout_ckpt(
    src_ckpt: str | Path,
    dst_ckpt: str | Path,
    w_new_bf16_f32: np.ndarray,
    *,
    extra_metadata: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Write a clean `.safetensors` copy of `src_ckpt` modifying ONLY `scorer.w_out`."""
    from safetensors import safe_open as st_safe_open
    from safetensors.numpy import save_file as st_save_numpy

    src_path = Path(src_ckpt)
    dst_path = Path(dst_ckpt)
    if not src_path.is_file():
        raise FileNotFoundError(f"Source actor checkpoint not found: {src_path}")

    tensors: dict[str, np.ndarray] = {}
    with st_safe_open(str(src_path), framework="numpy") as fh:
        raw_meta = fh.metadata()
        meta: dict[str, str] = dict(raw_meta) if raw_meta else {}
        for k in list(fh.keys()):
            tensors[k] = np.ascontiguousarray(np.array(fh.get_tensor(k), copy=True))

    if "scorer.w_out" not in tensors:
        raise KeyError(f"Source checkpoint {src_path} does not contain 'scorer.w_out'")
    orig_w_out = tensors["scorer.w_out"]
    if orig_w_out.dtype != np.float32:
        raise ValueError(f"Expected scorer.w_out dtype float32, got {orig_w_out.dtype}")

    w_quant = round_f32_to_bf16_f32(
        np.asarray(w_new_bf16_f32, dtype=np.float32).reshape(orig_w_out.shape)
    )
    tensors["scorer.w_out"] = np.ascontiguousarray(w_quant, dtype=np.float32)

    if extra_metadata:
        for mk, mv in extra_metadata.items():
            meta[str(mk)] = str(mv)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_name(f"{dst_path.name}.tmp.{os.getpid()}")
    try:
        st_save_numpy(tensors, str(tmp_path), metadata=meta)
        with tmp_path.open("rb") as fh_sync:
            os.fsync(fh_sync.fileno())
        os.replace(tmp_path, dst_path)
    except BaseException:
        if tmp_path.exists():
            with contextlib.suppress(OSError):
                tmp_path.unlink()
        raise

    # Fail-closed read-back verification: every non-w_out tensor must be bit-identical.
    n_verified_unchanged = 0
    with (
        st_safe_open(str(src_path), framework="numpy") as fh_src,
        st_safe_open(str(dst_path), framework="numpy") as fh_dst,
    ):
        src_keys = set(fh_src.keys())
        dst_keys = set(fh_dst.keys())
        if src_keys != dst_keys:
            raise RuntimeError(
                f"Saved checkpoint key mismatch: missing={sorted(src_keys - dst_keys)}, "
                f"extra={sorted(dst_keys - src_keys)}"
            )
        for k in sorted(src_keys):
            a_src = fh_src.get_tensor(k)
            a_dst = fh_dst.get_tensor(k)
            if k == "scorer.w_out":
                if a_dst.dtype != np.float32 or not np.array_equal(
                    a_dst.view(np.uint32), w_quant.view(np.uint32)
                ):
                    raise RuntimeError("Saved scorer.w_out does not match target BF16 bits")
            else:
                if a_src.dtype != a_dst.dtype or a_src.shape != a_dst.shape:
                    raise RuntimeError(f"Tensor {k!r} shape/dtype changed during export")
                if not np.array_equal(a_src.view(np.uint8), a_dst.view(np.uint8)):
                    raise RuntimeError(f"Tensor {k!r} bytes mutated during readout-only export")
                n_verified_unchanged += 1

    l2_delta = float(np.linalg.norm((w_quant - orig_w_out).astype(np.float64)))
    return {
        "dst_ckpt": str(dst_path),
        "n_tensors_total": len(tensors),
        "n_tensors_verified_bit_identical": n_verified_unchanged,
        "w_out_l2_delta": l2_delta,
        "w_out_max_abs_delta": float(np.max(np.abs((w_quant - orig_w_out).astype(np.float64)))),
    }


def _atomic_write_json(path: str | Path, payload: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.tmp.{os.getpid()}")
    try:
        text = json.dumps(payload, indent=2) + "\n"
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, p)
    except BaseException:
        if tmp.exists():
            with contextlib.suppress(OSError):
                tmp.unlink()
        raise


def _cluster_mean_and_var(
    values_nm: np.ndarray,
    cluster_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Compute exact overall mean and cluster-robust variance of the mean across `cluster_ids`.

    When every cluster has equal size (e.g., 4 seat rotations per duplicate-deal quad), this
    reduces identically to `var(cluster_means, ddof=1) / Q`. For unbalanced clusters it uses
    the standard survey cluster-residual variance `(Q / (Q - 1)) * sum_q r_q^2 / N^2`.
    """
    vals = np.asarray(values_nm, dtype=np.float64)
    cids = np.asarray(cluster_ids, dtype=np.int64).reshape(-1)
    n_deals, m_heads = vals.shape
    if cids.shape != (n_deals,):
        raise ValueError(f"cluster_ids shape {cids.shape} != ({n_deals},)")
    if n_deals == 0:
        return np.zeros(m_heads, dtype=np.float64), np.zeros(m_heads, dtype=np.float64), 0

    means = np.mean(vals, axis=0)
    _, inv_idx = np.unique(cids, return_inverse=True)
    n_clusters = int(np.max(inv_idx)) + 1
    if n_clusters < 2:
        return means, np.zeros(m_heads, dtype=np.float64), n_clusters

    residuals = vals - means[None, :]
    cluster_resid_sums = np.zeros((n_clusters, m_heads), dtype=np.float64)
    np.add.at(cluster_resid_sums, inv_idx, residuals)
    scale = float(n_clusters) / float(n_clusters - 1)
    var_means = (
        scale * np.sum(cluster_resid_sums * cluster_resid_sums, axis=0) / float(n_deals * n_deals)
    )
    return means, np.maximum(var_means, 0.0), n_clusters


def compute_trajectory_class_reuse_estimates(
    y0: np.ndarray,
    yc: np.ndarray,
    diverged_mask: np.ndarray,
    in_class_mask: np.ndarray,
    cluster_ids: np.ndarray,
    grid_scales: np.ndarray,
    *,
    wall_s: float = 1.0,
    pass1_wall_s: float = 0.0,
    pass2_wall_s: float = 0.0,
    min_k_class_kill: float = 1.5,
    p4_0: np.ndarray | None = None,
    p4_c: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute exact unbiased trajectory-class reuse estimates, quad-clustered SEs, and efficiency.

    For each deal `g` with `d_omega[g] = |D_omega[g]|` divergent candidates (`i in 1..M-1`) and
    sampled trajectory class `C_g` of size `k[g] = |C_g| >= 1`:
        Delta_hat[g, i] = (d_omega[g] / k[g]) * 1_{i in C_g} * (Y_C[g] - Y_0[g])
    for `i in D_omega[g]`, and `0.0` for `i == 0` or `i not in D_omega[g]`.
    """
    y0_f64 = np.asarray(y0, dtype=np.float64).reshape(-1)
    yc_f64 = np.asarray(yc, dtype=np.float64).reshape(-1)
    div_m = np.asarray(diverged_mask, dtype=np.bool_)
    cls_m = np.asarray(in_class_mask, dtype=np.bool_)
    cids = np.asarray(cluster_ids, dtype=np.int64).reshape(-1)
    scales = np.asarray(grid_scales, dtype=np.float64).reshape(-1)

    n_deals = int(y0_f64.size)
    if div_m.ndim != 2 or cls_m.ndim != 2:
        raise ValueError(
            f"diverged_mask {div_m.shape} and in_class_mask {cls_m.shape} must be 2D [N, M]"
        )
    m_heads = int(div_m.shape[1])
    if (
        n_deals == 0
        or m_heads < 2
        or yc_f64.shape != (n_deals,)
        or div_m.shape != (n_deals, m_heads)
        or cls_m.shape != (n_deals, m_heads)
        or cids.shape != (n_deals,)
        or scales.shape != (m_heads,)
    ):
        raise ValueError(
            "Inconsistent input shapes for compute_trajectory_class_reuse_estimates: "
            f"y0={y0_f64.shape}, yc={yc_f64.shape}, div={div_m.shape}, "
            f"cls={cls_m.shape}, cids={cids.shape}, scales={scales.shape}"
        )
    if bool(np.any(div_m[:, 0])) or bool(np.any(cls_m[:, 0])):
        raise ValueError("Row/column 0 is incumbent and must be False in diverged/in_class masks")
    if not bool(np.all(cls_m <= div_m)):
        raise ValueError("in_class_mask must be a subset of diverged_mask")

    d_omega = np.sum(div_m[:, 1:], axis=1, dtype=np.int64)
    k_class = np.sum(cls_m[:, 1:], axis=1, dtype=np.int64)
    has_div = d_omega > 0
    if bool(np.any(k_class[has_div] < 1)) or bool(np.any(k_class[has_div] > d_omega[has_div])):
        raise ValueError("Divergent deals must satisfy 1 <= k_class <= d_omega")
    if bool(np.any(k_class[~has_div] != 0)):
        raise ValueError("Non-divergent deals (d_omega == 0) must have k_class == 0")

    is_mult = np.where(has_div, d_omega.astype(np.float64) / np.maximum(k_class, 1), 0.0)
    dy = yc_f64 - y0_f64
    delta_hat = np.where(cls_m, (is_mult * dy)[:, None], 0.0)
    # Unbiased per-deal estimator of (Y_i - Y_0)^2 under conditional IS:
    # E[(d_omega / k) * 1_{i in C} * (Y_C - Y_0)^2 | omega] = (Y_i - Y_0)^2.
    hat_sq_true = np.where(cls_m, (is_mult * (dy * dy))[:, None], 0.0)

    mean_delta, var_mean_reuse, n_quads = _cluster_mean_and_var(delta_hat, cids)
    se_delta = np.sqrt(var_mean_reuse)

    has_avoid4 = p4_0 is not None and p4_c is not None
    if has_avoid4:
        p4_0_f64 = np.asarray(p4_0, dtype=np.float64).reshape(-1)
        p4_c_f64 = np.asarray(p4_c, dtype=np.float64).reshape(-1)
        if p4_0_f64.shape != (n_deals,) or p4_c_f64.shape != (n_deals,):
            raise ValueError("p4_0 and p4_c must match y0 shape")
        dp4 = p4_c_f64 - p4_0_f64
        delta_hat_avoid4 = np.where(cls_m, (is_mult * dp4)[:, None], 0.0)
        mean_avoid4, var_avoid4, _ = _cluster_mean_and_var(delta_hat_avoid4, cids)
        se_avoid4 = np.sqrt(var_avoid4)
    else:
        mean_avoid4 = np.zeros(m_heads, dtype=np.float64)
        se_avoid4 = np.zeros(m_heads, dtype=np.float64)

    n_deals_div = int(np.sum(has_div))
    any_div_rate = float(n_deals_div) / float(n_deals)
    mean_d_omega_all = float(np.mean(d_omega))
    if n_deals_div > 0:
        d_div = d_omega[has_div].astype(np.float64)
        k_div = k_class[has_div].astype(np.float64)
        mean_d_omega = float(np.mean(d_div))
        mean_k_class = float(np.mean(k_div))
        median_k_class = float(np.median(k_div))
        mean_is_mult = float(np.mean(d_div / k_div))
        # Exact unbiased estimator of E[R / d_omega | d_omega > 0], where R is the number
        # of distinct divergent trajectories on a deal (since E[1/k | omega] = R / d_omega).
        unique_traj_frac = float(np.mean(1.0 / k_div))
        singleton_traj_frac = float(np.mean(k_div == 1.0))
    else:
        mean_d_omega = 0.0
        mean_k_class = 0.0
        median_k_class = 0.0
        mean_is_mult = 0.0
        unique_traj_frac = 0.0
        singleton_traj_frac = 0.0

    eff_wall_s = max(float(wall_s), 1.0e-9)
    eff_pass1_s = float(pass1_wall_s) if float(pass1_wall_s) > 0.0 else 0.5 * eff_wall_s
    eff_pass2_s = (
        float(pass2_wall_s) if float(pass2_wall_s) > 0.0 else max(0.0, eff_wall_s - eff_pass1_s)
    )
    naive_16pass_wall_s = float(m_heads) * eff_pass1_s
    div_rates = np.mean(div_m, axis=0)
    naive_skip_nondiv_wall_s = eff_pass1_s * (1.0 + float(np.sum(div_rates[1:])))
    compute_speedup_vs_naive = naive_16pass_wall_s / eff_wall_s

    candidates: list[dict[str, Any]] = []
    eff_reuse_vals: list[float] = []
    eff_naive_vals: list[float] = []
    eff_gain_vals: list[float] = []
    var_infl_vals: list[float] = []

    for i in range(m_heads):
        d_pl = float(mean_delta[i])
        se_pl = float(se_delta[i])
        z_pl = (d_pl / se_pl) if se_pl > 1.0e-12 else 0.0
        var_r = float(var_mean_reuse[i])
        sq_reuse_sum = float(np.sum(delta_hat[:, i] * delta_hat[:, i]))
        sq_true_sum = float(np.sum(hat_sq_true[:, i]))
        if i > 0 and sq_true_sum > 1.0e-12:
            var_infl = max(1.0, sq_reuse_sum / sq_true_sum)
        elif i > 0 and n_deals_div > 0 and int(np.sum(div_m[:, i])) > 0:
            var_infl = max(1.0, mean_is_mult)
        else:
            var_infl = 1.0
        var_naive_est = var_r / var_infl if var_infl > 0.0 else var_r

        eff_reuse: float | None = (
            (1.0 / (var_r * eff_wall_s)) if (i > 0 and var_r > 1.0e-18) else None
        )
        eff_naive: float | None = (
            (1.0 / (var_naive_est * naive_16pass_wall_s))
            if (i > 0 and var_naive_est > 1.0e-18)
            else None
        )
        eff_gain: float | None = (
            (eff_reuse / eff_naive)
            if (eff_reuse is not None and eff_naive is not None and eff_naive > 0.0)
            else None
        )
        if i > 0 and eff_reuse is not None and eff_naive is not None and eff_gain is not None:
            eff_reuse_vals.append(eff_reuse)
            eff_naive_vals.append(eff_naive)
            eff_gain_vals.append(eff_gain)
            var_infl_vals.append(var_infl)

        cand_rec: dict[str, Any] = {
            "index": i,
            "scale_t": float(scales[i]),
            "delta_pl120": d_pl,
            "se_pl120": se_pl,
            "z_score": z_pl,
            "ci95_lo": d_pl - K_Z95 * se_pl,
            "ci95_hi": d_pl + K_Z95 * se_pl,
            "div_rate": float(div_rates[i]),
            "credit_rate": float(np.mean(cls_m[:, i])),
            "n_diverged": int(np.sum(div_m[:, i])),
            "n_credited": int(np.sum(cls_m[:, i])),
            "var_mean_reuse": var_r,
            "var_mean_naive_est": var_naive_est,
            "var_inflation": var_infl,
            "eff_reuse": eff_reuse,
            "eff_naive_16pass": eff_naive,
            "eff_gain_vs_naive_16pass": eff_gain,
        }
        if has_avoid4:
            a4_d = float(mean_avoid4[i])
            a4_se = float(se_avoid4[i])
            cand_rec["delta_avoid4_pl120"] = a4_d
            cand_rec["se_avoid4_pl120"] = a4_se
            cand_rec["z_avoid4"] = (a4_d / a4_se) if a4_se > 1.0e-12 else 0.0
        candidates.append(cand_rec)

    nonzero_cands = candidates[1:]
    best_by_delta = max(nonzero_cands, key=lambda c: (float(c["delta_pl120"]), float(c["z_score"])))
    best_by_z = max(nonzero_cands, key=lambda c: (float(c["z_score"]), float(c["delta_pl120"])))

    mean_eff_reuse = float(np.mean(eff_reuse_vals)) if eff_reuse_vals else 0.0
    mean_eff_naive = float(np.mean(eff_naive_vals)) if eff_naive_vals else 0.0
    mean_eff_gain = float(np.mean(eff_gain_vals)) if eff_gain_vals else 0.0
    median_eff_gain = float(np.median(eff_gain_vals)) if eff_gain_vals else 0.0
    mean_var_infl = float(np.mean(var_infl_vals)) if var_infl_vals else 1.0

    kill_frag = bool(n_deals_div > 0 and mean_k_class < float(min_k_class_kill))
    kill_eff = bool(bool(eff_gain_vals) and mean_eff_gain < 1.0)
    kill_reasons: list[str] = []
    if kill_frag:
        kill_reasons.append(
            f"mean_k_class={mean_k_class:.3f} < {float(min_k_class_kill):.2f} "
            "(severe trajectory fragmentation -> kill trajectory-class reuse)"
        )
    if kill_eff:
        kill_reasons.append(
            f"mean_eff_gain_vs_naive_16pass={mean_eff_gain:.3f}x < 1.0x "
            "(reuse efficiency regresses vs naive paired eval)"
        )

    y0_mean, y0_var, _ = _cluster_mean_and_var(y0_f64[:, None], cids)
    return {
        "delta_hat": delta_hat,
        "d_omega": d_omega,
        "k_class": k_class,
        "n_deals_total": n_deals,
        "n_quads": n_quads,
        "n_deals_diverged": n_deals_div,
        "any_div_rate": any_div_rate,
        "incumbent_pl120": float(y0_mean[0]),
        "incumbent_pl120_se": float(math.sqrt(float(y0_var[0]))),
        "mean_d_omega": mean_d_omega,
        "mean_d_omega_all": mean_d_omega_all,
        "mean_k_class": mean_k_class,
        "median_k_class": median_k_class,
        "mean_is_mult": mean_is_mult,
        "unique_traj_frac": unique_traj_frac,
        "singleton_traj_frac": singleton_traj_frac,
        "wall_s": eff_wall_s,
        "pass1_wall_s": eff_pass1_s,
        "pass2_wall_s": eff_pass2_s,
        "naive_16pass_wall_s": naive_16pass_wall_s,
        "naive_skip_nondiv_wall_s": naive_skip_nondiv_wall_s,
        "compute_speedup_vs_naive": compute_speedup_vs_naive,
        "efficiency_summary": {
            "mean_eff_reuse": mean_eff_reuse,
            "mean_eff_naive_16pass": mean_eff_naive,
            "mean_eff_gain_vs_naive_16pass": mean_eff_gain,
            "median_eff_gain_vs_naive_16pass": median_eff_gain,
            "mean_var_inflation": mean_var_infl,
        },
        "kill_criteria": {
            "min_k_class_threshold": float(min_k_class_kill),
            "kill_reuse_fragmentation": kill_frag,
            "kill_reuse_efficiency": kill_eff,
            "any_kill_triggered": bool(kill_frag or kill_eff),
            "reasons": kill_reasons,
        },
        "best_candidate": dict(best_by_delta),
        "best_candidate_by_z": dict(best_by_z),
        "candidates": candidates,
    }


def _strip_numpy_fields(est: dict[str, Any]) -> dict[str, Any]:
    """Drop heavy per-deal numpy arrays before serializing summary dictionaries to JSON."""
    return {k: v for k, v in est.items() if k not in ("delta_hat", "d_omega", "k_class")}


def _resolve_wave_game_counts(
    total_games: int,
    cohort_batch: int,
    bidirectional: bool,
) -> list[int]:
    """Split `total_games` into quad-aligned waves each `<= cohort_batch` so Pass 1 never refills."""
    unit = 8 if bidirectional else 4
    if cohort_batch < unit:
        raise ValueError(
            f"cohort_batch={cohort_batch} must be >= {unit} (bidirectional={bidirectional})"
        )
    rounded_total = max(unit, ((int(total_games) + unit - 1) // unit) * unit)
    max_wave = (int(cohort_batch) // unit) * unit
    waves: list[int] = []
    rem = rounded_total
    while rem > 0:
        w = min(rem, max_wave)
        waves.append(w)
        rem -= w
    return waves


def _make_v72_multihead_jit(
    cfg: Any,
    rkops: dict[str, Any],
    *,
    use_pallas: bool,
) -> Callable[..., Any]:
    """Compile fused backbone + `edit_scorer_all_k_multihead_vmem` returning `best_bm [B, M]`."""
    import jax
    import jax.numpy as jnp
    from hydra3_tpu.config import (
        CAND_FEAT_COLS_V73,
        TOK_EXT_COLS_V73,
        supports_vertical_vmem_backbone,
    )
    from hydra3_tpu.eval_tpu import EvalInferParams, eval_infer_params_to_dict
    from hydra3_tpu.kernels.edit_scorer_vmem import edit_scorer_all_k_multihead_vmem
    from hydra3_tpu.model import _cand_direct_delta, backbone_forward, forward_model

    rkops_frozen = dict(rkops)
    rollout_mega = rkops_frozen.get("rollout_mega_6l")
    backbone_vert = rkops_frozen.get("backbone_vert_train") or rkops_frozen.get("backbone_vert_fn")
    stem_pack_3g = rkops_frozen.get("stem_pack_3g")
    use_rollout_sb = rollout_mega is not None and hasattr(rollout_mega, "run_prestacked_sb")
    use_vert_sb = (
        (not use_rollout_sb)
        and backbone_vert is not None
        and hasattr(backbone_vert, "prestacked_sb")
    )
    use_tiled_sb = (
        bool(rkops_frozen.get("use_tiled_enc_sb"))
        and ((stem_pack_3g is not None) or bool(cfg.enable_boardmix))
        and supports_vertical_vmem_backbone(cfg)
        and bool(cfg.enable_graph_bias)
        and (use_rollout_sb or use_vert_sb)
    )
    pallas_flag = bool(use_pallas)
    cfg_no_cap = dataclasses.replace(cfg, logit_softcap=0.0)

    @jax.jit
    def _step_multihead(
        inf: EvalInferParams,
        w_readouts_bf16: jax.Array,
        b_out_f32: jax.Array,
        tok_pad128_u16: jax.Array,
        ev_u32: jax.Array,
        el_i32: jax.Array,
        desc_bk: jax.Array,
        lcs_i32: jax.Array,
        tok_ext_u16: jax.Array | None = None,
        cand_feat_u16: jax.Array | None = None,
    ) -> jax.Array:
        tok_3d = tok_pad128_u16.reshape(-1, 39, 128) if tok_pad128_u16.ndim == 1 else tok_pad128_u16
        tok_ext_3d = (
            (
                tok_ext_u16.reshape(-1, 39, TOK_EXT_COLS_V73)
                if tok_ext_u16.ndim == 1
                else tok_ext_u16
            )
            if tok_ext_u16 is not None
            else None
        )
        cf_3d = (
            (
                cand_feat_u16.reshape(-1, 32, CAND_FEAT_COLS_V73)
                if cand_feat_u16.ndim == 1
                else cand_feat_u16
            )
            if cand_feat_u16 is not None
            else None
        )
        p_dict = eval_infer_params_to_dict(inf)
        if use_tiled_sb:
            enc = forward_model(
                p_dict,
                cfg,
                tok_3d,
                tokens_ext_bf16=tok_ext_3d,
                events_u32=ev_u32,
                event_lens=el_i32,
                desc_bk=None,
                legal_counts=None,
                skip_value_head=True,
                skip_belief_heads=True,
                skip_q_pub_head=True,
                kernel_ops=rkops_frozen,
            ).encoded
        else:
            enc = backbone_forward(
                p_dict,
                cfg,
                tok_3d,
                events_u32=ev_u32,
                event_lens=el_i32,
                tokens_ext_bf16=tok_ext_3d,
                kernel_ops=rkops_frozen,
            )

        cf_bf = (
            jax.lax.bitcast_convert_type(cf_3d, jnp.bfloat16)
            if (cf_3d is not None and cf_3d.dtype == jnp.uint16)
            else cf_3d
        )
        use_cand_direct = (
            (not cfg.is_priv_qcritic) and ("scorer.w_cand_direct" in p_dict) and (cf_bf is not None)
        )
        if use_cand_direct:
            assert cf_bf is not None
            raw_bkm, _ = edit_scorer_all_k_multihead_vmem(
                p_dict,
                cfg_no_cap,
                enc,
                desc_bk,
                lcs_i32,
                w_readouts_bf16,
                b_out_f32,
                cand_feat_bf16=cf_bf,
                use_pallas=pallas_flag,
            )
            slot_k = jnp.arange(desc_bk.shape[1], dtype=jnp.int32)[None, :]
            valid_bk = slot_k < jnp.clip(lcs_i32.astype(jnp.int32), 0, desc_bk.shape[1])[:, None]
            cd_delta = _cand_direct_delta(
                p_dict, desc_bk[:, :, 1].astype(jnp.int32), cf_bf, valid_bk
            )
            raw_sum = raw_bkm + cd_delta[..., None]
            cap = float(cfg.logit_softcap)
            capped = (
                jnp.float32(cap) * jnp.tanh(raw_sum / jnp.float32(cap)) if cap > 0.0 else raw_sum
            )
            logits_bkm = jnp.where(valid_bk[..., None], capped, jnp.float32(-1.0e9))
            return jnp.argmax(logits_bkm, axis=1).astype(jnp.int32)

        _, best_bm = edit_scorer_all_k_multihead_vmem(
            p_dict,
            cfg,
            enc,
            desc_bk,
            lcs_i32,
            w_readouts_bf16,
            b_out_f32,
            cand_feat_bf16=cf_bf,
            use_pallas=pallas_flag,
        )
        return best_bm

    return _step_multihead


def _stage_hero_host_tuple(
    prep: dict[str, Any],
    hero_cfg: Any,
    is_cpu: bool,
) -> tuple[np.ndarray, ...]:
    tok_h = np.asarray(prep["hero_tok_pad128_u16"])
    ev_h = np.asarray(prep["hero_events_u32"])
    el_h = np.asarray(prep["hero_event_lens"], dtype=np.int32)
    db_h = np.asarray(prep["hero_desc_bk"])
    lc_h = np.asarray(prep["hero_legal_counts"], dtype=np.int32)
    h_host: tuple[np.ndarray, ...] = (
        np.array(tok_h, copy=True).reshape(-1) if is_cpu else tok_h.reshape(-1),
        np.array(ev_h, copy=True) if is_cpu else ev_h,
        np.array(el_h, copy=True) if is_cpu else el_h,
        np.array(db_h, copy=True) if is_cpu else db_h,
        np.array(lc_h, copy=True) if is_cpu else lc_h,
    )
    if hero_cfg.has_tok_ext and ("hero_tok_ext_u16" in prep):
        te_h = np.asarray(prep["hero_tok_ext_u16"])
        h_host = h_host + (np.array(te_h, copy=True).reshape(-1) if is_cpu else te_h.reshape(-1),)
        if hero_cfg.has_cand_feat and ("hero_cand_feat_u16" in prep):
            cf_h = np.asarray(prep["hero_cand_feat_u16"])
            h_host = h_host + (
                np.array(cf_h, copy=True).reshape(-1) if is_cpu else cf_h.reshape(-1),
            )
    return h_host


def _decode_opp_device_out(o_d: Any) -> np.ndarray | None:
    import jax

    if o_d is None:
        return None
    if isinstance(o_d, tuple) and len(o_d) == 5 and o_d[0] == "split":
        _, a0_d, n0, a1_d, n1 = o_d
        a0_r, a1_r = jax.device_get((a0_d, a1_d))
        return np.concatenate(
            (
                np.asarray(a0_r, dtype=np.int32)[: int(n0)],
                np.asarray(a1_r, dtype=np.int32)[: int(n1)],
            ),
            axis=0,
        )
    return np.asarray(jax.device_get(o_d), dtype=np.int32)


def _eval_hero_multihead_and_opp_tick(
    prep: dict[str, Any],
    *,
    hero_cfg: Any,
    hero_inf: Any,
    hero_mh_jit: Callable[..., Any],
    w_readouts_d: Any,
    b_out_d: Any,
    opp_adapter: Any,
    opp_type: str,
    pool: Any,
    p2_buckets: tuple[int, ...],
    sharding: Any,
    is_cpu: bool,
    hero_single_jit: Callable[..., Any] | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Run Hero multihead (plus optional single-head check) and Opponent on cohort 0 in parallel."""
    import jax

    n_hero = int(prep.get("n_hero", 0))
    n_opp = int(prep.get("n_opp", 0))

    h_mh_d: Any = None
    h_sg_d: Any = None
    if n_hero > 0:
        h_dev = jax.device_put(_stage_hero_host_tuple(prep, hero_cfg, is_cpu), sharding)
        h_mh_d = hero_mh_jit(hero_inf, w_readouts_d, b_out_d, *h_dev)
        if hero_single_jit is not None:
            h_sg_d = hero_single_jit(hero_inf, *h_dev)

    o_d: Any = None
    if n_opp > 0:
        if hasattr(opp_adapter, "stage_to_device") and hasattr(opp_adapter, "launch_staged"):
            o_d = opp_adapter.launch_staged(opp_adapter.stage_to_device(prep, is_cpu))
        else:
            o_d = opp_adapter.put_and_launch(prep, is_cpu)

    best_m_np: np.ndarray | None = None
    best_sg_np: np.ndarray | None = None
    o_np: np.ndarray | None = None
    p2_np: np.ndarray | None = None

    is_eps_split = isinstance(o_d, tuple) and len(o_d) == 5 and o_d[0] == "split"
    if (h_mh_d is not None) and (h_sg_d is None) and (o_d is not None) and (not is_eps_split):
        hm_host, o_host = jax.device_get((h_mh_d, o_d))
        best_m_np = np.asarray(hm_host, dtype=np.int32)[:n_hero]
        o_np = np.asarray(o_host, dtype=np.int32)
    else:
        if h_mh_d is not None and h_sg_d is not None:
            hm_host, hs_host = jax.device_get((h_mh_d, h_sg_d))
            best_m_np = np.asarray(hm_host, dtype=np.int32)[:n_hero]
            best_sg_np = np.asarray(hs_host, dtype=np.int32)[:n_hero]
        elif h_mh_d is not None:
            best_m_np = np.asarray(jax.device_get(h_mh_d), dtype=np.int32)[:n_hero]
        if o_d is not None:
            o_np = _decode_opp_device_out(o_d)

    if opp_type == "mortal0308" and n_opp > 0 and o_np is not None:
        p2 = pool.check_mortal_pass2(0, o_np, p2_buckets)
        if int(p2.get("n_pass2", 0)) > 0:
            p2_np = opp_adapter.launch_mortal_p2(p2, is_cpu)

    return best_m_np, best_sg_np, o_np, p2_np


def _step_pool_cohort(
    pool: Any,
    opp_type: str,
    cohort: int,
    h_np: np.ndarray | None,
    o_np: np.ndarray | None,
    p2_np: np.ndarray | None,
    buckets: tuple[int, ...],
) -> dict[str, Any]:
    if opp_type == "mortal0308":
        return pool.step_and_prepare_mortal(cohort, h_np, o_np, p2_np, buckets, buckets)
    if opp_type == "epsilon760":
        return pool.step_and_prepare_epsilon(cohort, h_np, o_np, buckets, buckets)
    if opp_type == "v71":
        return pool.step_and_prepare_v71(cohort, h_np, o_np, buckets, buckets)
    return pool.step_and_prepare_v72(cohort, h_np, o_np, buckets, buckets)


def _reset_pool_wave(
    pool: Any,
    *,
    seed: int,
    total_games: int,
    bidirectional: bool,
    indep_dir_seeds: bool,
    opp_type: str,
    eff_cand_wv: int,
    eff_opp_wv: int,
) -> None:
    from hydra3_tpu.config import WIRE_VERSION_V72

    need_wv = (eff_cand_wv != WIRE_VERSION_V72) or (eff_opp_wv != WIRE_VERSION_V72)
    if need_wv:
        pool.reset_ext_eval(
            seed=int(seed),
            total_games=int(total_games),
            bidirectional=bool(bidirectional),
            indep_dir_seeds=bool(indep_dir_seeds),
            use_aivat=False,
            opp_type=opp_type,
            hero_wire_version=eff_cand_wv,
            opp_wire_version=eff_opp_wv,
        )
    else:
        pool.reset_ext_eval(
            seed=int(seed),
            total_games=int(total_games),
            bidirectional=bool(bidirectional),
            indep_dir_seeds=bool(indep_dir_seeds),
            use_aivat=False,
            opp_type=opp_type,
        )


def run_stage0_identity_gate(
    *,
    pool: Any,
    hero_cfg: Any,
    hero_inf: Any,
    hero_single_jit: Callable[..., Any],
    hero_mh_jit: Callable[..., Any],
    w_readouts_d: Any,
    b_out_d: Any,
    opp_adapter: Any,
    opp_type: str,
    eff_cand_wv: int,
    eff_opp_wv: int,
    buckets: tuple[int, ...],
    p2_buckets: tuple[int, ...],
    sharding: Any,
    is_cpu: bool,
    gate_games: int,
    cohort_batch: int,
    seed: int,
    bidirectional: bool,
    indep_dir_seeds: bool,
    snap_tick: int,
    max_ticks: int,
) -> dict[str, Any]:
    """Stage 0 (FAIL-CLOSED): 0 multihead row-0 disagreements & 100.0% resume bit-identity."""
    t0 = time.perf_counter()
    waves = _resolve_wave_game_counts(gate_games, cohort_batch, bidirectional)

    total_deals_checked = 0
    total_exact_resume = 0
    total_forced_checked = 0
    total_forced_exact = 0
    total_forced_vs_base_exact = 0
    total_forced_vs_base_total = 0
    total_hero_decisions = 0
    total_mh_disagreements = 0

    for w_idx, wave_n in enumerate(waves):
        pool.clear_hanchan_snaps()
        wave_seed = int(seed) + 500000 + w_idx
        _reset_pool_wave(
            pool,
            seed=wave_seed,
            total_games=wave_n,
            bidirectional=bidirectional,
            indep_dir_seeds=indep_dir_seeds,
            opp_type=opp_type,
            eff_cand_wv=eff_cand_wv,
            eff_opp_wv=eff_opp_wv,
        )
        prep = pool.prepare_cohort_initial(0, buckets, buckets)
        all_lanes = np.arange(wave_n, dtype=np.int32)
        snapped_all = False
        forced_snap_lanes: np.ndarray | None = None
        forced_snap_sids: np.ndarray | None = None
        forced_raw_acts: np.ndarray | None = None
        forced_best0: np.ndarray | None = None

        tick = 0
        while (not bool(prep.get("cohort_done", False))) and tick < max_ticks:
            if tick == snap_tick:
                pool.save_hanchan_snaps(0, all_lanes, all_lanes)
                snapped_all = True

            best_m, best_sg, o_np, p2_np = _eval_hero_multihead_and_opp_tick(
                prep,
                hero_cfg=hero_cfg,
                hero_inf=hero_inf,
                hero_mh_jit=hero_mh_jit,
                w_readouts_d=w_readouts_d,
                b_out_d=b_out_d,
                opp_adapter=opp_adapter,
                opp_type=opp_type,
                pool=pool,
                p2_buckets=p2_buckets,
                sharding=sharding,
                is_cpu=is_cpu,
                hero_single_jit=hero_single_jit,
            )

            h_np: np.ndarray | None = None
            if best_m is not None:
                assert best_sg is not None
                n_h = int(best_m.shape[0])
                best_0 = best_m[:, 0]
                mm = int(np.sum(best_0 != best_sg))
                total_hero_decisions += n_h
                total_mh_disagreements += mm
                if mm > 0:
                    raise RuntimeError(
                        f"STAGE 0 GATE FAILED: multihead row-0 disagreed with deployed "
                        f"single-head greedy eval on {mm}/{n_h} hero slots at wave={w_idx} "
                        f"tick={tick}"
                    )
                if snapped_all and forced_snap_lanes is None and n_h > 0:
                    dbg = pool.debug_cohort_summary(0)
                    h_lanes = np.asarray(dbg["hero_nn_lanes"], dtype=np.int32)[:n_h]
                    f_sids = np.arange(wave_n, wave_n + n_h, dtype=np.int32)
                    pool.save_hanchan_snaps(0, h_lanes, f_sids)
                    _, acts_32 = pool.get_hero_state_bytes_and_actions(
                        0, np.arange(n_h, dtype=np.int32)
                    )
                    acts_np = np.asarray(acts_32, dtype=np.int32)
                    f_acts = acts_np[np.arange(n_h), best_0].astype(np.int32)
                    if bool(np.any(f_acts < 0)):
                        raise RuntimeError(
                            f"STAGE 0 GATE FAILED: negative MahCu raw action in forced check "
                            f"at tick={tick}"
                        )
                    forced_snap_lanes = h_lanes.copy()
                    forced_snap_sids = f_sids.copy()
                    forced_raw_acts = f_acts.copy()
                    forced_best0 = best_0.copy()
                h_np = best_0.astype(np.int32)

            prep = _step_pool_cohort(pool, opp_type, 0, h_np, o_np, p2_np, buckets)
            tick += 1

        if not bool(prep.get("cohort_done", False)):
            raise RuntimeError(
                f"STAGE 0 GATE FAILED: baseline wave {w_idx} did not finish within "
                f"max_ticks={max_ticks}"
            )
        if not snapped_all:
            raise RuntimeError(
                f"STAGE 0 GATE FAILED: baseline wave {w_idx} ended at tick={tick} before "
                f"snap_tick={snap_tick}"
            )

        base_res = pool.get_cohort_terminal_results(0)
        base_term = np.asarray(base_res["terminated"], dtype=np.uint8)[:wave_n]
        base_rank4 = np.asarray(base_res["rank4"], dtype=np.uint8)[:wave_n].copy()
        base_score4 = np.asarray(base_res["score4"], dtype=np.int32)[:wave_n].copy()
        if not bool(np.all(base_term == 1)):
            raise RuntimeError(f"STAGE 0 GATE FAILED: baseline wave {w_idx} has unterminated lanes")

        # Resume A: exact restore of all wave_n lanes with force_first_actions=None.
        prep_res = pool.load_hanchan_snaps(
            0,
            all_lanes,
            force_first_actions=None,
            b_hero_bucket=buckets,
            b_opp_bucket=buckets,
        )
        if not bool(pool.disable_refill):
            raise RuntimeError("STAGE 0 GATE FAILED: pool.disable_refill not enabled after load")

        r_tick = 0
        while (not bool(prep_res.get("cohort_done", False))) and r_tick < max_ticks:
            best_m, _, o_np, p2_np = _eval_hero_multihead_and_opp_tick(
                prep_res,
                hero_cfg=hero_cfg,
                hero_inf=hero_inf,
                hero_mh_jit=hero_mh_jit,
                w_readouts_d=w_readouts_d,
                b_out_d=b_out_d,
                opp_adapter=opp_adapter,
                opp_type=opp_type,
                pool=pool,
                p2_buckets=p2_buckets,
                sharding=sharding,
                is_cpu=is_cpu,
            )
            h_np = best_m[:, 0].astype(np.int32) if best_m is not None else None
            prep_res = _step_pool_cohort(pool, opp_type, 0, h_np, o_np, p2_np, buckets)
            r_tick += 1

        if not bool(prep_res.get("cohort_done", False)):
            raise RuntimeError(
                f"STAGE 0 GATE FAILED: resumed wave {w_idx} did not finish within "
                f"max_ticks={max_ticks}"
            )
        res_a = pool.get_cohort_terminal_results(0)
        res_term = np.asarray(res_a["terminated"], dtype=np.uint8)[:wave_n]
        res_rank4 = np.asarray(res_a["rank4"], dtype=np.uint8)[:wave_n]
        res_score4 = np.asarray(res_a["score4"], dtype=np.int32)[:wave_n]
        rank_eq = np.all(res_rank4 == base_rank4, axis=1)
        score_eq = np.all(res_score4 == base_score4, axis=1)
        lane_eq = (res_term == 1) & rank_eq & score_eq
        n_eq = int(np.sum(lane_eq))
        total_deals_checked += wave_n
        total_exact_resume += n_eq
        if n_eq != wave_n:
            bad_lanes = np.flatnonzero(~lane_eq)[:8].tolist()
            raise RuntimeError(
                f"STAGE 0 GATE FAILED: mid-hanchan resume bit-identity mismatch on wave {w_idx}: "
                f"{n_eq}/{wave_n} exact (first mismatched lanes={bad_lanes})"
            )

        # Resume B: verify force_first_actions via matched-cohort n_f-lane unforced reference
        # (B-ref) vs C++ force_first_actions (B-forced). Hero 3-game odd-stride-39 K=256 MXU
        # packing can differ by 1 ULP on ~1-2% near-tied deals across different cohort sizes
        # (n_f vs wave_n), so 100% bit-identity is enforced on matched n_f-lane cohorts while
        # retaining a >=95% cross-cohort sanity guardrail against the wave_n Baseline.
        if (
            forced_snap_lanes is not None
            and forced_snap_sids is not None
            and forced_raw_acts is not None
            and forced_best0 is not None
            and forced_snap_lanes.size > 0
        ):
            n_f = int(forced_snap_lanes.size)

            # Step B-ref: matched n_f-lane unforced reference.
            prep_bref = pool.load_hanchan_snaps(
                0,
                forced_snap_sids,
                force_first_actions=None,
                b_hero_bucket=buckets,
                b_opp_bucket=buckets,
            )
            if not bool(pool.disable_refill):
                raise RuntimeError(
                    "STAGE 0 GATE FAILED: pool.disable_refill not enabled after Resume B-ref load"
                )
            bref_tick = 0
            bref_tick0_verified = False
            while (not bool(prep_bref.get("cohort_done", False))) and bref_tick < max_ticks:
                best_m, _, o_np, p2_np = _eval_hero_multihead_and_opp_tick(
                    prep_bref,
                    hero_cfg=hero_cfg,
                    hero_inf=hero_inf,
                    hero_mh_jit=hero_mh_jit,
                    w_readouts_d=w_readouts_d,
                    b_out_d=b_out_d,
                    opp_adapter=opp_adapter,
                    opp_type=opp_type,
                    pool=pool,
                    p2_buckets=p2_buckets,
                    sharding=sharding,
                    is_cpu=is_cpu,
                )
                if bref_tick == 0:
                    if (
                        best_m is None
                        or int(best_m.shape[0]) != n_f
                        or not np.array_equal(best_m[:, 0], forced_best0)
                    ):
                        got_n = 0 if best_m is None else int(best_m.shape[0])
                        mm0 = (
                            int(np.sum(best_m[:, 0] != forced_best0))
                            if (best_m is not None and got_n == n_f)
                            else n_f
                        )
                        raise RuntimeError(
                            f"STAGE 0 GATE FAILED: Resume B-ref tick-0 hero action mismatch "
                            f"on wave {w_idx}: got_n={got_n}, expected_n={n_f}, "
                            f"disagreements={mm0}"
                        )
                    bref_tick0_verified = True
                h_np = best_m[:, 0].astype(np.int32) if best_m is not None else None
                prep_bref = _step_pool_cohort(pool, opp_type, 0, h_np, o_np, p2_np, buckets)
                bref_tick += 1
            if not bref_tick0_verified:
                raise RuntimeError(
                    f"STAGE 0 GATE FAILED: Resume B-ref wave {w_idx} finished before "
                    "tick-0 hero observation restore verification"
                )
            if not bool(prep_bref.get("cohort_done", False)):
                raise RuntimeError(f"STAGE 0 GATE FAILED: Resume B-ref wave {w_idx} timed out")
            res_bref = pool.get_cohort_terminal_results(0)
            bref_term = np.asarray(res_bref["terminated"], dtype=np.uint8)[:n_f].copy()
            bref_rank4 = np.asarray(res_bref["rank4"], dtype=np.uint8)[:n_f].copy()
            bref_score4 = np.asarray(res_bref["score4"], dtype=np.int32)[:n_f].copy()
            if not bool(np.all(bref_term == 1)):
                raise RuntimeError(
                    f"STAGE 0 GATE FAILED: Resume B-ref wave {w_idx} has unterminated lanes"
                )

            # Step B-forced: matched n_f-lane C++ force_first_actions.
            prep_fb = pool.load_hanchan_snaps(
                0,
                forced_snap_sids,
                force_first_actions=forced_raw_acts,
                b_hero_bucket=buckets,
                b_opp_bucket=buckets,
            )
            if not bool(pool.disable_refill):
                raise RuntimeError(
                    "STAGE 0 GATE FAILED: pool.disable_refill not enabled after "
                    "Resume B-forced load"
                )
            fb_tick = 0
            while (not bool(prep_fb.get("cohort_done", False))) and fb_tick < max_ticks:
                best_m, _, o_np, p2_np = _eval_hero_multihead_and_opp_tick(
                    prep_fb,
                    hero_cfg=hero_cfg,
                    hero_inf=hero_inf,
                    hero_mh_jit=hero_mh_jit,
                    w_readouts_d=w_readouts_d,
                    b_out_d=b_out_d,
                    opp_adapter=opp_adapter,
                    opp_type=opp_type,
                    pool=pool,
                    p2_buckets=p2_buckets,
                    sharding=sharding,
                    is_cpu=is_cpu,
                )
                h_np = best_m[:, 0].astype(np.int32) if best_m is not None else None
                prep_fb = _step_pool_cohort(pool, opp_type, 0, h_np, o_np, p2_np, buckets)
                fb_tick += 1
            if not bool(prep_fb.get("cohort_done", False)):
                raise RuntimeError(
                    f"STAGE 0 GATE FAILED: forced-first-action resume wave {w_idx} timed out"
                )
            res_fb = pool.get_cohort_terminal_results(0)
            fb_term = np.asarray(res_fb["terminated"], dtype=np.uint8)[:n_f]
            fb_rank4 = np.asarray(res_fb["rank4"], dtype=np.uint8)[:n_f]
            fb_score4 = np.asarray(res_fb["score4"], dtype=np.int32)[:n_f]
            if not bool(np.all(fb_term == 1)):
                raise RuntimeError(
                    f"STAGE 0 GATE FAILED: forced-first-action resume wave {w_idx} has "
                    "unterminated lanes"
                )

            # Strict 100% fail-closed matched-cohort gate (B-forced vs B-ref).
            fb_eq = (
                (fb_term == 1)
                & (bref_term == 1)
                & np.all(fb_rank4 == bref_rank4, axis=1)
                & np.all(fb_score4 == bref_score4, axis=1)
            )
            n_fb_eq = int(np.sum(fb_eq))
            total_forced_checked += n_f
            total_forced_exact += n_fb_eq
            if (
                n_fb_eq != n_f
                or not np.array_equal(fb_rank4, bref_rank4)
                or not np.array_equal(fb_score4, bref_score4)
            ):
                bad_f = np.flatnonzero(~fb_eq)[:8].tolist()
                raise RuntimeError(
                    f"STAGE 0 GATE FAILED: matched-cohort force_first_actions resume "
                    f"mismatch vs B-ref on wave {w_idx}: {n_fb_eq}/{n_f} exact "
                    f"(bad local lanes={bad_f})"
                )

            # Cross-cohort compaction sanity guardrail (B-forced vs wave_n Baseline).
            exp_rank4 = base_rank4[forced_snap_lanes]
            exp_score4 = base_score4[forced_snap_lanes]
            vs_base_eq = (
                (fb_term == 1)
                & np.all(fb_rank4 == exp_rank4, axis=1)
                & np.all(fb_score4 == exp_score4, axis=1)
            )
            n_vs_base = int(np.sum(vs_base_eq))
            total_forced_vs_base_exact += n_vs_base
            total_forced_vs_base_total += n_f
            min_vs_base = int(0.95 * n_f)
            if n_vs_base < min_vs_base:
                bad_base = np.flatnonzero(~vs_base_eq)[:8].tolist()
                raise RuntimeError(
                    f"STAGE 0 GATE FAILED: cross-cohort forced-vs-baseline compaction "
                    f"sanity guardrail failed on wave {w_idx}: {n_vs_base}/{n_f} exact "
                    f"(min required={min_vs_base}, bad local lanes={bad_base})"
                )

        pool.clear_hanchan_snaps()

    if total_hero_decisions <= 0:
        raise RuntimeError("STAGE 0 GATE FAILED: zero hero decisions were verified")

    return {
        "passed": True,
        "gate_games_checked": total_deals_checked,
        "resume_exact_matches": total_exact_resume,
        "forced_first_action_checked": total_forced_checked,
        "forced_first_action_exact_matches": total_forced_exact,
        "forced_vs_baseline_exact_matches": total_forced_vs_base_exact,
        "forced_vs_baseline_total": total_forced_vs_base_total,
        "hero_decisions_checked": total_hero_decisions,
        "multihead_row0_disagreements": total_mh_disagreements,
        "snap_tick": int(snap_tick),
        "wall_s": float(time.perf_counter() - t0),
    }


def run_direction_sweep_tpu(
    *,
    direction_name: str,
    direction_vec: np.ndarray,
    w0_f32: np.ndarray,
    b_out_f32: np.ndarray,
    grid_scales: np.ndarray,
    normalize_dir_to_w0: bool,
    pool: Any,
    hero_cfg: Any,
    hero_inf: Any,
    hero_mh_jit: Callable[..., Any],
    opp_adapter: Any,
    opp_type: str,
    eff_cand_wv: int,
    eff_opp_wv: int,
    buckets: tuple[int, ...],
    p2_buckets: tuple[int, ...],
    sharding: Any,
    is_cpu: bool,
    total_games: int,
    cohort_batch: int,
    seed: int,
    sample_seed: int,
    bidirectional: bool,
    indep_dir_seeds: bool,
    max_ticks: int,
    min_k_class_kill: float,
) -> tuple[dict[str, Any], np.ndarray]:
    """Run Stage 1 (Pass 1) + Stage 2 (Pass 2) 17-point sweep for one readout direction."""
    import jax
    import jax.numpy as jnp

    w_grid_f32, dir_meta = build_bf16_readout_grid(
        w0_f32, direction_vec, grid_scales, normalize_dir_to_w0=normalize_dir_to_w0
    )
    m_heads = int(w_grid_f32.shape[0])
    w_readouts_d = jax.device_put(jnp.asarray(w_grid_f32, dtype=jnp.bfloat16), sharding)
    b_out_d = jax.device_put(jnp.asarray(b_out_f32, dtype=jnp.float32), sharding)

    waves = _resolve_wave_game_counts(total_games, cohort_batch, bidirectional)
    rng = np.random.default_rng(sample_seed)

    all_y0: list[np.ndarray] = []
    all_yc: list[np.ndarray] = []
    all_p4_0: list[np.ndarray] = []
    all_p4_c: list[np.ndarray] = []
    all_div: list[np.ndarray] = []
    all_cls: list[np.ndarray] = []
    all_cids: list[np.ndarray] = []
    all_dirs: list[np.ndarray] = []
    all_first_div_turn: list[float] = []

    pass1_wall_s = 0.0
    pass2_wall_s = 0.0
    total_snaps_saved = 0
    total_pass1_ticks = 0
    total_pass2_ticks = 0
    cluster_offset = 0

    for w_idx, wave_n in enumerate(waves):
        pool.clear_hanchan_snaps()
        wave_seed = int(seed) + w_idx

        # Stage 1 (Pass 1): full incumbent match + multihead divergence + first-disagreement snaps
        t_p1 = time.perf_counter()
        _reset_pool_wave(
            pool,
            seed=wave_seed,
            total_games=wave_n,
            bidirectional=bidirectional,
            indep_dir_seeds=indep_dir_seeds,
            opp_type=opp_type,
            eff_cand_wv=eff_cand_wv,
            eff_opp_wv=eff_opp_wv,
        )
        prep = pool.prepare_cohort_initial(0, buckets, buckets)
        dbg0 = pool.debug_cohort_summary(0)
        deal_quad = np.asarray(dbg0["lane_quad"], dtype=np.int32)[:wave_n].copy()
        deal_dir = np.asarray(dbg0["lane_dir"], dtype=np.int32)[:wave_n].copy()
        deal_seat = np.asarray(dbg0["lane_seat"], dtype=np.int32)[:wave_n].copy()
        if bool(np.any(deal_quad < 0)):
            raise RuntimeError(
                f"Pass 1 wave {w_idx}: expected {wave_n} active lanes, found inactive lane_quad < 0"
            )

        first_div_tick = np.full((wave_n, m_heads), -1, dtype=np.int32)
        first_div_hero_turn = np.full((wave_n, m_heads), -1, dtype=np.int32)
        first_div_snap_id = np.full((wave_n, m_heads), -1, dtype=np.int32)
        first_div_cand_idx = np.full((wave_n, m_heads), -1, dtype=np.int32)
        first_div_raw_action = np.full((wave_n, m_heads), -1, dtype=np.int32)
        hero_turn_cnt = np.zeros(wave_n, dtype=np.int32)
        next_snap_id = 0

        p1_tick = 0
        while (not bool(prep.get("cohort_done", False))) and p1_tick < max_ticks:
            best_m, _, o_np, p2_np = _eval_hero_multihead_and_opp_tick(
                prep,
                hero_cfg=hero_cfg,
                hero_inf=hero_inf,
                hero_mh_jit=hero_mh_jit,
                w_readouts_d=w_readouts_d,
                b_out_d=b_out_d,
                opp_adapter=opp_adapter,
                opp_type=opp_type,
                pool=pool,
                p2_buckets=p2_buckets,
                sharding=sharding,
                is_cpu=is_cpu,
            )

            h_np: np.ndarray | None = None
            if best_m is not None:
                n_h = int(best_m.shape[0])
                hero_lanes = np.asarray(
                    pool.debug_cohort_summary(0)["hero_nn_lanes"], dtype=np.int32
                )[:n_h]
                best_0 = best_m[:, 0]
                disagree = best_m[:, 1:] != best_0[:, None]
                not_yet_div = first_div_tick[hero_lanes, 1:] < 0
                new_div = disagree & not_yet_div
                slot_has_new = np.any(new_div, axis=1)

                if bool(np.any(slot_has_new)):
                    div_slots = np.flatnonzero(slot_has_new).astype(np.int32)
                    div_lanes = hero_lanes[div_slots]
                    n_new = int(div_slots.size)
                    new_sids = np.arange(next_snap_id, next_snap_id + n_new, dtype=np.int32)
                    next_snap_id += n_new
                    # Save ONE snapshot per unique (deal, tick); shared by all candidates
                    # diverging on this exact turn.
                    pool.save_hanchan_snaps(0, div_lanes, new_sids)
                    _, cand_acts_32 = pool.get_hero_state_bytes_and_actions(0, div_slots)
                    cand_acts_np = np.asarray(cand_acts_32, dtype=np.int32)
                    for local_i in range(n_new):
                        s_idx = int(div_slots[local_i])
                        lane_g = int(div_lanes[local_i])
                        sid = int(new_sids[local_i])
                        new_cands = np.flatnonzero(new_div[s_idx]) + 1
                        for c_i in new_cands:
                            ci = int(c_i)
                            cand_k = int(best_m[s_idx, ci])
                            raw_act = int(cand_acts_np[local_i, cand_k])
                            if raw_act < 0:
                                raise RuntimeError(
                                    f"Invalid MahCu raw action {raw_act} at wave={w_idx} "
                                    f"tick={p1_tick} lane={lane_g} cand_k={cand_k}"
                                )
                            first_div_tick[lane_g, ci] = p1_tick
                            first_div_hero_turn[lane_g, ci] = hero_turn_cnt[lane_g]
                            first_div_snap_id[lane_g, ci] = sid
                            first_div_cand_idx[lane_g, ci] = cand_k
                            first_div_raw_action[lane_g, ci] = raw_act

                hero_turn_cnt[hero_lanes] += 1
                h_np = best_0.astype(np.int32)

            prep = _step_pool_cohort(pool, opp_type, 0, h_np, o_np, p2_np, buckets)
            p1_tick += 1

        if not bool(prep.get("cohort_done", False)):
            raise RuntimeError(
                f"Pass 1 wave {w_idx} for direction={direction_name!r} timed out at "
                f"max_ticks={max_ticks}"
            )
        pass1_wall_s += float(time.perf_counter() - t_p1)
        total_pass1_ticks += p1_tick
        total_snaps_saved += next_snap_id

        base_res = pool.get_cohort_terminal_results(0)
        base_term = np.asarray(base_res["terminated"], dtype=np.uint8)[:wave_n]
        if not bool(np.all(base_term == 1)):
            raise RuntimeError(f"Pass 1 wave {w_idx} left unterminated lanes")
        base_rank4 = np.asarray(base_res["rank4"], dtype=np.uint8)[:wave_n]

        rank_ref0 = base_rank4[np.arange(wave_n), deal_seat]
        sign_dir = np.where(deal_dir == 0, 1.0, -1.0)
        y0_w = sign_dir * U_PL120[rank_ref0]
        p4_0_w = sign_dir * (-120.0 * (rank_ref0 == 3).astype(np.float64))

        div_mask_w = np.zeros((wave_n, m_heads), dtype=np.bool_)
        div_mask_w[:, 1:] = first_div_tick[:, 1:] >= 0
        d_omega_w = np.sum(div_mask_w[:, 1:], axis=1, dtype=np.int64)

        yc_w = y0_w.copy()
        p4_c_w = p4_0_w.copy()
        in_class_w = np.zeros((wave_n, m_heads), dtype=np.bool_)

        # Stage 2 (Pass 2): unbiased trajectory-class reuse continuation for divergent deals
        div_deals = np.flatnonzero(d_omega_w > 0).astype(np.int32)
        if div_deals.size > 0:
            t_p2 = time.perf_counter()
            n_div = int(div_deals.size)
            sampled_i_star = np.empty(n_div, dtype=np.int32)
            snap_ids_p2 = np.empty(n_div, dtype=np.int32)
            force_acts_p2 = np.empty(n_div, dtype=np.int32)
            still_in_class = np.zeros((n_div, m_heads), dtype=np.bool_)

            for j in range(n_div):
                g = int(div_deals[j])
                div_cands = np.flatnonzero(div_mask_w[g, 1:]) + 1
                i_star = int(div_cands[int(rng.integers(0, int(div_cands.size)))])
                sid_star = int(first_div_snap_id[g, i_star])
                act_star = int(first_div_raw_action[g, i_star])
                cidx_star = int(first_div_cand_idx[g, i_star])
                sampled_i_star[j] = i_star
                snap_ids_p2[j] = sid_star
                force_acts_p2[j] = act_star
                all_first_div_turn.append(float(first_div_hero_turn[g, i_star]))

                # Exact prefix + first-divergent-action agreement with i_star.
                same_div = (first_div_snap_id[g, 1:] == sid_star) & (
                    first_div_cand_idx[g, 1:] == cidx_star
                )
                still_in_class[j, 1:] = same_div
                if not bool(still_in_class[j, i_star]):
                    raise RuntimeError(
                        f"Internal invariant failed: i_star={i_star} not in initial class"
                    )

            prep_p2 = pool.load_hanchan_snaps(
                0,
                snap_ids_p2,
                force_first_actions=force_acts_p2,
                b_hero_bucket=buckets,
                b_opp_bucket=buckets,
            )
            if not bool(pool.disable_refill):
                raise RuntimeError("Pass 2 invariant failed: pool.disable_refill is False")

            p2_tick = 0
            while (not bool(prep_p2.get("cohort_done", False))) and p2_tick < max_ticks:
                best_m, _, o_np, p2_np = _eval_hero_multihead_and_opp_tick(
                    prep_p2,
                    hero_cfg=hero_cfg,
                    hero_inf=hero_inf,
                    hero_mh_jit=hero_mh_jit,
                    w_readouts_d=w_readouts_d,
                    b_out_d=b_out_d,
                    opp_adapter=opp_adapter,
                    opp_type=opp_type,
                    pool=pool,
                    p2_buckets=p2_buckets,
                    sharding=sharding,
                    is_cpu=is_cpu,
                )

                h_np = None
                if best_m is not None:
                    n_h = int(best_m.shape[0])
                    hero_lanes = np.asarray(
                        pool.debug_cohort_summary(0)["hero_nn_lanes"], dtype=np.int32
                    )[:n_h]
                    i_star_s = sampled_i_star[hero_lanes]
                    chosen_s = best_m[np.arange(n_h), i_star_s]
                    agree_sm = best_m == chosen_s[:, None]
                    agree_sm[:, 0] = False
                    still_in_class[hero_lanes] &= agree_sm
                    h_np = chosen_s.astype(np.int32)

                prep_p2 = _step_pool_cohort(pool, opp_type, 0, h_np, o_np, p2_np, buckets)
                p2_tick += 1

            if not bool(prep_p2.get("cohort_done", False)):
                raise RuntimeError(
                    f"Pass 2 wave {w_idx} for direction={direction_name!r} timed out at "
                    f"max_ticks={max_ticks}"
                )
            pass2_wall_s += float(time.perf_counter() - t_p2)
            total_pass2_ticks += p2_tick

            cont_res = pool.get_cohort_terminal_results(0)
            cont_term = np.asarray(cont_res["terminated"], dtype=np.uint8)[:n_div]
            if not bool(np.all(cont_term == 1)):
                raise RuntimeError(f"Pass 2 wave {w_idx} left unterminated lanes")
            cont_rank4 = np.asarray(cont_res["rank4"], dtype=np.uint8)[:n_div]
            cont_quad = np.asarray(cont_res["lane_quad"], dtype=np.int32)[:n_div]
            cont_dir = np.asarray(cont_res["lane_dir"], dtype=np.int32)[:n_div]
            cont_seat = np.asarray(cont_res["lane_seat"], dtype=np.int32)[:n_div]

            if (
                not np.array_equal(cont_quad, deal_quad[div_deals])
                or not np.array_equal(cont_dir, deal_dir[div_deals])
                or not np.array_equal(cont_seat, deal_seat[div_deals])
            ):
                raise RuntimeError(
                    f"Pass 2 wave {w_idx}: restored lane metadata mismatch vs Pass 1"
                )

            for j in range(n_div):
                g = int(div_deals[j])
                i_star = int(sampled_i_star[j])
                if not bool(still_in_class[j, i_star]):
                    raise RuntimeError(
                        f"Pass 2 invariant failed: i_star={i_star} dropped from class C on deal {g}"
                    )
                rk_c = int(cont_rank4[j, deal_seat[g]])
                sd = 1.0 if int(deal_dir[g]) == 0 else -1.0
                yc_w[g] = sd * float(U_PL120[rk_c])
                p4_c_w[g] = sd * (-120.0 if rk_c == 3 else 0.0)
                in_class_w[g] = still_in_class[j]

        # Encode underlying quad cluster ID cleanly (independent across waves & indep_dir_seeds).
        max_q_plus1 = int(np.max(deal_quad)) + 1
        if bidirectional and indep_dir_seeds:
            wave_cids = (
                cluster_offset
                + deal_dir.astype(np.int64) * max_q_plus1
                + deal_quad.astype(np.int64)
            )
            cluster_offset += 2 * max_q_plus1
        else:
            wave_cids = cluster_offset + deal_quad.astype(np.int64)
            cluster_offset += max_q_plus1

        all_y0.append(y0_w)
        all_yc.append(yc_w)
        all_p4_0.append(p4_0_w)
        all_p4_c.append(p4_c_w)
        all_div.append(div_mask_w)
        all_cls.append(in_class_w)
        all_cids.append(wave_cids)
        all_dirs.append(deal_dir)
        pool.clear_hanchan_snaps()

    y0_cat = np.concatenate(all_y0, axis=0)
    yc_cat = np.concatenate(all_yc, axis=0)
    p4_0_cat = np.concatenate(all_p4_0, axis=0)
    p4_c_cat = np.concatenate(all_p4_c, axis=0)
    div_cat = np.concatenate(all_div, axis=0)
    cls_cat = np.concatenate(all_cls, axis=0)
    cids_cat = np.concatenate(all_cids, axis=0)
    dirs_cat = np.concatenate(all_dirs, axis=0)

    total_wall_s = pass1_wall_s + pass2_wall_s
    overall_est = compute_trajectory_class_reuse_estimates(
        y0_cat,
        yc_cat,
        div_cat,
        cls_cat,
        cids_cat,
        grid_scales,
        wall_s=total_wall_s,
        pass1_wall_s=pass1_wall_s,
        pass2_wall_s=pass2_wall_s,
        min_k_class_kill=min_k_class_kill,
        p4_0=p4_0_cat,
        p4_c=p4_c_cat,
    )

    dir_rec: dict[str, Any] = {
        "direction_name": direction_name,
        "direction_meta": dir_meta,
        "waves": waves,
        "total_snaps_saved": int(total_snaps_saved),
        "snaps_per_deal": float(total_snaps_saved) / float(y0_cat.size),
        "total_pass1_ticks": int(total_pass1_ticks),
        "total_pass2_ticks": int(total_pass2_ticks),
        "mean_first_div_hero_turn": (
            float(np.mean(all_first_div_turn)) if all_first_div_turn else 0.0
        ),
        **_strip_numpy_fields(overall_est),
    }

    if bidirectional:
        for d_val, d_label in ((0, "dir_1v3"), (1, "dir_3v1")):
            mask_d = dirs_cat == d_val
            if bool(np.any(mask_d)):
                sub_est = compute_trajectory_class_reuse_estimates(
                    y0_cat[mask_d],
                    yc_cat[mask_d],
                    div_cat[mask_d],
                    cls_cat[mask_d],
                    cids_cat[mask_d],
                    grid_scales,
                    wall_s=0.5 * total_wall_s,
                    pass1_wall_s=0.5 * pass1_wall_s,
                    pass2_wall_s=0.5 * pass2_wall_s,
                    min_k_class_kill=min_k_class_kill,
                    p4_0=p4_0_cat[mask_d],
                    p4_c=p4_c_cat[mask_d],
                )
                dir_rec[d_label] = _strip_numpy_fields(sub_est)

    return dir_rec, w_grid_f32


def _print_direction_summary(dir_rec: dict[str, Any]) -> None:
    name = str(dir_rec["direction_name"])
    kc = dir_rec["kill_criteria"]
    eff_s = dir_rec["efficiency_summary"]
    best = dir_rec["best_candidate"]
    print(
        f"[sweep-17pt] dir={name} deals={dir_rec['n_deals_total']} quads={dir_rec['n_quads']} "
        f"div_deals={dir_rec['n_deals_diverged']} ({100.0 * dir_rec['any_div_rate']:.1f}%) "
        f"snaps={dir_rec['total_snaps_saved']} ({dir_rec['snaps_per_deal']:.2f}/deal) "
        f"wall={dir_rec['wall_s']:.2f}s (p1={dir_rec['pass1_wall_s']:.2f}s, "
        f"p2={dir_rec['pass2_wall_s']:.2f}s)"
    )
    print(
        f"  Incumbent PL120={dir_rec['incumbent_pl120']:+.2f} +/- "
        f"{dir_rec['incumbent_pl120_se']:.2f} | "
        f"mean_d_omega={dir_rec['mean_d_omega']:.2f} mean_k_class={dir_rec['mean_k_class']:.2f} "
        f"mean_IS_mult={dir_rec['mean_is_mult']:.2f}x "
        f"unique_traj_frac={100.0 * dir_rec['unique_traj_frac']:.1f}%"
    )
    print(
        f"  Efficiency vs naive 16-pass: speedup={dir_rec['compute_speedup_vs_naive']:.2f}x "
        f"var_infl={eff_s['mean_var_inflation']:.2f}x "
        f"eff_gain={eff_s['mean_eff_gain_vs_naive_16pass']:.2f}x | "
        f"kill_triggered={kc['any_kill_triggered']}"
    )
    if kc["reasons"]:
        for reason in kc["reasons"]:
            print(f"  [KILL-CRITERION] {reason}")
    print(
        f"  Best candidate: t={best['scale_t']:+.4f} "
        f"dPL120={best['delta_pl120']:+.2f} +/- {best['se_pl120']:.2f} "
        f"(z={best['z_score']:+.2f}, div={100.0 * best['div_rate']:.1f}%)"
    )
    for c in dir_rec["candidates"]:
        eff_g = c["eff_gain_vs_naive_16pass"]
        eff_str = f"{eff_g:.2f}x" if eff_g is not None else "n/a"
        print(
            f"    [{int(c['index']):2d}] t={float(c['scale_t']):+7.3f} | "
            f"dPL120={float(c['delta_pl120']):+7.2f} +/- {float(c['se_pl120']):5.2f} "
            f"(z={float(c['z_score']):+5.2f}) | div={100.0 * float(c['div_rate']):5.1f}% "
            f"credit={100.0 * float(c['credit_rate']):5.1f}% eff_gain={eff_str}"
        )


def run_self_test() -> int:
    """Pure-CPU verification of trajectory-class reuse math, clustering, BF16 I/O, and VMEM API."""
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    repo_root = Path(__file__).resolve().parents[2]
    os.environ.setdefault(
        "JAX_COMPILATION_CACHE_DIR", str(repo_root / ".pixi" / "jax-cache-tpu-v1")
    )
    os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "1")
    os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
    os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")
    os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296")

    tpu_pkg_root = Path(__file__).resolve().parents[1]
    if str(tpu_pkg_root) not in sys.path:
        sys.path.insert(0, str(tpu_pkg_root))

    scales = parse_and_normalize_grid_scales(DEFAULT_GRID_SCALES_STR)
    assert scales.shape == (17,) and scales[0] == 0.0
    m_heads = int(scales.size)

    # 1. Exact enumeration unbiasedness & exact conditional variance (<= 1e-12) across 5 deal types
    # Each deal specifies (y0, class_assignments [17], class_payoffs_by_label).
    # Label 0 = agrees with incumbent (not in D_omega); labels >= 1 = divergent trajectory classes.
    enum_deals: list[tuple[str, float, np.ndarray, dict[int, float]]] = [
        ("all_agree_d0", 50.0, np.zeros(m_heads, dtype=np.int32), {0: 50.0}),
        (
            "unequal_4classes_d16",
            -10.0,
            np.array([0, 1, 2, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4], dtype=np.int32),
            {0: -10.0, 1: -130.0, 2: 50.0, 3: 90.0, 4: -10.0},
        ),
        (
            "partial_div_d11",
            -130.0,
            np.array([0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3], dtype=np.int32),
            {0: -130.0, 1: 90.0, 2: 50.0, 3: -10.0},
        ),
        (
            "single_collapsed_class_k16",
            50.0,
            np.array([0] + [1] * 16, dtype=np.int32),
            {0: 50.0, 1: 90.0},
        ),
        (
            "all_singletons_k1",
            90.0,
            np.arange(m_heads, dtype=np.int32),
            {0: 90.0, **{i: float(U_PL120[i % 4]) for i in range(1, m_heads)}},
        ),
    ]

    max_enum_mean_err = 0.0
    max_enum_var_err = 0.0
    max_enum_r_err = 0.0
    for deal_tag, y0_val, labels, payoffs in enum_deals:
        div_cands = np.flatnonzero(labels[1:] > 0) + 1
        d_w = int(div_cands.size)
        true_delta = np.array([payoffs[int(labels[i])] - y0_val for i in range(m_heads)])
        if d_w == 0:
            est0 = compute_trajectory_class_reuse_estimates(
                np.array([y0_val]),
                np.array([y0_val]),
                np.zeros((1, m_heads), dtype=np.bool_),
                np.zeros((1, m_heads), dtype=np.bool_),
                np.array([0], dtype=np.int64),
                scales,
            )
            assert float(np.max(np.abs(est0["delta_hat"]))) == 0.0, f"{deal_tag} non-zero d0"
            continue

        n_outcomes = d_w
        y0_arr = np.full(n_outcomes, y0_val, dtype=np.float64)
        yc_arr = np.empty(n_outcomes, dtype=np.float64)
        div_mat = np.broadcast_to((labels > 0)[None, :], (n_outcomes, m_heads)).copy()
        cls_mat = np.zeros((n_outcomes, m_heads), dtype=np.bool_)
        for row_idx, i_star in enumerate(div_cands):
            lbl = int(labels[int(i_star)])
            yc_arr[row_idx] = payoffs[lbl]
            cls_mat[row_idx] = labels == lbl

        est = compute_trajectory_class_reuse_estimates(
            y0_arr,
            yc_arr,
            div_mat,
            cls_mat,
            np.arange(n_outcomes, dtype=np.int64),
            scales,
        )
        dh = est["delta_hat"]  # [d_w, M]
        emp_mean = np.mean(dh, axis=0)
        emp_var = np.mean((dh - emp_mean[None, :]) ** 2, axis=0)

        exp_var = np.zeros(m_heads, dtype=np.float64)
        for i in range(1, m_heads):
            lbl = int(labels[i])
            if lbl > 0:
                k_i = int(np.sum(labels == lbl))
                exp_var[i] = (float(d_w) / float(k_i) - 1.0) * (true_delta[i] ** 2)

        mean_err = float(np.max(np.abs(emp_mean - true_delta)))
        var_rel_err = float(np.max(np.abs(emp_var - exp_var) / np.maximum(1.0, np.abs(exp_var))))
        n_unique_classes = len({int(labels[int(c)]) for c in div_cands})
        r_err = abs(float(est["mean_is_mult"]) - float(n_unique_classes))
        u_err = abs(float(est["unique_traj_frac"]) - float(n_unique_classes) / float(d_w))
        max_enum_mean_err = max(max_enum_mean_err, mean_err)
        max_enum_var_err = max(max_enum_var_err, var_rel_err)
        max_enum_r_err = max(max_enum_r_err, r_err, u_err)
        assert mean_err < 1.0e-12, f"{deal_tag}: mean_err={mean_err}"
        assert var_rel_err < 1.0e-12, f"{deal_tag}: var_rel_err={var_rel_err}"
        assert r_err < 1.0e-12 and u_err < 1.0e-12, f"{deal_tag}: r_err={r_err}, u_err={u_err}"

    # 2. Monte Carlo unbiasedness & conditional variance across Q=32 quads (N=128 deals)
    rng = np.random.default_rng(20261227)
    n_quads = 32
    n_deals = n_quads * 4
    cids = np.repeat(np.arange(n_quads, dtype=np.int64), 4)
    y0_mc = U_PL120[rng.integers(0, 4, size=n_deals)]
    labels_mc = np.zeros((n_deals, m_heads), dtype=np.int32)
    true_y_mc = np.repeat(y0_mc[:, None], m_heads, axis=1)
    true_cond_var_per_deal = np.zeros((n_deals, m_heads), dtype=np.float64)

    for g in range(n_deals):
        if g % 4 == 0:
            # 25% of deals have d_omega == 0 (zero divergence).
            continue
        # Partition non-incumbent candidates into 1..4 contiguous grid intervals + some non-div.
        n_nondiv = int(rng.integers(0, 5))
        div_start = 1 + n_nondiv
        n_cls = int(rng.integers(1, 5))
        cuts = (
            sorted(
                int(x)
                for x in rng.choice(
                    np.arange(div_start + 1, m_heads), size=n_cls - 1, replace=False
                )
            )
            if (n_cls > 1 and (m_heads - div_start - 1) >= (n_cls - 1))
            else []
        )
        bounds = [div_start, *cuts, m_heads]
        d_g = m_heads - div_start
        for cls_id, (lo, hi) in enumerate(itertools.pairwise(bounds), start=1):
            labels_mc[g, lo:hi] = cls_id
            y_cls = float(U_PL120[int(rng.integers(0, 4))])
            true_y_mc[g, lo:hi] = y_cls
            k_cls = hi - lo
            true_cond_var_per_deal[g, lo:hi] = (float(d_g) / float(k_cls) - 1.0) * (
                (y_cls - y0_mc[g]) ** 2
            )

    true_mean_delta = np.mean(true_y_mc - y0_mc[:, None], axis=0)
    true_cond_var_mean = np.sum(true_cond_var_per_deal, axis=0) / float(n_deals * n_deals)
    div_mask_mc = labels_mc > 0
    d_omega_mc = np.sum(div_mask_mc[:, 1:], axis=1)
    div_idx_mc = np.flatnonzero(d_omega_mc > 0)

    n_reps = 4000
    rep_means = np.empty((n_reps, m_heads), dtype=np.float64)
    div_lists = [np.flatnonzero(div_mask_mc[g, 1:]) + 1 for g in div_idx_mc]
    div_lens = np.array([int(arr.size) for arr in div_lists], dtype=np.int64)
    for rep in range(n_reps):
        yc_rep = y0_mc.copy()
        cls_rep = np.zeros((n_deals, m_heads), dtype=np.bool_)
        picks = rng.integers(0, div_lens)
        for pos, g in enumerate(div_idx_mc):
            i_star = int(div_lists[pos][int(picks[pos])])
            lbl = int(labels_mc[g, i_star])
            yc_rep[g] = true_y_mc[g, i_star]
            cls_rep[g] = labels_mc[g] == lbl
        est_r = compute_trajectory_class_reuse_estimates(
            y0_mc, yc_rep, div_mask_mc, cls_rep, cids, scales
        )
        rep_means[rep] = np.array([float(c["delta_pl120"]) for c in est_r["candidates"]])

    mc_mean = np.mean(rep_means, axis=0)
    mc_var = np.var(rep_means, axis=0, ddof=1)
    mc_se_of_mean = np.sqrt(np.maximum(true_cond_var_mean, 1.0e-12) / float(n_reps))
    mc_z_err = np.abs(mc_mean - true_mean_delta) / mc_se_of_mean
    assert float(mc_mean[0]) == 0.0 and float(mc_var[0]) == 0.0
    max_mc_z = float(np.max(mc_z_err[1:]))
    assert max_mc_z < 3.5, f"MC unbiasedness z-error {max_mc_z:.2f} >= 3.5"
    pos_var_mask = true_cond_var_mean > 1.0e-6
    max_var_rel_err = float(
        np.max(
            np.abs(mc_var[pos_var_mask] - true_cond_var_mean[pos_var_mask])
            / true_cond_var_mean[pos_var_mask]
        )
    )
    assert max_var_rel_err < 0.08, f"MC conditional variance rel err {max_var_rel_err:.4f} >= 0.08"

    # 3. Exact quad-clustered SE check (balanced quads + perfect intra-quad correlation = 2x SE)
    q_cnt = 40
    quad_vals = rng.normal(5.0, 20.0, size=q_cnt)
    y0_cl = np.zeros(q_cnt * 4, dtype=np.float64)
    yc_cl = np.repeat(quad_vals, 4)
    div_cl = np.zeros((q_cnt * 4, m_heads), dtype=np.bool_)
    div_cl[:, 1:] = True
    cls_cl = div_cl.copy()  # k = 16 == d_omega -> Delta_hat == yc - y0 exactly
    cids_cl = np.repeat(np.arange(q_cnt, dtype=np.int64), 4)
    est_cl = compute_trajectory_class_reuse_estimates(y0_cl, yc_cl, div_cl, cls_cl, cids_cl, scales)
    se_clustered = float(est_cl["candidates"][1]["se_pl120"])
    se_textbook = float(np.std(quad_vals, ddof=1) / math.sqrt(q_cnt))
    se_naive_deal = float(np.std(yc_cl, ddof=1) / math.sqrt(q_cnt * 4))
    assert abs(se_clustered - se_textbook) < 1.0e-12
    assert abs((se_clustered / se_naive_deal) - 2.0) < 0.03

    # 4. Efficiency metric & fragmentation kill-criterion check
    # High-reuse: k = 8, d_omega = 16 -> eff_gain > 1.0, kill_frag = False.
    cls_hi = np.zeros((q_cnt * 4, m_heads), dtype=np.bool_)
    cls_hi[:, 1:9] = True
    est_hi = compute_trajectory_class_reuse_estimates(
        y0_cl,
        yc_cl,
        div_cl,
        cls_hi,
        cids_cl,
        scales,
        wall_s=1.8,
        pass1_wall_s=1.0,
        pass2_wall_s=0.8,
        min_k_class_kill=1.5,
    )
    assert abs(float(est_hi["mean_k_class"]) - 8.0) < 1.0e-12
    assert abs(float(est_hi["mean_is_mult"]) - 2.0) < 1.0e-12
    assert abs(float(est_hi["unique_traj_frac"]) - 0.125) < 1.0e-12
    assert float(est_hi["efficiency_summary"]["mean_eff_gain_vs_naive_16pass"]) > 4.0
    assert est_hi["kill_criteria"]["kill_reuse_fragmentation"] is False

    # Severe fragmentation: k = 1, d_omega = 16 -> kill_frag = True, eff_gain < 1.0.
    cls_lo = np.zeros((q_cnt * 4, m_heads), dtype=np.bool_)
    cls_lo[:, 1] = True
    est_lo = compute_trajectory_class_reuse_estimates(
        y0_cl,
        yc_cl,
        div_cl,
        cls_lo,
        cids_cl,
        scales,
        wall_s=1.9,
        pass1_wall_s=1.0,
        pass2_wall_s=0.9,
        min_k_class_kill=1.5,
    )
    assert abs(float(est_lo["mean_k_class"]) - 1.0) < 1.0e-12
    assert abs(float(est_lo["mean_is_mult"]) - 16.0) < 1.0e-12
    assert abs(float(est_lo["unique_traj_frac"]) - 1.0) < 1.0e-12
    assert est_lo["kill_criteria"]["kill_reuse_fragmentation"] is True
    assert est_lo["kill_criteria"]["kill_reuse_efficiency"] is True
    assert float(est_lo["efficiency_summary"]["mean_eff_gain_vs_naive_16pass"]) < 1.0

    # 5. BF16 quantization parity, multi-head VMEM row-0 parity & safetensors save identity
    import jax
    import jax.numpy as jnp
    from hydra3_tpu.config import SEQ_LEN, V72ModelConfig
    from hydra3_tpu.eval_tpu import pack_eval_infer_params
    from hydra3_tpu.kernels.edit_scorer_vmem import edit_scorer_all_k_multihead_vmem
    from hydra3_tpu.model import extract_all_k_sc_mid_act
    from hydra3_tpu.safetensors_io import (
        init_model_params,
        load_safetensors_params,
        save_safetensors_params,
    )

    probe_f32 = rng.normal(0.0, 1.5, size=(256,)).astype(np.float32)
    np_bf16 = round_f32_to_bf16_f32(probe_f32)
    jax_bf16 = np.asarray(jnp.asarray(probe_f32, dtype=jnp.bfloat16), dtype=np.float32)
    assert np.array_equal(np_bf16.view(np.uint32), jax_bf16.view(np.uint32))

    cfg = V72ModelConfig(
        preset="5m_clean_mock",
        width=256,
        depth=2,
        heads=4,
        ff_dim=512,
        is_priv_qcritic=False,
        logit_softcap=18.0,
    )
    params = dict(init_model_params(cfg, seed=707))
    params["scorer.w_out"] = jnp.asarray(rng.normal(0.0, 0.25, (256,)).astype(np.float32))
    params["scorer.b_out"] = jnp.asarray([0.15], dtype=np.float32)

    w0_mock = np.asarray(params["scorer.w_out"], dtype=np.float32)
    d_mock = rng.normal(0.0, 0.25, size=(256,)).astype(np.float32)
    w_grid_f32, _ = build_bf16_readout_grid(w0_mock, d_mock, scales)
    w_grid_bf16 = jnp.asarray(w_grid_f32, dtype=jnp.bfloat16)

    bsz = 6
    enc_39 = jnp.asarray(rng.normal(0.0, 0.5, (bsz, SEQ_LEN, 256)).astype(np.float32)).astype(
        jnp.bfloat16
    )
    lc = jnp.asarray([2, 5, 11, 17, 24, 31], dtype=jnp.int32)
    desc_np = np.full((bsz, 32, 16), -1, dtype=np.int8)
    for b in range(bsz):
        for k in range(32):
            desc_np[b, k, 1] = 1
            desc_np[b, k, 3] = int((b * 7 + k) % 34)
            desc_np[b, k, 7] = int((b * 7 + k) % 34)
    desc_bk = jnp.asarray(desc_np)

    logits_mh, best_mh = edit_scorer_all_k_multihead_vmem(
        params,
        cfg,
        enc_39,
        desc_bk,
        lc,
        w_grid_bf16,
        params["scorer.b_out"],
        use_pallas=False,
    )
    sc_mid = extract_all_k_sc_mid_act(params, cfg, enc_39, desc_bk, lc, use_fast_sigmoid_tanh=True)
    raw0 = jax.lax.dot_general(
        sc_mid,
        w_grid_bf16[0],
        (((2,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    valid_bk = jnp.arange(32, dtype=jnp.int32)[None, :] < lc[:, None]
    ref0 = jnp.where(
        valid_bk,
        jnp.float32(18.0) * jnp.tanh((raw0 + params["scorer.b_out"][0]) / jnp.float32(18.0)),
        jnp.float32(-1.0e9),
    )
    ref_best0 = jnp.argmax(ref0, axis=1).astype(jnp.int32)
    assert int(np.sum(np.asarray(best_mh[:, 0]) != np.asarray(ref_best0))) == 0
    assert float(np.max(np.abs(np.asarray(logits_mh[:, :, 0]) - np.asarray(ref0)))) <= 1.0e-5

    # Verify _make_v72_multihead_jit end-to-end on CPU XLA path & safetensors readout export.
    inf_mock = pack_eval_infer_params(params, cfg, None)
    mh_jit = _make_v72_multihead_jit(cfg, {}, use_pallas=False)
    tok_u16 = jnp.zeros((bsz * 39 * 128,), dtype=jnp.uint16)
    ev_u32 = jnp.zeros((bsz, cfg.max_events), dtype=jnp.uint32)
    el_i32 = jnp.zeros((bsz,), dtype=jnp.int32)
    best_jit = np.asarray(
        mh_jit(inf_mock, w_grid_bf16, params["scorer.b_out"], tok_u16, ev_u32, el_i32, desc_bk, lc),
        dtype=np.int32,
    )
    assert best_jit.shape == (bsz, 17)
    assert bool(np.all((best_jit >= 0) & (best_jit < np.asarray(lc)[:, None])))

    with tempfile.TemporaryDirectory(prefix="sweep_readout_17pt_st_") as td:
        src_p = Path(td) / "actor_src.safetensors"
        dst_p = Path(td) / "actor_tuned.safetensors"
        save_safetensors_params(src_p, params, cfg=cfg)
        export_info = save_tuned_readout_ckpt(
            src_p,
            dst_p,
            w_grid_f32[12],
            extra_metadata={"readout_direction": "self_test", "readout_scale_t": "+0.08"},
        )
        reloaded = load_safetensors_params(dst_p, cfg)
        reloaded_w = np.asarray(reloaded["scorer.w_out"], dtype=np.float32)
        assert np.array_equal(reloaded_w.view(np.uint32), w_grid_f32[12].view(np.uint32))
        assert int(export_info["n_tensors_verified_bit_identical"]) == len(params) - 1

        # Verify load_directions_npz primary key & fallback chain priority.
        dir_names_mock = np.asarray(["overall", "avoid4"])
        d_by_key = {
            k: np.full((2, 256), float(idx + 1), dtype=np.float32)
            for idx, k in enumerate(_DIRECTION_ARRAY_KEYS)
        }
        for drop_n, exp_key in enumerate(_DIRECTION_ARRAY_KEYS):
            fb_p = Path(td) / f"dirs_fb_{drop_n}.npz"
            payload = {
                "direction_names": dir_names_mock,
                "w0": w0_mock,
                "b_out": np.asarray(params["scorer.b_out"], dtype=np.float32),
                **{k: d_by_key[k] for k in _DIRECTION_ARRAY_KEYS[drop_n:]},
            }
            np.savez(fb_p, **payload)
            w0_ld, b_ld, sel_ld = load_directions_npz(fb_p, "avoid4", expected_width=256)
            assert w0_ld is not None and b_ld is not None
            assert len(sel_ld) == 1 and sel_ld[0][0] == "avoid4"
            np.testing.assert_array_equal(sel_ld[0][1], d_by_key[exp_key][1])

    # 6. Stage 0 Resume B matched-cohort bit-identity & cross-cohort >=95% sanity unit tests
    cpu_sharding = jax.sharding.SingleDeviceSharding(jax.devices()[0])

    class _MockStage0Pool:
        def __init__(
            self,
            *,
            cross_cohort_flips: int = 0,
            corrupt_bref_tick0: bool = False,
            corrupt_bforced_term: bool = False,
        ) -> None:
            self.cross_cohort_flips = int(cross_cohort_flips)
            self.corrupt_bref_tick0 = bool(corrupt_bref_tick0)
            self.corrupt_bforced_term = bool(corrupt_bforced_term)
            self.disable_refill = False
            self.snaps: dict[int, tuple[int, int]] = {}
            self.active_lanes = np.empty((0,), dtype=np.int32)
            self.step_idx = 0
            self.mode = "baseline"
            self.wave_n = 24
            self.n_hero_sub = 20
            self.h_lanes_snap = np.arange(4, 24, dtype=np.int32)
            self.last_forced_raw: np.ndarray | None = None

        def clear_hanchan_snaps(self) -> None:
            self.snaps.clear()

        def reset_ext_eval(self, **_kw: Any) -> None:
            self.disable_refill = False
            self.mode = "baseline"
            self.step_idx = 0
            self.active_lanes = np.arange(self.wave_n, dtype=np.int32)

        def _make_prep(self, n_h: int, done: bool) -> dict[str, Any]:
            if done:
                return {"cohort_done": True, "n_hero": 0, "n_opp": 0}
            lc_arr = np.full((n_h,), 4, dtype=np.int32)
            tok = np.zeros((n_h, 39, 128), dtype=np.uint16)
            for idx in range(n_h):
                val = (idx + self.step_idx) % 4
                if self.mode == "bref" and self.step_idx == 1 and self.corrupt_bref_tick0:
                    val = (val + 1) % 4
                tok[idx, 0, 0] = np.uint16(val)
            return {
                "cohort_done": False,
                "n_hero": n_h,
                "n_opp": 0,
                "hero_tok_pad128_u16": tok,
                "hero_events_u32": np.zeros((n_h, cfg.max_events), dtype=np.uint32),
                "hero_event_lens": np.zeros((n_h,), dtype=np.int32),
                "hero_desc_bk": np.zeros((n_h, 32, 16), dtype=np.int8),
                "hero_legal_counts": lc_arr,
            }

        def prepare_cohort_initial(
            self, _c: int, _bh: tuple[int, ...], _bo: tuple[int, ...]
        ) -> dict[str, Any]:
            self.step_idx = 0
            return self._make_prep(self.wave_n, done=False)

        def debug_cohort_summary(self, _c: int) -> dict[str, Any]:
            if self.mode == "baseline" and self.step_idx == 1:
                return {"hero_nn_lanes": self.h_lanes_snap}
            return {"hero_nn_lanes": np.arange(int(self.active_lanes.size), dtype=np.int32)}

        def save_hanchan_snaps(self, _c: int, lanes: np.ndarray, sids: np.ndarray) -> None:
            for lane_i, sid_i in zip(lanes.tolist(), sids.tolist(), strict=True):
                self.snaps[int(sid_i)] = (int(lane_i), int(self.step_idx))

        def get_hero_state_bytes_and_actions(
            self, _c: int, slots: np.ndarray
        ) -> tuple[None, np.ndarray]:
            n_s = int(slots.size)
            acts = np.tile(np.arange(32, dtype=np.int32)[None, :], (n_s, 1))
            acts += slots[:, None].astype(np.int32) * 100
            return None, acts

        def load_hanchan_snaps(
            self,
            _c: int,
            sids: np.ndarray,
            *,
            force_first_actions: np.ndarray | None = None,
            b_hero_bucket: tuple[int, ...],
            b_opp_bucket: tuple[int, ...],
        ) -> dict[str, Any]:
            _ = (b_hero_bucket, b_opp_bucket)
            self.disable_refill = True
            self.active_lanes = np.array([self.snaps[int(s)][0] for s in sids], dtype=np.int32)
            self.step_idx = int(self.snaps[int(sids[0])][1])
            if int(sids.size) == self.wave_n:
                self.mode = "resume_a"
                return self._make_prep(self.wave_n, done=False)
            if force_first_actions is None:
                self.mode = "bref"
                return self._make_prep(int(sids.size), done=False)
            self.mode = "bforced"
            self.last_forced_raw = np.asarray(force_first_actions, dtype=np.int32).copy()
            self.step_idx += 1
            return self._make_prep(int(sids.size), done=False)

        def step_and_prepare_v72(
            self,
            _c: int,
            _h: np.ndarray | None,
            _o: np.ndarray | None,
            _bh: tuple[int, ...],
            _bo: tuple[int, ...],
        ) -> dict[str, Any]:
            self.step_idx += 1
            if self.step_idx >= 3:
                return self._make_prep(0, done=True)
            if self.mode == "baseline" and self.step_idx == 1:
                return self._make_prep(self.n_hero_sub, done=False)
            return self._make_prep(int(self.active_lanes.size), done=False)

        def get_cohort_terminal_results(self, _c: int) -> dict[str, Any]:
            n_cur = int(self.active_lanes.size)
            rank4 = np.tile(np.array([0, 1, 2, 3], dtype=np.uint8), (n_cur, 1))
            score4 = np.zeros((n_cur, 4), dtype=np.int32)
            for idx, lane_id in enumerate(self.active_lanes.tolist()):
                score4[idx] = [30000 + lane_id * 100, 26000, 24000, 20000 - lane_id * 100]
            if self.mode in ("bref", "bforced") and self.cross_cohort_flips > 0:
                for idx in range(min(self.cross_cohort_flips, n_cur)):
                    score4[idx, 0] += 100
                    score4[idx, 3] -= 100
            if self.mode == "bforced" and self.corrupt_bforced_term and n_cur > 0:
                score4[0, 0] += 500
            return {
                "terminated": np.ones((n_cur,), dtype=np.uint8),
                "rank4": rank4,
                "score4": score4,
            }

    def _mock_hero_mh(_inf: Any, _wr: Any, _bo: Any, tok_flat: Any, *_rest: Any) -> Any:
        n_b = int(tok_flat.size) // (39 * 128)
        tok_3d = tok_flat.reshape((n_b, 39, 128))
        act0 = tok_3d[:, 0, 0].astype(jnp.int32)
        return jnp.repeat(act0[:, None], 17, axis=1)

    def _mock_hero_sg(_inf: Any, tok_flat: Any, *_rest: Any) -> Any:
        n_b = int(tok_flat.size) // (39 * 128)
        return tok_flat.reshape((n_b, 39, 128))[:, 0, 0].astype(jnp.int32)

    def _run_mock_stage0(**pool_kw: Any) -> dict[str, Any]:
        return run_stage0_identity_gate(
            pool=_MockStage0Pool(**pool_kw),
            hero_cfg=cfg,
            hero_inf=None,
            hero_single_jit=_mock_hero_sg,
            hero_mh_jit=_mock_hero_mh,
            w_readouts_d=None,
            b_out_d=None,
            opp_adapter=None,
            opp_type="v72",
            eff_cand_wv=6,
            eff_opp_wv=6,
            buckets=(24,),
            p2_buckets=(32,),
            sharding=cpu_sharding,
            is_cpu=True,
            gate_games=24,
            cohort_batch=24,
            seed=81000,
            bidirectional=False,
            indep_dir_seeds=False,
            snap_tick=1,
            max_ticks=16,
        )

    st0_ok = _run_mock_stage0(cross_cohort_flips=1)
    assert st0_ok["passed"] is True
    assert st0_ok["gate_games_checked"] == 24
    assert st0_ok["resume_exact_matches"] == 24
    assert st0_ok["forced_first_action_checked"] == 20
    assert st0_ok["forced_first_action_exact_matches"] == 20
    assert st0_ok["forced_vs_baseline_exact_matches"] == 19
    assert st0_ok["forced_vs_baseline_total"] == 20
    assert st0_ok["multihead_row0_disagreements"] == 0

    for bad_kw, exp_substr in (
        ({"corrupt_bref_tick0": True}, "tick-0 hero action mismatch"),
        ({"corrupt_bforced_term": True}, "matched-cohort force_first_actions"),
        ({"cross_cohort_flips": 2}, "cross-cohort forced-vs-baseline"),
    ):
        failed_closed = False
        try:
            _run_mock_stage0(**bad_kw)
        except RuntimeError as exc:
            assert exp_substr in str(exc), f"unexpected error for {bad_kw}: {exc}"
            failed_closed = True
        assert failed_closed, f"Stage 0 gate failed to reject {bad_kw}"

    print(
        "[sweep-readout-17pt --self-test] ALL PASS: "
        f"enum_mean_err={max_enum_mean_err:.2e} enum_var_err={max_enum_var_err:.2e} "
        f"enum_R_err={max_enum_r_err:.2e} mc_max_z={max_mc_z:.2f} "
        f"mc_var_rel_err={max_var_rel_err:.4f} quad_se_ratio={se_clustered / se_naive_deal:.3f}x "
        f"bf16_vmem_row0_disagree=0 ckpt_export_bit_exact=True "
        f"stage0_matched_cohort_gate=True"
    )
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "Report #6.1 (#7) Phase B2 17-point BF16 readout sweep with unbiased "
            "trajectory-class reuse and mandatory 256-deal resume identity gate."
        )
    )
    ap.add_argument(
        "--self-test",
        action="store_true",
        help="Run pure-CPU mathematical unbiasedness, clustering, BF16, and VMEM unit checks.",
    )
    ap.add_argument(
        "--actor-ckpt",
        default="",
        help="Hero Hydra3 v7.2/v7.3 actor safetensors checkpoint.",
    )
    ap.add_argument(
        "--actor-arch",
        default="auto",
        help="Hero v7.2/v7.3 preset or 'auto' to infer from checkpoint (default: auto).",
    )
    ap.add_argument(
        "--wire-version",
        type=int,
        default=6,
        choices=(6, 7, 8),
        help="Hero wire version (6=Hydra 7.2 default, 7=Hydra 7.3, 8=v6_ext16).",
    )
    ap.add_argument(
        "--directions-npz",
        default="",
        help="Path to .npz from diag_readout_geom_tpu.py (w0, b_out, directions, direction_names).",
    )
    ap.add_argument(
        "--direction-name",
        default="all",
        help="Direction name (e.g. 'avoid4', 'overall', comma-separated list, or 'all').",
    )
    ap.add_argument(
        "--grid-scales",
        default=DEFAULT_GRID_SCALES_STR,
        help="Comma-separated BF16 readout grid scales (index 0 forced to 0.0 incumbent; <= 24).",
    )
    ap.add_argument(
        "--normalize-dir-to-w0",
        action="store_true",
        help="Rescale direction vector d to ||w_0||_2 before forming w_0 + t*d (default: off).",
    )
    ap.add_argument(
        "--opp-type",
        default="mortal0308",
        choices=("mortal0308", "epsilon760", "v71", "v72"),
        help="Opponent engine family (default: mortal0308).",
    )
    ap.add_argument(
        "--opp-ckpt",
        default="",
        help="Opponent checkpoint / weights path.",
    )
    ap.add_argument(
        "--opp-arch",
        default="auto",
        help="Opponent v7.2/v7.3 preset or 'auto' (when --opp-type v72).",
    )
    ap.add_argument(
        "--opp-wire-version",
        type=int,
        default=6,
        choices=(6, 7, 8),
        help="Opponent wire version when --opp-type v72 (default: 6).",
    )
    ap.add_argument(
        "--opp-prec",
        default="auto",
        choices=("auto", "fp32", "tf32", "bf16"),
        help="Opponent precision (auto -> fp32 mortal0308, tf32 epsilon760, bf16 v71/v72).",
    )
    ap.add_argument(
        "--opp-fp32",
        action="store_true",
        help="Force IEEE FP32 precision for opponent.",
    )
    ap.add_argument(
        "--tables",
        "--tables-dir",
        "--assets-dir",
        dest="tables_dir",
        default="mahcu/assets",
        help="Path to MahCu lookup tables directory (default: mahcu/assets).",
    )
    ap.add_argument(
        "--games",
        type=int,
        default=512,
        help="Selection deals per direction sweep (default: 512; quad-aligned).",
    )
    ap.add_argument(
        "--cohort-batch",
        "--batch-games",
        dest="cohort_batch",
        type=int,
        default=512,
        help="Concurrent games per single-cohort wave (default: 512; <= games runs 1 wave).",
    )
    ap.add_argument(
        "--nn-buckets",
        default="",
        help="Optional comma-separated static B_nn capacities.",
    )
    ap.add_argument(
        "--p2-buckets",
        default="32,128",
        help="Static Pass-2 batch buckets for Mortal Riichi/Kan select (default: '32,128').",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=81000,
        help="Selection deal seed (default: 81000; strictly disjoint from 71000 and 91000).",
    )
    ap.add_argument(
        "--allow-reserved-seed",
        action="store_true",
        help="Allow using discovery (71000) or certification (91000) seed (not recommended).",
    )
    ap.add_argument(
        "--sample-seed",
        type=int,
        default=0,
        help="Deterministic RNG seed for Pass-2 uniform candidate sampling (0 = derive from --seed).",
    )
    ap.add_argument(
        "--bidirectional",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run symmetric 1v3 + 3v1 bidirectional deals (default: enabled).",
    )
    ap.add_argument(
        "--indep-dir-seeds",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use independent 64-bit salt for 3v1 direction (default: enabled).",
    )
    ap.add_argument(
        "--identity-gate-games",
        type=int,
        default=256,
        help="Mandatory Stage 0 bit-exact resume identity gate deal count (default: 256).",
    )
    ap.add_argument(
        "--identity-gate-snap-tick",
        type=int,
        default=25,
        help="Mid-hanchan tick for Stage 0 snapshot/restore verification (default: 25).",
    )
    ap.add_argument(
        "--min-k-class-kill",
        type=float,
        default=1.5,
        help="Kill-criterion threshold for trajectory fragmentation mean_k_class (default: 1.5).",
    )
    ap.add_argument(
        "--kernel-backend",
        default="tier2",
        choices=("xla", "tier15", "tier2"),
        help="Hero v7.2 TPU kernel backend (default: tier2).",
    )
    ap.add_argument(
        "--scoped-vmem-kib",
        type=int,
        default=98304,
        help="XLA TPU scoped VMEM limit KiB applied before JAX init (default: 98304).",
    )
    ap.add_argument(
        "--num-threads",
        type=int,
        default=0,
        help="Host C++ ExtEvalPool worker threads (0 = auto-tuned per opponent).",
    )
    ap.add_argument(
        "--max-ticks",
        type=int,
        default=4096,
        help="Per-wave safety tick cap (default: 4096).",
    )
    ap.add_argument(
        "--save-best-ckpt",
        default="",
        help=(
            "Optional output .safetensors path modifying ONLY scorer.w_out to exact "
            "bf16(w_0 + t_best * d) if best candidate has z_score > 0."
        ),
    )
    ap.add_argument(
        "--json-out",
        default="",
        help="Optional output JSON report path (atomic write).",
    )
    return ap


def run_sweep_tpu(args: argparse.Namespace) -> dict[str, Any]:
    """Execute Stage 0 gate + Stage 1/2 17-point readout sweep on TPU (or CPU fallback)."""
    if not str(args.actor_ckpt).strip():
        raise ValueError("--actor-ckpt is required")
    if not str(args.directions_npz).strip():
        raise ValueError("--directions-npz is required")
    if not str(args.opp_ckpt).strip():
        raise ValueError("--opp-ckpt is required")
    if int(args.identity_gate_games) < 4:
        raise ValueError("--identity-gate-games must be >= 4 (Stage 0 gate is mandatory)")
    if (not bool(args.allow_reserved_seed)) and (int(args.seed) in RESERVED_NON_SELECTION_SEEDS):
        raise ValueError(
            f"--seed={args.seed} collides with reserved discovery (71000) or certification "
            "(91000) seed; use selection seed 81000 or pass --allow-reserved-seed"
        )

    grid_scales = parse_and_normalize_grid_scales(str(args.grid_scales))
    m_heads = int(grid_scales.size)

    # Configure TPU scoped VMEM & persistent XLA cache BEFORE importing JAX.
    cur_libtpu = os.environ.get("LIBTPU_INIT_ARGS", "")
    if "xla_tpu_scoped_vmem_limit_kib" not in cur_libtpu:
        os.environ["LIBTPU_INIT_ARGS"] = (
            cur_libtpu + f" --xla_tpu_scoped_vmem_limit_kib={int(args.scoped_vmem_kib)}"
        ).strip()
    if os.environ.get("JAX_COMPILATION_CACHE_DIR"):
        os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
        os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
        os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")
        os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296")

    tpu_pkg_root = Path(__file__).resolve().parents[1]
    if str(tpu_pkg_root) not in sys.path:
        sys.path.insert(0, str(tpu_pkg_root))

    import importlib

    import jax
    import jax.numpy as jnp
    from hydra3_tpu.config import (
        CAND_FEAT_COLS_V73,
        TOK_EXT_COLS_V73,
        KernelBackend,
        detect_tpu_kernel_config,
        supports_vertical_vmem_backbone,
    )
    from hydra3_tpu.eval_tpu import pack_eval_infer_params
    from hydra3_tpu.ext.eval_ext_tpu import (
        ExtEvalConfig,
        _make_v72_greedy_jit,
        _OpponentAdapter,
        _resolve_v72_cfg_from_ckpt,
        default_nn_buckets,
    )
    from hydra3_tpu.kernels.dispatch import make_kernel_ops
    from hydra3_tpu.safetensors_io import load_safetensors_params

    dev = jax.devices()[0]
    sharding = jax.sharding.SingleDeviceSharding(dev)
    is_cpu = dev.platform == "cpu"
    eff_backend: KernelBackend = "xla" if is_cpu else args.kernel_backend
    tpu_info = detect_tpu_kernel_config(eff_backend)

    # 1. Load Hero Actor checkpoint and verify scorer.w_out compatibility
    hero_cfg = _resolve_v72_cfg_from_ckpt(
        str(args.actor_ckpt),
        str(args.actor_arch),
        wire_version=int(args.wire_version),
    )
    if hero_cfg.uses_per_tile_readout:
        raise ValueError(
            "sweep_readout_17pt_tpu requires EditScorer actor with scorer.w_out [W], "
            "not per_tile readout"
        )
    hero_params = load_safetensors_params(str(args.actor_ckpt), hero_cfg)
    if "scorer.w_out" not in hero_params or "scorer.b_out" not in hero_params:
        raise KeyError("Actor checkpoint must contain 'scorer.w_out' and 'scorer.b_out'")

    w0_f32 = np.asarray(hero_params["scorer.w_out"], dtype=np.float32).reshape(-1)
    b_out_f32 = np.asarray(hero_params["scorer.b_out"], dtype=np.float32).reshape(-1)
    width = int(w0_f32.size)

    w0_npz, b_out_npz, selected_dirs = load_directions_npz(
        str(args.directions_npz),
        str(args.direction_name),
        expected_width=width,
    )
    if w0_npz is not None:
        max_w0_diff = float(np.max(np.abs(w0_npz.astype(np.float64) - w0_f32.astype(np.float64))))
        if max_w0_diff > 1.0e-3:
            raise ValueError(
                f"w0 in {args.directions_npz} disagrees with scorer.w_out in {args.actor_ckpt} "
                f"(max_abs_diff={max_w0_diff:.3e} > 1e-3); refusing mismatched directions file"
            )
    if b_out_npz is not None and b_out_npz.size == b_out_f32.size:
        max_b_diff = float(
            np.max(np.abs(b_out_npz.astype(np.float64) - b_out_f32.astype(np.float64)))
        )
        if max_b_diff > 1.0e-3:
            raise ValueError(
                f"b_out in {args.directions_npz} disagrees with scorer.b_out in {args.actor_ckpt} "
                f"(max_abs_diff={max_b_diff:.3e} > 1e-3)"
            )

    _, hero_rkops = make_kernel_ops(
        eff_backend, directed_graph_bias=bool(hero_cfg.directed_graph_bias)
    )
    hero_params_d = jax.device_put(hero_params, sharding)
    mega = hero_rkops.get("rollout_mega_6l")
    use_mega = (
        mega is not None
        and hasattr(mega, "pack_weights")
        and supports_vertical_vmem_backbone(hero_cfg)
        and bool(hero_cfg.enable_graph_bias)
    )
    stacked_w = (
        jax.jit(lambda p: mega.pack_weights(p, hero_cfg))(hero_params_d) if use_mega else None
    )
    hero_inf = jax.jit(lambda p, sw: pack_eval_infer_params(p, hero_cfg, sw))(
        hero_params_d, stacked_w
    )
    hero_single_jit = _make_v72_greedy_jit(hero_cfg, hero_rkops, apply_agari_certified=False)
    hero_mh_jit = _make_v72_multihead_jit(hero_cfg, hero_rkops, use_pallas=(not is_cpu))

    # 2. Resolve opponent config & load opponent TPU adapter
    opp_type = str(args.opp_type).strip().lower()
    tmp_cfg = ExtEvalConfig(
        cand_ckpt=str(args.actor_ckpt),
        opp_type=opp_type,
        opp_ckpt=str(args.opp_ckpt),
        cand_arch=hero_cfg.preset,
        opp_arch=str(args.opp_arch),
        opp_prec=str(args.opp_prec),
        opp_fp32=bool(args.opp_fp32),
        tables_dir=str(args.tables_dir),
        games=int(args.games),
        cohort_batch=int(args.cohort_batch),
        nn_buckets=_parse_int_tuple(str(args.nn_buckets)),
        p2_buckets=_parse_int_tuple(str(args.p2_buckets)) or (32, 128),
        seed=int(args.seed),
        bidirectional=bool(args.bidirectional),
        indep_dir_seeds=bool(args.indep_dir_seeds),
        cand_wire_version=int(hero_cfg.wire_version),
        opp_wire_version=int(args.opp_wire_version),
    )
    opp_prec, opp_fp32_eff = tmp_cfg.resolve_opp_prec()
    if opp_type == "v72":
        opp_v72_cfg = _resolve_v72_cfg_from_ckpt(
            str(args.opp_ckpt), str(args.opp_arch), wire_version=int(args.opp_wire_version)
        )
        _, opp_rkops = make_kernel_ops(
            eff_backend, directed_graph_bias=bool(opp_v72_cfg.directed_graph_bias)
        )
        opp_adapter = _OpponentAdapter(
            opp_type,
            str(args.opp_ckpt),
            str(args.opp_arch),
            opp_prec,
            opp_rkops,
            dev,
            use_pallas=(eff_backend != "xla"),
            opp_wire_version=int(opp_v72_cfg.wire_version),
            opp_v72_cfg_override=opp_v72_cfg,
        )
    else:
        opp_adapter = _OpponentAdapter(
            opp_type,
            str(args.opp_ckpt),
            str(args.opp_arch),
            opp_prec,
            hero_rkops,
            dev,
            use_pallas=(eff_backend != "xla"),
            opp_wire_version=int(args.opp_wire_version),
        )
    eff_cand_wv = int(hero_cfg.wire_version)
    eff_opp_wv = int(opp_adapter.opp_wire_version)

    # 3. Create single-cohort ExtEvalPool with auto-tuned worker threads
    mext = importlib.import_module("_mahcu_tpu_ext")
    pool_cls = mext.ExtEvalPool
    req_threads = int(args.num_threads)
    if req_threads <= 0:
        n_cpus = os.cpu_count() or 0
        if n_cpus > 0:
            if opp_type == "mortal0308":
                req_threads = min(n_cpus, 34, max(4, n_cpus - 8))
            elif opp_type == "epsilon760":
                req_threads = min(n_cpus, 28, max(4, n_cpus - 12))
            else:
                req_threads = min(n_cpus, 16, max(4, n_cpus // 2))

    cohort_batch = int(args.cohort_batch)
    pool_kw: dict[str, Any] = {
        "tables_dir": str(args.tables_dir),
        "batch_per_cohort": cohort_batch,
        "num_cohorts": 1,
        "num_threads": req_threads,
        "opp_type": opp_type,
        "hero_wire_version": eff_cand_wv,
        "opp_wire_version": eff_opp_wv,
    }
    if opp_type == "mortal0308":
        pool_kw["packed_mortal"] = True
    elif opp_type == "epsilon760":
        pool_kw["epsilon_rel_attr"] = True
    pool = pool_cls(**pool_kw)
    if opp_type == "mortal0308" and hasattr(pool, "packed_mortal"):
        pool.packed_mortal = True
        opp_adapter.use_packed_mortal = bool(pool.packed_mortal)
    if opp_type == "epsilon760" and hasattr(pool, "epsilon_rel_attr"):
        pool.epsilon_rel_attr = True
    if opp_type == "epsilon760" and hasattr(pool, "epsilon_2d_pack"):
        pool.epsilon_2d_pack = bool(opp_adapter.use_pallas)
    if opp_type == "epsilon760" and hasattr(pool, "epsilon_force_max_bucket"):
        pool.epsilon_force_max_bucket = True

    buckets = (
        tmp_cfg.resolve_buckets(cohort_batch)
        if tmp_cfg.nn_buckets
        else default_nn_buckets(cohort_batch, opp_type)
    )
    p2_buckets = tmp_cfg.resolve_p2_buckets()

    # 4. Warm up TPU static buckets before Stage 0 & timed sweep passes
    first_dir_vec = selected_dirs[0][1]
    w_gate_f32, _ = build_bf16_readout_grid(
        w0_f32, first_dir_vec, grid_scales, normalize_dir_to_w0=bool(args.normalize_dir_to_w0)
    )
    w_gate_d = jax.device_put(jnp.asarray(w_gate_f32, dtype=jnp.bfloat16), sharding)
    b_out_d = jax.device_put(jnp.asarray(b_out_f32, dtype=jnp.float32), sharding)
    if not is_cpu:
        for b in buckets:
            bi = int(b)
            w_raw: tuple[np.ndarray, ...] = (
                np.zeros((bi * 39 * 128,), dtype=np.uint16),
                np.zeros((bi, hero_cfg.max_events), dtype=np.uint32),
                np.zeros((bi,), dtype=np.int32),
                np.full((bi, 32, 16), -1, dtype=np.int8),
                np.ones((bi,), dtype=np.int32),
            )
            if hero_cfg.has_tok_ext:
                w_raw = w_raw + (np.zeros((bi * 39 * TOK_EXT_COLS_V73,), dtype=np.uint16),)
                if hero_cfg.has_cand_feat:
                    w_raw = w_raw + (np.zeros((bi * 32 * CAND_FEAT_COLS_V73,), dtype=np.uint16),)
            w_dev = jax.device_put(w_raw, sharding)
            jax.block_until_ready(hero_single_jit(hero_inf, *w_dev))
            jax.block_until_ready(hero_mh_jit(hero_inf, w_gate_d, b_out_d, *w_dev))
        opp_adapter.warmup_buckets(buckets, p2_buckets)

    # 5. Stage 0 — Mandatory FAIL-CLOSED 256-deal multi-head & resume identity gate
    stage0 = run_stage0_identity_gate(
        pool=pool,
        hero_cfg=hero_cfg,
        hero_inf=hero_inf,
        hero_single_jit=hero_single_jit,
        hero_mh_jit=hero_mh_jit,
        w_readouts_d=w_gate_d,
        b_out_d=b_out_d,
        opp_adapter=opp_adapter,
        opp_type=opp_type,
        eff_cand_wv=eff_cand_wv,
        eff_opp_wv=eff_opp_wv,
        buckets=buckets,
        p2_buckets=p2_buckets,
        sharding=sharding,
        is_cpu=is_cpu,
        gate_games=int(args.identity_gate_games),
        cohort_batch=cohort_batch,
        seed=int(args.seed),
        bidirectional=bool(args.bidirectional),
        indep_dir_seeds=bool(args.indep_dir_seeds),
        snap_tick=int(args.identity_gate_snap_tick),
        max_ticks=int(args.max_ticks),
    )
    print(
        f"[stage0-identity-gate] PASS: "
        f"resume={stage0['resume_exact_matches']}/{stage0['gate_games_checked']} bit-exact | "
        f"forced_first_action={stage0['forced_first_action_exact_matches']}/"
        f"{stage0['forced_first_action_checked']} bit-exact (matched-cohort) | "
        f"forced_vs_baseline={stage0['forced_vs_baseline_exact_matches']}/"
        f"{stage0['forced_vs_baseline_total']} | "
        f"mh_row0_disagree={stage0['multihead_row0_disagreements']}/"
        f"{stage0['hero_decisions_checked']} | wall={stage0['wall_s']:.2f}s"
    )

    # 6. Stage 1 & Stage 2 — Sweep each requested direction
    base_sample_seed = (
        int(args.sample_seed) if int(args.sample_seed) > 0 else (int(args.seed) * 1009 + 17)
    )
    direction_results: list[dict[str, Any]] = []
    grids_by_dir: dict[str, np.ndarray] = {}
    for d_idx, (d_name, d_vec) in enumerate(selected_dirs):
        dir_rec, w_grid_f32 = run_direction_sweep_tpu(
            direction_name=d_name,
            direction_vec=d_vec,
            w0_f32=w0_f32,
            b_out_f32=b_out_f32,
            grid_scales=grid_scales,
            normalize_dir_to_w0=bool(args.normalize_dir_to_w0),
            pool=pool,
            hero_cfg=hero_cfg,
            hero_inf=hero_inf,
            hero_mh_jit=hero_mh_jit,
            opp_adapter=opp_adapter,
            opp_type=opp_type,
            eff_cand_wv=eff_cand_wv,
            eff_opp_wv=eff_opp_wv,
            buckets=buckets,
            p2_buckets=p2_buckets,
            sharding=sharding,
            is_cpu=is_cpu,
            total_games=int(args.games),
            cohort_batch=cohort_batch,
            seed=int(args.seed),
            sample_seed=base_sample_seed + d_idx * 9973,
            bidirectional=bool(args.bidirectional),
            indep_dir_seeds=bool(args.indep_dir_seeds),
            max_ticks=int(args.max_ticks),
            min_k_class_kill=float(args.min_k_class_kill),
        )
        direction_results.append(dir_rec)
        grids_by_dir[d_name] = w_grid_f32
        _print_direction_summary(dir_rec)

    # 7. Pick global best candidate across all swept directions & optionally export checkpoint
    best_overall: dict[str, Any] | None = None
    for d_rec in direction_results:
        cand = dict(d_rec["best_candidate"])
        cand["direction_name"] = str(d_rec["direction_name"])
        if best_overall is None or (
            float(cand["delta_pl120"]),
            float(cand["z_score"]),
        ) > (float(best_overall["delta_pl120"]), float(best_overall["z_score"])):
            best_overall = cand

    saved_ckpt_info: dict[str, Any] | None = None
    save_path = str(args.save_best_ckpt).strip()
    if save_path and best_overall is not None:
        if float(best_overall["z_score"]) > 0.0:
            win_dir = str(best_overall["direction_name"])
            win_idx = int(best_overall["index"])
            w_best_bf16_f32 = grids_by_dir[win_dir][win_idx]
            saved_ckpt_info = save_tuned_readout_ckpt(
                str(args.actor_ckpt),
                save_path,
                w_best_bf16_f32,
                extra_metadata={
                    "readout_tuned_from": str(args.actor_ckpt),
                    "readout_directions_npz": str(args.directions_npz),
                    "readout_direction": win_dir,
                    "readout_scale_t": f"{float(best_overall['scale_t']):.6g}",
                    "readout_delta_pl120": f"{float(best_overall['delta_pl120']):+.4f}",
                    "readout_se_pl120": f"{float(best_overall['se_pl120']):.4f}",
                    "readout_z_score": f"{float(best_overall['z_score']):+.4f}",
                    "readout_selection_seed": str(int(args.seed)),
                },
            )
            saved_ckpt_info["saved"] = True
            saved_ckpt_info["direction_name"] = win_dir
            saved_ckpt_info["scale_t"] = float(best_overall["scale_t"])
            print(
                f"[sweep-17pt] Saved winning readout ckpt -> {save_path} "
                f"(dir={win_dir}, t={float(best_overall['scale_t']):+.4f}, "
                f"dPL120={float(best_overall['delta_pl120']):+.2f}, "
                f"z={float(best_overall['z_score']):+.2f}, "
                f"unchanged_tensors={saved_ckpt_info['n_tensors_verified_bit_identical']})"
            )
        else:
            saved_ckpt_info = {
                "saved": False,
                "reason": (
                    f"Best candidate z_score={float(best_overall['z_score']):+.3f} <= 0.0; "
                    "retaining incumbent actor unchanged"
                ),
                "requested_dst_ckpt": save_path,
            }
            print(f"[sweep-17pt] Skipped --save-best-ckpt: {saved_ckpt_info['reason']}")

    report: dict[str, Any] = {
        "schema_version": "hydra3_v8_readout_sweep_17pt_v1",
        "backend": "cpu" if is_cpu else "tpu",
        "tpu_chip": str(getattr(tpu_info, "chip_name", dev.device_kind)),
        "actor_ckpt": str(args.actor_ckpt),
        "actor_arch": hero_cfg.preset,
        "actor_wire_version": eff_cand_wv,
        "directions_npz": str(args.directions_npz),
        "direction_names_swept": [d_name for d_name, _ in selected_dirs],
        "normalize_dir_to_w0": bool(args.normalize_dir_to_w0),
        "grid_scales": [float(x) for x in grid_scales],
        "n_heads": m_heads,
        "opp_type": opp_type,
        "opp_ckpt": str(args.opp_ckpt),
        "opp_prec": opp_prec,
        "opp_fp32": bool(opp_fp32_eff),
        "opp_wire_version": eff_opp_wv,
        "tables_dir": str(args.tables_dir),
        "games_requested": int(args.games),
        "cohort_batch": cohort_batch,
        "nn_buckets": [int(b) for b in buckets],
        "p2_buckets": [int(b) for b in p2_buckets],
        "seed": int(args.seed),
        "sample_seed": base_sample_seed,
        "bidirectional": bool(args.bidirectional),
        "indep_dir_seeds": bool(args.indep_dir_seeds),
        "stage0_identity_gate": stage0,
        "directions": direction_results,
        "best_overall": best_overall,
        "saved_best_ckpt": saved_ckpt_info,
    }
    if str(args.json_out).strip():
        _atomic_write_json(str(args.json_out).strip(), report)
        print(f"[sweep-17pt] Wrote JSON report -> {args.json_out}")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if bool(args.self_test):
        return run_self_test()
    run_sweep_tpu(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
