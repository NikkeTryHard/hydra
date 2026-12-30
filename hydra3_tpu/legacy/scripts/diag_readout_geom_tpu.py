"""Standalone Report #6.1 (#7) Phase B1 Diagnostic: Frozen 256-D Readout Geometry on TPU.

Implements the full Phase B1 pipeline on `v8_phase2a_rnad_reset256` or any `5m_clean` actor:
1. Collect strictly disjoint Discovery (`--seed`, default 71000) and Confirmation
   (`--confirm-seed`, default 71999) paired roots with staggered E1..S4 burn-in, inter-wave
   decorrelation, and K CRN paired continuations per root (`du_total`, `du_first`, `du_top2`,
   `du_avoid4` with paired SE and strata flags).
2. Extract frozen R^W (`W=256`) EditScorer hidden features `sc_mid_act` via `forward_model`
   (skipping value/belief heads) + `extract_all_k_sc_mid_act(..., use_fast_sigmoid_tanh=True)`,
   forming `x_i = h(I_i, b_i) - h(I_i, a_i)` and verifying `w_0^T x_i <= 0` for incumbent greedy.
3. Fit 4 regularized Ridge directions (`overall`, `avoid4` + `s34_close` weighted check,
   `threatened_offense`, `declarations`) with K-fold CV over lambda in {1e-3..100}, producing
   scale-matched `d`, orthogonalized `d_perp`, and Phase B2 `.npz` bundles graded on the
   disjoint Confirmation split by held-out paired utility correlation, top-quartile flip gain,
   and exact sign accuracy.
4. Run HiGHS Gordan / Caratheodory `<= d+1` (<=257) witness feasibility audit (`highs` primal
   max-margin + `highs-ds` Caratheodory dual-simplex + soft-margin slack LP) overall and per
   stratum (`overall`, `avoid4_south`, `threat`, `declarations`).
5. Provide a pure-CPU `--self-test` verifying all Ridge CV, confirmation grading, and HiGHS
   Gordan/Caratheodory invariants on deterministic N=400, d=256 feasible and infeasible problems.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

_REPO_ROOT = Path(__file__).resolve().parents[3]
_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"

DEFAULT_SEED: int = 71000
DEFAULT_CONFIRM_SEED: int = 71999
RESERVED_EVAL_SEEDS: frozenset[int] = frozenset({81000, 91000})

RIDGE_LAMBDAS: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
DIRECTION_NAMES: tuple[str, ...] = (
    "overall",
    "avoid4",
    "threatened_offense",
    "declarations",
)
GORDAN_STRATA: tuple[str, ...] = ("overall", "avoid4_south", "threat", "declarations")
_ROUND_LABELS: tuple[str, ...] = ("E1", "E2", "E3", "E4", "S1", "S2", "S3", "S4", "W+")
_DECL_KINDS: tuple[int, ...] = (3, 4, 5, 6, 7, 8)
_DISC_KINDS: tuple[int, ...] = (1, 2)
ACTION_KIND_NAMES: dict[int, str] = {
    0: "pass",
    1: "discard",
    2: "tsumogiri",
    3: "riichi",
    4: "chi",
    5: "pon",
    6: "daiminkan",
    7: "ankan",
    8: "kakan",
    9: "ron",
    10: "tsumo",
    11: "kyuushu",
    12: "abort_draw",
}

DEFAULT_BURN_IN_TICKS: int = 640
DEFAULT_WAVE_DECORR_TICKS: int = 400
DEFAULT_MAX_COLLECT_TICKS: int = 2048
_Z_JSON_CAP: float = 1.0e6


@dataclass(frozen=True)
class SplitDataset:
    """Paired root features, multi-rollout CRN returns (`Y_b - Y_a`), and strata metadata."""

    split_name: str
    seed: int
    x: np.ndarray  # [N, d] f64: h(I_i, b_i) - h(I_i, a_i)
    w0_dot_x: np.ndarray  # [N] f64: w_0^T x_i (<= 0 when a_i is incumbent greedy)
    logit_margin: np.ndarray  # [N] f64: logits[a_i] - logits[b_i] >= 0
    du_total_rk: np.ndarray  # [N, K] f64: Y_b - Y_a per rollout
    du_first_rk: np.ndarray  # [N, K] f64
    du_top2_rk: np.ndarray  # [N, K] f64
    du_avoid4_rk: np.ndarray  # [N, K] f64: -120 * (L_b - L_a) per rollout
    du_total: np.ndarray  # [N] f64
    du_first: np.ndarray  # [N] f64
    du_top2: np.ndarray  # [N] f64
    du_avoid4: np.ndarray  # [N] f64
    se_total: np.ndarray  # [N] f64
    se_first: np.ndarray  # [N] f64
    se_top2: np.ndarray  # [N] f64
    se_avoid4: np.ndarray  # [N] f64
    z_total: np.ndarray  # [N] f64 (may contain +/-inf for unanimous nonzero rollouts)
    z_avoid4: np.ndarray  # [N] f64
    du_total_h1: np.ndarray  # [N] f64
    du_total_h2: np.ndarray  # [N] f64
    du_avoid4_h1: np.ndarray  # [N] f64
    du_avoid4_h2: np.ndarray  # [N] f64
    is_south: np.ndarray  # [N] bool
    is_s34_close: np.ndarray  # [N] bool
    is_threat: np.ndarray  # [N] bool
    is_decl: np.ndarray  # [N] bool
    is_discard: np.ndarray  # [N] bool
    kind_a: np.ndarray  # [N] i32
    kind_b: np.ndarray  # [N] i32
    round_idx: np.ndarray  # [N] i32
    legal_counts: np.ndarray  # [N] i32
    act_a: np.ndarray  # [N] i32
    act_b: np.ndarray  # [N] i32
    logit_recon_max_abs_err: float
    root_sampling: dict[str, Any]


@dataclass(frozen=True)
class GordanCertificate:
    """Result of HiGHS Gordan strict-separability LP (`X w > 0`) & Caratheodory dual vertex."""

    feasible: bool
    max_margin: float
    weights: np.ndarray
    dual_lambda: np.ndarray
    support_indices: np.ndarray
    residual_inf: float
    verified: bool
    primal_status: int
    dual_status: int
    n_zero_rows: int


def _bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    """Convert raw uint16 BF16 bit-patterns to exact float32."""
    return (np.asarray(u16, dtype=np.uint32) << np.uint32(16)).view(np.float32)


def _round_to_bf16_f32(arr: np.ndarray) -> np.ndarray:
    """Round float32 values to exact IEEE-754 BF16 round-to-nearest-even, returned as float32."""
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = (u32 + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    out_u32 = np.where(is_nan, (u32 & np.uint32(0xFFFF0000)) | np.uint32(0x00400000), rounded)
    return out_u32.view(np.float32)


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Convert float32 values to exact IEEE-754 BF16 uint16 bit-patterns."""
    bf_f32 = _round_to_bf16_f32(arr)
    return (bf_f32.view(np.uint32) >> np.uint32(16)).astype(np.uint16)


def _finite_float(val: float, *, cap: float = _Z_JSON_CAP) -> float:
    """Coerce a float to a strictly finite RFC-8259 JSON-safe value."""
    f = float(val)
    if math.isnan(f):
        return 0.0
    if math.isinf(f):
        return float(cap) if f > 0.0 else float(-cap)
    return f


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert numpy scalars/arrays and non-finite floats for strict JSON output."""
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return _finite_float(float(obj))
    return obj


def _round_label(r_idx: int) -> str:
    if r_idx < 0:
        return "UNK"
    return _ROUND_LABELS[min(int(r_idx), len(_ROUND_LABELS) - 1)]


def _round_hist_dict(rounds: np.ndarray) -> dict[str, int]:
    hist = dict.fromkeys(_ROUND_LABELS, 0)
    valid = rounds[rounds >= 0]
    for r in valid.tolist():
        hist[_ROUND_LABELS[min(int(r), len(_ROUND_LABELS) - 1)]] += 1
    return hist


def summarize_paired_rollouts(
    du_rk: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Summarize `[N, K]` paired return contrasts into `(mean, se, z_stat, half1, half2)`."""
    arr = np.asarray(du_rk, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D [N, K] array, got shape {arr.shape}")
    n_rows, k_cnt = arr.shape
    mean = np.mean(arr, axis=1) if k_cnt > 0 else np.zeros((n_rows,), dtype=np.float64)
    if k_cnt >= 2:
        std = np.std(arr, axis=1, ddof=1)
        se = std / math.sqrt(float(k_cnt))
        z = np.zeros((n_rows,), dtype=np.float64)
        has_se = se > 1.0e-12
        z[has_se] = mean[has_se] / se[has_se]
        unanimous_nz = (~has_se) & (np.abs(mean) > 1.0e-12)
        z[unanimous_nz] = np.where(mean[unanimous_nz] > 0.0, np.inf, -np.inf)
        mid = k_cnt // 2
        h1 = np.mean(arr[:, :mid], axis=1)
        h2 = np.mean(arr[:, mid:], axis=1)
    else:
        se = np.zeros((n_rows,), dtype=np.float64)
        z = np.zeros((n_rows,), dtype=np.float64)
        h1 = mean.copy()
        h2 = mean.copy()
    return mean, se, z, h1, h2


def _safe_pearson_corr(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Return `(pearson_r, t_stat)` in FP64, safely handling degenerate/constant inputs."""
    xf = np.asarray(x, dtype=np.float64).reshape(-1)
    yf = np.asarray(y, dtype=np.float64).reshape(-1)
    n = int(xf.size)
    if n < 2 or yf.size != n:
        return 0.0, 0.0
    xc = xf - float(np.mean(xf))
    yc = yf - float(np.mean(yf))
    den = math.sqrt(float(np.dot(xc, xc)) * float(np.dot(yc, yc)))
    if den <= 1.0e-30:
        return 0.0, 0.0
    r = float(np.clip(float(np.dot(xc, yc)) / den, -1.0, 1.0))
    if n <= 2:
        return r, 0.0
    denom_t = max(1.0 - r * r, 1.0e-15)
    t_stat = r * math.sqrt(float(n - 2) / denom_t)
    return r, float(t_stat)


def _average_ranks(x: np.ndarray) -> np.ndarray:
    """Compute average fractional ranks (1..N) with tie averaging in pure NumPy."""
    xf = np.asarray(x, dtype=np.float64).reshape(-1)
    n = int(xf.size)
    if n == 0:
        return np.zeros((0,), dtype=np.float64)
    order = np.argsort(xf, kind="mergesort")
    sorted_x = xf[order]
    ranks = np.empty((n,), dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        avg_rank = 0.5 * float(i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def _safe_spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    xf = np.asarray(x, dtype=np.float64).reshape(-1)
    yf = np.asarray(y, dtype=np.float64).reshape(-1)
    if xf.size < 2 or yf.size != xf.size:
        return 0.0
    r, _ = _safe_pearson_corr(_average_ranks(xf), _average_ranks(yf))
    return r


def _solve_ridge_system(
    x_mat: np.ndarray,
    y_vec: np.ndarray,
    weights: np.ndarray,
    lam: float,
) -> np.ndarray:
    """Solve `(X^T diag(w) X + lam * I) v = X^T (w * y)` in FP64."""
    d = int(x_mat.shape[1])
    wx = x_mat * weights[:, None]
    gram = x_mat.T @ wx
    gram[np.diag_indices(d)] += float(lam)
    rhs = x_mat.T @ (weights * y_vec)
    return np.asarray(np.linalg.solve(gram, rhs), dtype=np.float64)


def fit_ridge_cv(
    x_mat: np.ndarray,
    y_vec: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    lambdas: Sequence[float] = RIDGE_LAMBDAS,
    k_folds: int = 5,
    seed: int = 0,
) -> dict[str, Any]:
    """Fit L2-regularized Ridge direction via deterministic K-fold CV on Discovery split."""
    x_f64 = np.asarray(x_mat, dtype=np.float64)
    y_f64 = np.asarray(y_vec, dtype=np.float64).reshape(-1)
    if x_f64.ndim != 2 or x_f64.shape[0] != y_f64.shape[0]:
        raise ValueError(f"Mismatched X {x_f64.shape} and y {y_f64.shape}")
    n_rows, d = x_f64.shape
    lam_grid = [float(lv) for lv in lambdas]
    if not lam_grid:
        raise ValueError("lambdas must be non-empty")

    if weights is None:
        w_f64 = np.ones((n_rows,), dtype=np.float64)
    else:
        w_f64 = np.maximum(np.asarray(weights, dtype=np.float64).reshape(n_rows), 0.0)
        w_mean = float(np.mean(w_f64)) if n_rows > 0 else 0.0
        if w_mean > 0.0:
            w_f64 = w_f64 / w_mean

    if n_rows == 0 or float(np.sum(w_f64)) <= 0.0:
        return {
            "v": np.zeros((d,), dtype=np.float64),
            "best_lambda": float(lam_grid[len(lam_grid) // 2]),
            "n_train": 0,
            "k_folds_used": 0,
            "cv_status": "empty_subset",
            "cv_curve": [],
        }

    if n_rows == 1:
        lam_one = float(lam_grid[len(lam_grid) // 2])
        v_one = _solve_ridge_system(x_f64, y_f64, w_f64, lam_one)
        return {
            "v": v_one,
            "best_lambda": lam_one,
            "n_train": 1,
            "k_folds_used": 0,
            "cv_status": "single_sample",
            "cv_curve": [],
        }

    eff_folds = min(max(2, int(k_folds)), n_rows)
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    perm = rng.permutation(n_rows)
    fold_ids = np.empty((n_rows,), dtype=np.int32)
    fold_ids[perm] = np.arange(n_rows, dtype=np.int32) % eff_folds

    # Precompute full weighted Gram + RHS and per-fold slices so each (fold, lam) is O(d^3).
    wx_all = x_f64 * w_f64[:, None]
    gram_all = x_f64.T @ wx_all
    rhs_all = x_f64.T @ (w_f64 * y_f64)
    fold_grams: list[np.ndarray] = []
    fold_rhs: list[np.ndarray] = []
    fold_val_idx: list[np.ndarray] = []
    for f_idx in range(eff_folds):
        v_idx = np.flatnonzero(fold_ids == f_idx)
        fold_val_idx.append(v_idx)
        xv = x_f64[v_idx]
        wv = w_f64[v_idx]
        fold_grams.append(xv.T @ (xv * wv[:, None]))
        fold_rhs.append(xv.T @ (wv * y_f64[v_idx]))

    # Eigendecompose each fold's symmetric Gram matrix once so all lambdas evaluate in O(d^2).
    lam_arr = np.asarray(lam_grid, dtype=np.float64)
    n_lams = int(lam_arr.size)
    oof_preds = np.empty((n_lams, n_rows), dtype=np.float64)
    for f_idx in range(eff_folds):
        g_tr = gram_all - fold_grams[f_idx]
        g_tr = 0.5 * (g_tr + g_tr.T)
        eigvals, eigvecs = np.linalg.eigh(g_tr)
        eigvals = np.maximum(eigvals, 0.0)
        q_rhs = eigvecs.T @ (rhs_all - fold_rhs[f_idx])
        v_idx = fold_val_idx[f_idx]
        xv_q = x_f64[v_idx] @ eigvecs  # [n_val, d]
        inv_e = q_rhs[None, :] / (eigvals[None, :] + lam_arr[:, None])  # [L, d]
        oof_preds[:, v_idx] = inv_e @ xv_q.T

    cv_curve: list[dict[str, float]] = []
    best_lam = lam_grid[0]
    best_mse = float("inf")
    w_sum = max(float(np.sum(w_f64)), 1.0e-30)

    for l_idx, lam in enumerate(lam_grid):
        oof_pred = oof_preds[l_idx]
        diff = oof_pred - y_f64
        mse = float(np.sum(w_f64 * diff * diff) / w_sum)
        r_oof, _ = _safe_pearson_corr(oof_pred, y_f64)
        q75 = float(np.quantile(oof_pred, 0.75))
        top_mask = oof_pred >= q75
        top_gain = float(np.mean(y_f64[top_mask])) if np.any(top_mask) else 0.0
        cv_curve.append(
            {
                "lambda": float(lam),
                "cv_mse": mse,
                "oof_corr": float(r_oof),
                "oof_top_q_gain": top_gain,
            }
        )
        # Prefer stronger shrinkage on numerical tie.
        if mse < best_mse - 1.0e-12 or (abs(mse - best_mse) <= 1.0e-12 and lam > best_lam):
            best_mse = mse
            best_lam = lam

    v_full = _solve_ridge_system(x_f64, y_f64, w_f64, best_lam)
    return {
        "v": v_full,
        "best_lambda": float(best_lam),
        "n_train": int(n_rows),
        "k_folds_used": int(eff_folds),
        "cv_status": "ok",
        "cv_curve": cv_curve,
    }


def construct_candidate_directions(v: np.ndarray, w0: np.ndarray) -> dict[str, Any]:
    """Build scale-matched `d`, exact `d_perp`, and norm-matched `d_perp_matched` from `v`."""
    v_f64 = np.asarray(v, dtype=np.float64).reshape(-1)
    w0_f64 = np.asarray(w0, dtype=np.float64).reshape(-1)
    if v_f64.shape != w0_f64.shape:
        raise ValueError(f"Direction shape {v_f64.shape} != w0 shape {w0_f64.shape}")
    d = int(v_f64.shape[0])
    w0_norm = float(np.linalg.norm(w0_f64))
    target_norm = w0_norm if w0_norm > 1.0e-15 else 1.0
    v_norm = float(np.linalg.norm(v_f64))

    if v_norm > 1.0e-15:
        d_raw = v_f64 * (target_norm / v_norm)
    else:
        d_raw = np.zeros((d,), dtype=np.float64)

    if w0_norm > 1.0e-15:
        proj_coeff = float(np.dot(d_raw, w0_f64)) / (w0_norm * w0_norm)
        d_perp = d_raw - proj_coeff * w0_f64
        cos_w0 = float(np.dot(d_raw, w0_f64)) / max(float(np.linalg.norm(d_raw)) * w0_norm, 1.0e-30)
    else:
        d_perp = d_raw.copy()
        cos_w0 = 0.0

    d_perp_norm = float(np.linalg.norm(d_perp))
    if d_perp_norm > 1.0e-15:
        d_perp_matched = d_perp * (target_norm / d_perp_norm)
        orth_res = (
            abs(float(np.dot(d_perp, w0_f64))) / max(d_perp_norm * w0_norm, 1.0e-30)
            if w0_norm > 1.0e-15
            else 0.0
        )
    else:
        d_perp_matched = np.zeros((d,), dtype=np.float64)
        orth_res = 0.0

    return {
        "d_raw": d_raw,
        "d_perp": d_perp,
        "d_perp_matched": d_perp_matched,
        "raw_v_norm": v_norm,
        "w0_norm": w0_norm,
        "d_raw_norm": float(np.linalg.norm(d_raw)),
        "d_perp_norm": d_perp_norm,
        "d_perp_matched_norm": float(np.linalg.norm(d_perp_matched)),
        "cos_with_w0": float(np.clip(cos_w0, -1.0, 1.0)),
        "orth_residual": float(orth_res),
    }


def grade_direction_on_split(
    u: np.ndarray,
    x_mat: np.ndarray,
    y_vec: np.ndarray,
    w0: np.ndarray,
    *,
    z_stat: np.ndarray | None = None,
    z_thresh: float = 1.5,
    w0_dot_x: np.ndarray | None = None,
) -> dict[str, Any]:
    """Grade candidate direction `u` on held-out Confirmation paired utility contrasts `y = Y_b - Y_a`."""
    u_f64 = np.asarray(u, dtype=np.float64).reshape(-1)
    x_f64 = np.asarray(x_mat, dtype=np.float64)
    y_f64 = np.asarray(y_vec, dtype=np.float64).reshape(-1)
    w0_f64 = np.asarray(w0, dtype=np.float64).reshape(-1)
    n_pairs = int(y_f64.size)
    u_norm = float(np.linalg.norm(u_f64))
    w0_norm = float(np.linalg.norm(w0_f64))
    cos_w0 = (
        float(np.dot(u_f64, w0_f64) / max(u_norm * w0_norm, 1.0e-30))
        if (u_norm > 1.0e-15 and w0_norm > 1.0e-15)
        else 0.0
    )

    if n_pairs < 2 or u_norm <= 1.0e-15:
        return {
            "status": "degenerate_or_empty",
            "n_pairs": n_pairs,
            "norm_l2": u_norm,
            "cos_with_w0": float(np.clip(cos_w0, -1.0, 1.0)),
            "corr_pearson": 0.0,
            "corr_t_stat": 0.0,
            "corr_spearman": 0.0,
            "top_quartile_flip_gain": 0.0,
            "top_quartile_flip_se": 0.0,
            "top_quartile_flip_z": 0.0,
            "top_quartile_n": 0,
            "top_quartile_total_gain_per_root": 0.0,
            "top_quartile_pos_flip_gain": 0.0,
            "top_quartile_pos_n": 0,
            "earliest_quartile_bp_flip_gain": 0.0,
            "earliest_quartile_bp_se": 0.0,
            "earliest_quartile_bp_t_q25": 0.0,
            "earliest_quartile_bp_n": 0,
            "oracle_line_search_best_t": 0.0,
            "oracle_line_search_n_flips": 0,
            "oracle_line_search_gain_per_root": 0.0,
            "oracle_line_search_gain_per_flip": 0.0,
            "sign_acc_nonzero": 0.0,
            "n_nonzero_y": 0,
            "sign_acc_confirmed": 0.0,
            "n_confirmed": 0,
            "utility_weighted_sign_acc": 0.0,
        }

    scores = x_f64 @ u_f64
    r_p, t_p = _safe_pearson_corr(scores, y_f64)
    r_s = _safe_spearman_corr(scores, y_f64)

    # Top quartile ranked by directional score u^T x_i (parameter-free out-of-sample metric).
    q75 = float(np.quantile(scores, 0.75))
    top_idx = np.flatnonzero(scores >= q75)
    if top_idx.size > max(1, (n_pairs + 3) // 4):
        # Break ties deterministically via argsort so exactly ceil(N/4) pairs are taken.
        k_top = max(1, (n_pairs + 3) // 4)
        top_idx = np.argsort(-scores, kind="mergesort")[:k_top]
    y_top = y_f64[top_idx]
    top_n = int(y_top.size)
    top_mean = float(np.mean(y_top)) if top_n > 0 else 0.0
    top_se = float(np.std(y_top, ddof=1) / math.sqrt(float(top_n))) if top_n >= 2 else 0.0
    top_z = (top_mean / top_se) if top_se > 1.0e-12 else 0.0
    top_total_per_root = float(np.sum(y_top) / float(n_pairs))

    # Top quartile restricted strictly to positive scores (u^T x_i > 0, actual candidate flips).
    pos_idx = np.flatnonzero(scores > 0.0)
    if pos_idx.size > 0:
        pos_scores = scores[pos_idx]
        k_pos = max(1, (int(pos_idx.size) + 3) // 4)
        pos_top = pos_idx[np.argsort(-pos_scores, kind="mergesort")[:k_pos]]
        top_pos_gain = float(np.mean(y_f64[pos_top]))
        top_pos_n = int(pos_top.size)
    else:
        top_pos_gain = 0.0
        top_pos_n = 0

    # Exact greedy breakpoint geometry t_i = max(-w_0^T x_i, 0) / (u^T x_i) for u^T x_i > 0.
    w0_dx = (
        np.asarray(w0_dot_x, dtype=np.float64).reshape(n_pairs)
        if w0_dot_x is not None
        else (x_f64 @ w0_f64)
    )
    inc_margin = np.maximum(-w0_dx, 0.0)
    if pos_idx.size > 0:
        bp_t = inc_margin[pos_idx] / scores[pos_idx]
        bp_order = np.argsort(bp_t, kind="mergesort")
        ordered_pos = pos_idx[bp_order]
        ordered_t = bp_t[bp_order]
        k_bp = max(1, (int(ordered_pos.size) + 3) // 4)
        y_bp = y_f64[ordered_pos[:k_bp]]
        bp_gain = float(np.mean(y_bp))
        bp_se = float(np.std(y_bp, ddof=1) / math.sqrt(float(k_bp))) if k_bp >= 2 else 0.0
        bp_tq25 = float(ordered_t[k_bp - 1])

        # Exact 1D prefix-sum line search over t > 0 (oracle-t ceiling diagnostic).
        cum_y = np.cumsum(y_f64[ordered_pos])
        min_flips = min(int(ordered_pos.size), max(10, int(0.02 * n_pairs)))
        best_pos_rel = int(np.argmax(cum_y[min_flips - 1 :])) + (min_flips - 1)
        best_cum = float(cum_y[best_pos_rel])
        if best_cum > 0.0:
            best_t = float(ordered_t[best_pos_rel])
            best_n_flips = int(best_pos_rel + 1)
            best_gain_per_root = best_cum / float(n_pairs)
            best_gain_per_flip = best_cum / float(best_n_flips)
        else:
            best_t = 0.0
            best_n_flips = 0
            best_gain_per_root = 0.0
            best_gain_per_flip = 0.0
    else:
        bp_gain, bp_se, bp_tq25, k_bp = 0.0, 0.0, 0.0, 0
        best_t, best_n_flips, best_gain_per_root, best_gain_per_flip = 0.0, 0, 0.0, 0.0

    # Exact sign accuracy & utility-weighted sign accuracy on nonzero and confirmed pairs.
    nz_mask = np.abs(y_f64) > 1.0e-12
    n_nz = int(np.sum(nz_mask))
    if n_nz > 0:
        sign_match_nz = (scores[nz_mask] > 0.0) == (y_f64[nz_mask] > 0.0)
        sign_acc_nz = float(np.mean(sign_match_nz))
        abs_y_nz = np.abs(y_f64[nz_mask])
        uw_sign_acc = float(
            np.sum(abs_y_nz * sign_match_nz.astype(np.float64))
            / max(float(np.sum(abs_y_nz)), 1e-30)
        )
    else:
        sign_acc_nz = 0.0
        uw_sign_acc = 0.0

    if z_stat is not None:
        z_arr = np.asarray(z_stat, dtype=np.float64).reshape(n_pairs)
        conf_mask = nz_mask & (np.abs(z_arr) >= float(z_thresh))
    else:
        conf_mask = nz_mask
    n_conf = int(np.sum(conf_mask))
    sign_acc_conf = (
        float(np.mean((scores[conf_mask] > 0.0) == (y_f64[conf_mask] > 0.0))) if n_conf > 0 else 0.0
    )

    return {
        "status": "ok",
        "n_pairs": n_pairs,
        "norm_l2": u_norm,
        "cos_with_w0": float(np.clip(cos_w0, -1.0, 1.0)),
        "corr_pearson": float(r_p),
        "corr_t_stat": float(t_p),
        "corr_spearman": float(r_s),
        "top_quartile_flip_gain": top_mean,
        "top_quartile_flip_se": top_se,
        "top_quartile_flip_z": float(top_z),
        "top_quartile_n": top_n,
        "top_quartile_total_gain_per_root": top_total_per_root,
        "top_quartile_pos_flip_gain": top_pos_gain,
        "top_quartile_pos_n": top_pos_n,
        "earliest_quartile_bp_flip_gain": bp_gain,
        "earliest_quartile_bp_se": bp_se,
        "earliest_quartile_bp_t_q25": bp_tq25,
        "earliest_quartile_bp_n": int(k_bp),
        "oracle_line_search_best_t": best_t,
        "oracle_line_search_n_flips": best_n_flips,
        "oracle_line_search_gain_per_root": best_gain_per_root,
        "oracle_line_search_gain_per_flip": best_gain_per_flip,
        "sign_acc_nonzero": sign_acc_nz,
        "n_nonzero_y": n_nz,
        "sign_acc_confirmed": sign_acc_conf,
        "n_confirmed": n_conf,
        "utility_weighted_sign_acc": uw_sign_acc,
    }


def fit_and_grade_all_directions(
    disc: SplitDataset,
    conf: SplitDataset,
    w0: np.ndarray,
    *,
    lambdas: Sequence[float] = RIDGE_LAMBDAS,
    k_folds: int = 5,
    z_thresh: float = 1.5,
    cv_seed: int = 0,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Fit all 4 Discovery Ridge directions (+ s34_close check) and grade on disjoint Confirmation."""
    w0_f64 = np.asarray(w0, dtype=np.float64).reshape(-1)
    d = int(w0_f64.shape[0])
    n_disc = int(disc.x.shape[0])
    n_conf = int(conf.x.shape[0])

    specs: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = [
        (
            "overall",
            np.ones((n_disc,), dtype=np.bool_),
            disc.du_total,
            np.ones((n_conf,), dtype=np.bool_),
            conf.du_total,
            conf.z_total,
        ),
        (
            "avoid4",
            np.ones((n_disc,), dtype=np.bool_),
            disc.du_avoid4,
            np.ones((n_conf,), dtype=np.bool_),
            conf.du_avoid4,
            conf.z_avoid4,
        ),
        (
            "threatened_offense",
            disc.is_threat & disc.is_discard,
            disc.du_total,
            conf.is_threat & conf.is_discard,
            conf.du_total,
            conf.z_total,
        ),
        (
            "declarations",
            disc.is_decl,
            disc.du_total,
            conf.is_decl,
            conf.du_total,
            conf.z_total,
        ),
    ]

    dirs_raw = np.zeros((len(DIRECTION_NAMES), d), dtype=np.float32)
    dirs_perp = np.zeros((len(DIRECTION_NAMES), d), dtype=np.float32)
    dirs_perp_matched = np.zeros((len(DIRECTION_NAMES), d), dtype=np.float32)
    best_lambdas = np.zeros((len(DIRECTION_NAMES),), dtype=np.float64)
    cos_with_w0_arr = np.zeros((len(DIRECTION_NAMES),), dtype=np.float64)

    report: dict[str, Any] = {}
    for idx, (
        name,
        disc_mask,
        disc_y,
        conf_stratum_mask,
        conf_target_y,
        conf_target_z,
    ) in enumerate(specs):
        fit = fit_ridge_cv(
            disc.x[disc_mask],
            disc_y[disc_mask],
            lambdas=lambdas,
            k_folds=k_folds,
            seed=cv_seed + 97 * idx,
        )
        vecs = construct_candidate_directions(fit["v"], w0_f64)
        dirs_raw[idx] = vecs["d_raw"].astype(np.float32)
        dirs_perp[idx] = vecs["d_perp"].astype(np.float32)
        dirs_perp_matched[idx] = vecs["d_perp_matched"].astype(np.float32)
        best_lambdas[idx] = float(fit["best_lambda"])
        cos_with_w0_arr[idx] = float(vecs["cos_with_w0"])

        entry: dict[str, Any] = {
            "n_disc_train": int(fit["n_train"]),
            "k_folds_used": int(fit["k_folds_used"]),
            "cv_status": str(fit["cv_status"]),
            "best_lambda": float(fit["best_lambda"]),
            "cv_curve": fit["cv_curve"],
            "geometry": {
                "raw_v_norm": float(vecs["raw_v_norm"]),
                "w0_norm": float(vecs["w0_norm"]),
                "d_raw_norm": float(vecs["d_raw_norm"]),
                "d_perp_norm": float(vecs["d_perp_norm"]),
                "d_perp_matched_norm": float(vecs["d_perp_matched_norm"]),
                "cos_with_w0": float(vecs["cos_with_w0"]),
                "orth_residual": float(vecs["orth_residual"]),
            },
            "confirm_overall_du_total": {
                "raw": grade_direction_on_split(
                    vecs["d_raw"],
                    conf.x,
                    conf.du_total,
                    w0_f64,
                    z_stat=conf.z_total,
                    z_thresh=z_thresh,
                    w0_dot_x=conf.w0_dot_x,
                ),
                "perp": grade_direction_on_split(
                    vecs["d_perp"],
                    conf.x,
                    conf.du_total,
                    w0_f64,
                    z_stat=conf.z_total,
                    z_thresh=z_thresh,
                    w0_dot_x=conf.w0_dot_x,
                ),
            },
            "confirm_target_stratum": {
                "raw": grade_direction_on_split(
                    vecs["d_raw"],
                    conf.x[conf_stratum_mask],
                    conf_target_y[conf_stratum_mask],
                    w0_f64,
                    z_stat=conf_target_z[conf_stratum_mask],
                    z_thresh=z_thresh,
                    w0_dot_x=conf.w0_dot_x[conf_stratum_mask],
                ),
                "perp": grade_direction_on_split(
                    vecs["d_perp"],
                    conf.x[conf_stratum_mask],
                    conf_target_y[conf_stratum_mask],
                    w0_f64,
                    z_stat=conf_target_z[conf_stratum_mask],
                    z_thresh=z_thresh,
                    w0_dot_x=conf.w0_dot_x[conf_stratum_mask],
                ),
            },
        }
        report[name] = entry

    # Companion `s34_close` weighted check for Avoid4 (4x on s34_close, 2x on south, 1x on east).
    s34_w = np.where(disc.is_s34_close, 4.0, np.where(disc.is_south, 2.0, 1.0)).astype(np.float64)
    fit_s34 = fit_ridge_cv(
        disc.x,
        disc.du_avoid4,
        weights=s34_w,
        lambdas=lambdas,
        k_folds=k_folds,
        seed=cv_seed + 997,
    )
    vecs_s34 = construct_candidate_directions(fit_s34["v"], w0_f64)
    a4_raw_f64 = dirs_raw[1].astype(np.float64)
    cos_unw_vs_s34 = float(
        np.dot(a4_raw_f64, vecs_s34["d_raw"])
        / max(float(np.linalg.norm(a4_raw_f64)) * float(np.linalg.norm(vecs_s34["d_raw"])), 1.0e-30)
    )
    report["avoid4"]["s34_weighted_check"] = {
        "weights_scheme": "s34_close=4.0, south=2.0, east=1.0",
        "n_disc_s34_close": int(np.sum(disc.is_s34_close)),
        "n_conf_s34_close": int(np.sum(conf.is_s34_close)),
        "best_lambda": float(fit_s34["best_lambda"]),
        "cos_with_unweighted_avoid4": float(np.clip(cos_unw_vs_s34, -1.0, 1.0)),
        "cos_with_w0": float(vecs_s34["cos_with_w0"]),
        "confirm_all_du_avoid4": {
            "raw": grade_direction_on_split(
                vecs_s34["d_raw"],
                conf.x,
                conf.du_avoid4,
                w0_f64,
                z_stat=conf.z_avoid4,
                z_thresh=z_thresh,
                w0_dot_x=conf.w0_dot_x,
            ),
            "perp": grade_direction_on_split(
                vecs_s34["d_perp"],
                conf.x,
                conf.du_avoid4,
                w0_f64,
                z_stat=conf.z_avoid4,
                z_thresh=z_thresh,
                w0_dot_x=conf.w0_dot_x,
            ),
        },
        "confirm_s34_close_du_avoid4": {
            "raw": grade_direction_on_split(
                vecs_s34["d_raw"],
                conf.x[conf.is_s34_close],
                conf.du_avoid4[conf.is_s34_close],
                w0_f64,
                z_stat=conf.z_avoid4[conf.is_s34_close],
                z_thresh=z_thresh,
                w0_dot_x=conf.w0_dot_x[conf.is_s34_close],
            ),
            "perp": grade_direction_on_split(
                vecs_s34["d_perp"],
                conf.x[conf.is_s34_close],
                conf.du_avoid4[conf.is_s34_close],
                w0_f64,
                z_stat=conf.z_avoid4[conf.is_s34_close],
                z_thresh=z_thresh,
                w0_dot_x=conf.w0_dot_x[conf.is_s34_close],
            ),
        },
    }

    npz_payload: dict[str, np.ndarray] = {
        "direction_names": np.asarray(DIRECTION_NAMES),
        "directions_raw": dirs_raw,
        "directions_perp": dirs_perp,
        "directions_perp_matched": dirs_perp_matched,
        "directions_raw_bf16_f32": _round_to_bf16_f32(dirs_raw),
        "directions_perp_bf16_f32": _round_to_bf16_f32(dirs_perp),
        "directions_perp_matched_bf16_f32": _round_to_bf16_f32(dirs_perp_matched),
        "directions_raw_bf16_u16": _f32_to_bf16_u16(dirs_raw),
        "directions_perp_bf16_u16": _f32_to_bf16_u16(dirs_perp),
        "directions_perp_matched_bf16_u16": _f32_to_bf16_u16(dirs_perp_matched),
        "best_lambdas": best_lambdas,
        "cos_with_w0": cos_with_w0_arr,
        "avoid4_s34_weighted_raw": vecs_s34["d_raw"].astype(np.float32),
        "avoid4_s34_weighted_perp": vecs_s34["d_perp"].astype(np.float32),
    }
    return report, npz_payload


def save_directions_npz(
    path: str | Path,
    npz_payload: Mapping[str, np.ndarray],
    w0: np.ndarray,
    b_out: float | np.ndarray,
    *,
    logit_softcap: float = 18.0,
) -> Path:
    """Write Phase B2-consumable `.npz` bundle containing `[4, W]` directions, `w0 [W]`, `b_out [1]`."""
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    w0_f32 = np.asarray(w0, dtype=np.float32).reshape(-1)
    b_out_f32 = np.asarray(b_out, dtype=np.float32).reshape(-1)[:1]
    if b_out_f32.size == 0:
        b_out_f32 = np.zeros((1,), dtype=np.float32)
    full: dict[str, np.ndarray] = dict(npz_payload)
    if "directions" not in full and "directions_perp_matched" in full:
        full["directions"] = np.asarray(full["directions_perp_matched"], dtype=np.float32)
    full["w0"] = w0_f32
    full["w0_bf16_f32"] = _round_to_bf16_f32(w0_f32)
    full["w0_bf16_u16"] = _f32_to_bf16_u16(w0_f32)
    full["b_out"] = b_out_f32
    full["logit_softcap"] = np.asarray([float(logit_softcap)], dtype=np.float32)
    np.savez(out_p, **full)
    return out_p


def verify_caratheodory_certificate(
    x_mat: np.ndarray,
    lam: np.ndarray,
    *,
    tol: float = 1e-10,
) -> tuple[bool, dict[str, float | int]]:
    """Independently verify `lam >= 0`, `sum(lam) == 1`, `||X^T lam||_inf < tol`, `nnz <= d+1`."""
    x_f64 = np.asarray(x_mat, dtype=np.float64)
    lam_f64 = np.asarray(lam, dtype=np.float64)
    n_rows, d = x_f64.shape
    if lam_f64.shape != (n_rows,):
        raise ValueError(f"Expected lam shape {(n_rows,)}, got {lam_f64.shape}")
    min_lam = float(np.min(lam_f64))
    sum_lam = float(np.sum(lam_f64))
    residual_inf = float(np.max(np.abs(x_f64.T @ lam_f64)))
    nnz = int(np.count_nonzero(lam_f64 > 0.0))
    ok = (
        (min_lam >= -tol)
        and (abs(sum_lam - 1.0) < tol)
        and (residual_inf < tol)
        and (1 <= nnz <= d + 1)
    )
    return ok, {
        "min_lam": min_lam,
        "sum_lam": sum_lam,
        "residual_inf": residual_inf,
        "nnz": nnz,
        "max_witnesses": d + 1,
    }


def solve_gordan_caratheodory(
    x_mat: np.ndarray,
    *,
    tol: float = 1e-10,
) -> GordanCertificate:
    """Solve Gordan strict separability (`highs` primal) + Caratheodory `<= d+1` witness (`highs-ds`)."""
    x_f64 = np.asarray(x_mat, dtype=np.float64)
    if x_f64.ndim != 2 or not np.all(np.isfinite(x_f64)):
        raise ValueError(f"X must be a finite 2D array, got shape {x_f64.shape}")
    n_rows, d = x_f64.shape
    if n_rows == 0 or d == 0:
        raise ValueError(f"X must be non-empty, got shape {x_f64.shape}")

    row_inf = np.max(np.abs(x_f64), axis=1)
    zero_rows = np.flatnonzero(row_inf <= 1.0e-15)
    n_zero_rows = int(zero_rows.size)
    if n_zero_rows > 0:
        lam = np.zeros((n_rows,), dtype=np.float64)
        idx0 = int(zero_rows[0])
        lam[idx0] = 1.0
        ok0, stats0 = verify_caratheodory_certificate(x_f64, lam, tol=tol)
        return GordanCertificate(
            feasible=False,
            max_margin=0.0,
            weights=np.zeros((d,), dtype=np.float64),
            dual_lambda=lam,
            support_indices=np.asarray([idx0], dtype=np.int64),
            residual_inf=float(stats0["residual_inf"]),
            verified=ok0,
            primal_status=0,
            dual_status=0,
            n_zero_rows=n_zero_rows,
        )

    c = np.zeros((d + 1,), dtype=np.float64)
    c[-1] = -1.0
    a_ub = np.empty((n_rows, d + 1), dtype=np.float64)
    a_ub[:, :d] = -x_f64
    a_ub[:, d] = 1.0
    b_ub = np.zeros((n_rows,), dtype=np.float64)
    bounds: list[tuple[float | None, float | None]] = [(-1.0, 1.0)] * d + [(None, 1.0)]

    res = linprog(c, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if res.status != 0 or res.x is None:
        raise RuntimeError(f"HiGHS primal LP failed: status={res.status}, message={res.message}")

    w = np.asarray(res.x[:d], dtype=np.float64)
    margin = float(res.x[d])
    if margin > tol and float(np.min(x_f64 @ w)) > 0.0:
        return GordanCertificate(
            feasible=True,
            max_margin=margin,
            weights=w,
            dual_lambda=np.zeros((n_rows,), dtype=np.float64),
            support_indices=np.zeros((0,), dtype=np.int64),
            residual_inf=0.0,
            verified=True,
            primal_status=int(res.status),
            dual_status=0,
            n_zero_rows=0,
        )

    # Fast path: reuse basic dual marginals from primal HiGHS if already a verified <= d+1 vertex.
    if res.ineqlin is not None and res.ineqlin.marginals is not None:
        raw_p = -np.asarray(res.ineqlin.marginals, dtype=np.float64)
        raw_p = np.where(raw_p > 1.0e-12, raw_p, 0.0)
        s_p = float(np.sum(raw_p))
        if s_p > 0.0:
            lam_p = raw_p / s_p
            ok_p, stats_p = verify_caratheodory_certificate(x_f64, lam_p, tol=tol)
            if ok_p:
                return GordanCertificate(
                    feasible=False,
                    max_margin=0.0,
                    weights=np.zeros((d,), dtype=np.float64),
                    dual_lambda=lam_p,
                    support_indices=np.flatnonzero(lam_p > 0.0).astype(np.int64),
                    residual_inf=float(stats_p["residual_inf"]),
                    verified=True,
                    primal_status=int(res.status),
                    dual_status=int(res.status),
                    n_zero_rows=0,
                )

    # Extract Caratheodory basic vertex via dual simplex (`highs-ds`) on [X^T; 1^T] lam = [0; 1].
    a_eq = np.vstack([x_f64.T, np.ones((1, n_rows), dtype=np.float64)])
    b_eq = np.zeros((d + 1,), dtype=np.float64)
    b_eq[d] = 1.0
    res_dual = linprog(
        np.zeros((n_rows,), dtype=np.float64),
        A_eq=a_eq,
        b_eq=b_eq,
        bounds=(0.0, None),
        method="highs-ds",
    )
    if res_dual.status == 0 and res_dual.x is not None:
        raw_lam = np.where(res_dual.x > 1.0e-12, res_dual.x, 0.0)
        lam_sum = float(np.sum(raw_lam))
        if lam_sum > 0.0:
            lam = raw_lam / lam_sum
            ok, stats = verify_caratheodory_certificate(x_f64, lam, tol=tol)
            if ok:
                supp = np.flatnonzero(lam > 0.0).astype(np.int64)
                return GordanCertificate(
                    feasible=False,
                    max_margin=0.0,
                    weights=np.zeros((d,), dtype=np.float64),
                    dual_lambda=lam,
                    support_indices=supp,
                    residual_inf=float(stats["residual_inf"]),
                    verified=True,
                    primal_status=int(res.status),
                    dual_status=int(res_dual.status),
                    n_zero_rows=0,
                )

    # Fallback: primal dual-simplex marginals (handles near-singular scaling if explicit eq failed).
    res_pds = linprog(c, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs-ds")
    if res_pds.status == 0 and res_pds.x is not None:
        w_ds = np.asarray(res_pds.x[:d], dtype=np.float64)
        min_dot = float(np.min(x_f64 @ w_ds))
        if min_dot > 0.0:
            return GordanCertificate(
                feasible=True,
                max_margin=float(res_pds.x[d]),
                weights=w_ds,
                dual_lambda=np.zeros((n_rows,), dtype=np.float64),
                support_indices=np.zeros((0,), dtype=np.int64),
                residual_inf=0.0,
                verified=True,
                primal_status=int(res_pds.status),
                dual_status=int(res_dual.status),
                n_zero_rows=0,
            )
        if res_pds.ineqlin is not None and res_pds.ineqlin.marginals is not None:
            raw_m = -np.asarray(res_pds.ineqlin.marginals, dtype=np.float64)
            raw_m = np.where(raw_m > 1.0e-12, raw_m, 0.0)
            s_m = float(np.sum(raw_m))
            if s_m > 0.0:
                lam_m = raw_m / s_m
                ok_m, stats_m = verify_caratheodory_certificate(x_f64, lam_m, tol=tol)
                if ok_m:
                    return GordanCertificate(
                        feasible=False,
                        max_margin=0.0,
                        weights=np.zeros((d,), dtype=np.float64),
                        dual_lambda=lam_m,
                        support_indices=np.flatnonzero(lam_m > 0.0).astype(np.int64),
                        residual_inf=float(stats_m["residual_inf"]),
                        verified=True,
                        primal_status=int(res.status),
                        dual_status=int(res_pds.status),
                        n_zero_rows=0,
                    )

    raise RuntimeError(
        f"HiGHS Gordan/Caratheodory failed to certify primal={res.status} "
        f"(margin={margin:.3e}), dual={res_dual.status} ({res_dual.message})"
    )


def solve_soft_margin_slack_lp(x_mat: np.ndarray) -> dict[str, Any]:
    """Solve L1-hinge soft-margin LP `min sum s_i` s.t. `z_hat_i^T w + s_i >= 1, s_i >= 0`."""
    x_f64 = np.asarray(x_mat, dtype=np.float64)
    n_rows, d = x_f64.shape
    if n_rows == 0 or d == 0:
        return {
            "status": 0,
            "slack_sum": 0.0,
            "slack_mean": 0.0,
            "slack_frac_violated": 0.0,
            "slack_frac_positive": 0.0,
            "w_norm_l2": 0.0,
        }

    norms = np.linalg.norm(x_f64, axis=1)
    nz = norms > 1.0e-12
    z_hat = np.zeros_like(x_f64)
    z_hat[nz] = x_f64[nz] / norms[nz, None]

    c = np.zeros((d + n_rows,), dtype=np.float64)
    c[d:] = 1.0
    a_ub = sparse.hstack(
        [
            sparse.csc_matrix(-z_hat),
            -sparse.eye(n_rows, format="csc", dtype=np.float64),
        ],
        format="csc",
    )
    b_ub = -np.ones((n_rows,), dtype=np.float64)
    bounds: list[tuple[float | None, float | None]] = [(None, None)] * d + [(0.0, None)] * n_rows

    res = linprog(c, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if res.status != 0 or res.x is None:
        raise RuntimeError(f"HiGHS soft-margin LP failed: status={res.status}, msg={res.message}")

    w_sol = np.asarray(res.x[:d], dtype=np.float64)
    s_sol = np.maximum(np.asarray(res.x[d:], dtype=np.float64), 0.0)
    margins = z_hat @ w_sol
    return {
        "status": int(res.status),
        "slack_sum": float(np.sum(s_sol)),
        "slack_mean": float(np.mean(s_sol)),
        "slack_frac_violated": float(np.mean(margins <= 1.0e-9)),
        "slack_frac_positive": float(np.mean(s_sol > 1.0e-7)),
        "w_norm_l2": float(np.linalg.norm(w_sol)),
    }


def filter_confirmed_mask(
    du_mean: np.ndarray,
    z_stat: np.ndarray,
    *,
    z_thresh: float = 1.5,
    du_other: np.ndarray | None = None,
) -> np.ndarray:
    """Filter pairs to independently confirmed nonzero outcomes (rejecting single-world |z|=1)."""
    du_f64 = np.asarray(du_mean, dtype=np.float64).reshape(-1)
    z_f64 = np.asarray(z_stat, dtype=np.float64).reshape(-1)
    nz = np.abs(du_f64) > 1.0e-12
    by_z = np.abs(z_f64) >= float(z_thresh)
    if du_other is not None:
        other_f64 = np.asarray(du_other, dtype=np.float64).reshape(-1)
        by_agree = (other_f64 * du_f64) > 0.0
        return nz & (by_z | by_agree)
    return nz & by_z


def _stratum_flags_for_root(ds: SplitDataset, root_idx: int) -> list[str]:
    flags: list[str] = ["south" if bool(ds.is_south[root_idx]) else "east"]
    if bool(ds.is_s34_close[root_idx]):
        flags.append("s34_close")
    if bool(ds.is_threat[root_idx]):
        flags.append("threat")
    if bool(ds.is_decl[root_idx]):
        flags.append("decl")
    if bool(ds.is_discard[root_idx]):
        flags.append("discard")
    return flags


def audit_gordan_by_stratum(
    conf: SplitDataset,
    *,
    z_thresh: float = 1.5,
    tol: float = 1e-10,
    top_k_witnesses: int = 10,
    du_other_total: np.ndarray | None = None,
    du_other_avoid4: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run Gordan/Caratheodory + soft-margin slack LP across overall/avoid4_south/threat/decl."""
    n_conf = int(conf.x.shape[0])
    strata_defs: list[
        tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]
    ] = [
        (
            "overall",
            np.ones((n_conf,), dtype=np.bool_),
            conf.du_total,
            conf.z_total,
            conf.du_total_h1,
            conf.du_total_h2,
            du_other_total,
        ),
        (
            "avoid4_south",
            conf.is_south,
            conf.du_avoid4,
            conf.z_avoid4,
            conf.du_avoid4_h1,
            conf.du_avoid4_h2,
            du_other_avoid4,
        ),
        (
            "threat",
            conf.is_threat,
            conf.du_total,
            conf.z_total,
            conf.du_total_h1,
            conf.du_total_h2,
            du_other_total,
        ),
        (
            "declarations",
            conf.is_decl,
            conf.du_total,
            conf.z_total,
            conf.du_total_h1,
            conf.du_total_h2,
            du_other_total,
        ),
    ]

    out: dict[str, Any] = {}
    d = int(conf.x.shape[1])
    for name, s_mask, du_vec, z_vec, h1_vec, h2_vec, other_vec in strata_defs:
        c_mask = s_mask & filter_confirmed_mask(
            du_vec, z_vec, z_thresh=z_thresh, du_other=other_vec
        )
        root_ids = np.flatnonzero(c_mask)
        n_comp = int(root_ids.size)
        if n_comp == 0:
            out[name] = {
                "status": "empty",
                "feasible": True,
                "max_margin": 0.0,
                "n_stratum_total": int(np.sum(s_mask)),
                "n_comparisons": 0,
                "n_reversals": 0,
                "n_preservations": 0,
                "halves_agree_frac": 0.0,
                "n_witnesses": 0,
                "max_caratheodory_witnesses": d + 1,
                "cert_residual_inf": 0.0,
                "cert_verified": True,
                "n_zero_feature_collisions": 0,
                "slack_frac_violated": 0.0,
                "slack_frac_positive": 0.0,
                "slack_sum": 0.0,
                "slack_mean": 0.0,
                "top_witnesses": [],
            }
            continue

        # Orient each confirmed comparison so Z_i w > 0 selects the confirmed better action:
        # du > 0 (challenger b beats incumbent a -> reversal): +x_i = h_b - h_a
        # du < 0 (incumbent a beats challenger b -> preservation): -x_i = h_a - h_b
        signs = np.where(du_vec[root_ids] > 0.0, 1.0, -1.0)
        z_mat = conf.x[root_ids] * signs[:, None]
        is_rev = du_vec[root_ids] > 0.0
        halves_agree = (h1_vec[root_ids] * h2_vec[root_ids]) > 0.0

        cert = solve_gordan_caratheodory(z_mat, tol=tol)
        slack = solve_soft_margin_slack_lp(z_mat)

        top_witnesses: list[dict[str, Any]] = []
        if not cert.feasible and cert.support_indices.size > 0:
            supp = cert.support_indices
            lam_w = cert.dual_lambda[supp]
            order = np.argsort(-lam_w, kind="mergesort")[: int(top_k_witnesses)]
            for rank_i, pos in enumerate(order.tolist(), start=1):
                row_i = int(supp[pos])
                r_idx = int(root_ids[row_i])
                ka = int(conf.kind_a[r_idx])
                kb = int(conf.kind_b[r_idx])
                zv = float(z_vec[r_idx])
                top_witnesses.append(
                    {
                        "rank": rank_i,
                        "row_index": row_i,
                        "root_index": r_idx,
                        "dual_weight": float(cert.dual_lambda[row_i]),
                        "is_reversal": bool(is_rev[row_i]),
                        "stratum_flags": _stratum_flags_for_root(conf, r_idx),
                        "round_label": _round_label(int(conf.round_idx[r_idx])),
                        "kind_a": ka,
                        "kind_a_name": ACTION_KIND_NAMES.get(ka, f"kind_{ka}"),
                        "kind_b": kb,
                        "kind_b_name": ACTION_KIND_NAMES.get(kb, f"kind_{kb}"),
                        "du_total": float(conf.du_total[r_idx]),
                        "du_avoid4": float(conf.du_avoid4[r_idx]),
                        "z_stat": _finite_float(zv),
                        "z_unanimous": bool(math.isinf(zv)),
                        "w0_dot_x": float(conf.w0_dot_x[r_idx]),
                        "x_norm": float(np.linalg.norm(conf.x[r_idx])),
                    }
                )

        out[name] = {
            "status": "ok",
            "feasible": bool(cert.feasible),
            "max_margin": float(cert.max_margin),
            "n_stratum_total": int(np.sum(s_mask)),
            "n_comparisons": n_comp,
            "n_reversals": int(np.sum(is_rev)),
            "n_preservations": int(n_comp - int(np.sum(is_rev))),
            "halves_agree_frac": float(np.mean(halves_agree)),
            "n_witnesses": int(cert.support_indices.size),
            "max_caratheodory_witnesses": d + 1,
            "cert_residual_inf": float(cert.residual_inf),
            "cert_verified": bool(cert.verified),
            "n_zero_feature_collisions": int(cert.n_zero_rows),
            "slack_frac_violated": float(slack["slack_frac_violated"]),
            "slack_frac_positive": float(slack["slack_frac_positive"]),
            "slack_sum": float(slack["slack_sum"]),
            "slack_mean": float(slack["slack_mean"]),
            "top_witnesses": top_witnesses,
        }
    return out


def _select_action_pairs(
    logits_np: np.ndarray,
    lc_np: np.ndarray,
    *,
    pair_mode: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select strictly distinct legal pairs `(act_a, act_b)` ordered so `logits[a] >= logits[b]`."""
    bsz, k_max = logits_np.shape
    act_a = np.zeros((bsz,), dtype=np.int32)
    act_b = np.zeros((bsz,), dtype=np.int32)
    margins = np.zeros((bsz,), dtype=np.float64)

    for i in range(bsz):
        lc = int(lc_np[i])
        if lc < 2:
            raise ValueError(
                f"Root {i} has legal_counts={lc} < 2; cannot form distinct action pair"
            )
        row = np.asarray(logits_np[i, :lc], dtype=np.float64)
        order = np.argsort(-row, kind="stable")
        act_a[i] = int(order[0])
        act_b[i] = int(order[1])
        margins[i] = float(row[order[0]] - row[order[1]])

    if pair_mode == "distinct_sample":
        if str(_TPU_PKG_ROOT) not in sys.path:
            sys.path.insert(0, str(_TPU_PKG_ROOT))
        from hydra3_tpu.paired_pg import sample_distinct_action_pair_np

        valid = np.arange(k_max, dtype=np.int32)[None, :] < lc_np[:, None]
        rmax = np.max(np.where(valid, logits_np, -1.0e30), axis=-1, keepdims=True)
        exp_s = np.where(valid, np.exp(np.where(valid, logits_np - rmax, -1.0e30)), 0.0)
        probs = exp_s / np.maximum(np.sum(exp_s, axis=-1, keepdims=True), 1.0e-30)
        sa, sb, _, active = sample_distinct_action_pair_np(probs, lc_np, rng)
        for i in np.flatnonzero(active).tolist():
            la = float(logits_np[i, int(sa[i])])
            lb = float(logits_np[i, int(sb[i])])
            if la >= lb:
                act_a[i], act_b[i], margins[i] = int(sa[i]), int(sb[i]), la - lb
            else:
                act_a[i], act_b[i], margins[i] = int(sb[i]), int(sa[i]), lb - la

    return act_a, act_b, margins


def _ensure_tpu_pkg_on_path() -> None:
    if str(_TPU_PKG_ROOT) not in sys.path:
        sys.path.insert(0, str(_TPU_PKG_ROOT))


def _resolve_tpu_kernel_ops(
    actor_cfg: Any,
    *,
    kernel_backend: str = "auto",
) -> tuple[dict[str, Any], str]:
    """Resolve TPU Mosaic Pallas rollout kernel_ops with safe CPU/XLA fallback."""
    _ensure_tpu_pkg_on_path()
    from hydra3_tpu.config import detect_tpu_kernel_config

    if kernel_backend == "xla":
        return {}, "xla"
    req_backend = "tier2" if kernel_backend == "auto" else str(kernel_backend)
    kcfg = detect_tpu_kernel_config(req_backend)  # type: ignore[arg-type]
    if kcfg.backend == "xla" or (int(actor_cfg.width) % 128 != 0):
        return {}, "xla"
    from hydra3_tpu.kernels.dispatch import make_kernel_ops

    _, ro_ops = make_kernel_ops(
        kcfg.backend, directed_graph_bias=bool(actor_cfg.directed_graph_bias)
    )
    return ro_ops, str(kcfg.backend)


def _make_tpu_helpers(
    actor_cfg: Any,
    *,
    rollout_ops: dict[str, Any] | None,
    rollout_temp: float,
) -> dict[str, Any]:
    """Build static-shape JITted rollout, greedy/paired continuation, and feature extractors."""
    _ensure_tpu_pkg_on_path()
    import jax
    import jax.numpy as jnp
    from hydra3_tpu.config import wire_has_cand_feat, wire_has_tok_ext
    from hydra3_tpu.model import extract_all_k_sc_mid_act, forward_model
    from hydra3_tpu.paired_pg import make_rollout_step_fn
    from hydra3_tpu.rl_loss import sample_gumbel_actions_dense_bk

    has_ext = wire_has_tok_ext(actor_cfg.wire_version)
    has_cf = wire_has_cand_feat(actor_cfg.wire_version)

    def _to_bf16(x: Any) -> Any:
        if x is None:
            return None
        return (
            jax.lax.bitcast_convert_type(x, jnp.bfloat16)
            if x.dtype == jnp.uint16
            else x.astype(jnp.bfloat16)
        )

    @jax.jit
    def _logits_and_sample(
        params: dict[str, Any],
        tok_u16: Any,
        ext_u16: Any,
        ev: Any,
        evl: Any,
        dbk: Any,
        cf_u16: Any,
        lc: Any,
        key: Any,
    ) -> tuple[Any, Any]:
        out = forward_model(
            params,
            actor_cfg,
            _to_bf16(tok_u16),
            tokens_ext_bf16=_to_bf16(ext_u16) if has_ext else None,
            events_u32=ev,
            event_lens=evl,
            desc_bk=dbk,
            cand_feat_bf16=_to_bf16(cf_u16) if has_cf else None,
            legal_counts=lc,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            skip_q_pub_head=True,
            kernel_ops=rollout_ops,
        )
        assert out.action_logits is not None
        ch_loc, _, _, _ = sample_gumbel_actions_dense_bk(key, out.action_logits, None, lc)
        return out.action_logits, ch_loc

    @jax.jit
    def _extract_sc_mid_and_logits(
        params: dict[str, Any],
        tok_u16: Any,
        ext_u16: Any,
        ev: Any,
        evl: Any,
        dbk: Any,
        cf_u16: Any,
        lc: Any,
    ) -> tuple[Any, Any]:
        # Single backbone pass skipping EditScorer/Value/Belief heads, then frozen R^W features.
        out = forward_model(
            params,
            actor_cfg,
            _to_bf16(tok_u16),
            tokens_ext_bf16=_to_bf16(ext_u16) if has_ext else None,
            events_u32=ev,
            event_lens=evl,
            desc_bk=None,
            cand_feat_bf16=_to_bf16(cf_u16) if has_cf else None,
            legal_counts=lc,
            skip_value_head=True,
            skip_belief_heads=True,
            skip_q_pub_head=True,
            kernel_ops=rollout_ops,
        )
        sc_mid = extract_all_k_sc_mid_act(
            params,
            actor_cfg,
            out.encoded,
            dbk,
            lc,
            cand_feat_bf16=_to_bf16(cf_u16) if has_cf else None,
            use_fast_sigmoid_tanh=True,
        )
        w0_bf16 = params["scorer.w_out"].astype(jnp.bfloat16)
        b_out = params["scorer.b_out"].astype(jnp.float32)[0]
        raw = (
            jax.lax.dot_general(
                sc_mid,
                w0_bf16,
                (((2,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            + b_out
        )
        cap = float(actor_cfg.logit_softcap)
        logits = (jnp.float32(cap) * jnp.tanh(raw / jnp.float32(cap))) if cap > 0.0 else raw
        slot_k = jnp.arange(int(dbk.shape[1]), dtype=jnp.int32)[None, :]
        valid_bk = slot_k < lc.astype(jnp.int32)[:, None]
        logits = jnp.where(valid_bk, logits, jnp.float32(0.0))
        return sc_mid, logits

    if rollout_temp > 0.0:
        pair_step = make_rollout_step_fn(
            actor_cfg,
            paired_gumbel=True,
            temperature=float(rollout_temp),
            kernel_ops=rollout_ops,
        )
    else:

        @jax.jit
        def _greedy_pair_step(
            params: dict[str, Any],
            tok_u16: Any,
            ext_u16: Any,
            ev: Any,
            evl: Any,
            dbk: Any,
            cf_u16: Any,
            lc: Any,
            rng_key: Any,
        ) -> Any:
            del rng_key
            out = forward_model(
                params,
                actor_cfg,
                _to_bf16(tok_u16),
                tokens_ext_bf16=_to_bf16(ext_u16) if has_ext else None,
                events_u32=ev,
                event_lens=evl,
                desc_bk=dbk,
                cand_feat_bf16=_to_bf16(cf_u16) if has_cf else None,
                legal_counts=lc,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                skip_q_pub_head=True,
                kernel_ops=rollout_ops,
            )
            assert out.action_logits is not None
            slot_k = jnp.arange(int(out.action_logits.shape[1]), dtype=jnp.int32)[None, :]
            valid_bk = slot_k < lc.astype(jnp.int32)[:, None]
            masked = jnp.where(valid_bk, out.action_logits.astype(jnp.float32), jnp.float32(-1e30))
            return jnp.argmax(masked, axis=-1).astype(jnp.int32)

        pair_step = _greedy_pair_step

    return {
        "logits_and_sample": _logits_and_sample,
        "extract_sc_mid_and_logits": _extract_sc_mid_and_logits,
        "pair_step": pair_step,
        "has_ext": has_ext,
        "has_cf": has_cf,
    }


def _step_cohort0_tpu(
    pool: Any,
    actor_params: dict[str, Any],
    helpers: Mapping[str, Any],
    key: Any,
) -> tuple[np.ndarray, np.ndarray]:
    import jax
    import jax.numpy as jnp
    from hydra3_tpu.paired_pg import map_local_to_ext_actions

    v = pool.views(0)
    bc = int(pool.batch_per_cohort)
    tok_key = "tok_pub_pad128_u16" if "tok_pub_pad128_u16" in v else "tok_pub_u16"
    _, sk = jax.random.split(key)
    logits_j, ch_j = helpers["logits_and_sample"](
        actor_params,
        jnp.asarray(v[tok_key]),
        jnp.asarray(v["tok_ext_u16"]) if (helpers["has_ext"] and "tok_ext_u16" in v) else None,
        jnp.asarray(v["events_u32"]),
        jnp.asarray(v["event_lens"]),
        jnp.asarray(v["desc_bk"]),
        jnp.asarray(v["cand_feat_u16"]) if (helpers["has_cf"] and "cand_feat_u16" in v) else None,
        jnp.asarray(v["legal_counts"]),
        sk,
    )
    acts = map_local_to_ext_actions(
        v, np.asarray(ch_j, dtype=np.int32), np.asarray(v["legal_counts"], dtype=np.int32) > 0, bc
    )
    return np.asarray(logits_j, dtype=np.float32), acts


def _advance_cohort0_tpu(
    pool: Any,
    actor_params: dict[str, Any],
    helpers: Mapping[str, Any],
    *,
    n_ticks: int,
    key: Any,
    stagger_reset: bool = False,
    stagger_seed: int = 0,
) -> Any:
    """Advance cohort 0 on-policy for `n_ticks`, optionally staggering lane ages across E1..S4."""
    import jax

    steps = max(0, int(n_ticks))
    if steps <= 0:
        return key
    bc = int(pool.batch_per_cohort)
    reset_buckets: dict[int, np.ndarray] = {}
    rng: np.random.Generator | None = None
    if stagger_reset and steps >= 16 and hasattr(pool, "reset_lanes_from_kyoku_specs"):
        rng = np.random.default_rng(int(stagger_seed) & 0xFFFFFFFF)
        lane_groups = [
            rng.permutation(np.arange(0, bc, 2, dtype=np.int32)),
            rng.permutation(np.arange(1, bc, 2, dtype=np.int32)),
        ]
        by_tick: dict[int, list[int]] = {}
        for grp in lane_groups:
            n_g = int(grp.size)
            if n_g == 0:
                continue
            r_ticks = np.floor(
                ((np.arange(n_g, dtype=np.float64) + rng.random(n_g)) / float(n_g)) * float(steps)
            ).astype(np.int32)
            r_ticks = np.clip(r_ticks, 0, steps - 1)
            for lane_id, t_val in zip(grp.tolist(), r_ticks.tolist()):
                if t_val > 0:
                    by_tick.setdefault(t_val, []).append(lane_id)
        for t_val, l_ids in by_tick.items():
            reset_buckets[t_val] = np.ascontiguousarray(l_ids, dtype=np.int32)

    for tick in range(steps):
        lanes_to_reset = reset_buckets.get(tick)
        if lanes_to_reset is not None and lanes_to_reset.size > 0 and rng is not None:
            n_r = int(lanes_to_reset.size)
            dealers = rng.integers(0, 4, size=(n_r,), dtype=np.int32)
            seeds = rng.integers(1, (1 << 63) - 1, size=(n_r,), dtype=np.uint64)
            pool.reset_lanes_from_kyoku_specs(
                0,
                lanes_to_reset,
                np.zeros((n_r,), dtype=np.int32),
                np.zeros((n_r,), dtype=np.int32),
                np.zeros((n_r,), dtype=np.int32),
                np.full((n_r, 4), 250, dtype=np.int32),
                np.ascontiguousarray(dealers, dtype=np.int32),
                np.ascontiguousarray(seeds, dtype=np.uint64),
                encode_priv=False,
                skip_compact=True,
                scores_in_pts=False,
            )
        key, sk = jax.random.split(key)
        _, acts_w = _step_cohort0_tpu(pool, actor_params, helpers, sk)
        pool.step_and_encode(
            0,
            acts_w,
            encode_priv=False,
            auto_reset=True,
            skip_compact=True,
            stop_at_kyoku=False,
            compute_aivat=False,
            encode_belief=False,
        )
    return key


def _warmup_tpu_jits(
    pool: Any,
    actor_params: dict[str, Any],
    helpers: Mapping[str, Any],
    *,
    chunk_roots: int,
) -> float:
    """Warm up all 3 static-shape TPU JITs before timed waves."""
    import jax
    import jax.numpy as jnp

    t0 = time.perf_counter()
    v0 = pool.views(0)
    bc = int(pool.batch_per_cohort)
    use_ext = bool(helpers["has_ext"]) and ("tok_ext_u16" in v0)
    use_cf = bool(helpers["has_cf"]) and ("cand_feat_u16" in v0)
    tok_key = "tok_pub_pad128_u16" if "tok_pub_pad128_u16" in v0 else "tok_pub_u16"
    wkey = jax.random.PRNGKey(0)

    out_ls = helpers["logits_and_sample"](
        actor_params,
        jnp.asarray(v0[tok_key]),
        jnp.asarray(v0["tok_ext_u16"]) if use_ext else None,
        jnp.asarray(v0["events_u32"]),
        jnp.asarray(v0["event_lens"]),
        jnp.asarray(v0["desc_bk"]),
        jnp.asarray(v0["cand_feat_u16"]) if use_cf else None,
        jnp.asarray(v0["legal_counts"]),
        wkey,
    )
    jax.block_until_ready(out_ls)

    b_feat = min(bc, int(chunk_roots))
    out_feat = helpers["extract_sc_mid_and_logits"](
        actor_params,
        jnp.asarray(v0[tok_key][:b_feat]),
        jnp.asarray(v0["tok_ext_u16"][:b_feat]) if use_ext else None,
        jnp.asarray(v0["events_u32"][:b_feat]),
        jnp.asarray(v0["event_lens"][:b_feat]),
        jnp.asarray(v0["desc_bk"][:b_feat]),
        jnp.asarray(v0["cand_feat_u16"][:b_feat]) if use_cf else None,
        jnp.asarray(v0["legal_counts"][:b_feat]),
    )
    jax.block_until_ready(out_feat)

    b_pair = min(bc - (bc % 2), 2 * int(chunk_roots))
    out_ps = helpers["pair_step"](
        actor_params,
        jnp.asarray(v0[tok_key][:b_pair]),
        jnp.asarray(v0["tok_ext_u16"][:b_pair]) if use_ext else None,
        jnp.asarray(v0["events_u32"][:b_pair]),
        jnp.asarray(v0["event_lens"][:b_pair]),
        jnp.asarray(v0["desc_bk"][:b_pair]),
        jnp.asarray(v0["cand_feat_u16"][:b_pair]) if use_cf else None,
        jnp.asarray(v0["legal_counts"][:b_pair]),
        wkey,
    )
    jax.block_until_ready(out_ps)
    return float(time.perf_counter() - t0)


def _collect_wave_roots_tpu(
    pool: Any,
    actor_params: dict[str, Any],
    helpers: Mapping[str, Any],
    *,
    n_want: int,
    seed: int,
    wave_idx: int,
    last_sampled_gen: np.ndarray,
    max_ticks: int,
) -> dict[str, Any]:
    """Snapshot `n_want` strictly distinct-hanchan roots with `legal_counts >= 2`."""
    import jax
    from hydra3_tpu.config import PUBLIC_WIRE_WIDTH, SEQ_LEN

    bc = int(pool.batch_per_cohort)
    v0 = pool.views(0)
    tok_key = "tok_pub_pad128_u16" if "tok_pub_pad128_u16" in v0 else "tok_pub_u16"
    use_ext = bool(helpers["has_ext"]) and ("tok_ext_u16" in v0)
    use_cf = bool(helpers["has_cf"]) and ("cand_feat_u16" in v0)
    has_qgen = "quad_gen" in v0
    has_rkey = "round_key" in v0
    use_lane_bank = bc >= 2 * n_want
    bank_mask = (np.arange(bc, dtype=np.int32) % 2) == (int(wave_idx) % 2)
    max_per_tick = max(1, (int(n_want) + 15) // 16)

    key = jax.random.PRNGKey(int(seed) & 0xFFFFFFFF)
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    pool.clear_fork_snaps()

    collected = 0
    ticks_used = 0
    used_lanes = np.zeros((bc,), dtype=np.bool_)
    ev_len0 = int(v0["events_u32"].shape[1])

    root_tok = np.empty((n_want, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.uint16)
    root_ext = np.empty((n_want, SEQ_LEN, 16), dtype=np.uint16) if use_ext else None
    root_cf = np.empty((n_want, 32, 16), dtype=np.uint16) if use_cf else None
    root_ev = np.empty((n_want, ev_len0), dtype=np.uint32)
    root_evl = np.empty((n_want,), dtype=np.int32)
    root_dbk = np.empty((n_want, 32, 16), dtype=np.int8)
    root_lc = np.empty((n_want,), dtype=np.int32)
    root_logits = np.empty((n_want, 32), dtype=np.float32)
    root_rounds = np.full((n_want,), -1, dtype=np.int32)
    root_s34 = np.zeros((n_want,), dtype=np.bool_)
    root_lanes = np.empty((n_want,), dtype=np.int32)
    root_qgens = np.full((n_want,), -1, dtype=np.int64)

    for tick in range(int(max_ticks)):
        ticks_used = tick + 1
        v = pool.views(0)
        key, sk = jax.random.split(key)
        logits_np, acts = _step_cohort0_tpu(pool, actor_params, helpers, sk)
        mask = np.asarray(v["legal_counts"], dtype=np.int32) >= 2
        if has_qgen:
            qgen = np.asarray(v["quad_gen"], dtype=np.int64)
            fresh_hanchan = qgen != last_sampled_gen
        else:
            qgen = None
            fresh_hanchan = np.ones((bc,), dtype=np.bool_)

        if tick < max_ticks // 2:
            avail = mask & (~used_lanes) & fresh_hanchan
            if use_lane_bank:
                bank_avail = avail & bank_mask
                if np.any(bank_avail):
                    avail = bank_avail
        else:
            avail = (mask & fresh_hanchan) if (qgen is not None) else (mask & (~used_lanes))

        cand = np.flatnonzero(avail)
        if cand.size > 0:
            need = n_want - collected
            take_cap = min(need, max_per_tick) if tick < (max_ticks // 2) else need
            pick = (
                rng.choice(cand, size=take_cap, replace=False).astype(np.int32)
                if cand.size > take_cap
                else cand.astype(np.int32)
            )
            pool.save_fork_snaps(0, np.ascontiguousarray(pick, dtype=np.int32), collected, tick)
            sl = slice(collected, collected + int(pick.size))
            root_tok[sl] = v[tok_key][pick]
            if root_ext is not None:
                root_ext[sl] = v["tok_ext_u16"][pick]
            if root_cf is not None:
                root_cf[sl] = v["cand_feat_u16"][pick]
            root_ev[sl] = v["events_u32"][pick]
            root_evl[sl] = v["event_lens"][pick]
            root_dbk[sl] = v["desc_bk"][pick]
            root_lc[sl] = v["legal_counts"][pick]
            root_logits[sl] = logits_np[pick]
            if has_rkey:
                r_idx_p = np.asarray(v["round_key"], dtype=np.int32)[pick] >> 8
                root_rounds[sl] = r_idx_p
                if "scores4" in v and "actor_seat" in v:
                    sc4 = np.asarray(v["scores4"], dtype=np.int32)[pick]
                    seat = np.clip(np.asarray(v["actor_seat"], dtype=np.int32)[pick], 0, 3)
                    sorted_sc = np.sort(sc4, axis=-1)
                    gap_34 = sorted_sc[:, 1] - sorted_sc[:, 0]
                    hero_sc = sc4[np.arange(sc4.shape[0]), seat]
                    root_s34[sl] = (
                        (r_idx_p >= 6) & (gap_34 <= 80) & ((hero_sc - sorted_sc[:, 0]) <= 80)
                    )
            root_lanes[sl] = pick
            if qgen is not None:
                root_qgens[sl] = qgen[pick]
                last_sampled_gen[pick] = qgen[pick]
            used_lanes[pick] = True
            collected += int(pick.size)

        pool.step_and_encode(
            0,
            acts,
            encode_priv=False,
            auto_reset=True,
            skip_compact=True,
            stop_at_kyoku=False,
            compute_aivat=False,
            encode_belief=False,
        )
        if collected >= n_want:
            break

    if collected < n_want:
        raise RuntimeError(
            f"Only collected {collected}/{n_want} distinct-hanchan roots with legal_counts >= 2 "
            f"within max_ticks={max_ticks}"
        )

    return {
        "tok_pub_u16": root_tok,
        "tok_ext_u16": root_ext,
        "cand_feat_u16": root_cf,
        "events_u32": root_ev,
        "event_lens": root_evl,
        "desc_bk": root_dbk,
        "legal_counts": root_lc,
        "root_logits_np": root_logits,
        "round_idx": root_rounds,
        "is_s34_close": root_s34,
        "root_lanes": root_lanes,
        "root_qgens": root_qgens,
        "collect_ticks": ticks_used,
    }


def _pad_first_dim(arr: np.ndarray, target_b: int) -> np.ndarray:
    cur_b = int(arr.shape[0])
    if cur_b == target_b:
        return arr
    pad_w = [(0, target_b - cur_b)] + [(0, 0)] * (arr.ndim - 1)
    return np.pad(arr, pad_w, mode="constant", constant_values=0)


def _collect_split_tpu(
    *,
    split_name: str,
    seed: int,
    n_roots: int,
    k_rollouts: int,
    chunk_roots: int,
    actor_params: dict[str, Any],
    actor_cfg: Any,
    helpers: Mapping[str, Any],
    w0_f64: np.ndarray,
    tables_dir: str,
    cpu_threads: int,
    pair_mode: str,
    per_seat_draw_queues: bool,
    max_cont_steps: int,
    burn_in_ticks: int,
    wave_decorr_ticks: int,
    max_collect_ticks: int,
    do_warmup: bool,
) -> tuple[SplitDataset, float]:
    """Collect `n_roots` paired roots, 256-D frozen features, and `K` CRN paired rollouts on TPU."""
    _ensure_tpu_pkg_on_path()
    import jax
    import jax.numpy as jnp
    from hydra3_tpu.paired_pg import (
        placement_contrast_components,
        rollout_paired_continuations_tpu,
    )

    try:
        import _mahcu_tpu_ext as mext  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Live TPU diagnostic requires compiled `_mahcu_tpu_ext`; use `--self-test` or `--dry-run`."
        ) from exc

    tdir = tables_dir or str(_REPO_ROOT / "mahcu" / "assets")
    eff_chunk = min(max(1, int(chunk_roots)), int(n_roots))
    bc = max(2 * eff_chunk, 64)
    pkw: dict[str, Any] = {
        "privq_factorization_a": False,
        "crn_group": 1,
        "fork_per_seat_draw_queues": bool(per_seat_draw_queues),
        "enable_aivat_vr2": False,
        "wire_version": int(actor_cfg.wire_version),
    }
    pool = mext.MahCuTpuPool(tdir, bc, 2, int(cpu_threads), int(seed), 0, 16, **pkw)
    pool.reset_cohort(0, False, True, False)
    last_gen = np.full((bc,), -1, dtype=np.int64)

    warmup_s = 0.0
    if do_warmup:
        warmup_s = _warmup_tpu_jits(pool, actor_params, helpers, chunk_roots=eff_chunk)

    decorr_key = jax.random.PRNGKey((int(seed) + 7919) & 0xFFFFFFFF)
    t_bi = time.perf_counter()
    if burn_in_ticks > 0:
        decorr_key = _advance_cohort0_tpu(
            pool,
            actor_params,
            helpers,
            n_ticks=burn_in_ticks,
            key=decorr_key,
            stagger_reset=True,
            stagger_seed=int(seed) + 31337,
        )
    burn_in_s = float(time.perf_counter() - t_bi)

    d = int(w0_f64.shape[0])
    n_tot = int(n_roots)
    k_cnt = int(k_rollouts)

    x_all = np.empty((n_tot, d), dtype=np.float64)
    w0_dx_all = np.empty((n_tot,), dtype=np.float64)
    margin_all = np.empty((n_tot,), dtype=np.float64)
    du_tot_rk = np.empty((n_tot, k_cnt), dtype=np.float64)
    du_f_rk = np.empty((n_tot, k_cnt), dtype=np.float64)
    du_t_rk = np.empty((n_tot, k_cnt), dtype=np.float64)
    du_a_rk = np.empty((n_tot, k_cnt), dtype=np.float64)
    is_south_all = np.zeros((n_tot,), dtype=np.bool_)
    is_s34_all = np.zeros((n_tot,), dtype=np.bool_)
    is_threat_all = np.zeros((n_tot,), dtype=np.bool_)
    is_decl_all = np.zeros((n_tot,), dtype=np.bool_)
    is_disc_all = np.zeros((n_tot,), dtype=np.bool_)
    kind_a_all = np.zeros((n_tot,), dtype=np.int32)
    kind_b_all = np.zeros((n_tot,), dtype=np.int32)
    round_all = np.full((n_tot,), -1, dtype=np.int32)
    lc_all = np.zeros((n_tot,), dtype=np.int32)
    act_a_all = np.zeros((n_tot,), dtype=np.int32)
    act_b_all = np.zeros((n_tot,), dtype=np.int32)

    hanchan_ids: list[tuple[int, int]] = []
    collect_ticks_list: list[int] = []
    decorr_s = 0.0
    feat_s = 0.0
    rollout_s = 0.0
    total_cont_dec = 0
    logit_recon_err_max = 0.0

    pair_rng = np.random.default_rng((int(seed) ^ 0x4B1D3F91) & 0xFFFFFFFF)
    offset = 0
    wave_idx = 0
    while offset < n_tot:
        m = min(eff_chunk, n_tot - offset)
        if wave_idx > 0 and wave_decorr_ticks > 0:
            t_dc = time.perf_counter()
            decorr_key = _advance_cohort0_tpu(
                pool,
                actor_params,
                helpers,
                n_ticks=wave_decorr_ticks,
                key=decorr_key,
                stagger_reset=False,
            )
            decorr_s += float(time.perf_counter() - t_dc)

        wave = _collect_wave_roots_tpu(
            pool,
            actor_params,
            helpers,
            n_want=m,
            seed=int(seed) + 1009 * wave_idx + 17,
            wave_idx=wave_idx,
            last_sampled_gen=last_gen,
            max_ticks=max_collect_ticks,
        )
        collect_ticks_list.append(int(wave["collect_ticks"]))

        # Extract frozen R^W features in one static-shape [eff_chunk, ...] JIT call.
        t_fe = time.perf_counter()
        tok_pad = _pad_first_dim(wave["tok_pub_u16"], eff_chunk)
        ext_pad = (
            _pad_first_dim(wave["tok_ext_u16"], eff_chunk)
            if wave["tok_ext_u16"] is not None
            else None
        )
        cf_pad = (
            _pad_first_dim(wave["cand_feat_u16"], eff_chunk)
            if wave["cand_feat_u16"] is not None
            else None
        )
        ev_pad = _pad_first_dim(wave["events_u32"], eff_chunk)
        evl_pad = _pad_first_dim(wave["event_lens"], eff_chunk)
        dbk_pad = _pad_first_dim(wave["desc_bk"], eff_chunk)
        lc_pad = _pad_first_dim(wave["legal_counts"], eff_chunk)
        if m < eff_chunk:
            lc_pad = lc_pad.copy()
            lc_pad[m:] = 1

        sc_mid_j, recon_logits_j = helpers["extract_sc_mid_and_logits"](
            actor_params,
            jnp.asarray(tok_pad),
            jnp.asarray(ext_pad) if ext_pad is not None else None,
            jnp.asarray(ev_pad),
            jnp.asarray(evl_pad),
            jnp.asarray(dbk_pad),
            jnp.asarray(cf_pad) if cf_pad is not None else None,
            jnp.asarray(lc_pad),
        )
        sc_mid_np = np.asarray(sc_mid_j[:m], dtype=np.float32)
        recon_logits_np = np.asarray(recon_logits_j[:m], dtype=np.float32)
        feat_s += float(time.perf_counter() - t_fe)

        lc_m = wave["legal_counts"]
        valid_m = np.arange(32, dtype=np.int32)[None, :] < lc_m[:, None]
        err_m = float(
            np.max(
                np.abs(
                    np.where(valid_m, recon_logits_np, 0.0)
                    - np.where(valid_m, wave["root_logits_np"], 0.0)
                )
            )
        )
        logit_recon_err_max = max(logit_recon_err_max, err_m)

        # Pair selection uses exact sc_mid-derived logits so w_0^T x_i <= 0 is bit-exact.
        act_a_m, act_b_m, margins_m = _select_action_pairs(
            recon_logits_np, lc_m, pair_mode=pair_mode, rng=pair_rng
        )
        row_ar = np.arange(m, dtype=np.int32)
        h_a = sc_mid_np[row_ar, act_a_m].astype(np.float64)
        h_b = sc_mid_np[row_ar, act_b_m].astype(np.float64)
        x_m = h_b - h_a
        w0_dx_m = x_m @ w0_f64

        # Strata flags from public wire & descriptors.
        opp_cols = _bf16_u16_to_f32(wave["tok_pub_u16"][:, 35:38, :][:, :, [26, 33]])
        is_threat_m = np.any((opp_cols[:, :, 0] >= 0.5) | (opp_cols[:, :, 1] >= 0.5), axis=-1)
        ka_m = wave["desc_bk"][row_ar, act_a_m, 1].astype(np.int32)
        kb_m = wave["desc_bk"][row_ar, act_b_m, 1].astype(np.int32)
        is_decl_m = np.isin(ka_m, _DECL_KINDS) | np.isin(kb_m, _DECL_KINDS)
        is_disc_m = np.isin(ka_m, _DISC_KINDS) & np.isin(kb_m, _DISC_KINDS)
        r_m = wave["round_idx"]
        is_south_m = r_m >= 4

        # Pad snap_indices to static eff_chunk so rollout_paired_continuations_tpu never recompiles.
        snap_pad = np.zeros((eff_chunk,), dtype=np.int32)
        snap_pad[:m] = np.arange(m, dtype=np.int32)
        act_a_pad = np.zeros((eff_chunk,), dtype=np.int32)
        act_b_pad = np.zeros((eff_chunk,), dtype=np.int32)
        act_a_pad[:m] = act_a_m
        act_b_pad[:m] = act_b_m
        active_pad = np.zeros((eff_chunk,), dtype=np.bool_)
        active_pad[:m] = True

        t_ro = time.perf_counter()
        sl = slice(offset, offset + m)
        for k_idx in range(k_cnt):
            salt = (int(seed) * 1315423911 + wave_idx * 2654435761 + k_idx * 97531 + 17) & (
                (1 << 64) - 1
            )
            rkey = jax.random.PRNGKey(int(salt ^ (salt >> 32)) & 0xFFFFFFFF)
            res_k = rollout_paired_continuations_tpu(
                pool,
                actor_params,
                actor_cfg,
                snap_pad,
                act_a_pad,
                act_b_pad,
                dst_cohort=1,
                pair_seed_base=salt,
                active_mask=active_pad,
                per_seat_draw_queues=per_seat_draw_queues,
                rng_key=rkey,
                max_steps=max_cont_steps,
                step_fn=helpers["pair_step"],
            )
            total_cont_dec += int(res_k.total_cont_dec)
            # Note order (rank_b, rank_a) -> Y_b - Y_a so positive favors challenger b_i over a_i.
            du_tot, du_f, du_t, du_a = placement_contrast_components(
                res_k.rank_b[:m], res_k.rank_a[:m], dtype=np.float64
            )
            du_tot_rk[sl, k_idx] = du_tot
            du_f_rk[sl, k_idx] = du_f
            du_t_rk[sl, k_idx] = du_t
            du_a_rk[sl, k_idx] = du_a
        rollout_s += float(time.perf_counter() - t_ro)

        x_all[sl] = x_m
        w0_dx_all[sl] = w0_dx_m
        margin_all[sl] = margins_m
        is_south_all[sl] = is_south_m
        is_s34_all[sl] = wave["is_s34_close"]
        is_threat_all[sl] = is_threat_m
        is_decl_all[sl] = is_decl_m
        is_disc_all[sl] = is_disc_m
        kind_a_all[sl] = ka_m
        kind_b_all[sl] = kb_m
        round_all[sl] = r_m
        lc_all[sl] = lc_m
        act_a_all[sl] = act_a_m
        act_b_all[sl] = act_b_m
        for ln, qg in zip(wave["root_lanes"].tolist(), wave["root_qgens"].tolist()):
            hanchan_ids.append((int(ln), int(qg)))

        offset += m
        wave_idx += 1

    del pool

    du_tot_m, se_tot, z_tot, tot_h1, tot_h2 = summarize_paired_rollouts(du_tot_rk)
    du_f_m, se_f, _, _, _ = summarize_paired_rollouts(du_f_rk)
    du_t_m, se_t, _, _, _ = summarize_paired_rollouts(du_t_rk)
    du_a_m, se_a, z_a, a_h1, a_h2 = summarize_paired_rollouts(du_a_rk)

    unique_hanchans = len(set(hanchan_ids))
    shared_hanchans = int(n_tot - unique_hanchans)
    valid_r = round_all[round_all >= 0]
    root_sampling = {
        "n_roots": n_tot,
        "k_rollouts": k_cnt,
        "waves": wave_idx,
        "chunk_roots": eff_chunk,
        "unique_hanchans": unique_hanchans,
        "shared_hanchan_roots": shared_hanchans,
        "mean_round": float(np.mean(valid_r)) if valid_r.size > 0 else 0.0,
        "round_hist": _round_hist_dict(round_all),
        "frac_south": float(np.mean(is_south_all)),
        "frac_s34_close": float(np.mean(is_s34_all)),
        "frac_threat": float(np.mean(is_threat_all)),
        "frac_decl": float(np.mean(is_decl_all)),
        "frac_discard": float(np.mean(is_disc_all)),
        "frac_threat_discard": float(np.mean(is_threat_all & is_disc_all)),
        "collect_ticks_mean": float(np.mean(collect_ticks_list)) if collect_ticks_list else 0.0,
        "burn_in_s": burn_in_s,
        "decorr_s": decorr_s,
        "feature_extract_s": feat_s,
        "rollout_s": rollout_s,
        "total_cont_dec": total_cont_dec,
    }

    ds = SplitDataset(
        split_name=split_name,
        seed=int(seed),
        x=x_all,
        w0_dot_x=w0_dx_all,
        logit_margin=margin_all,
        du_total_rk=du_tot_rk,
        du_first_rk=du_f_rk,
        du_top2_rk=du_t_rk,
        du_avoid4_rk=du_a_rk,
        du_total=du_tot_m,
        du_first=du_f_m,
        du_top2=du_t_m,
        du_avoid4=du_a_m,
        se_total=se_tot,
        se_first=se_f,
        se_top2=se_t,
        se_avoid4=se_a,
        z_total=z_tot,
        z_avoid4=z_a,
        du_total_h1=tot_h1,
        du_total_h2=tot_h2,
        du_avoid4_h1=a_h1,
        du_avoid4_h2=a_h2,
        is_south=is_south_all,
        is_s34_close=is_s34_all,
        is_threat=is_threat_all,
        is_decl=is_decl_all,
        is_discard=is_disc_all,
        kind_a=kind_a_all,
        kind_b=kind_b_all,
        round_idx=round_all,
        legal_counts=lc_all,
        act_a=act_a_all,
        act_b=act_b_all,
        logit_recon_max_abs_err=logit_recon_err_max,
        root_sampling=root_sampling,
    )
    return ds, warmup_s


def _split_diagnostics(ds: SplitDataset, *, z_thresh: float) -> dict[str, Any]:
    """Summarize incumbent feature geometry and paired return distribution for one split."""
    return {
        "split_name": ds.split_name,
        "seed": ds.seed,
        "n_roots": int(ds.x.shape[0]),
        "feature_dim": int(ds.x.shape[1]),
        "k_rollouts": int(ds.du_total_rk.shape[1]),
        "w0_dot_x_max": float(np.max(ds.w0_dot_x)) if ds.w0_dot_x.size > 0 else 0.0,
        "w0_dot_x_mean": float(np.mean(ds.w0_dot_x)) if ds.w0_dot_x.size > 0 else 0.0,
        "w0_dot_x_pos_frac": float(np.mean(ds.w0_dot_x > 1.0e-4)) if ds.w0_dot_x.size > 0 else 0.0,
        "logit_margin_mean": float(np.mean(ds.logit_margin)) if ds.logit_margin.size > 0 else 0.0,
        "logit_recon_max_abs_err": float(ds.logit_recon_max_abs_err),
        "x_norm_mean": float(np.mean(np.linalg.norm(ds.x, axis=1))) if ds.x.size > 0 else 0.0,
        "du_total_mean": float(np.mean(ds.du_total)) if ds.du_total.size > 0 else 0.0,
        "du_total_std": float(np.std(ds.du_total)) if ds.du_total.size > 0 else 0.0,
        "du_avoid4_mean": float(np.mean(ds.du_avoid4)) if ds.du_avoid4.size > 0 else 0.0,
        "se_total_mean": float(np.mean(ds.se_total)) if ds.se_total.size > 0 else 0.0,
        "frac_du_total_pos": float(np.mean(ds.du_total > 0.0)) if ds.du_total.size > 0 else 0.0,
        "frac_confirmed_total": float(
            np.mean(filter_confirmed_mask(ds.du_total, ds.z_total, z_thresh=z_thresh))
        )
        if ds.du_total.size > 0
        else 0.0,
        "frac_confirmed_avoid4": float(
            np.mean(filter_confirmed_mask(ds.du_avoid4, ds.z_avoid4, z_thresh=z_thresh))
        )
        if ds.du_avoid4.size > 0
        else 0.0,
        "root_sampling": ds.root_sampling,
    }


def _make_synthetic_split(
    *,
    split_name: str,
    seed: int,
    n_roots: int,
    d: int,
    k_rollouts: int,
    w0: np.ndarray,
    u_overall: np.ndarray,
    u_avoid4: np.ndarray,
    u_threat: np.ndarray,
    u_decl: np.ndarray,
    noise_scale: float,
    infeasible_conflict: bool = False,
) -> SplitDataset:
    """Build deterministic pure-CPU synthetic SplitDataset with realistic Mahjong strata."""
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    x = rng.normal(0.0, 1.0 / math.sqrt(float(d)), size=(n_roots, d)).astype(np.float64)
    # Enforce w_0^T x_i <= 0 exactly (incumbent greedy a_i beats runner-up b_i under w_0).
    dots = x @ w0
    x = np.where(dots[:, None] > 0.0, -x, x)
    w0_dx = x @ w0
    margins = -w0_dx

    round_idx = rng.integers(0, 8, size=(n_roots,), dtype=np.int32)
    is_south = round_idx >= 4
    is_s34_close = (round_idx >= 6) & (rng.random(n_roots) < 0.55)
    is_threat = rng.random(n_roots) < 0.35
    is_decl = rng.random(n_roots) < 0.25
    is_discard = ~is_decl

    kind_a = np.where(
        is_decl, rng.choice([0, 1, 3, 4, 5], size=n_roots), rng.choice([1, 2], size=n_roots)
    ).astype(np.int32)
    kind_b = np.where(
        is_decl, rng.choice([3, 4, 5, 7], size=n_roots), rng.choice([1, 2], size=n_roots)
    ).astype(np.int32)
    # Ensure at least one of (kind_a, kind_b) is in _DECL_KINDS iff is_decl.
    decl_fix = is_decl & (~np.isin(kind_a, _DECL_KINDS)) & (~np.isin(kind_b, _DECL_KINDS))
    kind_b[decl_fix] = 3

    if infeasible_conflict:
        # Construct an exact full-dimensional (d+1)-vertex simplex in R^d for du_total
        # (guaranteed infeasible with exact 257-witness Caratheodory certificate) while keeping
        # w_0^T x_i <= 0 for every row, plus an 8-row south cycle on du_avoid4.
        q_orth, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(d, d)))
        simplex = np.vstack([np.eye(d, dtype=np.float64), -np.ones((1, d), dtype=np.float64)])
        simplex_rot = (simplex @ q_orth) / math.sqrt(float(d))
        n_spx = min(n_roots, d + 1)
        x[:n_spx] = simplex_rot[:n_spx]
        # Orient x so w_0^T x_i <= 0 and preserve Z_i = sign(du_total_i) * x_i == simplex_rot_i.
        flip = (x @ w0) > 0.0
        s0 = np.where(flip, -1.0, 1.0)
        x = x * s0[:, None]
        w0_dx = x @ w0
        margins = -w0_dx

        # Extra rows align with u_overall so the only total-utility contradiction is the simplex.
        extra_sig = np.where((x[n_spx:] @ u_overall) >= 0.0, 90.0, -90.0)
        sig_tot = np.empty((n_roots,), dtype=np.float64)
        sig_tot[:n_spx] = 90.0 * s0[:n_spx]
        sig_tot[n_spx:] = extra_sig

        # Embed an 8-row positive cycle inside South extra rows on du_avoid4 (independent of du_total).
        sig_a4 = np.where((x @ u_avoid4) >= 0.0, 120.0, -120.0)
        south_extra = np.flatnonzero(is_south & (np.arange(n_roots) >= n_spx))
        if south_extra.size >= 8:
            cyc = south_extra[:8]
            z_cyc = x[cyc[:7]] * np.where(sig_a4[cyc[:7]] > 0.0, 1.0, -1.0)[:, None]
            z_last = -np.mean(z_cyc, axis=0)
            flip_last = float(np.dot(z_last, w0)) > 0.0
            x[cyc[7]] = -z_last if flip_last else z_last
            w0_dx[cyc[7]] = float(np.dot(x[cyc[7]], w0))
            margins[cyc[7]] = -w0_dx[cyc[7]]
            sig_a4[cyc[7]] = -120.0 if flip_last else 120.0
    else:
        sig_tot = 140.0 * (x @ u_overall)
        sig_tot = sig_tot + np.where(is_threat & is_discard, 100.0 * (x @ u_threat), 0.0)
        sig_tot = sig_tot + np.where(is_decl, 100.0 * (x @ u_decl), 0.0)
        sig_a4 = 120.0 * (x @ u_avoid4) + np.where(is_s34_close, 60.0 * (x @ u_avoid4), 0.0)

    du_tot_rk = sig_tot[:, None] + rng.normal(0.0, noise_scale, size=(n_roots, k_rollouts))
    du_a4_rk = sig_a4[:, None] + rng.normal(0.0, noise_scale, size=(n_roots, k_rollouts))
    du_f_rk = 0.35 * (du_tot_rk - du_a4_rk)
    du_t_rk = 0.65 * (du_tot_rk - du_a4_rk)

    du_tot_m, se_tot, z_tot, tot_h1, tot_h2 = summarize_paired_rollouts(du_tot_rk)
    du_f_m, se_f, _, _, _ = summarize_paired_rollouts(du_f_rk)
    du_t_m, se_t, _, _, _ = summarize_paired_rollouts(du_t_rk)
    du_a_m, se_a, z_a, a_h1, a_h2 = summarize_paired_rollouts(du_a4_rk)

    return SplitDataset(
        split_name=split_name,
        seed=seed,
        x=x,
        w0_dot_x=w0_dx,
        logit_margin=margins,
        du_total_rk=du_tot_rk,
        du_first_rk=du_f_rk,
        du_top2_rk=du_t_rk,
        du_avoid4_rk=du_a4_rk,
        du_total=du_tot_m,
        du_first=du_f_m,
        du_top2=du_t_m,
        du_avoid4=du_a_m,
        se_total=se_tot,
        se_first=se_f,
        se_top2=se_t,
        se_avoid4=se_a,
        z_total=z_tot,
        z_avoid4=z_a,
        du_total_h1=tot_h1,
        du_total_h2=tot_h2,
        du_avoid4_h1=a_h1,
        du_avoid4_h2=a_h2,
        is_south=is_south,
        is_s34_close=is_s34_close,
        is_threat=is_threat,
        is_decl=is_decl,
        is_discard=is_discard,
        kind_a=kind_a,
        kind_b=kind_b,
        round_idx=round_idx,
        legal_counts=rng.integers(2, 16, size=(n_roots,), dtype=np.int32),
        act_a=np.zeros((n_roots,), dtype=np.int32),
        act_b=np.ones((n_roots,), dtype=np.int32),
        logit_recon_max_abs_err=0.0,
        root_sampling={
            "n_roots": n_roots,
            "k_rollouts": k_rollouts,
            "unique_hanchans": n_roots,
            "shared_hanchan_roots": 0,
            "round_hist": _round_hist_dict(round_idx),
        },
    )


def run_self_test(
    *,
    json_out: str = "",
    directions_out: str = "",
) -> dict[str, Any]:
    """Pure-CPU `<1s` verification of Ridge CV, confirmation grading, and HiGHS Gordan LP (N=400, d=256)."""
    t0 = time.perf_counter()
    n_roots = 400
    d = 256
    k_rollouts = 4
    rng = np.random.default_rng(20261227)

    def _unit_vec(v: np.ndarray) -> np.ndarray:
        return v / float(np.linalg.norm(v))

    w0 = _unit_vec(rng.normal(0.0, 1.0, size=(d,))) * 3.5
    b_out = np.asarray([0.25], dtype=np.float32)

    # Construct orthogonal + raw signal directions in R^256 so both raw & d_perp carry real utility.
    def _orth_unit(raw: np.ndarray) -> np.ndarray:
        proj = (float(np.dot(raw, w0)) / float(np.dot(w0, w0))) * w0
        return _unit_vec(raw - proj)

    u_overall = _orth_unit(rng.normal(0.0, 1.0, size=(d,)))
    u_avoid4 = _orth_unit(rng.normal(0.0, 1.0, size=(d,)))
    u_threat = _orth_unit(rng.normal(0.0, 1.0, size=(d,)))
    u_decl = _orth_unit(rng.normal(0.0, 1.0, size=(d,)))

    # 1. Single-world noise rejection check: [c, 0, 0, 0] has exact |z| = 1.0 < 1.5.
    single_spike = np.array([[120.0, 0.0, 0.0, 0.0], [40.0, 40.0, 0.0, 0.0]], dtype=np.float64)
    m_sp, _, z_sp, _, _ = summarize_paired_rollouts(single_spike)
    c_sp = filter_confirmed_mask(m_sp, z_sp, z_thresh=1.5)
    assert abs(float(z_sp[0]) - 1.0) < 1.0e-12, f"Expected |z|=1.0 for 1-of-4 spike, got {z_sp[0]}"
    assert not bool(c_sp[0]), "Single-world 1-of-4 noise spike must be rejected at z_thresh=1.5"
    assert bool(c_sp[1]), "2-of-4 consistent contrast (z=sqrt(3)=1.732) must pass z_thresh=1.5"

    # 2. Feasible synthetic N=400, d=256 Discovery + disjoint Confirmation problem.
    disc_feas = _make_synthetic_split(
        split_name="discovery_feasible",
        seed=DEFAULT_SEED,
        n_roots=n_roots,
        d=d,
        k_rollouts=k_rollouts,
        w0=w0,
        u_overall=u_overall,
        u_avoid4=u_avoid4,
        u_threat=u_threat,
        u_decl=u_decl,
        noise_scale=2.5,
        infeasible_conflict=False,
    )
    conf_feas = _make_synthetic_split(
        split_name="confirm_feasible",
        seed=DEFAULT_CONFIRM_SEED,
        n_roots=n_roots,
        d=d,
        k_rollouts=k_rollouts,
        w0=w0,
        u_overall=u_overall,
        u_avoid4=u_avoid4,
        u_threat=u_threat,
        u_decl=u_decl,
        noise_scale=2.5,
        infeasible_conflict=False,
    )
    assert float(np.max(disc_feas.w0_dot_x)) <= 1.0e-12
    assert float(np.max(conf_feas.w0_dot_x)) <= 1.0e-12

    dir_rep, npz_payload = fit_and_grade_all_directions(
        disc_feas,
        conf_feas,
        w0,
        lambdas=RIDGE_LAMBDAS,
        k_folds=5,
        z_thresh=1.5,
        cv_seed=71000,
    )
    w0_norm = float(np.linalg.norm(w0))
    for i, name in enumerate(DIRECTION_NAMES):
        d_raw = npz_payload["directions_raw"][i].astype(np.float64)
        d_perp = npz_payload["directions_perp"][i].astype(np.float64)
        assert abs(float(np.linalg.norm(d_raw)) - w0_norm) < 1.0e-4, f"{name} norm mismatch"
        assert (
            abs(float(np.dot(d_perp, w0))) / max(float(np.linalg.norm(d_perp)) * w0_norm, 1e-12)
            < 1.0e-5
        )

    ov_perp = dir_rep["overall"]["confirm_overall_du_total"]["perp"]
    assert ov_perp["corr_pearson"] > 0.30, (
        f"Expected positive held-out corr, got {ov_perp['corr_pearson']}"
    )
    assert ov_perp["top_quartile_flip_gain"] > 0.0, (
        f"Expected positive held-out paired utility gain, got {ov_perp['top_quartile_flip_gain']}"
    )
    assert ov_perp["sign_acc_confirmed"] > 0.65, (
        f"Expected strong confirmed sign accuracy, got {ov_perp['sign_acc_confirmed']}"
    )

    # Strictly separable N=400, d=256 feasible Gordan test (X w_star > 0).
    x_sep = conf_feas.x.copy()
    w_star = _unit_vec(u_overall)
    dots_s = x_sep @ w_star
    x_sep = np.where(dots_s[:, None] >= 0.0, x_sep, -x_sep)
    # Enforce a clean positive floor margin on all 400 rows.
    min_proj = x_sep @ w_star
    bump = np.maximum(0.05 - min_proj, 0.0)
    x_sep = x_sep + bump[:, None] * w_star[None, :]
    cert_feas = solve_gordan_caratheodory(x_sep, tol=1e-10)
    slack_feas = solve_soft_margin_slack_lp(x_sep)
    assert cert_feas.feasible is True
    assert cert_feas.max_margin > 0.0
    assert cert_feas.support_indices.size == 0
    assert cert_feas.residual_inf == 0.0
    assert slack_feas["slack_frac_violated"] == 0.0

    # 3. Infeasible synthetic N=400, d=256 Gordan/Caratheodory + Soft-Margin Slack audit.
    conf_infeas = _make_synthetic_split(
        split_name="confirm_infeasible",
        seed=DEFAULT_CONFIRM_SEED + 1000,
        n_roots=n_roots,
        d=d,
        k_rollouts=k_rollouts,
        w0=w0,
        u_overall=u_overall,
        u_avoid4=u_avoid4,
        u_threat=u_threat,
        u_decl=u_decl,
        noise_scale=2.0,
        infeasible_conflict=True,
    )
    gordan_infeas = audit_gordan_by_stratum(conf_infeas, z_thresh=1.5, tol=1e-10)
    ov_inf = gordan_infeas["overall"]
    assert ov_inf["feasible"] is False, "Expected N=400 random-sign d=256 system to be infeasible"
    assert 1 <= ov_inf["n_witnesses"] <= d + 1, (
        f"Expected 1 <= n_witnesses <= {d + 1}, got {ov_inf['n_witnesses']}"
    )
    assert ov_inf["cert_verified"] is True
    assert ov_inf["cert_residual_inf"] < 1.0e-10, (
        f"Expected cert_residual_inf < 1e-10, got {ov_inf['cert_residual_inf']}"
    )
    assert ov_inf["slack_frac_violated"] > 0.0
    assert ov_inf["top_witnesses"]
    a4_inf = gordan_infeas["avoid4_south"]
    assert a4_inf["feasible"] is False, "Expected south 8-row Avoid4 cycle to be infeasible"
    assert 1 <= a4_inf["n_witnesses"] <= d + 1
    assert a4_inf["cert_verified"] is True
    assert a4_inf["cert_residual_inf"] < 1.0e-10

    # 4. Verify Phase B2 `.npz` + strict RFC-8259 JSON roundtrip.
    report = _sanitize_json(
        {
            "mode": "self_test",
            "n_roots": n_roots,
            "feature_dim": d,
            "k_rollouts": k_rollouts,
            "feasible_case": {
                "directions": dir_rep,
                "gordan_exact_separable": {
                    "feasible": cert_feas.feasible,
                    "max_margin": cert_feas.max_margin,
                    "n_comparisons": n_roots,
                    "n_witnesses": int(cert_feas.support_indices.size),
                    "cert_residual_inf": cert_feas.residual_inf,
                    "slack_frac_violated": slack_feas["slack_frac_violated"],
                },
            },
            "infeasible_case": {
                "gordan_audit": gordan_infeas,
            },
            "elapsed_s": float(time.perf_counter() - t0),
            "passed": True,
        }
    )
    json_str = json.dumps(report, indent=2, allow_nan=False)

    def _verify_npz(p_npz: Path) -> None:
        with np.load(p_npz, allow_pickle=False) as zf:
            for req_k in (
                "direction_names",
                "directions",
                "directions_raw",
                "directions_perp",
                "directions_perp_matched",
                "directions_raw_bf16_f32",
                "directions_perp_bf16_f32",
                "directions_perp_matched_bf16_f32",
                "w0",
                "w0_bf16_f32",
                "b_out",
                "logit_softcap",
            ):
                assert req_k in zf, f"Missing key {req_k} in {p_npz}"
            assert zf["directions"].shape == (4, d)
            np.testing.assert_array_equal(zf["directions"], zf["directions_perp_matched"])
            assert zf["directions_raw"].shape == (4, d)
            assert zf["directions_perp"].shape == (4, d)
            assert zf["w0"].shape == (d,)
            assert zf["b_out"].shape == (1,)
            # Verify Phase B2 17-point BF16 sweep matrix construction (row 0 == w0).
            t_grid = np.concatenate(
                [np.array([0.0]), np.linspace(-0.25, 0.25, 16, dtype=np.float32)]
            )
            w17 = _round_to_bf16_f32(
                zf["w0"][None, :] + t_grid[:, None] * zf["directions_perp_matched"][0:1, :]
            )
            assert w17.shape == (17, d)
            np.testing.assert_array_equal(w17[0], zf["w0_bf16_f32"])

    if directions_out:
        p_out = save_directions_npz(directions_out, npz_payload, w0, b_out, logit_softcap=18.0)
        _verify_npz(p_out)
    else:
        with tempfile.TemporaryDirectory() as td:
            p_tmp = save_directions_npz(
                Path(td) / "directions.npz", npz_payload, w0, b_out, logit_softcap=18.0
            )
            _verify_npz(p_tmp)

    if json_out:
        out_j = Path(json_out)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json_str + "\n", encoding="utf-8")

    elapsed = float(time.perf_counter() - t0)
    report["elapsed_s"] = elapsed
    print(
        f"[diag_readout_geom] SELF-TEST PASS in {elapsed:.3f}s | "
        f"feas(corr={ov_perp['corr_pearson']:.3f}, topQ_gain={ov_perp['top_quartile_flip_gain']:+.2f}, "
        f"sign_acc={ov_perp['sign_acc_confirmed']:.3f}, lp_margin={cert_feas.max_margin:.4f}, "
        f"slack_viol={slack_feas['slack_frac_violated']:.3f}) | "
        f"infeas(n_comp={ov_inf['n_comparisons']}, n_wit={ov_inf['n_witnesses']}/{d + 1}, "
        f"res_inf={ov_inf['cert_residual_inf']:.2e}, slack_viol={ov_inf['slack_frac_violated']:.3f})",
        flush=True,
    )
    return report


def _print_live_report(rep: Mapping[str, Any]) -> None:
    cfg = rep["config"]
    disc_d = rep["discovery"]
    conf_d = rep["confirmation"]
    print(
        f"[diag_readout_geom] ckpt={cfg['actor_ckpt']} width={cfg['feature_dim']} "
        f"wire_v={cfg['wire_version']} backend={cfg['kernel_backend']} "
        f"seeds=({cfg['seed']},{cfg['confirm_seed']}) roots=({disc_d['n_roots']},{conf_d['n_roots']}) "
        f"K={cfg['k_rollouts']} pair={cfg['pair_mode']} warmup={rep['warmup_s']:.2f}s",
        flush=True,
    )
    print(
        f"[diag_readout_geom] w0^T x_i max=(disc:{disc_d['w0_dot_x_max']:+.2e}, "
        f"conf:{conf_d['w0_dot_x_max']:+.2e}) "
        f"recon_err=(disc:{disc_d['logit_recon_max_abs_err']:.2e}, "
        f"conf:{conf_d['logit_recon_max_abs_err']:.2e}) "
        f"shared_hanchans=(disc:{disc_d['root_sampling']['shared_hanchan_roots']}, "
        f"conf:{conf_d['root_sampling']['shared_hanchan_roots']})",
        flush=True,
    )
    print(
        f"{'direction':<19} {'n_tr':>5} {'lam':>7} {'cos_w0':>7} "
        f"{'r_raw':>7} {'r_perp':>7} {'topQ_raw':>9} {'topQ_perp':>9} "
        f"{'sgnC_p':>7} {'uwSgn_p':>7}",
        flush=True,
    )
    dirs = rep["directions"]
    for name in DIRECTION_NAMES:
        d_ent = dirs[name]
        g_raw = d_ent["confirm_target_stratum"]["raw"]
        g_perp = d_ent["confirm_target_stratum"]["perp"]
        print(
            f"{name:<19} {d_ent['n_disc_train']:>5d} {d_ent['best_lambda']:>7.3g} "
            f"{d_ent['geometry']['cos_with_w0']:>+7.3f} "
            f"{g_raw['corr_pearson']:>+7.3f} {g_perp['corr_pearson']:>+7.3f} "
            f"{g_raw['top_quartile_flip_gain']:>+9.2f} {g_perp['top_quartile_flip_gain']:>+9.2f} "
            f"{g_perp['sign_acc_confirmed']:>7.3f} {g_perp['utility_weighted_sign_acc']:>7.3f}",
            flush=True,
        )
    print(
        f"{'gordan_stratum':<15} {'feas':>5} {'n_cmp':>6} {'rev/prv':>9} "
        f"{'margin':>9} {'n_wit':>6} {'res_inf':>10} {'slack_v':>8}",
        flush=True,
    )
    gordan = rep["gordan_audit"]
    for s_name in GORDAN_STRATA:
        g_ent = gordan[s_name]
        rp = f"{g_ent['n_reversals']}/{g_ent['n_preservations']}"
        print(
            f"{s_name:<15} {('YES' if g_ent['feasible'] else 'NO'):>5} "
            f"{g_ent['n_comparisons']:>6d} {rp:>9} {g_ent['max_margin']:>9.4e} "
            f"{g_ent['n_witnesses']:>6d} {g_ent['cert_residual_inf']:>10.2e} "
            f"{g_ent['slack_frac_violated']:>8.3f}",
            flush=True,
        )


def build_arg_parser() -> argparse.ArgumentParser:
    """Build standalone CLI parser for Phase B1 Frozen 256-D Readout Geometry diagnostic."""
    p = argparse.ArgumentParser(
        description=(
            "Report #6.1 (#7) Phase B1: Frozen 256-D Readout Feature Extraction, "
            "4 Ridge Candidate Directions, and HiGHS Gordan/Caratheodory Feasibility Audit"
        )
    )
    p.add_argument("--actor-ckpt", type=str, default="", help="Frozen actor safetensors path")
    p.add_argument("--preset", type=str, default="auto", help="Model preset or 'auto'")
    p.add_argument(
        "--tables",
        "--tables-dir",
        dest="tables",
        type=str,
        default="",
        help="Path to mahcu/assets tables directory",
    )
    p.add_argument(
        "--wire-version",
        type=int,
        default=6,
        help="Wire version (6=v7.2/5m_clean, 7=v7.3, 8=v8, 0=auto-infer from ckpt)",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Discovery split RNG seed (strictly disjoint from eval seeds 81000/91000)",
    )
    p.add_argument(
        "--confirm-seed",
        type=int,
        default=DEFAULT_CONFIRM_SEED,
        help="Confirmation split RNG seed (strictly disjoint from discovery and 81000/91000)",
    )
    p.add_argument("--n-roots", type=int, default=2048, help="Paired roots per discovery split")
    p.add_argument(
        "--n-confirm-roots",
        type=int,
        default=0,
        help="Paired roots in confirmation split (0 = match --n-roots)",
    )
    p.add_argument(
        "--k-rollouts",
        type=int,
        default=4,
        help="Independent CRN paired rollouts per root (recommended 4 or 8)",
    )
    p.add_argument(
        "--chunk-roots",
        type=int,
        default=256,
        help="Roots per static-shape TPU wave (batch_per_cohort = max(2*chunk_roots, 64))",
    )
    p.add_argument(
        "--pair-mode",
        type=str,
        choices=("top2", "distinct_sample"),
        default="top2",
        help="Action pair selector: incumbent greedy vs runner-up ('top2') or distinct sample",
    )
    p.add_argument(
        "--z-thresh",
        type=float,
        default=1.5,
        help="Minimum |z_conf| for independently confirmed comparisons in Gordan audit",
    )
    p.add_argument("--cv-folds", type=int, default=5, help="K-fold CV folds for Ridge lambda grid")
    p.add_argument("--cpu-threads", type=int, default=16, help="Host CPU threads for MahCuTpuPool")
    p.add_argument(
        "--rollout-temp",
        type=float,
        default=1.0,
        help="Continuation sampling temperature (>0 shared Gumbel; 0.0 greedy continuation)",
    )
    p.add_argument(
        "--per-seat-draw-queues",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable call-resilient per-seat draw queues on CRN paired continuations",
    )
    p.add_argument(
        "--max-cont-steps", type=int, default=2048, help="Max continuation ticks per rollout"
    )
    p.add_argument(
        "--burn-in-ticks",
        type=int,
        default=DEFAULT_BURN_IN_TICKS,
        help="Staggered on-policy startup burn-in ticks across E1..S4",
    )
    p.add_argument(
        "--wave-decorr-ticks",
        type=int,
        default=DEFAULT_WAVE_DECORR_TICKS,
        help="Inter-wave decorrelation ticks between waves",
    )
    p.add_argument(
        "--max-collect-ticks",
        type=int,
        default=DEFAULT_MAX_COLLECT_TICKS,
        help="Max collection ticks per wave",
    )
    p.add_argument(
        "--kernel-backend",
        type=str,
        choices=("auto", "xla", "tier15", "tier2"),
        default="auto",
        help="TPU kernel backend ('auto' selects tier2 Pallas on TPU, xla on CPU)",
    )
    p.add_argument("--json-out", type=str, default="", help="Optional JSON report output path")
    p.add_argument(
        "--directions-out",
        type=str,
        default="",
        help="Optional .npz output path ([4, W] float32/bf16 directions + w0 + b_out for Phase B2)",
    )
    p.add_argument(
        "--self-test",
        action="store_true",
        help="Run pure-CPU N=400, d=256 feasible+infeasible self-test (<1s, zero GPU/TPU)",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate CLI flags, checkpoint metadata, and execution schedule without running TPU",
    )
    return p


def _validate_seeds(seed: int, confirm_seed: int) -> None:
    if int(seed) == int(confirm_seed):
        raise ValueError(
            f"--seed ({seed}) and --confirm-seed ({confirm_seed}) must be strictly disjoint"
        )
    for label, s_val in (("--seed", seed), ("--confirm-seed", confirm_seed)):
        if int(s_val) in RESERVED_EVAL_SEEDS:
            raise ValueError(
                f"{label}={s_val} collides with reserved held-out eval seeds "
                f"{sorted(RESERVED_EVAL_SEEDS)}; choose a disjoint seed (e.g. 71000 / 71999)"
            )


def _inspect_ckpt_metadata(
    actor_ckpt: str, *, preset: str, wire_version: int
) -> tuple[Any, dict[str, str]]:
    _ensure_tpu_pkg_on_path()
    from hydra3_tpu.config import infer_model_cfg_from_ckpt
    from safetensors import safe_open as st_safe_open

    with st_safe_open(actor_ckpt, framework="numpy") as sf:
        keys = list(sf.keys())
        shapes = {k: tuple(sf.get_slice(k).get_shape()) for k in keys}
        meta = dict(sf.metadata() or {})
    wv_arg = int(wire_version) if int(wire_version) > 0 else None
    actor_cfg = infer_model_cfg_from_ckpt(
        keys,
        shapes,
        preset=str(preset),
        is_priv_qcritic=False,
        wire_version=wv_arg,
        metadata=meta,
    )
    return actor_cfg, meta


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.self_test:
        run_self_test(json_out=str(args.json_out), directions_out=str(args.directions_out))
        return 0

    _validate_seeds(int(args.seed), int(args.confirm_seed))
    if int(args.n_roots) < 1:
        raise ValueError(f"--n-roots must be >= 1, got {args.n_roots}")
    n_conf_roots = int(args.n_confirm_roots) if int(args.n_confirm_roots) > 0 else int(args.n_roots)
    if int(args.k_rollouts) < 1:
        raise ValueError(f"--k-rollouts must be >= 1, got {args.k_rollouts}")
    if float(args.rollout_temp) < 0.0:
        raise ValueError(f"--rollout-temp must be >= 0.0, got {args.rollout_temp}")

    if args.dry_run:
        plan: dict[str, Any] = {
            "mode": "dry_run",
            "actor_ckpt": str(args.actor_ckpt),
            "tables": str(args.tables or (_REPO_ROOT / "mahcu" / "assets")),
            "wire_version": int(args.wire_version),
            "seed": int(args.seed),
            "confirm_seed": int(args.confirm_seed),
            "n_roots_discovery": int(args.n_roots),
            "n_roots_confirm": n_conf_roots,
            "k_rollouts": int(args.k_rollouts),
            "chunk_roots": int(args.chunk_roots),
            "pair_mode": str(args.pair_mode),
            "z_thresh": float(args.z_thresh),
            "ridge_lambdas": list(RIDGE_LAMBDAS),
            "directions": list(DIRECTION_NAMES),
            "gordan_strata": list(GORDAN_STRATA),
            "json_out": str(args.json_out),
            "directions_out": str(args.directions_out),
        }
        if args.actor_ckpt:
            cfg_meta, _ = _inspect_ckpt_metadata(
                str(args.actor_ckpt),
                preset=str(args.preset),
                wire_version=int(args.wire_version),
            )
            plan["resolved_preset"] = str(cfg_meta.preset)
            plan["resolved_width"] = int(cfg_meta.width)
            plan["resolved_wire_version"] = int(cfg_meta.wire_version)
            plan["resolved_logit_softcap"] = float(cfg_meta.logit_softcap)
        print(json.dumps(_sanitize_json(plan), indent=2, allow_nan=False), flush=True)
        return 0

    if not args.actor_ckpt:
        raise ValueError("--actor-ckpt is required unless --self-test or --dry-run is set")

    t_total = time.perf_counter()
    _ensure_tpu_pkg_on_path()
    import jax
    from hydra3_tpu.safetensors_io import load_safetensors_params

    actor_cfg, ckpt_meta = _inspect_ckpt_metadata(
        str(args.actor_ckpt),
        preset=str(args.preset),
        wire_version=int(args.wire_version),
    )
    actor_params_host = load_safetensors_params(str(args.actor_ckpt), actor_cfg)
    w0_f64 = np.asarray(actor_params_host["scorer.w_out"], dtype=np.float64).reshape(-1)
    b_out_f32 = np.asarray(actor_params_host["scorer.b_out"], dtype=np.float32).reshape(-1)[:1]
    actor_params = jax.device_put(actor_params_host)

    rollout_ops, eff_backend = _resolve_tpu_kernel_ops(
        actor_cfg, kernel_backend=str(args.kernel_backend)
    )
    helpers = _make_tpu_helpers(
        actor_cfg, rollout_ops=rollout_ops, rollout_temp=float(args.rollout_temp)
    )

    disc_ds, warmup_s = _collect_split_tpu(
        split_name="discovery",
        seed=int(args.seed),
        n_roots=int(args.n_roots),
        k_rollouts=int(args.k_rollouts),
        chunk_roots=int(args.chunk_roots),
        actor_params=actor_params,
        actor_cfg=actor_cfg,
        helpers=helpers,
        w0_f64=w0_f64,
        tables_dir=str(args.tables),
        cpu_threads=int(args.cpu_threads),
        pair_mode=str(args.pair_mode),
        per_seat_draw_queues=bool(args.per_seat_draw_queues),
        max_cont_steps=int(args.max_cont_steps),
        burn_in_ticks=int(args.burn_in_ticks),
        wave_decorr_ticks=int(args.wave_decorr_ticks),
        max_collect_ticks=int(args.max_collect_ticks),
        do_warmup=True,
    )
    conf_ds, _ = _collect_split_tpu(
        split_name="confirmation",
        seed=int(args.confirm_seed),
        n_roots=n_conf_roots,
        k_rollouts=int(args.k_rollouts),
        chunk_roots=int(args.chunk_roots),
        actor_params=actor_params,
        actor_cfg=actor_cfg,
        helpers=helpers,
        w0_f64=w0_f64,
        tables_dir=str(args.tables),
        cpu_threads=int(args.cpu_threads),
        pair_mode=str(args.pair_mode),
        per_seat_draw_queues=bool(args.per_seat_draw_queues),
        max_cont_steps=int(args.max_cont_steps),
        burn_in_ticks=int(args.burn_in_ticks),
        wave_decorr_ticks=int(args.wave_decorr_ticks),
        max_collect_ticks=int(args.max_collect_ticks),
        do_warmup=False,
    )

    t_fit = time.perf_counter()
    dir_rep, npz_payload = fit_and_grade_all_directions(
        disc_ds,
        conf_ds,
        w0_f64,
        lambdas=RIDGE_LAMBDAS,
        k_folds=int(args.cv_folds),
        z_thresh=float(args.z_thresh),
        cv_seed=int(args.seed) + 4242,
    )
    ridge_s = float(time.perf_counter() - t_fit)

    t_lp = time.perf_counter()
    gordan_rep = audit_gordan_by_stratum(
        conf_ds,
        z_thresh=float(args.z_thresh),
        tol=1e-10,
        top_k_witnesses=10,
    )
    gordan_s = float(time.perf_counter() - t_lp)

    directions_path_str = ""
    if args.directions_out:
        saved_p = save_directions_npz(
            args.directions_out,
            npz_payload,
            w0_f64.astype(np.float32),
            b_out_f32,
            logit_softcap=float(actor_cfg.logit_softcap),
        )
        directions_path_str = str(saved_p)

    report = _sanitize_json(
        {
            "config": {
                "actor_ckpt": str(args.actor_ckpt),
                "preset": str(actor_cfg.preset),
                "feature_dim": int(w0_f64.shape[0]),
                "wire_version": int(actor_cfg.wire_version),
                "logit_softcap": float(actor_cfg.logit_softcap),
                "kernel_backend": eff_backend,
                "seed": int(args.seed),
                "confirm_seed": int(args.confirm_seed),
                "n_roots_discovery": int(args.n_roots),
                "n_roots_confirm": n_conf_roots,
                "k_rollouts": int(args.k_rollouts),
                "chunk_roots": int(args.chunk_roots),
                "pair_mode": str(args.pair_mode),
                "z_thresh": float(args.z_thresh),
                "cv_folds": int(args.cv_folds),
                "rollout_temp": float(args.rollout_temp),
                "per_seat_draw_queues": bool(args.per_seat_draw_queues),
                "burn_in_ticks": int(args.burn_in_ticks),
                "wave_decorr_ticks": int(args.wave_decorr_ticks),
                "ckpt_metadata_keys": sorted(ckpt_meta),
                "directions_out": directions_path_str,
            },
            "warmup_s": warmup_s,
            "ridge_cv_s": ridge_s,
            "gordan_lp_s": gordan_s,
            "total_elapsed_s": float(time.perf_counter() - t_total),
            "discovery": _split_diagnostics(disc_ds, z_thresh=float(args.z_thresh)),
            "confirmation": _split_diagnostics(conf_ds, z_thresh=float(args.z_thresh)),
            "directions": dir_rep,
            "gordan_audit": gordan_rep,
        }
    )

    _print_live_report(report)
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
