"""Offline nested legal-info vs capacity probes, SP3O critic flattening, and SCO macro audit.

Implements three zero-bloat CPU diagnostics for Hydra3 v8:
1. Report #7 s11.4-s11.5 four nested predictors (`L_6`, `N_6`, `R_6`, `R_8`) evaluated via
   K-fold quad-grouped cross-validation strictly on decision utility `V(f) = mean(y * 1{f > 0})`
   with quad-clustered paired SEs and automated allocation verdict (`READOUT_EXPRESSIVITY`,
   `TRUNK_CAPACITY_10M`, `WIRE8_FRESH_BC`, or `NO_INCREMENTAL_SIGNAL`).
2. Wave-91B #4 `SP3O` critic value-flattening diagnostic (`audit_critic_value_flattening`):
   exact OLS slope `beta_flat = Cov(Delta_v_priv, Delta_v_mc) / Var(Delta_v_mc)`, attenuation-free
   reverse calibration slope `beta_rev = Cov(Delta_v_mc, Delta_v_priv) / Var(Delta_v_priv)`,
   optional split-half IV slope `beta_iv`, cluster-robust and cluster-bootstrap SEs, R^2, mean
   bias, and within-episode variance ratio, flagging `VALUE_FLATTENING_DETECTED` only when the
   upper 95% cluster CI bound `beta_ci95_cluster[1] < threshold` without EIV MC attenuation.
3. Wave-91B #2 `SCO` on-policy public macro-state kyoku-boundary continuation probe
   (`audit_sco_macro_continuation`): ~6k-8k param 2-layer MLP (`D_macro -> 64 -> 64 -> 4`)
   trained with exact 4-rank cross-entropy via L-BFGS-B on 80% of hanchans and graded on
   held-out 20% hanchans for 4-rank CE, South 1-3 ECE, real West-4 `w4_err` (PL120), and
   kyoku-boundary variance reduction ratio (`PROMOTE_SCO` vs `HOLD_SCO`).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import t as student_t

U_PL120: np.ndarray = np.array([90.0, 50.0, -10.0, -130.0], dtype=np.float64)
DEFAULT_WIRE8_SHARE_THRESHOLD: float = 0.20
DEFAULT_TRUNK_SHARE_THRESHOLD: float = 0.25
DEFAULT_FLATTENING_THRESHOLD: float = 0.80
DEFAULT_SCO_ECE_THRESHOLD: float = 0.002
DEFAULT_SCO_W4_ERR_THRESHOLD: float = 1.5
DEFAULT_SCO_VR_THRESHOLD: float = 2.0

NestedVerdict = Literal[
    "READOUT_EXPRESSIVITY",
    "TRUNK_CAPACITY_10M",
    "WIRE8_FRESH_BC",
    "NO_INCREMENTAL_SIGNAL",
]
FlatteningVerdict = Literal[
    "VALUE_FLATTENING_DETECTED",
    "EIV_ATTENUATION_WARNING",
    "CALIBRATED",
    "DEGENERATE_MC_ZERO_VAR",
]
ScoVerdict = Literal["PROMOTE_SCO", "HOLD_SCO"]


@dataclass(frozen=True)
class ClusteredEstimate:
    """Cluster-robust point estimate, SE, and two-sided 95% confidence interval."""

    estimate: float
    se: float
    ci_lo: float
    ci_hi: float
    t_stat: float
    p_value_two_sided: float
    n_samples: int
    n_clusters: int

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "estimate": self.estimate,
            "se": self.se,
            "ci_lo": self.ci_lo,
            "ci_hi": self.ci_hi,
            "t_stat": self.t_stat,
            "p_value_two_sided": self.p_value_two_sided,
            "n_samples": self.n_samples,
            "n_clusters": self.n_clusters,
        }


@dataclass(frozen=True)
class ProbeUtilitySummary:
    """Out-of-fold decision utility summary for one nested probe predictor."""

    name: str
    input_dim: int
    utility: ClusteredEstimate
    selection_rate: float
    mean_payoff_when_selected: float

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "input_dim": self.input_dim,
            "utility": self.utility.to_summary_dict(),
            "selection_rate": self.selection_rate,
            "mean_payoff_when_selected": self.mean_payoff_when_selected,
        }


@dataclass(frozen=True)
class NestedProbesResult:
    """Report #7 s11.4-s11.5 nested probe comparison and resource allocation verdict."""

    l6: ProbeUtilitySummary
    n6: ProbeUtilitySummary
    r6: ProbeUtilitySummary
    r8: ProbeUtilitySummary
    delta_nonlinear: ClusteredEstimate
    delta_trunk: ClusteredEstimate
    delta_wire: ClusteredEstimate
    delta_total: ClusteredEstimate
    delta_r6_vs_l6: ClusteredEstimate
    delta_r8_vs_n6: ClusteredEstimate
    remaining_opportunity: float
    nonlinear_share: float
    trunk_share: float
    wire8_share: float
    sample_oracle_utility: float
    verdict: NestedVerdict
    verdict_reason: str
    qualifying_pivots: tuple[str, ...]
    n_samples: int
    n_quads: int
    n_folds: int
    hidden_dim: int
    weight_decay: float
    bregman_eps: float
    oof_scores: dict[str, np.ndarray]

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "l6": self.l6.to_summary_dict(),
            "n6": self.n6.to_summary_dict(),
            "r6": self.r6.to_summary_dict(),
            "r8": self.r8.to_summary_dict(),
            "delta_nonlinear": self.delta_nonlinear.to_summary_dict(),
            "delta_trunk": self.delta_trunk.to_summary_dict(),
            "delta_wire": self.delta_wire.to_summary_dict(),
            "delta_total": self.delta_total.to_summary_dict(),
            "delta_r6_vs_l6": self.delta_r6_vs_l6.to_summary_dict(),
            "delta_r8_vs_n6": self.delta_r8_vs_n6.to_summary_dict(),
            "remaining_opportunity": self.remaining_opportunity,
            "nonlinear_share": self.nonlinear_share,
            "trunk_share": self.trunk_share,
            "wire8_share": self.wire8_share,
            "sample_oracle_utility": self.sample_oracle_utility,
            "verdict": self.verdict,
            "verdict_reason": self.verdict_reason,
            "qualifying_pivots": list(self.qualifying_pivots),
            "n_samples": self.n_samples,
            "n_quads": self.n_quads,
            "n_folds": self.n_folds,
            "hidden_dim": self.hidden_dim,
            "weight_decay": self.weight_decay,
            "bregman_eps": self.bregman_eps,
        }


@dataclass(frozen=True)
class CriticFlatteningResult:
    """Wave-91B #4 SP3O critic transition slope and value-flattening audit."""

    beta_flat: float
    alpha_flat: float
    beta_rev: float
    beta_implied: float
    beta_iv: float | None
    mc_reliability: float | None
    beta_se_cluster: float
    beta_se_bootstrap: float
    beta_ci95_cluster: tuple[float, float]
    beta_ci95_bootstrap: tuple[float, float]
    r_squared: float
    corr: float
    mean_delta_bias: float
    mean_pre_bias: float
    mean_post_bias: float
    rmse_delta: float
    var_delta_priv: float
    var_delta_mc: float
    variance_ratio: float
    std_ratio: float
    flattening_threshold: float
    flattening_detected: bool
    eiv_attenuation_warning: bool
    verdict: FlatteningVerdict
    n_transitions: int
    n_clusters: int
    n_bootstrap: int

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "beta_flat": self.beta_flat,
            "alpha_flat": self.alpha_flat,
            "beta_rev": self.beta_rev,
            "beta_implied": self.beta_implied,
            "beta_iv": self.beta_iv,
            "mc_reliability": self.mc_reliability,
            "beta_se_cluster": self.beta_se_cluster,
            "beta_se_bootstrap": self.beta_se_bootstrap,
            "beta_ci95_cluster": list(self.beta_ci95_cluster),
            "beta_ci95_bootstrap": list(self.beta_ci95_bootstrap),
            "r_squared": self.r_squared,
            "corr": self.corr,
            "mean_delta_bias": self.mean_delta_bias,
            "mean_pre_bias": self.mean_pre_bias,
            "mean_post_bias": self.mean_post_bias,
            "rmse_delta": self.rmse_delta,
            "var_delta_priv": self.var_delta_priv,
            "var_delta_mc": self.var_delta_mc,
            "variance_ratio": self.variance_ratio,
            "std_ratio": self.std_ratio,
            "flattening_threshold": self.flattening_threshold,
            "flattening_detected": self.flattening_detected,
            "eiv_attenuation_warning": self.eiv_attenuation_warning,
            "verdict": self.verdict,
            "n_transitions": self.n_transitions,
            "n_clusters": self.n_clusters,
            "n_bootstrap": self.n_bootstrap,
        }


@dataclass(frozen=True)
class ScoMacroContinuationResult:
    """Wave-91B #2 SCO public macro-state kyoku-boundary continuation audit."""

    n_total: int
    n_train: int
    n_val: int
    n_hanchans_total: int
    n_hanchans_train: int
    n_hanchans_val: int
    n_transitions_val: int
    input_dim: int
    hidden_dim: int
    n_params: int
    train_ce_4rank: float
    val_ce_4rank: float
    baseline_ce_4rank: float
    ce_skill: float
    val_brier_4rank: float
    val_ece_all: float
    south13_ece: float
    south13_count: int
    south13_source: str
    w4_err_pl120: float
    w4_count: int
    w4_source: str
    overall_u_bias_pl120: float
    var_raw_terminal: float
    var_sco_delta: float
    vr_ratio: float
    r2_utility_end: float
    boot_orthogonality_corr: float
    converged: bool
    nit: int
    ece_threshold: float
    w4_err_threshold: float
    vr_threshold: float
    promote_sco: bool
    verdict: ScoVerdict

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "n_total": self.n_total,
            "n_train": self.n_train,
            "n_val": self.n_val,
            "n_hanchans_total": self.n_hanchans_total,
            "n_hanchans_train": self.n_hanchans_train,
            "n_hanchans_val": self.n_hanchans_val,
            "n_transitions_val": self.n_transitions_val,
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "n_params": self.n_params,
            "train_ce_4rank": self.train_ce_4rank,
            "val_ce_4rank": self.val_ce_4rank,
            "baseline_ce_4rank": self.baseline_ce_4rank,
            "ce_skill": self.ce_skill,
            "val_brier_4rank": self.val_brier_4rank,
            "val_ece_all": self.val_ece_all,
            "south13_ece": self.south13_ece,
            "south13_count": self.south13_count,
            "south13_source": self.south13_source,
            "w4_err_pl120": self.w4_err_pl120,
            "w4_count": self.w4_count,
            "w4_source": self.w4_source,
            "overall_u_bias_pl120": self.overall_u_bias_pl120,
            "var_raw_terminal": self.var_raw_terminal,
            "var_sco_delta": self.var_sco_delta,
            "vr_ratio": self.vr_ratio,
            "r2_utility_end": self.r2_utility_end,
            "boot_orthogonality_corr": self.boot_orthogonality_corr,
            "converged": self.converged,
            "nit": self.nit,
            "ece_threshold": self.ece_threshold,
            "w4_err_threshold": self.w4_err_threshold,
            "vr_threshold": self.vr_threshold,
            "promote_sco": self.promote_sco,
            "verdict": self.verdict,
        }


_BLAS_CAPPED: bool = False


def _cap_openblas_threads(num_threads: int = 1) -> None:
    """Cap loaded OpenBLAS pools to avoid 20+ thread spinlock thrashing on small CPU GEMMs."""
    global _BLAS_CAPPED
    if _BLAS_CAPPED:
        return
    _BLAS_CAPPED = True
    maps_path = Path("/proc/self/maps")
    if not maps_path.exists():
        return
    try:
        maps_text = maps_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return
    libs = sorted(
        {
            parts[-1]
            for line in maps_text.splitlines()
            if "openblas" in line.lower() and ".so" in line and (parts := line.split())
        }
    )
    for lib_path in libs:
        try:
            lib = ctypes.CDLL(lib_path)
        except OSError:
            continue
        for sym in (
            "scipy_openblas_set_num_threads64_",
            "scipy_openblas_set_num_threads",
            "openblas_set_num_threads",
        ):
            fn = getattr(lib, sym, None)
            if fn is not None:
                fn(int(num_threads))
                break


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert numpy scalars/arrays and non-finite floats into strict JSON."""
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
        f = float(obj)
        if not math.isfinite(f):
            return None
        return f
    return obj


def _silu_and_grad(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Numerically stable SiLU(z) and dSiLU/dz using C-vectorized expit."""
    sig = np.asarray(expit(z), dtype=np.float64)
    out = z * sig
    grad = sig + out * (1.0 - sig)
    return out, grad


def _bregman_loss_and_grad(
    y: np.ndarray, s: np.ndarray, eps: float
) -> tuple[np.ndarray, np.ndarray]:
    """Exact pairwise Bregman loss L_eps(y, s) and dL_eps/ds (Report #7 Theorem #146)."""
    eps2 = eps * eps
    ry = np.sqrt(y * y + eps2)
    rs = np.sqrt(s * s + eps2)
    sy_e2 = s * y + eps2
    diff = s - y
    denom_pos = rs * (ry * rs + np.maximum(sy_e2, 0.0))
    loss = np.where(
        sy_e2 >= 0.0,
        (eps2 * diff * diff) / np.maximum(denom_pos, 1.0e-300),
        ry - sy_e2 / rs,
    )
    grad_s = (eps2 * diff) / (rs * rs * rs)
    return loss, grad_s


def _standardize_train_val(
    x_train: np.ndarray,
    x_val: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit mean/std strictly on train split and transform train/val with zero-variance guard."""
    mean = np.mean(x_train, axis=0)
    std = np.std(x_train, axis=0)
    active = std > 1.0e-8
    inv_std = np.where(active, 1.0 / np.where(active, std, 1.0), 0.0)
    return (x_train - mean) * inv_std, (x_val - mean) * inv_std


def _clustered_mean_estimate(values: np.ndarray, cluster_id: np.ndarray) -> ClusteredEstimate:
    """Cluster-robust ratio-sandwich SE and Student-t 95% CI for sample mean over clusters."""
    vals = np.asarray(values, dtype=np.float64).reshape(-1)
    cid = np.asarray(cluster_id).reshape(-1)
    n = int(vals.size)
    if n == 0 or cid.size != n:
        raise ValueError(
            f"Mismatched or empty cluster inputs: values={vals.shape}, cid={cid.shape}"
        )
    _, inv = np.unique(cid, return_inverse=True)
    g = int(np.max(inv)) + 1
    if g < 2:
        raise ValueError(f"At least 2 clusters are required for clustered SE, got {g}")
    est = float(np.mean(vals))
    resid_c = np.bincount(inv, weights=vals - est, minlength=g)
    var_hat = (float(g) / float(g - 1)) * float(np.sum(resid_c * resid_c)) / float(n * n)
    se = math.sqrt(max(var_hat, 0.0))
    df = g - 1
    t_crit = float(student_t.ppf(0.975, df=df))
    if se > 1.0e-15:
        t_stat = est / se
        p_val = float(2.0 * student_t.sf(abs(t_stat), df=df))
    else:
        t_stat = 0.0 if abs(est) <= 1.0e-15 else math.copysign(1.0e9, est)
        p_val = 1.0 if abs(est) <= 1.0e-15 else 0.0
    return ClusteredEstimate(
        estimate=est,
        se=se,
        ci_lo=est - t_crit * se,
        ci_hi=est + t_crit * se,
        t_stat=t_stat,
        p_value_two_sided=p_val,
        n_samples=n,
        n_clusters=g,
    )


def _assign_group_folds(cluster_id: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """Assign each unique cluster to one of K folds with balanced sample counts."""
    uniq, inv, counts = np.unique(cluster_id, return_inverse=True, return_counts=True)
    g = int(uniq.size)
    if g < 2:
        raise ValueError(f"Need at least 2 unique quad clusters for grouped CV, got {g}")
    k = min(max(2, int(n_folds)), g)
    rng = np.random.default_rng(seed)
    order = rng.permutation(g)
    # Sort descending by cluster size after random tie-breaking for balanced folds.
    order = order[np.argsort(-counts[order], kind="stable")]
    fold_sizes = np.zeros((k,), dtype=np.int64)
    cluster_fold = np.empty((g,), dtype=np.int64)
    for c_idx in order:
        f = int(np.argmin(fold_sizes))
        cluster_fold[c_idx] = f
        fold_sizes[f] += int(counts[c_idx])
    return cluster_fold[inv]


def _fit_linear_probe(
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    weight_decay: float,
    bregman_eps: float,
    loss_mode: Literal["bregman", "ridge"] = "bregman",
    max_iter: int = 80,
) -> tuple[np.ndarray, float]:
    """Fit ridge-initialized linear readout under pairwise Bregman or ridge loss."""
    n, d = x_train.shape
    x_aug = np.concatenate([x_train, np.ones((n, 1), dtype=np.float64)], axis=1)
    gram = (x_aug.T @ x_aug) / float(n)
    pen = np.full((d + 1,), float(weight_decay), dtype=np.float64)
    pen[d] = 0.0
    gram[np.diag_indices(d + 1)] += pen + 1.0e-9
    rhs = (x_aug.T @ y_train) / float(n)
    try:
        theta0 = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        theta0, _, _, _ = np.linalg.lstsq(gram, rhs, rcond=None)
    if loss_mode == "ridge":
        return np.asarray(theta0[:d], dtype=np.float64), float(theta0[d])

    inv_n = 1.0 / float(n)
    wd = float(weight_decay)

    def obj_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w = theta[:d]
        b = float(theta[d])
        s = x_train @ w + b
        loss, ds = _bregman_loss_and_grad(y_train, s, bregman_eps)
        val = float(np.mean(loss)) + 0.5 * wd * float(np.dot(w, w))
        ds_mean = ds * inv_n
        grad = np.empty((d + 1,), dtype=np.float64)
        grad[:d] = x_train.T @ ds_mean + wd * w
        grad[d] = float(np.sum(ds_mean))
        return val, grad

    res = minimize(
        obj_and_grad,
        np.asarray(theta0, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": int(max_iter), "maxcor": 5, "ftol": 1.0e-8, "gtol": 1.0e-5},
    )
    th = np.asarray(res.x, dtype=np.float64)
    return th[:d], float(th[d])


def _unpack_mlp1(
    theta: np.ndarray, d: int, h: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    n_w1 = d * h
    w1 = theta[:n_w1].reshape(d, h)
    b1 = theta[n_w1 : n_w1 + h]
    w2 = theta[n_w1 + h : n_w1 + 2 * h]
    b2 = float(theta[n_w1 + 2 * h])
    return w1, b1, w2, b2


def _mlp1_loss_and_grad(
    theta: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    *,
    h: int,
    weight_decay: float,
    bregman_eps: float | None,
) -> tuple[float, np.ndarray]:
    """Exact objective and gradient for D -> H -> 1 SiLU probe (MSE or pairwise Bregman)."""
    n, d = x.shape
    w1, b1, w2, b2 = _unpack_mlp1(theta, d, h)
    a1 = x @ w1 + b1
    h1, dsilu1 = _silu_and_grad(a1)
    s = h1 @ w2 + b2
    inv_n = 1.0 / float(n)
    if bregman_eps is None:
        diff = s - y
        data_loss = 0.5 * float(np.mean(diff * diff))
        ds = diff * inv_n
    else:
        loss, d_s = _bregman_loss_and_grad(y, s, bregman_eps)
        data_loss = float(np.mean(loss))
        ds = d_s * inv_n

    reg = 0.5 * weight_decay * (float(np.sum(w1 * w1)) + float(np.dot(w2, w2)))
    dw2 = h1.T @ ds + weight_decay * w2
    db2 = float(np.sum(ds))
    da1 = (ds[:, None] * w2[None, :]) * dsilu1
    dw1 = x.T @ da1 + weight_decay * w1
    db1 = np.sum(da1, axis=0)

    grad = np.empty_like(theta)
    n_w1 = d * h
    grad[:n_w1] = dw1.reshape(-1)
    grad[n_w1 : n_w1 + h] = db1
    grad[n_w1 + h : n_w1 + 2 * h] = dw2
    grad[n_w1 + 2 * h] = db2
    return data_loss + reg, grad


def _predict_mlp1(theta: np.ndarray, x: np.ndarray, h: int) -> np.ndarray:
    _, d = x.shape
    w1, b1, w2, b2 = _unpack_mlp1(theta, d, h)
    h1, _ = _silu_and_grad(x @ w1 + b1)
    return np.asarray(h1 @ w2 + b2, dtype=np.float64)


def _fit_mlp1_probe(
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    hidden_dim: int,
    weight_decay: float,
    bregman_eps: float,
    loss_mode: Literal["bregman", "mse"] = "bregman",
    max_iter: int = 80,
    seed: int = 0,
) -> np.ndarray:
    """Fit compact D -> H -> 1 SiLU probe via MSE warm-start + L-BFGS-B Bregman refinement."""
    _, d = x_train.shape
    h = int(hidden_dim)
    rng = np.random.default_rng(seed)
    w1_scale = math.sqrt(2.0 / float(max(1, d + h)))
    w2_scale = math.sqrt(1.0 / float(max(1, h)))
    n_params = d * h + 2 * h + 1
    theta0 = np.zeros((n_params,), dtype=np.float64)
    theta0[: d * h] = rng.normal(0.0, w1_scale, size=(d * h,))
    theta0[d * h + h : d * h + 2 * h] = rng.normal(0.0, w2_scale, size=(h,))
    theta0[-1] = float(np.mean(y_train))

    # Stage 1: MSE warm-start puts scores in the mean-consistent basin before redescending Bregman.
    warm_iters = max(10, int(max_iter // 3)) if loss_mode == "bregman" else int(max_iter)
    res1 = minimize(
        lambda th: _mlp1_loss_and_grad(
            th, x_train, y_train, h=h, weight_decay=weight_decay, bregman_eps=None
        ),
        theta0,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": warm_iters, "maxcor": 5, "ftol": 1.0e-7, "gtol": 1.0e-5},
    )
    theta = np.asarray(res1.x, dtype=np.float64)
    if loss_mode == "mse":
        return theta

    res2 = minimize(
        lambda th: _mlp1_loss_and_grad(
            th, x_train, y_train, h=h, weight_decay=weight_decay, bregman_eps=bregman_eps
        ),
        theta,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": int(max_iter), "maxcor": 5, "ftol": 1.0e-8, "gtol": 1.0e-5},
    )
    return np.asarray(res2.x, dtype=np.float64)


@dataclass(frozen=True)
class _NestedVerdictSummary:
    delta_nonlinear: ClusteredEstimate
    delta_trunk: ClusteredEstimate
    delta_wire: ClusteredEstimate
    delta_total: ClusteredEstimate
    delta_r6_vs_l6: ClusteredEstimate
    delta_r8_vs_n6: ClusteredEstimate
    remaining_opportunity: float
    nonlinear_share: float
    trunk_share: float
    wire8_share: float
    verdict: NestedVerdict
    verdict_reason: str
    qualifying_pivots: tuple[str, ...]


def _decide_nested_probes_verdict(
    u_l6: np.ndarray,
    u_n6: np.ndarray,
    u_r6: np.ndarray,
    u_r8: np.ndarray,
    quad_id: np.ndarray,
    *,
    wire8_share_threshold: float = DEFAULT_WIRE8_SHARE_THRESHOLD,
    trunk_share_threshold: float = DEFAULT_TRUNK_SHARE_THRESHOLD,
) -> _NestedVerdictSummary:
    """Compute paired cluster-robust deltas and Report #7 s11.5 allocation verdict."""
    d_nl = _clustered_mean_estimate(u_n6 - u_l6, quad_id)
    d_tr = _clustered_mean_estimate(u_r6 - u_n6, quad_id)
    d_w8 = _clustered_mean_estimate(u_r8 - u_r6, quad_id)
    d_tot = _clustered_mean_estimate(u_r8 - u_l6, quad_id)
    d_r6_l6 = _clustered_mean_estimate(u_r6 - u_l6, quad_id)
    d_r8_n6 = _clustered_mean_estimate(u_r8 - u_n6, quad_id)

    # Cap incremental shares by net gain over all earlier predecessors to prevent overfit-rebound inflation.
    nl_eff = max(d_nl.estimate, 0.0)
    tr_eff = max(min(d_tr.estimate, d_r6_l6.estimate), 0.0)
    w8_eff = max(min(d_w8.estimate, d_r8_n6.estimate, d_tot.estimate), 0.0)
    pos_sum = nl_eff + tr_eff + w8_eff
    rem_opp = max(d_tot.estimate, pos_sum)
    if rem_opp > 1.0e-12:
        nl_share = nl_eff / rem_opp
        tr_share = tr_eff / rem_opp
        w8_share = w8_eff / rem_opp
    else:
        nl_share = 0.0
        tr_share = 0.0
        w8_share = 0.0

    # Require positive 95% LCB over ALL predecessors so an overfitted R_6/N_6 rebound cannot fake a win.
    sig_nl = d_nl.ci_lo > 0.0
    sig_tr = (d_tr.ci_lo > 0.0) and (d_r6_l6.ci_lo > 0.0)
    sig_w8 = (d_w8.ci_lo > 0.0) and (d_tot.ci_lo > 0.0) and (d_r8_n6.ci_lo > 0.0)

    qualifying: list[str] = []
    if sig_w8 and w8_share >= float(wire8_share_threshold):
        qualifying.append("WIRE8_FRESH_BC")
    if sig_tr:
        qualifying.append("TRUNK_CAPACITY_10M")
    if sig_nl:
        qualifying.append("READOUT_EXPRESSIVITY")

    # Report #7 s11.5 allocation rule: Wire-8 BC if significant over R_6, N_6, L_6 and >= 20% share;
    # else 10-14M trunk if R_6 beats both N_6 and L_6 and is not dominated by readout expressivity;
    # else readout expressivity if N_6 beats L_6; else no incremental signal.
    verdict: NestedVerdict
    if sig_w8 and w8_share >= float(wire8_share_threshold):
        verdict = "WIRE8_FRESH_BC"
        reason = (
            f"Delta_wire={d_w8.estimate:+.4f} (95% LCB {d_w8.ci_lo:+.4f} > 0; "
            f"vs L_6 LCB {d_tot.ci_lo:+.4f} > 0, vs N_6 LCB {d_r8_n6.ci_lo:+.4f} > 0) captures "
            f"{100.0 * w8_share:.1f}% >= {100.0 * wire8_share_threshold:.0f}% of remaining opportunity."
        )
    elif sig_tr and (not sig_nl or tr_eff >= float(trunk_share_threshold) * (nl_eff + tr_eff)):
        verdict = "TRUNK_CAPACITY_10M"
        reason = (
            f"Delta_trunk={d_tr.estimate:+.4f} (95% LCB {d_tr.ci_lo:+.4f} > 0; "
            f"vs L_6 LCB {d_r6_l6.ci_lo:+.4f} > 0) confirms "
            f"usable Wire-6 signal lost by the frozen trunk ({100.0 * tr_share:.1f}% share)."
        )
    elif sig_nl:
        verdict = "READOUT_EXPRESSIVITY"
        reason = (
            f"Delta_nonlinear={d_nl.estimate:+.4f} (95% LCB {d_nl.ci_lo:+.4f} > 0) recovers "
            f"signal inside the frozen trunk ({100.0 * nl_share:.1f}% share) without extra inputs."
        )
    else:
        verdict = "NO_INCREMENTAL_SIGNAL"
        reason = (
            "No nested probe achieves a positive 95% lower confidence bound over its predecessors."
        )

    return _NestedVerdictSummary(
        delta_nonlinear=d_nl,
        delta_trunk=d_tr,
        delta_wire=d_w8,
        delta_total=d_tot,
        delta_r6_vs_l6=d_r6_l6,
        delta_r8_vs_n6=d_r8_n6,
        remaining_opportunity=float(rem_opp),
        nonlinear_share=float(nl_share),
        trunk_share=float(tr_share),
        wire8_share=float(w8_share),
        verdict=verdict,
        verdict_reason=reason,
        qualifying_pivots=tuple(qualifying),
    )


def run_nested_probes(
    h_diff: np.ndarray,
    raw_w6_diff: np.ndarray,
    raw_w8_diff: np.ndarray,
    y: np.ndarray,
    quad_id: np.ndarray,
    *,
    n_folds: int = 5,
    hidden_dim: int = 64,
    weight_decay: float = 2.0e-2,
    linear_weight_decay: float | None = None,
    bregman_eps: float = 0.5,
    loss_mode: Literal["bregman", "mse"] = "bregman",
    raw_w8_includes_w6: bool = True,
    wire8_share_threshold: float = DEFAULT_WIRE8_SHARE_THRESHOLD,
    trunk_share_threshold: float = DEFAULT_TRUNK_SHARE_THRESHOLD,
    max_iter: int = 80,
    seed: int = 0,
) -> NestedProbesResult:
    """Run Report #7 s11.4-s11.5 nested probes (`L_6`, `N_6`, `R_6`, `R_8`) with quad-grouped CV."""
    _cap_openblas_threads(1)
    h_arr = np.asarray(h_diff, dtype=np.float64)
    w6_arr = np.asarray(raw_w6_diff, dtype=np.float64)
    w8_arr = np.asarray(raw_w8_diff, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    q_arr = np.asarray(quad_id).reshape(-1)

    if h_arr.ndim != 2 or w6_arr.ndim != 2 or w8_arr.ndim != 2:
        raise ValueError(
            f"Feature matrices must be 2D, got h={h_arr.shape}, w6={w6_arr.shape}, w8={w8_arr.shape}"
        )
    n = int(y_arr.size)
    if not (h_arr.shape[0] == w6_arr.shape[0] == w8_arr.shape[0] == q_arr.size == n):
        raise ValueError("All inputs must share leading sample dimension N")
    if n < 4:
        raise ValueError(f"Need at least 4 samples, got {n}")
    if not (
        np.all(np.isfinite(h_arr))
        and np.all(np.isfinite(w6_arr))
        and np.all(np.isfinite(w8_arr))
        and np.all(np.isfinite(y_arr))
    ):
        raise ValueError("All feature matrices and payoffs y must be finite")
    if hidden_dim < 1 or weight_decay < 0.0 or bregman_eps <= 0.0:
        raise ValueError("Require hidden_dim >= 1, weight_decay >= 0, bregman_eps > 0")

    x_l6 = h_arr
    x_n6 = h_arr
    x_r6 = np.concatenate([h_arr, w6_arr], axis=1)
    x_r8 = (
        np.concatenate([h_arr, w8_arr], axis=1)
        if raw_w8_includes_w6
        else np.concatenate([h_arr, w6_arr, w8_arr], axis=1)
    )

    folds = _assign_group_folds(q_arr, n_folds=n_folds, seed=seed)
    k_eff = int(np.max(folds)) + 1
    wd_lin = float(weight_decay if linear_weight_decay is None else linear_weight_decay)
    lin_loss: Literal["bregman", "ridge"] = "bregman" if loss_mode == "bregman" else "ridge"

    oof_l6 = np.zeros((n,), dtype=np.float64)
    oof_n6 = np.zeros((n,), dtype=np.float64)
    oof_r6 = np.zeros((n,), dtype=np.float64)
    oof_r8 = np.zeros((n,), dtype=np.float64)

    for fold in range(k_eff):
        val_mask = folds == fold
        tr_mask = ~val_mask
        y_tr_raw = y_arr[tr_mask]
        y_scale = float(np.std(y_tr_raw))
        if y_scale <= 1.0e-12:
            y_scale = 1.0
        y_tr = y_tr_raw / y_scale

        x_l6_tr, x_l6_va = _standardize_train_val(x_l6[tr_mask], x_l6[val_mask])
        w_lin, b_lin = _fit_linear_probe(
            x_l6_tr,
            y_tr,
            weight_decay=wd_lin,
            bregman_eps=bregman_eps,
            loss_mode=lin_loss,
            max_iter=max_iter,
        )
        oof_l6[val_mask] = (x_l6_va @ w_lin + b_lin) * y_scale

        # Matched MLP probes share identical hidden size, activation, weight decay, and optimizer.
        for offset, (x_full, oof_out) in enumerate(
            ((x_n6, oof_n6), (x_r6, oof_r6), (x_r8, oof_r8))
        ):
            x_tr, x_va = _standardize_train_val(x_full[tr_mask], x_full[val_mask])
            theta = _fit_mlp1_probe(
                x_tr,
                y_tr,
                hidden_dim=hidden_dim,
                weight_decay=weight_decay,
                bregman_eps=bregman_eps,
                loss_mode=loss_mode,
                max_iter=max_iter,
                seed=int(seed) + 1009 * fold + 37 * offset,
            )
            oof_out[val_mask] = _predict_mlp1(theta, x_va, hidden_dim) * y_scale

    def _grade_probe(
        name: str, x_dim: int, scores: np.ndarray
    ) -> tuple[ProbeUtilitySummary, np.ndarray]:
        selected = scores > 0.0
        util_vec = np.where(selected, y_arr, 0.0)
        est = _clustered_mean_estimate(util_vec, q_arr)
        sel_rate = float(np.mean(selected))
        mean_sel = float(np.mean(y_arr[selected])) if np.any(selected) else 0.0
        return (
            ProbeUtilitySummary(
                name=name,
                input_dim=x_dim,
                utility=est,
                selection_rate=sel_rate,
                mean_payoff_when_selected=mean_sel,
            ),
            util_vec,
        )

    s_l6, u_l6 = _grade_probe("L_6", int(x_l6.shape[1]), oof_l6)
    s_n6, u_n6 = _grade_probe("N_6", int(x_n6.shape[1]), oof_n6)
    s_r6, u_r6 = _grade_probe("R_6", int(x_r6.shape[1]), oof_r6)
    s_r8, u_r8 = _grade_probe("R_8", int(x_r8.shape[1]), oof_r8)

    dec = _decide_nested_probes_verdict(
        u_l6,
        u_n6,
        u_r6,
        u_r8,
        q_arr,
        wire8_share_threshold=wire8_share_threshold,
        trunk_share_threshold=trunk_share_threshold,
    )

    return NestedProbesResult(
        l6=s_l6,
        n6=s_n6,
        r6=s_r6,
        r8=s_r8,
        delta_nonlinear=dec.delta_nonlinear,
        delta_trunk=dec.delta_trunk,
        delta_wire=dec.delta_wire,
        delta_total=dec.delta_total,
        delta_r6_vs_l6=dec.delta_r6_vs_l6,
        delta_r8_vs_n6=dec.delta_r8_vs_n6,
        remaining_opportunity=dec.remaining_opportunity,
        nonlinear_share=dec.nonlinear_share,
        trunk_share=dec.trunk_share,
        wire8_share=dec.wire8_share,
        sample_oracle_utility=float(np.mean(np.maximum(y_arr, 0.0))),
        verdict=dec.verdict,
        verdict_reason=dec.verdict_reason,
        qualifying_pivots=dec.qualifying_pivots,
        n_samples=n,
        n_quads=s_l6.utility.n_clusters,
        n_folds=k_eff,
        hidden_dim=int(hidden_dim),
        weight_decay=float(weight_decay),
        bregman_eps=float(bregman_eps),
        oof_scores={"L_6": oof_l6, "N_6": oof_n6, "R_6": oof_r6, "R_8": oof_r8},
    )


nested_probes = run_nested_probes


def audit_critic_value_flattening(
    v_pre: np.ndarray,
    v_post: np.ndarray,
    v_mc_pre: np.ndarray,
    v_mc_post: np.ndarray,
    *,
    cluster_id: np.ndarray | None = None,
    v_mc_a: np.ndarray | None = None,
    v_mc_b: np.ndarray | None = None,
    flattening_threshold: float = DEFAULT_FLATTENING_THRESHOLD,
    n_bootstrap: int = 500,
    seed: int = 0,
) -> CriticFlatteningResult:
    """Audit SP3O critic value flattening with EIV-safe reverse calibration and cluster-CI gating.

    Optional `v_mc_a` and `v_mc_b` supply two independent split-half MC transition-delta
    estimates (shape `[N]`) for instrumental-variables de-attenuation (`beta_iv`).
    """
    vp0 = np.asarray(v_pre, dtype=np.float64).reshape(-1)
    vp1 = np.asarray(v_post, dtype=np.float64).reshape(-1)
    vm0 = np.asarray(v_mc_pre, dtype=np.float64).reshape(-1)
    vm1 = np.asarray(v_mc_post, dtype=np.float64).reshape(-1)
    n = int(vp0.size)
    if not (vp1.size == vm0.size == vm1.size == n):
        raise ValueError("v_pre, v_post, v_mc_pre, and v_mc_post must have identical lengths")
    if n < 3:
        raise ValueError(f"Need at least 3 transitions for OLS slope SE, got {n}")
    if not (
        np.all(np.isfinite(vp0))
        and np.all(np.isfinite(vp1))
        and np.all(np.isfinite(vm0))
        and np.all(np.isfinite(vm1))
    ):
        raise ValueError("Critic and MC value arrays must be finite")

    if (v_mc_a is None) != (v_mc_b is None):
        raise ValueError("v_mc_a and v_mc_b must both be provided or both omitted")
    vm_a = None if v_mc_a is None else np.asarray(v_mc_a, dtype=np.float64).reshape(-1)
    vm_b = None if v_mc_b is None else np.asarray(v_mc_b, dtype=np.float64).reshape(-1)
    if vm_a is not None and vm_b is not None:
        if vm_a.size != n or vm_b.size != n:
            raise ValueError(
                f"Split-half MC arrays must match length {n}, got {vm_a.size} and {vm_b.size}"
            )
        if not (np.all(np.isfinite(vm_a)) and np.all(np.isfinite(vm_b))):
            raise ValueError("Split-half MC arrays v_mc_a and v_mc_b must be finite")

    if cluster_id is None:
        cid = np.arange(n, dtype=np.int64)
    else:
        cid = np.asarray(cluster_id).reshape(-1)
        if cid.size != n:
            raise ValueError(f"cluster_id length {cid.size} != transition count {n}")

    _, inv = np.unique(cid, return_inverse=True)
    g = int(np.max(inv)) + 1

    dv_priv = vp1 - vp0
    dv_mc = vm1 - vm0
    mu_p = float(np.mean(dv_priv))
    mu_m = float(np.mean(dv_mc))
    dp = dv_priv - mu_p
    dm = dv_mc - mu_m

    ss_m = float(np.dot(dm, dm))
    ss_p = float(np.dot(dp, dp))
    ss_pm = float(np.dot(dp, dm))
    var_mc = ss_m / float(n - 1)
    var_priv = ss_p / float(n - 1)
    n_boot = max(20, int(n_bootstrap))
    mean_delta_bias = float(np.mean(dv_priv - dv_mc))
    mean_pre_bias = float(np.mean(vp0 - vm0))
    mean_post_bias = float(np.mean(vp1 - vm1))
    rmse_delta = float(math.sqrt(float(np.mean((dv_priv - dv_mc) ** 2))))

    if var_mc <= 1.0e-12:
        nan = float("nan")
        return CriticFlatteningResult(
            beta_flat=nan,
            alpha_flat=nan,
            beta_rev=nan,
            beta_implied=nan,
            beta_iv=None,
            mc_reliability=None,
            beta_se_cluster=nan,
            beta_se_bootstrap=nan,
            beta_ci95_cluster=(nan, nan),
            beta_ci95_bootstrap=(nan, nan),
            r_squared=0.0,
            corr=0.0,
            mean_delta_bias=mean_delta_bias,
            mean_pre_bias=mean_pre_bias,
            mean_post_bias=mean_post_bias,
            rmse_delta=rmse_delta,
            var_delta_priv=float(var_priv),
            var_delta_mc=float(var_mc),
            variance_ratio=nan,
            std_ratio=nan,
            flattening_threshold=float(flattening_threshold),
            flattening_detected=False,
            eiv_attenuation_warning=False,
            verdict="DEGENERATE_MC_ZERO_VAR",
            n_transitions=n,
            n_clusters=g,
            n_bootstrap=n_boot,
        )

    if g < 2:
        raise ValueError(f"Need at least 2 clusters for slope SE, got {g}")

    beta_flat = ss_pm / ss_m
    alpha_flat = mu_p - beta_flat * mu_m
    resid = dv_priv - (alpha_flat + beta_flat * dv_mc)

    # Reverse calibration slope Cov(dv_mc, dv_priv) / Var(dv_priv) is free of MC EIV attenuation.
    if var_priv > 1.0e-12:
        beta_rev = ss_pm / ss_p
        beta_implied = (1.0 / beta_rev) if beta_rev > 1.0e-9 else float("nan")
    else:
        beta_rev = float("nan")
        beta_implied = float("nan")

    beta_iv: float | None = None
    mc_reliability: float | None = None
    if vm_a is not None and vm_b is not None:
        da = vm_a - float(np.mean(vm_a))
        db = vm_b - float(np.mean(vm_b))
        cov_ab = float(np.dot(da, db)) / float(n - 1)
        mc_reliability = float(cov_ab / var_mc)
        if cov_ab > 1.0e-12:
            cov_p_ab = float(np.dot(dp, 0.5 * (da + db))) / float(n - 1)
            beta_iv = float(cov_p_ab / cov_ab)
        else:
            beta_iv = float("nan")

    if ss_p > 1.0e-18:
        r_squared = float(np.clip(1.0 - float(np.dot(resid, resid)) / ss_p, 0.0, 1.0))
        corr = float(np.clip(ss_pm / math.sqrt(ss_p * ss_m), -1.0, 1.0))
    else:
        r_squared = 0.0
        corr = 0.0

    # CR1 cluster-robust sandwich SE for OLS slope.
    score_c = np.bincount(inv, weights=dm * resid, minlength=g)
    dof_scale = (float(g) / float(g - 1)) * (float(n - 1) / float(n - 2))
    var_beta_cluster = dof_scale * float(np.sum(score_c * score_c)) / (ss_m * ss_m)
    se_cluster = math.sqrt(max(var_beta_cluster, 0.0))
    t_crit = float(student_t.ppf(0.975, df=g - 1))
    ci_cluster = (beta_flat - t_crit * se_cluster, beta_flat + t_crit * se_cluster)

    # Exact cluster bootstrap via additive cluster sufficient statistics (O(B * G)).
    c_n = np.bincount(inv, minlength=g).astype(np.float64)
    c_x = np.bincount(inv, weights=dv_mc, minlength=g)
    c_y = np.bincount(inv, weights=dv_priv, minlength=g)
    c_xx = np.bincount(inv, weights=dv_mc * dv_mc, minlength=g)
    c_xy = np.bincount(inv, weights=dv_mc * dv_priv, minlength=g)
    stats_mat = np.column_stack([c_n, c_x, c_y, c_xx, c_xy])

    rng = np.random.default_rng(seed)
    weights = rng.multinomial(g, np.full((g,), 1.0 / float(g), dtype=np.float64), size=n_boot)
    b_stats = weights @ stats_mat
    b_n = np.maximum(b_stats[:, 0], 1.0)
    b_sxx = b_stats[:, 3] - (b_stats[:, 1] * b_stats[:, 1]) / b_n
    b_sxy = b_stats[:, 4] - (b_stats[:, 1] * b_stats[:, 2]) / b_n
    valid = b_sxx > 1.0e-18
    if np.any(valid):
        b_slopes = b_sxy[valid] / b_sxx[valid]
        se_boot = float(np.std(b_slopes, ddof=1)) if b_slopes.size > 1 else se_cluster
        ci_boot = (
            float(np.quantile(b_slopes, 0.025)),
            float(np.quantile(b_slopes, 0.975)),
        )
    else:
        se_boot = se_cluster
        ci_boot = ci_cluster

    vr = var_priv / var_mc
    thresh = float(flattening_threshold)
    inv_thresh = (1.0 / thresh) if thresh > 1.0e-12 else float("inf")
    rev_no_flattening = math.isfinite(beta_rev) and (1.0e-9 < beta_rev <= inv_thresh)
    if beta_iv is not None and math.isfinite(beta_iv):
        attenuation_warning = bool((beta_flat < thresh) and (beta_iv >= thresh))
    else:
        attenuation_warning = bool((beta_flat < thresh) and rev_no_flattening)

    # Gate VALUE_FLATTENING_DETECTED strictly on upper 95% cluster-CI bound without EIV attenuation.
    detected = bool((ci_cluster[1] < thresh) and not attenuation_warning)
    verdict: FlatteningVerdict
    if detected:
        verdict = "VALUE_FLATTENING_DETECTED"
    elif attenuation_warning:
        verdict = "EIV_ATTENUATION_WARNING"
    else:
        verdict = "CALIBRATED"

    return CriticFlatteningResult(
        beta_flat=float(beta_flat),
        alpha_flat=float(alpha_flat),
        beta_rev=float(beta_rev),
        beta_implied=float(beta_implied),
        beta_iv=beta_iv,
        mc_reliability=mc_reliability,
        beta_se_cluster=float(se_cluster),
        beta_se_bootstrap=float(se_boot),
        beta_ci95_cluster=ci_cluster,
        beta_ci95_bootstrap=ci_boot,
        r_squared=r_squared,
        corr=corr,
        mean_delta_bias=mean_delta_bias,
        mean_pre_bias=mean_pre_bias,
        mean_post_bias=mean_post_bias,
        rmse_delta=rmse_delta,
        var_delta_priv=float(var_priv),
        var_delta_mc=float(var_mc),
        variance_ratio=float(vr),
        std_ratio=float(math.sqrt(max(vr, 0.0))),
        flattening_threshold=thresh,
        flattening_detected=detected,
        eiv_attenuation_warning=attenuation_warning,
        verdict=verdict,
        n_transitions=n,
        n_clusters=g,
        n_bootstrap=n_boot,
    )


def _unpack_mlp2(
    theta: np.ndarray, d: int, h: int, n_out: int = 4
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    i0 = d * h
    i1 = i0 + h
    i2 = i1 + h * h
    i3 = i2 + h
    i4 = i3 + h * n_out
    w1 = theta[:i0].reshape(d, h)
    b1 = theta[i0:i1]
    w2 = theta[i1:i2].reshape(h, h)
    b2 = theta[i2:i3]
    w3 = theta[i3:i4].reshape(h, n_out)
    b3 = theta[i4 : i4 + n_out]
    return w1, b1, w2, b2, w3, b3


def _mlp2_ce_loss_and_grad(
    theta: np.ndarray,
    x: np.ndarray,
    rank4: np.ndarray,
    *,
    h: int,
    weight_decay: float,
) -> tuple[float, np.ndarray]:
    """Exact 4-rank cross-entropy + L2 decay objective and gradient for D -> H -> H -> 4 SiLU."""
    n, d = x.shape
    w1, b1, w2, b2, w3, b3 = _unpack_mlp2(theta, d, h, 4)
    a1 = x @ w1 + b1
    h1, ds1 = _silu_and_grad(a1)
    a2 = h1 @ w2 + b2
    h2, ds2 = _silu_and_grad(a2)
    logits = h2 @ w3 + b3
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_s = np.exp(shifted)
    sum_e = np.sum(exp_s, axis=1, keepdims=True)
    p = exp_s / sum_e

    ar = np.arange(n, dtype=np.int64)
    ce = float(-np.mean(shifted[ar, rank4] - np.log(sum_e[:, 0])))
    reg = (
        0.5
        * weight_decay
        * (float(np.sum(w1 * w1)) + float(np.sum(w2 * w2)) + float(np.sum(w3 * w3)))
    )

    dlogits = p
    dlogits[ar, rank4] -= 1.0
    dlogits *= 1.0 / float(n)

    dw3 = h2.T @ dlogits + weight_decay * w3
    db3 = np.sum(dlogits, axis=0)
    da2 = (dlogits @ w3.T) * ds2
    dw2 = h1.T @ da2 + weight_decay * w2
    db2 = np.sum(da2, axis=0)
    da1 = (da2 @ w2.T) * ds1
    dw1 = x.T @ da1 + weight_decay * w1
    db1 = np.sum(da1, axis=0)

    grad = np.concatenate([dw1.reshape(-1), db1, dw2.reshape(-1), db2, dw3.reshape(-1), db3])
    return ce + reg, grad


def _predict_mlp2_probs(theta: np.ndarray, x: np.ndarray, h: int) -> np.ndarray:
    _, d = x.shape
    w1, b1, w2, b2, w3, b3 = _unpack_mlp2(theta, d, h, 4)
    h1, _ = _silu_and_grad(x @ w1 + b1)
    h2, _ = _silu_and_grad(h1 @ w2 + b2)
    logits = h2 @ w3 + b3
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_s = np.exp(shifted)
    return np.asarray(exp_s / np.sum(exp_s, axis=1, keepdims=True), dtype=np.float64)


def _marginal_ece_4rank(probs: np.ndarray, rank4: np.ndarray, ece_bins: int = 10) -> float:
    """Compute 10-bin marginal ECE matching train_h3grp2_v72.py."""
    n = int(rank4.size)
    if n == 0:
        return float("nan")
    oh = np.zeros((n, 4), dtype=np.float64)
    oh[np.arange(n, dtype=np.int64), rank4] = 1.0
    p_flat = probs.reshape(-1)
    y_flat = oh.reshape(-1)
    edges = np.linspace(0.0, 1.0, int(ece_bins) + 1)
    ece = 0.0
    n_tot = float(p_flat.size)
    for bi in range(int(ece_bins)):
        lo, hi = float(edges[bi]), float(edges[bi + 1])
        in_bin = (p_flat >= lo) & (p_flat <= hi if bi == int(ece_bins) - 1 else p_flat < hi)
        cnt = int(np.sum(in_bin))
        if cnt > 0:
            ece += (float(cnt) / n_tot) * abs(
                float(np.mean(p_flat[in_bin])) - float(np.mean(y_flat[in_bin]))
            )
    return float(ece)


def _utility_calibration_error(
    u_pred: np.ndarray,
    u_true: np.ndarray,
    *,
    rel_seat: np.ndarray | None = None,
    ece_bins: int = 10,
) -> float:
    """Compute PL120 utility calibration error immune to 4-seat zero-sum cancellation."""
    up = np.asarray(u_pred, dtype=np.float64).reshape(-1)
    ut = np.asarray(u_true, dtype=np.float64).reshape(-1)
    n = int(up.size)
    if n == 0:
        return float("nan")
    diff = up - ut
    if rel_seat is not None:
        rs = np.asarray(rel_seat, dtype=np.int64).reshape(-1)
        seat_errs = [abs(float(np.mean(diff[rs == s]))) for s in np.unique(rs)]
        return float(max(seat_errs))
    if n == 1 or float(np.std(up)) <= 1.0e-12:
        return float(np.mean(np.abs(diff)))
    uniq_u = np.unique(up)
    n_bins = min(max(2, int(ece_bins)), max(2, n // 32))
    if uniq_u.size <= n_bins:
        return float(
            sum(
                (float(np.sum(up == v)) / float(n)) * abs(float(np.mean(diff[up == v])))
                for v in uniq_u
            )
        )
    edges = np.unique(np.quantile(up, np.linspace(0.0, 1.0, n_bins + 1)))
    if edges.size < 3:
        lo_edge = float(edges[0])
        m_lo = up == lo_edge
        if np.any(m_lo) and np.any(~m_lo):
            n_lo = float(np.sum(m_lo))
            return (n_lo / float(n)) * abs(float(np.mean(diff[m_lo]))) + (
                (float(n) - n_lo) / float(n)
            ) * abs(float(np.mean(diff[~m_lo])))
        return float(np.mean(np.abs(diff)))
    u_ece = 0.0
    n_tot = float(n)
    for bi in range(int(edges.size) - 1):
        lo, hi = float(edges[bi]), float(edges[bi + 1])
        in_bin = (up >= lo) & (up <= hi if bi == int(edges.size) - 2 else up < hi)
        cnt = int(np.sum(in_bin))
        if cnt > 0:
            u_ece += (float(cnt) / n_tot) * abs(float(np.mean(diff[in_bin])))
    return float(u_ece)


def _extract_val_transition_pairs(
    val_indices: np.ndarray,
    hanchan_id: np.ndarray,
    *,
    rank4: np.ndarray | None = None,
    seat_id: np.ndarray | None,
    kyoku_seq: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build consecutive `(start_idx, end_idx)` kyoku-boundary pairs within held-out hanchans."""
    starts: list[int] = []
    ends: list[int] = []
    groups: dict[tuple[int, int], list[int]] = {}
    for idx in val_indices:
        i = int(idx)
        key = (int(hanchan_id[i]), 0 if seat_id is None else int(seat_id[i]))
        groups.setdefault(key, []).append(i)
    for (hc, seat), idxs in groups.items():
        if len(idxs) < 2:
            continue
        if kyoku_seq is not None:
            idxs.sort(key=lambda row: int(kyoku_seq[row]))
            seqs = [int(kyoku_seq[row]) for row in idxs]
            if len(seqs) != len(set(seqs)):
                raise ValueError(
                    f"Duplicate kyoku_seq within (hanchan_id={hc}, seat_id={seat}) group "
                    f"(likely seat mixing or duplicate kyoku records): {seqs[:12]}"
                )
        for j in range(len(idxs) - 1):
            starts.append(idxs[j])
            ends.append(idxs[j + 1])
    starts_arr = np.asarray(starts, dtype=np.int64)
    ends_arr = np.asarray(ends, dtype=np.int64)
    if (
        rank4 is not None
        and starts_arr.size > 0
        and not bool(np.all(rank4[starts_arr] == rank4[ends_arr]))
    ):
        raise ValueError(
            "Mixed terminal rank4 detected within a (hanchan_id, seat_id) transition group; "
            "pass accurate seat_id so different players are never paired across kyoku boundaries"
        )
    return starts_arr, ends_arr


def audit_sco_macro_continuation(
    z_macro: np.ndarray,
    rank4: np.ndarray,
    hanchan_id: np.ndarray,
    *,
    grand_kyoku: np.ndarray | None = None,
    seat_id: np.ndarray | None = None,
    kyoku_seq: np.ndarray | None = None,
    z_end_macro: np.ndarray | None = None,
    south13_mask: np.ndarray | None = None,
    w4_mask: np.ndarray | None = None,
    rel_seat: np.ndarray | None = None,
    hidden_dim: int = 64,
    weight_decay: float = 1.0e-3,
    train_frac: float = 0.80,
    ece_bins: int = 10,
    ece_threshold: float = DEFAULT_SCO_ECE_THRESHOLD,
    w4_err_threshold: float = DEFAULT_SCO_W4_ERR_THRESHOLD,
    vr_threshold: float = DEFAULT_SCO_VR_THRESHOLD,
    max_iter: int = 120,
    seed: int = 0,
) -> ScoMacroContinuationResult:
    """Fit ~6k-8k param SCO 2-layer MLP on 80% hanchans and grade on held-out 20% hanchans."""
    _cap_openblas_threads(1)
    z_arr = np.asarray(z_macro, dtype=np.float64)
    r_arr = np.asarray(rank4, dtype=np.int64).reshape(-1)
    h_arr = np.asarray(hanchan_id, dtype=np.int64).reshape(-1)
    if z_arr.ndim != 2:
        raise ValueError(f"z_macro must be 2D [M, D_macro], got {z_arr.shape}")
    m, d = int(z_arr.shape[0]), int(z_arr.shape[1])
    if r_arr.size != m or h_arr.size != m:
        raise ValueError("z_macro, rank4, and hanchan_id must share length M")
    if m < 10 or not np.all(np.isfinite(z_arr)):
        raise ValueError("z_macro must be finite with M >= 10")
    if np.any((r_arr < 0) | (r_arr > 3)):
        raise ValueError("rank4 entries must lie in {0, 1, 2, 3}")
    if not (0.1 <= float(train_frac) <= 0.95):
        raise ValueError(f"train_frac must be in [0.1, 0.95], got {train_frac}")

    gk_arr = None if grand_kyoku is None else np.asarray(grand_kyoku, dtype=np.int64).reshape(-1)
    seat_arr = None if seat_id is None else np.asarray(seat_id, dtype=np.int64).reshape(-1)
    kseq_arr = None if kyoku_seq is None else np.asarray(kyoku_seq, dtype=np.int64).reshape(-1)
    rel_arr = None if rel_seat is None else np.asarray(rel_seat, dtype=np.int64).reshape(-1)
    for opt_name, opt_arr in (
        ("grand_kyoku", gk_arr),
        ("seat_id", seat_arr),
        ("kyoku_seq", kseq_arr),
        ("rel_seat", rel_arr),
    ):
        if opt_arr is not None and opt_arr.size != m:
            raise ValueError(f"{opt_name} length {opt_arr.size} != z_macro length {m}")
    z_end_arr = None if z_end_macro is None else np.asarray(z_end_macro, dtype=np.float64)
    if z_end_arr is not None and z_end_arr.shape != z_arr.shape:
        raise ValueError(f"z_end_macro shape {z_end_arr.shape} != z_macro shape {z_arr.shape}")

    uniq_h = np.unique(h_arr)
    n_h = int(uniq_h.size)
    if n_h < 5:
        raise ValueError(f"Need at least 5 unique hanchans for 80/20 split, got {n_h}")
    rng = np.random.default_rng(seed)
    perm_h = rng.permutation(uniq_h)
    n_h_tr = max(1, min(n_h - 1, round(float(train_frac) * float(n_h))))
    tr_mask = np.isin(h_arr, perm_h[:n_h_tr])
    va_mask = ~tr_mask

    z_tr, z_va = _standardize_train_val(z_arr[tr_mask], z_arr[va_mask])
    r_tr = r_arr[tr_mask]
    r_va = r_arr[va_mask]
    h_dim = int(hidden_dim)

    # Xavier/He initialization for D -> H -> H -> 4 SiLU MLP.
    n_params = d * h_dim + h_dim + h_dim * h_dim + h_dim + h_dim * 4 + 4
    w1_0 = rng.normal(0.0, math.sqrt(2.0 / float(d + h_dim)), size=(d * h_dim,))
    b1_0 = np.zeros((h_dim,), dtype=np.float64)
    w2_0 = rng.normal(0.0, math.sqrt(2.0 / float(2 * h_dim)), size=(h_dim * h_dim,))
    b2_0 = np.zeros((h_dim,), dtype=np.float64)
    w3_0 = rng.normal(0.0, math.sqrt(1.0 / float(h_dim + 4)), size=(h_dim * 4,))
    tr_counts = np.bincount(r_tr, minlength=4).astype(np.float64)
    tr_prior = np.clip(tr_counts / float(max(1, r_tr.size)), 1.0e-6, 1.0)
    b3_0 = np.log(tr_prior)
    theta0 = np.concatenate([w1_0, b1_0, w2_0, b2_0, w3_0, b3_0])

    res = minimize(
        lambda th: _mlp2_ce_loss_and_grad(
            th, z_tr, r_tr, h=h_dim, weight_decay=float(weight_decay)
        ),
        theta0,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": int(max_iter), "maxcor": 5, "ftol": 1.0e-8, "gtol": 1.0e-5},
    )
    theta = np.asarray(res.x, dtype=np.float64)

    p_tr = np.clip(_predict_mlp2_probs(theta, z_tr, h_dim), 1.0e-12, 1.0)
    p_va = np.clip(_predict_mlp2_probs(theta, z_va, h_dim), 1.0e-12, 1.0)
    train_ce = float(-np.mean(np.log(p_tr[np.arange(r_tr.size), r_tr])))
    val_ce = float(-np.mean(np.log(p_va[np.arange(r_va.size), r_va])))
    base_ce = float(-np.mean(np.log(tr_prior[r_va])))
    ce_skill = 1.0 - (val_ce / max(base_ce, 1.0e-12))

    oh_va = np.zeros((r_va.size, 4), dtype=np.float64)
    oh_va[np.arange(r_va.size), r_va] = 1.0
    val_brier = float(np.mean((p_va - oh_va) ** 2))
    val_ece_all = _marginal_ece_4rank(p_va, r_va, ece_bins=ece_bins)

    # South 1-3 ECE (grand_kyoku in {4, 5, 6}) with transparent fallback when round IDs absent.
    if south13_mask is not None:
        s13_va = np.asarray(south13_mask, dtype=np.bool_).reshape(-1)[va_mask]
        s13_src = "explicit_mask"
    elif gk_arr is not None:
        gk_va = gk_arr[va_mask]
        s13_va = (gk_va >= 4) & (gk_va <= 6)
        s13_src = "south_1_3"
    else:
        s13_va = np.zeros((r_va.size,), dtype=np.bool_)
        s13_src = "all_val_fallback"

    s13_cnt = int(np.sum(s13_va))
    if s13_cnt > 0:
        south13_ece = _marginal_ece_4rank(p_va[s13_va], r_va[s13_va], ece_bins=ece_bins)
    else:
        south13_ece = val_ece_all
        s13_cnt = int(r_va.size)
        s13_src = "all_val_fallback"

    # Expected PL120 utility calibration error on West 4 (grand_kyoku == 11) or held-out fallback.
    u_pred_va = p_va @ U_PL120
    u_true_va = U_PL120[r_va]
    overall_u_bias = abs(float(np.mean(u_pred_va - u_true_va)))

    if w4_mask is not None:
        w4_va = np.asarray(w4_mask, dtype=np.bool_).reshape(-1)[va_mask]
        w4_src = "explicit_mask"
    elif gk_arr is not None:
        w4_va = gk_arr[va_mask] == 11
        w4_src = "west_4"
    else:
        w4_va = np.zeros((r_va.size,), dtype=np.bool_)
        w4_src = "all_val_fallback"

    w4_cnt = int(np.sum(w4_va))
    if w4_cnt > 0:
        w4_err = _utility_calibration_error(
            u_pred_va[w4_va],
            u_true_va[w4_va],
            rel_seat=None if rel_arr is None else rel_arr[va_mask][w4_va],
            ece_bins=ece_bins,
        )
    else:
        w4_err = _utility_calibration_error(
            u_pred_va,
            u_true_va,
            rel_seat=None if rel_arr is None else rel_arr[va_mask],
            ece_bins=ece_bins,
        )
        w4_cnt = int(r_va.size)
        w4_src = "all_val_fallback"

    # Kyoku-boundary variance reduction: U(C_SC(z_end)) - U(C_SC(z_start)) vs U(rank4) - U(C_SC(z_start)).
    val_global_idx = np.flatnonzero(va_mask)
    if z_end_arr is not None:
        mean_tr = np.mean(z_arr[tr_mask], axis=0)
        std_tr = np.std(z_arr[tr_mask], axis=0)
        active = std_tr > 1.0e-8
        inv_std = np.where(active, 1.0 / np.where(active, std_tr, 1.0), 0.0)
        z_end_va = (z_end_arr[va_mask] - mean_tr) * inv_std
        p_end_va = _predict_mlp2_probs(theta, z_end_va, h_dim)
        u_start = u_pred_va
        u_end = p_end_va @ U_PL120
        u_term = u_true_va
    else:
        starts, ends = _extract_val_transition_pairs(
            val_global_idx, h_arr, rank4=r_arr, seat_id=seat_arr, kyoku_seq=kseq_arr
        )
        local_pos = np.full((m,), -1, dtype=np.int64)
        local_pos[val_global_idx] = np.arange(val_global_idx.size, dtype=np.int64)
        s_loc = local_pos[starts]
        e_loc = local_pos[ends]
        u_start = u_pred_va[s_loc]
        u_end = u_pred_va[e_loc]
        u_term = u_true_va[s_loc]

    n_trans_val = int(u_start.size)
    if n_trans_val >= 2:
        delta_sco = u_end - u_start
        delta_raw = u_term - u_start
        e_boot = u_term - u_end
        var_sco = float(np.var(delta_sco, ddof=1))
        var_raw = float(np.var(delta_raw, ddof=1))
        var_term = float(np.var(u_term, ddof=1))
        r2_end = (
            float(1.0 - float(np.var(e_boot, ddof=1)) / var_term) if var_term > 1.0e-12 else 0.0
        )
        vr_ratio = (var_raw / var_sco) if var_sco > 1.0e-9 * max(var_term, 1.0) else 0.0
        std_sco = math.sqrt(max(var_sco, 0.0))
        std_eb = math.sqrt(max(float(np.var(e_boot, ddof=1)), 0.0))
        if std_sco > 1.0e-12 and std_eb > 1.0e-12:
            boot_corr = float(np.cov(delta_sco, e_boot, ddof=1)[0, 1] / (std_sco * std_eb))
        else:
            boot_corr = 0.0
    else:
        var_sco = 0.0
        var_raw = 0.0
        vr_ratio = 0.0
        r2_end = 0.0
        boot_corr = 0.0

    # Require real West-4 validation rows, BOTH calibration gates (South 1-3 ECE and W4 error),
    # and non-trivial predictive skill so collapsed or fallback heads cannot fake promotion.
    has_real_w4 = w4_src != "all_val_fallback"
    calibrated = (
        has_real_w4
        and math.isfinite(south13_ece)
        and (south13_ece < float(ece_threshold))
        and math.isfinite(w4_err)
        and (w4_err < float(w4_err_threshold))
    )
    has_skill = (ce_skill > 0.05) and (r2_end > 0.05)
    promote = bool(calibrated and has_skill and (vr_ratio >= float(vr_threshold)))
    verdict: ScoVerdict = "PROMOTE_SCO" if promote else "HOLD_SCO"

    return ScoMacroContinuationResult(
        n_total=m,
        n_train=int(r_tr.size),
        n_val=int(r_va.size),
        n_hanchans_total=n_h,
        n_hanchans_train=n_h_tr,
        n_hanchans_val=n_h - n_h_tr,
        n_transitions_val=n_trans_val,
        input_dim=d,
        hidden_dim=h_dim,
        n_params=n_params,
        train_ce_4rank=train_ce,
        val_ce_4rank=val_ce,
        baseline_ce_4rank=base_ce,
        ce_skill=float(ce_skill),
        val_brier_4rank=val_brier,
        val_ece_all=val_ece_all,
        south13_ece=south13_ece,
        south13_count=s13_cnt,
        south13_source=s13_src,
        w4_err_pl120=w4_err,
        w4_count=w4_cnt,
        w4_source=w4_src,
        overall_u_bias_pl120=overall_u_bias,
        var_raw_terminal=var_raw,
        var_sco_delta=var_sco,
        vr_ratio=float(vr_ratio),
        r2_utility_end=float(r2_end),
        boot_orthogonality_corr=float(boot_corr),
        converged=bool(res.success),
        nit=int(res.nit),
        ece_threshold=float(ece_threshold),
        w4_err_threshold=float(w4_err_threshold),
        vr_threshold=float(vr_threshold),
        promote_sco=promote,
        verdict=verdict,
    )


def _check_analytical_gradients() -> dict[str, float]:
    """Central finite-difference check on both MLP1 (Bregman) and MLP2 (4-rank CE) gradients."""
    rng = np.random.default_rng(7)
    eps_fd = 1.0e-6

    x1 = rng.normal(size=(16, 6))
    y1 = rng.normal(size=(16,))
    th1 = rng.normal(scale=0.3, size=(6 * 5 + 2 * 5 + 1,))
    _, g1 = _mlp1_loss_and_grad(th1, x1, y1, h=5, weight_decay=0.05, bregman_eps=0.5)
    fd1 = np.zeros_like(th1)
    for idx in range(th1.size):
        step = np.zeros_like(th1)
        step[idx] = eps_fd
        f_p, _ = _mlp1_loss_and_grad(th1 + step, x1, y1, h=5, weight_decay=0.05, bregman_eps=0.5)
        f_m, _ = _mlp1_loss_and_grad(th1 - step, x1, y1, h=5, weight_decay=0.05, bregman_eps=0.5)
        fd1[idx] = (f_p - f_m) / (2.0 * eps_fd)
    err1 = float(np.max(np.abs(g1 - fd1)))

    x2 = rng.normal(size=(16, 5))
    r2 = rng.integers(0, 4, size=(16,), dtype=np.int64)
    th2 = rng.normal(scale=0.3, size=(5 * 4 + 4 + 4 * 4 + 4 + 4 * 4 + 4,))
    _, g2 = _mlp2_ce_loss_and_grad(th2, x2, r2, h=4, weight_decay=0.02)
    fd2 = np.zeros_like(th2)
    for idx in range(th2.size):
        step = np.zeros_like(th2)
        step[idx] = eps_fd
        f_p, _ = _mlp2_ce_loss_and_grad(th2 + step, x2, r2, h=4, weight_decay=0.02)
        f_m, _ = _mlp2_ce_loss_and_grad(th2 - step, x2, r2, h=4, weight_decay=0.02)
        fd2[idx] = (f_p - f_m) / (2.0 * eps_fd)
    err2 = float(np.max(np.abs(g2 - fd2)))

    if err1 > 1.0e-7 or err2 > 1.0e-7:
        raise AssertionError(f"Gradient FD check failed: mlp1={err1:.2e}, mlp2={err2:.2e}")
    return {"mlp1_bregman_fd_max_err": err1, "mlp2_ce_fd_max_err": err2}


def _test_nested_probes() -> dict[str, Any]:
    """Verify nested probes recover planted nonlinear, trunk-loss, Wire-8, and null regimes."""
    rng = np.random.default_rng(101)
    n_quads = 90
    per_quad = 4
    n = n_quads * per_quad
    d_h = 256
    r_trunk = 10
    d6 = 16
    d8_extra = 8
    quad_id = np.repeat(np.arange(n_quads, dtype=np.int64), per_quad)

    # Embed a realistic low-effective-rank 10-D latent trunk manifold densely in R^256.
    q_raw = rng.normal(0.0, 1.0, size=(d_h, r_trunk))
    q_basis, _ = np.linalg.qr(q_raw)
    proj = q_basis.T  # [r_trunk, 256] orthonormal rows

    def _base_features() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        z_lat = rng.normal(0.0, 1.0, size=(n, r_trunk))
        h = z_lat @ proj + rng.normal(0.0, 0.04, size=(n, d_h))
        w6 = rng.normal(0.0, 1.0, size=(n, d6))
        w8_ex = rng.normal(0.0, 1.0, size=(n, d8_extra))
        w8 = np.concatenate([w6, w8_ex], axis=1)
        return z_lat, h, w6, w8, w8_ex

    # Case A: purely quadratic/multiplicative interaction inside frozen 256-D trunk.
    z_a, h_a, w6_a, w8_a, _ = _base_features()
    mu_a = 3.0 * (z_a[:, 0] * z_a[:, 1]) + 2.2 * (z_a[:, 2] * z_a[:, 2] - z_a[:, 3] * z_a[:, 3])
    y_a = mu_a + rng.normal(0.0, 0.5, size=(n,))
    res_nl = run_nested_probes(
        h_a,
        w6_a,
        w8_a,
        y_a,
        quad_id,
        n_folds=3,
        hidden_dim=64,
        weight_decay=0.04,
        max_iter=20,
        seed=1,
    )
    if not (res_nl.delta_nonlinear.ci_lo > 0.0 and res_nl.verdict == "READOUT_EXPRESSIVITY"):
        raise AssertionError(f"Planted nonlinear probe failed: {res_nl.to_summary_dict()}")

    # Case B: Wire-6 trunk loss (usable signal in raw_w6_diff absent from frozen 256-D trunk).
    z_b, h_b, w6_b, w8_b, _ = _base_features()
    mu_b = 0.4 * z_b[:, 0] + 2.8 * w6_b[:, 0] + 2.2 * (w6_b[:, 1] * w6_b[:, 2])
    y_b = mu_b + rng.normal(0.0, 0.5, size=(n,))
    res_tr = run_nested_probes(
        h_b,
        w6_b,
        w8_b,
        y_b,
        quad_id,
        n_folds=3,
        hidden_dim=64,
        weight_decay=0.04,
        max_iter=20,
        seed=2,
    )
    if not (res_tr.delta_trunk.ci_lo > 0.0 and res_tr.verdict == "TRUNK_CAPACITY_10M"):
        raise AssertionError(f"Planted trunk-loss probe failed: {res_tr.to_summary_dict()}")

    # Case C: incremental legal Wire-8/retro signal >= 20% of remaining opportunity.
    z_c, h_c, w6_c, w8_c, w8_ex_c = _base_features()
    mu_c = 0.5 * z_c[:, 0] + 0.6 * w6_c[:, 0] + 2.8 * w8_ex_c[:, 0] + 2.0 * w8_ex_c[:, 1]
    y_c = mu_c + rng.normal(0.0, 0.5, size=(n,))
    res_w8 = run_nested_probes(
        h_c,
        w6_c,
        w8_c,
        y_c,
        quad_id,
        n_folds=3,
        hidden_dim=64,
        weight_decay=0.04,
        max_iter=20,
        seed=3,
    )
    if not (
        res_w8.delta_wire.ci_lo > 0.0
        and res_w8.wire8_share >= DEFAULT_WIRE8_SHARE_THRESHOLD
        and res_w8.verdict == "WIRE8_FRESH_BC"
    ):
        raise AssertionError(f"Planted Wire-8 probe failed: {res_w8.to_summary_dict()}")

    # Case D: pure linear signal already captured by L_6 -> NO_INCREMENTAL_SIGNAL.
    z_d, h_d, w6_d, w8_d, _ = _base_features()
    mu_d = 2.6 * z_d[:, 0] - 2.0 * z_d[:, 1]
    y_d = mu_d + rng.normal(0.0, 0.5, size=(n,))
    res_null = run_nested_probes(
        h_d,
        w6_d,
        w8_d,
        y_d,
        quad_id,
        n_folds=3,
        hidden_dim=64,
        weight_decay=0.04,
        max_iter=20,
        seed=4,
    )
    if not (res_null.l6.utility.ci_lo > 0.0 and res_null.verdict == "NO_INCREMENTAL_SIGNAL"):
        raise AssertionError(f"Planted linear-only null probe failed: {res_null.to_summary_dict()}")

    # Case E: overfitted R_6 rebound (L_6=0, N_6=+1.0, R_6=+0.2, R_8=+1.0) must NOT trigger WIRE8_FRESH_BC.
    noise_e = rng.normal(0.0, 0.05, size=(n,))
    jit_n6 = rng.normal(0.0, 0.02, size=(n,))
    jit_n6 -= float(np.mean(jit_n6))
    jit_r6 = rng.normal(0.0, 0.02, size=(n,))
    jit_r6 -= float(np.mean(jit_r6))
    jit_r8 = rng.normal(0.0, 0.02, size=(n,))
    jit_r8 -= float(np.mean(jit_r8))
    dec_r6_rebound = _decide_nested_probes_verdict(
        u_l6=0.0 + noise_e,
        u_n6=1.0 + noise_e + jit_n6,
        u_r6=0.2 + noise_e + jit_r6,
        u_r8=1.0 + noise_e + jit_r8,
        quad_id=quad_id,
    )
    if not (
        dec_r6_rebound.delta_wire.ci_lo > 0.0
        and dec_r6_rebound.delta_r8_vs_n6.ci_lo <= 0.0
        and "WIRE8_FRESH_BC" not in dec_r6_rebound.qualifying_pivots
        and dec_r6_rebound.verdict == "READOUT_EXPRESSIVITY"
    ):
        raise AssertionError(f"Overfit R_6 rebound test failed: {dec_r6_rebound}")

    # Case F: overfitted N_6 rebound (L_6=+1.0, N_6=+0.2, R_6=+1.0, R_8=+1.0) must NOT trigger TRUNK_CAPACITY_10M.
    dec_n6_rebound = _decide_nested_probes_verdict(
        u_l6=1.0 + noise_e,
        u_n6=0.2 + noise_e + jit_n6,
        u_r6=1.0 + noise_e + jit_r6,
        u_r8=1.0 + noise_e + jit_r8,
        quad_id=quad_id,
    )
    if not (
        dec_n6_rebound.delta_trunk.ci_lo > 0.0
        and dec_n6_rebound.delta_r6_vs_l6.ci_lo <= 0.0
        and "TRUNK_CAPACITY_10M" not in dec_n6_rebound.qualifying_pivots
        and dec_n6_rebound.verdict == "NO_INCREMENTAL_SIGNAL"
    ):
        raise AssertionError(f"Overfit N_6 rebound test failed: {dec_n6_rebound}")

    return {
        "nonlinear": res_nl.to_summary_dict(),
        "trunk_loss": res_tr.to_summary_dict(),
        "wire8_signal": res_w8.to_summary_dict(),
        "linear_only_null": res_null.to_summary_dict(),
        "overfit_r6_rebound": {
            "verdict": dec_r6_rebound.verdict,
            "delta_wire": dec_r6_rebound.delta_wire.to_summary_dict(),
            "delta_r8_vs_n6": dec_r6_rebound.delta_r8_vs_n6.to_summary_dict(),
            "wire8_share": dec_r6_rebound.wire8_share,
        },
        "overfit_n6_rebound": {
            "verdict": dec_n6_rebound.verdict,
            "delta_trunk": dec_n6_rebound.delta_trunk.to_summary_dict(),
            "delta_r6_vs_l6": dec_n6_rebound.delta_r6_vs_l6.to_summary_dict(),
        },
    }


def _test_critic_flattening() -> dict[str, Any]:
    """Verify flattening recovery, EIV attenuation detection, CI gating, and zero-var MC guard."""
    rng = np.random.default_rng(202)
    n_episodes = 250
    per_ep = 8
    n = n_episodes * per_ep
    ep_id = np.repeat(np.arange(n_episodes, dtype=np.int64), per_ep)

    v_mc_pre = rng.normal(0.0, 30.0, size=(n,))
    dv_true = rng.normal(-16.0, 24.0, size=(n,)) + rng.normal(0.0, 4.0, size=(n_episodes,))[ep_id]
    v_mc_post = v_mc_pre + dv_true
    v_pre = v_mc_pre + rng.normal(0.0, 2.0, size=(n,))

    # 1. Genuine value flattening (beta_true = 0.50, upper 95% CI < 0.80, beta_rev ~ 2.0).
    v_post_flat = v_pre + 0.50 * dv_true + rng.normal(0.0, 2.5, size=(n,))
    res_flat = audit_critic_value_flattening(
        v_pre, v_post_flat, v_mc_pre, v_mc_post, cluster_id=ep_id, n_bootstrap=400, seed=11
    )
    if not (
        abs(res_flat.beta_flat - 0.50) < 0.02
        and res_flat.beta_ci95_cluster[1] < DEFAULT_FLATTENING_THRESHOLD
        and res_flat.beta_rev > 1.0 / DEFAULT_FLATTENING_THRESHOLD
        and abs(res_flat.beta_implied - 0.50) < 0.04
        and res_flat.flattening_detected
        and not res_flat.eiv_attenuation_warning
        and res_flat.verdict == "VALUE_FLATTENING_DETECTED"
        and abs(res_flat.variance_ratio - 0.25) < 0.03
    ):
        raise AssertionError(f"Flattened critic test failed: {res_flat.to_summary_dict()}")

    # 2. Calibrated critic with clean MC (beta_true = 1.00).
    v_post_cal = v_pre + 1.00 * dv_true + rng.normal(0.0, 2.5, size=(n,))
    res_cal = audit_critic_value_flattening(
        v_pre, v_post_cal, v_mc_pre, v_mc_post, cluster_id=ep_id, n_bootstrap=400, seed=12
    )
    if not (
        abs(res_cal.beta_flat - 1.00) < 0.02
        and abs(res_cal.beta_rev - 1.00) < 0.04
        and not res_cal.flattening_detected
        and not res_cal.eiv_attenuation_warning
        and res_cal.verdict == "CALIBRATED"
        and abs(res_cal.variance_ratio - 1.00) < 0.05
    ):
        raise AssertionError(f"Calibrated critic test failed: {res_cal.to_summary_dict()}")

    # 3. Noisy unbiased MC EIV attenuation: healthy beta_true=1.0 critic has beta_flat < 0.80
    # purely from MC rollout noise, while beta_rev ~ 1.0 and split-half beta_iv ~ 1.0.
    dv_mc_a = dv_true + rng.normal(0.0, 26.0, size=(n,))
    dv_mc_b = dv_true + rng.normal(0.0, 26.0, size=(n,))
    dv_mc_noisy = 0.5 * (dv_mc_a + dv_mc_b)
    v_mc_post_noisy = v_mc_pre + dv_mc_noisy
    res_eiv = audit_critic_value_flattening(
        v_pre, v_post_cal, v_mc_pre, v_mc_post_noisy, cluster_id=ep_id, n_bootstrap=200, seed=13
    )
    if not (
        res_eiv.beta_flat < DEFAULT_FLATTENING_THRESHOLD
        and res_eiv.beta_ci95_cluster[1] < DEFAULT_FLATTENING_THRESHOLD
        and abs(res_eiv.beta_rev - 1.00) < 0.08
        and res_eiv.eiv_attenuation_warning
        and not res_eiv.flattening_detected
        and res_eiv.verdict == "EIV_ATTENUATION_WARNING"
    ):
        raise AssertionError(f"EIV noisy-MC test failed: {res_eiv.to_summary_dict()}")

    res_eiv_iv = audit_critic_value_flattening(
        v_pre,
        v_post_cal,
        v_mc_pre,
        v_mc_post_noisy,
        cluster_id=ep_id,
        v_mc_a=dv_mc_a,
        v_mc_b=dv_mc_b,
        n_bootstrap=200,
        seed=14,
    )
    if not (
        res_eiv_iv.beta_iv is not None
        and abs(res_eiv_iv.beta_iv - 1.00) < 0.08
        and res_eiv_iv.mc_reliability is not None
        and res_eiv_iv.mc_reliability < 0.75
        and res_eiv_iv.eiv_attenuation_warning
        and not res_eiv_iv.flattening_detected
        and res_eiv_iv.verdict == "EIV_ATTENUATION_WARNING"
    ):
        raise AssertionError(f"EIV split-half IV test failed: {res_eiv_iv.to_summary_dict()}")

    # 4. Borderline noisy point estimate (beta_flat < 0.80, beta_rev > 1.25, but CI crosses 0.80).
    ep_small = np.repeat(np.arange(12, dtype=np.int64), 4)
    n_sm = int(ep_small.size)
    vm0_sm = np.zeros((n_sm,), dtype=np.float64)
    dv_sm = rng.normal(0.0, 10.0, size=(n_sm,))
    # Construct cluster-correlated slope perturbations around 0.71 so beta_flat < 0.80,
    # beta_rev > 1.25 (not EIV), yet upper 95% cluster CI >= 0.80 -> CALIBRATED.
    cl_slopes = np.array([0.42, 0.50, 0.56, 0.62, 0.66, 0.70, 0.74, 0.78, 0.82, 0.86, 0.90, 0.96])
    vp1_sm = cl_slopes[ep_small] * dv_sm
    res_ci = audit_critic_value_flattening(
        vm0_sm, vp1_sm, vm0_sm, dv_sm, cluster_id=ep_small, n_bootstrap=100, seed=15
    )
    if not (
        res_ci.beta_flat < DEFAULT_FLATTENING_THRESHOLD
        and res_ci.beta_rev > 1.0 / DEFAULT_FLATTENING_THRESHOLD
        and res_ci.beta_ci95_cluster[1] >= DEFAULT_FLATTENING_THRESHOLD
        and not res_ci.eiv_attenuation_warning
        and not res_ci.flattening_detected
        and res_ci.verdict == "CALIBRATED"
    ):
        raise AssertionError(f"Cluster-CI upper-bound gate test failed: {res_ci.to_summary_dict()}")

    # 5. Degenerate zero-variance MC guard returns structured verdict (no crash) + JSON null NaNs.
    res_deg = audit_critic_value_flattening(
        v_pre[:16], v_post_cal[:16], v_mc_pre[:16], v_mc_pre[:16], cluster_id=ep_id[:16], seed=16
    )
    deg_json = _sanitize_json(res_deg.to_summary_dict())
    if not (
        res_deg.verdict == "DEGENERATE_MC_ZERO_VAR"
        and not res_deg.flattening_detected
        and math.isnan(res_deg.beta_flat)
        and deg_json["beta_flat"] is None
    ):
        raise AssertionError(f"Degenerate zero-var MC test failed: {deg_json}")

    return {
        "planted_0p50": res_flat.to_summary_dict(),
        "planted_1p00": res_cal.to_summary_dict(),
        "eiv_noisy_mc": res_eiv.to_summary_dict(),
        "eiv_noisy_mc_split_half": res_eiv_iv.to_summary_dict(),
        "borderline_ci_gate": res_ci.to_summary_dict(),
        "degenerate_zero_var_mc": deg_json,
    }


def _test_sco_macro_continuation() -> dict[str, Any]:
    """Verify SCO AND calibration gate, real-W4 requirement, seat-mixing guard, and >= 2.0x VR."""
    rng = np.random.default_rng(303)
    n_hanchans = 600
    n_kyoku = 8
    # Simulate 4-seat zero-sum score trajectories across E1..S4 plus W4 when top score < 35k.
    scores = np.full((n_hanchans, 4), 25.0, dtype=np.float64)
    z_rows: list[np.ndarray] = []
    gk_rows: list[np.ndarray] = []
    hc_rows: list[np.ndarray] = []
    seat_rows: list[np.ndarray] = []
    kseq_rows: list[np.ndarray] = []

    hc_ids = np.arange(n_hanchans, dtype=np.int64)
    for k in range(n_kyoku):
        sorted_s = np.sort(scores, axis=1)
        is_w4_k = (k == n_kyoku - 1) & (sorted_s[:, 3] < 35.0)
        gk_vec = np.where(is_w4_k, 11, k).astype(np.int64)
        gk_norm = (gk_vec.astype(np.float64) / 11.0)[:, None]
        is_s13 = ((gk_vec >= 4) & (gk_vec <= 6)).astype(np.float64)[:, None]
        is_w4 = (gk_vec == 11).astype(np.float64)[:, None]
        rem_frac = np.full((n_hanchans, 1), float(n_kyoku - k) / float(n_kyoku), dtype=np.float64)
        for s in range(4):
            s_cur = scores[:, s : s + 1]
            others = np.delete(scores, s, axis=1)
            diffs_sorted = np.sort(others - s_cur, axis=1)
            feats = np.concatenate(
                [
                    (s_cur - 25.0) / 10.0,
                    diffs_sorted / 10.0,
                    (s_cur - sorted_s[:, 3:4]) / 10.0,
                    (s_cur - sorted_s[:, 2:3]) / 10.0,
                    (s_cur - sorted_s[:, 0:1]) / 10.0,
                    gk_norm,
                    is_s13,
                    is_w4,
                    np.full((n_hanchans, 1), float((k % 4) == s), dtype=np.float64),
                    rem_frac,
                ],
                axis=1,
            )
            z_rows.append(feats)
            gk_rows.append(gk_vec)
            hc_rows.append(hc_ids)
            seat_rows.append(np.full((n_hanchans,), s, dtype=np.int64))
            kseq_rows.append(np.full((n_hanchans,), k, dtype=np.int64))

        swing_scale = 2.0 if k == n_kyoku - 1 else 3.6
        raw_swing = rng.normal(0.0, swing_scale, size=(n_hanchans, 4))
        scores = scores + (raw_swing - np.mean(raw_swing, axis=1, keepdims=True))

    # Exact Riichi tie-break: higher score wins, initial wind seat index breaks ties (0 > 1 > 2 > 3).
    tie_break = np.array([3.0e-4, 2.0e-4, 1.0e-4, 0.0], dtype=np.float64)
    order = np.argsort(-(scores + tie_break[None, :]), axis=1)
    ranks_4 = np.empty((n_hanchans, 4), dtype=np.int64)
    row_idx = np.arange(n_hanchans, dtype=np.int64)[:, None]
    ranks_4[row_idx, order] = np.arange(4, dtype=np.int64)[None, :]

    z_all = np.concatenate(z_rows, axis=0)
    gk_all = np.concatenate(gk_rows, axis=0)
    hc_all = np.concatenate(hc_rows, axis=0)
    seat_all = np.concatenate(seat_rows, axis=0)
    kseq_all = np.concatenate(kseq_rows, axis=0)
    rel_all = (seat_all - (gk_all % 4)) & 3
    rank_all = np.concatenate([ranks_4[:, s] for _ in range(n_kyoku) for s in range(4)], axis=0)

    # (a) Well-calibrated synthetic SCO with real W4 rows and explicit finite-sample thresholds passes AND gate.
    res_sco = audit_sco_macro_continuation(
        z_all,
        rank_all,
        hc_all,
        grand_kyoku=gk_all,
        seat_id=seat_all,
        kyoku_seq=kseq_all,
        rel_seat=rel_all,
        hidden_dim=64,
        weight_decay=3.0e-3,
        ece_threshold=0.03,
        w4_err_threshold=6.0,
        max_iter=35,
        seed=21,
    )
    if not (
        res_sco.promote_sco
        and res_sco.verdict == "PROMOTE_SCO"
        and res_sco.w4_source == "west_4"
        and res_sco.vr_ratio >= 2.0
        and res_sco.south13_ece < 0.03
        and res_sco.w4_err_pl120 < 6.0
        and res_sco.ce_skill > 0.15
    ):
        raise AssertionError(f"SCO positive test failed: {res_sco.to_summary_dict()}")

    # Verify rel_seat=None W4 error catches 4-seat zero-sum-cancelled shrinkage bias cleanly.
    u_true_demo = np.tile(U_PL120, 64)
    u_shrunk_demo = 0.5 * u_true_demo
    if abs(float(np.mean(u_shrunk_demo - u_true_demo))) > 1.0e-12:
        raise AssertionError("Synthetic zero-sum setup failed")
    w4_err_shrunk = _utility_calibration_error(u_shrunk_demo, u_true_demo, rel_seat=None)
    if w4_err_shrunk < 20.0:
        raise AssertionError(f"rel_seat=None W4 error missed 0.5x shrinkage: {w4_err_shrunk:.3f}")

    # (b) Miscalibrated South 1-3 ECE (high ECE, low W4 err) MUST be rejected by AND gate.
    tight_ece = max(1.0e-4, 0.5 * res_sco.south13_ece)
    res_miscal_ece = audit_sco_macro_continuation(
        z_all,
        rank_all,
        hc_all,
        grand_kyoku=gk_all,
        seat_id=seat_all,
        kyoku_seq=kseq_all,
        rel_seat=rel_all,
        hidden_dim=64,
        weight_decay=3.0e-3,
        ece_threshold=tight_ece,
        w4_err_threshold=6.0,
        max_iter=35,
        seed=21,
    )
    if not (
        res_miscal_ece.south13_ece >= tight_ece
        and res_miscal_ece.w4_err_pl120 < 6.0
        and res_miscal_ece.w4_source == "west_4"
        and res_miscal_ece.vr_ratio >= 2.0
        and not res_miscal_ece.promote_sco
        and res_miscal_ece.verdict == "HOLD_SCO"
    ):
        raise AssertionError(
            f"SCO AND-gate miscalibrated-ECE rejection failed: {res_miscal_ece.to_summary_dict()}"
        )

    # (c) Missing real West-4 rows (all_val_fallback) MUST refuse PROMOTE_SCO even with loose gates.
    res_fallback = audit_sco_macro_continuation(
        z_all,
        rank_all,
        hc_all,
        grand_kyoku=None,
        seat_id=seat_all,
        kyoku_seq=kseq_all,
        rel_seat=rel_all,
        hidden_dim=64,
        weight_decay=3.0e-3,
        ece_threshold=0.20,
        w4_err_threshold=50.0,
        max_iter=15,
        seed=21,
    )
    if not (
        res_fallback.w4_source == "all_val_fallback"
        and not res_fallback.promote_sco
        and res_fallback.verdict == "HOLD_SCO"
    ):
        raise AssertionError(
            f"SCO all_val_fallback refusal failed: {res_fallback.to_summary_dict()}"
        )

    # (d) Seat-mixing & duplicate kyoku_seq guards must reject corrupted transition groupings.
    sub_idx = np.flatnonzero(hc_all < 5)
    try:
        _extract_val_transition_pairs(
            sub_idx, hc_all, rank4=rank_all, seat_id=None, kyoku_seq=kseq_all
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Duplicate kyoku_seq guard failed to reject seat_id=None")

    try:
        _extract_val_transition_pairs(sub_idx, hc_all, rank4=rank_all, seat_id=None, kyoku_seq=None)
    except ValueError:
        pass
    else:
        raise AssertionError("Mixed terminal rank4 guard failed to reject seat_id=None")

    # (e) Negative control: shuffled rank labels across hanchans must be rejected as HOLD_SCO.
    shuf_ranks = ranks_4[rng.permutation(n_hanchans)]
    shuf_all = np.concatenate([shuf_ranks[:, s] for _ in range(n_kyoku) for s in range(4)], axis=0)
    sub_mask = hc_all < 40
    res_null = audit_sco_macro_continuation(
        z_all[sub_mask],
        shuf_all[sub_mask],
        hc_all[sub_mask],
        grand_kyoku=gk_all[sub_mask],
        seat_id=seat_all[sub_mask],
        kyoku_seq=kseq_all[sub_mask],
        rel_seat=rel_all[sub_mask],
        hidden_dim=64,
        weight_decay=5.0e-3,
        max_iter=15,
        seed=22,
    )
    if res_null.promote_sco or res_null.verdict != "HOLD_SCO":
        raise AssertionError(f"SCO shuffled negative control failed: {res_null.to_summary_dict()}")

    return {
        "synthetic_multi_kyoku": res_sco.to_summary_dict(),
        "miscalibrated_ece_rejected": res_miscal_ece.to_summary_dict(),
        "w4_fallback_rejected": res_fallback.to_summary_dict(),
        "shuffled_negative_control": res_null.to_summary_dict(),
    }


def _check_json_hygiene() -> dict[str, Any]:
    """Verify _sanitize_json maps NaN/Inf to None (JSON null), never 0.0."""
    sample = _sanitize_json(
        {"nan": float("nan"), "pos_inf": float("inf"), "neg_inf": float("-inf"), "ok": 1.25}
    )
    if sample != {"nan": None, "pos_inf": None, "neg_inf": None, "ok": 1.25}:
        raise AssertionError(f"_sanitize_json non-finite conversion failed: {sample}")
    encoded = json.dumps(sample, allow_nan=False)
    if '"nan": null' not in encoded:
        raise AssertionError(f"Unexpected JSON serialization for NaN: {encoded}")
    return sample


def run_self_test(*, json_out: str = "") -> dict[str, Any]:
    """Run all 3 pure-CPU diagnostics on deterministic planted synthetic datasets."""
    t0 = time.perf_counter()
    grad_rep = _check_analytical_gradients()
    json_rep = _check_json_hygiene()
    probes_rep = _test_nested_probes()
    critic_rep = _test_critic_flattening()
    sco_rep = _test_sco_macro_continuation()
    elapsed_s = float(time.perf_counter() - t0)

    report = _sanitize_json(
        {
            "status": "PASS",
            "elapsed_s": elapsed_s,
            "gradient_check": grad_rep,
            "json_hygiene": json_rep,
            "nested_probes": probes_rep,
            "critic_flattening": critic_rep,
            "sco_macro_continuation": sco_rep,
        }
    )
    if json_out:
        out_p = Path(json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    nl_d = probes_rep["nonlinear"]["delta_nonlinear"]["estimate"]
    tr_d = probes_rep["trunk_loss"]["delta_trunk"]["estimate"]
    w8_d = probes_rep["wire8_signal"]["delta_wire"]["estimate"]
    w8_sh = 100.0 * probes_rep["wire8_signal"]["wire8_share"]
    b_fl = critic_rep["planted_0p50"]["beta_flat"]
    b_ca = critic_rep["planted_1p00"]["beta_flat"]
    b_eiv = critic_rep["eiv_noisy_mc"]["beta_flat"]
    b_eiv_rev = critic_rep["eiv_noisy_mc"]["beta_rev"]
    sco_m = sco_rep["synthetic_multi_kyoku"]
    print(
        f"[diag_nested_probes_and_critic] SELF-TEST PASS in {elapsed_s:.3f}s | "
        f"fd_err=({grad_rep['mlp1_bregman_fd_max_err']:.1e},{grad_rep['mlp2_ce_fd_max_err']:.1e}) | "
        f"probes: nl={nl_d:+.3f}({probes_rep['nonlinear']['verdict']}) "
        f"trunk={tr_d:+.3f}({probes_rep['trunk_loss']['verdict']}) "
        f"w8={w8_d:+.3f}/{w8_sh:.0f}%({probes_rep['wire8_signal']['verdict']}) "
        f"r6_rebound={probes_rep['overfit_r6_rebound']['verdict']} "
        f"null={probes_rep['linear_only_null']['verdict']} | "
        f"critic: b_flat={b_fl:.3f}({critic_rep['planted_0p50']['verdict']}) "
        f"b_cal={b_ca:.3f}({critic_rep['planted_1p00']['verdict']}) "
        f"eiv={b_eiv:.3f}/rev={b_eiv_rev:.2f}({critic_rep['eiv_noisy_mc']['verdict']}) | "
        f"SCO: ce={sco_m['val_ce_4rank']:.3f} s13_ece={sco_m['south13_ece']:.4f} "
        f"w4_err={sco_m['w4_err_pl120']:.3f} VR={sco_m['vr_ratio']:.2f}x({sco_m['verdict']})",
        flush=True,
    )
    return report


def _run_npz_modes(args: argparse.Namespace) -> dict[str, Any]:
    """Run any requested offline `.npz` audits and emit combined JSON report."""
    report: dict[str, Any] = {}
    if args.probes_npz:
        with np.load(args.probes_npz, allow_pickle=False) as d:
            res = run_nested_probes(
                d["h_diff"],
                d["raw_w6_diff"],
                d["raw_w8_diff"],
                d["y"],
                d["quad_id"],
                n_folds=int(args.n_folds),
                hidden_dim=int(args.hidden_dim),
                weight_decay=float(args.weight_decay),
                bregman_eps=float(args.bregman_eps),
                raw_w8_includes_w6=not bool(args.raw_w8_extra_only),
                wire8_share_threshold=float(args.wire8_share_threshold),
                seed=int(args.seed),
            )
        report["nested_probes"] = res.to_summary_dict()

    if args.critic_npz:
        with np.load(args.critic_npz, allow_pickle=False) as d:
            res_c = audit_critic_value_flattening(
                d["v_pre"],
                d["v_post"],
                d["v_mc_pre"],
                d["v_mc_post"],
                cluster_id=d.get("cluster_id"),
                v_mc_a=d.get("v_mc_a"),
                v_mc_b=d.get("v_mc_b"),
                flattening_threshold=float(args.flattening_threshold),
                n_bootstrap=int(args.n_bootstrap),
                seed=int(args.seed),
            )
        report["critic_flattening"] = res_c.to_summary_dict()

    if args.sco_npz:
        with np.load(args.sco_npz, allow_pickle=False) as d:
            res_s = audit_sco_macro_continuation(
                d["z_macro"],
                d["rank4"],
                d["hanchan_id"],
                grand_kyoku=d.get("grand_kyoku"),
                seat_id=d.get("seat_id"),
                kyoku_seq=d.get("kyoku_seq"),
                z_end_macro=d.get("z_end_macro"),
                south13_mask=d.get("south13_mask"),
                w4_mask=d.get("w4_mask"),
                rel_seat=d.get("rel_seat"),
                hidden_dim=int(args.hidden_dim),
                ece_threshold=float(args.sco_ece_threshold),
                w4_err_threshold=float(args.sco_w4_err_threshold),
                vr_threshold=float(args.sco_vr_threshold),
                seed=int(args.seed),
            )
        report["sco_macro_continuation"] = res_s.to_summary_dict()

    out = _sanitize_json(report)
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2, allow_nan=False), flush=True)
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser for nested probes, SP3O critic flattening, and SCO macro audits."""
    p = argparse.ArgumentParser(
        description=(
            "Offline Report #7 s11.4-s11.5 Nested Probes (L_6/N_6/R_6/R_8), "
            "Wave-91B #4 SP3O Critic Value-Flattening Audit, and "
            "Wave-91B #2 SCO Public Macro-State Kyoku-Boundary Continuation Probe"
        )
    )
    p.add_argument(
        "--self-test",
        action="store_true",
        help="Run pure-CPU synthetic verification of all 3 diagnostics (< 2s)",
    )
    p.add_argument("--probes-npz", type=str, default="", help="NPZ for nested probes audit")
    p.add_argument("--critic-npz", type=str, default="", help="NPZ for critic flattening audit")
    p.add_argument("--sco-npz", type=str, default="", help="NPZ for SCO macro continuation audit")
    p.add_argument("--n-folds", type=int, default=5, help="Quad-grouped CV folds for nested probes")
    p.add_argument("--hidden-dim", type=int, default=64, help="Hidden width for MLP probes / SCO")
    p.add_argument("--weight-decay", type=float, default=2.0e-2, help="L2 weight decay for probes")
    p.add_argument("--bregman-eps", type=float, default=0.5, help="Pairwise Bregman smoothing eps")
    p.add_argument(
        "--raw-w8-extra-only",
        action="store_true",
        help="Treat raw_w8_diff as incremental Wire-8 columns only (concatenate raw_w6_diff + raw_w8_diff)",
    )
    p.add_argument(
        "--wire8-share-threshold",
        type=float,
        default=DEFAULT_WIRE8_SHARE_THRESHOLD,
        help="Minimum remaining-opportunity share for WIRE8_FRESH_BC verdict",
    )
    p.add_argument(
        "--flattening-threshold",
        type=float,
        default=DEFAULT_FLATTENING_THRESHOLD,
        help="beta_flat threshold below which VALUE_FLATTENING_DETECTED is flagged",
    )
    p.add_argument(
        "--n-bootstrap", type=int, default=500, help="Cluster bootstrap draws for critic"
    )
    p.add_argument(
        "--sco-ece-threshold",
        type=float,
        default=DEFAULT_SCO_ECE_THRESHOLD,
        help="South 1-3 ECE promotion threshold for SCO",
    )
    p.add_argument(
        "--sco-w4-err-threshold",
        type=float,
        default=DEFAULT_SCO_W4_ERR_THRESHOLD,
        help="West-4 PL120 calibration error promotion threshold for SCO",
    )
    p.add_argument(
        "--sco-vr-threshold",
        type=float,
        default=DEFAULT_SCO_VR_THRESHOLD,
        help="Minimum kyoku-boundary variance reduction ratio for PROMOTE_SCO",
    )
    p.add_argument("--seed", type=int, default=0, help="Deterministic RNG seed")
    p.add_argument("--json-out", type=str, default="", help="Optional JSON report output path")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.self_test:
        run_self_test(json_out=str(args.json_out))
        return 0
    if args.probes_npz or args.critic_npz or args.sco_npz:
        _run_npz_modes(args)
        return 0
    build_arg_parser().print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
