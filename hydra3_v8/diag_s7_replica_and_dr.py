"""Offline diagnostic and algorithm verification module for Report #7 & Wave-91C primitives.

Pure-NumPy, CPU-only implementations covering:

1. Report #7 Breakthrough #18 (`independent_replica_brier_decomp`):
   Exact independent posterior-replica Brier decomposition separating finite-bank
   sampling variance `V_W = 0.5 * mean((w1 - w2)^2)` from infinite-replica forecast
   Brier loss `mean((w1 - y) * (w2 - y))`, plus Brier-optimal blend `alpha_star`,
   prevalence-matching blend `alpha_mean`, cluster-robust SEs, and automatic
   `VARIANCE_DOMINATED` vs `SYSTEMATIC_GAP` verdict.

2. Report #7 Breakthrough #19 (`cross_replica_action_value_decomp`):
   Exact cross-replica Gram and cross-moment decomposition `(G_1, c_1, G_cross, c_cross)`,
   optimal single-replica linear correction `beta_1_star`, squared-risk improvement
   `c_1^T G_1^{-1} c_1`, and predicted `n`-replica optimal corrections `beta_n_star(n)`
   for `n in (1, 2, 4, 8, inf)`.

3. Wave-91C Primitive #1A (`doubly_robust_ron_value_rectify`):
   PPI++ / AIPW Doubly Robust immediate-Ron action-value estimator
   `Q_DR = Q_world + gamma * (p_dir - p_world) * delta_ron` (retaining full signal even
   on zero-support roots where `p_world == 0`) with grouped K-fold out-of-fold
   power-tuned `gamma* in [0, 1]`.

4. Wave-91C Primitive #3 (`bernoulli_deviance_trust_region_ep`):
   Exact convex Bernoulli-KL dual Newton solver
   `min_lam log sum_j p_j exp(lam^T phi_j) + sum_d tau_d log(1 - m_d + m_d exp(-lam_d / tau_d))`
   with explicit KL/ESS trust-region cap `KL(p_tilde || p_prior) <= eta_ess`, recovering
   exact Bayesian log-odds pooling at `M = 1`.

5. Report #7 Breakthroughs #10 & #11 (`symmetric_freq_severity_decomp`,
   `bidirectional_avoid4_ledger`):
   Exact bidirectional Avoid4 occupancy accounting `A_4 = -(60 / N) * (F_1 + F_3 - N)`,
   1v3 vs 3v1 Bucket-1 split, South-4 terminal fourth-place partition, and symmetric
   deal-in frequency-severity decomposition
   `(d_1 - d_0) * (r_1 + r_0) / 2 + (r_1 - r_0) * (d_1 + d_0) / 2`.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Literal

import numpy as np

DEFAULT_REPLICA_N_VALUES: tuple[int | float, ...] = (1, 2, 4, 8, math.inf)
_SINGULAR_RCOND: float = 1.0e-12


def _to_json_value(val: Any) -> Any:
    if hasattr(val, "to_dict"):
        return val.to_dict()
    if isinstance(val, np.ndarray):
        return float(val) if val.ndim == 0 else val.tolist()
    if isinstance(val, dict):
        return {str(k): _to_json_value(v) for k, v in val.items()}
    if isinstance(val, (tuple, list)):
        return [_to_json_value(v) for v in val]
    if isinstance(val, (np.floating, float)):
        fval = float(val)
        return None if not math.isfinite(fval) else fval
    if isinstance(val, np.integer):
        return int(val)
    if isinstance(val, np.bool_):
        return bool(val)
    return val


def _as_finite_1d(values: np.ndarray | Sequence[float], name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _as_finite_2d(values: np.ndarray | Sequence[Any], name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 1D or 2D, got shape {arr.shape}")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} must be non-empty, got shape {arr.shape}")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _clustered_mean_se(
    vals: np.ndarray,
    cluster_ids: np.ndarray | None = None,
) -> tuple[float, float, int]:
    """Exact sample mean and Taylor-linearized cluster-robust SE over possibly unequal clusters."""
    v = np.asarray(vals, dtype=np.float64).reshape(-1)
    n = int(v.size)
    if n == 0:
        return 0.0, 0.0, 0
    mu = float(np.mean(v))
    if cluster_ids is None:
        if n <= 1:
            return mu, 0.0, n
        diff = v - mu
        se = math.sqrt(max(0.0, float(np.sum(diff * diff)) / float(n * (n - 1))))
        return mu, se, n
    c = np.asarray(cluster_ids).reshape(-1)
    if int(c.shape[0]) != n:
        raise ValueError(f"cluster_ids length {int(c.shape[0])} != data length {n}")
    _, inv = np.unique(c, return_inverse=True)
    n_cl = int(np.max(inv)) + 1
    if n_cl <= 1:
        return mu, 0.0, n_cl
    cl_sums = np.bincount(inv, weights=v, minlength=n_cl)
    cl_cnts = np.bincount(inv, minlength=n_cl).astype(np.float64)
    resid = cl_sums - cl_cnts * mu
    se = math.sqrt(max(0.0, (n_cl / float(n_cl - 1)) * float(np.sum(resid * resid)))) / float(n)
    return mu, se, n_cl


def _make_grouped_kfold_splits(
    n_rows: int,
    n_folds: int,
    cluster_ids: np.ndarray | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic size-balanced LPT grouped K-fold splits with zero cluster leakage."""
    if n_rows < 1:
        raise ValueError(f"n_rows must be >= 1, got {n_rows}")
    if n_folds < 1:
        raise ValueError(f"n_folds must be >= 1, got {n_folds}")
    if cluster_ids is None:
        eff_folds = max(1, min(n_folds, n_rows))
        if eff_folds == 1:
            all_idx = np.arange(n_rows, dtype=np.intp)
            return [(all_idx, all_idx)]
        fold_ids = np.arange(n_rows, dtype=np.intp) % eff_folds
    else:
        g_arr = np.asarray(cluster_ids).reshape(-1)
        if int(g_arr.shape[0]) != n_rows:
            raise ValueError(f"cluster_ids length {int(g_arr.shape[0])} != n_rows {n_rows}")
        uniq_g, inv, counts = np.unique(g_arr, return_inverse=True, return_counts=True)
        n_grp = int(uniq_g.size)
        eff_folds = max(1, min(n_folds, n_grp))
        if eff_folds == 1:
            all_idx = np.arange(n_rows, dtype=np.intp)
            return [(all_idx, all_idx)]
        order = sorted(range(n_grp), key=lambda u: (-int(counts[u]), u))
        fold_loads = [0] * eff_folds
        grp_to_fold = np.empty(n_grp, dtype=np.intp)
        for u in order:
            best_f = min(range(eff_folds), key=lambda f: (fold_loads[f], f))
            grp_to_fold[u] = best_f
            fold_loads[best_f] += int(counts[u])
        fold_ids = grp_to_fold[inv]
    return [
        (np.flatnonzero(fold_ids != f), np.flatnonzero(fold_ids == f)) for f in range(eff_folds)
    ]


def _stable_sigmoid(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return `(sigmoid(x), 1 - sigmoid(x))` stably without overflow for any real `x`."""
    arr = np.asarray(x, dtype=np.float64)
    z = np.exp(-np.abs(arr))
    denom = 1.0 + z
    pos = arr >= 0.0
    sig = np.where(pos, 1.0 / denom, z / denom)
    one_minus = np.where(pos, z / denom, 1.0 / denom)
    return sig, one_minus


def _bernoulli_kl(mu: float, m: float) -> float:
    """Exact Bernoulli KL divergence `D_Bern(mu || m)` in nats."""
    term = 0.0
    if mu > 0.0:
        term += mu * math.log(mu / m)
    if mu < 1.0:
        term += (1.0 - mu) * math.log((1.0 - mu) / (1.0 - m))
    return max(0.0, term)


def _solve_symmetric_linear(gram: np.ndarray, rhs: np.ndarray, *, ridge: float = 0.0) -> np.ndarray:
    """Solve `(gram + ridge * I) beta = rhs`, falling back to SVD pseudoinverse if singular."""
    dim = int(gram.shape[0])
    mat = np.asarray(gram, dtype=np.float64)
    if ridge > 0.0:
        mat = mat + float(ridge) * np.eye(dim, dtype=np.float64)
    svals = np.linalg.svd(mat, compute_uv=False)
    max_sv = float(svals[0]) if svals.size > 0 else 0.0
    min_sv = float(svals[-1]) if svals.size > 0 else 0.0
    if max_sv <= 0.0:
        return np.zeros(dim, dtype=np.float64)
    if min_sv > _SINGULAR_RCOND * max_sv:
        return np.asarray(np.linalg.solve(mat, rhs), dtype=np.float64)
    return np.asarray(np.linalg.pinv(mat, rcond=_SINGULAR_RCOND) @ rhs, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class ReplicaBrierDecompResult:
    """Exact independent posterior-replica Brier decomposition (Report #7 §8.1-§8.2)."""

    n_samples: int
    n_clusters: int
    bs_w: float
    bs_w1: float
    bs_w2: float
    bs_d: float
    brier_gap: float
    finite_bank_var: float
    inf_replica_bs: float
    decomp_identity_err: float
    dw_sq: float
    dw_inf_sq: float
    alpha_star: float
    alpha_star_clipped: float
    alpha_star_inf: float
    alpha_identity_err: float
    bs_blend_star: float
    w_mean: float
    d_mean: float
    y_mean: float
    alpha_mean: float
    verdict: Literal["VARIANCE_DOMINATED", "SYSTEMATIC_GAP"]
    bs_w_se: float
    bs_d_se: float
    brier_gap_se: float
    finite_bank_var_se: float
    inf_replica_bs_se: float
    excess_over_direct_se: float

    @property
    def v_w(self) -> float:
        return self.finite_bank_var

    def to_dict(self) -> dict[str, Any]:
        return {f.name: _to_json_value(getattr(self, f.name)) for f in fields(self)}


def independent_replica_brier_decomp(
    w1: np.ndarray | Sequence[float],
    w2: np.ndarray | Sequence[float],
    d: np.ndarray | Sequence[float],
    y: np.ndarray | Sequence[float],
    cluster_ids: np.ndarray | Sequence[Any] | None = None,
) -> ReplicaBrierDecompResult:
    """Exact independent-replica Brier variance/bias decomposition and optimal blend analysis.

    Uses the symmetrized per-sample world Brier score `0.5 * ((w1 - y)^2 + (w2 - y)^2)`,
    which satisfies the exact pointwise algebraic identity:
        `bs_w == 0.5 * mean((w1 - w2)^2) + mean((w1 - y) * (w2 - y))`
    together with the exact Brier-optimal blend identity:
        `alpha_star == 0.5 + (bs_w - bs_d) / (2 * dw_sq)`.
    """
    a_w1 = _as_finite_1d(w1, "w1")
    a_w2 = _as_finite_1d(w2, "w2")
    a_d = _as_finite_1d(d, "d")
    a_y = _as_finite_1d(y, "y")
    n = int(a_w1.shape[0])
    if not (a_w2.shape[0] == n and a_d.shape[0] == n and a_y.shape[0] == n):
        raise ValueError(
            f"Length mismatch: w1={a_w1.shape[0]}, w2={a_w2.shape[0]}, "
            f"d={a_d.shape[0]}, y={a_y.shape[0]}"
        )
    cl_arr = None if cluster_ids is None else np.asarray(cluster_ids).reshape(-1)
    if cl_arr is not None and int(cl_arr.shape[0]) != n:
        raise ValueError(f"cluster_ids length {int(cl_arr.shape[0])} != n_samples {n}")

    e1 = a_w1 - a_y
    e2 = a_w2 - a_y
    ed = a_d - a_y
    bs_w1_vec = e1 * e1
    bs_w2_vec = e2 * e2
    bs_w_vec = 0.5 * (bs_w1_vec + bs_w2_vec)
    bs_d_vec = ed * ed
    vw_vec = 0.5 * (a_w1 - a_w2) ** 2
    inf_vec = e1 * e2
    gap_vec = bs_w_vec - bs_d_vec
    excess_vec = inf_vec - bs_d_vec

    bs_w, bs_w_se, n_cl = _clustered_mean_se(bs_w_vec, cl_arr)
    bs_d, bs_d_se, _ = _clustered_mean_se(bs_d_vec, cl_arr)
    brier_gap, brier_gap_se, _ = _clustered_mean_se(gap_vec, cl_arr)
    finite_bank_var, finite_bank_var_se, _ = _clustered_mean_se(vw_vec, cl_arr)
    inf_replica_bs, inf_replica_bs_se, _ = _clustered_mean_se(inf_vec, cl_arr)
    _, excess_over_direct_se, _ = _clustered_mean_se(excess_vec, cl_arr)

    bs_w1 = float(np.mean(bs_w1_vec))
    bs_w2 = float(np.mean(bs_w2_vec))
    decomp_identity_err = abs(bs_w - (finite_bank_var + inf_replica_bs))

    dw1 = a_d - a_w1
    dw2 = a_d - a_w2
    dw_sq = float(0.5 * (np.mean(dw1 * dw1) + np.mean(dw2 * dw2)))
    dw_inf_sq = float(np.mean(dw1 * dw2))
    num = float(0.5 * (np.mean((a_y - a_w1) * dw1) + np.mean((a_y - a_w2) * dw2)))

    if dw_sq > 1.0e-15:
        alpha_star = num / dw_sq
        alpha_formula = 0.5 + (bs_w - bs_d) / (2.0 * dw_sq)
        alpha_identity_err = abs(alpha_star - alpha_formula)
        alpha_star_clipped = min(1.0, max(0.0, alpha_star))
        bs_blend_star = bs_w - (num * num) / dw_sq
    else:
        alpha_star = math.nan
        alpha_identity_err = 0.0
        alpha_star_clipped = math.nan
        bs_blend_star = bs_w

    if dw_inf_sq > 1.0e-15:
        alpha_star_inf = 0.5 + (inf_replica_bs - bs_d) / (2.0 * dw_inf_sq)
    else:
        alpha_star_inf = math.nan

    w_mean = float(0.5 * (np.mean(a_w1) + np.mean(a_w2)))
    d_mean = float(np.mean(a_d))
    y_mean = float(np.mean(a_y))
    alpha_mean = (
        (y_mean - w_mean) / (d_mean - w_mean) if abs(d_mean - w_mean) > 1.0e-15 else math.nan
    )

    verdict: Literal["VARIANCE_DOMINATED", "SYSTEMATIC_GAP"] = (
        "VARIANCE_DOMINATED" if finite_bank_var > brier_gap else "SYSTEMATIC_GAP"
    )
    return ReplicaBrierDecompResult(
        n_samples=n,
        n_clusters=n_cl,
        bs_w=bs_w,
        bs_w1=bs_w1,
        bs_w2=bs_w2,
        bs_d=bs_d,
        brier_gap=brier_gap,
        finite_bank_var=finite_bank_var,
        inf_replica_bs=inf_replica_bs,
        decomp_identity_err=decomp_identity_err,
        dw_sq=dw_sq,
        dw_inf_sq=dw_inf_sq,
        alpha_star=alpha_star,
        alpha_star_clipped=alpha_star_clipped,
        alpha_star_inf=alpha_star_inf,
        alpha_identity_err=alpha_identity_err,
        bs_blend_star=bs_blend_star,
        w_mean=w_mean,
        d_mean=d_mean,
        y_mean=y_mean,
        alpha_mean=alpha_mean,
        verdict=verdict,
        bs_w_se=bs_w_se,
        bs_d_se=bs_d_se,
        brier_gap_se=brier_gap_se,
        finite_bank_var_se=finite_bank_var_se,
        inf_replica_bs_se=inf_replica_bs_se,
        excess_over_direct_se=excess_over_direct_se,
    )


@dataclass(frozen=True, slots=True)
class CrossReplicaActionValueResult:
    """Exact cross-replica action-value calibration decomposition (Report #7 §8.4)."""

    n_samples: int
    n_features: int
    ridge: float
    G_1: np.ndarray
    c_1: np.ndarray
    G_cross: np.ndarray
    c_cross: np.ndarray
    G_noise: np.ndarray
    c_noise: np.ndarray
    beta_1_star: np.ndarray
    beta_inf_star: np.ndarray
    beta_by_n: dict[int | float, np.ndarray]
    risk_improvement_1: float
    risk_improvement_by_n: dict[int | float, float]
    base_mse_1: float
    post_mse_1: float
    risk_identity_err: float
    g_cross_min_eig: float

    def G_n(self, n: float) -> np.ndarray:
        """Predicted `n`-replica Gram matrix `G_cross + (G_1 - G_cross) / n`."""
        inv_n = _validate_replica_inv_n(n)
        return self.G_cross + inv_n * self.G_noise

    def c_n(self, n: float) -> np.ndarray:
        """Predicted `n`-replica cross-moment `c_cross + (c_1 - c_cross) / n`."""
        inv_n = _validate_replica_inv_n(n)
        return self.c_cross + inv_n * self.c_noise

    def beta_n_star(self, n: float) -> np.ndarray:
        """Predicted optimal `n`-replica linear correction `G_n^{-1} c_n`."""
        return _solve_symmetric_linear(self.G_n(n), self.c_n(n), ridge=self.ridge)

    def risk_improvement_n(self, n: float) -> float:
        """Predicted `n`-replica squared-risk improvement `c_n^T beta_n_star`."""
        cn = self.c_n(n)
        bn = self.beta_n_star(n)
        return float(np.dot(cn, bn))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for f in fields(self):
            name = f.name
            val = getattr(self, name)
            if name in ("beta_by_n", "risk_improvement_by_n"):
                out[name] = {
                    ("inf" if math.isinf(float(k)) else str(int(k))): _to_json_value(v)
                    for k, v in val.items()
                }
            else:
                out[name] = _to_json_value(val)
        return out


def _validate_replica_inv_n(n: float) -> float:
    nf = float(n)
    if math.isinf(nf) and nf > 0.0:
        return 0.0
    if not math.isfinite(nf) or nf < 1.0:
        raise ValueError(f"Replica count n must be >= 1 or +inf, got {n}")
    return 1.0 / nf


def cross_replica_action_value_decomp(
    z1: np.ndarray | Sequence[Any],
    z2: np.ndarray | Sequence[Any],
    r1: np.ndarray | Sequence[float],
    r2: np.ndarray | Sequence[float],
    *,
    ridge: float = 0.0,
    n_values: Sequence[int | float] = DEFAULT_REPLICA_N_VALUES,
) -> CrossReplicaActionValueResult:
    """Separate systematic value correction from posterior-bank noise across two replicas.

    Computes exact symmetrized moments:
      - `G_1 = 0.5 * (Z1^T Z1 + Z2^T Z2) / N`, `c_1 = 0.5 * (Z1^T R1 + Z2^T R2) / N`
      - `G_cross = 0.5 * (Z1^T Z2 + Z2^T Z1) / N`, `c_cross = 0.5 * (Z1^T R2 + Z2^T R1) / N`
      - `G_noise = G_1 - G_cross == 0.5 * (Z1 - Z2)^T (Z1 - Z2) / N`
      - `c_noise = c_1 - c_cross == 0.5 * (Z1 - Z2)^T (R1 - R2) / N`
    and predicts `beta_n_star(n) = (G_cross + G_noise / n)^{-1} (c_cross + c_noise / n)`.
    """
    if ridge < 0.0 or not math.isfinite(ridge):
        raise ValueError(f"ridge must be finite and >= 0, got {ridge}")
    az1 = _as_finite_2d(z1, "z1")
    az2 = _as_finite_2d(z2, "z2")
    ar1 = _as_finite_1d(r1, "r1")
    ar2 = _as_finite_1d(r2, "r2")
    n, dim = int(az1.shape[0]), int(az1.shape[1])
    if az2.shape != (n, dim):
        raise ValueError(f"z2 shape {az2.shape} != z1 shape {(n, dim)}")
    if ar1.shape[0] != n or ar2.shape[0] != n:
        raise ValueError(f"Residual length mismatch: r1={ar1.shape[0]}, r2={ar2.shape[0]}, n={n}")

    inv_2n = 0.5 / float(n)
    g1 = inv_2n * (az1.T @ az1 + az2.T @ az2)
    g1 = 0.5 * (g1 + g1.T)
    c1 = inv_2n * (az1.T @ ar1 + az2.T @ ar2)

    g_cross = inv_2n * (az1.T @ az2 + az2.T @ az1)
    g_cross = 0.5 * (g_cross + g_cross.T)
    c_cross = inv_2n * (az1.T @ ar2 + az2.T @ ar1)

    g_noise = g1 - g_cross
    g_noise = 0.5 * (g_noise + g_noise.T)
    c_noise = c1 - c_cross

    beta_1 = _solve_symmetric_linear(g1, c1, ridge=ridge)
    beta_inf = _solve_symmetric_linear(g_cross, c_cross, ridge=ridge)

    beta_by_n: dict[int | float, np.ndarray] = {}
    risk_by_n: dict[int | float, float] = {}
    for nv in n_values:
        inv_n = _validate_replica_inv_n(nv)
        key: int | float = (
            math.inf if inv_n == 0.0 else int(nv) if float(nv).is_integer() else float(nv)
        )
        gn = g_cross + inv_n * g_noise
        cn = c_cross + inv_n * c_noise
        bn = _solve_symmetric_linear(gn, cn, ridge=ridge)
        beta_by_n[key] = bn
        risk_by_n[key] = float(np.dot(cn, bn))

    risk_imp_1 = float(np.dot(c1, beta_1))
    base_mse_1 = float(0.5 * (np.mean(ar1 * ar1) + np.mean(ar2 * ar2)))
    res1_post = ar1 - az1 @ beta_1
    res2_post = ar2 - az2 @ beta_1
    post_mse_1 = float(0.5 * (np.mean(res1_post * res1_post) + np.mean(res2_post * res2_post)))
    expected_reduction = (
        risk_imp_1 if ridge == 0.0 else float(2.0 * np.dot(c1, beta_1) - beta_1 @ g1 @ beta_1)
    )
    risk_identity_err = abs((base_mse_1 - post_mse_1) - expected_reduction)
    g_cross_min_eig = float(np.min(np.linalg.eigvalsh(g_cross)))

    return CrossReplicaActionValueResult(
        n_samples=n,
        n_features=dim,
        ridge=float(ridge),
        G_1=g1,
        c_1=c1,
        G_cross=g_cross,
        c_cross=c_cross,
        G_noise=g_noise,
        c_noise=c_noise,
        beta_1_star=beta_1,
        beta_inf_star=beta_inf,
        beta_by_n=beta_by_n,
        risk_improvement_1=risk_imp_1,
        risk_improvement_by_n=risk_by_n,
        base_mse_1=base_mse_1,
        post_mse_1=post_mse_1,
        risk_identity_err=risk_identity_err,
        g_cross_min_eig=g_cross_min_eig,
    )


@dataclass(frozen=True, slots=True)
class DoublyRobustRectifyResult:
    """Output of PPI++ / AIPW Doubly Robust immediate-Ron action-value rectification."""

    q_dr: np.ndarray
    q_dr_full: np.ndarray
    rectification_signal: np.ndarray
    gamma_star: float
    gamma_raw: float
    gamma_oof_mean: float
    gamma_per_row: np.ndarray
    fold_gammas: tuple[float, ...]
    mode: Literal["fixed_gamma", "grouped_kfold_oof", "default_aipw"]
    n_samples: int
    n_clusters: int
    n_folds_used: int
    zero_support_count: int
    mse_world: float | None
    mse_dr: float | None
    mse_gain: float | None
    mse_gain_se: float | None
    zero_support_mse_world: float | None
    zero_support_mse_dr: float | None

    def to_dict(self) -> dict[str, Any]:
        return {f.name: _to_json_value(getattr(self, f.name)) for f in fields(self)}


def _fit_dr_gamma(u: np.ndarray, resid: np.ndarray) -> tuple[float, float]:
    denom = float(np.dot(u, u))
    if denom <= 1.0e-18:
        return 0.0, 0.0
    raw = float(np.dot(u, resid)) / denom
    return min(1.0, max(0.0, raw)), raw


def doubly_robust_ron_value_rectify(
    q_world: np.ndarray | Sequence[float],
    p_world: np.ndarray | Sequence[float],
    p_dir: np.ndarray | Sequence[float],
    delta_ron: np.ndarray | Sequence[float],
    gamma: float | None = None,
    t_truth: np.ndarray | Sequence[float] | None = None,
    cluster_ids: np.ndarray | Sequence[Any] | None = None,
    *,
    n_folds: int = 5,
) -> DoublyRobustRectifyResult:
    """PPI++ / AIPW Doubly Robust immediate-Ron value estimator with grouped K-fold OOF `gamma*`.

    Computes `Q_DR = Q_world + gamma * (p_dir - p_world) * delta_ron`. Unlike multiplicative
    world reweighting, the additive correction remains active and exact even on zero-support
    roots where `p_world == 0`. When `gamma is None` and `t_truth` is provided, fits fold-local
    `gamma* in [0, 1]` using cluster-grouped K-fold cross-validation so `q_dr` is strictly OOF.
    """
    if n_folds < 1:
        raise ValueError(f"n_folds must be >= 1, got {n_folds}")
    if gamma is not None and not math.isfinite(float(gamma)):
        raise ValueError(f"gamma must be finite, got {gamma}")

    aq = np.asarray(q_world, dtype=np.float64)
    apw = np.asarray(p_world, dtype=np.float64)
    apd = np.asarray(p_dir, dtype=np.float64)
    adr = np.asarray(delta_ron, dtype=np.float64)
    if aq.ndim not in (1, 2) or aq.size == 0:
        raise ValueError(f"q_world must be non-empty 1D or 2D, got shape {aq.shape}")
    orig_shape = aq.shape
    for nm, arr in (("p_world", apw), ("p_dir", apd), ("delta_ron", adr)):
        if arr.shape != orig_shape:
            raise ValueError(f"{nm} shape {arr.shape} != q_world shape {orig_shape}")
    if not all(bool(np.all(np.isfinite(a))) for a in (aq, apw, apd, adr)):
        raise ValueError("q_world, p_world, p_dir, and delta_ron must all be finite")

    at_flat: np.ndarray | None = None
    if t_truth is not None:
        at = np.asarray(t_truth, dtype=np.float64)
        if at.shape != orig_shape:
            raise ValueError(f"t_truth shape {at.shape} != q_world shape {orig_shape}")
        if not bool(np.all(np.isfinite(at))):
            raise ValueError("t_truth contains non-finite values")
        at_flat = at.reshape(-1)

    q_flat = aq.reshape(-1)
    pw_flat = apw.reshape(-1)
    pd_flat = apd.reshape(-1)
    dr_flat = adr.reshape(-1)
    n_total = int(q_flat.size)

    cl_flat: np.ndarray | None = None
    if cluster_ids is not None:
        c_raw = np.asarray(cluster_ids)
        if aq.ndim == 2 and c_raw.ndim == 1 and int(c_raw.shape[0]) == int(aq.shape[0]):
            cl_flat = np.repeat(c_raw, int(aq.shape[1]))
        else:
            cl_flat = c_raw.reshape(-1)
            if int(cl_flat.shape[0]) != n_total:
                raise ValueError(
                    f"cluster_ids length {int(cl_flat.shape[0])} incompatible with shape {orig_shape}"
                )

    u_flat = (pd_flat - pw_flat) * dr_flat
    zero_mask = pw_flat <= 0.0
    zero_cnt = int(np.sum(zero_mask))

    if gamma is not None:
        g_val = float(gamma)
        gamma_per_flat = np.full(n_total, g_val, dtype=np.float64)
        q_dr_flat = q_flat + g_val * u_flat
        q_dr_full_flat = q_dr_flat.copy()
        gamma_star = g_val
        gamma_raw = g_val
        gamma_oof_mean = g_val
        fold_gammas: tuple[float, ...] = (g_val,)
        n_folds_used = 1
        mode: Literal["fixed_gamma", "grouped_kfold_oof", "default_aipw"] = "fixed_gamma"
    elif at_flat is None:
        g_val = 1.0
        gamma_per_flat = np.full(n_total, g_val, dtype=np.float64)
        q_dr_flat = q_flat + u_flat
        q_dr_full_flat = q_dr_flat.copy()
        gamma_star = g_val
        gamma_raw = g_val
        gamma_oof_mean = g_val
        fold_gammas = (g_val,)
        n_folds_used = 1
        mode = "default_aipw"
    else:
        resid_flat = at_flat - q_flat
        gamma_star, gamma_raw = _fit_dr_gamma(u_flat, resid_flat)
        splits = _make_grouped_kfold_splits(n_total, n_folds=n_folds, cluster_ids=cl_flat)
        n_folds_used = len(splits)
        gamma_per_flat = np.empty(n_total, dtype=np.float64)
        q_dr_flat = np.empty(n_total, dtype=np.float64)
        f_list: list[float] = []
        for tr_idx, va_idx in splits:
            gf, _ = _fit_dr_gamma(u_flat[tr_idx], resid_flat[tr_idx])
            f_list.append(gf)
            gamma_per_flat[va_idx] = gf
            q_dr_flat[va_idx] = q_flat[va_idx] + gf * u_flat[va_idx]
        fold_gammas = tuple(f_list)
        gamma_oof_mean = float(np.mean(f_list))
        q_dr_full_flat = q_flat + gamma_star * u_flat
        mode = "grouped_kfold_oof"

    if cl_flat is None:
        n_clusters = n_total
    else:
        n_clusters = int(np.unique(cl_flat).size)

    mse_world: float | None = None
    mse_dr: float | None = None
    mse_gain: float | None = None
    mse_gain_se: float | None = None
    zero_mse_w: float | None = None
    zero_mse_dr: float | None = None
    if at_flat is not None:
        se_w = (q_flat - at_flat) ** 2
        se_dr = (q_dr_flat - at_flat) ** 2
        mse_world = float(np.mean(se_w))
        mse_dr = float(np.mean(se_dr))
        mse_gain, mse_gain_se, n_clusters = _clustered_mean_se(se_w - se_dr, cl_flat)
        if zero_cnt > 0:
            zero_mse_w = float(np.mean(se_w[zero_mask]))
            zero_mse_dr = float(np.mean(se_dr[zero_mask]))

    return DoublyRobustRectifyResult(
        q_dr=q_dr_flat.reshape(orig_shape),
        q_dr_full=q_dr_full_flat.reshape(orig_shape),
        rectification_signal=u_flat.reshape(orig_shape),
        gamma_star=gamma_star,
        gamma_raw=gamma_raw,
        gamma_oof_mean=gamma_oof_mean,
        gamma_per_row=gamma_per_flat.reshape(orig_shape),
        fold_gammas=fold_gammas,
        mode=mode,
        n_samples=n_total,
        n_clusters=n_clusters,
        n_folds_used=n_folds_used,
        zero_support_count=zero_cnt,
        mse_world=mse_world,
        mse_dr=mse_dr,
        mse_gain=mse_gain,
        mse_gain_se=mse_gain_se,
        zero_support_mse_world=zero_mse_w,
        zero_support_mse_dr=zero_mse_dr,
    )


@dataclass(frozen=True, slots=True)
class BernoulliEpResult:
    """Output of the convex Bernoulli-KL dual Newton solver with KL/ESS trust-region cap."""

    p_tilde: np.ndarray
    p_unconstrained: np.ndarray
    lam: np.ndarray
    lam_eff: np.ndarray
    mu_prior: np.ndarray
    mu_unconstrained: np.ndarray
    mu_tilde: np.ndarray
    dual_obj_active: float
    dual_obj_total: float
    primal_obj: float
    duality_gap: float
    kl_unconstrained: float
    kl_div: float
    ess_prior: float
    ess_unconstrained: float
    ess_tilde: float
    ess_ratio: float
    trust_region_active: bool
    trust_region_scale: float
    grad_norm: float
    iters: int
    converged: bool

    def to_dict(self) -> dict[str, Any]:
        return {f.name: _to_json_value(getattr(self, f.name)) for f in fields(self)}


def _kl_along_ray(
    log_p: np.ndarray, scores: np.ndarray, scale: float
) -> tuple[float, float, np.ndarray]:
    """Compute `(KL(p_s || p), dKL/ds, p_s)` along exponential tilting `log_p + scale * scores`."""
    z = log_p + scale * scores
    z_max = float(np.max(z))
    ex = np.exp(np.maximum(z - z_max, -745.0))
    s_ex = float(np.sum(ex))
    p_s = ex / s_ex
    log_z = z_max + math.log(s_ex)
    mean_g = float(np.dot(p_s, scores))
    kl = max(0.0, scale * mean_g - log_z)
    centered = scores - mean_g
    var_g = max(0.0, float(np.dot(p_s, centered * centered)))
    return kl, scale * var_g, p_s


def bernoulli_deviance_trust_region_ep(
    p_prior: np.ndarray | Sequence[float],
    phi_ron: np.ndarray | Sequence[Any],
    m_dir: np.ndarray | Sequence[float] | float,
    tau: np.ndarray | Sequence[float] | float = 1.0,
    eta_ess: float = 0.7,
    max_iter: int = 12,
    *,
    tol: float = 1.0e-12,
    m_eps: float = 1.0e-12,
) -> BernoulliEpResult:
    """Solve the M-D convex Bernoulli-KL dual Newton problem with KL/ESS trust-region cap.

    Minimizes:
        `F(lam) = log sum_j p_j exp(lam^T phi_j) + sum_d tau_d log(1 - m_d + m_d exp(-lam_d / tau_d))`
    which is the exact Lagrange dual of:
        `min_{p_tilde in Delta} KL(p_tilde || p_prior) + sum_d tau_d D_Bern((p_tilde^T phi)_d || m_d)`.
    At `M = 1` with binary `phi_j in {0, 1}`, the unconstrained solution equals exact Bayesian
    log-odds pooling:
        `logit(mu*) = (1 / (1 + tau)) * logit(mu_prior) + (tau / (1 + tau)) * logit(m_dir)`.
    When `KL(p_unconstrained || p_prior) > eta_ess`, solves `KL(p(s * lam) || p_prior) == eta_ess`
    via safeguarded Newton-bisection along the monotone exponential-tilting ray.
    """
    if max_iter < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter}")
    if tol <= 0.0 or not math.isfinite(tol):
        raise ValueError(f"tol must be finite and > 0, got {tol}")
    if not (0.0 < m_eps < 0.5):
        raise ValueError(f"m_eps must lie in (0, 0.5), got {m_eps}")
    if math.isnan(eta_ess) or eta_ess < 0.0:
        raise ValueError(f"eta_ess must be >= 0 or +inf, got {eta_ess}")

    p_raw = _as_finite_1d(p_prior, "p_prior")
    if bool(np.any(p_raw < 0.0)):
        raise ValueError("p_prior must be non-negative")
    phi_all = _as_finite_2d(phi_ron, "phi_ron")
    k_sz, m_sz = int(phi_all.shape[0]), int(phi_all.shape[1])
    if int(p_raw.shape[0]) != k_sz:
        raise ValueError(f"p_prior length {p_raw.shape[0]} != phi_ron rows {k_sz}")
    if float(np.min(phi_all)) < -1.0e-12 or float(np.max(phi_all)) > 1.0 + 1.0e-12:
        raise ValueError("phi_ron entries must lie in [0, 1]")

    m_arr = np.asarray(m_dir, dtype=np.float64).reshape(-1)
    if int(m_arr.shape[0]) != m_sz:
        raise ValueError(f"m_dir length {m_arr.shape[0]} != phi_ron cols {m_sz}")
    if not bool(np.all(np.isfinite(m_arr))):
        raise ValueError("m_dir contains non-finite values")
    if float(np.min(m_arr)) < 0.0 or float(np.max(m_arr)) > 1.0:
        raise ValueError("m_dir entries must lie in [0, 1]")

    tau_arr = np.broadcast_to(np.asarray(tau, dtype=np.float64), (m_sz,)).copy()
    if not bool(np.all(np.isfinite(tau_arr))) or bool(np.any(tau_arr < 0.0)):
        raise ValueError("tau must be finite and non-negative")

    valid_idx = np.flatnonzero(p_raw > 0.0)
    if valid_idx.size == 0:
        raise ValueError("p_prior must have positive total mass")
    p_v = p_raw[valid_idx] / float(np.sum(p_raw[valid_idx]))
    n_valid = int(valid_idx.size)
    phi_v = np.clip(phi_all[valid_idx], 0.0, 1.0)
    log_p_v = np.log(p_v)
    ess_prior = 1.0 / max(float(np.sum(p_v * p_v)), 1.0e-30)

    m_clip = np.clip(m_arr, m_eps, 1.0 - m_eps)
    mu_prior = p_v @ phi_v

    # Columns constant on supp(p_prior) cannot change the softmax p_tilde; decouple them cleanly.
    phi_centered0 = phi_v - mu_prior[None, :]
    var_prior = p_v @ (phi_centered0 * phi_centered0)
    active_cols = np.flatnonzero((tau_arr > 0.0) & (var_prior > 1.0e-15))
    inactive_pos_tau = np.flatnonzero((tau_arr > 0.0) & (var_prior <= 1.0e-15))

    const_primal = 0.0
    for d_idx in inactive_pos_tau:
        const_primal += float(tau_arr[d_idx]) * _bernoulli_kl(
            float(mu_prior[d_idx]), float(m_clip[d_idx])
        )

    lam_full = np.zeros(m_sz, dtype=np.float64)
    p_uncon_v = p_v.copy()
    iters = 0
    grad_norm = 0.0
    dual_active = 0.0
    converged = True

    if active_cols.size > 0:
        phi_a = phi_v[:, active_cols]
        tau_a = tau_arr[active_cols]
        inv_tau_a = 1.0 / tau_a
        m_a = m_clip[active_cols]
        log_1m_a = np.log(1.0 - m_a)
        logit_m_a = np.log(m_a) - log_1m_a
        n_act = int(active_cols.size)
        lam_a = np.zeros(n_act, dtype=np.float64)

        def _eval_dual(
            lv: np.ndarray,
        ) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            z = log_p_v + phi_a @ lv
            z_max = float(np.max(z))
            ex = np.exp(np.maximum(z - z_max, -745.0))
            s_ex = float(np.sum(ex))
            p_cur = ex / s_ex
            log_z = z_max + math.log(s_ex)
            mu_cur = p_cur @ phi_a

            arg = logit_m_a - lv * inv_tau_a
            q_cur, one_m_q = _stable_sigmoid(arg)
            softplus = np.logaddexp(0.0, arg)
            dual_val = log_z + float(np.dot(tau_a, log_1m_a + softplus))
            grad = mu_cur - q_cur

            diff = phi_a - mu_cur[None, :]
            cov_phi = (diff.T * p_cur) @ diff
            hess = cov_phi + np.diag((q_cur * one_m_q) * inv_tau_a)
            return dual_val, grad, hess, p_cur, mu_cur

        dual_active, grad, hess, p_uncon_v, _ = _eval_dual(lam_a)
        grad_norm = float(np.linalg.norm(grad))
        converged = grad_norm <= tol
        eye_a = np.eye(n_act, dtype=np.float64)

        for it in range(1, max_iter + 1):
            if grad_norm <= tol:
                converged = True
                break
            iters = it
            try:
                step = np.linalg.solve(hess, grad)
            except np.linalg.LinAlgError:
                step = np.linalg.solve(hess + 1.0e-12 * eye_a, grad)
            slope = float(np.dot(grad, step))
            if not math.isfinite(slope) or slope <= 0.0:
                step = np.linalg.solve(hess + 1.0e-9 * eye_a, grad)
                slope = float(np.dot(grad, step))

            lr = 1.0
            accepted = False
            for _ in range(30):
                cand = lam_a - lr * step
                c_dual, c_grad, c_hess, c_p, _ = _eval_dual(cand)
                if math.isfinite(c_dual) and c_dual <= dual_active - 1.0e-4 * lr * max(slope, 0.0):
                    lam_a, dual_active, grad, hess, p_uncon_v = cand, c_dual, c_grad, c_hess, c_p
                    grad_norm = float(np.linalg.norm(grad))
                    accepted = True
                    break
                lr *= 0.5
            if not accepted:
                break
        converged = grad_norm <= tol
        lam_full[active_cols] = lam_a

    scores_v = phi_v @ lam_full
    kl_uncon, _, p_uncon_v = _kl_along_ray(log_p_v, scores_v, 1.0)
    mu_uncon = p_uncon_v @ phi_v

    primal_obj = kl_uncon + const_primal
    for d_idx in active_cols:
        primal_obj += float(tau_arr[d_idx]) * _bernoulli_kl(
            float(mu_uncon[d_idx]), float(m_clip[d_idx])
        )
    dual_total = dual_active - const_primal
    duality_gap = abs(primal_obj + dual_total)

    tr_active = False
    tr_scale = 1.0
    p_tilde_v = p_uncon_v
    kl_div = kl_uncon
    if math.isfinite(eta_ess) and kl_uncon > eta_ess:
        tr_active = True
        if eta_ess <= 0.0:
            tr_scale = 0.0
            p_tilde_v = p_v.copy()
            kl_div = 0.0
        else:
            lo, hi = 0.0, 1.0
            s_cur = math.sqrt(eta_ess / max(kl_uncon, 1.0e-30))
            s_cur = min(max(s_cur, 1.0e-6), 1.0 - 1.0e-6)
            for _ in range(28):
                k_val, dk_val, p_cur = _kl_along_ray(log_p_v, scores_v, s_cur)
                err = k_val - eta_ess
                if err > 0.0:
                    hi = s_cur
                else:
                    lo = s_cur
                p_tilde_v = p_cur
                kl_div = k_val
                if abs(err) <= 1.0e-13 * max(1.0, eta_ess) or (hi - lo) <= 1.0e-14:
                    break
                if dk_val > 1.0e-18:
                    s_newt = s_cur - err / dk_val
                    s_cur = s_newt if lo < s_newt < hi else 0.5 * (lo + hi)
                else:
                    s_cur = 0.5 * (lo + hi)
            # Final safeguard to guarantee kl_div <= eta_ess even under last-ULP rounding.
            if kl_div > eta_ess:
                s_cur = lo
                kl_div, _, p_tilde_v = _kl_along_ray(log_p_v, scores_v, s_cur)
            tr_scale = s_cur

    p_tilde_full = np.zeros(k_sz, dtype=np.float64)
    p_uncon_full = np.zeros(k_sz, dtype=np.float64)
    p_tilde_full[valid_idx] = p_tilde_v
    p_uncon_full[valid_idx] = p_uncon_v
    mu_tilde = p_tilde_v @ phi_v
    ess_uncon = 1.0 / max(float(np.sum(p_uncon_v * p_uncon_v)), 1.0e-30)
    ess_tilde = 1.0 / max(float(np.sum(p_tilde_v * p_tilde_v)), 1.0e-30)

    return BernoulliEpResult(
        p_tilde=p_tilde_full,
        p_unconstrained=p_uncon_full,
        lam=lam_full,
        lam_eff=tr_scale * lam_full,
        mu_prior=mu_prior,
        mu_unconstrained=mu_uncon,
        mu_tilde=mu_tilde,
        dual_obj_active=dual_active,
        dual_obj_total=dual_total,
        primal_obj=primal_obj,
        duality_gap=duality_gap,
        kl_unconstrained=kl_uncon,
        kl_div=kl_div,
        ess_prior=ess_prior,
        ess_unconstrained=ess_uncon,
        ess_tilde=ess_tilde,
        ess_ratio=ess_tilde / float(n_valid),
        trust_region_active=tr_active,
        trust_region_scale=tr_scale,
        grad_norm=grad_norm,
        iters=iters,
        converged=converged,
    )


@dataclass(frozen=True, slots=True)
class FreqSeverityDecomp:
    """Exact symmetric deal-in frequency-severity decomposition (Report #7 §2.1)."""

    d0: float
    r0: float
    d1: float
    r1: float
    rate0: float
    rate1: float
    total_diff: float
    freq_term: float
    sev_term: float
    freq_share: float
    sev_share: float
    identity_err: float

    def to_dict(self) -> dict[str, Any]:
        return {f.name: _to_json_value(getattr(self, f.name)) for f in fields(self)}


def symmetric_freq_severity_decomp(
    d0: float,
    r0: float,
    d1: float,
    r1: float,
) -> FreqSeverityDecomp:
    """Decompose `d1 * r1 - d0 * r0` symmetrically into frequency and severity terms.

    Satisfies exact conservation and swap-antisymmetry:
        `d1 * r1 - d0 * r0 == (d1 - d0) * (r1 + r0) / 2 + (r1 - r0) * (d1 + d0) / 2`.
    """
    fd0, fr0, fd1, fr1 = float(d0), float(r0), float(d1), float(r1)
    if not all(math.isfinite(x) for x in (fd0, fr0, fd1, fr1)):
        raise ValueError("d0, r0, d1, r1 must all be finite")
    rate0 = fd0 * fr0
    rate1 = fd1 * fr1
    total_diff = rate1 - rate0
    freq_term = (fd1 - fd0) * 0.5 * (fr1 + fr0)
    sev_term = (fr1 - fr0) * 0.5 * (fd1 + fd0)
    identity_err = abs(total_diff - (freq_term + sev_term))
    if abs(total_diff) > 1.0e-15:
        freq_share = freq_term / total_diff
        sev_share = sev_term / total_diff
    else:
        freq_share = math.nan
        sev_share = math.nan
    return FreqSeverityDecomp(
        d0=fd0,
        r0=fr0,
        d1=fd1,
        r1=fr1,
        rate0=rate0,
        rate1=rate1,
        total_diff=total_diff,
        freq_term=freq_term,
        sev_term=sev_term,
        freq_share=freq_share,
        sev_share=sev_share,
        identity_err=identity_err,
    )


@dataclass(frozen=True, slots=True)
class BotAvoid4Row:
    """Exact bidirectional fourth-place and deal-in counts for one opponent bot."""

    bot: str
    n_per_dir: int
    raw_counts_exact: bool
    f1_fourths: int
    f3_fourths: int
    total_fourths: int
    raw_avoid4: float
    saved_raw_avoid4: float | None
    aivat_avoid4: float | None
    s1_2nd_to_4th_all: int
    s1_3rd_to_4th_all: int
    s1_2nd3rd_to_4th_all: int
    other_origins_all: int
    s1_2nd3rd_to_4th_1v3: int
    other_origins_1v3: int
    s1_2nd3rd_to_4th_3v1: int
    other_origins_3v1: int
    s4_4th_count_all: int
    s4_4th_escape_count_all: int
    s4_4th_escape_rate_all: float
    s4_stayed_4th_all: int
    s4_2nd3rd_to_4th_all: int
    s4_remaining_all: int
    candidate_kyokus_all: int
    dealins_all: int
    dealin_rank_drop_all: int
    dealin_drop_to_4th_all: int
    dealin_rate_all: float
    rank_drop_given_dealin_all: float
    drop_to_4th_given_dealin_all: float

    def to_dict(self) -> dict[str, Any]:
        return {f.name: _to_json_value(getattr(self, f.name)) for f in fields(self)}


@dataclass(frozen=True, slots=True)
class BotAvoid4Diff:
    """Exact difference ledger against the reference opponent bot (Report #7 §1.2-§2.1)."""

    bot: str
    ref_bot: str
    delta_total_fourths: int
    delta_s1_2nd3rd_all: int
    delta_other_all: int
    b1_share_all: float
    delta_raw_avoid4: float
    delta_raw_avoid4_b1: float
    delta_s1_2nd3rd_1v3: int
    delta_other_1v3: int
    delta_s1_2nd3rd_3v1: int
    delta_other_3v1: int
    delta_s4_stayed_4th: int
    delta_s4_2nd3rd_to_4th: int
    delta_s4_remaining: int
    delta_dealins: int
    delta_rank_drop_dealins: int
    predicted_rank_drop_at_ref_r: float
    rank_drop_decomp: FreqSeverityDecomp
    drop_to_4th_decomp: FreqSeverityDecomp

    def to_dict(self) -> dict[str, Any]:
        return {f.name: _to_json_value(getattr(self, f.name)) for f in fields(self)}


@dataclass(frozen=True, slots=True)
class BidirectionalAvoid4Ledger:
    """Complete Report #7 §1-§2 bidirectional Avoid4 placement and deal-in ledger."""

    source_path: str | None
    arm: str | None
    ref_bot: str
    bot_order: tuple[str, ...]
    rows: dict[str, BotAvoid4Row]
    diffs_vs_ref: dict[str, BotAvoid4Diff]
    report_lines: tuple[str, ...]

    def format_report(self) -> str:
        return "\n".join(self.report_lines)

    def to_dict(self) -> dict[str, Any]:
        return {f.name: _to_json_value(getattr(self, f.name)) for f in fields(self)}


def _resolve_sibling_bot_json(
    bot_name: str,
    bot_entry: Mapping[str, Any],
    base_dir: Path | None,
) -> Mapping[str, Any] | None:
    candidates: list[Path] = []
    raw_jp = bot_entry.get("json_path")
    if isinstance(raw_jp, str) and raw_jp:
        p = Path(raw_jp)
        candidates.append(p)
        if base_dir is not None:
            candidates.append(base_dir / p.name)
    if base_dir is not None:
        candidates.append(base_dir / f"avoid4_{bot_name}.json")
    for cand in candidates:
        if cand.is_file():
            loaded = json.loads(cand.read_text(encoding="utf-8"))
            if isinstance(loaded, Mapping):
                return loaded
    return None


def _extract_bots_block(
    data: Mapping[str, Any],
) -> tuple[Mapping[str, Mapping[str, Any]], int | None, str | None]:
    root = data
    if "stages" in root and isinstance(root["stages"], Mapping):
        st2 = root["stages"].get("stage2_avoid4")
        if isinstance(st2, Mapping):
            root = st2
    games_top = root.get("games")
    games_int = int(games_top) if games_top is not None else None
    champ = root.get("champion")
    if isinstance(champ, Mapping) and isinstance(champ.get("bots"), Mapping):
        arm = champ.get("arm")
        return champ["bots"], games_int, (str(arm) if arm is not None else None)
    if isinstance(root.get("bots"), Mapping):
        arm = root.get("arm")
        return root["bots"], games_int, (str(arm) if arm is not None else None)
    raise ValueError("Input JSON does not contain a champion.bots or bots mapping")


def _build_bot_avoid4_row(
    bot_name: str,
    bot_entry: Mapping[str, Any],
    games_top: int | None,
    base_dir: Path | None,
) -> BotAvoid4Row:
    sibling = _resolve_sibling_bot_json(bot_name, bot_entry, base_dir)
    games_total = int(bot_entry.get("games_completed", games_top or 0))
    n_per_dir = games_total // 2 if games_total > 0 else 0

    raw_exact = False
    saved_raw_a4: float | None = None
    f1_fourths = 0
    f3_fourths = 0

    d1_src = bot_entry.get("dir_1v3")
    d3_src = bot_entry.get("dir_3v1_opp")
    if sibling is not None:
        d1_src = sibling.get("dir_1v3", d1_src)
        d3_src = sibling.get("dir_3v1_opp", d3_src)
        raw_dec = sibling.get("raw_pl120_decomp")
        if isinstance(raw_dec, Mapping) and raw_dec.get("pl120_avoid4") is not None:
            saved_raw_a4 = float(raw_dec["pl120_avoid4"])

    if "f1_fourths" in bot_entry and "f3_fourths" in bot_entry:
        f1_fourths = int(bot_entry["f1_fourths"])
        f3_fourths = int(bot_entry["f3_fourths"])
        if "n_per_dir" in bot_entry:
            n_per_dir = int(bot_entry["n_per_dir"])
        raw_exact = True
    elif isinstance(d1_src, Mapping) and isinstance(d3_src, Mapping):
        n1 = int(d1_src.get("games", n_per_dir))
        n3 = int(d3_src.get("games", n_per_dir))
        if n1 <= 0 or n1 != n3:
            raise ValueError(f"Bot {bot_name}: mismatched directional game counts ({n1}, {n3})")
        n_per_dir = n1
        rr1 = d1_src.get("raw_rank_rates")
        rr3 = d3_src.get("raw_rank_rates")
        if (
            isinstance(rr1, Sequence)
            and isinstance(rr3, Sequence)
            and len(rr1) == 4
            and len(rr3) == 4
        ):
            f1_fourths = round(float(rr1[3]) * n_per_dir)
            opp_3v1_fourths = round(float(rr3[3]) * n_per_dir)
            f3_fourths = n_per_dir - opp_3v1_fourths
            raw_exact = True

    if n_per_dir <= 0:
        raise ValueError(f"Bot {bot_name}: could not determine matches per direction N")

    if not raw_exact:
        rr = bot_entry.get("rank_rates")
        if isinstance(rr, Sequence) and len(rr) == 4:
            p4_eff = float(rr[3])
            tot_est = round(2.0 * n_per_dir * (p4_eff + 0.25))
            f1_fourths = round(n_per_dir * p4_eff)
            f3_fourths = tot_est - f1_fourths
        else:
            raise ValueError(f"Bot {bot_name}: missing directional counts and rank_rates")

    total_fourths = f1_fourths + f3_fourths
    raw_avoid4 = -(60.0 / float(n_per_dir)) * float(total_fourths - n_per_dir)

    decomp_aivat = bot_entry.get("pl120_decomp")
    aivat_a4 = (
        float(decomp_aivat["pl120_avoid4"])
        if isinstance(decomp_aivat, Mapping) and decomp_aivat.get("pl120_avoid4") is not None
        else None
    )

    b_1v3 = bot_entry.get("avoid4_buckets")
    b_all = bot_entry.get("avoid4_buckets_all")
    if b_1v3 is None or b_all is None:
        raise ValueError(f"Bot {bot_name}: missing avoid4_buckets or avoid4_buckets_all")
    if not isinstance(b_1v3, Mapping) or not isinstance(b_all, Mapping):
        raise TypeError(f"Bot {bot_name}: avoid4_buckets and avoid4_buckets_all must be mappings")

    b1_1v3 = b_1v3["b1_entry_4th"]
    b1_all = b_all["b1_entry_4th"]
    b2_all = b_all["b2_oorasu_escape"]
    b5_all = b_all["b5_dealin_rank_impact"]

    s1_2_all = int(b1_all["s1_2nd_to_4th_count"])
    s1_3_all = int(b1_all["s1_3rd_to_4th_count"])
    s1_23_all = int(b1_all["s1_2nd3rd_to_4th_count"])
    other_all = total_fourths - s1_23_all

    s1_23_1v3 = int(b1_1v3["s1_2nd3rd_to_4th_count"])
    other_1v3 = f1_fourths - s1_23_1v3
    s1_23_3v1 = s1_23_all - s1_23_1v3
    other_3v1 = f3_fourths - s1_23_3v1

    s4_4th_cnt = int(b2_all["s4_4th_count"])
    s4_esc_cnt = int(b2_all["s4_4th_escape_count"])
    s4_esc_rate = float(s4_esc_cnt) / float(s4_4th_cnt) if s4_4th_cnt > 0 else math.nan
    s4_stayed = s4_4th_cnt - s4_esc_cnt
    s4_23_to_4 = int(b1_all["s4_2nd3rd_to_4th_count"])
    s4_rem = total_fourths - s4_stayed - s4_23_to_4

    dealins_all = int(b5_all["dealins"])
    rdrop_all = int(b5_all["dealin_rank_drop"])
    d4_all = int(b5_all["dealin_drop_to_4th"])

    kyokus_all = 0
    if sibling is not None and isinstance(sibling.get("combat_all"), Mapping):
        k_val = sibling["combat_all"].get("kyokus")
        if k_val is not None:
            kyokus_all = int(k_val)
    if kyokus_all <= 0 and "candidate_kyokus_all" in bot_entry:
        kyokus_all = int(bot_entry["candidate_kyokus_all"])
    if kyokus_all <= 0:
        rdrop_pk = float(b5_all.get("dealin_rank_drop_per_kyoku", 0.0))
        if rdrop_pk > 0.0 and rdrop_all > 0:
            kyokus_all = round(float(rdrop_all) / rdrop_pk)
        else:
            d4_pk = float(b5_all.get("dealin_drop_to_4th_per_kyoku", 0.0))
            if d4_pk > 0.0 and d4_all > 0:
                kyokus_all = round(float(d4_all) / d4_pk)
    if kyokus_all <= 0:
        raise ValueError(f"Bot {bot_name}: could not determine pooled candidate kyokus")

    di_rate = float(dealins_all) / float(kyokus_all)
    rdrop_given_di = float(rdrop_all) / float(dealins_all) if dealins_all > 0 else math.nan
    d4_given_di = float(d4_all) / float(dealins_all) if dealins_all > 0 else math.nan

    return BotAvoid4Row(
        bot=bot_name,
        n_per_dir=n_per_dir,
        raw_counts_exact=raw_exact,
        f1_fourths=f1_fourths,
        f3_fourths=f3_fourths,
        total_fourths=total_fourths,
        raw_avoid4=raw_avoid4,
        saved_raw_avoid4=saved_raw_a4,
        aivat_avoid4=aivat_a4,
        s1_2nd_to_4th_all=s1_2_all,
        s1_3rd_to_4th_all=s1_3_all,
        s1_2nd3rd_to_4th_all=s1_23_all,
        other_origins_all=other_all,
        s1_2nd3rd_to_4th_1v3=s1_23_1v3,
        other_origins_1v3=other_1v3,
        s1_2nd3rd_to_4th_3v1=s1_23_3v1,
        other_origins_3v1=other_3v1,
        s4_4th_count_all=s4_4th_cnt,
        s4_4th_escape_count_all=s4_esc_cnt,
        s4_4th_escape_rate_all=s4_esc_rate,
        s4_stayed_4th_all=s4_stayed,
        s4_2nd3rd_to_4th_all=s4_23_to_4,
        s4_remaining_all=s4_rem,
        candidate_kyokus_all=kyokus_all,
        dealins_all=dealins_all,
        dealin_rank_drop_all=rdrop_all,
        dealin_drop_to_4th_all=d4_all,
        dealin_rate_all=di_rate,
        rank_drop_given_dealin_all=rdrop_given_di,
        drop_to_4th_given_dealin_all=d4_given_di,
    )


def _format_avoid4_ledger_lines(
    source_path: str | None,
    arm: str | None,
    ref_bot: str,
    bot_order: tuple[str, ...],
    rows: Mapping[str, BotAvoid4Row],
    diffs: Mapping[str, BotAvoid4Diff],
) -> tuple[str, ...]:
    lines: list[str] = []
    hdr_src = source_path or "<dict>"
    lines.append(
        f"[report7-ledger] Bidirectional Avoid4 & Deal-In Accounting "
        f"(arm={arm or 'unknown'}, ref={ref_bot}, src={hdr_src})"
    )
    lines.append("1.1 Exact Bidirectional Raw Avoid4 Identity: A_4 = -(60 / N) * (F_1 + F_3 - N)")
    lines.append(
        f"  {'Opponent':<12} {'N/dir':>6} {'F_1(1v3)':>9} {'F_3(3v1)':>9} "
        f"{'F_1+F_3':>9} {'Raw A_4':>10} {'AIVAT A_4':>10}"
    )
    for b in bot_order:
        r = rows[b]
        aiv_s = f"{r.aivat_avoid4:+10.4f}" if r.aivat_avoid4 is not None else f"{'--':>10}"
        lines.append(
            f"  {b:<12} {r.n_per_dir:>6d} {r.f1_fourths:>9d} {r.f3_fourths:>9d} "
            f"{r.total_fourths:>9d} {r.raw_avoid4:+10.4f} {aiv_s}"
        )

    lines.append("1.2 Pooled Fourth-Place Origins (Bucket 1: Entered S1 2nd/3rd -> 4th)")
    lines.append(
        f"  {'Opponent':<12} {'S1_2nd':>8} {'S1_3rd':>8} {'S1_23':>8} {'Other':>8} {'Total':>8}"
    )
    for b in bot_order:
        r = rows[b]
        lines.append(
            f"  {b:<12} {r.s1_2nd_to_4th_all:>8d} {r.s1_3rd_to_4th_all:>8d} "
            f"{r.s1_2nd3rd_to_4th_all:>8d} {r.other_origins_all:>8d} {r.total_fourths:>8d}"
        )

    other_bots = [b for b in bot_order if b != ref_bot]
    if other_bots:
        lines.append(f"1.2-1.3 Additional Fourths vs {ref_bot} (Pooled & 1v3 vs 3v1 Split)")
        lines.append(
            f"  {'Opponent':<12} {'dTot':>6} {'dS1_23':>7} {'dOther':>7} {'B1%':>7} "
            f"{'dA4_B1':>8} {'dA4_Tot':>8} | {'1v3_B1':>6} {'1v3_O':>6} {'3v1_B1':>6} {'3v1_O':>6}"
        )
        for b in other_bots:
            df = diffs[b]
            b1_pct = (
                f"{100.0 * df.b1_share_all:6.1f}%" if math.isfinite(df.b1_share_all) else "    --"
            )
            lines.append(
                f"  {b:<12} {df.delta_total_fourths:+6d} {df.delta_s1_2nd3rd_all:+7d} "
                f"{df.delta_other_all:+7d} {b1_pct:>7} {df.delta_raw_avoid4_b1:+8.3f} "
                f"{df.delta_raw_avoid4:+8.3f} | {df.delta_s1_2nd3rd_1v3:+6d} "
                f"{df.delta_other_1v3:+6d} {df.delta_s1_2nd3rd_3v1:+6d} {df.delta_other_3v1:+6d}"
            )

    lines.append("1.4 South-4 Terminal Fourth-Place Partition & Pooled S4 Escape")
    lines.append(
        f"  {'Opponent':<12} {'S4_Stay4':>9} {'S4_23->4':>9} {'Remain':>9} "
        f"{'Total':>8} {'S4_Esc%':>9}"
    )
    for b in bot_order:
        r = rows[b]
        lines.append(
            f"  {b:<12} {r.s4_stayed_4th_all:>9d} {r.s4_2nd3rd_to_4th_all:>9d} "
            f"{r.s4_remaining_all:>9d} {r.total_fourths:>8d} "
            f"{100.0 * r.s4_4th_escape_rate_all:8.2f}%"
        )

    lines.append("2.0 Pooled Candidate Deal-In Exposure & Conditional Rank-Drop Severity")
    lines.append(
        f"  {'Opponent':<12} {'Kyokus':>8} {'DealIns':>8} {'RankDrop':>9} "
        f"{'DI%':>8} {'Drop|DI':>9} {'->4|DI':>9}"
    )
    for b in bot_order:
        r = rows[b]
        lines.append(
            f"  {b:<12} {r.candidate_kyokus_all:>8d} {r.dealins_all:>8d} "
            f"{r.dealin_rank_drop_all:>9d} {100.0 * r.dealin_rate_all:7.2f}% "
            f"{100.0 * r.rank_drop_given_dealin_all:8.2f}% "
            f"{100.0 * r.drop_to_4th_given_dealin_all:8.2f}%"
        )

    if other_bots:
        lines.append(
            f"2.1 Symmetric Frequency-Severity Decomposition vs {ref_bot}: "
            "(d1-d0)(r1+r0)/2 + (r1-r0)(d1+d0)/2"
        )
        lines.append(
            f"  {'Opponent':<12} {'Metric':<9} {'d(d*r)pp':>9} {'Freq pp':>9} "
            f"{'Sev pp':>9} {'Freq%':>8} {'Sev%':>8} {'Pred/Obs dDrop':>16}"
        )
        for b in other_bots:
            df = diffs[b]
            for label, dec, pred_obs in (
                (
                    "RankDrop",
                    df.rank_drop_decomp,
                    f"{df.predicted_rank_drop_at_ref_r:+.1f}/{df.delta_rank_drop_dealins:+d}",
                ),
                ("DropTo4th", df.drop_to_4th_decomp, "--"),
            ):
                fp = (
                    f"{100.0 * dec.freq_share:7.1f}%"
                    if math.isfinite(dec.freq_share)
                    else "      --"
                )
                sp = (
                    f"{100.0 * dec.sev_share:7.1f}%" if math.isfinite(dec.sev_share) else "      --"
                )
                lines.append(
                    f"  {b:<12} {label:<9} {100.0 * dec.total_diff:+9.4f} "
                    f"{100.0 * dec.freq_term:+9.4f} {100.0 * dec.sev_term:+9.4f} "
                    f"{fp:>8} {sp:>8} {pred_obs:>16}"
                )
    return tuple(lines)


def bidirectional_avoid4_ledger(
    avoid4_summary_json: str | Path | Mapping[str, Any],
    *,
    ref_bot: str | None = None,
    print_report: bool = True,
) -> BidirectionalAvoid4Ledger:
    """Compute and print the Report #7 §1-§2 bidirectional Avoid4 and deal-in ledger."""
    if isinstance(avoid4_summary_json, Mapping):
        data: Mapping[str, Any] = avoid4_summary_json
        source_path: str | None = None
        base_dir: Path | None = None
    else:
        p = Path(avoid4_summary_json)
        loaded = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(loaded, Mapping):
            raise TypeError(f"Expected JSON object in {p}")
        data = loaded
        source_path = str(p)
        base_dir = p.resolve().parent

    bots_map, games_top, arm = _extract_bots_block(data)
    if not bots_map:
        raise ValueError("No bots found in avoid4 summary JSON")

    rows: dict[str, BotAvoid4Row] = {}
    for b_name, b_entry in bots_map.items():
        if not isinstance(b_entry, Mapping):
            continue
        rows[str(b_name)] = _build_bot_avoid4_row(str(b_name), b_entry, games_top, base_dir)
    if not rows:
        raise ValueError("No valid bot records parsed from avoid4 summary JSON")

    if ref_bot is not None:
        if ref_bot not in rows:
            raise KeyError(f"ref_bot {ref_bot!r} not in available bots {sorted(rows)}")
        chosen_ref = ref_bot
    elif "mortal0308" in rows:
        chosen_ref = "mortal0308"
    else:
        chosen_ref = max(rows, key=lambda k: (rows[k].raw_avoid4, k))

    bot_order = (chosen_ref, *sorted(b for b in rows if b != chosen_ref))
    ref_row = rows[chosen_ref]

    diffs: dict[str, BotAvoid4Diff] = {}
    for b in bot_order:
        if b == chosen_ref:
            continue
        row = rows[b]
        d_tot = row.total_fourths - ref_row.total_fourths
        d_b1 = row.s1_2nd3rd_to_4th_all - ref_row.s1_2nd3rd_to_4th_all
        d_oth = row.other_origins_all - ref_row.other_origins_all
        b1_share = float(d_b1) / float(d_tot) if d_tot != 0 else math.nan
        pl_per_fourth = -(60.0 / float(row.n_per_dir))
        d_a4 = row.raw_avoid4 - ref_row.raw_avoid4
        d_a4_b1 = pl_per_fourth * float(d_b1)
        d_di = row.dealins_all - ref_row.dealins_all
        d_rdrop = row.dealin_rank_drop_all - ref_row.dealin_rank_drop_all
        pred_rdrop = float(d_di) * ref_row.rank_drop_given_dealin_all

        diffs[b] = BotAvoid4Diff(
            bot=b,
            ref_bot=chosen_ref,
            delta_total_fourths=d_tot,
            delta_s1_2nd3rd_all=d_b1,
            delta_other_all=d_oth,
            b1_share_all=b1_share,
            delta_raw_avoid4=d_a4,
            delta_raw_avoid4_b1=d_a4_b1,
            delta_s1_2nd3rd_1v3=row.s1_2nd3rd_to_4th_1v3 - ref_row.s1_2nd3rd_to_4th_1v3,
            delta_other_1v3=row.other_origins_1v3 - ref_row.other_origins_1v3,
            delta_s1_2nd3rd_3v1=row.s1_2nd3rd_to_4th_3v1 - ref_row.s1_2nd3rd_to_4th_3v1,
            delta_other_3v1=row.other_origins_3v1 - ref_row.other_origins_3v1,
            delta_s4_stayed_4th=row.s4_stayed_4th_all - ref_row.s4_stayed_4th_all,
            delta_s4_2nd3rd_to_4th=row.s4_2nd3rd_to_4th_all - ref_row.s4_2nd3rd_to_4th_all,
            delta_s4_remaining=row.s4_remaining_all - ref_row.s4_remaining_all,
            delta_dealins=d_di,
            delta_rank_drop_dealins=d_rdrop,
            predicted_rank_drop_at_ref_r=pred_rdrop,
            rank_drop_decomp=symmetric_freq_severity_decomp(
                ref_row.dealin_rate_all,
                ref_row.rank_drop_given_dealin_all,
                row.dealin_rate_all,
                row.rank_drop_given_dealin_all,
            ),
            drop_to_4th_decomp=symmetric_freq_severity_decomp(
                ref_row.dealin_rate_all,
                ref_row.drop_to_4th_given_dealin_all,
                row.dealin_rate_all,
                row.drop_to_4th_given_dealin_all,
            ),
        )

    lines = _format_avoid4_ledger_lines(source_path, arm, chosen_ref, bot_order, rows, diffs)
    ledger = BidirectionalAvoid4Ledger(
        source_path=source_path,
        arm=arm,
        ref_bot=chosen_ref,
        bot_order=bot_order,
        rows=rows,
        diffs_vs_ref=diffs,
        report_lines=lines,
    )
    if print_report:
        print(ledger.format_report())
    return ledger


def run_self_test(*, tol: float = 1.0e-11) -> dict[str, Any]:
    """Verify every Report #7 & Wave-91C identity to `< tol` on synthetic multi-cluster data."""
    rng = np.random.default_rng(20261227)
    checks: dict[str, float] = {}

    def _assert_lt(name: str, err: float) -> None:
        if not math.isfinite(err) or err >= tol:
            raise AssertionError(f"Self-test {name} failed: err={err:.3e} >= tol={tol:.1e}")
        checks[name] = float(err)

    # 1. Replica Brier decomposition on unequal multi-cluster data (both verdict regimes).
    cluster_sizes = rng.integers(80, 160, size=32)
    cl_ids = np.repeat(np.arange(32, dtype=np.int64), cluster_sizes)
    n_b = int(cl_ids.size)
    cl_eff = rng.normal(0.0, 0.04, size=32)[cl_ids]
    p_true = np.clip(0.36 + 0.06 * rng.normal(size=n_b) + cl_eff, 0.20, 0.55)
    y_ev = (rng.uniform(size=n_b) < p_true).astype(np.float64)

    # Zero-bias uniform finite-bank noise so bs_w > bs_d yet inf_replica_bs < bs_d (>5 sigma).
    w1_var = p_true + rng.uniform(-0.18, 0.18, size=n_b)
    w2_var = p_true + rng.uniform(-0.18, 0.18, size=n_b)
    d_mod = np.clip(p_true + 0.07 + rng.normal(0.0, 0.045, size=n_b), 0.0, 1.0)
    res_var = independent_replica_brier_decomp(w1_var, w2_var, d_mod, y_ev, cluster_ids=cl_ids)
    if res_var.verdict != "VARIANCE_DOMINATED" or res_var.brier_gap <= 0.0:
        raise AssertionError(
            f"Expected VARIANCE_DOMINATED with positive brier_gap, "
            f"got verdict={res_var.verdict}, gap={res_var.brier_gap:.6f}, V_W={res_var.v_w:.6f}"
        )
    _assert_lt("brier_var_decomp_id", res_var.decomp_identity_err)
    _assert_lt("brier_var_alpha_id", res_var.alpha_identity_err)
    blend_bs = float(
        0.5
        * (
            np.mean((w1_var + res_var.alpha_star * (d_mod - w1_var) - y_ev) ** 2)
            + np.mean((w2_var + res_var.alpha_star * (d_mod - w2_var) - y_ev) ** 2)
        )
    )
    _assert_lt("brier_var_blend_bs", abs(res_var.bs_blend_star - blend_bs))
    _assert_lt(
        "brier_var_alpha_mean",
        abs(
            ((1.0 - res_var.alpha_mean) * res_var.w_mean + res_var.alpha_mean * res_var.d_mean)
            - res_var.y_mean
        ),
    )
    _assert_lt(
        "brier_var_dw_inf", abs(res_var.dw_inf_sq - (res_var.dw_sq - res_var.finite_bank_var))
    )

    w_bar_sys = 0.45 * p_true + 0.17
    w1_sys = w_bar_sys + rng.uniform(-0.015, 0.015, size=n_b)
    w2_sys = w_bar_sys + rng.uniform(-0.015, 0.015, size=n_b)
    d_sharp = np.clip(p_true + rng.normal(0.0, 0.012, size=n_b), 0.0, 1.0)
    res_sys = independent_replica_brier_decomp(w1_sys, w2_sys, d_sharp, y_ev, cluster_ids=cl_ids)
    if res_sys.verdict != "SYSTEMATIC_GAP" or res_sys.brier_gap <= 0.0:
        raise AssertionError(
            f"Expected SYSTEMATIC_GAP with positive brier_gap, "
            f"got verdict={res_sys.verdict}, gap={res_sys.brier_gap:.6f}, V_W={res_sys.v_w:.6f}"
        )
    _assert_lt("brier_sys_decomp_id", res_sys.decomp_identity_err)
    _assert_lt("brier_sys_alpha_id", res_sys.alpha_identity_err)

    # 2. Cross-replica action-value decomposition and exact n-replica G_n/c_n scaling.
    n_av, dim_av = 2048, 4
    z_sys = rng.normal(0.0, 1.0, size=(n_av, dim_av))
    eps_z1 = rng.normal(0.0, 0.6, size=(n_av, dim_av))
    eps_z2 = rng.normal(0.0, 0.6, size=(n_av, dim_av))
    z1 = z_sys + eps_z1
    z2 = z_sys + eps_z2
    beta_sys_true = np.array([0.8, -0.5, 0.3, 0.6], dtype=np.float64)
    beta_noise_true = np.array([-0.2, 0.4, -0.35, 0.15], dtype=np.float64)
    r_base = z_sys @ beta_sys_true + rng.normal(0.0, 0.5, size=n_av)
    r1 = r_base + eps_z1 @ beta_noise_true + rng.normal(0.0, 0.25, size=n_av)
    r2 = r_base + eps_z2 @ beta_noise_true + rng.normal(0.0, 0.25, size=n_av)
    av = cross_replica_action_value_decomp(z1, z2, r1, r2)

    g_noise_direct = (0.5 / n_av) * ((z1 - z2).T @ (z1 - z2))
    c_noise_direct = (0.5 / n_av) * ((z1 - z2).T @ (r1 - r2))
    _assert_lt("av_g_noise_id", float(np.max(np.abs(av.G_noise - g_noise_direct))))
    _assert_lt("av_c_noise_id", float(np.max(np.abs(av.c_noise - c_noise_direct))))
    _assert_lt("av_risk_imp_id", av.risk_identity_err)
    _assert_lt(
        "av_risk_formula_id",
        abs(av.risk_improvement_1 - float(av.c_1 @ np.linalg.solve(av.G_1, av.c_1))),
    )

    z_bar2 = 0.5 * (z1 + z2)
    r_bar2 = 0.5 * (r1 + r2)
    g2_emp = (z_bar2.T @ z_bar2) / n_av
    c2_emp = (z_bar2.T @ r_bar2) / n_av
    _assert_lt("av_g2_exact", float(np.max(np.abs(av.G_n(2) - g2_emp))))
    _assert_lt("av_c2_exact", float(np.max(np.abs(av.c_n(2) - c2_emp))))
    _assert_lt(
        "av_beta2_exact",
        float(np.max(np.abs(av.beta_n_star(2) - np.linalg.solve(g2_emp, c2_emp)))),
    )
    for nv in DEFAULT_REPLICA_N_VALUES:
        res_lin = av.G_n(nv) @ av.beta_by_n[nv] - av.c_n(nv)
        tag = "inf" if math.isinf(float(nv)) else str(int(nv))
        _assert_lt(f"av_normal_eq_n{tag}", float(np.max(np.abs(res_lin))))

    # 3. Doubly Robust immediate-Ron rectification: p_world == 0 exact recovery & grouped K-fold OOF.
    n_dr = 1200
    cl_dr = np.repeat(np.arange(24, dtype=np.int64), 50)
    m0 = rng.normal(0.1, 0.25, size=n_dr)
    delta_ron = -rng.uniform(0.4, 1.4, size=n_dr)
    p_dir_exact = rng.uniform(0.02, 0.25, size=n_dr)
    p_world_zero = np.zeros(n_dr, dtype=np.float64)
    t_exact = m0 + p_dir_exact * delta_ron
    dr_zero = doubly_robust_ron_value_rectify(
        m0, p_world_zero, p_dir_exact, delta_ron, gamma=None, t_truth=t_exact, cluster_ids=cl_dr
    )
    _assert_lt("dr_zero_support_gamma", abs(dr_zero.gamma_star - 1.0))
    _assert_lt("dr_zero_support_oof_err", float(np.max(np.abs(dr_zero.q_dr - t_exact))))
    if dr_zero.zero_support_count != n_dr:
        raise AssertionError("Expected all zero-support rows counted")

    p_world_mix = np.where(
        rng.uniform(size=n_dr) < 0.30,
        0.0,
        np.clip(p_dir_exact + rng.normal(0.0, 0.05, size=n_dr), 0.0, 1.0),
    )
    q_world_mix = m0 + p_world_mix * delta_ron + rng.normal(0.0, 0.02, size=n_dr)
    p_dir_noisy = np.clip(p_dir_exact + rng.normal(0.0, 0.025, size=n_dr), 0.0, 1.0)
    t_noisy = m0 + p_dir_exact * delta_ron + rng.normal(0.0, 0.05, size=n_dr)
    dr_oof = doubly_robust_ron_value_rectify(
        q_world_mix,
        p_world_mix,
        p_dir_noisy,
        delta_ron,
        gamma=None,
        t_truth=t_noisy,
        cluster_ids=cl_dr,
    )
    if not (0.0 <= dr_oof.gamma_star <= 1.0 and all(0.0 <= g <= 1.0 for g in dr_oof.fold_gammas)):
        raise AssertionError(f"OOF gammas out of [0, 1]: {dr_oof.fold_gammas}")
    if dr_oof.mse_dr is None or dr_oof.mse_world is None or dr_oof.mse_dr >= dr_oof.mse_world:
        raise AssertionError("Expected OOF DR MSE improvement on informative direct danger")
    _assert_lt(
        "dr_oof_formula_id",
        float(
            np.max(
                np.abs(
                    dr_oof.q_dr
                    - (q_world_mix + dr_oof.gamma_per_row * (p_dir_noisy - p_world_mix) * delta_ron)
                )
            )
        ),
    )
    dr_adv = doubly_robust_ron_value_rectify(
        m0 + p_dir_exact * delta_ron,
        p_dir_exact,
        1.0 - p_dir_exact,
        delta_ron,
        gamma=None,
        t_truth=t_exact,
        cluster_ids=cl_dr,
    )
    _assert_lt("dr_adversarial_clip0", abs(dr_adv.gamma_star))

    # 4. 4-D Bernoulli-KL dual Newton solver, M=1 log-odds pooling, zero-support col, and KL cap.
    k_ep = 64
    p_prior = rng.dirichlet(np.full(k_ep, 2.0))
    phi_4d = (rng.uniform(size=(k_ep, 4)) < np.array([0.08, 0.14, 0.22, 0.10])).astype(np.float64)
    phi_4d[0, :] = 1.0
    phi_4d[1, :] = 0.0
    m_dir_4d = np.array([0.16, 0.07, 0.34, 0.19], dtype=np.float64)
    tau_4d = np.array([1.0, 1.5, 0.75, 2.0], dtype=np.float64)
    ep_unc = bernoulli_deviance_trust_region_ep(
        p_prior, phi_4d, m_dir_4d, tau=tau_4d, eta_ess=math.inf, max_iter=12
    )
    if not ep_unc.converged:
        raise AssertionError(f"4-D Bernoulli-KL Newton failed to converge: grad={ep_unc.grad_norm}")
    _assert_lt("ep_4d_grad_norm", ep_unc.grad_norm)
    _assert_lt("ep_4d_duality_gap", ep_unc.duality_gap)
    _assert_lt("ep_4d_prob_sum", abs(float(np.sum(ep_unc.p_tilde)) - 1.0))
    q_kkt, _ = _stable_sigmoid(np.log(m_dir_4d / (1.0 - m_dir_4d)) - ep_unc.lam / tau_4d)
    _assert_lt("ep_4d_kkt_stationarity", float(np.max(np.abs(ep_unc.mu_tilde - q_kkt))))

    # M = 1 exact Bayesian log-odds pooling identity across multiple tau values.
    phi_1d = phi_4d[:, :1]
    p0_1d = float(np.dot(p_prior, phi_1d[:, 0]))
    m_1d = 0.29
    logit_p0 = math.log(p0_1d / (1.0 - p0_1d))
    logit_m = math.log(m_1d / (1.0 - m_1d))
    for tau_val in (0.25, 1.0, 3.0):
        ep1 = bernoulli_deviance_trust_region_ep(
            p_prior, phi_1d, m_1d, tau=tau_val, eta_ess=math.inf, max_iter=12
        )
        lam_exact = (tau_val / (1.0 + tau_val)) * (logit_m - logit_p0)
        logit_mu_exact = (logit_p0 + tau_val * logit_m) / (1.0 + tau_val)
        mu_exact = 1.0 / (1.0 + math.exp(-logit_mu_exact))
        tag = str(tau_val).replace(".", "p")
        _assert_lt(f"ep_m1_lam_tau{tag}", abs(float(ep1.lam[0]) - lam_exact))
        _assert_lt(f"ep_m1_mu_tau{tag}", abs(float(ep1.mu_tilde[0]) - mu_exact))
        _assert_lt(f"ep_m1_duality_tau{tag}", ep1.duality_gap)

    # Active KL/ESS trust-region cap verification.
    m_extreme = np.array([0.82, 0.01, 0.88, 0.75], dtype=np.float64)
    ep_cap = bernoulli_deviance_trust_region_ep(
        p_prior, phi_4d, m_extreme, tau=4.0, eta_ess=0.7, max_iter=12
    )
    if not ep_cap.trust_region_active or ep_cap.kl_unconstrained <= 0.7:
        raise AssertionError("Expected trust-region cap to activate on extreme danger targets")
    _assert_lt("ep_tr_cap_binding", abs(ep_cap.kl_div - 0.7))
    _assert_lt("ep_tr_prob_sum", abs(float(np.sum(ep_cap.p_tilde)) - 1.0))
    ep_zero = bernoulli_deviance_trust_region_ep(
        p_prior, phi_4d, m_extreme, tau=4.0, eta_ess=0.0, max_iter=12
    )
    _assert_lt("ep_tr_eta0_prior", float(np.max(np.abs(ep_zero.p_tilde - p_prior))))

    # Zero-support column decoupling check.
    phi_zcol = phi_4d.copy()
    phi_zcol[:, 2] = 0.0
    ep_zcol = bernoulli_deviance_trust_region_ep(
        p_prior, phi_zcol, m_dir_4d, tau=tau_4d, eta_ess=math.inf, max_iter=12
    )
    _assert_lt("ep_zero_col_grad", ep_zcol.grad_norm)
    _assert_lt("ep_zero_col_duality", ep_zcol.duality_gap)
    _assert_lt("ep_zero_col_lam", abs(float(ep_zcol.lam[2])))

    # Timing probe for 4-D K=64 solver.
    t0 = time.perf_counter()
    n_bench = 200
    for _ in range(n_bench):
        bernoulli_deviance_trust_region_ep(
            p_prior, phi_4d, m_dir_4d, tau=1.0, eta_ess=0.7, max_iter=12
        )
    ep_us_per_root = 1.0e6 * (time.perf_counter() - t0) / float(n_bench)

    # 5. Symmetric frequency-severity decomposition & bidirectional Avoid4 identity.
    fs_fwd = symmetric_freq_severity_decomp(0.1177, 0.4260, 0.1234, 0.4261)
    fs_rev = symmetric_freq_severity_decomp(0.1234, 0.4261, 0.1177, 0.4260)
    _assert_lt("fs_conservation", fs_fwd.identity_err)
    _assert_lt("fs_antisym_freq", abs(fs_fwd.freq_term + fs_rev.freq_term))
    _assert_lt("fs_antisym_sev", abs(fs_fwd.sev_term + fs_rev.sev_term))
    _assert_lt("fs_antisym_tot", abs(fs_fwd.total_diff + fs_rev.total_diff))
    fs_pure_exp = symmetric_freq_severity_decomp(0.10, 0.40, 0.15, 0.40)
    _assert_lt("fs_pure_exposure", abs(fs_pure_exp.sev_term))
    fs_pure_sev = symmetric_freq_severity_decomp(0.12, 0.35, 0.12, 0.48)
    _assert_lt("fs_pure_severity", abs(fs_pure_sev.freq_term))

    n_dir_syn, f1_syn, f3_syn = 2048, 539, 1574
    a4_compact = -(60.0 / n_dir_syn) * (f1_syn + f3_syn - n_dir_syn)
    a4_bidir = -60.0 * (f1_syn / n_dir_syn - (n_dir_syn - f3_syn) / n_dir_syn)
    _assert_lt("avoid4_bidir_identity", abs(a4_compact - a4_bidir))

    syn_summary = {
        "games": 4096,
        "champion": {
            "arm": "synthetic_selftest",
            "bots": {
                "mortal0308": {
                    "n_per_dir": 2048,
                    "f1_fourths": 467,
                    "f3_fourths": 1492,
                    "candidate_kyokus_all": 87728,
                    "avoid4_buckets": {"b1_entry_4th": {"s1_2nd3rd_to_4th_count": 146}},
                    "avoid4_buckets_all": {
                        "b1_entry_4th": {
                            "s1_2nd_to_4th_count": 218,
                            "s1_3rd_to_4th_count": 473,
                            "s1_2nd3rd_to_4th_count": 691,
                            "s4_2nd3rd_to_4th_count": 300,
                        },
                        "b2_oorasu_escape": {"s4_4th_count": 1555, "s4_4th_escape_count": 320},
                        "b5_dealin_rank_impact": {
                            "dealins": 10323,
                            "dealin_rank_drop": 4398,
                            "dealin_drop_to_4th": 2913,
                        },
                    },
                },
                "epsilon760": {
                    "n_per_dir": 2048,
                    "f1_fourths": 539,
                    "f3_fourths": 1574,
                    "candidate_kyokus_all": 87557,
                    "avoid4_buckets": {"b1_entry_4th": {"s1_2nd3rd_to_4th_count": 192}},
                    "avoid4_buckets_all": {
                        "b1_entry_4th": {
                            "s1_2nd_to_4th_count": 228,
                            "s1_3rd_to_4th_count": 495,
                            "s1_2nd3rd_to_4th_count": 723,
                            "s4_2nd3rd_to_4th_count": 306,
                        },
                        "b2_oorasu_escape": {"s4_4th_count": 1601, "s4_4th_escape_count": 319},
                        "b5_dealin_rank_impact": {
                            "dealins": 10808,
                            "dealin_rank_drop": 4605,
                            "dealin_drop_to_4th": 3075,
                        },
                    },
                },
            },
        },
    }
    syn_ledger = bidirectional_avoid4_ledger(syn_summary, print_report=False)
    eps_df = syn_ledger.diffs_vs_ref["epsilon760"]
    _assert_lt(
        "ledger_dir_split_sum",
        float(
            abs(
                eps_df.delta_total_fourths
                - (
                    eps_df.delta_s1_2nd3rd_1v3
                    + eps_df.delta_other_1v3
                    + eps_df.delta_s1_2nd3rd_3v1
                    + eps_df.delta_other_3v1
                )
            )
        ),
    )
    _assert_lt(
        "ledger_s4_partition_sum",
        float(
            abs(
                eps_df.delta_total_fourths
                - (
                    eps_df.delta_s4_stayed_4th
                    + eps_df.delta_s4_2nd3rd_to_4th
                    + eps_df.delta_s4_remaining
                )
            )
        ),
    )
    _assert_lt("ledger_freq_sev_id", eps_df.rank_drop_decomp.identity_err)

    max_err = max(checks.values()) if checks else 0.0
    return {
        "passed": True,
        "n_checks": len(checks),
        "tol": tol,
        "max_err": max_err,
        "ep_4d_py_us_per_root": round(ep_us_per_root, 2),
        "checks": checks,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for `--self-test` and `--ledger-json`."""
    ap = argparse.ArgumentParser(
        description="Report #7 & Wave-91C offline replica/DR/EP/Avoid4 diagnostics"
    )
    ap.add_argument(
        "--self-test",
        action="store_true",
        help="Run pure-CPU verification of all identities to < 1e-11 on synthetic multi-cluster data",
    )
    ap.add_argument(
        "--ledger-json",
        type=Path,
        default=None,
        help="Path to Stage-C avoid4_summary.json (or compatible JSON) to print §1-§2 ledger",
    )
    ap.add_argument(
        "--ref-bot",
        type=str,
        default=None,
        help="Reference opponent bot for difference tables (default: mortal0308 if present)",
    )
    ap.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output in addition to (or instead of) text tables",
    )
    args = ap.parse_args(argv)
    if not args.self_test and args.ledger_json is None:
        ap.error("Specify at least one of --self-test or --ledger-json")

    out_payload: dict[str, Any] = {}
    if args.self_test:
        st = run_self_test()
        out_payload["self_test"] = st
        if not args.json:
            print(
                f"PASS: {st['n_checks']}/{st['n_checks']} identities verified "
                f"(max_err={st['max_err']:.3e} < {st['tol']:.1e}, "
                f"4D EP Python={st['ep_4d_py_us_per_root']:.1f} us/root)"
            )
            for name, err in st["checks"].items():
                print(f"  [ok] {name:<28} err={err:.3e}")

    if args.ledger_json is not None:
        ledger = bidirectional_avoid4_ledger(
            args.ledger_json,
            ref_bot=args.ref_bot,
            print_report=not args.json,
        )
        out_payload["ledger"] = ledger.to_dict()

    if args.json:
        print(json.dumps(out_payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
