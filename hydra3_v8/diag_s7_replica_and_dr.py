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

6. Live TPU Bank Replica Diagnostics (`--run-bank-replicas`, `run_bank_replicas_tpu`):
   Lazy-imports the existing S7 proposal + physics + InfoNCE + `dep_phys` + `b2_danger`
   pipeline on saved banks (e.g. `bank_mortal_2k_w6.npz`) to run two conditionally
   independent `K_prop` posterior replicas (zero truth insertion) for Breakthrough #18,
   Wave-91C's zero-rollout 4-D Bernoulli-Deviance Trust-Region EP bake-off across
   `tau in (0.25, 0.5, 1.0, 2.0)` x `eta_ess in (0.35, 0.7)`, and Report #7 §8.5's
   survival-conditioned wall-usefulness covariance `Cov(R_a, L_a | I)`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Literal

import numpy as np

DEFAULT_REPLICA_N_VALUES: tuple[int | float, ...] = (1, 2, 4, 8, math.inf)
DEFAULT_EP_TAUS: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0)
DEFAULT_EP_ETAS: tuple[float, ...] = (0.35, 0.7)
_SINGULAR_RCOND: float = 1.0e-12
_DESC_COL_KIND: int = 1
_DESC_COL_PRIMARY_FACE: int = 3
_DISCARD_KINDS: tuple[int, int, int] = (1, 2, 3)
_TOK_TILE_COL_HAND_CNT: int = 0
_TOK_TILE_COL_IS_OWN_WAIT: int = 16
_TOK_TILE_COL_IS_EFFECTIVE: int = 17
_REPLICA_CHUNK: int = 128


def _build_hand_adj_mask_34() -> np.ndarray:
    """Return `[34, 34]` bool adjacency mask (`x == t` or suited distance `<= 2`)."""
    adj = np.eye(34, dtype=bool)
    for suit in range(3):
        base = suit * 9
        for r in range(9):
            lo, hi = max(0, r - 2), min(8, r + 2)
            adj[base + r, base + lo : base + hi + 1] = True
    return adj


_HAND_ADJ_MASK_34: np.ndarray = _build_hand_adj_mask_34()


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


def _project_symmetric_psd(gram: np.ndarray) -> np.ndarray:
    """Project a symmetric matrix to the PSD cone by clamping negative eigenvalues to zero."""
    arr = np.asarray(gram, dtype=np.float64)
    sym = 0.5 * (arr + arr.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    if eigvals.size == 0 or float(eigvals[0]) >= 0.0:
        return sym
    clipped = np.maximum(eigvals, 0.0)
    proj = (eigvecs * clipped) @ eigvecs.T
    return 0.5 * (proj + proj.T)


def _quadratic_risk_reduction(gram_psd: np.ndarray, rhs: np.ndarray, beta: np.ndarray) -> float:
    """Exact quadratic MSE reduction `2 c^T beta - beta^T G_psd beta` (clamped >= 0 for fuzz)."""
    val = float(2.0 * np.dot(rhs, beta) - beta @ gram_psd @ beta)
    return max(0.0, val)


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
    verdict: Literal["WORLDS_MATCH_OR_BEAT_DIRECT", "VARIANCE_DOMINATED", "SYSTEMATIC_GAP"]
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

    verdict: Literal["WORLDS_MATCH_OR_BEAT_DIRECT", "VARIANCE_DOMINATED", "SYSTEMATIC_GAP"]
    if brier_gap <= 0.0:
        verdict = "WORLDS_MATCH_OR_BEAT_DIRECT"
    elif finite_bank_var > brier_gap:
        verdict = "VARIANCE_DOMINATED"
    else:
        verdict = "SYSTEMATIC_GAP"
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
        """Predicted optimal `n`-replica linear correction `(G_n_psd + ridge * I)^{-1} c_n`."""
        gn_psd = _project_symmetric_psd(self.G_n(n))
        return _solve_symmetric_linear(gn_psd, self.c_n(n), ridge=self.ridge)

    def risk_improvement_n(self, n: float) -> float:
        """Predicted `n`-replica quadratic MSE reduction `2 c_n^T beta - beta^T G_n_psd beta`."""
        gn_psd = _project_symmetric_psd(self.G_n(n))
        cn = self.c_n(n)
        bn = _solve_symmetric_linear(gn_psd, cn, ridge=self.ridge)
        return _quadratic_risk_reduction(gn_psd, cn, bn)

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

    g1_psd = _project_symmetric_psd(g1)
    g_cross_psd = _project_symmetric_psd(g_cross)
    beta_1 = _solve_symmetric_linear(g1_psd, c1, ridge=ridge)
    beta_inf = _solve_symmetric_linear(g_cross_psd, c_cross, ridge=ridge)

    beta_by_n: dict[int | float, np.ndarray] = {}
    risk_by_n: dict[int | float, float] = {}
    for nv in n_values:
        inv_n = _validate_replica_inv_n(nv)
        key: int | float = (
            math.inf if inv_n == 0.0 else int(nv) if float(nv).is_integer() else float(nv)
        )
        gn = g_cross + inv_n * g_noise
        gn_psd = g_cross_psd if inv_n == 0.0 else _project_symmetric_psd(gn)
        cn = c_cross + inv_n * c_noise
        bn = _solve_symmetric_linear(gn_psd, cn, ridge=ridge)
        beta_by_n[key] = bn
        risk_by_n[key] = _quadratic_risk_reduction(gn_psd, cn, bn)

    risk_imp_1 = _quadratic_risk_reduction(g1_psd, c1, beta_1)
    base_mse_1 = float(0.5 * (np.mean(ar1 * ar1) + np.mean(ar2 * ar2)))
    res1_post = ar1 - az1 @ beta_1
    res2_post = ar2 - az2 @ beta_1
    post_mse_1 = float(0.5 * (np.mean(res1_post * res1_post) + np.mean(res2_post * res2_post)))
    risk_identity_err = abs((base_mse_1 - post_mse_1) - risk_imp_1)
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
                c_gnorm = float(np.linalg.norm(c_grad))
                armijo_ok = math.isfinite(c_dual) and (
                    c_dual <= dual_active - 1.0e-4 * lr * max(slope, 0.0)
                    or (
                        grad_norm <= 1.0e-7
                        and c_gnorm < 0.5 * grad_norm
                        and c_dual <= dual_active + 1.0e-14 * (1.0 + abs(dual_active))
                    )
                )
                if armijo_ok:
                    lam_a, dual_active, grad, hess, p_uncon_v = cand, c_dual, c_grad, c_hess, c_p
                    grad_norm = c_gnorm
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
            eps_f64 = float(np.finfo(np.float64).eps)
            err_tol = 1.0e-13 * max(1.0e-12, eta_ess)
            s_cur = math.sqrt(eta_ess / max(kl_uncon, 1.0e-30))
            s_cur = min(max(s_cur, 1.0e-6), 1.0 - 1.0e-6)
            for bi in range(72):
                k_val, dk_val, p_cur = _kl_along_ray(log_p_v, scores_v, s_cur)
                err = k_val - eta_ess
                if err > 0.0:
                    hi = s_cur
                else:
                    lo = s_cur
                p_tilde_v = p_cur
                kl_div = k_val
                if (err <= 0.0 and -err <= err_tol) or (hi - lo) <= 4.0 * eps_f64 * max(
                    1.0e-12, hi
                ):
                    break
                if 0.0 < err <= err_tol and dk_val > 1.0e-18:
                    nudge = max(2.0 * (err / dk_val), 8.0 * eps_f64 * max(1.0e-12, s_cur))
                    s_newt = s_cur - nudge
                    s_cur = s_newt if lo < s_newt < hi else lo + 0.5 * (hi - lo)
                elif bi < 16 and dk_val > 1.0e-18:
                    s_newt = s_cur - err / dk_val
                    s_cur = s_newt if lo < s_newt < hi else lo + 0.5 * (hi - lo)
                else:
                    s_cur = lo + 0.5 * (hi - lo)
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


def _bf16_u16_to_f32_np(arr: np.ndarray) -> np.ndarray:
    """Decode `uint16` BF16 bit patterns (or float arrays) to `float32` without JAX."""
    a = np.asarray(arr)
    if a.dtype == np.uint16:
        return (a.astype(np.uint32) << np.uint32(16)).view(np.float32)
    return a.astype(np.float32, copy=False)


def _parse_dep_gamma_arg(raw: str | Sequence[float] | np.ndarray | None) -> tuple[float, ...]:
    """Parse optional 6-float `--dep-gamma` CSV string (or sequence) into `tuple[float, ...]`."""
    if raw is None:
        return ()
    if isinstance(raw, str):
        toks = [t.strip() for t in raw.split(",") if t.strip()]
        if not toks:
            return ()
        try:
            vals = tuple(float(t) for t in toks)
        except ValueError as exc:
            raise ValueError(f"--dep-gamma contains non-numeric entry in {raw!r}") from exc
    else:
        vals = tuple(float(x) for x in raw)
    if len(vals) not in (0, 6) or any(not math.isfinite(x) for x in vals):
        raise ValueError(f"--dep-gamma must have 0 or 6 finite floats, got {vals!r}")
    return vals


def _atomic_write_json(path: str | Path, payload: Mapping[str, Any]) -> Path:
    """Atomically write a JSON payload to `path` (creating parent directories as needed)."""
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_name(f".{out_p.name}.tmp.{os.getpid()}")
    tmp_p.write_text(json.dumps(_to_json_value(payload), indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_p, out_p)
    return out_p


def _decode_legal_ron_any_u64(phys_u32: np.ndarray) -> np.ndarray:
    """Decode `compute_world_physics_batch` `[..., 3, 4]` u32 -> any-opponent `legal_ron` u64."""
    p = np.asarray(phys_u32, dtype=np.uint32)
    if p.ndim < 2 or p.shape[-2:] != (3, 4):
        raise ValueError(f"Expected physics trailing shape (3, 4), got {p.shape}")
    w1 = p[..., 1].astype(np.uint64)
    lr_hi = ((p[..., 2] >> np.uint32(2)) & np.uint32(3)).astype(np.uint64)
    lr_3 = w1 | (lr_hi << np.uint64(32))
    return np.asarray(lr_3[..., 0] | lr_3[..., 1] | lr_3[..., 2], dtype=np.uint64)


def _extract_wall_34_f64(worlds_4x37: np.ndarray) -> np.ndarray:
    """Extract residual 34-face wall counts `[..., 34]` float64 from `worlds_4x37 [..., 4, 37]`."""
    w = np.asarray(worlds_4x37, dtype=np.uint8)
    if w.ndim < 2 or w.shape[-2:] != (4, 37):
        raise ValueError(f"Expected worlds trailing shape (4, 37), got {w.shape}")
    wall = w[..., 3, :34].astype(np.float64, copy=True)
    wall[..., 4] += w[..., 3, 34]
    wall[..., 13] += w[..., 3, 35]
    wall[..., 22] += w[..., 3, 36]
    return wall


def _extract_root_discard_slots(desc_row: np.ndarray, cand_slots_row: np.ndarray) -> list[int]:
    """Return shortlist discard tile faces (preserving slot multiplicity for pair alignment)."""
    faces: list[int] = []
    for sl in np.asarray(cand_slots_row, dtype=np.int32).reshape(-1).tolist():
        kind = int(desc_row[sl, _DESC_COL_KIND])
        face = int(desc_row[sl, _DESC_COL_PRIMARY_FACE])
        if kind in _DISCARD_KINDS and 0 <= face < 34:
            faces.append(face)
    return faces


def _direct_any_for_face(b2d_row: np.ndarray, face: int) -> float:
    """Compute union direct danger `1 - prod_o (1 - D_o(face))` for `[3, 34]` or `[34]` input."""
    if b2d_row.ndim == 2:
        probs = np.clip(b2d_row[:, face], 0.0, 1.0)
        return float(1.0 - np.prod(1.0 - probs))
    return float(np.clip(b2d_row[face], 0.0, 1.0))


def _danger_logloss_vec(p: np.ndarray, y: np.ndarray, *, eps: float = 1.0e-7) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    yv = np.asarray(y, dtype=np.float64)
    return -(yv * np.log(pc) + (1.0 - yv) * np.log(1.0 - pc))


def _danger_calibration_stats(
    p: np.ndarray,
    y: np.ndarray,
    cluster_ids: np.ndarray | None = None,
) -> dict[str, Any]:
    """Cluster-aware Brier, log-loss, 10-bin ECE, and prevalence calibration summary."""
    pv = np.clip(np.asarray(p, dtype=np.float64).reshape(-1), 0.0, 1.0)
    yv = np.asarray(y, dtype=np.float64).reshape(-1)
    n = int(pv.size)
    if n == 0:
        return {
            "n_pairs": 0,
            "n_pos": 0,
            "n_clusters": 0,
            "brier": 0.0,
            "brier_se": 0.0,
            "log_loss": 0.0,
            "log_loss_se": 0.0,
            "ece_10bin": 0.0,
            "mean_pred": 0.0,
            "mean_true": 0.0,
            "rel_mean_err": math.nan,
        }
    brier_vec = (pv - yv) ** 2
    ll_vec = _danger_logloss_vec(pv, yv)
    brier, brier_se, n_cl = _clustered_mean_se(brier_vec, cluster_ids)
    ll, ll_se, _ = _clustered_mean_se(ll_vec, cluster_ids)
    bins = np.minimum((pv * 10.0).astype(np.int64), 9)
    ece = float(np.sum(np.abs(np.bincount(bins, pv, 10) - np.bincount(bins, yv, 10))) / float(n))
    mp, mt = float(np.mean(pv)), float(np.mean(yv))
    rel_err = ((mp - mt) / mt) if mt > 1.0e-15 else math.nan
    return {
        "n_pairs": n,
        "n_pos": int(np.sum(yv > 0.5)),
        "n_clusters": n_cl,
        "brier": brier,
        "brier_se": brier_se,
        "log_loss": ll,
        "log_loss_se": ll_se,
        "ece_10bin": ece,
        "mean_pred": mp,
        "mean_true": mt,
        "rel_mean_err": rel_err,
    }


def _summarize_ep_slice(
    w_prior: np.ndarray,
    d_direct: np.ndarray,
    y_true: np.ndarray,
    pair_qids: np.ndarray,
    ep_preds: Mapping[tuple[float, float], np.ndarray],
    ep_root_stats: Mapping[tuple[float, float], dict[str, np.ndarray]],
    pair_mask: np.ndarray,
    root_mask: np.ndarray,
    taus: Sequence[float],
    etas: Sequence[float],
) -> dict[str, Any]:
    """Aggregate out-of-sample EP bake-off metrics over one pair/root slice."""
    wp = w_prior[pair_mask]
    dd = d_direct[pair_mask]
    yy = y_true[pair_mask]
    qq = pair_qids[pair_mask]
    prior_cal = _danger_calibration_stats(wp, yy, qq)
    direct_cal = _danger_calibration_stats(dd, yy, qq)
    prior_bs_v = (wp - yy) ** 2
    prior_ll_v = _danger_logloss_vec(wp, yy)
    n_roots_sl = int(np.sum(root_mask))

    configs: list[dict[str, Any]] = []
    for tau in taus:
        for eta in etas:
            key = (float(tau), float(eta))
            ep_p = ep_preds[key][pair_mask]
            cal = _danger_calibration_stats(ep_p, yy, qq)
            dbs, dbs_se, _ = _clustered_mean_se((ep_p - yy) ** 2 - prior_bs_v, qq)
            dll, dll_se, _ = _clustered_mean_se(_danger_logloss_vec(ep_p, yy) - prior_ll_v, qq)
            rs = ep_root_stats[key]
            if n_roots_sl > 0:
                ess_p = rs["ess_prior"][root_mask]
                ess_t = rs["ess_tilde"][root_mask]
                ess_v = rs["ess_frac_valid"][root_mask]
                kl_v = rs["kl_div"][root_mask]
                kl_u = rs["kl_unconstrained"][root_mask]
                tr_a = rs["tr_active"][root_mask]
                dgap = rs["duality_gap"][root_mask]
                conv = rs["converged"][root_mask]
                ess_p_mean = float(np.mean(ess_p))
                ess_t_mean = float(np.mean(ess_t))
                ess_ratio_mean = float(np.mean(ess_t / np.maximum(ess_p, 1.0e-12)))
                ess_ratio_pooled = ess_t_mean / max(ess_p_mean, 1.0e-12)
                ess_frac_valid = float(np.mean(ess_v))
                kl_mean = float(np.mean(kl_v))
                kl_max = float(np.max(kl_v))
                kl_unc_mean = float(np.mean(kl_u))
                tr_rate = float(np.mean(tr_a))
                max_dgap = float(np.max(dgap))
                all_conv = bool(np.all(conv))
            else:
                ess_p_mean = ess_t_mean = ess_ratio_mean = ess_ratio_pooled = 0.0
                ess_frac_valid = kl_mean = kl_max = kl_unc_mean = tr_rate = max_dgap = 0.0
                all_conv = True
            configs.append(
                {
                    "tau": float(tau),
                    "eta_ess": float(eta),
                    "n_roots": n_roots_sl,
                    **cal,
                    "delta_brier_vs_prior": dbs,
                    "delta_brier_vs_prior_se": dbs_se,
                    "delta_log_loss_vs_prior": dll,
                    "delta_log_loss_vs_prior_se": dll_se,
                    "ess_prior_mean": ess_p_mean,
                    "ess_tilde_mean": ess_t_mean,
                    "ess_ratio_vs_prior": ess_ratio_mean,
                    "ess_ratio_vs_prior_pooled": ess_ratio_pooled,
                    "ess_frac_valid": ess_frac_valid,
                    "kl_div_mean": kl_mean,
                    "kl_div_max": kl_max,
                    "kl_unconstrained_mean": kl_unc_mean,
                    "tr_active_rate": tr_rate,
                    "max_duality_gap": max_dgap,
                    "all_converged": all_conv,
                }
            )

    best_brier = min(configs, key=lambda c: c["brier"]) if configs else None
    best_ll = min(configs, key=lambda c: c["log_loss"]) if configs else None
    return {
        "n_roots": n_roots_sl,
        "n_pairs": int(yy.size),
        "p_prior": prior_cal,
        "direct_any": direct_cal,
        "configs": configs,
        "best_brier": None
        if best_brier is None
        else {
            "tau": best_brier["tau"],
            "eta_ess": best_brier["eta_ess"],
            "brier": best_brier["brier"],
            "delta_brier_vs_prior": best_brier["delta_brier_vs_prior"],
            "ess_ratio_vs_prior": best_brier["ess_ratio_vs_prior"],
        },
        "best_log_loss": None
        if best_ll is None
        else {
            "tau": best_ll["tau"],
            "eta_ess": best_ll["eta_ess"],
            "log_loss": best_ll["log_loss"],
            "delta_log_loss_vs_prior": best_ll["delta_log_loss_vs_prior"],
            "ess_ratio_vs_prior": best_ll["ess_ratio_vs_prior"],
        },
    }


def evaluate_replica_ep_bakeoff(
    p_prior: np.ndarray,
    lr_pa: np.ndarray,
    lr_ta: np.ndarray,
    b2_danger_probs: np.ndarray,
    desc_bk: np.ndarray,
    cand_slots: Sequence[np.ndarray],
    quad_ids: np.ndarray,
    *,
    valid_roots: np.ndarray | None = None,
    slice_masks: Mapping[str, np.ndarray] | None = None,
    taus: Sequence[float] = DEFAULT_EP_TAUS,
    etas: Sequence[float] = DEFAULT_EP_ETAS,
    max_iter: int = 12,
) -> dict[str, Any]:
    """Run zero-fit out-of-sample 4-D Bernoulli-Deviance Trust-Region EP bake-off on Replica 1.

    Solves `bernoulli_deviance_trust_region_ep` per root over distinct shortlisted discard faces
    (deduplicating red-5 / black-5 pairs so each face enters the convex dual once), using ONLY
    legal root inputs `(p_prior, phi_ron, b2_danger)`, then evaluates resulting `mu_tilde`
    out-of-sample against true hidden `legal_ron` from `phys_true`.
    """
    p_arr = np.asarray(p_prior, dtype=np.float64)
    lr_p = np.asarray(lr_pa, dtype=np.uint64)
    lr_t = np.asarray(lr_ta, dtype=np.uint64).reshape(-1)
    b2d = np.asarray(b2_danger_probs, dtype=np.float64)
    db = np.asarray(desc_bk, dtype=np.int32)
    qids = np.asarray(quad_ids, dtype=np.int64).reshape(-1)
    g_cnt = int(p_arr.shape[0])
    if lr_p.shape != p_arr.shape or lr_t.shape[0] != g_cnt or qids.shape[0] != g_cnt:
        raise ValueError("Mismatched leading root dimensions in evaluate_replica_ep_bakeoff")
    vr = (
        np.ones(g_cnt, dtype=bool)
        if valid_roots is None
        else (np.asarray(valid_roots).reshape(g_cnt) > 0)
    )
    grid_keys = [(float(t), float(e)) for t in taus for e in etas]

    w_prior_l: list[float] = []
    d_dir_l: list[float] = []
    y_true_l: list[float] = []
    pair_qid_l: list[int] = []
    pair_root_l: list[int] = []
    used_root_l: list[int] = []
    ep_pred_l: dict[tuple[float, float], list[float]] = {k: [] for k in grid_keys}
    ep_root_buf: dict[tuple[float, float], dict[str, list[Any]]] = {
        k: {
            "ess_prior": [],
            "ess_tilde": [],
            "ess_frac_valid": [],
            "kl_div": [],
            "kl_unconstrained": [],
            "tr_active": [],
            "duality_gap": [],
            "converged": [],
        }
        for k in grid_keys
    }

    for g in range(g_cnt):
        if not bool(vr[g]):
            continue
        p_g = p_arr[g]
        if float(np.sum(p_g[p_g > 0.0])) <= 0.0:
            continue
        slot_faces = _extract_root_discard_slots(db[g], cand_slots[g])
        if not slot_faces:
            continue
        uniq_faces: list[int] = []
        face_to_col: dict[int, int] = {}
        for f in slot_faces:
            if f not in face_to_col:
                face_to_col[f] = len(uniq_faces)
                uniq_faces.append(f)
        bits_u = np.uint64(1) << np.asarray(uniq_faces, dtype=np.uint64)
        phi_ron = ((lr_p[g, :, None] & bits_u[None, :]) != 0).astype(np.float64)
        m_dir = np.asarray(
            [_direct_any_for_face(b2d[g], f) for f in uniq_faces],
            dtype=np.float64,
        )
        mu_prior_u = p_g @ phi_ron
        y_u = ((lr_t[g] & bits_u) != 0).astype(np.float64)
        used_root_l.append(g)

        for f in slot_faces:
            col = face_to_col[f]
            w_prior_l.append(float(mu_prior_u[col]))
            d_dir_l.append(float(m_dir[col]))
            y_true_l.append(float(y_u[col]))
            pair_qid_l.append(int(qids[g]))
            pair_root_l.append(g)

        for key in grid_keys:
            tau_v, eta_v = key
            ep = bernoulli_deviance_trust_region_ep(
                p_g, phi_ron, m_dir, tau=tau_v, eta_ess=eta_v, max_iter=max_iter
            )
            rb = ep_root_buf[key]
            rb["ess_prior"].append(ep.ess_prior)
            rb["ess_tilde"].append(ep.ess_tilde)
            rb["ess_frac_valid"].append(ep.ess_ratio)
            rb["kl_div"].append(ep.kl_div)
            rb["kl_unconstrained"].append(ep.kl_unconstrained)
            rb["tr_active"].append(1.0 if ep.trust_region_active else 0.0)
            rb["duality_gap"].append(ep.duality_gap)
            rb["converged"].append(ep.converged)
            preds_k = ep_pred_l[key]
            for f in slot_faces:
                preds_k.append(float(ep.mu_tilde[face_to_col[f]]))

    w_prior_arr = np.asarray(w_prior_l, dtype=np.float64)
    d_dir_arr = np.asarray(d_dir_l, dtype=np.float64)
    y_true_arr = np.asarray(y_true_l, dtype=np.float64)
    pair_qid_arr = np.asarray(pair_qid_l, dtype=np.int64)
    pair_root_arr = np.asarray(pair_root_l, dtype=np.int64)
    used_root_arr = np.asarray(used_root_l, dtype=np.int64)
    ep_preds_np = {k: np.asarray(v, dtype=np.float64) for k, v in ep_pred_l.items()}
    ep_roots_np = {
        k: {
            fn: np.asarray(fv, dtype=bool if fn == "converged" else np.float64)
            for fn, fv in fdict.items()
        }
        for k, fdict in ep_root_buf.items()
    }

    all_p_mask = np.ones(pair_root_arr.shape[0], dtype=bool)
    all_r_mask = np.ones(used_root_arr.shape[0], dtype=bool)
    out: dict[str, Any] = {
        "taus": [float(t) for t in taus],
        "etas": [float(e) for e in etas],
        "all_roots": _summarize_ep_slice(
            w_prior_arr,
            d_dir_arr,
            y_true_arr,
            pair_qid_arr,
            ep_preds_np,
            ep_roots_np,
            all_p_mask,
            all_r_mask,
            taus,
            etas,
        ),
    }
    if slice_masks:
        for s_name, g_mask in slice_masks.items():
            if s_name == "all_roots":
                continue
            gm = np.asarray(g_mask, dtype=bool).reshape(g_cnt)
            p_m = gm[pair_root_arr] if pair_root_arr.size > 0 else np.zeros(0, dtype=bool)
            r_m = gm[used_root_arr] if used_root_arr.size > 0 else np.zeros(0, dtype=bool)
            if int(np.sum(p_m)) > 0:
                out[str(s_name)] = _summarize_ep_slice(
                    w_prior_arr,
                    d_dir_arr,
                    y_true_arr,
                    pair_qid_arr,
                    ep_preds_np,
                    ep_roots_np,
                    p_m,
                    r_m,
                    taus,
                    etas,
                )
    return out


def _summarize_s85_slice(
    data: Mapping[str, np.ndarray],
    pair_mask: np.ndarray,
    root_mask: np.ndarray,
    has_true_world: bool,
) -> dict[str, Any]:
    """Aggregate Report #7 §8.5 survival-conditioned wall-usefulness covariance stats on a slice."""
    n_p = int(np.sum(pair_mask))
    if n_p == 0:
        return {
            "n_pairs": 0,
            "n_roots": 0,
            "n_clusters": 0,
            "n_active_ron_pairs": 0,
            "identity_max_err": 0.0,
            "cond_gap_identity_max_err": 0.0,
            "verdict": "NO_DATA",
        }
    p_a = data["p_a"][pair_mask]
    e_l = data["e_l"][pair_mask]
    m_a = data["m_a"][pair_mask]
    indep_a = data["indep_a"][pair_mask]
    cov_rl = data["cov_rl"][pair_mask]
    corr_rl = data["corr_rl"][pair_mask]
    cond_gap = data["cond_gap"][pair_mask]
    id_err = data["id_err"][pair_mask]
    cgap_err = data["cgap_err"][pair_mask]
    active = data["active"][pair_mask]
    cov_adj_only = data["cov_adj_only"][pair_mask]
    qids = data["pair_qid"][pair_mask]

    cov_mean, cov_se, n_cl = _clustered_mean_se(cov_rl, qids)
    cov_t = (cov_mean / cov_se) if cov_se > 1.0e-15 else 0.0
    abs_cov = np.abs(cov_rl)
    adj_cov_mean, adj_cov_se, _ = _clustered_mean_se(cov_adj_only, qids)

    n_act = int(np.sum(active))
    if n_act > 0:
        a_cov = cov_rl[active]
        a_corr = corr_rl[active]
        a_gap = cond_gap[active]
        a_qids = qids[active]
        a_m = m_a[active]
        act_cov_mean, act_cov_se, act_cl = _clustered_mean_se(a_cov, a_qids)
        act_cov_t = (act_cov_mean / act_cov_se) if act_cov_se > 1.0e-15 else 0.0
        act_corr_mean, act_corr_se, _ = _clustered_mean_se(a_corr, a_qids)
        act_abs_corr_mean = float(np.mean(np.abs(a_corr)))
        act_abs_corr_p95 = float(np.percentile(np.abs(a_corr), 95))
        act_gap_mean, act_gap_se, _ = _clustered_mean_se(a_gap, a_qids)
        rel_cov_m = float(np.mean(np.abs(a_cov) / np.maximum(a_m, 1.0e-12)))
        active_block: dict[str, Any] = {
            "n_pairs": n_act,
            "n_clusters": act_cl,
            "cov_mean": act_cov_mean,
            "cov_se": act_cov_se,
            "cov_t_stat": act_cov_t,
            "abs_cov_mean": float(np.mean(np.abs(a_cov))),
            "abs_cov_p95": float(np.percentile(np.abs(a_cov), 95)),
            "corr_mean": act_corr_mean,
            "corr_se": act_corr_se,
            "abs_corr_mean": act_abs_corr_mean,
            "abs_corr_p95": act_abs_corr_p95,
            "cond_gap_ron_minus_surv_mean": act_gap_mean,
            "cond_gap_ron_minus_surv_se": act_gap_se,
            "rel_abs_cov_to_m_mean": rel_cov_m,
        }
    else:
        act_abs_corr_mean = 0.0
        active_block = {"n_pairs": 0, "n_clusters": 0}

    ge2_mask = root_mask & data["root_ge2"]
    n_ge2 = int(np.sum(ge2_mask))
    if n_ge2 > 0:
        spr = data["root_cov_spread"][ge2_mask]
        flips = data["root_argmax_flip"][ge2_mask]
        flip_rate = float(np.mean(flips))
        within_root: dict[str, Any] = {
            "n_roots_ge2": n_ge2,
            "cov_spread_mean": float(np.mean(spr)),
            "cov_spread_p95": float(np.percentile(spr, 95)),
            "cov_spread_max": float(np.max(spr)),
            "m_vs_indep_argmax_flip_rate": flip_rate,
        }
    else:
        flip_rate = 0.0
        within_root = {
            "n_roots_ge2": 0,
            "cov_spread_mean": 0.0,
            "cov_spread_p95": 0.0,
            "cov_spread_max": 0.0,
            "m_vs_indep_argmax_flip_rate": 0.0,
        }

    true_calib: dict[str, Any] | None = None
    if has_true_world:
        l_tr = data["l_true"][pair_mask]
        m_tr = data["m_true"][pair_mask]
        bias_l, bias_l_se, _ = _clustered_mean_se(e_l - l_tr, qids)
        bias_m, bias_m_se, _ = _clustered_mean_se(m_a - m_tr, qids)
        true_calib = {
            "mean_l_pred": float(np.mean(e_l)),
            "mean_l_true": float(np.mean(l_tr)),
            "bias_l": bias_l,
            "bias_l_se": bias_l_se,
            "rmse_l": math.sqrt(float(np.mean((e_l - l_tr) ** 2))),
            "mean_m_pred": float(np.mean(m_a)),
            "mean_m_true": float(np.mean(m_tr)),
            "bias_m": bias_m,
            "bias_m_se": bias_m_se,
            "rmse_m": math.sqrt(float(np.mean((m_a - m_tr) ** 2))),
            "rmse_indep_m": math.sqrt(float(np.mean((indep_a - m_tr) ** 2))),
        }

    non_trivial = bool(
        n_act > 0 and (abs(cov_t) >= 2.0 or act_abs_corr_mean >= 0.05 or flip_rate >= 0.005)
    )
    return {
        "n_pairs": n_p,
        "n_roots": int(np.sum(root_mask)),
        "n_clusters": n_cl,
        "n_active_ron_pairs": n_act,
        "identity_max_err": float(np.max(id_err)),
        "cond_gap_identity_max_err": float(np.max(cgap_err)),
        "mean_p_ron": float(np.mean(p_a)),
        "mean_e_l": float(np.mean(e_l)),
        "mean_m_a": float(np.mean(m_a)),
        "mean_indep_a": float(np.mean(indep_a)),
        "cov_mean": cov_mean,
        "cov_se": cov_se,
        "cov_t_stat": cov_t,
        "abs_cov_mean": float(np.mean(abs_cov)),
        "abs_cov_p95": float(np.percentile(abs_cov, 95)),
        "abs_cov_max": float(np.max(abs_cov)),
        "active_ron": active_block,
        "within_root_ge2": within_root,
        "hand_adj_all_cov_mean": adj_cov_mean,
        "hand_adj_all_cov_se": adj_cov_se,
        "true_world_calib": true_calib,
        "verdict": "NON_TRIVIAL" if non_trivial else "SMALL_OR_NEGLIGIBLE",
    }


def compute_survival_wall_usefulness_cov(
    p_bank: np.ndarray,
    worlds_4x37: np.ndarray,
    lr_pa: np.ndarray,
    tok_pub: np.ndarray,
    desc_bk: np.ndarray,
    cand_slots: Sequence[np.ndarray],
    quad_ids: np.ndarray,
    *,
    w_true_4x37: np.ndarray | None = None,
    lr_ta: np.ndarray | None = None,
    valid_roots: np.ndarray | None = None,
    slice_masks: Mapping[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Compute Report #7 §8.5 survival-conditioned wall-usefulness covariance `Cov(R_a, L_a | I)`.

    For each shortlisted discard `a` (face `f_a`), builds the actor-visible post-discard
    hand-adjacent useful tile set `U_a(x, I)` from `tok_pub` (closed hand counts `col 0`
    minus `f_a`, intersected with `is_own_wait | is_effective` cols `16/17` when non-empty,
    falling back to all hand-adjacent tiles), computes per-world residual wall usefulness
        `L_a(H) = sum_x (n_x(H) * U_a(x, I)) / sum_x n_x(H)`
    from `worlds_4x37[..., 3, :]`, and verifies the exact §8.5 identity
        `M_a = E[(1 - R_a) L_a | I] == (1 - p_a) E[L_a | I] - Cov(R_a, L_a | I)`.
    """
    p_arr = np.asarray(p_bank, dtype=np.float64)
    w_arr = np.asarray(worlds_4x37, dtype=np.uint8)
    lr_p = np.asarray(lr_pa, dtype=np.uint64)
    tok = np.asarray(tok_pub)
    db = np.asarray(desc_bk, dtype=np.int32)
    qids = np.asarray(quad_ids, dtype=np.int64).reshape(-1)
    g_cnt = int(p_arr.shape[0])
    if w_arr.shape[:2] != p_arr.shape or lr_p.shape != p_arr.shape or qids.shape[0] != g_cnt:
        raise ValueError("Mismatched shapes in compute_survival_wall_usefulness_cov")
    vr = (
        np.ones(g_cnt, dtype=bool)
        if valid_roots is None
        else (np.asarray(valid_roots).reshape(g_cnt) > 0)
    )

    has_true_world = w_true_4x37 is not None and lr_ta is not None
    wt_arr: np.ndarray | None = None
    lrt_arr: np.ndarray | None = None
    if has_true_world:
        assert w_true_4x37 is not None and lr_ta is not None
        wt_raw = np.asarray(w_true_4x37, dtype=np.uint8)
        wt_arr = wt_raw[:, 0] if (wt_raw.ndim == 4 and wt_raw.shape[1] == 1) else wt_raw
        lrt_arr = np.asarray(lr_ta, dtype=np.uint64).reshape(g_cnt)

    w_tok = int(tok.shape[-1]) if (tok.ndim == 3 and int(tok.shape[1]) >= 34) else 0
    has_wait = w_tok > _TOK_TILE_COL_IS_OWN_WAIT
    has_eff = w_tok > _TOK_TILE_COL_IS_EFFECTIVE

    p_a_l: list[float] = []
    e_l_l: list[float] = []
    m_a_l: list[float] = []
    indep_l: list[float] = []
    cov_l: list[float] = []
    corr_l: list[float] = []
    cgap_l: list[float] = []
    id_err_l: list[float] = []
    cgap_err_l: list[float] = []
    act_l: list[bool] = []
    cov_adj_l: list[float] = []
    l_true_l: list[float] = []
    m_true_l: list[float] = []
    pair_qid_l: list[int] = []
    pair_root_l: list[int] = []
    used_root_l: list[int] = []
    root_ge2_l: list[bool] = []
    root_spread_l: list[float] = []
    root_flip_l: list[float] = []

    for g in range(g_cnt):
        if not bool(vr[g]):
            continue
        p_g = p_arr[g]
        if float(np.sum(p_g[p_g > 0.0])) <= 0.0:
            continue
        slot_faces = _extract_root_discard_slots(db[g], cand_slots[g])
        if not slot_faces:
            continue
        used_root_l.append(g)

        if w_tok > _TOK_TILE_COL_HAND_CNT:
            h_raw = np.clip(
                np.round(_bf16_u16_to_f32_np(tok[g, :34, _TOK_TILE_COL_HAND_CNT])), 0.0, 4.0
            )
        else:
            h_raw = np.zeros(34, dtype=np.float32)
        eff_or_wait = np.zeros(34, dtype=bool)
        if has_wait:
            eff_or_wait |= _bf16_u16_to_f32_np(tok[g, :34, _TOK_TILE_COL_IS_OWN_WAIT]) > 0.5
        if has_eff:
            eff_or_wait |= _bf16_u16_to_f32_np(tok[g, :34, _TOK_TILE_COL_IS_EFFECTIVE]) > 0.5

        wall_g = _extract_wall_34_f64(w_arr[g])
        wall_tot_g = np.sum(wall_g, axis=-1)
        inv_wall_g = np.where(wall_tot_g > 0.0, 1.0 / np.maximum(wall_tot_g, 1.0), 0.0)

        wall_t_g: np.ndarray | None = None
        inv_wall_t = 0.0
        if has_true_world:
            assert wt_arr is not None
            wall_t_g = _extract_wall_34_f64(wt_arr[g])
            wt_sum = float(np.sum(wall_t_g))
            inv_wall_t = (1.0 / wt_sum) if wt_sum > 0.0 else 0.0

        root_covs: list[float] = []
        root_ms: list[float] = []
        root_indeps: list[float] = []
        for f in slot_faces:
            h_post = h_raw.copy()
            h_post[f] = max(0.0, float(h_post[f]) - 1.0)
            hand_adj = (_HAND_ADJ_MASK_34 @ (h_post > 0.5)) > 0
            inter = hand_adj & eff_or_wait
            if bool(np.any(inter)):
                u_mask = inter.astype(np.float64)
            elif bool(np.any(hand_adj)):
                u_mask = hand_adj.astype(np.float64)
            else:
                u_mask = eff_or_wait.astype(np.float64)
            u_adj_only = hand_adj.astype(np.float64)

            l_k = (wall_g @ u_mask) * inv_wall_g
            l_adj_k = (wall_g @ u_adj_only) * inv_wall_g
            r_k = ((lr_p[g] & (np.uint64(1) << np.uint64(f))) != 0).astype(np.float64)

            p_a = float(np.dot(p_g, r_k))
            e_l = float(np.dot(p_g, l_k))
            m_a = float(np.dot(p_g, (1.0 - r_k) * l_k))
            indep_a = (1.0 - p_a) * e_l
            cov_rl = float(np.dot(p_g, (r_k - p_a) * (l_k - e_l)))
            id_err = abs(m_a - (indep_a - cov_rl))

            e_l_adj = float(np.dot(p_g, l_adj_k))
            cov_adj = float(np.dot(p_g, (r_k - p_a) * (l_adj_k - e_l_adj)))

            var_r = max(0.0, p_a * (1.0 - p_a))
            var_l = max(0.0, float(np.dot(p_g, (l_k - e_l) ** 2)))
            is_act = bool(var_r > 1.0e-15 and var_l > 1.0e-15)
            if is_act:
                corr_rl = cov_rl / math.sqrt(var_r * var_l)
                e_l_ron = float(np.dot(p_g, r_k * l_k)) / p_a
                e_l_surv = m_a / (1.0 - p_a)
                cgap = e_l_ron - e_l_surv
                cgap_err = abs(cov_rl - p_a * (1.0 - p_a) * cgap)
            else:
                corr_rl = 0.0
                cgap = 0.0
                cgap_err = 0.0

            p_a_l.append(p_a)
            e_l_l.append(e_l)
            m_a_l.append(m_a)
            indep_l.append(indep_a)
            cov_l.append(cov_rl)
            corr_l.append(corr_rl)
            cgap_l.append(cgap)
            id_err_l.append(id_err)
            cgap_err_l.append(cgap_err)
            act_l.append(is_act)
            cov_adj_l.append(cov_adj)
            pair_qid_l.append(int(qids[g]))
            pair_root_l.append(g)
            root_covs.append(cov_rl)
            root_ms.append(m_a)
            root_indeps.append(indep_a)

            if has_true_world:
                assert wall_t_g is not None and lrt_arr is not None
                l_tr = float(np.dot(wall_t_g, u_mask)) * inv_wall_t
                y_tr = float((lrt_arr[g] & (np.uint64(1) << np.uint64(f))) != 0)
                l_true_l.append(l_tr)
                m_true_l.append((1.0 - y_tr) * l_tr)

        is_ge2 = len(root_covs) >= 2
        root_ge2_l.append(is_ge2)
        if is_ge2:
            root_spread_l.append(max(root_covs) - min(root_covs))
            best_m = int(np.argmax(root_ms))
            best_ind = int(np.argmax(root_indeps))
            diff_m = abs(root_ms[best_m] - root_ms[best_ind])
            root_flip_l.append(1.0 if (best_m != best_ind and diff_m > 1.0e-12) else 0.0)
        else:
            root_spread_l.append(0.0)
            root_flip_l.append(0.0)

    pair_root_arr = np.asarray(pair_root_l, dtype=np.int64)
    used_root_arr = np.asarray(used_root_l, dtype=np.int64)
    data_np: dict[str, np.ndarray] = {
        "p_a": np.asarray(p_a_l, dtype=np.float64),
        "e_l": np.asarray(e_l_l, dtype=np.float64),
        "m_a": np.asarray(m_a_l, dtype=np.float64),
        "indep_a": np.asarray(indep_l, dtype=np.float64),
        "cov_rl": np.asarray(cov_l, dtype=np.float64),
        "corr_rl": np.asarray(corr_l, dtype=np.float64),
        "cond_gap": np.asarray(cgap_l, dtype=np.float64),
        "id_err": np.asarray(id_err_l, dtype=np.float64),
        "cgap_err": np.asarray(cgap_err_l, dtype=np.float64),
        "active": np.asarray(act_l, dtype=bool),
        "cov_adj_only": np.asarray(cov_adj_l, dtype=np.float64),
        "pair_qid": np.asarray(pair_qid_l, dtype=np.int64),
        "root_ge2": np.asarray(root_ge2_l, dtype=bool),
        "root_cov_spread": np.asarray(root_spread_l, dtype=np.float64),
        "root_argmax_flip": np.asarray(root_flip_l, dtype=np.float64),
    }
    if has_true_world:
        data_np["l_true"] = np.asarray(l_true_l, dtype=np.float64)
        data_np["m_true"] = np.asarray(m_true_l, dtype=np.float64)

    all_p_mask = np.ones(pair_root_arr.shape[0], dtype=bool)
    all_r_mask = np.ones(used_root_arr.shape[0], dtype=bool)
    out: dict[str, Any] = {
        "all_roots": _summarize_s85_slice(data_np, all_p_mask, all_r_mask, has_true_world)
    }
    if slice_masks:
        for s_name, g_mask in slice_masks.items():
            if s_name == "all_roots":
                continue
            gm = np.asarray(g_mask, dtype=bool).reshape(g_cnt)
            p_m = gm[pair_root_arr] if pair_root_arr.size > 0 else np.zeros(0, dtype=bool)
            r_m = gm[used_root_arr] if used_root_arr.size > 0 else np.zeros(0, dtype=bool)
            if int(np.sum(p_m)) > 0:
                out[str(s_name)] = _summarize_s85_slice(data_np, p_m, r_m, has_true_world)
    return out


def analyze_bank_replicas_np(
    *,
    p_rep1: np.ndarray,
    p_rep2: np.ndarray,
    worlds_rep1: np.ndarray,
    phys_rep1: np.ndarray,
    phys_rep2: np.ndarray,
    phys_true: np.ndarray,
    b2_danger_probs: np.ndarray,
    tok_pub: np.ndarray,
    desc_bk: np.ndarray,
    cand_slots: Sequence[np.ndarray],
    quad_ids: np.ndarray,
    valid_roots: np.ndarray | None = None,
    w_true: np.ndarray | None = None,
    hard_mask: np.ndarray | None = None,
    is_threat: np.ndarray | None = None,
    taus: Sequence[float] = DEFAULT_EP_TAUS,
    etas: Sequence[float] = DEFAULT_EP_ETAS,
) -> dict[str, Any]:
    """Run Breakthrough #18 replica Brier decomp + 4-D EP bake-off + §8.5 survival covariance."""
    p1 = np.asarray(p_rep1, dtype=np.float64)
    p2 = np.asarray(p_rep2, dtype=np.float64)
    g_cnt, k_prop = int(p1.shape[0]), int(p1.shape[1])
    if p2.shape != (g_cnt, k_prop):
        raise ValueError(f"p_rep2 shape {p2.shape} != p_rep1 shape {p1.shape}")
    if len(cand_slots) != g_cnt:
        raise ValueError(f"cand_slots length {len(cand_slots)} != G={g_cnt}")

    pt_raw = np.asarray(phys_true, dtype=np.uint32)
    pt = pt_raw[:, 0] if (pt_raw.ndim == 4 and pt_raw.shape[1] == 1) else pt_raw
    lr_pa_1 = _decode_legal_ron_any_u64(phys_rep1)
    lr_pa_2 = _decode_legal_ron_any_u64(phys_rep2)
    lr_ta = _decode_legal_ron_any_u64(pt)
    b2d = np.asarray(b2_danger_probs, dtype=np.float64)
    db = np.asarray(desc_bk, dtype=np.int32)
    qids = np.asarray(quad_ids, dtype=np.int64).reshape(g_cnt)

    has_m1 = np.sum(p1 > 0.0, axis=1) > 0
    has_m2 = np.sum(p2 > 0.0, axis=1) > 0
    vr = has_m1 & has_m2
    if valid_roots is not None:
        vr = vr & (np.asarray(valid_roots).reshape(g_cnt) > 0)

    slice_masks: dict[str, np.ndarray] = {"all_roots": vr}
    if hard_mask is not None:
        hm = np.asarray(hard_mask, dtype=bool).reshape(g_cnt) & vr
        if bool(np.any(hm)):
            slice_masks["hard_gate"] = hm
    if is_threat is not None:
        tm = np.asarray(is_threat, dtype=bool).reshape(g_cnt) & vr
        ntm = (~np.asarray(is_threat, dtype=bool).reshape(g_cnt)) & vr
        if bool(np.any(tm)):
            slice_masks["threat"] = tm
        if bool(np.any(ntm)):
            slice_masks["non_threat"] = ntm

    w1_l: list[float] = []
    w2_l: list[float] = []
    d_l: list[float] = []
    y_l: list[float] = []
    pq_l: list[int] = []
    pr_l: list[int] = []
    ess1_l: list[float] = []
    ess2_l: list[float] = []
    ess1_frac_l: list[float] = []
    ess2_frac_l: list[float] = []
    n_discard_roots = 0

    for g in range(g_cnt):
        if not bool(vr[g]):
            continue
        slot_faces = _extract_root_discard_slots(db[g], cand_slots[g])
        if not slot_faces:
            continue
        n_discard_roots += 1
        p1_g, p2_g = p1[g], p2[g]
        nv1 = max(1, int(np.sum(p1_g > 0.0)))
        nv2 = max(1, int(np.sum(p2_g > 0.0)))
        e1 = 1.0 / max(float(np.sum(p1_g * p1_g)), 1.0e-30)
        e2 = 1.0 / max(float(np.sum(p2_g * p2_g)), 1.0e-30)
        ess1_l.append(e1)
        ess2_l.append(e2)
        ess1_frac_l.append(e1 / float(nv1))
        ess2_frac_l.append(e2 / float(nv2))

        for f in slot_faces:
            bit = np.uint64(1) << np.uint64(f)
            r1 = ((lr_pa_1[g] & bit) != 0).astype(np.float64)
            r2 = ((lr_pa_2[g] & bit) != 0).astype(np.float64)
            w1_l.append(float(np.dot(p1_g, r1)))
            w2_l.append(float(np.dot(p2_g, r2)))
            d_l.append(_direct_any_for_face(b2d[g], f))
            y_l.append(float((lr_ta[g] & bit) != 0))
            pq_l.append(int(qids[g]))
            pr_l.append(g)

    w1_arr = np.asarray(w1_l, dtype=np.float64)
    w2_arr = np.asarray(w2_l, dtype=np.float64)
    d_arr = np.asarray(d_l, dtype=np.float64)
    y_arr = np.asarray(y_l, dtype=np.float64)
    pq_arr = np.asarray(pq_l, dtype=np.int64)
    pr_arr = np.asarray(pr_l, dtype=np.int64)

    replica_brier: dict[str, Any] = {}
    for s_name, gm in slice_masks.items():
        pm = gm[pr_arr] if pr_arr.size > 0 else np.zeros(0, dtype=bool)
        if int(np.sum(pm)) == 0:
            continue
        dec = independent_replica_brier_decomp(
            w1_arr[pm], w2_arr[pm], d_arr[pm], y_arr[pm], cluster_ids=pq_arr[pm]
        )
        cal_w1 = _danger_calibration_stats(w1_arr[pm], y_arr[pm], pq_arr[pm])
        cal_w2 = _danger_calibration_stats(w2_arr[pm], y_arr[pm], pq_arr[pm])
        cal_d = _danger_calibration_stats(d_arr[pm], y_arr[pm], pq_arr[pm])
        diff_w = np.abs(w1_arr[pm] - w2_arr[pm])
        replica_brier[s_name] = {
            **dec.to_dict(),
            "n_pos": int(np.sum(y_arr[pm] > 0.5)),
            "log_loss_w1": cal_w1["log_loss"],
            "log_loss_w2": cal_w2["log_loss"],
            "log_loss_d": cal_d["log_loss"],
            "ece_w1": cal_w1["ece_10bin"],
            "ece_d": cal_d["ece_10bin"],
            "mean_abs_w1_minus_w2": float(np.mean(diff_w)),
            "max_abs_w1_minus_w2": float(np.max(diff_w)),
        }

    ep_bakeoff = evaluate_replica_ep_bakeoff(
        p_prior=p1,
        lr_pa=lr_pa_1,
        lr_ta=lr_ta,
        b2_danger_probs=b2d,
        desc_bk=db,
        cand_slots=cand_slots,
        quad_ids=qids,
        valid_roots=vr,
        slice_masks=slice_masks,
        taus=taus,
        etas=etas,
    )
    survival_cov = compute_survival_wall_usefulness_cov(
        p_bank=p1,
        worlds_4x37=worlds_rep1,
        lr_pa=lr_pa_1,
        tok_pub=tok_pub,
        desc_bk=db,
        cand_slots=cand_slots,
        quad_ids=qids,
        w_true_4x37=w_true,
        lr_ta=lr_ta,
        valid_roots=vr,
        slice_masks=slice_masks,
    )

    return {
        "n_roots_input": g_cnt,
        "n_roots_valid": int(np.sum(vr)),
        "n_roots_skipped_invalid": int(g_cnt - np.sum(vr)),
        "n_roots_with_discards": n_discard_roots,
        "n_pairs_all": int(y_arr.size),
        "k_prop": k_prop,
        "replica_ess": {
            "rep1_ess_mean": float(np.mean(ess1_l)) if ess1_l else 0.0,
            "rep2_ess_mean": float(np.mean(ess2_l)) if ess2_l else 0.0,
            "rep1_ess_frac_mean": float(np.mean(ess1_frac_l)) if ess1_frac_l else 0.0,
            "rep2_ess_frac_mean": float(np.mean(ess2_frac_l)) if ess2_frac_l else 0.0,
        },
        "replica_brier_decomp": replica_brier,
        "ep_bakeoff": ep_bakeoff,
        "survival_wall_usefulness_cov": survival_cov,
    }


def format_bank_replicas_report(res: Mapping[str, Any]) -> str:
    """Format a compact, scannable multi-section text report for live-bank replica analysis."""
    lines: list[str] = []
    cfg = res.get("config", {})
    ess = res.get("replica_ess", {})
    lines.append(
        f"[s7-replicas] bank={cfg.get('bank', '<mock>')} prop={cfg.get('proposal_mode', '?')} "
        f"K_prop={res.get('k_prop', 0)} T={cfg.get('infonce_temp', 1.0)} "
        f"dep_gamma={cfg.get('dep_gamma', [])} seeds=({cfg.get('seed1', '?')},{cfg.get('seed2', '?')}) "
        f"roots={res.get('n_roots_with_discards', 0)}/{res.get('n_roots_valid', 0)} "
        f"pairs={res.get('n_pairs_all', 0)} "
        f"ESS=(r1:{ess.get('rep1_ess_mean', 0.0):.1f}, r2:{ess.get('rep2_ess_mean', 0.0):.1f}) "
        f"t={res.get('elapsed_s', 0.0):.1f}s"
    )

    rb_map = res.get("replica_brier_decomp", {})
    if rb_map:
        lines.append(
            "1. Breakthrough #18: Independent-Replica Brier Decomposition (quad_id clustered)"
        )
        lines.append(
            f"  {'Slice':<11} {'Pairs':>6} {'Pos':>4} {'Cl':>4} {'BS_W':>9} {'BS_D':>9} "
            f"{'Gap':>9} {'V_W':>9} {'InfBS':>9} {'a*':>7} {'a_mu':>7} {'Verdict':<18}"
        )
        for s_name in ("all_roots", "hard_gate", "threat", "non_threat"):
            if s_name not in rb_map:
                continue
            r = rb_map[s_name]
            a_st = f"{r['alpha_star']:+.3f}" if r.get("alpha_star") is not None else "    --"
            a_mu = f"{r['alpha_mean']:+.3f}" if r.get("alpha_mean") is not None else "    --"
            lines.append(
                f"  {s_name:<11} {int(r['n_samples']):>6d} {int(r['n_pos']):>4d} "
                f"{int(r['n_clusters']):>4d} {r['bs_w']:9.6f} {r['bs_d']:9.6f} "
                f"{r['brier_gap']:+9.6f} {r['finite_bank_var']:9.6f} "
                f"{r['inf_replica_bs']:9.6f} {a_st:>7} {a_mu:>7} {r['verdict']:<18}"
            )
            lines.append(
                f"    SEs: gap+/-{r['brier_gap_se']:.6f} V_W+/-{r['finite_bank_var_se']:.6f} "
                f"excess+/-{r['excess_over_direct_se']:.6f} | "
                f"means(W={100.0 * r['w_mean']:.4f}%, D={100.0 * r['d_mean']:.4f}%, "
                f"Y={100.0 * r['y_mean']:.4f}%) | "
                f"LL(W1={r['log_loss_w1']:.5f}, W2={r['log_loss_w2']:.5f}, D={r['log_loss_d']:.5f})"
            )

    ep_map = res.get("ep_bakeoff", {})
    for s_name in ("all_roots", "hard_gate"):
        if s_name not in ep_map:
            continue
        sl = ep_map[s_name]
        lines.append(
            f"2. Wave-91C Primitive #3: 4-D Bernoulli-Deviance TR-EP Bake-Off "
            f"(Replica 1, {s_name}, n_pairs={sl['n_pairs']})"
        )
        lines.append(
            f"  {'Config':<16} {'Brier':>9} {'dBrier':>10} {'LogLoss':>9} {'dLL':>10} "
            f"{'MeanPred%':>10} {'ESS':>7} {'ESS/p0':>8} {'KL':>7} {'TR%':>6}"
        )
        pp = sl["p_prior"]
        dd = sl["direct_any"]
        lines.append(
            f"  {'p_prior':<16} {pp['brier']:9.6f} {0.0:+10.6f} {pp['log_loss']:9.5f} "
            f"{0.0:+10.5f} {100.0 * pp['mean_pred']:9.4f}% {'--':>7} {'1.000':>8} "
            f"{0.0:7.4f} {'0.0%':>6}"
        )
        lines.append(
            f"  {'direct_any':<16} {dd['brier']:9.6f} {dd['brier'] - pp['brier']:+10.6f} "
            f"{dd['log_loss']:9.5f} {dd['log_loss'] - pp['log_loss']:+10.5f} "
            f"{100.0 * dd['mean_pred']:9.4f}% {'--':>7} {'--':>8} {'--':>7} {'--':>6}"
        )
        for c in sl["configs"]:
            lbl = f"t={c['tau']:.2f},e={c['eta_ess']:.2f}"
            lines.append(
                f"  {lbl:<16} {c['brier']:9.6f} {c['delta_brier_vs_prior']:+10.6f} "
                f"{c['log_loss']:9.5f} {c['delta_log_loss_vs_prior']:+10.5f} "
                f"{100.0 * c['mean_pred']:9.4f}% {c['ess_tilde_mean']:7.2f} "
                f"{c['ess_ratio_vs_prior']:8.4f} {c['kl_div_mean']:7.4f} "
                f"{100.0 * c['tr_active_rate']:5.1f}%"
            )

    s85_map = res.get("survival_wall_usefulness_cov", {})
    if s85_map:
        lines.append(
            "3. Report #7 §8.5: Survival-Conditioned Wall-Usefulness Covariance Cov(R_a, L_a | I)"
        )
        for s_name in ("all_roots", "hard_gate", "threat", "non_threat"):
            if s_name not in s85_map:
                continue
            s = s85_map[s_name]
            if int(s.get("n_pairs", 0)) == 0 or s.get("cov_mean") is None:
                lines.append(
                    f"  [{s_name:<10}] pairs={int(s.get('n_pairs', 0))} "
                    f"act={int(s.get('n_active_ron_pairs', 0))} "
                    f"verdict={s.get('verdict', 'NO_DATA')}"
                )
                continue
            act = s.get("active_ron", {})
            wr = s.get("within_root_ge2", {})
            lines.append(
                f"  [{s_name:<10}] pairs={s['n_pairs']} act={s['n_active_ron_pairs']} "
                f"Cov={s['cov_mean']:+.3e}+/-{s['cov_se']:.2e} (t={s['cov_t_stat']:+.2f}, "
                f"|Cov|_mu={s['abs_cov_mean']:.3e}, p95={s['abs_cov_p95']:.3e}) "
                f"verdict={s['verdict']} id_err={s['identity_max_err']:.1e}"
            )
            if act.get("n_pairs", 0) > 0:
                lines.append(
                    f"    active_ron: Cov={act['cov_mean']:+.3e}+/-{act['cov_se']:.2e} "
                    f"(t={act['cov_t_stat']:+.2f}) Corr={act['corr_mean']:+.4f}+/-"
                    f"{act['corr_se']:.4f} (|Corr|_mu={act['abs_corr_mean']:.4f}, "
                    f"p95={act['abs_corr_p95']:.4f}) E[L|Ron]-E[L|Surv]="
                    f"{act['cond_gap_ron_minus_surv_mean']:+.4f} "
                    f"spread_p95={wr.get('cov_spread_p95', 0.0):.3e} "
                    f"flip%={100.0 * wr.get('m_vs_indep_argmax_flip_rate', 0.0):.2f}%"
                )
            tc = s.get("true_world_calib")
            if tc is not None:
                lines.append(
                    f"    true_world: E[L]={tc['mean_l_pred']:.4f} vs true={tc['mean_l_true']:.4f} "
                    f"(bias={tc['bias_l']:+.4f}+/-{tc['bias_l_se']:.4f}, RMSE={tc['rmse_l']:.4f}) | "
                    f"RMSE(M)={tc['rmse_m']:.4f} vs indep={tc['rmse_indep_m']:.4f}"
                )
    return "\n".join(lines)


def run_bank_replicas_tpu(
    *,
    bank_path: str | Path,
    actor_ckpt: str,
    infonce_ckpt: str = "",
    lpl_calib_json: str = "",
    tables_dir: str = "mahcu/assets",
    wire_version: int = 6,
    k_prop: int = 192,
    infonce_temp: float = 1.0,
    dep_gamma: str | Sequence[float] | None = None,
    proposal_mode: str = "defensive_mis",
    joint_dfa_mode: str = "scarcity_imh",
    seed1: int = 100001,
    seed2: int = 200002,
    num_threads: int = 32,
    shortlist_m: int = 4,
    margin_thr: float = 2.0,
    threat_margin_thr: float = 4.5,
    min_prior: float = 0.01,
    inject_safe_shortlist: bool = True,
    json_out: str = "",
    print_report: bool = True,
) -> dict[str, Any]:
    """Run live TPU S7 two-replica Breakthrough #18 + 4-D EP bake-off + §8.5 covariance on a bank.

    Lazy-imports `blind_fork_eval`, `_runtime`, `search_v8_tpu`, and `_mahcu_tpu_ext` so pure-CPU
    `--self-test` and `--ledger-json` invocations never import JAX or initialize TPU devices.
    Generates two conditionally independent `K_prop` posterior banks (`seed1` and `seed2`, zero
    truth insertion!) on the exact same legal roots of `bank_path`.
    """
    if int(k_prop) < 2:
        raise ValueError(f"--k-prop must be >= 2, got {k_prop}")
    if not math.isfinite(float(infonce_temp)) or float(infonce_temp) <= 0.0:
        raise ValueError(f"--infonce-temp must be finite and > 0, got {infonce_temp}")
    if int(seed1) == int(seed2):
        raise ValueError(f"--seed1 ({seed1}) and --seed2 ({seed2}) must differ")
    if int(num_threads) < 1:
        raise ValueError(f"--num-threads must be >= 1, got {num_threads}")
    dep_g = _parse_dep_gamma_arg(dep_gamma)

    repo_root = str(Path(__file__).resolve().parents[1])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    # Lazy TPU/C++ imports: keep module top-level 100% pure-CPU.
    from hydra3_v8 import _runtime as rt
    from hydra3_v8 import blind_fork_eval as bfe
    from hydra3_v8 import search_v8_tpu as sv8
    from hydra3_v8.joint_dfa_proposal import resolve_proposal_mode

    bfe.validate_blind_fork_seed(int(seed1))
    bfe.validate_blind_fork_seed(int(seed2))
    bfe._ensure_tpu_vmem_96mib()

    t0 = time.monotonic()
    prop_mode = resolve_proposal_mode(str(proposal_mode), False)
    has_dep = len(dep_g) == 6 and any(x != 0.0 for x in dep_g)

    mext = bfe._tpu_ext()
    bank = bfe._load_bank(bank_path)
    sb_all = [row.tobytes() for row in bank["state_bytes"]]

    cfg = sv8.V8SearchConfig(
        cand_ckpt=str(actor_ckpt),
        opp_ckpt="__offline__",
        tables_dir=str(tables_dir),
        wire_version=int(wire_version),
        k_worlds=min(64, max(1, int(k_prop) - 1)),
        shortlist_m=int(shortlist_m),
        margin_thr=float(margin_thr),
        threat_margin_thr=float(threat_margin_thr),
        inject_safe_shortlist=bool(inject_safe_shortlist),
        min_prior=float(min_prior),
        agari_certified=True,
        proposal_mode=prop_mode,
        lpl_calib_json=str(lpl_calib_json),
        joint_dfa_mode=str(joint_dfa_mode),
        safebayes_eta=0.0,
        infonce_ckpt=str(infonce_ckpt),
        k_prop=int(k_prop),
        infonce_temp=float(infonce_temp),
        dep_phys_gamma=dep_g,
        num_threads=int(num_threads),
    )

    mod = rt.load_tpu_search_models(
        mext=mext,
        cand_ckpt=str(actor_ckpt),
        portfolio_paths=(),
        wire_v=int(wire_version),
        k_worlds=int(cfg.k_worlds),
        shortlist_m=int(shortlist_m),
        oracle_belief=False,
        infonce_ckpt=str(infonce_ckpt),
    )
    bfe._validate_bank_wire_compat(bank, mod, label="hero")
    sp = rt.create_belief_search_pool(
        mext,
        str(tables_dir),
        batch_size=max(256, int(k_prop)),
        num_threads=int(num_threads),
        wire_version=int(wire_version),
        num_slots=1,
    )

    use_ic = mod.infonce_jit is not None and mod.infonce_params is not None
    actor_out = bfe._run_root_actor_batched(
        mod, bank, None, want_encoded=use_ic, want_b2_danger=True
    )
    if "b2_danger_probs" not in actor_out:
        raise ValueError(
            "Hero actor checkpoint did not emit calibrated b2_danger_probs; "
            "cannot evaluate Breakthrough #18 direct danger or 4-D EP."
        )

    tok = bank["tok_pub"]
    db = bank["desc_bk"]
    lc = bank["legal_counts"]
    n_bank = int(tok.shape[0])
    wtv_all = bank["w_true_valid"] if "w_true_valid" in bank else np.ones(n_bank, dtype=np.uint8)
    if "phys_true" in bank:
        phys_true_all = np.asarray(bank["phys_true"], dtype=np.uint32)
    else:
        raw_pt = mext.compute_world_physics_batch(
            sp, sb_all, bank["w_true"][:, None], wtv_all[:, None], True
        )
        phys_true_all = np.ascontiguousarray(np.asarray(raw_pt, dtype=np.uint32)[:, 0])
    is_thr_all = (
        bank["is_threat"].astype(bool)
        if "is_threat" in bank
        else rt.detect_threat_turns_np(tok, db, lc)[0]
    )

    eff_lg, _, has_ct, eff_cnt = rt.apply_root_agari_and_twin_gate_np(
        actor_out["action_logits"],
        db,
        lc,
        tok,
        agari_certified=cfg.agari_certified,
        collapse_red5_dominated=cfg.collapse_red5_dominated,
    )
    zr_all = rt.extract_zero_risk_np(tok) if cfg.inject_safe_shortlist else None
    b2d_all = actor_out["b2_danger_probs"]
    all_sl, all_cands, _, _ = rt.select_hard_turn_shortlists_np(
        eff_lg,
        db,
        lc,
        tok,
        has_ct,
        eff_cnt,
        margin_thr=0.0,
        shortlist_m=cfg.shortlist_m,
        min_prior=cfg.min_prior,
        threat_margin_thr=-1.0,
        inject_safe_shortlist=cfg.inject_safe_shortlist,
        stratify_defensive=False,
        zero_risk_3x34=zr_all,
        b2_danger_3x34=b2d_all if cfg.inject_safe_shortlist else None,
    )
    hard_sl_set = set(
        rt.select_hard_turn_shortlists_np(
            eff_lg,
            db,
            lc,
            tok,
            has_ct,
            eff_cnt,
            margin_thr=cfg.margin_thr,
            shortlist_m=cfg.shortlist_m,
            min_prior=cfg.min_prior,
            threat_margin_thr=cfg.threat_margin_thr,
            inject_safe_shortlist=cfg.inject_safe_shortlist,
            stratify_defensive=False,
            zero_risk_3x34=zr_all,
            b2_danger_3x34=b2d_all if cfg.inject_safe_shortlist else None,
        )[0]
    )

    sl_idx = np.asarray(all_sl, dtype=np.int32)
    g_tot = int(sl_idx.size)
    if g_tot == 0:
        raise RuntimeError("No legal multi-action roots found in bank for replica analysis")

    qids_sl, clustered_by = bfe._resolve_cv_group_ids(bank, sl_idx)
    if qids_sl is None:
        qids_sl = sl_idx.astype(np.int64)
    hard_mask_sl = np.asarray([int(gi) in hard_sl_set for gi in all_sl], dtype=bool)
    b2_bias = rt.resolve_b2_logit_bias(hero_meta=mod.hero_meta, infonce_meta=mod.infonce_meta)
    b2_is_nwm = rt.is_nwm_b2_meta(mod.hero_meta)
    inv_t = 1.0 / max(float(infonce_temp), 1.0e-6)
    tel_r1, tel_r2 = sv8.V8SearchTelemetry(), sv8.V8SearchTelemetry()

    def _sample_replica_chunk(
        *,
        sb_c: list[bytes],
        tok_c: np.ndarray,
        b1_c: np.ndarray | None,
        b2_c: np.ndarray | None,
        enc_c: np.ndarray | None,
        ctm: np.ndarray,
        sl_faces: np.ndarray,
        seed_c: int,
        telemetry: Any,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Sample one independent `K_prop` bank (ZERO truth insertion) with exact S7 weights."""
        sw, w_raw, wv_raw, seq_lw = rt.sample_raw_proposal_worlds(
            cfg=cfg,
            mext=mext,
            sp=sp,
            telemetry=telemetry,
            b2_logit_bias=b2_bias,
            sb_list=sb_c,
            tok_h=tok_c,
            b1_h=b1_c,
            b2_h=b2_c,
            seed_u64=seed_c,
            use_ic=use_ic,
            k_sample=int(k_prop),
            cand_tile_mask=ctm,
            shortlist_tile_faces=sl_faces,
            b2_is_nwm=b2_is_nwm,
            infonce_meta=mod.infonce_meta,
        )
        phys_raw = np.ascontiguousarray(
            mext.compute_world_physics_batch(sp, sb_c, w_raw, wv_raw, True),
            dtype=np.uint32,
        )
        if use_ic:
            assert enc_c is not None
            phys_ic = phys_raw if mod.infonce_use_physics else None
            sc_ic = rt.score_worlds_infonce_batched(
                mod.infonce_jit,
                mod.infonce_params,
                enc_c,
                w_raw,
                phys_ic,
                use_physics=mod.infonce_use_physics,
                sharding=mod.sharding,
            )
            lw_bank = np.asarray(sc_ic, dtype=np.float64) * inv_t
            if seq_lw is not None:
                lw_bank = np.where(wv_raw > 0, lw_bank + seq_lw, -np.inf)
        elif prop_mode == "defensive_mis":
            assert seq_lw is not None
            lw_bank = np.asarray(seq_lw, dtype=np.float64)
        elif prop_mode == "joint_dfa_lpl":
            lw_bank = (
                np.asarray(seq_lw, dtype=np.float64)
                if seq_lw is not None
                else np.zeros((len(sb_c), int(k_prop)), dtype=np.float64)
            )
        else:
            lw_bank = np.clip(np.asarray(sw["log_lik_delta"], dtype=np.float64), -12.0, 12.0)

        if has_dep:
            lw_bank = rt.apply_dep_phys_residual_np(
                lw_bank, wv_raw, phys_raw, tok_c, dep_g, cand_tile_mask=ctm
            )
        p_norm, has_mass, _ = rt._softmax_valid_p_norm_np(wv_raw, lw_bank, temp=1.0)
        return p_norm, w_raw, phys_raw, has_mass

    p1_parts: list[np.ndarray] = []
    p2_parts: list[np.ndarray] = []
    w1_worlds_parts: list[np.ndarray] = []
    phys1_parts: list[np.ndarray] = []
    phys2_parts: list[np.ndarray] = []
    ok1_parts: list[np.ndarray] = []
    ok2_parts: list[np.ndarray] = []

    for ch_i, off in enumerate(range(0, g_tot, _REPLICA_CHUNK)):
        end = min(g_tot, off + _REPLICA_CHUNK)
        sl = sl_idx[off:end]
        cands_c = all_cands[off:end]
        sb_c = [sb_all[int(i)] for i in sl.tolist()]
        tok_c = tok[sl]
        b1_c = actor_out["b1_probs"][sl] if "b1_probs" in actor_out else None
        b2_c = actor_out["b2_wait_probs"][sl] if "b2_wait_probs" in actor_out else None
        enc_c = np.ascontiguousarray(actor_out["encoded"][sl]) if use_ic else None
        ctm = rt.extract_top2_cand_tile_mask_np(db[sl], cands_c)
        sl_faces = rt.extract_shortlist_tile_faces_np(
            db[sl], cands_c, max_m=max(4, int(shortlist_m))
        )
        salt = (ch_i + 1) * 0x9E3779B97F4A7C15
        seed1_c = (int(seed1) ^ salt) & ((1 << 64) - 1)
        seed2_c = (int(seed2) ^ salt) & ((1 << 64) - 1)

        p1_c, w1_c, ph1_c, ok1_c = _sample_replica_chunk(
            sb_c=sb_c,
            tok_c=tok_c,
            b1_c=b1_c,
            b2_c=b2_c,
            enc_c=enc_c,
            ctm=ctm,
            sl_faces=sl_faces,
            seed_c=seed1_c,
            telemetry=tel_r1,
        )
        p2_c, _, ph2_c, ok2_c = _sample_replica_chunk(
            sb_c=sb_c,
            tok_c=tok_c,
            b1_c=b1_c,
            b2_c=b2_c,
            enc_c=enc_c,
            ctm=ctm,
            sl_faces=sl_faces,
            seed_c=seed2_c,
            telemetry=tel_r2,
        )
        p1_parts.append(p1_c)
        p2_parts.append(p2_c)
        w1_worlds_parts.append(w1_c)
        phys1_parts.append(ph1_c)
        phys2_parts.append(ph2_c)
        ok1_parts.append(ok1_c)
        ok2_parts.append(ok2_c)

    p_rep1 = np.concatenate(p1_parts, axis=0)
    p_rep2 = np.concatenate(p2_parts, axis=0)
    worlds_rep1 = np.concatenate(w1_worlds_parts, axis=0)
    phys_rep1 = np.concatenate(phys1_parts, axis=0)
    phys_rep2 = np.concatenate(phys2_parts, axis=0)
    valid_sl = (wtv_all[sl_idx] > 0) & np.concatenate(ok1_parts) & np.concatenate(ok2_parts)

    analysis = analyze_bank_replicas_np(
        p_rep1=p_rep1,
        p_rep2=p_rep2,
        worlds_rep1=worlds_rep1,
        phys_rep1=phys_rep1,
        phys_rep2=phys_rep2,
        phys_true=phys_true_all[sl_idx],
        b2_danger_probs=b2d_all[sl_idx],
        tok_pub=tok[sl_idx],
        desc_bk=db[sl_idx],
        cand_slots=all_cands,
        quad_ids=qids_sl,
        valid_roots=valid_sl,
        w_true=bank["w_true"][sl_idx] if "w_true" in bank else None,
        hard_mask=hard_mask_sl,
        is_threat=is_thr_all[sl_idx],
    )
    elapsed_s = time.monotonic() - t0
    result: dict[str, Any] = {
        "config": {
            "bank": str(bank_path),
            "actor_ckpt": str(actor_ckpt),
            "infonce_ckpt": str(infonce_ckpt),
            "lpl_calib_json": str(lpl_calib_json),
            "tables": str(tables_dir),
            "wire_version": int(wire_version),
            "proposal_mode": prop_mode,
            "joint_dfa_mode": str(joint_dfa_mode),
            "k_prop": int(k_prop),
            "infonce_temp": float(infonce_temp),
            "dep_gamma": list(dep_g),
            "seed1": int(seed1),
            "seed2": int(seed2),
            "num_threads": int(num_threads),
            "shortlist_m": int(shortlist_m),
            "margin_thr": float(margin_thr),
            "threat_margin_thr": float(threat_margin_thr),
            "min_prior": float(min_prior),
            "inject_safe_shortlist": bool(inject_safe_shortlist),
            "clustered_by": clustered_by,
            "ic_offset_mode": rt.resolve_infonce_score_offset_mode(mod.infonce_meta)
            if use_ic
            else "none",
            "b2_is_nwm": b2_is_nwm,
            "b2_logit_bias": b2_bias,
            "zero_truth_insertion": True,
        },
        "n_bank_total": n_bank,
        "n_hard_gate_roots": int(np.sum(hard_mask_sl & valid_sl)),
        "elapsed_s": elapsed_s,
        "proposal_telemetry": {
            "rep1_mis_dead_ends": int(tel_r1.mis_dead_ends),
            "rep2_mis_dead_ends": int(tel_r2.mis_dead_ends),
            "rep1_riichi_invalid": int(tel_r1.riichi_invalid_worlds),
            "rep2_riichi_invalid": int(tel_r2.riichi_invalid_worlds),
        },
        **analysis,
    }
    if print_report:
        print(format_bank_replicas_report(result), flush=True)
    if str(json_out or "").strip():
        _atomic_write_json(json_out, result)
    return result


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

    # brier_gap <= 0.0 must report WORLDS_MATCH_OR_BEAT_DIRECT (never VARIANCE_DOMINATED).
    res_beat = independent_replica_brier_decomp(
        p_true, p_true, np.clip(p_true + 0.08, 0.0, 1.0), y_ev, cluster_ids=cl_ids
    )
    if res_beat.brier_gap >= 0.0 or res_beat.verdict != "WORLDS_MATCH_OR_BEAT_DIRECT":
        raise AssertionError(
            f"Expected WORLDS_MATCH_OR_BEAT_DIRECT with negative brier_gap, "
            f"got verdict={res_beat.verdict}, gap={res_beat.brier_gap:.6f}"
        )
    _assert_lt("brier_beat_decomp_id", res_beat.decomp_identity_err)
    res_tie = independent_replica_brier_decomp(p_true, p_true, p_true, y_ev, cluster_ids=cl_ids)
    if abs(res_tie.brier_gap) > 1.0e-15 or res_tie.verdict != "WORLDS_MATCH_OR_BEAT_DIRECT":
        raise AssertionError(
            f"Expected WORLDS_MATCH_OR_BEAT_DIRECT on exact tie (brier_gap==0), "
            f"got verdict={res_tie.verdict}, gap={res_tie.brier_gap:.6f}"
        )
    _assert_lt("brier_tie_decomp_id", res_tie.decomp_identity_err)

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

    # Indefinite finite-sample G_cross: PSD projection prevents sign inversion & ridge uses true quadratic MSE reduction.
    rng_ind = np.random.default_rng(20261228)
    u_pos = rng_ind.normal(0.0, 1.0, size=256)
    u_neg = rng_ind.normal(0.0, 1.0, size=256)
    z1_ind = np.column_stack([u_pos, u_neg])
    z2_ind = np.column_stack([u_pos, -u_neg])
    r1_ind = 0.7 * u_pos + 0.4 * u_neg + rng_ind.normal(0.0, 0.1, size=256)
    r2_ind = 0.7 * u_pos - 0.4 * u_neg + rng_ind.normal(0.0, 0.1, size=256)
    for ridge_v, r_tag in ((0.0, "r0"), (0.05, "r0p05")):
        av_ind = cross_replica_action_value_decomp(z1_ind, z2_ind, r1_ind, r2_ind, ridge=ridge_v)
        if av_ind.g_cross_min_eig >= -0.2:
            raise AssertionError(
                f"Expected strictly indefinite G_cross, got min_eig={av_ind.g_cross_min_eig:.4f}"
            )
        _assert_lt(f"av_indef_risk_id_{r_tag}", av_ind.risk_identity_err)
        if av_ind.beta_inf_star[0] * av_ind.c_cross[0] < -1.0e-12:
            raise AssertionError("Sign inversion along positive eigendirection of G_cross")
        if av_ind.beta_inf_star[1] * av_ind.c_cross[1] < -1.0e-12:
            raise AssertionError(
                "Sign inversion along projected negative eigendirection of G_cross"
            )
        g_cross_psd_chk = _project_symmetric_psd(av_ind.G_cross)
        expected_quad_inf = max(
            0.0,
            float(
                2.0 * np.dot(av_ind.c_cross, av_ind.beta_inf_star)
                - av_ind.beta_inf_star @ g_cross_psd_chk @ av_ind.beta_inf_star
            ),
        )
        _assert_lt(
            f"av_indef_quad_inf_{r_tag}",
            abs(av_ind.risk_improvement_by_n[math.inf] - expected_quad_inf),
        )
        if ridge_v > 0.0:
            naive_dot = float(np.dot(av_ind.c_cross, av_ind.beta_inf_star))
            if av_ind.risk_improvement_by_n[math.inf] <= naive_dot:
                raise AssertionError(
                    f"Expected true quadratic MSE reduction ({av_ind.risk_improvement_by_n[math.inf]:.6f}) "
                    f"> naive c^T beta ({naive_dot:.6f}) when ridge > 0"
                )
        for nv in DEFAULT_REPLICA_N_VALUES:
            rv = av_ind.risk_improvement_by_n[nv]
            if rv < 0.0:
                raise AssertionError(f"Negative risk_improvement_by_n[{nv}]={rv}")
            tag = "inf" if math.isinf(float(nv)) else str(int(nv))
            _assert_lt(
                f"av_indef_risk_n{tag}_{r_tag}",
                abs(rv - av_ind.risk_improvement_n(nv)),
            )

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

    # 6. Mocked-bank replica summary + 4-D EP bake-off + §8.5 survival wall-usefulness covariance.
    g_mk, k_mk = 48, 64
    qids_mk = np.repeat(np.arange(12, dtype=np.int64), 4)
    hard_mk = np.arange(g_mk) < 36
    threat_mk = (np.arange(g_mk) % 2) == 0
    valid_mk = np.ones(g_mk, dtype=bool)
    valid_mk[-1] = False

    # Construct BF16 uint16 tok_pub with held tiles (col 0) and effective tiles (col 17).
    tok_f32 = np.zeros((g_mk, 39, 24), dtype=np.float32)
    desc_mk = np.full((g_mk, 8, 6), -1, dtype=np.int32)
    cands_mk: list[np.ndarray] = []
    for g in range(g_mk):
        # 14-tile hand spanning faces 1..5 (manzu), 11..14 (pinzu), 21..24 (souzu), plus 27.
        held_faces = [1, 2, 3, 4, 4, 5, 11, 12, 13, 14, 21, 22, 23, 27]
        for hf in held_faces:
            tok_f32[g, hf, _TOK_TILE_COL_HAND_CNT] += 1.0
        for ef in (0, 3, 6, 10, 15, 20, 24):
            tok_f32[g, ef, _TOK_TILE_COL_IS_EFFECTIVE] = 1.0
        # Shortlist: 3-4 discard slots; root 0 tests duplicate red-5/black-5 face + non-discard Chi.
        if g == 0:
            slot_spec = [(1, 4), (2, 4), (1, 13), (4, 10)]  # dup face 4 + Chi(kind=4)
        else:
            slot_spec = [(1, 4), (1, 13), (1, 22), (3, 27)]
        for s_i, (kd, fc) in enumerate(slot_spec):
            desc_mk[g, s_i, _DESC_COL_KIND] = kd
            desc_mk[g, s_i, _DESC_COL_PRIMARY_FACE] = fc
        cands_mk.append(np.arange(len(slot_spec), dtype=np.int32))
    tok_u16_mk = (np.ascontiguousarray(tok_f32, dtype=np.float32).view(np.uint32) >> 16).astype(
        np.uint16
    )

    p1_mk = rng.dirichlet(np.full(k_mk, 3.0), size=g_mk)
    p2_mk = rng.dirichlet(np.full(k_mk, 3.0), size=g_mk)
    phys1_mk = np.zeros((g_mk, k_mk, 3, 4), dtype=np.uint32)
    phys2_mk = np.zeros((g_mk, k_mk, 3, 4), dtype=np.uint32)
    physt_mk = np.zeros((g_mk, 3, 4), dtype=np.uint32)
    worlds1_mk = np.zeros((g_mk, k_mk, 4, 37), dtype=np.uint8)
    wtrue_mk = np.zeros((g_mk, 4, 37), dtype=np.uint8)
    b2d_mk = np.full((g_mk, 3, 34), 0.015, dtype=np.float64)

    # Plant negative Ron-vs-useful-wall coupling so Cov(R_a, L_a | I) is strictly non-trivial.
    target_faces_mk = (4, 13, 22, 27)
    for g in range(g_mk):
        # Baseline residual wall copies across all 34 faces.
        worlds1_mk[g, :, 3, :34] = 2
        wtrue_mk[g, 3, :34] = 2
        for f_idx, f in enumerate(target_faces_mk):
            p_lat = 0.06 + 0.08 * f_idx if threat_mk[g] else 0.02 + 0.02 * f_idx
            d_o = 1.0 - (1.0 - min(0.85, p_lat * 1.15)) ** (1.0 / 3.0)
            b2d_mk[g, :, f] = d_o
            r1_hit = rng.uniform(size=k_mk) < p_lat
            r2_hit = rng.uniform(size=k_mk) < p_lat
            rt_hit = bool(rng.uniform() < p_lat)
            bit32 = np.uint32(1) << np.uint32(f)
            phys1_mk[g, r1_hit, 0, 1] |= bit32
            phys2_mk[g, r2_hit, 0, 1] |= bit32
            if rt_hit:
                physt_mk[g, 0, 1] |= bit32
            # In worlds where opponent Rons on face f, opponents hold hero's effective tiles (0, 3, 6).
            if f == 4:
                worlds1_mk[g, r1_hit, 3, 0] = 0
                worlds1_mk[g, r1_hit, 3, 3] = 0
                worlds1_mk[g, r1_hit, 3, 6] = 0
                worlds1_mk[g, ~r1_hit, 3, 0] = 3
                worlds1_mk[g, ~r1_hit, 3, 3] = 3
                worlds1_mk[g, ~r1_hit, 3, 6] = 3
                if rt_hit:
                    wtrue_mk[g, 3, 0] = 0
                    wtrue_mk[g, 3, 3] = 0
                    wtrue_mk[g, 3, 6] = 0

    mk_res = analyze_bank_replicas_np(
        p_rep1=p1_mk,
        p_rep2=p2_mk,
        worlds_rep1=worlds1_mk,
        phys_rep1=phys1_mk,
        phys_rep2=phys2_mk,
        phys_true=physt_mk,
        b2_danger_probs=b2d_mk,
        tok_pub=tok_u16_mk,
        desc_bk=desc_mk,
        cand_slots=cands_mk,
        quad_ids=qids_mk,
        valid_roots=valid_mk,
        w_true=wtrue_mk,
        hard_mask=hard_mk,
        is_threat=threat_mk,
    )
    if mk_res["n_roots_valid"] != g_mk - 1 or mk_res["n_roots_skipped_invalid"] != 1:
        raise AssertionError(f"Unexpected valid/skipped root counts: {mk_res}")
    rb_all = mk_res["replica_brier_decomp"]["all_roots"]
    rb_hard = mk_res["replica_brier_decomp"]["hard_gate"]
    _assert_lt("mock_bank_brier_decomp_id", rb_all["decomp_identity_err"])
    _assert_lt("mock_bank_brier_alpha_id", rb_all["alpha_identity_err"])
    _assert_lt("mock_bank_hard_decomp_id", rb_hard["decomp_identity_err"])

    ep_all = mk_res["ep_bakeoff"]["all_roots"]
    if len(ep_all["configs"]) != len(DEFAULT_EP_TAUS) * len(DEFAULT_EP_ETAS):
        raise AssertionError(f"Expected 8 EP configs, got {len(ep_all['configs'])}")
    max_ep_dgap = 0.0
    max_ep_kl_excess = 0.0
    for c_ep in ep_all["configs"]:
        if not c_ep["all_converged"]:
            raise AssertionError(f"EP bake-off config failed to converge: {c_ep}")
        if not (math.isfinite(c_ep["ess_ratio_vs_prior"]) and c_ep["ess_ratio_vs_prior"] > 0.0):
            raise AssertionError(f"Invalid EP ess_ratio_vs_prior: {c_ep}")
        max_ep_dgap = max(max_ep_dgap, float(c_ep["max_duality_gap"]))
        max_ep_kl_excess = max(
            max_ep_kl_excess, max(0.0, float(c_ep["kl_div_max"] - c_ep["eta_ess"]))
        )
    _assert_lt("mock_bank_ep_duality_gap", max_ep_dgap)
    _assert_lt("mock_bank_ep_kl_cap", max_ep_kl_excess)

    s85_all = mk_res["survival_wall_usefulness_cov"]["all_roots"]
    _assert_lt("mock_bank_s85_identity", s85_all["identity_max_err"])
    _assert_lt("mock_bank_s85_cond_gap_id", s85_all["cond_gap_identity_max_err"])
    if s85_all["cov_mean"] >= 0.0 or s85_all["verdict"] != "NON_TRIVIAL":
        raise AssertionError(
            f"Expected negative NON_TRIVIAL §8.5 survival covariance on mocked bank, got {s85_all}"
        )

    parsed_cli = build_arg_parser().parse_args(
        [
            "--run-bank-replicas",
            "--bank",
            "bank_mortal_2k_w6.npz",
            "--actor-ckpt",
            "actor.safetensors",
            "--infonce-ckpt",
            "infonce.safetensors",
            "--lpl-calib-json",
            "lpl.json",
            "--tables",
            "mahcu/assets",
            "--wire-version",
            "6",
            "--k-prop",
            "192",
            "--infonce-temp",
            "1.086582",
            "--dep-gamma=-0.153558,-0.063703,-0.141493,-0.076794,-0.098819,-0.385018",
            "--proposal-mode",
            "defensive_mis",
            "--seed1",
            "100001",
            "--seed2",
            "200002",
            "--num-threads",
            "32",
            "--json-out",
            "out.json",
        ]
    )
    dep_parsed = _parse_dep_gamma_arg(parsed_cli.dep_gamma)
    dep_expected = (-0.153558, -0.063703, -0.141493, -0.076794, -0.098819, -0.385018)
    _assert_lt(
        "mock_bank_cli_dep_gamma",
        max(abs(a - b) for a, b in zip(dep_parsed, dep_expected)),
    )
    rep_txt = format_bank_replicas_report(mk_res)
    if "[s7-replicas]" not in rep_txt or "Wave-91C Primitive #3" not in rep_txt:
        raise AssertionError("format_bank_replicas_report missing expected sections")
    json.dumps(_to_json_value(mk_res), allow_nan=False)

    # Empty n_pairs == 0 slice formatting must never raise KeyError on missing cov_mean.
    empty_res = analyze_bank_replicas_np(
        p_rep1=p1_mk[:2],
        p_rep2=p2_mk[:2],
        worlds_rep1=worlds1_mk[:2],
        phys_rep1=phys1_mk[:2],
        phys_rep2=phys2_mk[:2],
        phys_true=physt_mk[:2],
        b2_danger_probs=b2d_mk[:2],
        tok_pub=tok_u16_mk[:2],
        desc_bk=desc_mk[:2],
        cand_slots=cands_mk[:2],
        quad_ids=qids_mk[:2],
        valid_roots=np.zeros(2, dtype=bool),
    )
    if empty_res["survival_wall_usefulness_cov"]["all_roots"]["n_pairs"] != 0:
        raise AssertionError("Expected n_pairs == 0 on all-invalid bank slice")
    empty_rep_txt = format_bank_replicas_report(empty_res)
    if "NO_DATA" not in empty_rep_txt:
        raise AssertionError(
            f"Expected NO_DATA line in empty format_bank_replicas_report, got:\n{empty_rep_txt}"
        )

    max_err = max(checks.values()) if checks else 0.0
    return {
        "passed": True,
        "n_checks": len(checks),
        "tol": tol,
        "max_err": max_err,
        "ep_4d_py_us_per_root": round(ep_us_per_root, 2),
        "checks": checks,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser for `--self-test`, `--ledger-json`, and `--run-bank-replicas`."""
    ap = argparse.ArgumentParser(
        description="Report #7 & Wave-91C offline/live-TPU replica, DR, EP, and Avoid4 diagnostics"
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
    ap.add_argument(
        "--run-bank-replicas",
        action="store_true",
        help="Run live TPU two-replica Breakthrough #18 + 4-D EP bake-off + §8.5 covariance on --bank",
    )
    ap.add_argument(
        "--bank",
        type=str,
        default="",
        help="Path to saved Blind-Fork bank `.npz` (e.g. bank_mortal_2k_w6.npz)",
    )
    ap.add_argument(
        "--actor-ckpt",
        type=str,
        default="",
        help="Hero actor checkpoint `.safetensors` emitting calibrated b1/b2/b2_danger",
    )
    ap.add_argument(
        "--infonce-ckpt",
        type=str,
        default="",
        help="Optional InfoNCE rescorer checkpoint `.safetensors`",
    )
    ap.add_argument(
        "--lpl-calib-json",
        type=str,
        default="",
        help="Optional LPL calibration JSON for defensive_mis / joint_dfa_lpl proposals",
    )
    ap.add_argument(
        "--tables",
        type=str,
        default="mahcu/assets",
        help="Path to MahCu lookup tables directory (default: mahcu/assets)",
    )
    ap.add_argument(
        "--wire-version",
        type=int,
        default=6,
        choices=(6, 7, 8),
        help="Public wire version matching --bank and --actor-ckpt (default: 6)",
    )
    ap.add_argument(
        "--k-prop",
        type=int,
        default=192,
        help="Number of proposal worlds per independent replica (default: 192)",
    )
    ap.add_argument(
        "--infonce-temp",
        type=float,
        default=1.0,
        help="InfoNCE rescoring temperature T = 1/alpha (default: 1.0)",
    )
    ap.add_argument(
        "--dep-gamma",
        type=str,
        default="",
        help="Optional 6 comma-separated dep_phys floats (supports --dep-gamma=-0.15,...)",
    )
    ap.add_argument(
        "--proposal-mode",
        type=str,
        default="defensive_mis",
        help="Proposal sampler mode (default: defensive_mis)",
    )
    ap.add_argument(
        "--joint-dfa-mode",
        type=str,
        default="scarcity_imh",
        help="Joint DFA sub-mode when --proposal-mode=joint_dfa_lpl (default: scarcity_imh)",
    )
    ap.add_argument(
        "--seed1",
        type=int,
        default=100001,
        help="RNG seed for independent posterior Replica 1 (default: 100001)",
    )
    ap.add_argument(
        "--seed2",
        type=int,
        default=200002,
        help="RNG seed for independent posterior Replica 2 (default: 200002)",
    )
    ap.add_argument(
        "--num-threads",
        type=int,
        default=32,
        help="C++ BeliefSearchPool worker thread count (default: 32)",
    )
    ap.add_argument(
        "--shortlist-m",
        type=int,
        default=4,
        help="Maximum shortlist actions per root (default: 4)",
    )
    ap.add_argument(
        "--margin-thr",
        type=float,
        default=2.0,
        help="Hard-gate logit margin threshold for hard_gate slice (default: 2.0)",
    )
    ap.add_argument(
        "--threat-margin-thr",
        type=float,
        default=4.5,
        help="Threat-turn logit margin threshold for hard_gate slice (default: 4.5)",
    )
    ap.add_argument(
        "--min-prior",
        type=float,
        default=0.01,
        help="Minimum shortlist prior probability (default: 0.01)",
    )
    ap.add_argument(
        "--inject-safe-shortlist",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include S7 safe-discard shortlist injection on threat roots (default: True)",
    )
    ap.add_argument(
        "--json-out",
        type=str,
        default="",
        help="Optional output path to write full machine-readable JSON report atomically",
    )
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for `--self-test`, `--ledger-json`, and `--run-bank-replicas`."""
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if not args.self_test and args.ledger_json is None and not args.run_bank_replicas:
        ap.error("Specify at least one of --self-test, --ledger-json, or --run-bank-replicas")
    if args.run_bank_replicas:
        if not str(args.bank or "").strip():
            ap.error("--run-bank-replicas requires --bank")
        if not str(args.actor_ckpt or "").strip():
            ap.error("--run-bank-replicas requires --actor-ckpt")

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

    if args.run_bank_replicas:
        rep = run_bank_replicas_tpu(
            bank_path=args.bank,
            actor_ckpt=args.actor_ckpt,
            infonce_ckpt=args.infonce_ckpt,
            lpl_calib_json=args.lpl_calib_json,
            tables_dir=args.tables,
            wire_version=args.wire_version,
            k_prop=args.k_prop,
            infonce_temp=args.infonce_temp,
            dep_gamma=args.dep_gamma,
            proposal_mode=args.proposal_mode,
            joint_dfa_mode=args.joint_dfa_mode,
            seed1=args.seed1,
            seed2=args.seed2,
            num_threads=args.num_threads,
            shortlist_m=args.shortlist_m,
            margin_thr=args.margin_thr,
            threat_margin_thr=args.threat_margin_thr,
            min_prior=args.min_prior,
            inject_safe_shortlist=args.inject_safe_shortlist,
            json_out=args.json_out,
            print_report=not args.json,
        )
        out_payload["bank_replicas"] = rep
    elif str(args.json_out or "").strip():
        _atomic_write_json(args.json_out, out_payload)

    if args.json:
        print(json.dumps(_to_json_value(out_payload), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
