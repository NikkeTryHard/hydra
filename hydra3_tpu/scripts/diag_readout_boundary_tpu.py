"""Standalone Report #7 Readout Boundary, Cover Null & Mistake-Floor Diagnostic.

Implements Report #7 Breakthroughs #16, #20, and #21 (Theorems #145-#148) in pure NumPy/SciPy:
1. Reachable-margin filter (`filter_reachable_margins`, §6.1 / Theorem #145): exact condition
   `m_i <= r * ||x_i||_2 + b_i` under perturbation radius `||d||_2 <= r` and BF16 slack `|e_i| <= b_i`.
2. Mean-consistent Bregman decision-boundary readout fitter (`fit_bregman_boundary_readout`,
   §6.2-§6.3 / Theorems #146-#147): both pairwise `L_eps(Y, s)` and full candidate-set
   Log-Sum-Exp `D_{Phi_eps}` via L-BFGS-B with exact analytical gradients, L2 ordinary-play
   trust-region regularization, and exact Euclidean ball constraint `||d||_2 <= r`.
3. Cover's theorem exact baseline + stratified empirical permutation null
   (`gordan_cover_and_perm_null`, §9 / Breakthrough #20) through HiGHS Gordan LP.
4. Radius-constrained Gordan max-margin `gamma(r)` and certified utility-weighted unavoidable
   mistake floor (`solve_radius_gordan_and_mistake_floor`, §10 / Breakthrough #21 / Theorem #148),
   solved via exact primal-dual interior-point 1-cone SOCP with certified `< 1e-6` duality gap.
5. Heteroscedastic Uncertainty-Normalized Anchored KL-DRO Readout Fitter
   (`un_adpo_dr_dpo_loss_and_grad`, `fit_un_adpo_dr_dpo_readout`, Wave-96C Track 1 / Lean
   Theorems #156-#157): variance-floored SNR Bayesian targets (`UNM-DPO` + `TPO` floor),
   anchored logit scaling (`ADPO`), KL-DRO log-sum-exp outlier downweighting (`Dr.DPO`), and
   `DDR` L2 anchor regularization with optional Euclidean ball constraint `||d||_2 <= r_max`.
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
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import linprog, minimize
from scipy.special import erfc, expit, gammaln, logsumexp

_LN10: float = math.log(10.0)
_INV_SQRT2: float = 1.0 / math.sqrt(2.0)


@dataclass(frozen=True)
class ReachableMarginResult:
    """Exact reachable-margin audit under `||d||_2 <= r` and quantization slack `|e_i| <= b_i`."""

    margins: np.ndarray
    x_norms: np.ndarray
    max_shift: np.ndarray
    reachable_mask: np.ndarray
    reachable_indices: np.ndarray
    n_total: int
    n_reachable: int
    reachable_fraction: float
    mean_margin_all: float
    mean_margin_reachable: float
    mean_margin_unreachable: float
    median_margin_all: float
    radius: float
    b_quant_max: float

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "n_total": self.n_total,
            "n_reachable": self.n_reachable,
            "reachable_fraction": self.reachable_fraction,
            "mean_margin_all": self.mean_margin_all,
            "mean_margin_reachable": self.mean_margin_reachable,
            "mean_margin_unreachable": self.mean_margin_unreachable,
            "median_margin_all": self.median_margin_all,
            "radius": self.radius,
            "b_quant_max": self.b_quant_max,
        }


@dataclass(frozen=True)
class BregmanBoundaryResult:
    """Fitted bounded readout update `w0 + d` (`||d||_2 <= r`) under Bregman boundary loss."""

    mode: str
    d: np.ndarray
    d_perp: np.ndarray
    w_updated: np.ndarray
    alpha: float
    eps: float
    radius: float
    d_norm: float
    cos_with_w0: float
    loss_initial: float
    loss_final: float
    reg_loss_final: float
    grad_norm_inf: float
    kkt_proj_grad_norm_inf: float
    constraint_violation: float
    nit: int
    converged: bool
    n_samples: int

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "alpha": self.alpha,
            "eps": self.eps,
            "radius": self.radius,
            "d_norm": self.d_norm,
            "cos_with_w0": self.cos_with_w0,
            "loss_initial": self.loss_initial,
            "loss_final": self.loss_final,
            "reg_loss_final": self.reg_loss_final,
            "grad_norm_inf": self.grad_norm_inf,
            "kkt_proj_grad_norm_inf": self.kkt_proj_grad_norm_inf,
            "constraint_violation": self.constraint_violation,
            "nit": self.nit,
            "converged": self.converged,
            "n_samples": self.n_samples,
        }


@dataclass(frozen=True)
class UnAdpoDrDpoResult:
    """Fitted heteroscedastic UN-ADPO + Dr.DPO + DDR readout update `w = w0 + delta_w`."""

    d: np.ndarray
    delta_w: np.ndarray
    direction: np.ndarray
    d_perp: np.ndarray
    w_updated: np.ndarray
    omega: np.ndarray
    d_norm: float
    delta_w_norm: float
    cos_with_w0: float
    alpha: float
    tau: float
    sigma_0: float
    beta_dro: float
    l2_anchor: float
    r_max: float | None
    use_soft_target: bool
    loss_init: float
    loss_final: float
    reg_loss_final: float
    grad_norm_inf: float
    kkt_proj_grad_norm_inf: float
    constraint_violation: float
    outlier_weight_ratio: float
    omega_min_max_ratio: float
    n_discordant: int
    eff_sample_size: float
    eff_sample_fraction: float
    nit: int
    converged: bool
    n_samples: int

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "d_norm": self.d_norm,
            "delta_w_norm": self.delta_w_norm,
            "cos_with_w0": self.cos_with_w0,
            "alpha": self.alpha,
            "tau": self.tau,
            "sigma_0": self.sigma_0,
            "beta_dro": self.beta_dro,
            "l2_anchor": self.l2_anchor,
            "r_max": self.r_max,
            "use_soft_target": self.use_soft_target,
            "loss_init": self.loss_init,
            "loss_final": self.loss_final,
            "reg_loss_final": self.reg_loss_final,
            "grad_norm_inf": self.grad_norm_inf,
            "kkt_proj_grad_norm_inf": self.kkt_proj_grad_norm_inf,
            "constraint_violation": self.constraint_violation,
            "outlier_weight_ratio": self.outlier_weight_ratio,
            "omega_min_max_ratio": self.omega_min_max_ratio,
            "n_discordant": self.n_discordant,
            "eff_sample_size": self.eff_sample_size,
            "eff_sample_fraction": self.eff_sample_fraction,
            "nit": self.nit,
            "converged": self.converged,
            "n_samples": self.n_samples,
        }


@dataclass(frozen=True)
class CoverBaseline:
    """Exact Cover (1965) homogeneous linear separability probability for `(N, d)`."""

    n_samples: int
    dim: int
    p_sep: float
    log_p_sep: float
    log10_p_sep: float
    log_one_minus_p_sep: float
    log10_one_minus_p_sep: float

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "n_samples": self.n_samples,
            "dim": self.dim,
            "p_sep": self.p_sep,
            "log_p_sep": self.log_p_sep,
            "log10_p_sep": self.log10_p_sep,
            "log_one_minus_p_sep": self.log_one_minus_p_sep,
            "log10_one_minus_p_sep": self.log10_one_minus_p_sep,
        }


@dataclass(frozen=True)
class GordanPermNullResult:
    """Cover theoretical baseline + stratified permutation null via HiGHS Gordan LP."""

    cover: CoverBaseline
    observed_feasible: bool
    observed_max_margin: float
    n_samples: int
    dim: int
    n_reversals: int
    n_preservations: int
    n_strata: int
    stratum_counts: dict[int, tuple[int, int]]
    n_perm: int
    null_feasible_rate: float
    null_margins: np.ndarray
    null_margin_mean: float
    null_margin_std: float
    null_margin_median: float
    null_margin_q95: float
    null_margin_max: float
    empirical_p_value_margin: float
    margin_z_score: float | None
    null_degenerate: bool = False

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "cover": self.cover.to_summary_dict(),
            "observed_feasible": self.observed_feasible,
            "observed_max_margin": self.observed_max_margin,
            "n_samples": self.n_samples,
            "dim": self.dim,
            "n_reversals": self.n_reversals,
            "n_preservations": self.n_preservations,
            "n_strata": self.n_strata,
            "stratum_counts": {str(k): [v[0], v[1]] for k, v in self.stratum_counts.items()},
            "n_perm": self.n_perm,
            "null_feasible_rate": self.null_feasible_rate,
            "null_margin_mean": self.null_margin_mean,
            "null_margin_std": self.null_margin_std,
            "null_margin_median": self.null_margin_median,
            "null_margin_q95": self.null_margin_q95,
            "null_margin_max": self.null_margin_max,
            "empirical_p_value_margin": self.empirical_p_value_margin,
            "margin_z_score": self.margin_z_score,
            "null_degenerate": self.null_degenerate,
        }


@dataclass(frozen=True)
class RadiusGordanFloorResult:
    """Radius-constrained Gordan max-margin `gamma(r)` + certified unavoidable mistake floor."""

    radius: float
    gamma_r: float
    gamma_primal: float
    gamma_dual: float
    gamma_duality_gap: float
    gamma_feasible: bool
    d_max_margin: np.ndarray
    lam_max_margin: np.ndarray
    certified_mistake_floor: float
    primal_hinge_upper: float
    floor_duality_gap: float
    d_hinge_min: np.ndarray
    lam_mistake_floor: np.ndarray
    m_bounds: np.ndarray
    total_utility_weight: float
    floor_fraction_of_weight: float
    incumbent_weighted_mistakes: float

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "radius": self.radius,
            "gamma_r": self.gamma_r,
            "gamma_primal": self.gamma_primal,
            "gamma_dual": self.gamma_dual,
            "gamma_duality_gap": self.gamma_duality_gap,
            "gamma_feasible": self.gamma_feasible,
            "certified_mistake_floor": self.certified_mistake_floor,
            "primal_hinge_upper": self.primal_hinge_upper,
            "floor_duality_gap": self.floor_duality_gap,
            "total_utility_weight": self.total_utility_weight,
            "floor_fraction_of_weight": self.floor_fraction_of_weight,
            "incumbent_weighted_mistakes": self.incumbent_weighted_mistakes,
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
    """Recursively convert numpy types and non-finite floats into strict RFC-8259 JSON values."""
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
        if math.isnan(f):
            return None
        if math.isinf(f):
            return 1.0e300 if f > 0.0 else -1.0e300
        return f
    return obj


def _as_nonneg_vector(val: float | np.ndarray, n: int, name: str) -> np.ndarray:
    arr = np.asarray(val, dtype=np.float64)
    if arr.ndim == 0:
        out = np.full((n,), float(arr), dtype=np.float64)
    elif arr.ndim == 1 and arr.shape[0] == n:
        out = arr.copy()
    else:
        raise ValueError(f"{name} must be scalar or shape ({n},), got {arr.shape}")
    if not np.all(np.isfinite(out)) or np.any(out < 0.0):
        raise ValueError(f"{name} must be finite and >= 0")
    return out


def _solve_spd_system(mat: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve symmetric positive-definite linear system with minimal diagonal jitter fallback."""
    try:
        fac = cho_factor(mat, lower=True, check_finite=False)
        return np.asarray(cho_solve(fac, rhs, check_finite=False), dtype=np.float64)
    except np.linalg.LinAlgError:
        diag_scale = max(float(np.mean(np.diag(mat))), 1.0)
        for exp in (-12, -10, -8, -6):
            jitter = (10.0**exp) * diag_scale
            try:
                m_reg = mat.copy()
                m_reg[np.diag_indices_from(m_reg)] += jitter
                fac = cho_factor(m_reg, lower=True, check_finite=False)
                return np.asarray(cho_solve(fac, rhs, check_finite=False), dtype=np.float64)
            except np.linalg.LinAlgError:
                continue
        sol, _, _, _ = np.linalg.lstsq(mat, rhs, rcond=None)
        return np.asarray(sol, dtype=np.float64)


def _max_step_to_unit_ball(d: np.ndarray, dd: np.ndarray) -> float:
    """Largest positive step `a` such that `||d + a * dd||_2 <= 1`, assuming `||d||_2 < 1`."""
    a_coef = float(np.dot(dd, dd))
    if a_coef <= 1.0e-30:
        return float("inf")
    b_coef = float(np.dot(d, dd))
    c_coef = float(np.dot(d, d)) - 1.0
    disc = max(b_coef * b_coef - a_coef * c_coef, 0.0)
    return float((-b_coef + math.sqrt(disc)) / a_coef)


def filter_reachable_margins(
    x: np.ndarray,
    w0: np.ndarray,
    r: float,
    *,
    b_quant: float | np.ndarray = 0.0,
) -> ReachableMarginResult:
    """Filter comparisons reachable under `||d||_2 <= r` and quantization slack `|e_i| <= b_i`.

    Theorem #145 (§6.1): With incumbent margin `m_i = -w0^T x_i`, perturbed margin satisfies
    `(w0 + d)^T x_i + e_i <= -m_i + r ||x_i||_2 + b_i`. Hence `m_i > r ||x_i||_2 + b_i` implies
    no admissible perturbation can reverse comparison `i`.
    """
    x_f64 = np.asarray(x, dtype=np.float64)
    w0_f64 = np.asarray(w0, dtype=np.float64).reshape(-1)
    if x_f64.ndim != 2 or x_f64.shape[1] != w0_f64.shape[0]:
        raise ValueError(f"Expected X [N, d] matching w0 [{w0_f64.shape[0]}], got {x_f64.shape}")
    if not np.all(np.isfinite(x_f64)) or not np.all(np.isfinite(w0_f64)):
        raise ValueError("X and w0 must be finite")
    r_val = float(r)
    if not math.isfinite(r_val) or r_val < 0.0:
        raise ValueError(f"Perturbation radius r must be finite and >= 0, got {r}")

    n = int(x_f64.shape[0])
    b_arr = _as_nonneg_vector(b_quant, n, "b_quant")
    margins = -(x_f64 @ w0_f64)
    x_norms = np.linalg.norm(x_f64, axis=1)
    max_shift = r_val * x_norms + b_arr
    reachable_mask = margins <= max_shift
    reachable_idx = np.flatnonzero(reachable_mask).astype(np.int64)
    n_reach = int(reachable_idx.size)

    mean_all = float(np.mean(margins)) if n > 0 else 0.0
    median_all = float(np.median(margins)) if n > 0 else 0.0
    mean_reach = float(np.mean(margins[reachable_mask])) if n_reach > 0 else 0.0
    unreach_mask = ~reachable_mask
    mean_unreach = float(np.mean(margins[unreach_mask])) if int(np.sum(unreach_mask)) > 0 else 0.0
    b_max = float(np.max(b_arr)) if n > 0 else 0.0

    return ReachableMarginResult(
        margins=margins,
        x_norms=x_norms,
        max_shift=max_shift,
        reachable_mask=reachable_mask,
        reachable_indices=reachable_idx,
        n_total=n,
        n_reachable=n_reach,
        reachable_fraction=(float(n_reach) / float(n)) if n > 0 else 0.0,
        mean_margin_all=mean_all,
        mean_margin_reachable=mean_reach,
        mean_margin_unreachable=mean_unreach,
        median_margin_all=median_all,
        radius=r_val,
        b_quant_max=b_max,
    )


def bregman_pairwise_loss_and_grad(
    y: np.ndarray,
    s: np.ndarray,
    eps: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact pairwise Bregman loss `L_eps(Y, s)` and `dL_eps / ds` (§6.2 / Theorem #146).

    For `phi_eps(u) = sqrt(u^2 + eps^2)`,
      `L_eps(Y, s) = phi_eps(Y) - phi_eps(s) - phi_eps'(s) * (Y - s)`,
      `dL_eps / ds = eps^2 * (s - Y) / (s^2 + eps^2)^(3/2)`.
    Uses an exact cancellation-free branch when `s * Y + eps^2 >= 0`.
    """
    eps_val = float(eps)
    if not math.isfinite(eps_val) or eps_val <= 0.0:
        raise ValueError(f"eps must be finite and > 0, got {eps}")
    y_f64 = np.asarray(y, dtype=np.float64)
    s_f64 = np.asarray(s, dtype=np.float64)
    eps2 = eps_val * eps_val
    ry = np.hypot(y_f64, eps_val)
    rs = np.hypot(s_f64, eps_val)
    sy_e2 = s_f64 * y_f64 + eps2
    denom_pos = rs * (ry * rs + np.maximum(sy_e2, 0.0))
    diff = s_f64 - y_f64
    loss = np.where(
        sy_e2 >= 0.0,
        (eps2 * diff * diff) / np.maximum(denom_pos, 1.0e-300),
        ry - sy_e2 / rs,
    )
    grad_s = (eps2 * diff) / (rs * rs * rs)
    return loss, grad_s


def bregman_lse_loss_and_grad(
    y: np.ndarray,
    s: np.ndarray,
    legal_mask: np.ndarray | None,
    eps: float,
    *,
    orientation: Literal["mean_consistent", "forward_kl"] = "mean_consistent",
) -> tuple[np.ndarray, np.ndarray]:
    """Candidate-set Log-Sum-Exp Bregman loss and exact gradient wrt `s` (§6.3 / Theorem #147).

    With `Phi_eps(q) = eps * log sum_{a in A} exp(q_a / eps)`:
    - `orientation="mean_consistent"`: `D_{Phi_eps}(Y, s) = eps * KL(softmax(s/eps) || softmax(Y/eps))`,
      whose gradient `dD / ds = (p_s / eps) * ((s - Y) - <p_s, s - Y>)` is affine in noisy `Y`
      and achieves exact greedy decision regret `max_a mu_a - mu_{argmax s_a}` as `eps -> 0+`.
    - `orientation="forward_kl"`: `D_{Phi_eps}(s, mu) = eps * KL(softmax(mu/eps) || softmax(s/eps))`,
      strictly convex in `s` (up to shift) with exact gradient `softmax(s/eps) - softmax(mu/eps)`.
    """
    eps_val = float(eps)
    if not math.isfinite(eps_val) or eps_val <= 0.0:
        raise ValueError(f"eps must be finite and > 0, got {eps}")
    y_f64 = np.asarray(y, dtype=np.float64)
    s_f64 = np.asarray(s, dtype=np.float64)
    if y_f64.ndim != 2 or s_f64.shape != y_f64.shape:
        raise ValueError(
            f"Expected 2D matching shapes for y and s, got {y_f64.shape}, {s_f64.shape}"
        )
    if legal_mask is None:
        mask = np.ones(y_f64.shape, dtype=np.bool_)
    else:
        mask = np.asarray(legal_mask, dtype=np.bool_)
        if mask.shape != y_f64.shape:
            raise ValueError(f"legal_mask shape {mask.shape} != {y_f64.shape}")
    if np.any(np.sum(mask, axis=1) < 1):
        raise ValueError("Every row in LSE Bregman loss must have at least one legal action")

    s_scaled = np.where(mask, s_f64 / eps_val, -np.inf)
    y_scaled = np.where(mask, y_f64 / eps_val, -np.inf)
    lse_s = np.asarray(logsumexp(s_scaled, axis=1, keepdims=True), dtype=np.float64)
    lse_y = np.asarray(logsumexp(y_scaled, axis=1, keepdims=True), dtype=np.float64)
    log_ps = np.where(mask, s_scaled - lse_s, 0.0)
    log_py = np.where(mask, y_scaled - lse_y, 0.0)
    ps = np.where(mask, np.exp(log_ps), 0.0)

    if orientation == "mean_consistent":
        loss = eps_val * np.sum(ps * (log_ps - log_py), axis=1)
        diff = np.where(mask, s_f64 - y_f64, 0.0)
        mean_diff = np.sum(ps * diff, axis=1, keepdims=True)
        grad_s = np.where(mask, (ps / eps_val) * (diff - mean_diff), 0.0)
        return loss, grad_s
    if orientation == "forward_kl":
        py = np.where(mask, np.exp(log_py), 0.0)
        loss = eps_val * np.sum(py * (log_py - log_ps), axis=1)
        grad_s = np.where(mask, ps - py, 0.0)
        return loss, grad_s
    raise ValueError(f"Unknown LSE orientation {orientation!r}")


def _bregman_objective_and_grad(
    params: np.ndarray,
    *,
    x: np.ndarray,
    y: np.ndarray,
    w0: np.ndarray,
    weights: np.ndarray,
    eps: float,
    l2_reg: float,
    x_ordinary: np.ndarray | None,
    ordinary_reg: float,
    mode: Literal["pairwise", "lse"],
    legal_mask: np.ndarray | None,
    lse_orientation: Literal["mean_consistent", "forward_kl"],
    radius: float,
    al_nu: float,
    al_rho: float,
) -> tuple[float, np.ndarray]:
    """Exact objective + analytical gradient in `params = [d (dim,), log_alpha (1,)]`."""
    dim = int(w0.shape[0])
    d_vec = params[:dim]
    log_alpha = float(params[dim])
    alpha = math.exp(log_alpha)
    w_eff = w0 + d_vec
    w_sum = float(np.sum(weights))

    if mode == "pairwise":
        raw_scores = x @ w_eff
        scores = alpha * raw_scores
        loss_vec, d_loss_ds = bregman_pairwise_loss_and_grad(y, scores, eps)
        w_dlds = (weights / w_sum) * d_loss_ds
        data_loss = float(np.dot(weights, loss_vec) / w_sum)
        grad_d = alpha * (x.T @ w_dlds)
        grad_log_alpha = float(np.dot(w_dlds, scores))
    else:
        raw_scores = np.einsum("nkd,d->nk", x, w_eff)
        scores = alpha * raw_scores
        loss_vec, d_loss_ds = bregman_lse_loss_and_grad(
            y, scores, legal_mask, eps, orientation=lse_orientation
        )
        row_w = (weights / w_sum)[:, None]
        w_dlds = row_w * d_loss_ds
        data_loss = float(np.dot(weights, loss_vec) / w_sum)
        grad_d = alpha * np.einsum("nk,nkd->d", w_dlds, x)
        grad_log_alpha = float(np.sum(w_dlds * scores))

    total_loss = data_loss
    if l2_reg > 0.0:
        total_loss += 0.5 * l2_reg * float(np.dot(d_vec, d_vec))
        grad_d = grad_d + l2_reg * d_vec
    if x_ordinary is not None and ordinary_reg > 0.0 and x_ordinary.shape[0] > 0:
        ord_drift = x_ordinary @ d_vec
        inv_m = 1.0 / float(x_ordinary.shape[0])
        total_loss += 0.5 * ordinary_reg * inv_m * float(np.dot(ord_drift, ord_drift))
        grad_d = grad_d + (ordinary_reg * inv_m) * (x_ordinary.T @ ord_drift)

    if al_rho > 0.0 and radius > 0.0:
        viol = float(np.dot(d_vec, d_vec)) - radius * radius
        t_pos = max(0.0, al_nu + al_rho * viol)
        total_loss += 0.5 * (t_pos * t_pos - al_nu * al_nu) / al_rho
        if t_pos > 0.0:
            grad_d = grad_d + (2.0 * t_pos) * d_vec

    grad = np.empty((dim + 1,), dtype=np.float64)
    grad[:dim] = grad_d
    grad[dim] = grad_log_alpha
    return float(total_loss), grad


def _calibrate_initial_log_alpha(
    *,
    x: np.ndarray,
    y: np.ndarray,
    w0: np.ndarray,
    weights: np.ndarray,
    eps: float,
    mode: Literal["pairwise", "lse"],
    legal_mask: np.ndarray | None,
    lse_orientation: Literal["mean_consistent", "forward_kl"],
    log_alpha_lo: float,
    log_alpha_hi: float,
) -> float:
    """Calibrate initial `log_alpha` at `d = 0` via fast 1D grid + L-BFGS-B line refinement."""
    w_sum = float(np.sum(weights))
    raw0 = (x @ w0) if mode == "pairwise" else np.einsum("nkd,d->nk", x, w0)
    grid = np.linspace(max(log_alpha_lo, -6.0), min(log_alpha_hi, 6.0), 25)
    best_la = 0.0
    best_val = float("inf")
    for la in grid.tolist():
        sc = math.exp(la) * raw0
        if mode == "pairwise":
            lv, _ = bregman_pairwise_loss_and_grad(y, sc, eps)
        else:
            lv, _ = bregman_lse_loss_and_grad(y, sc, legal_mask, eps, orientation=lse_orientation)
        val = float(np.dot(weights, lv) / w_sum)
        if val < best_val:
            best_val = val
            best_la = la

    def _f1d(arr: np.ndarray) -> tuple[float, np.ndarray]:
        la_val = float(arr[0])
        sc = math.exp(la_val) * raw0
        if mode == "pairwise":
            lv, dl = bregman_pairwise_loss_and_grad(y, sc, eps)
            g = float(np.dot((weights / w_sum) * dl, sc))
        else:
            lv, dl = bregman_lse_loss_and_grad(y, sc, legal_mask, eps, orientation=lse_orientation)
            g = float(np.sum(((weights / w_sum)[:, None] * dl) * sc))
        return float(np.dot(weights, lv) / w_sum), np.asarray([g], dtype=np.float64)

    res = minimize(
        _f1d,
        x0=np.asarray([best_la], dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        bounds=[(log_alpha_lo, log_alpha_hi)],
        options={"maxiter": 40, "ftol": 1e-12, "gtol": 1e-9},
    )
    return float(np.clip(float(res.x[0]), log_alpha_lo, log_alpha_hi))


def fit_bregman_boundary_readout(
    x: np.ndarray,
    y: np.ndarray,
    w0: np.ndarray,
    *,
    r: float,
    eps: float = 0.5,
    l2_reg: float = 1e-2,
    x_ordinary: np.ndarray | None = None,
    ordinary_reg: float = 0.0,
    sample_weights: np.ndarray | None = None,
    mode: Literal["pairwise", "lse"] = "pairwise",
    legal_mask: np.ndarray | None = None,
    lse_orientation: Literal["mean_consistent", "forward_kl"] = "mean_consistent",
    alpha_init: float | None = None,
    alpha_bounds: tuple[float, float] = (1e-4, 1e4),
    maxiter: int = 300,
    tol: float = 1e-9,
) -> BregmanBoundaryResult:
    """Fit bounded readout perturbation `d` (`||d||_2 <= r`) and `alpha > 0` via Bregman loss.

    Minimizes weighted Bregman loss (`pairwise` §6.2 or candidate-set `lse` §6.3) plus L2
    trust-region and optional ordinary-play perturbation penalty using L-BFGS-B with exact
    analytical gradients, enforcing `||d||_2 <= r` via smooth Augmented Lagrangian steps when active.
    """
    _cap_openblas_threads(1)
    x_f64 = np.asarray(x, dtype=np.float64)
    y_f64 = np.asarray(y, dtype=np.float64)
    w0_f64 = np.asarray(w0, dtype=np.float64).reshape(-1)
    dim = int(w0_f64.shape[0])
    r_val = float(r)
    if not math.isfinite(r_val) or r_val < 0.0:
        raise ValueError(f"r must be finite and >= 0, got {r}")
    if l2_reg < 0.0 or ordinary_reg < 0.0:
        raise ValueError("l2_reg and ordinary_reg must be >= 0")

    if mode == "pairwise":
        if x_f64.ndim != 2 or x_f64.shape[1] != dim:
            raise ValueError(f"Pairwise mode expects X [N, {dim}], got {x_f64.shape}")
        y_f64 = y_f64.reshape(-1)
        if y_f64.shape[0] != x_f64.shape[0]:
            raise ValueError(f"Mismatched X {x_f64.shape} and y {y_f64.shape}")
        n = int(x_f64.shape[0])
        mask_arr: np.ndarray | None = None
    elif mode == "lse":
        if x_f64.ndim != 3 or x_f64.shape[2] != dim:
            raise ValueError(f"LSE mode expects X [N, K, {dim}], got {x_f64.shape}")
        if y_f64.ndim != 2 or y_f64.shape != x_f64.shape[:2]:
            raise ValueError(f"LSE mode expects y {x_f64.shape[:2]}, got {y_f64.shape}")
        n = int(x_f64.shape[0])
        mask_arr = (
            np.ones(y_f64.shape, dtype=np.bool_)
            if legal_mask is None
            else np.asarray(legal_mask, dtype=np.bool_)
        )
    else:
        raise ValueError(f"mode must be 'pairwise' or 'lse', got {mode!r}")

    if n < 1:
        raise ValueError("Cannot fit Bregman readout on empty dataset")

    w_arr = (
        np.ones((n,), dtype=np.float64)
        if sample_weights is None
        else _as_nonneg_vector(sample_weights, n, "sample_weights")
    )
    if float(np.sum(w_arr)) <= 0.0:
        raise ValueError("sample_weights must have positive sum")

    x_ord_f64: np.ndarray | None = None
    if x_ordinary is not None:
        x_ord_f64 = np.asarray(x_ordinary, dtype=np.float64)
        if x_ord_f64.ndim != 2 or x_ord_f64.shape[1] != dim:
            raise ValueError(f"x_ordinary must have shape [M, {dim}], got {x_ord_f64.shape}")

    a_lo, a_hi = float(alpha_bounds[0]), float(alpha_bounds[1])
    if a_lo <= 0.0 or a_hi <= a_lo:
        raise ValueError(f"Invalid alpha_bounds={alpha_bounds}")
    log_a_lo, log_a_hi = math.log(a_lo), math.log(a_hi)

    if alpha_init is None:
        la0 = _calibrate_initial_log_alpha(
            x=x_f64,
            y=y_f64,
            w0=w0_f64,
            weights=w_arr,
            eps=float(eps),
            mode=mode,
            legal_mask=mask_arr,
            lse_orientation=lse_orientation,
            log_alpha_lo=log_a_lo,
            log_alpha_hi=log_a_hi,
        )
    else:
        la0 = float(np.clip(math.log(float(alpha_init)), log_a_lo, log_a_hi))

    params = np.zeros((dim + 1,), dtype=np.float64)
    params[dim] = la0
    loss_init, grad_init = _bregman_objective_and_grad(
        params,
        x=x_f64,
        y=y_f64,
        w0=w0_f64,
        weights=w_arr,
        eps=float(eps),
        l2_reg=0.0,
        x_ordinary=None,
        ordinary_reg=0.0,
        mode=mode,
        legal_mask=mask_arr,
        lse_orientation=lse_orientation,
        radius=r_val,
        al_nu=0.0,
        al_rho=0.0,
    )

    def _kkt_proj_grad_inf(d_vec: np.ndarray, log_a: float, grad_vec: np.ndarray) -> float:
        """Compute active-set KKT residual norm for `||d||_2 <= r` and `log_a in [lo, hi]`."""
        g_d = grad_vec[:dim]
        g_la = float(grad_vec[dim])
        if r_val <= 0.0 or dim == 0:
            g_d_proj_inf = 0.0
        else:
            dn = float(np.linalg.norm(d_vec))
            if dn >= r_val * (1.0 - 1.0e-6) and dn > 1.0e-15:
                u_hat = d_vec / dn
                lam_ball = max(0.0, -float(np.dot(u_hat, g_d)))
                g_d_kkt = g_d + lam_ball * u_hat
            else:
                g_d_kkt = g_d
            g_d_proj_inf = float(np.max(np.abs(g_d_kkt)))

        if log_a <= log_a_lo + 1.0e-12:
            g_la_kkt = min(g_la, 0.0)
        elif log_a >= log_a_hi - 1.0e-12:
            g_la_kkt = max(g_la, 0.0)
        else:
            g_la_kkt = g_la
        return float(max(g_d_proj_inf, abs(g_la_kkt)))

    if r_val == 0.0:
        return BregmanBoundaryResult(
            mode=mode,
            d=np.zeros((dim,), dtype=np.float64),
            d_perp=np.zeros((dim,), dtype=np.float64),
            w_updated=w0_f64.copy(),
            alpha=math.exp(la0),
            eps=float(eps),
            radius=0.0,
            d_norm=0.0,
            cos_with_w0=0.0,
            loss_initial=loss_init,
            loss_final=loss_init,
            reg_loss_final=loss_init,
            grad_norm_inf=0.0,
            kkt_proj_grad_norm_inf=_kkt_proj_grad_inf(
                np.zeros((dim,), dtype=np.float64), la0, grad_init
            ),
            constraint_violation=0.0,
            nit=0,
            converged=True,
            n_samples=n,
        )

    bounds: list[tuple[float | None, float | None]] = [(-r_val, r_val)] * dim + [
        (log_a_lo, log_a_hi)
    ]

    def _run_lbfgs(p_start: np.ndarray, nu: float, rho: float, iters: int) -> Any:
        return minimize(
            lambda p: _bregman_objective_and_grad(
                p,
                x=x_f64,
                y=y_f64,
                w0=w0_f64,
                weights=w_arr,
                eps=float(eps),
                l2_reg=float(l2_reg),
                x_ordinary=x_ord_f64,
                ordinary_reg=float(ordinary_reg),
                mode=mode,
                legal_mask=mask_arr,
                lse_orientation=lse_orientation,
                radius=r_val,
                al_nu=nu,
                al_rho=rho,
            ),
            x0=p_start,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": iters, "ftol": 1e-14, "gtol": float(tol)},
        )

    res = _run_lbfgs(params, 0.0, 0.0, int(maxiter))
    params = np.asarray(res.x, dtype=np.float64)
    total_nit = int(res.nit)
    lbfgs_ok = bool(res.success)
    al_comp_ok = True

    # Enforce Euclidean ball ||d||_2 <= r via Rockafellar Augmented Lagrangian only if active.
    d_norm_raw = float(np.linalg.norm(params[:dim]))
    if d_norm_raw > r_val * (1.0 + 1e-9):
        # Project d back to the ball and reset log_alpha to calibrated la0 so an unconstrained
        # alpha blowup cannot trap AL in the vanishing-gradient step-function regime.
        params[:dim] *= r_val / d_norm_raw
        params[dim] = la0
        al_nu = 0.0
        al_rho = min(
            max(
                10.0 * max(loss_init, 1.0) / max(r_val**4, 1e-8),
                1.0 / max(r_val**2, 1e-8),
                1.0,
            ),
            1.0e8,
        )
        prev_viol = abs(d_norm_raw * d_norm_raw - r_val * r_val)
        al_comp_tol = min(1.0e-10 * max(r_val * r_val, 1.0), 1.0e-8 * r_val * r_val)
        al_inner_maxiter = min(int(maxiter), max(int(maxiter) // 2, 120))
        al_comp_ok = False
        for _ in range(32):
            res = _run_lbfgs(params, al_nu, al_rho, al_inner_maxiter)
            params = np.asarray(res.x, dtype=np.float64)
            total_nit += int(res.nit)
            lbfgs_ok = bool(res.success)
            d_sq = float(np.dot(params[:dim], params[:dim]))
            viol = d_sq - r_val * r_val
            # Rockafellar primal + complementary-slackness residual (prevents premature interior break when al_nu > 0).
            comp_viol = max(viol, -al_nu / al_rho) if al_rho > 0.0 else viol
            if lbfgs_ok and abs(comp_viol) <= al_comp_tol:
                al_comp_ok = True
                break
            al_nu = max(0.0, al_nu + al_rho * viol)
            if abs(comp_viol) > 0.25 * prev_viol:
                al_rho = min(al_rho * 5.0, 1e10)
            prev_viol = abs(comp_viol)

    d_sol = params[:dim].copy()
    raw_norm = float(np.linalg.norm(d_sol))
    viol_before_proj = max(0.0, raw_norm - r_val)
    if raw_norm > r_val:
        d_sol *= r_val / raw_norm
        params[:dim] = d_sol

    alpha_sol = math.exp(float(params[dim]))
    d_norm = float(np.linalg.norm(d_sol))
    w0_norm = float(np.linalg.norm(w0_f64))
    if w0_norm > 1e-15 and d_norm > 1e-15:
        proj = float(np.dot(d_sol, w0_f64)) / (w0_norm * w0_norm)
        d_perp = d_sol - proj * w0_f64
        cos_w0 = float(np.clip(float(np.dot(d_sol, w0_f64)) / (d_norm * w0_norm), -1.0, 1.0))
    else:
        d_perp = d_sol.copy()
        cos_w0 = 0.0

    data_loss_final, _ = _bregman_objective_and_grad(
        params,
        x=x_f64,
        y=y_f64,
        w0=w0_f64,
        weights=w_arr,
        eps=float(eps),
        l2_reg=0.0,
        x_ordinary=None,
        ordinary_reg=0.0,
        mode=mode,
        legal_mask=mask_arr,
        lse_orientation=lse_orientation,
        radius=r_val,
        al_nu=0.0,
        al_rho=0.0,
    )
    reg_loss_final, grad_final = _bregman_objective_and_grad(
        params,
        x=x_f64,
        y=y_f64,
        w0=w0_f64,
        weights=w_arr,
        eps=float(eps),
        l2_reg=float(l2_reg),
        x_ordinary=x_ord_f64,
        ordinary_reg=float(ordinary_reg),
        mode=mode,
        legal_mask=mask_arr,
        lse_orientation=lse_orientation,
        radius=r_val,
        al_nu=0.0,
        al_rho=0.0,
    )

    kkt_final = _kkt_proj_grad_inf(d_sol, float(params[dim]), grad_final)
    kkt_scale = min(max(loss_init, 1.0), 10.0)
    kkt_tol = max(1.0e-5 * kkt_scale, 10.0 * float(tol))
    converged = bool(lbfgs_ok and al_comp_ok and math.isfinite(kkt_final) and kkt_final <= kkt_tol)

    return BregmanBoundaryResult(
        mode=mode,
        d=d_sol,
        d_perp=d_perp,
        w_updated=w0_f64 + d_sol,
        alpha=alpha_sol,
        eps=float(eps),
        radius=r_val,
        d_norm=d_norm,
        cos_with_w0=cos_w0,
        loss_initial=loss_init,
        loss_final=data_loss_final,
        reg_loss_final=reg_loss_final,
        grad_norm_inf=float(np.max(np.abs(grad_final))),
        kkt_proj_grad_norm_inf=kkt_final,
        constraint_violation=viol_before_proj,
        nit=total_nit,
        converged=converged,
        n_samples=n,
    )


def _log_sigmoid(u: np.ndarray) -> np.ndarray:
    """Overflow- and cancellation-free `log(sigmoid(u)) = -softplus(-u) <= 0`."""
    return np.minimum(u, 0.0) - np.log1p(np.exp(-np.abs(u)))


def _prepare_un_adpo_arrays(
    *,
    x: np.ndarray,
    m0: np.ndarray,
    du: np.ndarray,
    sigma: float | np.ndarray,
    weights: np.ndarray | None,
    sigma_0: float,
    tau: float,
    alpha: float,
    beta_dro: float,
    l2_anchor: float,
    use_soft_target: bool,
    z_clip: float | None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Validate and precompute pair-level UN-ADPO + Dr.DPO arrays in FP64."""
    x_f64 = np.asarray(x, dtype=np.float64)
    if x_f64.ndim != 2 or x_f64.shape[0] < 1 or x_f64.shape[1] < 1:
        raise ValueError(f"Expected non-empty 2D X [N, dim], got {x_f64.shape}")
    if not np.all(np.isfinite(x_f64)):
        raise ValueError("X must be finite")
    n = int(x_f64.shape[0])

    m0_f64 = np.asarray(m0, dtype=np.float64).reshape(-1)
    du_f64 = np.asarray(du, dtype=np.float64).reshape(-1)
    if m0_f64.shape[0] != n or du_f64.shape[0] != n:
        raise ValueError(f"Expected m0 and du length {n}, got {m0_f64.shape[0]}, {du_f64.shape[0]}")
    if not np.all(np.isfinite(m0_f64)) or not np.all(np.isfinite(du_f64)):
        raise ValueError("m0 and du must be finite")

    sigma_arr = _as_nonneg_vector(sigma, n, "sigma")
    sigma_0_val = float(sigma_0)
    if not math.isfinite(sigma_0_val) or sigma_0_val <= 0.0:
        raise ValueError(f"sigma_0 must be finite and > 0, got {sigma_0}")
    tau_val = float(tau)
    if not math.isfinite(tau_val) or tau_val <= 0.0:
        raise ValueError(f"tau must be finite and > 0, got {tau}")
    alpha_val = float(alpha)
    if not math.isfinite(alpha_val) or alpha_val <= 0.0:
        raise ValueError(f"alpha must be finite and > 0, got {alpha}")
    beta_val = float(beta_dro)
    if math.isnan(beta_val) or beta_val <= 0.0:
        raise ValueError(f"beta_dro must be > 0 (or +inf), got {beta_dro}")
    l2_val = float(l2_anchor)
    if not math.isfinite(l2_val) or l2_val < 0.0:
        raise ValueError(f"l2_anchor must be finite and >= 0, got {l2_anchor}")

    w_arr = (
        np.ones((n,), dtype=np.float64)
        if weights is None
        else _as_nonneg_vector(weights, n, "weights")
    )
    w_sum = float(np.sum(w_arr))
    if w_sum <= 0.0:
        raise ValueError("weights must have strictly positive sum")
    p_arr = w_arr / w_sum
    pos = p_arr > 0.0
    p_pos = p_arr[pos]

    s_eff = np.hypot(sigma_arr, sigma_0_val)
    med_s_eff = float(np.median(s_eff[pos]))
    tau_eff = tau_val * (s_eff / med_s_eff)
    inv_tau_eff = 1.0 / tau_eff

    z_raw = du_f64 / s_eff
    if z_clip is not None:
        zc = float(z_clip)
        if not math.isfinite(zc) or zc <= 0.0:
            raise ValueError(f"z_clip must be finite and > 0 (or None), got {z_clip}")
        z = np.clip(z_raw, -zc, zc)
    else:
        z = z_raw

    if use_soft_target:
        q = np.asarray(0.5 * erfc(-z * _INV_SQRT2), dtype=np.float64)
        one_minus_q = np.asarray(0.5 * erfc(z * _INV_SQRT2), dtype=np.float64)
    else:
        q = np.where(du_f64 >= 0.0, 1.0, 0.0)
        one_minus_q = 1.0 - q

    return x_f64, m0_f64, p_arr, pos, p_pos, s_eff, inv_tau_eff, q, one_minus_q, z


def _un_adpo_dr_dpo_eval(
    d_vec: np.ndarray,
    *,
    x: np.ndarray,
    m0: np.ndarray,
    p_arr: np.ndarray,
    pos: np.ndarray,
    p_pos: np.ndarray,
    inv_tau_eff: np.ndarray,
    q: np.ndarray,
    one_minus_q: np.ndarray,
    alpha: float,
    beta_dro: float,
    l2_anchor: float,
    r_max: float | None = None,
    al_nu: float = 0.0,
    al_rho: float = 0.0,
) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact UN-ADPO + Dr.DPO + DDR objective, gradient, Boltzmann weights, `ell`, `u`."""
    u = (m0 + alpha * (x @ d_vec)) * inv_tau_eff
    ell = q * _log_sigmoid(u) + one_minus_q * _log_sigmoid(-u)

    if math.isinf(beta_dro):
        dro_loss = float(-np.dot(p_pos, ell[pos]))
        omega = p_arr.copy()
    else:
        scaled = ell[pos] / beta_dro
        m_max = float(np.max(scaled))
        delta = scaled - m_max
        s_expm1 = float(np.dot(p_pos, np.expm1(delta)))
        if s_expm1 > -0.5:
            lse = m_max + math.log1p(s_expm1)
            omega_pos = (p_pos * np.exp(delta)) / (1.0 + s_expm1)
        else:
            a = np.log(p_pos) + scaled
            a_max = float(np.max(a))
            ex = np.exp(a - a_max)
            sum_ex = float(np.sum(ex))
            lse = a_max + math.log(sum_ex)
            omega_pos = ex / sum_ex
        dro_loss = float(-beta_dro * lse)
        omega = np.zeros_like(p_arr)
        omega[pos] = omega_pos

    # Exact cancellation-free `sigmoid(u) - q`:
    # For u >= 0: (1 - expit(-u)) - (1 - one_minus_q) = one_minus_q - expit(-u).
    # For u < 0:  expit(u) - q = expit(-|u|) - q.
    s_neg = np.asarray(expit(-np.abs(u)), dtype=np.float64)
    resid = np.where(u >= 0.0, one_minus_q - s_neg, s_neg - q)
    grad_d = x.T @ (omega * resid * (alpha * inv_tau_eff))

    total_loss = dro_loss
    if l2_anchor > 0.0:
        total_loss += 0.5 * l2_anchor * float(np.dot(d_vec, d_vec))
        grad_d = grad_d + l2_anchor * d_vec

    if al_rho > 0.0 and r_max is not None and math.isfinite(r_max) and r_max > 0.0:
        viol = float(np.dot(d_vec, d_vec)) - r_max * r_max
        t_pos = max(0.0, al_nu + al_rho * viol)
        total_loss += 0.5 * (t_pos * t_pos - al_nu * al_nu) / al_rho
        if t_pos > 0.0:
            grad_d = grad_d + (2.0 * t_pos) * d_vec

    return float(total_loss), dro_loss, grad_d, omega, ell, u


def un_adpo_dr_dpo_loss_and_grad(
    d: np.ndarray,
    x: np.ndarray,
    m0: np.ndarray,
    du: np.ndarray,
    sigma: float | np.ndarray = 0.0,
    *,
    weights: np.ndarray | None = None,
    sigma_0: float = 0.05,
    tau: float = 1.0,
    alpha: float = 1.0,
    beta_dro: float = 1.0,
    l2_anchor: float = 1e-2,
    use_soft_target: bool = True,
    z_clip: float | None = 8.0,
) -> tuple[float, np.ndarray]:
    """Exact FP64 objective and analytical gradient for UN-ADPO + Dr.DPO + DDR readout.

    Implements Wave-96C Track 1 and Lean Theorems #156-#157:
    - Variance-floored SNR (`UNM-DPO` WR + `TPO` floor): `s_eff_i = hypot(sigma_i, sigma_0)`,
      `z_i = du_i / s_eff_i`, `q_i = Phi(z_i)` (or `1{du_i >= 0}` when `use_soft_target=False`).
    - Anchored logit (`ADPO`): `u_i(d) = (m0_i + alpha * (X_i @ d)) / tau_eff_i` with
      dimensionless-normalized `tau_eff_i = tau * (s_eff_i / median(s_eff))`.
    - KL-DRO outlier downweighting (`Dr.DPO`): `L_dro(d) = -beta_dro * log(sum_i p_i exp(ell_i / beta_dro))`
      (`beta_dro = +inf` recovers standard weighted cross-entropy `-sum_i p_i ell_i`).
    - `DDR` L2 anchor penalty: `+ 0.5 * l2_anchor * ||d||_2^2`.
    """
    d_vec = np.asarray(d, dtype=np.float64).reshape(-1)
    x_f64, m0_f64, p_arr, pos, p_pos, _, inv_tau_eff, q, one_minus_q, _ = _prepare_un_adpo_arrays(
        x=x,
        m0=m0,
        du=du,
        sigma=sigma,
        weights=weights,
        sigma_0=sigma_0,
        tau=tau,
        alpha=alpha,
        beta_dro=beta_dro,
        l2_anchor=l2_anchor,
        use_soft_target=use_soft_target,
        z_clip=z_clip,
    )
    if d_vec.shape[0] != x_f64.shape[1] or not np.all(np.isfinite(d_vec)):
        raise ValueError(f"Expected finite d of length {x_f64.shape[1]}, got {d_vec.shape}")
    total_loss, _, grad_d, _, _, _ = _un_adpo_dr_dpo_eval(
        d_vec,
        x=x_f64,
        m0=m0_f64,
        p_arr=p_arr,
        pos=pos,
        p_pos=p_pos,
        inv_tau_eff=inv_tau_eff,
        q=q,
        one_minus_q=one_minus_q,
        alpha=float(alpha),
        beta_dro=float(beta_dro),
        l2_anchor=float(l2_anchor),
    )
    return total_loss, grad_d


def fit_un_adpo_dr_dpo_readout(
    x: np.ndarray,
    du: np.ndarray,
    w0: np.ndarray,
    sigma: float | np.ndarray = 0.0,
    *,
    weights: np.ndarray | None = None,
    sigma_0: float = 0.05,
    tau: float = 1.0,
    alpha: float = 1.0,
    beta_dro: float = 1.0,
    l2_anchor: float = 1e-2,
    r_max: float | None = None,
    use_soft_target: bool = True,
    z_clip: float | None = 8.0,
    maxiter: int = 300,
    tol: float = 1e-9,
) -> UnAdpoDrDpoResult:
    """Fit heteroscedastic UN-ADPO + Dr.DPO + DDR readout update `w = w0 + alpha * d`.

    Minimizes `L_dro(d) + 0.5 * l2_anchor * ||d||_2^2` from anchor `d = 0` via L-BFGS-B with
    exact analytical FP64 gradients, enforcing optional Euclidean ball `||d||_2 <= r_max` via
    smooth Augmented Lagrangian steps consistent with `fit_bregman_boundary_readout`.
    """
    _cap_openblas_threads(1)
    w0_f64 = np.asarray(w0, dtype=np.float64).reshape(-1)
    if w0_f64.size < 1 or not np.all(np.isfinite(w0_f64)):
        raise ValueError(f"w0 must be non-empty finite 1D vector, got {w0_f64.shape}")
    x_raw = np.asarray(x, dtype=np.float64)
    if x_raw.ndim != 2 or x_raw.shape[1] != w0_f64.shape[0]:
        raise ValueError(f"Expected X [N, {w0_f64.shape[0]}], got {x_raw.shape}")
    m0 = x_raw @ w0_f64

    x_f64, m0_f64, p_arr, pos, p_pos, _, inv_tau_eff, q, one_minus_q, _ = _prepare_un_adpo_arrays(
        x=x_raw,
        m0=m0,
        du=du,
        sigma=sigma,
        weights=weights,
        sigma_0=sigma_0,
        tau=tau,
        alpha=alpha,
        beta_dro=beta_dro,
        l2_anchor=l2_anchor,
        use_soft_target=use_soft_target,
        z_clip=z_clip,
    )
    n, dim = int(x_f64.shape[0]), int(x_f64.shape[1])
    alpha_val = float(alpha)
    beta_val = float(beta_dro)
    l2_val = float(l2_anchor)

    r_lim: float | None
    if r_max is None or (math.isinf(float(r_max)) and float(r_max) > 0.0):
        r_lim = None
    else:
        r_f = float(r_max)
        if not math.isfinite(r_f) or r_f < 0.0:
            raise ValueError(f"r_max must be >= 0 (or None / +inf), got {r_max}")
        r_lim = r_f

    d0 = np.zeros((dim,), dtype=np.float64)
    loss_init, _, grad_init, omega_init, _, u_init = _un_adpo_dr_dpo_eval(
        d0,
        x=x_f64,
        m0=m0_f64,
        p_arr=p_arr,
        pos=pos,
        p_pos=p_pos,
        inv_tau_eff=inv_tau_eff,
        q=q,
        one_minus_q=one_minus_q,
        alpha=alpha_val,
        beta_dro=beta_val,
        l2_anchor=l2_val,
    )

    def _kkt_proj_grad_inf(d_vec: np.ndarray, grad_vec: np.ndarray) -> float:
        if r_lim is None:
            return float(np.max(np.abs(grad_vec))) if dim > 0 else 0.0
        if r_lim <= 0.0 or dim == 0:
            return 0.0
        dn = float(np.linalg.norm(d_vec))
        if dn >= r_lim * (1.0 - 1.0e-6) and dn > 1.0e-15:
            u_hat = d_vec / dn
            lam_ball = max(0.0, -float(np.dot(u_hat, grad_vec)))
            g_kkt = grad_vec + lam_ball * u_hat
        else:
            g_kkt = grad_vec
        return float(np.max(np.abs(g_kkt)))

    def _pack_result(
        d_sol: np.ndarray,
        *,
        dro_loss_final: float,
        reg_loss_final: float,
        grad_final: np.ndarray,
        omega_final: np.ndarray,
        u_final: np.ndarray,
        viol_before_proj: float,
        total_nit: int,
        converged: bool,
    ) -> UnAdpoDrDpoResult:
        delta_w = alpha_val * d_sol
        d_norm = float(np.linalg.norm(d_sol))
        dw_norm = float(np.linalg.norm(delta_w))
        direction = (delta_w / dw_norm) if dw_norm > 1.0e-15 else np.zeros((dim,), dtype=np.float64)
        w0_norm = float(np.linalg.norm(w0_f64))
        if w0_norm > 1.0e-15 and dw_norm > 1.0e-15:
            proj = float(np.dot(delta_w, w0_f64)) / (w0_norm * w0_norm)
            d_perp = delta_w - proj * w0_f64
            cos_w0 = float(np.clip(float(np.dot(delta_w, w0_f64)) / (dw_norm * w0_norm), -1.0, 1.0))
        else:
            d_perp = delta_w.copy()
            cos_w0 = 0.0

        omega_pos_arr = omega_final[pos]
        omega_mm_ratio = float(np.min(omega_pos_arr)) / max(float(np.max(omega_pos_arr)), 1.0e-300)
        disc = pos & (((u_final < 0.0) & (q > 0.5)) | ((u_final > 0.0) & (q < 0.5)))
        conc = pos & (((u_final > 0.0) & (q > 0.5)) | ((u_final < 0.0) & (q < 0.5)))
        n_disc = int(np.sum(disc))
        if n_disc > 0 and int(np.sum(conc)) > 0:
            outlier_ratio = float(np.mean(omega_final[disc])) / max(
                float(np.mean(omega_final[conc])), 1.0e-300
            )
        else:
            outlier_ratio = omega_mm_ratio

        n_active = int(np.sum(pos))
        ess = 1.0 / max(float(np.dot(omega_final, omega_final)), 1.0e-300)
        return UnAdpoDrDpoResult(
            d=d_sol,
            delta_w=delta_w,
            direction=direction,
            d_perp=d_perp,
            w_updated=w0_f64 + delta_w,
            omega=omega_final,
            d_norm=d_norm,
            delta_w_norm=dw_norm,
            cos_with_w0=cos_w0,
            alpha=alpha_val,
            tau=float(tau),
            sigma_0=float(sigma_0),
            beta_dro=beta_val,
            l2_anchor=l2_val,
            r_max=r_lim,
            use_soft_target=bool(use_soft_target),
            loss_init=loss_init,
            loss_final=dro_loss_final,
            reg_loss_final=reg_loss_final,
            grad_norm_inf=float(np.max(np.abs(grad_final))),
            kkt_proj_grad_norm_inf=_kkt_proj_grad_inf(d_sol, grad_final),
            constraint_violation=viol_before_proj,
            outlier_weight_ratio=outlier_ratio,
            omega_min_max_ratio=omega_mm_ratio,
            n_discordant=n_disc,
            eff_sample_size=ess,
            eff_sample_fraction=ess / float(max(n_active, 1)),
            nit=total_nit,
            converged=converged,
            n_samples=n,
        )

    if r_lim is not None and r_lim == 0.0:
        return _pack_result(
            d0,
            dro_loss_final=loss_init,
            reg_loss_final=loss_init,
            grad_final=grad_init,
            omega_final=omega_init,
            u_final=u_init,
            viol_before_proj=0.0,
            total_nit=0,
            converged=True,
        )

    bounds: list[tuple[float | None, float | None]] | None = (
        [(-r_lim, r_lim)] * dim if r_lim is not None else None
    )

    def _run_lbfgs(d_start: np.ndarray, nu: float, rho: float, iters: int) -> Any:
        def _obj_and_grad(dv: np.ndarray) -> tuple[float, np.ndarray]:
            tot, _, g, _, _, _ = _un_adpo_dr_dpo_eval(
                dv,
                x=x_f64,
                m0=m0_f64,
                p_arr=p_arr,
                pos=pos,
                p_pos=p_pos,
                inv_tau_eff=inv_tau_eff,
                q=q,
                one_minus_q=one_minus_q,
                alpha=alpha_val,
                beta_dro=beta_val,
                l2_anchor=l2_val,
                r_max=r_lim,
                al_nu=nu,
                al_rho=rho,
            )
            return tot, g

        return minimize(
            _obj_and_grad,
            x0=d_start,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": iters, "ftol": 1e-14, "gtol": float(tol)},
        )

    res = _run_lbfgs(d0, 0.0, 0.0, int(maxiter))
    d_cur = np.asarray(res.x, dtype=np.float64)
    total_nit = int(res.nit)
    lbfgs_ok = bool(res.success)
    al_comp_ok = True

    if r_lim is not None:
        d_norm_raw = float(np.linalg.norm(d_cur))
        if d_norm_raw > r_lim * (1.0 + 1.0e-9):
            al_nu = 0.0
            al_rho = max(1.0 / max(r_lim * r_lim, 1.0e-8), 1.0)
            prev_viol = abs(d_norm_raw * d_norm_raw - r_lim * r_lim)
            al_comp_tol = min(1.0e-10 * max(r_lim * r_lim, 1.0), 1.0e-8 * r_lim * r_lim)
            al_inner_maxiter = min(int(maxiter), max(int(maxiter) // 2, 120))
            al_comp_ok = False
            for _ in range(32):
                res = _run_lbfgs(d_cur, al_nu, al_rho, al_inner_maxiter)
                d_cur = np.asarray(res.x, dtype=np.float64)
                total_nit += int(res.nit)
                lbfgs_ok = bool(res.success)
                d_sq = float(np.dot(d_cur, d_cur))
                viol = d_sq - r_lim * r_lim
                # Rockafellar primal + complementary-slackness residual (prevents premature interior break when al_nu > 0).
                comp_viol = max(viol, -al_nu / al_rho) if al_rho > 0.0 else viol
                if lbfgs_ok and abs(comp_viol) <= al_comp_tol:
                    al_comp_ok = True
                    break
                al_nu = max(0.0, al_nu + al_rho * viol)
                if abs(comp_viol) > 0.25 * prev_viol:
                    al_rho = min(al_rho * 5.0, 1.0e10)
                prev_viol = abs(comp_viol)

    d_sol = d_cur.copy()
    viol_before_proj = 0.0
    if r_lim is not None:
        raw_norm = float(np.linalg.norm(d_sol))
        viol_before_proj = max(0.0, raw_norm - r_lim)
        if raw_norm > r_lim:
            d_sol *= r_lim / raw_norm

    reg_loss_final, dro_loss_final, grad_final, omega_final, _, u_final = _un_adpo_dr_dpo_eval(
        d_sol,
        x=x_f64,
        m0=m0_f64,
        p_arr=p_arr,
        pos=pos,
        p_pos=p_pos,
        inv_tau_eff=inv_tau_eff,
        q=q,
        one_minus_q=one_minus_q,
        alpha=alpha_val,
        beta_dro=beta_val,
        l2_anchor=l2_val,
    )
    kkt_final = _kkt_proj_grad_inf(d_sol, grad_final)
    kkt_tol = max(1.0e-5, 10.0 * float(tol))
    converged = bool(lbfgs_ok and al_comp_ok and math.isfinite(kkt_final) and kkt_final <= kkt_tol)
    return _pack_result(
        d_sol,
        dro_loss_final=dro_loss_final,
        reg_loss_final=reg_loss_final,
        grad_final=grad_final,
        omega_final=omega_final,
        u_final=u_final,
        viol_before_proj=viol_before_proj,
        total_nit=total_nit,
        converged=converged,
    )


def cover_separability_prob(n_samples: int, dim: int) -> CoverBaseline:
    """Compute exact Cover (1965) separability probability `P(Binomial(N - 1, 0.5) <= d - 1)`."""
    n = int(n_samples)
    d = int(dim)
    if n < 1 or d < 1:
        raise ValueError(f"n_samples ({n}) and dim ({d}) must be >= 1")
    if n <= d:
        return CoverBaseline(
            n_samples=n,
            dim=d,
            p_sep=1.0,
            log_p_sep=0.0,
            log10_p_sep=0.0,
            log_one_minus_p_sep=-math.inf,
            log10_one_minus_p_sep=-math.inf,
        )
    log_norm = float(gammaln(float(n))) - float(n - 1) * math.log(2.0)
    if n > 2 * d:
        ks = np.arange(d, dtype=np.float64)
        log_terms = log_norm - gammaln(ks + 1.0) - gammaln(float(n) - ks)
        log_p = min(0.0, float(logsumexp(log_terms)))
        p_sep = math.exp(log_p) if log_p > -745.0 else 0.0
        log_sf = math.log1p(-p_sep) if p_sep < 1.0 else -math.inf
    else:
        js = np.arange(n - d, dtype=np.float64)
        log_terms = log_norm - gammaln(js + 1.0) - gammaln(float(n) - js)
        log_sf = min(0.0, float(logsumexp(log_terms)))
        sf = math.exp(log_sf) if log_sf > -745.0 else 0.0
        log_p = math.log1p(-sf) if sf < 1.0 else -math.inf
        p_sep = 1.0 - sf
    return CoverBaseline(
        n_samples=n,
        dim=d,
        p_sep=p_sep,
        log_p_sep=log_p,
        log10_p_sep=log_p / _LN10,
        log_one_minus_p_sep=log_sf,
        log10_one_minus_p_sep=log_sf / _LN10,
    )


def solve_gordan_max_margin_lp(
    z_mat: np.ndarray,
    *,
    tol: float = 1e-10,
) -> tuple[bool, float, np.ndarray]:
    """Solve homogeneous Gordan max-margin LP `max gamma` s.t. `Z w >= gamma, ||w||_inf <= 1`."""
    z_f64 = np.asarray(z_mat, dtype=np.float64)
    if z_f64.ndim != 2 or not np.all(np.isfinite(z_f64)):
        raise ValueError(f"z_mat must be finite 2D, got {z_f64.shape}")
    n_rows, dim = z_f64.shape
    if n_rows == 0 or dim == 0:
        raise ValueError(f"z_mat must be non-empty, got {z_f64.shape}")

    if np.any(np.max(np.abs(z_f64), axis=1) <= 1.0e-15):
        return False, 0.0, np.zeros((dim,), dtype=np.float64)

    c = np.zeros((dim + 1,), dtype=np.float64)
    c[dim] = -1.0
    a_ub = np.empty((n_rows, dim + 1), dtype=np.float64)
    a_ub[:, :dim] = -z_f64
    a_ub[:, dim] = 1.0
    b_ub = np.zeros((n_rows,), dtype=np.float64)
    bounds: list[tuple[float | None, float | None]] = [(-1.0, 1.0)] * dim + [(None, 1.0)]

    res = linprog(c, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if res.status != 0 or res.x is None:
        raise RuntimeError(f"HiGHS Gordan LP failed: status={res.status}, msg={res.message}")

    w = np.asarray(res.x[:dim], dtype=np.float64)
    margin = float(res.x[dim])
    min_dot = float(np.min(z_f64 @ w))
    feasible = (margin > float(tol)) and (min_dot > 0.0)
    return feasible, (max(min_dot, 0.0) if feasible else 0.0), w


def gordan_cover_and_perm_null(
    x: np.ndarray,
    labels: np.ndarray,
    *,
    strata: np.ndarray | None = None,
    n_perm: int = 100,
    seed: int = 0,
    tol: float = 1e-10,
) -> GordanPermNullResult:
    """Compare observed Gordan separability/margin against Cover baseline & stratified perm null.

    Breakthrough #20 (§9): Permutes comparison signs strictly inside each stratum while preserving
    the exact count of reversals (`+1`) and preservations (`-1`) per stratum.
    """
    x_f64 = np.asarray(x, dtype=np.float64)
    if x_f64.ndim != 2 or not np.all(np.isfinite(x_f64)):
        raise ValueError(f"x must be finite 2D, got {x_f64.shape}")
    n, dim = x_f64.shape
    if n < 1 or dim < 1:
        raise ValueError(f"x must be non-empty, got {x_f64.shape}")

    raw_lbl = np.asarray(labels).reshape(-1)
    if raw_lbl.shape[0] != n:
        raise ValueError(f"labels length {raw_lbl.shape[0]} != {n}")
    if raw_lbl.dtype == np.bool_:
        signs = np.where(raw_lbl, 1.0, -1.0)
    else:
        lbl_f64 = np.asarray(raw_lbl, dtype=np.float64)
        if np.any(lbl_f64 == 0.0):
            raise ValueError("Numeric labels must be nonzero (+1/-1) or boolean")
        signs = np.where(lbl_f64 > 0.0, 1.0, -1.0)

    if strata is None:
        strata_arr = np.zeros((n,), dtype=np.int64)
    else:
        strata_arr = np.asarray(strata, dtype=np.int64).reshape(-1)
        if strata_arr.shape[0] != n:
            raise ValueError(f"strata length {strata_arr.shape[0]} != {n}")

    n_perm_i = int(n_perm)
    if n_perm_i < 0:
        raise ValueError(f"n_perm must be >= 0, got {n_perm}")

    cover = cover_separability_prob(n, dim)
    obs_feas, obs_margin, _ = solve_gordan_max_margin_lp(x_f64 * signs[:, None], tol=tol)

    uniq_strata = np.unique(strata_arr)
    stratum_groups: list[tuple[int, np.ndarray, np.ndarray]] = []
    stratum_counts: dict[int, tuple[int, int]] = {}
    for sid_val in uniq_strata.tolist():
        sid = int(sid_val)
        idx = np.flatnonzero(strata_arr == sid)
        s_signs = signs[idx]
        stratum_groups.append((sid, idx, s_signs))
        stratum_counts[sid] = (int(idx.size), int(np.sum(s_signs > 0.0)))

    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    null_margins = np.zeros((n_perm_i,), dtype=np.float64)
    null_feas_count = 0
    perm_signs = np.empty((n,), dtype=np.float64)
    for p_idx in range(n_perm_i):
        for _, idx, s_signs in stratum_groups:
            perm_signs[idx] = rng.permutation(s_signs)
        p_feas, p_margin, _ = solve_gordan_max_margin_lp(x_f64 * perm_signs[:, None], tol=tol)
        if p_feas:
            null_feas_count += 1
        null_margins[p_idx] = p_margin

    if n_perm_i > 0:
        null_feas_rate = float(null_feas_count) / float(n_perm_i)
        null_mean = float(np.mean(null_margins))
        null_std = float(np.std(null_margins, ddof=1)) if n_perm_i >= 2 else 0.0
        null_med = float(np.median(null_margins))
        null_q95 = float(np.quantile(null_margins, 0.95))
        null_max = float(np.max(null_margins))
        n_ge = int(np.sum(null_margins >= obs_margin - 1.0e-12))
        emp_p = float(n_ge + 1) / float(n_perm_i + 1)
        if null_std > 1.0e-15:
            null_degenerate = False
            z_score: float | None = float((obs_margin - null_mean) / null_std)
        else:
            null_degenerate = True
            if obs_margin > null_mean + 1.0e-12:
                z_score = float("inf")
            elif obs_margin < null_mean - 1.0e-12:
                z_score = float("-inf")
            else:
                z_score = None
    else:
        null_feas_rate = 0.0
        null_mean = 0.0
        null_std = 0.0
        null_med = 0.0
        null_q95 = 0.0
        null_max = 0.0
        emp_p = 1.0
        null_degenerate = True
        z_score = None

    n_rev = int(np.sum(signs > 0.0))
    return GordanPermNullResult(
        cover=cover,
        observed_feasible=obs_feas,
        observed_max_margin=obs_margin,
        n_samples=n,
        dim=dim,
        n_reversals=n_rev,
        n_preservations=n - n_rev,
        n_strata=int(uniq_strata.size),
        stratum_counts=stratum_counts,
        n_perm=n_perm_i,
        null_feasible_rate=null_feas_rate,
        null_margins=null_margins,
        null_margin_mean=null_mean,
        null_margin_std=null_std,
        null_margin_median=null_med,
        null_margin_q95=null_q95,
        null_margin_max=null_max,
        empirical_p_value_margin=emp_p,
        margin_z_score=z_score,
        null_degenerate=null_degenerate,
    )


def _solve_kkt_gamma(
    *,
    dim: int,
    z_hat: np.ndarray,
    d_hat: np.ndarray,
    s: np.ndarray,
    q: float,
    lam: np.ndarray,
    nu: float,
    r_s: np.ndarray,
    r_q_eff: float,
    r_d: np.ndarray,
    r_g: float,
    mu_val: float,
    r_ls_extra: np.ndarray,
    r_nq_extra: float,
    sys_mat: np.ndarray,
    fac: tuple[np.ndarray, bool] | None,
) -> tuple[np.ndarray, float, np.ndarray, float, np.ndarray, float]:
    """Solve one primal-dual KKT Newton system for `gamma(r)` 1-cone SOCP."""
    r_ls = lam * s - mu_val + r_ls_extra
    r_nq = nu * q - mu_val + r_nq_extra
    s_safe = np.maximum(s, 1.0e-30)
    q_safe = max(q, 1.0e-30)
    p_vec = (r_ls + lam * r_s) / s_safe
    rhs = np.empty((dim + 1,), dtype=np.float64)
    rhs[:dim] = -r_d + ((r_nq + nu * r_q_eff) / q_safe) * d_hat - z_hat.T @ p_vec
    rhs[dim] = float(np.sum(p_vec)) - r_g
    if fac is not None:
        sol = np.asarray(cho_solve(fac, rhs, check_finite=False), dtype=np.float64)
    else:
        sol = _solve_spd_system(sys_mat, rhs)
    dd = sol[:dim]
    dg = float(sol[dim])
    ds = z_hat @ dd - dg + r_s
    dq = r_q_eff - float(np.dot(d_hat, dd))
    dl = (-r_ls - lam * ds) / s_safe
    dn = (-r_nq - nu * dq) / q_safe
    return dd, dg, ds, dq, dl, dn


def _solve_kkt_floor(
    *,
    z_hat: np.ndarray,
    d_hat: np.ndarray,
    t: np.ndarray,
    s: np.ndarray,
    q: float,
    lam: np.ndarray,
    eta: np.ndarray,
    nu: float,
    r_s: np.ndarray,
    r_q_eff: float,
    r_d: np.ndarray,
    r_t: np.ndarray,
    denom: np.ndarray,
    w: np.ndarray,
    mu_val: float,
    r_ls_extra: np.ndarray,
    r_et_extra: np.ndarray,
    r_nq_extra: float,
    h_mat: np.ndarray,
    fac: tuple[np.ndarray, bool] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray, np.ndarray, float]:
    """Solve one Schur-eliminated primal-dual KKT Newton system for mistake-floor SOCP."""
    r_ls = lam * s - mu_val + r_ls_extra
    r_et = eta * t - mu_val + r_et_extra
    r_nq = nu * q - mu_val + r_nq_extra
    q_safe = max(q, 1.0e-30)
    p_vec = (eta * (r_ls + lam * r_s) - lam * (r_et + t * r_t)) / denom
    rhs_d = -r_d + ((r_nq + nu * r_q_eff) / q_safe) * d_hat - z_hat.T @ p_vec
    if fac is not None:
        dd = np.asarray(cho_solve(fac, rhs_d, check_finite=False), dtype=np.float64)
    else:
        dd = _solve_spd_system(h_mat, rhs_d)
    z_dd = z_hat @ dd
    dl = -p_vec - w * z_dd
    de = r_t - dl
    dt_eta = (-r_et - t * de) / np.maximum(eta, 1.0e-30)
    ds_lam = (-r_ls - s * dl) / np.maximum(lam, 1.0e-30)
    dt_lam = ds_lam - z_dd - r_s
    dt = np.where(eta >= lam, dt_eta, dt_lam)
    ds = dt + z_dd + r_s
    dq = r_q_eff - float(np.dot(d_hat, dd))
    dn = (-r_nq - nu * dq) / q_safe
    return dd, dt, ds, dq, dl, de, dn


def solve_radius_gordan_max_margin(
    z_mat: np.ndarray,
    w0: np.ndarray,
    r: float,
    *,
    tol: float = 1e-8,
    max_iter: int = 200,
) -> tuple[float, float, float, np.ndarray, np.ndarray]:
    """Solve `gamma(r) = max_{||d||<=r} min_i z_i^T (w0 + d) = min_{lam in Delta} w0^T Z_lam + r||Z_lam||`.

    Uses an exact primal-dual interior-point method on the 1-cone SOCP epigraph so both smooth
    (`Z_lam != 0`) and non-smooth (`Z_lam == 0`) optima reach `< 1e-8` primal-dual gap.
    Returns `(gamma_r, gamma_primal, gamma_dual, d_opt, lam_opt)`.
    """
    _cap_openblas_threads(1)
    z_f64 = np.asarray(z_mat, dtype=np.float64)
    w0_f64 = np.asarray(w0, dtype=np.float64).reshape(-1)
    if z_f64.ndim != 2 or z_f64.shape[1] != w0_f64.shape[0]:
        raise ValueError(f"Expected z_mat [N, {w0_f64.shape[0]}], got {z_f64.shape}")
    if not np.all(np.isfinite(z_f64)) or not np.all(np.isfinite(w0_f64)):
        raise ValueError("z_mat and w0 must be finite")
    n, dim = z_f64.shape
    if n < 1 or dim < 1:
        raise ValueError(f"z_mat must be non-empty, got {z_f64.shape}")
    r_val = float(r)
    if not math.isfinite(r_val) or r_val < 0.0:
        raise ValueError(f"r must be finite and >= 0, got {r}")

    a_vec = z_f64 @ w0_f64
    z_norms = np.linalg.norm(z_f64, axis=1)
    max_rz = float(np.max(r_val * z_norms))

    if r_val == 0.0 or max_rz <= 1.0e-15:
        idx_min = int(np.argmin(a_vec))
        g_val = float(a_vec[idx_min])
        lam = np.zeros((n,), dtype=np.float64)
        lam[idx_min] = 1.0
        return g_val, g_val, g_val, np.zeros((dim,), dtype=np.float64), lam

    if n == 1:
        z0 = z_f64[0]
        zn0 = float(z_norms[0])
        d0 = (r_val / zn0) * z0 if zn0 > 0.0 else np.zeros((dim,), dtype=np.float64)
        g_val = float(a_vec[0] + r_val * zn0)
        return g_val, g_val, g_val, d0, np.asarray([1.0], dtype=np.float64)

    scale = max(float(np.max(np.abs(a_vec))), max_rz, 1.0e-12)
    a_hat = a_vec / scale
    z_hat = (r_val / scale) * z_f64

    # Strictly feasible, centrality-balanced initial point inside unit ball ||d_hat||_2 < 1.
    d_hat = np.zeros((dim,), dtype=np.float64)
    gamma_hat = float(np.min(a_hat)) - 1.0
    s = a_hat - gamma_hat
    q = 0.5
    lam = np.full((n,), 1.0 / float(n), dtype=np.float64)
    nu = max(float(np.dot(lam, s)) / (float(n) * q), 1.0e-4)

    best_d = np.zeros((dim,), dtype=np.float64)
    best_lam = lam.copy()
    best_gp = float(np.min(a_vec))
    best_gd = float(a_vec @ lam + r_val * np.linalg.norm(z_f64.T @ lam))

    eye_d = np.eye(dim, dtype=np.float64)
    sys_mat = np.empty((dim + 1, dim + 1), dtype=np.float64)
    z0_n = np.zeros((n,), dtype=np.float64)
    target_gap = float(tol) * max(scale, 1.0)

    def _eval_and_track(dh: np.ndarray, lam_cand: np.ndarray) -> tuple[float, float, float]:
        nonlocal best_d, best_lam, best_gp, best_gd
        dh_norm = float(np.linalg.norm(dh))
        d_cur = (r_val / dh_norm) * dh if dh_norm > 1.0 else (r_val * dh)
        gp = float(np.min(a_vec + z_f64 @ d_cur))
        lam_pos = np.maximum(lam_cand, 0.0)
        lam_s = float(np.sum(lam_pos))
        lam_n = (lam_pos / lam_s) if lam_s > 0.0 else np.full((n,), 1.0 / float(n))
        z_lam = z_f64.T @ lam_n
        gd = float(np.dot(w0_f64, z_lam) + r_val * float(np.linalg.norm(z_lam)))
        if gp > best_gp:
            best_gp = gp
            best_d = d_cur
        if gd < best_gd:
            best_gd = gd
            best_lam = lam_n
        return gp, gd, best_gd - best_gp

    for _ in range(int(max_iter)):
        _, _, cur_gap = _eval_and_track(d_hat, lam)
        if cur_gap <= target_gap:
            break

        r_s = a_hat + z_hat @ d_hat - gamma_hat - s
        r_q = 0.5 * (1.0 - float(np.dot(d_hat, d_hat))) - q
        r_d = nu * d_hat - z_hat.T @ lam
        r_g = float(np.sum(lam)) - 1.0

        gap_mu = (float(np.dot(lam, s)) + nu * q) / float(n + 1)
        w = lam / np.maximum(s, 1.0e-30)
        zw = z_hat.T @ w
        sys_mat[:dim, :dim] = (
            (z_hat.T * w[None, :]) @ z_hat
            + nu * eye_d
            + (nu / max(q, 1.0e-30)) * np.outer(d_hat, d_hat)
        )
        sys_mat[:dim, dim] = -zw
        sys_mat[dim, :dim] = -zw
        sys_mat[dim, dim] = float(np.sum(w))

        fac: tuple[np.ndarray, bool] | None
        try:
            fac = cho_factor(sys_mat, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            fac = None

        dd_a, _, ds_a, dq_a, dl_a, dn_a = _solve_kkt_gamma(
            dim=dim,
            z_hat=z_hat,
            d_hat=d_hat,
            s=s,
            q=q,
            lam=lam,
            nu=nu,
            r_s=r_s,
            r_q_eff=r_q,
            r_d=r_d,
            r_g=r_g,
            mu_val=0.0,
            r_ls_extra=z0_n,
            r_nq_extra=0.0,
            sys_mat=sys_mat,
            fac=fac,
        )

        ap_a = min(1.0, _max_step_to_unit_ball(d_hat, dd_a))
        neg_s = ds_a < 0.0
        if np.any(neg_s):
            ap_a = min(ap_a, float(np.min(-s[neg_s] / ds_a[neg_s])))
        if dq_a < 0.0:
            ap_a = min(ap_a, -q / dq_a)
        ad_a = 1.0
        neg_l = dl_a < 0.0
        if np.any(neg_l):
            ad_a = min(ad_a, float(np.min(-lam[neg_l] / dl_a[neg_l])))
        if dn_a < 0.0:
            ad_a = min(ad_a, -nu / dn_a)
        a_aff = min(ap_a, ad_a)

        mu_aff = (
            float(np.dot(lam + a_aff * dl_a, s + a_aff * ds_a))
            + (nu + a_aff * dn_a) * (q + a_aff * dq_a)
        ) / float(n + 1)
        sigma = float(np.clip((max(mu_aff, 0.0) / max(gap_mu, 1.0e-30)) ** 3, 1.0e-4, 0.5))
        r_q_corr = r_q - 0.5 * (a_aff * a_aff) * float(np.dot(dd_a, dd_a))

        dd, dg, ds, dq, dl, dn = _solve_kkt_gamma(
            dim=dim,
            z_hat=z_hat,
            d_hat=d_hat,
            s=s,
            q=q,
            lam=lam,
            nu=nu,
            r_s=r_s,
            r_q_eff=r_q_corr,
            r_d=r_d,
            r_g=r_g,
            mu_val=sigma * gap_mu,
            r_ls_extra=dl_a * ds_a,
            r_nq_extra=dn_a * dq_a,
            sys_mat=sys_mat,
            fac=fac,
        )

        tau = 0.99 if gap_mu < 1.0e-3 else 0.95
        ap = min(1.0, tau * _max_step_to_unit_ball(d_hat, dd))
        neg_s = ds < 0.0
        if np.any(neg_s):
            ap = min(ap, tau * float(np.min(-s[neg_s] / ds[neg_s])))
        if dq < 0.0:
            ap = min(ap, tau * (-q / dq))

        ad = 1.0
        neg_l = dl < 0.0
        if np.any(neg_l):
            ad = min(ad, tau * float(np.min(-lam[neg_l] / dl[neg_l])))
        if dn < 0.0:
            ad = min(ad, tau * (-nu / dn))

        alpha = min(ap, ad)
        if alpha <= 1.0e-14:
            break

        d_hat = d_hat + alpha * dd
        gamma_hat = gamma_hat + alpha * dg
        s = np.maximum(s + alpha * ds, 1.0e-16)
        q = max(0.5 * (1.0 - float(np.dot(d_hat, d_hat))), 1.0e-16)
        lam = np.maximum(lam + alpha * dl, 1.0e-16)
        nu = max(nu + alpha * dn, 1.0e-16)

    _eval_and_track(d_hat, lam)
    gamma_mid = 0.5 * (best_gp + best_gd)
    return gamma_mid, best_gp, best_gd, best_d, best_lam


def solve_mistake_floor_dual(
    z_mat: np.ndarray,
    w0: np.ndarray,
    r: float,
    v_weights: np.ndarray,
    *,
    b_quant: float | np.ndarray = 0.0,
    m_bounds: np.ndarray | None = None,
    tol: float = 1e-8,
    max_iter: int = 200,
) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Solve certified unavoidable weighted mistake floor (§10.2 / Theorem #148b).

    Maximizes `max_{0 <= lam_i <= v_i / M_i} [-w0^T Z_lam - r ||Z_lam||_2 - sum_i lam_i b_i]`
    jointly with its exact convex primal `min_{||d||_2 <= r} sum_i (v_i / M_i) max(0, -(z_i^T(w0+d)+b_i))`
    via Mehrotra primal-dual interior-point 1-cone SOCP.
    Returns `(certified_floor, primal_hinge_upper, d_hinge_min, lam_opt, m_bounds_used)`.
    """
    _cap_openblas_threads(1)
    z_f64 = np.asarray(z_mat, dtype=np.float64)
    w0_f64 = np.asarray(w0, dtype=np.float64).reshape(-1)
    if z_f64.ndim != 2 or z_f64.shape[1] != w0_f64.shape[0]:
        raise ValueError(f"Expected z_mat [N, {w0_f64.shape[0]}], got {z_f64.shape}")
    if not np.all(np.isfinite(z_f64)) or not np.all(np.isfinite(w0_f64)):
        raise ValueError("z_mat and w0 must be finite")
    n, dim = z_f64.shape
    r_val = float(r)
    if not math.isfinite(r_val) or r_val < 0.0:
        raise ValueError(f"r must be finite and >= 0, got {r}")

    v_arr = _as_nonneg_vector(v_weights, n, "v_weights")
    b_arr = _as_nonneg_vector(b_quant, n, "b_quant")

    a_vec = z_f64 @ w0_f64
    z_norms = np.linalg.norm(z_f64, axis=1)
    min_valid_m = np.abs(a_vec) + r_val * z_norms + b_arr
    if m_bounds is None:
        m_used = min_valid_m
    else:
        m_in = _as_nonneg_vector(m_bounds, n, "m_bounds")
        if np.any(m_in + 1.0e-12 < min_valid_m):
            raise ValueError("m_bounds must satisfy M_i >= |w0^T z_i| + r ||z_i||_2 + b_i")
        m_used = np.maximum(m_in, min_valid_m)

    u_full = np.zeros((n,), dtype=np.float64)
    active = (v_arr > 0.0) & (m_used > 1.0e-15)
    u_full[active] = v_arr[active] / m_used[active]
    c_full = a_vec + b_arr

    act_idx = np.flatnonzero(active)
    if act_idx.size == 0 or float(np.min(c_full[act_idx])) >= 0.0:
        return (
            0.0,
            0.0,
            np.zeros((dim,), dtype=np.float64),
            np.zeros((n,), dtype=np.float64),
            m_used,
        )

    if r_val == 0.0 or float(np.max(z_norms[act_idx])) <= 1.0e-15:
        neg_a = c_full[act_idx] < 0.0
        lam_out = np.zeros((n,), dtype=np.float64)
        lam_out[act_idx[neg_a]] = u_full[act_idx[neg_a]]
        val = float(np.sum(u_full[act_idx] * np.maximum(0.0, -c_full[act_idx])))
        return val, val, np.zeros((dim,), dtype=np.float64), lam_out, m_used

    z_a = z_f64[act_idx]
    c_a = c_full[act_idx]
    u_a = u_full[act_idx]
    na = int(act_idx.size)

    s_scale = max(float(np.max(np.abs(c_a))), float(np.max(r_val * z_norms[act_idx])), 1.0e-12)
    u_scale = max(float(np.max(u_a)), 1.0e-12)
    c_hat = c_a / s_scale
    z_hat = (r_val / s_scale) * z_a
    u_hat = u_a / u_scale

    # Strictly feasible, centrality-balanced initial point inside unit ball and box (0, u_hat).
    d_hat = np.zeros((dim,), dtype=np.float64)
    t = np.maximum(0.0, -c_hat) + 1.0
    s = t + c_hat
    q = 0.5
    lam = 0.5 * u_hat
    eta = 0.5 * u_hat
    nu = max((float(np.dot(lam, s)) + float(np.dot(eta, t))) / (float(2 * na) * q), 1.0e-4)

    best_d = np.zeros((dim,), dtype=np.float64)
    best_lam_a = np.zeros((na,), dtype=np.float64)
    best_dual = 0.0
    best_primal = float(np.sum(u_a * np.maximum(0.0, -c_a)))

    eye_d = np.eye(dim, dtype=np.float64)
    z0_a = np.zeros((na,), dtype=np.float64)
    obj_scale = s_scale * u_scale
    target_gap = float(tol) * max(best_primal, obj_scale, 1.0)

    def _eval_and_track(dh: np.ndarray, lam_h: np.ndarray) -> tuple[float, float, float]:
        nonlocal best_d, best_lam_a, best_dual, best_primal
        dh_norm = float(np.linalg.norm(dh))
        d_cur = (r_val / dh_norm) * dh if dh_norm > 1.0 else (r_val * dh)
        primal_val = float(np.sum(u_a * np.maximum(0.0, -(c_a + z_a @ d_cur))))

        lam_real = np.clip(u_scale * lam_h, 0.0, u_a)
        z_lam = z_a.T @ lam_real
        dual_val = float(-np.dot(c_a, lam_real) - r_val * float(np.linalg.norm(z_lam)))
        if dual_val < 0.0:
            dual_val = 0.0
            lam_real = np.zeros((na,), dtype=np.float64)

        if primal_val < best_primal:
            best_primal = primal_val
            best_d = d_cur
        if dual_val > best_dual:
            best_dual = dual_val
            best_lam_a = lam_real
        return best_dual, best_primal, best_primal - best_dual

    for _ in range(int(max_iter)):
        _, _, cur_gap = _eval_and_track(d_hat, lam)
        if cur_gap <= target_gap:
            break

        r_s = t + c_hat + z_hat @ d_hat - s
        r_q = 0.5 * (1.0 - float(np.dot(d_hat, d_hat))) - q
        r_d = nu * d_hat - z_hat.T @ lam
        r_t = u_hat - lam - eta

        gap_mu = (float(np.dot(lam, s)) + float(np.dot(eta, t)) + nu * q) / float(2 * na + 1)
        denom = np.maximum(s * eta + lam * t, 1.0e-30)
        w = (lam * eta) / denom
        h_mat = (
            (z_hat.T * w[None, :]) @ z_hat
            + nu * eye_d
            + (nu / max(q, 1.0e-30)) * np.outer(d_hat, d_hat)
        )

        fac: tuple[np.ndarray, bool] | None
        try:
            fac = cho_factor(h_mat, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            fac = None

        dd_a, dt_a, ds_a, dq_a, dl_a, de_a, dn_a = _solve_kkt_floor(
            z_hat=z_hat,
            d_hat=d_hat,
            t=t,
            s=s,
            q=q,
            lam=lam,
            eta=eta,
            nu=nu,
            r_s=r_s,
            r_q_eff=r_q,
            r_d=r_d,
            r_t=r_t,
            denom=denom,
            w=w,
            mu_val=0.0,
            r_ls_extra=z0_a,
            r_et_extra=z0_a,
            r_nq_extra=0.0,
            h_mat=h_mat,
            fac=fac,
        )

        ap_a = min(1.0, _max_step_to_unit_ball(d_hat, dd_a))
        for vec, dvec in ((t, dt_a), (s, ds_a)):
            neg = dvec < 0.0
            if np.any(neg):
                ap_a = min(ap_a, float(np.min(-vec[neg] / dvec[neg])))
        if dq_a < 0.0:
            ap_a = min(ap_a, -q / dq_a)

        ad_a = 1.0
        for vec, dvec in ((lam, dl_a), (eta, de_a)):
            neg = dvec < 0.0
            if np.any(neg):
                ad_a = min(ad_a, float(np.min(-vec[neg] / dvec[neg])))
        if dn_a < 0.0:
            ad_a = min(ad_a, -nu / dn_a)
        a_aff = min(ap_a, ad_a)

        mu_aff = (
            float(np.dot(lam + a_aff * dl_a, s + a_aff * ds_a))
            + float(np.dot(eta + a_aff * de_a, t + a_aff * dt_a))
            + (nu + a_aff * dn_a) * (q + a_aff * dq_a)
        ) / float(2 * na + 1)
        sigma = float(np.clip((max(mu_aff, 0.0) / max(gap_mu, 1.0e-30)) ** 3, 1.0e-4, 0.5))
        r_q_corr = r_q - 0.5 * (a_aff * a_aff) * float(np.dot(dd_a, dd_a))

        dd, dt, ds, dq, dl, de, dn = _solve_kkt_floor(
            z_hat=z_hat,
            d_hat=d_hat,
            t=t,
            s=s,
            q=q,
            lam=lam,
            eta=eta,
            nu=nu,
            r_s=r_s,
            r_q_eff=r_q_corr,
            r_d=r_d,
            r_t=r_t,
            denom=denom,
            w=w,
            mu_val=sigma * gap_mu,
            r_ls_extra=dl_a * ds_a,
            r_et_extra=de_a * dt_a,
            r_nq_extra=dn_a * dq_a,
            h_mat=h_mat,
            fac=fac,
        )

        tau = 0.99 if gap_mu < 1.0e-3 else 0.95
        ap = min(1.0, tau * _max_step_to_unit_ball(d_hat, dd))
        for vec, dvec in ((t, dt), (s, ds)):
            neg = dvec < 0.0
            if np.any(neg):
                ap = min(ap, tau * float(np.min(-vec[neg] / dvec[neg])))
        if dq < 0.0:
            ap = min(ap, tau * (-q / dq))

        ad = 1.0
        for vec, dvec in ((lam, dl), (eta, de)):
            neg = dvec < 0.0
            if np.any(neg):
                ad = min(ad, tau * float(np.min(-vec[neg] / dvec[neg])))
        if dn < 0.0:
            ad = min(ad, tau * (-nu / dn))

        alpha = min(ap, ad)
        if alpha <= 1.0e-14:
            break

        d_hat = d_hat + alpha * dd
        t = np.maximum(t + alpha * dt, 1.0e-16)
        s = np.maximum(s + alpha * ds, 1.0e-16)
        q = max(0.5 * (1.0 - float(np.dot(d_hat, d_hat))), 1.0e-16)
        lam = np.maximum(lam + alpha * dl, 1.0e-16)
        eta = np.maximum(eta + alpha * de, 1.0e-16)
        nu = max(nu + alpha * dn, 1.0e-16)

    _eval_and_track(d_hat, lam)
    lam_full = np.zeros((n,), dtype=np.float64)
    lam_full[act_idx] = best_lam_a
    # Re-evaluate final dual directly on full array to guarantee exact mathematical validity.
    z_lam_full = z_f64.T @ lam_full
    cert_floor = max(
        0.0,
        float(
            -np.dot(w0_f64, z_lam_full)
            - r_val * float(np.linalg.norm(z_lam_full))
            - float(np.dot(lam_full, b_arr))
        ),
    )
    return cert_floor, best_primal, best_d, lam_full, m_used


def solve_radius_gordan_and_mistake_floor(
    z_mat: np.ndarray,
    w0: np.ndarray,
    r: float,
    v_weights: np.ndarray,
    *,
    b_quant: float | np.ndarray = 0.0,
    m_bounds: np.ndarray | None = None,
    tol: float = 1e-8,
    max_iter: int = 200,
) -> RadiusGordanFloorResult:
    """Compute both Theorem #148 certificates: `gamma(r)` and unavoidable weighted mistake floor."""
    _cap_openblas_threads(1)
    z_f64 = np.asarray(z_mat, dtype=np.float64)
    w0_f64 = np.asarray(w0, dtype=np.float64).reshape(-1)
    v_arr = _as_nonneg_vector(v_weights, int(z_f64.shape[0]), "v_weights")

    gamma_r, gp, gd, d_mm, lam_mm = solve_radius_gordan_max_margin(
        z_f64, w0_f64, r, tol=tol, max_iter=max_iter
    )
    floor_val, hinge_ub, d_h, lam_fl, m_used = solve_mistake_floor_dual(
        z_f64, w0_f64, r, v_arr, b_quant=b_quant, m_bounds=m_bounds, tol=tol, max_iter=max_iter
    )

    total_v = float(np.sum(v_arr))
    inc_margins = z_f64 @ w0_f64
    inc_mistakes = float(np.sum(v_arr[inc_margins < 0.0]))
    return RadiusGordanFloorResult(
        radius=float(r),
        gamma_r=gamma_r,
        gamma_primal=gp,
        gamma_dual=gd,
        gamma_duality_gap=max(0.0, gd - gp),
        gamma_feasible=(gp > 0.0),
        d_max_margin=d_mm,
        lam_max_margin=lam_mm,
        certified_mistake_floor=floor_val,
        primal_hinge_upper=hinge_ub,
        floor_duality_gap=max(0.0, hinge_ub - floor_val),
        d_hinge_min=d_h,
        lam_mistake_floor=lam_fl,
        m_bounds=m_used,
        total_utility_weight=total_v,
        floor_fraction_of_weight=(floor_val / total_v) if total_v > 0.0 else 0.0,
        incumbent_weighted_mistakes=inc_mistakes,
    )


def _finite_diff_max_err(
    fn_val_grad: Any,
    x0: np.ndarray,
    *,
    step: float = 1e-6,
) -> float:
    """Central finite-difference check returning `max |g_analytic - g_fd|`."""
    _, g_ana = fn_val_grad(x0)
    g_fd = np.empty_like(x0)
    for i in range(int(x0.size)):
        xp = x0.copy()
        xm = x0.copy()
        xp[i] += step
        xm[i] -= step
        fp, _ = fn_val_grad(xp)
        fm, _ = fn_val_grad(xm)
        g_fd[i] = (fp - fm) / (2.0 * step)
    return float(np.max(np.abs(g_ana - g_fd)))


def _test_cover_and_perm_null() -> dict[str, Any]:
    """Verify Cover's Theorem extremes + stratified permutation null invariants."""
    cov_310 = cover_separability_prob(310, 256)
    cov_2000 = cover_separability_prob(2000, 256)
    cov_2500 = cover_separability_prob(2500, 256)
    if not (cov_310.p_sep > 0.999999 and cov_310.log10_one_minus_p_sep < -29.0):
        raise AssertionError(f"Cover(310, 256) failed: {cov_310}")
    if not (cov_2000.p_sep < 1e-200 and cov_2000.log10_p_sep < -240.0):
        raise AssertionError(f"Cover(2000, 256) failed: {cov_2000}")
    if not (
        cov_2500.p_sep == 0.0
        and math.isfinite(cov_2500.log10_p_sep)
        and abs(cov_2500.log10_p_sep - (-396.146)) < 0.01
    ):
        raise AssertionError(f"Cover(2500, 256) underflow guard failed: {cov_2500}")
    san_nan = _sanitize_json({"nan": float("nan"), "np_nan": np.float64("nan")})
    if san_nan != {"nan": None, "np_nan": None}:
        raise AssertionError(f"_sanitize_json must map NaN -> None (fail-closed), got {san_nan}")

    # Stratified permutation null on planted separable d=64 problem (N=220, 4 strata).
    rng = np.random.default_rng(202607)
    n, d = 220, 64
    x = rng.standard_normal((n, d))
    w_true = rng.standard_normal((d,))
    w_true /= np.linalg.norm(w_true)
    scores = x @ w_true
    labels = np.where(scores >= 0.0, 1.0, -1.0)
    strata = np.arange(n, dtype=np.int64) % 4
    perm_res = gordan_cover_and_perm_null(x, labels, strata=strata, n_perm=25, seed=7)
    if not perm_res.observed_feasible or perm_res.observed_max_margin <= 0.0:
        raise AssertionError(f"Planted separable problem failed LP: {perm_res}")
    if perm_res.null_feasible_rate > 0.05:
        raise AssertionError(
            f"Expected near-zero null separability for N={n}, d={d}, got {perm_res.null_feasible_rate}"
        )
    if perm_res.empirical_p_value_margin > 0.05:
        raise AssertionError(
            f"Expected small empirical p-value, got {perm_res.empirical_p_value_margin}"
        )
    expected_rev = int(np.sum(labels > 0.0))
    counted_rev = sum(cnt[1] for cnt in perm_res.stratum_counts.values())
    if counted_rev != expected_rev:
        raise AssertionError(f"Stratum reversal count mismatch: {counted_rev} != {expected_rev}")
    # Degenerate zero-variance null (all permutations infeasible -> null_std == 0) must never report
    # a misleading 0.0 z-score when observed margin > null_mean + 1e-12, and must serialize cleanly.
    if perm_res.null_margin_std <= 1.0e-15 and (
        (not perm_res.null_degenerate) or perm_res.margin_z_score != float("inf")
    ):
        raise AssertionError(
            f"Degenerate perm null z-score mismatch: degenerate={perm_res.null_degenerate}, "
            f"z={perm_res.margin_z_score!r}"
        )
    sanitized_perm = _sanitize_json(perm_res.to_summary_dict())
    json.dumps(sanitized_perm, allow_nan=False)

    # Indeterminate 0/0 degenerate null (both observed and all permutations infeasible -> None).
    x_infeas = np.vstack([x[:40], -x[:40]])
    lbl_infeas = np.ones((80,), dtype=np.float64)
    lbl_infeas[:40] = 1.0
    lbl_infeas[40:] = 1.0
    perm_00 = gordan_cover_and_perm_null(x_infeas, lbl_infeas, n_perm=5, seed=3)
    if (not perm_00.null_degenerate) or (perm_00.margin_z_score is not None):
        raise AssertionError(
            f"Expected indeterminate 0/0 perm null to yield None z-score, got {perm_00}"
        )
    json.dumps(_sanitize_json(perm_00.to_summary_dict()), allow_nan=False)

    return {
        "cover_310_256_p_sep": cov_310.p_sep,
        "cover_310_256_log10_1mp": cov_310.log10_one_minus_p_sep,
        "cover_2000_256_p_sep": cov_2000.p_sep,
        "cover_2000_256_log10_p": cov_2000.log10_p_sep,
        "cover_2500_256_log10_p": cov_2500.log10_p_sep,
        "perm_obs_margin": perm_res.observed_max_margin,
        "perm_null_feas_rate": perm_res.null_feasible_rate,
        "perm_empirical_p": perm_res.empirical_p_value_margin,
        "perm_margin_z_score": perm_res.margin_z_score,
        "perm_null_degenerate": perm_res.null_degenerate,
    }


def _test_reachable_margins_d256() -> dict[str, Any]:
    """Verify Theorem #145 reachable-margin bound holds 100% under worst-case perturbations."""
    rng = np.random.default_rng(145256)
    n, d = 512, 256
    w0 = rng.standard_normal((d,))
    w0 /= np.linalg.norm(w0)
    # Construct mix of near-boundary and large-margin comparisons with m_i = -w0^T x_i >= 0.
    x_orth = rng.standard_normal((n, d))
    x_orth -= np.outer(x_orth @ w0, w0)
    x_orth /= np.linalg.norm(x_orth, axis=1, keepdims=True)
    margins_target = np.concatenate(
        [rng.uniform(0.01, 0.35, size=n // 2), rng.uniform(0.6, 5.0, size=n - n // 2)]
    )
    x = x_orth - np.outer(margins_target, w0)
    r = 0.304
    b_q = rng.uniform(0.0, 0.02, size=n)

    reach = filter_reachable_margins(x, w0, r, b_quant=b_q)
    if not (0.05 < reach.reachable_fraction < 0.95):
        raise AssertionError(f"Unexpected reachable fraction: {reach.reachable_fraction}")
    unreachable = ~reach.reachable_mask
    # Adversarial worst-case perturbation per row AND 200 global random perturbations.
    worst_scores = (x @ w0) + r * np.linalg.norm(x, axis=1) + b_q
    if np.any(worst_scores[unreachable] > 1.0e-12):
        raise AssertionError("Unreachable row flipped under worst-case perturbation")
    for _ in range(200):
        d_rand = rng.standard_normal((d,))
        d_rand *= rng.uniform(0.0, r) / np.linalg.norm(d_rand)
        e_rand = rng.uniform(-b_q, b_q)
        pert_scores = x @ (w0 + d_rand) + e_rand
        if np.any(pert_scores[unreachable] > 1.0e-12):
            raise AssertionError("Unreachable row flipped under random perturbation")
    return reach.to_summary_dict()


def _test_bregman_boundary_and_grads() -> dict[str, Any]:
    """Verify exact finite-diff gradients (<1e-7) and Bregman > Ridge on boundary-skewed d=64."""
    rng = np.random.default_rng(146147)

    # 1. Exact analytical gradient checks across pairwise + both LSE orientations.
    d_g = 12
    w0_g = rng.standard_normal((d_g,))
    x_pw = rng.standard_normal((24, d_g))
    y_pw = rng.standard_normal((24,))
    x_ord = rng.standard_normal((16, d_g))
    w_s = rng.uniform(0.5, 2.0, size=24)
    p0 = np.concatenate([rng.normal(scale=0.15, size=d_g), [0.35]])

    fd_pw = _finite_diff_max_err(
        lambda p: _bregman_objective_and_grad(
            p,
            x=x_pw,
            y=y_pw,
            w0=w0_g,
            weights=w_s,
            eps=0.4,
            l2_reg=0.05,
            x_ordinary=x_ord,
            ordinary_reg=0.1,
            mode="pairwise",
            legal_mask=None,
            lse_orientation="mean_consistent",
            radius=0.3,
            al_nu=0.2,
            al_rho=3.0,
        ),
        p0,
    )
    x_lse = rng.standard_normal((16, 5, d_g))
    y_lse = rng.standard_normal((16, 5))
    mask_lse = np.ones((16, 5), dtype=np.bool_)
    mask_lse[:, 4] = rng.random(16) > 0.4
    w_lse = rng.uniform(0.5, 2.0, size=16)

    fd_lse_mc = _finite_diff_max_err(
        lambda p: _bregman_objective_and_grad(
            p,
            x=x_lse,
            y=y_lse,
            w0=w0_g,
            weights=w_lse,
            eps=0.5,
            l2_reg=0.03,
            x_ordinary=x_ord,
            ordinary_reg=0.05,
            mode="lse",
            legal_mask=mask_lse,
            lse_orientation="mean_consistent",
            radius=0.4,
            al_nu=0.1,
            al_rho=2.0,
        ),
        p0,
    )
    fd_lse_fkl = _finite_diff_max_err(
        lambda p: _bregman_objective_and_grad(
            p,
            x=x_lse,
            y=y_lse,
            w0=w0_g,
            weights=w_lse,
            eps=0.5,
            l2_reg=0.03,
            x_ordinary=x_ord,
            ordinary_reg=0.05,
            mode="lse",
            legal_mask=mask_lse,
            lse_orientation="forward_kl",
            radius=0.4,
            al_nu=0.1,
            al_rho=2.0,
        ),
        p0,
    )
    for name, err in (
        ("pairwise", fd_pw),
        ("lse_mean_consistent", fd_lse_mc),
        ("lse_forward_kl", fd_lse_fkl),
    ):
        if err >= 1e-7:
            raise AssertionError(f"Finite-diff gradient error too large for {name}: {err:.3e}")

    # 2. Planted boundary-skewed d=64 problem (Report #7 §6 failure mode):
    # Near-boundary roots have positive utility along +u_star, while abundant large-margin
    # unreachable roots carry a strong opposing slope along -u_star (still deeply negative Y).
    d = 64
    w0 = np.zeros((d,), dtype=np.float64)
    w0[0] = 1.0
    u_star = np.zeros((d,), dtype=np.float64)
    u_star[1] = 1.0
    r_ball = 0.35

    def _gen_split(
        n_near: int, n_far: int, rng_s: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        z_near = rng_s.normal(scale=0.18, size=(n_near, d))
        z_near[:, 0] = -rng_s.uniform(0.02, 0.22, size=n_near)
        z_near[:, 1] = rng_s.normal(loc=0.0, scale=1.0, size=n_near)
        mu_near = 4.0 * (z_near[:, 0] + r_ball * z_near[:, 1])
        y_near = mu_near + rng_s.normal(scale=0.25, size=n_near)

        z_far = rng_s.normal(scale=0.18, size=(n_far, d))
        z_far[:, 0] = -rng_s.uniform(4.5, 7.5, size=n_far)
        z_far[:, 1] = rng_s.normal(loc=0.0, scale=1.2, size=n_far)
        # Opposing slope in u_star on unreachable large-margin roots; incumbent still strongly wins.
        mu_far = 2.0 * z_far[:, 0] - 5.0 * z_far[:, 1]
        mu_far = np.minimum(mu_far, -1.5)
        y_far = mu_far + rng_s.normal(scale=0.25, size=n_far)

        return (
            np.vstack([z_near, z_far]),
            np.concatenate([y_near, y_far]),
            np.concatenate([mu_near, mu_far]),
        )

    x_tr, y_tr, _ = _gen_split(260, 740, rng)
    x_te, _, mu_te = _gen_split(400, 1000, rng)

    # Unconditional Ridge baseline scaled to exact radius r_ball.
    gram = x_tr.T @ x_tr + 1.0 * np.eye(d)
    v_ridge = np.linalg.solve(gram, x_tr.T @ y_tr)
    d_ridge = v_ridge * (r_ball / max(float(np.linalg.norm(v_ridge)), 1e-12))

    # Mean-consistent Bregman boundary readout fit on the exact same unfiltered training split.
    breg_res = fit_bregman_boundary_readout(
        x_tr,
        y_tr,
        w0,
        r=r_ball,
        eps=0.35,
        l2_reg=1e-2,
        x_ordinary=x_tr[260:],
        ordinary_reg=1e-4,
        mode="pairwise",
    )
    if breg_res.d_norm > r_ball + 1e-9:
        raise AssertionError(f"Bregman violated ball constraint: {breg_res.d_norm} > {r_ball}")
    if (
        not math.isfinite(breg_res.kkt_proj_grad_norm_inf)
    ) or breg_res.kkt_proj_grad_norm_inf > 1e-3:
        raise AssertionError(
            f"Bregman active-set KKT residual too large: {breg_res.kkt_proj_grad_norm_inf:.3e} "
            f"(unconstrained grad_norm_inf={breg_res.grad_norm_inf:.3e})"
        )

    # Evaluate deployed greedy decision gain E[mu * 1{(w0 + d)^T x > 0}] on held-out split.
    flips_breg = (x_te @ (w0 + breg_res.d)) > 0.0
    flips_ridge = (x_te @ (w0 + d_ridge)) > 0.0
    gain_breg = float(np.mean(mu_te * flips_breg))
    gain_ridge = float(np.mean(mu_te * flips_ridge))
    cos_breg = float(np.dot(breg_res.d, u_star) / max(breg_res.d_norm, 1e-12))
    cos_ridge = float(np.dot(d_ridge, u_star) / max(float(np.linalg.norm(d_ridge)), 1e-12))

    if not (
        gain_breg > gain_ridge + 0.05 and gain_breg > 0.0 and cos_breg > 0.7 and cos_ridge < 0.0
    ):
        raise AssertionError(
            f"Bregman did not decisively beat Ridge: gain_breg={gain_breg:.4f}, "
            f"gain_ridge={gain_ridge:.4f}, cos_breg={cos_breg:.3f}, cos_ridge={cos_ridge:.3f}"
        )

    # 3. LSE candidate-set Bregman fit sanity check (loss drops and stays inside ball).
    n_c, k_c, d_c = 128, 4, 24
    w0_c = rng.standard_normal((d_c,))
    w0_c /= np.linalg.norm(w0_c)
    d_true_c = rng.standard_normal((d_c,))
    d_true_c *= 0.25 / np.linalg.norm(d_true_c)
    h_cand = rng.standard_normal((n_c, k_c, d_c))
    y_cand = 2.0 * np.einsum("nkd,d->nk", h_cand, w0_c + d_true_c) + rng.normal(
        scale=0.2, size=(n_c, k_c)
    )
    lse_res = fit_bregman_boundary_readout(
        h_cand,
        y_cand,
        w0_c,
        r=0.30,
        eps=0.4,
        l2_reg=1e-2,
        mode="lse",
        lse_orientation="mean_consistent",
    )
    if not (lse_res.loss_final < lse_res.loss_initial and lse_res.d_norm <= 0.30 + 1e-9):
        raise AssertionError(f"LSE Bregman fit failed: {lse_res.to_summary_dict()}")

    # 4. Active-ball Rockafellar AL regression on non-convex Bregman pairwise fit (Wave-99A P1-4).
    rng_al = np.random.default_rng(501)
    x_al = rng_al.normal(scale=3.0, size=(200, 32))
    w0_al = rng_al.standard_normal((32,))
    w0_al /= np.linalg.norm(w0_al)
    y_al = rng_al.normal(scale=3.0, size=(200,))
    r_al = 0.2
    breg_al = fit_bregman_boundary_readout(
        x_al,
        y_al,
        w0_al,
        r=r_al,
        eps=0.5,
        l2_reg=1e-2,
        mode="pairwise",
    )
    breg_al_rel = abs(breg_al.d_norm - r_al) / r_al
    if (not breg_al.converged) or breg_al.kkt_proj_grad_norm_inf >= 1.0e-5 or breg_al_rel >= 1.0e-6:
        raise AssertionError(
            f"Bregman active-ball AL regression failed: conv={breg_al.converged}, "
            f"d_norm={breg_al.d_norm:.8f} (rel={breg_al_rel:.3e}), "
            f"kkt={breg_al.kkt_proj_grad_norm_inf:.3e}"
        )

    # 5. Mahjong-scale PL120 active-ball Bregman convergence check (Wave-120F P0):
    # N_rel = 2,500, d = 256, r = 0.304, eps = 15.0, top-2 close margins (without the
    # AL projection + log_alpha reset + scaled al_rho fix, step-0 alpha blows up and stalls AL).
    rng_mj = np.random.default_rng(120257)
    n_mj, d_mj, r_mj, eps_mj = 2500, 256, 0.304, 15.0
    w0_mj = rng_mj.standard_normal((d_mj,))
    w0_mj *= 0.8688 / float(np.linalg.norm(w0_mj))
    w0_mj_sq = float(np.dot(w0_mj, w0_mj))
    x_orth_mj = rng_mj.normal(scale=15.0 / math.sqrt(float(d_mj)), size=(n_mj, d_mj))
    x_orth_mj -= np.outer(x_orth_mj @ w0_mj, w0_mj) / w0_mj_sq
    m_inc_mj = rng_mj.uniform(0.01, 0.3, size=(n_mj,))
    x_mj = x_orth_mj - np.outer(m_inc_mj, w0_mj / w0_mj_sq)
    d_true_mj = rng_mj.standard_normal((d_mj,))
    d_true_mj -= float(np.dot(d_true_mj, w0_mj)) * w0_mj / w0_mj_sq
    d_true_mj *= 0.4 / float(np.linalg.norm(d_true_mj))
    y_mj = 15.0 * (x_mj @ (w0_mj + d_true_mj)) + rng_mj.normal(scale=45.0, size=(n_mj,))
    breg_mj = fit_bregman_boundary_readout(
        x_mj,
        y_mj,
        w0_mj,
        r=r_mj,
        eps=eps_mj,
        l2_reg=0.5,
        mode="pairwise",
    )
    if (
        (not breg_mj.converged)
        or (not math.isfinite(breg_mj.kkt_proj_grad_norm_inf))
        or breg_mj.kkt_proj_grad_norm_inf > 1.0e-4
        or breg_mj.loss_final >= breg_mj.loss_initial
        or breg_mj.d_norm > r_mj + 1.0e-9
    ):
        raise AssertionError(
            f"Mahjong-scale Bregman convergence failed: conv={breg_mj.converged}, "
            f"kkt={breg_mj.kkt_proj_grad_norm_inf:.3e}, "
            f"loss={breg_mj.loss_final:.6f} vs init={breg_mj.loss_initial:.6f}, "
            f"d_norm={breg_mj.d_norm:.6f}, alpha={breg_mj.alpha:.4f}"
        )

    return {
        "fd_err_pairwise": fd_pw,
        "fd_err_lse_mean_consistent": fd_lse_mc,
        "fd_err_lse_forward_kl": fd_lse_fkl,
        "gain_bregman": gain_breg,
        "gain_ridge": gain_ridge,
        "cos_bregman_u_star": cos_breg,
        "cos_ridge_u_star": cos_ridge,
        "bregman_d_norm": breg_res.d_norm,
        "bregman_grad_norm_inf": breg_res.grad_norm_inf,
        "bregman_kkt_proj_grad_norm_inf": breg_res.kkt_proj_grad_norm_inf,
        "bregman_al_kkt_proj_grad_norm_inf": breg_al.kkt_proj_grad_norm_inf,
        "bregman_al_rel_radius_err": breg_al_rel,
        "bregman_mahjong_d256_converged": breg_mj.converged,
        "bregman_mahjong_d256_kkt": breg_mj.kkt_proj_grad_norm_inf,
        "bregman_mahjong_d256_loss_init": breg_mj.loss_initial,
        "bregman_mahjong_d256_loss_final": breg_mj.loss_final,
        "bregman_mahjong_d256_alpha": breg_mj.alpha,
        "bregman_mahjong_d256_d_norm": breg_mj.d_norm,
        "lse_loss_init": lse_res.loss_initial,
        "lse_loss_final": lse_res.loss_final,
    }


def _test_radius_gordan_and_floor_d256() -> dict[str, Any]:
    """Verify Theorem #148 primal-dual gap < 1e-5 and certified floor <= actual mistakes on d=256."""
    rng = np.random.default_rng(148256)
    n, d = 320, 256
    w0 = rng.standard_normal((d,))
    w0 *= 0.8688 / np.linalg.norm(w0)
    z_mat = rng.normal(scale=0.6, size=(n, d))
    # Inject genuine opposing pairs so a nonzero unavoidable mistake floor exists inside ball r.
    z_mat[1:40:2] = -z_mat[0:40:2] + rng.normal(scale=0.05, size=(20, d))
    r = 0.304
    v_w = rng.uniform(0.5, 5.0, size=n)
    b_q = rng.uniform(0.0, 0.03, size=n)

    cert = solve_radius_gordan_and_mistake_floor(z_mat, w0, r, v_w, b_quant=b_q, tol=1e-8)
    if cert.gamma_duality_gap >= 1e-5:
        raise AssertionError(f"gamma(r) primal-dual gap too large: {cert.gamma_duality_gap:.3e}")
    if cert.floor_duality_gap >= 1e-5:
        raise AssertionError(f"Mistake floor duality gap too large: {cert.floor_duality_gap:.3e}")
    if cert.certified_mistake_floor <= 0.0:
        raise AssertionError(
            f"Expected strictly positive certified floor, got {cert.certified_mistake_floor}"
        )
    if float(np.linalg.norm(cert.d_max_margin)) > r + 1e-9:
        raise AssertionError("d_max_margin exceeded radius r")
    if float(np.linalg.norm(cert.d_hinge_min)) > r + 1e-9:
        raise AssertionError("d_hinge_min exceeded radius r")

    # Verify floor <= actual_weighted_mistakes across 200 random perturbations + worst-case e_i.
    min_actual_rand = float("inf")
    for k in range(200):
        d_rand = rng.standard_normal((d,))
        rad_k = r if k < 50 else float(rng.uniform(0.0, r))
        d_rand *= rad_k / np.linalg.norm(d_rand)
        # Choose e_i = +b_i (best-case quantization trying to AVOID mistakes!) to stress the floor.
        e_best = b_q if (k % 2 == 0) else rng.uniform(-b_q, b_q)
        margins = z_mat @ (w0 + d_rand) + e_best
        actual_mistakes = float(np.sum(v_w[margins < 0.0]))
        min_actual_rand = min(min_actual_rand, actual_mistakes)
        if cert.certified_mistake_floor > actual_mistakes + 1e-9:
            raise AssertionError(
                f"Certificate violated at trial {k}: floor={cert.certified_mistake_floor:.6f} "
                f"> actual={actual_mistakes:.6f}"
            )

    # Check certified floor against the convex hinge minimizer `d_hinge_min` itself under best-case e_i = +b_i.
    opt_d_mistakes = float(np.sum(v_w[(z_mat @ (w0 + cert.d_hinge_min) + b_q) < 0.0]))
    if cert.certified_mistake_floor > opt_d_mistakes + 1e-9:
        raise AssertionError(
            f"Certificate violated at d_hinge_min: floor={cert.certified_mistake_floor:.6f} "
            f"> actual={opt_d_mistakes:.6f}"
        )

    # Verify non-smooth exact opposing-pair optimum (Z_lam = 0 at optimum, closed-form check).
    z_neg = np.array([[1.0, -1.0], [-1.0, -1.0]], dtype=np.float64)
    w0_neg = np.array([0.0, 1.0], dtype=np.float64)
    cert_ns = solve_radius_gordan_and_mistake_floor(
        z_neg, w0_neg, 0.5, np.array([4.0, 4.0], dtype=np.float64), b_quant=0.0, tol=1e-8
    )
    expected_floor = 2.0 * (4.0 / (1.0 + 0.5 * math.sqrt(2.0))) * 0.5
    if (
        abs(cert_ns.gamma_r - (-0.5)) >= 1e-6
        or cert_ns.gamma_duality_gap >= 1e-6
        or abs(cert_ns.certified_mistake_floor - expected_floor) >= 1e-6
        or cert_ns.floor_duality_gap >= 1e-6
    ):
        raise AssertionError(f"Non-smooth exact check failed: {cert_ns.to_summary_dict()}")

    # Also test exact feasible smooth regime (Z_lam != 0) on d=256.
    u_dir = rng.standard_normal((d,))
    u_dir /= np.linalg.norm(u_dir)
    z_feas = rng.normal(scale=0.1, size=(120, d)) + np.outer(rng.uniform(0.5, 1.5, size=120), u_dir)
    w0_zero = np.zeros((d,), dtype=np.float64)
    cert_feas = solve_radius_gordan_and_mistake_floor(
        z_feas, w0_zero, 0.5, np.ones((120,), dtype=np.float64), b_quant=0.0, tol=1e-8
    )
    if not (cert_feas.gamma_feasible and cert_feas.gamma_duality_gap < 1e-5):
        raise AssertionError(f"Feasible d=256 SOCP check failed: {cert_feas.to_summary_dict()}")
    if cert_feas.certified_mistake_floor > 1e-6:
        raise AssertionError(
            f"Feasible problem should have zero floor, got {cert_feas.certified_mistake_floor}"
        )

    return {
        "infeas_d256": cert.to_summary_dict(),
        "min_actual_weighted_mistakes_200_rand": min_actual_rand,
        "feas_d256": cert_feas.to_summary_dict(),
    }


def _test_un_adpo_dr_dpo_d256() -> dict[str, Any]:
    """Verify UN-ADPO + Dr.DPO + DDR exact grads (<1e-8), Lean #156-#157, and 256-D noisy-flip."""
    rng = np.random.default_rng(156157)

    # 1. Exact analytical gradient checks (< 1e-8) across soft/binary + finite/inf/large beta_dro.
    d_g = 16
    x_g = rng.standard_normal((32, d_g))
    m0_g = rng.standard_normal((32,))
    du_g = rng.normal(scale=1.2, size=(32,))
    sigma_g = rng.uniform(0.0, 1.5, size=(32,))
    sigma_g[:4] = 0.0  # Explicitly stress sigma_i = 0 variance floor (Lean #157).
    weights_g = rng.uniform(0.3, 2.5, size=(32,))
    weights_g[0] = 0.0  # Explicitly stress zero-weight pair handling.
    d0_g = rng.normal(scale=0.25, size=(d_g,))

    fd_soft_dro = _finite_diff_max_err(
        lambda dv: un_adpo_dr_dpo_loss_and_grad(
            dv,
            x_g,
            m0_g,
            du_g,
            sigma_g,
            weights=weights_g,
            sigma_0=0.08,
            tau=0.7,
            alpha=1.3,
            beta_dro=0.8,
            l2_anchor=0.05,
            use_soft_target=True,
        ),
        d0_g,
    )
    fd_soft_inf = _finite_diff_max_err(
        lambda dv: un_adpo_dr_dpo_loss_and_grad(
            dv,
            x_g,
            m0_g,
            du_g,
            sigma_g,
            weights=weights_g,
            sigma_0=0.08,
            tau=0.7,
            alpha=1.3,
            beta_dro=float("inf"),
            l2_anchor=0.05,
            use_soft_target=True,
        ),
        d0_g,
    )
    fd_bin_dro = _finite_diff_max_err(
        lambda dv: un_adpo_dr_dpo_loss_and_grad(
            dv,
            x_g,
            m0_g,
            du_g,
            sigma_g,
            weights=weights_g,
            sigma_0=0.08,
            tau=1.1,
            alpha=0.9,
            beta_dro=1.2,
            l2_anchor=0.02,
            use_soft_target=False,
        ),
        d0_g,
    )
    fd_large_beta = _finite_diff_max_err(
        lambda dv: un_adpo_dr_dpo_loss_and_grad(
            dv,
            x_g,
            m0_g,
            du_g,
            sigma_g,
            weights=weights_g,
            sigma_0=0.08,
            tau=0.7,
            alpha=1.3,
            beta_dro=1.0e8,
            l2_anchor=0.05,
            use_soft_target=True,
        ),
        d0_g,
    )
    for name, err in (
        ("soft_dro", fd_soft_dro),
        ("soft_beta_inf", fd_soft_inf),
        ("binary_dro", fd_bin_dro),
        ("large_beta_1e8", fd_large_beta),
    ):
        if err >= 1.0e-8:
            raise AssertionError(
                f"UN-ADPO finite-diff gradient error too large ({name}): {err:.3e}"
            )

    # Verify large-beta continuity to beta_dro = inf (no log(N) cancellation).
    loss_inf, grad_inf = un_adpo_dr_dpo_loss_and_grad(
        d0_g,
        x_g,
        m0_g,
        du_g,
        sigma_g,
        weights=weights_g,
        sigma_0=0.08,
        tau=0.7,
        alpha=1.3,
        beta_dro=float("inf"),
        l2_anchor=0.05,
    )
    loss_big, grad_big = un_adpo_dr_dpo_loss_and_grad(
        d0_g,
        x_g,
        m0_g,
        du_g,
        sigma_g,
        weights=weights_g,
        sigma_0=0.08,
        tau=0.7,
        alpha=1.3,
        beta_dro=1.0e8,
        l2_anchor=0.05,
    )
    if abs(loss_big - loss_inf) >= 1.0e-6 or float(np.max(np.abs(grad_big - grad_inf))) >= 1.0e-6:
        raise AssertionError(
            f"Large-beta limit mismatch: dloss={abs(loss_big - loss_inf):.3e}, "
            f"dgrad={float(np.max(np.abs(grad_big - grad_inf))):.3e}"
        )

    # Verify Lean #156 risk sandwich + strict monotonicity and Lean #157 floored SNR bound.
    _, _, p_u, pos_u, p_pos_u, s_eff_u, inv_tau_u, q_u, omq_u, z_u = _prepare_un_adpo_arrays(
        x=x_g,
        m0=m0_g,
        du=du_g,
        sigma=sigma_g,
        weights=None,
        sigma_0=0.08,
        tau=1.0,
        alpha=1.0,
        beta_dro=0.75,
        l2_anchor=0.0,
        use_soft_target=True,
        z_clip=None,
    )
    if np.any(np.abs(z_u) > np.abs(du_g) / 0.08 + 1.0e-12) or np.any(s_eff_u < 0.08 - 1.0e-15):
        raise AssertionError("Lean #157 floored SNR bound violated")
    _, dro_u, _, omega_u, ell_u, _ = _un_adpo_dr_dpo_eval(
        d0_g,
        x=x_g,
        m0=m0_g,
        p_arr=p_u,
        pos=pos_u,
        p_pos=p_pos_u,
        inv_tau_eff=inv_tau_u,
        q=q_u,
        one_minus_q=omq_u,
        alpha=1.0,
        beta_dro=0.75,
        l2_anchor=0.0,
    )
    neg_ell = -ell_u
    if not (float(np.min(neg_ell)) - 1.0e-12 <= dro_u <= float(np.max(neg_ell)) + 1.0e-12):
        raise AssertionError(
            f"Lean #156 risk sandwich violated: [{np.min(neg_ell)}, {np.max(neg_ell)}] vs {dro_u}"
        )
    order = np.argsort(ell_u)
    if np.any(np.diff(omega_u[order]) < -1.0e-15):
        raise AssertionError("Lean #156 Boltzmann weight monotonicity violated")

    # 2. Synthetic 256-D heteroscedastic benchmark with 25% flipped-sign noisy outliers.
    dim = 256
    n_train = 1600
    n_test = 2000
    k_actions = 4

    w0 = rng.standard_normal((dim,))
    w0 /= np.linalg.norm(w0)
    d_star = rng.standard_normal((dim,))
    d_star -= float(np.dot(d_star, w0)) * w0
    d_star *= 0.85 / float(np.linalg.norm(d_star))
    w_star = w0 + d_star

    # Isotropic unit-variance action-difference pairs X_i = h(a_i^+) - h(a_i^-) in R^256.
    x_tr = rng.standard_normal((n_train, dim))
    du_true = 2.0 * (x_tr @ w_star)

    # Heteroscedastic standard errors spanning high-SNR to very noisy rollouts.
    sigma_tr = np.exp(rng.uniform(math.log(0.05), math.log(2.5), size=n_train))
    du_obs = du_true + rng.normal(loc=0.0, scale=sigma_tr)

    # Inject exactly 25% flipped-sign heavy outliers from the same heteroscedastic pool.
    n_flip = n_train // 4
    flipped_mask = np.zeros((n_train,), dtype=np.bool_)
    flipped_mask[rng.choice(n_train, size=n_flip, replace=False)] = True
    clean_mask = ~flipped_mask
    flip_mag = rng.uniform(1.5, 3.0, size=n_flip)
    du_obs[flipped_mask] = -flip_mag * du_true[flipped_mask] + rng.normal(
        loc=0.0, scale=sigma_tr[flipped_mask]
    )

    # Fit UN-ADPO + Dr.DPO + DDR (unconstrained and active ball-constrained).
    res_un_adpo = fit_un_adpo_dr_dpo_readout(
        x_tr,
        du_obs,
        w0,
        sigma=sigma_tr,
        sigma_0=0.05,
        tau=0.6,
        alpha=1.0,
        beta_dro=0.6,
        l2_anchor=0.25,
        r_max=None,
        use_soft_target=True,
    )
    if res_un_adpo.loss_final >= res_un_adpo.loss_init:
        raise AssertionError(
            f"UN-ADPO loss did not decrease: {res_un_adpo.loss_final} >= {res_un_adpo.loss_init}"
        )
    if res_un_adpo.kkt_proj_grad_norm_inf >= 1.0e-6:
        raise AssertionError(
            f"UN-ADPO unconstrained KKT residual too large: {res_un_adpo.kkt_proj_grad_norm_inf:.3e}"
        )

    # Also verify active Euclidean ball constraint `||d||_2 <= r_tight` KKT optimality.
    r_tight = 0.25
    res_ball = fit_un_adpo_dr_dpo_readout(
        x_tr,
        du_obs,
        w0,
        sigma=sigma_tr,
        sigma_0=0.05,
        tau=0.6,
        alpha=1.0,
        beta_dro=0.6,
        l2_anchor=0.25,
        r_max=r_tight,
        use_soft_target=True,
    )
    if res_ball.d_norm > r_tight + 1.0e-9 or res_ball.kkt_proj_grad_norm_inf >= 1.0e-4:
        raise AssertionError(
            f"UN-ADPO ball constraint check failed: d_norm={res_ball.d_norm:.6f} (r={r_tight}), "
            f"kkt={res_ball.kkt_proj_grad_norm_inf:.3e}"
        )

    # Verify Lean #156 outlier downweighting in live code on true flipped vs clean pairs.
    mean_omega_flipped = float(np.mean(res_un_adpo.omega[flipped_mask]))
    mean_omega_clean = float(np.mean(res_un_adpo.omega[clean_mask]))
    true_flip_clean_ratio = mean_omega_flipped / max(mean_omega_clean, 1.0e-300)
    if not (mean_omega_flipped < 0.5 * mean_omega_clean and res_un_adpo.outlier_weight_ratio < 0.5):
        raise AssertionError(
            f"Dr.DPO failed to downweight flipped outliers: "
            f"mean_flip={mean_omega_flipped:.6e}, mean_clean={mean_omega_clean:.6e}, "
            f"true_ratio={true_flip_clean_ratio:.4f}, fitted_ratio={res_un_adpo.outlier_weight_ratio:.4f}"
        )

    # Baseline 1: Matched-L2 Ridge regression (both standard ridge and w0-anchored ridge).
    gram = x_tr.T @ x_tr + (0.25 * float(n_train)) * np.eye(dim, dtype=np.float64)
    w_ridge = np.linalg.solve(gram, x_tr.T @ du_obs)
    d_ridge_anc = np.linalg.solve(gram, x_tr.T @ (du_obs - x_tr @ w0))
    w_ridge_anc = w0 + d_ridge_anc

    # Baseline 2: Unregularized homoscedastic binary CE (beta_dro=+inf, l2=0, binary targets).
    res_bin_ce = fit_un_adpo_dr_dpo_readout(
        x_tr,
        du_obs,
        w0,
        sigma=0.0,
        sigma_0=0.05,
        tau=0.6,
        alpha=1.0,
        beta_dro=float("inf"),
        l2_anchor=0.0,
        r_max=None,
        use_soft_target=False,
        maxiter=300,
    )

    # Held-out 4-action argmax utility evaluation under true w* = w0 + d*.
    h_te = rng.standard_normal((n_test, k_actions, dim))
    u_true_te = np.einsum("nkd,d->nk", h_te, w_star)

    def _eval_argmax_util(w_vec: np.ndarray) -> float:
        scores_te = np.einsum("nkd,d->nk", h_te, w_vec)
        chosen = np.argmax(scores_te, axis=1)
        return float(np.mean(u_true_te[np.arange(n_test), chosen]))

    util_oracle = _eval_argmax_util(w_star)
    util_w0 = _eval_argmax_util(w0)
    util_un_adpo = _eval_argmax_util(res_un_adpo.w_updated)
    util_ridge = _eval_argmax_util(w_ridge)
    util_ridge_anc = _eval_argmax_util(w_ridge_anc)
    util_bin_ce = _eval_argmax_util(res_bin_ce.w_updated)
    cos_un_adpo_dstar = float(
        np.dot(res_un_adpo.direction, d_star) / max(float(np.linalg.norm(d_star)), 1.0e-15)
    )

    if not (
        util_un_adpo > util_w0 + 0.01
        and util_un_adpo > util_ridge + 0.02
        and util_un_adpo > util_ridge_anc + 0.01
        and util_un_adpo > util_bin_ce + 0.02
    ):
        raise AssertionError(
            f"UN-ADPO + Dr.DPO + DDR did not strictly beat baselines on held-out argmax utility: "
            f"un_adpo={util_un_adpo:.4f}, w0={util_w0:.4f}, ridge={util_ridge:.4f}, "
            f"ridge_anc={util_ridge_anc:.4f}, bin_ce={util_bin_ce:.4f}, oracle={util_oracle:.4f}"
        )

    sanitized_summary = _sanitize_json(res_un_adpo.to_summary_dict())
    json.dumps(sanitized_summary, allow_nan=False)

    # 3. Wave-99A P1-4 regression: Mahjong-scale active ball (`dim=32`, `||X|| ~ 35`, `r_max=0.05` & `0.5`).
    mahjong_ball_metrics: dict[str, dict[str, float | bool]] = {}
    for case_seed, r_case, tau_case, beta_case in (
        (7, 0.05, 0.5, 1.0),
        (3, 0.05, 1.0, 0.5),
        (8, 0.5, 2.0, 0.5),
    ):
        rng_m = np.random.default_rng(case_seed)
        n_m, d_m = 200, 32
        x_m = rng_m.normal(scale=35.0 / math.sqrt(float(d_m)), size=(n_m, d_m))
        w0_m = rng_m.normal(scale=0.1, size=(d_m,))
        du_m = rng_m.normal(scale=5.0, size=(n_m,))
        sig_m = rng_m.uniform(0.05, 0.5, size=(n_m,))
        res_m_unc = fit_un_adpo_dr_dpo_readout(
            x_m,
            du_m,
            w0_m,
            sigma=sig_m,
            sigma_0=0.05,
            tau=tau_case,
            alpha=1.0,
            beta_dro=beta_case,
            l2_anchor=1e-2,
            r_max=None,
            use_soft_target=True,
        )
        if res_m_unc.d_norm <= r_case * 1.05:
            raise AssertionError(
                f"Expected active ball for seed={case_seed}, r={r_case}, got unc d_norm={res_m_unc.d_norm:.6f}"
            )
        res_m = fit_un_adpo_dr_dpo_readout(
            x_m,
            du_m,
            w0_m,
            sigma=sig_m,
            sigma_0=0.05,
            tau=tau_case,
            alpha=1.0,
            beta_dro=beta_case,
            l2_anchor=1e-2,
            r_max=r_case,
            use_soft_target=True,
        )
        rel_r_err = abs(res_m.d_norm - r_case) / r_case
        if (
            (not res_m.converged)
            or res_m.kkt_proj_grad_norm_inf >= 1.0e-5
            or rel_r_err >= 1.0e-6
            or res_m.d_norm > r_case + 1.0e-9
        ):
            raise AssertionError(
                f"Mahjong-scale active ball regression failed (seed={case_seed}, r={r_case}): "
                f"conv={res_m.converged}, d_norm={res_m.d_norm:.8f} (rel={rel_r_err:.3e}), "
                f"kkt={res_m.kkt_proj_grad_norm_inf:.3e}"
            )
        mahjong_ball_metrics[f"seed{case_seed}_r{r_case}"] = {
            "d_norm": res_m.d_norm,
            "rel_radius_err": rel_r_err,
            "kkt_proj_grad_norm_inf": res_m.kkt_proj_grad_norm_inf,
            "converged": res_m.converged,
        }

    # Verify `converged` is never falsely True when optimization stops early with large KKT residual.
    rng_nc = np.random.default_rng(7)
    x_nc = rng_nc.normal(scale=35.0 / math.sqrt(32.0), size=(200, 32))
    w0_nc = rng_nc.normal(scale=0.1, size=(32,))
    du_nc = rng_nc.normal(scale=5.0, size=(200,))
    sig_nc = rng_nc.uniform(0.05, 0.5, size=(200,))
    res_nc = fit_un_adpo_dr_dpo_readout(
        x_nc,
        du_nc,
        w0_nc,
        sigma=sig_nc,
        sigma_0=0.05,
        tau=0.5,
        beta_dro=1.0,
        l2_anchor=1e-2,
        r_max=0.05,
        maxiter=1,
    )
    if res_nc.converged or res_nc.kkt_proj_grad_norm_inf <= 1.0e-5:
        raise AssertionError(
            f"Truncated fit should report converged=False with large KKT, got "
            f"conv={res_nc.converged}, kkt={res_nc.kkt_proj_grad_norm_inf:.3e}"
        )

    # 4. Wave-99A P1-5 regression: zero-weight masked rows (`sigma=1e6, w=0`) must not alter fit.
    rng_mask = np.random.default_rng(995)
    n_act_m, n_zero_m, d_mask = 6, 8, 8
    x_act_m = rng_mask.standard_normal((n_act_m, d_mask))
    du_act_m = rng_mask.normal(scale=1.5, size=(n_act_m,))
    w0_mask = rng_mask.standard_normal((d_mask,))
    w0_mask /= np.linalg.norm(w0_mask)
    sig_act_m = np.full((n_act_m,), 0.1, dtype=np.float64)
    w_act_m = np.ones((n_act_m,), dtype=np.float64)

    x_all_m = np.vstack([x_act_m, rng_mask.standard_normal((n_zero_m, d_mask))])
    du_all_m = np.concatenate([du_act_m, rng_mask.normal(scale=1.5, size=(n_zero_m,))])
    sig_all_m = np.concatenate([sig_act_m, np.full((n_zero_m,), 1.0e6, dtype=np.float64)])
    w_all_m = np.concatenate([w_act_m, np.zeros((n_zero_m,), dtype=np.float64)])

    fit_act_m = fit_un_adpo_dr_dpo_readout(
        x_act_m,
        du_act_m,
        w0_mask,
        sigma=sig_act_m,
        weights=w_act_m,
        sigma_0=0.05,
        tau=1.0,
        beta_dro=0.8,
        l2_anchor=1e-2,
    )
    fit_all_m = fit_un_adpo_dr_dpo_readout(
        x_all_m,
        du_all_m,
        w0_mask,
        sigma=sig_all_m,
        weights=w_all_m,
        sigma_0=0.05,
        tau=1.0,
        beta_dro=0.8,
        l2_anchor=1e-2,
    )
    mask_d_diff = float(np.max(np.abs(fit_all_m.d - fit_act_m.d)))
    mask_loss_diff = abs(fit_all_m.loss_final - fit_act_m.loss_final)
    mask_omega_diff = float(np.max(np.abs(fit_all_m.omega[:n_act_m] - fit_act_m.omega)))
    mask_zero_omega = float(np.max(np.abs(fit_all_m.omega[n_act_m:])))
    if (
        (not fit_act_m.converged)
        or (not fit_all_m.converged)
        or mask_d_diff >= 1.0e-10
        or mask_loss_diff >= 1.0e-10
        or mask_omega_diff >= 1.0e-10
        or mask_zero_omega > 0.0
    ):
        raise AssertionError(
            f"Zero-weight masked-row regression failed: d_diff={mask_d_diff:.3e}, "
            f"loss_diff={mask_loss_diff:.3e}, omega_diff={mask_omega_diff:.3e}, "
            f"zero_omega={mask_zero_omega:.3e}"
        )

    return {
        "fd_err_soft_dro": fd_soft_dro,
        "fd_err_soft_beta_inf": fd_soft_inf,
        "fd_err_binary_dro": fd_bin_dro,
        "fd_err_large_beta_1e8": fd_large_beta,
        "true_flip_clean_omega_ratio": true_flip_clean_ratio,
        "fitted_outlier_weight_ratio": res_un_adpo.outlier_weight_ratio,
        "eff_sample_size": res_un_adpo.eff_sample_size,
        "cos_direction_d_star": cos_un_adpo_dstar,
        "util_oracle": util_oracle,
        "util_un_adpo": util_un_adpo,
        "util_w0": util_w0,
        "util_ridge": util_ridge,
        "util_ridge_anc": util_ridge_anc,
        "util_binary_ce": util_bin_ce,
        "ball_d_norm": res_ball.d_norm,
        "ball_kkt_proj_grad_norm_inf": res_ball.kkt_proj_grad_norm_inf,
        "mahjong_ball_regression": mahjong_ball_metrics,
        "masked_row_d_diff": mask_d_diff,
        "masked_row_loss_diff": mask_loss_diff,
        "summary": sanitized_summary,
    }


def run_self_test(*, json_out: str = "") -> dict[str, Any]:
    """Run pure-CPU self-test covering Report #7 primitives + UN-ADPO/Dr.DPO/DDR in < 3s."""
    _cap_openblas_threads(1)
    t0 = time.perf_counter()
    cov_rep = _test_cover_and_perm_null()
    reach_rep = _test_reachable_margins_d256()
    breg_rep = _test_bregman_boundary_and_grads()
    floor_rep = _test_radius_gordan_and_floor_d256()
    un_adpo_rep = _test_un_adpo_dr_dpo_d256()
    elapsed_s = float(time.perf_counter() - t0)

    report = _sanitize_json(
        {
            "status": "PASS",
            "elapsed_s": elapsed_s,
            "cover_and_perm_null": cov_rep,
            "reachable_margins_d256": reach_rep,
            "bregman_boundary_d64": breg_rep,
            "radius_gordan_and_floor_d256": floor_rep,
            "un_adpo_dr_dpo_d256": un_adpo_rep,
        }
    )
    if json_out:
        out_p = Path(json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    inf_r = floor_rep["infeas_d256"]
    un_fd_max = max(
        un_adpo_rep["fd_err_soft_dro"],
        un_adpo_rep["fd_err_soft_beta_inf"],
        un_adpo_rep["fd_err_binary_dro"],
        un_adpo_rep["fd_err_large_beta_1e8"],
    )
    print(
        f"[diag_readout_boundary] SELF-TEST PASS in {elapsed_s:.3f}s | "
        f"cover(310,256)={cov_rep['cover_310_256_p_sep']:.8f} "
        f"cover(2000,256)=10^{cov_rep['cover_2000_256_log10_p']:.1f} "
        f"perm_p={cov_rep['perm_empirical_p']:.3f} | "
        f"reach={reach_rep['reachable_fraction']:.3f} | "
        f"breg_gain={breg_rep['gain_bregman']:+.4f} vs ridge={breg_rep['gain_ridge']:+.4f} "
        f"fd_max={max(breg_rep['fd_err_pairwise'], breg_rep['fd_err_lse_mean_consistent'], breg_rep['fd_err_lse_forward_kl']):.2e} | "
        f"gamma_gap={inf_r['gamma_duality_gap']:.2e} "
        f"floor={inf_r['certified_mistake_floor']:.3f} <= min_200={floor_rep['min_actual_weighted_mistakes_200_rand']:.3f} "
        f"(floor_gap={inf_r['floor_duality_gap']:.2e}) | "
        f"un_adpo_fd={un_fd_max:.2e} flip_ratio={un_adpo_rep['true_flip_clean_omega_ratio']:.3f} "
        f"util={un_adpo_rep['util_un_adpo']:.4f} > w0={un_adpo_rep['util_w0']:.4f} "
        f"ridge={un_adpo_rep['util_ridge']:.4f} binCE={un_adpo_rep['util_binary_ce']:.4f}",
        flush=True,
    )
    return report


def _run_npz_audit(args: argparse.Namespace) -> dict[str, Any]:
    """Run Report #7 boundary/certificate diagnostics (+ optional UN-ADPO/Dr.DPO) on `.npz` bank."""
    with np.load(args.npz_in, allow_pickle=False) as data:
        x = np.asarray(data["x"], dtype=np.float64)
        y = np.asarray(data["y"], dtype=np.float64).reshape(-1)
        w0 = np.asarray(data["w0"], dtype=np.float64).reshape(-1)
        strata = (
            np.asarray(data["strata"], dtype=np.int64).reshape(-1) if "strata" in data else None
        )
        v_weights = (
            np.asarray(data["v_weights"], dtype=np.float64).reshape(-1)
            if "v_weights" in data
            else np.abs(y)
        )
        b_quant: float | np.ndarray = (
            np.asarray(data["b_quant"], dtype=np.float64).reshape(-1)
            if "b_quant" in data
            else float(args.b_quant)
        )
        has_sigma = ("sigma" in data) or ("se" in data)
        if "sigma" in data:
            sigma: float | np.ndarray = np.asarray(data["sigma"], dtype=np.float64).reshape(-1)
        elif "se" in data:
            sigma = np.asarray(data["se"], dtype=np.float64).reshape(-1)
        else:
            sigma = 0.0
        pair_weights = (
            np.asarray(data["weights"], dtype=np.float64).reshape(-1) if "weights" in data else None
        )

    reach = filter_reachable_margins(x, w0, float(args.radius), b_quant=b_quant)
    breg = fit_bregman_boundary_readout(
        x,
        y,
        w0,
        r=float(args.radius),
        eps=float(args.eps),
        l2_reg=float(args.l2_reg),
        mode="pairwise",
    )
    nz = np.abs(y) > 1.0e-12
    x_nz = x[nz]
    signs_nz = np.where(y[nz] > 0.0, 1.0, -1.0)
    strata_nz = strata[nz] if strata is not None else None
    perm = gordan_cover_and_perm_null(
        x_nz,
        signs_nz,
        strata=strata_nz,
        n_perm=int(args.n_perm),
        seed=int(args.seed),
    )
    z_nz = x_nz * signs_nz[:, None]
    b_nz = b_quant[nz] if isinstance(b_quant, np.ndarray) else b_quant
    floor_res = solve_radius_gordan_and_mistake_floor(
        z_nz, w0, float(args.radius), v_weights[nz], b_quant=b_nz
    )

    report_payload: dict[str, Any] = {
        "npz_in": str(args.npz_in),
        "reachable_margins": reach.to_summary_dict(),
        "bregman_fit": breg.to_summary_dict(),
        "cover_and_perm_null": perm.to_summary_dict(),
        "radius_gordan_and_mistake_floor": floor_res.to_summary_dict(),
    }

    run_un_adpo = (
        bool(getattr(args, "fit_un_adpo", False))
        or has_sigma
        or bool(str(getattr(args, "un_adpo_npz_out", "")).strip())
    )
    if run_un_adpo:
        un_adpo = fit_un_adpo_dr_dpo_readout(
            x,
            y,
            w0,
            sigma=sigma,
            weights=pair_weights,
            sigma_0=float(getattr(args, "sigma_0", 0.05)),
            tau=float(getattr(args, "tau", 1.0)),
            beta_dro=float(getattr(args, "beta_dro", 1.0)),
            l2_anchor=float(getattr(args, "l2_anchor", 1e-2)),
            r_max=float(args.radius),
            use_soft_target=not bool(getattr(args, "un_adpo_binary", False)),
        )
        report_payload["un_adpo_dr_dpo_fit"] = un_adpo.to_summary_dict()
        npz_out = str(getattr(args, "un_adpo_npz_out", "")).strip()
        if npz_out:
            out_npz_p = Path(npz_out)
            out_npz_p.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                out_npz_p,
                direction=un_adpo.direction,
                delta_w=un_adpo.delta_w,
                d_perp=un_adpo.d_perp,
                w0=w0,
                w_updated=un_adpo.w_updated,
                omega=un_adpo.omega,
            )

    report = _sanitize_json(report_payload)
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False), flush=True)
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser for Report #7 readout boundary & certificate diagnostic."""
    p = argparse.ArgumentParser(
        description=(
            "Report #7 Breakthroughs #16, #20 & #21 + Wave-96C UN-ADPO/Dr.DPO/DDR: "
            "Reachable-Margin Filter, Mean-Consistent Bregman Readout Fitter, "
            "Heteroscedastic UN-ADPO + Dr.DPO + DDR Readout Fitter, "
            "Cover + Stratified Permutation Null, and Radius-Constrained Gordan + "
            "Utility-Weighted Mistake Floor Certificate"
        )
    )
    p.add_argument(
        "--self-test",
        action="store_true",
        help="Run pure-CPU d=256/d=64 mathematical self-test suite (< 3s)",
    )
    p.add_argument(
        "--npz-in",
        type=str,
        default="",
        help="Optional saved .npz bank containing x [N,d], y [N], w0 [d] (+ strata, v_weights, b_quant, sigma, weights)",
    )
    p.add_argument("--radius", type=float, default=0.304, help="Perturbation L2 radius r")
    p.add_argument("--b-quant", type=float, default=0.0, help="BF16 quantization slack b_quant")
    p.add_argument("--eps", type=float, default=0.5, help="Bregman smoothing parameter eps > 0")
    p.add_argument("--l2-reg", type=float, default=1e-2, help="L2 trust-region penalty weight")
    p.add_argument(
        "--fit-un-adpo",
        action="store_true",
        help="Fit heteroscedastic UN-ADPO + Dr.DPO + DDR readout candidate during --npz-in audit",
    )
    p.add_argument(
        "--sigma-0",
        type=float,
        default=0.05,
        help="UN-ADPO variance floor sigma_0 > 0 (Lean #157)",
    )
    p.add_argument(
        "--tau",
        type=float,
        default=1.0,
        help="UN-ADPO dimensionless logit temperature tau > 0",
    )
    p.add_argument(
        "--beta-dro",
        type=float,
        default=1.0,
        help="Dr.DPO KL-DRO temperature beta_dro > 0 (inf for standard weighted CE, Lean #156)",
    )
    p.add_argument(
        "--l2-anchor",
        type=float,
        default=1e-2,
        help="DDR L2 anchor penalty weight >= 0 for UN-ADPO + Dr.DPO",
    )
    p.add_argument(
        "--un-adpo-binary",
        action="store_true",
        help="Use binary targets 1{du >= 0} instead of soft Bayesian Phi(z) targets in UN-ADPO",
    )
    p.add_argument(
        "--un-adpo-npz-out",
        type=str,
        default="",
        help="Optional .npz output path for fitted UN-ADPO direction, delta_w, w_updated, omega",
    )
    p.add_argument(
        "--n-perm", type=int, default=100, help="Stratified permutations for Gordan null"
    )
    p.add_argument("--seed", type=int, default=0, help="RNG seed for permutation null")
    p.add_argument("--json-out", type=str, default="", help="Optional JSON report output path")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    _cap_openblas_threads(1)
    args = build_arg_parser().parse_args(argv)
    if args.self_test:
        run_self_test(json_out=str(args.json_out))
        return 0
    if args.npz_in:
        _run_npz_audit(args)
        return 0
    build_arg_parser().print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
