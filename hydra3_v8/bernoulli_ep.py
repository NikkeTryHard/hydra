"""Active Bernoulli-deviance trust-region EP solver.

Extracted from `hydra3_v8.diag_s7_replica_and_dr` without math or logic changes.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, fields
from typing import Any

import numpy as np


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
