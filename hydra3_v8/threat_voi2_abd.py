"""Threat-VOI-2 (piKL 2-Ply Belief Expectimax), ABD Restricted Nash & Multi-Fidelity CRN.

Pure FP64 NumPy math primitives for Hydra3 v8 (zero JAX/GPU/TPU imports):
`pikl_soft_value_np` (ICLR 2023), `threat_voi2_backup_np` (CoG 2024; Lean #175),
`abd_restricted_nash_score_np` (AAMAS 2025; Lean #176), and
`multifidelity_crn_estimate_np` (arXiv:2503.05696; Lean #173).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

SoftminMode = Literal["lse_avg", "boltzmann", "lse"]
MfBetaMode = Literal["cross_fit", "shrunk_ols", "ols", "fixed_1"]


@dataclass(frozen=True)
class ThreatVoi2Result:
    """Outputs of Threat-VOI-2 fusion-free 2-ply public-observation belief expectimax."""

    q0: np.ndarray
    q0_blind: np.ndarray
    q0_fusion: np.ndarray
    r_imm: np.ndarray
    p_surv: np.ndarray
    q1: np.ndarray
    v1_pikl: np.ndarray
    v1_blind: np.ndarray
    v1_fusion: np.ndarray
    pi_star1: np.ndarray
    voi_gain: np.ndarray
    fusion_gap_removed: np.ndarray
    chosen_idx: int
    best_idx: int
    deviated_from_blueprint: bool
    margin_over_blueprint: float


@dataclass(frozen=True)
class AbdResult:
    """Outputs of ABD p-Restricted Nash opponent-reaction portfolio evaluation."""

    q_abd: np.ndarray
    q_base: np.ndarray
    q_worst: np.ndarray
    chosen_idx: int
    worst_mode_idx: np.ndarray
    robustness_penalty: np.ndarray


@dataclass(frozen=True)
class MultiFidelityResult:
    """Outputs of the exact unbiased Multi-Fidelity CRN control-variate estimator."""

    q_mf: np.ndarray
    q_hf: np.ndarray
    c_opt: np.ndarray
    rho: np.ndarray
    var_hf: np.ndarray
    var_mf: np.ndarray
    var_mf_opt: np.ndarray
    vrf: np.ndarray
    m_hf: int
    m_lf_total: int


def _f64(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float64)


def _check_finite(arr: np.ndarray, name: str) -> None:
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{name} must be finite")


def _check_nonneg_finite(arr: np.ndarray, name: str) -> None:
    if not bool(np.all(np.isfinite(arr))) or bool(np.any(arr < 0.0)):
        raise ValueError(f"{name} must be finite and non-negative")


def _check_index(idx: int, upper: int, name: str) -> int:
    if isinstance(idx, (bool, np.bool_)) or not isinstance(idx, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(idx).__name__}")
    val = int(idx)
    if not (0 <= val < upper):
        raise ValueError(f"{name} must be in [0, {upper - 1}], got {val}")
    return val


def _norm_axis(arr: np.ndarray, axis: int) -> tuple[np.ndarray, np.ndarray]:
    """Overflow/underflow-safe max-scaled normalization along `axis`."""
    a_max = np.max(arr, axis=axis, keepdims=True)
    has_pos = a_max > 0.0
    with np.errstate(under="ignore"):
        scaled = np.where(has_pos, arr / np.where(has_pos, a_max, 1.0), 0.0)
        s = np.sum(scaled, axis=axis, keepdims=True)
        probs = np.where(has_pos, scaled / np.where(has_pos, s, 1.0), 0.0)
    return probs, np.squeeze(has_pos, axis=axis)


def pikl_soft_value_np(
    q_vals: np.ndarray,
    pi_prior: np.ndarray,
    lam: float,
    legal_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form piKL soft value & optimal policy for `[..., K]` Q-values and priors."""
    q, pi = _f64(q_vals), _f64(pi_prior)
    if q.ndim < 1 or q.shape[-1] < 1 or pi.shape != q.shape:
        raise ValueError(f"Expected matching [..., K] arrays with K>=1, got {q.shape}, {pi.shape}")
    lam_f = float(lam)
    if math.isnan(lam_f) or lam_f < 0.0:
        raise ValueError(f"lam must be >= 0 (or +inf), got {lam!r}")

    legal = (
        np.ones(q.shape, dtype=bool)
        if legal_mask is None
        else np.broadcast_to(np.asarray(legal_mask, dtype=bool), q.shape)
    )
    _check_nonneg_finite(pi[legal], "pi_prior on legal actions")
    active = legal & (pi > 0.0)
    pi_b, has_pos = _norm_axis(np.where(active, pi, 0.0), axis=-1)
    if not bool(np.all(has_pos)):
        raise ValueError("Every batch slice must have positive pi_prior mass on legal actions")
    # Drop entries whose normalized prior underflowed to 0.0 relative to a huge peer prior.
    active = active & (pi_b > 0.0)
    _check_finite(q[active], "q_vals on active actions")

    q_safe = np.where(active, q, 0.0)
    q_max = np.max(np.where(active, q_safe, -np.inf), axis=-1)
    q_max_e = q_max[..., None]
    with np.errstate(over="ignore"):
        delta = np.where(active, q_safe - q_max_e, 0.0)
        delta_sum = np.sum(pi_b * delta, axis=-1)
    v_blind = _f64(
        np.where(np.isfinite(delta_sum), q_max + delta_sum, np.sum(pi_b * q_safe, axis=-1))
    )

    if lam_f == 0.0:
        pi_star, _ = _norm_axis(np.where(active & (q_safe == q_max_e), pi_b, 0.0), axis=-1)
        return _f64(q_max), pi_star
    if math.isinf(lam_f):
        return v_blind, pi_b.copy()

    q_min = np.min(np.where(active, q_safe, np.inf), axis=-1)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        is_inf_lim = (q_max - q_min) <= 1.0e-16 * lam_f
        scaled_act = np.where(active, delta / lam_f, 0.0)
        log_pi = np.where(active, np.log(np.where(active, pi_b, 1.0)), -np.inf)
        log_w = np.where(active, log_pi + np.where(active, scaled_act, -np.inf), -np.inf)
        max_lw = np.max(log_w, axis=-1, keepdims=True)
        w_norm = np.where(active, np.exp(log_w - max_lw), 0.0)
        sum_w = np.sum(w_norm, axis=-1, keepdims=True)
        pi_star_fin = w_norm / sum_w
        # Exact log1p(sum pi_b * expm1(delta / lam)) prevents cancellation at large lam.
        u = np.sum(np.where(active, pi_b * np.expm1(scaled_act), 0.0), axis=-1)
        log_z = np.where(
            u > -0.5,
            np.log1p(np.where(u > -0.5, u, 0.0)),
            max_lw[..., 0] + np.log(sum_w[..., 0]),
        )
        v_fin = np.clip(q_max + lam_f * log_z, v_blind, q_max)

    return _f64(np.where(is_inf_lim, v_blind, v_fin)), np.where(
        is_inf_lim[..., None], pi_b, pi_star_fin
    )


def threat_voi2_backup_np(
    w0: np.ndarray,
    term_imm: np.ndarray,
    v_imm: np.ndarray,
    p_obs: np.ndarray,
    w1: np.ndarray,
    pi_b1: np.ndarray,
    v_ply2: np.ndarray,
    *,
    pikl_lam: float = 0.05,
    dev_delta: float = 0.0,
    root_blueprint_idx: int = 0,
    legal_ply2: np.ndarray | None = None,
) -> ThreatVoi2Result:
    """Run Threat-VOI-2 fusion-free 2-ply public-observation belief expectimax with piKL backup."""
    w0_a, term_a, v_imm_a = _f64(w0), _f64(term_imm), _f64(v_imm)
    p_obs_a, w1_a, pi_b1_a, v_ply2_a = _f64(p_obs), _f64(w1), _f64(pi_b1), _f64(v_ply2)

    if w0_a.ndim != 1 or w0_a.shape[0] < 1 or term_a.ndim != 2 or term_a.shape[0] < 1:
        raise ValueError(f"Expected w0 [N] and term_imm [K0, N], got {w0_a.shape}, {term_a.shape}")
    k0, n_w = int(term_a.shape[0]), int(term_a.shape[1])
    if term_a.shape[1] != w0_a.shape[0] or v_imm_a.shape != (k0, n_w):
        raise ValueError(
            f"Shape mismatch: w0={w0_a.shape}, term={term_a.shape}, v_imm={v_imm_a.shape}"
        )
    if p_obs_a.ndim != 2 or p_obs_a.shape[0] != k0 or p_obs_a.shape[1] < 1:
        raise ValueError(f"Expected p_obs [K0, B] with B>=1, got {p_obs_a.shape}")
    n_b = int(p_obs_a.shape[1])
    if w1_a.shape != (k0, n_b, n_w) or pi_b1_a.ndim != 3 or pi_b1_a.shape[:2] != (k0, n_b):
        raise ValueError(f"Invalid w1={w1_a.shape} or pi_b1={pi_b1_a.shape}")
    k1 = int(pi_b1_a.shape[2])
    if k1 < 1 or v_ply2_a.shape != (k0, n_b, k1, n_w):
        raise ValueError(f"Invalid K1={k1} or v_ply2={v_ply2_a.shape}")

    bp_idx = _check_index(root_blueprint_idx, k0, "root_blueprint_idx")
    lam_f, delta_f = float(pikl_lam), float(dev_delta)
    if math.isnan(lam_f) or lam_f < 0.0 or not math.isfinite(delta_f) or delta_f < 0.0:
        raise ValueError(f"Invalid pikl_lam={pikl_lam!r} or dev_delta={dev_delta!r}")

    _check_nonneg_finite(w0_a, "w0")
    w0_n, w0_ok = _norm_axis(w0_a, axis=0)
    if not bool(w0_ok):
        raise ValueError("w0 must have positive sum")
    _check_finite(term_a, "term_imm")
    if bool(np.any((term_a < 0.0) | (term_a > 1.0))):
        raise ValueError("term_imm must lie in [0, 1]")
    _check_nonneg_finite(p_obs_a, "p_obs")
    _check_nonneg_finite(w1_a, "w1")

    imm_active = (w0_n[None, :] > 0.0) & (term_a > 0.0)
    _check_finite(v_imm_a[imm_active], "active v_imm")
    r_imm = np.einsum("m,am,am->a", w0_n, term_a, np.where(imm_active, v_imm_a, 0.0))
    p_surv = np.clip(np.einsum("m,am->a", w0_n, 1.0 - term_a), 0.0, 1.0)

    p_obs_n, p_obs_ok = _norm_axis(p_obs_a, axis=1)
    if bool(np.any((p_surv > 0.0) & ~p_obs_ok)):
        raise ValueError("Every surviving root action must have positive p_obs sum")
    stratum_active = (p_surv[:, None] > 0.0) & (p_obs_n > 0.0)

    w1_n, w1_ok = _norm_axis(w1_a, axis=2)
    if bool(np.any(stratum_active & ~w1_ok)):
        raise ValueError("Every active stratum (p_surv > 0 and p_obs > 0) must have positive w1")
    w1_act = stratum_active[:, :, None] & (w1_n > 0.0)
    w1_eff = np.where(w1_act, w1_n, 0.0)

    legal_m = (
        np.ones((k0, n_b, k1), dtype=bool)
        if legal_ply2 is None
        else np.broadcast_to(np.asarray(legal_ply2, dtype=bool), (k0, n_b, k1))
    )
    active_legal = stratum_active[:, :, None] & legal_m
    _check_nonneg_finite(pi_b1_a[active_legal], "active pi_b1")
    pi_b1_n, pi_b1_ok = _norm_axis(np.where(active_legal & (pi_b1_a > 0.0), pi_b1_a, 0.0), axis=2)
    if bool(np.any(stratum_active & ~pi_b1_ok)):
        raise ValueError("Every active stratum must have positive pi_b1 mass on legal actions")

    # Strictly mask ply-2 validation and expectation to active strata, legal actions & live worlds.
    v_mask = legal_m[..., None] & w1_act[:, :, None, :]
    _check_finite(v_ply2_a[v_mask], "active v_ply2")
    v_ply2_safe = np.where(v_mask, v_ply2_a, 0.0)
    q1 = np.einsum("abm,abkm->abk", w1_eff, v_ply2_safe)

    v1_pikl, v1_blind = np.zeros((k0, n_b)), np.zeros((k0, n_b))
    pi_star1 = np.zeros((k0, n_b, k1))
    if bool(np.any(stratum_active)):
        vp, ps = pikl_soft_value_np(
            q1[stratum_active],
            pi_b1_n[stratum_active],
            lam_f,
            legal_mask=legal_m[stratum_active],
        )
        vb, _ = pikl_soft_value_np(
            q1[stratum_active],
            pi_b1_n[stratum_active],
            math.inf,
            legal_mask=legal_m[stratum_active],
        )
        v1_pikl[stratum_active], v1_blind[stratum_active], pi_star1[stratum_active] = vp, vb, ps

    # Support-matched omniscient fusion bound over positive-prior legal Ply-2 actions (`pi_b1 > 0`).
    act_k1 = active_legal & (pi_b1_n > 0.0)
    v_wmax = np.max(
        np.where(act_k1[..., None] & w1_act[:, :, None, :], v_ply2_safe, -np.inf), axis=2
    )
    v1_fusion = np.einsum("abm,abm->ab", w1_eff, np.where(w1_act, v_wmax, 0.0))
    v1_fusion = np.where(stratum_active, np.maximum(v1_fusion, v1_pikl), 0.0)

    q0 = r_imm + p_surv * np.sum(p_obs_n * v1_pikl, axis=1)
    q0_blind = r_imm + p_surv * np.sum(p_obs_n * v1_blind, axis=1)
    q0_fusion = r_imm + p_surv * np.sum(p_obs_n * v1_fusion, axis=1)
    voi_gain = p_surv * np.sum(p_obs_n * np.maximum(v1_pikl - v1_blind, 0.0), axis=1)
    fusion_gap = p_surv * np.sum(p_obs_n * np.maximum(v1_fusion - v1_pikl, 0.0), axis=1)

    best_idx = int(np.argmax(q0))
    margin = float(q0[best_idx] - q0[bp_idx])
    deviated = (best_idx != bp_idx) and (margin > delta_f)
    chosen_idx = best_idx if deviated else bp_idx
    return ThreatVoi2Result(
        q0,
        q0_blind,
        q0_fusion,
        r_imm,
        p_surv,
        q1,
        v1_pikl,
        v1_blind,
        v1_fusion,
        pi_star1,
        voi_gain,
        fusion_gap,
        chosen_idx,
        best_idx,
        deviated,
        margin,
    )


def abd_restricted_nash_score_np(
    q_portfolio: np.ndarray,
    *,
    base_idx: int = 0,
    p_robust: float = 0.25,
    softmin_beta: float | None = None,
    softmin_mode: SoftminMode = "lse_avg",
) -> AbdResult:
    """Compute ABD p-Restricted Nash score over P opponent continuation policies (Lean #176).

    Hard min (`softmin_beta=None`): `(1 - p) * q[:, base_idx] + p * min_m q[:, m]`.
    Smooth softmin (`softmin_beta > 0`):
      - `"lse_avg"` (default, Lean #176 `w115_softminAvg`): `min q <= q_w <= min q + log(P)/beta`
      - `"boltzmann"`: `min q <= sum_m softmax(-beta*q)_m q_m <= lse_avg <= min q + log(P)/beta`
      - `"lse"`: `min q - log(P)/beta <= -(1/beta) logsumexp(-beta*q) <= min q`
    """
    q = _f64(q_portfolio)
    if q.ndim != 2 or min(q.shape) < 1 or not bool(np.all(np.isfinite(q))):
        raise ValueError(f"q_portfolio must be finite 2D [K, P] with K,P>=1, got {q.shape}")
    n_k, n_p = int(q.shape[0]), int(q.shape[1])
    b_idx = _check_index(base_idx, n_p, "base_idx")
    p_f = float(p_robust)
    if not math.isfinite(p_f) or not (0.0 <= p_f <= 1.0):
        raise ValueError(f"p_robust must be in [0, 1], got {p_robust!r}")
    if softmin_mode not in ("lse_avg", "boltzmann", "lse"):
        raise ValueError(f"Invalid softmin_mode={softmin_mode!r}")

    q_base = q[:, b_idx].copy()
    worst_mode_idx = np.argmin(q, axis=1).astype(np.int64)
    q_min = q[np.arange(n_k), worst_mode_idx]
    q_worst = q_min.copy()
    if softmin_beta is not None:
        beta_f = float(softmin_beta)
        if math.isnan(beta_f) or beta_f <= 0.0:
            raise ValueError(f"softmin_beta must be > 0 (or None), got {softmin_beta!r}")
        if not math.isinf(beta_f):
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                shift = q - q_min[:, None]
                span = np.max(q, axis=1) - q_min
                z = -beta_f * shift
                exp_z = np.exp(z)
                sum_exp = np.sum(exp_z, axis=1)
                if softmin_mode == "lse":
                    q_worst = q_min - np.log(sum_exp) / beta_f
                elif softmin_mode == "boltzmann":
                    # Mask zero weights so 0.0 * inf cannot produce NaN at +/-1e308 scales.
                    w_shift = np.where(exp_z > 0.0, (exp_z / sum_exp[:, None]) * shift, 0.0)
                    q_worst = q_min + np.sum(w_shift, axis=1)
                else:
                    # Lean #176 `w115_softminAvg`: exact on constants and subnormal beta -> 0+.
                    is_zero_lim = (beta_f * span) <= 1.0e-16
                    q_mean = q_min + np.mean(np.where(is_zero_lim[:, None], shift, 0.0), axis=1)
                    u = np.mean(np.expm1(z), axis=1)
                    log_avg = np.where(
                        u > -0.5,
                        np.log1p(np.where(u > -0.5, u, 0.0)),
                        np.log(sum_exp) - math.log(float(n_p)),
                    )
                    q_fin = np.clip(
                        q_min - log_avg / beta_f, q_min, q_min + math.log(float(n_p)) / beta_f
                    )
                    q_worst = np.where(is_zero_lim, q_mean, q_fin)

    q_abd = (1.0 - p_f) * q_base + p_f * q_worst
    return AbdResult(q_abd, q_base, q_worst, int(np.argmax(q_abd)), worst_mode_idx, q_base - q_abd)


def _shrunk_mf_coef(
    s_hl: np.ndarray,
    s_ll: np.ndarray,
    s_hh: np.ndarray,
    l_abs: np.ndarray,
    dof: float,
    prior_n: float,
    apply_shrinkage: bool,
) -> np.ndarray:
    """Scale-invariant, F_{-i}-measurable Empirical-Bayes OLS slope with Cauchy dof > 2 guard."""
    if dof <= 2.0:
        return np.zeros_like(s_hl, dtype=np.float64)
    sd_h = np.sqrt(np.maximum(s_hh, 0.0))
    sd_l = np.sqrt(np.maximum(s_ll, 0.0))
    ok = (sd_l > 1.0e-13 * l_abs) & (sd_l > 1.0e-150)
    sd_l_s = np.where(ok, sd_l, 1.0)
    c_ols = np.where(ok, (s_hl / sd_l_s) / sd_l_s, 0.0)
    if not apply_shrinkage:
        return c_ols
    sd_h_s = np.where(sd_h > 0.0, sd_h, 1.0)
    r = np.where(ok & (sd_h > 0.0), np.clip((s_hl / sd_l_s) / sd_h_s, -1.0, 1.0), 0.0)
    r2, dof_e = r * r, max(dof - 2.0, 0.0)
    num = dof_e * r2
    den = num + (1.0 - r2) + prior_n / (dof_e + 1.0)
    return np.where(ok & (den > 0.0), num / np.where(den > 0.0, den, 1.0), 0.0) * c_ols


def multifidelity_crn_estimate_np(
    y_hf: np.ndarray,
    y_lf_coupled: np.ndarray,
    y_lf_extra: np.ndarray,
    *,
    beta_mode: MfBetaMode = "cross_fit",
    shrink_prior_n: float = 4.0,
) -> MultiFidelityResult:
    """Exact unbiased Multi-Fidelity CRN control-variate estimator (Liu et al. 2025; Lean #173).

    Uses `(M_extra / M) * (y_lf_coupled - mean(y_lf_extra))` with F_{-i}-measurable LOO
    `cross_fit` on `(y_hf, y_lf_coupled)` alone, guaranteeing exact zero finite-sample bias.
    """
    yh, ylc, yle = _f64(y_hf), _f64(y_lf_coupled), _f64(y_lf_extra)
    if yh.ndim != 2 or ylc.ndim != 2 or yle.ndim != 2:
        raise ValueError(f"Expected 2D arrays, got {yh.shape}, {ylc.shape}, {yle.shape}")
    k_arms, m_hf, m_extra = int(yh.shape[0]), int(yh.shape[1]), int(yle.shape[1])
    if k_arms < 1 or m_hf < 1 or ylc.shape != (k_arms, m_hf) or yle.shape[0] != k_arms:
        raise ValueError(f"Incompatible shapes: {yh.shape}, {ylc.shape}, {yle.shape}")
    _check_finite(yh, "y_hf")
    _check_finite(ylc, "y_lf_coupled")
    _check_finite(yle, "y_lf_extra")
    if beta_mode not in ("cross_fit", "shrunk_ols", "ols", "fixed_1"):
        raise ValueError(f"Invalid beta_mode={beta_mode!r}")
    prior_f = float(shrink_prior_n)
    if not math.isfinite(prior_f) or prior_f < 0.0:
        raise ValueError(f"shrink_prior_n must be finite and >= 0, got {shrink_prior_n!r}")

    m_total = m_hf + m_extra
    frac = float(m_extra) / float(m_total)
    q_hf, l_c_mean = np.mean(yh, axis=1), np.mean(ylc, axis=1)
    l_e_mean = np.mean(yle, axis=1) if m_extra > 0 else l_c_mean

    dh, dl = yh - q_hf[:, None], ylc - l_c_mean[:, None]
    s_hh, s_ll, s_hl = np.sum(dh * dh, axis=1), np.sum(dl * dl, axis=1), np.sum(dh * dl, axis=1)
    sd_h_f, sd_l_f = np.sqrt(np.maximum(s_hh, 0.0)), np.sqrt(np.maximum(s_ll, 0.0))
    ok_rho = (sd_h_f > 1.0e-150) & (sd_l_f > 1.0e-150) & (sd_l_f > 1.0e-13 * np.abs(l_c_mean))
    rho = np.where(
        ok_rho,
        np.clip((s_hl / np.where(ok_rho, sd_l_f, 1.0)) / np.where(ok_rho, sd_h_f, 1.0), -1.0, 1.0),
        0.0,
    )

    res_cf: np.ndarray | None = None
    if beta_mode == "fixed_1":
        c_opt = np.ones((k_arms,), dtype=np.float64)
        q_mf = q_hf - c_opt * frac * (l_c_mean - l_e_mean)
    elif beta_mode in ("shrunk_ols", "ols"):
        c_opt = _shrunk_mf_coef(
            s_hl, s_ll, s_hh, np.abs(l_c_mean), float(m_hf - 1), prior_f, beta_mode != "ols"
        )
        q_mf = q_hf - c_opt * frac * (l_c_mean - l_e_mean)
    elif m_hf <= 4:
        # Cauchy guard: LOO dof = m_hf - 2 <= 2 has infinite OLS slope variance.
        c_opt, q_mf, res_cf = np.zeros((k_arms,), dtype=np.float64), q_hf.copy(), yh
    else:
        sc = float(m_hf) / float(m_hf - 1)
        s_hh_i = np.maximum(s_hh[:, None] - sc * (dh * dh), 0.0)
        s_ll_i = np.maximum(s_ll[:, None] - sc * (dl * dl), 0.0)
        s_hl_i = s_hl[:, None] - sc * (dh * dl)
        l_mean_i = l_c_mean[:, None] - dl / float(m_hf - 1)
        # Recompute exact LOO moments for high-leverage outliers (at most 2 per row -> O(K * m)).
        bad = (sc * (dl * dl) > 0.5 * s_ll[:, None]) | (sc * (dh * dh) > 0.5 * s_hh[:, None])
        for k_idx, i_idx in np.argwhere(bad):
            ki, ii = int(k_idx), int(i_idx)
            h_s, l_s = np.delete(yh[ki], ii), np.delete(ylc[ki], ii)
            lm_i = float(np.mean(l_s))
            dh_s, dl_s = h_s - float(np.mean(h_s)), l_s - lm_i
            l_mean_i[ki, ii] = lm_i
            s_hh_i[ki, ii] = float(np.dot(dh_s, dh_s))
            s_ll_i[ki, ii] = float(np.dot(dl_s, dl_s))
            s_hl_i[ki, ii] = float(np.dot(dh_s, dl_s))
        c_loo = _shrunk_mf_coef(
            s_hl_i, s_ll_i, s_hh_i, np.abs(l_mean_i), float(m_hf - 2), prior_f, True
        )
        c_opt = np.mean(c_loo, axis=1)
        res_cf = yh if m_extra == 0 else yh - (c_loo * frac) * (ylc - l_e_mean[:, None])
        q_mf = np.mean(res_cf, axis=1)

    if m_hf <= 1:
        z_k = np.zeros((k_arms,), dtype=np.float64)
        var_hf, var_mf, var_mf_opt, vrf = z_k, z_k.copy(), z_k.copy(), np.ones(k_arms)
    else:
        inv_dof = 1.0 / float(m_hf - 1)
        v_h, v_l, cov_hl = s_hh * inv_dof, s_ll * inv_dof, s_hl * inv_dof
        var_hf = v_h / float(m_hf)
        var_mf_opt = np.maximum(var_hf * (1.0 - frac * rho * rho), 0.0)
        if res_cf is not None:
            v_l_ex = np.var(yle, axis=1, ddof=1) if m_extra >= 2 else v_l
            v_ex_term = ((c_opt * frac) ** 2 * v_l_ex / float(m_extra)) if m_extra > 0 else 0.0
            var_mf = np.maximum(np.var(res_cf, axis=1, ddof=1) / float(m_hf) + v_ex_term, 0.0)
        else:
            var_mf = np.maximum(
                var_hf + (frac / float(m_hf)) * (c_opt * c_opt * v_l - 2.0 * c_opt * cov_hl), 0.0
            )
        ok_v = var_mf > 1.0e-30 * var_hf
        vrf = np.where(
            ok_v, var_hf / np.where(ok_v, var_mf, 1.0), np.where(var_hf > 0.0, np.inf, 1.0)
        )

    return MultiFidelityResult(
        q_mf, q_hf, c_opt, rho, var_hf, var_mf, var_mf_opt, vrf, m_hf, m_total
    )
