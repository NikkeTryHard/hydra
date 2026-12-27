"""Hydra3 v8 SNIS tail diagnostics, dynamic MIS quotas, BR-SNIS, and DFA tilt objectives.

Pure FP64 NumPy (zero JAX/GPU/TPU imports) implementing Wave-113B Frontier 1 & Wave-115C:
Vehtari et al. (JMLR 2024) Pareto-k + Zhang & Stephens (2009) GPD estimator, Neyman
dynamic MIS quotas, Cardoso et al. (NeurIPS 2022) i-SIR BR-SNIS, DFA forward-KL tilt,
and Vehtari-gated log-Forward-chi2 (tempered Renyi) DFA tilt.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

_GPD_PRIOR, _GPD_WIP_W, _GPD_WIP_MEAN = 3.0, 10.0, 0.5
_GPD_LOG_SPAN, _MIS_SIG_RON, _MIS_SIG_HV = 300.0, 1.20, 2.05
_TINY, _EPS = float(np.finfo(np.float64).tiny), float(np.finfo(np.float64).eps)


@dataclass(frozen=True, slots=True)
class VehtariDiag:
    """Vehtari et al. (JMLR 2024) Pareto-k tail diagnostic for SNIS log-weights."""

    khat: float
    sigma: float
    khat_cap: float
    is_degenerate: bool
    ess: float
    ess_frac: float
    log_w_std: float
    n_samples: int
    n_tail: int


@dataclass(frozen=True, slots=True)
class BrSnisResult:
    """Outputs of Vehtari-gated Stage-2 BR-SNIS (Iterated SIR, Cardoso et al. 2022)."""

    q_est: np.ndarray
    q_snis: np.ndarray
    used_br_snis: bool
    vehtari: VehtariDiag
    n_waves: int
    burn_in: int
    wave_estimates: np.ndarray
    anchor_indices: np.ndarray


@dataclass(frozen=True, slots=True)
class DfaTiltStepResult:
    """Exact per-root DFA forward-KL gradient and damped diagonal Newton tilt update."""

    grad: np.ndarray
    delta_step: np.ndarray
    new_delta_theta: np.ndarray
    var_q_diag: np.ndarray
    grad_norm: np.ndarray
    step_norm: np.ndarray
    clipped_frac: float
    surrogate_loss: np.ndarray | None


@dataclass(frozen=True, slots=True)
class DfaChi2TiltStepResult:
    """Vehtari-gated log-Forward-chi2 (or tempered Renyi) DFA tilt step outputs."""

    step: DfaTiltStepResult
    vehtari: VehtariDiag
    used_chi2: bool
    beta_eff: float
    u_weights: np.ndarray
    e_u_h: np.ndarray
    var_u_diag: np.ndarray


@dataclass(frozen=True, slots=True)
class ExpFamMoments:
    """Exact partition function, distribution, and moments of a finite exponential family."""

    log_z: float
    probs: np.ndarray
    e_h: np.ndarray
    e_h2: np.ndarray
    var_h: np.ndarray


@dataclass(frozen=True, slots=True)
class DfaExpFamVerifyResult:
    """Finite-difference gradient parity and multi-step KL/ESS lift verification summary."""

    max_abs_grad_err: float
    kl_history: np.ndarray
    ess_pop_history: np.ndarray
    ess_mc_init: float
    ess_mc_final: float
    khat_init: float
    khat_final: float
    theta_final: np.ndarray
    delta_theta_final: np.ndarray


def _as_finite_1d(values: np.ndarray | Sequence[float], name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{name} must be a non-empty finite 1D array, got shape {arr.shape}")
    return arr


def _as_log_weights_1d(values: np.ndarray | Sequence[float], name: str) -> np.ndarray:
    """Validate 1D log-weights allowing partial `-inf` dead-end worlds (rejects NaN/+inf/all -inf)."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or bool(np.any(np.isnan(arr) | np.isposinf(arr))):
        raise ValueError(f"{name} must be non-empty 1D without NaN/+inf, got shape {arr.shape}")
    if not bool(np.any(np.isfinite(arr))):
        raise ValueError(f"{name} must contain at least one finite log-weight")
    return arr


def _as_finite_arr(values: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.shape != shape or not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{name} must be finite with shape {shape}, got {arr.shape}")
    return arr


def _check_nonbool_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(val).__name__}")
    return int(val)


def _softmax_lw(log_w: np.ndarray) -> tuple[np.ndarray, float, float]:
    lw_max = float(np.max(log_w))
    w_raw = np.exp(log_w - lw_max)
    w_sum = float(np.sum(w_raw))
    return w_raw / w_sum, lw_max, math.log(w_sum)


def _sample_cdf(probs: np.ndarray, u: np.ndarray | float) -> np.ndarray:
    cdf = np.cumsum(probs)
    cdf /= cdf[-1]
    return np.minimum(np.searchsorted(cdf, u, side="right"), int(probs.size) - 1)


def _safe_std(vals: np.ndarray) -> float:
    if vals.size <= 1:
        return 0.0
    m_abs = float(np.max(np.abs(vals)))
    return m_abs * float(np.std(vals / m_abs)) if m_abs > 1.0e150 else float(np.std(vals))


def _resolve_var_diag(
    eq: np.ndarray, e_q_h2: np.ndarray | None, var_q_diag: np.ndarray | None
) -> np.ndarray:
    if e_q_h2 is not None and var_q_diag is not None:
        raise ValueError("Pass at most one of e_q_h2 or var_q_diag")
    if var_q_diag is not None:
        v_raw = _as_finite_arr(var_q_diag, eq.shape, "var_q_diag")
        if float(np.min(v_raw)) < -1.0e-12:
            raise ValueError("var_q_diag must be non-negative")
        return np.maximum(v_raw, 0.0)
    if e_q_h2 is not None:
        eq2 = _as_finite_arr(e_q_h2, eq.shape, "e_q_h2")
        if bool(np.any(eq2 < eq * eq - 1.0e-9 * np.maximum(1.0, np.abs(eq2)))):
            raise ValueError("e_q_h2 violates Jensen inequality E[h^2] >= E[h]^2")
        return np.maximum(eq2 - eq * eq, 0.0)
    return np.ones_like(eq, dtype=np.float64)


def _gpdfit_zs(lw_pos: np.ndarray, lw_u: float, lse: float, s_len: int) -> tuple[float, float]:
    """Zhang & Stephens (2009) empirical-Bayes GPD fit on sorted positive log-weight excesses."""
    n = int(lw_pos.size)
    inv_n = 1.0 / float(n)
    alpha = (lw_pos - float(lw_pos[-1])) + np.log(np.maximum(-np.expm1(lw_u - lw_pos), _TINY))
    a_max = float(alpha[-1])
    q_idx = max(0, min(n - 1, math.floor(n / 4.0 + 0.5) - 1))
    span, a_rel = a_max - float(alpha[q_idx]), alpha - a_max
    m = 30 + int(math.sqrt(n))
    c_grid = np.sqrt(float(m) / (np.arange(1, m + 1, dtype=np.float64) - 0.5)) - 1.0
    scale_shift = a_max - lse + math.log(float(s_len))

    if span <= _GPD_LOG_SPAN:
        x = np.exp(a_rel)
        bs = 1.0 - c_grid / (_GPD_PRIOR * float(x[q_idx]))
        nz, xm, x2m = np.abs(bs) < 1.0e-10, float(np.mean(x)), float(np.mean(x * x))
        ks_r = np.mean(np.log1p(np.maximum(-bs[:, None] * x[None, :], -1.0 + 1.0e-15)), axis=1)
        ks = np.where(nz, -bs * xm - 0.5 * bs * bs * x2m, ks_r)
        inv_nz = 1.0 / np.maximum(xm + 0.5 * bs * x2m, 1.0e-300)
        inv_s = np.where(nz, inv_nz, np.maximum(-bs / np.where(nz, -1.0, ks), 1.0e-300))
        ll_per = np.log(inv_s) - ks - 1.0
        w = _softmax_lw(float(n) * (ll_per - float(np.max(ll_per))))[0]
        keep = w >= 10.0 * _EPS
        if bool(np.any(keep)):
            w, bs = w[keep] / float(np.sum(w[keep])), bs[keep]
        bp = float(np.sum(bs * w))
        k_raw = (
            -bp * xm - 0.5 * bp * bp * x2m
            if abs(bp) < 1.0e-10
            else float(np.mean(np.log1p(np.maximum(-bp * x, -1.0 + 1.0e-15))))
        )
        sig_u = xm + 0.5 * bp * x2m if abs(bp) < 1.0e-10 else -k_raw / bp
        sigma = max(0.0, float(sig_u)) * math.exp(scale_shift)
    else:
        log_nb = np.log(c_grid / _GPD_PRIOR) + span
        ks = np.sum(np.logaddexp(0.0, log_nb[:, None] + a_rel[None, :]) * inv_n, axis=1)
        ll_per = log_nb - np.log(np.maximum(ks, 1.0e-300)) - ks - 1.0
        ll = float(n) * (ll_per - float(np.max(ll_per)))
        _, ll_max, ll_lse = _softmax_lw(ll)
        _, t_max, t_lse = _softmax_lw((ll - ll_max - ll_lse) + log_nb)
        k_raw = float(np.sum(np.logaddexp(0.0, (t_max + t_lse) + a_rel) * inv_n))
        log_sig = math.log(max(k_raw, 1.0e-300)) - (t_max + t_lse) + scale_shift
        sigma = 0.0 if log_sig < -745.0 else math.exp(min(log_sig, 700.0))

    w_data = float(n) / (float(n) + _GPD_WIP_W)
    return float(w_data * k_raw + (1.0 - w_data) * _GPD_WIP_MEAN), float(sigma)


def compute_vehtari_khat_np(log_w: np.ndarray | Sequence[float]) -> VehtariDiag:
    """Compute Vehtari et al. (JMLR 2024) Pareto-k tail diagnostic for SNIS log-weights."""
    lw_raw = _as_log_weights_1d(log_w, "log_w")
    probs, lw_max, lse = _softmax_lw(lw_raw)
    lw_all, s_len = lw_raw - lw_max, int(lw_raw.size)
    lw_fin = lw_all[np.isfinite(lw_raw)]
    n_fin = int(lw_fin.size)
    ess = min(float(s_len), max(1.0, 1.0 / max(float(np.sum(probs * probs)), 1.0e-300)))
    ess_frac = ess / float(s_len)
    khat_cap = 0.0 if s_len <= 10 else min(1.0 - 1.0 / math.log10(float(s_len)), 0.7)
    m_tail = min(int(0.2 * s_len), int(3.0 * math.sqrt(float(s_len))))
    khat, sigma, is_degen = 0.0, 0.0, False
    if s_len > 1:
        if n_fin == 1:
            khat, is_degen = max(1.0, khat_cap + 1.0), True
        elif n_fin < s_len or float(np.ptp(lw_fin)) > 0.0:
            lw_s = np.sort(lw_all)
            if m_tail < 1:
                khat = float(lw_s[-1] - lw_s[-2])
                is_degen = bool(khat > khat_cap and ess_frac < 0.90)
            else:
                lw_u = float(lw_s[s_len - m_tail - 1])
                lw_pos = lw_s[s_len - m_tail :][lw_s[s_len - m_tail :] > lw_u]
                if lw_pos.size == 1:
                    exc = float(lw_pos[0] - lw_u)
                    w_d = 1.0 / (1.0 + _GPD_WIP_W)
                    khat = (
                        min(exc, 0.5 * khat_cap)
                        if ess_frac >= 0.90
                        else w_d * exc + (1.0 - w_d) * _GPD_WIP_MEAN
                    )
                elif lw_pos.size >= 2:
                    khat, sigma = _gpdfit_zs(lw_pos, lw_u, lse, s_len)
                is_degen = bool(khat > khat_cap)
    return VehtariDiag(
        khat, sigma, khat_cap, is_degen, ess, ess_frac, _safe_std(lw_fin), s_len, m_tail
    )


def allocate_dynamic_mis_quotas_batch_np(
    p_ron_g: np.ndarray | Sequence[float],
    p_hv_g: np.ndarray | Sequence[float],
    *,
    k_total: int = 192,
    k_ord_min: int = 64,
    k_branch_floor: int = 16,
    has_e: bool | np.ndarray | Sequence[bool] = True,
    has_v: bool | np.ndarray | Sequence[bool] = True,
) -> np.ndarray:
    """Vectorized Neyman per-root defensive MIS quota allocator returning int32 `[G, 3]`.

    `has_e` and `has_v` are independent branch-enable flags; disabled branches receive `0`
    and active rows always satisfy `k_ord + k_ron + k_hv == k_total`.
    """
    kt = _check_nonbool_int(k_total, "k_total")
    ko_min = _check_nonbool_int(k_ord_min, "k_ord_min")
    k_fl = _check_nonbool_int(k_branch_floor, "k_branch_floor")
    if kt < 1 or ko_min < 0 or k_fl < 0:
        raise ValueError(f"Invalid MIS bounds: {(kt, ko_min, k_fl)}")
    pr = _as_finite_1d(p_ron_g, "p_ron_g")
    ph, g_len = _as_finite_arr(p_hv_g, pr.shape, "p_hv_g"), int(pr.size)
    pr_c = np.clip(pr, 0.0, 1.0)
    ph_c = np.clip(ph, 0.0, pr_c)
    he, hv = (np.broadcast_to(np.asarray(b, dtype=bool), (g_len,)) for b in (has_e, has_v))
    fl = np.column_stack([np.full(g_len, float(ko_min)), he * float(k_fl), hv * float(k_fl)])
    if bool(np.any(np.sum(fl, axis=1) > float(kt))):
        raise ValueError(f"Minimum floor sum exceeds k_total={kt}")
    active = np.column_stack([np.ones(g_len, dtype=bool), he, hv])
    w_ord = np.sqrt(np.maximum(1.0 - pr_c, 0.0))
    w = np.column_stack(
        [w_ord, he * _MIS_SIG_RON * np.sqrt(pr_c), hv * _MIS_SIG_HV * np.sqrt(ph_c)]
    )
    free, q = active.copy(), fl.copy()
    for _ in range(3):
        rem = float(kt) - np.sum(np.where(free, 0.0, fl), axis=1, keepdims=True)
        wf = np.where(free, w, 0.0)
        ws = np.sum(wf, axis=1, keepdims=True)
        qc = np.where(free, rem * (wf / np.where(ws > 0.0, ws, 1.0)), fl)
        zw = ws[:, 0] <= 0.0
        if bool(np.any(zw)):
            qc[zw, :] = fl[zw, :]
            qc[zw, 0] = float(kt) - fl[zw, 1] - fl[zw, 2]
        viol, q = free & (qc < fl - 1.0e-12), np.maximum(qc, fl)
        if not bool(np.any(viol)):
            break
        free &= ~viol
    q = np.where(active, q, 0.0)
    k_base = np.maximum(np.floor(q).astype(np.int64), fl.astype(np.int64))
    frac = np.where(active, q - k_base.astype(np.float64), -1.0)
    deficit = kt - np.sum(k_base, axis=1)
    order = np.argsort(-(frac + np.array([2.0e-12, 1.0e-12, 0.0])[None, :]), axis=1)
    rows = np.arange(g_len, dtype=np.intp)
    for slot in range(3):
        k_base[rows[deficit > slot], order[deficit > slot, slot]] += 1
    return k_base.astype(np.int32)


def allocate_dynamic_mis_quotas_np(
    p_ron: float,
    p_hv: float,
    *,
    k_total: int = 192,
    k_ord_min: int = 64,
    k_branch_floor: int = 16,
    has_e: bool = True,
    has_v: bool = True,
) -> tuple[int, int, int]:
    """Allocate per-root defensive MIS quotas `(k_ord, k_ron, k_hv)` summing to `k_total`.

    `has_e` and `has_v` are independent branch-enable flags; disabled branches receive `0`.
    """
    out = allocate_dynamic_mis_quotas_batch_np(
        [float(p_ron)],
        [float(p_hv)],
        k_total=k_total,
        k_ord_min=k_ord_min,
        k_branch_floor=k_branch_floor,
        has_e=has_e,
        has_v=has_v,
    )
    return int(out[0, 0]), int(out[0, 1]), int(out[0, 2])


def br_snis_iterated_sir_np(
    log_w: np.ndarray | Sequence[float],
    f_vals: np.ndarray | Sequence[Any],
    *,
    n_waves: int = 2,
    burn_in: int = 1,
    khat_gate: float = 0.562,
    seed: int = 0,
) -> BrSnisResult:
    """Vehtari-gated Stage-2 BR-SNIS via Iterated SIR (Cardoso et al., NeurIPS 2022).

    Assumes exchangeable draws from proposal `q`; valid particle indices are randomly permuted
    via `seed` before wave splitting so ordered/stratified MIS buffers never incur wave bias.
    """
    lw = _as_log_weights_1d(log_w, "log_w")
    s_len = int(lw.size)
    nw = _check_nonbool_int(n_waves, "n_waves")
    bi = _check_nonbool_int(burn_in, "burn_in")
    if math.isnan(float(khat_gate)):
        raise ValueError("khat_gate must not be NaN")
    if nw < 2 or not (0 <= bi < nw) or s_len < nw + 1:
        raise ValueError(f"Invalid wave setup: S={s_len}, n_waves={nw}, burn_in={bi}")

    f_arr = np.asarray(f_vals, dtype=np.float64)
    if f_arr.ndim not in (1, 2) or f_arr.shape[0] != s_len or f_arr.size == 0:
        raise ValueError(f"f_vals must have shape ({s_len},) or ({s_len}, D)")
    is_1d = f_arr.ndim == 1
    f_2d = f_arr[:, None] if is_1d else f_arr
    valid_idx = np.flatnonzero(np.isfinite(lw))
    if not bool(np.all(np.isfinite(f_2d[valid_idx]))):
        raise ValueError("f_vals contains non-finite values on valid log_w entries")

    n_cols = int(f_2d.shape[1])
    vehtari = compute_vehtari_khat_np(lw)
    q_snis_2d = _softmax_lw(lw[valid_idx])[0] @ f_2d[valid_idx]
    q_snis = np.asarray(q_snis_2d[0], dtype=np.float64) if is_1d else q_snis_2d.copy()
    if vehtari.khat > float(khat_gate) or int(valid_idx.size) < nw + 1:
        empty = np.empty((0,) if is_1d else (0, n_cols), dtype=np.float64)
        return BrSnisResult(
            q_snis.copy(), q_snis, False, vehtari, nw, bi, empty, np.empty((0,), np.int64)
        )

    rng = np.random.default_rng(seed)
    perm = rng.permutation(valid_idx)
    p_base, rem = divmod(int(valid_idx.size) + nw - 1, nw)
    w_ests, anchors = np.empty((nw, n_cols), np.float64), np.empty((nw,), np.int64)
    cursor, anchor_idx = 0, -1
    for ell in range(nw):
        n_fresh = p_base + rem if ell == 0 else p_base - 1
        fresh = perm[cursor : cursor + n_fresh]
        cursor += n_fresh
        pool = fresh if ell == 0 else np.concatenate((np.array([anchor_idx], np.int64), fresh))
        p_pool = _softmax_lw(lw[pool])[0]
        w_ests[ell] = p_pool @ f_2d[pool]
        anchor_idx = int(pool[int(_sample_cdf(p_pool, float(rng.random())))])
        anchors[ell] = anchor_idx

    q_br = np.mean(w_ests[bi:], axis=0)
    q_out = np.asarray(q_br[0], dtype=np.float64) if is_1d else q_br
    return BrSnisResult(
        q_out, q_snis, True, vehtari, nw, bi, w_ests[:, 0] if is_1d else w_ests, anchors
    )


def dfa_forward_kl_tilt_step_np(
    e_q_h: np.ndarray,
    e_pstar_h: np.ndarray,
    delta_theta: np.ndarray,
    *,
    e_q_h2: np.ndarray | None = None,
    var_q_diag: np.ndarray | None = None,
    l2_reg: float = 0.0,
    damping: float = 1.0e-2,
    max_step: float = 1.0,
    step_size: float = 1.0,
    log_z_q: np.ndarray | None = None,
    base_theta: np.ndarray | None = None,
) -> DfaTiltStepResult:
    """Exact per-root DFA forward-KL gradient and damped diagonal natural-gradient step."""
    eq = np.asarray(e_q_h, dtype=np.float64)
    if eq.ndim < 1 or eq.size == 0 or not bool(np.all(np.isfinite(eq))):
        raise ValueError(f"e_q_h must be non-empty finite >= 1D, got shape {eq.shape}")
    ep = _as_finite_arr(e_pstar_h, eq.shape, "e_pstar_h")
    dt = _as_finite_arr(delta_theta, eq.shape, "delta_theta")
    fin_hp = all(math.isfinite(x) for x in (l2_reg, damping, step_size))
    if (
        l2_reg < 0.0
        or min(damping, step_size, max_step) <= 0.0
        or math.isnan(max_step)
        or not fin_hp
    ):
        raise ValueError("Invalid l2_reg, damping, step_size, or max_step")
    var_diag = _resolve_var_diag(eq, e_q_h2, var_q_diag)
    grad = (eq - ep) + float(l2_reg) * dt
    with np.errstate(over="ignore", invalid="ignore"):
        delta_raw = -float(step_size) * grad / (var_diag + float(l2_reg) + float(damping))
    if not bool(np.all(np.isfinite(delta_raw))):
        raise ValueError("Non-finite Newton step encountered")
    raw_norm = np.linalg.norm(delta_raw, axis=-1)
    if math.isfinite(max_step):
        clipped = raw_norm > float(max_step)
        scale = np.where(clipped, float(max_step) / np.maximum(raw_norm, 1.0e-30), 1.0)
        delta_step, clipped_frac = delta_raw * scale[..., None], float(np.mean(clipped))
    else:
        delta_step, clipped_frac = delta_raw, 0.0

    surr: np.ndarray | None = None
    if log_z_q is not None:
        lz = _as_finite_arr(log_z_q, eq.shape[:-1], "log_z_q")
        th_eff = (
            dt if base_theta is None else _as_finite_arr(base_theta, eq.shape, "base_theta") + dt
        )
        surr = lz - np.sum(th_eff * ep, axis=-1) + 0.5 * float(l2_reg) * np.sum(dt * dt, axis=-1)
    g_n, s_n = np.linalg.norm(grad, axis=-1), np.linalg.norm(delta_step, axis=-1)
    return DfaTiltStepResult(
        grad, delta_step, dt + delta_step, var_diag, g_n, s_n, clipped_frac, surr
    )


def dfa_forward_chi2_tilt_step_np(
    e_q_h: np.ndarray,
    phi_samples: np.ndarray,
    log_w: np.ndarray | Sequence[float],
    delta_theta: np.ndarray,
    *,
    e_q_h2: np.ndarray | None = None,
    var_q_diag: np.ndarray | None = None,
    beta: float = 2.0,
    khat_cap_chi2: float = 0.35,
    l2_reg: float = 0.0,
    damping: float = 1.0e-2,
    max_step: float = 1.0,
    step_size: float = 1.0,
    log_z_q: np.ndarray | None = None,
    base_theta: np.ndarray | None = None,
) -> DfaChi2TiltStepResult:
    """Vehtari-gated log-Forward-chi2 (`beta=2`) / tempered Renyi (`beta in (1, 2]`) DFA tilt.

    Uses `u = softmax(beta * log_w)` and exact diagonal Hessian `var_q + (beta - 1) * var_u`;
    when Vehtari `khat > khat_cap_chi2`, safely falls back to `beta_eff = 1.0` Forward-KL.
    """
    eq = _as_finite_1d(e_q_h, "e_q_h")
    lw = _as_log_weights_1d(log_w, "log_w")
    phi = np.asarray(phi_samples, dtype=np.float64)
    if phi.ndim != 2 or phi.shape != (lw.size, eq.size):
        raise ValueError(f"phi_samples must have shape ({lw.size}, {eq.size}), got {phi.shape}")
    valid = np.isfinite(lw)
    if not bool(np.all(np.isfinite(phi[valid]))):
        raise ValueError("phi_samples contains non-finite values on valid log_w entries")
    if not math.isfinite(beta) or not (1.0 < beta <= 2.0):
        raise ValueError(f"beta must be finite in (1.0, 2.0], got {beta}")
    if math.isnan(float(khat_cap_chi2)):
        raise ValueError("khat_cap_chi2 must not be NaN")

    vehtari = compute_vehtari_khat_np(lw)
    used_chi2 = bool(vehtari.khat <= float(khat_cap_chi2))
    beta_eff = float(beta) if used_chi2 else 1.0
    u = _softmax_lw(beta_eff * lw)[0]
    u_v, phi_v = u[valid], phi[valid]
    e_u = u_v @ phi_v
    var_u = np.maximum(u_v @ ((phi_v - e_u[None, :]) ** 2), 0.0)
    curv = _resolve_var_diag(eq, e_q_h2, var_q_diag) + (beta_eff - 1.0) * var_u
    step = dfa_forward_kl_tilt_step_np(
        eq,
        e_u,
        delta_theta,
        var_q_diag=curv,
        l2_reg=l2_reg,
        damping=damping,
        max_step=max_step,
        step_size=step_size,
        log_z_q=log_z_q,
        base_theta=base_theta,
    )
    return DfaChi2TiltStepResult(step, vehtari, used_chi2, beta_eff, u, e_u, var_u)


def exact_expfam_moments_np(
    states_h: np.ndarray, log_m: np.ndarray, theta: np.ndarray
) -> ExpFamMoments:
    """Exact partition function, distribution, and moments of `Z(theta) = sum m(h) exp(theta^T h)`."""
    lm, th = _as_finite_1d(log_m, "log_m"), _as_finite_1d(theta, "theta")
    h_mat = _as_finite_arr(states_h, (lm.size, th.size), "states_h")
    probs, lu_max, lse_s = _softmax_lw(lm + h_mat @ th)
    e_h, e_h2 = probs @ h_mat, probs @ (h_mat * h_mat)
    return ExpFamMoments(float(lu_max + lse_s), probs, e_h, e_h2, np.maximum(e_h2 - e_h * e_h, 0.0))


def verify_dfa_forward_kl_expfam_np(
    states_h: np.ndarray,
    log_m: np.ndarray,
    theta_init: np.ndarray,
    theta_star: np.ndarray,
    *,
    l2_reg: float = 0.0,
    n_steps: int = 5,
    damping: float = 1.0e-2,
    max_step: float = 2.0,
    n_is_samples: int = 192,
    fd_eps: float = 1.0e-6,
    seed: int = 0,
) -> DfaExpFamVerifyResult:
    """Verify exact forward-KL gradient (<1e-9 FD error) and KL/ESS lift on a finite exp-family."""
    th0, th_star = _as_finite_1d(theta_init, "theta_init"), _as_finite_1d(theta_star, "theta_star")
    if (
        th0.shape != th_star.shape
        or n_steps < 1
        or n_is_samples < 2
        or not math.isfinite(fd_eps)
        or fd_eps <= 0.0
    ):
        raise ValueError("Invalid verification inputs")
    target = exact_expfam_moments_np(states_h, log_m, th_star)

    def _obj_kl(dt_v: np.ndarray) -> tuple[float, float, ExpFamMoments]:
        th = th0 + dt_v
        mom = exact_expfam_moments_np(states_h, log_m, th)
        kl = max(0.0, float(mom.log_z - target.log_z - np.dot(th - th_star, target.e_h)))
        return kl + 0.5 * float(l2_reg) * float(np.sum(dt_v * dt_v)), kl, mom

    def _pop_ess(th: np.ndarray, log_z_q: float) -> float:
        lz_chi = exact_expfam_moments_np(states_h, log_m, 2.0 * th_star - th).log_z
        return float(n_is_samples) * math.exp(-max(0.0, lz_chi + log_z_q - 2.0 * target.log_z))

    dt, rng = np.zeros_like(th0), np.random.default_rng(seed)
    _, kl0, mom = _obj_kl(dt)
    idx_i = _sample_cdf(mom.probs, rng.random(n_is_samples))
    d_init = compute_vehtari_khat_np(states_h[idx_i] @ (th_star - th0))
    kl_hist, ess_pop, max_err = np.empty(n_steps + 1), np.empty(n_steps + 1), 0.0
    eye_eps = np.eye(th0.size, dtype=np.float64) * fd_eps
    kl_hist[0], ess_pop[0] = kl0, _pop_ess(th0, mom.log_z)
    for i in range(n_steps):
        res = dfa_forward_kl_tilt_step_np(
            mom.e_h,
            target.e_h,
            dt,
            e_q_h2=mom.e_h2,
            l2_reg=l2_reg,
            damping=damping,
            max_step=max_step,
        )
        if i <= 1:
            g_fd = np.array(
                [(_obj_kl(dt + e)[0] - _obj_kl(dt - e)[0]) / (2.0 * fd_eps) for e in eye_eps]
            )
            max_err = max(max_err, float(np.max(np.abs(res.grad - g_fd))))
        dt = res.new_delta_theta
        _, kl_hist[i + 1], mom = _obj_kl(dt)
        ess_pop[i + 1] = _pop_ess(th0 + dt, mom.log_z)

    idx_f = _sample_cdf(mom.probs, rng.random(n_is_samples))
    d_fin = compute_vehtari_khat_np(states_h[idx_f] @ (th_star - (th0 + dt)))
    return DfaExpFamVerifyResult(
        max_err, kl_hist, ess_pop, d_init.ess, d_fin.ess, d_init.khat, d_fin.khat, th0 + dt, dt
    )
