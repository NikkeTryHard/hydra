"""Pure-FP64 Search-to-0-Ply Flywheel Verification & Target-Builder (Report #8 §4 & Wave-118F).

Zero-JAX/GPU/TPU primitives: SHA truncated-Gaussian world budgets, compliant Bank-A/Bank-B
split-bank AR-OPD target builder, and Lean #185 exact KL action-retention gate audit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from hydra3_v8.report8_primitives import (
    categorical_kl_flip_radius_np,
    retention_loss_upper_bound_np,
)

__all__ = [
    "RetentionAuditResult",
    "SplitBankTeacherResult",
    "audit_post_rl_action_retention_np",
    "build_split_bank_teacher_targets_np",
    "sample_sha_world_budgets_np",
]

_INT32_MAX, _SIMPLEX_TOL, _LEAN185_TOL = int(np.iinfo(np.int32).max), 1.0e-6, 1.0e-12
_REAL_T = (int, float, np.integer, np.floating)
_KL_HORNER_COEFFS = tuple((1.0 if (k % 2 == 0) else -1.0) / float(k + 2) for k in range(13, -1, -1))


@dataclass(frozen=True, slots=True)
class SplitBankTeacherResult:
    """Outputs of independent Bank-A nomination / Bank-B confirmation AR-OPD target builder."""

    pi_target: np.ndarray
    a_incumbent: np.ndarray
    a_nominated: np.ndarray
    adv_b: np.ndarray
    adv_confirmed_nom: np.ndarray
    z_scores: np.ndarray
    snr_weights: np.ndarray
    override_mask: np.ndarray
    confirmed_override_mask: np.ndarray
    mean_entropy_prior: float
    mean_entropy_target: float
    entropy_ratio: float
    override_rate: float
    override_confirmation_rate: float
    mean_confirmed_adv_nom: float
    se_confirmed_adv_nom: float
    expected_confirmed_value_gain: float
    full_bank_b_value_gain: float
    max_abs_log_ratio: float
    compliance_verified: bool


@dataclass(frozen=True, slots=True)
class RetentionAuditResult:
    """Outputs of Lean #185 exact KL action-retention certificates and promotion gates."""

    kl_forward: np.ndarray
    kl_reverse: np.ndarray
    kappa_f_min: np.ndarray
    kappa_r_min: np.ndarray
    flipped_mask: np.ndarray
    flip_rate: float
    realized_loss: float
    upper_bound_f: float
    upper_bound_r: float
    realized_retained_frac: float
    certified_retained_frac_f: float
    certified_retained_frac_r: float
    certified_retained_frac: float
    mean_entropy_student: float
    mean_entropy_post_rl: float
    entropy_ratio: float
    retention_gate_pass: bool
    entropy_gate_pass: bool
    gate_pass: bool
    certified_gate_pass: bool


def _check_int(val: object, name: str, lo: int, hi: int | None = None) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(val).__name__}")
    out = int(val)
    if out < lo or (hi is not None and out > hi):
        raise ValueError(f"{name} out of range [{lo}, {hi}], got {out}")
    return out


def _check_float(
    val: object, name: str, lo: float, hi: float | None = None, gt: bool = False
) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, _REAL_T):
        raise TypeError(f"{name} must be a real number, got {type(val).__name__}")
    out = float(val)
    if not math.isfinite(out) or (out <= lo if gt else out < lo) or (hi is not None and out > hi):
        raise ValueError(f"{name} invalid or out of bounds, got {val!r}")
    return out


def _as_real_f64(
    arr: object, name: str, ndim: int | None = None, *, check_finite: bool = True
) -> np.ndarray:
    raw = np.asarray(arr)
    if (
        raw.dtype == np.bool_
        or not np.issubdtype(raw.dtype, np.number)
        or np.issubdtype(raw.dtype, np.complexfloating)
    ):
        raise TypeError(f"{name} must have real numeric dtype, got {raw.dtype}")
    out = raw.astype(np.float64, copy=False)
    if ndim is not None and out.ndim != ndim:
        raise ValueError(f"{name} must have ndim={ndim}, got shape {out.shape}")
    if check_finite and not bool(np.all(np.isfinite(out))):
        raise ValueError(f"{name} contains non-finite values")
    return out


def _as_legal_mask(legal_mask: object | None, shape: tuple[int, int]) -> np.ndarray:
    if legal_mask is None:
        return np.ones(shape, dtype=bool)
    raw = np.asarray(legal_mask)
    if raw.dtype != np.bool_:
        raise TypeError(f"legal_mask must have bool dtype, got {raw.dtype}")
    if raw.shape != shape or not bool(np.all(np.any(raw, axis=1))):
        raise ValueError(f"legal_mask must match {shape} with >= 1 legal action per row")
    return raw


def _norm_legal_probs(probs: np.ndarray, mask: np.ndarray, name: str) -> np.ndarray:
    bad_sum = bool(np.any(np.abs(np.sum(probs, axis=1) - 1.0) > _SIMPLEX_TOL))
    if bool(np.any(probs < 0.0)) or bad_sum:
        raise ValueError(f"{name} rows must be >= 0 and sum to 1 within {_SIMPLEX_TOL:g}")
    masked = np.where(mask, probs, 0.0)
    leg_sums = np.sum(masked, axis=1, keepdims=True)
    if bool(np.any(leg_sums <= 0.0)):
        raise ValueError(f"{name} has zero-mass legal rows")
    return np.asarray(masked / leg_sums, dtype=np.float64)


def _mean_entropy_f64(probs: np.ndarray) -> float:
    pos = probs > 0.0
    h = np.maximum(0.0, -np.sum(np.where(pos, probs * np.log(np.where(pos, probs, 1.0)), 0.0), 1))
    return float(np.mean(h))


def _kl_div_f64(p: np.ndarray, q: np.ndarray) -> float:
    """Compute exact cancellation-free Bregman-form `D_KL(p || q)` on a probability simplex."""
    if np.array_equal(p, q):
        return 0.0
    pos_p = p > 0.0
    if bool(np.any(q[pos_p] <= 0.0)):
        return math.inf
    terms = np.where(pos_p, 0.0, q)
    if bool(np.any(pos_p)):
        pp, qp = p[pos_p], q[pos_p]
        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            r = (qp - pp) / pp
            ar = np.abs(r)
            tiny, mid = ar < 5.0e-2, (ar >= 5.0e-2) & (ar < 0.5)
            rt, rm = np.where(tiny, r, 0.0), np.where(mid, r, 0.0)
            horner = np.full_like(rt, _KL_HORNER_COEFFS[0])
            for coeff in _KL_HORNER_COEFFS[1:]:
                horner = coeff + rt * horner
            b_t = pp * (rt * rt) * horner
            b_m = pp * (rm - np.log1p(rm))
            b_f = pp * (np.log(pp) - np.log(qp)) + (qp - pp)
            terms[pos_p] = np.maximum(0.0, np.where(tiny, b_t, np.where(mid, b_m, b_f)))
    return float(np.sum(terms))


def _solve_discrete_trunc_norm_pmf(grid: np.ndarray, mean_k: float, std_k: float) -> np.ndarray:
    """Return max-entropy discretized truncated Gaussian PMF on `grid` with exact mean `mean_k`."""
    m, g_f = int(grid.size), grid.astype(np.float64)
    if m == 1 or mean_k in (float(g_f[0]), float(g_f[-1])):
        out = np.zeros(m, dtype=np.float64)
        out[-1 if (m > 1 and mean_k == float(g_f[-1])) else 0] = 1.0
        return out

    # Complete the square around the straddling pair g[j] <= mean_k <= g[j+1] so base_lw == 0
    # on the straddling support and natural tilt theta stays O(1) for all std_k in [1e-300, 1e300].
    j = min(m - 2, max(0, int(np.searchsorted(g_f, mean_k, side="right")) - 1))
    if mean_k == float(g_f[j]):
        m_ref, h_sq = float(g_f[j]), 0.0
    else:
        half_d = 0.5 * float(g_f[j + 1] - g_f[j])
        m_ref, h_sq = float(g_f[j]) + half_d, half_d * half_d
    diff_sq = np.maximum(0.0, (g_f - m_ref) ** 2 - h_sq)
    diff_sq[j] = 0.0
    if mean_k != float(g_f[j]):
        diff_sq[j + 1] = 0.0
    with np.errstate(over="ignore", under="ignore"):
        ratio = np.sqrt(diff_sq) / std_k
        base_lw = np.where(diff_sq > 0.0, -0.5 * (ratio * ratio), 0.0)

    live = np.isfinite(base_lw)
    x_live, base_live = g_f[live] - mean_k, base_lw[live]
    span = float(g_f[-1] - g_f[0])
    tol = 1.0e-12 * max(1.0, span)

    def _eval(th: float) -> tuple[np.ndarray, float, float]:
        with np.errstate(over="ignore", under="ignore"):
            lw = base_live + th * x_live
            m_lw = float(np.max(lw))
            if not math.isfinite(m_lw):
                p = np.zeros(x_live.size, dtype=np.float64)
                idx = -1 if th > 0.0 else 0
                p[idx] = 1.0
                return p, float(x_live[idx]), 0.0
            w = np.exp(lw - m_lw)
            p = np.asarray(w / float(np.sum(w)), dtype=np.float64)
        mu_v = float(np.dot(p, x_live))
        return p, mu_v, max(0.0, float(np.dot(p, x_live * x_live)) - mu_v * mu_v)

    def _scatter(p_live: np.ndarray) -> np.ndarray:
        out = np.zeros(m, dtype=np.float64)
        out[live] = p_live
        return out

    p, mu, var = _eval(0.0)
    if abs(mu) <= tol:
        return _scatter(p)

    # Strictly finite std_k-independent bracket step with bounded expansion (zero hang risk).
    st = 1.0 / max(1.0, span)
    if mu < 0.0:
        lo, hi = 0.0, st
        for _ in range(1024):
            if _eval(hi)[1] >= 0.0:
                break
            lo, hi = hi, 2.0 * hi
    else:
        lo, hi = -st, 0.0
        for _ in range(1024):
            if _eval(lo)[1] <= 0.0:
                break
            hi, lo = lo, 2.0 * lo

    th = 0.5 * (lo + hi)
    for _ in range(64):
        p, mu, var = _eval(th)
        if abs(mu) <= tol:
            return _scatter(p)
        lo, hi = (th, hi) if mu < 0.0 else (lo, th)
        cand = th - mu / var if var > 1.0e-30 else math.nan
        th = cand if (lo < cand < hi) else 0.5 * (lo + hi)
    return _scatter(_eval(0.5 * (lo + hi))[0])


def sample_sha_world_budgets_np(
    n_roots: int,
    *,
    mean_k: float = 64.0,
    std_k: float = 16.0,
    k_min: int = 32,
    k_max: int = 96,
    step: int = 4,
    seed: int = 0,
) -> np.ndarray:
    """Sample deterministic `int32` SHA world budgets on `[k_min, k_max]` aligned to `step`."""
    n, st = _check_int(n_roots, "n_roots", 1), _check_int(step, "step", 1)
    lo_i = _check_int(k_min, "k_min", 1, _INT32_MAX)
    hi_i = _check_int(k_max, "k_max", lo_i, _INT32_MAX)
    sd, seed_i = _check_float(std_k, "std_k", 0.0, gt=True), _check_int(seed, "seed", 0)
    first, last = ((lo_i + st - 1) // st) * st, (hi_i // st) * st
    if first > last:
        raise ValueError(f"No multiple of step={st} exists in [{lo_i}, {hi_i}]")
    mu = _check_float(mean_k, "mean_k", float(first), float(last))
    n_pts = (last - first) // st + 1
    grid = (np.int64(first) + np.arange(n_pts, dtype=np.int64) * np.int64(st)).astype(np.int32)
    probs = _solve_discrete_trunc_norm_pmf(grid, mu, sd)
    mean_err = abs(float(np.dot(grid.astype(np.float64) - mu, probs)))
    if (
        not bool(np.all(np.isfinite(probs)))
        or abs(float(np.sum(probs)) - 1.0) > 1.0e-9
        or mean_err > 1.0e-9 * max(1.0, float(last - first))
    ):
        raise RuntimeError(
            f"SHA discrete distribution mean error {mean_err:.3e} exceeded tolerance"
        )
    out = np.random.default_rng(seed_i).choice(grid, size=n, p=probs).astype(np.int32, copy=False)
    if int(np.min(out)) < lo_i or int(np.max(out)) > hi_i or bool(np.any(out % st)):
        raise RuntimeError("SHA sampled budgets violated bounds or step alignment")
    return out


def build_split_bank_teacher_targets_np(
    pi_prior: np.ndarray,
    q_nom_bank_a: np.ndarray,
    q_conf_bank_b: np.ndarray,
    se_conf_bank_b: np.ndarray,
    *,
    tau: float = 0.05,
    ar_lambda: float = 0.65,
    ar_clip: float = 5.0,
    sigma0: float = 1.0e-3,
    z_min: float = 1.0,
    legal_mask: np.ndarray | None = None,
) -> SplitBankTeacherResult:
    """Build compliant Bank-A nomination / Bank-B confirmation contractive AR-OPD targets.

    Enforces `(T, W) ⊥ H_real | I`: accepts zero outcome/hidden-hand fields. Bank A nominates
    strictly on positive-prior legal support `legal_mask & (pi_prior > 0)` (eliminating zero-prior
    phantom overrides while preserving `I`-measurability), keeping incumbent `a_inc` on exact
    Bank-A ties. Independent Bank B supplies unbiased `adv_b` and overflow-free PIVOT SNR weights.
    The contractive target tilts `a_nom` by `delta = ar_lambda * clip(adv_tilde / tau, -ar_clip,
    ar_clip)` via `pi_T(a | I) ∝ pi_0(a | I) * exp(delta(a))`, guaranteeing `max |log(pi_T / pi_0)|
    <= 2 * ar_lambda * ar_clip` and preserving exact prior ratios across non-nominated actions.
    """
    pi_raw = _as_real_f64(pi_prior, "pi_prior", 2, check_finite=True)
    q_a = _as_real_f64(q_nom_bank_a, "q_nom_bank_a", 2, check_finite=False)
    q_b = _as_real_f64(q_conf_bank_b, "q_conf_bank_b", 2, check_finite=False)
    se_b = _as_real_f64(se_conf_bank_b, "se_conf_bank_b", check_finite=False)
    n_roots, n_act = pi_raw.shape
    if n_roots < 1 or n_act < 1 or q_a.shape != pi_raw.shape or q_b.shape != pi_raw.shape:
        raise ValueError(f"Expected matching [N, A], got {pi_raw.shape}, {q_a.shape}, {q_b.shape}")
    if se_b.shape not in ((n_roots, n_act), (n_roots,)):
        raise ValueError(f"Invalid se_conf_bank_b shape: {se_b.shape}")

    tau_f = _check_float(tau, "tau", 0.0, gt=True)
    lam_f = _check_float(ar_lambda, "ar_lambda", 0.0, 1.0, gt=True)
    clip_f = _check_float(ar_clip, "ar_clip", 0.0, gt=True)
    s0_f = _check_float(sigma0, "sigma0", 0.0, gt=True)
    zmin_f = _check_float(z_min, "z_min", 0.0)
    mask = _as_legal_mask(legal_mask, (n_roots, n_act))
    pi_0 = _norm_legal_probs(pi_raw, mask, "pi_prior")

    # Validate finiteness (and se >= 0) strictly on legal slots so -inf/NaN illegal slots pass.
    if not bool(np.all(np.isfinite(q_a[mask]))) or not bool(np.all(np.isfinite(q_b[mask]))):
        raise ValueError("q_nom_bank_a and q_conf_bank_b must be finite on all legal actions")
    se_leg = se_b[mask] if se_b.ndim == 2 else se_b
    if not bool(np.all(np.isfinite(se_leg))) or bool(np.any(se_leg < 0.0)):
        raise ValueError("se_conf_bank_b must be finite and >= 0 on all legal actions")

    rows = np.arange(n_roots, dtype=np.int64)
    pos_p = mask & (pi_0 > 0.0)
    a_inc = np.argmax(np.where(pos_p, pi_0, -np.inf), axis=1).astype(np.int64)

    # Bank A nominates strictly on tiltable support `pos_p`, preserving a_inc on exact ties.
    q_a_tilt = np.where(pos_p, q_a, -np.inf)
    a_nom_raw = np.argmax(q_a_tilt, axis=1).astype(np.int64)
    a_nom = np.where(q_a_tilt[rows, a_nom_raw] > q_a_tilt[rows, a_inc], a_nom_raw, a_inc)

    # Bank B strictly owns unbiased confirmation & overflow-free PIVOT SNR shrinkage.
    q_b_safe = np.where(mask, q_b, 0.0)
    q_b_inc, q_b_nom = q_b_safe[rows, a_inc], q_b_safe[rows, a_nom]
    se_nom = np.where(mask, se_b, 0.0)[rows, a_nom] if se_b.ndim == 2 else se_b
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        adv_b = np.where(mask, q_b_safe - q_b_inc[:, None], 0.0)
        adv_nom = adv_b[rows, a_nom]
        pos_half = np.maximum(0.0, 0.5 * q_b_nom - 0.5 * q_b_inc)
        z_sc = pos_half / np.hypot(0.5 * se_nom, 0.5 * s0_f)
        if zmin_f == 0.0:
            snr_w = np.where(z_sc > 0.0, 1.0, 0.0)
        else:
            hi = z_sc >= zmin_f
            r_hi = zmin_f / np.where(hi, z_sc, 1.0)
            r_lo = np.where((z_sc > 0.0) & (~hi), z_sc / zmin_f, 0.0)
            u2_lo = r_lo * r_lo
            snr_w = np.where(
                z_sc <= 0.0,
                0.0,
                np.where(hi, 1.0 / (1.0 + r_hi * r_hi), u2_lo / (1.0 + u2_lo)),
            )
        adv_tilde = np.zeros((n_roots, n_act), dtype=np.float64)
        adv_tilde[rows, a_nom] = np.where(snr_w > 0.0, snr_w * np.maximum(0.0, adv_nom), 0.0)
        scaled_tilt = np.zeros((n_roots, n_act), dtype=np.float64)
        scaled_tilt[rows, a_nom] = np.where(snr_w > 0.0, 2.0 * ((snr_w * pos_half) / tau_f), 0.0)
        delta = lam_f * np.clip(scaled_tilt, -clip_f, clip_f)

        safe_p0 = np.where(pos_p, pi_0, 1.0)
        log_u = np.where(pos_p, np.log(safe_p0) + delta, -np.inf)
        max_lu = np.max(log_u, axis=1, keepdims=True)
        w = np.where(pos_p, np.exp(log_u - max_lu), 0.0)
        sum_w = np.sum(w, axis=1, keepdims=True)
        pi_t = np.asarray(w / sum_w, dtype=np.float64)
        # Exact log-space contraction check (immune to subnormal pi_t underflow).
        log_z_norm = max_lu + np.log(sum_w)
        max_lr = float(np.max(np.where(pos_p, np.abs(delta - log_z_norm), 0.0)))

    if (
        not bool(np.all(np.isfinite(pi_t)))
        or not math.isfinite(max_lr)
        or max_lr > 2.0 * lam_f * clip_f + _LEAN185_TOL
    ):
        raise AssertionError(f"AR-OPD contraction bound violated: {max_lr:.6g}")

    mh_p, mh_t = _mean_entropy_f64(pi_0), _mean_entropy_f64(pi_t)
    ov = a_nom != a_inc
    conf_ov = ov & (pos_half > 0.0) & (z_sc >= zmin_f)
    n_ov = int(np.sum(ov))
    if n_roots == 1:
        se_adv = 0.0
    elif bool(np.all(np.isfinite(adv_nom))):
        se_adv = float(np.std(adv_nom, ddof=1) / math.sqrt(n_roots))
    else:
        se_adv = math.inf
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        g_tilde = float(
            np.mean(np.sum(np.where(adv_tilde != 0.0, (pi_t - pi_0) * adv_tilde, 0.0), axis=1))
        )
        g_full = float(np.mean(np.sum(np.where(adv_b != 0.0, (pi_t - pi_0) * adv_b, 0.0), axis=1)))
    return SplitBankTeacherResult(
        pi_target=pi_t,
        a_incumbent=a_inc,
        a_nominated=a_nom,
        adv_b=adv_b,
        adv_confirmed_nom=adv_nom,
        z_scores=z_sc,
        snr_weights=snr_w,
        override_mask=ov,
        confirmed_override_mask=conf_ov,
        mean_entropy_prior=mh_p,
        mean_entropy_target=mh_t,
        entropy_ratio=mh_t / mh_p if mh_p > 0.0 else 1.0,
        override_rate=float(n_ov / n_roots),
        override_confirmation_rate=float(np.sum(conf_ov) / n_ov) if n_ov > 0 else 0.0,
        mean_confirmed_adv_nom=float(np.mean(adv_nom)),
        se_confirmed_adv_nom=se_adv,
        expected_confirmed_value_gain=g_tilde,
        full_bank_b_value_gain=g_full,
        max_abs_log_ratio=max_lr,
        compliance_verified=True,
    )


def _ub_with_inf(v: np.ndarray, d: np.ndarray, r: np.ndarray) -> float:
    f = np.isfinite(d)
    ub_f = retention_loss_upper_bound_np(v[f], d[f], r[f]) if bool(np.any(f)) else 0.0
    return float(ub_f + float(np.sum(v[~f])))


def audit_post_rl_action_retention_np(
    p_student: np.ndarray,
    p_post_rl: np.ndarray,
    sentinel_values: np.ndarray,
    *,
    legal_mask: np.ndarray | None = None,
    min_retention_frac: float = 0.80,
    min_entropy_ratio: float = 0.90,
) -> RetentionAuditResult:
    """Audit post-RL action retention on sentinel roots using Lean #185 KL flip certificates."""
    ps_raw = _as_real_f64(p_student, "p_student", 2)
    pr_raw = _as_real_f64(p_post_rl, "p_post_rl", 2)
    vals = _as_real_f64(sentinel_values, "sentinel_values", 1)
    n_roots, n_act = ps_raw.shape
    if n_roots < 1 or n_act < 1 or pr_raw.shape != ps_raw.shape or vals.shape != (n_roots,):
        raise ValueError(f"Shape mismatch: {ps_raw.shape}, {pr_raw.shape}, {vals.shape}")
    with np.errstate(over="ignore"):
        tot_v = float(np.sum(vals))
    if bool(np.any(vals < 0.0)) or not math.isfinite(tot_v) or tot_v <= 0.0:
        raise ValueError("sentinel_values must be >= 0 with finite strictly positive sum")

    min_ret = _check_float(min_retention_frac, "min_retention_frac", 0.0, 1.0)
    min_ent = _check_float(min_entropy_ratio, "min_entropy_ratio", 0.0)
    mask = _as_legal_mask(legal_mask, (n_roots, n_act))
    ps_norm = _norm_legal_probs(ps_raw, mask, "p_student")
    pr_norm = _norm_legal_probs(pr_raw, mask, "p_post_rl")

    kl_f, kl_r = np.empty(n_roots, dtype=np.float64), np.empty(n_roots, dtype=np.float64)
    kf_min, kr_min = np.empty(n_roots, dtype=np.float64), np.empty(n_roots, dtype=np.float64)
    for i in range(n_roots):
        ps_i, pr_i = ps_norm[i, mask[i]], pr_norm[i, mask[i]]
        kl_f[i], kl_r[i] = _kl_div_f64(ps_i, pr_i), _kl_div_f64(pr_i, ps_i)
        if ps_i.size >= 2:
            rad = categorical_kl_flip_radius_np(ps_i)
            kf_min[i], kr_min[i] = rad.kappa_f_min, rad.kappa_r_min
        else:
            kf_min[i] = kr_min[i] = math.inf

    a_stu = np.argmax(np.where(mask, ps_norm, -np.inf), axis=1)
    flipped = np.argmax(np.where(mask, pr_norm, -np.inf), axis=1) != a_stu
    real_loss = float(np.sum(vals[flipped]))
    ub_f, ub_r = _ub_with_inf(vals, kl_f, kf_min), _ub_with_inf(vals, kl_r, kr_min)
    tol = _LEAN185_TOL * max(1.0, tot_v)
    if real_loss > ub_f + tol or real_loss > ub_r + tol:
        raise AssertionError(f"Lean #185 violated: {real_loss:.12g} > ({ub_f:.12g}, {ub_r:.12g})")

    real_ret, cert_f, cert_r = 1.0 - real_loss / tot_v, 1.0 - ub_f / tot_v, 1.0 - ub_r / tot_v
    cert_ret = max(cert_f, cert_r)
    mh_s, mh_r = _mean_entropy_f64(ps_norm), _mean_entropy_f64(pr_norm)
    ent_r = mh_r / mh_s if mh_s > 0.0 else (1.0 if mh_r == 0.0 else math.inf)
    r_ok, c_ok, e_ok = real_ret >= min_ret, cert_ret >= min_ret, ent_r >= min_ent
    return RetentionAuditResult(
        kl_forward=kl_f,
        kl_reverse=kl_r,
        kappa_f_min=kf_min,
        kappa_r_min=kr_min,
        flipped_mask=flipped,
        flip_rate=float(np.mean(flipped)),
        realized_loss=real_loss,
        upper_bound_f=ub_f,
        upper_bound_r=ub_r,
        realized_retained_frac=real_ret,
        certified_retained_frac_f=cert_f,
        certified_retained_frac_r=cert_r,
        certified_retained_frac=cert_ret,
        mean_entropy_student=mh_s,
        mean_entropy_post_rl=mh_r,
        entropy_ratio=ent_r,
        retention_gate_pass=r_ok,
        entropy_gate_pass=e_ok,
        gate_pass=r_ok and e_ok,
        certified_gate_pass=c_ok and e_ok,
    )
