"""Conditional Second-Moment ESS Ceiling Witness Probe & 2-Bank Gauge-Invariant Bias Diagnostic.

Pure-FP64 NumPy (zero JAX/GPU/TPU imports) for Report #8 §§2.1, 2.5 (Lean #182) & 2.8:
- Single binary & disjoint multi-event conditional second-moment ESS ceiling witnesses.
- Gauge-invariant within-root `log Z` dispersion & 2-bank unbiased finite-bank bias diagnostic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

__all__ = [
    "SuffixVerdict",
    "SuffixWitnessResult",
    "WithinRootLogZDiag",
    "evaluate_multi_event_suffix_witness_np",
    "evaluate_suffix_witness_lower_bound_np",
    "fit_optimal_partition_weights_np",
    "optimal_partition_weights_from_probs_np",
    "within_root_logz_gauge_invariant_diag_np",
]

type SuffixVerdict = Literal[
    "SUFFIX_REJECTS_PREFIX_ONLY", "SUFFIX_WARNING", "INCONCLUSIVE_PREFIX_VIABLE"
]
_Z_95 = 1.96
_SQRT_MAX_F64 = math.sqrt(float(np.finfo(np.float64).max))


def _check_real(val: object, name: str, lo: float, hi: float, *, strict_lo: bool = False) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(
        val, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real number, got {type(val).__name__}")
    try:
        out = float(val)
    except OverflowError as exc:
        raise ValueError(f"{name} out of bounds [{lo}, {hi}], got {val!r}") from exc
    if not math.isfinite(out) or (out <= lo if strict_lo else out < lo) or out > hi:
        raise ValueError(f"{name} out of bounds [{lo}, {hi}], got {val!r}")
    return out


def _check_witness_params(
    target_ess: float, k_prop: int, eps_floor: float
) -> tuple[float, int, float]:
    if isinstance(k_prop, (bool, np.bool_)) or not isinstance(k_prop, (int, np.integer)):
        raise TypeError(f"k_prop must be an integer, got {type(k_prop).__name__}")
    if (k_int := int(k_prop)) < 1:
        raise ValueError(f"k_prop must be >= 1, got {k_int}")
    try:
        k_flt = float(k_int)
    except OverflowError as exc:
        raise ValueError(f"k_prop overflows float64, got {k_int!r}") from exc
    t_ess = _check_real(target_ess, "target_ess", 0.0, k_flt, strict_lo=True)
    return t_ess, k_int, _check_real(eps_floor, "eps_floor", 0.0, 1.0, strict_lo=True)


def _check_finite(arr: object, name: str, *, shape: tuple[int, ...] | None = None) -> np.ndarray:
    raw = np.asarray(arr)
    if np.iscomplexobj(raw):
        raise TypeError(f"{name} must be real-valued, got complex dtype {raw.dtype}")
    out = np.asarray(raw, dtype=np.float64)
    if (shape is not None and out.shape != shape) or not bool(np.all(np.isfinite(out))):
        raise ValueError(f"{name} must be finite (expected shape {shape}), got {out.shape}")
    return out


def _check_binary(arr: object, name: str, *, ndim: int) -> np.ndarray:
    raw = np.asarray(arr)
    if np.iscomplexobj(raw):
        raise TypeError(f"{name} must be real-valued, got complex dtype {raw.dtype}")
    if raw.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}D, got shape {raw.shape}")
    out = raw.astype(np.float64) if raw.dtype == np.bool_ else _check_finite(raw, name)
    if not bool(np.all((out == 0.0) | (out == 1.0))):
        raise ValueError(f"{name} entries must lie strictly in {{0, 1}}")
    return out


def _check_pos_probs(arr: object, name: str, *, shape: tuple[int, ...]) -> np.ndarray:
    out = _check_finite(arr, name, shape=shape)
    if bool(np.any((out <= 0.0) | (out > 1.0))):
        raise ValueError(f"{name} entries must lie strictly in (0, 1]")
    return out


def _check_disjoint(
    events_true: np.ndarray, r_events_given_x: np.ndarray, *, min_n: int
) -> tuple[np.ndarray, np.ndarray]:
    ev = _check_binary(events_true, "events_true", ndim=2)
    if ev.shape[0] < min_n or ev.shape[1] < 1 or bool(np.any(np.sum(ev, axis=1) > 1.0)):
        raise ValueError(f"events_true requires [N>={min_n}, M>=1] disjoint binary rows")
    r = _check_pos_probs(r_events_given_x, "r_events_given_x", shape=ev.shape)
    if bool(np.any(np.sum(r, axis=1) > 1.0 + 1.0e-9)):
        raise ValueError("r_events_given_x row sums must be <= 1 for disjoint events")
    return ev, r


def _check_log_weights_2d(arr: object, name: str) -> tuple[np.ndarray, np.ndarray]:
    raw = np.asarray(arr)
    if np.iscomplexobj(raw):
        raise TypeError(f"{name} must be real-valued, got complex dtype {raw.dtype}")
    out = np.asarray(raw, dtype=np.float64)
    if (
        out.ndim != 2
        or out.size == 0
        or bool(np.any(np.isnan(out) | np.isposinf(out)))
        or not bool(np.all(np.any(alive := np.isfinite(out), axis=1)))
    ):
        raise ValueError(f"{name} must be non-empty 2D [G, N] with >=1 finite world per root")
    return out, alive


def _sigmoid_stable(x: np.ndarray) -> np.ndarray:
    pos, out = x >= 0.0, np.empty_like(x, dtype=np.float64)
    with np.errstate(under="ignore"):
        out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
        ex = np.exp(x[~pos])
        out[~pos] = ex / (1.0 + ex)
    return out


def _safe_mean(x: np.ndarray) -> float:
    if x.size == 0 or not bool(np.all(np.isfinite(x))):
        return math.nan
    s = float(np.max(np.abs(x)))
    return 0.0 if s == 0.0 else s * float(np.mean(x / s))


def _safe_scaled_disp(x: np.ndarray, denom: int) -> float:
    if denom <= 0 or not bool(np.all(np.isfinite(x))):
        return math.nan
    s0 = float(np.max(np.abs(x)))
    if s0 == 0.0:
        return 0.0
    xs = x / s0
    d = xs - float(np.mean(xs))
    s1 = float(np.max(np.abs(d)))
    return 0.0 if s1 == 0.0 else s0 * (s1 * math.sqrt(float(np.sum((d / s1) ** 2)) / float(denom)))


def _safe_sd(x: np.ndarray, *, ddof: int = 1) -> float:
    return _safe_scaled_disp(x, int(x.size) - ddof)


def _safe_se(x: np.ndarray) -> float:
    n = int(x.size)
    return math.nan if n < 2 else _safe_scaled_disp(x, (n - 1) * n)


def _safe_rms(x: np.ndarray) -> float:
    if x.size == 0 or bool(np.any(np.isnan(x))):
        return math.nan
    if bool(np.any(np.isinf(x))):
        return math.inf
    s = float(np.max(np.abs(x)))
    return 0.0 if s == 0.0 else s * math.sqrt(float(np.mean((x / s) ** 2)))


def _sq_safe(x: float) -> float:
    if not math.isfinite(x):
        return math.inf if math.isinf(x) else math.nan
    ax = abs(x)
    return math.inf if ax > _SQRT_MAX_F64 else ax * ax


def _unit_normalize(v: np.ndarray) -> np.ndarray:
    scale = np.max(np.abs(v), axis=-1, keepdims=True)
    pos = scale > 0.0
    vs = np.where(pos, v / np.where(pos, scale, 1.0), 0.0)
    norms = np.linalg.norm(vs, axis=-1, keepdims=True)
    valid = pos & (norms > 0.0)
    return np.asarray(
        np.where(valid, vs / np.where(valid, norms, 1.0), 1.0 / math.sqrt(v.shape[-1])), np.float64
    )


def _weighted_row_mean(p: np.ndarray, f: np.ndarray, alive: np.ndarray) -> np.ndarray:
    s = np.max(np.where(alive, np.abs(f), 0.0), axis=1, keepdims=True)
    pos = s > 0.0
    fs = np.where(alive & pos, f / np.where(pos, s, 1.0), 0.0)
    w_sum = np.clip(np.sum(p * fs, axis=1, keepdims=True), -1.0, 1.0)
    return np.asarray((s * w_sum)[:, 0], dtype=np.float64)


def _log_scale_signed(log_scale: np.ndarray, b_s: np.ndarray, t_scale: np.ndarray) -> np.ndarray:
    nz = b_s != 0.0
    safe_abs = np.where(nz, np.abs(b_s), 1.0)
    log_mag = np.where(nz, log_scale + np.log(t_scale) + np.log(safe_abs), 0.0)
    with np.errstate(over="ignore", under="ignore"):
        return np.asarray(np.where(nz, np.sign(b_s) * np.exp(log_mag), 0.0), dtype=np.float64)


@dataclass(frozen=True, slots=True)
class SuffixWitnessResult:
    """Conditional second-moment ESS ceiling witness summary (Report #8 §2.5, Lean #182)."""

    n_samples: int
    event_rate: float
    witness_values: np.ndarray
    lb_mean: float
    lb_se: float
    lb_ci95_lo: float
    threshold: float
    min_one_plus_chi2: float
    ess_max: float
    ess_max_ci95_hi: float
    max_cond_second_moment: float
    verdict: SuffixVerdict


def _summarize_witness(
    b: np.ndarray, *, event_rate: float, max_m2: float, target_ess: float, k_prop: int
) -> SuffixWitnessResult:
    lb_mean, lb_se = _safe_mean(b), _safe_se(b)
    lb_lo, thresh = lb_mean - _Z_95 * lb_se, math.sqrt(float(k_prop) / target_ess)
    min_c2 = max(1.0, _sq_safe(max(0.0, lb_mean)))
    min_c2_lo = max(1.0, _sq_safe(max(0.0, lb_lo)))
    if lb_lo > thresh:
        verdict: SuffixVerdict = "SUFFIX_REJECTS_PREFIX_ONLY"
    else:
        verdict = "SUFFIX_WARNING" if lb_mean > thresh else "INCONCLUSIVE_PREFIX_VIABLE"
    return SuffixWitnessResult(
        n_samples=int(b.shape[0]),
        event_rate=event_rate,
        witness_values=np.asarray(b, np.float64),
        lb_mean=lb_mean,
        lb_se=lb_se,
        lb_ci95_lo=lb_lo,
        threshold=thresh,
        min_one_plus_chi2=min_c2,
        ess_max=float(k_prop) / min_c2,
        ess_max_ci95_hi=float(k_prop) / min_c2_lo,
        max_cond_second_moment=max_m2,
        verdict=verdict,
    )


def evaluate_suffix_witness_lower_bound_np(
    event_true: np.ndarray,
    r_event_given_x: np.ndarray,
    *,
    target_ess: float = 120.0,
    k_prop: int = 192,
    eps_floor: float = 1.0e-12,
) -> SuffixWitnessResult:
    """Evaluate single-event witness `b = 1_E / sqrt(r(E | X))` (Report #8 §2.5, Lean #182)."""
    t_ess, k_int, eps = _check_witness_params(target_ess, k_prop, eps_floor)
    ev = _check_binary(event_true, "event_true", ndim=1)
    if ev.shape[0] < 2:
        raise ValueError(f"event_true requires at least 2 samples for SE, got {ev.shape[0]}")
    r = _check_pos_probs(r_event_given_x, "r_event_given_x", shape=ev.shape)
    r_eff = np.maximum(r, eps)
    return _summarize_witness(
        ev / np.sqrt(r_eff),
        event_rate=float(np.mean(ev)),
        max_m2=float(np.max(r / r_eff)),
        target_ess=t_ess,
        k_prop=k_int,
    )


def fit_optimal_partition_weights_np(
    events_true: np.ndarray, r_events_given_x: np.ndarray, *, eps_floor: float = 1.0e-12
) -> np.ndarray:
    """Fit unit-norm constant witness weights `c_m = g_m / ||g||_2` on a pilot split."""
    eps = _check_real(eps_floor, "eps_floor", 0.0, 1.0, strict_lo=True)
    ev, r = _check_disjoint(events_true, r_events_given_x, min_n=1)
    g = np.mean(ev / np.sqrt(np.maximum(r, eps)), axis=0)
    return _unit_normalize(g)


def optimal_partition_weights_from_probs_np(
    p_events_given_x: np.ndarray, r_events_given_x: np.ndarray, *, eps_floor: float = 1.0e-12
) -> np.ndarray:
    """Compute exact Cauchy-Schwarz prefix-conditional partition weights `c_m(X)`."""
    eps = _check_real(eps_floor, "eps_floor", 0.0, 1.0, strict_lo=True)
    p = _check_finite(p_events_given_x, "p_events_given_x")
    if p.ndim not in (1, 2) or p.size == 0 or bool(np.any((p < 0.0) | (p > 1.0))):
        raise ValueError(f"p_events_given_x must be non-empty 1D/2D in [0, 1], got {p.shape}")
    r = _check_pos_probs(r_events_given_x, "r_events_given_x", shape=p.shape)
    if bool(np.any(np.sum(p, axis=-1) > 1.0 + 1.0e-9)) or bool(
        np.any(np.sum(r, axis=-1) > 1.0 + 1.0e-9)
    ):
        raise ValueError("p_events_given_x and r_events_given_x row sums must be <= 1")
    return _unit_normalize(p / np.sqrt(np.maximum(r, eps)))


def evaluate_multi_event_suffix_witness_np(
    events_true: np.ndarray,
    r_events_given_x: np.ndarray,
    *,
    weights_c: np.ndarray | None = None,
    target_ess: float = 120.0,
    k_prop: int = 192,
    eps_floor: float = 1.0e-12,
) -> SuffixWitnessResult:
    """Evaluate disjoint multi-event witness `b(X, Y) = sum_m c_m(X) 1_{E_m} / sqrt(r(E_m | X))`."""
    t_ess, k_int, eps = _check_witness_params(target_ess, k_prop, eps_floor)
    ev, r = _check_disjoint(events_true, r_events_given_x, min_n=2)
    n, m = int(ev.shape[0]), int(ev.shape[1])
    if weights_c is None:
        c = np.empty((n, m), dtype=np.float64)
        c[0::2] = fit_optimal_partition_weights_np(ev[1::2], r[1::2], eps_floor=eps)
        c[1::2] = fit_optimal_partition_weights_np(ev[0::2], r[0::2], eps_floor=eps)
    else:
        c_raw = _check_finite(weights_c, "weights_c")
        if c_raw.shape not in ((m,), (n, m)):
            raise ValueError(f"weights_c shape {c_raw.shape} must be ({m},) or ({n}, {m})")
        c = np.broadcast_to(c_raw, (n, m)).copy()
        if bool(np.any(np.abs(c) > 1.0 + 1.0e-12)):
            raise ValueError(
                f"weights_c violates sum_m c_m^2 <= 1 (max |c|={float(np.max(np.abs(c)))})"
            )
        norm_sq = np.sum(c * c, axis=1)
        if bool(np.any(norm_sq > 1.0 + 1.0e-12)):
            raise ValueError(f"weights_c violates sum_m c_m^2 <= 1 (max={float(np.max(norm_sq))})")
        c[norm_sq > 1.0] /= np.sqrt(norm_sq[norm_sq > 1.0, None])
    r_eff = np.maximum(r, eps)
    return _summarize_witness(
        np.sum(c * ev / np.sqrt(r_eff), axis=1),
        event_rate=float(np.mean(np.sum(ev, axis=1))),
        max_m2=float(np.max(np.sum((c * c) * (r / r_eff), axis=1))),
        target_ess=t_ess,
        k_prop=k_int,
    )


@dataclass(frozen=True, slots=True)
class WithinRootLogZDiag:
    """Gauge-invariant within-root `log Z` dispersion & 2-bank bias diagnostic (§§2.1, 2.8)."""

    n_roots: int
    log_z_a: np.ndarray
    log_z_b: np.ndarray
    delta_logz: np.ndarray
    pooled_logz_sd: float
    within_root_logz_sd: float
    rel_z_cv: float
    t_a: np.ndarray
    t_b: np.ndarray
    u_g: np.ndarray
    u_mean: float
    u_se: float
    u_pilot_g: np.ndarray | None
    u_pilot_mean: float | None
    u_pilot_se: float | None
    bias_hat_g: np.ndarray
    bias_hat_mean: float
    bias_hat_se: float
    bias_hat_z: float
    paired_sign_pos_frac: float
    paired_sign_z: float
    alive_frac_a: float
    alive_frac_b: float


def within_root_logz_gauge_invariant_diag_np(
    log_w_a: np.ndarray,
    log_w_b: np.ndarray,
    f_a: np.ndarray,
    f_b: np.ndarray,
    *,
    est_a: np.ndarray | None = None,
    est_b: np.ndarray | None = None,
    pilot_z: np.ndarray | None = None,
    log_pilot_z: np.ndarray | None = None,
) -> WithinRootLogZDiag:
    """Gauge-invariant within-root `log Z` dispersion & 2-bank finite-bank bias (§§2.1, 2.8).

    Requires matched bank shape `[G, N]` so `0.5 * E[(log Z_A - log Z_B)^2] == Var(log Z_hat | I)`.
    Per §2.8, ONLY `u_g` and independent-pilot `u_pilot_g` are strictly unbiased; `bias_hat_g` is
    a self-normalized gauge-invariant proxy, and `paired_sign_z` is sensitive to median skewness on
    rare binary events.
    """
    lwa, alive_a = _check_log_weights_2d(log_w_a, "log_w_a")
    lwb, alive_b = _check_log_weights_2d(log_w_b, "log_w_b")
    if lwb.shape != lwa.shape:
        raise ValueError(f"Matched bank shapes required: log_w_a={lwa.shape}, log_w_b={lwb.shape}")
    g_roots = int(lwa.shape[0])
    fa, fb = _check_finite(f_a, "f_a", shape=lwa.shape), _check_finite(f_b, "f_b", shape=lwb.shape)
    if pilot_z is not None and log_pilot_z is not None:
        raise ValueError("Pass at most one of pilot_z or log_pilot_z")
    log_pz: np.ndarray | None = None
    if pilot_z is not None:
        pz = _check_finite(pilot_z, "pilot_z", shape=(g_roots,))
        if bool(np.any(pz <= 0.0)):
            raise ValueError("pilot_z entries must be strictly > 0")
        log_pz = np.log(pz)
    elif log_pilot_z is not None:
        log_pz = _check_finite(log_pilot_z, "log_pilot_z", shape=(g_roots,))

    ma, mb = np.max(lwa, axis=1, keepdims=True), np.max(lwb, axis=1, keepdims=True)
    with np.errstate(over="ignore", under="ignore"):
        ua = np.where(alive_a, np.exp(np.where(alive_a, lwa - ma, -np.inf)), 0.0)
        ub = np.where(alive_b, np.exp(np.where(alive_b, lwb - mb, -np.inf)), 0.0)
    lma, lmb = np.log(np.mean(ua, axis=1)), np.log(np.mean(ub, axis=1))
    log_z_a, log_z_b = (
        np.asarray(ma[:, 0] + lma, np.float64),
        np.asarray(mb[:, 0] + lmb, np.float64),
    )
    with np.errstate(over="ignore"):
        delta_logz = np.asarray((ma[:, 0] - mb[:, 0]) + (lma - lmb), dtype=np.float64)
    pooled_sd = _safe_sd(np.concatenate((log_z_a, log_z_b)), ddof=1)
    within_sd = _safe_rms(delta_logz) / math.sqrt(2.0)
    within_var = _sq_safe(within_sd)
    if not math.isfinite(within_var):
        rel_z_cv = within_var
    elif within_var <= 36.0:
        rel_z_cv = math.sqrt(math.expm1(within_var))
    else:
        rel_z_cv = math.exp(0.5 * within_var) if within_var <= 1419.5 else math.inf

    pa, pb = ua / np.sum(ua, axis=1, keepdims=True), ub / np.sum(ub, axis=1, keepdims=True)
    t_a_snis, t_b_snis = _weighted_row_mean(pa, fa, alive_a), _weighted_row_mean(pb, fb, alive_b)
    t_a = t_a_snis if est_a is None else _check_finite(est_a, "est_a", shape=(g_roots,))
    t_b = t_b_snis if est_b is None else _check_finite(est_b, "est_b", shape=(g_roots,))
    t_max = np.maximum.reduce((np.abs(t_a), np.abs(t_b), np.abs(t_a_snis), np.abs(t_b_snis)))
    t_scale = np.where(t_max > 1.0e150, t_max, 1.0)
    da_s = t_a / t_scale - t_a_snis / t_scale
    db_s = t_b / t_scale - t_b_snis / t_scale
    dt_s = t_a_snis / t_scale - t_b_snis / t_scale
    w_a, w_b = _sigmoid_stable(delta_logz), _sigmoid_stable(-delta_logz)
    th = -np.tanh(0.5 * delta_logz)
    b_s = (
        np.where(th == 0.0, 0.0, th * dt_s)
        + np.where(w_a == 0.0, 0.0, w_a * db_s)
        + np.where(w_b == 0.0, 0.0, w_b * da_s)
    )
    with np.errstate(over="ignore"):
        bias_hat_g = np.asarray(np.where(b_s == 0.0, 0.0, t_scale * b_s), dtype=np.float64)
    bias_mean, bias_se = _safe_mean(bias_hat_g), _safe_se(bias_hat_g)
    if g_roots < 2 or not (math.isfinite(bias_mean) and math.isfinite(bias_se)):
        bias_z = math.nan
    elif bias_se > 0.0:
        bias_z = bias_mean / bias_se
    else:
        bias_z = 0.0 if bias_mean == 0.0 else math.copysign(math.inf, bias_mean)

    # Exact log-space identities: u_g = Z_bar * bias_hat_g, u_pilot_g = (Z_bar / Z_pilot) * bias_hat_g.
    m_ab = np.maximum(ma[:, 0], mb[:, 0])
    with np.errstate(over="ignore", under="ignore"):
        za_s, zb_s = np.exp((ma[:, 0] - m_ab) + lma), np.exp((mb[:, 0] - m_ab) + lmb)
    log_zbar_s = np.log(0.5 * (za_s + zb_s))
    with np.errstate(over="ignore"):
        u_g = _log_scale_signed(m_ab + log_zbar_s, b_s, t_scale)
    u_pilot_g: np.ndarray | None = None
    u_pilot_mean: float | None = None
    u_pilot_se: float | None = None
    if log_pz is not None:
        with np.errstate(over="ignore"):
            u_pilot_g = _log_scale_signed((m_ab - log_pz) + log_zbar_s, b_s, t_scale)
        u_pilot_mean, u_pilot_se = _safe_mean(u_pilot_g), _safe_se(u_pilot_g)

    n_pos, n_neg = int(np.sum(bias_hat_g > 0.0)), int(np.sum(bias_hat_g < 0.0))
    n_nz = n_pos + n_neg
    return WithinRootLogZDiag(
        n_roots=g_roots,
        log_z_a=log_z_a,
        log_z_b=log_z_b,
        delta_logz=delta_logz,
        pooled_logz_sd=pooled_sd,
        within_root_logz_sd=within_sd,
        rel_z_cv=rel_z_cv,
        t_a=t_a,
        t_b=t_b,
        u_g=u_g,
        u_mean=_safe_mean(u_g),
        u_se=_safe_se(u_g),
        u_pilot_g=u_pilot_g,
        u_pilot_mean=u_pilot_mean,
        u_pilot_se=u_pilot_se,
        bias_hat_g=bias_hat_g,
        bias_hat_mean=bias_mean,
        bias_hat_se=bias_se,
        bias_hat_z=bias_z,
        paired_sign_pos_frac=(n_pos / n_nz) if n_nz > 0 else math.nan,
        paired_sign_z=((n_pos - n_neg) / math.sqrt(n_nz)) if n_nz > 0 else 0.0,
        alive_frac_a=float(np.mean(alive_a)),
        alive_frac_b=float(np.mean(alive_b)),
    )
