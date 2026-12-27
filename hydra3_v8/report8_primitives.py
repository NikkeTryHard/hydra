"""Pure-FP64 NumPy primitives for Hydra3 v8 Deep Report #8 (Lean Theorems #181-#185).

Implements the five mathematical breakthroughs and diagnostics from
`v8/research/yields/V8_YIELD_08_2026-12-27_1034CST.md` with zero JAX/GPU/TPU imports:
1. Symmetric S4 entry-vs-escape decomposition (§1.1) and solo exposure mix solver (§1.4).
2. Stabilized profiled forward-chi2 replay objective & zero-at-match CV (§§2.3-2.4, #183).
3. Second-moment Cauchy-Schwarz & baseline-floor water-filling (§§2.5-2.6, #182).
4. Two-bank independent unbiased finite-bank bias diagnostic (§2.8).
5. Horvitz-Thompson single-switch estimator & capped sqrt allocation (§3.3, #184).
6. Categorical forward/reverse-KL flip radii & retention loss bound (§4.3, #185).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

_MAX_SQRT_FLOAT: float = math.sqrt(float(np.finfo(np.float64).max))


def _f64(x: object) -> np.ndarray:
    return np.asarray(x, dtype=np.float64)


def _fin_scalar(name: str, val: float) -> float:
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return fval


def _fin_f64(name: str, arr: object, *, ndim: int | None = None) -> np.ndarray:
    out = _f64(arr)
    if ndim is not None and out.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}D, got shape {out.shape}")
    if not bool(np.all(np.isfinite(out))):
        raise ValueError(f"{name} contains non-finite values")
    return out


def _log_weight_f64(name: str, arr: object, *, ndim: int | None = None) -> np.ndarray:
    """Validate log-weights allowing partial `-inf` dead worlds; reject NaN, +inf, all--inf."""
    out = _f64(arr)
    if ndim is not None and out.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}D, got shape {out.shape}")
    if out.ndim < 1 or out.shape[-1] == 0:
        raise ValueError(f"{name} must be non-empty along last axis, got shape {out.shape}")
    if bool(np.any(np.isnan(out))) or bool(np.any(np.isposinf(out))):
        raise ValueError(f"{name} must not contain NaN or +inf")
    if bool(np.any(np.all(np.isneginf(out), axis=-1))):
        raise ValueError(f"{name} has a row with all -inf log-weights")
    return out


def _simplex_1d(name: str, arr: object, *, min_len: int = 1) -> np.ndarray:
    p = _fin_f64(name, arr, ndim=1)
    if p.shape[0] < min_len or bool(np.any(p < 0.0)):
        raise ValueError(f"{name} must be >= 0 with length >= {min_len}")
    s = float(np.sum(p))
    if abs(s - 1.0) > 1.0e-9:
        raise ValueError(f"{name} must sum to 1, got {s:.12g}")
    return p / s


def _prefix0(x: np.ndarray) -> np.ndarray:
    return np.concatenate((np.zeros(1, dtype=np.float64), np.cumsum(x)))


def _scale_exp(val: object, log_scale: object) -> np.ndarray:
    """Compute `val * exp(log_scale)` in log-space with exact 0 at `val == 0` and zero NaNs."""
    v, ls = np.broadcast_arrays(_f64(val), _f64(log_scale))
    nz = v != 0.0
    log_mag = np.where(nz, np.log(np.where(nz, np.abs(v), 1.0)) + ls, -math.inf)
    with np.errstate(over="ignore", under="ignore"):
        mag = np.where(nz, np.exp(log_mag), 0.0)
    return _f64(np.where(nz, np.copysign(mag, v), 0.0))


def _signed_half_sum_scaled(
    va: np.ndarray,
    lsa: np.ndarray,
    vb: np.ndarray,
    lsb: np.ndarray,
    log_div: np.ndarray | float = 0.0,
) -> np.ndarray:
    """Compute `0.5 * (va * exp(lsa) + vb * exp(lsb)) * exp(-log_div)` overflow/NaN-free."""
    nza, nzb = va != 0.0, vb != 0.0
    la = np.where(nza, np.log(np.where(nza, np.abs(va), 1.0)) + lsa, -math.inf)
    lb = np.where(nzb, np.log(np.where(nzb, np.abs(vb), 1.0)) + lsb, -math.inf)
    lmax = np.maximum(la, lb)
    safe_lmax = np.where(np.isneginf(lmax), 0.0, lmax)
    with np.errstate(over="ignore", under="ignore"):
        ta = np.where(nza, np.copysign(np.exp(la - safe_lmax), va), 0.0)
        tb = np.where(nzb, np.copysign(np.exp(lb - safe_lmax), vb), 0.0)
    return _scale_exp(0.5 * (ta + tb), safe_lmax - _f64(log_div))


@dataclass(frozen=True, slots=True)
class EntryEscapeDecomp:
    """Exact symmetric entry-vs-escape decomposition of S4 fourth-place finishes (§1.1)."""

    f0: float
    f1: float
    delta_f: float
    entry_effect: float
    escape_effect: float
    entry_share: float
    escape_share: float
    identity_abs_err: float


def s4_entry_vs_escape_decomp(n0: float, e0: float, n1: float, e1: float) -> EntryEscapeDecomp:
    """Decompose `F_1 - F_0` (`F_k = n_k*(1 - e_k)`) into exact entry and escape effects."""
    n0_f, e0_f = _fin_scalar("n0", n0), _fin_scalar("e0", e0)
    n1_f, e1_f = _fin_scalar("n1", n1), _fin_scalar("e1", e1)
    if n0_f < 0.0 or n1_f < 0.0 or not (0.0 <= e0_f <= 1.0 and 0.0 <= e1_f <= 1.0):
        raise ValueError(f"Invalid inputs: n0={n0_f}, e0={e0_f}, n1={n1_f}, e1={e1_f}")
    f0, f1 = n0_f * (1.0 - e0_f), n1_f * (1.0 - e1_f)
    delta_f = f1 - f0
    entry = (n1_f - n0_f) * (1.0 - 0.5 * (e0_f + e1_f))
    escape = -0.5 * (n0_f + n1_f) * (e1_f - e0_f)
    err = abs((entry + escape) - delta_f)
    if err > 1.0e-12 * max(1.0, abs(f0), abs(f1), abs(n0_f), abs(n1_f)):
        raise ValueError(f"Entry-vs-escape identity error {err:.3e} exceeded tolerance")
    e_sh = entry / delta_f if delta_f != 0.0 else math.nan
    s_sh = escape / delta_f if delta_f != 0.0 else math.nan
    return EntryEscapeDecomp(f0, f1, delta_f, entry, escape, e_sh, s_sh, err)


def solo_active_learner_exposure(p4: float, p3: float, p2: float, p1: float) -> float:
    """Compute solo active-learner gradient share `p1 / (4*p4 + 3*p3 + 2*p2 + p1)` (§1.4)."""
    p = _simplex_1d("table_mix", [p4, p3, p2, p1], min_len=4)
    denom = float(4.0 * p[0] + 3.0 * p[1] + 2.0 * p[2] + p[3])
    if denom <= 0.0:
        raise ValueError(f"Active learner denominator must be > 0, got {denom}")
    return float(p[3] / denom)


def solve_table_mix_for_target_solo_mass(
    target_solo_mass: float, p3: float = 0.0, p2: float = 0.0
) -> tuple[float, float]:
    """Solve `(p4, p1)` achieving exact `target_solo_mass` given fixed `(p3, p2)` (§1.4)."""
    rho = _fin_scalar("target_solo_mass", target_solo_mass)
    p3_f, p2_f = _fin_scalar("p3", p3), _fin_scalar("p2", p2)
    if p3_f < 0.0 or p2_f < 0.0 or (p3_f + p2_f) > 1.0 + 1.0e-12:
        raise ValueError(f"Invalid fixed shares p3={p3_f}, p2={p2_f}")
    rem = max(0.0, 1.0 - p3_f - p2_f)
    if rem == 0.0:
        if rho == 0.0:
            return (0.0, 0.0)
        raise ValueError("Cannot achieve positive target_solo_mass when p3 + p2 == 1")
    max_rho = rem / (1.0 + 2.0 * p3_f + p2_f)
    if rho < 0.0 or rho > max_rho + 1.0e-12:
        raise ValueError(f"target_solo_mass={rho:.6g} outside [0, {max_rho:.6g}]")
    if rho >= max_rho:
        return (0.0, rem)
    p1 = rho * (4.0 - p3_f - 2.0 * p2_f) / (1.0 + 3.0 * rho)
    p4 = max(0.0, rem - p1)
    return (float(p4), float(rem - p4))


@dataclass(frozen=True, slots=True)
class ProfiledChi2Grad:
    """Profiled forward-chi2 replay objective and unbiased gradients (§§2.3-2.4, Lean #183)."""

    log_m_hat: float
    m_hat: float
    loss: float
    g_nu: float
    g_theta: np.ndarray
    nu_star: float
    profiled_loss: float


def profiled_chi2_replay_grad_np(
    log_gamma: np.ndarray,
    log_r: np.ndarray,
    log_q: np.ndarray,
    score_q: np.ndarray,
    nu: float,
    *,
    use_centered_cv: bool = False,
    c_cv: float = 0.0,
    log_c_cv: float | None = None,
) -> ProfiledChi2Grad:
    """Evaluate log-stabilized profiled forward-chi2 loss and unbiased gradients."""
    lg = _log_weight_f64("log_gamma", log_gamma, ndim=1)
    lr, lq = _fin_f64("log_r", log_r, ndim=1), _fin_f64("log_q", log_q, ndim=1)
    sq = _fin_f64("score_q", score_q)
    nu_f, c_f = _fin_scalar("nu", nu), _fin_scalar("c_cv", c_cv)
    if log_c_cv is not None and c_f != 0.0:
        raise ValueError("Specify at most one of c_cv or log_c_cv")
    log_c_opt = None if log_c_cv is None else _fin_scalar("log_c_cv", log_c_cv)
    n = lg.shape[0]
    if lr.shape != (n,) or lq.shape != (n,) or sq.ndim < 1 or sq.shape[0] != n:
        raise ValueError(f"Mismatched shapes: lg={lg.shape}, lr={lr.shape}, lq={lq.shape}")

    live = np.isfinite(lg)
    log_b = np.where(live, 2.0 * np.where(live, lg, 0.0) - lr - lq, -math.inf)
    max_lb = float(np.max(log_b))
    w_rel = np.where(live, np.exp(np.where(live, log_b - max_lb, -math.inf)), 0.0)
    log_n = math.log(n)
    log_m_hat = max_lb + math.log(float(np.sum(w_rel))) - log_n
    if log_m_hat - nu_f > 709.0:
        raise ValueError(f"log_m_hat - nu = {log_m_hat - nu_f:.3g} overflows exp()")
    m_hat = math.exp(log_m_hat) if log_m_hat < 709.0 else math.inf
    scaled_m = math.exp(log_m_hat - nu_f)
    view = (n,) + (1,) * (sq.ndim - 1)

    if use_centered_cv:
        if float(np.max(np.abs(lr - lq))) > 1.0e-9:
            raise ValueError(
                "use_centered_cv=True requires on-policy samples (|log_r - log_q|<=1e-9)"
            )
        if log_c_opt is not None or c_f > 0.0:
            log_c = log_c_opt if log_c_opt is not None else math.log(c_f)
            if log_c - nu_f - log_n > 709.0:
                raise ValueError(f"log_c_cv - nu - log(n) = {log_c - nu_f - log_n:.3g} overflows")
            sc_n = math.exp(log_c - nu_f - log_n)
            delta = np.where(live, log_b - log_c, -math.inf)
            close = live & (np.abs(delta) < 1.0)
            b_n = np.where(live, np.exp(np.where(live, log_b - nu_f - log_n, -math.inf)), 0.0)
            # Dead worlds (`~live`) have B=0 and retain exact `-sc_n` CV contribution.
            a_w = np.where(close, sc_n * np.expm1(np.where(close, delta, 0.0)), b_n - sc_n)
            g_theta = _f64(-np.sum(a_w.reshape(view) * sq, axis=0))
        elif c_f < 0.0:
            log_mc = math.log(-c_f)
            if log_mc - nu_f - log_n > 709.0:
                raise ValueError(
                    f"log(|c_cv|) - nu - log(n) = {log_mc - nu_f - log_n:.3g} overflows"
                )
            b_n = np.where(live, np.exp(np.where(live, log_b - nu_f - log_n, -math.inf)), 0.0)
            a_w = b_n + math.exp(log_mc - nu_f - log_n)
            g_theta = _f64(-np.sum(a_w.reshape(view) * sq, axis=0))
        else:
            p_b = w_rel / float(np.sum(w_rel))
            g_theta = _scale_exp(-np.sum(p_b.reshape(view) * sq, axis=0), log_m_hat - nu_f)
    else:
        p_b = w_rel / float(np.sum(w_rel))
        g_theta = _scale_exp(-np.sum(p_b.reshape(view) * sq, axis=0), log_m_hat - nu_f)

    return ProfiledChi2Grad(
        log_m_hat, m_hat, scaled_m + nu_f, 1.0 - scaled_m, g_theta, log_m_hat, 1.0 + log_m_hat
    )


@dataclass(frozen=True, slots=True)
class SecondMomentOpt:
    """Optimal importance-sampling proposal minimizing `sum(A / q)` (§§2.5-2.6, Lean #182)."""

    q_star: np.ndarray
    m_min: float
    ess_ceiling_192: float
    lam: float
    n_clamped: int
    sum_err: float


def solve_second_moment_waterfill_np(
    a_vec: np.ndarray, q0: np.ndarray | None = None, eps_floor: float = 0.0
) -> SecondMomentOpt:
    """Solve unconstrained or baseline-floor-constrained second-moment water-filling."""
    a, eps = _fin_f64("a_vec", a_vec, ndim=1), _fin_scalar("eps_floor", eps_floor)
    if a.size == 0 or bool(np.any(a < 0.0)) or not (0.0 <= eps < 1.0):
        raise ValueError("Require non-empty a_vec >= 0 and eps_floor in [0, 1)")
    if q0 is None and eps > 0.0:
        raise ValueError("eps_floor > 0 requires a baseline distribution q0")
    s = np.sqrt(a)
    s_sum = float(np.sum(s))
    if s_sum <= 0.0:
        raise ValueError("a_vec must contain at least one strictly positive entry")
    q0_arr = None if q0 is None else _simplex_1d("q0", q0, min_len=a.shape[0])
    if q0_arr is not None and q0_arr.shape != a.shape:
        raise ValueError(f"q0 shape {q0_arr.shape} must match a_vec shape {a.shape}")
    if q0_arr is None or eps == 0.0:
        q_star = s / s_sum
        m_min = s_sum * s_sum
        ess = (192.0 / m_min) if m_min > 0.0 else math.inf
        return SecondMomentOpt(q_star, m_min, ess, m_min, 0, abs(float(q_star.sum()) - 1.0))

    ell = eps * q0_arr
    eps_sum = float(np.sum(ell))
    if eps_sum >= 1.0:
        raise ValueError(f"Floor mass eps*sum(q0)={eps_sum:.17g} must be strictly < 1")
    pos = s > 0.0
    s_pos, ell_pos = s[pos], ell[pos]
    bp = ell_pos / s_pos
    order = np.argsort(bp, kind="mergesort")
    s_ord, ell_ord = s_pos[order], ell_pos[order]
    ell_zero = float(np.sum(ell[~pos]))
    pref_s = _prefix0(s_ord)
    suf_ell = np.concatenate((np.cumsum(ell_ord[::-1])[::-1], np.zeros(1, dtype=np.float64)))
    vals = np.maximum.accumulate((ell_zero + suf_ell[:-1]) + bp[order] * pref_s[:-1])
    k = int(np.searchsorted(vals, 1.0, side="left"))
    t_star = (1.0 - (ell_zero + float(suf_ell[k]))) / float(pref_s[k])
    q_pos = np.empty_like(s_pos)
    q_pos[order[:k]] = np.maximum(ell_ord[:k], t_star * s_ord[:k])
    q_pos[order[k:]] = ell_ord[k:]
    q_star = ell.copy()
    q_star[pos] = q_pos
    m_min = float(np.sum(np.where(pos, a / np.where(pos, q_star, 1.0), 0.0)))
    ess = (192.0 / m_min) if m_min > 0.0 else math.inf
    inv_t = 1.0 / t_star
    lam = math.inf if inv_t > _MAX_SQRT_FLOAT else inv_t * inv_t
    n_cl = int(a.shape[0] - k)
    return SecondMomentOpt(q_star, m_min, ess, lam, n_cl, abs(float(q_star.sum()) - 1.0))


@dataclass(frozen=True, slots=True)
class TwoBankBiasDiag:
    """Two-bank independent unbiased finite-bank bias diagnostic (§2.8)."""

    z_a: np.ndarray
    z_b: np.ndarray
    log_z_a: np.ndarray
    log_z_b: np.ndarray
    f_a: np.ndarray
    f_b: np.ndarray
    t_a: np.ndarray
    t_b: np.ndarray
    bias_proxy: np.ndarray
    bias_proxy_normalized: np.ndarray
    within_root_log_z_diff: np.ndarray


def _bank_stats(
    lw: np.ndarray, f: np.ndarray, est: np.ndarray | float | None, bshape: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    m = np.max(lw, axis=-1, keepdims=True)
    live = np.isfinite(lw)
    u = np.where(live, np.exp(np.where(live, lw - m, -math.inf)), 0.0)
    mu = np.mean(u, axis=-1)
    f_rel = np.mean(u * f, axis=-1)
    m0 = m[..., 0]
    log_z = _f64(m0 + np.log(mu))
    t = _f64(f_rel / mu) if est is None else _fin_f64("est", est)
    if t.shape != bshape:
        raise ValueError(f"est shape {t.shape} must match batch shape {bshape}")
    return m0, mu, f_rel, log_z, t


def two_bank_unbiased_bias_diag_np(
    log_w_a: np.ndarray,
    f_a: np.ndarray,
    log_w_b: np.ndarray,
    f_b: np.ndarray,
    *,
    est_a: np.ndarray | float | None = None,
    est_b: np.ndarray | float | None = None,
    log_z_pilot: np.ndarray | float | None = None,
) -> TwoBankBiasDiag:
    """Estimate `Z * Bias(T)` and gauge-invariant bias ratio from two independent banks."""
    lwa, fa = _log_weight_f64("log_w_a", log_w_a), _fin_f64("f_a", f_a)
    lwb, fb = _log_weight_f64("log_w_b", log_w_b), _fin_f64("f_b", f_b)
    if lwa.shape != fa.shape or lwb.shape != fb.shape or lwa.shape[:-1] != lwb.shape[:-1]:
        raise ValueError(f"Invalid bank shapes: A={lwa.shape}/{fa.shape}, B={lwb.shape}/{fb.shape}")
    bshape = lwa.shape[:-1]
    ma0, mu_a, fa_rel, log_z_a, t_a = _bank_stats(lwa, fa, est_a, bshape)
    mb0, mu_b, fb_rel, log_z_b, t_b = _bank_stats(lwb, fb, est_b, bshape)
    z_a, z_b = _scale_exp(mu_a, ma0), _scale_exp(mu_b, mb0)
    f_a_o, f_b_o = _scale_exp(fa_rel, ma0), _scale_exp(fb_rel, mb0)
    term_a_rel, term_b_rel = mu_a * t_b - fa_rel, mu_b * t_a - fb_rel
    bias_proxy = _signed_half_sum_scaled(term_a_rel, ma0, term_b_rel, mb0)
    if log_z_pilot is not None:
        lzp = _fin_f64("log_z_pilot", log_z_pilot)
        if lzp.shape != bshape:
            raise ValueError(f"log_z_pilot shape {lzp.shape} must match batch shape {bshape}")
        log_div: np.ndarray = lzp
    else:
        log_div = _f64(np.logaddexp(log_z_a, log_z_b) - math.log(2.0))
    norm_p = _signed_half_sum_scaled(term_a_rel, ma0, term_b_rel, mb0, log_div)
    return TwoBankBiasDiag(
        z_a, z_b, log_z_a, log_z_b, f_a_o, f_b_o, t_a, t_b, bias_proxy, norm_p, log_z_a - log_z_b
    )


@dataclass(frozen=True, slots=True)
class SingleSwitchResult:
    """Unbiased Horvitz-Thompson single-switch continuation result (§3.3, Lean #184)."""

    y_hat: np.ndarray
    correction: np.ndarray
    cond_var: np.ndarray
    cond_var_ht: np.ndarray
    mean_y_hat: float
    fork_rate: float


def single_switch_estimate_np(
    y0: np.ndarray, y1_forked: np.ndarray, fork_mask: np.ndarray, rho: np.ndarray | float
) -> SingleSwitchResult:
    """Evaluate unbiased single-switch estimator ignoring un-forked `y1_forked` entries."""
    raw_mask = np.asarray(fork_mask)
    if raw_mask.dtype == np.bool_:
        mask_arr = raw_mask
    elif np.issubdtype(raw_mask.dtype, np.integer):
        if not bool(np.all((raw_mask == 0) | (raw_mask == 1))):
            raise ValueError("Integer fork_mask entries must be 0 or 1")
        mask_arr = raw_mask.astype(bool)
    else:
        raise ValueError(f"fork_mask must be boolean or 0/1 integer, got dtype {raw_mask.dtype}")
    y0_b, y1_b, mask_b, rho_b = np.broadcast_arrays(
        _fin_f64("y0", y0), _f64(y1_forked), mask_arr, _fin_f64("rho", rho)
    )
    if y0_b.size == 0 or bool(np.any((rho_b < 0.0) | (rho_b > 1.0))):
        raise ValueError("Require non-empty inputs with rho in [0, 1]")
    if bool(np.any(mask_b & (rho_b <= 0.0))) or bool(np.any(mask_b & ~np.isfinite(y1_b))):
        raise ValueError("Require rho > 0 and finite y1_forked wherever fork_mask is True")
    diff_f = np.where(mask_b, y1_b, y0_b) - y0_b
    rho_safe = np.where(mask_b, rho_b, 1.0)
    corr = np.where(mask_b, diff_f / rho_safe, 0.0)
    y_hat = y0_b + corr
    mask_ht = mask_b & (rho_b < 1.0)
    diff_ht = np.where(mask_ht, diff_f, 0.0)
    rho_ht = np.where(mask_ht, rho_safe, 1.0)
    cv_ht = np.where(mask_ht, ((1.0 - rho_ht) / rho_ht) * (diff_ht * diff_ht) / rho_ht, 0.0)
    y1_fin, pos_r = np.isfinite(y1_b), rho_b > 0.0
    valid_cv = y1_fin & pos_r
    valid_cv_lt1 = valid_cv & (rho_b < 1.0)
    diff_cv = np.where(valid_cv_lt1, y1_b, y0_b) - y0_b
    rho_cv = np.where(valid_cv_lt1, rho_b, 1.0)
    exact_cv = np.where(valid_cv_lt1, ((1.0 - rho_cv) / rho_cv) * (diff_cv * diff_cv), 0.0)
    z0_cv = np.where(y1_fin & (~pos_r) & (y1_b == y0_b), 0.0, np.nan)
    cond_var = np.where(valid_cv, exact_cv, z0_cv)
    return SingleSwitchResult(
        _f64(y_hat),
        _f64(corr),
        _f64(cond_var),
        _f64(cv_ht),
        float(y_hat.mean()),
        float(mask_b.mean()),
    )


def solve_optimal_switch_rho_np(
    s2_obs: np.ndarray, cost_obs: np.ndarray, budget_cost: float, p_obs: np.ndarray | None = None
) -> np.ndarray:
    """Solve capped sqrt water-filling `rho*(O) = min(1, sqrt(s2/(lam*c)))` (§3.3, Lean #184)."""
    s2, cost = _fin_f64("s2_obs", s2_obs, ndim=1), _fin_f64("cost_obs", cost_obs, ndim=1)
    budget, k_len = _fin_scalar("budget_cost", budget_cost), s2.shape[0]
    bad = k_len == 0 or cost.shape != (k_len,) or bool(np.any(s2 < 0)) or bool(np.any(cost <= 0))
    if bad or budget < 0.0:
        raise ValueError("Require matching non-empty s2_obs >= 0, cost_obs > 0, budget_cost >= 0")
    p = np.full(k_len, 1.0 / k_len) if p_obs is None else _fin_f64("p_obs", p_obs, ndim=1)
    if p.shape != (k_len,) or bool(np.any(p < 0.0)) or float(np.sum(p)) <= 0.0:
        raise ValueError("p_obs must match s2_obs, be >= 0, and have positive sum")
    pos = (p > 0.0) & (s2 > 0.0)
    if budget == 0.0 or not bool(np.any(pos)):
        return np.zeros(k_len, dtype=np.float64)
    w_pos = p[pos] * cost[pos]
    if budget >= float(np.sum(w_pos)):
        return np.where(pos, 1.0, 0.0).astype(np.float64)

    sqrt_s2, sqrt_c = np.sqrt(s2[pos]), np.sqrt(cost[pos])
    r_pos, bp = sqrt_s2 / sqrt_c, sqrt_c / sqrt_s2
    order = np.argsort(bp, kind="mergesort")
    m = r_pos.shape[0]
    w_ord, r_ord = w_pos[order], r_pos[order]
    wr_ord = p[pos][order] * sqrt_c[order] * sqrt_s2[order]
    pref_w, suf_wr = _prefix0(w_ord[:-1]), np.cumsum(wr_ord[::-1])[::-1]
    vals = np.maximum.accumulate(pref_w + bp[order] * suf_wr)
    idx = int(np.searchsorted(vals, budget, side="left"))

    rho_ord = np.empty(m, dtype=np.float64)
    if idx >= m:
        rho_ord[:] = 1.0
    else:
        rho_ord[:idx] = 1.0
        t_star = max(0.0, budget - float(pref_w[idx])) / float(suf_wr[idx])
        rho_ord[idx:] = np.minimum(1.0, t_star * r_ord[idx:])

    actual_cost = float(np.sum(w_ord * rho_ord))
    if actual_cost > budget:
        if idx < m:
            unsat_cost = float(np.sum(w_ord[idx:] * rho_ord[idx:]))
            if unsat_cost > actual_cost - budget:
                shrink = max(0.0, 1.0 - (actual_cost - budget) / unsat_cost - 1.0e-15)
                rho_ord[idx:] *= shrink
                actual_cost = float(np.sum(w_ord * rho_ord))
        if actual_cost > budget:
            rho_ord *= max(0.0, (budget / actual_cost) * (1.0 - 1.0e-15))

    rho_pos = np.empty(m, dtype=np.float64)
    rho_pos[order] = np.clip(rho_ord, 0.0, 1.0)
    out = np.zeros(k_len, dtype=np.float64)
    out[pos] = rho_pos
    return out


@dataclass(frozen=True, slots=True)
class KlFlipRadius:
    """Exact pairwise forward-KL and reverse-KL action-flip radii (§4.3, Lean #185)."""

    argmax_idx: int
    runner_up_idx: int
    kappa_f_min: float
    kappa_r_min: float
    kappa_f_all: np.ndarray
    kappa_r_all: np.ndarray


def categorical_kl_flip_radius_np(p: np.ndarray) -> KlFlipRadius:
    """Compute exact forward-KL and reverse-KL action-flip radii for categorical `p`."""
    p_arr = _simplex_1d("p", p, min_len=1)
    if p_arr.shape[0] == 1:
        inf1 = np.array([math.inf], dtype=np.float64)
        return KlFlipRadius(0, -1, math.inf, math.inf, inf1, inf1.copy())
    a_star = int(np.argmax(p_arr))
    p_a = float(p_arr[a_star])
    others = np.arange(p_arr.shape[0]) != a_star
    best_b = int(np.argmax(np.where(others, p_arr, -1.0)))
    strict = others & (p_arr < p_a)

    s_ab = p_a + p_arr
    safe_s = np.where(s_ab > 0.0, s_ab, 1.0)
    delta = np.where(strict, (p_a - p_arr) / safe_s, 0.0)
    d2 = delta * delta
    kf_t = (
        0.5
        * s_ab
        * d2
        * (1.0 + d2 * (1.0 / 6.0 + d2 * (1.0 / 15.0 + d2 * (1.0 / 28.0 + d2 / 45.0))))
    )
    pos_b = p_arr > 0.0
    safe_pb = np.where(pos_b, p_arr, 1.0)
    term_b = np.where(pos_b, p_arr * (math.log(2.0) + np.log(safe_pb) - np.log(safe_s)), 0.0)
    kf_pos = np.where(delta < 2.0e-2, kf_t, p_a * np.log1p(delta) + term_b)
    kf_cmp = np.where(p_arr == 0.0, p_a * math.log(2.0), np.where(p_arr >= p_a, 0.0, kf_pos))
    kappa_f = np.where(others, kf_cmp, math.inf)

    denom_r = math.sqrt(p_a) + np.sqrt(p_arr)
    diff_s = np.where(strict, (p_a - p_arr) / np.where(denom_r > 0.0, denom_r, 1.0), 0.0)
    h2 = diff_s * diff_s
    other_sum = float(np.sum(p_arr[others]))
    rem = np.maximum(0.0, other_sum - p_arr) + 2.0 * np.sqrt(p_a * p_arr)
    kr_lo = -np.log1p(-np.where(h2 <= 0.5, h2, 0.0))
    kr_hi = np.where(rem > 0.0, -np.log(np.where(rem > 0.0, rem, 1.0)), math.inf)
    kr_pos = np.where(h2 <= 0.5, kr_lo, kr_hi)
    kappa_r = np.where(others, np.where(p_arr >= p_a, 0.0, kr_pos), math.inf)
    return KlFlipRadius(
        a_star, best_b, float(kappa_f[best_b]), float(kappa_r[best_b]), _f64(kappa_f), _f64(kappa_r)
    )


def retention_loss_upper_bound_np(
    values: np.ndarray, kl_divs: np.ndarray, radii: np.ndarray
) -> float:
    """Compute exact value-weighted action-retention loss bound `sum(v * min(1, D / kappa))`."""
    v, d, r = _fin_f64("values", values), _f64(kl_divs), _f64(radii)
    if v.shape != d.shape or v.shape != r.shape:
        raise ValueError(f"Shape mismatch: values={v.shape}, kl_divs={d.shape}, radii={r.shape}")
    if bool(np.any(np.isnan(d))) or bool(np.any(np.isnan(r))):
        raise ValueError("kl_divs and radii must not contain NaN")
    if bool(np.any(v < 0.0)) or bool(np.any(d < 0.0)) or bool(np.any(r < 0.0)):
        raise ValueError("Require values >= 0, kl_divs >= 0, radii >= 0")
    zero = (d == 0.0) | (np.isinf(r) & np.isfinite(d))
    full = (~zero) & (d >= r)
    need_div = (~zero) & (~full)
    frac = np.where(
        zero, 0.0, np.where(full, 1.0, np.where(need_div, d, 0.0) / np.where(need_div, r, 1.0))
    )
    return float(np.sum(v * frac))
