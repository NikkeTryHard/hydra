"""Wave-124C frontier upgrades to Hydra3 v8 Deep Report #8 in pure FP64 NumPy (zero JAX/Torch/SciPy).

Implements Rank #1 (AM-PPI + root-MSE Neyman + geometric-path robust DR-HT single-switch),
Rank #2 (off-policy LOO score-norm profiled forward-chi2 + ESS-bisected beta annealing),
and Rank #3 (Lipschitz anchored-QRE interior league + active-seat solo mix inversion).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

_REAL_T = (int, float, np.integer, np.floating)
_INF = math.inf
_LOG_MAX = 709.78
_KL_COEFFS = (1 / 45360, 1 / 5760, 1 / 840, 1 / 144, 1 / 30, 0.125, 1 / 3, 0.5)


def _chk_int(v: object, n: str, lo: int) -> int:
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)):
        raise TypeError(f"{n} must be an integer, got {type(v).__name__}")
    if (out := int(v)) < lo:
        raise ValueError(f"{n} must be >= {lo}, got {out}")
    return out


def _chk_f(v: object, n: str, lo: float = -_INF, hi: float = _INF, op: str = "[]") -> float:
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, _REAL_T):
        raise TypeError(f"{n} must be a real number, got {type(v).__name__}")
    x = float(v)
    bad = (not math.isfinite(x)) or ((x <= lo) if op[0] == "(" else (x < lo))
    if bad or ((x >= hi) if op[1] == ")" else (x > hi)):
        raise ValueError(f"{n} out of range or non-finite, got {v!r}")
    return x


def _real_f64(
    arr: object, n: str, nd: int | None = None, fin: bool = True, lw: bool = False
) -> np.ndarray:
    raw = np.asarray(arr)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.number) or np.iscomplexobj(raw):
        raise TypeError(f"{n} must have real numeric dtype, got {raw.dtype}")
    out = raw.astype(np.float64, copy=False)
    if nd is not None and out.ndim != nd:
        raise ValueError(f"{n} must be {nd}D, got shape {out.shape}")
    if lw:
        bad = out.size == 0 or bool(np.any(np.isnan(out) | np.isposinf(out)))
        if bad or bool(np.all(np.isneginf(out))):
            raise ValueError(f"{n} must have finite entries and no NaN/+inf")
    elif fin and not bool(np.all(np.isfinite(out))):
        raise ValueError(f"{n} contains non-finite values")
    return out


def _norm_w(weights: object | None, n_w: int, name: str = "world_weights") -> np.ndarray:
    if weights is None:
        return np.full(n_w, 1.0 / float(n_w), dtype=np.float64)
    w = _real_f64(weights, name, 1)
    if w.shape != (n_w,) or bool(np.any(w < 0.0)) or (wm := float(np.max(w))) <= 0.0:
        raise ValueError(f"{name} must be >= 0 with positive sum and shape ({n_w},)")
    return np.asarray((ws := w / wm) / float(np.sum(ws)), dtype=np.float64)


def _mexp(mask: np.ndarray, log_x: np.ndarray, shift: float = 0.0) -> np.ndarray:
    with np.errstate(over="ignore", under="ignore"):
        ex = np.exp(np.where(mask, log_x, -_INF) - shift)
    return np.asarray(np.where(mask, ex, 0.0), dtype=np.float64)


def _scale_exp(val: np.ndarray, log_scale: float) -> np.ndarray:
    nz = val != 0.0
    mag = _mexp(nz, np.log(np.where(nz, np.abs(val), 1.0)) + log_scale)
    return np.asarray(np.where(nz, np.copysign(mag, val), 0.0), dtype=np.float64)


def _ess_alive(lw_a: np.ndarray, beta: float = 1.0) -> float:
    k_a = int(lw_a.size)
    if k_a == 1 or beta == 0.0:
        return float(k_a)
    with np.errstate(over="ignore", under="ignore"):
        u = lw_a - float(np.max(lw_a))
        if float(np.min(u)) == 0.0:
            return float(k_a)
        bu = beta * u
    m1, m2 = bu >= -745.0, bu >= -372.5
    s1 = float(np.sum(_mexp(m1, bu)))
    s2 = float(np.sum(_mexp(m2, 2.0 * np.where(m2, bu, 0.0))))
    return float(min(float(k_a), max(1.0, (s1 * s1) / s2)))


def _loo_logsumexp(log_x: np.ndarray, extra_log: float = -_INF) -> np.ndarray:
    """Compute O(M) exact leave-one-out log(sum_{j!=m} exp(log_x[j]) + exp(extra_log))."""
    m_n, fin = int(log_x.size), np.isfinite(log_x)
    if not bool(np.any(fin)):
        return np.full(m_n, extra_log, dtype=np.float64)

    def _e_ext(m_ref: float) -> float:
        d = extra_log - m_ref
        return math.exp(d) if (math.isfinite(extra_log) and d > -745.0) else 0.0

    im = int(np.argmax(log_x))
    m_g = max(float(log_x[im]), extra_log)
    ex = _mexp(fin, log_x, m_g)
    s_l = np.maximum(0.0, (float(np.sum(ex)) + _e_ext(m_g)) - ex)
    out = np.where(s_l > 0.0, m_g + np.log(np.where(s_l > 0.0, s_l, 1.0)), -_INF)
    rst = np.arange(m_n) != im
    m_r = max(float(np.max(log_x[rst])), extra_log)
    if math.isfinite(m_r):
        out[im] = m_r + math.log(float(np.sum(_mexp(fin[rst], log_x[rst], m_r))) + _e_ext(m_r))
    else:
        out[im] = -_INF
    return np.asarray(out, dtype=np.float64)


def _waterfill_log_rho(log_r: np.ndarray, log_c: np.ndarray, b_cs: float) -> np.ndarray:
    """Solve exact log-space water-filling rho_i = min(1, exp(log_t + log_r_i)) under cost budget."""
    m = int(log_r.size)
    order = np.argsort(-log_r, kind="mergesort")
    lr_o, lc_o = log_r[order], log_c[order]
    c_o = _mexp(np.ones(m, dtype=bool), lc_o)
    pref_c = np.concatenate((np.zeros(1, dtype=np.float64), np.cumsum(c_o)))
    if b_cs >= float(pref_c[m]):
        return np.ones(m, dtype=np.float64)
    ls = lc_o + lr_o
    suf_lse = np.full(m + 1, -_INF, dtype=np.float64)
    acc = -_INF
    for i in range(m - 1, -1, -1):
        suf_lse[i] = acc = float(np.logaddexp(acc, float(ls[i])))
    lt = suf_lse[1:] - lr_o
    vals = np.maximum.accumulate(pref_c[1:] + _mexp(lt > -745.0, lt))
    idx = min(m - 1, int(np.searchsorted(vals, b_cs, side="left")))
    log_t = math.log(b_cs - float(pref_c[idx])) - float(suf_lse[idx])
    rho_o = np.ones(m, dtype=np.float64)
    with np.errstate(over="ignore", under="ignore"):
        rho_o[idx:] = np.minimum(1.0, np.exp(np.minimum(0.0, log_t + lr_o[idx:])))
    if (act_cs := float(np.sum(c_o * rho_o))) > b_cs:
        if (unsat := float(np.sum(c_o[idx:] * rho_o[idx:]))) > act_cs - b_cs:
            rho_o[idx:] *= max(0.0, 1.0 - (act_cs - b_cs) / unsat - 1.0e-15)
            act_cs = float(np.sum(c_o * rho_o))
        if act_cs > b_cs:
            rho_o *= max(0.0, (b_cs / act_cs) * (1.0 - 1.0e-15))
    rho = np.empty(m, dtype=np.float64)
    rho[order] = np.clip(rho_o, 0.0, 1.0)
    return rho


@dataclass(frozen=True, slots=True)
class RobustDrSwitchResult:
    """Power-tuned, weight-aware robust DR-HT single-switch search result."""

    q0: float
    q1_hat: float
    var_hat_ht: float
    alpha: float
    n_forks: int
    rho: np.ndarray
    fork_mask: np.ndarray
    y_hat: np.ndarray
    expected_cost_frac: float
    realized_cost_frac: float


def fit_am_ppi_alpha_np(
    delta_y_calib: np.ndarray,
    delta_hat_calib: np.ndarray,
    world_weights_calib: np.ndarray | None = None,
    rho_calib: np.ndarray | None = None,
    *,
    clip_alpha: tuple[float, float] = (0.0, 2.0),
) -> float:
    """Fit frozen AM-PPI optimal power-tuning scalar alpha* (arXiv:2605.08429v2)."""
    dy = _real_f64(delta_y_calib, "delta_y_calib", 1)
    dh = _real_f64(delta_hat_calib, "delta_hat_calib", 1)
    if (n := int(dy.size)) < 1 or dh.shape != (n,):
        raise ValueError(f"Mismatched or empty calib shapes: {dy.shape}, {dh.shape}")
    if not isinstance(clip_alpha, (tuple, list)) or len(clip_alpha) != 2:
        raise TypeError("clip_alpha must be a 2-tuple of finite real numbers")
    a_lo, a_hi = _chk_f(clip_alpha[0], "clip_alpha[0]"), _chk_f(clip_alpha[1], "clip_alpha[1]")
    if a_lo > a_hi:
        raise ValueError(f"clip_alpha lower {a_lo} > upper {a_hi}")
    if world_weights_calib is None:
        w_raw = np.ones(n, dtype=np.float64)
    else:
        w_raw = _real_f64(world_weights_calib, "world_weights_calib", 1)
        if w_raw.shape != (n,) or bool(np.any(w_raw < 0.0)) or float(np.max(w_raw)) <= 0.0:
            raise ValueError(f"world_weights_calib must be >= 0 with positive sum and shape ({n},)")
    act, rho = (w_raw > 0.0) & (dh != 0.0), None
    if rho_calib is not None:
        rho = _real_f64(rho_calib, "rho_calib", 1)
        if rho.shape != (n,) or bool(np.any((rho <= 0.0) | (rho > 1.0))):
            raise ValueError(f"rho_calib must lie in (0, 1] with shape ({n},)")
        act &= rho < 1.0
    if not bool(np.any(act)):
        return 0.0
    la = 2.0 * np.log(w_raw[act]) + (0.0 if rho is None else np.log1p(-rho[act]) - np.log(rho[act]))
    dy_a, dh_a = dy[act], dh[act]
    l_den = la + 2.0 * (l_dh := np.log(np.abs(dh_a)))
    if (sum_d := float(np.sum(np.exp(l_den - (m_d := float(np.max(l_den))))))) <= 0.0:
        return 0.0
    if not bool(np.any(nz := dy_a != 0.0)):
        return float(min(a_hi, max(a_lo, 0.0)))
    l_num = la[nz] + l_dh[nz] + np.log(np.abs(dy_a[nz]))
    e_num = np.exp(l_num - (m_n := float(np.max(l_num))))
    if (sum_n := float(np.sum(np.sign(dy_a[nz]) * np.sign(dh_a[nz]) * e_num))) == 0.0:
        return float(min(a_hi, max(a_lo, 0.0)))
    lr = (m_n - m_d) + (math.log(abs(sum_n)) - math.log(sum_d))
    mag = _INF if lr > _LOG_MAX else (0.0 if lr < -745.0 else math.exp(lr))
    return float(min(a_hi, max(a_lo, math.copysign(mag, sum_n))))


def solve_robust_geometric_neyman_rho_np(
    world_weights: np.ndarray,
    pred_mse: np.ndarray,
    fork_cost: np.ndarray,
    disagree_mask: np.ndarray,
    *,
    budget_frac: float = 0.20,
    gamma_robust: float = 0.15,
) -> np.ndarray:
    """Solve capped weight-aware root-MSE Neyman rho with geometric-path minimax robustification."""
    w_raw = _real_f64(world_weights, "world_weights", 1)
    if (k_w := int(w_raw.size)) < 1 or bool(np.any(w_raw < 0.0)) or float(np.max(w_raw)) <= 0.0:
        raise ValueError("world_weights must be non-empty 1D >= 0 with positive sum")
    mse, cost = _real_f64(pred_mse, "pred_mse", 1), _real_f64(fork_cost, "fork_cost", 1)
    if (dis_m := np.asarray(disagree_mask)).dtype != np.bool_:
        raise TypeError(f"disagree_mask must have bool dtype, got {dis_m.dtype}")
    if dis_m.shape != (k_w,) or mse.shape != (k_w,) or cost.shape != (k_w,):
        raise ValueError(f"Mismatched shapes for length {k_w}")
    if bool(np.any(mse < 0.0)) or bool(np.any(cost <= 0.0)):
        raise ValueError("Require pred_mse >= 0 and fork_cost > 0")
    b_frac = _chk_f(budget_frac, "budget_frac", 0.0, 1.0)
    gamma = _chk_f(gamma_robust, "gamma_robust", 0.0, 1.0)
    if not bool(np.any(act_d := dis_m & (w_raw > 0.0))):
        return np.zeros(k_w, dtype=np.float64)
    if b_frac <= 0.0 or bool(np.any(mse[act_d] <= 0.0)):
        raise ValueError("Require budget_frac > 0 and pred_mse > 0 on active disagreeing worlds")
    log_c_all = np.log(cost) - float(np.max(np.log(cost)))
    cs = _mexp(np.ones(k_w, dtype=bool), log_c_all)
    b_cs, d_cs = b_frac * float(np.sum(cs)), float(np.sum(cs[act_d]))
    if b_cs >= d_cs:
        return np.where(act_d, 1.0, 0.0).astype(np.float64)

    r_unif, lc_act = b_cs / d_cs, log_c_all[act_d]
    if gamma == 1.0:
        rho_act = np.full(int(np.sum(act_d)), min(1.0, r_unif), dtype=np.float64)
    else:
        lr_n = np.log(w_raw[act_d]) + 0.5 * np.log(mse[act_d]) - 0.5 * lc_act
        r_ney = _waterfill_log_rho(lr_n, lc_act, b_cs)
        if not bool(np.all(r_ney > 0.0)):
            raise ValueError("Optimal Neyman rho underflowed to 0 on an active disagreeing world")
        lr_g = (1.0 - gamma) * np.log(r_ney) + gamma * math.log(r_unif)
        rho_act = r_ney if gamma == 0.0 else _waterfill_log_rho(lr_g, lc_act, b_cs)
    rho = np.zeros(k_w, dtype=np.float64)
    rho[act_d] = rho_act
    if (act_cs := float(np.sum(cs * rho))) > b_cs:
        rho *= max(0.0, (b_cs / act_cs) * (1.0 - 1.0e-15))
    if not bool(np.all(rho[act_d] > 0.0)):
        raise ValueError("Robust geometric rho underflowed to 0 on an active disagreeing world")
    return rho


def run_robust_dr_single_switch_np(
    y0: np.ndarray,
    y1_or_lazy: np.ndarray | Callable[[np.ndarray], np.ndarray],
    delta_hat: np.ndarray,
    disagree_mask: np.ndarray,
    pred_mse: np.ndarray,
    fork_cost: np.ndarray,
    *,
    alpha: float = 1.0,
    budget_frac: float = 0.20,
    gamma_robust: float = 0.15,
    world_weights: np.ndarray | None = None,
    seed: int = 0,
) -> RobustDrSwitchResult:
    """Run power-tuned, weight-aware robust DR-HT single-switch continuation estimator."""
    y0_a, dh = _real_f64(y0, "y0", 1), _real_f64(delta_hat, "delta_hat", 1)
    if (k_w := int(y0_a.size)) < 1 or dh.shape != (k_w,):
        raise ValueError(f"Mismatched or empty y0/delta_hat: {y0_a.shape}/{dh.shape}")
    af, seed_i = _chk_f(alpha, "alpha"), _chk_int(seed, "seed", 0)
    w, cost = _norm_w(world_weights, k_w), _real_f64(fork_cost, "fork_cost", 1)
    rho = solve_robust_geometric_neyman_rho_np(
        w, pred_mse, cost, disagree_mask, budget_frac=budget_frac, gamma_robust=gamma_robust
    )
    act_d = np.asarray(disagree_mask, dtype=np.bool_) & (w > 0.0)
    fm = (rho > 0.0) & (np.random.default_rng(seed_i).random(k_w) < rho)
    f_idx = np.flatnonzero(fm)
    y1_m = np.full(k_w, np.nan, dtype=np.float64)
    if callable(y1_or_lazy) and f_idx.size > 0:
        sub = _real_f64(y1_or_lazy(f_idx), "y1_lazy", 1)
        if sub.shape != (int(f_idx.size),):
            raise ValueError(f"y1_lazy shape {sub.shape} != ({int(f_idx.size)},)")
        y1_m[f_idx] = sub
    elif not callable(y1_or_lazy):
        y1_r = _real_f64(y1_or_lazy, "y1_or_lazy", 1, fin=False)
        if y1_r.shape != (k_w,) or (f_idx.size > 0 and not bool(np.all(np.isfinite(y1_r[f_idx])))):
            raise ValueError("y1_or_lazy must match y0 shape and be finite on forked slots")
        y1_m[f_idx] = y1_r[f_idx]

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        adj = np.where(act_d, af * dh, 0.0)
        yh = np.where(fm, y0_a, y0_a + adj)
        if f_idx.size > 0:
            yh[fm & (rho == 1.0)] = y1_m[fm & (rho == 1.0)]
            if bool(np.any(lt1 := fm & (rho < 1.0))):
                r1 = rho[lt1]
                yh[lt1] = y0_a[lt1] + ((y1_m[lt1] - y0_a[lt1]) - (1.0 - r1) * adj[lt1]) / r1
    if not bool(np.all(np.isfinite(yh))):
        raise ValueError("DR-HT single-switch y_hat overflowed FP64")

    vh = 0.0
    if bool(np.any(hm := fm & (rho < 1.0))):
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            r_ht = (y1_m[hm] - y0_a[hm]) - adj[hm]
        if not bool(np.all(np.isfinite(r_ht))):
            vh = _INF
        elif bool(np.any(nz := (r_ht != 0.0) & (w[hm] > 0.0))):
            rn = rho[hm][nz]
            lt = 2.0 * (np.log(w[hm][nz]) + np.log(np.abs(r_ht[nz])) - np.log(rn)) + np.log1p(-rn)
            ml = float(np.max(lt))
            ltot = _INF if ml > _LOG_MAX else ml + math.log(float(np.sum(np.exp(lt - ml))))
            vh = math.exp(ltot) if ltot <= _LOG_MAX else _INF

    def _wd(v: np.ndarray) -> float:
        if (vm := float(np.max(np.abs(v)))) == 0.0:
            return 0.0
        return float(max(-1.0, min(1.0, float(np.dot(w, v / vm))))) * vm

    cs = _mexp(np.ones(k_w, dtype=bool), np.log(cost) - float(np.max(np.log(cost))))
    t_cs, yh_a = float(np.sum(cs)), np.asarray(yh, dtype=np.float64)
    q0, q1, nf = _wd(y0_a), _wd(yh_a), int(f_idx.size)
    ef, rf = float(np.sum(cs * rho)) / t_cs, float(np.sum(cs[fm])) / t_cs
    return RobustDrSwitchResult(q0, q1, vh, af, nf, rho, fm, yh_a, ef, rf)


@dataclass(frozen=True, slots=True)
class OffPolicyChi2GradResult:
    """Off-policy LOO score-norm-baseline profiled forward-chi2 gradient result."""

    g_theta: np.ndarray
    g_nu: float
    profiled_obj: float
    ess_w: float
    ess_w2: float
    c_loo: np.ndarray
    log_b_bar: float


def bisect_ess_beta_np(
    log_w: np.ndarray,
    *,
    min_ess_frac: float = 0.25,
    beta_lo: float = 0.5,
    beta_hi: float = 2.0,
    n_iter: int = 64,
) -> tuple[float, float]:
    """Find largest beta in [beta_lo, beta_hi] with ESS(w^beta)/K_alive >= min_ess_frac."""
    lw = _real_f64(log_w, "log_w", 1, fin=False, lw=True)
    tgt, lo = _chk_f(min_ess_frac, "min_ess_frac", 0.0, 1.0, "(]"), _chk_f(beta_lo, "beta_lo", 0.0)
    hi, iters = _chk_f(beta_hi, "beta_hi", lo), _chk_int(n_iter, "n_iter", 1)
    lw_a = lw[np.isfinite(lw)]
    k_a = float(lw_a.size)
    if (f_hi := _ess_alive(lw_a, hi) / k_a) >= tgt:
        return (hi, f_hi)
    if (f_lo := _ess_alive(lw_a, lo) / k_a) < tgt:
        return (lo, f_lo)
    for _ in range(iters):
        if (mid := lo + 0.5 * (hi - lo)) in (lo, hi):
            break
        lo, hi = (mid, hi) if (_ess_alive(lw_a, mid) / k_a) >= tgt else (lo, mid)
    return (float(lo), float(_ess_alive(lw_a, lo) / k_a))


def offpolicy_loo_chi2_grad_np(
    log_gamma: np.ndarray,
    log_q: np.ndarray,
    log_r: np.ndarray,
    score_q: np.ndarray,
    nu: float,
    *,
    eps_num: float = 1.0e-12,
    use_loo_baseline: bool = True,
) -> OffPolicyChi2GradResult:
    """Evaluate gauge-stabilized off-policy LOO score-norm profiled forward-chi2 gradients."""
    lg = _real_f64(log_gamma, "log_gamma", 1, fin=False, lw=True)
    lq, lr = _real_f64(log_q, "log_q", 1), _real_f64(log_r, "log_r", 1)
    sq = _real_f64(score_q, "score_q")
    nu_f, eps_f = _chk_f(nu, "nu"), _chk_f(eps_num, "eps_num", 0.0)
    if not isinstance(use_loo_baseline, (bool, np.bool_)):
        raise TypeError(f"use_loo_baseline must be bool, got {type(use_loo_baseline).__name__}")
    use_loo, m_n = bool(use_loo_baseline), int(lg.size)
    bad_s = lq.shape != (m_n,) or lr.shape != (m_n,) or sq.ndim < 1 or sq.shape[0] != m_n
    if m_n < 2 or bad_s or sq.size == 0:
        raise ValueError(f"Need M>=2 non-empty matching shapes: lg={lg.shape}, sq={sq.shape}")

    live = np.isfinite(lg)
    with np.errstate(over="ignore", invalid="ignore"):
        l_rho, lw_a, lg_m_lr = lq - lr, lg[live] - lq[live], lg[live] - lr[live]
    ok_d = np.all(np.isfinite(l_rho)) and np.all(np.isfinite(lw_a)) and np.all(np.isfinite(lg_m_lr))
    if not bool(ok_d):
        raise ValueError("Log-density differences overflowed FP64")
    lw = np.full(m_n, -_INF, dtype=np.float64)
    lw[live] = lw_a
    ew, ew2 = _ess_alive(lw_a, 1.0), _ess_alive(lw_a, 2.0)

    with np.errstate(over="ignore", invalid="ignore"):
        lw2 = 2.0 * np.where(live, lw, 0.0)
        lb = np.where(live, l_rho + lw2, -_INF)
    if not bool(np.all(np.isfinite(lb[live]))):
        raise ValueError("log_b = log_rho + 2*log_w overflowed FP64")
    mlb = float(np.max(lb))
    lbb = mlb + math.log(float(np.sum(_mexp(live, lb, mlb)))) - math.log(m_n)
    if lbb - nu_f > _LOG_MAX:
        raise ValueError(f"log_b_bar - nu = {lbb - nu_f:.3g} overflows FP64 exp()")
    sb = 0.0 if (lbb - nu_f) < -745.0 else math.exp(lbb - nu_f)
    g_nu, prof = 1.0 - sb, sb + nu_f

    sq_2d = sq.reshape(m_n, -1)
    row_max = np.max(np.abs(sq_2d), axis=1)
    hs = row_max > 0.0
    if not bool(np.any(hs)):
        z_g, z_c = np.zeros(sq.shape[1:], dtype=np.float64), np.zeros(m_n, dtype=np.float64)
        return OffPolicyChi2GradResult(z_g, g_nu, prof, ew, ew2, z_c, lbb)
    l_rm = np.log(np.where(hs, row_max, 1.0))
    sq_row = np.where(hs[:, None], sq_2d / np.where(hs, row_max, 1.0)[:, None], 0.0)
    log_s2 = np.where(
        hs, 2.0 * l_rm + np.log(np.where(hs, np.sum(sq_row * sq_row, axis=1), 1.0)), -_INF
    )

    if use_loo:
        le, lg_r_full = math.log(eps_f) if eps_f > 0.0 else -_INF, np.zeros(m_n, dtype=np.float64)
        lg_r_full[live] = lg_m_lr
        with np.errstate(over="ignore", invalid="ignore"):
            la = np.where(hs, 2.0 * l_rho + log_s2, -_INF)
            lnum = np.where(hs & live, 2.0 * lg_r_full + log_s2, -_INF)
        if not bool(np.all(np.isfinite(la[hs])) and np.all(np.isfinite(lnum[hs & live]))):
            raise ValueError("LOO baseline log-weights overflowed FP64")
        lnum_l, lden_l = _loo_logsumexp(lnum), _loo_logsumexp(la, le)
        ok_c = np.isfinite(lnum_l) & np.isfinite(lden_l)
        with np.errstate(over="ignore", invalid="ignore"):
            c_diff = np.where(ok_c, lnum_l, -_INF) - np.where(ok_c, lden_l, 0.0)
            log_c_loo = np.where(ok_c, c_diff, -_INF)
        if bool(np.any(np.isnan(log_c_loo) | np.isposinf(log_c_loo))):
            raise ValueError("LOO baseline log_c_loo overflowed FP64")
        c_loo = _mexp(np.isfinite(log_c_loo), log_c_loo)
    else:
        log_c_loo, c_loo = np.full(m_n, -_INF, dtype=np.float64), np.zeros(m_n, dtype=np.float64)

    a_m = np.where(live, lw2, -_INF)
    diff_nz = a_m != log_c_loo
    hi_ab, lo_ab = np.maximum(a_m, log_c_loo), np.minimum(a_m, log_c_loo)
    both_fin = diff_nz & np.isfinite(lo_ab)
    with np.errstate(over="ignore", under="ignore"):
        d_ab = np.where(both_fin, lo_ab, -_INF) - np.where(both_fin, hi_ab, 0.0)
        neg_em1 = np.where(both_fin, -np.expm1(d_ab), 1.0)
    log_diff = np.where(diff_nz, hi_ab + np.log(neg_em1), -_INF)
    sign_diff = np.where(a_m > log_c_loo, 1.0, np.where(log_c_loo > a_m, -1.0, 0.0))

    if not bool(np.any(act_g := diff_nz & hs)):
        g_th = np.zeros(sq.shape[1:], dtype=np.float64)
    else:
        with np.errstate(over="ignore", invalid="ignore"):
            lm = np.where(act_g, (log_diff - nu_f) + l_rho - math.log(m_n) + l_rm, -_INF)
        if bool(np.any(np.isnan(lm) | np.isposinf(lm))):
            raise ValueError("offpolicy_loo_chi2_grad_np log-magnitude overflowed FP64")
        if not bool(np.any(act_g := act_g & np.isfinite(lm))):
            g_th = np.zeros(sq.shape[1:], dtype=np.float64)
        else:
            lx = float(np.max(lm[act_g]))
            rc = np.where(act_g, np.copysign(_mexp(act_g, lm, lx), -sign_diff), 0.0)
            g_th = _scale_exp(np.asarray(rc @ sq_row, dtype=np.float64).reshape(sq.shape[1:]), lx)
            if not bool(np.all(np.isfinite(g_th))):
                raise ValueError("offpolicy_loo_chi2_grad_np g_theta overflowed FP64")
    return OffPolicyChi2GradResult(g_th, g_nu, prof, ew, ew2, c_loo, lbb)


@dataclass(frozen=True, slots=True)
class AnchoredQreResult:
    """Lipschitz anchored-QRE interior league mixture update result."""

    probs: np.ndarray
    anchor: np.ndarray
    l1_shift: float
    kl_from_anchor: float
    lipschitz_bound: float
    min_floor: float
    min_prob: float


def anchored_qre_interior_league_step_np(
    prev_probs: np.ndarray,
    regret_scores: np.ndarray,
    *,
    tau: float = 1.0,
    mix_floor_gamma: float = 0.10,
) -> AnchoredQreResult:
    """Compute interior anchored-QRE league update p_i proportional to a_i * exp(r_i / tau)."""
    pr, r = _real_f64(prev_probs, "prev_probs", 1), _real_f64(regret_scores, "regret_scores", 1)
    if (k_n := int(pr.size)) < 1 or r.shape != (k_n,) or bool(np.any(pr < 0.0)):
        raise ValueError("Require matching non-empty 1D prev_probs >= 0 and regret_scores")
    if abs((s_p := float(np.sum(pr))) - 1.0) > 1.0e-9:
        raise ValueError(f"prev_probs must sum to 1, got {s_p:.12g}")
    p_prev = np.asarray(pr / s_p, dtype=np.float64)
    tau_f, gamma = (
        _chk_f(tau, "tau", 0.0, op="(]"),
        _chk_f(mix_floor_gamma, "mix_floor_gamma", 0.0, 1.0, "(]"),
    )
    mf = gamma / float(k_n)
    anc = np.asarray((a_r := (1.0 - gamma) * p_prev + mf) / float(np.sum(a_r)), dtype=np.float64)
    if not bool(np.all(anc > 0.0)):
        raise ValueError("Interior anchor underflowed to 0")
    with np.errstate(over="ignore", under="ignore"):
        rt = r / tau_f if tau_f >= 1.0 else (r - float(np.max(r))) / tau_f
        dr_t = rt - float(np.max(rt)) if tau_f >= 1.0 else rt
    if bool(np.all(np.isfinite(dr_t))) and float(np.max(np.abs(dr_t))) < 0.5:
        x = dr_t - float(np.dot(anc, dr_t))
        d = x - math.log1p(max(0.0, float(np.sum(anc * np.expm1(x)))))
        pn = anc * (1.0 + np.expm1(d))
    else:
        fin = np.isfinite(lu := np.log(anc) + dr_t)
        log_zr = (ml := float(np.max(lu[fin]))) + math.log(float(np.sum(_mexp(fin, lu - ml))))
        d, pn = dr_t - log_zr, _mexp(fin, lu - log_zr)
    probs = np.asarray(pn / float(np.sum(pn)), dtype=np.float64)
    ds = np.where((sm := np.isfinite(d) & (np.abs(d) < 0.1)), d, 0.0)
    poly = np.zeros_like(ds)
    for c in _KL_COEFFS:
        poly = poly * ds + c
    pos_p = (probs > 0.0) & np.isfinite(d)
    kl_big = np.where(pos_p, np.maximum(0.0, probs * (np.where(pos_p, d, 0.0) - 1.0) + anc), anc)
    kl = max(0.0, float(np.sum(np.where(sm, anc * (ds * ds) * poly, kl_big))))
    with np.errstate(over="ignore"):
        lip = float(np.divide(1.0, tau_f))
    l1, mp = float(np.sum(np.abs(probs - p_prev))), float(np.min(probs))
    return AnchoredQreResult(probs, anc, l1, kl, lip, mf, mp)


def solve_active_solo_mix_np(
    target_solo_share: float,
    *,
    learner_seats_sp: float = 4.0,
    learner_seats_solo: float = 1.0,
    decision_rate_ratio: float = 1.0,
) -> tuple[float, float]:
    """Invert pure 4v0 + 1v3 table mix `(p_sp, p_solo)` for exact active solo gradient mass."""
    rho = _chk_f(target_solo_share, "target_solo_share", 0.0, 1.0, "()")
    s_sp = _chk_f(learner_seats_sp, "learner_seats_sp", 0.0, op="(]")
    s_solo = _chk_f(learner_seats_solo, "learner_seats_solo", 0.0, op="(]")
    r_dec = _chk_f(decision_rate_ratio, "decision_rate_ratio", 0.0, op="(]")
    l_solo = math.log(rho) + math.log(s_sp)
    l_sp = math.log1p(-rho) + math.log(s_solo) + math.log(r_dec)
    ml = max(l_solo, l_sp)
    a_solo = math.exp(l_solo - ml) if l_solo - ml > -745.0 else 0.0
    a_sp = math.exp(l_sp - ml) if l_sp - ml > -745.0 else 0.0
    return (float(a_sp / (a_sp + a_solo)), float(a_solo / (a_sp + a_solo)))
