"""PR-MRE (arXiv:2607.09993) Water-Filling Matchmaking & Correlated 1v3 League Solver.

Pure FP64 NumPy (zero JAX/GPU/TPU) exact LP (`temperature == 0`) & log-space dual KKT
(`temperature > 0`) solver, LCB 1v3 regret ledger, and Hamilton chunk scheduler.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

F64 = np.ndarray
_EPS: float = 1.0e-12
_ZTOL: float = 1.0e-15


@dataclass(frozen=True)
class PrmreResult:
    """Verified primal/dual solution and diagnostics from `solve_prmre_waterfill`.

    For `temperature == 0.0` (exact LP), stiff `temp <= 1e-9 * r_span`, `K == 1`, or
    `shift_budget_tv == 0.0`, dual multipliers are non-unique and reported as `0.0`.
    """

    mu: F64
    prior_mu: F64
    sum_err: float
    tv_used: float
    rare_mass: float
    min_weight: float
    expected_regret: float
    uniform_regret: float
    dro_maxmin_regret: float
    regret_gain_vs_prior: float
    dual_tv: float
    dual_rare: float
    kkt_residual: float


@dataclass(frozen=True)
class RegretLedger:
    """Statistically damped 1v3 archetype regret ledger and solo-gap diagnostics."""

    regrets: F64
    raw_regrets: F64
    solo_gap: F64 | None
    worst_archetype_idx: int
    max_regret: float
    mean_regret: float
    noise_suppressed_mask: F64


@dataclass(frozen=True)
class CorrelatedLeagueSchedule:
    """Deterministic single-TPU chunk plan matching target archetype simplex `mu`."""

    num_chunks: int
    n_sp_chunks: int
    n_corr_1v3_chunks: int
    n_mixed_chunks: int
    chunk_modes: tuple[str, ...]
    chunk_archetypes: F64
    corr_archetype_counts: F64
    target_mu: F64
    empirical_mu: F64
    max_abs_err: float
    l1_err: float
    tv_err: float


def _is_bool(val: object) -> bool:
    return isinstance(val, (bool, np.bool_))


def _finite_1d(arr: F64 | Sequence[float], name: str, n: int | None = None) -> F64:
    if isinstance(arr, (list, tuple)) and any(_is_bool(x) for x in arr):
        raise ValueError(f"{name} must be real numeric (not bool)")
    raw = np.asarray(arr)
    if not (np.issubdtype(raw.dtype, np.integer) or np.issubdtype(raw.dtype, np.floating)):
        raise ValueError(f"{name} must be a real numeric array (not {raw.dtype})")
    out = np.asarray(raw, dtype=np.float64)
    if out.ndim != 1 or out.size == 0 or not bool(np.all(np.isfinite(out))):
        raise ValueError(f"{name} must be a non-empty finite 1D array, got shape {out.shape}")
    if n is not None and out.size != n:
        raise ValueError(f"{name} length {out.size} != expected {n}")
    return out.copy()


def _simplex(arr: F64 | Sequence[float], name: str, n: int | None = None) -> F64:
    out = _finite_1d(arr, name, n)
    if bool(np.any(out < -_EPS)) or abs((tot := float(np.sum(np.maximum(out, 0.0)))) - 1.0) > 1e-6:
        raise ValueError(f"{name} must be a valid probability simplex")
    return np.maximum(out, 0.0) / tot


def _scalar(val: float, name: str) -> float:
    if _is_bool(val) or not math.isfinite(fv := float(val)):
        raise ValueError(f"{name} must be a finite real scalar (not bool), got {val!r}")
    return fv


def _drain(
    caps: F64, w: F64, need: float, budget: float, cmask: F64 | None = None, gcap: float = 0.0
) -> F64:
    d = np.zeros(caps.size, dtype=np.float64)
    if budget <= _ZTOL or caps.size == 0:
        return d
    mask = np.zeros(caps.size, dtype=np.bool_) if cmask is None else cmask
    tol = 1.0e-14 * max(1.0, float(np.max(w)))
    order = np.argsort(-w, kind="mergesort")
    taken, g_taken = 0.0, 0.0
    for grp in np.split(order, np.flatnonzero(np.abs(np.diff(w[order])) > tol) + 1):
        if (rem := max(0.0, budget - taken)) <= _ZTOL:
            break
        if float(w[grp[0]]) <= tol and (rem := min(rem, max(0.0, need - taken))) <= _ZTOL:
            break
        gc, gf = grp[mask[grp]], grp[~mask[grp]]
        c_sum, a_free = float(np.sum(caps[gc])), float(np.sum(caps[gf]))
        a_cap = min(c_sum, max(0.0, gcap - g_taken)) if cmask is not None else 0.0
        if (avail := a_cap + a_free) <= _ZTOL:
            continue
        take = min(rem, avail)
        t_cap = min(a_cap, take * (a_cap / avail)) if a_cap > _ZTOL else 0.0
        if t_cap > _ZTOL:
            d[gc], g_taken = d[gc] + caps[gc] * (t_cap / c_sum), g_taken + t_cap
        if (t_free := take - t_cap) > _ZTOL:
            d[gf] += caps[gf] * (t_free / a_free)
        taken += take
    return np.minimum(d, caps)


def _solve_lp(r_in: F64, prior: F64, rmask: F64, tv_b: float, delta: float, floor: float) -> F64:
    # Affine-normalize regrets into [0, 1] for scale/offset invariance across 1e-15..1e12+.
    r_abs = float(np.max(np.abs(r_in)))
    r_work = (r_in / r_abs) if r_abs > 1.0e150 else r_in
    r_shift = r_work - float(np.min(r_work))
    r_span = float(np.max(r_shift))
    r = (r_shift / r_span) if r_span > 0.0 else np.zeros_like(r_in)

    b, base = np.maximum(prior - floor, 0.0), np.maximum(prior, floor)
    a_tot = float(np.sum(np.maximum(floor - prior, 0.0)))
    r_idx, c_idx = np.flatnonzero(rmask), np.flatnonzero(~rmask)

    def _add(idx: F64, amt: float, out: F64) -> F64:
        if amt > _ZTOL and idx.size:
            rm = float(np.max(r[idx]))
            tied = idx[r[idx] >= rm - 1.0e-14 * max(1.0, abs(rm))]
            out[tied] += amt / float(tied.size)
        return out

    def _fin(d0: F64, w: F64, cm: F64 | None = None, gc: float = 0.0) -> F64:
        u, rb = float(np.sum(d0)), np.maximum(b - d0, 0.0)
        return d0 + _drain(rb, w, max(0.0, a_tot - u), max(0.0, tv_b - u), cm, gc)

    d0, split = np.zeros(r.size, dtype=np.float64), r_idx.size > 0 and c_idx.size > 0
    s_r = float(np.sum(base[r_idx])) if split else 0.0
    d_r_min = max(0.0, s_r - delta) if split else 0.0
    rr = float(np.max(r[r_idx])) if r_idx.size else -math.inf
    rc = float(np.max(r[c_idx])) if c_idx.size else -math.inf
    if d_r_min > _ZTOL:
        d0[r_idx] = _drain(b[r_idx], np.maximum(rr - r[r_idx], 0.0), d_r_min, d_r_min)
    if not split or rc >= rr - 1.0e-14 * max(1.0, abs(rc), abs(rr)):
        act = c_idx if c_idx.size else r_idx
        d = _fin(d0, np.maximum(float(np.max(r[act])) - r, 0.0))
        return _add(act, max(0.0, float(np.sum(d)) - a_tot), base - d)

    tau, b_c_tot, cands = delta - s_r + a_tot, float(np.sum(b[c_idx])), []
    if tau >= -_EPS:
        d1 = _fin(d0, np.maximum(rr - r, 0.0), ~rmask, max(0.0, tau))
        cands.append(_add(r_idx, max(0.0, float(np.sum(d1)) - a_tot), base - d1))
    if (dc := max(0.0, tau)) <= b_c_tot + _EPS and d_r_min + dc <= tv_b + _EPS:
        d2 = d0.copy()
        if dc > _ZTOL:
            cn = min(dc, b_c_tot)
            d2[c_idx] = _drain(b[c_idx], np.maximum(rc - r[c_idx], 0.0), cn, cn)
        d2 = _fin(d2, np.where(rmask, np.maximum(rr - r, 0.0), np.maximum(rc - r, 0.0)))
        mu2 = _add(r_idx, max(0.0, delta - s_r + float(np.sum(d2[r_idx]))), base - d2)
        cands.append(_add(c_idx, max(0.0, float(np.sum(d2[c_idx])) - tau), mu2))
    return max(cands, key=lambda m: float(np.dot(m, r)))


def _u_root(
    gammas: F64, p_sub: F64, floor: float, hl: float, target: float
) -> tuple[F64, float, float]:
    n, gs = gammas.size, float(np.max(gammas))
    hi_b, lo_b = (gammas - gs) - hl, (gammas - gs) + hl
    base, drop = np.maximum(p_sub, floor), p_sub > floor
    lf = math.log(floor) if floor > 0.0 else -math.inf
    if target <= float(n) * floor + _ZTOL:
        if floor > 0.0:
            u_hi = float(np.min(np.where(drop, lf - lo_b, lf - hi_b))) - gs
            return np.full(n, floor, dtype=np.float64), -math.inf, u_hi
        return np.zeros(n, dtype=np.float64), -math.inf, -math.inf

    lp = np.where(p_sub > 0.0, np.log(np.maximum(p_sub, 1.0e-300)), -np.inf)
    lb = np.maximum(lp, lf)

    def _esum(u: float) -> float:
        up = np.where((u + hi_b) > lb, np.exp(np.minimum(u + hi_b, 50.0)), base)
        dn = np.maximum(floor, np.exp(np.minimum(u + lo_b, 0.0)))
        return float(np.sum(np.where(drop & ((u + lo_b) < lp), dn, up)))

    def _mask(
        lo_c: F64, mid_c: F64, lo_e: F64, p_lo: float, p_hi: float
    ) -> tuple[F64, float, float]:
        mu, act = np.where(lo_c, floor, p_sub), ~(lo_c | mid_c)
        if not bool(np.any(act)) or (rem := target - float(np.sum(mu[~act]))) <= _ZTOL:
            return mu, p_lo - gs, p_hi - gs
        ab = np.where(lo_e, lo_b, hi_b)[act]
        w = np.exp(ab - (bm := float(np.max(ab))))
        mu[act] = rem * (w / (ws := float(np.sum(w))))
        u_val = math.log(rem) - (bm + math.log(ws)) - gs
        return mu, u_val, u_val

    bp1 = np.where(drop & (floor > 0.0), lf - lo_b, np.nan)
    bp2 = np.where(drop, lp - lo_b, np.nan)
    bp3 = np.where(drop, lp - hi_b, np.where(floor > 0.0, lf - hi_b, np.nan))
    raw = np.concatenate((bp1, bp2, bp3))
    bps, z = np.unique(raw[np.isfinite(raw)]), np.zeros(n, dtype=np.bool_)
    if bps.size == 0:
        return _mask(z, z, z, -math.inf, math.inf)
    if target >= _esum(float(bps[-1])):
        mu_t, ul_t, uh_t = _mask(z, z, z, float(bps[-1]), math.inf)
        if bool(np.all(mu_t >= base - _ZTOL)):
            return mu_t, ul_t, uh_t
    if floor == 0.0 and target <= _esum(float(bps[0])):
        mu_b, ul_b, uh_b = _mask(z, z, drop, -math.inf, float(bps[0]))
        if bool(np.all((~drop) | (mu_b <= p_sub + _ZTOL))):
            return mu_b, ul_b, uh_b

    lo_i, hi_i = 0, bps.size - 1
    while hi_i - lo_i > 1:
        m = (lo_i + hi_i) // 2
        lo_i, hi_i = (m, hi_i) if _esum(float(bps[m])) < target else (lo_i, m)
    if abs(_esum(float(bps[hi_i])) - target) <= _ZTOL:
        j = hi_i
        while j + 1 < bps.size and abs(_esum(float(bps[j + 1])) - target) <= _ZTOL:
            j += 1
        if j > hi_i:
            lo_i, hi_i = hi_i, j

    def _solve_idx(li: int, hi: int) -> tuple[F64, float, float, int]:
        b_lo, b_hi = float(bps[li]), float(bps[hi])
        um = 0.5 * (b_lo + b_hi)
        lo_c = (drop & (floor > 0.0) & (um < bp1)) | ((~drop) & (floor > 0.0) & (um <= bp3))
        lo_e = drop & (~lo_c) & (um < bp2)
        mid_c = drop & (~lo_c) & (~lo_e) & (um <= bp3)
        hi_e = ~(lo_c | mid_c | lo_e)
        act = lo_e | hi_e
        mu, u_lo, u_hi = _mask(lo_c, mid_c, lo_e, b_lo, b_hi)
        if not bool(np.any(act)):
            diff = float(np.sum(mu)) - target
            return mu, u_lo, u_hi, (-1 if diff > _ZTOL else (1 if diff < -_ZTOL else 0))
        if float(np.sum(mu[~act])) > target + _ZTOL:
            return mu, u_lo, u_hi, -1
        if bool(np.any(hi_e & (mu < base - _ZTOL))) or bool(np.any(lo_e & (mu < floor - _ZTOL))):
            return mu, u_lo, u_hi, -1
        if bool(np.any(lo_e & (mu > p_sub + _ZTOL))):
            return mu, u_lo, u_hi, 1
        return mu, u_lo, u_hi, 0

    for _ in range(8):
        mu, u_lo, u_hi, step = _solve_idx(lo_i, hi_i)
        if step == 0:
            return mu, u_lo, u_hi
        if step < 0:
            if lo_i == 0:
                return (
                    _mask(z, z, drop, -math.inf, float(bps[0]))
                    if floor == 0.0
                    else (mu, u_lo, u_hi)
                )
            lo_i, hi_i = lo_i - 1, lo_i
        else:
            if hi_i == bps.size - 1:
                return _mask(z, z, z, float(bps[-1]), math.inf)
            lo_i, hi_i = hi_i, hi_i + 1
    return mu, u_lo, u_hi


def _kkt_stat_viol(
    mu: F64, prior: F64, r: F64, rmask: F64, floor: float, temp: float, lam: float, alpha: float
) -> float:
    pos = mu > 0.0
    if not bool(np.any(pos)):
        return 0.0
    m, p = mu[pos], prior[pos]
    s = (r[pos] - float(np.max(r))) - np.where(rmask[pos], alpha, 0.0) - temp * np.log(m)
    hl = 0.5 * lam
    at_f = m <= floor + _EPS
    mc = np.where(at_f, floor, m)
    low = np.where(mc < p - _EPS, s + hl, s - hl)
    high = np.where(at_f, np.inf, np.where(mc > p + _EPS, s - hl, s + hl))
    return max(0.0, float(np.max(low)) - float(np.min(high)))


def _solve_smooth(
    r: F64, prior: F64, rmask: F64, tv_b: float, delta: float, floor: float, temp: float
) -> tuple[F64, float, float]:
    gammas = (r - float(np.max(r))) / temp
    r_idx, c_idx = np.flatnonzero(rmask), np.flatnonzero(~rmask)
    split = r_idx.size > 0 and c_idx.size > 0

    def _at(lam: float) -> tuple[F64, float, float]:
        hl, alpha = 0.5 * lam / temp, 0.0
        mu, _, _ = _u_root(gammas, prior, floor, hl, 1.0)
        if split and float(np.sum(mu[r_idx])) > delta + _ZTOL:
            mu_r, _, u_r_hi = _u_root(gammas[r_idx], prior[r_idx], floor, hl, delta)
            mu_c, u_c_lo, _ = _u_root(gammas[c_idx], prior[c_idx], floor, hl, 1.0 - delta)
            mu = np.empty_like(prior)
            mu[r_idx], mu[c_idx] = mu_r, mu_c
            if math.isfinite(u_r_hi) and math.isfinite(u_c_lo):
                alpha = temp * max(0.0, u_c_lo - u_r_hi)
        return mu, alpha, 0.5 * float(np.sum(np.abs(mu - prior)))

    if (r0 := _at(0.0))[2] <= tv_b + _ZTOL:
        return r0[0], 0.0, r0[1]
    min_p = max(float(np.min(prior[prior > 0.0], initial=1.0)), 1.0e-15)
    r_span = float(np.max(r) - np.min(r))
    cap = 2.0 * r_span + temp * (100.0 + 2.0 * math.log(max(float(r.size), 1.0 / min_p)))
    lo, hi = 0.0, min(cap, max(1.0, 2.0 * r_span + 4.0 * temp))
    while (hi_r := _at(hi))[2] > tv_b + _ZTOL and hi < cap:
        lo, hi = hi, min(cap, hi * 2.0)
    mu_h, a_h, _ = hi_r
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if mid in (lo, hi):
            break
        mu_m, a_m, tv_m = _at(mid)
        if tv_m > tv_b + _ZTOL:
            lo = mid
        else:
            hi, mu_h, a_h = mid, mu_m, a_m
    return mu_h, hi, a_h


def solve_prmre_waterfill(
    regrets: F64,
    prior_mu: F64 | None = None,
    *,
    shift_budget_tv: float = 0.35,
    rare_cap_delta: float = 0.15,
    rare_mask: F64 | None = None,
    min_floor: float = 0.0,
    temperature: float = 0.0,
) -> PrmreResult:
    """Solve PR-MRE water-filling opponent distribution over the shift-and-rare-capped simplex.

    Note: `dual_tv` and `dual_rare` are exact KKT multipliers in smooth mode (`temperature > 0`
    and `shift_budget_tv > 0`); for exact LP (`temperature == 0`), stiff `temp <= 1e-9 * r_span`,
    `K == 1`, or `shift_budget_tv == 0.0`, they default to `0.0`.
    """
    r = _finite_1d(regrets, "regrets")
    k, tv_b = r.size, _scalar(shift_budget_tv, "shift_budget_tv")
    delta, floor = _scalar(rare_cap_delta, "rare_cap_delta"), _scalar(min_floor, "min_floor")
    temp = _scalar(temperature, "temperature")
    if tv_b < 0.0 or floor < 0.0 or temp < 0.0 or not (0.0 <= delta <= 1.0):
        raise ValueError("shift_budget_tv, min_floor, temperature must be >= 0 and delta in [0, 1]")
    if floor * float(k) > 1.0 + _EPS:
        raise ValueError(f"min_floor * K ({floor * float(k):.6g}) exceeds 1.0")
    floor = min(floor, 1.0 / float(k))

    prior = np.full(k, 1.0 / k) if prior_mu is None else _simplex(prior_mu, "prior_mu", k)
    rmask = np.zeros(k, dtype=np.bool_) if rare_mask is None else np.asarray(rare_mask).copy()
    if rmask.ndim != 1 or rmask.size != k or rmask.dtype != np.bool_:
        raise ValueError(f"rare_mask must be a 1D bool array of length {k}")
    n_rare = int(np.sum(rmask))
    if (n_rare == k and delta < 1.0 - _EPS) or float(n_rare) * floor > delta + _EPS:
        raise ValueError(f"infeasible rare cap delta={delta} for n_rare={n_rare}, floor={floor}")
    a_tot = float(np.sum(np.maximum(floor - prior, 0.0)))
    s_r = float(np.sum(np.maximum(prior[rmask], floor))) if n_rare else 0.0
    if (tv_min := max(a_tot, max(0.0, s_r - delta))) > tv_b + _EPS:
        raise ValueError(f"infeasible: min TV {tv_min:.6g} > shift_budget_tv={tv_b:.6g}")

    r_span = float(np.max(r) - np.min(r))
    d_tv, d_rare, solved_smooth = 0.0, 0.0, False
    if k == 1 or tv_b <= _ZTOL:
        mu = np.array([1.0], dtype=np.float64) if k == 1 else prior.copy()
    elif temp == 0.0 or (r_span > 0.0 and temp <= 1.0e-9 * r_span):
        mu = _solve_lp(r, prior, rmask, tv_b, delta, floor)
    else:
        mu, d_tv, d_rare = _solve_smooth(r, prior, rmask, tv_b, delta, floor, temp)
        solved_smooth = True

    sum_err, tv_used = abs(float(np.sum(mu)) - 1.0), 0.5 * float(np.sum(np.abs(mu - prior)))
    rare_m = float(np.sum(mu[rmask])) if n_rare else 0.0
    min_w, exp_r, prior_r = float(np.min(mu)), float(np.dot(mu, r)), float(np.dot(prior, r))
    p_viol = max(sum_err, floor - min_w, tv_used - tv_b, (rare_m - delta) if n_rare else 0.0)
    scale = max(1.0, d_tv, d_rare, r_span, temp)
    cs_tv = d_tv * max(0.0, tv_b - tv_used) / scale
    cs_rare = (d_rare * max(0.0, delta - rare_m) / scale) if n_rare else 0.0
    stat_res = (
        _kkt_stat_viol(mu, prior, r, rmask, floor, temp, d_tv, d_rare) / scale
        if solved_smooth
        else 0.0
    )
    return PrmreResult(
        mu=mu,
        prior_mu=prior,
        sum_err=sum_err,
        tv_used=tv_used,
        rare_mass=rare_m,
        min_weight=min_w,
        expected_regret=exp_r,
        uniform_regret=float(np.mean(r)),
        dro_maxmin_regret=float(np.max(r)),
        regret_gain_vs_prior=exp_r - prior_r,
        dual_tv=d_tv,
        dual_rare=d_rare,
        kkt_residual=max(p_viol, cs_tv, cs_rare, stat_res),
    )


def compute_1v3_regret_ledger(
    u_1v3: F64,
    se_1v3: F64,
    *,
    u_3v1: F64 | None = None,
    v_ref: F64 | Sequence[float] | float = 0.0,
    lcb_z: float = 0.5,
) -> RegretLedger:
    """Compute conservative LCB-damped 1v3 regrets and optional 3v1-vs-1v3 solo gaps."""
    u1, se1 = _finite_1d(u_1v3, "u_1v3"), _finite_1d(se_1v3, "se_1v3")
    if se1.size != u1.size or bool(np.any(se1 < 0.0)) or (z := _scalar(lcb_z, "lcb_z")) < 0.0:
        raise ValueError("se_1v3 must match u_1v3 and be >= 0; lcb_z must be >= 0")
    if _is_bool(v_ref) or (isinstance(v_ref, (list, tuple)) and any(_is_bool(x) for x in v_ref)):
        raise ValueError("v_ref must be real numeric (not bool)")
    vr = np.asarray(v_ref)
    if not (np.issubdtype(vr.dtype, np.integer) or np.issubdtype(vr.dtype, np.floating)):
        raise ValueError(f"v_ref must be real numeric (not {vr.dtype})")
    vref = (
        np.full(u1.size, _scalar(float(vr.item()), "v_ref"), dtype=np.float64)
        if vr.ndim == 0
        else _finite_1d(vr, "v_ref", u1.size)
    )
    gap = (_finite_1d(u_3v1, "u_3v1", u1.size) - u1) if u_3v1 is not None else None
    raw_r, regs = np.maximum(0.0, vref - u1), np.maximum(0.0, (vref - u1) - z * se1)
    return RegretLedger(
        regrets=regs,
        raw_regrets=raw_r,
        solo_gap=gap,
        worst_archetype_idx=int(np.argmax(regs)),
        max_regret=float(np.max(regs)),
        mean_regret=float(np.mean(regs)),
        noise_suppressed_mask=(raw_r > 0.0) & (regs == 0.0),
    )


def _hamilton(probs: F64, total: int) -> F64:
    if total == 0:
        return np.zeros(probs.size, dtype=np.int64)
    q = probs * float(total)
    fl = np.floor(q).astype(np.int64)
    rem = total - int(np.sum(fl))
    if rem > 0:
        order = np.lexsort((np.arange(probs.size), -probs, -np.round(q - fl, 12)))
        fl[order[:rem]] += 1
    elif rem < 0:
        order = np.lexsort((-np.arange(probs.size), probs, np.round(q - fl, 12)))
        fl[order[:-rem]] -= 1
    return fl


def _interleave(counts: F64) -> list[int]:
    total, em, seq = int(np.sum(counts)), np.zeros(counts.size, dtype=np.int64), []
    for t in range(total):
        ph = (float(t) + 0.5) / float(total)
        cands = (i for i in range(counts.size) if int(em[i]) < int(counts[i]))
        best = max(cands, key=lambda i: (ph * float(counts[i]) - float(em[i]), int(counts[i]), -i))
        em[best] += 1
        seq.append(best)
    return seq


def plan_correlated_1v3_schedule(
    mu: F64,
    *,
    sp_frac: float = 0.50,
    corr_1v3_frac: float = 0.35,
    mixed_frac: float = 0.15,
    num_chunks: int | np.integer = 16,
) -> CorrelatedLeagueSchedule:
    """Plan deterministic single-TPU rollout chunks with Hamilton-apportioned 1v3 archetypes."""
    target_mu = _simplex(mu, "mu")
    if _is_bool(num_chunks) or not isinstance(num_chunks, (int, np.integer)):
        raise ValueError(f"num_chunks must be an integer >= 1, got {num_chunks!r}")
    n_chunks = int(num_chunks)
    if n_chunks < 1:
        raise ValueError(f"num_chunks must be an integer >= 1, got {num_chunks!r}")
    f_sp, f_c = _scalar(sp_frac, "sp_frac"), _scalar(corr_1v3_frac, "corr_1v3_frac")
    f_m = _scalar(mixed_frac, "mixed_frac")
    if min(f_sp, f_c, f_m) < 0.0 or max(f_sp, f_c, f_m) > 1.0 or abs(f_sp + f_c + f_m - 1.0) > 1e-9:
        raise ValueError(f"mode fractions must be in [0, 1] and sum to 1.0, got {(f_sp, f_c, f_m)}")

    mode_p = np.array([f_sp, f_c, f_m], dtype=np.float64)
    mode_p /= float(np.sum(mode_p))
    m_cnt = _hamilton(mode_p, n_chunks)
    n_sp, n_corr, n_mix = int(m_cnt[0]), int(m_cnt[1]), int(m_cnt[2])
    corr_cnt = _hamilton(target_mu, n_corr)
    m_seq, a_seq = _interleave(m_cnt), _interleave(corr_cnt)
    chunk_arch = np.full(n_chunks, -1, dtype=np.int64)
    chunk_arch[np.asarray(m_seq) == 1] = np.asarray(a_seq, dtype=np.int64)
    emp_mu = corr_cnt.astype(np.float64) / float(n_corr) if n_corr else np.zeros_like(target_mu)
    diff = np.abs(emp_mu - target_mu)
    l1_err = float(np.sum(diff))
    return CorrelatedLeagueSchedule(
        num_chunks=n_chunks,
        n_sp_chunks=n_sp,
        n_corr_1v3_chunks=n_corr,
        n_mixed_chunks=n_mix,
        chunk_modes=tuple(("sp", "corr_1v3", "mixed")[m] for m in m_seq),
        chunk_archetypes=chunk_arch,
        corr_archetype_counts=corr_cnt,
        target_mu=target_mu,
        empirical_mu=emp_mu,
        max_abs_err=float(np.max(diff)),
        l1_err=l1_err,
        tv_err=0.5 * l1_err,
    )
