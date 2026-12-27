"""Wave-127C zero-param search upgrades in pure FP64 NumPy (zero JAX/Torch/SciPy).

Implements opponent-leakage-penalized stochastic piKL (`arXiv:2611.25981`, `2506.09655`),
online 3-D Bernoulli-logit Laplace style filter (`SafeLaplace3DFilter`), and pathwise
hanchan KL safety ledger (`SafeAdaptKlLedger`, `safe_adapt_kl_ledger_step_np`, `2610.20473`).
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass

import numpy as np

NUM_OPPONENT_SEATS, NUM_STYLE_CHANNELS = 3, 3
STYLE_CHANNEL_NAMES: tuple[str, str, str] = ("threat_push", "call", "riichi_aggro")

_REAL_T = (int, float, np.integer, np.floating)
_INF, _F64_MAX = math.inf, sys.float_info.max
_EPS_F64, _PI_OVER_8, _SQRT2 = float(np.finfo(np.float64).eps), math.pi / 8.0, math.sqrt(2.0)
_EXPM1_C: tuple[float, ...] = tuple(1.0 / math.factorial(k) for k in range(12, 1, -1))
_KL_C: tuple[float, ...] = tuple(float(k - 1) / math.factorial(k) for k in range(13, 1, -1))


def _has_bool(obj: object) -> bool:
    if isinstance(obj, (bool, np.bool_)):
        return True
    if isinstance(obj, np.ndarray):
        return obj.dtype == np.bool_ or (
            obj.dtype == object and any(_has_bool(x) for x in obj.flat)
        )
    return isinstance(obj, (list, tuple)) and any(_has_bool(x) for x in obj)


def _chk_int(val: object, name: str, lo: int, hi: int | None = None) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(val).__name__}")
    if (out := int(val)) < lo or (hi is not None and out > hi):
        raise ValueError(f"{name} out of bounds: {out}")
    return out


def _chk_binary(val: object, name: str) -> float:
    if isinstance(val, (bool, np.bool_)):
        return float(bool(val))
    if isinstance(val, (int, np.integer)):
        if (iv := int(val)) not in (0, 1):
            raise ValueError(f"{name} must be 0 or 1, got {iv}")
        return float(iv)
    raise TypeError(f"{name} must be binary bool/int, got {type(val).__name__}")


def _chk_f(val: object, name: str, lo: float = -_INF, hi: float = _INF, op: str = "[]") -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, _REAL_T):
        raise TypeError(f"{name} must be a real number, got {type(val).__name__}")
    try:
        x = float(val)
    except OverflowError as exc:
        raise ValueError(f"{name} overflows FP64: {val!r}") from exc
    lo_b = (x <= lo) if op[0] == "(" else (x < lo)
    if (not math.isfinite(x)) or lo_b or ((x >= hi) if op[1] == ")" else (x > hi)):
        raise ValueError(f"{name} out of range or non-finite, got {val!r}")
    return x


def _real_f64(arr: object, name: str, nd: int) -> np.ndarray:
    if _has_bool(arr):
        raise TypeError(f"{name} must not contain bool values")
    raw = np.asarray(arr)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.number) or np.iscomplexobj(raw):
        raise TypeError(f"{name} must have real numeric dtype, got {raw.dtype}")
    out = raw.astype(np.float64, copy=False)
    if out.ndim != nd or not bool(np.all(np.isfinite(out))):
        raise ValueError(f"{name} must be finite {nd}D array, got shape {out.shape}")
    return out


def _validate_prob(pi_prior: object, name: str = "pi_prior") -> np.ndarray:
    p = _real_f64(pi_prior, name, 1)
    tot = float(np.sum(p)) if p.size > 0 else 0.0
    if p.size < 1 or bool(np.any(p < 0.0)) or abs(tot - 1.0) > 1.0e-6:
        raise ValueError(f"{name} must be non-empty >= 0 summing to 1, got sum={tot:.12g}")
    out = np.asarray(p / tot, dtype=np.float64)
    if not bool(np.any(out > 0.0)):
        raise ValueError(f"{name} has empty positive support")
    return out


def _pinsker_bound(u_span: float, kl: float) -> float:
    with np.errstate(over="ignore"):
        val = float(np.multiply(u_span, _SQRT2 * math.sqrt(kl)))
    if not math.isfinite(val):
        raise ValueError(f"Pinsker bound overflowed FP64 for u_span={u_span}, kl={kl}")
    return val


def _neumaier_add(s: float, c: float, x: float) -> tuple[float, float]:
    t = s + x
    return t, c + (((s - t) + x) if abs(s) >= abs(x) else ((x - t) + s))


def _bregman_kl(p_s: np.ndarray, pi_s: np.ndarray, d_s: np.ndarray) -> float:
    """Exact non-negative Bregman KL sum_i p_i * (exp(d_i)*(d_i - 1) + 1) down to 1e-150."""
    fin = np.isfinite(d_s)
    sm, pos = fin & (np.abs(d_s) < 0.25), fin & (pi_s > 0.0)
    ds, acc = np.where(sm, d_s, 0.0), np.zeros_like(d_s)
    for c in _KL_C:
        acc = acc * ds + c
    big = np.where(pos, np.maximum(0.0, pi_s * (np.where(pos, d_s, 0.0) - 1.0) + p_s), p_s)
    return max(0.0, float(np.sum(np.where(sm, p_s * (ds * ds) * acc, big))))


def _eval_tilt(p_s: np.ndarray, v_s: np.ndarray, alpha: float) -> tuple[np.ndarray, float]:
    if alpha <= 0.0 or (v_span := -float(np.min(v_s))) == 0.0:
        return p_s.copy(), 0.0
    if math.isfinite(alpha) and alpha * v_span < 0.5:
        vc = v_s - float(np.dot(p_s, v_s))
        x = alpha * (vc - float(np.dot(p_s, vc)))
        sm = np.abs(x) < 0.25
        xs, acc = np.where(sm, x, 0.0), np.zeros_like(x)
        for c in _EXPM1_C:
            acc = acc * xs + c
        with np.errstate(over="ignore", under="ignore"):
            xb = np.where(sm, 0.0, x)
            hx = np.where(sm, (xs * xs) * acc, np.maximum(0.0, np.expm1(xb) - xb))
        d = x - math.log1p(float(np.sum(p_s * hx)) + float(np.dot(p_s, x)))
        pr = p_s * (1.0 + np.expm1(d))
        pi_s = np.asarray(pr / float(np.sum(pr)), dtype=np.float64)
        return pi_s, _bregman_kl(p_s, pi_s, d)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        sc = np.where(v_s == 0.0, 0.0, -_INF) if math.isinf(alpha) else alpha * v_s
        lu = np.log(p_s) + sc
        lu_m = float(np.max(lu))
        act = (lu_s := lu - lu_m) > -745.0
        e_lu = np.where(act, np.exp(np.where(act, lu_s, 0.0)), 0.0)
    se = float(np.sum(e_lu))
    pi_s = np.asarray(e_lu / se, dtype=np.float64)
    d = np.where(np.isfinite(sc), sc - (lu_m + math.log(se)), -_INF)
    return pi_s, _bregman_kl(p_s, pi_s, d)


def _solve_kl_tilt(
    p0: np.ndarray, tilt_raw: np.ndarray, temp: float, kl_cap: float | None
) -> tuple[np.ndarray, float, float]:
    """Compute pi(beta) proportional to p0 * exp(beta * tilt_raw / temp) under optional KL cap."""
    if kl_cap is not None and kl_cap <= 0.0:
        return p0.copy(), 0.0, 0.0
    supp = p0 > 0.0
    if int(np.count_nonzero(supp)) <= 1:
        return p0.copy(), 0.0, 1.0
    p_s, u_s = p0[supp], tilt_raw[supp]
    u_max, u_min = float(np.max(u_s)), float(np.min(u_s))
    if u_max == u_min:
        return p0.copy(), 0.0, 1.0
    with np.errstate(over="ignore", under="ignore"):
        sp_ok = math.isfinite(span := float(u_max - u_min)) and span > 0.0
        r_span = span if sp_ok else float(np.max(np.abs(u_s)))
        vs = (u_s - u_max) / r_span if sp_ok else (u_s / r_span)
        v_s = np.asarray(np.minimum(0.0, vs - float(np.max(vs))), dtype=np.float64)
        a_max = float(np.divide(r_span, temp))
    if a_max == 0.0:
        return p0.copy(), 0.0, 0.0
    pi_opt, kl_opt = _eval_tilt(p_s, v_s, a_max)
    lo = a_max
    if kl_cap is not None and kl_opt > kl_cap:
        # Strict invariant: kl(lo) <= kl_cap < kl(hi) starting from (0.0, a_max).
        lo, hi, a_fin = 0.0, a_max, min(a_max, _F64_MAX)
        vc = v_s - float(np.dot(p_s, v_s))
        vv = max(0.0, float(np.dot(p_s, vc * vc)))
        with np.errstate(over="ignore", under="ignore", divide="ignore"):
            raw = float(np.divide(_SQRT2 * math.sqrt(kl_cap), math.sqrt(vv))) if vv > 0.0 else 1.0
        a0 = min(a_fin, raw) if (math.isfinite(raw) and raw > 0.0) else min(a_fin, 1.0)
        step = 2.0
        if _eval_tilt(p_s, v_s, a0)[1] <= kl_cap:
            lo = a0
            for _ in range(16):
                with np.errstate(over="ignore"):
                    cand = float(np.multiply(lo, step))
                if lo >= a_fin or not math.isfinite(cand) or cand >= hi:
                    if math.isinf(hi) and _eval_tilt(p_s, v_s, a_fin)[1] > kl_cap:
                        hi = a_fin
                    break
                if _eval_tilt(p_s, v_s, cand)[1] <= kl_cap:
                    lo, step = cand, min(step * step, 1.0e154)
                else:
                    hi = cand
                    break
        else:
            hi = a0
            for _ in range(16):
                with np.errstate(under="ignore"):
                    cand = float(np.divide(hi, step))
                if cand <= 0.0:
                    break
                if _eval_tilt(p_s, v_s, cand)[1] <= kl_cap:
                    lo = cand
                    break
                hi, step = cand, min(step * step, 1.0e154)
        for _ in range(96):
            if lo >= hi or (math.isinf(hi) and lo >= a_fin):
                break
            hi_f = a_fin if math.isinf(hi) else hi
            use_geo = lo > 0.0 and (math.isinf(hi) or (hi_f * 0.25) > lo)
            mid = (
                a_fin
                if (math.isinf(hi) and lo <= 0.0)
                else (math.sqrt(lo) * math.sqrt(hi_f) if use_geo else (0.5 * lo + 0.5 * hi_f))
            )
            if not math.isfinite(mid) or mid <= lo or mid >= hi:
                break
            lo, hi = (mid, hi) if _eval_tilt(p_s, v_s, mid)[1] <= kl_cap else (lo, mid)
        pi_opt, kl_opt = _eval_tilt(p_s, v_s, lo)
    out = np.zeros_like(p0)
    out[supp] = pi_opt
    if lo in (0.0, a_max):
        return out, kl_opt, (1.0 if lo == a_max else 0.0)
    if math.isfinite(a_max):
        return out, kl_opt, min(1.0, max(0.0, lo / a_max))
    lb = math.log(lo) + math.log(temp) - math.log(r_span)
    return out, kl_opt, 0.0 if lb < -745.0 else min(1.0, math.exp(lb))


def _sigmoid_var(x: float) -> tuple[float, float]:
    e = math.exp(-abs(x)) if abs(x) < 745.0 else 0.0
    inv = 1.0 / (1.0 + e)
    return (inv if x >= 0.0 else e * inv), e * inv * inv


@dataclass(frozen=True, slots=True)
class MpPiklResult:
    """Output bundle from multiplayer opponent-leakage-penalized stochastic piKL selection."""

    pi_out: np.ndarray
    q_tilde: np.ndarray
    leakage: np.ndarray
    kl_div: float
    eff_beta: float
    chosen_idx: int
    expected_hero_gain: float
    override_active: bool


def select_mp_leakage_pikl_action_np(
    pi_prior: np.ndarray,
    q_hero: np.ndarray,
    q_opps: np.ndarray | None = None,
    incumbent_idx: int | None = None,
    leakage_eta: float = 0.25,
    pikl_lam: float = 0.05,
    margin_gate: float = 0.0,
    kl_budget_step: float | None = None,
    seed: int | None = None,
) -> MpPiklResult:
    """Select an action via opponent-leakage-penalized stochastic piKL (arXiv:2611.25981)."""
    p0 = _validate_prob(pi_prior, "pi_prior")
    m, qh = int(p0.size), _real_f64(q_hero, "q_hero", 1)
    if qh.shape != (m,):
        raise ValueError(f"q_hero shape {qh.shape} != ({m},)")
    inc = int(np.argmax(p0)) if incumbent_idx is None else _chk_int(incumbent_idx, "inc", 0, m - 1)
    if float(p0[inc]) <= 0.0:
        raise ValueError(f"incumbent_idx={inc} points to zero-prior action")
    eta, lam = _chk_f(leakage_eta, "leakage_eta", 0.0), _chk_f(pikl_lam, "pikl_lam", 0.0, op="(]")
    gate = _chk_f(margin_gate, "margin_gate", 0.0)
    kl_cap = None if kl_budget_step is None else _chk_f(kl_budget_step, "kl_budget_step", 0.0)
    seed_i = None if seed is None else _chk_int(seed, "seed", 0)
    leak = np.zeros(m, dtype=np.float64)
    if q_opps is not None:
        qo = _real_f64(q_opps, "q_opps", 2)
        if qo.shape != (NUM_OPPONENT_SEATS, m):
            raise ValueError(f"q_opps shape {qo.shape} != ({NUM_OPPONENT_SEATS}, {m})")
        with np.errstate(over="ignore", under="ignore"):
            leak = np.asarray(np.max(np.maximum(0.0, qo - qo[:, inc : inc + 1]), axis=0))
        if not bool(np.all(np.isfinite(leak))):
            raise ValueError("leakage overflowed FP64")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        q_t = np.asarray(qh - (np.where(leak > 0.0, eta * leak, 0.0) if eta > 0.0 else 0.0))
    if not bool(np.all(np.isfinite(q_t))):
        raise ValueError("q_tilde overflowed FP64 under leakage penalty")
    supp = p0 > 0.0
    with np.errstate(over="ignore", under="ignore"):
        max_adv = float(np.max(q_t[supp] - q_t[inc]))
    if max_adv <= gate or (kl_cap is not None and kl_cap == 0.0):
        pi, kl, beta, ov = p0.copy(), 0.0, 0.0, False
    else:
        pi, kl, beta = _solve_kl_tilt(p0, q_t, lam, kl_cap)
        ov = (kl > 0.0) or bool(np.any(pi != p0))
        beta = beta if ov else 0.0
    chosen = int(np.argmax(pi))
    if seed_i is not None:
        last, cdf = int(np.flatnonzero(pi > 0.0)[-1]), np.cumsum(pi)
        cdf[last:] = 1.0
        u_r = float(np.random.default_rng(seed_i).random())
        chosen = min(int(np.searchsorted(cdf, u_r, side="right")), last)
    dp, vs, gain = pi[supp] - p0[supp], qh[supp], 0.0
    if bool(np.any(dp != 0.0)):
        with np.errstate(over="ignore", under="ignore"):
            v_sp = float(np.max(vs) - np.min(vs))
        sc = 1.0 if math.isfinite(v_sp) else float(np.max(np.abs(vs)))
        gain = float(np.dot(dp, (vs - float(vs[0])) if math.isfinite(v_sp) else (vs / sc))) * sc
    return MpPiklResult(pi, q_t, leak, kl, beta, chosen, gain, ov)


@dataclass(frozen=True, slots=True)
class LaplaceUpdateResult:
    """Single-observation update snapshot from `SafeLaplace3DFilter`."""

    seat: int
    channel: int
    mu: float
    prec: float
    std: float
    shrunk_theta: float
    n_obs: int
    skipped: bool


@dataclass(frozen=True, slots=True)
class AllSeatsStyleSummary:
    """Posterior summary across all 3 opponent seats and 3 style channels."""

    channels: tuple[str, str, str]
    mu: np.ndarray
    prec: np.ndarray
    std: np.ndarray
    shrunk_theta: np.ndarray
    shrink_factor: np.ndarray
    n_obs: np.ndarray


class SafeLaplace3DFilter:
    """Zero-shot online 3-D Bernoulli-logit Laplace opponent-style filter with MacKay shrinkage."""

    def __init__(self, prior_std: float = 0.75, *, damping: float = 0.5) -> None:
        self.prior_std: float = _chk_f(prior_std, "prior_std", 0.0, op="(]")
        self.damping: float = _chk_f(damping, "damping", 0.0, 1.0, "(]")
        with np.errstate(over="ignore", under="ignore", divide="ignore"):
            pr0 = float(np.divide(1.0, self.prior_std * self.prior_std))
            inv_pr0 = float(np.divide(1.0, pr0)) if pr0 > 0.0 else _INF
        ok = math.isfinite(pr0) and pr0 > 0.0 and math.isfinite(inv_pr0)
        if not (ok and math.isfinite(_PI_OVER_8 * inv_pr0)):
            raise ValueError(f"prior_std={prior_std!r} produces non-finite precision/variance")
        self._pr0: float = pr0
        sh = (NUM_OPPONENT_SEATS, NUM_STYLE_CHANNELS)
        self._mu, self._prec = np.zeros(sh, dtype=np.float64), np.full(sh, pr0, dtype=np.float64)
        self._n_obs = np.zeros(sh, dtype=np.int64)

    @property
    def mu(self) -> np.ndarray:
        return self._mu.copy()

    @property
    def prec(self) -> np.ndarray:
        return self._prec.copy()

    @property
    def n_obs(self) -> np.ndarray:
        return self._n_obs.copy()

    def reset(self) -> None:
        self._mu.fill(0.0)
        self._prec.fill(self._pr0)
        self._n_obs.fill(0)

    def get_shrunk_theta(self, seat: int, channel: int) -> float:
        s, c = _chk_int(seat, "seat", 0, 2), _chk_int(channel, "channel", 0, 2)
        return float(self._mu[s, c]) / math.sqrt(1.0 + _PI_OVER_8 / float(self._prec[s, c]))

    def update_observation(
        self, seat: int, channel: int, p_base: float, acted: bool | int
    ) -> LaplaceUpdateResult:
        """Update `(seat, channel)` via exact safeguarded damped online Newton/Laplace."""
        s, c = _chk_int(seat, "seat", 0, 2), _chk_int(channel, "channel", 0, 2)
        p0, y = _chk_f(p_base, "p_base", 0.0, 1.0), _chk_binary(acted, "acted")
        mu, pr, n = float(self._mu[s, c]), float(self._prec[s, c]), int(self._n_obs[s, c])
        skip = p0 in (0.0, 1.0)
        if not skip:
            lm = (math.log(p0) - math.log1p(-p0)) + mu
            p_i = _sigmoid_var(lm)[0]
            with np.errstate(over="ignore", under="ignore", divide="ignore"):
                if y == 1.0:
                    r_hi, c_hi = float(np.divide(1.0 - p_i, pr)), max(0.0, 750.0 - lm)
                    lo, hi = 0.0, (min(r_hi, c_hi) if math.isfinite(r_hi) else c_hi)
                else:
                    r_lo, c_lo = -float(np.divide(p_i, pr)), min(0.0, -750.0 - lm)
                    lo, hi = (max(r_lo, c_lo) if math.isfinite(r_lo) else c_lo), 0.0
            d, prev_w, stall, pr_s = 0.0, hi - lo, 0, min(pr, 1.0)
            for _ in range(96):
                pk, hk = _sigmoid_var(lm + d)
                fv = pr * d - (y - pk)
                tol = 1.0e-14 * min(1.0, pr_s * max(1.0, abs(d)))
                if abs(fv) <= tol or hi - lo <= 2.0 * _EPS_F64 * max(abs(lo), abs(hi)):
                    break
                lo, hi = (d, hi) if fv < 0.0 else (lo, d)
                w = hi - lo
                prev_w, stall = (w, 0) if w <= 0.5 * prev_w else (prev_w, stall + 1)
                cand = d - fv / (pr + hk)
                if stall < 2 and lo <= cand <= hi and cand != d:
                    d = cand
                else:
                    d, prev_w, stall = 0.5 * lo + 0.5 * hi, w, 0
                    if d in (lo, hi):
                        break
            mu += self.damping * d
            pr += self.damping * _sigmoid_var(lm + d)[1]
            n += 1
            self._mu[s, c], self._prec[s, c], self._n_obs[s, c] = mu, pr, n
        vn = 1.0 / pr
        sh = mu / math.sqrt(1.0 + _PI_OVER_8 * vn)
        return LaplaceUpdateResult(s, c, mu, pr, math.sqrt(vn), sh, n, skip)

    def predict_tilted_prob(self, seat: int, channel: int, p_base: float) -> float:
        s, c = _chk_int(seat, "seat", 0, 2), _chk_int(channel, "channel", 0, 2)
        p0 = _chk_f(p_base, "p_base", 0.0, 1.0)
        if p0 in (0.0, 1.0):
            return p0
        return _sigmoid_var((math.log(p0) - math.log1p(-p0)) + self.get_shrunk_theta(s, c))[0]

    def predict_all_seats_summary(self) -> AllSeatsStyleSummary:
        mu, pr, n = self._mu.copy(), self._prec.copy(), self._n_obs.copy()
        sh = 1.0 / np.sqrt(1.0 + _PI_OVER_8 / pr)
        return AllSeatsStyleSummary(STYLE_CHANNEL_NAMES, mu, pr, np.sqrt(1.0 / pr), mu * sh, sh, n)


@dataclass(frozen=True, slots=True)
class SafeAdaptLedgerStepResult:
    """Single-step allocation and Pinsker certificate from the SafeAdapt KL ledger."""

    pi_out: np.ndarray
    step_kl: float
    eff_beta: float
    total_kl_spent: float
    budget_remaining: float
    pinsker_regret_bound: float
    frozen: bool


def safe_adapt_kl_ledger_step_np(
    pi_prior: np.ndarray,
    adapted_logits: np.ndarray,
    *,
    budget_remaining: float,
    total_kl_spent: float = 0.0,
    total_kl_budget: float | None = None,
    max_step_kl: float | None = None,
    u_span: float = 2.2,
    logits_are_delta: bool = False,
) -> SafeAdaptLedgerStepResult:
    """Execute one stateless SafeAdapt pathwise KL ledger step (arXiv:2610.20473 Prop. 3.2)."""
    p0 = _validate_prob(pi_prior, "pi_prior")
    logits = _real_f64(adapted_logits, "adapted_logits", 1)
    if logits.shape != p0.shape:
        raise ValueError(f"adapted_logits shape {logits.shape} != {p0.shape}")
    if not isinstance(logits_are_delta, (bool, np.bool_)):
        raise TypeError(f"logits_are_delta must be bool, got {type(logits_are_delta).__name__}")
    rem = _chk_f(budget_remaining, "budget_remaining", 0.0)
    sp = _chk_f(total_kl_spent, "total_kl_spent", 0.0)
    uv = _chk_f(u_span, "u_span", 0.0, op="(]")
    s_cap = None if max_step_kl is None else _chk_f(max_step_kl, "max_step_kl", 0.0)
    if total_kl_budget is None:
        with np.errstate(over="ignore"):
            bt = float(np.add(sp, rem))
        if not math.isfinite(bt):
            raise ValueError(f"total_kl_spent + budget_remaining overflowed FP64: {sp} + {rem}")
    else:
        bt = _chk_f(total_kl_budget, "total_kl_budget", 0.0)
    if sp > bt + 16.0 * _EPS_F64 * bt:
        raise ValueError(f"total_kl_spent ({sp}) exceeds total_kl_budget ({bt})")
    eff_r, tol = min(rem, max(0.0, bt - sp)), 16.0 * _EPS_F64 * bt
    cap = eff_r if s_cap is None else min(eff_r, s_cap)
    if eff_r <= tol or cap <= 0.0:
        r_out, bnd = (0.0 if eff_r <= tol else eff_r), _pinsker_bound(uv, sp)
        return SafeAdaptLedgerStepResult(p0.copy(), 0.0, 0.0, sp, r_out, bnd, True)
    tilt, supp = np.zeros_like(p0), p0 > 0.0
    tilt[supp] = logits[supp] if bool(logits_are_delta) else (logits[supp] - np.log(p0[supp]))
    pi, skl, beta = _solve_kl_tilt(p0, tilt, 1.0, cap)
    if (n_sp := sp + skl) > bt:
        pi, skl, beta = _solve_kl_tilt(p0, tilt, 1.0, max(0.0, eff_r - 4.0 * _EPS_F64 * bt))
        n_sp = min(bt, sp + skl)
    nr = max(0.0, min(eff_r - skl, bt - n_sp))
    return SafeAdaptLedgerStepResult(
        pi, skl, beta, n_sp, 0.0 if nr <= tol else nr, _pinsker_bound(uv, n_sp), False
    )


class SafeAdaptKlLedger:
    """Stateful pathwise hanchan KL ledger certifying arXiv:2610.20473 Prop. 3.2 Pinsker safety."""

    def __init__(self, total_kl_budget: float = 0.04, *, u_span: float = 2.2) -> None:
        self.total_kl_budget: float = _chk_f(total_kl_budget, "total_kl_budget", 0.0)
        self.u_span: float = _chk_f(u_span, "u_span", 0.0, op="(]")
        self.max_pinsker_regret_bound: float = _pinsker_bound(self.u_span, self.total_kl_budget)
        self._ex_tol: float = 16.0 * _EPS_F64 * self.total_kl_budget
        self._s_sum, self._s_comp, self.n_steps = 0.0, 0.0, 0

    @property
    def total_kl_spent(self) -> float:
        return self._s_sum + self._s_comp

    @property
    def budget_remaining(self) -> float:
        rem = max(0.0, self.total_kl_budget - self.total_kl_spent)
        return 0.0 if rem <= self._ex_tol else rem

    @property
    def pinsker_regret_bound(self) -> float:
        return _pinsker_bound(self.u_span, self.total_kl_spent)

    @property
    def is_exhausted(self) -> bool:
        return self.budget_remaining <= 0.0

    def reset(self) -> None:
        self._s_sum, self._s_comp, self.n_steps = 0.0, 0.0, 0

    def allocate_and_consume(
        self,
        pi_prior: np.ndarray,
        adapted_logits: np.ndarray,
        *,
        max_step_kl: float | None = None,
        logits_are_delta: bool = False,
    ) -> SafeAdaptLedgerStepResult:
        """Bisect largest beta in [0, 1] within remaining KL budget and debit realized KL."""
        rem, sp, bt = self.budget_remaining, self.total_kl_spent, self.total_kl_budget

        def _step(cap: float | None) -> SafeAdaptLedgerStepResult:
            return safe_adapt_kl_ledger_step_np(
                pi_prior,
                adapted_logits,
                budget_remaining=rem,
                total_kl_spent=sp,
                total_kl_budget=bt,
                max_step_kl=cap,
                u_span=self.u_span,
                logits_are_delta=logits_are_delta,
            )

        r = _step(max_step_kl)
        t_n, c_n = _neumaier_add(self._s_sum, self._s_comp, r.step_kl)
        if t_n + c_n > bt:
            tight = max(0.0, rem - 4.0 * _EPS_F64 * bt)
            r = _step(tight if max_step_kl is None else min(float(max_step_kl), tight))
            t_n, c_n = _neumaier_add(self._s_sum, self._s_comp, r.step_kl)
            if t_n + c_n > bt:
                r, t_n, c_n = _step(0.0), self._s_sum, self._s_comp
        self._s_sum, self._s_comp, self.n_steps = t_n, c_n, self.n_steps + 1
        act = self.total_kl_spent
        r_out, bnd = self.budget_remaining, _pinsker_bound(self.u_span, act)
        return SafeAdaptLedgerStepResult(r.pi_out, r.step_kl, r.eff_beta, act, r_out, bnd, r.frozen)
