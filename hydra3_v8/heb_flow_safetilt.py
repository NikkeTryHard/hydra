"""Wave-137C HEB-Flow-SafeTilt single-hanchan opponent adapter in pure FP64 NumPy.

Zero-added-actor-parameter, `< 0.5 ms` online opponent adapter (stdlib + NumPy only;
zero JAX/Torch/SciPy imports) grounded in:
- Showdown-uncensored legal-opportunity flow conservation (arXiv:2608.09954 Thm. 2).
- Type-II MLE Hierarchical Empirical-Bayes Beta-Binomial shrinkage (arXiv:2608.11162
  Eqs. 2 & 6, Thm. 1; Lean Theorems #212-#213).
- Streaming discounted Dirichlet tracking (arXiv:2511.18615) under BoBW / SafeAdapt
  per-seat Bernoulli KL cap `kl_cap_b <= 0.04` (arXiv:2502.11673, 2610.20473).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = [
    "NUM_OPPONENT_SEATS",
    "NUM_STYLE_CHANNELS",
    "STYLE_CHANNEL_NAMES",
    "HebFlowOpponentTracker",
    "HebSafeTiltResult",
    "compute_heb_safetilt_np",
    "fit_type2_mle_concentration_np",
]

NUM_OPPONENT_SEATS, NUM_STYLE_CHANNELS = 3, 4
STYLE_CHANNEL_NAMES: tuple[str, str, str, str] = (
    "call_rate",
    "riichi_rate",
    "push_vs_riichi_rate",
    "fast_meld_or_damaten_rate",
)

_INF, _INV_PHI = math.inf, 0.5 * (math.sqrt(5.0) - 1.0)
_LOG_2PI, _HALF_LOG_2PI = math.log(2.0 * math.pi), 0.5 * math.log(2.0 * math.pi)
_REAL_T = (int, float, np.integer, np.floating)
_KL_C: tuple[float, ...] = tuple(float(k - 1) / math.factorial(k) for k in range(13, 1, -1))
_GST_C: tuple[float, ...] = tuple(
    (1.0 if j % 2 == 0 else -1.0) / float((j + 1) * (j + 2)) for j in range(12, -1, -1)
)


def _has_bool(obj: object) -> bool:
    if isinstance(obj, (bool, np.bool_)):
        return True
    if isinstance(obj, np.ndarray):
        return obj.dtype == np.bool_ or (
            obj.dtype == object and any(_has_bool(x) for x in obj.flat)
        )
    return isinstance(obj, (list, tuple)) and any(_has_bool(x) for x in obj)


def _chk_int(val: object, name: str, lo: int, hi: int) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(val).__name__}")
    if (out := int(val)) < lo or out > hi:
        raise ValueError(f"{name} out of bounds [{lo}, {hi}]: {out}")
    return out


def _chk_binary(val: object, name: str) -> float:
    if isinstance(val, (bool, np.bool_)):
        return 1.0 if bool(val) else 0.0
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
    lo_b, hi_b = (x <= lo) if op[0] == "(" else (x < lo), (x >= hi) if op[1] == ")" else (x > hi)
    if (not math.isfinite(x)) or lo_b or hi_b:
        raise ValueError(f"{name} out of range or non-finite, got {val!r}")
    return x


def _real_f64_arr(arr: object, name: str) -> np.ndarray:
    if _has_bool(arr):
        raise TypeError(f"{name} must not contain bool values")
    raw = np.asarray(arr)
    if raw.dtype == object:
        for item in raw.flat:
            if isinstance(item, (bool, np.bool_)) or not isinstance(item, _REAL_T):
                raise TypeError(f"{name} must contain real numbers, got {type(item).__name__}")
    elif raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.number) or np.iscomplexobj(raw):
        raise TypeError(f"{name} must have real numeric dtype, got {raw.dtype}")
    try:
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            out = raw.astype(np.float64, copy=False)
    except OverflowError as exc:
        raise ValueError(f"{name} overflows FP64") from exc
    if out.ndim < 1 or out.size < 1 or not bool(np.all(np.isfinite(out))):
        raise ValueError(f"{name} must be a non-empty finite numeric array, got shape {out.shape}")
    return out


class HebFlowOpponentTracker:
    """Per-table 3-opponent uncensored legal-opportunity discounted counter state."""

    def __init__(self, gamma: float = 1.0) -> None:
        self.gamma: float = _chk_f(gamma, "gamma", 0.0, 1.0, "(]")
        sh = (NUM_OPPONENT_SEATS, NUM_STYLE_CHANNELS)
        self._n = np.zeros(sh, dtype=np.float64)
        self._k = np.zeros(sh, dtype=np.float64)
        self._e = np.zeros(sh, dtype=np.float64)
        self._n_obs = np.zeros(sh, dtype=np.int64)

    @property
    def n(self) -> np.ndarray:
        return self._n.copy()

    @property
    def k(self) -> np.ndarray:
        return self._k.copy()

    @property
    def e(self) -> np.ndarray:
        return self._e.copy()

    @property
    def n_obs(self) -> np.ndarray:
        return self._n_obs.copy()

    def reset(self) -> None:
        self._n.fill(0.0)
        self._k.fill(0.0)
        self._e.fill(0.0)
        self._n_obs.fill(0)

    def observe(
        self,
        seat: int,
        channel: int,
        acted: bool | int,
        p0_expected: float,
        *,
        weight: float = 1.0,
    ) -> None:
        """Record one uncensored legal opportunity for `(seat, channel)` atomically."""
        q = _chk_int(seat, "seat", 0, NUM_OPPONENT_SEATS - 1)
        c = _chk_int(channel, "channel", 0, NUM_STYLE_CHANNELS - 1)
        y = _chk_binary(acted, "acted")
        p0 = _chk_f(p0_expected, "p0_expected", 0.0, 1.0)
        w, g = _chk_f(weight, "weight", 0.0, op="(]"), self.gamma
        with np.errstate(over="ignore", under="ignore"):
            new_n = g * float(self._n[q, c]) + w
            new_k = g * float(self._k[q, c]) + w * y
            new_e = g * float(self._e[q, c]) + w * p0
        if not (math.isfinite(new_n) and math.isfinite(new_k) and math.isfinite(new_e)):
            raise ValueError("tracker count overflowed FP64 during observe()")
        self._n[q, c] = new_n
        self._k[q, c], self._e[q, c] = min(new_n, max(0.0, new_k)), min(new_n, max(0.0, new_e))
        self._n_obs[q, c] += 1


def _f_stirling(x: float, y: float) -> float:
    """Exact `(x+y-0.5)*log1p(y/x) - y + Bern(x+y) - Bern(x)` for `x >= 1e5, y >= 0`."""
    if y == 0.0:
        return 0.0
    t = y / x
    if t < 0.25:
        s = 0.0
        for coef in _GST_C:
            s = s * t + coef
        gst = t * t * s
    else:
        gst = (1.0 + t) * math.log1p(t) - t
    with np.errstate(over="ignore", under="ignore"):
        return float(np.multiply(x, gst)) - 0.5 * math.log1p(t) - (t / (12.0 * (1.0 + t))) / x


def _lg_diff_small_y(x: float, y: float, log_x: float) -> float:
    """Continuous `lgamma(x + y) - lgamma(x)` for `y <= 1e7`, any `x >= 0` (subnormal safe)."""
    if y == 0.0:
        return 0.0
    if x <= 0.0:
        return math.lgamma(y) + log_x
    if x <= 1.0e5:
        return math.lgamma(x + y) - math.lgamma(x)
    return y * log_x + _f_stirling(x, y)


def _lg_any(z: float, log_z: float) -> float:
    if z <= 0.0:
        return -log_z
    if z <= 1.0e5:
        return math.lgamma(z)
    with np.errstate(over="ignore", under="ignore"):
        return float(np.multiply(z - 0.5, log_z)) - z + _HALF_LOG_2PI + (1.0 / 12.0) / z


def _bernoulli_kl_pq(p: float, q: float) -> float:
    out = 0.0
    for a, b in ((p, q), (1.0 - p, 1.0 - q)):
        if a <= 0.0:
            out += b
            continue
        if b <= 0.0:
            return math.inf
        d = (b - a) / a
        if abs(d) < 1.0e-4:
            out += a * (d * d * (0.5 - d * ((1.0 / 3.0) - d * (0.25 - 0.2 * d))))
        elif d < -0.5 or not math.isfinite(d):
            out += (b - a) - a * (math.log(b) - math.log(a))
        else:
            out += a * (d - math.log1p(d))
    return max(0.0, out)


def _bb_ll_channel(m: float, n: float, k: float, p0: float, lp0: float, lq0: float) -> float:
    """Continuous, overflow-/cancellation-free Beta-Binomial log-lik (up to m-indep const)."""
    q0, nk = 1.0 - p0, n - k
    a, b, log_m = m * p0, m * q0, math.log(m)
    la, lb = log_m + lp0, log_m + lq0

    if n <= 1.0e7:
        if a > 1.0e5 and b > 1.0e5:
            base = (k * lp0 if k > 0.0 else 0.0) + (nk * lq0 if nk > 0.0 else 0.0)
            return base + (_f_stirling(a, k) + _f_stirling(b, nk) - _f_stirling(m, n))
        return (
            _lg_diff_small_y(a, k, la) + _lg_diff_small_y(b, nk, lb) - _lg_diff_small_y(m, n, log_m)
        )

    ph, qh = k / n, nk / n
    if k > 1.0e5 and nk > 1.0e5:
        if m <= n:
            t1 = _f_stirling(k, a) + _f_stirling(nk, b) - _f_stirling(n, m)
            if a > 1.0e5 and b > 1.0e5:
                kl_m = _bernoulli_kl_pq(p0, ph)
                b_t2 = ((1.0 / m) - (1.0 / a) - (1.0 / b)) / 12.0
                with np.errstate(over="ignore", under="ignore"):
                    t2 = -float(np.multiply(m, kl_m)) + 0.5 * (log_m + lp0 + lq0 - _LOG_2PI) + b_t2
                return t1 + t2
            return (
                t1
                + a * math.log(ph)
                + b * math.log(qh)
                + _lg_any(m, log_m)
                - _lg_any(a, la)
                - _lg_any(b, lb)
            )
        if a > 1.0e5 and b > 1.0e5:
            with np.errstate(over="ignore", under="ignore"):
                kl_n = float(np.multiply(n, _bernoulli_kl_pq(ph, p0)))
            l_ref = 0.5 * (math.log(n) + math.log(ph) + math.log(qh) - _LOG_2PI)
            b_ref = ((1.0 / k) + (1.0 / nk) - (1.0 / n)) / 12.0
            return (
                -kl_n + l_ref - b_ref + (_f_stirling(a, k) + _f_stirling(b, nk) - _f_stirling(m, n))
            )
        if a <= 1.0e5:
            d_nk = k * math.log(nk) + _f_stirling(nk, k)
            t_a = _f_stirling(k, a) + a * math.log(k) - _lg_any(a, la)
            return t_a + _f_stirling(b, nk) - _f_stirling(m, n) + nk * lq0 + d_nk - k * log_m
        d_kn = nk * math.log(k) + _f_stirling(k, nk)
        t_b = _f_stirling(nk, b) + b * math.log(nk) - _lg_any(b, lb)
        return t_b + _f_stirling(a, k) - _f_stirling(m, n) + k * lp0 + d_kn - nk * log_m

    if k <= 1.0e5:
        k_s, n_big, a_s, b_s, la_s, lb_s, lq_s = k, nk, a, b, la, lb, lq0
    else:
        k_s, n_big, a_s, b_s, la_s, lb_s, lq_s = nk, k, b, a, lb, la, lp0
    lg_ks = _lg_diff_small_y(a_s, k_s, la_s)
    if m <= n:
        t1 = (
            _f_stirling(n_big, b_s)
            - _f_stirling(n, m)
            + b_s * math.log1p(-k_s / n)
            - a_s * math.log(n)
        )
        t_mb = (
            (a_s * lb_s + _f_stirling(b_s, a_s))
            if b_s > 1.0e5
            else (_lg_any(m, log_m) - _lg_any(b_s, lb_s))
        )
        return lg_ks + t1 + t_mb - (k_s * math.log(n_big) + _f_stirling(n_big, k_s))
    if b_s > 1.0e5:
        with np.errstate(over="ignore", under="ignore"):
            lead = float(np.multiply(n_big, lq_s)) - float(np.multiply(k_s, log_m))
        return lg_ks + lead + _f_stirling(b_s, n_big) - _f_stirling(m, n)
    with np.errstate(over="ignore", under="ignore"):
        st_nb = float(np.multiply(n_big - 0.5, math.log(n_big) - log_m)) - n_big
    t_b = _f_stirling(n_big, b_s) + b_s * math.log(n_big) - _lg_any(b_s, lb_s)
    return (
        lg_ks
        + t_b
        + st_nb
        + _HALF_LOG_2PI
        + (1.0 / 12.0) / n_big
        - (0.5 + k_s) * log_m
        - _f_stirling(m, n)
    )


def _bb_loglik_total(
    m: float, terms: tuple[tuple[float, float, float, float, float], ...]
) -> float:
    lgamma, tot = math.lgamma, 0.0
    if m <= 1.0e5:
        lg_m = lgamma(m)
        for n_c, k_c, p0_c, lp0, lq0 in terms:
            if n_c <= 1.0e7 and (a := m * p0_c) > 0.0 and (b := m * (1.0 - p0_c)) > 0.0:
                tot += (
                    (lgamma(a + k_c) - lgamma(a))
                    + (lgamma(b + (n_c - k_c)) - lgamma(b))
                    - (lgamma(m + n_c) - lg_m)
                )
            else:
                tot += _bb_ll_channel(m, n_c, k_c, p0_c, lp0, lq0)
        return tot
    for n_c, k_c, p0_c, lp0, lq0 in terms:
        tot += _bb_ll_channel(m, n_c, k_c, p0_c, lp0, lq0)
    return tot


def _fit_m_terms(
    terms: tuple[tuple[float, float, float, float, float], ...], lo_m: float, hi_m: float
) -> float:
    if lo_m == hi_m or not terms:
        return hi_m
    exp, u_lo, u_hi = math.exp, math.log(lo_m), math.log(hi_m)
    n_grid = min(720, max(16, math.ceil(u_hi - u_lo) + 1))
    step = (u_hi - u_lo) / float(n_grid - 1)
    pts: list[tuple[float, float]] = [(u_lo, lo_m)]
    pts.extend((u := u_lo + i * step, exp(u)) for i in range(1, n_grid - 1))
    seen_n: set[float] = set()
    for n_c, _, _, _, _ in terms:
        if n_c not in seen_n:
            seen_n.add(n_c)
            u_a = math.log(n_c)
            if u_lo < u_a < u_hi:
                pts.append((u_a, n_c))
    pts.append((u_hi, hi_m))
    pts.sort(key=lambda pair: pair[0])

    vals = [_bb_loglik_total(m_v, terms) for _, m_v in pts]
    best_i, best_v = len(pts) - 1, vals[-1]
    for i in range(len(pts) - 2, -1, -1):
        if vals[i] > best_v:
            best_v, best_i = vals[i], i

    a_u, b_u = pts[max(0, best_i - 1)][0], pts[min(len(pts) - 1, best_i + 1)][0]
    c_u, d_u = b_u - _INV_PHI * (b_u - a_u), a_u + _INV_PHI * (b_u - a_u)
    fc, fd = _bb_loglik_total(exp(c_u), terms), _bb_loglik_total(exp(d_u), terms)
    for _ in range(22):
        if fc > fd:
            b_u, d_u, fd = d_u, c_u, fc
            c_u = b_u - _INV_PHI * (b_u - a_u)
            fc = _bb_loglik_total(exp(c_u), terms)
        else:
            a_u, c_u, fc = c_u, d_u, fd
            d_u = a_u + _INV_PHI * (b_u - a_u)
            fd = _bb_loglik_total(exp(d_u), terms)

    m_mid = min(hi_m, max(lo_m, exp(0.5 * (a_u + b_u))))
    v_mid = _bb_loglik_total(m_mid, terms)
    best_m, best_ll = hi_m, vals[-1]
    if best_v > best_ll:
        best_m, best_ll = pts[best_i][1], best_v
    if v_mid > best_ll:
        best_m, best_ll = m_mid, v_mid
    if vals[0] > best_ll:
        best_m = lo_m
    return best_m


def fit_type2_mle_concentration_np(
    n_arr: np.ndarray,
    k_arr: np.ndarray,
    e_arr: np.ndarray,
    *,
    m_min: float = 4.0,
    m_max: float = 80.0,
) -> float:
    """Fit empirical-Bayes Beta-Binomial Type-II MLE concentration `m_hat` in `[m_min, m_max]`."""
    n_v = _real_f64_arr(n_arr, "n_arr")
    k_v = _real_f64_arr(k_arr, "k_arr")
    e_v = _real_f64_arr(e_arr, "e_arr")
    if n_v.shape != k_v.shape or n_v.shape != e_v.shape:
        raise ValueError(f"Shape mismatch: n={n_v.shape}, k={k_v.shape}, e={e_v.shape}")
    lo_m = _chk_f(m_min, "m_min", 0.0, op="(]")
    hi_m = _chk_f(m_max, "m_max", lo_m)
    n_f, k_f, e_f = n_v.ravel(), k_v.ravel(), e_v.ravel()
    if bool(np.any(n_f < 0.0)) or bool(np.any(k_f < 0.0)) or bool(np.any(e_f < 0.0)):
        raise ValueError("n_arr, k_arr, and e_arr must be non-negative")
    tol = 1.0e-12 * n_f
    if bool(np.any(k_f > n_f + tol)) or bool(np.any(e_f > n_f + tol)):
        raise ValueError("k_arr and e_arr must not exceed n_arr")
    terms: list[tuple[float, float, float, float, float]] = []
    for idx in range(n_f.size):
        if (nc := float(n_f[idx])) <= 0.0:
            continue
        kc, ec = min(nc, max(0.0, float(k_f[idx]))), min(nc, max(0.0, float(e_f[idx])))
        if 0.0 < (p0 := ec / nc) < 1.0:
            terms.append((nc, kc, p0, math.log(p0), math.log1p(-p0)))
    return _fit_m_terms(tuple(terms), lo_m, hi_m)


def _logaddexp(a: float, b: float) -> float:
    hi, lo = (a, b) if a >= b else (b, a)
    diff = lo - hi
    return hi if diff <= -745.0 else hi + math.log1p(math.exp(diff))


def _raw_logit_tilt(p0: float, p_shrunk: float, clip: float) -> float:
    if p0 <= 0.0 or p0 >= 1.0 or p_shrunk == p0 or clip == 0.0:
        return 0.0
    if p_shrunk <= 0.0:
        return -clip
    if p_shrunk >= 1.0:
        return clip
    dp, q0, qs = p_shrunk - p0, 1.0 - p0, 1.0 - p_shrunk
    t1 = math.log1p(dp / p0) if abs(dp) < 0.5 * p0 else (math.log(p_shrunk) - math.log(p0))
    t2 = math.log1p(-dp / q0) if abs(dp) < 0.5 * q0 else (math.log(qs) - math.log(q0))
    return max(-clip, min(clip, t1 - t2))


def _seat_kl_eval(ch_specs: list[tuple[float, float, float, float, float]], alpha: float) -> float:
    """Exact per-seat sum of Bernoulli KL divergences at damping `alpha in [0, 1]`."""
    tot, exp, expm1, log1p = 0.0, math.exp, math.expm1, math.log1p
    for p0, q0, lp0, lq0, raw_t in ch_specs:
        if (d := alpha * raw_t) == 0.0:
            continue
        u_pos = lp0 + d
        if u_pos - lq0 >= 745.0:
            tot += -lp0
            continue
        if lq0 - u_pos >= 745.0:
            tot += -lq0
            continue
        if abs(d) < 0.25 and lp0 > -30.0 and lq0 > -30.0:
            log_z = log1p(p0 * expm1(d))
        else:
            hi, lo = (u_pos, lq0) if u_pos >= lq0 else (lq0, u_pos)
            diff = lo - hi
            log_z = hi if diff <= -745.0 else hi + log1p(exp(diff))
        u1, u0 = d - log_z, -log_z
        if abs(u1) < 0.25:
            acc = 0.0
            for coef in _KL_C:
                acc = acc * u1 + coef
            t1 = max(0.0, p0 * (u1 * u1) * acc)
        else:
            lp1 = lp0 + u1
            t1 = max(0.0, (exp(lp1) if lp1 > -745.0 else 0.0) * (u1 - 1.0) + p0)
        if abs(u0) < 0.25:
            acc = 0.0
            for coef in _KL_C:
                acc = acc * u0 + coef
            t0 = max(0.0, q0 * (u0 * u0) * acc)
        else:
            lp2 = lq0 + u0
            t0 = max(0.0, (exp(lp2) if lp2 > -745.0 else 0.0) * (u0 - 1.0) + q0)
        tot += t1 + t0
    return tot


def _tilted_prob(p0: float, lp0: float, lq0: float, d: float) -> float:
    if d == 0.0 or p0 <= 0.0 or p0 >= 1.0:
        return p0
    u_pos = lp0 + d
    if u_pos - lq0 >= 745.0:
        return 1.0
    if lq0 - u_pos >= 745.0:
        return 0.0
    return math.exp(u_pos - _logaddexp(u_pos, lq0))


@dataclass(frozen=True, slots=True)
class HebSafeTiltResult:
    """Per-table HEB-Flow-SafeTilt posterior rates, tilts, and KL safety ledger.

    `p_shrunk` is the raw Lean-#212 shrunk posterior rate `(1 - gamma) * p0 + gamma * phat`;
    `p_tilted` is the KL-safe, logit-clipped execution rate `sigmoid(logit(p0) + logit_tilt)`
    satisfying `sum_c D_KL(Bern(p_tilted[q, c]) || Bern(p_blueprint[q, c])) == seat_kl[q] <= kl_cap_b`.
    """

    p_shrunk: np.ndarray
    p_blueprint: np.ndarray
    m_hat: np.ndarray
    gamma_shrink: np.ndarray
    logit_tilt: np.ndarray
    seat_kl: np.ndarray
    kl_capped_mask: np.ndarray
    p_tilted: np.ndarray


def compute_heb_safetilt_np(
    tracker: HebFlowOpponentTracker,
    *,
    kl_cap_b: float = 0.04,
    m_min: float = 4.0,
    m_max: float = 80.0,
    logit_clip: float = 1.5,
) -> HebSafeTiltResult:
    """Compute Lean-#212 HEB shrunk rates & per-seat KL-capped logit tilts (`< 0.5 ms`)."""
    if not isinstance(tracker, HebFlowOpponentTracker):
        raise TypeError(f"tracker must be HebFlowOpponentTracker, got {type(tracker).__name__}")
    cap_b = _chk_f(kl_cap_b, "kl_cap_b", 0.0)
    lo_m = _chk_f(m_min, "m_min", 0.0, op="(]")
    hi_m, clip = _chk_f(m_max, "m_max", lo_m), _chk_f(logit_clip, "logit_clip", 0.0)

    n_mat, k_mat, e_mat = tracker._n, tracker._k, tracker._e
    sh = (NUM_OPPONENT_SEATS, NUM_STYLE_CHANNELS)
    p_shrunk, p_blue = np.full(sh, 0.5, dtype=np.float64), np.full(sh, 0.5, dtype=np.float64)
    p_tilted = np.full(sh, 0.5, dtype=np.float64)
    gamma_sh, tilt_out = np.zeros(sh, dtype=np.float64), np.zeros(sh, dtype=np.float64)
    m_hat = np.full((NUM_OPPONENT_SEATS,), hi_m, dtype=np.float64)
    seat_kl = np.zeros((NUM_OPPONENT_SEATS,), dtype=np.float64)
    kl_capped = np.zeros((NUM_OPPONENT_SEATS,), dtype=bool)

    for q in range(NUM_OPPONENT_SEATS):
        terms_q: list[tuple[float, float, float, float, float]] = []
        raw_c: list[tuple[int, float, float, float]] = []
        for c in range(NUM_STYLE_CHANNELS):
            if (nc := float(n_mat[q, c])) <= 0.0:
                continue
            kc = min(nc, max(0.0, float(k_mat[q, c])))
            ec = min(nc, max(0.0, float(e_mat[q, c])))
            p0, ph = ec / nc, kc / nc
            raw_c.append((c, nc, p0, ph))
            if 0.0 < p0 < 1.0:
                terms_q.append((nc, kc, p0, math.log(p0), math.log1p(-p0)))

        mq = _fit_m_terms(tuple(terms_q), lo_m, hi_m)
        m_hat[q] = mq
        raw_t = [0.0] * NUM_STYLE_CHANNELS
        ch_specs: list[tuple[float, float, float, float, float]] = []
        lp_map: dict[int, tuple[float, float, float]] = {}
        for c, nc, p0, ph in raw_c:
            gam = (1.0 / (1.0 + mq / nc)) if nc > 1.0e150 else (nc / (nc + mq))
            ps = min(max(p0, ph), max(min(p0, ph), p0 + gam * (ph - p0)))
            p_blue[q, c], p_shrunk[q, c], p_tilted[q, c], gamma_sh[q, c] = p0, ps, p0, gam
            rt = _raw_logit_tilt(p0, ps, clip)
            raw_t[c] = rt
            if rt != 0.0 and 0.0 < p0 < 1.0:
                lp0, lq0 = math.log(p0), math.log1p(-p0)
                lp_map[c] = (p0, lp0, lq0)
                ch_specs.append((p0, 1.0 - p0, lp0, lq0, rt))

        kl_full = _seat_kl_eval(ch_specs, 1.0)
        alpha = 1.0
        if cap_b == 0.0:
            kl_capped[q], alpha, seat_kl[q] = (kl_full > 0.0) or bool(ch_specs), 0.0, 0.0
        elif kl_full <= cap_b:
            seat_kl[q] = kl_full
        else:
            kl_capped[q] = True
            v0 = sum(p0 * q0 * rt * rt for p0, q0, _, _, rt in ch_specs)
            lo_a, hi_a = 0.0, 1.0
            if v0 > 0.0 and math.isfinite(v0):
                a0 = min(1.0, math.sqrt(2.0 * cap_b / v0))
                if a0 > 0.0:
                    if _seat_kl_eval(ch_specs, a0) <= cap_b:
                        lo_a, step_m = a0, 2.0
                        while lo_a < 1.0:
                            cand = min(1.0, lo_a * step_m)
                            if _seat_kl_eval(ch_specs, cand) > cap_b:
                                hi_a = cand
                                break
                            lo_a, step_m = cand, min(step_m * step_m, 1.0e8)
                    else:
                        hi_a = a0
                        while hi_a > 0.0:
                            cand = 0.5 * hi_a
                            if _seat_kl_eval(ch_specs, cand) <= cap_b:
                                lo_a = cand
                                break
                            hi_a = cand
            for _ in range(56):
                if hi_a - lo_a <= 1.0e-12 * hi_a:
                    break
                mid = 0.5 * (lo_a + hi_a)
                if mid in (lo_a, hi_a):
                    break
                if _seat_kl_eval(ch_specs, mid) <= cap_b:
                    lo_a = mid
                else:
                    hi_a = mid
            alpha = lo_a
            seat_kl[q] = _seat_kl_eval(ch_specs, alpha)

        for c in range(NUM_STYLE_CHANNELS):
            t_c = alpha * raw_t[c]
            tilt_out[q, c] = t_c
            if c in lp_map:
                p0, lp0, lq0 = lp_map[c]
                p_tilted[q, c] = _tilted_prob(p0, lp0, lq0, t_c)

    return HebSafeTiltResult(
        p_shrunk, p_blue, m_hat, gamma_sh, tilt_out, seat_kl, kl_capped, p_tilted
    )
