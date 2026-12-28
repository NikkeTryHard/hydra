"""Wave A & Wave B core FP64 NumPy primitives from Hydra3 v8 Deep Report #9.

Pure stdlib + NumPy implementation (zero JAX/Torch/SciPy imports) covering
`v8/research/yields/V8_YIELD_09_2026-12-27_1921CST.md` (§1.1, §1.3, §2.2, §2.3,
§2.5, §2.7, §3.5-3.8; Lean Theorems #218, #219, #223, #224, #226, #227, #233-#237).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

type _Arr = np.ndarray
type _AF = np.ndarray | float
_REAL_T = (int, float, np.integer, np.floating)
_KL_F1 = tuple(float(k - 1) / math.factorial(k) for k in range(13, 1, -1))
_KL_F2 = tuple(1.0 / math.factorial(k) for k in range(13, 1, -1))


def _has_bool(obj: object) -> bool:
    if isinstance(obj, (bool, np.bool_)):
        return True
    if isinstance(obj, np.ndarray):
        is_o_b = obj.dtype == object and any(_has_bool(v) for v in obj.flat)
        return obj.dtype == np.bool_ or is_o_b
    return isinstance(obj, (list, tuple)) and any(_has_bool(v) for v in obj)


def _chk_s(
    val: object, name: str, lo: float = -math.inf, hi: float = math.inf, op: str = "[]"
) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, _REAL_T):
        raise TypeError(f"{name} must be real")
    try:
        x = float(val)
    except OverflowError as exc:
        raise ValueError(f"{name} overflows FP64: {val!r}") from exc
    lo_b, hi_b = (x <= lo if op[0] == "(" else x < lo), (x >= hi if op[1] == ")" else x > hi)
    if not math.isfinite(x) or lo_b or hi_b:
        raise ValueError(f"{name} out of range: {val!r}")
    return x


def _chk_f64(arr: object, name: str, ndim: int | None = None) -> _Arr:
    if _has_bool(arr):
        raise TypeError(f"{name} must not contain bool")
    raw = np.asarray(arr)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.number) or np.iscomplexobj(raw):
        raise TypeError(f"{name} must be real numeric")
    try:
        with np.errstate(over="ignore", under="ignore"):
            out = np.asarray(raw, dtype=np.float64)
    except OverflowError as exc:
        raise ValueError(f"{name} overflows FP64") from exc
    bad_d = ndim is not None and out.ndim != ndim
    if bad_d or out.size == 0 or not bool(np.all(np.isfinite(out))):
        raise ValueError(f"{name} must be non-empty finite {ndim}D array")
    return out


def _exp_tilt(b: _Arr, u: _Arr, supp: _Arr) -> tuple[_Arr, _Arr, _Arr, _Arr]:
    """Rowwise exact Boltzmann tilt `p ~ b * exp(u)` returning `(p, log_p, KL(p||b), KL(b||p))`."""
    u_m = np.where(supp, u, -math.inf)
    u_max = np.max(u_m, axis=-1, keepdims=True)
    with np.errstate(over="ignore", under="ignore"):
        u_s = np.where(supp, u_m - u_max, -math.inf)
        eta_s = np.where(supp, np.log(np.where(supp, b, 1.0)) + u_s, -math.inf)
        e_max = np.max(eta_s, axis=-1, keepdims=True)
        use_d, e_sh = e_max > -600.0, np.where(supp, eta_s - e_max, -math.inf)
        s_d = np.sum(np.where(supp, b * np.exp(u_s), 0.0), axis=-1, keepdims=True)
        s_l = np.sum(np.where(supp, np.exp(e_sh), 0.0), axis=-1, keepdims=True)
        lz_s = np.where(use_d, np.log(np.where(use_d, s_d, 1.0)), e_max + np.log(s_l))
        delta, log_p = np.where(supp, u_s - lz_s, 0.0), np.where(supp, eta_s - lz_s, -math.inf)
        p_raw = np.where(supp, np.exp(log_p), 0.0)
        p = p_raw / np.sum(p_raw, axis=-1, keepdims=True)
        sm = supp & (np.abs(delta) < 0.25)
        ds = np.where(sm, delta, 0.0)
        a1, a2 = np.zeros_like(ds), np.zeros_like(ds)
        for c1, c2 in zip(_KL_F1, _KL_F2):
            a1, a2 = a1 * ds + c1, a2 * ds + c2
        p_pos = supp & (p > 0.0) & np.isfinite(delta)
        d_pb, d_ok = np.where(p_pos, delta, 0.0), np.where(supp, delta, 0.0)
        b_ok = np.where(supp, b, 0.0)
        t_pb = np.where(sm, b * (ds * ds) * a1, np.where(p_pos, p * (d_pb - 1.0) + b, b_ok))
        t_bp = np.where(sm, b * (ds * ds) * a2, np.where(supp, b_ok * (-d_ok - 1.0) + p, 0.0))
    kp = np.maximum(0.0, np.sum(np.maximum(0.0, t_pb), axis=-1))
    kb = np.maximum(0.0, np.sum(np.maximum(0.0, t_bp), axis=-1))
    return p, log_p, kp, kb


def _wmean_se(values: _Arr, w: _Arr) -> tuple[float, float]:
    """Weighted mean and reliability-weighted SE (`ddof=1` SE for uniform weights)."""
    with np.errstate(over="ignore", under="ignore"):
        mean, diff = float(w @ values), values - float(w @ values)
    if not math.isfinite(mean):
        raise ValueError("Weighted mean overflowed FP64")
    if 1.0 - (s2 := float(w @ w)) <= 1.0e-15:
        return mean, 0.0
    if not math.isfinite(d_max := float(np.max(np.abs(diff)))):
        raise ValueError("Weighted SE difference overflowed FP64")
    ds = diff / d_max if d_max > 0.0 else diff
    return mean, d_max * math.sqrt(max(0.0, (s2 / (1.0 - s2)) * float(w @ (ds * ds))))


@dataclass(frozen=True, slots=True)
class FourSelectorDecomp:
    """Matched four-selector expected utility & symmetric-KL identity diagnostics (§2.2, §2.7)."""

    u_greedy: float
    u_prior_sampled: float
    u_mode: float
    u_pikl_sampled: float
    prior_sampling_cost: float
    delta_mode_vs_greedy: float
    delta_sampled_vs_greedy: float
    delta_mode_vs_sampled: float
    se_mode_vs_greedy: float
    se_sampled_vs_greedy: float
    se_mode_vs_sampled: float
    mean_kl_p_b: float
    mean_kl_b_p: float
    mean_leak_p: float
    override_rate_mode: float
    expected_diff_rate_sampled: float
    pikl_identity_max_abs_err: float
    p_pikl: _Arr
    mode_actions: _Arr


def evaluate_four_selector_decomp_np(
    pi_prior: _Arr,
    q_hero_nom: _Arr,
    q_opps_nom: _Arr,
    q_hero_grade: _Arr,
    *,
    lam_pikl: float = 0.05,
    gamma_leak: float = 0.25,
    tau_m: float | None = None,
    weights: _Arr | None = None,
) -> FourSelectorDecomp:
    """Evaluate greedy, sampled prior, deterministic mode/gate, and sampled piKL on one bank."""
    pi_in, q_hn = _chk_f64(pi_prior, "pi_prior", 2), _chk_f64(q_hero_nom, "q_hero_nom", 2)
    q_on, q_hg = _chk_f64(q_opps_nom, "q_opps_nom", 3), _chk_f64(q_hero_grade, "q_hero_grade", 2)
    lam, gam = _chk_s(lam_pikl, "lam_pikl", 0.0, op="(]"), _chk_s(gamma_leak, "gamma_leak", 0.0)
    tau_g = None if tau_m is None else _chk_s(tau_m, "tau_m", 0.0)
    n_r, n_a = pi_in.shape
    if q_hn.shape != pi_in.shape or q_hg.shape != pi_in.shape or q_on.shape != (n_r, 3, n_a):
        raise ValueError("Mismatched shapes for hero/opponent Q arrays")
    r_max = np.max(pi_in, axis=1, keepdims=True)
    if bool(np.any(pi_in < 0.0)) or bool(np.any(r_max <= 0.0)):
        raise ValueError("pi_prior must be non-negative with positive row sums")
    b = (pi_sc := pi_in / r_max) / np.sum(pi_sc, axis=1, keepdims=True)
    if weights is None:
        w = np.full(n_r, 1.0 / float(n_r), dtype=np.float64)
    else:
        w_in = _chk_f64(weights, "weights", 1)
        w_max = float(np.max(w_in))
        if w_in.shape != (n_r,) or bool(np.any(w_in < 0.0)) or w_max <= 0.0:
            raise ValueError("weights must be non-negative length N with positive sum")
        w = (w_sc := w_in / w_max) / float(np.sum(w_sc))
    supp = b > 0.0
    act_col = supp | (np.arange(n_a)[None, :] == 0)
    q_hn_m = np.where(act_col, q_hn, q_hn[:, 0:1])
    q_on_m = np.where(act_col[:, None, :], q_on, q_on[:, :, 0:1])
    with np.errstate(over="ignore", under="ignore"):
        d0_nom, pos_o = q_hn_m - q_hn[:, 0:1], np.maximum(0.0, q_on_m - q_on[:, :, 0:1])
        leak_l, trans_m = np.max(pos_o, axis=1), np.sum(pos_o, axis=1)
        score_d = d0_nom - (np.zeros_like(leak_l) if gam == 0.0 else gam * leak_l)
        u_raw = np.where(supp, np.where(supp, score_d, 0.0) / lam, -math.inf)
    ok_n = bool(np.all(np.isfinite(d0_nom[act_col]))) and bool(np.all(np.isfinite(u_raw[supp])))
    ok_t = tau_g is None or bool(np.all(np.isfinite(trans_m[act_col])))
    if not (ok_n and bool(np.all(np.isfinite(leak_l[supp]))) and ok_t):
        raise ValueError("Nomination utilities or opponent transfers overflowed FP64")
    p_pikl, log_p, kl_pb, kl_bp = _exp_tilt(b, u_raw, supp)
    sc_s, pikl_mode = np.where(supp, score_d, 0.0), np.argmax(log_p, axis=1).astype(np.int64)
    g_sc = np.where(act_col & (trans_m <= (0.0 if tau_g is None else tau_g)), d0_nom, -math.inf)
    mode_act = pikl_mode if tau_g is None else np.argmax(g_sc, axis=1).astype(np.int64)
    rows, q_hg_m = np.arange(n_r, dtype=np.int64), np.where(act_col, q_hg, 0.0)
    with np.errstate(over="ignore", under="ignore"):
        ep_d, eb_d = np.sum(p_pikl * sc_s, axis=1), np.sum(b * sc_s, axis=1)
        pikl_err = float(np.max(np.abs((ep_d - eb_d) - lam * (kl_pb + kl_bp))))
        u_g, u_b = q_hg[:, 0], np.sum(b * q_hg_m, axis=1)
        u_m, u_p = q_hg[rows, mode_act], np.sum(p_pikl * q_hg_m, axis=1)
        du_bg, du_mg, du_pg, du_mp = u_b - u_g, u_m - u_g, u_p - u_g, u_m - u_p
    if not all(bool(np.all(np.isfinite(v))) for v in (u_b, u_p, du_bg, du_mg, du_pg, du_mp)):
        raise ValueError("Grading utilities overflowed FP64")
    dmg, smg = _wmean_se(du_mg, w)
    dsg, ssg = _wmean_se(du_pg, w)
    dms, sms = _wmean_se(du_mp, w)
    with np.errstate(over="ignore", under="ignore"):
        u4 = (float(w @ u_g), float(w @ u_b), float(w @ u_m), float(w @ u_p))
        d4 = (float(w @ du_bg), dmg, dsg, dms)
        l_p = float(w @ np.sum(p_pikl * np.where(supp, leak_l, 0.0), axis=1))
        m3 = (float(w @ kl_pb), float(w @ kl_bp), l_p)
    if not all(math.isfinite(x) for x in (*u4, *d4, *m3, pikl_err)):
        raise ValueError("piKL diagnostics overflowed FP64")
    r2 = (float(w @ (mode_act != 0)), float(w @ (1.0 - p_pikl[rows, pikl_mode])))
    return FourSelectorDecomp(*u4, *d4, smg, ssg, sms, *m3, *r2, pikl_err, p_pikl, mode_act)


@dataclass(frozen=True, slots=True)
class Saturation3SeatDecomp:
    """Exact 3-seat finite-difference decomposition & Bernstein activation optimum (§2.3)."""

    f0: float
    a1: float
    a2: float
    a3: float
    f3_minus_f0: float
    reconstruction_abs_err: float
    se_a1: float
    se_a2: float
    se_a3: float
    p_star: float
    f3_at_p_star: float
    delta_f3_at_p_star: float
    objective_at_p_star: float
    diagnosis: str

    def eval_delta_f3(self, p: _AF) -> _AF:
        """Evaluate `F_3(p) - f0 = 3*p*a1 + 3*p^2*a2 + p^3*a3` for `p in [0, 1]`."""
        is_s = isinstance(p, _REAL_T) and not isinstance(p, (bool, np.bool_))
        pv = _chk_s(p, "p", 0.0, 1.0) if is_s else _chk_f64(p, "p")
        if isinstance(pv, np.ndarray) and bool(np.any((pv < 0.0) | (pv > 1.0))):
            raise ValueError("p must lie in [0, 1]")
        return pv * (3.0 * self.a1 + pv * (3.0 * self.a2 + pv * self.a3))

    def eval_f3(self, p: _AF) -> _AF:
        """Evaluate exact Bernstein mixture curve `F_3(p)` for `p in [0, 1]`."""
        return self.f0 + self.eval_delta_f3(p)


def decompose_3seat_saturation_np(
    f0: float,
    f1: float,
    f2: float,
    f3: float,
    *,
    se0: float = 0.0,
    se1: float = 0.0,
    se2: float = 0.0,
    se3: float = 0.0,
    delta_solo: float | None = None,
) -> Saturation3SeatDecomp:
    """Compute exact 3-seat finite differences `(a1, a2, a3)` and optimal activation `p_star`."""
    v0, v1, v2, v3 = _chk_s(f0, "f0"), _chk_s(f1, "f1"), _chk_s(f2, "f2"), _chk_s(f3, "f3")
    s0, s1 = _chk_s(se0, "se0", 0.0), _chk_s(se1, "se1", 0.0)
    s2, s3 = _chk_s(se2, "se2", 0.0), _chk_s(se3, "se3", 0.0)
    ds = None if delta_solo is None else _chk_s(delta_solo, "delta_solo")
    a1, a2, a3, tot = v1 - v0, v2 - 2.0 * v1 + v0, v3 - 3.0 * v2 + 3.0 * v1 - v0, v3 - v0
    s_a = (math.hypot(s1, s0), math.hypot(s2, 2.0 * s1, s0), math.hypot(s3, 3.0 * s2, 3.0 * s1, s0))
    c2, c1, c0 = 3.0 * a3, 6.0 * a2, 3.0 * a1 + (0.0 if ds is None else ds)
    if not all(math.isfinite(x) for x in (a1, a2, a3, tot, *s_a, c2, c1, c0)):
        raise ValueError("3-seat saturation finite differences or SEs overflowed FP64")

    def _obj(pv: float) -> tuple[float, float]:
        d3 = pv * (3.0 * a1 + pv * (3.0 * a2 + pv * a3))
        return d3, (d3 if ds is None else 0.5 * pv * ds + 0.5 * d3)

    cands = [0.0, 1.0]
    if (scale := max(abs(c2), abs(c1), abs(c0))) > 0.0:
        a_s, b_s, c_s = c2 / scale, c1 / scale, c0 / scale
        if abs(a_s) <= 1.0e-14:
            if abs(b_s) > 1.0e-14 and 0.0 < (r := -c_s / b_s) < 1.0:
                cands.append(r)
        elif (disc := b_s * b_s - 4.0 * a_s * c_s) >= 0.0:
            sq = math.sqrt(disc)
            q = -0.5 * (b_s + (math.copysign(sq, b_s) if b_s != 0.0 else sq))
            cands.extend(r for r in ((q / a_s, c_s / q) if q != 0.0 else (0.0,)) if 0.0 < r < 1.0)
    cands.sort()
    tol, (p_star, (df3_s, best)) = 1.0e-15 * scale, (cands[0], _obj(cands[0]))
    for pv in cands[1:]:
        d3, val = _obj(pv)
        if val > best + tol:
            p_star, df3_s, best = pv, d3, val
    diag = "single_seat_hurts" if a1 < 0.0 else "monotone_positive"
    if a1 >= 0.0 and max(abs(a1), abs(a2), abs(a3)) == 0.0:
        diag = "flat"
    elif a1 >= 0.0 and a2 < 0.0:
        diag = "pairwise_interference"
    elif a1 >= 0.0 and a3 < 0.0:
        diag = "three_seat_failure"
    f3_star, err = v0 + df3_s, abs((3.0 * a1 + 3.0 * a2 + a3) - tot)
    if not all(math.isfinite(x) for x in (df3_s, best, f3_star, err)):
        raise ValueError("3-seat saturation curve evaluation overflowed FP64")
    return Saturation3SeatDecomp(v0, a1, a2, a3, tot, err, *s_a, p_star, f3_star, df3_s, best, diag)


def _ep_1d(a: _AF, b: _AF, tau: _AF, eps: float, inverse: bool) -> _AF:
    ev = _chk_s(eps, "eps", 0.0, 0.5, "()")
    if 1.0 - ev >= 1.0:
        raise ValueError(f"eps too small for FP64 (1 - eps == 1): {eps!r}")
    sc = all(isinstance(v, _REAL_T) and not isinstance(v, (bool, np.bool_)) for v in (a, b, tau))
    aa, ba, ta = np.broadcast_arrays(_chk_f64(a, "m0"), _chk_f64(b, "p"), _chk_f64(tau, "tau"))
    if bool(np.any((aa < 0.0) | (aa > 1.0) | (ba < 0.0) | (ba > 1.0))):
        raise ValueError("EP probabilities must lie in [0, 1]")
    if bool(np.any(ta <= 0.0 if inverse else ta < 0.0)):
        raise ValueError("Invalid tau for Bernoulli-EP mapping")
    ac, bc = np.clip(aa, ev, 1.0 - ev), np.clip(ba, ev, 1.0 - ev)
    la, lb = np.log(ac) - np.log1p(-ac), np.log(bc) - np.log1p(-bc)
    with np.errstate(over="ignore", under="ignore"):
        xf = np.where(ta == 0.0, la, lb + (la - lb) / (1.0 + ta))
        x = (lb + (lb - la) / ta) if inverse else xf
        pos = x >= 0.0
        ex = np.exp(np.where(pos, -x, x))
        out = np.where(pos, 1.0 / (1.0 + ex), ex / (1.0 + ex))
    out = np.clip(out, ev, 1.0 - ev) if inverse else out
    return float(out.item()) if sc else out


def ep_1d_forward_moment_np(m0: _AF, q_target: _AF, tau: _AF = 2.0, *, eps: float = 1e-12) -> _AF:
    """Exact 1-D Bernoulli-EP forward map: `logit(m) = (logit(m0) + tau*logit(q)) / (1 + tau)`."""
    return _ep_1d(m0, q_target, tau, eps, False)


def post_ep_inverse_logit_target_np(
    m0: _AF, m_target: _AF, tau: _AF = 2.0, *, eps: float = 1e-12
) -> _AF:
    """Exact 1-D Bernoulli-EP inverse target: `logit(q) = ((1+tau)*logit(m*) - logit(m0)) / tau`."""
    return _ep_1d(m0, m_target, tau, eps, True)


def ep_multievent_jacobian_np(
    cov: _Arr, mu: _Arr, tau: _AF = 2.0, *, min_var: float = 1.0e-15
) -> _Arr:
    """Correlated multi-event EP Jacobian `(I + C @ diag(tau) @ D^-1)^-1 @ (C @ diag(tau))`."""
    c_mat, mu_v = _chk_f64(cov, "cov", 2), _chk_f64(mu, "mu", 1)
    min_v, k = _chk_s(min_var, "min_var", 0.0, op="(]"), mu_v.shape[0]
    if c_mat.shape != (k, k) or bool(np.any((mu_v < 0.0) | (mu_v > 1.0))):
        raise ValueError("Invalid cov shape or mu out of [0, 1]")
    is_st = isinstance(tau, _REAL_T) and not isinstance(tau, (bool, np.bool_))
    t_v = np.full(k, _chk_s(tau, "tau", 0.0)) if is_st else _chk_f64(tau, "tau", 1)
    if t_v.shape != (k,) or bool(np.any(t_v < 0.0)):
        raise ValueError("tau must be non-negative scalar or length K")
    out, c_scale = np.zeros((k, k), dtype=np.float64), float(np.max(np.abs(c_mat)))
    if c_scale == 0.0:
        return out
    if float(np.max(np.abs((c_s := c_mat / c_scale) - c_s.T))) > 1.0e-8:
        raise ValueError("cov must be symmetric")
    c_sym_s = 0.5 * (c_s + c_s.T)
    ev_f = np.linalg.eigvalsh(c_sym_s)
    if float(ev_f[0]) < -1.0e-7 * max(1.0, float(np.max(np.abs(ev_f)))):
        raise ValueError(f"cov is indefinite: min_eig={ev_f[0] * c_scale:.3e}")
    d_var = mu_v * (1.0 - mu_v)
    idx = np.flatnonzero((d_var > min_v) & (np.diag(c_sym_s) > 0.0))
    if idx.size == 0 or not bool(np.any(t_v[idx] > 0.0)):
        return out
    s_v, c_sub = np.sqrt(d_var[idx]), c_sym_s[np.ix_(idx, idx)]
    sub_sc = float(np.max(np.abs(c_sub)))
    with np.errstate(over="ignore", under="ignore"):
        r_raw = ((c_sub / sub_sc) / s_v[:, None]) / s_v[None, :]
    if not bool(np.all(np.isfinite(r_raw))):
        raise ValueError("Normalized covariance overflowed FP64")
    ev0, ec0 = np.linalg.eigh(0.5 * (r_raw + r_raw.T))
    keep0 = ev0 > 1.0e-14 * max(0.0, float(ev0[-1]))
    f_cur, t_a, m = ec0[:, keep0] * np.sqrt(ev0[keep0])[None, :], t_v[idx], idx.size
    pos_idx = np.flatnonzero(t_a > 0.0)
    lt_all = np.log(t_a[pos_idx]) + (math.log(c_scale) + math.log(sub_sc))
    order = np.argsort(-lt_all)
    s_idx, s_lt, j_r, pos = pos_idx[order], lt_all[order], np.zeros((m, m), dtype=np.float64), 0
    with np.errstate(over="ignore", under="ignore"):
        while pos < s_idx.size:
            end = pos + 1
            while end < s_idx.size and float(s_lt[pos]) - float(s_lt[end]) <= 14.0:
                end += 1
            b_idx, lt_b, pos = s_idx[pos:end], s_lt[pos:end], end
            l_m, t_r, f_b = float(lt_b[0]), np.exp(lt_b - float(lt_b[0])), f_cur[b_idx, :]
            if (f_sc := float(np.max(np.abs(f_b)))) <= 0.0:
                continue
            fb_s = f_b / f_sc
            g0 = fb_s.T @ (t_r[:, None] * fb_s)
            ev_g, q_mat = np.linalg.eigh(0.5 * (g0 + g0.T))
            lam = np.maximum(0.0, ev_g)
            pos_l, lf = lam > 1.0e-14 * max(0.0, float(lam[-1])), math.log(f_sc)
            log_el = np.where(pos_l, l_m + 2.0 * lf + np.log(np.where(pos_l, lam, 1.0)), -math.inf)
            p_el = log_el >= 0.0
            ex_el = np.exp(np.where(p_el, -log_el, log_el))
            sig_neg = np.where(p_el, ex_el / (1.0 + ex_el), 1.0 / (1.0 + ex_el))
            row_n, fq0 = np.max(np.abs(f_cur), axis=1, keepdims=True), f_cur @ q_mat
            fq = np.where((~pos_l)[None, :] & (np.abs(fq0) <= 1.0e-13 * row_n), 0.0, fq0)
            c_sc = np.max(np.abs(fq), axis=0)
            ok = pos_l & (c_sc > 0.0)
            c_ok, lam_ok = np.where(ok, c_sc, 1.0), np.where(ok, lam, 1.0)
            lc_p = np.log(c_ok) - lf - np.log(lam_ok) - np.log1p(ex_el)
            lc_n = np.log(c_ok) + l_m + lf - np.log1p(ex_el)
            sc_c = np.where(ok, np.exp(np.where(ok, np.where(p_el, lc_p, lc_n), -math.inf)), 0.0)
            w_mat = ((fq / c_ok[None, :]) * sc_c[None, :]) @ (q_mat.T @ (fb_s.T * t_r[None, :]))
            e_b = np.zeros((b_idx.size, m), dtype=np.float64)
            e_b[np.arange(b_idx.size), b_idx] = 1.0
            j_r, f_cur = j_r + w_mat @ (e_b - j_r[b_idx, :]), fq * np.sqrt(sig_neg)[None, :]
        j_sub = (s_v[:, None] * j_r) * s_v[None, :]
        j_sub = 0.5 * (j_sub + j_sub.T) if bool(np.all(t_a == t_a[0])) else j_sub
    if not bool(np.all(np.isfinite(j_sub))):
        raise ValueError("EP Jacobian overflowed FP64")
    out[np.ix_(idx, idx)] = j_sub
    return out


@dataclass(frozen=True, slots=True)
class VerifiedActionTiltResult:
    """Action-space sign-gated exponential distillation target & Theorem #234 bound (§3.5-3.7)."""

    q_full: _Arr
    q_s: _Arr
    pi_s: _Arr
    r_s: _Arr
    g_s: _Arr
    beta: float
    kl_full: float
    tv_full: float
    shortlist_mass: float
    tail_max_abs_err: float
    verified_lower_bound_full: float
    verified_lower_bound_s: float


def build_verified_action_tilt_target_np(
    pi_full: _Arr,
    shortlist_idx: _Arr,
    teacher_pi_s: _Arr,
    adv_lo_s: _Arr,
    adv_hi_s: _Arr,
    *,
    alpha: float = 0.5,
    clip_r: float = 2.0,
    eta: float = 1.0,
    max_kl: float = 0.05,
    max_tv: float = 0.15,
    q_hat_s: _Arr | None = None,
    eps_s: _Arr | None = None,
) -> VerifiedActionTiltResult:
    """Build sign-gated exponential tilt on shortlist `S` preserving unscored tail verbatim."""
    pi_raw = _chk_f64(pi_full, "pi_full", 1)
    if bool(np.any(pi_raw < 0.0)) or float(np.max(pi_raw)) > 1.0 + 1.0e-6:
        raise ValueError("pi_full must be non-negative probabilities in [0, 1]")
    if abs((pi_sum := float(np.sum(pi_raw))) - 1.0) > 1.0e-6:
        raise ValueError("pi_full must sum to 1")
    pi_n = pi_raw / pi_sum
    if _has_bool(shortlist_idx):
        raise TypeError("shortlist_idx must not contain bool")
    ir = np.asarray(shortlist_idx)
    if not np.issubdtype(ir.dtype, np.integer) or ir.ndim != 1 or ir.size == 0:
        raise ValueError("shortlist_idx must be non-empty 1D integers")
    idx = np.asarray(ir, dtype=np.int64)
    if int(np.min(idx)) < 0 or int(np.max(idx)) >= pi_n.shape[0] or np.unique(idx).size != idx.size:
        raise ValueError("shortlist_idx must be unique within pi_full bounds")
    m, t_raw = idx.shape[0], _chk_f64(teacher_pi_s, "teacher_pi_s", 1)
    lo_s, hi_s = _chk_f64(adv_lo_s, "adv_lo_s", 1), _chk_f64(adv_hi_s, "adv_hi_s", 1)
    if t_raw.shape != (m,) or lo_s.shape != (m,) or hi_s.shape != (m,):
        raise ValueError("Shortlist arrays must match shortlist_idx length")
    if bool(np.any(t_raw < 0.0)) or (t_max_v := float(np.max(t_raw))) <= 0.0:
        raise ValueError("teacher_pi_s must be non-negative with positive mass")
    if bool(np.any(lo_s > hi_s)):
        raise ValueError("adv_lo_s must be <= adv_hi_s")
    a_v, c_v = _chk_s(alpha, "alpha", 0.0, 1.0), _chk_s(clip_r, "clip_r", 0.0)
    e_v, kl_cap = _chk_s(eta, "eta", 0.0), _chk_s(max_kl, "max_kl", 0.0)
    tv_cap = _chk_s(max_tv, "max_tv", 0.0)
    q_hat = (0.5 * lo_s + 0.5 * hi_s) if q_hat_s is None else _chk_f64(q_hat_s, "q_hat_s", 1)
    eps_r = (0.5 * hi_s - 0.5 * lo_s) if eps_s is None else _chk_f64(eps_s, "eps_s", 1)
    if q_hat.shape != (m,) or eps_r.shape != (m,) or bool(np.any(eps_r < 0.0)):
        raise ValueError("q_hat_s and non-negative eps_s must match shortlist length")
    t_s, pi_sl = (t_sc := t_raw / t_max_v) / float(np.sum(t_sc)), pi_n[idx]
    s_mass = float(np.sum(pi_sl))
    pi_s = (pi_sl / s_mass) if s_mass > 0.0 else np.zeros(m, dtype=np.float64)
    supp = pi_s > 0.0
    if s_mass <= 0.0 or a_v == 1.0 or c_v == 0.0:
        r_s = np.zeros(m, dtype=np.float64)
    else:
        both = supp & (t_s > 0.0)
        log_r = np.log(np.where(both, t_s, 1.0)) - np.log(np.where(both, pi_s, 1.0))
        lr = np.where(both, log_r, np.where(supp & (t_s == 0.0), -math.inf, 0.0))
        r_s = np.where(supp, np.clip((1.0 - a_v) * lr, -c_v, c_v), 0.0)
    g_s = np.where(((r_s > 0.0) & (lo_s > 0.0)) | ((r_s < 0.0) & (hi_s < 0.0)), r_s, 0.0)
    g_max = float(np.max(np.abs(g_s[supp]))) if bool(np.any(supp)) else 0.0

    def _eval_t(tm: float) -> tuple[_Arr, float, float]:
        u_s = np.where(supp, tm * g_unit, -math.inf)
        qc, _, kl_s, _ = _exp_tilt(pi_s[None, :], u_s[None, :], supp[None, :])
        q1 = qc[0]
        return q1, s_mass * float(kl_s[0]), 0.5 * s_mass * float(np.sum(np.abs(q1 - pi_s)))

    beta_s, q_s, kl_f, tv_f = 0.0, pi_s.copy(), 0.0, 0.0
    if s_mass > 0.0 and g_max > 0.0 and e_v > 0.0 and kl_cap > 0.0 and tv_cap > 0.0:
        g_unit, log_eg = g_s / g_max, math.log(e_v) + math.log(g_max)
        log_hi = min(690.0, log_eg)
        q_hi, kl_hi, tv_hi = _eval_t(math.exp(log_hi))
        if kl_hi <= kl_cap and tv_hi <= tv_cap:
            beta_s, q_s, kl_f, tv_f = 1.0, q_hi, kl_hi, tv_hi
        else:
            log_lo = min(-700.0, log_hi - 40.0)
            _, kl_0, tv_0 = _eval_t(math.exp(log_lo))
            if kl_0 <= kl_cap and tv_0 <= tv_cap:
                for _ in range(64):
                    mid = 0.5 * (log_lo + log_hi)
                    _, km, tm = _eval_t(math.exp(mid))
                    if km <= kl_cap and tm <= tv_cap:
                        log_lo = mid
                    else:
                        log_hi = mid
                if (beta_s := min(1.0, math.exp(log_lo - log_eg))) > 0.0:
                    q_s, kl_f, tv_f = _eval_t(math.exp(log_lo))
    q_full, t_mask = pi_n.copy(), np.ones(pi_n.shape[0], dtype=bool)
    t_mask[idx] = False
    if s_mass > 0.0:
        q_full[idx] = s_mass * q_s
    t_err = float(np.max(np.abs(q_full[t_mask] - pi_n[t_mask]))) if bool(np.any(t_mask)) else 0.0
    diff_s = q_s - pi_s
    with np.errstate(over="ignore", under="ignore"):
        lb_s = float(np.dot(diff_s, q_hat)) - float(np.dot(np.abs(diff_s), eps_r))
        lb_f = s_mass * lb_s
    if not (math.isfinite(lb_s) and math.isfinite(lb_f)):
        raise ValueError("Theorem #234 lower bound overflowed FP64")
    r5 = (q_full, q_s, pi_s, r_s, g_s)
    return VerifiedActionTiltResult(*r5, beta_s, kl_f, tv_f, s_mass, t_err, lb_f, lb_s)


@dataclass(frozen=True, slots=True)
class PlacementFlowF4:
    """Exact South-4 final-fourth partition `F_4 = N_4 - E_4 + D_23 + R` (§1.1, Theorem #218)."""

    n_s4_4th: float
    n_escaped_4th: float
    n_stayed_4th: float
    n_s4_23_to_4th: float
    n_other_4th: float
    n_games: float
    f4_total: float
    f4_rate: float
    escape_rate: float
    collapse_23_rate: float
    raw_avoid4_pl120: float
    pl120_per_1pp_entry_reduction: float
    delta_components: tuple[float, float, float, float] | None = None
    delta_f4: float | None = None
    raw_avoid4_delta_pl120: float | None = None
    delta_collapse_23_pp: float | None = None


def decompose_placement_flow_f4_np(
    n_s4_4th: float,
    n_escaped_4th: float,
    n_s4_23_to_4th: float,
    n_other_4th: float,
    n_games: float,
    *,
    n_s4_23_entries: float | None = None,
    baseline: PlacementFlowF4 | None = None,
) -> PlacementFlowF4:
    """Decompose final-fourth counts via `F_4 = N_4 - E_4 + D_23 + R` and raw Avoid4 PL120."""
    if baseline is not None and not isinstance(baseline, PlacementFlowF4):
        raise TypeError("baseline must be PlacementFlowF4 or None")
    ng = _chk_s(n_games, "n_games", 0.0, op="(]")
    n4 = _chk_s(n_s4_4th, "n_s4_4th", 0.0, ng)
    e4, rem = _chk_s(n_escaped_4th, "n_escaped_4th", 0.0, n4), ng - n4
    d23 = _chk_s(n_s4_23_to_4th, "n_s4_23_to_4th", 0.0, rem)
    e23 = None if n_s4_23_entries is None else _chk_s(n_s4_23_entries, "e23", d23, rem)
    oth = _chk_s(n_other_4th, "n_other_4th", 0.0, rem - (d23 if e23 is None else e23))
    coll = (d23 / e23) if (e23 is not None and e23 > 0.0) else math.nan
    stayed, f4 = n4 - e4, (n4 - e4) + d23 + oth
    if f4 > ng:
        raise ValueError(f"Total fourths f4={f4} exceeded n_games={ng}")
    f4_r, esc = f4 / ng, (e4 / n4) if n4 > 0.0 else math.nan
    val_1pp = (1.2 * (1.0 - esc)) if math.isfinite(esc) else math.nan
    c6, m6 = (n4, e4, stayed, d23, oth, ng), (f4, f4_r, esc, coll, -120.0 * f4_r, val_1pp)
    if baseline is None:
        return PlacementFlowF4(*c6, *m6)
    dn4, de4 = n4 - baseline.n_s4_4th, e4 - baseline.n_escaped_4th
    dd23, doth = d23 - baseline.n_s4_23_to_4th, oth - baseline.n_other_4th
    df4 = f4 - baseline.f4_total
    a4_d = -120.0 * ((df4 / ng) if ng == baseline.n_games else (f4_r - baseline.f4_rate))
    ok_c = math.isfinite(coll) and math.isfinite(baseline.collapse_23_rate)
    d_c = 100.0 * (coll - baseline.collapse_23_rate) if ok_c else math.nan
    return PlacementFlowF4(*c6, *m6, (dn4, de4, dd23, doth), df4, a4_d, d_c)


@dataclass(frozen=True, slots=True)
class PhaseSwitchDecomp:
    """Exact two-phase policy-switch attribution `J_11 - J_00 = G_pre + G_late` (§1.3, #219)."""

    g_pre: float
    g_late: float
    total_gain: float
    interaction: float
    identity_abs_err: float


def decompose_phase_switch_np(j00: float, j10: float, j01: float, j11: float) -> PhaseSwitchDecomp:
    """Decompose `J_11 - J_00` into exact pre-South-4 and South-4 phase gains (§1.3, #219)."""
    v00, v10 = _chk_s(j00, "j00"), _chk_s(j10, "j10")
    v01, v11 = _chk_s(j01, "j01"), _chk_s(j11, "j11")
    d10, d11_01, d01, d11_10 = v10 - v00, v11 - v01, v01 - v00, v11 - v10
    g_p, g_l = 0.5 * d10 + 0.5 * d11_01, 0.5 * d01 + 0.5 * d11_10
    tot, inter = v11 - v00, d11_01 - d10
    err = abs((g_p + g_l) - tot)
    if not all(math.isfinite(x) for x in (g_p, g_l, tot, inter, err)):
        raise ValueError("Phase-switch decomposition overflowed FP64")
    return PhaseSwitchDecomp(g_p, g_l, tot, inter, err)
