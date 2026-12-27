"""Wave-130D verified zero-parameter breakthroughs in pure FP64 NumPy.

Pure FP64 NumPy (zero JAX/Torch/GPU/TPU/SciPy) implementation of:
1. Conflict-free GRPD + TRRD + top-K vOPD distillation (arXiv:2608.24696, 2602.22495, 2605.07865).
2. 100%-reuse SySRs-CV + Maurer-Pontil Paired-EB BAI (arXiv:2606.07726, 2612.38991, 2612.10605).
3. 4-player constant-sum margin gate, GGSE mix & Herfindahl index (arXiv:2611.25981, 2601.17131).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

__all__ = [
    "NUM_OPPONENT_SEATS",
    "GrpdDistillResult",
    "MarginGateResult",
    "SysrsBaiResult",
    "certify_constant_sum_margin_gate_np",
    "compute_grpd_trrd_vopd_targets_np",
    "compute_herfindahl_index_np",
    "compute_sysrs_schedule_np",
    "run_sysrs_cv_crn_bai_np",
]

NUM_OPPONENT_SEATS, _I64_MAX = 3, int(np.iinfo(np.int64).max)
_INF, _PROB_TOL, _REAL_T = math.inf, 1.0e-6, (int, float, np.integer, np.floating)
_EXPM1_C: tuple[float, ...] = tuple(1.0 / math.factorial(k) for k in range(12, 1, -1))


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


def _real_f64(
    arr: object, name: str, nd: int, mask: np.ndarray | None = None, *, finite: bool = True
) -> np.ndarray:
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
    if mask is not None:
        if out.shape != mask.shape or (finite and not bool(np.all(np.isfinite(out[mask])))):
            raise ValueError(f"{name} must match {mask.shape} and be finite on legal slots")
        return np.where(mask, out, 0.0)
    if out.ndim != nd or (finite and not bool(np.all(np.isfinite(out)))):
        raise ValueError(f"{name} must be finite {nd}D array, got shape {out.shape}")
    return out


def _validate_prob(arr: object, name: str, mask: np.ndarray | None = None) -> np.ndarray:
    if mask is None:
        p = _real_f64(arr, name, 1)
        with np.errstate(over="ignore"):
            tot = float(np.sum(p)) if p.size else 0.0
        bad = p.size < 1 or bool(np.any(p < 0.0)) or not math.isfinite(tot)
        if bad or abs(tot - 1.0) > _PROB_TOL:
            raise ValueError(f"{name} must be non-empty >= 0 summing to 1, got {tot:.12g}")
        out = p.copy() if tot == 1.0 else np.asarray(p / tot, dtype=np.float64)
        if not bool(np.any(out > 0.0)):
            raise ValueError(f"{name} has empty positive support")
        return out
    p = _real_f64(arr, name, 2, mask)
    with np.errstate(over="ignore"):
        tots = np.sum(p, axis=1)
    bad = bool(np.any(p[mask] < 0.0)) or not bool(np.all(np.isfinite(tots)))
    if bad or bool(np.any(np.abs(tots - 1.0) > _PROB_TOL)):
        raise ValueError(f"{name} rows must be >= 0 and sum to 1 over legal_mask")
    if bool(np.any(need := tots != 1.0)):
        p = np.where(need[:, None], p / tots[:, None], p)
    if not bool(np.all(np.any(p > 0.0, axis=1))):
        raise ValueError(f"{name} has a row with empty positive legal support")
    return p


def _mean_safe(vals: np.ndarray) -> float:
    if vals.size == 0:
        return 0.0
    if not bool(np.all(np.isfinite(vals))):
        with np.errstate(invalid="ignore"):
            return float(np.mean(vals))
    return 0.0 if (sc := float(np.max(np.abs(vals)))) == 0.0 else float(np.mean(vals / sc)) * sc


def _col_mean_safe(mat: np.ndarray) -> np.ndarray:
    sc = np.max(np.abs(mat), axis=0)
    nz = sc > 0.0
    m = np.mean(mat / np.where(nz, sc, 1.0)[None, :], axis=0) * sc
    return np.asarray(np.where(nz, m, 0.0), dtype=np.float64)


def _safe_wsum(w: np.ndarray, v: np.ndarray) -> float:
    if w.size == 0 or not bool(np.any(w != 0.0)) or (sc := float(np.max(np.abs(v)))) == 0.0:
        return 0.0
    with np.errstate(over="ignore", under="ignore"):
        out = float(np.multiply(float(np.dot(w, v / sc)), sc))
    if not math.isfinite(out):
        raise ValueError("weighted sum overflowed FP64")
    return out


def _kl_terms_from_trrd(ps: np.ndarray, pt: np.ndarray, r: np.ndarray, alpha: float) -> np.ndarray:
    """Vectorized exact p*(exp(r) - 1 - r) >= 0 without overflow or subnormal division."""
    pos, sm = ps > 0.0, (ps > 0.0) & (np.abs(r) < 0.25)
    rs, acc = np.where(sm, r, 0.0), np.zeros_like(r)
    for coef in _EXPM1_C:
        acc = acc * rs + coef
    with np.errstate(under="ignore"):
        t_sm = np.maximum(0.0, ps * (rs * rs) * acc)
        t_lg = np.maximum(0.0, (1.0 - alpha) * (pt - ps) - ps * np.where(pos, r, 0.0))
    return np.asarray(np.where(pos, np.where(sm, t_sm, t_lg), (1.0 - alpha) * pt))


def _tilt_and_rkl_row(p_s: np.ndarray, g_row: np.ndarray, lam_f: float) -> tuple[np.ndarray, float]:
    """Compute q proportional to p_s * exp(lam_f * g_row) and exact D_KL(p_s || q) >= 0."""
    if p_s.size <= 1 or lam_f == 0.0:
        return p_s.copy(), 0.0
    g_max, g_min = float(np.max(g_row)), float(np.min(g_row))
    if g_max == g_min:
        return p_s.copy(), 0.0
    v = g_row - g_max
    with np.errstate(over="ignore", under="ignore"):
        lam_span = float(np.multiply(lam_f, g_max - g_min))
    if math.isfinite(lam_span) and lam_span < 0.5:
        d = lam_f * v
        x = d - float(np.dot(p_s, d))
        x -= float(np.dot(p_s, x))
        sm = np.abs(x) < 0.25
        xs, xb, acc = np.where(sm, x, 0.0), np.where(sm, 0.0, x), np.zeros_like(x)
        for coef in _EXPM1_C:
            acc = acc * xs + coef
        hx = np.where(sm, xs * xs * acc, np.maximum(0.0, np.expm1(xb) - xb))
        raw = p_s * (1.0 + np.expm1(x))
        kl = max(0.0, math.log1p(max(0.0, float(np.sum(p_s * hx)))))
        return np.asarray(raw / float(np.sum(raw)), dtype=np.float64), kl
    log_p, is_max = np.log(p_s), v == 0.0
    with np.errstate(over="ignore", under="ignore"):
        lu = np.where(is_max, log_p, log_p + np.where(is_max, 0.0, lam_f * v))
    lu_m = float(np.max(lu))
    act = (lu_s := lu - lu_m) > -745.0
    eu = np.where(act, np.exp(np.where(act, lu_s, 0.0)), 0.0)
    se = float(np.sum(eu))
    neg_mv = max(0.0, -float(np.dot(p_s, v)))
    with np.errstate(over="ignore", under="ignore"):
        kl = max(0.0, (lu_m + math.log(se)) + float(np.multiply(lam_f, neg_mv)))
    return np.asarray(eu / se, dtype=np.float64), kl


@dataclass(frozen=True, slots=True)
class GrpdDistillResult:
    """Outputs of conflict-free GRPD + TRRD + vOPD distillation target construction."""

    pi_gated: np.ndarray
    r_trrd: np.ndarray
    g_grpd: np.ndarray
    conflict_zeroed_frac: float
    aligned_frac: float
    kl_student_to_gated: float
    expected_adv_gain_gated: float
    expected_adv_gain_raw_teacher: float
    vopd_kl_baseline: np.ndarray


def compute_grpd_trrd_vopd_targets_np(
    pi_student: np.ndarray,
    pi_teacher: np.ndarray,
    adv_hat: np.ndarray,
    legal_mask: np.ndarray | None = None,
    trrd_alpha: float = 0.5,
    clip_log_ratio: float = 2.0,
    *,
    lam: float = 1.0,
    vopd_top_k: int = 4,
) -> GrpdDistillResult:
    """Compute conflict-free GRPD + TRRD + vOPD targets in pure FP64 NumPy.

    `conflict_zeroed_frac` and `aligned_frac` count over non-zero-advantage, non-zero-push
    entries (`adv_hat != 0` & `clip(r_trrd) != 0`). `vopd_kl_baseline` is the log-safe
    coarse-grained `(top-K, tail)` chain-rule KL lower bound in `[0, D_KL(pi_s || pi_mix)]`.
    """
    raw_s = _real_f64(pi_student, "pi_student", 2, finite=False)
    if min(raw_s.shape) < 1:
        raise ValueError(f"pi_student must be non-empty 2D [N, A], got {raw_s.shape}")
    n_rows, n_act = int(raw_s.shape[0]), int(raw_s.shape[1])
    if legal_mask is None:
        mask = np.ones((n_rows, n_act), dtype=bool)
    else:
        mask = np.asarray(legal_mask)
        if mask.dtype != np.bool_:
            raise TypeError(f"legal_mask must have bool dtype, got {mask.dtype}")
        if mask.shape != (n_rows, n_act) or not bool(np.all(np.any(mask, axis=1))):
            raise ValueError(f"legal_mask shape {mask.shape} invalid or has empty legal row")
    pi_s = _validate_prob(pi_student, "pi_student", mask)
    pi_t = _validate_prob(pi_teacher, "pi_teacher", mask)
    adv = _real_f64(adv_hat, "adv_hat", 2, mask)
    alpha = _chk_f(trrd_alpha, "trrd_alpha", 0.0, 1.0, "(]")
    c_clip = _chk_f(clip_log_ratio, "clip_log_ratio", 0.0, op="(]")
    lam_f, top_k = _chk_f(lam, "lam", 0.0), _chk_int(vopd_top_k, "vopd_top_k", 1)

    active, r_trrd = mask & (pi_s > 0.0), np.zeros((n_rows, n_act), dtype=np.float64)
    log_a, log_1ma = math.log(alpha), -_INF if alpha == 1.0 else math.log1p(-alpha)
    if alpha < 1.0:
        t_pos = active & (pi_t > 0.0)
        r_trrd[active & (pi_t == 0.0)] = log_a
        if bool(np.any(t_pos)):
            ps_p, pt_p = pi_s[t_pos], pi_t[t_pos]
            diff = (1.0 - alpha) * (pt_p - ps_p)
            near = (ps_p > 1.0e-300) & (np.abs(diff) < 0.5 * ps_p)
            r_near = np.log1p(np.where(near, diff / np.where(near, ps_p, 1.0), 0.0))
            r_far = np.logaddexp(log_a, log_1ma + np.log(pt_p) - np.log(ps_p))
            r_trrd[t_pos] = np.where(near, r_near, r_far)

    r_clip = np.where(active, np.clip(r_trrd, -c_clip, c_clip), 0.0)
    signed_r = np.where(active, np.sign(adv), 0.0) * r_clip
    g_grpd = np.where(signed_r > 0.0, r_clip, 0.0)
    n_push = int(np.count_nonzero(active & (r_clip != 0.0) & (adv != 0.0)))
    c_frac = float(np.count_nonzero(active & (signed_r < 0.0))) / n_push if n_push else 0.0
    a_frac = float(np.count_nonzero(active & (signed_r > 0.0))) / n_push if n_push else 0.0

    pi_gated = np.zeros((n_rows, n_act), dtype=np.float64)
    vopd_base = np.zeros((n_rows,), dtype=np.float64)
    kl_rows, gg_rows, gt_rows = np.zeros(n_rows), np.zeros(n_rows), np.zeros(n_rows)
    for i in range(n_rows):
        si = active[i]
        pi_gated[i, si], kl_rows[i] = _tilt_and_rkl_row(pi_s[i, si], g_grpd[i, si], lam_f)
        leg = np.flatnonzero(mask[i])
        order = np.argsort(-pi_s[i, leg], kind="stable")
        k_use = min(top_k, int(leg.size))
        top, rest = leg[order[:k_use]], leg[order[k_use:]]
        b_kl = float(np.sum(_kl_terms_from_trrd(pi_s[i, top], pi_t[i, top], r_trrd[i, top], alpha)))
        if rest.size > 0:
            p_tl, t_tl = float(np.sum(pi_s[i, rest])), float(np.sum(pi_t[i, rest]))
            if p_tl > 0.0:
                if alpha == 1.0:
                    r_tl = 0.0
                elif t_tl == 0.0:
                    r_tl = log_a
                elif p_tl > 1.0e-300 and abs((1.0 - alpha) * (t_tl - p_tl)) < 0.5 * p_tl:
                    r_tl = math.log1p((1.0 - alpha) * (t_tl - p_tl) / p_tl)
                else:
                    r_tl = float(np.logaddexp(log_a, log_1ma + math.log(t_tl) - math.log(p_tl)))
                a_p, a_t, a_r = np.array([p_tl]), np.array([t_tl]), np.array([r_tl])
                b_kl += float(_kl_terms_from_trrd(a_p, a_t, a_r, alpha)[0])
            elif t_tl > 0.0:
                b_kl += (1.0 - alpha) * t_tl
        vopd_base[i] = max(0.0, b_kl)
        adv_l = adv[i, leg]
        gg_rows[i] = _safe_wsum(pi_gated[i, leg] - pi_s[i, leg], adv_l)
        gt_rows[i] = _safe_wsum(pi_t[i, leg] - pi_s[i, leg], adv_l)

    kl_m, gg_m, gt_m = _mean_safe(kl_rows), _mean_safe(gg_rows), _mean_safe(gt_rows)
    return GrpdDistillResult(pi_gated, r_trrd, g_grpd, c_frac, a_frac, kl_m, gg_m, gt_m, vopd_base)


def _harm_frac(lo: int, hi: int) -> Fraction:
    if lo >= hi:
        return Fraction(0, 1)
    if hi - lo == 1:
        return Fraction(1, lo)
    mid = (lo + hi) // 2
    return _harm_frac(lo, mid) + _harm_frac(mid, hi)


def compute_sysrs_schedule_np(n_arms: int, total_budget: int) -> np.ndarray:
    """Compute exact SySRs cumulative per-arm CRN world schedule (arXiv:2606.07726 Alg. 1)."""
    m = _chk_int(n_arms, "n_arms", 2, _I64_MAX)
    budget = _chk_int(total_budget, "total_budget", m, _I64_MAX)
    n_ph, log_bar, sched = m - 1, Fraction(1, 2) + _harm_frac(2, m + 1), []
    for r in range(n_ph):
        n_r = max(1, math.ceil(Fraction(budget - m, m - r) / log_bar))
        sched.append(max(n_r, sched[-1]) if sched else n_r)
    cost = sum(sched) + sched[-1]
    while cost > budget:
        for idx in range(n_ph - 1, -1, -1):
            if sched[idx] > (1 if idx == 0 else sched[idx - 1]):
                sched[idx] -= 1
                cost -= 2 if idx == n_ph - 1 else 1
                break
        else:
            break
    if (rem := budget - cost) >= 2:
        sched[-1], rem = sched[-1] + rem // 2, rem % 2
    if rem == 1 and n_ph >= 2:
        for idx in range(n_ph - 2, -1, -1):
            if sched[idx] < sched[idx + 1]:
                sched[idx] += 1
                break
    if any(v > _I64_MAX for v in sched):
        raise ValueError("SySRs schedule entry exceeds int64 range")
    return np.asarray(sched, dtype=np.int64)


def _loo_pooled_beta(y_sub: np.ndarray, c_sub: np.ndarray, beta_max: float = 10.0) -> np.ndarray:
    """Bit-exact F_{-s}-measurable leave-one-out pooled paired-difference OLS slope."""
    if (n_w := int(y_sub.shape[0])) < 5 or beta_max == 0.0:
        return np.zeros((n_w,), dtype=np.float64)
    out, grid = np.zeros((n_w,), dtype=np.float64), np.arange(n_w, dtype=np.intp)
    for start in range(0, n_w, 64):
        end = min(n_w, start + 64)
        mask_c = grid[None, :] != np.arange(start, end, dtype=np.intp)[:, None]
        idx = np.broadcast_to(grid[None, :], (end - start, n_w))[mask_c].reshape(-1, n_w - 1)
        ym, cm = y_sub[idx], c_sub[idx]
        sy, sc = np.max(np.abs(ym), axis=(1, 2)), np.max(np.abs(cm), axis=(1, 2))
        nz = (sy > 0.0) & (sc > 0.0)
        yu, cu = (
            ym / np.where(nz, sy, 1.0)[:, None, None],
            cm / np.where(nz, sc, 1.0)[:, None, None],
        )
        dy, dc = yu - np.mean(yu, axis=2, keepdims=True), cu - np.mean(cu, axis=2, keepdims=True)
        du, dv = dy - np.mean(dy, axis=1, keepdims=True), dc - np.mean(dc, axis=1, keepdims=True)
        s_yc, s_cc = np.sum(du * dv, axis=(1, 2)), np.sum(dv * dv, axis=(1, 2))
        ok = nz & (s_cc > 1.0e-24) & (s_cc > 1.0e-10 * np.sum(dc * dc, axis=(1, 2))) & (s_yc != 0.0)
        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            raw = np.where(ok, (s_yc / np.where(ok, s_cc, 1.0)) * (sy / np.where(nz, sc, 1.0)), 0.0)
            out[start:end] = np.where(np.isnan(raw), 0.0, np.clip(raw, -beta_max, beta_max))
    return out


def _paired_diff_stats(za: np.ndarray, zb: np.ndarray) -> tuple[float, float, float]:
    n_w, sc = int(za.size), max(float(np.max(np.abs(za))), float(np.max(np.abs(zb))))
    if sc == 0.0:
        return 0.0, 0.0, 0.0
    mu_u = float(np.mean(du := (za / sc) - (zb / sc)))
    with np.errstate(over="ignore", under="ignore"):
        gap = float(np.multiply(mu_u, sc))
    if n_w < 2 or (dm := float(np.max(np.abs(dev := du - mu_u)))) == 0.0:
        return gap, 0.0, 0.0
    sd_u = dm * math.sqrt(float(np.sum((dev / dm) ** 2)) / float(n_w - 1))
    with np.errstate(over="ignore", under="ignore"):
        return gap, float(np.multiply(sd_u, sc)), float(np.multiply(sd_u / math.sqrt(n_w), sc))


@dataclass(frozen=True, slots=True)
class SysrsBaiResult:
    """Outputs of 100%-reuse Synchronized Successive Rejects with CV and Paired-EB."""

    best_arm: int
    schedule: np.ndarray
    elim_order: tuple[int, ...]
    rollouts_used: int
    early_stopped: bool
    final_pair_worlds: int
    final_means: np.ndarray
    final_paired_se: float


def run_sysrs_cv_crn_bai_np(
    rollout_payoffs: np.ndarray,
    *,
    total_budget: int = 64,
    cv_preds: np.ndarray | None = None,
    cv_means: np.ndarray | None = None,
    beta_cv: float | np.ndarray | None = None,
    eb_delta: float | None = 0.05,
    payoff_range: float | None = None,
    cv_range: float | None = None,
    cv_already_centered: bool = False,
    beta_max: float = 10.0,
    enable_early_stop: bool = True,
) -> SysrsBaiResult:
    """Run 100%-reuse SySRs-CV + certified Maurer-Pontil Paired-EB on CRN payoffs.

    Paired-EB runs ONLY when `enable_early_stop=True`, `eb_delta in (0, 1)`,
    `payoff_range > 0`, AND either `cv_preds is None` OR (`beta_cv` fixed + `cv_range > 0`
    + exact CV mean via `cv_means` or `cv_already_centered=True`). Disabled otherwise.
    """
    y_mat = _real_f64(rollout_payoffs, "rollout_payoffs", 2)
    w_max, m = int(y_mat.shape[0]), int(y_mat.shape[1])
    if m < 2:
        raise ValueError(f"rollout_payoffs must have >= 2 arms, got M={m}")
    schedule = compute_sysrs_schedule_np(m, total_budget)
    if w_max < int(schedule[-1]):
        raise ValueError(f"W_max={w_max} < required final worlds {int(schedule[-1])}")
    delta = None if eb_delta is None else _chk_f(eb_delta, "eb_delta", 0.0, 1.0, "()")
    if not isinstance(enable_early_stop, (bool, np.bool_)) or not isinstance(
        cv_already_centered, (bool, np.bool_)
    ):
        raise TypeError("enable_early_stop and cv_already_centered must be bool")
    early_ok, already_cen = bool(enable_early_stop), bool(cv_already_centered)
    r_y = None if payoff_range is None else _chk_f(payoff_range, "payoff_range", 0.0, op="(]")
    r_c = None if cv_range is None else _chk_f(cv_range, "cv_range", 0.0, op="(]")
    b_cap = _chk_f(beta_max, "beta_max", 0.0)

    c_cen, b_fix = None, None
    if cv_preds is not None:
        c_raw = _real_f64(cv_preds, "cv_preds", 2)
        if c_raw.shape[1] != m or c_raw.shape[0] < w_max:
            raise ValueError(f"cv_preds shape {c_raw.shape} incompatible with ({w_max}, {m})")
        if cv_means is not None and already_cen:
            raise ValueError("Cannot specify both cv_means and cv_already_centered=True")
        with np.errstate(over="ignore", under="ignore"):
            if cv_means is not None:
                if (cm := _real_f64(cv_means, "cv_means", 1)).shape != (m,):
                    raise ValueError(f"cv_means shape {cm.shape} != ({m},)")
                c_cen = c_raw[:w_max] - cm[None, :]
            elif already_cen:
                c_cen = c_raw[:w_max]
            elif c_raw.shape[0] > w_max:
                c_cen = c_raw[:w_max] - _col_mean_safe(c_raw[w_max:])[None, :]
            else:
                raise ValueError(
                    "cv_preds requires cv_means, W_cv > W_max, or cv_already_centered=True"
                )
        if not bool(np.all(np.isfinite(c_cen))):
            raise ValueError("centered cv_preds overflowed FP64")
        if beta_cv is not None:
            if isinstance(beta_cv, (bool, np.bool_)):
                raise TypeError("beta_cv must not be bool")
            if isinstance(beta_cv, _REAL_T):
                b_fix = np.full((m,), _chk_f(beta_cv, "beta_cv"), dtype=np.float64)
            elif (b_fix := _real_f64(beta_cv, "beta_cv", 1)).shape != (m,):
                raise ValueError(f"beta_cv shape {b_fix.shape} != ({m},)")
    elif cv_means is not None or beta_cv is not None or r_c is not None or already_cen:
        raise ValueError("cv_means, beta_cv, cv_range, and cv_already_centered require cv_preds")

    cv_eb_ok = b_fix is not None and r_c is not None and (cv_means is not None or already_cen)
    eb_ok = early_ok and delta is not None and r_y is not None and (c_cen is None or cv_eb_ok)
    lam_eb = math.log(float(2 * m * (m - 1) * max(1, m - 2)) / delta) if (eb_ok and delta) else 0.0

    active, elim, f_means = list(range(m)), [], np.zeros((m,), dtype=np.float64)
    used, n_prev, early, f_worlds, f_se = 0, 0, False, int(schedule[-1]), 0.0
    for phase in range(m - 1):
        n_cur = int(schedule[phase])
        used, n_prev = used + len(active) * (n_cur - n_prev), n_cur
        y_sub = y_mat[:n_cur, active]
        if c_cen is None:
            z_sub = y_sub
        else:
            c_sub = c_cen[:n_cur, active]
            with np.errstate(over="ignore", under="ignore"):
                adj = (
                    c_sub * b_fix[active][None, :]
                    if b_fix is not None
                    else _loo_pooled_beta(y_sub, c_sub, b_cap)[:, None] * c_sub
                )
                z_sub = y_sub - adj
            if not bool(np.all(np.isfinite(z_sub))):
                raise ValueError("control-variate adjusted payoffs overflowed FP64")
        m_act = _col_mean_safe(z_sub)

        if eb_ok and phase < m - 2 and n_cur >= 2 and r_y is not None:
            lead, cert, r_se, r_val = int(np.argmax(m_act)), True, 0.0, -_INF
            eb_c, eb_v = 7.0 * lam_eb / (3.0 * (n_cur - 1)), math.sqrt(2.0 * lam_eb / n_cur)
            for j in range(len(active)):
                if j == lead:
                    continue
                gap, sd, se_j = _paired_diff_stats(z_sub[:, lead], z_sub[:, j])
                with np.errstate(over="ignore", under="ignore"):
                    r_diff = 2.0 * r_y
                    if b_fix is not None and r_c is not None:
                        r_diff += (
                            abs(float(b_fix[active[lead]])) + abs(float(b_fix[active[j]]))
                        ) * r_c
                    rad = sd * eb_v + eb_c * r_diff
                if not math.isfinite(rad) or not math.isfinite(gap) or gap <= rad:
                    cert = False
                    break
                if float(m_act[j]) > r_val:
                    r_val, r_se = float(m_act[j]), se_j
            if cert:
                early, f_worlds, f_se = True, n_cur, r_se
                for j, arm in enumerate(active):
                    f_means[arm] = float(m_act[j])
                rem_j = [j for j in range(len(active)) if j != lead]
                rem_j.sort(key=lambda j: (float(m_act[j]), -active[j]))
                elim.extend(active[j] for j in rem_j)
                active = [active[lead]]
                break

        w_pos = int(np.flatnonzero(m_act == float(np.min(m_act)))[-1])
        f_means[active[w_pos]] = float(m_act[w_pos])
        elim.append(active[w_pos])
        if phase == m - 2:
            win = 1 - w_pos
            f_means[active[win]], f_worlds = float(m_act[win]), n_cur
            f_se = _paired_diff_stats(z_sub[:, win], z_sub[:, w_pos])[2] if n_cur >= 2 else 0.0
            active = [active[win]]
        else:
            active.pop(w_pos)

    return SysrsBaiResult(active[0], schedule, tuple(elim), used, early, f_worlds, f_means, f_se)


def compute_herfindahl_index_np(table_mix_weights: np.ndarray) -> float:
    """Compute population Herfindahl concentration index H_inf = sum(w_i^2) in [1/K, 1]."""
    w = _real_f64(table_mix_weights, "table_mix_weights", 1)
    if w.size < 1 or bool(np.any(w < 0.0)) or (w_max := float(np.max(w))) <= 0.0:
        raise ValueError("table_mix_weights must be non-empty, >= 0, with positive sum")
    p = (w / w_max) / float(np.sum(w / w_max))
    return min(1.0, max(1.0 / float(p.size), float(np.sum(p * p))))


@dataclass(frozen=True, slots=True)
class MarginGateResult:
    """Outputs of 4-player constant-sum margin certificate gate (`M_hat(a_cert) <= tau_m`)."""

    a_cert: int
    pi_ggse: np.ndarray
    m_hat: np.ndarray
    admissible_mask: np.ndarray
    rejected_mask: np.ndarray
    nashconv_upper_bound: float
    incumbent_retained: bool
    raw_argmax_action: int
    raw_argmax_rejected: bool
    herfindahl_index: float | None
    clone_gridlock_risk: bool | None


def certify_constant_sum_margin_gate_np(
    q_hero: np.ndarray,
    q_opps: np.ndarray,
    incumbent_idx: int,
    pi_prior: np.ndarray,
    tau_m: float = 0.10,
    ggse_eps: float = 0.01,
    *,
    opp_mix_weights: np.ndarray | None = None,
    herfindahl_risk_threshold: float = 0.5,
) -> MarginGateResult:
    """Certify 4-player constant-sum margin safety & GGSE mix (arXiv:2611.25981 Cor. 5).

    Zero-prior illegal slots may hold `-inf`/`NaN`; overflowing opponent leakage on a
    non-incumbent supported slot sets `m_hat[a] = +inf` and rejects that action cleanly.
    `nashconv_upper_bound` reports pure-action incremental leakage `M_hat(a_cert) <= tau_m`.
    """
    p0 = _validate_prob(pi_prior, "pi_prior")
    m, supp = int(p0.size), p0 > 0.0
    qh = _real_f64(q_hero, "q_hero", 1, finite=False)
    qo = _real_f64(q_opps, "q_opps", 2, finite=False)
    if qh.shape != (m,) or qo.shape != (NUM_OPPONENT_SEATS, m):
        raise ValueError(f"Expected q_hero ({m},) and q_opps (3, {m}), got {qh.shape}, {qo.shape}")
    if not bool(np.all(np.isfinite(qh[supp]))) or not bool(np.all(np.isfinite(qo[:, supp]))):
        raise ValueError("q_hero and q_opps must be finite on all positive-prior actions")
    a0 = _chk_int(incumbent_idx, "incumbent_idx", 0, m - 1)
    if float(p0[a0]) <= 0.0:
        raise ValueError(f"incumbent_idx={a0} points to zero-prior action")
    tau, eps = _chk_f(tau_m, "tau_m", 0.0), _chk_f(ggse_eps, "ggse_eps", 0.0, 1.0)
    h_thr = _chk_f(herfindahl_risk_threshold, "herfindahl_risk_threshold", 0.0, 1.0)
    qo_s = np.where(supp[None, :], qo, 0.0)
    with np.errstate(over="ignore", under="ignore"):
        m_hat = np.where(supp, np.sum(np.maximum(0.0, qo_s - qo_s[:, a0 : a0 + 1]), axis=0), 0.0)
    m_hat[a0] = 0.0
    adm, rej = supp & (m_hat <= tau), supp & (m_hat > tau)
    raw_arg = int((si := np.flatnonzero(supp))[int(np.argmax(qh[si]))])
    a_cert = int((ci := np.flatnonzero(adm))[int(np.argmax(qh[ci]))])
    a_cert = a0 if float(qh[a_cert]) <= float(qh[a0]) else a_cert
    pi_ggse = eps * p0
    pi_ggse[a_cert] += 1.0 - eps
    if (tot := float(np.sum(pi_ggse))) != 1.0:
        pi_ggse = np.asarray(pi_ggse / tot, dtype=np.float64)
    h_inf = None if opp_mix_weights is None else compute_herfindahl_index_np(opp_mix_weights)
    risk, ub, ret = None if h_inf is None else h_inf > h_thr, float(m_hat[a_cert]), a_cert == a0
    return MarginGateResult(
        a_cert, pi_ggse, m_hat, adm, rej, ub, ret, raw_arg, bool(rej[raw_arg]), h_inf, risk
    )
