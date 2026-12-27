"""Wave-134D rare-event calibration, RT-Pivot quadrature, and SingularClip (pure FP64).

Zero-JAX/Torch implementation of Wave-133E's top 3 zero-added-actor-parameter upgrades:
1. `StratumQlloMcgradCalibrator` (QLLO arXiv:2511.03685 + MCGrad-Lite arXiv:2509.19884 +
   exact Bregman Newton intercept projection arXiv:2605.24364 Thm. 2),
   `snr_weighted_kuiper_mce` (arXiv:2506.11251v2), `shifted_power_bregman_loss` (2607.18454).
2. `weighted_rt_pivot_compress` (Weighted FW 2605.05705 + RT-Pivot 2610.32699 Lemma 4.1)
   and `dyadic_stratum_allocation` (2506.16582 Alg. 1).
3. `singular_clip_2d` (2608.18319 Thm. 4.2, Prop. 5.1).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np
from scipy.linalg import qr as sp_qr
from scipy.special import expit

__all__ = [
    "RtPivotResult",
    "StratumQlloMcgradCalibrator",
    "StratumQlloParams",
    "dyadic_stratum_allocation",
    "dyadic_stratum_importance_weights",
    "shifted_power_bregman_loss",
    "singular_clip_2d",
    "snr_weighted_kuiper_mce",
    "weighted_rt_pivot_compress",
]

_LOGIT_MAX, _QBINS, _I64_MAX = 35.0, 32, int(np.iinfo(np.int64).max)
_REAL_T = (int, float, np.integer, np.floating)
_Qllo = tuple[float, float, float, float, float, float, float, float]
_ID_QLLO: _Qllo = (1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0)


@dataclass(frozen=True)
class StratumQlloParams:
    """Fitted per-stratum QLLO + exact Bregman Newton intercept parameters."""

    a: float
    b: float
    c: float
    delta: float
    empirical_rate: float
    calibrated_rate: float
    n_samples: int
    eff_weight: float
    is_degenerate: bool


@dataclass(frozen=True)
class _Depth2Tree:
    rf: int
    rt: float
    lf: int
    lt: float
    rf2: int
    rt2: float
    vals: tuple[float, float, float, float]

    def predict(self, x: np.ndarray) -> np.ndarray:
        n = int(x.shape[0])
        if self.rf < 0:
            return np.full(n, self.vals[0], dtype=np.float64)
        r0 = x[:, self.rf] > self.rt
        rl = x[:, self.lf] > self.lt if self.lf >= 0 else np.zeros(n, bool)
        rr = x[:, self.rf2] > self.rt2 if self.rf2 >= 0 else np.zeros(n, bool)
        return np.asarray(self.vals, dtype=np.float64)[
            np.where(r0, np.where(rr, 3, 2), np.where(rl, 1, 0))
        ]


@dataclass(frozen=True)
class RtPivotResult:
    """Output of `weighted_rt_pivot_compress`."""

    indices: np.ndarray
    weights: np.ndarray
    moment_err_inf: float
    mmd_sq: float
    n_distinct: int
    ess: float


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
        raise TypeError(f"{name} must be int, got {type(val).__name__}")
    out = int(val)
    if out < lo or (hi is not None and out > hi):
        raise ValueError(f"{name} out of range: {out}")
    return out


def _chk_float(val: object, name: str) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, _REAL_T):
        raise TypeError(f"{name} must be real, got {type(val).__name__}")
    try:
        out = float(val)
    except OverflowError as exc:
        raise ValueError(f"{name} overflows FP64") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return out


def _as_f64(arr: object, name: str, ndim: int, *, allow_bool: bool = False) -> np.ndarray:
    if not allow_bool and _has_bool(arr):
        raise TypeError(f"{name} must not contain bool values")
    raw = np.asarray(arr)
    ok_t = (raw.dtype == np.bool_ and allow_bool) or (
        raw.dtype != np.bool_ and np.issubdtype(raw.dtype, np.number)
    )
    if np.iscomplexobj(raw) or not ok_t:
        raise TypeError(f"{name} must be real numeric {ndim}D, got {raw.dtype}")
    with np.errstate(over="ignore", invalid="ignore"):
        out = raw.astype(np.float64, copy=False)
    if out.ndim != ndim or not bool(np.all(np.isfinite(out))):
        raise ValueError(f"{name} must be finite {ndim}D, got shape={out.shape}")
    return out


def _as_weights(w: object | None, n: int) -> np.ndarray:
    if w is None:
        return np.ones(n, dtype=np.float64)
    arr = _as_f64(w, "weights", 1)
    if int(arr.shape[0]) != n or bool(np.any(arr < 0.0)):
        raise ValueError(f"weights must be non-negative length-{n}")
    return arr


def _as_strata(strata: object | None, n: int) -> np.ndarray:
    if strata is None:
        return np.zeros(n, dtype=np.int64)
    if _has_bool(strata):
        raise TypeError("strata must not contain bool values")
    raw = np.asarray(strata)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.integer):
        raise TypeError(f"strata must be integer 1D, got {raw.dtype}")
    out = raw.astype(np.int64, copy=False)
    if out.ndim != 1 or int(out.shape[0]) != n:
        raise ValueError(f"strata must have shape ({n},), got {out.shape}")
    return out


def _check_prob_pair(y: object, p: object) -> tuple[np.ndarray, np.ndarray]:
    ya, pa = _as_f64(y, "y", 1, allow_bool=True), _as_f64(p, "p", 1)
    if int(ya.shape[0]) != int(pa.shape[0]):
        raise ValueError(f"p length {pa.shape[0]} != y length {ya.shape[0]}")
    if bool(np.any((pa < 0.0) | (pa > 1.0))) or bool(np.any((ya < 0.0) | (ya > 1.0))):
        raise ValueError("p and y must lie in [0, 1]")
    return ya, pa


def _fit_qllo(z: np.ndarray, y: np.ndarray, w: np.ndarray, l2: float) -> _Qllo:
    ws = float(np.sum(w))
    if (
        ws <= 0.0
        or int(z.size) < 2
        or float(np.dot(w, y)) <= 0.0
        or float(np.dot(w, 1.0 - y)) <= 0.0
    ):
        return _ID_QLLO
    mu = float(np.dot(w, z) / ws)
    sd = math.sqrt(max(float(np.dot(w, (z - mu) ** 2) / ws), 0.0))
    if sd <= 1.0e-6:
        return _ID_QLLO
    u = (z - mu) / sd
    phi = np.column_stack((u, u * u, np.ones_like(u)))
    p_diag = np.array([l2 / (sd * sd), l2, 1.0e-4 * max(l2, 1.0e-4)])
    th0, reg_m = np.array([sd, 0.0, mu]), np.diag(p_diag) + 1.0e-9 * np.eye(3)
    th = th0.copy()

    def _obj(v: np.ndarray) -> float:
        e, d = phi @ v, v - th0
        return float(np.dot(w, np.logaddexp(0.0, e) - y * e) + 0.5 * np.dot(p_diag, d * d))

    cur = _obj(th)
    for _ in range(40):
        pr = expit(phi @ th)
        grad = phi.T @ (w * (pr - y)) + p_diag * (th - th0)
        if float(np.max(np.abs(grad))) <= 1.0e-10:
            break
        step = -np.linalg.solve((phi.T * (w * pr * (1.0 - pr))) @ phi + reg_m, grad)
        slope = float(np.dot(grad, step))
        if slope >= 0.0:
            step, slope = -grad, -float(np.dot(grad, grad))
        alpha = 1.0
        for _ in range(25):
            if (co := _obj(cand := th + alpha * step)) <= cur + 1.0e-4 * alpha * slope:
                th, cur = cand, co
                break
            alpha *= 0.5
        else:
            break
    au, bu, cu = float(th[0]), float(th[1]), float(th[2])
    bo = bu / (sd * sd)
    vals = (au / sd - 2.0 * bo * mu, bo, cu - au * (mu / sd) + bo * mu * mu, mu, sd, au, bu, cu)
    return vals if all(math.isfinite(v) for v in vals) else _ID_QLLO


def _solve_intercept(
    eta: np.ndarray,
    y: np.ndarray,
    w_raw: np.ndarray,
    w_eff: np.ndarray,
    tol: float,
    j_a: float,
    mshift: float,
) -> tuple[float, float, float, bool]:
    w_max = float(np.max(w_raw)) if int(w_raw.size) > 0 else 0.0
    if w_max <= 0.0:
        return (0.0, 0.0, 0.0, True)
    wu = w_raw / w_max
    wn = wu / float(np.sum(wu))
    emp, emp_n = float(np.dot(wn, y)), float(np.dot(wn, 1.0 - y))
    degen = emp <= 0.0 or emp_n <= 0.0
    if degen:
        if j_a <= 0.0:
            dc = -mshift if emp <= 0.0 else mshift
            return (
                dc,
                emp,
                float(np.dot(wn, expit(np.clip(eta + dc, -_LOGIT_MAX, _LOGIT_MAX)))),
                True,
            )
        pm, nm = float(np.dot(w_eff, y)) + j_a, float(np.dot(w_eff, 1.0 - y)) + j_a
        tgt, tl = pm / (pm + nm), math.log(pm) - math.log(nm)
    else:
        tgt, tl = emp, math.log(emp) - math.log(emp_n)
    lo, hi = sorted((tl - float(np.max(eta)), tl - float(np.min(eta))))
    pad = 1.0e-12 * (1.0 + max(abs(lo), abs(hi)))
    lo, hi, p0 = lo - pad, hi + pad, float(np.dot(wn, expit(eta)))
    d0 = tl - (math.log(p0) - math.log1p(-p0)) if 0.0 < p0 < 1.0 else 0.5 * (lo + hi)
    delta = min(max(d0, lo), hi)
    for _ in range(100):
        pr = expit(eta + delta)
        f = float(np.dot(wn, pr)) - tgt
        if abs(f) <= tol or (hi - lo) <= 1.0e-14 * (1.0 + abs(delta)):
            break
        lo, hi = (delta, hi) if f < 0.0 else (lo, delta)
        fp = float(np.dot(wn, pr * (1.0 - pr)))
        cand = delta - f / fp if fp > 1.0e-300 else math.nan
        delta = cand if (lo < cand < hi and math.isfinite(cand)) else 0.5 * (lo + hi)
    if degen:
        delta = min(max(delta, -mshift), mshift)
    cal = float(np.dot(wn, expit(np.clip(eta + delta, -_LOGIT_MAX, _LOGIT_MAX))))
    return (float(delta), emp, cal, degen)


def _fit_depth2_tree(
    feats: np.ndarray, wg: np.ndarray, wh: np.ndarray, min_h: float, l2: float
) -> tuple[_Depth2Tree | None, float]:
    qs = np.linspace(1.0 / (_QBINS + 1), 1.0 - 1.0 / (_QBINS + 1), _QBINS)

    def _split(mask: np.ndarray) -> tuple[int, float, float]:
        gs, hs = wg[mask], wh[mask]
        gt, ht = float(np.sum(gs)), float(np.sum(hs))
        if ht < 2.0 * min_h:
            return (-1, 0.0, 0.0)
        parent, bf, bt, bg, xs = (gt * gt) / (ht + l2), -1, 0.0, 0.0, feats[mask]
        for j in range(int(xs.shape[1])):
            col = xs[:, j]
            c_lo, c_hi = float(np.min(col)), float(np.max(col))
            if c_hi - c_lo <= 1.0e-15 or int((u := np.unique(col)).size) <= 1:
                continue
            thrs = (
                0.5 * u[:-1] + 0.5 * u[1:]
                if int(u.size) <= _QBINS
                else np.unique(np.quantile(col, qs))
            )
            thrs = thrs[(thrs > c_lo) & (thrs < c_hi)]
            if int(thrs.size) == 0:
                continue
            bins, nb = np.searchsorted(thrs, col, side="left"), int(thrs.size) + 1
            gl = np.cumsum(np.bincount(bins, weights=gs, minlength=nb)[:-1])
            hl = np.cumsum(np.bincount(bins, weights=hs, minlength=nb)[:-1])
            gr, hr = gt - gl, ht - hl
            if not bool(np.any(ok := (hl >= min_h) & (hr >= min_h))):
                continue
            hs_l, hs_r = np.where(ok, hl + l2, 1.0), np.where(ok, hr + l2, 1.0)
            sc = np.where(ok, 0.5 * ((gl * gl) / hs_l + (gr * gr) / hs_r - parent), -1.0)
            if float(sc[k := int(np.argmax(sc))]) > bg:
                bg, bf, bt = float(sc[k]), j, float(thrs[k])
        return (bf, bt, bg)

    rf, rt, rg = _split(np.ones(int(feats.shape[0]), bool))
    if rf < 0 or rg <= 1.0e-12:
        return (None, 0.0)
    r0 = feats[:, rf] > rt

    def _lv(m: np.ndarray) -> float:
        hs = float(np.sum(wh[m]))
        return 0.0 if hs <= 0.0 else float(min(max(float(np.sum(wg[m])) / (hs + l2), -4.0), 4.0))

    def _br(m: np.ndarray) -> tuple[int, float, float, float, float]:
        cf, ct, cg = _split(m)
        if cg <= 1.0e-12:
            return (-1, 0.0, 0.0, v := _lv(m), v)
        hi = feats[:, cf] > ct
        return (cf, ct, cg, _lv(m & (~hi)), _lv(m & hi))

    lf, lt, lg, v0, v1 = _br(~r0)
    rf2, rt2, rg2, v2, v3 = _br(r0)
    return (_Depth2Tree(rf, rt, lf, lt, rf2, rt2, (v0, v1, v2, v3)), rg + lg + rg2)


@dataclass
class StratumQlloMcgradCalibrator:
    """Per-stratum QLLO + MCGrad-Lite + exact Bregman Newton intercept calibrator."""

    eps: float = 1.0e-6
    l2_reg: float = 1.0
    use_mcgrad: bool = True
    max_trees: int = 6
    min_sum_hessian: float = 20.0
    lr: float = 0.5
    leaf_l2: float = 1.0
    use_global_rescale: bool = True
    val_frac: float = 0.2
    newton_tol: float = 1.0e-13
    jeffreys_alpha: float = 0.5
    max_intercept_shift: float = 20.0
    seed: int = 0
    stratum_params: dict[int, StratumQlloParams] = field(default_factory=dict, init=False)
    global_params: StratumQlloParams | None = field(default=None, init=False)
    trees_: list[_Depth2Tree] = field(default_factory=list, init=False)
    thetas_: list[float] = field(default_factory=list, init=False)
    _qmap: dict[int, _Qllo] = field(default_factory=dict, init=False, repr=False)
    _gq: _Qllo = field(default=_ID_QLLO, init=False, repr=False)
    _n_extra: int = field(default=0, init=False, repr=False)
    _fitted: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.use_mcgrad, bool) or not isinstance(self.use_global_rescale, bool):
            raise TypeError("use_mcgrad and use_global_rescale must be bool")
        for k in (
            "eps",
            "l2_reg",
            "min_sum_hessian",
            "lr",
            "leaf_l2",
            "val_frac",
            "newton_tol",
            "jeffreys_alpha",
            "max_intercept_shift",
        ):
            setattr(self, k, _chk_float(getattr(self, k), k))
        self.max_trees, self.seed = (
            _chk_int(self.max_trees, "max_trees", 0),
            _chk_int(self.seed, "seed", 0),
        )
        ok = (
            1.0e-15 <= self.eps < 0.5
            and 0.0 < self.lr <= 2.0
            and 0.0 <= self.val_frac < 0.5
            and 0.0 < self.newton_tol < 1.0e-6
            and min(self.l2_reg, self.leaf_l2, self.jeffreys_alpha) >= 0.0
            and min(self.min_sum_hessian, self.max_intercept_shift) > 0.0
        )
        if not ok:
            raise ValueError("Invalid StratumQlloMcgradCalibrator hyperparameter")

    @property
    def n_trees_fitted(self) -> int:
        return len(self.trees_)

    def _prep_x(self, x: object | None, n: int, *, check_dim: bool) -> np.ndarray | None:
        if x is None:
            if check_dim and self._n_extra != 0:
                raise ValueError(f"Expected X with {self._n_extra} features, got None")
            return None
        if _has_bool(x):
            raise TypeError("X must not contain bool values")
        raw = np.asarray(x)
        arr = _as_f64(raw, "X", 1)[:, None] if raw.ndim == 1 else _as_f64(raw, "X", 2)
        if int(arr.shape[0]) != n or (check_dim and int(arr.shape[1]) != self._n_extra):
            raise ValueError(f"X shape {arr.shape} incompatible with n={n}")
        return arr

    @staticmethod
    def _tf(fp: np.ndarray, sa: np.ndarray, x: np.ndarray | None) -> np.ndarray:
        base = np.column_stack((fp, sa.astype(np.float64)))
        return base if x is None else np.hstack((base, x))

    @staticmethod
    def _eval_qllo(z: np.ndarray, sa: np.ndarray, qm: dict[int, _Qllo], gq: _Qllo) -> np.ndarray:
        u = (z - gq[3]) / gq[4]
        eta = gq[5] * u + gq[6] * (u * u) + gq[7]
        for s_id, q in qm.items():
            if bool(np.any(m := sa == s_id)):
                us = (z[m] - q[3]) / q[4]
                eta[m] = q[5] * us + q[6] * (us * us) + q[7]
        return np.clip(eta, -_LOGIT_MAX, _LOGIT_MAX)

    def _logit(self, pa: np.ndarray) -> np.ndarray:
        pc = np.clip(pa, self.eps, 1.0 - self.eps)
        return np.log(pc) - np.log1p(-pc)

    def _apply_trees(self, eta: np.ndarray, sa: np.ndarray, x: np.ndarray | None) -> np.ndarray:
        for tree, th in zip(self.trees_, self.thetas_):
            step = self.lr * tree.predict(self._tf(expit(eta), sa, x))
            eta = np.clip(th * (eta + step), -_LOGIT_MAX, _LOGIT_MAX)
        return eta

    def fit(
        self,
        p: object,
        y: object,
        strata: object | None = None,
        X: object | None = None,
        weights: object | None = None,
        val_data: tuple[object, object, object | None, object | None] | None = None,
    ) -> StratumQlloMcgradCalibrator:
        """Fit QLLO, optional MCGrad-Lite residual trees, and exact Bregman intercepts."""
        ya, pa = _check_prob_pair(y, p)
        if (n := int(pa.shape[0])) == 0:
            raise ValueError("Cannot fit calibrator on empty input")
        sa, w_raw = _as_strata(strata, n), _as_weights(weights, n)
        if (w_max := float(np.max(w_raw))) <= 0.0:
            raise ValueError("weights must have positive sum")
        xa = self._prep_x(X, n, check_dim=False)
        self._n_extra = 0 if xa is None else int(xa.shape[1])
        w_u = w_raw / w_max
        w_eff, z = w_u * (float(np.sum(w_u)) / float(np.sum(w_u * w_u))), self._logit(pa)

        tr_m = np.ones(n, dtype=bool)
        int_v = (
            self.use_mcgrad
            and self.max_trees > 0
            and val_data is None
            and self.val_frac > 0.0
            and n >= 10
        )
        vi = (
            np.random.default_rng(self.seed).permutation(n)[: max(1, round(self.val_frac * n))]
            if int_v
            else np.empty(0, np.int64)
        )
        if int_v:
            tr_m[vi] = False
        use_tr = float(np.sum(w_eff[tr_m])) > 0.0
        q_z, q_y, q_s, q_w = (
            (z[tr_m], ya[tr_m], sa[tr_m], w_eff[tr_m]) if use_tr else (z, ya, sa, w_eff)
        )
        gq = _fit_qllo(q_z, q_y, q_w, self.l2_reg)
        uniq_s = [int(v) for v in np.unique(sa) if float(np.sum(w_u[sa == v])) > 0.0]
        qm = {
            s: _fit_qllo(q_z[ms], q_y[ms], q_w[ms], self.l2_reg)
            for s in uniq_s
            if bool(np.any(ms := q_s == s)) and float(np.sum(q_w[ms])) > 0.0
        }
        eta = self._eval_qllo(z, sa, qm, gq)

        self.trees_, self.thetas_ = [], []
        if self.use_mcgrad and self.max_trees > 0:
            if val_data is not None:
                vy, vp = _check_prob_pair(val_data[1], val_data[0])
                if (vn := int(vp.shape[0])) == 0:
                    raise ValueError("val_data must be non-empty")
                vs, vx = _as_strata(val_data[2], vn), self._prep_x(val_data[3], vn, check_dim=True)
                vw, v_eta, use_val = np.ones(vn), self._eval_qllo(self._logit(vp), vs, qm, gq), True
            elif int_v:
                vy, vs, vw, v_eta = ya[vi], sa[vi], w_eff[vi], eta[vi].copy()
                vx, use_val = (None if xa is None else xa[vi]), True
            else:
                vy, vs, vx, vw, v_eta, use_val = ya, sa, xa, w_eff, eta, False

            f_tr, y_tr, s_tr, w_tr = eta[tr_m].copy(), ya[tr_m], sa[tr_m], w_eff[tr_m]
            x_tr = None if xa is None else xa[tr_m]

            def _ll(e: np.ndarray, yt: np.ndarray, wt: np.ndarray) -> float:
                s = float(np.sum(wt))
                return 0.0 if s <= 0.0 else float(np.dot(wt, np.logaddexp(0.0, e) - yt * e) / s)

            best = _ll(v_eta, vy, vw) if use_val else _ll(f_tr, y_tr, w_tr)
            for _ in range(self.max_trees):
                pc = expit(f_tr)
                feats = self._tf(pc, s_tr, x_tr)
                tree, gain = _fit_depth2_tree(
                    feats,
                    w_tr * (y_tr - pc),
                    w_tr * pc * (1.0 - pc),
                    self.min_sum_hessian,
                    self.leaf_l2,
                )
                if tree is None or gain <= 1.0e-12:
                    break
                fc, th = f_tr + self.lr * tree.predict(feats), 1.0
                if self.use_global_rescale:
                    for _ in range(15):
                        pr = expit(th * fc)
                        g = float(np.dot(w_tr * (pr - y_tr), fc)) + 1.0e-3 * (th - 1.0)
                        h = float(np.dot(w_tr * pr * (1.0 - pr), fc * fc)) + 1.0e-3
                        if abs(g) <= 1.0e-10 or h <= 1.0e-18:
                            break
                        th = min(max(th + min(max(-g / h, -0.5), 0.5), 0.5), 2.0)
                f_next = np.clip(th * fc, -_LOGIT_MAX, _LOGIT_MAX)
                if use_val:
                    v_next = np.clip(
                        th * (v_eta + self.lr * tree.predict(self._tf(expit(v_eta), vs, vx))),
                        -_LOGIT_MAX,
                        _LOGIT_MAX,
                    )
                    cand = _ll(v_next, vy, vw)
                else:
                    v_next, cand = v_eta, _ll(f_next, y_tr, w_tr)
                if cand >= best - 1.0e-12:
                    break
                best, f_tr, v_eta = cand, f_next, (v_next if use_val else v_eta)
                self.trees_.append(tree)
                self.thetas_.append(float(th))
            eta = self._apply_trees(eta, sa, xa)

        nt, ja, ms = self.newton_tol, self.jeffreys_alpha, self.max_intercept_shift
        gd, ge, gcr, gdeg = _solve_intercept(eta, ya, w_u, w_eff, nt, ja, ms)
        self._gq, self._qmap = gq, qm
        self.global_params = StratumQlloParams(
            gq[0], gq[1], gq[2], gd, ge, gcr, n, float(np.sum(w_eff)), gdeg
        )
        self.stratum_params = {}
        for s in uniq_s:
            m, qs = sa == s, qm.get(s, gq)
            ds, es, cs, deg = _solve_intercept(eta[m], ya[m], w_u[m], w_eff[m], nt, ja, ms)
            self.stratum_params[s] = StratumQlloParams(
                qs[0], qs[1], qs[2], ds, es, cs, int(np.sum(m)), float(np.sum(w_eff[m])), deg
            )
        self._fitted = True
        return self

    def predict_logits(
        self, p: object, strata: object | None = None, X: object | None = None
    ) -> np.ndarray:
        """Predict calibrated log-odds on raw probabilities `p`."""
        if not self._fitted or self.global_params is None:
            raise RuntimeError("StratumQlloMcgradCalibrator must be fitted before predict")
        pa = _as_f64(p, "p", 1)
        if (n := int(pa.shape[0])) == 0:
            return np.empty(0, dtype=np.float64)
        if bool(np.any((pa < 0.0) | (pa > 1.0))):
            raise ValueError("p must lie in [0, 1]")
        sa, xa = _as_strata(strata, n), self._prep_x(X, n, check_dim=True)
        eta = self._apply_trees(self._eval_qllo(self._logit(pa), sa, self._qmap, self._gq), sa, xa)
        deltas = np.full(n, self.global_params.delta, dtype=np.float64)
        for s_id, sp in self.stratum_params.items():
            if bool(np.any(m := sa == s_id)):
                deltas[m] = sp.delta
        return np.clip(eta + deltas, -_LOGIT_MAX, _LOGIT_MAX)

    def predict_proba(
        self, p: object, strata: object | None = None, X: object | None = None
    ) -> np.ndarray:
        """Predict calibrated probabilities strictly in (0, 1)."""
        return np.asarray(expit(self.predict_logits(p, strata=strata, X=X)), dtype=np.float64)


def snr_weighted_kuiper_mce(
    y: object, p: object, weights: object | None = None, *, strata: object | None = None
) -> float:
    """Binning-free SNR-weighted Kuiper miscalibration error (arXiv:2506.11251v2 Eqs. 1-5)."""
    ya, pa = _check_prob_pair(y, p)
    if (n := int(ya.shape[0])) == 0:
        return 0.0
    wa = _as_weights(weights, n)

    def _one(yg: np.ndarray, pg: np.ndarray, wg: np.ndarray) -> float:
        if not bool(np.any(pos := wg > 0.0)):
            return 0.0
        yp, pp, wp_r = yg[pos], pg[pos], wg[pos]
        wp = wp_r / float(np.max(wp_r))
        order = np.argsort(pp, kind="mergesort")
        ps, rs = pp[order], (yp[order] - pp[order]) * wp[order]
        is_new = np.empty(int(ps.size), dtype=bool)
        is_new[0], is_new[1:] = True, ps[1:] != ps[:-1]
        cs = np.concatenate((np.zeros(1), np.cumsum(np.add.reduceat(rs, np.flatnonzero(is_new)))))
        k_num, var = float(np.max(cs) - np.min(cs)), float(np.sum(pp * (1.0 - pp) * (wp * wp)))
        return (0.0 if k_num <= 1.0e-15 else math.inf) if var <= 0.0 else k_num / math.sqrt(var)

    if strata is None:
        return _one(ya, pa, wa)
    sa = _as_strata(strata, n)
    return max(_one(ya[sa == s], pa[sa == s], wa[sa == s]) for s in np.unique(sa))


def shifted_power_bregman_loss(
    y: object, p: object, alpha: float = 1.5, weights: object | None = None, *, eps: float = 1.0e-4
) -> float:
    """Strictly proper Shifted-Power Bregman loss for alpha > 1 (arXiv:2607.18454 Eq. 10)."""
    a, e = _chk_float(alpha, "alpha"), _chk_float(eps, "eps")
    if a <= 1.0 or e <= 0.0:
        raise ValueError(f"Require alpha > 1 and eps > 0, got alpha={a}, eps={e}")
    ya, pa = _check_prob_pair(y, p)
    if (n := int(ya.shape[0])) == 0 or (
        w_max := float(np.max(wa := _as_weights(weights, n)))
    ) <= 0.0:
        return 0.0
    w_u = wa / w_max
    ws = float(np.sum(w_u))
    if not bool(np.any(neq := (ya != pa) & (w_u > 0.0))):
        return 0.0
    yn, pn = ya[neq], pa[neq]
    u0, u1, beta = yn + e, pn + e, 2.0 - a
    r, scale = (yn - pn) / u1, np.power(u1, beta)
    small = (np.abs(r) < 1.0e-3) & (np.abs(beta * r) < 1.0e-2)
    r_s = np.where(small, r, 0.0)
    poly, coeff, rp = np.full(int(yn.size), 0.5), 0.5, np.ones(int(yn.size))
    for k in range(3, 9):
        coeff *= (beta - float(k - 1)) / float(k)
        rp, poly = rp * r_s, poly + coeff * (rp * r_s)
    val_s, r_l = scale * (r_s * r_s) * poly, np.where(small, 0.0, r)
    lp = np.where(r_l < -0.5, np.log(u0) - np.log(u1), np.log1p(np.where(r_l < -0.5, 0.0, r_l)))
    if abs(beta) < 1.0e-7:
        bl = beta * lp
        val_l = scale * (
            (lp * (1.0 + bl * (0.5 + bl * (1.0 / 6.0 + bl / 24.0))) - r_l) / (beta - 1.0)
        )
    elif abs(beta - 1.0) < 1.0e-7:
        dl = (beta - 1.0) * lp
        er1 = lp * (1.0 + dl * (0.5 + dl * (1.0 / 6.0 + dl / 24.0)))
        val_l = scale * (((u0 / u1) * er1 - r_l) / beta)
    else:
        val_l = scale * ((np.expm1(beta * lp) - beta * r_l) / (beta * (beta - 1.0)))
    return float(np.dot(w_u[neq], np.maximum(np.where(small, val_s, val_l), 0.0)) / ws)


def _weighted_frank_wolfe(u: np.ndarray, t_mu: np.ndarray, max_it: int) -> np.ndarray:
    n = int(u.shape[0])
    w = np.zeros(n, dtype=np.float64)
    if n == 0 or max_it <= 0 or int(u.shape[1]) == 0:
        return w
    d = u - t_mu[None, :]
    i0 = int(np.argmin(np.einsum("ij,ij->i", d, d)))
    w[i0], cur = 1.0, u[i0].copy()
    for _ in range(1, max_it):
        if float(np.dot(res := cur - t_mu, res)) <= 1.0e-28:
            break
        it = int(np.argmin(u @ res))
        if (den := float(np.dot(dl := u[it] - cur, dl))) <= 1.0e-30:
            break
        if (gam := min(max(-float(np.dot(res, dl)) / den, 0.0), 1.0)) <= 1.0e-15:
            break
        w *= 1.0 - gam
        w[it] += gam
        cur = (1.0 - gam) * cur + gam * u[it]
    return w


def weighted_rt_pivot_compress(
    weights: object,
    exact_moments: object,
    kernel_features: object,
    target_k: int = 64,
    max_fw_iters: int = 64,
) -> RtPivotResult:
    """Compress N weighted worlds to <= target_k distinct exact-moment worlds (arXiv:2610.32699)."""
    k_tgt, fw_it = _chk_int(target_k, "target_k", 1), _chk_int(max_fw_iters, "max_fw_iters", 0)
    w_in = _as_f64(weights, "weights", 1)
    if (
        (n := int(w_in.shape[0])) == 0
        or bool(np.any(w_in < 0.0))
        or (w_max := float(np.max(w_in))) <= 0.0
    ):
        raise ValueError("weights must be non-empty, non-negative, with positive sum")
    m_in, u_in = (
        _as_f64(exact_moments, "exact_moments", 2),
        _as_f64(kernel_features, "kernel_features", 2),
    )
    if int(m_in.shape[0]) != n or int(u_in.shape[0]) != n:
        raise ValueError("exact_moments and kernel_features row counts must match weights")
    p_full = (w_u := w_in / w_max) / float(np.sum(w_u))
    pos_idx = np.flatnonzero(p_full > 0.0)
    if int(pos_idx.size) <= k_tgt:
        wo = p_full[pos_idx].astype(np.float64, copy=True)
        wo /= float(np.sum(wo))
        return RtPivotResult(
            pos_idx.astype(np.int64, copy=False),
            wo,
            0.0,
            0.0,
            int(pos_idx.size),
            float(1.0 / np.sum(wo * wo)),
        )

    q, m_pos, u_pos = p_full[pos_idx].astype(np.float64, copy=True), m_in[pos_idx], u_in[pos_idx]
    r_dim, d_dim = int(u_pos.shape[1]), int(m_in.shape[1])
    u_sc = float(np.max(np.abs(u_pos))) if r_dim > 0 else 0.0
    u_s = (u_pos / u_sc) if u_sc > 0.0 else np.zeros_like(u_pos)
    t_mu = (q @ u_s) if r_dim > 0 else np.empty(0, dtype=np.float64)
    fw_w = (
        _weighted_frank_wolfe(u_s, t_mu, min(fw_it, k_tgt))
        if u_sc > 0.0
        else np.zeros(int(pos_idx.size))
    )

    c_sc = np.max(np.abs(m_pos), axis=0) if d_dim > 0 else np.empty(0, dtype=np.float64)
    nz_c = c_sc > 0.0
    m_s = (
        m_pos[:, nz_c] / c_sc[nz_c][None, :]
        if bool(np.any(nz_c))
        else np.empty((int(pos_idx.size), 0))
    )
    mu_s = q @ m_s if int(m_s.shape[1]) > 0 else np.empty(0, dtype=np.float64)
    m_k = (
        (cs := m_s - mu_s[None, :])[:, np.max(np.abs(cs), axis=0) > 1.0e-15]
        if int(m_s.shape[1]) > 0
        else m_s
    )

    def _rnorm(mat: np.ndarray) -> np.ndarray:
        rm = np.max(np.abs(mat), axis=1, keepdims=True)
        scaled = np.where(rm > 0.0, mat / np.where(rm > 0.0, rm, 1.0), 0.0)
        rn = np.linalg.norm(scaled, axis=1, keepdims=True)
        return np.where(rn > 0.0, scaled / np.where(rn > 0.0, rn, 1.0), 0.0)

    # Unweighted algebraic rank & independent moment column selection (immune to heavy/light weight skew).
    if int(m_k.shape[1]) > 0:
        m_u = m_k - np.mean(m_k, axis=0, keepdims=True)
        cm = np.max(np.abs(m_u), axis=0, keepdims=True)
        m_u_s = np.where(cm > 0.0, m_u / np.where(cm > 0.0, cm, 1.0), 0.0)
        cn = np.linalg.norm(m_u_s, axis=0, keepdims=True)
        m_u_n = np.where(cn > 0.0, m_u_s / np.where(cn > 0.0, cn, 1.0), 0.0)
        _, r_qr, piv = sp_qr(m_u_n, mode="economic", pivoting=True)
        r_diag = np.abs(np.diag(r_qr))
        r0 = float(r_diag[0]) if int(r_diag.size) > 0 else 0.0
        k_ind = int(np.sum(r_diag > 1.0e-12 * r0)) if r0 > 0.0 else 0
        m_ind = m_k[:, piv[:k_ind]]
    else:
        k_ind = 0
        m_ind = np.empty((int(pos_idx.size), 0), dtype=np.float64)
    m_rank = 1 + k_ind
    if m_rank > k_tgt:
        raise ValueError(f"target_k={k_tgt} < exact moment rank {m_rank} (including sum=1)")
    cap = 1.0 / float(max(1, k_tgt - m_rank + 1))
    active, locked = np.ones(int(pos_idx.size), dtype=bool), q >= cap
    e_mmd, b_extra = np.zeros(r_dim, dtype=np.float64), (min(r_dim + 1, 33) if u_sc > 0.0 else 1)

    def _bstep(
        q_b: np.ndarray, alp: np.ndarray, bat: np.ndarray, sgn: float, ucap: bool
    ) -> tuple[float, int, bool]:
        sa = sgn * alp
        dec = np.flatnonzero(sa < -1.0e-300)
        za = 1.0 / (-sa[dec])
        step, hg, hz = float(za[zk := int(np.argmin(za))]), int(bat[dec[zk]]), True
        if ucap:
            inc = np.flatnonzero(sa > 1.0e-300)
            if int(inc.size) > 0:
                with np.errstate(over="ignore", divide="ignore"):
                    ca = np.maximum(0.0, cap / q_b[inc] - 1.0) / sa[inc]
                if float(ca[ck := int(np.argmin(ca))]) < step:
                    step, hg, hz = float(ca[ck]), int(bat[inc[ck]]), False
        return (step, hg, hz)

    def _loop(*, ucap: bool) -> None:
        nonlocal e_mmd
        for _ in range(2 * int(pos_idx.size) + 16):
            pool = np.flatnonzero(active & (~locked)) if ucap else np.flatnonzero(active)
            if int(np.sum(active)) <= k_tgt or int(pool.size) <= m_rank:
                break
            b_sz = min(int(pool.size), m_rank + b_extra)
            bat = pool[np.lexsort((q[pool], fw_w[pool]))[:b_sz]] if int(pool.size) > b_sz else pool
            q_b = q[bat]
            q_u = q_b / float(np.max(q_b))
            w_sub = np.vstack((q_u, (q_u[:, None] * m_ind[bat]).T)) if k_ind > 0 else q_u[None, :]
            _, sv, vt = np.linalg.svd(_rnorm(w_sub), full_matrices=True)
            nb = vt[int(np.sum(sv > 1.0e-12 * max(1.0, float(sv[0]) if sv.size else 0.0))) :].T
            if int(nb.shape[1]) == 0:
                break
            if u_sc > 0.0 and int(nb.shape[1]) > 1:
                _, _, vta = np.linalg.svd(
                    (u_s[bat] * q_u[:, None]).T @ nb, full_matrices=r_dim < int(nb.shape[1])
                )
                alp = nb @ vta[-1]
            else:
                alp = nb[:, 0]
            has_pos = bool(np.any(alp > 1.0e-300))
            has_neg = bool(np.any(alp < -1.0e-300))
            if not (has_pos or has_neg):
                break
            if has_neg and not has_pos:
                step, hg, hz = _bstep(q_b, alp, bat, +1.0, ucap)
            elif has_pos and not has_neg:
                sn, hg, hz = _bstep(q_b, alp, bat, -1.0, ucap)
                step = -sn
            else:
                tp, hpg, hpz = _bstep(q_b, alp, bat, +1.0, ucap)
                sn, hng, hnz = _bstep(q_b, alp, bat, -1.0, ucap)
                align = float(np.dot(fw_w[bat], q_u * alp)) * (tp + sn)
                if u_sc > 0.0:
                    vd = u_s[bat].T @ (q_b * alp)
                    mp = float(np.dot(e_mmd + tp * vd, e_mmd + tp * vd))
                    mn = float(np.dot(e_mmd - sn * vd, e_mmd - sn * vd))
                    up = (mp <= mn) if abs(mp - mn) > 1.0e-28 else (align >= 0.0)
                else:
                    up = align >= 0.0
                step = tp if up else -sn
                hg, hz = (hpg, hpz) if up else (hng, hnz)
            if u_sc > 0.0:
                e_mmd = e_mmd + step * (u_s[bat].T @ (q_b * alp))
            q[bat] = q_b * (1.0 + step * alp)
            if hz:
                q[hg], active[hg], locked[hg] = 0.0, False, False
            elif ucap:
                locked[hg] = True
            for gi in bat:
                if float(q[gi]) <= 0.0:
                    q[gi], active[gi], locked[gi] = 0.0, False, False
                elif ucap and float(q[gi]) >= cap:
                    locked[gi] = True

    _loop(ucap=True)
    if int(np.sum(active)) > k_tgt:
        _loop(ucap=False)
    keep = np.flatnonzero(active & (q > 0.0))
    w_out = q[keep].astype(np.float64, copy=True)
    if k_ind > 0:
        w_k = np.vstack((w_out, (w_out[:, None] * m_ind[keep]).T))
        rm_k = np.max(np.abs(w_k), axis=1)
        vr = rm_k > 0.0
        if bool(np.any(vr)):
            w_sc = w_k[vr] / rm_k[vr, None]
            rn_s = np.linalg.norm(w_sc, axis=1)
            rhs = np.concatenate((np.array([1.0 - float(np.sum(w_out))]), -(w_out @ m_ind[keep])))
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                rhs_n = (rhs[vr] / rm_k[vr]) / rn_s
            if bool(np.all(np.isfinite(rhs_n))):
                da, *_ = np.linalg.lstsq(w_sc / rn_s[:, None], rhs_n, rcond=None)
                if bool(np.all(np.isfinite(da))) and bool(np.all(1.0 + da > 0.0)):
                    w_out = w_out * (1.0 + da)
    w_out /= float(np.sum(w_out))
    idx = pos_idx[keep].astype(np.int64, copy=False)
    with np.errstate(over="ignore"):
        mom_err = (
            float(np.max(np.abs((w_out @ m_s[keep] - mu_s) * c_sc[nz_c])))
            if bool(np.any(nz_c))
            else 0.0
        )
        if u_sc > 0.0:
            ns = math.sqrt(float(np.sum((w_out @ u_s[keep] - t_mu) ** 2)))
            pr = np.multiply(np.float64(ns), np.float64(u_sc))
            mmd_sq = 0.0 if ns == 0.0 else float(np.multiply(pr, pr))
        else:
            mmd_sq = 0.0
    return RtPivotResult(
        idx, w_out, mom_err, mmd_sq, int(idx.size), float(1.0 / np.sum(w_out * w_out))
    )


def dyadic_stratum_allocation(
    stratum_masses: object, total_budget: int, min_per_nonempty: int = 1
) -> np.ndarray:
    """Allocate integer budget targeting xi_l ~ alpha_l^(2/3) (arXiv:2506.16582 Alg. 1)."""
    masses = _as_f64(stratum_masses, "stratum_masses", 1)
    budget = _chk_int(total_budget, "total_budget", 0, _I64_MAX)
    min_c = _chk_int(min_per_nonempty, "min_per_nonempty", 0, _I64_MAX)
    if bool(np.any(masses < 0.0)):
        raise ValueError("stratum_masses must be non-negative")
    counts = np.zeros(int(masses.shape[0]), dtype=np.int64)
    if budget == 0:
        return counts
    active = np.flatnonzero(masses > 0.0)
    if (n_act := int(active.size)) == 0:
        raise ValueError("stratum_masses must contain at least one positive stratum mass")
    m_act = masses[active] / float(np.max(masses[active]))
    alpha = m_act / float(np.sum(m_act))
    xi = np.power(alpha, 2.0 / 3.0)
    xi /= float(np.sum(xi))
    if budget < n_act:
        counts[active[np.argsort(-alpha, kind="mergesort")[:budget]]] = 1
        return counts
    fmin = min(min_c, budget // n_act)
    if (
        fmin > 0
        and (budget & (budget - 1)) == 0
        and (fmin & (fmin - 1)) == 0
        and n_act * fmin <= budget
    ):
        c_act, rem = [fmin] * n_act, budget - n_act * fmin
        while rem > 0:
            pick = max(
                (i for i in range(n_act) if c_act[i] <= rem),
                key=lambda i: (float(xi[i]) / c_act[i], -i),
            )
            rem -= c_act[pick]
            c_act[pick] *= 2
        counts[active] = np.asarray(c_act, dtype=np.int64)
        return counts
    base = [fmin] * n_act
    if (rem := budget - n_act * fmin) > 0:
        xi_f = [Fraction(float(x)) for x in xi]
        xi_s = sum(xi_f, Fraction(0))
        xi_f = [x / xi_s for x in xi_f]
        ex = [max(x * budget - fmin, Fraction(0)) for x in xi_f]
        ex_s = sum(ex, Fraction(0))
        shares = [e / ex_s for e in ex] if ex_s > 0 else xi_f
        fracs: list[tuple[Fraction, int]] = []
        for i, sh in enumerate(shares):
            ex_i = sh * rem
            q_i = ex_i.numerator // ex_i.denominator
            base[i] += q_i
            fracs.append((ex_i - q_i, i))
        fracs.sort(key=lambda t: (-t[0], t[1]))
        for _, idx in fracs[: budget - sum(base)]:
            base[idx] += 1
    counts[active] = np.asarray(base, dtype=np.int64)
    return counts


def dyadic_stratum_importance_weights(stratum_masses: object, counts: object) -> np.ndarray:
    """Compute strictly unbiased stratum importance weights omega_l = alpha_l / (n_l / K)."""
    masses = _as_f64(stratum_masses, "stratum_masses", 1)
    if _has_bool(counts):
        raise TypeError("counts must not contain bool values")
    c_arr = np.asarray(counts)
    if c_arr.dtype == np.bool_ or not np.issubdtype(c_arr.dtype, np.integer) or c_arr.ndim != 1:
        raise TypeError("counts must be integer 1D")
    if (
        int(c_arr.shape[0]) != int(masses.shape[0])
        or bool(np.any(masses < 0.0))
        or bool(np.any(c_arr < 0))
    ):
        raise ValueError("stratum_masses and counts must match shape and be non-negative")
    m_max = float(np.max(masses)) if int(masses.size) > 0 else 0.0
    k_tot = sum(int(x) for x in c_arr)
    out = np.zeros(int(masses.shape[0]), dtype=np.float64)
    if m_max <= 0.0 or k_tot <= 0:
        return out
    alpha = (m_u := masses / m_max) / float(np.sum(m_u))
    pos = c_arr > 0
    if bool(np.any((masses > 0.0) & (~pos))):
        raise ValueError("Cannot compute unbiased weights when a positive-mass stratum has count 0")
    out[pos] = alpha[pos] * np.array([float(Fraction(k_tot, int(c))) for c in c_arr[pos]])
    return out


def singular_clip_2d(W: object, c_max: float = 2.0, c_min: float | None = None) -> np.ndarray:
    """Exact SVD spectral projection W <- U clip(Sigma, c_min, c_max) V^T (arXiv:2608.18319)."""
    w_arr = _as_f64(W, "W", 2)
    hi = _chk_float(c_max, "c_max")
    if hi <= 0.0:
        raise ValueError(f"c_max must be > 0, got {hi}")
    lo = (1.0 / hi) if c_min is None else _chk_float(c_min, "c_min")
    if (c_min is None and hi < 1.0) or not (0.0 < lo <= hi):
        raise ValueError(f"Invalid spectral bounds c_min={lo}, c_max={hi}")
    m, n = int(w_arr.shape[0]), int(w_arr.shape[1])
    if 0 in (m, n):
        return np.empty((m, n), dtype=np.float64)
    if (scale := float(np.max(np.abs(w_arr)))) == 0.0:
        return lo * np.eye(m, n, dtype=np.float64)
    u, s_norm, vt = np.linalg.svd(w_arr / scale, full_matrices=False)
    log_sc, log_lo, log_hi = math.log(scale), math.log(lo), math.log(hi)
    s_clip = np.full_like(s_norm, lo)
    if bool(np.any(pos := s_norm > 0.0)):
        log_s = np.log(s_norm[pos]) + log_sc
        clipped = np.where(log_s >= log_hi, hi, lo)
        if bool(np.any(in_b := (log_s > log_lo) & (log_s < log_hi))):
            clipped[in_b] = np.clip(np.exp(log_s[in_b]), lo, hi)
        s_clip[pos] = clipped
    return np.asarray((u * s_clip[None, :]) @ vt, dtype=np.float64)
