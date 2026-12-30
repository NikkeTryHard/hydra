"""Wave-134D per-stratum QLLO, MCGrad-Lite, and Bregman intercept calibration (pure FP64)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.special import expit

_LOGIT_MAX, _QBINS = 35.0, 32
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
