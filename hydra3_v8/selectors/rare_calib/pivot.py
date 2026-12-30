"""Wave-134D RT-Pivot quadrature, stratum allocation, diagnostics, and SingularClip (pure FP64)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy.linalg import qr as sp_qr

from .calib import (
    _as_f64,
    _as_strata,
    _as_weights,
    _check_prob_pair,
    _chk_float,
    _chk_int,
    _has_bool,
)

_I64_MAX = int(np.iinfo(np.int64).max)


@dataclass(frozen=True)
class RtPivotResult:
    """Output of `weighted_rt_pivot_compress`."""

    indices: np.ndarray
    weights: np.ndarray
    moment_err_inf: float
    mmd_sq: float
    n_distinct: int
    ess: float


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
