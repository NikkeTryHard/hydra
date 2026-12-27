"""Hydra3 v8 Report #8 §§1.4 & 1.6 Active-Learner Exposure & Exact GAE Missing-Credit Audit.

Pure FP64 NumPy (zero JAX/GPU/TPU): §1.4 exposure ledger & predictable weights; §1.6 exact
variable-trace GAE missing-credit identity, PBRS invariance, and cluster-robust gradient audit.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

F64 = np.ndarray
SeqF = F64 | Sequence[float]
SeqI = np.ndarray | Sequence[int]
SeqB = np.ndarray | Sequence[bool]
FacT = float | SeqF
DoneT = bool | np.bool_ | SeqB | None
_BOOL = (bool, np.bool_)
_REAL = (int, float, np.integer, np.floating)


@dataclass(frozen=True)
class ExposureLedger:
    """Report #8 §1.4 active-learner exposure & PG/reg mass ledger by table type."""

    active_counts: F64
    row_share: F64
    pg_share: F64
    reg_share: F64
    ref_table_probs: F64
    theoretical_row_share: F64
    solo_pg_share: float
    theoretical_solo_share: float
    solo_pg_vs_theoretical_delta: float
    max_pg_reg_share_gap: float


@dataclass(frozen=True)
class GaeMissingCreditResult:
    """Report #8 §1.6 exact GAE missing-credit decomposition for constant or variable traces."""

    returns: F64
    td_residuals: F64
    critic_errors: F64
    gae_advantages: F64
    residual_lhs: F64
    residual_rhs: F64
    max_identity_err: float
    used_common_bootstrap: bool


@dataclass(frozen=True)
class PbrsInvarianceResult:
    """Report #8 §1.6 exact PBRS GAE trace-invariance verification."""

    adv_orig: F64
    adv_pbrs: F64
    max_abs_td_diff: float
    max_abs_adv_diff: float
    max_abs_missing_credit_diff: float
    is_invariant: bool


@dataclass(frozen=True)
class MissingCreditAudit:
    """Report #8 §1.6 per-slice missing-credit policy-gradient audit with cluster SEs."""

    counts: F64
    num_clusters: F64
    g_gae: F64
    g_miss: F64
    g_full: F64
    g_gae_se: F64
    g_miss_se: F64
    cosine: F64
    cosine_se: F64
    cosine_z: F64
    rel_mag: F64
    rel_mag_se: F64
    signed_proj: F64
    signed_proj_se: F64
    alignment_z: F64


def _has_bool(obj: object) -> bool:
    if isinstance(obj, _BOOL):
        return True
    if isinstance(obj, np.ndarray):
        return obj.dtype == np.bool_ or (
            obj.dtype == object and any(_has_bool(x) for x in obj.flat)
        )
    if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes, bytearray, range)):
        return any(_has_bool(x) for x in obj)
    return False


def _pos_int(val: object, name: str) -> int:
    if isinstance(val, _BOOL) or not isinstance(val, (int, np.integer)) or int(val) < 1:
        raise ValueError(f"{name} must be an integer >= 1, got {val!r}")
    return int(val)


def _real_scalar(val: object, name: str) -> float:
    if isinstance(val, _BOOL) or not isinstance(val, _REAL):
        raise TypeError(f"{name} must be a real number (not bool), got {type(val).__name__}")
    if not math.isfinite(fv := float(val)):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return fv


def _finite(arr: object, name: str, nd: int = 1, n0: int | None = None, *, nn: bool = False) -> F64:
    if _has_bool(arr):
        raise ValueError(f"{name} must be real numeric (not bool)")
    raw = np.asarray(arr)
    is_real = np.issubdtype(raw.dtype, np.number) and not np.iscomplexobj(raw)
    if raw.dtype == np.bool_ or not is_real:
        raise ValueError(f"{name} must be real numeric (not {raw.dtype})")
    out = np.asarray(raw, dtype=np.float64)
    if out.ndim != nd or out.size == 0 or not bool(np.all(np.isfinite(out))):
        raise ValueError(f"{name} must be a non-empty finite {nd}D array")
    if (n0 is not None and out.shape[0] != n0) or (nn and bool(np.any(out < 0.0))):
        raise ValueError(f"{name} must be non-negative (len {n0})" if nn else f"{name} len != {n0}")
    return out.copy()


def _w1(arr: SeqF | None, name: str, n: int) -> F64:
    return np.ones(n, dtype=np.float64) if arr is None else _finite(arr, name, 1, n, nn=True)


def _int_1d(
    arr: SeqI, name: str, n: int | None = None, lo: int | None = 0, hi: int | None = None
) -> np.ndarray:
    if _has_bool(arr):
        raise ValueError(f"{name} must be integer (not bool)")
    raw = np.asarray(arr)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.integer):
        raise ValueError(f"{name} must be an integer 1D array (not {raw.dtype})")
    if raw.ndim != 1 or raw.size == 0 or (n is not None and raw.size != n):
        raise ValueError(f"{name} must be a 1D integer array of length {n or '>=1'}")
    if raw.dtype == np.uint64 and int(np.max(raw)) > np.iinfo(np.int64).max:
        raise ValueError(f"{name} contains uint64 value exceeding int64 max")
    out = np.asarray(raw, dtype=np.int64)
    if (lo is not None and int(np.min(out)) < lo) or (hi is not None and int(np.max(out)) >= hi):
        raise ValueError(f"{name} values must lie in [{lo}, {hi})")
    return out.copy()


def _simplex(arr: SeqF, name: str, n: int | None = None) -> F64:
    out = _finite(arr, name, 1, n)
    if bool(np.any(out < -1e-12)) or abs((tot := float(np.sum(np.maximum(out, 0.0)))) - 1.0) > 1e-6:
        raise ValueError(f"{name} must be a valid probability simplex")
    return np.maximum(out, 0.0) / tot


def _step_factor(val: FacT, name: str, n: int) -> F64:
    if isinstance(val, _REAL) and not isinstance(val, _BOOL):
        if not (math.isfinite(fv := float(val)) and 0.0 <= fv <= 1.0):
            raise ValueError(f"{name} must lie in [0, 1], got {val!r}")
        return np.full(n, fv, dtype=np.float64)
    arr = _finite(val, name, 1, n, nn=True)
    if float(np.max(arr)) > 1.0:
        raise ValueError(f"{name} entries must lie in [0, 1]")
    return arr


def _scaled_norm(x: F64) -> float:
    m = float(np.max(np.abs(x)))
    if m == 0.0:
        return 0.0
    return m * float(np.linalg.norm(x / m))


def _scaled_col_se(mat: F64, dof: float) -> F64:
    m = np.max(np.abs(mat), axis=0)
    z = mat / np.where(m > 0.0, m, 1.0)[None, :]
    return m * np.sqrt(dof * np.sum(z * z, axis=0))


def _scaled_binned_share(idx: np.ndarray, w_act: F64, k: int, name: str) -> F64:
    w_max = float(np.max(w_act))
    if w_max <= 0.0:
        raise ValueError(f"active {name} mass must be strictly positive")
    m = np.bincount(idx, weights=w_act / w_max, minlength=k).astype(np.float64)
    if not math.isfinite(tot := float(np.sum(m))) or tot <= 0.0:
        raise ValueError(f"active {name} mass must be finite and strictly positive")
    return m / tot


def theoretical_equal_rate_exposure(
    table_probs: SeqF, *, learner_seats: SeqF | None = None, decision_rates: SeqF | None = None
) -> F64:
    """Compute Report #8 §1.4 expected active-learner row shares `(s_t * r_t * p_t) / Z`."""
    p = _simplex(table_probs, "table_probs")
    s = np.arange(p.size, 0, -1, dtype=np.float64)
    if learner_seats is not None:
        s = _finite(learner_seats, "learner_seats", 1, p.size)
        if bool(np.any(s <= 0.0)):
            raise ValueError("learner_seats must be strictly positive")
    r = _w1(decision_rates, "decision_rates", p.size)
    if (r_max := float(np.max(r))) <= 0.0:
        raise ValueError("decision_rates must yield positive total active mass")
    mass = p * (s / float(np.max(s))) * (r / r_max)
    if not math.isfinite(tot := float(np.sum(mass))) or tot <= 0.0:
        raise ValueError("total expected active learner mass must be finite and positive")
    out = mass / tot
    if not bool(np.all(np.isfinite(out))):
        raise ValueError("theoretical exposure shares must be finite")
    return out


def compute_predictable_exposure_weights(
    table_probs: SeqF,
    target_pg_shares: SeqF,
    decision_rates: SeqF | None = None,
    *,
    learner_seats: SeqF | None = None,
) -> F64:
    """Return fixed, predictable per-table-type weights hitting `target_pg_shares` (Report #8 §1.4)."""
    p = _simplex(table_probs, "table_probs")
    q = _simplex(target_pg_shares, "target_pg_shares", p.size)
    rho = theoretical_equal_rate_exposure(
        p, learner_seats=learner_seats, decision_rates=decision_rates
    )
    if bool(np.any((q > 0.0) & (rho <= 0.0))):
        raise ValueError("target_pg_shares assigns positive mass to a zero-exposure table type")
    safe_rho = np.where(rho > 0.0, rho, 1.0)
    with np.errstate(over="ignore"):
        w = np.where(rho > 0.0, q / safe_rho, 0.0)
    if not bool(np.all(np.isfinite(w))):
        raise ValueError("predictable exposure weights overflowed to non-finite values")
    return w


def compute_learner_exposure_ledger(
    table_types: SeqI,
    active_mask: SeqB,
    *,
    pg_weights: SeqF | None = None,
    reg_weights: SeqF | None = None,
    num_types: int = 4,
    table_probs: SeqF | None = None,
    learner_seats: SeqF | None = None,
    all_seat_rows: bool = False,
) -> ExposureLedger:
    """Compute Report #8 §1.4 active-learner row, PG, and regularization exposure shares.

    When `table_probs` is omitted, `all_seat_rows=False` (default) treats inputs as learner-only
    rows (where `active_mask=False` marks forced/padding steps) and debiases `active_counts` by
    `learner_seats`; set `all_seat_rows=True` only when rows span all 4 seats per table.
    """
    if not isinstance(all_seat_rows, _BOOL):
        raise TypeError("all_seat_rows must be bool")
    k = _pos_int(num_types, "num_types")
    tt = _int_1d(table_types, "table_types", hi=k)
    n, mask = tt.size, np.asarray(active_mask)
    if mask.dtype != np.bool_ or mask.shape != (n,) or not bool(np.any(mask)):
        raise ValueError("active_mask must be a 1D bool array with at least one True entry")
    pg_w, reg_w = _w1(pg_weights, "pg_weights", n), _w1(reg_weights, "reg_weights", n)

    seats = np.arange(k, 0, -1, dtype=np.float64)
    if learner_seats is not None:
        seats = _finite(learner_seats, "learner_seats", 1, k)
        if bool(np.any(seats <= 0.0)):
            raise ValueError("learner_seats must be strictly positive")

    act_tt = tt[mask]
    act_c = np.bincount(act_tt, minlength=k).astype(np.float64)
    row_s = act_c / float(np.sum(act_c))
    pg_s = _scaled_binned_share(act_tt, pg_w[mask], k, "PG")
    reg_s = _scaled_binned_share(act_tt, reg_w[mask], k, "regularization")

    if table_probs is not None:
        ref_p = _simplex(table_probs, "table_probs", k)
    elif bool(all_seat_rows):
        ref_p = np.bincount(tt, minlength=k).astype(np.float64) / float(n)
    else:
        deb = act_c / (seats / float(np.max(seats)))
        ref_p = deb / float(np.sum(deb))
    theo = theoretical_equal_rate_exposure(ref_p, learner_seats=seats)
    spg, stheo, gap = float(pg_s[k - 1]), float(theo[k - 1]), float(np.max(np.abs(pg_s - reg_s)))
    return ExposureLedger(act_c, row_s, pg_s, reg_s, ref_p, theo, spg, stheo, spg - stheo, gap)


def exact_gae_missing_credit_np(
    rewards: SeqF,
    values: SeqF,
    lambdas: FacT,
    gammas: FacT | None = None,
    *,
    episode_done: DoneT = None,
    bootstrap_value: float = 0.0,
    allow_common_bootstrap: bool = False,
) -> GaeMissingCreditResult:
    """Compute Report #8 §1.6 exact GAE missing-credit LHS and RHS for variable `(gamma_t, lam_t)`."""
    n = (r := _finite(rewards, "rewards", 1)).size
    v, lam = _finite(values, "values", 1, n), _step_factor(lambdas, "lambdas", n)
    gam = np.ones(n) if gammas is None else _step_factor(gammas, "gammas", n)
    boot = _real_scalar(bootstrap_value, "bootstrap_value")
    if not isinstance(allow_common_bootstrap, _BOOL):
        raise TypeError("allow_common_bootstrap must be bool")
    ab, dm = bool(allow_common_bootstrap), np.zeros(n, dtype=np.bool_)
    if episode_done is None or isinstance(episode_done, _BOOL):
        dm[n - 1] = (not ab) if episode_done is None else bool(episode_done)
    elif (raw_d := np.asarray(episode_done)).dtype != np.bool_ or raw_d.shape != (n,):
        raise ValueError(f"episode_done must be a 1D bool array of length {n}")
    else:
        dm = raw_d.copy()
    ub = not bool(dm[n - 1])
    if (not ub) and boot != 0.0:
        if episode_done is None:
            raise ValueError("non-zero bootstrap_value requires allow_common_bootstrap=True")
        raise ValueError("non-zero bootstrap_value is invalid for a completed final episode")
    if ub and not ab:
        raise ValueError("Truncated episode requires allow_common_bootstrap=True")

    rets, tds, advs, rhs = np.empty((4, n), dtype=np.float64)
    nv_c, ng_c, na_c, ne_c, nr_c = (boot, boot, 0.0, 0.0, 0.0) if ub else (0.0,) * 5
    for t in range(n - 1, -1, -1):
        nv, ng, na, ne, nr = (0.0,) * 5 if dm[t] else (nv_c, ng_c, na_c, ne_c, nr_c)
        gt, lt, rt, vt = float(gam[t]), float(lam[t]), float(r[t]), float(v[t])
        ret_t, td_t = rt + gt * ng, rt + gt * nv - vt
        adv_t, rhs_t = td_t + gt * lt * na, gt * ((1.0 - lt) * ne + lt * nr)
        rets[t], tds[t], advs[t], rhs[t] = ret_t, td_t, adv_t, rhs_t
        nv_c, ng_c, na_c, ne_c, nr_c = vt, ret_t, adv_t, ret_t - vt, rhs_t
    lhs = (errs := rets - v) - advs
    err = float(np.max(np.abs(lhs - rhs)))
    return GaeMissingCreditResult(rets, tds, errs, advs, lhs, rhs, err, ub)


def verify_pbrs_gae_invariance_np(
    rewards: SeqF,
    values: SeqF,
    phi: SeqF,
    lambdas: FacT,
    gammas: FacT | None = None,
    *,
    episode_done: DoneT = None,
    bootstrap_value: float = 0.0,
    allow_common_bootstrap: bool = False,
    tol: float = 1.0e-12,
) -> PbrsInvarianceResult:
    """Verify Report #8 §1.6 exact PBRS GAE trace invariance under `r'_t`, `V'_t = V_t - phi_t`."""
    tol_v = _real_scalar(tol, "tol")
    if tol_v < 0.0:
        raise ValueError(f"tol must be non-negative, got {tol_v}")
    ed, ab, b0 = episode_done, allow_common_bootstrap, bootstrap_value
    r0, v0 = rewards, values
    orig = exact_gae_missing_credit_np(
        r0, v0, lambdas, gammas, episode_done=ed, bootstrap_value=b0, allow_common_bootstrap=ab
    )
    r, v = np.asarray(rewards, dtype=np.float64), np.asarray(values, dtype=np.float64)
    n, phi_arr, ub = r.size, _finite(phi, "phi", 1), orig.used_common_bootstrap
    if phi_arr.size not in (n, n + 1):
        raise ValueError(f"phi length must be {n} or {n + 1}, got {phi_arr.size}")
    phi_c, phi_t = phi_arr[:n], float(phi_arr[n]) if phi_arr.size == n + 1 else 0.0
    if (not ub) and abs(phi_t) > min(tol_v, 1.0e-12):
        raise ValueError(f"Completed episode PBRS requires phi[T] == 0.0, got {phi_t}")

    gam = np.ones(n) if gammas is None else _step_factor(gammas, "gammas", n)
    dm = np.zeros(n, dtype=np.bool_)
    dm[n - 1] = not ub
    if episode_done is not None and not isinstance(episode_done, _BOOL):
        dm = np.asarray(episode_done, dtype=np.bool_)
    phi_next = np.where(dm, 0.0, np.append(phi_c[1:], phi_t if ub else 0.0))
    r_p, v_p = r + gam * phi_next - phi_c, v - phi_c
    b_p = (float(bootstrap_value) - phi_t) if ub else 0.0
    pbrs = exact_gae_missing_credit_np(
        r_p, v_p, lambdas, gam, episode_done=ed, bootstrap_value=b_p, allow_common_bootstrap=ab
    )
    td_d = float(np.max(np.abs(pbrs.td_residuals - orig.td_residuals)))
    adv_d = float(np.max(np.abs(pbrs.gae_advantages - orig.gae_advantages)))
    miss_d = float(np.max(np.abs(pbrs.residual_lhs - orig.residual_lhs)))
    ok = td_d <= tol_v and adv_d <= tol_v and miss_d <= tol_v
    return PbrsInvarianceResult(orig.gae_advantages, pbrs.gae_advantages, td_d, adv_d, miss_d, ok)


def slice_missing_credit_gradient_audit(
    score_vecs: F64 | Sequence[Sequence[float]],
    gae_adv: SeqF,
    missing_credit: SeqF,
    slice_ids: SeqI,
    *,
    num_slices: int | None = None,
    cluster_ids: SeqI | None = None,
    weights: SeqF | None = None,
) -> MissingCreditAudit:
    """Audit per-slice GAE vs missing-credit policy gradients with cluster-robust SEs."""
    sc = _finite(score_vecs, "score_vecs", 2)
    n, d = sc.shape
    adv = _finite(gae_adv, "gae_adv", 1, n)
    miss, w = _finite(missing_credit, "missing_credit", 1, n), _w1(weights, "weights", n)
    hi_sl = None if num_slices is None else _pos_int(num_slices, "num_slices")
    sids = _int_1d(slice_ids, "slice_ids", n, hi=hi_sl)
    n_sl = (int(np.max(sids)) + 1) if hi_sl is None else hi_sl
    cids = np.arange(n, dtype=np.int64)
    if cluster_ids is not None:
        cids = _int_1d(cluster_ids, "cluster_ids", n, lo=None)

    counts, n_cl = np.zeros((2, n_sl), dtype=np.float64)
    g_gae, g_miss, g_full = np.zeros((3, n_sl, d), dtype=np.float64)
    g_gae_se, g_miss_se = np.full((2, n_sl, d), np.nan, dtype=np.float64)
    cos, cos_se, cos_z, rmag, rmag_se, proj, proj_se, align_z = np.full((8, n_sl), np.nan)

    for s in range(n_sl):
        mask = (sids == s) & (w > 0.0)
        if (cnt := int(np.sum(mask))) == 0:
            continue
        w_s, sc_s = w[mask], sc[mask]
        w_n = w_s / float(np.max(w_s))
        uniq_c, inv = np.unique(cids[mask], return_inverse=True)
        nc = int(uniq_c.size)
        counts[s], n_cl[s] = float(cnt), float(nc)
        sc_max = float(np.max(np.abs(sc_s)))
        a_s, r_s = adv[mask], miss[mask]
        am_max = float(max(float(np.max(np.abs(a_s))), float(np.max(np.abs(r_s)))))
        if sc_max == 0.0 or am_max == 0.0:
            if nc >= 2:
                g_gae_se[s], g_miss_se[s] = 0.0, 0.0
            continue
        with np.errstate(over="ignore"):
            scale = sc_max * am_max
        if not math.isfinite(scale):
            raise ValueError(f"slice {s} gradient scale overflowed to non-finite value")
        sc_n, a_n, r_n = sc_s / sc_max, a_s / am_max, r_s / am_max
        w_c = np.bincount(inv, weights=w_n, minlength=nc).astype(np.float64)
        u_c, v_c = np.zeros((2, nc, d), dtype=np.float64)
        np.add.at(u_c, inv, (w_n * a_n)[:, None] * sc_n)
        np.add.at(v_c, inv, (w_n * r_n)[:, None] * sc_n)

        w_tot = float(np.sum(w_c))
        g_u_n, g_v_n = np.sum(u_c, axis=0) / w_tot, np.sum(v_c, axis=0) / w_tot
        with np.errstate(over="ignore"):
            g_u, g_v, g_f = scale * g_u_n, scale * g_v_n, scale * (g_u_n + g_v_n)
        if not (
            bool(np.all(np.isfinite(g_u)))
            and bool(np.all(np.isfinite(g_v)))
            and bool(np.all(np.isfinite(g_f)))
        ):
            raise ValueError(f"slice {s} gradient overflowed to non-finite values")
        r_u_n, r_v_n = _scaled_norm(g_u_n), _scaled_norm(g_v_n)
        g_gae[s], g_miss[s], g_full[s] = g_u, g_v, g_f
        proj_n = 0.0
        if r_u_n > 0.0:
            u_hat = g_u_n / r_u_n
            proj_n = float(np.dot(u_hat, g_v_n))
            with np.errstate(over="ignore"):
                proj_val = scale * proj_n
            if not math.isfinite(proj_val):
                raise ValueError(f"slice {s} signed_proj overflowed to non-finite value")
            rmag[s], proj[s] = r_v_n / r_u_n, proj_val
            if r_v_n > 0.0:
                cos[s] = float(np.clip(np.dot(u_hat, g_v_n / r_v_n), -1.0, 1.0))
        if nc < 2:
            continue

        # Exact ratio-estimator Huber-White cluster sandwich with C / (C - 1) DOF correction.
        dof = float(nc) / float(nc - 1)
        sdof = math.sqrt(dof)
        pu = (u_c - w_c[:, None] * g_u_n[None, :]) / w_tot
        pv = (v_c - w_c[:, None] * g_v_n[None, :]) / w_tot
        with np.errstate(over="ignore"):
            se_u, se_v = scale * _scaled_col_se(pu, dof), scale * _scaled_col_se(pv, dof)
        if not (bool(np.all(np.isfinite(se_u))) and bool(np.all(np.isfinite(se_v)))):
            raise ValueError(f"slice {s} gradient SE overflowed to non-finite values")
        g_gae_se[s], g_miss_se[s] = se_u, se_v
        if r_u_n > 0.0:
            u_hat = g_u_n / r_u_n
            pu_n = pu / r_u_n
            dp_n = pu_n @ (g_v_n - proj_n * u_hat) + pv @ u_hat
            sep_n = sdof * _scaled_norm(dp_n)
            p_floor = 1.0e-12 * max(r_v_n, abs(proj_n), 1.0e-300)
            if sep_n > p_floor:
                with np.errstate(over="ignore"):
                    sep_val = scale * sep_n
                if not math.isfinite(sep_val):
                    raise ValueError(f"slice {s} signed_proj_se overflowed to non-finite value")
                proj_se[s], align_z[s] = sep_val, proj_n / sep_n
            else:
                proj_se[s], align_z[s] = 0.0, np.nan
            if r_v_n > 0.0:
                v_hat, pv_n, cv = g_v_n / r_v_n, pv / r_v_n, float(cos[s])
                dc = pu_n @ (v_hat - cv * u_hat) + pv_n @ (u_hat - cv * v_hat)
                sec = sdof * _scaled_norm(dc)
                if sec > 1.0e-12:
                    cos_se[s], cos_z[s] = sec, cv / sec
                else:
                    cos_se[s], cos_z[s] = 0.0, np.nan
                dm_v = (r_v_n / r_u_n) * (pv_n @ v_hat - pu_n @ u_hat)
                rmag_se[s] = sdof * _scaled_norm(dm_v)

    out = (counts, n_cl, g_gae, g_miss, g_full, g_gae_se, g_miss_se, cos, cos_se, cos_z)
    return MissingCreditAudit(*out, rmag, rmag_se, proj, proj_se, align_z)
