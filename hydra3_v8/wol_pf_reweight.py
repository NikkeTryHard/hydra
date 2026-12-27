"""Average-Particle WoL-PF + epsilon-Mixture + Hard Relative-ESS Floor Reweighting.

Pure FP64 NumPy math primitives for Hydra3 v8 Threat-VOI-2 1-orbit opponent action
particle reweighting (zero JAX/GPU/TPU imports), implementing Wave-118F Track C
(Layer-1 exact physics, Layer-2 eps-mixture, Layer-3 WoL-PF IMQ, Layer-4 ESS floor & CV).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

__all__ = [
    "WolPfCvFoldResult",
    "WolPfCvGridEntry",
    "WolPfOodCvResult",
    "WolPfResult",
    "eps_tempered_action_loglik_np",
    "fit_wol_pf_ood_cv_np",
    "wol_pf_reweight_np",
]

_F64_EPS = float(np.finfo(np.float64).eps)
_F64_MAX = float(np.finfo(np.float64).max)
_I64_MAX_U64 = np.uint64(np.iinfo(np.int64).max)


@dataclass(frozen=True, slots=True)
class WolPfResult:
    """Outputs of 4-layer Average-Particle WoL-PF + ESS-floored particle reweighting."""

    log_w1: np.ndarray
    w1: np.ndarray
    d_bar: float
    gamma_s: float
    gamma_eff: float
    ess_before: float
    ess_after: float
    ess_ratio: float
    floor_active: bool
    all_struct_rejected: bool


@dataclass(frozen=True, slots=True)
class WolPfCvFoldResult:
    """Leave-one-bot-out held-out evaluation for one unseen opponent bot."""

    bot_id: int
    n_roots: int
    selected_beta_max: float
    selected_q_scale: float
    heldout_nll: float
    heldout_brier: float
    heldout_p01_ess_ratio: float
    heldout_min_ess_ratio: float


@dataclass(frozen=True, slots=True)
class WolPfCvGridEntry:
    """Cross-bot aggregate metrics for one `(beta_max, q_scale)` grid candidate."""

    beta_max: float
    q_scale: float
    mean_nll: float
    mean_brier: float
    p01_ess_ratio: float
    min_ess_ratio: float
    floor_active_rate: float
    per_bot_nll: dict[int, float]
    per_bot_brier: dict[int, float]


@dataclass(frozen=True, slots=True)
class WolPfOodCvResult:
    """Leave-one-bot-out cross-bot calibration outputs for Average-Particle WoL-PF."""

    best_beta_max: float
    best_q_scale: float
    best_nll: float
    best_brier: float
    best_p01_ess_ratio: float
    best_min_ess_ratio: float
    lobo_nll: float
    lobo_brier: float
    lobo_p01_ess_ratio: float
    lobo_min_ess_ratio: float
    folds: tuple[WolPfCvFoldResult, ...]
    grid: tuple[WolPfCvGridEntry, ...]


type _Prepped = tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, bool]


def _check_int(val: object, name: str, lo: int, hi: int | None = None) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(val).__name__}")
    out = int(val)
    if out < lo or (hi is not None and out > hi):
        raise ValueError(f"{name} out of range [{lo}, {hi}], got {out}")
    return out


def _check_float(
    val: object,
    name: str,
    lo: float,
    hi: float | None = None,
    *,
    strict_lo: bool = False,
    strict_hi: bool = False,
) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(
        val, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real number, got {type(val).__name__}")
    out = float(val)
    out_lo = out <= lo if strict_lo else out < lo
    out_hi = hi is not None and (out >= hi if strict_hi else out > hi)
    if not math.isfinite(out) or out_lo or out_hi:
        raise ValueError(f"{name} invalid or out of bounds, got {val!r}")
    return out


def _as_real_f64(arr: object, name: str) -> np.ndarray:
    raw = np.asarray(arr)
    if raw.dtype == np.bool_ or not (
        np.issubdtype(raw.dtype, np.integer) or np.issubdtype(raw.dtype, np.floating)
    ):
        raise TypeError(f"{name} must have real numeric dtype, got {raw.dtype}")
    return raw.astype(np.float64, copy=False)


def _as_bool_mask(arr: object, name: str) -> np.ndarray:
    raw = np.asarray(arr)
    if raw.dtype != np.bool_:
        raise TypeError(f"{name} must have bool dtype, got {raw.dtype}")
    return raw


def _check_unit(arr: np.ndarray, name: str) -> None:
    if not bool(np.all(np.isfinite(arr))) or bool(np.any((arr < 0.0) | (arr > 1.0))):
        raise ValueError(f"{name} must be finite and in [0, 1]")


def _norm_shifted(shift: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Return `(log_probs, probs, kish_ess, log_z)` for `max == 0` shifted log-weights."""
    with np.errstate(under="ignore"):
        exp_s = np.exp(shift)
        sum_s, sum_sq = float(np.sum(exp_s)), float(np.dot(exp_s, exp_s))
    log_z = math.log(sum_s)
    return shift - log_z, exp_s / sum_s, (sum_s * sum_s) / sum_sq, log_z


def _shift_unnorm(
    lw0_s: np.ndarray, lw0_shift: np.ndarray, ell_rel: np.ndarray, gamma: float
) -> np.ndarray:
    """Return `u - max(u)` for `u = lw0_s + gamma * ell_rel` with guaranteed `max == 0.0`."""
    if gamma == 0.0:
        return lw0_shift
    with np.errstate(over="ignore", under="ignore"):
        u = lw0_shift + gamma * ell_rel
        u_max = float(np.max(u))
        if math.isfinite(u_max):
            return u - u_max
        s_lw = float(np.max(np.abs(lw0_s)))
        s_el = float(np.max(np.abs(ell_rel)))
        if s_el > 0.0 and gamma > (_F64_MAX * 0.25) / s_el:
            big, small = (gamma, s_el) if gamma >= s_el else (s_el, gamma)
            u_sc = (lw0_s / big) / small + (ell_rel / s_el)
            return ((u_sc - float(np.max(u_sc))) * big) * small
        s_max = max(s_lw, gamma * s_el, 1.0)
        u_sc = (lw0_s / s_max) + (gamma * ell_rel) / s_max
        return (u_sc - float(np.max(u_sc))) * s_max


def _ess_from_shift(shift: np.ndarray) -> float:
    with np.errstate(under="ignore"):
        exp_s = np.exp(shift)
        sum_s = float(np.sum(exp_s))
        return (sum_s * sum_s) / float(np.dot(exp_s, exp_s))


def eps_tempered_action_loglik_np(
    logits: np.ndarray,
    legal_mask: np.ndarray,
    obs_action_idx: int,
    *,
    temp: float = 1.5,
    eps_mix: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(ell_plus, struct_valid)` for Layer-1 physics and Layer-2 eps-mixture."""
    z, mask = _as_real_f64(logits, "logits"), _as_bool_mask(legal_mask, "legal_mask")
    if z.ndim != 2 or z.shape[0] < 1 or z.shape[1] < 1 or mask.shape != z.shape:
        raise ValueError(f"Expected matching non-empty 2D [N, A], got {z.shape}, {mask.shape}")
    obs_idx = _check_int(obs_action_idx, "obs_action_idx", 0, z.shape[1] - 1)
    temp_f = _check_float(temp, "temp", 0.0, strict_lo=True)
    eps_f = _check_float(eps_mix, "eps_mix", 0.0, 1.0)
    if not bool(np.all(np.isfinite(z[mask]))):
        raise ValueError("logits must be finite on all legal actions")

    struct_valid = mask[:, obs_idx].copy()
    ell_plus = np.full(z.shape[0], -np.inf, dtype=np.float64)
    if not bool(np.any(struct_valid)) or eps_f == 1.0:
        if eps_f == 1.0:
            ell_plus[struct_valid] = 0.0
        return ell_plus, struct_valid

    # Restrict to structurally valid rows so 0-legal rows and illegal NaN/-inf are ignored.
    z_v, m_v = z[struct_valid], mask[struct_valid]
    z_safe = np.where(m_v, z_v, 0.0)
    with np.errstate(over="ignore", under="ignore"):
        if temp_f >= 1.0:
            z_sc = np.where(m_v, z_safe / temp_f, 0.0)
            z_max = np.max(np.where(m_v, z_sc, -np.inf), axis=1, keepdims=True)
            delta = np.where(m_v, z_sc - z_max, -np.inf)
        else:
            z_max = np.max(np.where(m_v, z_safe, -np.inf), axis=1, keepdims=True)
            delta = np.where(m_v, (z_safe - z_max) / temp_f, -np.inf)
        delta_obs = delta[:, obs_idx]
        if eps_f == 0.0:
            ell_v = np.clip(delta_obs, -_F64_MAX, 0.0)
        else:
            log_sum = np.log(np.sum(np.where(m_v, np.exp(delta), 0.0), axis=1))
            n_legal = np.sum(m_v, axis=1, dtype=np.float64)
            log_1m, log_eps_n = math.log1p(-eps_f), math.log(eps_f) - np.log(n_legal)
            log_p_obs = np.logaddexp(log_1m + (delta_obs - log_sum), log_eps_n)
            log_p_max = np.minimum(np.logaddexp(log_1m - log_sum, log_eps_n), 0.0)
            ell_v = np.where(n_legal <= 1.0, 0.0, np.minimum(log_p_obs - log_p_max, 0.0))
    ell_plus[struct_valid] = ell_v
    return ell_plus, struct_valid


def _prep_root(
    log_w0: np.ndarray, ell_plus: np.ndarray, struct_valid: np.ndarray | None
) -> _Prepped:
    lw0, ell = _as_real_f64(log_w0, "log_w0"), _as_real_f64(ell_plus, "ell_plus")
    if lw0.ndim != 1 or lw0.size < 1 or ell.shape != lw0.shape:
        raise ValueError(f"Expected matching non-empty 1D arrays, got {lw0.shape}, {ell.shape}")
    if bool(np.any(np.isnan(lw0) | np.isposinf(lw0))):
        raise ValueError("log_w0 must not contain NaN or +inf")
    alive0 = np.isfinite(lw0)
    if not bool(np.any(alive0)):
        raise ValueError("log_w0 must contain at least one finite log-weight")
    if bool(np.any(np.isnan(ell) | np.isposinf(ell))):
        raise ValueError("ell_plus must not contain NaN or +inf")
    sv = (
        np.ones(lw0.shape, dtype=bool)
        if struct_valid is None
        else _as_bool_mask(struct_valid, "struct_valid")
    )
    if sv.shape != lw0.shape:
        raise ValueError(f"struct_valid shape {sv.shape} must match log_w0 shape {lw0.shape}")

    surv = alive0 & sv
    if not bool(np.any(surv)):
        lw_a = lw0[alive0]
        with np.errstate(over="ignore", under="ignore"):
            a_sh = lw_a - float(np.max(lw_a))
        ess_a = _norm_shifted(a_sh)[2]
        return (int(lw0.size), alive0, lw_a, a_sh, np.zeros(0), math.inf, ess_a, True)

    ell_s = ell[surv]
    if not bool(np.all(np.isfinite(ell_s))) or bool(np.any(ell_s > 0.0)):
        raise ValueError("ell_plus must be finite and <= 0.0 on every surviving world")
    lw0_s = lw0[surv]
    with np.errstate(over="ignore", under="ignore"):
        lw0_shift = lw0_s - float(np.max(lw0_s))
    _, w0_s, ess_before, log_z0 = _norm_shifted(lw0_shift)

    # Stabilized predictive surprise d_bar = -log(sum_m w0_surv[m] * exp(ell_plus[m])) >= 0.
    with np.errstate(over="ignore", under="ignore"):
        u_expm1 = float(np.dot(w0_s, np.expm1(ell_s)))
    if u_expm1 > -0.5:
        d_bar = max(0.0, -math.log1p(u_expm1))
    else:
        with np.errstate(over="ignore", under="ignore"):
            b = lw0_shift + ell_s
            bm = float(np.max(b))
            d_bar = max(0.0, -(bm + math.log(float(np.sum(np.exp(b - bm)))) - log_z0))
    ell_rel = ell_s - float(np.max(ell_s))
    return (int(lw0.size), surv, lw0_s, lw0_shift, ell_rel, d_bar, ess_before, False)


def _reweight_prepped(
    prep: _Prepped, beta_max: float, q_scale: float, ess_floor_ratio: float, bisect_iters: int
) -> WolPfResult:
    n_w, mask, lw0_s, lw0_shift, ell_rel, d_bar, ess_before, rejected = prep
    log_w1, w1 = np.full(n_w, -np.inf, dtype=np.float64), np.zeros(n_w, dtype=np.float64)
    if rejected:
        lp_a, w_a, _, _ = _norm_shifted(lw0_shift)
        log_w1[mask], w1[mask] = lp_a, w_a
        return WolPfResult(log_w1, w1, math.inf, 0.0, 0.0, ess_before, ess_before, 1.0, False, True)

    scaled_d = (d_bar / q_scale) / q_scale
    gamma_s = 0.0 if (beta_max == 0.0 or math.isinf(scaled_d)) else beta_max / (1.0 + scaled_d)
    ess_target, gamma_eff, floor_active = ess_floor_ratio * ess_before, gamma_s, False
    if gamma_s > 0.0:
        ess_s = _ess_from_shift(_shift_unnorm(lw0_s, lw0_shift, ell_rel, gamma_s))
        if (
            (not math.isfinite(ess_s))
            or ess_s < ess_target
            or (ess_s / ess_before) < ess_floor_ratio
        ):
            floor_active, lo, hi = True, 0.0, gamma_s
            for _ in range(bisect_iters):
                mid = lo + 0.5 * (hi - lo)
                em = _ess_from_shift(_shift_unnorm(lw0_s, lw0_shift, ell_rel, mid))
                if math.isfinite(em) and em >= ess_target and (em / ess_before) >= ess_floor_ratio:
                    lo = mid
                else:
                    hi = mid
            gamma_eff = lo

    shift1 = _shift_unnorm(lw0_s, lw0_shift, ell_rel, gamma_eff)
    lp_s, w_s, ess_after, _ = _norm_shifted(shift1)
    log_w1[mask], w1[mask] = lp_s, w_s
    r = ess_after / ess_before
    return WolPfResult(
        log_w1, w1, d_bar, gamma_s, gamma_eff, ess_before, ess_after, r, floor_active, False
    )


def wol_pf_reweight_np(
    log_w0: np.ndarray,
    ell_plus: np.ndarray,
    struct_valid: np.ndarray | None = None,
    *,
    beta_max: float = 1.0,
    q_scale: float = 2.0,
    ess_floor_ratio: float = 0.50,
    bisect_iters: int = 24,
) -> WolPfResult:
    """Reweight root particles via 4-layer Average-Particle WoL-PF + hard ESS floor.

    Bisection on `[0, gamma_s]` finds the exact largest feasible `gamma_eff` (to
    `gamma_s * 2^-bisect_iters`) on uniform/single-crossing priors. On non-uniform
    multi-modal priors where `ESS(gamma)` can be non-monotone, maintaining the
    feasible lower bracket `ESS(lo) >= ess_floor_ratio * ESS(w0_surv)` (from `lo=0`)
    still strictly guarantees the returned `gamma_eff` satisfies the ESS floor.
    """
    b_f = _check_float(beta_max, "beta_max", 0.0)
    q_f = _check_float(q_scale, "q_scale", 0.0, strict_lo=True)
    fl_f = _check_float(ess_floor_ratio, "ess_floor_ratio", 0.0, 1.0)
    it = _check_int(bisect_iters, "bisect_iters", 1)
    return _reweight_prepped(_prep_root(log_w0, ell_plus, struct_valid), b_f, q_f, fl_f, it)


def fit_wol_pf_ood_cv_np(
    log_w0: np.ndarray,
    ell_plus_grid: np.ndarray,
    world_event: np.ndarray,
    true_label: np.ndarray,
    bot_ids: np.ndarray,
    *,
    struct_valid: np.ndarray | None = None,
    beta_grid: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
    q_scale_grid: Sequence[float] = (0.5, 1.0, 2.0, 4.0),
    ess_floor_ratio: float = 0.50,
    bisect_iters: int = 24,
    prob_eps: float = 1.0e-6,
) -> WolPfOodCvResult:
    """Calibrate `(beta_max, q_scale)` via leave-one-bot-out OOD cross-validation."""
    lw0, ell = _as_real_f64(log_w0, "log_w0"), _as_real_f64(ell_plus_grid, "ell_plus_grid")
    we, y = _as_real_f64(world_event, "world_event"), _as_real_f64(true_label, "true_label")
    bots_raw = np.asarray(bot_ids)
    if lw0.ndim != 2 or lw0.shape[0] < 2 or lw0.shape[1] < 1 or ell.shape != lw0.shape:
        raise ValueError(f"Expected matching 2D [R>=2, N>=1] arrays, got {lw0.shape}, {ell.shape}")
    r_cnt, n_w = lw0.shape
    if we.ndim not in (2, 3) or we.shape[:2] != (r_cnt, n_w) or (we.ndim == 3 and we.shape[2] < 1):
        raise ValueError(f"world_event shape {we.shape} incompatible with {lw0.shape}")
    if y.shape != ((r_cnt,) if we.ndim == 2 else (r_cnt, we.shape[2])):
        raise ValueError(f"true_label shape {y.shape} incompatible with world_event {we.shape}")
    _check_unit(y, "true_label")
    if bots_raw.shape != (r_cnt,):
        raise ValueError(f"bot_ids must have shape ({r_cnt},), got {bots_raw.shape}")
    if bots_raw.dtype == np.bool_ or not np.issubdtype(bots_raw.dtype, np.integer):
        raise TypeError(f"bot_ids must have integer dtype, got {bots_raw.dtype}")
    if bots_raw.dtype == np.uint64 and bool(np.any(bots_raw > _I64_MAX_U64)):
        raise ValueError("bot_ids uint64 values must not exceed int64 max")
    bots = bots_raw.astype(np.int64, copy=False)
    u_bots = [int(b) for b in np.unique(bots)]
    if len(u_bots) < 2:
        raise ValueError(f"bot_ids must contain at least 2 distinct bots, got {u_bots}")
    sv_arr = None if struct_valid is None else _as_bool_mask(struct_valid, "struct_valid")
    if sv_arr is not None and sv_arr.shape != (r_cnt, n_w):
        raise ValueError(f"struct_valid shape {sv_arr.shape} must match {(r_cnt, n_w)}")
    betas = [_check_float(b, "beta_grid entry", 0.0) for b in beta_grid]
    qs = [_check_float(q, "q_scale_grid entry", 0.0, strict_lo=True) for q in q_scale_grid]
    if not betas or not qs:
        raise ValueError("beta_grid and q_scale_grid must be non-empty")
    floor_f = _check_float(ess_floor_ratio, "ess_floor_ratio", 0.0, 1.0)
    iters = _check_int(bisect_iters, "bisect_iters", 1)
    eps_p = _check_float(prob_eps, "prob_eps", _F64_EPS, 0.5, strict_hi=True)

    sv_rows = [None] * r_cnt if sv_arr is None else [sv_arr[r] for r in range(r_cnt)]
    preps = [_prep_root(lw0[r], ell[r], sv_rows[r]) for r in range(r_cnt)]
    alive = np.isfinite(lw0)
    _check_unit(we[alive], "world_event on alive worlds")
    we_c = np.where(alive if we.ndim == 2 else alive[:, :, None], we, 0.0)
    bm, cands = {b: (bots == b) for b in u_bots}, [(bv, qv) for bv in betas for qv in qs]
    ess_m = np.empty((len(cands), r_cnt), dtype=np.float64)
    grid: list[WolPfCvGridEntry] = []

    for ci, (bv, qv) in enumerate(cands):
        w1_all, fl_c = np.empty((r_cnt, n_w), dtype=np.float64), 0
        for r in range(r_cnt):
            res = _reweight_prepped(preps[r], bv, qv, floor_f, iters)
            w1_all[r], ess_m[ci, r], fl_c = res.w1, res.ess_ratio, fl_c + int(res.floor_active)
        p_h = np.einsum("rn,rn...->r...", w1_all, we_c)
        p_c = np.clip(p_h, eps_p, 1.0 - eps_p)
        with np.errstate(divide="ignore", invalid="ignore"):
            nll_r = -(
                np.where(y > 0.0, y * np.log(p_c), 0.0)
                + np.where(y < 1.0, (1.0 - y) * np.log1p(-p_c), 0.0)
            )
        br_r = (p_h - y) ** 2
        if we.ndim == 3:
            nll_r, br_r = np.mean(nll_r, axis=1), np.mean(br_r, axis=1)
        pn = {b: float(np.mean(nll_r[bm[b]])) for b in u_bots}
        pb = {b: float(np.mean(br_r[bm[b]])) for b in u_bots}
        mn, mb = float(np.mean(list(pn.values()))), float(np.mean(list(pb.values())))
        p01, mn_e = float(np.percentile(ess_m[ci], 1.0)), float(np.min(ess_m[ci]))
        grid.append(WolPfCvGridEntry(bv, qv, mn, mb, p01, mn_e, fl_c / r_cnt, pn, pb))

    def _pick(tr: list[int]) -> int:
        best_i, best_k = -1, None
        for idx, e in enumerate(grid):
            if any(
                (not bool(np.all(np.isfinite(ess_m[idx, bm[b]]))))
                or float(np.min(ess_m[idx, bm[b]])) < floor_f
                for b in tr
            ):
                continue
            tn = float(np.mean([e.per_bot_nll[b] for b in tr]))
            tb = float(np.mean([e.per_bot_brier[b] for b in tr]))
            if not (math.isfinite(tn) and math.isfinite(tb)):
                continue
            k = (tn, tb, e.beta_max, e.q_scale)
            if best_k is None or k < best_k:
                best_k, best_i = k, idx
        if best_k is None:
            raise RuntimeError("No feasible finite candidate satisfies ess_floor_ratio")
        return best_i

    folds, oof = [], np.empty(r_cnt, dtype=np.float64)
    for h in u_bots:
        sel = _pick([b for b in u_bots if b != h])
        e, hm = grid[sel], bm[h]
        he = ess_m[sel, hm]
        oof[hm] = he
        nh, hn, hb = int(np.sum(hm)), e.per_bot_nll[h], e.per_bot_brier[h]
        hp01, hmin = float(np.percentile(he, 1.0)), float(np.min(he))
        folds.append(WolPfCvFoldResult(h, nh, e.beta_max, e.q_scale, hn, hb, hp01, hmin))
    b = grid[_pick(u_bots)]
    ln = float(np.mean([f.heldout_nll for f in folds]))
    lb = float(np.mean([f.heldout_brier for f in folds]))
    lp01, lmin = float(np.percentile(oof, 1.0)), float(np.min(oof))
    bm_v, qm_v, mn_v, mb_v = b.beta_max, b.q_scale, b.mean_nll, b.mean_brier
    p01_v, min_v = b.p01_ess_ratio, b.min_ess_ratio
    return WolPfOodCvResult(
        bm_v, qm_v, mn_v, mb_v, p01_v, min_v, ln, lb, lp01, lmin, tuple(folds), tuple(grid)
    )
