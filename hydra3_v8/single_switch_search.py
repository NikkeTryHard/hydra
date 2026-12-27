"""Observation-contingent single-switch continuation search & option-value brackets (Report #8).

Pure-FP64 NumPy implementation (zero JAX/GPU/TPU imports) for Report #8 §§3.2-3.5:
1. `compute_info_level_bracket_np`: exact `V_coarse <= V_legal <= V_hidden` option-value
   sandwich enforcing $O$-measurable legality within active strata (§3.2).
2. `fit_and_crossfit_legal_switch_rule_np`: Version A offline-fitted SVD ridge legal
   continuation rule with strict cluster cross-fitting to eliminate winner's curse (§§3.4-3.5).
3. `run_sparse_single_switch_root_np`: sparse Horvitz-Thompson single-switch root estimator
   reusing `solve_optimal_switch_rho_np` and `single_switch_estimate_np` (§3.3).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from hydra3_v8.report8_primitives import single_switch_estimate_np, solve_optimal_switch_rho_np

__all__ = [
    "CrossFitSwitchRuleResult",
    "InfoLevelBracket",
    "SparseSwitchRootResult",
    "compute_info_level_bracket_np",
    "fit_and_crossfit_legal_switch_rule_np",
    "predict_legal_switch_actions_np",
    "run_sparse_single_switch_root_np",
]

_REAL_T = (int, float, np.integer, np.floating)
_F64_EPS = float(np.finfo(np.float64).eps)
_F64_TINY = float(np.finfo(np.float64).tiny)
_LOG_F64_TINY = math.log(_F64_TINY)
_INT64_MAX = int(np.iinfo(np.int64).max)
_BRACKET_TOL, _ZERO_DELTA_TOL = 1.0e-11, 1.0e-12


def _check_int(val: object, name: str, lo: int) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(val).__name__}")
    if (out := int(val)) < lo:
        raise ValueError(f"{name} must be >= {lo}, got {out}")
    return out


def _check_float(
    val: object, name: str, lo: float, hi: float | None = None, *, strict_lo: bool = False
) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, _REAL_T):
        raise TypeError(f"{name} must be a real number, got {type(val).__name__}")
    out = float(val)
    bad = (out <= lo) if strict_lo else (out < lo)
    if not math.isfinite(out) or bad or (hi is not None and out > hi):
        raise ValueError(f"{name} out of range, got {val!r}")
    return out


def _as_real_f64(arr: object, name: str, *, ndim: int, finite: bool = True) -> np.ndarray:
    raw = np.asarray(arr)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.number) or np.iscomplexobj(raw):
        raise TypeError(f"{name} must have real numeric dtype, got {raw.dtype}")
    out = raw.astype(np.float64, copy=False)
    if out.ndim != ndim or (finite and not bool(np.all(np.isfinite(out)))):
        raise ValueError(f"{name} must be finite {ndim}D, got shape {out.shape}")
    return out


def _as_int64_1d(arr: object, name: str, length: int) -> np.ndarray:
    raw = np.asarray(arr)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.integer):
        raise TypeError(f"{name} must have integer dtype, got {raw.dtype}")
    if raw.shape != (length,):
        raise ValueError(f"{name} must have shape ({length},), got {raw.shape}")
    if raw.dtype == np.uint64 and bool(np.any(raw > _INT64_MAX)):
        raise ValueError(f"{name} uint64 values exceed int64 max ({_INT64_MAX})")
    return raw.astype(np.int64, copy=False)


def _as_bool_arr(arr: object, name: str, shape: tuple[int, ...]) -> np.ndarray:
    raw = np.asarray(arr)
    if raw.dtype != np.bool_:
        raise TypeError(f"{name} must have bool dtype, got {raw.dtype}")
    if raw.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {raw.shape}")
    return raw


def _norm_weights(world_weights: object | None, n_w: int) -> np.ndarray:
    if world_weights is None:
        return np.full(n_w, 1.0 / float(n_w), dtype=np.float64)
    w = _as_real_f64(world_weights, "world_weights", ndim=1)
    if w.shape != (n_w,) or bool(np.any(w < 0.0)):
        raise ValueError(f"world_weights must be >= 0 with shape ({n_w},)")
    w_max = float(np.max(w))
    if w_max <= 0.0:
        raise ValueError("world_weights must have strictly positive sum")
    w_s = w / w_max
    return np.asarray(w_s / float(np.sum(w_s)), dtype=np.float64)


@dataclass(frozen=True, slots=True)
class InfoLevelBracket:
    """Option-value bracket `V_coarse <= V_legal <= V_hidden` (Report #8 §3.2)."""

    v_coarse: float
    v_legal: float
    v_hidden: float
    delta_legal: float
    delta_private: float
    total_gap: float
    recoverable_share: float
    coarse_action: int
    has_global_legal_action: bool
    stratum_weights: np.ndarray
    stratum_values: np.ndarray
    stratum_best_actions: np.ndarray


def compute_info_level_bracket_np(
    y_action_vals: np.ndarray,
    obs_stratum_ids: np.ndarray,
    legal_mask: np.ndarray,
    world_weights: np.ndarray | None = None,
    *,
    num_strata: int | None = None,
) -> InfoLevelBracket:
    """Compute exact `V_coarse <= V_legal <= V_hidden` bracket with strict $O$-measurable legality.

    Illegal entries (`~legal_mask`) may hold `-inf`/`NaN` and are ignored. `legal_mask` must be
    constant across all positive-weight worlds sharing an `obs_stratum_id`. `V_coarse` takes the
    best fixed globally legal action, falling back to deterministic per-stratum legal fallback
    `fb(s) = argmax(legal_mask[s])` (action `0` when legal, else lowest legal action) when no
    single action is globally legal. `V_legal` averages worlds inside each stratum BEFORE max.
    """
    y = _as_real_f64(y_action_vals, "y_action_vals", ndim=2, finite=False)
    n_w, n_a = int(y.shape[0]), int(y.shape[1])
    if n_w < 1 or n_a < 1:
        raise ValueError(f"y_action_vals must be non-empty 2D, got shape {y.shape}")
    mask = _as_bool_arr(legal_mask, "legal_mask", (n_w, n_a))
    if not bool(np.all(np.any(mask, axis=1))):
        raise ValueError("legal_mask must contain at least one legal action per world")
    if not bool(np.all(np.isfinite(y[mask]))):
        raise ValueError("y_action_vals must be finite on all legal entries")
    s_ids = _as_int64_1d(obs_stratum_ids, "obs_stratum_ids", n_w)
    min_s, max_s = int(np.min(s_ids)), int(np.max(s_ids))
    n_s = max_s + 1 if num_strata is None else _check_int(num_strata, "num_strata", 1)
    if min_s < 0 or max_s >= n_s:
        raise ValueError(f"obs_stratum_ids range [{min_s}, {max_s}] outside [0, {n_s - 1}]")
    w = _norm_weights(world_weights, n_w)
    active = w > 0.0
    s_w = np.bincount(s_ids, weights=w, minlength=n_s).astype(np.float64)

    act_s, act_m = s_ids[active], mask[active]
    any_l = np.column_stack([np.bincount(act_s, act_m[:, a], n_s) > 0 for a in range(n_a)])
    all_l = ~np.column_stack([np.bincount(act_s, ~act_m[:, a], n_s) > 0 for a in range(n_a)])
    if not bool(np.all(np.all(any_l == all_l, axis=1)[s_w > 0.0])):
        raise ValueError("legal_mask must be constant within each active obs_stratum_id")

    # Mask illegal entries before scaling by active y_max so extreme magnitudes/cancellations stay exact.
    y_clean = np.where(mask, y, 0.0)
    y_fb = y_clean[np.arange(n_w, dtype=np.int64), np.argmax(mask, axis=1)]
    y_eff = np.where(mask, y_clean, y_fb[:, None])
    y_max = float(np.max(np.abs(y_eff[active])))
    y_n = np.where(active[:, None], y_eff, 0.0) / y_max if y_max > 0.0 else np.zeros_like(y_eff)

    g_leg = np.all(mask[active], axis=0)
    has_g = bool(np.any(g_leg))
    if has_g:
        g_m = np.where(g_leg, w @ y_n, -math.inf)
        coarse_a, v_c_n = int(np.argmax(g_m)), float(np.max(g_m))
    else:
        coarse_a, v_c_n = 0, float(np.dot(w, y_n[:, 0]))

    s_wy_n = np.column_stack([np.bincount(s_ids, w * y_n[:, a], n_s) for a in range(n_a)])
    s_vals_n, s_best = np.zeros(n_s, dtype=np.float64), np.full(n_s, -1, dtype=np.int64)
    v_l_n = 0.0
    for s in np.flatnonzero(s_w > 0.0).tolist():
        wy_s = np.where(all_l[s], s_wy_n[s], -math.inf)
        s_best[s] = best_a = int(np.argmax(wy_s))
        best_wy = float(s_wy_n[s, best_a])
        s_vals_n[s] = best_wy / float(s_w[s])
        v_l_n += best_wy

    v_h_n = float(np.dot(w, np.max(np.where(mask, y_n, -math.inf), axis=1)))
    y_sc_n = float(np.dot(w, np.max(np.abs(y_n), axis=1)))
    tol_n = _BRACKET_TOL * max(1.0 if y_max == 0.0 else y_sc_n, abs(v_c_n), abs(v_l_n), abs(v_h_n))
    if v_l_n < v_c_n - tol_n or v_h_n < v_l_n - tol_n:
        raise AssertionError(f"Bracket violated: {v_c_n:.12g}, {v_l_n:.12g}, {v_h_n:.12g}")

    dl_n, dp_n, gap_n = max(0.0, v_l_n - v_c_n), max(0.0, v_h_n - v_l_n), max(0.0, v_h_n - v_c_n)
    rec = min(1.0, max(0.0, dl_n / gap_n)) if gap_n > 0.0 else math.nan
    v_c, v_l, v_h = v_c_n * y_max, v_l_n * y_max, v_h_n * y_max
    d_l, d_p, gap = dl_n * y_max, dp_n * y_max, gap_n * y_max
    s_vals = np.asarray(s_vals_n * y_max, dtype=np.float64)
    return InfoLevelBracket(v_c, v_l, v_h, d_l, d_p, gap, rec, coarse_a, has_g, s_w, s_vals, s_best)


def _fit_ridge(
    x: np.ndarray, mask: np.ndarray, a0: np.ndarray, dy: np.ndarray, trn: np.ndarray, l2_reg: float
) -> np.ndarray:
    """Fit per-action L2 linear advantage weights via scale-normalized SVD."""
    f_dim, n_act = int(x.shape[1]), int(mask.shape[1])
    w_mat = np.zeros((f_dim, n_act), dtype=np.float64)
    for act in range(n_act):
        sel = trn & mask[:, act] & (a0 != act)
        if not bool(np.any(sel)):
            continue
        xs, ys = x[sel], dy[sel, act]
        sx, sy = float(np.max(np.abs(xs))), float(np.max(np.abs(ys)))
        if sx == 0.0 or sy == 0.0:
            continue
        xn, yn = xs / sx, ys / sy
        with np.errstate(over="ignore", under="ignore"):
            reg_eff = (l2_reg / sx) / sx
        if math.isinf(reg_eff):
            v = xn.T @ yn
            vm = float(np.max(np.abs(v)))
            log_sc = (
                math.log(vm) + math.log(sx) + math.log(sy) - math.log(l2_reg)
                if vm > 0
                else -math.inf
            )
        else:
            u, s, vt = np.linalg.svd(xn, full_matrices=False)
            s_floor = 1.0e-15 * max(1.0, float(s[0]))
            pos = s > s_floor
            fac = np.where(pos, s / np.where(pos, s * s + reg_eff, 1.0), 0.0)
            v = vt.T @ (fac * (u.T @ yn))
            vm = float(np.max(np.abs(v)))
            log_sc = math.log(vm) + math.log(sy) - math.log(sx) if vm > 0.0 else -math.inf
        if vm == 0.0 or log_sc < -745.0:
            continue
        if log_sc > 709.78:
            raise ValueError("Ridge advantage weights overflowed FP64")
        w_col = (v / vm) * math.exp(log_sc)
        if not bool(np.all(np.isfinite(w_col))):
            raise ValueError("Ridge advantage weights became non-finite")
        w_mat[:, act] = w_col
    return w_mat


def _select_switch(
    x: np.ndarray, mask: np.ndarray, a0: np.ndarray, w_rule: np.ndarray, margin: float
) -> np.ndarray:
    n_rows = int(x.shape[0])
    if n_rows == 0:
        return a0.copy()
    sx, sw = float(np.max(np.abs(x))), float(np.max(np.abs(w_rule)))
    if sx == 0.0 or sw == 0.0:
        return a0.copy()
    rows = np.arange(n_rows, dtype=np.int64)
    alt = mask.copy()
    alt[rows, a0] = False
    scores_n = (x / sx) @ (w_rule / sw)
    with np.errstate(over="ignore", under="ignore"):
        margin_n = (margin / sx) / sw
    mp = np.where(alt, scores_n, -math.inf)
    best = np.argmax(mp, axis=1).astype(np.int64)
    return np.where(np.any(alt, axis=1) & (mp[rows, best] > margin_n), best, a0).astype(np.int64)


def predict_legal_switch_actions_np(
    obs_features: np.ndarray,
    legal_mask: np.ndarray,
    actor_action: np.ndarray,
    w_rule: np.ndarray,
    *,
    min_margin: float = 0.0,
) -> np.ndarray:
    """Select strictly legal observation-contingent switch actions from linear rule `w_rule`."""
    x = _as_real_f64(obs_features, "obs_features", ndim=2)
    w_mat = _as_real_f64(w_rule, "w_rule", ndim=2)
    n_rows, f_dim, n_act = int(x.shape[0]), int(x.shape[1]), int(w_mat.shape[1])
    if f_dim < 1 or w_mat.shape[0] != f_dim or n_act < 1:
        raise ValueError(f"Invalid shapes: obs={x.shape}, w_rule={w_mat.shape}")
    mask = _as_bool_arr(legal_mask, "legal_mask", (n_rows, n_act))
    a0 = _as_int64_1d(actor_action, "actor_action", n_rows)
    if bool(np.any((a0 < 0) | (a0 >= n_act))) or not bool(np.all(mask[np.arange(n_rows), a0])):
        raise ValueError("actor_action must be legal and in [0, A - 1]")
    return _select_switch(x, mask, a0, w_mat, _check_float(min_margin, "min_margin", 0.0))


@dataclass(frozen=True, slots=True)
class CrossFitSwitchRuleResult:
    """Cluster cross-fitted offline legal switch rule evaluation (Report #8 §§3.4-3.5)."""

    mean_gain: float
    se: float
    z_score: float
    disagreement_rate: float
    naive_insample_gain: float
    optimism_gap: float
    oof_actions: np.ndarray
    oof_gains: np.ndarray
    insample_actions: np.ndarray
    fold_ids: np.ndarray
    w_full: np.ndarray
    n_folds: int
    n_clusters: int


def fit_and_crossfit_legal_switch_rule_np(
    obs_features: np.ndarray,
    legal_mask: np.ndarray,
    actor_action: np.ndarray,
    paired_delta_y: np.ndarray,
    cluster_ids: np.ndarray,
    *,
    n_folds: int = 5,
    l2_reg: float = 1.0,
    min_margin: float = 0.0,
) -> CrossFitSwitchRuleResult:
    """Fit Version-A linear legal switch rule and evaluate strictly out-of-fold by cluster."""
    x = _as_real_f64(obs_features, "obs_features", ndim=2)
    dy = _as_real_f64(paired_delta_y, "paired_delta_y", ndim=2, finite=False)
    n_r, f_d, n_a = int(x.shape[0]), int(x.shape[1]), int(dy.shape[1])
    if n_r < 2 or f_d < 1 or dy.shape[0] != n_r or n_a < 1:
        raise ValueError(f"Invalid shapes: obs={x.shape}, paired_delta_y={dy.shape}")
    mask = _as_bool_arr(legal_mask, "legal_mask", (n_r, n_a))
    if not bool(np.all(np.any(mask, axis=1))):
        raise ValueError("legal_mask must contain at least one legal action per row")
    if not bool(np.all(np.isfinite(dy[mask]))):
        raise ValueError("paired_delta_y must be finite on all legal entries")
    a0 = _as_int64_1d(actor_action, "actor_action", n_r)
    rows = np.arange(n_r, dtype=np.int64)
    if bool(np.any((a0 < 0) | (a0 >= n_a))) or not bool(np.all(mask[rows, a0])):
        raise ValueError("actor_action must be legal and in [0, A - 1]")
    if float(np.max(np.abs(dy[rows, a0]))) > _ZERO_DELTA_TOL:
        raise ValueError("paired_delta_y must be 0.0 at actor_action in every row")
    c_ids = _as_int64_1d(cluster_ids, "cluster_ids", n_r)
    k_f = _check_int(n_folds, "n_folds", 2)
    reg = _check_float(l2_reg, "l2_reg", 0.0, strict_lo=True)
    margin = _check_float(min_margin, "min_margin", 0.0)

    # Balanced deterministic cluster-to-fold assignment (strictly zero cluster leakage).
    uniq, inv, counts = np.unique(c_ids, return_inverse=True, return_counts=True)
    n_c = int(uniq.size)
    if n_c < k_f:
        raise ValueError(f"Need at least n_folds={k_f} unique clusters, got {n_c}")
    f_rows, f_cls, c_fold = [0] * k_f, [0] * k_f, np.empty(n_c, dtype=np.int64)
    for c in sorted(range(n_c), key=lambda i: (-int(counts[i]), int(uniq[i]))):
        f = min(range(k_f), key=lambda k: (f_rows[k], f_cls[k], k))
        c_fold[c], f_rows[f], f_cls[f] = f, f_rows[f] + int(counts[c]), f_cls[f] + 1
    f_ids = c_fold[inv]

    oof_a = np.empty(n_r, dtype=np.int64)
    for k in range(k_f):
        val = f_ids == k
        w_k = _fit_ridge(x, mask, a0, dy, ~val, reg)
        oof_a[val] = _select_switch(x[val], mask[val], a0[val], w_k, margin)
    oof_g = np.asarray(dy[rows, oof_a], dtype=np.float64)

    # Scale-safe cluster SE with cancellation-dust guard on centered residuals.
    g_sc = float(np.max(np.abs(oof_g)))
    if g_sc == 0.0:
        mg, se, z = 0.0, 0.0, 0.0
    else:
        oof_s = oof_g / g_sc
        mg_s = float(np.mean(oof_s))
        mg = mg_s * g_sc
        u_s = np.bincount(inv, weights=oof_s - mg_s, minlength=n_c).astype(np.float64)
        sc_u = float(np.max(np.abs(u_s)))
        se_s = (
            0.0
            if sc_u == 0.0
            else (sc_u / n_r) * math.sqrt((n_c / (n_c - 1)) * float(np.sum((u_s / sc_u) ** 2)))
        )
        dust = 64.0 * _F64_EPS
        se = 0.0 if sc_u <= dust * float(np.max(counts)) else se_s * g_sc
        mg_z = 0.0 if abs(mg_s) <= dust else mg
        z = mg_z / se if se > 0.0 else (0.0 if mg_z == 0.0 else math.copysign(math.inf, mg_z))

    w_full = _fit_ridge(x, mask, a0, dy, np.ones(n_r, dtype=bool), reg)
    in_a = _select_switch(x, mask, a0, w_full, margin)
    in_g = np.asarray(dy[rows, in_a], dtype=np.float64)
    in_sc = float(np.max(np.abs(in_g)))
    ng = 0.0 if in_sc == 0.0 else float(np.mean(in_g / in_sc)) * in_sc
    dis_r = float(np.mean(oof_a != a0))
    return CrossFitSwitchRuleResult(
        mg, se, z, dis_r, ng, ng - mg, oof_a, oof_g, in_a, f_ids, w_full, k_f, n_c
    )


@dataclass(frozen=True, slots=True)
class SparseSwitchRootResult:
    """Sparse Horvitz-Thompson single-switch root continuation search result (Report #8 §3.3)."""

    q0: float
    q1_hat: float
    y_hat: np.ndarray
    y1_forked_masked: np.ndarray
    rho_opt: np.ndarray
    rho_uniform_disagree: np.ndarray
    rho_uniform_all: np.ndarray
    fork_mask: np.ndarray
    n_disagree: int
    n_forks: int
    expected_fork_cost_frac: float
    realized_fork_cost_frac: float
    var_hat_ht: float
    pred_var_opt: float
    pred_var_uniform_disagree: float
    pred_var_uniform_all: float
    var_reduction_vs_uniform_disagree: float
    var_reduction_vs_uniform_all: float


def run_sparse_single_switch_root_np(
    y0_worlds: np.ndarray,
    y1_worlds_oracle_or_lazy: np.ndarray | Callable[[np.ndarray], np.ndarray],
    disagree_mask: np.ndarray,
    pred_s2: np.ndarray,
    fork_cost: np.ndarray,
    *,
    budget_frac: float = 0.20,
    world_weights: np.ndarray | None = None,
    seed: int = 0,
) -> SparseSwitchRootResult:
    """Run sparse single-switch HT root search with optimal capped-sqrt `rho*` (Report #8 §3.3)."""
    y0 = _as_real_f64(y0_worlds, "y0_worlds", ndim=1)
    k_w = int(y0.shape[0])
    if k_w < 1:
        raise ValueError("y0_worlds must be non-empty 1D")
    dis_m = _as_bool_arr(disagree_mask, "disagree_mask", (k_w,))
    s2 = _as_real_f64(pred_s2, "pred_s2", ndim=1)
    cost = _as_real_f64(fork_cost, "fork_cost", ndim=1)
    if s2.shape != (k_w,) or bool(np.any(s2 < 0.0)):
        raise ValueError("pred_s2 must match y0_worlds and be >= 0")
    if cost.shape != (k_w,) or bool(np.any(cost <= 0.0)):
        raise ValueError("fork_cost must match y0_worlds and be > 0")
    b_frac, seed_i = _check_float(budget_frac, "budget_frac", 0.0, 1.0), _check_int(seed, "seed", 0)
    w = _norm_weights(world_weights, k_w)

    # Pre-scale cost by max so sum(cost) never overflows; fail closed on unbiasedness violations.
    c_max = float(np.max(cost))
    cost_s = cost / c_max
    if bool(np.any(cost_s <= 0.0)):
        cost_s = np.maximum(cost / (c_max / 1.0e150), _F64_TINY)
    tot_cs = float(np.sum(cost_s))
    act_d = dis_m & (w > 0.0)
    if bool(np.any(act_d)):
        if b_frac <= 0.0:
            raise ValueError("budget_frac must be > 0 when active disagreeing worlds exist")
        if bool(np.any(s2[act_d] <= 0.0)):
            raise ValueError("pred_s2 must be > 0 on all active disagreeing worlds")
        log_eff = np.log(w[act_d]) + 0.5 * np.log(s2[act_d])
        log_rel = log_eff - float(np.max(log_eff))
        s2_scaled = np.zeros(k_w, dtype=np.float64)
        s2_scaled[act_d] = np.exp(np.maximum(2.0 * log_rel, _LOG_F64_TINY))
        rho = solve_optimal_switch_rho_np(s2_scaled, cost_s, b_frac * (tot_cs / float(k_w)))
        rho = np.where(act_d, rho, 0.0).astype(np.float64)
        if not bool(np.all(rho[act_d] > 0.0)):
            raise ValueError("Optimal rho underflowed to 0 on an active disagreeing world")
    else:
        rho = np.zeros(k_w, dtype=np.float64)

    f_mask = (rho > 0.0) & (np.random.default_rng(seed_i).random(k_w) < rho)
    f_idx = np.flatnonzero(f_mask)
    y1_m = np.full(k_w, np.nan, dtype=np.float64)
    if callable(y1_worlds_oracle_or_lazy):
        if f_idx.size > 0:
            y1_sub = _as_real_f64(y1_worlds_oracle_or_lazy(f_idx), "y1_lazy", ndim=1)
            if y1_sub.shape != (int(f_idx.size),):
                raise ValueError(f"y1_lazy shape {y1_sub.shape} != ({int(f_idx.size)},)")
            y1_m[f_idx] = y1_sub
    else:
        y1_r = _as_real_f64(y1_worlds_oracle_or_lazy, "y1_worlds", ndim=1, finite=False)
        if y1_r.shape != (k_w,):
            raise ValueError(f"y1_worlds shape {y1_r.shape} != ({k_w},)")
        y1_m[f_idx] = y1_r[f_idx]

    with np.errstate(over="ignore", under="ignore"):
        ht = single_switch_estimate_np(y0, y1_m, f_mask, rho)
    if not bool(np.all(np.isfinite(ht.y_hat))):
        raise ValueError("Single-switch y_hat overflowed FP64")

    ht_m = f_mask & (rho < 1.0)
    if bool(np.any(ht_m)):
        with np.errstate(over="ignore", under="ignore"):
            vh_v = float(
                np.sum(((w[ht_m] * (y1_m[ht_m] - y0[ht_m])) / rho[ht_m]) ** 2 * (1.0 - rho[ht_m]))
            )
        vh = vh_v if math.isfinite(vh_v) else math.inf
    else:
        vh = 0.0

    exp_cs, real_cs = float(np.sum(cost_s * rho)), float(np.sum(cost_s[f_mask]))
    d_cs = float(np.sum(cost_s[act_d]))
    r_udis = np.where(act_d, min(1.0, exp_cs / d_cs), 0.0) if d_cs > 0.0 else np.zeros(k_w)
    r_uall = np.full(k_w, min(1.0, exp_cs / tot_cs), dtype=np.float64)

    def _pvar(r: np.ndarray) -> float:
        if not bool(np.any(act_d)):
            return 0.0
        rk = r[act_d]
        if bool(np.any(rk <= 0.0)):
            return math.inf
        lt1 = rk < 1.0
        if not bool(np.any(lt1)):
            return 0.0
        with np.errstate(over="ignore", under="ignore"):
            rm, wm, sm = rk[lt1], w[act_d][lt1], s2[act_d][lt1]
            log_t = 2.0 * np.log(wm) + np.log(sm) + np.log1p(-rm) - np.log(rm)
            val = float(np.sum(np.exp(log_t)))
        return val if math.isfinite(val) else math.inf

    def _vred(vo: float, vb: float) -> float:
        return (
            max(0.0, 1.0 - vo / vb)
            if (math.isfinite(vb) and vb > 0.0 and math.isfinite(vo))
            else 0.0
        )

    vo, vd, va = _pvar(rho), _pvar(r_udis), _pvar(r_uall)
    q0, q1 = float(np.dot(w, y0)), float(np.dot(w, ht.y_hat))
    nd, nf, ef, rf = int(np.sum(dis_m)), int(f_idx.size), exp_cs / tot_cs, real_cs / tot_cs
    yh, ru, ra, fm, rd, r1 = ht.y_hat, r_udis, r_uall, f_mask, _vred(vo, vd), _vred(vo, va)
    return SparseSwitchRootResult(
        q0, q1, yh, y1_m, rho, ru, ra, fm, nd, nf, ef, rf, vh, vo, vd, va, rd, r1
    )
