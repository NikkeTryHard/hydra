"""Exact Unbiased PEMC Control Variates & Paired-CRN Heteroscedastic Top-Two BAI.

Pure FP64 NumPy implementation for Hydra3 v8 flat full-kyoku belief search:
`pemc_estimate_action_values` (arXiv:2412.11257v4), `PairedCrnEbTcAllocator`
(`PAN` arXiv:2310.19319v2 + `EB-TC_eps` arXiv:2305.16041), and `simulate_fixed_sh_vs_ebtc`.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np

BetaMode = Literal["cross_fit", "shrunk_ols", "fixed_1"]
EvalBatchFn = Callable[
    [tuple[int, ...], tuple[tuple[int, int], ...]], tuple[np.ndarray, np.ndarray]
]
_VTINY, _WTINY, _DFLOOR = 1.0e-30, 1.0e-12, 1.0e-24


@dataclass(frozen=True)
class PemcResult:
    """Outputs of the exact unbiased PEMC control-variate action-value estimator."""

    q_pemc: np.ndarray
    q_raw: np.ndarray
    beta: np.ndarray
    rho: np.ndarray
    var_raw: np.ndarray
    var_pemc: np.ndarray
    variance_reduction_factor: np.ndarray
    pair_diff_var: np.ndarray


@dataclass(frozen=True)
class EbTcBatch:
    """Next micro-batch of CRN rollouts scheduled by `PairedCrnEbTcAllocator`."""

    arms: tuple[int, ...]
    world_slices: tuple[tuple[int, int], ...]
    is_warm_start: bool
    leader: int | None
    challenger: int | None
    z_min: float | None


@dataclass(frozen=True)
class EbTcResult:
    """Final action selection of `PairedCrnEbTcAllocator`.

    Note: adaptive allocation introduces optional-stopping bias into `mu_pemc`;
    use `best_arm` for decision selection, not `mu_pemc` as an unbiased RL target.
    """

    best_arm: int
    mu_pemc: np.ndarray
    scores: np.ndarray
    beta: np.ndarray
    arm_counts: np.ndarray
    total_rollouts: int
    z_challengers: np.ndarray


@dataclass(frozen=True)
class ShVsEbTcSummary:
    """Regret and accuracy summary comparing Fixed SH vs Paired-CRN EB-TC_eps + PEMC."""

    n_trials: int
    m_arms: int
    budget: int
    sh_rollouts: int
    ebtc_rollouts: int
    sh_mean_regret: float
    ebtc_mean_regret: float
    regret_reduction_pct: float
    sh_top1_acc: float
    ebtc_top1_acc: float


def _norm_w(w: np.ndarray | None, n: int, name: str) -> tuple[np.ndarray, float]:
    if w is None:
        return np.full(n, 1.0 / float(n), dtype=np.float64), float(n)
    a = np.asarray(w, dtype=np.float64)
    if a.shape != (n,) or not bool(np.all(np.isfinite(a))) or bool(np.any(a < 0.0)):
        raise ValueError(f"{name} must be finite non-negative shape ({n},), got {a.shape}")
    a_max = float(np.max(a)) if n > 0 else 0.0
    if a_max <= 0.0:
        raise ValueError(f"{name} must have positive sum")
    a_sc = a / a_max
    p = a_sc / float(np.sum(a_sc))
    return p, 1.0 / max(float(np.sum(p * p)), 1.0e-300)


def _shrunk_beta(
    s_fg: np.ndarray,
    s_gg: np.ndarray,
    s_ff: np.ndarray,
    g_abs: np.ndarray,
    dof: np.ndarray,
    prior_n: float,
    fn_sc: float,
    apply_shrink: bool,
) -> np.ndarray:
    """Scale-invariant, F_{-i}-measurable James-Stein + ridge PEMC slope with Cauchy guard."""
    sd_f, sd_g = np.sqrt(np.maximum(s_ff, 0.0)), np.sqrt(np.maximum(s_gg, 0.0))
    ok = (dof > 2.0 + _WTINY) & (sd_g > 1.0e-13 * g_abs) & (sd_g > 1.0e-150)
    sd_g_s = np.where(ok, sd_g, 1.0)
    b_ols = np.where(ok, (s_fg / sd_g_s) / sd_g_s, 0.0)
    if not apply_shrink:
        return fn_sc * b_ols
    den_r = sd_f * sd_g_s
    r = np.where(
        ok & (den_r > 0.0), np.clip(s_fg / np.where(den_r > 0.0, den_r, 1.0), -1.0, 1.0), 0.0
    )
    r2, dof_e = r * r, np.maximum(dof - 2.0, 0.0)
    num = dof_e * r2
    den = num + (1.0 - r2) + prior_n / (dof_e + 1.0)
    sh = np.where(ok & (den > 0.0), num / np.where(den > 0.0, den, 1.0), 0.0)
    return fn_sc * sh * b_ols


def _pair_var(x_c: np.ndarray, p: np.ndarray, n_eff: float) -> np.ndarray:
    m = int(x_c.shape[0])
    if n_eff <= 1.0 + _WTINY:
        return np.zeros((m, m), dtype=np.float64)
    d = x_c[:, None, :] - x_c[None, :, :]
    return np.maximum(np.einsum("ijk,ijk,k->ij", d, d, p) / (n_eff - 1.0), 0.0)


def _loo_moments(
    f: np.ndarray,
    gc: np.ndarray,
    df: np.ndarray,
    dg: np.ndarray,
    g_cm: np.ndarray,
    s_ff: np.ndarray,
    s_gg: np.ndarray,
    s_fg: np.ndarray,
    p_n: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact O(M * n) F_{-i}-measurable LOO moments with cancellation-free dominant-weight path."""
    m, n_c = int(f.shape[0]), int(f.shape[1])
    w_rem = 1.0 - p_n
    ok = w_rem > _WTINY
    w_safe = np.where(ok, w_rem, 1.0)
    rat = np.where(ok, p_n / w_safe, 0.0)
    s_gg_i = np.maximum(s_gg[:, None] - rat[None, :] * (dg * dg), 0.0) / w_safe[None, :]
    s_ff_i = np.maximum(s_ff[:, None] - rat[None, :] * (df * df), 0.0) / w_safe[None, :]
    s_fg_i = (s_fg[:, None] - rat[None, :] * (df * dg)) / w_safe[None, :]
    g_abs_i = np.abs(g_cm[:, None] - rat[None, :] * dg)
    s2_num = np.maximum(float(np.sum(p_n * p_n)) - p_n * p_n, 0.0)
    s2_i = np.where(ok, s2_num / (w_safe * w_safe), 1.0)
    ne_i = np.where(ok & (s2_i > 1.0e-300), 1.0 / np.maximum(s2_i, 1.0e-300), 0.0)
    dof_i = np.tile(np.maximum(ne_i - 1.0, 0.0)[None, :], (m, 1))
    for i_d in np.flatnonzero(p_n > 0.5):
        idx = int(i_d)
        mask = np.ones((n_c,), dtype=bool)
        mask[idx] = False
        w_sub = p_n[mask]
        w_max = float(np.max(w_sub)) if w_sub.size > 0 else 0.0
        if w_max <= 0.0:
            s_gg_i[:, idx] = s_ff_i[:, idx] = s_fg_i[:, idx] = g_abs_i[:, idx] = dof_i[:, idx] = 0.0
            continue
        u = w_sub / w_max
        u /= float(np.sum(u))
        fm_d, gm_d = f[:, mask] @ u, gc[:, mask] @ u
        df_d, dg_d = f[:, mask] - fm_d[:, None], gc[:, mask] - gm_d[:, None]
        s_ff_i[:, idx] = (df_d * df_d) @ u
        s_gg_i[:, idx] = (dg_d * dg_d) @ u
        s_fg_i[:, idx] = (df_d * dg_d) @ u
        g_abs_i[:, idx] = np.abs(gm_d)
        dof_i[:, idx] = max(1.0 / max(float(np.sum(u * u)), 1.0e-300) - 1.0, 0.0)
    return s_fg_i, s_gg_i, s_ff_i, g_abs_i, dof_i


def pemc_estimate_action_values(
    f_rollout: np.ndarray,
    g_coupled: np.ndarray,
    g_large: np.ndarray,
    w_n: np.ndarray | None = None,
    w_N: np.ndarray | None = None,
    beta_mode: BetaMode = "cross_fit",
    shrink_prior_n: float = 4.0,
    *,
    g_large_includes_coupled: bool = False,
    apply_shrinkage: bool = True,
) -> PemcResult:
    """Estimate action values with exact unbiased PEMC control variates in FP64.

    Contract: `g_large` must be statistically disjoint from `(f_rollout, g_coupled)` for
    exact finite-sample unbiasedness. When passing a single combined bank whose prefix
    `[:, :n]` equals `g_coupled`, set `g_large_includes_coupled=True` to slice off the
    disjoint tail `[:, n:]` automatically.
    """
    f, gc = np.asarray(f_rollout, dtype=np.float64), np.asarray(g_coupled, dtype=np.float64)
    gl = np.asarray(g_large, dtype=np.float64)
    if f.ndim != 2 or gc.ndim != 2 or gl.ndim != 2:
        raise ValueError(f"Expected 2D [M, n]/[M, N], got {f.shape}, {gc.shape}, {gl.shape}")
    m, n_c, n_l = int(f.shape[0]), int(f.shape[1]), int(gl.shape[1])
    if gc.shape != (m, n_c) or gl.shape[0] != m or min(m, n_c, n_l) < 1:
        raise ValueError(f"Invalid shapes f={f.shape}, g_coupled={gc.shape}, g_large={gl.shape}")
    if g_large_includes_coupled and n_l < n_c:
        raise ValueError(f"g_large_includes_coupled requires N ({n_l}) >= n ({n_c})")
    if not all(bool(np.all(np.isfinite(x))) for x in (f, gc, gl)):
        raise ValueError("f_rollout, g_coupled, and g_large must contain only finite values")
    if beta_mode not in ("cross_fit", "shrunk_ols", "fixed_1") or not (
        math.isfinite(shrink_prior_n) and shrink_prior_n >= 0.0
    ):
        raise ValueError(f"Invalid beta_mode={beta_mode!r} or shrink_prior_n={shrink_prior_n}")

    p_n, n_eff = _norm_w(w_n, n_c, "w_n")
    w_l_use = w_N
    if g_large_includes_coupled:
        if w_N is not None:
            _norm_w(w_N, n_l, "w_N")
            w_l_use = np.asarray(w_N, dtype=np.float64)[n_c:]
        gl = gl[:, n_c:]
        n_l = int(gl.shape[1])

    q_raw, g_cm = f @ p_n, gc @ p_n
    df, dg = f - q_raw[:, None], gc - g_cm[:, None]
    s_ff, s_gg, s_fg = (df * df) @ p_n, (dg * dg) @ p_n, (df * dg) @ p_n
    sd_f, sd_g = np.sqrt(np.maximum(s_ff, 0.0)), np.sqrt(np.maximum(s_gg, 0.0))
    den_r = sd_f * sd_g
    g_ok = (sd_g > 1.0e-13 * np.abs(g_cm)) & (sd_g > 1.0e-150)
    r_raw = np.clip(s_fg / np.where(den_r > 0.0, den_r, 1.0), -1.0, 1.0)
    rho = np.where(g_ok & (den_r > 0.0), r_raw, 0.0)
    inv_n = (1.0 / (n_eff - 1.0)) if n_eff > 1.0 + _WTINY else 0.0
    var_raw = np.maximum(s_ff, 0.0) * inv_n

    if n_l == 0 or (w_l_use is not None and float(np.max(w_l_use)) <= 0.0):
        pv0 = _pair_var(df, p_n, n_eff)
        np.fill_diagonal(pv0, 0.0)
        return PemcResult(
            q_raw.copy(), q_raw, np.zeros(m), rho, var_raw, var_raw.copy(), np.ones(m), pv0
        )

    p_l, n_eff_l = _norm_w(w_l_use, n_l, "w_N")
    g_lm = gl @ p_l
    dg_l = gl - g_lm[:, None]
    s_gl, fn_sc, gc_sh = (dg_l * dg_l) @ p_l, n_eff_l / (n_eff_l + n_eff), gc - g_lm[:, None]

    if beta_mode == "fixed_1":
        beta, res = np.ones((m,), dtype=np.float64), f - gc_sh
    elif beta_mode == "shrunk_ols":
        dof_f = np.full((m,), max(n_eff - 1.0, 0.0), dtype=np.float64)
        beta = _shrunk_beta(
            s_fg, s_gg, s_ff, np.abs(g_cm), dof_f, shrink_prior_n, fn_sc, apply_shrinkage
        )
        res = f - beta[:, None] * gc_sh
    else:
        lm = _loo_moments(f, gc, df, dg, g_cm, s_ff, s_gg, s_fg, p_n)
        b_loo = _shrunk_beta(*lm, shrink_prior_n, fn_sc, apply_shrinkage)
        res, beta = f - b_loo * gc_sh, b_loo @ p_n

    q_pemc = res @ p_n
    res_c = res - q_pemc[:, None]
    inv_l = (1.0 / (n_eff_l - 1.0)) if n_eff_l > 1.0 + _WTINY else 0.0
    var_r = np.maximum((res_c * res_c) @ p_n, 0.0) * inv_n
    var_pemc = var_r + np.maximum(beta * beta * s_gl, 0.0) * inv_l
    vrf_pos = np.where(var_raw > _VTINY, np.inf, 1.0)
    vrf = np.where(var_pemc > _VTINY, var_raw / np.maximum(var_pemc, _VTINY), vrf_pos)
    p_var = _pair_var(res_c, p_n, n_eff) + _pair_var(beta[:, None] * dg_l, p_l, n_eff_l)
    np.fill_diagonal(p_var, 0.0)
    return PemcResult(q_pemc, q_raw, beta, rho, var_raw, var_pemc, vrf, p_var)


class PairedCrnEbTcAllocator:
    """Micro-batched Paired-CRN Heteroscedastic Top-Two BAI (`EB-TC_eps` + `PEMC`).

    Requires `g_large` to be statistically disjoint from the rollout world stream.
    """

    def __init__(
        self,
        g_large: np.ndarray,
        *,
        budget: int = 256,
        batch_k: int = 8,
        n_init: int = 8,
        eps_slack: float = 0.015,
        log_prior: np.ndarray | None = None,
        tau: float = 0.0,
        w_N: np.ndarray | None = None,
        w_rollout: np.ndarray | None = None,
        max_arm_rollouts: int | None = None,
        beta_mode: BetaMode = "cross_fit",
        shrink_prior_n: float = 4.0,
        prior_var_n: float = 4.0,
        eb_range_coef: float = 0.5,
    ) -> None:
        gl = np.asarray(g_large, dtype=np.float64)
        if gl.ndim != 2 or min(gl.shape) < 1 or not bool(np.all(np.isfinite(gl))):
            raise ValueError(f"g_large must be finite 2D [M>=1, N>=1], got {gl.shape}")
        if min(budget, batch_k, n_init) < 1 or beta_mode not in (
            "cross_fit",
            "shrunk_ols",
            "fixed_1",
        ):
            raise ValueError("Invalid budget, batch_k, n_init, or beta_mode")
        if any(
            not math.isfinite(v) or v < 0.0
            for v in (eps_slack, tau, shrink_prior_n, prior_var_n, eb_range_coef)
        ):
            raise ValueError("Scalar hyperparameters must be finite and >= 0")
        if max_arm_rollouts is not None and int(max_arm_rollouts) < 1:
            raise ValueError(f"max_arm_rollouts must be >= 1, got {max_arm_rollouts}")

        self._gl, self.m_arms, self.n_large = gl, int(gl.shape[0]), int(gl.shape[1])
        self.budget, self.batch_k, self.n_init = int(budget), int(batch_k), int(n_init)
        self.eps_slack, self.tau = float(eps_slack), float(tau)
        self.beta_mode: BetaMode = beta_mode
        self.shrink_prior_n, self.prior_var_n = float(shrink_prior_n), float(prior_var_n)
        self.eb_range_coef = float(eb_range_coef)

        self._pl, self._nl = _norm_w(w_N, self.n_large, "w_N")
        self._glm = gl @ self._pl
        dg_l = gl - self._glm[:, None]
        sc_l = (self._nl / (self._nl - 1.0)) if self._nl > 1.0 + _WTINY else 0.0
        self._cov_g = ((dg_l * self._pl[None, :]) @ dg_l.T) * sc_l
        self._v_g = np.maximum(np.diag(self._cov_g), 0.0)

        self._w_roll: np.ndarray | None = None
        if w_rollout is not None:
            wr = np.asarray(w_rollout, dtype=np.float64)
            if wr.ndim != 1 or wr.size < 1:
                raise ValueError("w_rollout must be 1D with length >= 1")
            _norm_w(wr, int(wr.size), "w_rollout")
            self._w_roll = wr
        w_cap = None if self._w_roll is None else int(self._w_roll.size)
        caps = [int(c) for c in (max_arm_rollouts, w_cap) if c is not None]
        self._max_cap: int | None = min(caps) if caps else None

        lp_raw = None if log_prior is None else np.asarray(log_prior, dtype=np.float64)
        if lp_raw is not None and (
            lp_raw.shape != (self.m_arms,) or bool(np.any(np.isnan(lp_raw) | (lp_raw == np.inf)))
        ):
            raise ValueError(f"log_prior must have shape ({self.m_arms},) with no NaN/+inf")
        self._lp: np.ndarray | None = lp_raw

        self._f_obs: list[list[np.ndarray]] = [[] for _ in range(self.m_arms)]
        self._g_obs: list[list[np.ndarray]] = [[] for _ in range(self.m_arms)]
        self.arm_counts = np.zeros((self.m_arms,), dtype=np.int64)
        self.total_rollouts, self._warm_started = 0, False

    def _prefix_w(self, n: int) -> tuple[np.ndarray, float]:
        if self._w_roll is None:
            return np.full(n, 1.0 / float(n), dtype=np.float64), float(n)
        return _norm_w(self._w_roll[:n], n, "w_rollout")

    def _state(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray]]:
        m = self.m_arms
        mu, beta, r2_a = np.zeros(m), np.zeros(m), np.zeros(m)
        v_emp, rng_a, ne_arr = np.zeros(m), np.zeros(m), np.zeros(m)
        res_l: list[np.ndarray] = []
        pw_l: list[np.ndarray] = []
        _pemc, bm, spn = pemc_estimate_action_values, self.beta_mode, self.shrink_prior_n
        for a in range(m):
            na = int(self.arm_counts[a])
            if na == 0:
                res_l.append(np.empty(0, dtype=np.float64))
                pw_l.append(np.empty(0, dtype=np.float64))
                continue
            fa, ga = np.concatenate(self._f_obs[a]), np.concatenate(self._g_obs[a])
            pa, nea = self._prefix_w(na)
            ra = _pemc(fa[None, :], ga[None, :], self._gl[a : a + 1], pa, self._pl, bm, spn)
            mu[a], beta[a], r2_a[a] = float(ra.q_pemc[0]), float(ra.beta[0]), float(ra.rho[0] ** 2)
            rv = fa - beta[a] * (ga - self._glm[a])
            res_l.append(rv)
            pw_l.append(pa)
            ne_arr[a] = nea
            if nea > 1.0 + _WTINY:
                rv_c = rv - float(np.dot(pa, rv))
                v_emp[a] = max(0.0, float(np.dot(pa, rv_c * rv_c)) * nea / (nea - 1.0))
                supp = rv[pa > 0.0]
                rng_a[a] = float(np.max(supp) - np.min(supp)) if supp.size > 0 else 0.0

        b_sc = float(np.median(np.abs(beta)))
        dof, n_pos = np.maximum(ne_arr - 1.0, 0.0), np.maximum(ne_arr, 1.0)
        v_pr = np.maximum(1.0 - r2_a, 0.0) * np.maximum(beta * beta, b_sc * b_sc) * self._v_g
        pvn = self.prior_var_n
        v_reg = np.where(
            v_pr > 0.0,
            (dof * v_emp + pvn * np.maximum(v_pr, v_emp)) / np.maximum(dof + pvn, 1.0),
            v_emp,
        )
        v_arm = v_reg + self.eb_range_coef * rng_a * np.sqrt(np.maximum(v_reg, 0.0)) / n_pos
        scores = mu if (self._lp is None or self.tau == 0.0) else (mu + self.tau * self._lp)
        return mu, scores, beta, v_arm, res_l, pw_l

    @staticmethod
    def _w_diff_var(pl: np.ndarray, pa: np.ndarray, vl: float, va: float, c_r: float) -> float:
        n_sh = min(int(pl.size), int(pa.size))
        s2_l = float(np.sum(pl * pl)) if pl.size > 0 else 1.0
        s2_a = float(np.sum(pa * pa)) if pa.size > 0 else 1.0
        s_x = float(np.dot(pl[:n_sh], pa[:n_sh])) if n_sh > 0 else 0.0
        return s2_l * vl + s2_a * va - 2.0 * s_x * c_r

    def _leader_z(
        self,
        scores: np.ndarray,
        beta: np.ndarray,
        v_arm: np.ndarray,
        res_l: list[np.ndarray],
        pw_l: list[np.ndarray],
    ) -> tuple[int, int | None, np.ndarray, np.ndarray]:
        m, ldr = self.m_arms, int(np.argmax(scores))
        z_v, cov_v = np.full(m, np.inf), np.zeros(m)
        if m <= 1:
            return ldr, None, z_v, cov_v
        nl, bl = int(self.arm_counts[ldr]), float(beta[ldr])
        vl, pvn, v_gl = float(v_arm[ldr]), self.prior_var_n, float(self._v_g[ldr])
        for a in range(m):
            if a == ldr:
                continue
            na, ba, va = int(self.arm_counts[a]), float(beta[a]), float(v_arm[a])
            n_sh = min(nl, na)
            c_e, dof_sh = 0.0, 0.0
            if n_sh >= 2:
                p_sh, ne_sh = self._prefix_w(n_sh)
                if ne_sh > 1.0 + _WTINY:
                    rl, ra = res_l[ldr][:n_sh], res_l[a][:n_sh]
                    rl_c, ra_c = rl - float(np.dot(p_sh, rl)), ra - float(np.dot(p_sh, ra))
                    c_e = float(np.dot(p_sh, rl_c * ra_c)) * ne_sh / (ne_sh - 1.0)
                    dof_sh = max(ne_sh - 1.0, 0.0)
            c_r = (dof_sh * c_e) / max(dof_sh + pvn, 1.0)
            cap = 0.99 * math.sqrt(max(vl * va, 0.0))
            cov_v[a] = c_r = max(-cap, min(cap, c_r))
            c_p = bl * ba * float(self._cov_g[ldr, a])
            v_pp = max(0.0, bl * bl * v_gl + ba * ba * float(self._v_g[a]) - 2.0 * c_p)
            v_res = self._w_diff_var(pw_l[ldr], pw_l[a], vl, va, c_r)
            denom = math.sqrt(max(max(v_res, 0.0) + v_pp / max(self._nl, 1.0), _DFLOOR))
            z_v[a] = (max(float(scores[ldr] - scores[a]), 0.0) + self.eps_slack) / denom
        return ldr, int(np.argmin(z_v)), z_v, cov_v

    def next_batch(self) -> EbTcBatch | None:
        """Return the next CRN micro-batch to evaluate, or `None` when budget is spent."""
        if not self._warm_started:
            k0 = min(self.n_init, max(1, self.budget // self.m_arms))
            if self._max_cap is not None:
                k0 = min(k0, self._max_cap)
            if k0 < 1 or self.m_arms * k0 > self.budget:
                return None
            sl0 = ((0, k0),) * self.m_arms
            return EbTcBatch(tuple(range(self.m_arms)), sl0, True, None, None, None)
        rem = self.budget - self.total_rollouts
        if self.m_arms <= 1 or rem < self.batch_k:
            return None
        _, scores, beta, v_arm, res_l, pw_l = self._state()
        ldr, ch, z_v, cov_v = self._leader_z(scores, beta, v_arm, res_l, pw_l)
        assert ch is not None
        nl, nc, bk = int(self.arm_counts[ldr]), int(self.arm_counts[ch]), self.batch_k
        vl, vc, clc = float(v_arm[ldr]), float(v_arm[ch]), float(cov_v[ch])
        opts = ((bk, bk), (2 * bk, 0), (0, 2 * bk)) if rem >= 2 * bk else ((bk, 0), (0, bk))
        opt, best_v = None, math.inf
        for kl, kc in opts:
            nl2, nc2 = nl + kl, nc + kc
            if self._max_cap is not None and (nl2 > self._max_cap or nc2 > self._max_cap):
                continue
            vv = self._w_diff_var(self._prefix_w(nl2)[0], self._prefix_w(nc2)[0], vl, vc, clc)
            if vv < best_v:
                best_v, opt = vv, (kl, kc)
        if opt is None:
            return None
        kl, kc = opt
        arms = (ldr, ch) if (kl and kc) else ((ldr,) if kl else (ch,))
        sl = tuple((nl, nl + kl) if a == ldr else (nc, nc + kc) for a in arms)
        return EbTcBatch(arms, sl, False, ldr, ch, float(z_v[ch]))

    def observe(self, batch: EbTcBatch, f_batch: np.ndarray, g_batch: np.ndarray) -> None:
        """Atomically validate and record rollout returns and coupled proxy values."""
        fb, gb = np.asarray(f_batch, dtype=np.float64), np.asarray(g_batch, dtype=np.float64)
        if fb.ndim != 2 or gb.shape != fb.shape or fb.shape[0] != len(batch.arms):
            raise ValueError(f"Expected [{len(batch.arms)}, k] batches, got {fb.shape}, {gb.shape}")
        if not (bool(np.all(np.isfinite(fb))) and bool(np.all(np.isfinite(gb)))):
            raise ValueError("f_batch and g_batch must contain only finite values")
        if len(batch.world_slices) != len(batch.arms):
            raise ValueError("batch.world_slices length must match batch.arms")
        seen: set[int] = set()
        for arm, (ws, we) in zip(batch.arms, batch.world_slices):
            if arm < 0 or arm >= self.m_arms or arm in seen:
                raise ValueError(f"Invalid or duplicate arm {arm}")
            seen.add(arm)
            if we <= ws or fb.shape[1] != (we - ws) or int(self.arm_counts[arm]) != ws:
                raise ValueError(f"Unexpected slice ({ws}, {we}) for arm {arm}")
            if self._max_cap is not None and we > self._max_cap:
                raise ValueError(f"Slice end {we} exceeds max_arm_rollouts {self._max_cap}")
            if self._w_roll is not None and float(np.max(self._w_roll[:we])) <= 0.0:
                raise ValueError(f"w_rollout[:{we}] must have positive sum")
        for i, (arm, (ws, we)) in enumerate(zip(batch.arms, batch.world_slices)):
            k_len = we - ws
            self._f_obs[arm].append(fb[i].copy())
            self._g_obs[arm].append(gb[i].copy())
            self.arm_counts[arm] += k_len
            self.total_rollouts += k_len
        if batch.is_warm_start:
            self._warm_started = True

    def result(self) -> EbTcResult:
        """Return the current best-arm decision and allocation diagnostics."""
        mu, scores, beta, v_arm, res_l, pw_l = self._state()
        ldr, _, z_v, _ = self._leader_z(scores, beta, v_arm, res_l, pw_l)
        return EbTcResult(ldr, mu, scores, beta, self.arm_counts.copy(), self.total_rollouts, z_v)

    def run(self, eval_fn: EvalBatchFn) -> EbTcResult:
        """Execute warm-start + adaptive loop to budget exhaustion via `eval_fn`."""
        while (batch := self.next_batch()) is not None:
            self.observe(batch, *eval_fn(batch.arms, batch.world_slices))
        return self.result()


def _sample_bimodal(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    p = 0.18
    raw = np.where(rng.random(shape) < p, -math.sqrt((1.0 - p) / p), math.sqrt(p / (1.0 - p)))
    return math.sqrt(0.85) * raw + math.sqrt(0.15) * rng.standard_normal(shape)


def simulate_fixed_sh_vs_ebtc(
    *,
    n_trials: int = 400,
    arm_means: tuple[float, ...] = (0.00, -0.05, 0.045, -0.015, -0.08, -0.09),
    arm_sigmas: tuple[float, ...] = (0.05, 0.05, 0.45, 0.45, 0.45, 0.06),
    bimodal_mask: tuple[bool, ...] = (False, False, True, True, True, False),
    proxy_biases: tuple[float, ...] | None = None,
    rho_crn: float = 0.65,
    rho_cv: float = 0.70,
    n_gt_worlds: int = 512,
    n_proxy: int = 256,
    sh_stage0_k: int = 32,
    sh_stage1_k: int = 32,
    batch_k: int = 8,
    n_init: int = 8,
    eps_slack: float = 0.015,
    seed: int = 20261227,
) -> ShVsEbTcSummary:
    """Benchmark cumulative Fixed SH vs Paired-CRN `EB-TC_eps + PEMC` at equal budget."""
    means = np.asarray(arm_means, dtype=np.float64)
    sigmas = np.asarray(arm_sigmas, dtype=np.float64)
    bimodal, m = np.asarray(bimodal_mask, dtype=bool), int(means.shape[0])
    if sigmas.shape != (m,) or bimodal.shape != (m,):
        raise ValueError("arm_means, arm_sigmas, and bimodal_mask must share length M")
    b_def = np.linspace(-0.20, 0.25, m)
    biases = b_def if proxy_biases is None else np.asarray(proxy_biases, dtype=np.float64)
    k0, k1, keep = int(sh_stage0_k), int(sh_stage1_k), min(2, m)
    budget = k0 * m + k1 * keep
    rng = np.random.default_rng(seed)
    c_crn, c_ind = math.sqrt(rho_crn), math.sqrt(max(0.0, 1.0 - rho_crn))
    c_cv, max_st = math.sqrt(max(0.0, 1.0 - rho_cv * rho_cv)), max(k0 + k1, budget)
    sh_reg, eb_reg = np.empty(n_trials), np.empty(n_trials)
    sh_hits = eb_hits = eb_roll = 0

    for t in range(n_trials):
        u_w, z_a = rng.standard_normal((1, n_gt_worlds)), rng.standard_normal((m, n_gt_worlds))
        if bool(np.any(bimodal)):
            z_a[bimodal] = _sample_bimodal(rng, (int(np.sum(bimodal)), n_gt_worlds))
        f_gt = means[:, None] + sigmas[:, None] * (c_crn * u_w + c_ind * z_a)
        g_noise = c_cv * sigmas[:, None] * rng.standard_normal((m, n_gt_worlds))
        g_gt = biases[:, None] + rho_cv * (f_gt - means[:, None]) + g_noise
        q_gt = np.mean(f_gt, axis=1)
        best_gt, q_star = int(np.argmax(q_gt)), float(np.max(q_gt))
        idx_r = rng.integers(0, n_gt_worlds, size=max_st)
        idx_p = rng.integers(0, n_gt_worlds, size=n_proxy)
        f_st, g_st, g_l = f_gt[:, idx_r], g_gt[:, idx_r], g_gt[:, idx_p]

        surv = np.argsort(-np.mean(f_st[:, :k0], axis=1), kind="stable")[:keep]
        sh_pick = int(surv[int(np.argmax(np.mean(f_st[surv, : k0 + k1], axis=1)))])
        alloc = PairedCrnEbTcAllocator(
            g_l,
            budget=budget,
            batch_k=batch_k,
            n_init=n_init,
            eps_slack=eps_slack,
            max_arm_rollouts=max_st,
        )
        res_eb = alloc.run(
            lambda arms, sl, fs=f_st, gs=g_st: (
                np.stack([fs[a, s:e] for a, (s, e) in zip(arms, sl)]),
                np.stack([gs[a, s:e] for a, (s, e) in zip(arms, sl)]),
            )
        )
        eb_pick, eb_roll = res_eb.best_arm, res_eb.total_rollouts
        sh_reg[t], eb_reg[t] = q_star - float(q_gt[sh_pick]), q_star - float(q_gt[eb_pick])
        sh_hits, eb_hits = sh_hits + int(sh_pick == best_gt), eb_hits + int(eb_pick == best_gt)

    sh_mr, eb_mr = float(np.mean(sh_reg)), float(np.mean(eb_reg))
    red = 100.0 * (1.0 - eb_mr / sh_mr) if sh_mr > 0.0 else 0.0
    s_acc, e_acc = sh_hits / n_trials, eb_hits / n_trials
    return ShVsEbTcSummary(n_trials, m, budget, budget, eb_roll, sh_mr, eb_mr, red, s_acc, e_acc)
