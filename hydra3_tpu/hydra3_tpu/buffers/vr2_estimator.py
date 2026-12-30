"""VR-2/VR-3 Correlation-Cholesky Ridge solver and AIVAT host estimator."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ..config import VR2_AIVAT_CHANNELS
from .host_put import VR3_MAX_RIDGE_DIM


def solve_vr2_ridge_corr(
    xtx: np.ndarray,
    xty: np.ndarray,
    count: float,
    *,
    max_abs_w: float = 4.0,
    corr_ridge: float = 0.002,
    opp_col_slice: tuple[int, int] | None = None,
    col_bounds: Mapping[int, tuple[float, float]] | None = None,
) -> tuple[np.ndarray, float, int]:
    """Scale-invariant FP64 Correlation-Cholesky Ridge solver matching CUDA v72_solve_vr2_ridge_corr.

    Normalizes active columns (`A_ff > 1e-12`) by `d_f = sqrt(A_ff)` so correlation matrix
    `R_ij = A_ij / (d_i * d_j)` has unit diagonal before applying `corr_ridge * I`. Solves
    `(R + corr_ridge * I) y = b / d` via lower-triangular Cholesky with 3-attempt diagonal
    fallback (`0 / 1e-2 / 1e-1`) and unscales `w_f = clamp(y_f / d_f, lo_f, hi_f)`.
    Supports dynamic VR-3 dimensions up to `VR3_MAX_RIDGE_DIM` (64) and `[0.0, 1.0]` trust-region
    clamping on `opp_col_slice` (A6b 4-category opponent CV columns).
    """
    a_mat = np.asarray(xtx, dtype=np.float64)
    b_vec = np.asarray(xty, dtype=np.float64).reshape(-1)
    dim = int(a_mat.shape[0])
    w_out = np.zeros((max(dim, 0),), dtype=np.float32)
    if (
        dim <= 0
        or dim > VR3_MAX_RIDGE_DIM
        or a_mat.shape != (dim, dim)
        or b_vec.shape[0] != dim
        or (not math.isfinite(count))
        or count < 16.0
    ):
        return w_out, 0.0, 0

    act: list[int] = []
    d_list: list[float] = []
    for f in range(dim):
        aff = float(a_mat[f, f])
        if math.isfinite(aff) and aff > 1.0e-12:
            act.append(f)
            d_list.append(math.sqrt(aff))
    m = len(act)
    if m == 0:
        return w_out, 0.0, 0

    d = np.asarray(d_list, dtype=np.float64)
    idx = np.asarray(act, dtype=np.intp)
    sub_a = a_mat[np.ix_(idx, idx)]
    sub_a_clean = np.where(np.isfinite(sub_a), sub_a, 0.0)
    sym = 0.5 * (sub_a_clean + sub_a_clean.T)
    base_ridge = max(float(corr_ridge), 1.0e-9)
    r_mat = sym / np.outer(d, d)
    np.fill_diagonal(r_mat, 1.0 + base_ridge)
    sub_b = b_vec[idx]
    bn = np.where(np.isfinite(sub_b), sub_b / d, 0.0)

    l_mat: np.ndarray | None = None
    pivot_floor = math.sqrt(1.0e-15)
    for attempt in range(3):
        if attempt > 0:
            bump = 1.0e-2 if attempt == 1 else 1.0e-1
            r_mat = r_mat.copy()
            r_mat[np.diag_indices(m)] += bump
        try:
            cand = np.linalg.cholesky(r_mat)
        except np.linalg.LinAlgError:
            continue
        if bool(np.all(np.isfinite(cand))) and float(np.min(np.diag(cand))) > pivot_floor:
            l_mat = cand
            break

    if l_mat is None:
        return w_out, 0.0, 0

    z = np.zeros((m,), dtype=np.float64)
    for i in range(m):
        s = float(bn[i]) - float(np.dot(l_mat[i, :i], z[:i]))
        z[i] = s / float(l_mat[i, i])
    y = np.zeros((m,), dtype=np.float64)
    for i in range(m - 1, -1, -1):
        s = float(z[i]) - float(np.dot(l_mat[i + 1 :, i], y[i + 1 :]))
        y[i] = s / float(l_mat[i, i])

    cap = float(max_abs_w) if max_abs_w > 0.0 else 4.0
    opp_lo = int(opp_col_slice[0]) if opp_col_slice is not None else -1
    opp_hi = int(opp_col_slice[1]) if opp_col_slice is not None else -1
    l2_sq = 0.0
    for i in range(m):
        col = act[i]
        wi = float(y[i]) / float(d[i])
        if not math.isfinite(wi):
            wi = 0.0
        else:
            if col_bounds is not None and col in col_bounds:
                lo_c, hi_c = col_bounds[col]
            elif opp_lo <= col < opp_hi:
                lo_c, hi_c = 0.0, 1.0
            else:
                lo_c, hi_c = -cap, cap
            if wi > hi_c:
                wi = float(hi_c)
            elif wi < lo_c:
                wi = float(lo_c)
        w_out[col] = np.float32(wi)
        l2_sq += wi * wi
    return w_out, float(math.sqrt(l2_sq)), m


def solve_vr2_ridge_by_profile(
    gram_k: np.ndarray,  # [K, D, D] f64/f32
    rhs_k: np.ndarray,  # [K, D] f64/f32
    counts_k: np.ndarray | Sequence[float] | None = None,
    *,
    max_abs_w: float = 4.0,
    corr_ridge: float = 0.002,
    opp_col_slice: tuple[int, int] | None = None,
    col_bounds: Mapping[int, tuple[float, float]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve per-utility-profile Correlation-Cholesky Ridge over `[K, D, D]` Grams.

    Returns `(w_k [K, D] f32, w_l2_k [K] f64, active_ch_k [K] i32)`.
    """
    g_arr = np.asarray(gram_k, dtype=np.float64)
    r_arr = np.asarray(rhs_k, dtype=np.float64)
    if (
        g_arr.ndim != 3
        or r_arr.ndim != 2
        or g_arr.shape[0] != r_arr.shape[0]
        or g_arr.shape[1] != g_arr.shape[2]
        or g_arr.shape[1] != r_arr.shape[1]
    ):
        raise ValueError(
            "solve_vr2_ridge_by_profile expected gram_k [K, D, D] and rhs_k [K, D], "
            f"got {g_arr.shape} and {r_arr.shape}"
        )
    k_cnt, dim, _ = g_arr.shape
    if counts_k is None:
        cnt_arr = np.full((k_cnt,), 1000.0, dtype=np.float64)
    else:
        cnt_arr = np.asarray(counts_k, dtype=np.float64).reshape(k_cnt)
    w_k = np.zeros((k_cnt, dim), dtype=np.float32)
    l2_k = np.zeros((k_cnt,), dtype=np.float64)
    act_k = np.zeros((k_cnt,), dtype=np.int32)
    for k_idx in range(k_cnt):
        wk, l2, act = solve_vr2_ridge_corr(
            g_arr[k_idx],
            r_arr[k_idx],
            float(cnt_arr[k_idx]),
            max_abs_w=max_abs_w,
            corr_ridge=corr_ridge,
            opp_col_slice=opp_col_slice,
            col_bounds=col_bounds,
        )
        w_k[k_idx] = wk
        l2_k[k_idx] = l2
        act_k[k_idx] = act
    return w_k, l2_k, act_k


class Vr2AivatEstimator:
    """Running FP64 EMA Gram estimator with strictly lagged VR-2 / VR-3 control-variate weights.

    Exact 1:1 parity with `hydra3_cpp/cuda/v72/runtime/v72_rl_trainer.cu` (`ema_aivat_gram`,
    `v72_solve_vr2_ridge_corr`, `init_w_ch20 = M / (M + 1)`). Supports dynamic `aivat_cols`
    (20 or 28), optional A6b `opp_cv4_cat` (+4 cols clamped to `[0.0, 1.0]`), optional A6c
    `draw_cv37_cols` (+1 or +2 cols), optional post-scan OTB state Gram (`otb_state_dim=11`),
    and split lagged out-of-sample shrinkage (`gamma_chance_lag` vs `gamma_state_lag`).
    Zero extra memory is allocated when VR-3 options are disabled.
    """

    def __init__(
        self,
        *,
        imag_deal_m: int = 4,
        corr_ridge: float = 0.002,
        ema_beta: float = 0.85,
        max_abs_w: float = 4.0,
        dim: int | None = None,
        aivat_cols: int = VR2_AIVAT_CHANNELS,
        opp_cv4_cat: bool = False,
        draw_cv37_cols: int = 0,
        otb_state_dim: int = 0,
        aivat_oos_shrink: bool = False,
    ) -> None:
        self.aivat_cols = int(aivat_cols)
        self.imag_deal_m = max(0, int(imag_deal_m))
        self.opp_cv4_cat = bool(opp_cv4_cat)
        self.draw_cv37_cols = max(0, int(draw_cv37_cols))
        self.otb_state_dim = max(0, int(otb_state_dim))
        self.aivat_oos_shrink = bool(aivat_oos_shrink)
        self.imag_deal_col = self.aivat_cols
        base_dim = self.aivat_cols + 1
        self.opp_col_slice: tuple[int, int] | None = (
            (base_dim, base_dim + 4) if self.opp_cv4_cat else None
        )
        draw_start = base_dim + (4 if self.opp_cv4_cat else 0)
        self.draw_col_slice: tuple[int, int] | None = (
            (draw_start, draw_start + self.draw_cv37_cols) if self.draw_cv37_cols > 0 else None
        )
        auto_dim = draw_start + self.draw_cv37_cols
        self.dim = int(dim) if dim is not None else int(auto_dim)
        self.corr_ridge = float(corr_ridge)
        self.ema_beta = float(min(max(ema_beta, 0.0), 0.9999))
        self.max_abs_w = float(max_abs_w)
        self.init_w_ch20 = (
            float(self.imag_deal_m) / float(self.imag_deal_m + 1) if self.imag_deal_m > 0 else 0.0
        )
        self.G = np.zeros((self.dim, self.dim), dtype=np.float64)
        self.b = np.zeros((self.dim,), dtype=np.float64)
        self.n: float = 0.0
        self.has_gram: bool = False
        self.w_lag = np.zeros((self.dim,), dtype=np.float32)
        if self.imag_deal_m > 0 and self.dim > self.imag_deal_col:
            self.w_lag[self.imag_deal_col] = np.float32(self.init_w_ch20)
        self.last_w_l2: float = float(np.linalg.norm(self.w_lag.astype(np.float64)))
        self.last_active_ch: int = 0

        # Post-scan OTB state Gram (allocated ONLY when otb_state_dim > 0)
        self.G_state: np.ndarray | None = (
            np.zeros((self.otb_state_dim, self.otb_state_dim), dtype=np.float64)
            if self.otb_state_dim > 0
            else None
        )
        self.b_state: np.ndarray | None = (
            np.zeros((self.otb_state_dim,), dtype=np.float64) if self.otb_state_dim > 0 else None
        )
        self.w_state_lag: np.ndarray | None = (
            np.zeros((self.otb_state_dim,), dtype=np.float32) if self.otb_state_dim > 0 else None
        )
        self.n_state: float = 0.0
        self.has_state_gram: bool = False
        self.last_w_state_l2: float = 0.0
        self.last_state_active_ch: int = 0

        # Split lagged out-of-sample shrinkage EMAs (gamma_chance under omega, gamma_state under w_OTB)
        self.cov_oos_chance_ema: float = 0.0
        self.var_oos_chance_ema: float = 0.0
        self.has_oos_chance: bool = False
        self.gamma_chance_lag: float = 1.0
        self.cov_oos_state_ema: float = 0.0
        self.var_oos_state_ema: float = 0.0
        self.has_oos_state: bool = False
        self.gamma_state_lag: float = 1.0

    def update_from_gram(
        self,
        xtx: np.ndarray,
        xty: np.ndarray,
        count: float,
    ) -> tuple[float, int]:
        """Fold one generation's score-weighted Gram into FP64 EMA and update lagged `w_lag`."""
        xtx_64 = np.asarray(xtx, dtype=np.float64)
        xty_64 = np.asarray(xty, dtype=np.float64).reshape(self.dim)
        cnt_f = float(count)
        if (
            math.isfinite(cnt_f)
            and cnt_f > 0.0
            and bool(np.all(np.isfinite(xtx_64)))
            and bool(np.all(np.isfinite(xty_64)))
        ):
            if not self.has_gram:
                self.G = xtx_64.copy()
                self.b = xty_64.copy()
                self.n = cnt_f
                self.has_gram = True
            else:
                beta = self.ema_beta
                one_m_b = 1.0 - beta
                self.G = beta * self.G + one_m_b * xtx_64
                self.b = beta * self.b + one_m_b * xty_64
                self.n = beta * self.n + one_m_b * cnt_f

        w_new, w_l2, active_ch = solve_vr2_ridge_corr(
            self.G,
            self.b,
            self.n,
            max_abs_w=self.max_abs_w,
            corr_ridge=self.corr_ridge,
            opp_col_slice=self.opp_col_slice,
        )
        if (
            self.imag_deal_m > 0
            and self.dim > self.imag_deal_col
            and float(self.G[self.imag_deal_col, self.imag_deal_col]) <= 1.0e-12
        ):
            w_new[self.imag_deal_col] = np.float32(self.init_w_ch20)
            w_l2 = float(np.linalg.norm(w_new.astype(np.float64)))
        self.w_lag = w_new
        self.last_w_l2 = w_l2
        self.last_active_ch = active_ch
        return w_l2, active_ch

    def update_state_from_gram(
        self,
        state_xtx: np.ndarray,
        state_xty: np.ndarray,
        state_count: float,
    ) -> tuple[float, int]:
        """Fold one generation's post-scan OTB state Gram into FP64 EMA and update `w_state_lag`."""
        if (
            self.otb_state_dim <= 0
            or self.G_state is None
            or self.b_state is None
            or self.w_state_lag is None
        ):
            return 0.0, 0
        xtx_64 = np.asarray(state_xtx, dtype=np.float64)
        xty_64 = np.asarray(state_xty, dtype=np.float64).reshape(self.otb_state_dim)
        cnt_f = float(state_count)
        if (
            math.isfinite(cnt_f)
            and cnt_f > 0.0
            and bool(np.all(np.isfinite(xtx_64)))
            and bool(np.all(np.isfinite(xty_64)))
        ):
            if not self.has_state_gram:
                self.G_state = xtx_64.copy()
                self.b_state = xty_64.copy()
                self.n_state = cnt_f
                self.has_state_gram = True
            else:
                beta = self.ema_beta
                one_m_b = 1.0 - beta
                self.G_state = beta * self.G_state + one_m_b * xtx_64
                self.b_state = beta * self.b_state + one_m_b * xty_64
                self.n_state = beta * self.n_state + one_m_b * cnt_f

        w_st, l2_st, act_st = solve_vr2_ridge_corr(
            self.G_state,
            self.b_state,
            self.n_state,
            max_abs_w=self.max_abs_w,
            corr_ridge=self.corr_ridge,
        )
        self.w_state_lag = w_st
        self.last_w_state_l2 = l2_st
        self.last_state_active_ch = act_st
        return l2_st, act_st

    def update_oos_shrinkage(
        self,
        cov_chance: float,
        var_chance: float,
        cov_state: float = 0.0,
        var_state: float = 0.0,
    ) -> tuple[float, float]:
        """Update split lagged OOS shrinkage gates (`gamma_chance_lag`, `gamma_state_lag`)."""
        if not self.aivat_oos_shrink:
            self.gamma_chance_lag = 1.0
            self.gamma_state_lag = 1.0
            return self.gamma_chance_lag, self.gamma_state_lag

        beta = self.ema_beta
        one_m_b = 1.0 - beta
        cc = float(cov_chance)
        vc = float(var_chance)
        if math.isfinite(cc) and math.isfinite(vc) and vc > 0.0:
            if not self.has_oos_chance:
                self.cov_oos_chance_ema = cc
                self.var_oos_chance_ema = vc
                self.has_oos_chance = True
            else:
                self.cov_oos_chance_ema = beta * self.cov_oos_chance_ema + one_m_b * cc
                self.var_oos_chance_ema = beta * self.var_oos_chance_ema + one_m_b * vc
            raw_gc = -self.cov_oos_chance_ema / (self.var_oos_chance_ema + 1.0e-8)
            self.gamma_chance_lag = float(min(max(raw_gc, 0.0), 1.0))

        cs = float(cov_state)
        vs = float(var_state)
        if self.otb_state_dim > 0 and math.isfinite(cs) and math.isfinite(vs) and vs > 0.0:
            if not self.has_oos_state:
                self.cov_oos_state_ema = cs
                self.var_oos_state_ema = vs
                self.has_oos_state = True
            else:
                self.cov_oos_state_ema = beta * self.cov_oos_state_ema + one_m_b * cs
                self.var_oos_state_ema = beta * self.var_oos_state_ema + one_m_b * vs
            raw_gs = -self.cov_oos_state_ema / (self.var_oos_state_ema + 1.0e-8)
            self.gamma_state_lag = float(min(max(raw_gs, 0.0), 1.0))
        elif self.otb_state_dim == 0:
            self.gamma_state_lag = 0.0

        return self.gamma_chance_lag, self.gamma_state_lag

    def export_state(self) -> dict[str, Any]:
        """Serialize VR-2/VR-3 estimator state for preemption-proof `resume_bundle`."""
        state: dict[str, Any] = {
            "aivat_G": [[float(v) for v in row] for row in self.G.tolist()],
            "aivat_b": [float(v) for v in self.b.tolist()],
            "aivat_w": [float(v) for v in self.w_lag.tolist()],
            "aivat_n": float(self.n),
            "aivat_has_gram": bool(self.has_gram),
        }
        if (
            self.otb_state_dim > 0
            and self.G_state is not None
            and self.b_state is not None
            and self.w_state_lag is not None
        ):
            state["aivat_G_state"] = [[float(v) for v in row] for row in self.G_state.tolist()]
            state["aivat_b_state"] = [float(v) for v in self.b_state.tolist()]
            state["aivat_w_state"] = [float(v) for v in self.w_state_lag.tolist()]
            state["aivat_n_state"] = float(self.n_state)
            state["aivat_has_state_gram"] = bool(self.has_state_gram)
        if self.aivat_oos_shrink:
            state["aivat_cov_oos_chance_ema"] = float(self.cov_oos_chance_ema)
            state["aivat_var_oos_chance_ema"] = float(self.var_oos_chance_ema)
            state["aivat_has_oos_chance"] = bool(self.has_oos_chance)
            state["aivat_gamma_chance_lag"] = float(self.gamma_chance_lag)
            state["aivat_cov_oos_state_ema"] = float(self.cov_oos_state_ema)
            state["aivat_var_oos_state_ema"] = float(self.var_oos_state_ema)
            state["aivat_has_oos_state"] = bool(self.has_oos_state)
            state["aivat_gamma_state_lag"] = float(self.gamma_state_lag)
        return state

    def restore_state(self, data: dict[str, Any]) -> None:
        """Restore VR-2/VR-3 estimator state from a `resume_bundle` JSON dict."""
        if "aivat_G" in data:
            g_arr = np.asarray(data["aivat_G"], dtype=np.float64)
            if g_arr.shape == (self.dim, self.dim):
                self.G = g_arr.copy()
        if "aivat_b" in data:
            b_arr = np.asarray(data["aivat_b"], dtype=np.float64).reshape(-1)
            if b_arr.shape == (self.dim,):
                self.b = b_arr.copy()
        if "aivat_w" in data:
            w_arr = np.asarray(data["aivat_w"], dtype=np.float32).reshape(-1)
            if w_arr.shape == (self.dim,):
                self.w_lag = w_arr.copy()
        if "aivat_n" in data:
            self.n = float(data["aivat_n"])
        self.has_gram = bool(data.get("aivat_has_gram", self.n > 0.0))
        self.last_w_l2 = float(np.linalg.norm(self.w_lag.astype(np.float64)))
        self.last_active_ch = int(
            np.sum(np.isfinite(np.diag(self.G)) & (np.diag(self.G) > 1.0e-12))
        )
        if self.otb_state_dim > 0 and self.G_state is not None:
            if "aivat_G_state" in data:
                gs = np.asarray(data["aivat_G_state"], dtype=np.float64)
                if gs.shape == (self.otb_state_dim, self.otb_state_dim):
                    self.G_state = gs.copy()
            if "aivat_b_state" in data:
                bs = np.asarray(data["aivat_b_state"], dtype=np.float64).reshape(-1)
                if bs.shape == (self.otb_state_dim,):
                    self.b_state = bs.copy()
            if "aivat_w_state" in data:
                ws = np.asarray(data["aivat_w_state"], dtype=np.float32).reshape(-1)
                if ws.shape == (self.otb_state_dim,):
                    self.w_state_lag = ws.copy()
            if "aivat_n_state" in data:
                self.n_state = float(data["aivat_n_state"])
            self.has_state_gram = bool(data.get("aivat_has_state_gram", self.n_state > 0.0))
            if self.w_state_lag is not None:
                self.last_w_state_l2 = float(np.linalg.norm(self.w_state_lag.astype(np.float64)))
            self.last_state_active_ch = int(
                np.sum(np.isfinite(np.diag(self.G_state)) & (np.diag(self.G_state) > 1.0e-12))
            )
        if self.aivat_oos_shrink:
            self.cov_oos_chance_ema = float(data.get("aivat_cov_oos_chance_ema", 0.0))
            self.var_oos_chance_ema = float(data.get("aivat_var_oos_chance_ema", 0.0))
            self.has_oos_chance = bool(data.get("aivat_has_oos_chance", False))
            self.gamma_chance_lag = float(data.get("aivat_gamma_chance_lag", 1.0))
            self.cov_oos_state_ema = float(data.get("aivat_cov_oos_state_ema", 0.0))
            self.var_oos_state_ema = float(data.get("aivat_var_oos_state_ema", 0.0))
            self.has_oos_state = bool(data.get("aivat_has_oos_state", False))
            self.gamma_state_lag = float(data.get("aivat_gamma_state_lag", 1.0))
