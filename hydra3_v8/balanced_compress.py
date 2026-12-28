"""Randomized Moment-Preserving World Compressor (Box-Split Tillé Cube Flight Phase).

Implements exact moment-preserving, martingale-unbiased world sparsification
(`K -> k_target`, e.g. `192 -> 32 + 32`) via exact integer copy splitting plus
box-constrained `[0, 1/k]` Tillé Cube flight phase and Hayakawa-style randomized
tree recombination backed by Gauss-Jordan simplex pivots with lazy column-pivoted
QR refactorization, plus a vectorized Mahjong feature builder and dual-stage
`192 -> 32 + 32` helper for Hydra3 v8 search.

Mathematical invariants guaranteed on every draw:
  1. Exact nonnegativity and unit mass: `weights >= 0.0`, `sum(weights) == 1.0`.
  2. Exact support cap: `count(weights > 0) <= max(k_target, rank([1; phi^T]))`,
     strictly `<= k_target` whenever `D <= k_target - 1`.
  3. Exact pathwise moment preservation: `max |weights @ phi[idx] - p @ phi| < 1e-11`.
  4. Exact martingale unbiasedness: `E[p_tilde] == p` and `E[p_tilde @ U] == p @ U`
     for every nonlinear payoff `U` (even orthogonal to `phi`).
  5. High rollout ESS (`box_split=True` default): heavy worlds receive
     `floor(k * p_i)` independent `1/k` slots (capped at `k - r_eff`), and the
     `[0, 1/k]` box flight phase locks up to `k - r_eff` equal-weight `1/k` slots
     before exact `r_eff`-slot simplex compression of the remaining fractional mass.
"""

from __future__ import annotations

import importlib
import math
import os
import sys
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.linalg import qr as sp_qr
from scipy.linalg.blas import daxpy, dger

_TOK_ALL_SEAT_SLICE: slice = slice(34, 38)
_TOK_OPP_SEAT_SLICE: slice = slice(35, 38)
_TOK_SEAT_COL_IS_DEALER: int = 4
_TOK_SEAT_COL_SCORE: int = 12
_TOK_TILE_COL_IS_OWN_WAIT: int = 16
_TOK_TILE_COL_IS_EFFECTIVE: int = 17
_TOK_MATCH_ROW: int = 38
_TOK_MATCH_COL_ROUND_PROG: int = 7
_TOK_MATCH_COL_HONBA: int = 12
_TOK_MATCH_COL_KYOTAKU: int = 13
_MAX_SHORTLIST: int = 4
_CONST_FEATURE_EPS: float = 1.0e-14
_PIVOT_REL_TOL: float = 1.0e-4
_TABLEAU_MAX_BOUND: float = 1.0e5
_SUM_DRIFT_TOL: float = 1.0e-6
_ZERO_SNAP_EPS: float = 1.0e-15
_DEFAULT_ARENA_PAYOFF: tuple[float, float, float, float] = (1.0, 0.6, 0.0, -1.2)
_CPP_RC_IMPORT_LOCK = threading.Lock()
_CPP_RC_TRIED_IMPORT: bool = False
_MISSING: object = object()


def _get_cpp_rank_cube_batch() -> Callable[..., dict[str, np.ndarray]] | None:
    """Return `_mahcu_tpu_ext.rank_cube_compress_batch` when enabled and available, else None."""
    if os.environ.get("HYDRA3_DISABLE_CPP_RANK_CUBE", "0") == "1":
        return None
    global _CPP_RC_TRIED_IMPORT
    mod = sys.modules.get("_mahcu_tpu_ext", _MISSING)
    if mod is None:
        return None
    if mod is not _MISSING:
        fn = getattr(mod, "rank_cube_compress_batch", None)
        if callable(fn):
            return fn
    elif _CPP_RC_TRIED_IMPORT:
        return None
    with _CPP_RC_IMPORT_LOCK:
        mod = sys.modules.get("_mahcu_tpu_ext", _MISSING)
        if mod is _MISSING:
            if _CPP_RC_TRIED_IMPORT:
                return None
            repo_root = Path(__file__).resolve().parents[1]
            for cand in (
                repo_root / "hydra3_tpu",
                repo_root / "build" / "hydra3-tpu",
                repo_root / "hydra3_tpu" / "cpp" / "build",
            ):
                if cand.is_dir() and str(cand) not in sys.path:
                    sys.path.append(str(cand))
            try:
                mod = importlib.import_module("_mahcu_tpu_ext")
            except ImportError:
                _CPP_RC_TRIED_IMPORT = True
                return None
        if mod is None:
            return None
        fn = getattr(mod, "rank_cube_compress_batch", None)
        return fn if callable(fn) else None


def _validate_batch_phi_finite(phi_arr: np.ndarray, vm: np.ndarray | None) -> None:
    """Validate finiteness of active `phi_arr` entries matching `_prepare_batch_phi` semantics."""
    if int(phi_arr.shape[2]) == 0:
        return
    if vm is not None and not bool(np.all(vm)):
        if not bool(np.all(np.isfinite(phi_arr[vm]))):
            raise ValueError("phi must contain only finite values")
    elif not bool(np.all(np.isfinite(phi_arr))):
        raise ValueError("phi must contain only finite values")


def _try_cpp_rank_cube_batch(
    p_arr: np.ndarray,
    phi_arr: np.ndarray,
    k_tgt: int,
    gen: np.random.Generator,
    ret_m: int,
    tol: float,
    vm: np.ndarray | None,
    box_split: bool,
    rank_cap_mode: bool,
    rm: np.ndarray | None,
    p_k: int,
    *,
    root_seeds_u64: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Dispatch eligible box-split batch compression to C++23 `rank_cube_compress_batch`."""
    d_in = int(phi_arr.shape[2])
    if not (
        box_split
        and ret_m == 0
        and 1 <= k_tgt <= 128
        and 0 < int(phi_arr.shape[0])
        and 0 < int(phi_arr.shape[1]) <= 256
        and d_in <= min(31, k_tgt - 1)
        and math.isfinite(tol)
        and tol > 0.0
    ):
        return None
    cpp_fn = _get_cpp_rank_cube_batch()
    if cpp_fn is None:
        return None
    _validate_batch_phi_finite(phi_arr, vm)
    cpp_seed = int(gen.integers(0, 1 << 63, dtype=np.uint64))
    p_c = np.ascontiguousarray(p_arr, dtype=np.float64)
    phi_c = np.ascontiguousarray(phi_arr, dtype=np.float64)
    vm_c = np.ascontiguousarray(vm, dtype=np.bool_) if vm is not None else None
    rm_c = np.ascontiguousarray(rm, dtype=np.bool_) if rm is not None else None
    if root_seeds_u64 is not None:
        rs_c = np.ascontiguousarray(root_seeds_u64, dtype=np.uint64)
        try:
            out = cpp_fn(
                p_c,
                phi_c,
                vm_c,
                rm_c,
                k_tgt,
                bool(rank_cap_mode),
                p_k,
                float(tol),
                cpp_seed,
                0,
                root_seeds_u64=rs_c,
            )
            return out["indices"], out["weights"]
        except TypeError:
            return None
    out = cpp_fn(
        p_c,
        phi_c,
        vm_c,
        rm_c,
        k_tgt,
        bool(rank_cap_mode),
        p_k,
        float(tol),
        cpp_seed,
        0,
    )
    return out["indices"], out["weights"]


def compute_compression_ess_stats(
    indices: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(ess_slot, ess_hidden)` distinguishing rollout-slot ESS from hidden-world ESS.

    Matches Deep Report #6 §14.6:
      - `ess_slot = 1 / sum_s w_s^2` (averaging power over independent continuation rollouts).
      - `ess_hidden = 1 / sum_h (sum_{s: idx[s] == h} w_s)^2` (effective distinct hidden worlds).

    Supports both 1D `[K]` (returns 0-d float64 arrays) and 2D `[G, K]` (returns `[G]` float64).
    """
    idx_arr = np.asarray(indices, dtype=np.int64)
    w_arr = np.asarray(weights, dtype=np.float64)
    if idx_arr.shape != w_arr.shape or idx_arr.ndim not in (1, 2):
        raise ValueError(
            f"indices and weights must share 1D [K] or 2D [G, K] shape, "
            f"got {idx_arr.shape} and {w_arr.shape}"
        )
    unbatched = idx_arr.ndim == 1
    if unbatched:
        idx_2d = idx_arr[None, :]
        w_2d = w_arr[None, :]
    else:
        idx_2d = idx_arr
        w_2d = w_arr

    g_sz, k_sz = int(idx_2d.shape[0]), int(idx_2d.shape[1])
    if g_sz == 0 or k_sz == 0:
        z = np.zeros((g_sz,), dtype=np.float64)
        if unbatched:
            return np.asarray(0.0, dtype=np.float64), np.asarray(0.0, dtype=np.float64)
        return z, z.copy()

    w_pos = np.where(np.isfinite(w_2d) & (w_2d > 0.0), w_2d, 0.0)
    w_sum = np.sum(w_pos, axis=1)
    has_mass = w_sum > 0.0
    wn = np.where(has_mass[:, None], w_pos / np.maximum(w_sum[:, None], 1.0e-300), 0.0)
    ess_slot = np.where(has_mass, 1.0 / np.maximum(np.sum(wn * wn, axis=1), 1.0e-300), 0.0)

    ord_i = np.argsort(idx_2d, axis=1)
    s_idx = np.take_along_axis(idx_2d, ord_i, axis=1)
    s_w = np.take_along_axis(wn, ord_i, axis=1)
    flat_g = np.repeat(np.arange(g_sz, dtype=np.intp), k_sz)
    flat_idx = s_idx.ravel()
    flat_w = s_w.ravel()
    starts = np.empty(g_sz * k_sz, dtype=bool)
    starts[0] = True
    starts[1:] = (flat_g[1:] != flat_g[:-1]) | (flat_idx[1:] != flat_idx[:-1])
    start_pos = np.flatnonzero(starts)
    grp_w = np.add.reduceat(flat_w, start_pos)
    grp_g = flat_g[start_pos]
    sum_h_sq = np.bincount(grp_g, weights=grp_w * grp_w, minlength=g_sz)
    ess_hidden = np.where(has_mass, 1.0 / np.maximum(sum_h_sq, 1.0e-300), 0.0)

    if unbatched:
        return (
            np.asarray(ess_slot[0], dtype=np.float64),
            np.asarray(ess_hidden[0], dtype=np.float64),
        )
    return ess_slot, ess_hidden


class TwoStageCompressionResult(NamedTuple):
    """Output bundle for independent two-stage (`Stage 0` + `Stage 1`) world compression."""

    idx_stage0: np.ndarray
    w_stage0: np.ndarray
    worlds_stage0: np.ndarray
    wv_stage0: np.ndarray
    idx_stage1: np.ndarray
    w_stage1: np.ndarray
    worlds_stage1: np.ndarray
    wv_stage1: np.ndarray
    ess_frac: np.ndarray
    extra_stage0: tuple[np.ndarray, ...]
    extra_stage1: tuple[np.ndarray, ...]

    @property
    def ess_slot_stage0(self) -> np.ndarray:
        """Per-root Stage-0 rollout-slot ESS `1 / sum_s w_s^2` (`[G]` float64)."""
        return compute_compression_ess_stats(self.idx_stage0, self.w_stage0)[0]

    @property
    def ess_hidden_stage0(self) -> np.ndarray:
        """Per-root Stage-0 distinct-hidden-world ESS (`[G]` float64)."""
        return compute_compression_ess_stats(self.idx_stage0, self.w_stage0)[1]

    @property
    def ess_slot_stage1(self) -> np.ndarray:
        """Per-root Stage-1 rollout-slot ESS `1 / sum_s w_s^2` (`[G]` float64)."""
        return compute_compression_ess_stats(self.idx_stage1, self.w_stage1)[0]

    @property
    def ess_hidden_stage1(self) -> np.ndarray:
        """Per-root Stage-1 distinct-hidden-world ESS (`[G]` float64)."""
        return compute_compression_ess_stats(self.idx_stage1, self.w_stage1)[1]


def _bf16_u16_to_f32(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr)
    if a.dtype == np.uint16:
        return (a.astype(np.uint32) << np.uint32(16)).view(np.float32)
    return a.astype(np.float32, copy=False)


def _coerce_rng(rng: np.random.Generator | int | None) -> np.random.Generator:
    if isinstance(rng, np.random.Generator):
        return rng
    if rng is None:
        return np.random.default_rng()
    return np.random.default_rng(int(rng) & ((1 << 64) - 1))


def _normalize_features_1d(phi_act: np.ndarray) -> np.ndarray:
    """Drop constant columns and rescale remaining active columns to `[-1, 1]`."""
    if phi_act.shape[1] == 0:
        return np.empty((phi_act.shape[0], 0), dtype=np.float64)
    lo = phi_act.min(axis=0)
    hi = phi_act.max(axis=0)
    span = hi - lo
    keep = span > _CONST_FEATURE_EPS
    if not bool(np.any(keep)):
        return np.empty((phi_act.shape[0], 0), dtype=np.float64)
    mid = 0.5 * (hi[keep] + lo[keep])
    half = 0.5 * span[keep]
    return (phi_act[:, keep] - mid[None, :]) / half[None, :]


def _extract_independent_rows(M: np.ndarray, tol: float) -> np.ndarray:
    """Keep row 0 (unit-mass constraint) plus linearly independent rows of `M`."""
    m_rows = int(M.shape[0])
    if m_rows <= 1:
        return M[:1, :]
    if int(M.shape[1]) == 0:
        return np.ascontiguousarray(M[:1, :])
    # Deflate row 0 (constant-1 unit-mass constraint) before pivoted QR so row 0
    # stays first unconditionally and span(M[keep]) == span(M) with zero rank drop.
    X = M[1:, :] - np.mean(M[1:, :], axis=1, keepdims=True)
    _, R, piv = sp_qr(X.T, mode="economic", pivoting=True, check_finite=False)
    diag = np.abs(np.diag(R))
    if diag.size == 0 or float(diag[0]) <= tol:
        return np.ascontiguousarray(M[:1, :])
    r_orth = int(np.sum(diag > tol * max(1.0, float(diag[0]))))
    if r_orth >= m_rows - 1:
        return M
    keep = np.asarray([0, *(1 + piv[:r_orth]).tolist()], dtype=np.intp)
    return np.ascontiguousarray(M[keep, :])


def _build_tableau_1d(
    M_src: np.ndarray,
    act_loc: np.ndarray,
    tol: float,
    *,
    force_qr: bool = False,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Build basis ordering `ord_loc` and Fortran-order tableau `T = M_B^{-1} M_N`."""
    Ma = M_src[:, act_loc]
    r_max, m = int(Ma.shape[0]), int(Ma.shape[1])
    if r_max == 0:
        return act_loc.copy(), np.empty((0, m), dtype=np.float64, order="F"), 0
    if r_max == 1:
        # Pure mass-sum constraint: row 0 is all ones, so T is identically all ones.
        return act_loc.copy(), np.ones((1, max(0, m - 1)), dtype=np.float64, order="F"), 1

    if (not force_qr) and m > r_max:
        try:
            T_try = np.linalg.solve(Ma[:, :r_max], Ma[:, r_max:])
            if (
                bool(np.all(np.isfinite(T_try)))
                and float(np.max(np.abs(T_try))) < 1.0e4
                and float(np.max(np.abs(np.sum(T_try, axis=0) - 1.0))) < 1.0e-7
            ):
                return act_loc.copy(), np.asfortranarray(T_try), r_max
        except np.linalg.LinAlgError:
            pass

    _, R, piv = sp_qr(Ma, mode="economic", pivoting=True, check_finite=False)
    diag = np.abs(np.diag(R))
    if diag.size == 0 or float(diag[0]) <= tol:
        return act_loc.copy(), np.empty((0, m), dtype=np.float64, order="F"), 0
    r = int(np.sum(diag > max(tol, 1.0e-12 * float(diag[0]))))
    ord_loc = act_loc[piv]
    if r >= m:
        return ord_loc, np.empty((r, 0), dtype=np.float64, order="F"), r
    # Use np.linalg.solve rather than scipy.linalg.solve_triangular (100x faster on 32x32).
    T_qr = np.linalg.solve(np.ascontiguousarray(R[:r, :r]), np.ascontiguousarray(R[:r, r:]))
    return ord_loc, np.asfortranarray(T_qr), r


def _reduce_tableau_1d(
    M_g: np.ndarray,
    p_g: np.ndarray,
    out_k: int,
    rng: np.random.Generator,
    tol: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Run exact randomized simplex-pivot flight phase on `M_g [r_max, n_g]` to `<= max(out_k, r)`."""
    n_g = int(p_g.size)
    if n_g <= out_k:
        return np.arange(n_g, dtype=np.intp), p_g.astype(np.float64, copy=True)

    # Sort descending by weight so heaviest elements occupy the basis and light ones leave first.
    desc = np.argsort(-p_g)
    p_work = p_g.astype(np.float64, copy=True)
    ord_loc, T, r = _build_tableau_1d(M_g, desc, tol)
    n_nb = n_g - r
    target_n = max(out_k, r)
    if r + n_nb <= target_n or r == 0:
        surv = ord_loc[: r + n_nb]
        return surv, np.maximum(p_work[surv], 0.0)

    p_B = p_work[ord_loc[:r]].copy()
    p_N = p_work[ord_loc[r:]].copy()
    u_draws = rng.random(n_nb + 16).tolist()
    u_idx = 0
    neg_tol = -tol
    rat = np.empty(r, dtype=np.float64)
    col_buf = np.empty(r, dtype=np.float64)
    row_buf = np.empty(n_nb, dtype=np.float64)
    growth = 1.0
    max_refactors = max(16, 2 * n_g)
    n_refactors = 0

    def _refactor_remaining() -> None:
        nonlocal ord_loc, T, r, n_nb, target_n, p_B, p_N, rat, col_buf, row_buf, growth, n_refactors
        n_refactors += 1
        p_work[ord_loc[:r]] = np.maximum(p_B, 0.0)
        if n_nb > 0:
            p_work[ord_loc[r : r + n_nb]] = np.maximum(p_N[:n_nb], 0.0)
        rem = ord_loc[: r + n_nb]
        nz = p_work[rem] > _ZERO_SNAP_EPS
        rem = rem[nz] if bool(np.any(nz)) else rem[:1]
        rem_desc = rem[np.argsort(-p_work[rem])]
        ord_loc, T, r = _build_tableau_1d(M_g, rem_desc, tol)
        n_nb = int(ord_loc.size) - r
        target_n = max(out_k, r)
        p_B = p_work[ord_loc[:r]].copy()
        p_N = p_work[ord_loc[r:]].copy() if n_nb > 0 else np.empty(0, dtype=np.float64)
        rat = np.empty(r, dtype=np.float64)
        col_buf = np.empty(r, dtype=np.float64)
        row_buf = np.empty(max(1, n_nb), dtype=np.float64)
        growth = 1.0

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        step_since_check = 0
        while r + n_nb > target_n and n_nb > 0:
            j = n_nb - 1
            p_j = float(p_N[j])
            if p_j <= _ZERO_SNAP_EPS:
                n_nb -= 1
                continue

            t_j = T[:, j]
            step_since_check += 1
            if step_since_check >= 8:
                step_since_check = 0
                if abs(float(t_j.sum()) - 1.0) > _SUM_DRIFT_TOL:
                    if n_refactors >= max_refactors:
                        break
                    _refactor_remaining()
                    continue

            # Fast reciprocal ratio test s = t_j / p_B (zero np.where allocations on normal steps).
            np.divide(t_j, p_B, out=rat)
            i_a = int(rat.argmax())
            inv_a = float(rat[i_a])
            i_b_c = int(rat.argmin())
            inv_b = -float(rat[i_b_c])

            if (
                math.isfinite(inv_a)
                and inv_a > 0.0
                and float(t_j[i_a]) > tol
                and (inv_b <= 0.0 or (math.isfinite(inv_b) and float(t_j[i_b_c]) < neg_tol))
            ):
                alpha = float(p_B[i_a]) / float(t_j[i_a])
                if inv_b > 0.0:
                    beta_b = float(p_B[i_b_c]) / (-float(t_j[i_b_c]))
                    if beta_b < p_j:
                        beta = beta_b
                        i_b = i_b_c
                    else:
                        beta = p_j
                        i_b = -1
                else:
                    beta = p_j
                    i_b = -1
            else:
                # Exact masked fallback when any p_B[i] == 0 or near-zero noise entry won argmax/min.
                np.maximum(p_B, 0.0, out=p_B)
                np.divide(p_B, t_j, out=rat)
                ra = np.where(t_j > tol, rat, np.inf)
                i_a = int(ra.argmin())
                alpha = float(ra[i_a])
                if not math.isfinite(alpha):
                    if n_refactors >= max_refactors:
                        break
                    _refactor_remaining()
                    step_since_check = 0
                    continue
                rb = np.where(t_j < neg_tol, -rat, np.inf)
                i_b_c = int(rb.argmin())
                beta_b = float(rb[i_b_c])
                if beta_b < p_j:
                    beta = beta_b
                    i_b = i_b_c
                else:
                    beta = p_j
                    i_b = -1

            if u_idx >= len(u_draws):
                u_draws = rng.random(n_nb + 16).tolist()
                u_idx = 0
            u = u_draws[u_idx]
            u_idx += 1

            if u * (alpha + beta) < beta:
                daxpy(t_j, p_B, a=-alpha)
                np.maximum(p_B, 0.0, out=p_B)
                p_B[i_a] = 0.0
                p_j_new = p_j + alpha
                leave_b = i_a
            else:
                daxpy(t_j, p_B, a=beta)
                np.maximum(p_B, 0.0, out=p_B)
                if i_b >= 0:
                    p_B[i_b] = 0.0
                p_j_new = 0.0 if i_b == -1 else max(0.0, p_j - beta)
                leave_b = i_b

            if leave_b == -1:
                n_nb -= 1
                continue

            piv_val = float(t_j[leave_b])
            p_B[leave_b] = p_j_new
            ord_loc[leave_b] = ord_loc[r + j]
            n_nb -= 1
            if n_nb == 0:
                break

            abs_piv = abs(piv_val)
            max_tj = max(float(t_j.max()), -float(t_j.min()))
            scale_ref = max(max_tj, 1.0)
            need_ref = abs_piv < _PIVOT_REL_TOL * scale_ref
            if not need_ref:
                growth *= 1.0 + max_tj / abs_piv
                if growth > 1.0e6:
                    cur_max = float(np.abs(T[:, :n_nb]).max())
                    if cur_max > _TABLEAU_MAX_BOUND:
                        need_ref = True
                    else:
                        growth = max(1.0, cur_max)

            if need_ref and n_refactors < max_refactors:
                _refactor_remaining()
                step_since_check = 0
                continue

            inv_p = 1.0 / piv_val
            rv = row_buf[:n_nb]
            np.multiply(T[leave_b, :n_nb], inv_p, out=rv)
            col_buf[:] = t_j
            col_buf[leave_b] = 0.0
            dger(-1.0, col_buf, rv, a=T[:, :n_nb], overwrite_a=1)
            T[leave_b, :n_nb] = rv

    surv = ord_loc[: r + n_nb]
    w_out = np.empty(r + n_nb, dtype=np.float64)
    w_out[:r] = np.maximum(p_B, 0.0)
    if n_nb > 0:
        w_out[r:] = np.maximum(p_N[:n_nb], 0.0)
    nz_out = w_out > _ZERO_SNAP_EPS
    if bool(np.any(nz_out)):
        return surv[nz_out], w_out[nz_out]
    return surv[:1], np.array([float(np.sum(p_g))], dtype=np.float64)


def _compress_core_1d(
    M_full: np.ndarray,
    idx_in: np.ndarray,
    p_in: np.ndarray,
    k_target: int,
    rng: np.random.Generator,
    tol: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compress active subset `(idx_in, p_in)` using exact Hayakawa tree recombination."""
    cur_idx = idx_in.copy()
    cur_p = p_in.astype(np.float64, copy=True)
    r_rows = int(M_full.shape[0])
    target = max(int(k_target), r_rows)

    while int(cur_idx.size) > target:
        n = int(cur_idx.size)
        if n <= 2 * target + 1:
            s_loc, s_p = _reduce_tableau_1d(M_full[:, cur_idx], cur_p, target, rng, tol)
            cur_idx = cur_idx[s_loc]
            cur_p = s_p
            break

        order = np.argsort(-cur_p)
        cur_idx = cur_idx[order]
        cur_p = cur_p[order]

        n_g = min(max(2 * target, min(24, 4 * target)), n // 2)
        q, rem = divmod(n, n_g)
        if rem == 0:
            p_2d = cur_p.reshape(n_g, q)
            P_g = np.sum(p_2d, axis=1)
            M_w = M_full[:, cur_idx].reshape(r_rows, n_g, q) * p_2d[None, :, :]
            M_g = np.sum(M_w, axis=2) / np.maximum(P_g[None, :], 1.0e-300)
            sg, npg = _reduce_tableau_1d(M_g, P_g, target, rng, tol)
            scale = npg / np.maximum(P_g[sg], 1.0e-300)
            cur_idx = cur_idx.reshape(n_g, q)[sg].ravel()
            cur_p = (p_2d[sg] * scale[:, None]).ravel()
        else:
            starts = (np.arange(n_g, dtype=np.intp) * n) // n_g
            P_g = np.add.reduceat(cur_p, starts)
            M_w = M_full[:, cur_idx] * cur_p[None, :]
            M_g = np.add.reduceat(M_w, starts, axis=1) / np.maximum(P_g[None, :], 1.0e-300)
            sg, npg = _reduce_tableau_1d(M_g, P_g, target, rng, tol)
            ends = np.empty(n_g, dtype=np.intp)
            ends[:-1] = starts[1:]
            ends[-1] = n
            new_idx_parts: list[np.ndarray] = []
            new_p_parts: list[np.ndarray] = []
            for gi, npg_v in zip(sg.tolist(), npg.tolist()):
                if npg_v <= _ZERO_SNAP_EPS:
                    continue
                s0, s1 = int(starts[gi]), int(ends[gi])
                sc = npg_v / max(float(P_g[gi]), 1.0e-300)
                new_idx_parts.append(cur_idx[s0:s1])
                new_p_parts.append(cur_p[s0:s1] * sc)
            if not new_idx_parts:
                break
            cur_idx = np.concatenate(new_idx_parts)
            cur_p = np.concatenate(new_p_parts)

        nz = cur_p > _ZERO_SNAP_EPS
        if not bool(np.all(nz)) and bool(np.any(nz)):
            cur_idx = cur_idx[nz]
            cur_p = cur_p[nz]
        if int(cur_idx.size) >= n:
            # Rank floor reached: run one direct singleton pass and exit.
            s_loc, s_p = _reduce_tableau_1d(M_full[:, cur_idx], cur_p, target, rng, tol)
            cur_idx = cur_idx[s_loc]
            cur_p = s_p
            break

    return cur_idx, cur_p


def _cap_integer_splits_1d(u: np.ndarray, cap: int) -> np.ndarray:
    """Compute deterministic integer copy counts `0 <= m_i <= floor(u_i)` with `sum(m) <= cap`."""
    m = np.floor(u).astype(np.int64)
    m_tot = int(np.sum(m))
    if m_tot <= cap:
        return m
    if cap <= 0:
        return np.zeros_like(m)
    # Water-fill reduction: decrement slots with smallest fractional remainder `u_i - m_i`
    # so the maximum leftover remainder in the simplex core is minimized deterministically.
    excess = m_tot - cap
    for _ in range(excess):
        pos = np.flatnonzero(m > 0)
        rem_u = u[pos] - m[pos]
        m[int(pos[int(np.argmin(rem_u))])] -= 1
    return m


def _pivotal_sample_batch_np(
    p_b: np.ndarray,
    k_tgt: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized O(log K)-round parallel pairwise pivotal sampling for `r_eff == 1` batches.

    Produces exact equal-weight `1 / k_tgt` slots (`ESS == float(k_tgt)`) with exact
    martingale unbiasedness `E[count_i / k_tgt] == p_i` across `[B, K]` simultaneously.
    """
    b_sz, k_in = int(p_b.shape[0]), int(p_b.shape[1])
    inv_k = 1.0 / float(k_tgt)
    u = float(k_tgt) * p_b
    m = np.floor(u).astype(np.int64)
    u_cur = np.maximum(u - m, 0.0)
    init_one = u_cur >= 1.0 - _ZERO_SNAP_EPS
    if bool(np.any(init_one)):
        m += init_one.astype(np.int64)
        u_cur = np.where(init_one, 0.0, u_cur)

    idx_cur = np.broadcast_to(np.arange(k_in, dtype=np.int32), (b_sz, k_in)).copy()
    while int(u_cur.shape[1]) > 1:
        w_m = int(u_cur.shape[1])
        n_pairs = w_m // 2
        has_odd = (w_m & 1) == 1
        ua = u_cur[:, 0 : 2 * n_pairs : 2]
        ub = u_cur[:, 1 : 2 * n_pairs : 2]
        ia = idx_cur[:, 0 : 2 * n_pairs : 2]
        ib = idx_cur[:, 1 : 2 * n_pairs : 2]

        alpha = np.minimum(1.0 - ua, ub)
        beta = np.minimum(ua, 1.0 - ub)
        denom = alpha + beta
        draws = rng.random((b_sz, n_pairs))
        go_plus = draws * denom < beta
        ua_new = np.where(go_plus, np.minimum(1.0, ua + alpha), np.maximum(0.0, ua - beta))
        ub_new = np.where(go_plus, np.maximum(0.0, ub - alpha), np.minimum(1.0, ub + beta))

        active_p = denom > _ZERO_SNAP_EPS
        ua_new = np.where(
            active_p & go_plus & (1.0 - ua <= ub),
            1.0,
            np.where(active_p & (~go_plus) & (ua <= 1.0 - ub), 0.0, ua_new),
        )
        ub_new = np.where(
            active_p & go_plus & (ub <= 1.0 - ua),
            0.0,
            np.where(active_p & (~go_plus) & (1.0 - ub <= ua), 1.0, ub_new),
        )

        a_one = ua_new >= 1.0 - _ZERO_SNAP_EPS
        b_one = ub_new >= 1.0 - _ZERO_SNAP_EPS
        if bool(np.any(a_one)):
            ra, ca = np.nonzero(a_one)
            m[ra, ia[ra, ca]] += 1
            ua_new = np.where(a_one, 0.0, ua_new)
        if bool(np.any(b_one)):
            rb, cb = np.nonzero(b_one)
            m[rb, ib[rb, cb]] += 1
            ub_new = np.where(b_one, 0.0, ub_new)

        keep_a = ua_new > _ZERO_SNAP_EPS
        u_pair = np.where(keep_a, ua_new, np.where(ub_new > _ZERO_SNAP_EPS, ub_new, 0.0))
        i_pair = np.where(keep_a, ia, ib)
        if has_odd:
            u_cur = np.concatenate([u_pair, u_cur[:, -1:]], axis=1)
            idx_cur = np.concatenate([i_pair, idx_cur[:, -1:]], axis=1)
        else:
            u_cur = u_pair
            idx_cur = i_pair

    fin_one = u_cur[:, 0] >= 0.5
    if bool(np.any(fin_one)):
        rf = np.flatnonzero(fin_one)
        m[rf, idx_cur[rf, 0]] += 1

    m_sums = np.sum(m, axis=1)
    if not bool(np.all(m_sums == k_tgt)):
        for b in np.flatnonzero(m_sums != k_tgt).tolist():
            diff = k_tgt - int(m_sums[b])
            if diff > 0:
                m[b, int(np.argmax(p_b[b]))] += diff
            elif diff < 0:
                for _ in range(-diff):
                    pos = np.flatnonzero(m[b] > 0)
                    m[b, int(pos[int(np.argmin(p_b[b, pos]))])] -= 1

    base_k = np.broadcast_to(np.arange(k_in, dtype=np.int32), (b_sz, k_in)).ravel()
    out_idx = np.repeat(base_k, m.ravel()).reshape(b_sz, k_tgt)
    out_w = np.full((b_sz, k_tgt), inv_k, dtype=np.float64)
    return out_idx, out_w


def _pivotal_sample_1d(
    idx_in: np.ndarray,
    u_in: np.ndarray,
    n_pick: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Exact O(n) parallel pairwise pivotal sampling of `n_pick` equal-weight `1/k` slots."""
    if n_pick <= 0:
        return np.empty(0, dtype=np.intp)
    cur_idx = idx_in.copy()
    cur_u = np.clip(u_in.astype(np.float64, copy=True), 0.0, 1.0)
    picked: list[np.ndarray] = []
    n_got = 0

    while n_got < n_pick and int(cur_idx.size) > 0:
        is_one = cur_u >= 1.0 - _ZERO_SNAP_EPS
        is_frac = (cur_u > _ZERO_SNAP_EPS) & (~is_one)
        if bool(np.any(is_one)):
            o_idx = cur_idx[is_one]
            take = min(int(o_idx.size), n_pick - n_got)
            picked.append(o_idx[:take])
            n_got += take
            if n_got >= n_pick:
                break
        cur_idx = cur_idx[is_frac]
        cur_u = cur_u[is_frac]
        n_f = int(cur_idx.size)
        if n_f == 0:
            break
        if n_f == 1:
            if float(cur_u[0]) >= 0.5:
                picked.append(cur_idx[:1])
                n_got += 1
            break

        n_pairs = n_f // 2
        ua = cur_u[0 : 2 * n_pairs : 2]
        ub = cur_u[1 : 2 * n_pairs : 2]
        alpha = np.minimum(1.0 - ua, ub)
        beta = np.minimum(ua, 1.0 - ub)
        denom = alpha + beta
        draws = rng.random(n_pairs)
        go_plus = draws * denom < beta
        ua_new = np.where(go_plus, np.minimum(1.0, ua + alpha), np.maximum(0.0, ua - beta))
        ub_new = np.where(go_plus, np.maximum(0.0, ub - alpha), np.minimum(1.0, ub + beta))
        ua_new = np.where(
            go_plus & (1.0 - ua <= ub),
            1.0,
            np.where((~go_plus) & (ua <= 1.0 - ub), 0.0, ua_new),
        )
        ub_new = np.where(
            go_plus & (ub <= 1.0 - ua),
            0.0,
            np.where((~go_plus) & (1.0 - ub <= ua), 1.0, ub_new),
        )
        cur_u[0 : 2 * n_pairs : 2] = ua_new
        cur_u[1 : 2 * n_pairs : 2] = ub_new

    if n_got < n_pick:
        need = n_pick - n_got
        fallback = int(idx_in[int(np.argmax(u_in))]) if int(idx_in.size) > 0 else 0
        picked.append(np.full(need, fallback, dtype=np.intp))
    return np.concatenate(picked) if picked else np.empty(0, dtype=np.intp)


def _box_flight_tableau_window_1d(
    M_sub: np.ndarray,
    win_loc: np.ndarray,
    u_work: np.ndarray,
    cap_ones: int,
    rng: np.random.Generator,
    tol: float,
    *,
    force_qr: bool = False,
    refactor_mult: int = 1,
) -> tuple[list[int], np.ndarray]:
    """Run exact `[0, 1]` box-constrained Tillé Cube steps on one tableau window.

    Updates `u_work` in place for surviving local positions and returns
    `(ones_local_list, surviving_local_positions)` locking at most `cap_ones`
    elements.
    """
    ones_loc: list[int] = []
    if int(win_loc.size) == 0 or cap_ones <= 0:
        return ones_loc, win_loc

    ord_loc, T, r = _build_tableau_1d(M_sub, win_loc, tol, force_qr=force_qr)
    n_nb = int(ord_loc.size) - r
    if r == 0 or n_nb <= 0:
        return ones_loc, ord_loc

    u_B = u_work[ord_loc[:r]].copy()
    u_N = u_work[ord_loc[r:]].copy()
    u_draws = rng.random(n_nb + 16).tolist()
    u_idx = 0
    neg_tol = -tol
    rat_lo = np.empty(r, dtype=np.float64)
    rat_hi = np.empty(r, dtype=np.float64)
    one_m = np.empty(r, dtype=np.float64)
    col_buf = np.empty(r, dtype=np.float64)
    row_buf = np.empty(max(1, n_nb), dtype=np.float64)
    growth = 1.0
    max_refactors = max(16, 2 * int(win_loc.size)) * max(1, int(refactor_mult))
    n_refactors = 0

    def _refactor_window() -> None:
        nonlocal ord_loc, T, r, n_nb, u_B, u_N
        nonlocal rat_lo, rat_hi, one_m, col_buf, row_buf, growth, n_refactors
        n_refactors += 1
        u_work[ord_loc[:r]] = np.clip(u_B, 0.0, 1.0)
        if n_nb > 0:
            u_work[ord_loc[r : r + n_nb]] = np.clip(u_N[:n_nb], 0.0, 1.0)
        rem = ord_loc[: r + n_nb]
        ur = u_work[rem]
        is_o = ur >= 1.0 - _ZERO_SNAP_EPS
        is_f = (ur > _ZERO_SNAP_EPS) & (~is_o)
        if bool(np.any(is_o)):
            o_r = rem[is_o]
            take = min(int(o_r.size), cap_ones - len(ones_loc))
            if take > 0:
                ones_loc.extend(o_r[:take].tolist())
                u_work[o_r[:take]] = 0.0
            if len(ones_loc) >= cap_ones:
                keep_r = np.concatenate([o_r[take:], rem[is_f]])
                ord_loc = keep_r
                r = int(keep_r.size)
                n_nb = 0
                u_B = u_work[keep_r].copy()
                u_N = np.empty(0, dtype=np.float64)
                return
        f_rem = rem[is_f]
        if int(f_rem.size) == 0:
            ord_loc = np.empty(0, dtype=np.intp)
            r = 0
            n_nb = 0
            u_B = np.empty(0, dtype=np.float64)
            u_N = np.empty(0, dtype=np.float64)
            return
        if force_qr:
            f_rem = f_rem[::-1]
        else:
            dist_f = np.minimum(u_work[f_rem], 1.0 - u_work[f_rem])
            f_rem = f_rem[np.argsort(-dist_f)]
        ord_loc, T, r = _build_tableau_1d(M_sub, f_rem, tol, force_qr=force_qr)
        n_nb = int(ord_loc.size) - r
        u_B = u_work[ord_loc[:r]].copy()
        u_N = u_work[ord_loc[r:]].copy() if n_nb > 0 else np.empty(0, dtype=np.float64)
        rat_lo = np.empty(r, dtype=np.float64)
        rat_hi = np.empty(r, dtype=np.float64)
        one_m = np.empty(r, dtype=np.float64)
        col_buf = np.empty(r, dtype=np.float64)
        row_buf = np.empty(max(1, n_nb), dtype=np.float64)
        growth = 1.0

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        step_since_check = 0
        while n_nb > 0 and len(ones_loc) < cap_ones:
            j = n_nb - 1
            uj = float(u_N[j])
            if uj <= _ZERO_SNAP_EPS:
                u_work[int(ord_loc[r + j])] = 0.0
                n_nb -= 1
                continue
            if uj >= 1.0 - _ZERO_SNAP_EPS:
                loc_j = int(ord_loc[r + j])
                ones_loc.append(loc_j)
                u_work[loc_j] = 0.0
                n_nb -= 1
                continue

            t_j = T[:, j]
            step_since_check += 1
            if step_since_check >= 8:
                step_since_check = 0
                t_sum = float(t_j.sum())
                if (not math.isfinite(t_sum)) or abs(t_sum - 1.0) > _SUM_DRIFT_TOL:
                    if n_refactors >= max_refactors:
                        break
                    _refactor_window()
                    continue

            np.subtract(1.0, u_B, out=one_m)
            np.divide(t_j, u_B, out=rat_lo)
            np.divide(t_j, one_m, out=rat_hi)
            ia0 = int(rat_lo.argmax())
            inv_a0 = float(rat_lo[ia0])
            ia1 = int(rat_hi.argmin())
            inv_a1 = -float(rat_hi[ia1])
            ib0 = int(rat_lo.argmin())
            inv_b0 = -float(rat_lo[ib0])
            ib1 = int(rat_hi.argmax())
            inv_b1 = float(rat_hi[ib1])

            fast_ok = (
                (inv_a0 <= 0.0 or (math.isfinite(inv_a0) and float(t_j[ia0]) > tol))
                and (inv_a1 <= 0.0 or (math.isfinite(inv_a1) and float(t_j[ia1]) < neg_tol))
                and (inv_b0 <= 0.0 or (math.isfinite(inv_b0) and float(t_j[ib0]) < neg_tol))
                and (inv_b1 <= 0.0 or (math.isfinite(inv_b1) and float(t_j[ib1]) > tol))
            )
            if fast_ok:
                if inv_a0 >= inv_a1 and inv_a0 > 0.0:
                    alpha_b = float(u_B[ia0]) / float(t_j[ia0])
                    i_ab = ia0
                    a_b_one = False
                elif inv_a1 > 0.0:
                    alpha_b = float(one_m[ia1]) / (-float(t_j[ia1]))
                    i_ab = ia1
                    a_b_one = True
                else:
                    alpha_b = math.inf
                    i_ab = -1
                    a_b_one = True
                if alpha_b < 1.0 - uj:
                    alpha = alpha_b
                    i_a = i_ab
                    a_one = a_b_one
                else:
                    alpha = 1.0 - uj
                    i_a = -1
                    a_one = True

                if inv_b0 >= inv_b1 and inv_b0 > 0.0:
                    beta_b = float(u_B[ib0]) / (-float(t_j[ib0]))
                    i_bb = ib0
                    b_b_one = False
                elif inv_b1 > 0.0:
                    beta_b = float(one_m[ib1]) / float(t_j[ib1])
                    i_bb = ib1
                    b_b_one = True
                else:
                    beta_b = math.inf
                    i_bb = -1
                    b_b_one = False
                if beta_b < uj:
                    beta = beta_b
                    i_b = i_bb
                    b_one = b_b_one
                else:
                    beta = uj
                    i_b = -1
                    b_one = False
            else:
                np.clip(u_B, 0.0, 1.0, out=u_B)
                np.subtract(1.0, u_B, out=one_m)
                pos = t_j > tol
                neg = t_j < neg_tol
                sig = pos | neg
                abs_t = np.abs(t_j)
                ra = np.where(sig, np.where(pos, u_B, one_m) / abs_t, np.inf)
                i_ab = int(ra.argmin())
                alpha_b = float(ra[i_ab])
                if alpha_b < 1.0 - uj:
                    alpha = alpha_b
                    i_a = i_ab
                    a_one = bool(neg[i_ab])
                else:
                    alpha = 1.0 - uj
                    i_a = -1
                    a_one = True
                rb = np.where(sig, np.where(neg, u_B, one_m) / abs_t, np.inf)
                i_bb = int(rb.argmin())
                beta_b = float(rb[i_bb])
                if beta_b < uj:
                    beta = beta_b
                    i_b = i_bb
                    b_one = bool(pos[i_bb])
                else:
                    beta = uj
                    i_b = -1
                    b_one = False

            if not (math.isfinite(alpha) and math.isfinite(beta)):
                if n_refactors >= max_refactors:
                    break
                _refactor_window()
                step_since_check = 0
                continue

            if u_idx >= len(u_draws):
                u_draws = rng.random(n_nb + 16).tolist()
                u_idx = 0
            u_draw = u_draws[u_idx]
            u_idx += 1

            if u_draw * (alpha + beta) < beta:
                daxpy(t_j, u_B, a=-alpha)
                np.clip(u_B, 0.0, 1.0, out=u_B)
                uj_new = min(1.0, uj + alpha)
                leave_b = i_a
                hit_one = a_one
            else:
                daxpy(t_j, u_B, a=beta)
                np.clip(u_B, 0.0, 1.0, out=u_B)
                uj_new = max(0.0, uj - beta)
                leave_b = i_b
                hit_one = b_one

            if leave_b == -1:
                loc_j = int(ord_loc[r + j])
                if hit_one:
                    ones_loc.append(loc_j)
                u_work[loc_j] = 0.0
                n_nb -= 1
                continue

            leaving_loc = int(ord_loc[leave_b])
            if hit_one:
                ones_loc.append(leaving_loc)
            u_work[leaving_loc] = 0.0
            piv_val = float(t_j[leave_b])
            u_B[leave_b] = uj_new
            ord_loc[leave_b] = ord_loc[r + j]
            n_nb -= 1
            if n_nb == 0 or len(ones_loc) >= cap_ones:
                break

            abs_piv = abs(piv_val)
            max_tj = max(float(t_j.max()), -float(t_j.min()))
            scale_ref = max(max_tj, 1.0)
            need_ref = abs_piv < _PIVOT_REL_TOL * scale_ref
            if not need_ref:
                growth *= 1.0 + max_tj / abs_piv
                if growth > 1.0e6:
                    cur_max = float(np.abs(T[:, :n_nb]).max())
                    if cur_max > _TABLEAU_MAX_BOUND:
                        need_ref = True
                    else:
                        growth = max(1.0, cur_max)

            if need_ref:
                if n_refactors < max_refactors:
                    _refactor_window()
                    step_since_check = 0
                    continue
                if abs_piv < 1.0e-8 * scale_ref or growth > 1.0e8:
                    break

            inv_p = 1.0 / piv_val
            rv = row_buf[:n_nb]
            np.multiply(T[leave_b, :n_nb], inv_p, out=rv)
            col_buf[:] = t_j
            col_buf[leave_b] = 0.0
            dger(-1.0, col_buf, rv, a=T[:, :n_nb], overwrite_a=1)
            T[leave_b, :n_nb] = rv

    if r > 0:
        u_work[ord_loc[:r]] = np.clip(u_B, 0.0, 1.0)
    if n_nb > 0:
        u_work[ord_loc[r : r + n_nb]] = np.clip(u_N[:n_nb], 0.0, 1.0)
    surv = ord_loc[: r + n_nb]
    return ones_loc, surv


def _box_flight_1d(
    M_act: np.ndarray,
    idx_in: np.ndarray,
    u_in: np.ndarray,
    cap_ones: int,
    rng: np.random.Generator,
    tol: float,
    *,
    force_qr: bool = False,
    permute_cols: bool = False,
    refactor_mult: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chunked, largest-`u`-first `[0, 1]` Tillé Cube flight phase for 1D distributions.

    Locks up to `cap_ones` exact `1/k` slots (or all slots if zero fractional items
    survive) while preserving `M_act @ (ones + rem_u)` pathwise and `E[u'] == u_in`.
    """
    r_eff = int(M_act.shape[0])
    n = int(idx_in.size)
    if n == 0 or cap_ones <= 0:
        return np.empty(0, dtype=np.intp), idx_in.copy(), u_in.copy()

    u_work = np.clip(u_in.astype(np.float64, copy=True), 0.0, 1.0)
    ones_glob: list[int] = []
    is_one = u_work >= 1.0 - _ZERO_SNAP_EPS
    is_frac = (u_work > _ZERO_SNAP_EPS) & (~is_one)
    if bool(np.any(is_one)):
        o_pos = np.flatnonzero(is_one)
        if not bool(np.any(is_frac)):
            return (
                idx_in[o_pos].copy(),
                np.empty(0, dtype=np.intp),
                np.empty(0, dtype=np.float64),
            )
        take = min(int(o_pos.size), cap_ones)
        ones_glob.extend(idx_in[o_pos[:take]].tolist())
        u_work[o_pos[:take]] = 0.0
        if take < int(o_pos.size):
            keep = np.concatenate([o_pos[take:], np.flatnonzero(is_frac)])
            return np.asarray(ones_glob, dtype=np.intp), idx_in[keep], u_work[keep]

    act = np.flatnonzero(is_frac)
    if int(act.size) <= r_eff or len(ones_glob) >= cap_ones:
        return np.asarray(ones_glob, dtype=np.intp), idx_in[act], u_work[act]

    M_sub = M_act[:, idx_in]
    if force_qr or permute_cols:
        # Hardened retry path: seed basis with fresh column-pivoted QR and decorrelate column order.
        _, R_q, piv_q = sp_qr(M_sub[:, act], mode="economic", pivoting=True, check_finite=False)
        diag_q = np.abs(np.diag(R_q))
        if diag_q.size == 0 or float(diag_q[0]) <= tol:
            return np.asarray(ones_glob, dtype=np.intp), idx_in[act], u_work[act]
        r_q = int(np.sum(diag_q > max(tol, 1.0e-12 * float(diag_q[0]))))
        cur_B_loc = act[piv_q[:r_q]]
        rest = act[piv_q[r_q:]]
        if permute_cols and int(rest.size) > 1:
            n_r = int(rest.size)
            stride = max(1, (n_r * 5) // 8)
            while stride > 1 and math.gcd(stride, n_r) != 1:
                stride -= 1
            perm = (np.arange(n_r, dtype=np.intp) * stride + (n_r // 2)) % n_r
            rest = rest[perm]
    else:
        # Seed the basis with `r_eff` interior elements closest to 0.5, and process remaining
        # items largest-`u` first in L1-friendly chunks of size `max(24, 2 * r_eff)`.
        dist = np.minimum(u_work[act], 1.0 - u_work[act])
        b_ord = np.argsort(-dist)
        cur_B_loc = act[b_ord[:r_eff]]
        rest = act[b_ord[r_eff:]]
        rest = rest[np.argsort(-u_work[rest])]

    chunk_sz = max(24, 2 * r_eff)
    cursor = 0
    while cursor < int(rest.size) and len(ones_glob) < cap_ones:
        c_end = min(int(rest.size), cursor + chunk_sz)
        # Reverse chunk so popping from the tail (`j = n_nb - 1`) hits largest `u` first.
        chunk = rest[cursor:c_end][::-1]
        cursor = c_end
        win = np.concatenate([cur_B_loc, chunk])
        o_loc, surv = _box_flight_tableau_window_1d(
            M_sub,
            win,
            u_work,
            cap_ones - len(ones_glob),
            rng,
            tol,
            force_qr=force_qr,
            refactor_mult=refactor_mult,
        )
        if o_loc:
            ones_glob.extend(idx_in[np.asarray(o_loc, dtype=np.intp)].tolist())
        cur_B_loc = surv

    rem_all = np.concatenate([cur_B_loc, rest[cursor:]]) if cursor < int(rest.size) else cur_B_loc
    rem_u = u_work[rem_all]
    is_o_fin = rem_u >= 1.0 - _ZERO_SNAP_EPS
    is_f_fin = (rem_u > _ZERO_SNAP_EPS) & (~is_o_fin)
    if bool(np.any(is_o_fin)) and not bool(np.any(is_f_fin)):
        ones_glob.extend(idx_in[rem_all[is_o_fin]].tolist())
        return (
            np.asarray(ones_glob, dtype=np.intp),
            np.empty(0, dtype=np.intp),
            np.empty(0, dtype=np.float64),
        )
    nz = rem_u > _ZERO_SNAP_EPS
    return np.asarray(ones_glob, dtype=np.intp), idx_in[rem_all[nz]], rem_u[nz]


def _retry_rank_cap_flight_1d(
    M_act: np.ndarray,
    ones_idx: np.ndarray,
    f_idx: np.ndarray,
    f_u: np.ndarray,
    k_scale: int,
    k_tgt: int,
    rng: np.random.Generator,
    tol: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Single hardened `[0, 1]` flight retry on early `max_refactors` exit (Lean Theorem #113).

    Continues strictly from the exact current martingale state `(ones_idx, f_idx, f_u)` with
    a fresh column-pivoted QR basis, deterministic column permutation, and doubled
    `max_refactors` budget so martingale unbiasedness `E[p_tilde] == p` stays exact while
    preserving the sharp `<= 1 / (k_tgt - r_eff + 1)` cap on ill-conditioned moment banks.
    """
    n_ones = int(ones_idx.size)
    if n_ones >= k_scale or int(f_idx.size) == 0:
        return ones_idx, f_idx, f_u, True
    ones_2, f_idx_2, f_u_2 = _box_flight_1d(
        M_act,
        f_idx,
        f_u,
        k_scale - n_ones,
        rng,
        tol,
        force_qr=True,
        permute_cols=True,
        refactor_mult=2,
    )
    if int(ones_2.size) > 0:
        ones_new = np.concatenate([ones_idx, ones_2]) if n_ones > 0 else ones_2
    else:
        ones_new = ones_idx
    n_ones_new = int(ones_new.size)
    n_f_new = int(f_idx_2.size)
    f_sum_new = float(np.sum(f_u_2)) if n_f_new > 0 else 0.0
    resolved = (
        (n_ones_new >= k_scale)
        or (n_f_new == 0)
        or (f_sum_new <= _ZERO_SNAP_EPS)
        or ((n_ones_new + n_f_new) <= k_tgt)
    )
    return ones_new, f_idx_2, f_u_2, resolved


def _compress_box_split_1d(
    M_act: np.ndarray,
    idx_in: np.ndarray,
    p_in: np.ndarray,
    k_tgt: int,
    rng: np.random.Generator,
    tol: float,
    *,
    rank_cap_mode: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact 3-step Integer-Split + Box-Constrained Tillé Cube compression.

    When `rank_cap_mode=True` (Deep Report #6 §14.2 / Lean Theorem #113), scales by
    `K_0 = k_tgt - r_eff + 1` so total positive slots `<= k_tgt`, every slot weight
    strictly satisfies `w_s <= 1 / (k_tgt - r_eff + 1)`, and `ESS_slot >= k_tgt - r_eff + 1`.
    """
    r_eff = int(M_act.shape[0])
    if r_eff >= k_tgt or k_tgt <= 1:
        return _compress_core_1d(M_act, idx_in, p_in, k_tgt, rng, tol)

    k_scale = (k_tgt - r_eff + 1) if rank_cap_mode else k_tgt
    inv_k = 1.0 / float(k_scale)
    u = float(k_scale) * p_in
    m_raw = np.floor(u).astype(np.int64)
    u_rem_raw = np.maximum(u - m_raw, 0.0)
    m_tot_raw = int(np.sum(m_raw))
    rem_nz = u_rem_raw > _ZERO_SNAP_EPS
    n_rem_nz = int(np.sum(rem_nz))

    if rank_cap_mode and m_tot_raw >= k_scale:
        m_use = m_raw if m_tot_raw == k_scale else _cap_integer_splits_1d(u, k_scale)
        ones_idx = np.repeat(idx_in, m_use)
        return ones_idx, np.full(int(ones_idx.size), inv_k, dtype=np.float64)

    # Exact-fit shortcut (e.g. exact integer multiples of 1/k_scale or sparse heavy-world split).
    if m_tot_raw + n_rem_nz <= k_tgt:
        ones_idx = np.repeat(idx_in, m_raw) if m_tot_raw > 0 else np.empty(0, dtype=np.intp)
        if n_rem_nz == 0:
            return ones_idx, np.full(m_tot_raw, inv_k, dtype=np.float64)
        out_idx = np.concatenate([ones_idx, idx_in[rem_nz]])
        out_w = np.concatenate(
            [np.full(m_tot_raw, inv_k, dtype=np.float64), u_rem_raw[rem_nz] * inv_k]
        )
        return out_idx, out_w

    # Quiet-turn (`r_eff == 1`) exact equal-weight `1/k` pivotal sampling (`ESS == k_tgt`).
    if r_eff == 1:
        ones_0 = np.repeat(idx_in, m_raw) if m_tot_raw > 0 else np.empty(0, dtype=np.intp)
        ones_1 = _pivotal_sample_1d(idx_in[rem_nz], u_rem_raw[rem_nz], k_tgt - m_tot_raw, rng)
        out_idx = np.concatenate([ones_0, ones_1]) if m_tot_raw > 0 else ones_1
        return out_idx, np.full(int(out_idx.size), inv_k, dtype=np.float64)

    cap = k_scale if rank_cap_mode else (k_tgt - r_eff)
    if (not rank_cap_mode) and m_tot_raw >= cap:
        # Case B: deterministic integer splits already fill `cap = k_tgt - r_eff` slots.
        m_cap = _cap_integer_splits_1d(u, cap)
        m_used = int(np.sum(m_cap))
        ones_idx = np.repeat(idx_in, m_cap) if m_used > 0 else np.empty(0, dtype=np.intp)
        u_rem = np.maximum(u - m_cap, 0.0)
        nz = u_rem > _ZERO_SNAP_EPS
        f_idx = idx_in[nz]
        f_u = u_rem[nz]
    else:
        # Case A (and always for `rank_cap_mode`): lock `m_raw` copies, then run `[0, 1]` flight.
        ones_0 = np.repeat(idx_in, m_raw) if m_tot_raw > 0 else np.empty(0, dtype=np.intp)
        ones_1, f_idx, f_u = _box_flight_1d(
            M_act, idx_in[rem_nz], u_rem_raw[rem_nz], cap - m_tot_raw, rng, tol
        )
        ones_idx = np.concatenate([ones_0, ones_1]) if int(ones_1.size) > 0 else ones_0

    n_ones = int(ones_idx.size)
    n_f = int(f_idx.size)
    if rank_cap_mode and n_ones >= k_scale:
        return ones_idx[:k_scale], np.full(k_scale, inv_k, dtype=np.float64)
    if n_f == 0:
        return ones_idx, np.full(n_ones, inv_k, dtype=np.float64)
    if n_ones + n_f <= k_tgt:
        out_idx = np.concatenate([ones_idx, f_idx]) if n_ones > 0 else f_idx
        out_w = (
            np.concatenate([np.full(n_ones, inv_k, dtype=np.float64), f_u * inv_k])
            if n_ones > 0
            else f_u * inv_k
        )
        return out_idx, out_w

    if rank_cap_mode and n_ones < k_scale and n_f > 0 and (n_ones + n_f) > k_tgt:
        ones_idx, f_idx, f_u, resolved = _retry_rank_cap_flight_1d(
            M_act, ones_idx, f_idx, f_u, k_scale, k_tgt, rng, tol
        )
        n_ones = int(ones_idx.size)
        n_f = int(f_idx.size)
        if resolved:
            if n_ones >= k_scale:
                return ones_idx[:k_scale], np.full(k_scale, inv_k, dtype=np.float64)
            if n_f == 0 or float(np.sum(f_u)) <= _ZERO_SNAP_EPS:
                return ones_idx, np.full(n_ones, inv_k, dtype=np.float64)
            out_idx = np.concatenate([ones_idx, f_idx]) if n_ones > 0 else f_idx
            out_w = (
                np.concatenate([np.full(n_ones, inv_k, dtype=np.float64), f_u * inv_k])
                if n_ones > 0
                else f_u * inv_k
            )
            return out_idx, out_w

    # Step 3: compress remaining fractional mass into exact `k_left >= r_eff` core slots
    # (defensive fallback only in `rank_cap_mode` if both flight passes exited early).
    k_left = max(r_eff, k_tgt - n_ones)
    f_sum = float(np.sum(f_u))
    if f_sum <= _ZERO_SNAP_EPS:
        return ones_idx, np.full(n_ones, inv_k, dtype=np.float64)
    c_idx, c_p_norm = _compress_core_1d(M_act, f_idx, f_u / f_sum, k_left, rng, tol)
    c_w = c_p_norm * (f_sum * inv_k)
    if n_ones == 0:
        return c_idx, c_w
    return (
        np.concatenate([ones_idx, c_idx]),
        np.concatenate([np.full(n_ones, inv_k, dtype=np.float64), c_w]),
    )


def _stratify_row_from_desc(
    desc: np.ndarray,
    pos_row: np.ndarray,
    rare_row: np.ndarray,
    prefix_k: int,
) -> np.ndarray:
    """Build a 1D stratified-prefix slot permutation from stable descending-weight indices."""
    k_len = int(desc.size)
    pos_sorted = pos_row[desc]
    rare_sorted = pos_sorted & rare_row[desc]
    ord_sorted = pos_sorted & (~rare_row[desc])

    rare_desc = desc[rare_sorted]
    ord_desc = desc[ord_sorted]
    r_cnt = int(rare_desc.size)
    o_cnt = int(ord_desc.size)
    if r_cnt == 0 or o_cnt == 0:
        return desc

    n_pos = r_cnt + o_cnt
    p_eff = min(prefix_k, n_pos)
    r_pref = min(r_cnt, p_eff, max(1, p_eff - o_cnt, round((p_eff * r_cnt) / float(n_pos))))
    o_pref = p_eff - r_pref

    is_rare_slot = np.zeros(n_pos, dtype=bool)
    rare_pos_pref = (np.arange(r_pref, dtype=np.intp) * p_eff) // r_pref
    is_rare_slot[rare_pos_pref] = True

    r_tail = r_cnt - r_pref
    n_tail = n_pos - p_eff
    if r_tail > 0 and n_tail > 0:
        o_tail = o_cnt - o_pref
        if o_tail == 0:
            rare_pos_tail = np.arange(p_eff, n_pos, dtype=np.intp)
        elif o_pref == 0:
            rare_pos_tail = p_eff + (
                (np.arange(1, r_tail + 1, dtype=np.intp) * n_tail) // (r_tail + 1)
            )
        else:
            rare_pos_tail = p_eff + ((np.arange(r_tail, dtype=np.intp) * n_tail) // r_tail)
        is_rare_slot[rare_pos_tail] = True

    perm = np.empty(k_len, dtype=np.intp)
    pos_view = perm[:n_pos]
    pos_view[is_rare_slot] = rare_desc
    pos_view[~is_rare_slot] = ord_desc
    if n_pos < k_len:
        perm[n_pos:] = desc[~pos_sorted]
    return perm


def order_slots_stratified_prefix_np(
    weights: np.ndarray,
    rare_mask: np.ndarray | None,
    *,
    prefix_k: int = 16,
) -> np.ndarray:
    """Return a lossless slot permutation preventing descending-sort prefix starvation (Lean #169).

    Supports both 1D `[K]` and 2D `[G, K]` weight arrays. When `rare_mask` is `None`, or a row has
    zero positive-weight rare slots or zero positive-weight ordinary slots, returns the exact
    stable descending weight order `np.argsort(-weights, axis=-1, kind="mergesort")`.

    When a row has `R >= 1` positive-weight rare slots and `O >= 1` positive-weight ordinary slots
    (`N = R + O` positive slots, `p_eff = min(prefix_k, N)`):
      - Places the heaviest positive-weight rare slot at index `0` so EVERY nonempty prefix
        `1 <= k <= K` satisfies Lean Theorem #169 (`>= 1` rare world and rare mass `>= w_rare_max`).
      - Allocates proportional stratified quota
        `r_pref = min(R, p_eff, max(1, p_eff - O, round(p_eff * R / N)))`
        within `0..p_eff-1` via exact low-discrepancy Bresenham placement `(j * p_eff) // r_pref`,
        and smoothly interleaves the remaining `R - r_pref` rare slots across `p_eff..N-1`.
      - Preserves exact stable descending weight order within the rare subset and within the
        ordinary subset, with any zero/non-positive padded slots kept in stable order at `N..K-1`.
    """
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim not in (1, 2):
        raise ValueError(f"weights must be 1D [K] or 2D [G, K], got shape {w.shape}")
    p_k = int(prefix_k)
    if p_k < 1:
        raise ValueError(f"prefix_k must be >= 1, got {prefix_k}")

    rm: np.ndarray | None = None
    if rare_mask is not None:
        rm = np.asarray(rare_mask, dtype=bool)
        if rm.shape != w.shape:
            raise ValueError(f"rare_mask must have shape {w.shape}, got {rm.shape}")

    if w.size == 0:
        return np.empty(w.shape, dtype=np.intp)

    desc = np.argsort(-w, axis=-1, kind="mergesort")
    if rm is None:
        return desc

    w_fin = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
    row_sum = np.sum(w_fin, axis=-1, keepdims=True)
    pos = w_fin > (_CONST_FEATURE_EPS * row_sum)
    if w.ndim == 1:
        return _stratify_row_from_desc(desc, pos, rm, p_k)

    rare_pos = pos & rm
    ord_pos = pos & (~rm)
    need_strat = np.any(rare_pos, axis=1) & np.any(ord_pos, axis=1)
    if not bool(np.any(need_strat)):
        return desc

    for g in np.flatnonzero(need_strat).tolist():
        desc[g] = _stratify_row_from_desc(desc[g], pos[g], rm[g], p_k)
    return desc


def _apply_stratified_slot_order_1d(
    idx: np.ndarray,
    w: np.ndarray,
    rare_mask: np.ndarray | None,
    prefix_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    if rare_mask is None or int(w.size) == 0 or int(rare_mask.size) == 0:
        return idx, w
    safe_idx = np.maximum(idx, 0)
    slot_rare = (idx >= 0) & rare_mask[safe_idx]
    perm = order_slots_stratified_prefix_np(w, slot_rare, prefix_k=prefix_k)
    return (
        np.ascontiguousarray(idx[perm], dtype=np.int32),
        np.ascontiguousarray(w[perm], dtype=np.float64),
    )


def _apply_stratified_slot_order_batch(
    idx: np.ndarray,
    w: np.ndarray,
    rare_mask: np.ndarray | None,
    prefix_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    if (
        rare_mask is None
        or int(w.shape[0]) == 0
        or int(w.shape[1]) == 0
        or int(rare_mask.shape[1]) == 0
    ):
        return idx, w
    g_ar = np.arange(int(idx.shape[0]), dtype=np.intp)[:, None]
    safe_idx = np.maximum(idx, 0)
    slot_rare = (idx >= 0) & rare_mask[g_ar, safe_idx]
    perm = order_slots_stratified_prefix_np(w, slot_rare, prefix_k=prefix_k)
    return (
        np.ascontiguousarray(idx[g_ar, perm], dtype=np.int32),
        np.ascontiguousarray(w[g_ar, perm], dtype=np.float64),
    )


def _pad_and_sort_output(
    surv_idx: np.ndarray,
    surv_w: np.ndarray,
    k_total: int,
    k_target: int,
    valid_pool: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize weights, sort descending, and pad with valid zero-weight indices to `k_target`."""
    w = np.maximum(np.asarray(surv_w, dtype=np.float64), 0.0)
    idx = np.asarray(surv_idx, dtype=np.int32)
    nz = w > _ZERO_SNAP_EPS
    if bool(np.any(nz)):
        w = w[nz]
        idx = idx[nz]
    w_sum = float(np.sum(w))
    if w_sum > 0.0:
        w = w / w_sum

    order = np.argsort(-w, kind="stable")
    idx = idx[order]
    w = w[order]
    n_s = int(idx.size)
    out_len = max(int(k_target), n_s)
    if n_s == out_len:
        return np.ascontiguousarray(idx, dtype=np.int32), np.ascontiguousarray(w, dtype=np.float64)

    out_idx = np.empty(out_len, dtype=np.int32)
    out_w = np.zeros(out_len, dtype=np.float64)
    out_idx[:n_s] = idx
    out_w[:n_s] = w
    need = out_len - n_s
    fill_fallback = int(idx[0]) if n_s > 0 else 0
    if valid_pool is not None and int(valid_pool.size) > 0:
        pool = np.asarray(valid_pool, dtype=np.int32)
        unused = pool[~np.isin(pool, idx)]
        n_u = min(need, int(unused.size))
        if n_u > 0:
            out_idx[n_s : n_s + n_u] = unused[:n_u]
        if n_u < need:
            out_idx[n_s + n_u :] = int(pool[0])
    else:
        used_mask = np.zeros(max(1, k_total), dtype=bool)
        if n_s > 0:
            used_mask[idx] = True
        unused_all = np.flatnonzero(~used_mask).astype(np.int32)
        n_u = min(need, int(unused_all.size))
        if n_u > 0:
            out_idx[n_s : n_s + n_u] = unused_all[:n_u]
        if n_u < need:
            out_idx[n_s + n_u :] = fill_fallback
    return out_idx, out_w


def randomized_moment_compress_1d(
    p: np.ndarray,
    phi: np.ndarray,
    k_target: int,
    rng: np.random.Generator | int | None,
    *,
    retain_top_m: int = 0,
    tol: float = 1.0e-12,
    box_split: bool = True,
    rank_cap_mode: bool = False,
    rare_mask: np.ndarray | None = None,
    prefix_k: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Compress a 1D discrete distribution `(p, phi)` to `<= max(k_target, rank)` support.

    Exact pathwise moment preservation (`weights @ phi[idx] == p @ phi`) and exact
    martingale unbiasedness (`E[p_tilde] == p`). When `box_split=True` (default), uses
    exact integer copy splitting (`floor(k * p_i)` independent `1/k` slots) plus a
    box-constrained `[0, 1/k]` Tillé Cube flight phase locking up to `k - rank` equal-weight
    slots before simplex core compression, maximizing stochastic-rollout ESS while keeping
    exact `< 1e-12` moment preservation. When `rank_cap_mode=True` (with `box_split=True`),
    uses Deep Report #6 §14.2 / Lean Theorem #113 `K_0 = k_target - r_eff + 1` scaling so
    every slot strictly obeys `w_s <= 1 / (k_target - r_eff + 1)` and `ESS_slot >= K_0`
    (splitting heavy worlds even when `|supp(p)| <= k_target`). Pass `box_split=False` for
    legacy unbounded-cone Hayakawa tree recombination.

    Args:
        p: `[K]` non-negative weights summing to a positive value (normalized to 1.0).
        phi: `[K, D]` finite float64 feature matrix (`D == 0` allowed).
        k_target: Desired output support size (`>= 1`). When `D <= k_target - 1`, output
            arrays have exact shape `(k_target,)` (zero-padded if `|supp| < k_target`).
        rng: NumPy `Generator`, integer seed, or `None`.
        retain_top_m: Optional count of highest-weight worlds to freeze while unfrozen
            columns retain linear dependence (`|active_unfrozen| > rank`). Unfreezes
            automatically if needed so final support reaches `<= max(k_target, rank)`.
        tol: Pivot and support tolerance (default `1e-12`).
        box_split: If `True` (default), use integer copy splitting + `[0, 1/k]` Tillé Cube
            box flight phase; if `False`, use legacy unbounded simplex-cone pivots.
        rank_cap_mode: If `True` (with `box_split=True`), enforce sharp Theorem #113
            `K_0 = k_target - r_eff + 1` box scaling and heavy-world splitting.
        rare_mask: Optional `[K]` boolean mask of rare danger worlds (e.g. `any_legal_ron | hv_ron`).
            When provided, applies Lean #169 lossless stratified-prefix slot ordering via
            `order_slots_stratified_prefix_np` so prefix evaluations never starve rare worlds.
        prefix_k: Prefix budget for stratified rare-world placement (default `16`).

    Returns:
        `(selected_indices, weights)` with dtypes `(int32, float64)` and equal length
        `k_target` (or `max(k_target, rank)` if `rank > k_target`).
    """
    p_arr = np.asarray(p, dtype=np.float64)
    phi_arr = np.asarray(phi, dtype=np.float64)
    if p_arr.ndim != 1:
        raise ValueError(f"p must be 1D [K], got shape {p_arr.shape}")
    if phi_arr.ndim != 2 or phi_arr.shape[0] != p_arr.shape[0]:
        raise ValueError(f"phi must have shape ({p_arr.shape[0]}, D), got {phi_arr.shape}")
    k_tgt = int(k_target)
    if k_tgt < 1:
        raise ValueError(f"k_target must be >= 1, got {k_target}")
    ret_m = int(retain_top_m)
    if ret_m < 0:
        raise ValueError(f"retain_top_m must be >= 0, got {retain_top_m}")
    tol_f = float(tol)
    if tol_f <= 0.0:
        raise ValueError(f"tol must be > 0, got {tol}")
    p_k = int(prefix_k)
    if p_k < 1:
        raise ValueError(f"prefix_k must be >= 1, got {prefix_k}")

    k_tot = int(p_arr.shape[0])
    if k_tot == 0:
        raise ValueError("p must be non-empty")
    rm: np.ndarray | None = None
    if rare_mask is not None:
        rm = np.asarray(rare_mask, dtype=bool)
        if rm.shape != (k_tot,):
            raise ValueError(f"rare_mask must have shape ({k_tot},), got {rm.shape}")
    if not bool(np.all(np.isfinite(p_arr))) or bool(np.any(p_arr < -tol_f)):
        raise ValueError("p must be finite and non-negative")
    if not bool(np.all(np.isfinite(phi_arr))):
        raise ValueError("phi must contain only finite values")

    p_clean = np.maximum(p_arr, 0.0)
    p_sum = float(np.sum(p_clean))
    if p_sum <= 0.0:
        raise ValueError("p must have strictly positive total mass")
    p_norm = p_clean / p_sum

    use_rank_cap = bool(box_split and rank_cap_mode)
    active = np.flatnonzero(p_norm > _ZERO_SNAP_EPS)
    n_act = int(active.size)
    if n_act <= k_tgt and (
        (not use_rank_cap) or float(np.max(p_norm[active])) <= 1.0 / float(k_tgt) + tol_f
    ):
        oi, ow = _pad_and_sort_output(active, p_norm[active], k_tot, k_tgt)
        return _apply_stratified_slot_order_1d(oi, ow, rm, p_k)

    gen = _coerce_rng(rng)
    p_act = p_norm[active]
    phi_norm = _normalize_features_1d(phi_arr[active])
    d_eff = int(phi_norm.shape[1])

    M_act = np.empty((d_eff + 1, n_act), dtype=np.float64)
    M_act[0, :] = 1.0
    if d_eff > 0:
        M_act[1:, :] = phi_norm.T
    if d_eff > 0 and (box_split or d_eff + 1 > k_tgt):
        M_act = _extract_independent_rows(M_act, tol_f)

    r_eff = int(M_act.shape[0])
    if n_act <= max(k_tgt, r_eff) and (
        (not use_rank_cap)
        or r_eff > k_tgt
        or float(np.max(p_act)) <= 1.0 / float(k_tgt - r_eff + 1) + tol_f
    ):
        oi, ow = _pad_and_sort_output(active, p_act, k_tot, k_tgt)
        return _apply_stratified_slot_order_1d(oi, ow, rm, p_k)

    if ret_m > 0:
        # Sort descending so the top `m_f` heaviest active worlds occupy `[0:m_f]`.
        desc_all = np.argsort(-p_act, kind="stable")
        m_f = min(ret_m, max(0, n_act - 1))
        frozen_loc = desc_all[:m_f]
        unfrozen_loc = desc_all[m_f:]

        if int(unfrozen_loc.size) > 0:
            # Phase 1: compress unfrozen worlds while keeping frozen worlds strictly untouched.
            M_unf = _extract_independent_rows(M_act[:, unfrozen_loc], tol_f)
            r_unf = int(M_unf.shape[0])
            k_unf_target = max(k_tgt - m_f, r_unf)
            p_unf = p_act[unfrozen_loc]
            p_unf_sum = float(np.sum(p_unf))
            if int(unfrozen_loc.size) > k_unf_target and p_unf_sum > 0.0:
                if box_split:
                    u_rel, u_p_norm = _compress_box_split_1d(
                        M_unf,
                        np.arange(int(unfrozen_loc.size), dtype=np.intp),
                        p_unf / p_unf_sum,
                        k_unf_target,
                        gen,
                        tol_f,
                        rank_cap_mode=use_rank_cap,
                    )
                else:
                    u_rel, u_p_norm = _compress_core_1d(
                        M_unf,
                        np.arange(int(unfrozen_loc.size), dtype=np.intp),
                        p_unf / p_unf_sum,
                        k_unf_target,
                        gen,
                        tol_f,
                    )
                surv_unf_loc = unfrozen_loc[u_rel]
                u_p_sum = float(np.sum(u_p_norm))
                surv_unf_p = (
                    u_p_norm * (p_unf_sum / u_p_sum) if u_p_sum > 0.0 else u_p_norm * p_unf_sum
                )
            else:
                surv_unf_loc = unfrozen_loc
                surv_unf_p = p_unf
        else:
            surv_unf_loc = np.empty((0,), dtype=np.intp)
            surv_unf_p = np.empty((0,), dtype=np.float64)

        comb_loc = np.concatenate([frozen_loc, surv_unf_loc])
        comb_p = np.concatenate([p_act[frozen_loc], surv_unf_p])
        if int(comb_loc.size) <= max(k_tgt, r_eff) and (
            (not use_rank_cap)
            or r_eff > k_tgt
            or float(np.max(comb_p)) <= 1.0 / float(k_tgt - r_eff + 1) + tol_f
        ):
            oi, ow = _pad_and_sort_output(active[comb_loc], comb_p, k_tot, k_tgt)
            return _apply_stratified_slot_order_1d(oi, ow, rm, p_k)

        # Phase 2: unfreeze so support strictly reaches `<= max(k_target, rank)`.
        if box_split:
            s_loc, s_p = _compress_box_split_1d(
                M_act, comb_loc, comb_p, k_tgt, gen, tol_f, rank_cap_mode=use_rank_cap
            )
        else:
            s_loc, s_p = _compress_core_1d(M_act, comb_loc, comb_p, k_tgt, gen, tol_f)
        oi, ow = _pad_and_sort_output(active[s_loc], s_p, k_tot, k_tgt)
        return _apply_stratified_slot_order_1d(oi, ow, rm, p_k)

    if box_split:
        s_loc, s_p = _compress_box_split_1d(
            M_act,
            np.arange(n_act, dtype=np.intp),
            p_act,
            k_tgt,
            gen,
            tol_f,
            rank_cap_mode=use_rank_cap,
        )
        oi, ow = _pad_and_sort_output(active[s_loc], s_p, k_tot, k_tgt)
        return _apply_stratified_slot_order_1d(oi, ow, rm, p_k)

    s_loc, s_p = _compress_core_1d(
        M_act,
        np.arange(n_act, dtype=np.intp),
        p_act,
        k_tgt,
        gen,
        tol_f,
    )
    oi, ow = _pad_and_sort_output(active[s_loc], s_p, k_tot, k_tgt)
    return _apply_stratified_slot_order_1d(oi, ow, rm, p_k)


def _batch_reduce_groups_np(
    M_g: np.ndarray,
    P_g: np.ndarray,
    out_k: int,
    rng: np.random.Generator,
    tol: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized simplex-pivot reduction over `[B, n_g, r]`.

    Returns `(idx_out [B, out_k], w_out [B, out_k], ok_mask [B])`. Roots with
    `ok_mask[b] == False` hit singular/ill-conditioned systems and receive their
    exact pre-pivot martingale state so the caller can hand off to 1D pivoted QR
    with zero selection bias.
    """
    b_sz, n_g, r = int(M_g.shape[0]), int(M_g.shape[1]), int(M_g.shape[2])
    g_ar = np.arange(b_sz, dtype=np.intp)[:, None]

    desc = np.argsort(-P_g, axis=1)
    pg = P_g[g_ar, desc]
    Mg = M_g[g_ar, desc]

    M_B = np.swapaxes(Mg[:, :r, :], 1, 2)
    M_N = np.swapaxes(Mg[:, r:, :], 1, 2)
    n_nb = n_g - r

    ok = np.ones(b_sz, dtype=bool)
    T_grn = np.zeros((b_sz, r, n_nb), dtype=np.float64)
    try:
        T_grn = np.linalg.solve(M_B, M_N)
    except np.linalg.LinAlgError:
        _, R_all = np.linalg.qr(M_B)
        diag = np.abs(np.diagonal(R_all, axis1=-2, axis2=-1))
        d_max = np.max(diag, axis=1)
        d_min = np.min(diag, axis=1)
        ok = (d_max > tol) & (d_min > 1.0e-6 * d_max)
        if bool(np.any(ok)):
            good_idx = np.flatnonzero(ok)
            try:
                T_grn[good_idx] = np.linalg.solve(M_B[good_idx], M_N[good_idx])
            except np.linalg.LinAlgError:
                ok[:] = False

    if bool(np.any(ok)):
        t_ok = T_grn[ok]
        finite_ok = np.all(np.isfinite(t_ok), axis=(1, 2))
        bound_ok = np.max(np.abs(t_ok), axis=(1, 2)) < 1.0e4
        sum_ok = np.max(np.abs(np.sum(t_ok, axis=1) - 1.0), axis=1) < 1.0e-7
        ok[np.flatnonzero(ok)] = finite_ok & bound_ok & sum_ok

    # Deterministic column-pivoted QR basis repair (BEFORE any random draw, zero bias!)
    # rescues genuinely full-rank sparse-binary roots (e.g. rare Mahjong Ron indicators)
    # whose top-r weight columns happened to be singular.
    if not bool(np.all(ok)) and n_nb > 0:
        for bi in np.flatnonzero(~ok).tolist():
            _, R_loc, piv_loc = sp_qr(
                np.ascontiguousarray(Mg[bi].T), mode="economic", pivoting=True, check_finite=False
            )
            diag_l = np.abs(np.diag(R_loc))
            if (
                diag_l.size < r
                or float(diag_l[0]) <= tol
                or float(diag_l[r - 1]) <= max(tol, 1.0e-10 * float(diag_l[0]))
            ):
                continue
            try:
                T_loc = np.linalg.solve(
                    np.ascontiguousarray(R_loc[:r, :r]), np.ascontiguousarray(R_loc[:r, r:])
                )
            except np.linalg.LinAlgError:
                continue
            if not (
                bool(np.all(np.isfinite(T_loc)))
                and float(np.max(np.abs(T_loc))) < 1.0e4
                and float(np.max(np.abs(np.sum(T_loc, axis=0) - 1.0))) < 1.0e-7
            ):
                continue
            # Sort non-basic columns descending by weight so zero/light groups leave first.
            nb_piv = piv_loc[r:]
            nb_ord = np.argsort(-pg[bi, nb_piv])
            nb_sorted = nb_piv[nb_ord]
            new_perm = np.concatenate([piv_loc[:r], nb_sorted])
            desc[bi] = desc[bi, new_perm]
            pg[bi] = pg[bi, new_perm]
            T_grn[bi] = T_loc[:, nb_ord]
            ok[bi] = True

    if not bool(np.any(ok)):
        return desc[:, :out_k], np.zeros((b_sz, out_k), dtype=np.float64), ok

    # Operate strictly on the well-conditioned sub-batch.
    live_g = np.flatnonzero(ok)
    b_l = int(live_g.size)
    T = np.ascontiguousarray(np.transpose(T_grn[live_g], (2, 0, 1)))
    p_B = pg[live_g, :r].copy()
    p_N = pg[live_g, r:].copy()
    idx_B = desc[live_g, :r].copy()
    idx_N = desc[live_g, r:].copy()
    n_elim = n_g - out_k
    u_all = rng.random((n_elim, b_l))

    neg_tol = -tol
    l_flat = np.arange(b_l, dtype=np.intp)
    rat = np.empty((b_l, r), dtype=np.float64)
    col_f = np.empty((b_l, r), dtype=np.float64)
    row_f = np.empty((n_nb, b_l), dtype=np.float64)
    buf = np.empty((n_nb, b_l, r), dtype=np.float64)
    live_ok = np.ones(b_l, dtype=bool)
    # Snapshot martingale state for any root peeled mid-flight due to a tiny pivot.
    peel_idx: dict[int, np.ndarray] = {}
    peel_p: dict[int, np.ndarray] = {}

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for step in range(n_elim):
            j = n_nb - 1 - step
            p_j = p_N[:, j]
            if bool(np.all((~live_ok) | (p_j <= _ZERO_SNAP_EPS))):
                continue
            t_j = T[j]
            np.divide(t_j, p_B, out=rat)
            i_a = rat.argmax(axis=1)
            inv_a = rat[l_flat, i_a]
            i_b_c = rat.argmin(axis=1)
            inv_b = -rat[l_flat, i_b_c]

            tj_a = t_j[l_flat, i_a]
            tj_b = t_j[l_flat, i_b_c]
            fast_ok = (
                np.isfinite(inv_a)
                & (inv_a > 0.0)
                & (tj_a > tol)
                & ((inv_b <= 0.0) | (np.isfinite(inv_b) & (tj_b < neg_tol)))
            )
            alpha = p_B[l_flat, i_a] / tj_a
            beta_b = np.where(inv_b > 0.0, p_B[l_flat, i_b_c] / (-tj_b), np.inf)
            if not bool(np.all(fast_ok | (~live_ok))):
                fix_idx = np.flatnonzero(live_ok & (~fast_ok))
                p_f = np.maximum(p_B[fix_idx], 0.0)
                t_f = t_j[fix_idx]
                r_f = p_f / t_f
                ra_f = np.where(t_f > tol, r_f, np.inf)
                ia_f = ra_f.argmin(axis=1)
                ar_f = np.arange(int(fix_idx.size), dtype=np.intp)
                i_a[fix_idx] = ia_f
                alpha[fix_idx] = ra_f[ar_f, ia_f]
                rb_f = np.where(t_f < neg_tol, -r_f, np.inf)
                ib_f = rb_f.argmin(axis=1)
                i_b_c[fix_idx] = ib_f
                beta_b[fix_idx] = rb_f[ar_f, ib_f]

            b_wins = beta_b < p_j
            beta = np.where(b_wins, beta_b, p_j)
            i_b = np.where(b_wins, i_b_c, -1)

            # Check tableau sum invariant before stepping.
            drift_bad = live_ok & (
                (~np.isfinite(alpha))
                | (~np.isfinite(beta))
                | (~np.all(np.isfinite(t_j), axis=1))
                | (np.abs(t_j.sum(axis=1) - 1.0) > _SUM_DRIFT_TOL)
            )
            if bool(np.any(drift_bad)):
                for li in np.flatnonzero(drift_bad).tolist():
                    live_ok[li] = False
                    peel_idx[li] = np.concatenate([idx_B[li], idx_N[li, : j + 1]])
                    peel_p[li] = np.concatenate(
                        [np.maximum(p_B[li], 0.0), np.maximum(p_N[li, : j + 1], 0.0)]
                    )
                if not bool(np.any(live_ok)):
                    break

            go_plus = u_all[step] * (alpha + beta) < beta
            step_v = np.where(live_ok, np.where(go_plus, -alpha, beta), 0.0)
            p_B[live_ok] += step_v[live_ok, None] * t_j[live_ok]
            p_B[live_ok] = np.maximum(p_B[live_ok], 0.0)
            p_j_new = np.where(go_plus, p_j + alpha, p_j - beta)
            leave_b = np.where(live_ok, np.where(go_plus, i_a, i_b), -1)

            piv_m = leave_b >= 0
            if bool(np.any(piv_m)):
                pg_i = l_flat[piv_m]
                lb = leave_b[piv_m]
                p_B[pg_i, lb] = p_j_new[pg_i]
                idx_B[pg_i, lb] = idx_N[pg_i, j]
                if j > 0:
                    tj_p = t_j[pg_i]
                    ar_p = np.arange(int(pg_i.size), dtype=np.intp)
                    piv_v = tj_p[ar_p, lb]
                    abs_piv = np.abs(piv_v)
                    max_tj = np.maximum(1.0, np.maximum(tj_p.max(axis=1), -tj_p.min(axis=1)))
                    bad_piv = abs_piv < _PIVOT_REL_TOL * max_tj
                    if bool(np.any(bad_piv)):
                        for bi in np.flatnonzero(bad_piv).tolist():
                            li = int(pg_i[bi])
                            live_ok[li] = False
                            peel_idx[li] = np.concatenate([idx_B[li], idx_N[li, :j]])
                            peel_p[li] = np.concatenate(
                                [np.maximum(p_B[li], 0.0), np.maximum(p_N[li, :j], 0.0)]
                            )
                        good_piv = ~bad_piv
                        if not bool(np.any(good_piv)):
                            continue
                        pg_i = pg_i[good_piv]
                        lb = lb[good_piv]
                        tj_p = tj_p[good_piv]
                        piv_v = piv_v[good_piv]
                        ar_p = np.arange(int(pg_i.size), dtype=np.intp)

                    inv_p = 1.0 / piv_v
                    row_p = T[:j, pg_i, lb] * inv_p[None, :]
                    if int(pg_i.size) * 2 >= b_l:
                        col_f.fill(0.0)
                        col_f[pg_i] = tj_p
                        col_f[pg_i, lb] = 0.0
                        row_f[:j].fill(0.0)
                        row_f[:j, pg_i] = row_p
                        np.multiply(row_f[:j, :, None], col_f[None, :, :], out=buf[:j])
                        T[:j] -= buf[:j]
                        T[:j, pg_i, lb] = row_p
                    else:
                        col_p = tj_p.copy()
                        col_p[ar_p, lb] = 0.0
                        T[:j, pg_i, :] -= row_p[:, :, None] * col_p[None, :, :]
                        T[:j, pg_i, lb] = row_p

    # Any root that peeled mid-flight is finished cleanly via exact 1D pivoted QR
    # starting from its exact martingale state `(peel_idx[li], peel_p[li])`.
    rem_nb = n_nb - n_elim
    out_idx_l = (
        idx_B if rem_nb == 0 else np.concatenate([idx_B, idx_N[:, :rem_nb]], axis=1)
    ).copy()
    out_w_l = (
        np.maximum(p_B, 0.0)
        if rem_nb == 0
        else np.concatenate([np.maximum(p_B, 0.0), np.maximum(p_N[:, :rem_nb], 0.0)], axis=1)
    ).copy()
    for li, p_idx_arr in peel_idx.items():
        g_orig = int(live_g[li])
        M_loc = M_g[g_orig, p_idx_arr, :].T
        s_rel, s_w = _reduce_tableau_1d(M_loc, peel_p[li], out_k, rng, tol)
        s_glob = p_idx_arr[s_rel]
        n_s = int(s_glob.size)
        if n_s <= out_k:
            out_idx_l[li, :n_s] = s_glob
            out_w_l[li, :n_s] = s_w
            if n_s < out_k:
                out_idx_l[li, n_s:] = int(s_glob[0])
                out_w_l[li, n_s:] = 0.0
            live_ok[li] = True

    ok_final = np.zeros(b_sz, dtype=bool)
    ok_final[live_g] = live_ok
    idx_res = np.zeros((b_sz, out_k), dtype=np.intp)
    w_res = np.zeros((b_sz, out_k), dtype=np.float64)
    idx_res[live_g] = out_idx_l
    w_res[live_g] = out_w_l
    return idx_res, w_res, ok_final


def _compress_batch_tree_on_M(
    M_in: np.ndarray,
    P_in: np.ndarray,
    target: int,
    rng: np.random.Generator,
    tol: float,
    *,
    allow_interleaved_zeros: bool = False,
    finish_via_1d_phi: np.ndarray | None = None,
    r_per_root: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run vectorized Hayakawa tree recombination on pre-normalized `M_in [B, K, r]`.

    When `r_per_root` is provided (`r_per_root[b] <= r == target`), roots with `r_b < r`
    are augmented with `r - r_b` orthogonal identity dummy basis groups during each
    reduction step so every root `b` reduces cleanly to `r_b` real slots (followed by
    `r - r_b` zero-weight slots) in one shared vectorized batch call.

    Returns `(idx [B, target], w [B, target], ok [B])`. Any root failing conditioning
    in Round 0 returns `ok[b] == False` BEFORE any random draw for that root; any root
    peeled in Round `>= 1` is finished from its exact martingale state via 1D pivoted QR.
    """
    b_sz, k_in, r = int(M_in.shape[0]), int(M_in.shape[1]), int(M_in.shape[2])
    tgt = max(int(target), r)
    use_pad = r_per_root is not None and bool(np.any(r_per_root < r))
    r_vec_all = (
        r_per_root.astype(np.intp, copy=False)
        if r_per_root is not None
        else np.full(b_sz, r, dtype=np.intp)
    )
    active_roots = np.arange(b_sz, dtype=np.intp)
    ar_idx = np.broadcast_to(np.arange(k_in, dtype=np.intp), (b_sz, k_in)).copy()
    ar_p = P_in.astype(np.float64, copy=True)
    ar_M = M_in.astype(np.float64, copy=True)

    out_idx = np.zeros((b_sz, tgt), dtype=np.int32)
    out_w = np.zeros((b_sz, tgt), dtype=np.float64)
    ok_all = np.zeros(b_sz, dtype=bool)
    round_num = 0

    def _augment_groups_for_pad(
        M_g: np.ndarray,
        P_g: np.ndarray,
        g_ids: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        b_a_loc, n_g_loc, _ = int(M_g.shape[0]), int(M_g.shape[1]), int(M_g.shape[2])
        rv = r_vec_all[g_ids]
        max_pad = r - int(np.min(rv))
        if max_pad <= 0:
            return M_g, P_g
        M_aug = np.zeros((b_a_loc, n_g_loc + max_pad, r), dtype=np.float64)
        P_aug = np.zeros((b_a_loc, n_g_loc + max_pad), dtype=np.float64)
        M_aug[:, :n_g_loc, :] = M_g
        P_aug[:, :n_g_loc] = P_g
        # Fill trailing slots with real group 0 (weight 0.0) as baseline, then overwrite
        # the first `r - rb` slots with orthogonal identity dummy basis columns (weight 10.0).
        M_aug[:, n_g_loc:, :] = M_g[:, :1, :]
        for li in range(b_a_loc):
            rb = int(rv[li])
            pad_b = r - rb
            for d in range(pad_b):
                M_aug[li, n_g_loc + d, :] = 0.0
                M_aug[li, n_g_loc + d, rb + d] = 1.0
                P_aug[li, n_g_loc + d] = 10.0
        return M_aug, P_aug

    def _finish_root_1d(g_orig: int, r_idx: np.ndarray, r_p: np.ndarray) -> None:
        nz = r_p > _ZERO_SNAP_EPS
        r_idx_nz = r_idx[nz]
        r_p_nz = r_p[nz]
        tgt_g = int(r_vec_all[g_orig]) if use_pad else tgt
        if int(r_idx_nz.size) <= tgt_g:
            oi, ow = _pad_and_sort_output(r_idx_nz, r_p_nz, k_in, tgt)
            assert int(oi.size) <= tgt
            out_idx[g_orig] = oi
            out_w[g_orig] = ow
            ok_all[g_orig] = True
            return
        if finish_via_1d_phi is not None:
            oi, ow = randomized_moment_compress_1d(
                r_p_nz,
                finish_via_1d_phi[g_orig, r_idx_nz],
                tgt_g,
                rng,
                retain_top_m=0,
                tol=tol,
                box_split=False,
            )
            assert int(oi.size) <= tgt
            out_idx[g_orig] = r_idx_nz[oi].astype(np.int32)
            out_w[g_orig] = ow
            ok_all[g_orig] = True
            return
        p_sum = float(np.sum(r_p_nz))
        rb = int(r_vec_all[g_orig])
        M_loc = np.ascontiguousarray(M_in[g_orig, r_idx_nz, :rb].T)
        s_rel, s_p = _compress_core_1d(
            M_loc,
            np.arange(int(r_idx_nz.size), dtype=np.intp),
            r_p_nz / max(p_sum, 1.0e-300),
            tgt_g,
            rng,
            tol,
        )
        oi, ow = _pad_and_sort_output(r_idx_nz[s_rel], s_p * p_sum, k_in, tgt)
        assert int(oi.size) <= tgt
        out_idx[g_orig] = oi
        out_w[g_orig] = ow
        ok_all[g_orig] = True

    def _peel_failed(ok_step: np.ndarray) -> bool:
        nonlocal active_roots, ar_idx, ar_p, ar_M
        if bool(np.all(ok_step)):
            return True
        for li in np.flatnonzero(~ok_step).tolist():
            if round_num > 0:
                _finish_root_1d(int(active_roots[li]), ar_idx[li], ar_p[li])
        active_roots = active_roots[ok_step]
        ar_idx = ar_idx[ok_step]
        ar_p = ar_p[ok_step]
        ar_M = ar_M[ok_step]
        return int(active_roots.size) > 0

    while int(active_roots.size) > 0 and int(ar_idx.shape[1]) > tgt:
        b_a = int(active_roots.size)
        n = int(ar_idx.shape[1])
        a_ar = np.arange(b_a, dtype=np.intp)[:, None]

        if n <= 2 * tgt + 1:
            if use_pad:
                M_aug, P_aug = _augment_groups_for_pad(ar_M, ar_p, active_roots)
                s_loc, s_p, ok_step = _batch_reduce_groups_np(M_aug, P_aug, tgt, rng, tol)
                if _peel_failed(ok_step):
                    s_loc = s_loc[ok_step]
                    s_p = s_p[ok_step]
                    a_ar = np.arange(int(active_roots.size), dtype=np.intp)[:, None]
                    is_real = s_loc < n
                    s_safe = np.minimum(s_loc, n - 1)
                    ar_idx = ar_idx[a_ar, s_safe]
                    ar_p = np.where(is_real, s_p, 0.0)
            else:
                s_loc, s_p, ok_step = _batch_reduce_groups_np(ar_M, ar_p, tgt, rng, tol)
                if _peel_failed(ok_step):
                    s_loc = s_loc[ok_step]
                    s_p = s_p[ok_step]
                    a_ar = np.arange(int(active_roots.size), dtype=np.intp)[:, None]
                    ar_idx = ar_idx[a_ar, s_loc]
                    ar_p = s_p
            break

        order = np.argsort(-ar_p, axis=1)
        ar_idx = ar_idx[a_ar, order]
        ar_p = ar_p[a_ar, order]
        ar_M = ar_M[a_ar, order]

        n_g = (
            min(max(2 * tgt, min(32, 4 * tgt)), n // 2)
            if allow_interleaved_zeros
            else min(2 * tgt, n // 2)
        )
        if allow_interleaved_zeros and bool(np.any(ar_p[:, -1] <= _ZERO_SNAP_EPS)):
            min_nz = int(np.min(np.sum(ar_p > _ZERO_SNAP_EPS, axis=1)))
            if min_nz <= tgt:
                # Already compact enough: run direct singleton reduction (skips zeros in O(1)).
                n_g = 0
            elif n_g > min_nz:
                n_g = min_nz
        if n_g <= tgt:
            if use_pad:
                M_aug, P_aug = _augment_groups_for_pad(ar_M, ar_p, active_roots)
                s_loc, s_p, ok_step = _batch_reduce_groups_np(M_aug, P_aug, tgt, rng, tol)
                if _peel_failed(ok_step):
                    s_loc = s_loc[ok_step]
                    s_p = s_p[ok_step]
                    a_ar = np.arange(int(active_roots.size), dtype=np.intp)[:, None]
                    is_real = s_loc < n
                    s_safe = np.minimum(s_loc, n - 1)
                    ar_idx = ar_idx[a_ar, s_safe]
                    ar_p = np.where(is_real, s_p, 0.0)
            else:
                s_loc, s_p, ok_step = _batch_reduce_groups_np(ar_M, ar_p, tgt, rng, tol)
                if _peel_failed(ok_step):
                    s_loc = s_loc[ok_step]
                    s_p = s_p[ok_step]
                    a_ar = np.arange(int(active_roots.size), dtype=np.intp)[:, None]
                    ar_idx = ar_idx[a_ar, s_loc]
                    ar_p = s_p
            break
        q, rem = divmod(n, n_g)
        use_interleave = allow_interleaved_zeros and bool(np.any(ar_p[:, -1] <= _ZERO_SNAP_EPS))
        if rem == 0:
            if use_interleave:
                p_2d = np.ascontiguousarray(ar_p.reshape(b_a, q, n_g).swapaxes(1, 2))
                idx_2d = np.ascontiguousarray(ar_idx.reshape(b_a, q, n_g).swapaxes(1, 2))
                M_2d = np.ascontiguousarray(ar_M.reshape(b_a, q, n_g, r).swapaxes(1, 2))
            else:
                p_2d = ar_p.reshape(b_a, n_g, q)
                idx_2d = ar_idx.reshape(b_a, n_g, q)
                M_2d = ar_M.reshape(b_a, n_g, q, r)
            P_g = np.sum(p_2d, axis=2)
            has_empty_g = np.any(P_g <= _ZERO_SNAP_EPS, axis=1)
            M_g = np.einsum("gnq,gnqr->gnr", p_2d, M_2d) / np.maximum(P_g[:, :, None], 1.0e-300)
            if use_pad:
                M_aug, P_aug = _augment_groups_for_pad(M_g, P_g, active_roots)
                sg, npg, ok_step = _batch_reduce_groups_np(M_aug, P_aug, tgt, rng, tol)
            else:
                sg, npg, ok_step = _batch_reduce_groups_np(M_g, P_g, tgt, rng, tol)
            ok_step = ok_step & (~has_empty_g)
            if not _peel_failed(ok_step):
                break
            p_2d = p_2d[ok_step]
            idx_2d = idx_2d[ok_step]
            M_2d = M_2d[ok_step]
            P_g = P_g[ok_step]
            sg = sg[ok_step]
            npg = npg[ok_step]
            b_a = int(active_roots.size)
            a_ar = np.arange(b_a, dtype=np.intp)[:, None]
            if use_pad:
                is_real = sg < n_g
                sg_safe = np.minimum(sg, n_g - 1)
                scale = np.where(is_real, npg / np.maximum(P_g[a_ar, sg_safe], 1.0e-300), 0.0)
                ar_idx = idx_2d[a_ar, sg_safe].reshape(b_a, tgt * q)
                ar_p = (p_2d[a_ar, sg_safe] * scale[:, :, None]).reshape(b_a, tgt * q)
                ar_M = M_2d[a_ar, sg_safe].reshape(b_a, tgt * q, r)
            else:
                scale = npg / np.maximum(P_g[a_ar, sg], 1.0e-300)
                ar_idx = idx_2d[a_ar, sg].reshape(b_a, tgt * q)
                ar_p = (p_2d[a_ar, sg] * scale[:, :, None]).reshape(b_a, tgt * q)
                ar_M = M_2d[a_ar, sg].reshape(b_a, tgt * q, r)
        elif tgt * (q + 1) < n:
            q1 = q + 1
            p_2d = np.zeros((b_a, n_g, q1), dtype=np.float64)
            idx_2d = np.zeros((b_a, n_g, q1), dtype=np.intp)
            M_2d = np.zeros((b_a, n_g, q1, r), dtype=np.float64)
            if use_interleave:
                # Deal sorted items round-robin across `n_g` groups so every group has positive mass.
                full_n = q * n_g
                p_2d[:, :, :q] = ar_p[:, :full_n].reshape(b_a, q, n_g).swapaxes(1, 2)
                idx_2d[:, :, :q] = ar_idx[:, :full_n].reshape(b_a, q, n_g).swapaxes(1, 2)
                M_2d[:, :, :q, :] = ar_M[:, :full_n, :].reshape(b_a, q, n_g, r).swapaxes(1, 2)
                p_2d[:, :rem, q] = ar_p[:, full_n:]
                idx_2d[:, :rem, q] = ar_idx[:, full_n:]
                M_2d[:, :rem, q, :] = ar_M[:, full_n:, :]
                idx_2d[:, rem:, q] = ar_idx[:, :1]
                M_2d[:, rem:, q, :] = ar_M[:, :1, :]
            else:
                split_pt = rem * q1
                p_2d[:, :rem, :] = ar_p[:, :split_pt].reshape(b_a, rem, q1)
                idx_2d[:, :rem, :] = ar_idx[:, :split_pt].reshape(b_a, rem, q1)
                M_2d[:, :rem, :, :] = ar_M[:, :split_pt, :].reshape(b_a, rem, q1, r)
                n_short = n_g - rem
                p_2d[:, rem:, :q] = ar_p[:, split_pt:].reshape(b_a, n_short, q)
                idx_2d[:, rem:, :q] = ar_idx[:, split_pt:].reshape(b_a, n_short, q)
                M_2d[:, rem:, :q, :] = ar_M[:, split_pt:, :].reshape(b_a, n_short, q, r)
                idx_2d[:, rem:, q] = ar_idx[:, :1]
                M_2d[:, rem:, q, :] = ar_M[:, :1, :]
            P_g = np.sum(p_2d, axis=2)
            has_empty_g = np.any(P_g <= _ZERO_SNAP_EPS, axis=1)
            M_g = np.einsum("gnq,gnqr->gnr", p_2d, M_2d) / np.maximum(P_g[:, :, None], 1.0e-300)
            if use_pad:
                M_aug, P_aug = _augment_groups_for_pad(M_g, P_g, active_roots)
                sg, npg, ok_step = _batch_reduce_groups_np(M_aug, P_aug, tgt, rng, tol)
            else:
                sg, npg, ok_step = _batch_reduce_groups_np(M_g, P_g, tgt, rng, tol)
            ok_step = ok_step & (~has_empty_g)
            if not _peel_failed(ok_step):
                break
            p_2d = p_2d[ok_step]
            idx_2d = idx_2d[ok_step]
            M_2d = M_2d[ok_step]
            P_g = P_g[ok_step]
            sg = sg[ok_step]
            npg = npg[ok_step]
            b_a = int(active_roots.size)
            a_ar = np.arange(b_a, dtype=np.intp)[:, None]
            if use_pad:
                is_real = sg < n_g
                sg_safe = np.minimum(sg, n_g - 1)
                scale = np.where(is_real, npg / np.maximum(P_g[a_ar, sg_safe], 1.0e-300), 0.0)
                ar_idx = idx_2d[a_ar, sg_safe].reshape(b_a, tgt * q1)
                ar_p = (p_2d[a_ar, sg_safe] * scale[:, :, None]).reshape(b_a, tgt * q1)
                ar_M = M_2d[a_ar, sg_safe].reshape(b_a, tgt * q1, r)
            else:
                scale = npg / np.maximum(P_g[a_ar, sg], 1.0e-300)
                ar_idx = idx_2d[a_ar, sg].reshape(b_a, tgt * q1)
                ar_p = (p_2d[a_ar, sg] * scale[:, :, None]).reshape(b_a, tgt * q1)
                ar_M = M_2d[a_ar, sg].reshape(b_a, tgt * q1, r)
        else:
            if use_pad:
                M_aug, P_aug = _augment_groups_for_pad(ar_M, ar_p, active_roots)
                s_loc, s_p, ok_step = _batch_reduce_groups_np(M_aug, P_aug, tgt, rng, tol)
                if _peel_failed(ok_step):
                    s_loc = s_loc[ok_step]
                    s_p = s_p[ok_step]
                    a_ar = np.arange(int(active_roots.size), dtype=np.intp)[:, None]
                    is_real = s_loc < n
                    s_safe = np.minimum(s_loc, n - 1)
                    ar_idx = ar_idx[a_ar, s_safe]
                    ar_p = np.where(is_real, s_p, 0.0)
            else:
                s_loc, s_p, ok_step = _batch_reduce_groups_np(ar_M, ar_p, tgt, rng, tol)
                if _peel_failed(ok_step):
                    s_loc = s_loc[ok_step]
                    s_p = s_p[ok_step]
                    a_ar = np.arange(int(active_roots.size), dtype=np.intp)[:, None]
                    ar_idx = ar_idx[a_ar, s_loc]
                    ar_p = s_p
            break
        round_num += 1

    if int(active_roots.size) > 0:
        w_fin = np.maximum(ar_p, 0.0)
        w_sums = np.sum(w_fin, axis=1, keepdims=True)
        w_fin = np.where(w_sums > 0.0, w_fin / np.maximum(w_sums, 1.0e-300), 0.0)
        ord_fin = np.argsort(-w_fin, axis=1)
        f_ar = np.arange(int(active_roots.size), dtype=np.intp)[:, None]
        out_idx[active_roots] = ar_idx[f_ar, ord_fin].astype(np.int32)
        out_w[active_roots] = w_fin[f_ar, ord_fin]
        ok_all[active_roots] = True

    return out_idx, out_w, ok_all


def _compress_batch_tree_fast(
    P: np.ndarray,
    Phi: np.ndarray,
    k_target: int,
    rng: np.random.Generator,
    tol: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run vectorized Hayakawa tree recombination on a batch of full-support roots.

    Returns `(idx [B, k_target], w [B, k_target], ok [B])`. Any root failing
    conditioning in Round 0 returns `ok[b] == False` cleanly (before any random
    draw for that root), while any mid-tree ill-conditioned root is finished
    from its exact martingale state via 1D pivoted QR with zero bias.
    """
    b_sz, k_in, d_in = int(Phi.shape[0]), int(Phi.shape[1]), int(Phi.shape[2])
    r = d_in + 1
    target = max(int(k_target), r)

    lo = Phi.min(axis=1, keepdims=True)
    hi = Phi.max(axis=1, keepdims=True)
    span = hi - lo
    has_var = np.all(span[:, 0, :] > _CONST_FEATURE_EPS, axis=1)
    if not bool(np.any(has_var)):
        return (
            np.zeros((b_sz, target), dtype=np.int32),
            np.zeros((b_sz, target), dtype=np.float64),
            has_var,
        )

    active_roots = np.flatnonzero(has_var)
    b_act = int(active_roots.size)
    ar_M = np.empty((b_act, k_in, r), dtype=np.float64)
    ar_M[:, :, 0] = 1.0
    mid = 0.5 * (hi[active_roots] + lo[active_roots])
    inv_half = 2.0 / span[active_roots]
    np.subtract(Phi[active_roots], mid, out=ar_M[:, :, 1:])
    ar_M[:, :, 1:] *= inv_half

    sub_idx, sub_w, sub_ok = _compress_batch_tree_on_M(
        ar_M,
        P[active_roots],
        target,
        rng,
        tol,
        allow_interleaved_zeros=False,
        finish_via_1d_phi=Phi[active_roots],
    )
    out_idx = np.zeros((b_sz, target), dtype=np.int32)
    out_w = np.zeros((b_sz, target), dtype=np.float64)
    ok_all = np.zeros(b_sz, dtype=bool)
    out_idx[active_roots] = sub_idx
    out_w[active_roots] = sub_w
    ok_all[active_roots] = sub_ok
    return out_idx, out_w, ok_all


def _batch_box_flight_np(
    M_b: np.ndarray,
    u_b: np.ndarray,
    cap_ones: np.ndarray,
    rng: np.random.Generator,
    tol: float,
    *,
    r_per_root: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Chunked, largest-`u`-first vectorized `[0, 1]` Tillé Cube flight phase over `[B, K, r]`.

    When `r_per_root` is provided (with `r_per_root[b] <= r`), roots with `r_b < r`
    are augmented with `r - r_b` orthogonal identity dummy basis columns (zero in all
    real columns' rows `r_b..r-1`, so `T[:, b, r_b:] == 0` bit-exact forever!), letting
    heterogeneous-rank roots share a single vectorized batch pass without changing any
    root's effective rank or `cap_ones`.

    Returns `(ones_idx [B, max_cap], ones_cnt [B], rem_u [B, K], ok [B])`.
    Roots failing Chunk 0 conditioning return `ok[b] == False` BEFORE any random draw
    (zero selection bias). Any root peeling mid-flight is finished from its exact
    current martingale state via 1D pivoted QR `_box_flight_1d`.
    """
    b_sz, k_in, r = int(M_b.shape[0]), int(M_b.shape[1]), int(M_b.shape[2])
    max_cap = int(np.max(cap_ones)) if b_sz > 0 else 0
    ones_idx = np.full((b_sz, max(1, max_cap)), -1, dtype=np.intp)
    ones_cnt = np.zeros(b_sz, dtype=np.intp)
    rem_u_real = np.clip(u_b.astype(np.float64, copy=True), 0.0, 1.0)
    ok_all = np.zeros(b_sz, dtype=bool)
    if b_sz == 0 or max_cap <= 0 or k_in <= r:
        ok_all[:] = True
        return ones_idx, ones_cnt, rem_u_real, ok_all

    k_ext = k_in
    use_pad = r_per_root is not None and bool(np.any(r_per_root < r))
    if use_pad:
        assert r_per_root is not None
        r_vec = r_per_root.astype(np.intp, copy=False)
        max_pad = r - int(np.min(r_vec))
        k_ext = k_in + max_pad
        # Allocate `max_pad` orthogonal identity basis cols + 1 zero-weight dummy rest col `k_ext`.
        M_work = np.zeros((b_sz, k_ext + 1, r), dtype=np.float64)
        M_work[:, :k_in, :] = M_b
        rem_u = np.zeros((b_sz, k_ext + 1), dtype=np.float64)
        rem_u[:, :k_in] = rem_u_real
        idx_B_all = np.empty((b_sz, r), dtype=np.intp)
        n_rest = k_in - int(np.min(r_vec))
        rest_all = np.full((b_sz, n_rest), k_ext, dtype=np.intp)
        dist_all = np.minimum(rem_u_real, 1.0 - rem_u_real)
        b_ord_all = np.argsort(-dist_all, axis=1)
        for b in range(b_sz):
            rb = int(r_vec[b])
            pad_b = r - rb
            idx_B_all[b, :rb] = b_ord_all[b, :rb]
            for d in range(pad_b):
                d_col = k_in + d
                M_work[b, d_col, rb + d] = 1.0
                rem_u[b, d_col] = 0.5
                idx_B_all[b, rb + d] = d_col
            # Copy basis col 0 into zero-weight `k_ext` so `T[:, k_ext] == e_0` (well-conditioned).
            M_work[b, k_ext, :] = M_work[b, idx_B_all[b, 0], :]
            real_rest = b_ord_all[b, rb:]
            real_rest = real_rest[np.argsort(-rem_u_real[b, real_rest])]
            rest_all[b, : int(real_rest.size)] = real_rest
    else:
        r_vec = np.full(b_sz, r, dtype=np.intp)
        M_work = M_b
        rem_u = rem_u_real
        g_ar_all = np.arange(b_sz, dtype=np.intp)[:, None]
        dist = np.minimum(rem_u, 1.0 - rem_u)
        b_ord = np.argsort(-dist, axis=1)
        idx_B_all = b_ord[:, :r].copy()
        rest_all = b_ord[:, r:]
        rest_u = rem_u[g_ar_all, rest_all]
        rest_ord = np.argsort(-rest_u, axis=1)
        rest_all = rest_all[g_ar_all, rest_ord]
        n_rest = k_in - r

    live_roots = np.flatnonzero(cap_ones > 0)
    ok_all[cap_ones <= 0] = True
    peeled_roots: list[int] = []
    chunk_sz = max(24, 2 * r)
    cursor = 0
    neg_tol = -tol

    def _solve_chunk_tableau(
        g_ids: np.ndarray,
        idx_B_c: np.ndarray,
        idx_N_c: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        b_c = int(g_ids.size)
        w_c = int(idx_N_c.shape[1])
        M_B_c = np.swapaxes(M_work[g_ids[:, None], idx_B_c], 1, 2)
        M_N_c = np.swapaxes(M_work[g_ids[:, None], idx_N_c], 1, 2)
        ok_c = np.ones(b_c, dtype=bool)
        T_c = np.zeros((b_c, r, w_c), dtype=np.float64)
        try:
            T_c = np.linalg.solve(M_B_c, M_N_c)
        except np.linalg.LinAlgError:
            _, R_c = np.linalg.qr(M_B_c)
            diag = np.abs(np.diagonal(R_c, axis1=-2, axis2=-1))
            d_max = np.max(diag, axis=1)
            d_min = np.min(diag, axis=1)
            ok_c = (d_max > tol) & (d_min > 1.0e-6 * d_max)
            if bool(np.any(ok_c)):
                gi = np.flatnonzero(ok_c)
                try:
                    T_c[gi] = np.linalg.solve(M_B_c[gi], M_N_c[gi])
                except np.linalg.LinAlgError:
                    ok_c[:] = False
        if bool(np.any(ok_c)):
            t_ok = T_c[ok_c]
            fin_ok = np.all(np.isfinite(t_ok), axis=(1, 2))
            bnd_ok = np.max(np.abs(t_ok), axis=(1, 2)) < 1.0e4
            sum_ok = np.max(np.abs(np.sum(t_ok, axis=1) - 1.0), axis=1) < 1.0e-7
            ok_c[np.flatnonzero(ok_c)] = fin_ok & bnd_ok & sum_ok
        return T_c, ok_c

    chunk_num = 0
    while cursor < n_rest and int(live_roots.size) > 0:
        c_end = min(n_rest, cursor + chunk_sz)
        w_c = c_end - cursor
        idx_B_c = idx_B_all[live_roots]
        # Reverse chunk so popping `j = w_c - 1` hits largest-`u` items first.
        idx_N_c = np.ascontiguousarray(rest_all[live_roots, cursor:c_end][:, ::-1])
        cursor = c_end

        T_grn, ok_solve = _solve_chunk_tableau(live_roots, idx_B_c, idx_N_c)
        if chunk_num == 0 and not bool(np.all(ok_solve)):
            # Deterministic pivoted-QR basis repair BEFORE any random draw (zero bias)
            # rescues sparse-binary Mahjong roots whose interior-sorted basis was singular.
            for li in np.flatnonzero(~ok_solve).tolist():
                b_rep = int(live_roots[li])
                rb_rep = int(r_vec[b_rep])
                _, R_rep, piv_rep = sp_qr(
                    np.ascontiguousarray(M_b[b_rep, :, :rb_rep].T),
                    mode="economic",
                    pivoting=True,
                    check_finite=False,
                )
                diag_r = np.abs(np.diag(R_rep))
                if (
                    diag_r.size < rb_rep
                    or float(diag_r[0]) <= tol
                    or float(diag_r[rb_rep - 1]) <= max(tol, 1.0e-10 * float(diag_r[0]))
                ):
                    continue
                idx_B_all[b_rep, :rb_rep] = piv_rep[:rb_rep]
                if use_pad:
                    M_work[b_rep, k_ext, :] = M_work[b_rep, idx_B_all[b_rep, 0], :]
                rem_rep = piv_rep[rb_rep:]
                rem_rep = rem_rep[np.argsort(-rem_u[b_rep, rem_rep])]
                rest_all[b_rep, : int(rem_rep.size)] = rem_rep
                idx_B_c[li] = idx_B_all[b_rep]
                idx_N_c[li] = rest_all[b_rep, :c_end][::-1]
                M_B_1 = M_work[b_rep, idx_B_c[li], :].T
                M_N_1 = M_work[b_rep, idx_N_c[li], :].T
                try:
                    T_1 = np.linalg.solve(M_B_1, M_N_1)
                except np.linalg.LinAlgError:
                    continue
                if (
                    bool(np.all(np.isfinite(T_1)))
                    and float(np.max(np.abs(T_1))) < 1.0e4
                    and float(np.max(np.abs(np.sum(T_1, axis=0) - 1.0))) < 1.0e-7
                ):
                    T_grn[li] = T_1
                    ok_solve[li] = True

        if not bool(np.all(ok_solve)):
            if chunk_num > 0:
                for li in np.flatnonzero(~ok_solve).tolist():
                    peeled_roots.append(int(live_roots[li]))
            live_roots = live_roots[ok_solve]
            if int(live_roots.size) == 0:
                break
            idx_B_c = idx_B_c[ok_solve]
            idx_N_c = idx_N_c[ok_solve]
            T_grn = T_grn[ok_solve]

        b_l = int(live_roots.size)
        T = np.ascontiguousarray(np.transpose(T_grn, (2, 0, 1)))
        idx_B_start = idx_B_c.copy()
        idx_B = idx_B_c.copy()
        idx_N = idx_N_c
        u_B = rem_u[live_roots[:, None], idx_B].copy()
        u_N = rem_u[live_roots[:, None], idx_N].copy()
        cap_l = cap_ones[live_roots]
        cnt_l = ones_cnt[live_roots].copy()
        live = cnt_l < cap_l
        peeled_in_chunk = np.zeros(b_l, dtype=bool)
        u_all = rng.random((w_c, b_l))
        l_flat = np.arange(b_l, dtype=np.intp)
        one_m = np.empty((b_l, r), dtype=np.float64)
        rat_lo = np.empty((b_l, r), dtype=np.float64)
        rat_hi = np.empty((b_l, r), dtype=np.float64)
        col_f = np.empty((b_l, r), dtype=np.float64)
        row_f = np.empty((w_c, b_l), dtype=np.float64)
        buf = np.empty((w_c, b_l, r), dtype=np.float64)

        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            for step in range(w_c):
                if not bool(np.any(live)):
                    break
                j = w_c - 1 - step
                t_j = T[j]
                uj = u_N[:, j]
                hit_zero_j = live & (uj <= _ZERO_SNAP_EPS)
                hit_one_j = live & (uj >= 1.0 - _ZERO_SNAP_EPS)
                if bool(np.any(hit_one_j)):
                    hi_i = np.flatnonzero(hit_one_j)
                    ones_idx[live_roots[hi_i], cnt_l[hi_i]] = idx_N[hi_i, j]
                    cnt_l[hi_i] += 1
                    live[hi_i] = cnt_l[hi_i] < cap_l[hi_i]
                step_live = live & (~hit_zero_j) & (~hit_one_j)
                if not bool(np.any(step_live)):
                    u_N[hit_zero_j | hit_one_j, j] = 0.0
                    continue

                np.subtract(1.0, u_B, out=one_m)
                np.divide(t_j, u_B, out=rat_lo)
                np.divide(t_j, one_m, out=rat_hi)

                ia0 = rat_lo.argmax(axis=1)
                inv_a0 = rat_lo[l_flat, ia0]
                ia1 = rat_hi.argmin(axis=1)
                inv_a1 = -rat_hi[l_flat, ia1]
                ib0 = rat_lo.argmin(axis=1)
                inv_b0 = -rat_lo[l_flat, ib0]
                ib1 = rat_hi.argmax(axis=1)
                inv_b1 = rat_hi[l_flat, ib1]

                fast_ok = (
                    ((inv_a0 <= 0.0) | (np.isfinite(inv_a0) & (t_j[l_flat, ia0] > tol)))
                    & ((inv_a1 <= 0.0) | (np.isfinite(inv_a1) & (t_j[l_flat, ia1] < neg_tol)))
                    & ((inv_b0 <= 0.0) | (np.isfinite(inv_b0) & (t_j[l_flat, ib0] < neg_tol)))
                    & ((inv_b1 <= 0.0) | (np.isfinite(inv_b1) & (t_j[l_flat, ib1] > tol)))
                )

                a_use0 = (inv_a0 >= inv_a1) & (inv_a0 > 0.0)
                a_use1 = (~a_use0) & (inv_a1 > 0.0)
                i_ab = np.where(a_use0, ia0, ia1)
                alpha_b = np.where(
                    a_use0,
                    u_B[l_flat, ia0] / t_j[l_flat, ia0],
                    np.where(a_use1, one_m[l_flat, ia1] / (-t_j[l_flat, ia1]), np.inf),
                )
                a_b_wins = alpha_b < (1.0 - uj)
                alpha = np.where(a_b_wins, alpha_b, 1.0 - uj)
                i_a = np.where(a_b_wins, i_ab, -1)
                a_one = np.where(a_b_wins, a_use1, True)

                b_use0 = (inv_b0 >= inv_b1) & (inv_b0 > 0.0)
                b_use1 = (~b_use0) & (inv_b1 > 0.0)
                i_bb = np.where(b_use0, ib0, ib1)
                beta_b = np.where(
                    b_use0,
                    u_B[l_flat, ib0] / (-t_j[l_flat, ib0]),
                    np.where(b_use1, one_m[l_flat, ib1] / t_j[l_flat, ib1], np.inf),
                )
                b_b_wins = beta_b < uj
                beta = np.where(b_b_wins, beta_b, uj)
                i_b = np.where(b_b_wins, i_bb, -1)
                b_one = np.where(b_b_wins, b_use1, False)

                if not bool(np.all(fast_ok | (~step_live))):
                    fix_i = np.flatnonzero(step_live & (~fast_ok))
                    u_f = np.clip(u_B[fix_i], 0.0, 1.0)
                    om_f = 1.0 - u_f
                    t_f = t_j[fix_i]
                    abs_tf = np.abs(t_f)
                    pos_f = t_f > tol
                    neg_f = t_f < neg_tol
                    sig_f = pos_f | neg_f
                    ar_f = np.arange(int(fix_i.size), dtype=np.intp)

                    ra_f = np.where(sig_f, np.where(pos_f, u_f, om_f) / abs_tf, np.inf)
                    ia_f = ra_f.argmin(axis=1)
                    ab_f = ra_f[ar_f, ia_f]
                    a_wins_f = ab_f < (1.0 - uj[fix_i])
                    alpha[fix_i] = np.where(a_wins_f, ab_f, 1.0 - uj[fix_i])
                    i_a[fix_i] = np.where(a_wins_f, ia_f, -1)
                    a_one[fix_i] = np.where(a_wins_f, neg_f[ar_f, ia_f], True)

                    rb_f = np.where(sig_f, np.where(neg_f, u_f, om_f) / abs_tf, np.inf)
                    ib_f = rb_f.argmin(axis=1)
                    bb_f = rb_f[ar_f, ib_f]
                    b_wins_f = bb_f < uj[fix_i]
                    beta[fix_i] = np.where(b_wins_f, bb_f, uj[fix_i])
                    i_b[fix_i] = np.where(b_wins_f, ib_f, -1)
                    b_one[fix_i] = np.where(b_wins_f, pos_f[ar_f, ib_f], False)

                drift_bad = step_live & (
                    (~np.isfinite(alpha))
                    | (~np.isfinite(beta))
                    | (~np.all(np.isfinite(t_j), axis=1))
                    | (np.abs(t_j.sum(axis=1) - 1.0) > _SUM_DRIFT_TOL)
                )
                if bool(np.any(drift_bad)):
                    peeled_in_chunk[drift_bad] = True
                    live[drift_bad] = False
                    step_live = step_live & (~drift_bad)
                    if not bool(np.any(step_live)):
                        u_N[hit_zero_j | hit_one_j, j] = 0.0
                        continue

                go_plus = u_all[step] * (alpha + beta) < beta
                step_v = np.where(step_live, np.where(go_plus, -alpha, beta), 0.0)
                u_B[step_live] += step_v[step_live, None] * t_j[step_live]
                u_B[step_live] = np.clip(u_B[step_live], 0.0, 1.0)
                uj_new = np.where(go_plus, np.minimum(1.0, uj + alpha), np.maximum(0.0, uj - beta))
                leave_b = np.where(step_live, np.where(go_plus, i_a, i_b), -2)
                hit_one = np.where(go_plus, a_one, b_one)

                j_one = (leave_b == -1) & hit_one
                if bool(np.any(j_one)):
                    ji = np.flatnonzero(j_one)
                    ones_idx[live_roots[ji], cnt_l[ji]] = idx_N[ji, j]
                    cnt_l[ji] += 1
                    live[ji] = cnt_l[ji] < cap_l[ji]

                piv_m = leave_b >= 0
                if bool(np.any(piv_m)):
                    pg_i = l_flat[piv_m]
                    lb = leave_b[piv_m]
                    b_hit_one = hit_one[piv_m]
                    if bool(np.any(b_hit_one)):
                        bi = pg_i[b_hit_one]
                        blb = lb[b_hit_one]
                        ones_idx[live_roots[bi], cnt_l[bi]] = idx_B[bi, blb]
                        cnt_l[bi] += 1
                        live[bi] = cnt_l[bi] < cap_l[bi]
                    u_B[pg_i, lb] = uj_new[pg_i]
                    idx_B[pg_i, lb] = idx_N[pg_i, j]

                    still_p = live[pg_i]
                    if j > 0 and bool(np.any(still_p)):
                        pg_i = pg_i[still_p]
                        lb = lb[still_p]
                        tj_p = t_j[pg_i]
                        ar_p = np.arange(int(pg_i.size), dtype=np.intp)
                        piv_v = tj_p[ar_p, lb]
                        abs_piv = np.abs(piv_v)
                        max_tj = np.maximum(1.0, np.maximum(tj_p.max(axis=1), -tj_p.min(axis=1)))
                        bad_piv = abs_piv < _PIVOT_REL_TOL * max_tj
                        if bool(np.any(bad_piv)):
                            bad_li = pg_i[bad_piv]
                            peeled_in_chunk[bad_li] = True
                            live[bad_li] = False
                            good_piv = ~bad_piv
                            if bool(np.any(good_piv)):
                                pg_i = pg_i[good_piv]
                                lb = lb[good_piv]
                                tj_p = tj_p[good_piv]
                                piv_v = piv_v[good_piv]
                                ar_p = np.arange(int(pg_i.size), dtype=np.intp)
                            else:
                                pg_i = np.empty(0, dtype=np.intp)
                        if int(pg_i.size) > 0:
                            inv_p = 1.0 / piv_v
                            row_p = T[:j, pg_i, lb] * inv_p[None, :]
                            if int(pg_i.size) * 2 >= b_l:
                                col_f.fill(0.0)
                                col_f[pg_i] = tj_p
                                col_f[pg_i, lb] = 0.0
                                row_f[:j].fill(0.0)
                                row_f[:j, pg_i] = row_p
                                np.multiply(row_f[:j, :, None], col_f[None, :, :], out=buf[:j])
                                T[:j] -= buf[:j]
                                T[:j, pg_i, lb] = row_p
                            else:
                                col_p = tj_p.copy()
                                col_p[ar_p, lb] = 0.0
                                T[:j, pg_i, :] -= row_p[:, :, None] * col_p[None, :, :]
                                T[:j, pg_i, lb] = row_p

                u_N[step_live | hit_zero_j | hit_one_j, j] = 0.0

        # Exact 3-line scatter back into `rem_u`: zero starting basis, write `u_N`, then `u_B`.
        rem_u[live_roots[:, None], idx_B_start] = 0.0
        rem_u[live_roots[:, None], idx_N] = u_N
        rem_u[live_roots[:, None], idx_B] = u_B
        ones_cnt[live_roots] = cnt_l
        idx_B_all[live_roots] = idx_B

        if bool(np.any(peeled_in_chunk)):
            for li in np.flatnonzero(peeled_in_chunk).tolist():
                peeled_roots.append(int(live_roots[li]))

        done_chunk = (cnt_l >= cap_l) & (~peeled_in_chunk)
        ok_all[live_roots[done_chunk]] = True
        keep_live = live & (~peeled_in_chunk)
        live_roots = live_roots[keep_live]
        chunk_num += 1

    # Any still-live roots after exhausting all chunks finished cleanly (all non-basic exhausted).
    if int(live_roots.size) > 0:
        ok_all[live_roots] = True

    # Finish peeled roots from their exact current martingale state via 1D pivoted QR.
    for g_p in peeled_roots:
        need = int(cap_ones[g_p]) - int(ones_cnt[g_p])
        if need > 0:
            rb_p = int(r_vec[g_p])
            rem_real_p = rem_u[g_p, :k_in]
            nz = rem_real_p > _ZERO_SNAP_EPS
            nz_idx = np.flatnonzero(nz)
            o1, ridx, ru = _box_flight_1d(
                np.ascontiguousarray(M_b[g_p, :, :rb_p].T),
                nz_idx,
                rem_real_p[nz_idx],
                need,
                rng,
                tol,
            )
            rem_u[g_p, :k_in] = 0.0
            if int(ridx.size) > 0:
                rem_u[g_p, ridx] = ru
            n_o1 = int(o1.size)
            if n_o1 > 0:
                c0 = int(ones_cnt[g_p])
                take = min(n_o1, int(cap_ones[g_p]) - c0)
                if take > 0:
                    ones_idx[g_p, c0 : c0 + take] = o1[:take]
                    ones_cnt[g_p] = c0 + take
                if n_o1 > take:
                    # Exact-completion overflow (0 fractional items left): put extras in rem_u=1.0.
                    rem_u[g_p, o1[take:]] = 1.0
        ok_all[g_p] = True

    return ones_idx, ones_cnt, rem_u[:, :k_in], ok_all


def _compress_batch_box_split_same_r(
    P_b: np.ndarray,
    M_b: np.ndarray,
    k_tgt: int,
    rng: np.random.Generator,
    tol: float,
    *,
    rank_cap_mode: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized 3-step box-split compression for `B` roots sharing exact rank `2 <= r < k_tgt`."""
    b_sz, k_in, r = int(M_b.shape[0]), int(M_b.shape[1]), int(M_b.shape[2])
    cap_s3 = k_tgt - r
    k_scale = (k_tgt - r + 1) if rank_cap_mode else k_tgt
    cap = k_scale if rank_cap_mode else cap_s3
    inv_k = 1.0 / float(k_scale)
    out_idx = np.zeros((b_sz, k_tgt), dtype=np.int32)
    out_w = np.zeros((b_sz, k_tgt), dtype=np.float64)
    ok_all = np.zeros(b_sz, dtype=bool)

    u_init = float(k_scale) * P_b
    m_raw = np.floor(u_init).astype(np.int64)
    u_frac_raw = np.maximum(u_init - m_raw, 0.0)
    m_tot = np.sum(m_raw, axis=1)
    n_rem_nz = np.sum(u_frac_raw > _ZERO_SNAP_EPS, axis=1)

    ones_total = np.zeros((b_sz, k_tgt), dtype=np.int32)
    ones_cnt = np.zeros(b_sz, dtype=np.intp)
    rem_u = np.zeros((b_sz, k_in), dtype=np.float64)
    from_flight = np.zeros(b_sz, dtype=bool)
    ready_s3 = np.zeros(b_sz, dtype=bool)

    # 1. Exact-fit roots (`m_tot + n_rem_nz <= k_tgt`, or `m_tot >= k_scale` in rank_cap_mode).
    exact_fit = (m_tot + n_rem_nz) <= k_tgt
    if rank_cap_mode:
        exact_fit = exact_fit | (m_tot >= k_scale)
    for b in np.flatnonzero(exact_fit).tolist():
        mt = int(m_tot[b])
        if rank_cap_mode and mt >= k_scale:
            m_use = m_raw[b] if mt == k_scale else _cap_integer_splits_1d(u_init[b], k_scale)
            s_idx = np.repeat(np.arange(k_in, dtype=np.int32), m_use)
            s_w = np.full(int(s_idx.size), inv_k, dtype=np.float64)
        else:
            nz = np.flatnonzero(u_frac_raw[b] > _ZERO_SNAP_EPS)
            o_b = (
                np.repeat(np.arange(k_in, dtype=np.int32), m_raw[b])
                if mt > 0
                else np.empty(0, dtype=np.int32)
            )
            s_idx = np.concatenate([o_b, nz.astype(np.int32)]) if mt > 0 else nz.astype(np.int32)
            s_w = (
                np.concatenate([np.full(mt, inv_k, dtype=np.float64), u_frac_raw[b, nz] * inv_k])
                if mt > 0
                else u_frac_raw[b, nz] * inv_k
            )
        oi, ow = _pad_and_sort_output(s_idx, s_w, k_in, k_tgt)
        assert int(oi.size) <= k_tgt
        out_idx[b] = oi
        out_w[b] = ow
        ok_all[b] = True

    # 2. Subgroup A (`m_tot >= cap`): deterministic water-fill split fills `cap` slots directly.
    sub_a = (~exact_fit) & (m_tot >= cap)
    if bool(np.any(sub_a)):
        ar_k = np.arange(k_in, dtype=np.int32)
        for b in np.flatnonzero(sub_a).tolist():
            m_cap = _cap_integer_splits_1d(u_init[b], cap)
            m_u = int(np.sum(m_cap))
            if m_u > 0:
                ones_total[b, :m_u] = np.repeat(ar_k, m_cap)
                ones_cnt[b] = m_u
            rem_u[b] = np.maximum(u_init[b] - m_cap, 0.0)
            ready_s3[b] = True

    # 3. Subgroup B (`m_tot < cap`): lock `m_raw` deterministic copies + vectorized `[0, 1]` flight.
    sub_b_idx = np.flatnonzero((~exact_fit) & (m_tot < cap))
    if int(sub_b_idx.size) > 0:
        ar_k = np.arange(k_in, dtype=np.int32)
        cap_need = (cap - m_tot[sub_b_idx]).astype(np.intp)
        f_ones, f_cnt, f_rem, f_ok = _batch_box_flight_np(
            M_b[sub_b_idx], u_frac_raw[sub_b_idx], cap_need, rng, tol
        )
        for li in np.flatnonzero(f_ok).tolist():
            b = int(sub_b_idx[li])
            mt = int(m_tot[b])
            if mt > 0:
                ones_total[b, :mt] = np.repeat(ar_k, m_raw[b])
            fc = int(f_cnt[li])
            if fc > 0:
                ones_total[b, mt : mt + fc] = f_ones[li, :fc].astype(np.int32)
            ones_cnt[b] = mt + fc
            rem_u[b] = f_rem[li]
            from_flight[b] = True
            ready_s3[b] = True

    if not bool(np.any(ready_s3)):
        return out_idx, out_w, ok_all

    # 4. Handle any Subgroup-B roots whose fractional pool already fits in `k_tgt - ones_cnt`.
    s3_cand = np.flatnonzero(ready_s3)
    rem_sums = np.sum(rem_u[s3_cand], axis=1)
    rem_nz_cnt = np.sum(rem_u[s3_cand] > _ZERO_SNAP_EPS, axis=1)
    direct_done = (rem_sums <= _ZERO_SNAP_EPS) | ((ones_cnt[s3_cand] + rem_nz_cnt) <= k_tgt)
    if rank_cap_mode:
        direct_done = direct_done | (ones_cnt[s3_cand] >= k_scale)
    if bool(np.any(direct_done)):
        for li in np.flatnonzero(direct_done).tolist():
            b = int(s3_cand[li])
            nc = int(ones_cnt[b])
            if rank_cap_mode and nc >= k_scale:
                s_idx = ones_total[b, :k_scale]
                s_w = np.full(k_scale, inv_k, dtype=np.float64)
            else:
                nz = np.flatnonzero(rem_u[b] > _ZERO_SNAP_EPS)
                if int(nz.size) == 0:
                    s_idx = ones_total[b, :nc]
                    s_w = np.full(nc, inv_k, dtype=np.float64)
                else:
                    s_idx = np.concatenate([ones_total[b, :nc], nz.astype(np.int32)])
                    s_w = np.concatenate(
                        [np.full(nc, inv_k, dtype=np.float64), rem_u[b, nz] * inv_k]
                    )
            oi, ow = _pad_and_sort_output(s_idx, s_w, k_in, k_tgt)
            assert int(oi.size) <= k_tgt
            out_idx[b] = oi
            out_w[b] = ow
            ok_all[b] = True

    # 5. Step 3: vectorized simplex core compression `rem_u -> r` slots for remaining roots.
    s3_roots_all = s3_cand[~direct_done]
    if int(s3_roots_all.size) == 0:
        return out_idx, out_w, ok_all

    if rank_cap_mode:
        # Lean Theorem #113 hardening: retry once with fresh pivoted QR, deterministic column
        # permutation, and doubled `max_refactors` before unbounded simplex-cone fallback.
        still_s3: list[int] = []
        for b in s3_roots_all.tolist():
            nc = int(ones_cnt[b])
            nz = np.flatnonzero(rem_u[b] > _ZERO_SNAP_EPS)
            M_loc = np.ascontiguousarray(M_b[b].T)
            ones_new, ridx, ru, resolved = _retry_rank_cap_flight_1d(
                M_loc,
                ones_total[b, :nc].astype(np.intp, copy=False),
                nz,
                rem_u[b, nz],
                k_scale,
                k_tgt,
                rng,
                tol,
            )
            if resolved:
                n_on = int(ones_new.size)
                if n_on >= k_scale:
                    s_idx = ones_new[:k_scale].astype(np.int32)
                    s_w = np.full(k_scale, inv_k, dtype=np.float64)
                elif int(ridx.size) == 0 or float(np.sum(ru)) <= _ZERO_SNAP_EPS:
                    s_idx = ones_new.astype(np.int32)
                    s_w = np.full(n_on, inv_k, dtype=np.float64)
                else:
                    s_idx = (
                        np.concatenate([ones_new.astype(np.int32), ridx.astype(np.int32)])
                        if n_on > 0
                        else ridx.astype(np.int32)
                    )
                    s_w = (
                        np.concatenate([np.full(n_on, inv_k, dtype=np.float64), ru * inv_k])
                        if n_on > 0
                        else ru * inv_k
                    )
                oi, ow = _pad_and_sort_output(s_idx, s_w, k_in, k_tgt)
                assert int(oi.size) <= k_tgt
                out_idx[b] = oi
                out_w[b] = ow
                ok_all[b] = True
            else:
                n_on = min(int(ones_new.size), k_tgt)
                ones_total[b, :n_on] = ones_new[:n_on].astype(np.int32)
                ones_cnt[b] = n_on
                rem_u[b] = 0.0
                if int(ridx.size) > 0:
                    rem_u[b, ridx] = ru
                still_s3.append(b)
        s3_roots_all = np.asarray(still_s3, dtype=np.intp)
        if int(s3_roots_all.size) == 0:
            return out_idx, out_w, ok_all

    assert bool(np.all(ones_cnt[s3_roots_all] <= cap_s3))
    short_cap = ones_cnt[s3_roots_all] < cap_s3
    for b in s3_roots_all[short_cap].tolist():
        nc = int(ones_cnt[b])
        k_left = k_tgt - nc
        nz = np.flatnonzero(rem_u[b] > _ZERO_SNAP_EPS)
        r_sum = float(np.sum(rem_u[b, nz]))
        M_loc = np.ascontiguousarray(M_b[b].T)
        c_rel, c_pn = _compress_core_1d(
            M_loc, nz, rem_u[b, nz] / max(r_sum, 1.0e-300), k_left, rng, tol
        )
        s_idx = (
            np.concatenate([ones_total[b, :nc], c_rel.astype(np.int32)])
            if nc > 0
            else c_rel.astype(np.int32)
        )
        s_w = (
            np.concatenate([np.full(nc, inv_k, dtype=np.float64), c_pn * (r_sum * inv_k)])
            if nc > 0
            else c_pn * (r_sum * inv_k)
        )
        oi, ow = _pad_and_sort_output(s_idx, s_w, k_in, k_tgt)
        assert int(oi.size) <= k_tgt
        out_idx[b] = oi
        out_w[b] = ow
        ok_all[b] = True

    s3_roots = s3_roots_all[~short_cap]
    if int(s3_roots.size) == 0:
        return out_idx, out_w, ok_all

    # All `s3_roots` here strictly satisfy `ones_cnt == cap_s3`, leaving exact `r` core slots.
    s3_sums = np.sum(rem_u[s3_roots], axis=1)
    s3_p = rem_u[s3_roots] / np.maximum(s3_sums[:, None], 1.0e-300)
    c_idx, c_w_norm, c_ok = _compress_batch_tree_on_M(
        M_b[s3_roots], s3_p, r, rng, tol, allow_interleaved_zeros=True
    )

    good_s3 = np.flatnonzero(c_ok)
    if int(good_s3.size) > 0:
        g_ids = s3_roots[good_s3]
        comb_idx = np.empty((int(good_s3.size), k_tgt), dtype=np.int32)
        comb_w = np.empty((int(good_s3.size), k_tgt), dtype=np.float64)
        comb_idx[:, :cap_s3] = ones_total[g_ids, :cap_s3]
        comb_w[:, :cap_s3] = inv_k
        comb_idx[:, cap_s3:] = c_idx[good_s3]
        comb_w[:, cap_s3:] = c_w_norm[good_s3] * (s3_sums[good_s3, None] * inv_k)
        w_s = np.sum(comb_w, axis=1, keepdims=True)
        comb_w = np.where(w_s > 0.0, comb_w / np.maximum(w_s, 1.0e-300), 0.0)
        ord_f = np.argsort(-comb_w, axis=1, kind="stable")
        f_ar = np.arange(int(good_s3.size), dtype=np.intp)[:, None]
        out_idx[g_ids] = comb_idx[f_ar, ord_f]
        out_w[g_ids] = comb_w[f_ar, ord_f]
        ok_all[g_ids] = True

    # For Step-3 Round-0 failures:
    # - Subgroup-A roots (zero random draws yet) leave `ok_all[b] = False` so 1D computes true rank.
    # - Subgroup-B roots (already randomized in Step 2!) MUST finish here from their exact
    #   current martingale state via 1D `_compress_core_1d` so selection bias stays strictly zero.
    for li in np.flatnonzero(~c_ok).tolist():
        b = int(s3_roots[li])
        if not bool(from_flight[b]):
            continue
        nc = int(ones_cnt[b])
        k_left = max(r, k_tgt - nc)
        nz = np.flatnonzero(rem_u[b] > _ZERO_SNAP_EPS)
        r_sum = float(np.sum(rem_u[b, nz]))
        M_loc = np.ascontiguousarray(M_b[b].T)
        c_rel, c_pn = _compress_core_1d(
            M_loc, nz, rem_u[b, nz] / max(r_sum, 1.0e-300), k_left, rng, tol
        )
        s_idx = np.concatenate([ones_total[b, :nc], c_rel.astype(np.int32)])
        s_w = np.concatenate([np.full(nc, inv_k, dtype=np.float64), c_pn * (r_sum * inv_k)])
        oi, ow = _pad_and_sort_output(s_idx, s_w, k_in, k_tgt)
        assert int(oi.size) <= k_tgt
        out_idx[b] = oi
        out_w[b] = ow
        ok_all[b] = True

    return out_idx, out_w, ok_all


def _prune_globally_collinear_cols(phi_3d: np.ndarray, tol: float) -> np.ndarray:
    """Drop feature columns that are exact global affine combinations of other columns."""
    g_sz, k_in, d_in = int(phi_3d.shape[0]), int(phi_3d.shape[1]), int(phi_3d.shape[2])
    if d_in <= 1 or g_sz * k_in <= d_in:
        return phi_3d
    phi_flat = phi_3d.reshape(-1, d_in)
    n_tot = int(phi_flat.shape[0])
    stride = max(1, n_tot // max(512, 16 * d_in))
    while stride > 1 and k_in > 1 and math.gcd(stride, k_in) != 1:
        stride -= 1
    sub = phi_flat[::stride]
    sub_span = np.ptp(sub, axis=0)
    missed = np.flatnonzero(sub_span <= _CONST_FEATURE_EPS)
    if int(missed.size) > 0:
        extra_rows = np.unique(
            np.concatenate(
                [
                    np.argmax(phi_flat[:, missed], axis=0),
                    np.argmin(phi_flat[:, missed], axis=0),
                ]
            )
        )
        sub = np.vstack([sub, phi_flat[extra_rows]])
        sub_span = np.ptp(sub, axis=0)

    varying_sub = sub_span > _CONST_FEATURE_EPS
    if not bool(np.any(varying_sub)):
        return phi_3d
    sub_c = sub - sub.mean(axis=0, keepdims=True)
    sub_scaled = np.where(
        varying_sub[None, :],
        sub_c / np.where(varying_sub, sub_span, 1.0)[None, :],
        0.0,
    )
    _, R, piv = sp_qr(sub_scaled, mode="economic", pivoting=True, check_finite=False)
    diag = np.abs(np.diag(R))
    if diag.size == 0 or float(diag[0]) <= tol:
        return phi_3d
    r_f = int(np.sum(diag > max(tol, 1.0e-12 * float(diag[0]))))
    if r_f >= d_in:
        return phi_3d
    keep_cand = piv[:r_f]
    drop_cand = piv[r_f:]
    k_lo = sub[:, keep_cand].min(axis=0)
    k_span = np.maximum(sub[:, keep_cand].max(axis=0) - k_lo, 1.0e-30)
    sub_k_n = (sub[:, keep_cand] - k_lo[None, :]) / k_span[None, :]
    d_mean = sub[:, drop_cand].mean(axis=0, keepdims=True)
    design_sub = np.column_stack([np.ones(int(sub.shape[0]), dtype=np.float64), sub_k_n])
    coef, _, _, _ = np.linalg.lstsq(design_sub, sub[:, drop_cand] - d_mean, rcond=None)
    phi_k_n = (phi_flat[:, keep_cand] - k_lo[None, :]) / k_span[None, :]
    pred = d_mean + coef[0:1, :] + phi_k_n @ coef[1:, :]
    max_res = np.max(np.abs(phi_flat[:, drop_cand] - pred), axis=0)
    col_span = np.ptp(phi_flat[:, drop_cand], axis=0)
    eps_tol = min(float(tol), 1.0e-12)
    truly_drop = np.isfinite(max_res) & (
        max_res <= eps_tol * np.minimum(np.maximum(col_span, 1.0e-30), 1.0)
    )
    if not bool(np.any(truly_drop)):
        return phi_3d
    keep_mask = np.ones(d_in, dtype=bool)
    keep_mask[drop_cand[truly_drop]] = False
    return np.ascontiguousarray(phi_3d[:, :, keep_mask])


def _compress_batch_box_split_hetero_band(
    P_b: np.ndarray,
    M_list: list[np.ndarray],
    k_tgt: int,
    rng: np.random.Generator,
    tol: float,
    *,
    rank_cap_mode: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized identity-padded Step 2 + rank-grouped Step 3 for heterogeneous `2 <= r_b < k_tgt`."""
    b_sz = len(M_list)
    k_in = int(P_b.shape[1])
    r_vec = np.asarray([int(m.shape[0]) for m in M_list], dtype=np.intp)
    r_max = int(np.max(r_vec))
    M_pad = np.zeros((b_sz, k_in, r_max), dtype=np.float64)
    for b, m_g in enumerate(M_list):
        rb = int(m_g.shape[0])
        M_pad[b, :, :rb] = m_g.T

    if bool(np.all(r_vec == r_max)):
        return _compress_batch_box_split_same_r(
            P_b, M_pad, k_tgt, rng, tol, rank_cap_mode=rank_cap_mode
        )

    cap_s3_vec = k_tgt - r_vec
    k_scale_vec = (k_tgt - r_vec + 1) if rank_cap_mode else np.full(b_sz, k_tgt, dtype=np.intp)
    cap_vec = k_scale_vec if rank_cap_mode else cap_s3_vec
    inv_k_vec = 1.0 / k_scale_vec.astype(np.float64)
    out_idx = np.zeros((b_sz, k_tgt), dtype=np.int32)
    out_w = np.zeros((b_sz, k_tgt), dtype=np.float64)
    ok_all = np.zeros(b_sz, dtype=bool)

    u_init = k_scale_vec[:, None].astype(np.float64) * P_b
    m_raw = np.floor(u_init).astype(np.int64)
    u_frac_raw = np.maximum(u_init - m_raw, 0.0)
    m_tot = np.sum(m_raw, axis=1)
    n_rem_nz = np.sum(u_frac_raw > _ZERO_SNAP_EPS, axis=1)

    ones_total = np.zeros((b_sz, k_tgt), dtype=np.int32)
    ones_cnt = np.zeros(b_sz, dtype=np.intp)
    rem_u = np.zeros((b_sz, k_in), dtype=np.float64)
    from_flight = np.zeros(b_sz, dtype=bool)
    ready_s3 = np.zeros(b_sz, dtype=bool)
    ar_k = np.arange(k_in, dtype=np.int32)

    exact_fit = (m_tot + n_rem_nz) <= k_tgt
    if rank_cap_mode:
        exact_fit = exact_fit | (m_tot >= k_scale_vec)
    for b in np.flatnonzero(exact_fit).tolist():
        mt = int(m_tot[b])
        ks_b = int(k_scale_vec[b])
        inv_k_b = float(inv_k_vec[b])
        if rank_cap_mode and mt >= ks_b:
            m_use = m_raw[b] if mt == ks_b else _cap_integer_splits_1d(u_init[b], ks_b)
            s_idx = np.repeat(ar_k, m_use)
            s_w = np.full(int(s_idx.size), inv_k_b, dtype=np.float64)
        else:
            nz = np.flatnonzero(u_frac_raw[b] > _ZERO_SNAP_EPS)
            o_b = np.repeat(ar_k, m_raw[b]) if mt > 0 else np.empty(0, dtype=np.int32)
            s_idx = np.concatenate([o_b, nz.astype(np.int32)]) if mt > 0 else nz.astype(np.int32)
            s_w = (
                np.concatenate(
                    [np.full(mt, inv_k_b, dtype=np.float64), u_frac_raw[b, nz] * inv_k_b]
                )
                if mt > 0
                else u_frac_raw[b, nz] * inv_k_b
            )
        oi, ow = _pad_and_sort_output(s_idx, s_w, k_in, k_tgt)
        assert int(oi.size) <= k_tgt
        out_idx[b] = oi
        out_w[b] = ow
        ok_all[b] = True

    sub_a = (~exact_fit) & (m_tot >= cap_vec)
    for b in np.flatnonzero(sub_a).tolist():
        cap_b = int(cap_vec[b])
        m_cap = _cap_integer_splits_1d(u_init[b], cap_b)
        m_u = int(np.sum(m_cap))
        if m_u > 0:
            ones_total[b, :m_u] = np.repeat(ar_k, m_cap)
            ones_cnt[b] = m_u
        rem_u[b] = np.maximum(u_init[b] - m_cap, 0.0)
        ready_s3[b] = True

    sub_b_idx = np.flatnonzero((~exact_fit) & (m_tot < cap_vec))
    if int(sub_b_idx.size) > 0:
        cap_need = (cap_vec[sub_b_idx] - m_tot[sub_b_idx]).astype(np.intp)
        f_ones, f_cnt, f_rem, f_ok = _batch_box_flight_np(
            M_pad[sub_b_idx],
            u_frac_raw[sub_b_idx],
            cap_need,
            rng,
            tol,
            r_per_root=r_vec[sub_b_idx],
        )
        for li in np.flatnonzero(f_ok).tolist():
            b = int(sub_b_idx[li])
            mt = int(m_tot[b])
            if mt > 0:
                ones_total[b, :mt] = np.repeat(ar_k, m_raw[b])
            fc = int(f_cnt[li])
            if fc > 0:
                ones_total[b, mt : mt + fc] = f_ones[li, :fc].astype(np.int32)
            ones_cnt[b] = mt + fc
            rem_u[b] = f_rem[li]
            from_flight[b] = True
            ready_s3[b] = True

    s3_cand = np.flatnonzero(ready_s3)
    if int(s3_cand.size) == 0:
        return out_idx, out_w, ok_all

    rem_sums = np.sum(rem_u[s3_cand], axis=1)
    rem_nz_cnt = np.sum(rem_u[s3_cand] > _ZERO_SNAP_EPS, axis=1)
    direct_done = (rem_sums <= _ZERO_SNAP_EPS) | ((ones_cnt[s3_cand] + rem_nz_cnt) <= k_tgt)
    if rank_cap_mode:
        direct_done = direct_done | (ones_cnt[s3_cand] >= k_scale_vec[s3_cand])
    for li in np.flatnonzero(direct_done).tolist():
        b = int(s3_cand[li])
        nc = int(ones_cnt[b])
        ks_b = int(k_scale_vec[b])
        inv_k_b = float(inv_k_vec[b])
        if rank_cap_mode and nc >= ks_b:
            s_idx = ones_total[b, :ks_b]
            s_w = np.full(ks_b, inv_k_b, dtype=np.float64)
        else:
            nz = np.flatnonzero(rem_u[b] > _ZERO_SNAP_EPS)
            if int(nz.size) == 0:
                s_idx = ones_total[b, :nc]
                s_w = np.full(nc, inv_k_b, dtype=np.float64)
            else:
                s_idx = np.concatenate([ones_total[b, :nc], nz.astype(np.int32)])
                s_w = np.concatenate(
                    [np.full(nc, inv_k_b, dtype=np.float64), rem_u[b, nz] * inv_k_b]
                )
        oi, ow = _pad_and_sort_output(s_idx, s_w, k_in, k_tgt)
        assert int(oi.size) <= k_tgt
        out_idx[b] = oi
        out_w[b] = ow
        ok_all[b] = True

    # Run Step 3 across the ENTIRE band in ONE identity-padded batched tree call!
    s3_roots_all = s3_cand[~direct_done]
    if int(s3_roots_all.size) == 0:
        return out_idx, out_w, ok_all

    if rank_cap_mode:
        # Lean Theorem #113 hardening: retry once with fresh pivoted QR, deterministic column
        # permutation, and doubled `max_refactors` before unbounded simplex-cone fallback.
        still_s3: list[int] = []
        for b in s3_roots_all.tolist():
            nc = int(ones_cnt[b])
            ks_b = int(k_scale_vec[b])
            inv_k_b = float(inv_k_vec[b])
            nz = np.flatnonzero(rem_u[b] > _ZERO_SNAP_EPS)
            ones_new, ridx, ru, resolved = _retry_rank_cap_flight_1d(
                M_list[b],
                ones_total[b, :nc].astype(np.intp, copy=False),
                nz,
                rem_u[b, nz],
                ks_b,
                k_tgt,
                rng,
                tol,
            )
            if resolved:
                n_on = int(ones_new.size)
                if n_on >= ks_b:
                    s_idx = ones_new[:ks_b].astype(np.int32)
                    s_w = np.full(ks_b, inv_k_b, dtype=np.float64)
                elif int(ridx.size) == 0 or float(np.sum(ru)) <= _ZERO_SNAP_EPS:
                    s_idx = ones_new.astype(np.int32)
                    s_w = np.full(n_on, inv_k_b, dtype=np.float64)
                else:
                    s_idx = (
                        np.concatenate([ones_new.astype(np.int32), ridx.astype(np.int32)])
                        if n_on > 0
                        else ridx.astype(np.int32)
                    )
                    s_w = (
                        np.concatenate([np.full(n_on, inv_k_b, dtype=np.float64), ru * inv_k_b])
                        if n_on > 0
                        else ru * inv_k_b
                    )
                oi, ow = _pad_and_sort_output(s_idx, s_w, k_in, k_tgt)
                assert int(oi.size) <= k_tgt
                out_idx[b] = oi
                out_w[b] = ow
                ok_all[b] = True
            else:
                n_on = min(int(ones_new.size), k_tgt)
                ones_total[b, :n_on] = ones_new[:n_on].astype(np.int32)
                ones_cnt[b] = n_on
                rem_u[b] = 0.0
                if int(ridx.size) > 0:
                    rem_u[b, ridx] = ru
                still_s3.append(b)
        s3_roots_all = np.asarray(still_s3, dtype=np.intp)
        if int(s3_roots_all.size) == 0:
            return out_idx, out_w, ok_all

    assert bool(np.all(ones_cnt[s3_roots_all] <= cap_s3_vec[s3_roots_all]))
    short_cap = ones_cnt[s3_roots_all] < cap_s3_vec[s3_roots_all]
    for b in s3_roots_all[short_cap].tolist():
        nc = int(ones_cnt[b])
        inv_k_b = float(inv_k_vec[b])
        k_left = k_tgt - nc
        nz = np.flatnonzero(rem_u[b] > _ZERO_SNAP_EPS)
        r_sum = float(np.sum(rem_u[b, nz]))
        c_rel, c_pn = _compress_core_1d(
            M_list[b], nz, rem_u[b, nz] / max(r_sum, 1.0e-300), k_left, rng, tol
        )
        s_idx = (
            np.concatenate([ones_total[b, :nc], c_rel.astype(np.int32)])
            if nc > 0
            else c_rel.astype(np.int32)
        )
        s_w = (
            np.concatenate([np.full(nc, inv_k_b, dtype=np.float64), c_pn * (r_sum * inv_k_b)])
            if nc > 0
            else c_pn * (r_sum * inv_k_b)
        )
        oi, ow = _pad_and_sort_output(s_idx, s_w, k_in, k_tgt)
        assert int(oi.size) <= k_tgt
        out_idx[b] = oi
        out_w[b] = ow
        ok_all[b] = True

    s3_roots = s3_roots_all[~short_cap]
    if int(s3_roots.size) == 0:
        return out_idx, out_w, ok_all

    s3_sums = np.sum(rem_u[s3_roots], axis=1)
    s3_p = rem_u[s3_roots] / np.maximum(s3_sums[:, None], 1.0e-300)
    c_idx, c_w_norm, c_ok = _compress_batch_tree_on_M(
        M_pad[s3_roots],
        s3_p,
        r_max,
        rng,
        tol,
        allow_interleaved_zeros=True,
        r_per_root=r_vec[s3_roots],
    )

    for li in np.flatnonzero(c_ok).tolist():
        b = int(s3_roots[li])
        rb = int(r_vec[b])
        cap_b = k_tgt - rb
        inv_k_b = float(inv_k_vec[b])
        s_idx = np.empty(k_tgt, dtype=np.int32)
        s_w = np.empty(k_tgt, dtype=np.float64)
        s_idx[:cap_b] = ones_total[b, :cap_b]
        s_w[:cap_b] = inv_k_b
        s_idx[cap_b:] = c_idx[li, :rb]
        s_w[cap_b:] = c_w_norm[li, :rb] * (float(s3_sums[li]) * inv_k_b)
        w_sum = float(np.sum(s_w))
        if w_sum > 0.0:
            s_w /= w_sum
        ord_f = np.argsort(-s_w, kind="stable")
        out_idx[b] = s_idx[ord_f]
        out_w[b] = s_w[ord_f]
        ok_all[b] = True

    for li in np.flatnonzero(~c_ok).tolist():
        b = int(s3_roots[li])
        if not bool(from_flight[b]):
            continue
        rb = int(r_vec[b])
        nc = int(ones_cnt[b])
        inv_k_b = float(inv_k_vec[b])
        k_left = max(rb, k_tgt - nc)
        nz = np.flatnonzero(rem_u[b] > _ZERO_SNAP_EPS)
        r_sum = float(np.sum(rem_u[b, nz]))
        c_rel, c_pn = _compress_core_1d(
            M_list[b], nz, rem_u[b, nz] / max(r_sum, 1.0e-300), k_left, rng, tol
        )
        s_idx = np.concatenate([ones_total[b, :nc], c_rel.astype(np.int32)])
        s_w = np.concatenate([np.full(nc, inv_k_b, dtype=np.float64), c_pn * (r_sum * inv_k_b)])
        oi, ow = _pad_and_sort_output(s_idx, s_w, k_in, k_tgt)
        assert int(oi.size) <= k_tgt
        out_idx[b] = oi
        out_w[b] = ow
        ok_all[b] = True

    return out_idx, out_w, ok_all


def _prepare_batch_phi(
    phi_arr: np.ndarray,
    vm: np.ndarray | None,
    tol: float,
) -> np.ndarray:
    """Validate finiteness on valid entries and prune globally constant/collinear columns."""
    d_in = int(phi_arr.shape[2])
    if d_in == 0:
        return phi_arr
    if vm is not None and not bool(np.all(vm)):
        if not bool(np.all(np.isfinite(phi_arr[vm]))):
            raise ValueError("phi must contain only finite values")
        phi_clean = np.where(vm[:, :, None], phi_arr, 0.0)
    else:
        if not bool(np.all(np.isfinite(phi_arr))):
            raise ValueError("phi must contain only finite values")
        phi_clean = phi_arr
    col_varying = np.any(np.ptp(phi_clean, axis=1) > _CONST_FEATURE_EPS, axis=0)
    phi_eff = phi_clean[:, :, col_varying] if not bool(np.all(col_varying)) else phi_clean
    return _prune_globally_collinear_cols(phi_eff, tol)


def _randomized_moment_compress_batch_prepared(
    p_norm: np.ndarray,
    has_mass: np.ndarray,
    n_act: np.ndarray,
    phi_eff: np.ndarray,
    k_tgt: int,
    gen: np.random.Generator,
    ret_m: int,
    tol: float,
    vm: np.ndarray | None,
    box_split: bool,
    *,
    rank_cap_mode: bool = False,
    het_cache: dict[int, np.ndarray] | None = None,
    rare_mask: np.ndarray | None = None,
    prefix_k: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Execute batched moment compression on pre-validated `(p_norm, phi_eff)`."""
    g_sz, k_in, d_eff = int(phi_eff.shape[0]), int(phi_eff.shape[1]), int(phi_eff.shape[2])
    out_idx = np.zeros((g_sz, k_tgt), dtype=np.int32)
    out_w = np.zeros((g_sz, k_tgt), dtype=np.float64)
    done = ~has_mass
    use_rank_cap = bool(box_split and rank_cap_mode)

    # Fast path for roots already within target support (never bypass heavy worlds in rank_cap_mode).
    if use_rank_cap:
        max_p = np.max(p_norm, axis=1)
        small_g = np.flatnonzero(has_mass & (n_act <= k_tgt) & (max_p <= 1.0 / float(k_tgt) + tol))
    else:
        small_g = np.flatnonzero(has_mass & (n_act <= k_tgt))
    for g in small_g.tolist():
        act = np.flatnonzero(p_norm[g] > _ZERO_SNAP_EPS)
        pool = np.flatnonzero(vm[g]) if vm is not None else None
        oi, ow = _pad_and_sort_output(act, p_norm[g, act], k_in, k_tgt, valid_pool=pool)
        assert int(oi.size) <= k_tgt
        out_idx[g] = oi
        out_w[g] = ow
        done[g] = True

    if box_split and ret_m == 0 and k_in > k_tgt:
        # 1. Quiet (`r_eff == 1`) roots: vectorized parallel pairwise pivotal sampling
        #    handles both full-support (`n_act == k_in`) and partial-support (`n_act < k_in`)
        #    roots without ever touching zero-probability / masked worlds.
        if d_eff == 0:
            quiet_all = np.flatnonzero(~done)
            if int(quiet_all.size) > 0:
                p_q = p_norm[quiet_all]
                if not bool(np.all(n_act[quiet_all] == k_in)):
                    p_q = np.where(p_q > _ZERO_SNAP_EPS, p_q, 0.0)
                    p_q /= np.maximum(np.sum(p_q, axis=1, keepdims=True), 1.0e-300)
                q_idx, q_w = _pivotal_sample_batch_np(p_q, k_tgt, gen)
                out_idx[quiet_all] = q_idx
                out_w[quiet_all] = q_w
                done[quiet_all] = True
        else:
            # 2. Full-support, full-rank fast paths.
            batch_g = np.flatnonzero((~done) & (n_act == k_in))
            if int(batch_g.size) > 0:
                lo_b = phi_eff[batch_g].min(axis=1, keepdims=True)
                hi_b = phi_eff[batch_g].max(axis=1, keepdims=True)
                span_b = hi_b - lo_b
                col_var_b = span_b[:, 0, :] > _CONST_FEATURE_EPS
                any_var_b = np.any(col_var_b, axis=1)
                all_var_b = np.all(col_var_b, axis=1)

                # Per-root quiet (`r_eff == 1`) inside a multi-feature batch.
                if not bool(np.all(any_var_b)):
                    quiet_g = batch_g[~any_var_b]
                    q_idx, q_w = _pivotal_sample_batch_np(p_norm[quiet_g], k_tgt, gen)
                    out_idx[quiet_g] = q_idx
                    out_w[quiet_g] = q_w
                    done[quiet_g] = True

                # Full-varying roots (`all_var_b`): batch directly at `r = d_eff + 1`, EXCEPT
                # when `rank_cap_mode=True` and `d_eff <= 6`, where per-root QR extraction in
                # Step 3 discovers rank-deficient roots (`r_true < d_eff + 1`) for tighter K_0!
                if bool(np.any(all_var_b)) and not (use_rank_cap and d_eff <= 6):
                    full_loc = np.flatnonzero(all_var_b)
                    full_g = batch_g[full_loc]
                    if d_eff + 1 == k_tgt:
                        b_idx, b_w, b_ok = _compress_batch_tree_fast(
                            p_norm[full_g], phi_eff[full_g], k_tgt, gen, tol
                        )
                        if bool(np.any(b_ok)):
                            good_g = full_g[b_ok]
                            out_idx[good_g] = b_idx[b_ok]
                            out_w[good_g] = b_w[b_ok]
                            done[good_g] = True
                    elif d_eff + 1 < k_tgt:
                        r_full = d_eff + 1
                        M_full = np.empty((int(full_g.size), k_in, r_full), dtype=np.float64)
                        M_full[:, :, 0] = 1.0
                        mid_f = 0.5 * (hi_b[full_loc] + lo_b[full_loc])
                        inv_h_f = 2.0 / span_b[full_loc]
                        np.subtract(phi_eff[full_g], mid_f, out=M_full[:, :, 1:])
                        M_full[:, :, 1:] *= inv_h_f
                        b_idx, b_w, b_ok = _compress_batch_box_split_same_r(
                            p_norm[full_g],
                            M_full,
                            k_tgt,
                            gen,
                            tol,
                            rank_cap_mode=use_rank_cap,
                        )
                        if bool(np.any(b_ok)):
                            good_g = full_g[b_ok]
                            out_idx[good_g] = b_idx[b_ok]
                            out_w[good_g] = b_w[b_ok]
                            done[good_g] = True

            # 3. Heterogeneous full-support roots: extract exact `r_eff`, band-pad Step 2.
            het_g = np.flatnonzero((~done) & (n_act == k_in))
            if int(het_g.size) > 0:
                ar_k = np.arange(k_in, dtype=np.intp)
                quiet_het: list[int] = []
                band_lo: list[tuple[int, np.ndarray]] = []
                band_hi: list[tuple[int, np.ndarray]] = []
                r_split = min(12, max(2, k_tgt // 2))
                for g in het_g.tolist():
                    if het_cache is not None and g in het_cache:
                        M_g = het_cache[g]
                    else:
                        phi_n = _normalize_features_1d(phi_eff[g])
                        d_g = int(phi_n.shape[1])
                        M_g = np.empty((d_g + 1, k_in), dtype=np.float64)
                        M_g[0, :] = 1.0
                        if d_g > 0:
                            M_g[1:, :] = phi_n.T
                            M_g = _extract_independent_rows(M_g, tol)
                        if het_cache is not None:
                            het_cache[g] = M_g
                    r_g = int(M_g.shape[0])
                    if r_g == 1:
                        quiet_het.append(g)
                    elif r_g < k_tgt:
                        if r_g <= r_split:
                            band_lo.append((g, M_g))
                        else:
                            band_hi.append((g, M_g))
                    elif r_g == k_tgt:
                        s_loc, s_w = _compress_core_1d(M_g, ar_k, p_norm[g], k_tgt, gen, tol)
                        oi, ow = _pad_and_sort_output(s_loc, s_w, k_in, k_tgt)
                        assert int(oi.size) <= k_tgt
                        out_idx[g] = oi
                        out_w[g] = ow
                        done[g] = True

                if quiet_het:
                    qg = np.asarray(quiet_het, dtype=np.intp)
                    q_idx, q_w = _pivotal_sample_batch_np(p_norm[qg], k_tgt, gen)
                    out_idx[qg] = q_idx
                    out_w[qg] = q_w
                    done[qg] = True

                for band in (band_lo, band_hi):
                    if not band:
                        continue
                    if len(band) >= 4:
                        g_ids = np.asarray([it[0] for it in band], dtype=np.intp)
                        m_list = [it[1] for it in band]
                        b_idx, b_w, b_ok = _compress_batch_box_split_hetero_band(
                            p_norm[g_ids],
                            m_list,
                            k_tgt,
                            gen,
                            tol,
                            rank_cap_mode=use_rank_cap,
                        )
                        if bool(np.any(b_ok)):
                            good_g = g_ids[b_ok]
                            out_idx[good_g] = b_idx[b_ok]
                            out_w[good_g] = b_w[b_ok]
                            done[good_g] = True
                        for li in np.flatnonzero(~b_ok).tolist():
                            g_f, M_f = band[li]
                            s_loc, s_w = _compress_box_split_1d(
                                M_f,
                                ar_k,
                                p_norm[g_f],
                                k_tgt,
                                gen,
                                tol,
                                rank_cap_mode=use_rank_cap,
                            )
                            oi, ow = _pad_and_sort_output(s_loc, s_w, k_in, k_tgt)
                            assert int(oi.size) <= k_tgt
                            out_idx[g_f] = oi
                            out_w[g_f] = ow
                            done[g_f] = True
                    else:
                        for g_f, M_f in band:
                            s_loc, s_w = _compress_box_split_1d(
                                M_f,
                                ar_k,
                                p_norm[g_f],
                                k_tgt,
                                gen,
                                tol,
                                rank_cap_mode=use_rank_cap,
                            )
                            oi, ow = _pad_and_sort_output(s_loc, s_w, k_in, k_tgt)
                            assert int(oi.size) <= k_tgt
                            out_idx[g_f] = oi
                            out_w[g_f] = ow
                            done[g_f] = True

            # 4. Partial-support (`n_act < k_in`) roots: batch quiet roots via pivotal sampling
            #    and compact homogeneous `n_act > k_tgt` groups (>= 4) into full-support sub-batches.
            part_g = np.flatnonzero((~done) & (n_act < k_in))
            if int(part_g.size) > 0:
                act_m = p_norm[part_g] > _ZERO_SNAP_EPS
                phi_p = phi_eff[part_g]
                am3 = act_m[:, :, None]
                lo_p = np.where(am3, phi_p, np.inf).min(axis=1)
                hi_p = np.where(am3, phi_p, -np.inf).max(axis=1)
                quiet_p_m = np.all((hi_p - lo_p) <= _CONST_FEATURE_EPS, axis=1)
                if bool(np.any(quiet_p_m)):
                    qg = part_g[quiet_p_m]
                    p_q = np.where(act_m[quiet_p_m], p_norm[qg], 0.0)
                    p_q /= np.maximum(np.sum(p_q, axis=1, keepdims=True), 1.0e-300)
                    q_idx, q_w = _pivotal_sample_batch_np(p_q, k_tgt, gen)
                    out_idx[qg] = q_idx
                    out_w[qg] = q_w
                    done[qg] = True
                nonq_g = part_g[(~quiet_p_m) & (n_act[part_g] > k_tgt)]
                if int(nonq_g.size) >= 4:
                    by_na: dict[int, list[int]] = {}
                    for g in nonq_g.tolist():
                        by_na.setdefault(int(n_act[g]), []).append(g)
                    for n_a, g_list in by_na.items():
                        if len(g_list) < 4:
                            continue
                        g_ids = np.asarray(g_list, dtype=np.intp)
                        b_sub = int(g_ids.size)
                        act_mat = np.empty((b_sub, n_a), dtype=np.intp)
                        for bi, g in enumerate(g_list):
                            act_mat[bi] = np.flatnonzero(p_norm[g] > _ZERO_SNAP_EPS)
                        p_sub = np.take_along_axis(p_norm[g_ids], act_mat, axis=1)
                        p_sub /= np.maximum(np.sum(p_sub, axis=1, keepdims=True), 1.0e-300)
                        phi_sub = np.take_along_axis(phi_eff[g_ids], act_mat[:, :, None], axis=1)
                        sub_idx, sub_w = _randomized_moment_compress_batch_prepared(
                            p_sub,
                            np.ones(b_sub, dtype=bool),
                            np.full(b_sub, n_a, dtype=np.intp),
                            phi_sub,
                            k_tgt,
                            gen,
                            0,
                            tol,
                            None,
                            True,
                            rank_cap_mode=use_rank_cap,
                        )
                        if int(sub_idx.shape[1]) == k_tgt:
                            out_idx[g_ids] = np.take_along_axis(act_mat, sub_idx, axis=1).astype(
                                np.int32
                            )
                            out_w[g_ids] = sub_w
                            done[g_ids] = True
    elif (not box_split) and ret_m == 0 and d_eff >= 1 and (d_eff + 1) <= k_tgt and k_in > k_tgt:
        # Legacy unbounded vectorized Hayakawa tree batch path.
        batch_g = np.flatnonzero((~done) & (n_act == k_in))
        if int(batch_g.size) > 0:
            b_idx, b_w, b_ok = _compress_batch_tree_fast(
                p_norm[batch_g], phi_eff[batch_g], k_tgt, gen, tol
            )
            if bool(np.any(b_ok)):
                good_g = batch_g[b_ok]
                out_idx[good_g] = b_idx[b_ok]
                out_w[good_g] = b_w[b_ok]
                done[good_g] = True

    # Exact per-root 1D compression for remaining roots (masked, rank-overflow, retain_top_m).
    rem_g = np.flatnonzero(~done)
    if int(rem_g.size) == 0:
        return _apply_stratified_slot_order_batch(out_idx, out_w, rare_mask, prefix_k)

    overflow_results: list[tuple[int, np.ndarray, np.ndarray]] = []
    max_len = k_tgt
    for g in rem_g.tolist():
        oi, ow = randomized_moment_compress_1d(
            p_norm[g],
            phi_eff[g],
            k_tgt,
            gen,
            retain_top_m=ret_m,
            tol=tol,
            box_split=box_split,
            rank_cap_mode=use_rank_cap,
        )
        if vm is not None and int(oi.size) == k_tgt:
            pool = np.flatnonzero(vm[g])
            if int(pool.size) > 0 and bool(np.any(~vm[g, oi])):
                nz = ow > _ZERO_SNAP_EPS
                oi, ow = _pad_and_sort_output(oi[nz], ow[nz], k_in, k_tgt, valid_pool=pool)
        max_len = max(max_len, int(oi.size))
        if int(oi.size) == k_tgt and max_len == k_tgt:
            out_idx[g] = oi
            out_w[g] = ow
        else:
            overflow_results.append((g, oi, ow))

    if max_len == k_tgt:
        for g, oi, ow in overflow_results:
            out_idx[g] = oi
            out_w[g] = ow
        return _apply_stratified_slot_order_batch(out_idx, out_w, rare_mask, prefix_k)

    wide_idx = np.zeros((g_sz, max_len), dtype=np.int32)
    wide_w = np.zeros((g_sz, max_len), dtype=np.float64)
    wide_idx[:, :k_tgt] = out_idx
    wide_w[:, :k_tgt] = out_w
    for g in range(g_sz):
        if has_mass[g]:
            wide_idx[g, k_tgt:] = wide_idx[g, 0]
    for g, oi, ow in overflow_results:
        n_s = int(oi.size)
        wide_idx[g, :n_s] = oi
        wide_w[g, :n_s] = ow
        if n_s < max_len:
            wide_idx[g, n_s:] = int(oi[0]) if n_s > 0 else 0
            wide_w[g, n_s:] = 0.0
    return _apply_stratified_slot_order_batch(wide_idx, wide_w, rare_mask, prefix_k)


def randomized_moment_compress_batch(
    p: np.ndarray,
    phi: np.ndarray,
    k_target: int,
    *,
    seed: int = 0,
    rng: np.random.Generator | None = None,
    retain_top_m: int = 0,
    tol: float = 1.0e-12,
    valid_mask: np.ndarray | None = None,
    box_split: bool = True,
    rank_cap_mode: bool = False,
    rare_mask: np.ndarray | None = None,
    prefix_k: int = 16,
    root_seeds_u64: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Batched randomized moment-preserving compression over `[G, K]` distributions.

    When `box_split=True` (default), uses integer copy splitting + vectorized
    chunked `[0, 1/k]` Tillé Cube box flight phase + Hayakawa tree core compression
    (plus exact `O(log K)`-round pivotal sampling for `r_eff == 1` quiet roots and
    identity-padded banding for heterogeneous Mahjong batches). Pass `rank_cap_mode=True`
    for Deep Report #6 §14.2 sharp `K_0 = k_target - r_eff + 1` cap guarantees. Pass
    `box_split=False` for legacy unbounded simplex-cone compression. Pass optional
    `rare_mask` (`[G, K]` bool) to apply Lean #169 lossless stratified-prefix slot
    ordering (`prefix_k` default `16`) so early prefix slices never starve rare danger worlds.

    Returns:
        `(indices, weights)` with shapes `([G, k_out], [G, k_out])` and dtypes
        `(int32, float64)` where `k_out == k_target` whenever `D <= k_target - 1`.
    """
    p_arr = np.asarray(p, dtype=np.float64)
    phi_arr = np.asarray(phi, dtype=np.float64)
    if p_arr.ndim != 2:
        raise ValueError(f"p must be 2D [G, K], got shape {p_arr.shape}")
    if phi_arr.ndim != 3 or phi_arr.shape[:2] != p_arr.shape:
        raise ValueError(f"phi must have shape ({p_arr.shape[0]}, {p_arr.shape[1]}, D)")
    g_sz, k_in = int(phi_arr.shape[0]), int(phi_arr.shape[1])
    k_tgt = int(k_target)
    if k_tgt < 1:
        raise ValueError(f"k_target must be >= 1, got {k_target}")
    ret_m = int(retain_top_m)
    if ret_m < 0:
        raise ValueError(f"retain_top_m must be >= 0, got {retain_top_m}")
    p_k = int(prefix_k)
    if p_k < 1:
        raise ValueError(f"prefix_k must be >= 1, got {prefix_k}")
    rm: np.ndarray | None = None
    if rare_mask is not None:
        rm = np.asarray(rare_mask, dtype=bool)
        if rm.shape != (g_sz, k_in):
            raise ValueError(f"rare_mask must have shape ({g_sz}, {k_in}), got {rm.shape}")

    if g_sz == 0:
        return np.zeros((0, k_tgt), dtype=np.int32), np.zeros((0, k_tgt), dtype=np.float64)
    if k_in == 0:
        return np.zeros((g_sz, k_tgt), dtype=np.int32), np.zeros((g_sz, k_tgt), dtype=np.float64)

    gen = _coerce_rng(seed if rng is None else rng)
    vm: np.ndarray | None = None
    if valid_mask is not None:
        vm = np.asarray(valid_mask, dtype=bool)
        if vm.shape != (g_sz, k_in):
            raise ValueError(f"valid_mask must have shape ({g_sz}, {k_in}), got {vm.shape}")
    rs_u64: np.ndarray | None = None
    if root_seeds_u64 is not None:
        rs_u64 = np.ascontiguousarray(root_seeds_u64, dtype=np.uint64)
        if rs_u64.ndim != 1 or int(rs_u64.shape[0]) != g_sz:
            raise ValueError(f"root_seeds_u64 must have shape ({g_sz},), got {rs_u64.shape}")

    cpp_res = _try_cpp_rank_cube_batch(
        p_arr,
        phi_arr,
        k_tgt,
        gen,
        ret_m,
        tol,
        vm,
        box_split,
        rank_cap_mode,
        rm,
        p_k,
        root_seeds_u64=rs_u64,
    )
    if cpp_res is not None:
        return cpp_res

    p_pos = np.where(np.isfinite(p_arr) & (p_arr > 0.0), p_arr, 0.0)
    if vm is not None:
        p_pos = np.where(vm, p_pos, 0.0)

    row_sums = np.sum(p_pos, axis=1)
    has_mass = row_sums > 0.0
    p_norm = np.where(has_mass[:, None], p_pos / np.maximum(row_sums[:, None], 1.0e-300), 0.0)
    n_act = np.sum(p_norm > _ZERO_SNAP_EPS, axis=1)
    phi_eff = _prepare_batch_phi(phi_arr, vm, tol)
    if rs_u64 is not None:
        out_idx_r = np.zeros((g_sz, k_tgt), dtype=np.int32)
        out_w_r = np.zeros((g_sz, k_tgt), dtype=np.float64)
        for g in range(g_sz):
            sl_g = slice(g, g + 1)
            gen_g = np.random.default_rng(int(rs_u64[g]))
            oi_g, ow_g = _randomized_moment_compress_batch_prepared(
                p_norm[sl_g],
                has_mass[sl_g],
                n_act[sl_g],
                phi_eff[sl_g],
                k_tgt,
                gen_g,
                ret_m,
                tol,
                None if vm is None else vm[sl_g],
                box_split,
                rank_cap_mode=rank_cap_mode,
                rare_mask=None if rm is None else rm[sl_g],
                prefix_k=p_k,
            )
            out_idx_r[g] = oi_g[0]
            out_w_r[g] = ow_g[0]
        return out_idx_r, out_w_r
    return _randomized_moment_compress_batch_prepared(
        p_norm,
        has_mass,
        n_act,
        phi_eff,
        k_tgt,
        gen,
        ret_m,
        tol,
        vm,
        box_split,
        rank_cap_mode=rank_cap_mode,
        rare_mask=rm,
        prefix_k=p_k,
    )


def _coerce_shortlist_faces(
    shortlist_tile_faces: np.ndarray | Sequence[Sequence[int] | np.ndarray],
    g_sz: int,
    *,
    max_m: int | None = _MAX_SHORTLIST,
) -> np.ndarray:
    """Coerce `shortlist_tile_faces` to `[G, M]` int32 (`-1` for non-discard/pad)."""
    if isinstance(shortlist_tile_faces, np.ndarray):
        arr = np.asarray(shortlist_tile_faces, dtype=np.int32)
        if arr.ndim == 1:
            if arr.shape[0] != g_sz:
                raise ValueError(f"1D shortlist_tile_faces length {arr.shape[0]} != G={g_sz}")
            return arr[:, None]
        if arr.ndim != 2 or arr.shape[0] != g_sz:
            raise ValueError(f"shortlist_tile_faces must have shape ({g_sz}, M), got {arr.shape}")
        sliced = arr if max_m is None else arr[:, :max_m]
        return np.ascontiguousarray(sliced, dtype=np.int32)

    if len(shortlist_tile_faces) != g_sz:
        raise ValueError(f"shortlist_tile_faces length {len(shortlist_tile_faces)} != G={g_sz}")
    raw_max = max((len(row) for row in shortlist_tile_faces), default=0)
    m_max = raw_max if max_m is None else min(max_m, raw_max)
    out = np.full((g_sz, m_max), -1, dtype=np.int32)
    for g, row in enumerate(shortlist_tile_faces):
        r_arr = np.asarray(row, dtype=np.int32).reshape(-1)
        m_take = min(m_max, int(r_arr.size))
        if m_take > 0:
            out[g, :m_take] = r_arr[:m_take]
    return out


def _normalize_dealin_loss_per_shortlist(
    dealin_pts_or_tier: np.ndarray,
    faces: np.ndarray,
    valid_f: np.ndarray,
    g_sz: int,
    k_sz: int,
    m_sz: int,
) -> np.ndarray:
    """Map `dealin_pts_or_tier` (`[G, K, M]`, `[G, K, 34]`, or `[G, K, 3, 34]`) to `[G, K, M]` in `[0, 1]`."""
    d_arr = np.asarray(dealin_pts_or_tier, dtype=np.float64)
    safe_f = np.where(valid_f, faces, 0).astype(np.intp)
    if d_arr.ndim == 3 and d_arr.shape[:2] == (g_sz, k_sz) and d_arr.shape[2] == m_sz:
        raw = d_arr
    elif d_arr.ndim == 3 and d_arr.shape == (g_sz, k_sz, 34):
        raw = np.take_along_axis(d_arr, safe_f[:, None, :], axis=2)
    elif d_arr.ndim == 4 and d_arr.shape == (g_sz, k_sz, 3, 34):
        per_face = np.max(d_arr, axis=2)
        raw = np.take_along_axis(per_face, safe_f[:, None, :], axis=2)
    else:
        raise ValueError(
            f"dealin_pts_or_tier must have shape ({g_sz}, {k_sz}, {m_sz}), "
            f"({g_sz}, {k_sz}, 34), or ({g_sz}, {k_sz}, 3, 34); got {d_arr.shape}"
        )

    raw = np.where(valid_f[:, None, :] & np.isfinite(raw), np.maximum(raw, 0.0), 0.0)
    mx = float(np.max(raw)) if raw.size > 0 else 0.0
    if mx <= 1.0:
        return raw
    if mx <= 3.0:
        return np.clip(raw / 3.0, 0.0, 1.0)
    return np.clip(raw / 16000.0, 0.0, 1.0)


def build_mahjong_compression_features_np(
    worlds_4x37: np.ndarray,
    phys_u32: np.ndarray,
    tok_h: np.ndarray,
    shortlist_tile_faces: np.ndarray | Sequence[Sequence[int] | np.ndarray],
    *,
    dealin_pts_or_tier: np.ndarray | None = None,
    max_features: int = 31,
    drop_constant: bool = True,
) -> np.ndarray:
    """Build bounded `[0, 1]` decision-relevant Mahjong features `[G, K, D]` (`D <= max_features`).

    Zero rollouts and zero extra neural-network calls; consumes already-computed
    `worlds_4x37 [G, K, 4, 37]`, `phys_u32 [G, K, 3, 4]`, `tok_h [G, 39, W]`, and
    shortlisted discard faces `[G, M]` (`M <= 4`):
      1. Per-shortlist discard (`m = 0..M-1`, up to `M=4`):
         `any_legal_ron(m)`, `hv_legal_ron(m)` (or normalized `dealin_pts_or_tier`),
         `dealer_legal_ron(m)`.
      2. Per-opponent (`o = 0..2`):
         `opp_is_tenpai(o)`, `opp_has_legal_ron(o)`, `opp_dora_plus_red(o) / 8.0`,
         `opp_wait_live(o) / 12.0`.
      3. Global / offensive availability:
         `hero_shortlist_live_wall_count(m) / 4.0` (`m = 0..M-1`),
         `any_opp_hv_ron_overall`, `multi_opp_tenpai_count / 3.0`,
         `hero_wait_wall_frac`.

    When `drop_constant=True`, columns constant across `K` on every root are dropped
    to shrink `D` (per-root constant columns are also pruned inside 1D compression).
    """
    w = np.asarray(worlds_4x37, dtype=np.uint8)
    if w.ndim != 4 or w.shape[2:] != (4, 37):
        raise ValueError(f"worlds_4x37 must have shape (G, K, 4, 37), got {w.shape}")
    g_sz, k_sz = int(w.shape[0]), int(w.shape[1])

    p_u = np.asarray(phys_u32, dtype=np.uint32)
    if p_u.shape != (g_sz, k_sz, 3, 4):
        raise ValueError(f"phys_u32 must have shape ({g_sz}, {k_sz}, 3, 4), got {p_u.shape}")

    tok = np.asarray(tok_h)
    if tok.ndim >= 1 and int(tok.shape[0]) != g_sz:
        raise ValueError(f"tok_h leading dim {tok.shape[0]} != G={g_sz}")

    max_f = max(0, int(max_features))
    faces = _coerce_shortlist_faces(shortlist_tile_faces, g_sz)
    m_sz = int(faces.shape[1])
    if g_sz == 0 or k_sz == 0 or max_f == 0:
        return np.zeros((g_sz, k_sz, 0), dtype=np.float64)

    w1 = p_u[:, :, :, 1].astype(np.uint64)
    w2 = p_u[:, :, :, 2]
    w3 = p_u[:, :, :, 3]
    lr_hi = ((w2 >> np.uint32(2)) & np.uint32(3)).astype(np.uint64)
    legal_ron_64 = w1 | (lr_hi << np.uint64(32))

    opp_tenpai = ((w2 >> np.uint32(4)) & np.uint32(1)) != 0
    opp_has_lr = legal_ron_64 != np.uint64(0)
    opp_wait_live = ((w2 >> np.uint32(16)) & np.uint32(0xFF)).astype(np.float64)
    opp_dora_red = (w2 >> np.uint32(24)) & np.uint32(0xFF)
    opp_hv = (opp_dora_red >= np.uint32(3)) | ((w3 & np.uint32(3)) >= np.uint32(3))

    w_tok = int(tok.shape[-1]) if (tok.ndim == 3 and int(tok.shape[1]) >= 38) else 0
    if w_tok > _TOK_SEAT_COL_IS_DEALER:
        opp_is_dealer = _bf16_u16_to_f32(tok[:, _TOK_OPP_SEAT_SLICE, _TOK_SEAT_COL_IS_DEALER]) > 0.5
    else:
        opp_is_dealer = np.zeros((g_sz, 3), dtype=bool)

    if tok.ndim == 3 and int(tok.shape[1]) >= 34 and int(tok.shape[2]) > _TOK_TILE_COL_IS_OWN_WAIT:
        own_wait = _bf16_u16_to_f32(tok[:, 0:34, _TOK_TILE_COL_IS_OWN_WAIT]) > 0.5
        if int(tok.shape[2]) > _TOK_TILE_COL_IS_EFFECTIVE:
            eff_wait = _bf16_u16_to_f32(tok[:, 0:34, _TOK_TILE_COL_IS_EFFECTIVE]) > 0.5
            has_own = np.any(own_wait, axis=1, keepdims=True)
            hero_wait_mask = np.where(has_own, own_wait, eff_wait)
        else:
            hero_wait_mask = own_wait
    else:
        hero_wait_mask = np.zeros((g_sz, 34), dtype=bool)

    # Wall and total hidden counts per 34 tile faces in uint16 (avoids 40MB float64 cast).
    wall_34 = w[:, :, 3, :34].astype(np.uint16, copy=True)
    wall_34[:, :, 4] += w[:, :, 3, 34]
    wall_34[:, :, 13] += w[:, :, 3, 35]
    wall_34[:, :, 22] += w[:, :, 3, 36]

    tot_34 = np.sum(w[:, :, :, :34], axis=2, dtype=np.uint16)
    tot_34[:, :, 4] += np.sum(w[:, :, :, 34], axis=2, dtype=np.uint16)
    tot_34[:, :, 13] += np.sum(w[:, :, :, 35], axis=2, dtype=np.uint16)
    tot_34[:, :, 22] += np.sum(w[:, :, :, 36], axis=2, dtype=np.uint16)

    blocks: list[np.ndarray] = []

    valid_f = (faces >= 0) & (faces < 34)
    if m_sz > 0:
        safe_f_u64 = np.where(valid_f, faces, 0).astype(np.uint64)
        bit_m = np.where(valid_f, np.uint64(1) << safe_f_u64, np.uint64(0))
        ron_hit = (legal_ron_64[:, :, :, None] & bit_m[:, None, None, :]) != 0

        any_lr_m = np.any(ron_hit, axis=2).astype(np.float64)
        if dealin_pts_or_tier is not None:
            hv_lr_m = _normalize_dealin_loss_per_shortlist(
                dealin_pts_or_tier, faces, valid_f, g_sz, k_sz, m_sz
            )
        else:
            hv_lr_m = np.any(ron_hit & opp_hv[:, :, :, None], axis=2).astype(np.float64)
        dlr_lr_m = np.any(ron_hit & opp_is_dealer[:, None, :, None], axis=2).astype(np.float64)
        blocks.extend([any_lr_m, hv_lr_m, dlr_lr_m])

    # Per-opponent physics (12 features).
    blocks.extend(
        [
            opp_tenpai.astype(np.float64),
            opp_has_lr.astype(np.float64),
            np.clip(opp_dora_red.astype(np.float64) * 0.125, 0.0, 1.0),
            np.clip(opp_wait_live / 12.0, 0.0, 1.0),
        ]
    )

    # Offensive / global availability (M + 3 features).
    if m_sz > 0:
        safe_f_idx = np.where(valid_f, faces, 0).astype(np.intp)
        shortlist_wall = np.take_along_axis(wall_34, safe_f_idx[:, None, :], axis=2).astype(
            np.float64
        )
        shortlist_wall = np.where(
            valid_f[:, None, :], np.clip(shortlist_wall * 0.25, 0.0, 1.0), 0.0
        )
        blocks.append(shortlist_wall)

    any_hv_overall = np.any(opp_has_lr & opp_hv, axis=2).astype(np.float64)[:, :, None]
    multi_tenpai = (np.sum(opp_tenpai, axis=2, dtype=np.float64) / 3.0)[:, :, None]

    wait_u16 = hero_wait_mask.astype(np.uint16)
    w_in_wall = np.sum(wall_34 * wait_u16[:, None, :], axis=2, dtype=np.float64)
    w_in_tot = np.sum(tot_34 * wait_u16[:, None, :], axis=2, dtype=np.float64)
    hero_wait_frac = np.where(
        w_in_tot > 0.0,
        np.clip(w_in_wall / np.maximum(w_in_tot, 1.0), 0.0, 1.0),
        0.0,
    )[:, :, None]
    blocks.extend([any_hv_overall, multi_tenpai, hero_wait_frac])

    feats = np.concatenate(blocks, axis=2)
    if feats.shape[2] > max_f:
        feats = feats[:, :, :max_f]
    if drop_constant and feats.shape[2] > 0:
        varying = np.any(np.ptp(feats, axis=1) > _CONST_FEATURE_EPS, axis=0)
        feats = feats[:, :, varying]
    return np.ascontiguousarray(feats, dtype=np.float64)


def _soft_placement_utility_np(
    scores_4: np.ndarray,
    round_prog: np.ndarray,
    payoff: np.ndarray,
) -> np.ndarray:
    """Compute smooth Hero (`seat 0`) placement utility via pairwise logistic rank probabilities.

    For each opponent `j in {1, 2, 3}`, models `p_j = sigmoid((s_j - s_0) / sigma(round_prog))`
    and aggregates exact Poisson-binomial rank probabilities `P(rank = 0..3)` against `payoff`.
    The temperature `sigma = 1500 + 4500 * (1 - clip(round_prog, 0, 1))` sharpens toward Oorasu,
    capturing Avoid4 placement-cliff sensitivity (Deep Report #6 §13.3).
    """
    prog = np.clip(round_prog, 0.0, 1.0)
    sigma = 1500.0 + 4500.0 * (1.0 - prog)
    diff = (scores_4[..., 1:] - scores_4[..., 0:1]) / sigma[..., None]
    z = np.exp(-np.abs(diff))
    p = np.where(diff >= 0.0, 1.0, z) / (1.0 + z)
    q = 1.0 - p
    p1, p2, p3 = p[..., 0], p[..., 1], p[..., 2]
    q1, q2, q3 = q[..., 0], q[..., 1], q[..., 2]
    r0 = q1 * q2 * q3
    r1 = p1 * q2 * q3 + q1 * p2 * q3 + q1 * q2 * p3
    r2 = p1 * p2 * q3 + p1 * q2 * p3 + q1 * p2 * p3
    r3 = p1 * p2 * p3
    return payoff[0] * r0 + payoff[1] * r1 + payoff[2] * r2 + payoff[3] * r3


def compute_per_action_settlement_control_np(
    phys_u32: np.ndarray,
    tok_h: np.ndarray,
    shortlist_tile_faces: np.ndarray | Sequence[Sequence[int] | np.ndarray],
    *,
    payoff: Sequence[float] | np.ndarray | None = _DEFAULT_ARENA_PAYOFF,
    per_world_ron_du: np.ndarray | None = None,
) -> np.ndarray:
    """Compute cheap 1-step legal-Ron settlement control `C_a(H_j)` (`[G, K, M]` f64).

    Implements the finite-bank paired settlement control variate from Deep Report #6 §13.1
    and Lean Theorem #115 (`finite_bank_paired_settlement_residual_unbiased`), returning
    immediate 1-step placement utility deltas in the exact `u4_payoff` units of full-kyoku
    rollout returns `Y_a(H_j)` (defaulting to Arena `(1.0, 0.6, 0.0, -1.2)`).

    - When `per_world_ron_du` (`[G, K, M]`) is provided, validates and returns it directly.
    - Otherwise computes exact vectorized post-Ron 4-player score transfers (multi-ron with
      turn-order atamahane for honba/kyotaku, dealer 6x vs non-dealer 4x ceil-100 payment)
      from `phys_u32 [G, K, 3, 4]` and `tok_h [G, 39, 128]` and maps to smooth placement
      utility delta `1_{any_ron(m)} * (U_soft(sc_post, round_prog) - U_soft(sc_root, round_prog))`.
    - Invalid/padded tile faces (`< 0` or `>= 34`) map cleanly to `0.0`.
    """
    p_u = np.asarray(phys_u32, dtype=np.uint32)
    if p_u.ndim != 4 or p_u.shape[2:] != (3, 4):
        raise ValueError(f"phys_u32 must have shape (G, K, 3, 4), got {p_u.shape}")
    g_sz, k_sz = int(p_u.shape[0]), int(p_u.shape[1])

    tok = np.asarray(tok_h)
    if tok.ndim >= 1 and int(tok.shape[0]) != g_sz:
        raise ValueError(f"tok_h leading dim {tok.shape[0]} != G={g_sz}")

    pay_src = _DEFAULT_ARENA_PAYOFF if payoff is None else payoff
    pay = np.asarray(pay_src, dtype=np.float64)
    if pay.shape != (4,) or not bool(np.all(np.isfinite(pay))):
        raise ValueError(f"payoff must be 4 finite floats, got {payoff}")

    faces = _coerce_shortlist_faces(shortlist_tile_faces, g_sz, max_m=None)
    m_sz = int(faces.shape[1])

    if per_world_ron_du is not None:
        ctrl_in = np.asarray(per_world_ron_du, dtype=np.float64)
        if ctrl_in.ndim != 3 or ctrl_in.shape != (g_sz, k_sz, m_sz):
            raise ValueError(
                f"per_world_ron_du must have shape ({g_sz}, {k_sz}, {m_sz}), got {ctrl_in.shape}"
            )
        if not bool(np.all(np.isfinite(ctrl_in))):
            raise ValueError("per_world_ron_du must contain only finite values")
        return np.ascontiguousarray(ctrl_in, dtype=np.float64)

    if m_sz == 0 or g_sz == 0 or k_sz == 0:
        return np.zeros((g_sz, k_sz, m_sz), dtype=np.float64)

    tok_rows = int(tok.shape[1]) if tok.ndim == 3 else 0
    tok_cols = int(tok.shape[2]) if tok.ndim == 3 else 0
    if tok_rows >= 38 and tok_cols > _TOK_SEAT_COL_SCORE:
        scores_4 = (
            _bf16_u16_to_f32(tok[:, _TOK_ALL_SEAT_SLICE, _TOK_SEAT_COL_SCORE]).astype(np.float64)
            * 100000.0
        )
    else:
        scores_4 = np.full((g_sz, 4), 25000.0, dtype=np.float64)
    if tok_rows >= 38 and tok_cols > _TOK_SEAT_COL_IS_DEALER:
        opp_is_dealer = _bf16_u16_to_f32(tok[:, _TOK_OPP_SEAT_SLICE, _TOK_SEAT_COL_IS_DEALER]) > 0.5
    else:
        opp_is_dealer = np.zeros((g_sz, 3), dtype=bool)
    if tok_rows > _TOK_MATCH_ROW and tok_cols > _TOK_MATCH_COL_HONBA:
        honba = np.rint(
            np.maximum(
                _bf16_u16_to_f32(tok[:, _TOK_MATCH_ROW, _TOK_MATCH_COL_HONBA]).astype(np.float64)
                * 8.0,
                0.0,
            )
        )
    else:
        honba = np.zeros((g_sz,), dtype=np.float64)
    if tok_rows > _TOK_MATCH_ROW and tok_cols > _TOK_MATCH_COL_KYOTAKU:
        kyotaku = np.rint(
            np.maximum(
                _bf16_u16_to_f32(tok[:, _TOK_MATCH_ROW, _TOK_MATCH_COL_KYOTAKU]).astype(np.float64)
                * 4.0,
                0.0,
            )
        )
    else:
        kyotaku = np.zeros((g_sz,), dtype=np.float64)
    if tok_rows > _TOK_MATCH_ROW and tok_cols > _TOK_MATCH_COL_ROUND_PROG:
        round_prog = np.clip(
            _bf16_u16_to_f32(tok[:, _TOK_MATCH_ROW, _TOK_MATCH_COL_ROUND_PROG]).astype(np.float64),
            0.0,
            1.0,
        )
    else:
        round_prog = np.full((g_sz,), 0.5, dtype=np.float64)

    w1 = p_u[:, :, :, 1].astype(np.uint64)
    w2 = p_u[:, :, :, 2]
    w3 = p_u[:, :, :, 3]
    lr_hi = ((w2 >> np.uint32(2)) & np.uint32(3)).astype(np.uint64)
    legal_ron_64 = w1 | (lr_hi << np.uint64(32))
    bp_i64 = ((w3 >> np.uint32(14)) & np.uint32(0x3FF)).astype(np.int64) * 10
    mult_i64 = np.where(opp_is_dealer[:, None, :], 6, 4).astype(np.int64)
    ron_pts = (((bp_i64 * mult_i64 + 99) // 100) * 100).astype(np.float64)

    valid_f = (faces >= 0) & (faces < 34)
    safe_f_u64 = np.where(valid_f, faces, 0).astype(np.uint64)
    bit_m = np.where(valid_f, np.uint64(1) << safe_f_u64, np.uint64(0))
    ron_hit = (legal_ron_64[:, :, :, None] & bit_m[:, None, None, :]) != 0
    any_ron = np.any(ron_hit, axis=2)

    # Turn-order atamahane (`o = 0, 1, 2` = shimocha, toimen, kamicha) for honba + kyotaku.
    fr0 = ron_hit[:, :, 0, :]
    fr1 = ron_hit[:, :, 1, :] & (~fr0)
    fr2 = ron_hit[:, :, 2, :] & (~fr0) & (~ron_hit[:, :, 1, :])
    first_ron = np.stack((fr0, fr1, fr2), axis=2)

    honba_pts = (honba * 300.0)[:, None, None]
    kyo_pts = (kyotaku * 1000.0)[:, None, None]
    opp_base_gain = np.where(ron_hit, ron_pts[:, :, :, None], 0.0)
    hero_pay = np.sum(opp_base_gain, axis=2) + np.where(any_ron, honba_pts, 0.0)
    opp_gain = opp_base_gain + np.where(
        first_ron, honba_pts[:, :, None, :] + kyo_pts[:, :, None, :], 0.0
    )

    sc_post = np.empty((g_sz, k_sz, m_sz, 4), dtype=np.float64)
    sc_post[:, :, :, 0] = scores_4[:, None, None, 0] - hero_pay
    sc_post[:, :, :, 1:] = scores_4[:, None, None, 1:] + np.swapaxes(opp_gain, 2, 3)

    u_root = _soft_placement_utility_np(scores_4, round_prog, pay)
    u_post = _soft_placement_utility_np(sc_post, round_prog[:, None, None], pay)
    return np.ascontiguousarray(
        np.where(any_ron, u_post - u_root[:, None, None], 0.0), dtype=np.float64
    )


def build_action_diff_compression_features_np(
    phys_u32: np.ndarray,
    tok_h: np.ndarray,
    shortlist_tile_faces: np.ndarray | Sequence[Sequence[int] | np.ndarray],
    *,
    payoff: Sequence[float] | np.ndarray | None = _DEFAULT_ARENA_PAYOFF,
    per_world_ron_du: np.ndarray | None = None,
    incumbent_col: int = 0,
    has_non_discard: np.ndarray | Sequence[bool] | bool | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build cheap settlement placement control differences `C_{ab}(H)` (Deep Report #6 §13 & §14.5).

    Defaults to Arena `(1.0, 0.6, 0.0, -1.2)` (exact affine equivalent of PL120
    `(90, 50, -10, -130)`, matching `payoff_vector("arena")`, Lean Theorem #115).

    Returns `(phi_diff [G, K, D_diff] f64, ctrl_all [G, K, M] f64)`:
      - Delegates `ctrl_all` directly to `compute_per_action_settlement_control_np`.
      - Forms paired control differences `phi_diff[..., j] = ctrl_all[..., c] - ctrl_all[..., inc]`
        for every `c != incumbent_col` (`M=4 -> 3` cols, rank `<= 4`; `M=2 -> 1` col, rank `<= 2`).
      - When `has_non_discard` marks a root mixing discard and non-discard actions whose
        `shortlist_tile_faces` row has no `-1` pad column, appends the `0 - C_inc` control
        column for those roots (zero-padded on non-mixed roots; omitted with bit-exact parity
        when all shortlist actions are discards).
    """
    ctrl_all = compute_per_action_settlement_control_np(
        phys_u32,
        tok_h,
        shortlist_tile_faces,
        payoff=payoff,
        per_world_ron_du=per_world_ron_du,
    )
    g_sz, k_sz, m_sz = int(ctrl_all.shape[0]), int(ctrl_all.shape[1]), int(ctrl_all.shape[2])
    if m_sz == 0:
        return np.zeros((g_sz, k_sz, 0), dtype=np.float64), ctrl_all
    inc = int(incumbent_col)
    if not (0 <= inc < m_sz):
        raise ValueError(f"incumbent_col {incumbent_col} out of range for M={m_sz}")
    other_cols = [c for c in range(m_sz) if c != inc]

    need_zero: np.ndarray | None = None
    if has_non_discard is not None and g_sz > 0:
        if isinstance(has_non_discard, (bool, np.bool_)):
            mix_mask = np.full((g_sz,), bool(has_non_discard), dtype=bool)
        else:
            mix_mask = np.asarray(has_non_discard, dtype=bool)
            if mix_mask.shape != (g_sz,):
                raise ValueError(
                    f"has_non_discard must be a bool or shape ({g_sz},), got {mix_mask.shape}"
                )
        if bool(np.any(mix_mask)):
            faces = _coerce_shortlist_faces(shortlist_tile_faces, g_sz, max_m=None)
            inc_valid = (faces[:, inc] >= 0) & (faces[:, inc] < 34)
            has_pad_other = (
                np.any((faces[:, other_cols] < 0) | (faces[:, other_cols] >= 34), axis=1)
                if other_cols
                else np.zeros((g_sz,), dtype=bool)
            )
            nz = mix_mask & inc_valid & (~has_pad_other)
            if bool(np.any(nz)):
                need_zero = nz

    if not other_cols:
        if need_zero is None:
            return np.zeros((g_sz, k_sz, 0), dtype=np.float64), ctrl_all
        zero_diff = np.where(need_zero[:, None], -ctrl_all[:, :, inc], 0.0)[:, :, None]
        return np.ascontiguousarray(zero_diff, dtype=np.float64), ctrl_all

    phi_diff = ctrl_all[:, :, other_cols] - ctrl_all[:, :, inc : inc + 1]
    if need_zero is not None:
        zero_diff = np.where(need_zero[:, None], -ctrl_all[:, :, inc], 0.0)[:, :, None]
        phi_diff = np.concatenate((phi_diff, zero_diff), axis=-1)
    return np.ascontiguousarray(phi_diff, dtype=np.float64), ctrl_all


def compress_worlds_two_stage_np(
    worlds: np.ndarray,
    wv: np.ndarray,
    log_w: np.ndarray,
    phi: np.ndarray,
    k_stage0: int = 32,
    k_stage1: int = 32,
    seed: int = 0,
    *,
    temp: float = 1.0,
    retain_top_m: int = 0,
    tol: float = 1.0e-12,
    extra_arrays: Sequence[np.ndarray] | None = None,
    box_split: bool = True,
    rank_cap_mode: bool = False,
    phi_stage1: np.ndarray | None = None,
    stage0_only: bool = False,
    rare_mask: np.ndarray | None = None,
    prefix_k: int = 16,
    root_seeds_u64: np.ndarray | None = None,
) -> TwoStageCompressionResult:
    """Produce two independent randomized moment-preserving compressions (`Stage 0` + `Stage 1`).

    Matches Deep Report #3 §2's `192 -> 32 + 32` architecture: Stage 0 screens all `M`
    candidates on `(idx_stage0, w_stage0)` and Stage 1 evaluates surviving candidates on
    an independent moment-preserving draw `(idx_stage1, w_stage1)`, eliminating Stage-0
    winner's curse while preserving every feature moment in `phi` (and optionally a distinct
    `phi_stage1` for the 2-survivor stage) pathwise on both stages.

    When `stage0_only=True`, skips the Stage-1 compression pass and populates Stage-1 outputs
    as placeholders (copied from Stage 0 when `k_stage1 == k_stage0`, zeros otherwise); used
    by `rank_cube` + `seq_halving` where Stage 1 is immediately overwritten by survivor-pair
    recompression.

    When `rare_mask` (`[G, K_prop]` bool) is provided, applies Lean #169 lossless
    stratified-prefix slot ordering (`prefix_k` default `16`) to both stages before gathering
    `worlds`, `wv`, and `extra_arrays`, ensuring prefix/early-stop slices never starve rare
    danger worlds.

    Preserves arbitrary trailing payload shapes and dtypes on `worlds` and every array
    in `extra_arrays` (matching `infonce_systematic_resample_np`).
    """
    w_in = np.asarray(worlds)
    if w_in.ndim < 2:
        raise ValueError(f"worlds must have ndim >= 2, got shape {w_in.shape}")
    g_sz, k_prop = int(w_in.shape[0]), int(w_in.shape[1])

    wv_in = np.asarray(wv, dtype=np.uint8)
    lw_in = np.asarray(log_w, dtype=np.float64)
    phi_in = np.asarray(phi, dtype=np.float64)
    if wv_in.shape != (g_sz, k_prop):
        raise ValueError(f"wv must have shape ({g_sz}, {k_prop}), got {wv_in.shape}")
    if lw_in.shape != (g_sz, k_prop):
        raise ValueError(f"log_w must have shape ({g_sz}, {k_prop}), got {lw_in.shape}")
    if phi_in.ndim != 3 or phi_in.shape[:2] != (g_sz, k_prop):
        raise ValueError(f"phi must have shape ({g_sz}, {k_prop}, D), got {phi_in.shape}")

    p_k = int(prefix_k)
    if p_k < 1:
        raise ValueError(f"prefix_k must be >= 1, got {prefix_k}")
    rm: np.ndarray | None = None
    if rare_mask is not None:
        rm = np.asarray(rare_mask, dtype=bool)
        if rm.shape != (g_sz, k_prop):
            raise ValueError(f"rare_mask must have shape ({g_sz}, {k_prop}), got {rm.shape}")

    phi1_in: np.ndarray | None = None
    if phi_stage1 is not None:
        phi1_in = np.asarray(phi_stage1, dtype=np.float64)
        if phi1_in.ndim != 3 or phi1_in.shape[:2] != (g_sz, k_prop):
            raise ValueError(
                f"phi_stage1 must have shape ({g_sz}, {k_prop}, D), got {phi1_in.shape}"
            )

    extras: tuple[np.ndarray, ...] = ()
    if extra_arrays is not None:
        extras = tuple(np.asarray(arr) for arr in extra_arrays)
        for i, arr in enumerate(extras):
            if arr.ndim < 2 or arr.shape[:2] != (g_sz, k_prop):
                raise ValueError(
                    f"extra_arrays[{i}] must have leading shape ({g_sz}, {k_prop}), got {arr.shape}"
                )

    k0, k1 = max(1, int(k_stage0)), max(1, int(k_stage1))
    if g_sz == 0 or k_prop == 0:
        z_i0 = np.zeros((g_sz, k0), dtype=np.int32)
        z_w0 = np.zeros((g_sz, k0), dtype=np.float64)
        z_wo0 = np.zeros((g_sz, k0, *w_in.shape[2:]), dtype=w_in.dtype)
        z_wv0 = np.zeros((g_sz, k0), dtype=np.uint8)
        z_i1 = np.zeros((g_sz, k1), dtype=np.int32)
        z_w1 = np.zeros((g_sz, k1), dtype=np.float64)
        z_wo1 = np.zeros((g_sz, k1, *w_in.shape[2:]), dtype=w_in.dtype)
        z_wv1 = np.zeros((g_sz, k1), dtype=np.uint8)
        e0 = tuple(np.zeros((g_sz, k0, *a.shape[2:]), dtype=a.dtype) for a in extras)
        e1 = tuple(np.zeros((g_sz, k1, *a.shape[2:]), dtype=a.dtype) for a in extras)
        return TwoStageCompressionResult(
            idx_stage0=z_i0,
            w_stage0=z_w0,
            worlds_stage0=z_wo0,
            wv_stage0=z_wv0,
            idx_stage1=z_i1,
            w_stage1=z_w1,
            worlds_stage1=z_wo1,
            wv_stage1=z_wv1,
            ess_frac=np.zeros((g_sz,), dtype=np.float32),
            extra_stage0=e0,
            extra_stage1=e1,
        )

    valid = (wv_in > 0) & np.isfinite(lw_in)
    n_v = np.sum(valid, axis=1)
    has_valid = n_v > 0
    inv_temp = 1.0 / max(float(temp), 1.0e-6)
    with np.errstate(invalid="ignore", over="ignore"):
        scaled = np.where(valid, lw_in * inv_temp, -np.inf)
        mx_raw = np.max(scaled, axis=1, keepdims=True)
        mx = np.where(has_valid[:, None] & np.isfinite(mx_raw), mx_raw, 0.0)
        diff = np.where(valid, scaled - mx, -700.0)
        ex = np.where(valid, np.exp(np.clip(diff, -700.0, 0.0)), 0.0)
    se = np.sum(ex, axis=1, keepdims=True)
    p_soft = np.where(valid & (se > 1.0e-300), ex / np.maximum(se, 1.0e-300), 0.0)
    p_eff = np.where(
        has_valid[:, None] & (se <= 1.0e-300),
        np.where(valid, 1.0 / np.maximum(n_v[:, None], 1), 0.0),
        p_soft,
    )
    sum_p2 = np.maximum(np.sum(p_eff * p_eff, axis=1), 1.0e-300)
    ess_f = np.where(has_valid, (1.0 / sum_p2) / np.maximum(n_v, 1), 0.0).astype(np.float32)

    ss0, ss1 = np.random.SeedSequence(int(seed) & ((1 << 64) - 1)).spawn(2)
    rng0, rng1 = np.random.default_rng(ss0), np.random.default_rng(ss1)

    ret_m = int(retain_top_m)
    if ret_m < 0:
        raise ValueError(f"retain_top_m must be >= 0, got {retain_top_m}")
    # Pre-validate and prune `phi` once when shared across both stages.
    row_sums = np.sum(p_eff, axis=1)
    has_mass = row_sums > 0.0
    p_norm = np.where(has_mass[:, None], p_eff / np.maximum(row_sums[:, None], 1.0e-300), 0.0)
    n_act = np.sum(p_norm > _ZERO_SNAP_EPS, axis=1)

    rs0_u64: np.ndarray | None = None
    rs1_u64: np.ndarray | None = None
    if root_seeds_u64 is not None:
        rs0_u64 = np.ascontiguousarray(root_seeds_u64, dtype=np.uint64)
        if rs0_u64.ndim != 1 or int(rs0_u64.shape[0]) != g_sz:
            raise ValueError(f"root_seeds_u64 must have shape ({g_sz},), got {rs0_u64.shape}")
        rs1_u64 = np.ascontiguousarray(rs0_u64 ^ np.uint64(0x9E3779B97F4A7C15), dtype=np.uint64)

    cpp0 = _try_cpp_rank_cube_batch(
        p_norm,
        phi_in,
        k0,
        rng0,
        ret_m,
        tol,
        valid,
        box_split,
        rank_cap_mode,
        rm,
        p_k,
        root_seeds_u64=rs0_u64,
    )
    phi_eff0: np.ndarray | None = None
    het_cache0: dict[int, np.ndarray] | None = None
    if cpp0 is not None:
        idx0, w0 = cpp0
    elif rs0_u64 is not None:
        phi_eff0 = _prepare_batch_phi(phi_in, valid, tol)
        idx0 = np.zeros((g_sz, k0), dtype=np.int32)
        w0 = np.zeros((g_sz, k0), dtype=np.float64)
        for g in range(g_sz):
            sl_g = slice(g, g + 1)
            oi_g, ow_g = _randomized_moment_compress_batch_prepared(
                p_norm[sl_g],
                has_mass[sl_g],
                n_act[sl_g],
                phi_eff0[sl_g],
                k0,
                np.random.default_rng(int(rs0_u64[g])),
                ret_m,
                tol,
                valid[sl_g],
                box_split,
                rank_cap_mode=rank_cap_mode,
                rare_mask=None if rm is None else rm[sl_g],
                prefix_k=p_k,
            )
            idx0[g] = oi_g[0]
            w0[g] = ow_g[0]
    else:
        phi_eff0 = _prepare_batch_phi(phi_in, valid, tol)
        het_cache0 = None if (stage0_only or phi1_in is not None) else {}
        idx0, w0 = _randomized_moment_compress_batch_prepared(
            p_norm,
            has_mass,
            n_act,
            phi_eff0,
            k0,
            rng0,
            ret_m,
            tol,
            valid,
            box_split,
            rank_cap_mode=rank_cap_mode,
            het_cache=het_cache0,
            rare_mask=rm,
            prefix_k=p_k,
        )
    g_ar = np.arange(g_sz, dtype=np.intp)[:, None]
    w_s0 = w_in[g_ar, idx0]
    wv_s0 = np.where(has_valid[:, None], wv_in[g_ar, idx0], np.uint8(0)).astype(np.uint8)
    extra_s0 = tuple(a[g_ar, idx0] for a in extras)
    if not bool(np.all(has_valid)):
        empty_g = np.flatnonzero(~has_valid)
        w_s0[empty_g] = 0
        for a0 in extra_s0:
            a0[empty_g] = 0

    if stage0_only:
        if k1 == k0:
            idx1 = idx0.copy()
            w1 = w0.copy()
            w_s1 = w_s0.copy()
            wv_s1 = wv_s0.copy()
            extra_s1 = tuple(a0.copy() for a0 in extra_s0)
        else:
            idx1 = np.zeros((g_sz, k1), dtype=np.int32)
            w1 = np.zeros((g_sz, k1), dtype=np.float64)
            w_s1 = np.zeros((g_sz, k1, *w_in.shape[2:]), dtype=w_in.dtype)
            wv_s1 = np.zeros((g_sz, k1), dtype=np.uint8)
            extra_s1 = tuple(np.zeros((g_sz, k1, *a.shape[2:]), dtype=a.dtype) for a in extras)
    else:
        phi1_src = phi1_in if phi1_in is not None else phi_in
        cpp1 = _try_cpp_rank_cube_batch(
            p_norm,
            phi1_src,
            k1,
            rng1,
            ret_m,
            tol,
            valid,
            box_split,
            rank_cap_mode,
            rm,
            p_k,
            root_seeds_u64=rs1_u64,
        )
        if cpp1 is not None:
            idx1, w1 = cpp1
        elif rs1_u64 is not None:
            if phi1_in is not None:
                phi_eff1 = _prepare_batch_phi(phi1_in, valid, tol)
            else:
                if phi_eff0 is None:
                    phi_eff0 = _prepare_batch_phi(phi_in, valid, tol)
                phi_eff1 = phi_eff0
            idx1 = np.zeros((g_sz, k1), dtype=np.int32)
            w1 = np.zeros((g_sz, k1), dtype=np.float64)
            for g in range(g_sz):
                sl_g = slice(g, g + 1)
                oi_g, ow_g = _randomized_moment_compress_batch_prepared(
                    p_norm[sl_g],
                    has_mass[sl_g],
                    n_act[sl_g],
                    phi_eff1[sl_g],
                    k1,
                    np.random.default_rng(int(rs1_u64[g])),
                    ret_m,
                    tol,
                    valid[sl_g],
                    box_split,
                    rank_cap_mode=rank_cap_mode,
                    rare_mask=None if rm is None else rm[sl_g],
                    prefix_k=p_k,
                )
                idx1[g] = oi_g[0]
                w1[g] = ow_g[0]
        else:
            if phi1_in is not None:
                phi_eff1 = _prepare_batch_phi(phi1_in, valid, tol)
                het_cache1: dict[int, np.ndarray] | None = None
            else:
                if phi_eff0 is None:
                    phi_eff0 = _prepare_batch_phi(phi_in, valid, tol)
                phi_eff1 = phi_eff0
                het_cache1 = het_cache0
            idx1, w1 = _randomized_moment_compress_batch_prepared(
                p_norm,
                has_mass,
                n_act,
                phi_eff1,
                k1,
                rng1,
                ret_m,
                tol,
                valid,
                box_split,
                rank_cap_mode=rank_cap_mode,
                het_cache=het_cache1,
                rare_mask=rm,
                prefix_k=p_k,
            )
        w_s1 = w_in[g_ar, idx1]
        wv_s1 = np.where(has_valid[:, None], wv_in[g_ar, idx1], np.uint8(0)).astype(np.uint8)
        extra_s1 = tuple(a[g_ar, idx1] for a in extras)
        if not bool(np.all(has_valid)):
            empty_g = np.flatnonzero(~has_valid)
            w_s1[empty_g] = 0
            for a1 in extra_s1:
                a1[empty_g] = 0

    return TwoStageCompressionResult(
        idx_stage0=idx0,
        w_stage0=w0,
        worlds_stage0=w_s0,
        wv_stage0=wv_s0,
        idx_stage1=idx1,
        w_stage1=w1,
        worlds_stage1=w_s1,
        wv_stage1=wv_s1,
        ess_frac=ess_f,
        extra_stage0=extra_s0,
        extra_stage1=extra_s1,
    )
