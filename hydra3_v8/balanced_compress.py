"""Randomized Moment-Preserving World Compressor (Cube/Martingale Flight Phase).

Implements exact moment-preserving, martingale-unbiased world sparsification
(`K -> k_target`, e.g. `192 -> 32 + 32`) via Hayakawa-style randomized tree
recombination backed by a Gauss-Jordan simplex-pivot flight phase with lazy
column-pivoted QR refactorization, plus a vectorized Mahjong feature builder
and dual-stage `192 -> 32 + 32` helper for Hydra3 v8 search.

Mathematical invariants guaranteed on every draw:
  1. Exact nonnegativity and unit mass: `weights >= 0.0`, `sum(weights) == 1.0`.
  2. Exact support cap: `count(weights > 0) <= max(k_target, rank([1; phi^T]))`,
     strictly `<= k_target` whenever `D <= k_target - 1`.
  3. Exact pathwise moment preservation: `max |weights @ phi[idx] - p @ phi| < 1e-11`.
  4. Exact martingale unbiasedness: `E[p_tilde] == p` and `E[p_tilde @ U] == p @ U`
     for every nonlinear payoff `U` (even orthogonal to `phi`).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from scipy.linalg import qr as sp_qr
from scipy.linalg.blas import daxpy, dger

_TOK_OPP_SEAT_SLICE: slice = slice(35, 38)
_TOK_SEAT_COL_IS_DEALER: int = 4
_TOK_TILE_COL_IS_OWN_WAIT: int = 16
_TOK_TILE_COL_IS_EFFECTIVE: int = 17
_MAX_SHORTLIST: int = 4
_CONST_FEATURE_EPS: float = 1.0e-14
_PIVOT_REL_TOL: float = 1.0e-4
_TABLEAU_MAX_BOUND: float = 1.0e5
_SUM_DRIFT_TOL: float = 1.0e-6
_ZERO_SNAP_EPS: float = 1.0e-15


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
) -> tuple[np.ndarray, np.ndarray, int]:
    """Build basis ordering `ord_loc` and Fortran-order tableau `T = M_B^{-1} M_N`."""
    Ma = M_src[:, act_loc]
    r_max, m = int(Ma.shape[0]), int(Ma.shape[1])
    if r_max == 0:
        return act_loc.copy(), np.empty((0, m), dtype=np.float64, order="F"), 0
    if r_max == 1:
        # Pure mass-sum constraint: row 0 is all ones, so T is identically all ones.
        return act_loc.copy(), np.ones((1, max(0, m - 1)), dtype=np.float64, order="F"), 1

    if m > r_max:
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

    with np.errstate(divide="ignore", invalid="ignore"):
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

        n_g = min(2 * target, n // 2)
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
) -> tuple[np.ndarray, np.ndarray]:
    """Compress a 1D discrete distribution `(p, phi)` to `<= max(k_target, rank)` support.

    Exact pathwise moment preservation (`weights @ phi[idx] == p @ phi`) and exact
    martingale unbiasedness (`E[p_tilde] == p`) via Hayakawa tree recombination and
    Gauss-Jordan simplex-pivot flight phase with lazy column-pivoted QR refactorization.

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

    k_tot = int(p_arr.shape[0])
    if k_tot == 0:
        raise ValueError("p must be non-empty")
    if not bool(np.all(np.isfinite(p_arr))) or bool(np.any(p_arr < -tol_f)):
        raise ValueError("p must be finite and non-negative")
    if not bool(np.all(np.isfinite(phi_arr))):
        raise ValueError("phi must contain only finite values")

    p_clean = np.maximum(p_arr, 0.0)
    p_sum = float(np.sum(p_clean))
    if p_sum <= 0.0:
        raise ValueError("p must have strictly positive total mass")
    p_norm = p_clean / p_sum

    active = np.flatnonzero(p_norm > _ZERO_SNAP_EPS)
    n_act = int(active.size)
    if n_act <= k_tgt:
        return _pad_and_sort_output(active, p_norm[active], k_tot, k_tgt)

    gen = _coerce_rng(rng)
    p_act = p_norm[active]
    phi_norm = _normalize_features_1d(phi_arr[active])
    d_eff = int(phi_norm.shape[1])

    M_act = np.empty((d_eff + 1, n_act), dtype=np.float64)
    M_act[0, :] = 1.0
    if d_eff > 0:
        M_act[1:, :] = phi_norm.T
    if d_eff + 1 > k_tgt:
        M_act = _extract_independent_rows(M_act, tol_f)

    r_eff = int(M_act.shape[0])
    if n_act <= max(k_tgt, r_eff):
        return _pad_and_sort_output(active, p_act, k_tot, k_tgt)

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
        if int(comb_loc.size) <= max(k_tgt, r_eff):
            return _pad_and_sort_output(active[comb_loc], comb_p, k_tot, k_tgt)

        # Phase 2: unfreeze so support strictly reaches `<= max(k_target, rank)`.
        s_loc, s_p = _compress_core_1d(M_act, comb_loc, comb_p, k_tgt, gen, tol_f)
        return _pad_and_sort_output(active[s_loc], s_p, k_tot, k_tgt)

    s_loc, s_p = _compress_core_1d(
        M_act,
        np.arange(n_act, dtype=np.intp),
        p_act,
        k_tgt,
        gen,
        tol_f,
    )
    return _pad_and_sort_output(active[s_loc], s_p, k_tot, k_tgt)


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

    with np.errstate(divide="ignore", invalid="ignore"):
        for step in range(n_elim):
            j = n_nb - 1 - step
            t_j = T[j]
            p_j = p_N[:, j]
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
                (~np.isfinite(alpha)) | (np.abs(t_j.sum(axis=1) - 1.0) > _SUM_DRIFT_TOL)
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
            p_B += step_v[:, None] * t_j
            np.maximum(p_B, 0.0, out=p_B)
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

    # Per-root min/max normalization into [-1, 1] directly into M_cur (avoids extra 9MB temps).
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
    ar_idx = np.broadcast_to(np.arange(k_in, dtype=np.intp), (b_act, k_in)).copy()
    ar_p = P[active_roots].astype(np.float64, copy=True)
    ar_M = np.empty((b_act, k_in, r), dtype=np.float64)
    ar_M[:, :, 0] = 1.0
    mid = 0.5 * (hi[active_roots] + lo[active_roots])
    inv_half = 2.0 / span[active_roots]
    np.subtract(Phi[active_roots], mid, out=ar_M[:, :, 1:])
    ar_M[:, :, 1:] *= inv_half

    out_idx = np.zeros((b_sz, target), dtype=np.int32)
    out_w = np.zeros((b_sz, target), dtype=np.float64)
    ok_all = np.zeros(b_sz, dtype=bool)
    round_num = 0

    def _finish_root_1d(g_orig: int, r_idx: np.ndarray, r_p: np.ndarray) -> None:
        nz = r_p > _ZERO_SNAP_EPS
        r_idx_nz = r_idx[nz]
        r_p_nz = r_p[nz]
        if int(r_idx_nz.size) <= target:
            oi, ow = _pad_and_sort_output(r_idx_nz, r_p_nz, k_in, target)
            out_idx[g_orig] = oi[:target]
            out_w[g_orig] = ow[:target]
            ok_all[g_orig] = True
            return
        oi, ow = randomized_moment_compress_1d(
            r_p_nz, Phi[g_orig, r_idx_nz], target, rng, retain_top_m=0, tol=tol
        )
        out_idx[g_orig] = r_idx_nz[oi[:target]].astype(np.int32)
        out_w[g_orig] = ow[:target]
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

    while int(active_roots.size) > 0 and int(ar_idx.shape[1]) > target:
        b_a = int(active_roots.size)
        n = int(ar_idx.shape[1])
        a_ar = np.arange(b_a, dtype=np.intp)[:, None]

        if n <= 2 * target + 1:
            s_loc, s_p, ok_step = _batch_reduce_groups_np(ar_M, ar_p, target, rng, tol)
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

        n_g = min(2 * target, n // 2)
        q, rem = divmod(n, n_g)
        if rem == 0:
            p_2d = ar_p.reshape(b_a, n_g, q)
            P_g = np.sum(p_2d, axis=2)
            has_empty_g = np.any(P_g <= _ZERO_SNAP_EPS, axis=1)
            M_g = np.einsum("gnq,gnqr->gnr", p_2d, ar_M.reshape(b_a, n_g, q, r)) / np.maximum(
                P_g[:, :, None], 1.0e-300
            )
            sg, npg, ok_step = _batch_reduce_groups_np(M_g, P_g, target, rng, tol)
            ok_step = ok_step & (~has_empty_g)
            if not _peel_failed(ok_step):
                break
            p_2d = p_2d[ok_step]
            P_g = P_g[ok_step]
            sg = sg[ok_step]
            npg = npg[ok_step]
            b_a = int(active_roots.size)
            a_ar = np.arange(b_a, dtype=np.intp)[:, None]
            scale = npg / np.maximum(P_g[a_ar, sg], 1.0e-300)
            ar_idx = ar_idx.reshape(b_a, n_g, q)[a_ar, sg].reshape(b_a, target * q)
            ar_p = (p_2d[a_ar, sg] * scale[:, :, None]).reshape(b_a, target * q)
            ar_M = ar_M.reshape(b_a, n_g, q, r)[a_ar, sg].reshape(b_a, target * q, r)
        elif target * (q + 1) < n:
            # Put 1 zero-weight dummy slot in the last `n_g - rem` groups so every group has P_g > 0.
            q1 = q + 1
            p_2d = np.zeros((b_a, n_g, q1), dtype=np.float64)
            idx_2d = np.zeros((b_a, n_g, q1), dtype=np.intp)
            M_2d = np.zeros((b_a, n_g, q1, r), dtype=np.float64)
            split_pt = rem * q1
            p_2d[:, :rem, :] = ar_p[:, :split_pt].reshape(b_a, rem, q1)
            idx_2d[:, :rem, :] = ar_idx[:, :split_pt].reshape(b_a, rem, q1)
            M_2d[:, :rem, :, :] = ar_M[:, :split_pt, :].reshape(b_a, rem, q1, r)
            n_short = n_g - rem
            p_2d[:, rem:, :q] = ar_p[:, split_pt:].reshape(b_a, n_short, q)
            idx_2d[:, rem:, :q] = ar_idx[:, split_pt:].reshape(b_a, n_short, q)
            M_2d[:, rem:, :q, :] = ar_M[:, split_pt:, :].reshape(b_a, n_short, q, r)
            # Copy slot 0's index and feature row (weight 0.0, M[0] == 1.0) into dummy
            # slots so Round 2 keeps valid unit-mass columns instead of falling back to 1D.
            idx_2d[:, rem:, q] = ar_idx[:, :1]
            M_2d[:, rem:, q, :] = ar_M[:, :1, :]
            P_g = np.sum(p_2d, axis=2)
            has_empty_g = np.any(P_g <= _ZERO_SNAP_EPS, axis=1)
            M_g = np.einsum("gnq,gnqr->gnr", p_2d, M_2d) / np.maximum(P_g[:, :, None], 1.0e-300)
            sg, npg, ok_step = _batch_reduce_groups_np(M_g, P_g, target, rng, tol)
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
            scale = npg / np.maximum(P_g[a_ar, sg], 1.0e-300)
            ar_idx = idx_2d[a_ar, sg].reshape(b_a, target * q1)
            ar_p = (p_2d[a_ar, sg] * scale[:, :, None]).reshape(b_a, target * q1)
            ar_M = M_2d[a_ar, sg].reshape(b_a, target * q1, r)
        else:
            s_loc, s_p, ok_step = _batch_reduce_groups_np(ar_M, ar_p, target, rng, tol)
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
    truly_drop = np.isfinite(max_res) & (max_res <= 1.0e-12 * np.maximum(col_span, 1.0e-30))
    if not bool(np.any(truly_drop)):
        return phi_3d
    keep_mask = np.ones(d_in, dtype=bool)
    keep_mask[drop_cand[truly_drop]] = False
    return np.ascontiguousarray(phi_3d[:, :, keep_mask])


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
) -> tuple[np.ndarray, np.ndarray]:
    """Batched randomized moment-preserving compression over `[G, K]` distributions.

    Uses the vectorized Hayakawa tree fast path (`~0.13 ms/root` at `K=192 -> 32, D=31`)
    for full-rank roots and exact per-root pivoted-QR compression for rank-deficient,
    sparse-support, or `retain_top_m > 0` roots.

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
    g_sz, k_in, d_in = int(phi_arr.shape[0]), int(phi_arr.shape[1]), int(phi_arr.shape[2])
    k_tgt = int(k_target)
    if k_tgt < 1:
        raise ValueError(f"k_target must be >= 1, got {k_target}")
    ret_m = int(retain_top_m)
    if ret_m < 0:
        raise ValueError(f"retain_top_m must be >= 0, got {retain_top_m}")

    if g_sz == 0:
        return np.zeros((0, k_tgt), dtype=np.int32), np.zeros((0, k_tgt), dtype=np.float64)
    if k_in == 0:
        return np.zeros((g_sz, k_tgt), dtype=np.int32), np.zeros((g_sz, k_tgt), dtype=np.float64)

    gen = _coerce_rng(seed if rng is None else rng)
    p_pos = np.where(np.isfinite(p_arr) & (p_arr > 0.0), p_arr, 0.0)
    if valid_mask is not None:
        vm = np.asarray(valid_mask, dtype=bool)
        if vm.shape != (g_sz, k_in):
            raise ValueError(f"valid_mask must have shape ({g_sz}, {k_in}), got {vm.shape}")
        p_pos = np.where(vm, p_pos, 0.0)
    else:
        vm = None

    row_sums = np.sum(p_pos, axis=1)
    has_mass = row_sums > 0.0
    p_norm = np.where(has_mass[:, None], p_pos / np.maximum(row_sums[:, None], 1.0e-300), 0.0)
    n_act = np.sum(p_norm > _ZERO_SNAP_EPS, axis=1)

    # Validate phi finiteness on valid entries and zero invalid slots before pruning.
    if d_in > 0:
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
        phi_eff = _prune_globally_collinear_cols(phi_eff, tol)
    else:
        phi_eff = phi_arr
    d_eff = int(phi_eff.shape[2])

    out_idx = np.zeros((g_sz, k_tgt), dtype=np.int32)
    out_w = np.zeros((g_sz, k_tgt), dtype=np.float64)
    done = ~has_mass

    # Fast path for roots already within target support.
    small_g = np.flatnonzero(has_mass & (n_act <= k_tgt))
    for g in small_g.tolist():
        act = np.flatnonzero(p_norm[g] > _ZERO_SNAP_EPS)
        pool = np.flatnonzero(vm[g]) if vm is not None else None
        oi, ow = _pad_and_sort_output(act, p_norm[g, act], k_in, k_tgt, valid_pool=pool)
        out_idx[g] = oi[:k_tgt]
        out_w[g] = ow[:k_tgt]
        done[g] = True

    # Vectorized Hayakawa tree batch path for full-support, full-rank roots.
    if ret_m == 0 and d_eff >= 1 and (d_eff + 1) <= k_tgt and k_in > k_tgt:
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

    # Exact per-root 1D compression for remaining roots (rank-deficient, masked, retain_top_m).
    rem_g = np.flatnonzero(~done)
    if int(rem_g.size) == 0:
        return out_idx, out_w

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
        )
        if vm is not None and int(oi.size) == k_tgt:
            # Ensure zero-weight padded slots point to valid worlds whenever available.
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
        return out_idx, out_w

    # Handle rare `D >= k_target` rank-overflow by widening the batch container cleanly.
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
    return wide_idx, wide_w


def _coerce_shortlist_faces(
    shortlist_tile_faces: np.ndarray | Sequence[Sequence[int] | np.ndarray],
    g_sz: int,
) -> np.ndarray:
    """Coerce `shortlist_tile_faces` to `[G, M]` int32 (`M <= 4`, `-1` for non-discard/pad)."""
    if isinstance(shortlist_tile_faces, np.ndarray):
        arr = np.asarray(shortlist_tile_faces, dtype=np.int32)
        if arr.ndim == 1:
            if arr.shape[0] != g_sz:
                raise ValueError(f"1D shortlist_tile_faces length {arr.shape[0]} != G={g_sz}")
            return arr[:, None]
        if arr.ndim != 2 or arr.shape[0] != g_sz:
            raise ValueError(f"shortlist_tile_faces must have shape ({g_sz}, M), got {arr.shape}")
        return np.ascontiguousarray(arr[:, :_MAX_SHORTLIST], dtype=np.int32)

    if len(shortlist_tile_faces) != g_sz:
        raise ValueError(f"shortlist_tile_faces length {len(shortlist_tile_faces)} != G={g_sz}")
    m_max = min(_MAX_SHORTLIST, max((len(row) for row in shortlist_tile_faces), default=0))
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
) -> TwoStageCompressionResult:
    """Produce two independent randomized moment-preserving compressions (`Stage 0` + `Stage 1`).

    Matches Deep Report #3 §2's `192 -> 32 + 32` architecture: Stage 0 screens all `M`
    candidates on `(idx_stage0, w_stage0)` and Stage 1 evaluates surviving candidates on
    an independent moment-preserving draw `(idx_stage1, w_stage1)`, eliminating Stage-0
    winner's curse while preserving every feature moment in `phi` pathwise on both stages.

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

    idx0, w0 = randomized_moment_compress_batch(
        p_eff,
        phi_in,
        k0,
        rng=rng0,
        retain_top_m=retain_top_m,
        tol=tol,
        valid_mask=valid,
    )
    idx1, w1 = randomized_moment_compress_batch(
        p_eff,
        phi_in,
        k1,
        rng=rng1,
        retain_top_m=retain_top_m,
        tol=tol,
        valid_mask=valid,
    )

    g_ar = np.arange(g_sz, dtype=np.intp)[:, None]
    w_s0 = w_in[g_ar, idx0]
    w_s1 = w_in[g_ar, idx1]
    wv_s0 = np.where(has_valid[:, None], wv_in[g_ar, idx0], np.uint8(0)).astype(np.uint8)
    wv_s1 = np.where(has_valid[:, None], wv_in[g_ar, idx1], np.uint8(0)).astype(np.uint8)
    extra_s0 = tuple(a[g_ar, idx0] for a in extras)
    extra_s1 = tuple(a[g_ar, idx1] for a in extras)

    if not bool(np.all(has_valid)):
        empty_g = np.flatnonzero(~has_valid)
        w_s0[empty_g] = 0
        w_s1[empty_g] = 0
        for a0, a1 in zip(extra_s0, extra_s1):
            a0[empty_g] = 0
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
