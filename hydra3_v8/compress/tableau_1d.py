from __future__ import annotations

import importlib
import math
import os
import sys
import threading
from collections.abc import Callable
from pathlib import Path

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
            repo_root = Path(__file__).resolve().parents[2]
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
