from __future__ import annotations

import math

import numpy as np
from scipy.linalg import qr as sp_qr
from scipy.linalg.blas import daxpy, dger

from hydra3_v8.compress.tableau_1d import (
    _PIVOT_REL_TOL,
    _SUM_DRIFT_TOL,
    _TABLEAU_MAX_BOUND,
    _ZERO_SNAP_EPS,
    _build_tableau_1d,
    _cap_integer_splits_1d,
    _compress_core_1d,
    _pivotal_sample_1d,
)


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
