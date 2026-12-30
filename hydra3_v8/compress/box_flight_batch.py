from __future__ import annotations

import numpy as np
from scipy.linalg import qr as sp_qr

from hydra3_v8.compress.box_flight_1d import _box_flight_1d
from hydra3_v8.compress.tableau_1d import (
    _PIVOT_REL_TOL,
    _SUM_DRIFT_TOL,
    _ZERO_SNAP_EPS,
)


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
