from __future__ import annotations

import numpy as np
from scipy.linalg import qr as sp_qr

from hydra3_v8.compress.tableau_1d import (
    _PIVOT_REL_TOL,
    _SUM_DRIFT_TOL,
    _ZERO_SNAP_EPS,
    _compress_core_1d,
    _reduce_tableau_1d,
)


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
        from hydra3_v8.compress import box_split_same_r as _sr

        nz = r_p > _ZERO_SNAP_EPS
        r_idx_nz = r_idx[nz]
        r_p_nz = r_p[nz]
        tgt_g = int(r_vec_all[g_orig]) if use_pad else tgt
        if int(r_idx_nz.size) <= tgt_g:
            oi, ow = _sr._pad_and_sort_output(r_idx_nz, r_p_nz, k_in, tgt)
            assert int(oi.size) <= tgt
            out_idx[g_orig] = oi
            out_w[g_orig] = ow
            ok_all[g_orig] = True
            return
        if finish_via_1d_phi is not None:
            oi, ow = _sr.randomized_moment_compress_1d(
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
        oi, ow = _sr._pad_and_sort_output(r_idx_nz[s_rel], s_p * p_sum, k_in, tgt)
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
