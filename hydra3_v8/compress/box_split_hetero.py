from __future__ import annotations

import math

import numpy as np
from scipy.linalg import qr as sp_qr

from hydra3_v8.compress.box_flight_1d import _retry_rank_cap_flight_1d
from hydra3_v8.compress.box_flight_batch import _batch_box_flight_np
from hydra3_v8.compress.tableau_1d import (
    _CONST_FEATURE_EPS,
    _ZERO_SNAP_EPS,
    _cap_integer_splits_1d,
    _compress_core_1d,
)
from hydra3_v8.compress.tree_reduce import _compress_batch_tree_on_M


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
    from hydra3_v8.compress.box_split_same_r import (
        _compress_batch_box_split_same_r,
        _pad_and_sort_output,
    )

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
