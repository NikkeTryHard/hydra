from __future__ import annotations

import numpy as np

from hydra3_v8.compress.box_flight_1d import (
    _compress_box_split_1d,
    _retry_rank_cap_flight_1d,
)
from hydra3_v8.compress.box_flight_batch import _batch_box_flight_np
from hydra3_v8.compress.box_split_hetero import _apply_stratified_slot_order_1d
from hydra3_v8.compress.tableau_1d import (
    _ZERO_SNAP_EPS,
    _cap_integer_splits_1d,
    _coerce_rng,
    _compress_core_1d,
    _extract_independent_rows,
    _normalize_features_1d,
)
from hydra3_v8.compress.tree_reduce import _compress_batch_tree_on_M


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
