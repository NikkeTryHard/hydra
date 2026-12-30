from __future__ import annotations

import numpy as np

from hydra3_v8.compress.box_flight_1d import _compress_box_split_1d
from hydra3_v8.compress.box_flight_batch import _pivotal_sample_batch_np
from hydra3_v8.compress.box_split_hetero import (
    _apply_stratified_slot_order_batch,
    _compress_batch_box_split_hetero_band,
    _prune_globally_collinear_cols,
)
from hydra3_v8.compress.box_split_same_r import (
    _compress_batch_box_split_same_r,
    _pad_and_sort_output,
    randomized_moment_compress_1d,
)
from hydra3_v8.compress.tableau_1d import (
    _CONST_FEATURE_EPS,
    _ZERO_SNAP_EPS,
    _coerce_rng,
    _compress_core_1d,
    _extract_independent_rows,
    _normalize_features_1d,
    _try_cpp_rank_cube_batch,
)
from hydra3_v8.compress.tree_reduce import _compress_batch_tree_on_M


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
