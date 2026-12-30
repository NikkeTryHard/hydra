from __future__ import annotations

try:
    from _balanced_compress_common import (
        _assert_compression_invariants,
        _compress_batch_box_split_hetero_band,
        _compress_batch_box_split_same_r,
        _sharp_weights,
        _skewed_infonce_p_with_heavy_world,
        compute_compression_ess_stats,
        np,
        randomized_moment_compress_1d,
        randomized_moment_compress_batch,
    )
except ModuleNotFoundError:
    from hydra3_v8.tests._balanced_compress_common import (
        _assert_compression_invariants,
        _compress_batch_box_split_hetero_band,
        _compress_batch_box_split_same_r,
        _sharp_weights,
        _skewed_infonce_p_with_heavy_world,
        compute_compression_ess_stats,
        np,
        randomized_moment_compress_1d,
        randomized_moment_compress_batch,
    )


def test_wave74c_theorem113_rank_cap_retry_hardening_ill_conditioned() -> None:
    """Lean Theorem #113: rank_cap_mode retry preserves <= 1/(k-r+1) cap & exact unbiasedness."""
    import hydra3_v8.balanced_compress as bc

    rng = np.random.default_rng(7421)
    k_in, k_tgt = 192, 32

    # Part 1: Ill-conditioned & nearly-collinear moment banks across 1D, same-rank, & hetero batch.
    for eps_cond in (1.0e-5, 1.0e-7, 1.0e-9):
        base_col = rng.standard_normal(k_in)
        phi_ill = np.column_stack(
            [
                base_col,
                base_col + eps_cond * rng.standard_normal(k_in),
                0.5 * base_col - 0.3 * (base_col**2) + eps_cond * rng.standard_normal(k_in),
            ]
        )
        p_ill = _skewed_infonce_p_with_heavy_world(rng, k_in=k_in, p0=0.42, target_ess=7.0)
        idx_1d, w_1d = randomized_moment_compress_1d(p_ill, phi_ill, k_tgt, rng, rank_cap_mode=True)
        # Compute exact numerical rank matching the compressor's normalized row space.
        phi_n = bc._normalize_features_1d(phi_ill)
        M_chk = np.vstack([np.ones((1, k_in), dtype=np.float64), phi_n.T])
        r_true = int(bc._extract_independent_rows(M_chk, 1.0e-12).shape[0])
        k0_exp = k_tgt - r_true + 1
        _assert_compression_invariants(p_ill, phi_ill, idx_1d, w_1d, k_tgt, tol_moment=1.0e-10)
        assert float(np.max(w_1d)) <= 1.0 / float(k0_exp) + 1.0e-12
        es_1d, _ = compute_compression_ess_stats(idx_1d, w_1d)
        assert float(es_1d) >= float(k0_exp) - 1.0e-9

    # Batched ill-conditioned bank (same-rank d_eff=7 > 6 AND hetero-rank d_eff=5).
    g_ill = 12
    p_b_ill = np.stack(
        [
            _skewed_infonce_p_with_heavy_world(rng, k_in=k_in, p0=0.38, target_ess=6.5)
            for _ in range(g_ill)
        ],
        axis=0,
    )
    phi_b_ill = np.empty((g_ill, k_in, 7), dtype=np.float64)
    for g in range(g_ill):
        c0 = rng.standard_normal(k_in)
        c1 = rng.standard_normal(k_in)
        c2 = rng.standard_normal(k_in)
        phi_b_ill[g, :, 0] = c0
        phi_b_ill[g, :, 1] = c0 + 1.0e-7 * rng.standard_normal(k_in)
        phi_b_ill[g, :, 2] = c1
        phi_b_ill[g, :, 3] = c1 - 1.0e-7 * rng.standard_normal(k_in)
        phi_b_ill[g, :, 4] = c2
        phi_b_ill[g, :, 5] = 0.5 * c0 + 0.5 * c2 + 1.0e-6 * rng.standard_normal(k_in)
        phi_b_ill[g, :, 6] = rng.standard_normal(k_in)
    idx_bi, w_bi = randomized_moment_compress_batch(
        p_b_ill, phi_b_ill, k_tgt, seed=7422, rank_cap_mode=True
    )
    es_bi, _ = compute_compression_ess_stats(idx_bi, w_bi)
    for g in range(g_ill):
        _assert_compression_invariants(
            p_b_ill[g], phi_b_ill[g], idx_bi[g], w_bi[g], k_tgt, tol_moment=1.0e-10
        )
        assert float(np.max(w_bi[g])) <= 1.0 / float(k_tgt - 8 + 1) + 1.0e-12
        assert float(es_bi[g]) >= float(k_tgt - 8 + 1) - 1.0e-9

    # Part 2: Forced early-exit verification across ALL 3 paths (1D, same_r batch, hetero batch).
    orig_bf1d = bc._box_flight_1d
    retry_calls: list[dict[str, object]] = []

    # 2a) _compress_box_split_1d: simulate attempt 1 exiting early on max_refactors with n_ones+n_f > k_tgt.
    call_cnt = {"n": 0}

    def _early_then_real_bf1d(
        M_act: np.ndarray,
        idx_in: np.ndarray,
        u_in: np.ndarray,
        cap_ones: int,
        rng_in: np.random.Generator,
        tol: float,
        *,
        force_qr: bool = False,
        permute_cols: bool = False,
        refactor_mult: int = 1,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        call_cnt["n"] += 1
        if call_cnt["n"] == 1:
            # Simulate early max_refactors exit after locking 0 slots (exact martingale state).
            return np.empty(0, dtype=np.intp), idx_in.copy(), u_in.copy()
        retry_calls.append(
            {
                "force_qr": force_qr,
                "permute_cols": permute_cols,
                "refactor_mult": refactor_mult,
            }
        )
        return orig_bf1d(
            M_act,
            idx_in,
            u_in,
            cap_ones,
            rng_in,
            tol,
            force_qr=force_qr,
            permute_cols=permute_cols,
            refactor_mult=refactor_mult,
        )

    p_f = _skewed_infonce_p_with_heavy_world(rng, k_in=k_in, p0=0.35, target_ess=8.0)
    phi_f = rng.standard_normal((k_in, 3))
    bc._box_flight_1d = _early_then_real_bf1d  # type: ignore[assignment]
    try:
        idx_r1, w_r1 = randomized_moment_compress_1d(p_f, phi_f, k_tgt, rng, rank_cap_mode=True)
    finally:
        bc._box_flight_1d = orig_bf1d  # type: ignore[assignment]
    assert len(retry_calls) == 1
    assert retry_calls[0] == {"force_qr": True, "permute_cols": True, "refactor_mult": 2}
    _assert_compression_invariants(p_f, phi_f, idx_r1, w_r1, k_tgt, tol_moment=1.0e-11)
    assert float(np.max(w_r1)) <= 1.0 / 29.0 + 1.0e-12
    assert float(compute_compression_ess_stats(idx_r1, w_r1)[0]) >= 29.0 - 1.0e-9

    # 2b) _compress_batch_box_split_same_r and _compress_batch_box_split_hetero_band:
    # simulate _batch_box_flight_np exiting early with n_ones + n_f > k_tgt!
    orig_bbf = bc._batch_box_flight_np
    retry_calls.clear()

    def _recording_bf1d(
        M_act: np.ndarray,
        idx_in: np.ndarray,
        u_in: np.ndarray,
        cap_ones: int,
        rng_in: np.random.Generator,
        tol: float,
        *,
        force_qr: bool = False,
        permute_cols: bool = False,
        refactor_mult: int = 1,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        retry_calls.append(
            {
                "force_qr": force_qr,
                "permute_cols": permute_cols,
                "refactor_mult": refactor_mult,
            }
        )
        return orig_bf1d(
            M_act,
            idx_in,
            u_in,
            cap_ones,
            rng_in,
            tol,
            force_qr=force_qr,
            permute_cols=permute_cols,
            refactor_mult=refactor_mult,
        )

    def _early_bbf(
        M_b: np.ndarray,
        u_b: np.ndarray,
        cap_ones: np.ndarray,
        _rng_in: np.random.Generator,
        _tol: float,
        *,
        r_per_root: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        del r_per_root
        b_sz = int(M_b.shape[0])
        max_cap = max(1, int(np.max(cap_ones))) if b_sz > 0 else 1
        return (
            np.full((b_sz, max_cap), -1, dtype=np.intp),
            np.zeros(b_sz, dtype=np.intp),
            u_b.copy(),
            np.ones(b_sz, dtype=bool),
        )

    b_sz = 6
    P_sr = np.stack([_sharp_weights(rng, k_in, scale=2.0) for _ in range(b_sz)], axis=0)
    M_sr = np.empty((b_sz, k_in, 4), dtype=np.float64)
    M_sr[:, :, 0] = 1.0
    M_sr[:, :, 1:] = rng.standard_normal((b_sz, k_in, 3))
    M_het = [
        np.vstack([np.ones((1, k_in)), rng.standard_normal((1 + (b % 3), k_in))])
        for b in range(b_sz)
    ]

    bc._batch_box_flight_np = _early_bbf  # type: ignore[assignment]
    bc._box_flight_1d = _recording_bf1d  # type: ignore[assignment]
    try:
        idx_sr, w_sr, ok_sr = _compress_batch_box_split_same_r(
            P_sr, M_sr, k_tgt, rng, 1.0e-12, rank_cap_mode=True
        )
        assert bool(np.all(ok_sr))
        assert len(retry_calls) == b_sz
        assert all(
            c == {"force_qr": True, "permute_cols": True, "refactor_mult": 2} for c in retry_calls
        )
        for b in range(b_sz):
            _assert_compression_invariants(
                P_sr[b], M_sr[b, :, 1:], idx_sr[b], w_sr[b], k_tgt, tol_moment=1.0e-11
            )
            assert float(np.max(w_sr[b])) <= 1.0 / 29.0 + 1.0e-12
            assert float(compute_compression_ess_stats(idx_sr[b], w_sr[b])[0]) >= 29.0 - 1.0e-9

        retry_calls.clear()
        idx_ht, w_ht, ok_ht = _compress_batch_box_split_hetero_band(
            P_sr, M_het, k_tgt, rng, 1.0e-12, rank_cap_mode=True
        )
        assert bool(np.all(ok_ht))
        assert len(retry_calls) == b_sz
        assert all(
            c == {"force_qr": True, "permute_cols": True, "refactor_mult": 2} for c in retry_calls
        )
        for b in range(b_sz):
            rb = int(M_het[b].shape[0])
            k0_b = k_tgt - rb + 1
            _assert_compression_invariants(
                P_sr[b], M_het[b][1:].T, idx_ht[b], w_ht[b], k_tgt, tol_moment=1.0e-11
            )
            assert float(np.max(w_ht[b])) <= 1.0 / float(k0_b) + 1.0e-12
            assert float(compute_compression_ess_stats(idx_ht[b], w_ht[b])[0]) >= float(k0_b) - 1e-9
    finally:
        bc._batch_box_flight_np = orig_bbf  # type: ignore[assignment]
        bc._box_flight_1d = orig_bf1d  # type: ignore[assignment]

    # Part 3: Unbiasedness across 1,000 forced mid-flight early-exit retries (zero selection bias).
    n_mc = 1000
    k_mc = 48
    p_mc = np.full(k_mc, (1.0 - 0.35) / float(k_mc - 1), dtype=np.float64)
    p_mc[0] = 0.35
    phi_mc = rng.standard_normal((k_mc, 3))
    M_mc = np.vstack([np.ones((1, k_mc)), bc._normalize_features_1d(phi_mc).T])
    acc = np.zeros(k_mc, dtype=np.float64)
    sq = np.zeros(k_mc, dtype=np.float64)

    def _partial_then_retry_bf1d(
        M_act: np.ndarray,
        idx_in: np.ndarray,
        u_in: np.ndarray,
        cap_ones: int,
        rng_in: np.random.Generator,
        tol: float,
        *,
        force_qr: bool = False,
        permute_cols: bool = False,
        refactor_mult: int = 1,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not force_qr:
            # Lock at most 3 ones on attempt 1 so attempt 2 MUST continue from live martingale state!
            return orig_bf1d(M_act, idx_in, u_in, min(3, cap_ones), rng_in, tol)
        return orig_bf1d(
            M_act,
            idx_in,
            u_in,
            cap_ones,
            rng_in,
            tol,
            force_qr=force_qr,
            permute_cols=permute_cols,
            refactor_mult=refactor_mult,
        )

    bc._box_flight_1d = _partial_then_retry_bf1d  # type: ignore[assignment]
    try:
        ar_mc = np.arange(k_mc, dtype=np.intp)
        for _ in range(n_mc):
            si, sw = bc._compress_box_split_1d(
                M_mc, ar_mc, p_mc, k_tgt, rng, 1.0e-12, rank_cap_mode=True
            )
            assert float(np.max(sw)) <= 1.0 / 29.0 + 1.0e-12
            p_t = np.bincount(si, weights=sw, minlength=k_mc)
            acc += p_t
            sq += p_t * p_t
    finally:
        bc._box_flight_1d = orig_bf1d  # type: ignore[assignment]
    pm = acc / n_mc
    pse = np.sqrt(np.maximum(sq / n_mc - pm * pm, 0.0) / n_mc)
    assert bool(np.all(np.abs(pm - p_mc) < 3.5 * pse + 1.0e-13))
