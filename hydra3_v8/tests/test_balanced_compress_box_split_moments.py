from __future__ import annotations

try:
    from _balanced_compress_common import (
        _assert_compression_invariants,
        _compress_batch_tree_fast,
        _extract_independent_rows,
        _prune_globally_collinear_cols,
        _sharp_weights,
        _skewed_infonce_p_with_heavy_world,
        compress_worlds_two_stage_np,
        math,
        np,
        pytest,
        randomized_moment_compress_1d,
        randomized_moment_compress_batch,
        time,
    )
except ModuleNotFoundError:
    from hydra3_v8.tests._balanced_compress_common import (
        _assert_compression_invariants,
        _compress_batch_tree_fast,
        _extract_independent_rows,
        _prune_globally_collinear_cols,
        _sharp_weights,
        _skewed_infonce_p_with_heavy_world,
        compress_worlds_two_stage_np,
        math,
        np,
        pytest,
        randomized_moment_compress_1d,
        randomized_moment_compress_batch,
        time,
    )


def test_wave32a_p0_sparse_rare_event_batch_coprime_stride() -> None:
    """Wave-32A P0 regression: rare events at indices 1,2,3,5 must never be dropped."""
    # Case 1: G=64, K=192, D=4 rare events at world indices 1, 2, 3, 5 (every root).
    g_sz, k_in, d_in, k_tgt = 64, 192, 4, 32
    p = np.full((g_sz, k_in), 1.0 / k_in, dtype=np.float64)
    phi = np.zeros((g_sz, k_in, d_in), dtype=np.float64)
    for col, world_idx in enumerate((1, 2, 3, 5)):
        phi[:, world_idx, col] = 1.0

    pruned = _prune_globally_collinear_cols(phi, 1.0e-12)
    assert pruned.shape == phi.shape

    idx, w = randomized_moment_compress_batch(p, phi, k_tgt, seed=3201)
    g_ar = np.arange(g_sz, dtype=np.intp)[:, None]
    mom_comp = np.einsum("gk,gkd->gd", w, phi[g_ar, idx])
    mom_true = np.einsum("gk,gkd->gd", p, phi)
    max_err = float(np.max(np.abs(mom_comp - mom_true)))
    assert max_err < 1.0e-12, f"P0 sparse rare-event moment error {max_err:.3e}"
    for g in range(g_sz):
        _assert_compression_invariants(p[g], phi[g], idx[g], w[g], k_tgt, tol_moment=1.0e-12)

    # Case 2: G=192, K=192, D=20 (old stride=72 had gcd(72, 192)=24) + single-root rare events.
    phi_single = np.zeros((192, 192, 4), dtype=np.float64)
    for col, world_idx in enumerate((1, 2, 3, 5)):
        phi_single[0, world_idx, col] = 1.0
    assert _prune_globally_collinear_cols(phi_single, 1.0e-12).shape == phi_single.shape

    p_192 = np.full((192, 192), 1.0 / 192.0, dtype=np.float64)
    idx_s, w_s = randomized_moment_compress_batch(p_192, phi_single, k_tgt, seed=3202)
    err_s = float(np.max(np.abs(w_s[0] @ phi_single[0, idx_s[0]] - p_192[0] @ phi_single[0])))
    assert err_s < 1.0e-12


def test_wave32a_p1_mutually_exclusive_indicators_plus_continuous_feature() -> None:
    """Wave-32A P1 regression: I_1+I_2+I_3=const + small-norm continuous feature never drops rank."""
    rng = np.random.default_rng(3203)
    k_in = 36
    # 3 mutually exclusive indicators taking fractional values (1/3, 2/3) (whose [-1, 1]
    # normalization rounds to -1.0000000000000002 so ||M[1..3]|| > ||M[0]|| and naive
    # pivoted QR on M.T picked piv=[1,2,3,4,0], evicting r_4!) + small-norm continuous r_4.
    cls = np.array([0] * 6 + [1] * 15 + [2] * 15, dtype=np.int32)
    lo_f, hi_f = 1.0 / 3.0, 2.0 / 3.0
    ind1_f = np.where(cls == 0, hi_f, lo_f)
    ind2_f = np.where(cls == 1, hi_f, lo_f)
    ind3_f = np.where(cls == 2, hi_f, lo_f)
    r4 = np.zeros(k_in, dtype=np.float64)
    r4[0] = 1.0
    r4[1] = -1.0
    r4[2:] = rng.uniform(-0.08, 0.08, size=k_in - 2)
    phi_frac = np.column_stack([ind1_f, ind2_f, ind3_f, r4])
    phi_bin = np.column_stack(
        [
            (cls == 0).astype(np.float64),
            (cls == 1).astype(np.float64),
            (cls == 2).astype(np.float64),
            r4,
        ]
    )

    # Direct check on _extract_independent_rows: row 0 stays first and span(M[keep]) == span(M).
    phi_f_lo = phi_frac.min(axis=0)
    phi_f_hi = phi_frac.max(axis=0)
    phi_f_norm = (phi_frac - 0.5 * (phi_f_hi + phi_f_lo)) / (0.5 * (phi_f_hi - phi_f_lo))
    M = np.vstack([np.ones((1, k_in), dtype=np.float64), phi_f_norm.T])
    M_ind = _extract_independent_rows(M, 1.0e-12)
    assert M_ind.shape == (4, k_in)
    assert np.allclose(M_ind[0], 1.0)
    coef, _, _, _ = np.linalg.lstsq(M_ind.T, M.T, rcond=None)
    span_err = float(np.max(np.abs(M.T - M_ind.T @ coef)))
    assert span_err < 1.0e-12

    # 500 trials with k_target=4 (forces _extract_independent_rows) AND retain_top_m=2
    # on both fractional (1/3, 2/3) and binary {0, 1} mutually exclusive indicators.
    p_frac = np.empty(k_in, dtype=np.float64)
    p_frac[:2] = 1.0 / 6.0  # top-2 frozen sum = 1/3, unfrozen sum = 2/3
    p_frac[2:] = (2.0 / 3.0) / float(k_in - 2)

    for phi_case in (phi_frac, phi_bin):
        exact_mom = p_frac @ phi_case
        max_err_all = 0.0
        for trial in range(500):
            idx_a, w_a = randomized_moment_compress_1d(p_frac, phi_case, 4, rng)
            err_a = float(np.max(np.abs(w_a @ phi_case[idx_a] - exact_mom)))
            max_err_all = max(max_err_all, err_a)
            assert int(np.sum(w_a > 0.0)) <= 4

            idx_b, w_b = randomized_moment_compress_1d(p_frac, phi_case, 6, rng, retain_top_m=2)
            err_b = float(np.max(np.abs(w_b @ phi_case[idx_b] - exact_mom)))
            max_err_all = max(max_err_all, err_b)
            assert int(np.sum(w_b > 0.0)) <= 6
            if trial == 0:
                _assert_compression_invariants(p_frac, phi_case, idx_a, w_a, 4, tol_moment=1.0e-12)
                _assert_compression_invariants(p_frac, phi_case, idx_b, w_b, 6, tol_moment=1.0e-12)

        assert max_err_all < 1.0e-12, f"P1 rank-drop moment error {max_err_all:.3e}"


def test_wave32a_p2_extreme_negative_log_w_and_nonfinite_invalid_phi() -> None:
    """Wave-32A P2 regression: lw ~ -1e31 concentrates softmax; NaN in wv==0 phi is ignored."""
    rng = np.random.default_rng(3204)
    g_sz, k_prop, d_in = 4, 64, 8
    worlds = rng.integers(0, 4, size=(g_sz, k_prop, 4, 37), dtype=np.uint8)
    wv = np.ones((g_sz, k_prop), dtype=np.uint8)
    wv[:, 48:] = 0  # invalid trailing slots

    # Extreme negative finite log_w < -1e30 on valid slots; 0.0 on invalid slots.
    log_w = np.full((g_sz, k_prop), -2.0e31, dtype=np.float64)
    log_w[:, 48:] = 0.0
    # Root 0: single peak at k=3 -> must concentrate 100% weight on k=3 (not uniform!).
    log_w[0, 3] = -1.0e31
    # Root 1: 4 tied peaks at k=0..3 -> exact 0.25 each (ess_frac == 4/48).
    log_w[1, :4] = -1.0e31
    # Root 2: 24 tied peaks at -2e31 vs 23 suppressed at -3e31 + invalid NaN at k=47
    # (forces active 24 -> 16 moment compression under extreme negative log_w).
    log_w[2, :24] = -2.0e31
    log_w[2, 24:47] = -3.0e31
    log_w[2, 47] = np.nan
    # Root 3: completely invalid root with NaNs everywhere.
    wv[3, :] = 0
    log_w[3, :] = np.nan

    phi = rng.standard_normal((g_sz, k_prop, d_in))
    phi[:, 48:, :] = np.nan
    phi[2, 47, :] = np.inf
    phi[3, :, :] = np.nan

    res = compress_worlds_two_stage_np(
        worlds, wv, log_w, phi, k_stage0=16, k_stage1=16, seed=3205, temp=1.0
    )

    # Root 0 concentrates on k=3 with exact weight 1.0.
    for idx_s, w_s in ((res.idx_stage0[0], res.w_stage0[0]), (res.idx_stage1[0], res.w_stage1[0])):
        assert int(idx_s[0]) == 3
        assert abs(float(w_s[0]) - 1.0) < 1.0e-12
        assert abs(float(np.sum(w_s)) - 1.0) < 1.0e-12
    assert abs(float(res.ess_frac[0]) - 1.0 / 48.0) < 1.0e-6

    # Root 1 concentrates equally on k=0..3 (0.25 each) with exact moments.
    p_ref1 = np.zeros(k_prop, dtype=np.float64)
    p_ref1[:4] = 0.25
    phi1_clean = np.where(wv[1, :, None] > 0, phi[1], 0.0)
    for idx_s, w_s in ((res.idx_stage0[1], res.w_stage0[1]), (res.idx_stage1[1], res.w_stage1[1])):
        nz = w_s > 0.0
        assert set(idx_s[nz].tolist()) == {0, 1, 2, 3}
        assert np.allclose(w_s[nz], 0.25, atol=1.0e-12)
        mom_err = float(np.max(np.abs(w_s[nz] @ phi[1, idx_s[nz]] - p_ref1 @ phi1_clean)))
        assert mom_err < 1.0e-12
    assert abs(float(res.ess_frac[1]) - 4.0 / 48.0) < 1.0e-6

    # Root 2 concentrates on k=0..23 (1/24 each, NOT 1/47) and compresses 24 -> 16 exactly.
    p_ref2 = np.zeros(k_prop, dtype=np.float64)
    p_ref2[:24] = 1.0 / 24.0
    valid2 = (wv[2] > 0) & np.isfinite(log_w[2])
    phi2_clean = np.where(valid2[:, None], phi[2], 0.0)
    for idx_s, w_s in ((res.idx_stage0[2], res.w_stage0[2]), (res.idx_stage1[2], res.w_stage1[2])):
        _assert_compression_invariants(p_ref2, phi2_clean, idx_s, w_s, 16, tol_moment=1.0e-12)
        assert bool(np.all(idx_s[w_s > 0.0] < 24))
    assert abs(float(res.ess_frac[2]) - 24.0 / 47.0) < 1.0e-6

    # Root 3 cleanly zeroed.
    assert res.ess_frac[3] == 0.0
    assert bool(np.all(res.w_stage0[3] == 0.0))

    # Valid (wv > 0) non-finite phi must raise ValueError matching 1D validation.
    phi_bad = phi.copy()
    phi_bad[0, 5, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        compress_worlds_two_stage_np(worlds, wv, log_w, phi_bad, k_stage0=16, k_stage1=16, seed=1)
    with pytest.raises(ValueError, match="finite"):
        randomized_moment_compress_batch(
            np.full((2, 16), 1.0 / 16.0),
            np.where(np.arange(16)[None, :, None] == 0, np.inf, np.zeros((2, 16, 3))),
            8,
            seed=1,
        )


def test_wave32a_p2_small_scale_cols_and_non_divisible_k_fast_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wave-32A P2 regression: small-scale cols kept, K=191 stays on fast path without 1D fallback."""
    rng = np.random.default_rng(3206)

    # 1. Small-scale non-collinear column with span in (1e-14, 1e-12) must NEVER be dropped,
    # while an exact affine-collinear column IS dropped.
    g_s, k_s = 16, 96
    phi_sc = np.empty((g_s, k_s, 4), dtype=np.float64)
    phi_sc[:, :, 0] = rng.standard_normal((g_s, k_s))
    phi_sc[:, :, 1] = 2.5 * phi_sc[:, :, 0] - 1.25  # globally affine-collinear with col 0
    phi_sc[:, :, 2] = rng.uniform(-1.0e-13, 1.0e-13, size=(g_s, k_s))  # span ~ 2e-13
    phi_sc[:, :, 3] = rng.uniform(0.0, 5.0e-14, size=(g_s, k_s))  # span ~ 5e-14 > 1e-14
    pruned_sc = _prune_globally_collinear_cols(phi_sc, 1.0e-12)
    assert pruned_sc.shape == (g_s, k_s, 3)

    p_sc = np.full((g_s, k_s), 1.0 / k_s, dtype=np.float64)
    idx_sc, w_sc = randomized_moment_compress_batch(p_sc, phi_sc, 32, seed=3207)
    for g in range(g_s):
        _assert_compression_invariants(
            p_sc[g], phi_sc[g], idx_sc[g], w_sc[g], 32, tol_moment=1.0e-12
        )
        for col in (2, 3):
            col_err = abs(float(w_sc[g] @ phi_sc[g, idx_sc[g], col] - p_sc[g] @ phi_sc[g, :, col]))
            assert col_err < 1.0e-23

    # 2. Non-divisible K=191 -> 32 stays on vectorized batch fast path through Round 2 (0 1D fallbacks).
    import hydra3_v8.balanced_compress as bc_mod

    fallback_calls = 0
    orig_1d = bc_mod.randomized_moment_compress_1d

    def _counting_1d(*args: object, **kwargs: object) -> tuple[np.ndarray, np.ndarray]:
        nonlocal fallback_calls
        fallback_calls += 1
        return orig_1d(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(bc_mod, "randomized_moment_compress_1d", _counting_1d)
    g_k, k_odd, d_k, k_tgt = 16, 191, 20, 32
    p_odd = np.full((g_k, k_odd), 1.0 / k_odd, dtype=np.float64)
    phi_odd = rng.standard_normal((g_k, k_odd, d_k))
    idx_f, w_f, ok_f = _compress_batch_tree_fast(
        p_odd, phi_odd, k_tgt, np.random.default_rng(3208), 1.0e-12
    )
    assert bool(np.all(ok_f))
    assert fallback_calls == 0, f"Expected 0 Round-2 1D fallbacks on K=191, got {fallback_calls}"
    for g in range(g_k):
        _assert_compression_invariants(
            p_odd[g], phi_odd[g], idx_f[g], w_f[g], k_tgt, tol_moment=1.0e-12
        )


def test_wave38b_quiet_turn_ess_recovery_and_heavy_world_splitting() -> None:
    """Test A: quiet (`r_eff=1`) & light-threat (`r_eff=6`) ESS recovery + heavy-world splitting."""
    rng = np.random.default_rng(3801)
    k_in, k_tgt = 192, 32
    p = _skewed_infonce_p_with_heavy_world(rng, k_in=k_in, p0=0.25, target_ess=13.7)
    ess_192 = 1.0 / float(np.sum(p * p))
    assert abs(ess_192 - 13.7) < 0.05
    assert abs(float(p[0]) - 0.25) < 1.0e-12

    inv_k = 1.0 / float(k_tgt)

    # 1. r_eff = 1 (quiet turn: both D=0 and constant-column D=6).
    for phi_q in (np.empty((k_in, 0), dtype=np.float64), np.full((k_in, 6), 3.0, dtype=np.float64)):
        idx_new, w_new = randomized_moment_compress_1d(p, phi_q, k_tgt, rng, box_split=True)
        _assert_compression_invariants(p, phi_q, idx_new, w_new, k_tgt, tol_moment=1.0e-12)
        ess_new = 1.0 / float(np.sum(w_new * w_new))
        assert abs(ess_new - float(k_tgt)) < 1.0e-12, f"Expected ESS==32.0, got {ess_new:.4f}"
        p0_mask = (idx_new == 0) & (w_new > 0.0)
        assert int(np.sum(p0_mask)) >= 7
        assert bool(np.all(w_new[p0_mask] <= inv_k + 1.0e-12))

        idx_old, w_old = randomized_moment_compress_1d(p, phi_q, k_tgt, rng, box_split=False)
        ess_old = 1.0 / float(np.sum(w_old * w_old))
        assert ess_old < 12.0, f"Expected legacy ESS < 12, got {ess_old:.2f}"
        # Legacy unbounded Cube never splits heavy worlds (at most 1 slot, can even drop p_0!).
        assert int(np.sum((idx_old == 0) & (w_old > 0.0))) <= 1

    # Also verify batched r_eff = 1 (vectorized pivotal sampling).
    p_b = np.broadcast_to(p, (16, k_in)).copy()
    phi_q_b = np.zeros((16, k_in, 4), dtype=np.float64)
    idx_qb, w_qb = randomized_moment_compress_batch(p_b, phi_q_b, k_tgt, seed=3802, box_split=True)
    for g in range(16):
        ess_g = 1.0 / float(np.sum(w_qb[g] * w_qb[g]))
        assert abs(ess_g - float(k_tgt)) < 1.0e-12
        p0_g = (idx_qb[g] == 0) & (w_qb[g] > 0.0)
        assert int(np.sum(p0_g)) >= 7
        assert bool(np.all(w_qb[g, p0_g] <= inv_k + 1.0e-12))

    # 2. r_eff = 6 (light threat: D=5 full rank AND rank-6 embedded in D=18 collinear cols).
    phi_5 = rng.standard_normal((k_in, 5))
    phi_18_rank6 = np.column_stack([phi_5, phi_5 @ rng.standard_normal((5, 13)) + 2.0])
    for phi_lt in (phi_5, phi_18_rank6):
        ess_old_list: list[float] = []
        for _ in range(12):
            idx_new, w_new = randomized_moment_compress_1d(p, phi_lt, k_tgt, rng, box_split=True)
            _assert_compression_invariants(p, phi_lt, idx_new, w_new, k_tgt, tol_moment=1.0e-12)
            ess_new = 1.0 / float(np.sum(w_new * w_new))
            assert ess_new >= 24.0, f"Expected box_split ESS >= 24.0, got {ess_new:.2f}"
            p0_mask = (idx_new == 0) & (w_new > 0.0)
            assert int(np.sum(p0_mask)) >= 7
            assert bool(np.all(w_new[p0_mask] <= inv_k + 1.0e-12))

            idx_old, w_old = randomized_moment_compress_1d(p, phi_lt, k_tgt, rng, box_split=False)
            ess_old_list.append(1.0 / float(np.sum(w_old * w_old)))
            assert int(np.sum((idx_old == 0) & (w_old > 0.0))) <= 1
        assert float(np.mean(ess_old_list)) < 12.0

    # Batched r_eff = 6 verification.
    phi_5_b = np.broadcast_to(phi_5, (16, k_in, 5)).copy()
    idx_ltb, w_ltb = randomized_moment_compress_batch(
        p_b, phi_5_b, k_tgt, seed=3803, box_split=True
    )
    for g in range(16):
        _assert_compression_invariants(p, phi_5, idx_ltb[g], w_ltb[g], k_tgt, tol_moment=1.0e-12)
        ess_g = 1.0 / float(np.sum(w_ltb[g] * w_ltb[g]))
        assert ess_g >= 24.0
        p0_g = (idx_ltb[g] == 0) & (w_ltb[g] > 0.0)
        assert int(np.sum(p0_g)) >= 7
        assert bool(np.all(w_ltb[g, p0_g] <= inv_k + 1.0e-12))


def test_wave38b_exact_pathwise_moments_across_ranks() -> None:
    """Test B: exact pathwise moment preservation < 1e-12 and slots <= k_target for r_eff in {1,4,12,24,31}."""
    rng = np.random.default_rng(3804)
    k_in, k_tgt = 192, 32

    for r_eff in (1, 4, 12, 24, 31):
        d_in = r_eff - 1
        phi = (
            rng.standard_normal((k_in, d_in)) if d_in > 0 else np.empty((k_in, 0), dtype=np.float64)
        )
        # Test uniform, skewed Case A (`m_tot < cap`), and super-skewed Case B (`m_tot >= cap`).
        p_cases = (
            np.full(k_in, 1.0 / k_in, dtype=np.float64),
            _skewed_infonce_p_with_heavy_world(rng, k_in=k_in, p0=0.20, target_ess=18.0),
            _sharp_weights(rng, k_in, scale=3.2),
        )
        for p in p_cases:
            for _ in range(4):
                idx, w = randomized_moment_compress_1d(p, phi, k_tgt, rng, box_split=True)
                _assert_compression_invariants(p, phi, idx, w, k_tgt, tol_moment=1.0e-12)
                assert int(np.sum(w > 0.0)) <= k_tgt

        # Also verify batch path for this exact r_eff.
        g_b = 12
        p_b = np.stack(
            [p_cases[g % len(p_cases)] for g in range(g_b)],
            axis=0,
        )
        phi_b = rng.standard_normal((g_b, k_in, d_in)) if d_in > 0 else np.empty((g_b, k_in, 0))
        idx_b, w_b = randomized_moment_compress_batch(p_b, phi_b, k_tgt, seed=3810 + r_eff)
        for g in range(g_b):
            _assert_compression_invariants(
                p_b[g], phi_b[g], idx_b[g], w_b[g], k_tgt, tol_moment=1.0e-12
            )
            assert int(np.sum(w_b[g] > 0.0)) <= k_tgt

    # Heterogeneous batch mixing r_eff in {1, 4, 12, 24, 31} in a single batch call.
    r_mix = (1, 4, 12, 24, 31)
    g_mix = 25
    phi_mix = np.zeros((g_mix, k_in, 30), dtype=np.float64)
    p_mix = np.empty((g_mix, k_in), dtype=np.float64)
    for g in range(g_mix):
        rg = r_mix[g % len(r_mix)]
        if rg > 1:
            phi_mix[g, :, : rg - 1] = rng.standard_normal((k_in, rg - 1))
        p_mix[g] = _sharp_weights(rng, k_in, scale=2.0) if g % 2 == 0 else np.full(k_in, 1.0 / k_in)
    idx_m, w_m = randomized_moment_compress_batch(p_mix, phi_mix, k_tgt, seed=3850, box_split=True)
    for g in range(g_mix):
        _assert_compression_invariants(
            p_mix[g], phi_mix[g], idx_m[g], w_m[g], k_tgt, tol_moment=1.0e-12
        )
        assert int(np.sum(w_m[g] > 0.0)) <= k_tgt


def test_wave38b_box_split_martingale_unbiasedness_4000_trials() -> None:
    """Test C: exact martingale unbiasedness across 4,000 draws (heavy split + rare tail worlds)."""
    rng = np.random.default_rng(3805)
    k_in, d_in, k_tgt = 64, 5, 32
    n_trials = 4000

    phi = rng.standard_normal((k_in, d_in))
    # Mix heavy fractional split worlds (`p0=0.23`, `p1=0.085`), exact-integer world (`p2=0.125`),
    # moderate interior worlds, and rare tail worlds (`p61=1/64`, `p62=0.008`, `p63=0.005`).
    p = np.empty(k_in, dtype=np.float64)
    p[0] = 0.23
    p[1] = 0.085
    p[2] = 0.125
    p[61] = 1.0 / 64.0
    p[62] = 0.008
    p[63] = 0.005
    p[3:61] = (1.0 - float(p[0] + p[1] + p[2] + p[61] + p[62] + p[63])) / 58.0
    p /= float(np.sum(p))

    m_mat = np.column_stack([np.ones(k_in, dtype=np.float64), phi])
    q_mat, _ = np.linalg.qr(m_mat, mode="reduced")
    u_raw = np.sin(2.1 * phi[:, 0]) * np.cos(1.9 * phi[:, 1]) + 0.4 * (phi[:, 2] ** 3)
    u_orth = u_raw - q_mat @ (q_mat.T @ u_raw)
    u_orth /= float(np.linalg.norm(u_orth))
    exact_u = float(p @ u_orth)
    exact_mom = p @ phi

    # 1. 1D box_split=True across 4,000 independent draws via np.bincount.
    p_acc = np.zeros(k_in, dtype=np.float64)
    p_sq = np.zeros(k_in, dtype=np.float64)
    u_draws = np.empty(n_trials, dtype=np.float64)
    max_mom_err = 0.0
    for t in range(n_trials):
        idx, w = randomized_moment_compress_1d(p, phi, k_tgt, rng, box_split=True)
        max_mom_err = max(max_mom_err, float(np.max(np.abs(w @ phi[idx] - exact_mom))))
        u_draws[t] = float(w @ u_orth[idx])
        p_t = np.bincount(idx, weights=w, minlength=k_in)
        p_acc += p_t
        p_sq += p_t * p_t

    assert max_mom_err < 1.0e-12
    u_se = float(np.std(u_draws, ddof=1)) / math.sqrt(n_trials)
    assert abs(float(np.mean(u_draws)) - exact_u) < 3.5 * u_se

    p_mean = p_acc / n_trials
    p_var = np.maximum(p_sq / n_trials - p_mean * p_mean, 0.0)
    p_se = np.sqrt(p_var / n_trials)
    err_vec = np.abs(p_mean - p)
    assert bool(np.all(err_vec < 4.0 * p_se + 1.0e-13)), (
        f"1D unbiasedness exceeded 4*SE: max ratio {float(np.max(err_vec / np.maximum(p_se, 1e-13))):.2f}"
    )

    # 2. Batched box_split=True across 4,000 independent draws (both r_eff=6 and r_eff=1).
    for d_test in (d_in, 0):
        phi_t = phi if d_test > 0 else np.empty((k_in, 0), dtype=np.float64)
        p_b = np.broadcast_to(p, (2000, k_in)).copy()
        phi_b = np.broadcast_to(phi_t, (2000, k_in, d_test)).copy()
        acc_b = np.zeros(k_in, dtype=np.float64)
        sq_b = np.zeros(k_in, dtype=np.float64)
        for rep in range(2):
            idx_b, w_b = randomized_moment_compress_batch(
                p_b, phi_b, k_tgt, seed=3860 + 10 * d_test + rep, box_split=True
            )
            for g in range(2000):
                p_t = np.bincount(idx_b[g], weights=w_b[g], minlength=k_in)
                acc_b += p_t
                sq_b += p_t * p_t
        pm_b = acc_b / n_trials
        pse_b = np.sqrt(np.maximum(sq_b / n_trials - pm_b * pm_b, 0.0) / n_trials)
        assert bool(np.all(np.abs(pm_b - p) < 4.0 * pse_b + 1.0e-13)), (
            f"Batch D={d_test} unbiasedness exceeded 4*SE"
        )


def test_wave38b_rare_ron_survival_and_two_stage_latency() -> None:
    """Test D: 1,000/1,000 rare 1/64 Ron survival + high ESS + G=64 192->32+32 < 0.5 ms/root."""
    # Part 1: SeqHalving rare 1/64 event counterexample with box_split=True.
    k_in, k_stage0 = 64, 32
    n_trials = 1000
    p = np.full(k_in, 1.0 / k_in, dtype=np.float64)
    phi_e = np.zeros((k_in, 1), dtype=np.float64)
    phi_e[0, 0] = 1.0

    u_mat = np.zeros((4, k_in), dtype=np.float64)
    u_mat[1, :] = 0.012
    u_mat[2, :] = 0.010
    u_mat[3, :] = -0.020
    u_mat[1, 0] -= 1.0
    u_mat[2, 0] -= 1.0

    rng = np.random.default_rng(3806)
    a_selected = 0
    ess_vals = np.empty(n_trials, dtype=np.float64)
    for t in range(n_trials):
        idx, w = randomized_moment_compress_1d(p, phi_e, k_stage0, rng, box_split=True)
        w0 = float(np.sum(w[idx == 0]))
        assert abs(w0 - 1.0 / 64.0) < 1.0e-13
        scores = u_mat[:, idx] @ w
        if int(np.argmax(scores)) == 0:
            a_selected += 1
        ess_vals[t] = 1.0 / float(np.sum(w * w))
    assert a_selected == n_trials
    assert float(np.mean(ess_vals)) > 30.0

    # Part 2: Benchmark G=64, K=192 -> 32+32 latency (< 0.5 ms/root) across r_eff={1, 6, 12}.
    g_sz, k_prop = 64, 192
    worlds = rng.integers(0, 4, size=(g_sz, k_prop, 4, 37), dtype=np.uint8)
    wv = np.ones((g_sz, k_prop), dtype=np.uint8)
    log_w = rng.standard_normal((g_sz, k_prop)) * 2.1
    p_true = np.exp(log_w - np.max(log_w, axis=1, keepdims=True))
    p_true /= np.sum(p_true, axis=1, keepdims=True)
    g_ar = np.arange(g_sz, dtype=np.intp)[:, None]

    for r_eff in (1, 6, 12):
        d_in = r_eff - 1
        phi_b = (
            rng.standard_normal((g_sz, k_prop, d_in))
            if d_in > 0
            else np.empty((g_sz, k_prop, 0), dtype=np.float64)
        )
        # Warmup once.
        res = compress_worlds_two_stage_np(
            worlds, wv, log_w, phi_b, k_stage0=32, k_stage1=32, seed=1
        )
        t0 = time.perf_counter()
        n_rep = 5
        for rep in range(n_rep):
            res = compress_worlds_two_stage_np(
                worlds, wv, log_w, phi_b, k_stage0=32, k_stage1=32, seed=3890 + rep
            )
        ms_total = (time.perf_counter() - t0) * 1000.0 / float(n_rep)
        ms_per_root = ms_total / float(g_sz)
        mean_ess = float(np.mean(1.0 / np.sum(res.w_stage0 * res.w_stage0, axis=1)))
        if d_in > 0:
            err0 = float(
                np.max(
                    np.abs(
                        np.einsum("gk,gkd->gd", res.w_stage0, phi_b[g_ar, res.idx_stage0])
                        - np.einsum("gk,gkd->gd", p_true, phi_b)
                    )
                )
            )
            err1 = float(
                np.max(
                    np.abs(
                        np.einsum("gk,gkd->gd", res.w_stage1, phi_b[g_ar, res.idx_stage1])
                        - np.einsum("gk,gkd->gd", p_true, phi_b)
                    )
                )
            )
            max_err = max(err0, err1)
        else:
            max_err = 0.0
        print(
            f"[BENCH Wave-38B G=64 K=192->32+32 r_eff={r_eff:2d}] "
            f"{ms_total:.2f}ms ({ms_per_root:.3f}ms/root, ESS={mean_ess:.2f}/32, err={max_err:.2e})"
        )
        assert max_err < 1.0e-12
        assert ms_per_root < 0.5, f"r_eff={r_eff}: {ms_per_root:.3f}ms/root >= 0.5ms/root"
