from __future__ import annotations

try:
    from _balanced_compress_common import (
        _assert_compression_invariants,
        _batch_box_flight_np,
        _batch_reduce_groups_np,
        _box_flight_tableau_window_1d,
        _compress_batch_box_split_hetero_band,
        _compress_batch_box_split_same_r,
        _prune_globally_collinear_cols,
        _sharp_weights,
        _skewed_infonce_p_with_heavy_world,
        compute_compression_ess_stats,
        math,
        np,
        pytest,
        randomized_moment_compress_1d,
        randomized_moment_compress_batch,
    )
except ModuleNotFoundError:
    from hydra3_v8.tests._balanced_compress_common import (
        _assert_compression_invariants,
        _batch_box_flight_np,
        _batch_reduce_groups_np,
        _box_flight_tableau_window_1d,
        _compress_batch_box_split_hetero_band,
        _compress_batch_box_split_same_r,
        _prune_globally_collinear_cols,
        _sharp_weights,
        _skewed_infonce_p_with_heavy_world,
        compute_compression_ess_stats,
        math,
        np,
        pytest,
        randomized_moment_compress_1d,
        randomized_moment_compress_batch,
    )


def test_wave44b_box_flight_window_cap_ones_and_chunk_boundary_support() -> None:
    """Wave-44B P0: window `_refactor_window` strictly obeys `cap_ones`, no chunk support overflow."""
    # 1. Direct window counterexample: on step 0, a small pivot (2^-16) forces `_refactor_window()`
    # when 3 window items hit 1.0 simultaneously and 0 fractional items remain in the local window.
    # Pre-fix, the local `not any(is_f)` shortcut appended all 3 ones, violating `cap_ones=1`.
    m_b = np.array(
        [
            [1.0, 1.0, 1.0, 1.0, 1.0],
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    eps = 2.0**-16
    t6 = np.array([-1.0, -1.0, 1.0, 2.0 - eps, eps], dtype=np.float64)
    t5 = np.full(5, 0.2, dtype=np.float64)
    m_sub = np.column_stack([m_b, m_b @ t5, m_b @ t6])
    a_step = 0.25 - 2.0e-16
    u_init = np.array(
        [
            0.75 - 1.0e-16,
            0.75 - 1.0e-16,
            0.25 + 1.0e-16,
            (2.0 - eps) * 0.25 + 2.0e-16,
            eps * a_step,
            0.0,
            0.75,
        ],
        dtype=np.float64,
    )
    u_work = u_init.copy()
    ones_loc, surv = _box_flight_tableau_window_1d(
        m_sub, np.arange(7, dtype=np.intp), u_work, 1, np.random.default_rng(2), 1.0e-12
    )
    assert len(ones_loc) == 1
    assert int(surv.size) == 2
    assert bool(np.all(u_work[surv] >= 1.0 - 1.0e-12))
    u_after = np.zeros(7, dtype=np.float64)
    u_after[ones_loc] = 1.0
    u_after[surv] = u_work[surv]
    assert float(np.max(np.abs(m_sub @ u_after - m_sub @ u_init))) < 1.0e-12

    # 2. End-to-end 1D & Batch chunk-boundary `k_target=64` regression: chunk 0 hits the exact
    # `_refactor_window` 3-ones state with `cap_need=1` while chunk 1+ still hold fractional mass.
    t_s0 = np.array([0.5, 0.5, 0.0, 0.25, -0.25], dtype=np.float64)
    beta0 = 0.8
    u_basis = np.array(
        [
            0.75 - 1.0e-16 - 0.5 * beta0,
            0.75 - 1.0e-16 - 0.5 * beta0,
            0.25 + 1.0e-16,
            (2.0 - eps) * 0.25 + 2.0e-16 - 0.25 * beta0,
            0.25 * beta0 + eps * a_step,
        ],
        dtype=np.float64,
    )
    u_win = np.concatenate([u_basis, [beta0, 0.75]])
    rem_mass = 6.0 - float(np.sum(u_win))
    n_tail = 80
    u_all = np.concatenate([[58.0], u_win, np.full(n_tail, rem_mass / n_tail, dtype=np.float64)])
    p = u_all / 64.0

    rng_phi = np.random.default_rng(4401)
    m_tail = np.vstack([np.ones(n_tail), rng_phi.uniform(0.0, 1.0, size=(4, n_tail))])
    m_0 = np.array([[1.0], [0.25], [0.25], [0.25], [0.25]], dtype=np.float64)
    m_full = np.column_stack([m_0, m_b, m_b @ t_s0, m_b @ t6, m_tail])
    phi = m_full[1:, :].T

    for seed in range(20):
        idx_1d, w_1d = randomized_moment_compress_1d(
            p, phi, 64, np.random.default_rng(seed), box_split=True
        )
        _assert_compression_invariants(p, phi, idx_1d, w_1d, 64, tol_moment=1.0e-11)

    p_batch = np.broadcast_to(p, (8, int(p.size))).copy()
    phi_batch = np.broadcast_to(phi, (8, int(p.size), 4)).copy()
    idx_b, w_b = randomized_moment_compress_batch(p_batch, phi_batch, 64, seed=4401, box_split=True)
    for g in range(8):
        _assert_compression_invariants(p, phi, idx_b[g], w_b[g], 64, tol_moment=1.0e-11)


def test_wave44b_peeled_root_inf_tableau_no_nan(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave-44B P1: peeled root with `t_j = +-inf` must not poison `u_B` or `p_B` with NaN."""
    import hydra3_v8.balanced_compress as bc_mod

    # Disable tiny-pivot peel on step 1 so a 1e-302 pivot literally overflows step 2 `t_j` to +-inf
    # on root 0 while root 1 stays live and executes `u_B[step_live]` / `p_B[live_ok]`.
    monkeypatch.setattr(bc_mod, "_PIVOT_REL_TOL", 0.0)

    m_b = np.array(
        [
            [1.0, 1.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    t_piv = np.array([5000.0, -4999.0, 1.0e-302], dtype=np.float64)
    t_inf = np.array([-5000.0, 1.0, 5000.0], dtype=np.float64)

    # 1. `_batch_box_flight_np`: step 0 zeros `u_B[0, 2]`, step 1 pivots on 1e-302 -> step 2 +-inf.
    m_bf = np.zeros((2, 6, 3), dtype=np.float64)
    m_bf[0, :3, :] = m_b.T
    m_bf[0, 3, :] = m_b @ np.array([-0.25, 0.0, 1.25], dtype=np.float64)
    m_bf[0, 4, :] = m_b @ t_piv
    m_bf[0, 5, :] = m_b @ t_inf
    u_bf = np.zeros((2, 6), dtype=np.float64)
    u_bf[0] = [0.5, 0.5, 0.25, 0.8, 0.15, 0.10]

    rng = np.random.default_rng(4402)
    m_bf[1, :, 0] = 1.0
    m_bf[1, :, 1:] = rng.uniform(0.0, 1.0, size=(6, 2))
    u_bf[1] = [0.5, 0.45, 0.4, 0.3, 0.2, 0.15]
    cap_ones = np.array([3, 3], dtype=np.intp)

    for seed in range(4):
        o_idx, o_cnt, rem_u, ok = _batch_box_flight_np(
            m_bf, u_bf, cap_ones, np.random.default_rng(seed), 1.0e-305
        )
        assert bool(np.all(ok))
        assert bool(np.all(np.isfinite(rem_u)))
        for g in range(2):
            u_tot = rem_u[g].copy()
            for idx in o_idx[g, : int(o_cnt[g])]:
                u_tot[idx] += 1.0
            assert float(np.max(np.abs(u_tot @ m_bf[g] - u_bf[g] @ m_bf[g]))) < 1.0e-11

    # 2. `_batch_reduce_groups_np`: step 0 zeros `p_B[0, 2]`, step 1 pivots on 1e-302 -> step 2 +-inf.
    m_rg = np.zeros((2, 6, 3), dtype=np.float64)
    m_rg[0, :3, :] = m_b.T
    m_rg[0, 3, :] = m_b @ t_inf
    m_rg[0, 4, :] = m_b @ t_piv
    m_rg[0, 5, :] = m_b @ np.array([4.75, 0.0, -3.75], dtype=np.float64)
    p_rg = np.zeros((2, 6), dtype=np.float64)
    p_rg[0] = [0.40, 0.30, 0.15, 0.06, 0.05, 0.04]
    m_rg[1] = m_bf[1]
    p_rg[1] = np.full(6, 1.0 / 6.0, dtype=np.float64)

    for seed in range(6):
        idx_res, w_res, ok_res = _batch_reduce_groups_np(
            m_rg, p_rg, 3, np.random.default_rng(seed), 1.0e-305
        )
        assert bool(np.all(ok_res))
        assert bool(np.all(np.isfinite(w_res)))
        for g in range(2):
            assert abs(float(np.sum(w_res[g])) - 1.0) < 1.0e-12
            assert (
                float(np.max(np.abs(w_res[g] @ m_rg[g, idx_res[g]] - p_rg[g] @ m_rg[g]))) < 1.0e-11
            )


def test_wave44b_step3_short_cap_ones_cnt_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wave-44B P1: Step 3 routes `ones_cnt < cap` roots through 1D core, never reading zero slots."""
    import hydra3_v8.balanced_compress as bc_mod

    rng = np.random.default_rng(4403)
    b_sz, k_in, k_tgt = 4, 48, 16
    p_b = np.full((b_sz, k_in), 1.0 / k_in, dtype=np.float64)
    # Place distinctive feature spike at index 0 so reading uninitialized `ones_total[0, nc:cap]=0`
    # would immediately blow up moment error and `sum(w)`.
    orig_flight = bc_mod._batch_box_flight_np

    def _short_cap_flight(
        M_b: np.ndarray,
        u_frac: np.ndarray,
        cap_ones: np.ndarray,
        rng_arg: np.random.Generator,
        tol: float,
        *,
        r_per_root: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        # Force root 0 to finish flight early with `f_cnt < cap_ones[0]` and all mass in `rem_u`.
        cap_mod = cap_ones.copy()
        cap_mod[0] = max(0, int(cap_ones[0]) - 4)
        return orig_flight(M_b, u_frac, cap_mod, rng_arg, tol, r_per_root=r_per_root)

    monkeypatch.setattr(bc_mod, "_batch_box_flight_np", _short_cap_flight)

    # 1. `_compress_batch_box_split_same_r` (shared rank r=4, cap=12; root 0 has ones_cnt=8 < 12).
    phi_same = rng.standard_normal((b_sz, k_in, 3))
    phi_same[:, 0, :] = 10.0
    m_same = np.empty((b_sz, k_in, 4), dtype=np.float64)
    m_same[:, :, 0] = 1.0
    m_same[:, :, 1:] = phi_same
    idx_s, w_s, ok_s = _compress_batch_box_split_same_r(
        p_b, m_same, k_tgt, np.random.default_rng(4403), 1.0e-12
    )
    assert bool(np.all(ok_s))
    for g in range(b_sz):
        _assert_compression_invariants(
            p_b[g], phi_same[g], idx_s[g], w_s[g], k_tgt, tol_moment=1.0e-11
        )

    # 2. `_compress_batch_box_split_hetero_band` (ranks [3, 4, 5, 6]; root 0 has ones_cnt < cap_vec[0]).
    r_list = [3, 4, 5, 6]
    m_list: list[np.ndarray] = []
    phi_het: list[np.ndarray] = []
    for rb in r_list:
        ph = rng.standard_normal((k_in, rb - 1))
        ph[0, :] = 10.0
        phi_het.append(ph)
        mg = np.vstack([np.ones(k_in, dtype=np.float64), ph.T])
        m_list.append(mg)
    idx_h, w_h, ok_h = _compress_batch_box_split_hetero_band(
        p_b, m_list, k_tgt, np.random.default_rng(4404), 1.0e-12
    )
    assert bool(np.all(ok_h))
    for g in range(b_sz):
        _assert_compression_invariants(
            p_b[g], phi_het[g], idx_h[g], w_h[g], k_tgt, tol_moment=1.0e-11
        )


def test_wave44b_large_span_collinear_feature_moment_preservation() -> None:
    """Wave-44B P2: large-span (1e6) features with 5e-7 perturbation are not dropped, err < 1e-11."""
    rng = np.random.default_rng(4405)
    g_sz, k_in, k_tgt = 16, 96, 32

    # Root 0 establishes global col_span ~ 1e6; roots 1..15 carry independent 5e-7 signal in col 1.
    # Pre-fix, `max_res <= 1e-12 * 1e6 = 1e-6` falsely dropped col 1, causing ~1e-7 moment error.
    phi = np.zeros((g_sz, k_in, 2), dtype=np.float64)
    base_hi = rng.uniform(-5.0e5, 5.0e5, size=k_in)
    phi[0, :, 0] = base_hi
    phi[0, :, 1] = base_hi
    phi[1:, :, 1] = rng.uniform(-5.0e-7, 5.0e-7, size=(g_sz - 1, k_in))

    pruned = _prune_globally_collinear_cols(phi, 1.0e-12)
    assert pruned.shape == (g_sz, k_in, 2)

    p = np.full((g_sz, k_in), 1.0 / k_in, dtype=np.float64)
    idx, w = randomized_moment_compress_batch(p, phi, k_tgt, seed=4405)
    for g in range(g_sz):
        _assert_compression_invariants(p[g], phi[g], idx[g], w[g], k_tgt, tol_moment=1.0e-11)
        if g >= 1:
            col1_err = abs(float(w[g] @ phi[g, idx[g], 1] - p[g] @ phi[g, :, 1]))
            assert col1_err < 1.0e-18


def test_report6_thm113_rank_cap_500_trials_and_heavy_world_bypass() -> None:
    """Breakthrough #7 / Lean Theorem #113: 550 trials across r in {1,2,4,6,10} + heavy-world bypass."""
    rng = np.random.default_rng(6001)
    k_tgt = 32
    ranks = (1, 2, 4, 6, 10)
    trials_per_rank = 110  # 550 deterministic randomized trials

    for r_nom in ranks:
        d_nom = r_nom - 1
        for trial in range(trials_per_rank):
            mode = trial % 5
            if mode == 0:
                # Dense sharp InfoNCE-like weights (K=192).
                k_in = 192
                p = _sharp_weights(rng, k_in, scale=2.2)
                phi = rng.standard_normal((k_in, d_nom)) if d_nom > 0 else np.empty((k_in, 0))
                r_expected = r_nom
            elif mode == 1:
                # Sparse heavy-world bypass test: n_act <= k_tgt with p_0 = 0.91!
                k_in = 192 if trial % 2 == 0 else 12
                n_act = min(k_in, int(rng.choice([1, 2, 4, 10, 12, 32])))
                p = np.zeros(k_in, dtype=np.float64)
                if n_act == 1:
                    p[0] = 1.0
                else:
                    p[0] = 0.91
                    tail = rng.uniform(0.1, 1.0, size=n_act - 1)
                    p[1:n_act] = 0.09 * (tail / float(np.sum(tail)))
                phi = rng.standard_normal((k_in, d_nom)) if d_nom > 0 else np.empty((k_in, 0))
                r_expected = min(r_nom, n_act)
            elif mode == 2:
                # Rank-deficient constraints: embed true rank r_true <= r_nom inside extra collinear cols.
                k_in = 192
                p = _skewed_infonce_p_with_heavy_world(rng, k_in=k_in, p0=0.45, target_ess=4.5)
                r_true = max(1, r_nom // 2)
                d_true = r_true - 1
                if d_true > 0:
                    base = rng.standard_normal((k_in, d_true))
                    extra = base @ rng.standard_normal((d_true, max(2, d_nom))) + 1.5
                    phi = np.column_stack([base, extra])
                else:
                    phi = np.full((k_in, max(2, d_nom)), 2.5, dtype=np.float64)
                r_expected = r_true
            elif mode == 3:
                # Near-boundary rare event p_rare = 0.001 with exact indicator 1_{rare} + heavy world.
                k_in = 128
                p = np.empty(k_in, dtype=np.float64)
                p[0] = 0.001
                p[1] = 0.55
                p[2:] = (1.0 - 0.551) / float(k_in - 2)
                if d_nom > 0:
                    phi = rng.standard_normal((k_in, d_nom))
                    phi[:, 0] = 0.0
                    phi[0, 0] = 1.0
                else:
                    phi = np.empty((k_in, 0), dtype=np.float64)
                r_expected = r_nom
            else:
                # Uniform K=96 with exact integer/near-integer splits.
                k_in = 96
                p = np.full(k_in, 1.0 / k_in, dtype=np.float64)
                phi = rng.standard_normal((k_in, d_nom)) if d_nom > 0 else np.empty((k_in, 0))
                r_expected = r_nom

            idx, w = randomized_moment_compress_1d(p, phi, k_tgt, rng, rank_cap_mode=True)
            k0_exp = k_tgt - r_expected + 1
            cap_exp = 1.0 / float(k0_exp)

            _assert_compression_invariants(p, phi, idx, w, k_tgt, tol_moment=1.0e-11)
            assert int(np.sum(w > 0.0)) <= k_tgt
            assert float(np.max(w)) <= cap_exp + 1.0e-12, (
                f"r={r_expected} mode={mode}: max(w)={float(np.max(w)):.6f} > 1/{k0_exp}={cap_exp:.6f}"
            )
            ess_slot, ess_hid = compute_compression_ess_stats(idx, w)
            assert float(ess_slot) >= float(k0_exp) - 1.0e-9, (
                f"r={r_expected} mode={mode}: ESS_slot={float(ess_slot):.4f} < {k0_exp}"
            )
            assert float(ess_slot) >= float(ess_hid) - 1.0e-12
            if mode == 1 and float(p[0]) == 0.91 and r_expected < k_tgt:
                # Heavy world p_0 = 0.91 MUST be split into >= floor(K_0 * 0.91) replica slots!
                assert int(np.sum((idx == 0) & (w > 0.0))) >= math.floor(k0_exp * 0.91)
                assert float(ess_slot) > 5.0 * float(ess_hid)
            if mode == 3 and d_nom > 0:
                assert abs(float(np.sum(w[idx == 0])) - 0.001) < 1.0e-12

    # Batched verification: d_eff <= 6 per-root QR tightening + heavy-world bypass + hetero band.
    g_b, k_b = 20, 192
    p_b = np.empty((g_b, k_b), dtype=np.float64)
    phi_b = np.zeros((g_b, k_b, 3), dtype=np.float64)
    r_exp_b = np.empty(g_b, dtype=np.intp)
    for g in range(g_b):
        if g < 4:
            # Quiet r_true = 1 (all constant) with heavy world.
            p_b[g] = _skewed_infonce_p_with_heavy_world(rng, k_in=k_b, p0=0.40, target_ess=5.0)
            phi_b[g] = 1.0
            r_exp_b[g] = 1
        elif g < 10:
            # Rank-deficient d_eff = 3 <= 6: col 1 == col 2 -> r_true = 3 -> tighter K_0 = 30!
            p_b[g] = _skewed_infonce_p_with_heavy_world(rng, k_in=k_b, p0=0.35, target_ess=6.0)
            c0 = rng.standard_normal(k_b)
            c1 = rng.standard_normal(k_b)
            phi_b[g, :, 0] = c0
            phi_b[g, :, 1] = c1
            phi_b[g, :, 2] = 2.0 * c1 - 0.5 * c0 + 3.0
            r_exp_b[g] = 3
        elif g < 16:
            # Full-rank r_true = 4 -> K_0 = 29.
            p_b[g] = _sharp_weights(rng, k_b, scale=2.0)
            phi_b[g] = rng.standard_normal((k_b, 3))
            r_exp_b[g] = 4
        else:
            # Sparse heavy-world n_act = 8 <= k_tgt with p_0 = 0.91 -> bypass fix active!
            p_b[g] = 0.0
            p_b[g, 0] = 0.91
            p_b[g, 1:8] = 0.09 / 7.0
            phi_b[g, :8, :] = rng.standard_normal((8, 3))
            r_exp_b[g] = 4

    idx_b, w_b = randomized_moment_compress_batch(p_b, phi_b, k_tgt, seed=6002, rank_cap_mode=True)
    es_b, eh_b = compute_compression_ess_stats(idx_b, w_b)
    for g in range(g_b):
        k0_g = k_tgt - int(r_exp_b[g]) + 1
        _assert_compression_invariants(
            p_b[g], phi_b[g], idx_b[g], w_b[g], k_tgt, tol_moment=1.0e-11
        )
        assert float(np.max(w_b[g])) <= 1.0 / float(k0_g) + 1.0e-12
        assert float(es_b[g]) >= float(k0_g) - 1.0e-9
        assert float(es_b[g]) >= float(eh_b[g]) - 1.0e-12
        if g >= 16:
            assert int(np.sum((idx_b[g] == 0) & (w_b[g] > 0.0))) >= math.floor(k0_g * 0.91)

    # Also verify hetero band with d_eff = 9 > 6 (`r in {2, 4, 6, 10}`) in batch rank_cap_mode.
    r_het = (2, 4, 6, 10)
    g_h = 16
    p_h = np.stack([_sharp_weights(rng, k_b, scale=2.1) for _ in range(g_h)], axis=0)
    phi_h = np.zeros((g_h, k_b, 9), dtype=np.float64)
    for g in range(g_h):
        rg = r_het[g % len(r_het)]
        phi_h[g, :, : rg - 1] = rng.standard_normal((k_b, rg - 1))
    idx_h, w_h = randomized_moment_compress_batch(p_h, phi_h, k_tgt, seed=6003, rank_cap_mode=True)
    es_h, _ = compute_compression_ess_stats(idx_h, w_h)
    for g in range(g_h):
        rg = r_het[g % len(r_het)]
        k0_g = k_tgt - rg + 1
        _assert_compression_invariants(
            p_h[g], phi_h[g], idx_h[g], w_h[g], k_tgt, tol_moment=1.0e-11
        )
        assert float(np.max(w_h[g])) <= 1.0 / float(k0_g) + 1.0e-12
        assert float(es_h[g]) >= float(k0_g) - 1.0e-9

    # Monte Carlo martingale unbiasedness `|E[w] - p| <= 3.5 SE` across 4,000 draws (`k=32, r=4`).
    k_mc, d_mc, n_mc = 64, 3, 4000
    phi_mc = rng.standard_normal((k_mc, d_mc))
    p_mc = np.empty(k_mc, dtype=np.float64)
    p_mc[0] = 0.35
    p_mc[1] = 0.001
    p_mc[2:] = (1.0 - 0.351) / float(k_mc - 2)

    m_mc = np.column_stack([np.ones(k_mc, dtype=np.float64), phi_mc])
    q_mc, _ = np.linalg.qr(m_mc, mode="reduced")
    u_raw = np.sin(2.0 * phi_mc[:, 0]) + 0.5 * (phi_mc[:, 1] ** 2) - np.cos(1.7 * phi_mc[:, 2])
    u_orth = u_raw - q_mc @ (q_mc.T @ u_raw)
    u_orth /= float(np.linalg.norm(u_orth))
    exact_u = float(p_mc @ u_orth)
    exact_mom = p_mc @ phi_mc

    p_b_mc = np.broadcast_to(p_mc, (n_mc, k_mc)).copy()
    phi_b_mc = np.broadcast_to(phi_mc, (n_mc, k_mc, d_mc)).copy()
    idx_mc, w_mc = randomized_moment_compress_batch(
        p_b_mc, phi_b_mc, k_tgt, seed=6004, rank_cap_mode=True
    )
    es_mc, _ = compute_compression_ess_stats(idx_mc, w_mc)
    assert float(np.min(es_mc)) >= 29.0 - 1.0e-9
    assert float(np.max(w_mc)) <= 1.0 / 29.0 + 1.0e-12
    mom_mc = np.einsum("gk,gkd->gd", w_mc, phi_mc[idx_mc])
    assert float(np.max(np.abs(mom_mc - exact_mom[None, :]))) < 1.0e-11

    u_draws = np.sum(w_mc * u_orth[idx_mc], axis=1)
    u_se = float(np.std(u_draws, ddof=1)) / math.sqrt(n_mc)
    assert abs(float(np.mean(u_draws)) - exact_u) < 3.5 * u_se

    p_acc = np.zeros(k_mc, dtype=np.float64)
    p_sq = np.zeros(k_mc, dtype=np.float64)
    for t in range(n_mc):
        p_t = np.bincount(idx_mc[t], weights=w_mc[t], minlength=k_mc)
        p_acc += p_t
        p_sq += p_t * p_t
    p_mean = p_acc / n_mc
    p_se = np.sqrt(np.maximum(p_sq / n_mc - p_mean * p_mean, 0.0) / n_mc)
    assert bool(np.all(np.abs(p_mean - p_mc) < 3.5 * p_se + 1.0e-13)), (
        f"Max z-score {float(np.max(np.abs(p_mean - p_mc) / np.maximum(p_se, 1e-13))):.2f} >= 3.5"
    )

    # Also check sparse heavy-world (n_act=10 <= 32, p_0=0.91) 1D unbiasedness over 4,000 draws.
    rng_sp = np.random.default_rng(6009)
    n_sp = 4000
    p_sp = np.zeros(10, dtype=np.float64)
    p_sp[0] = 0.91
    p_sp[1:] = 0.01
    phi_sp = rng_sp.standard_normal((10, 3))
    acc_sp = np.zeros(10, dtype=np.float64)
    sq_sp = np.zeros(10, dtype=np.float64)
    for _ in range(n_sp):
        i_s, w_s = randomized_moment_compress_1d(p_sp, phi_sp, k_tgt, rng_sp, rank_cap_mode=True)
        assert float(np.max(w_s)) <= 1.0 / 29.0 + 1.0e-12
        p_t = np.bincount(i_s, weights=w_s, minlength=10)
        acc_sp += p_t
        sq_sp += p_t * p_t
    pm_sp = acc_sp / n_sp
    pse_sp = np.sqrt(np.maximum(sq_sp / n_sp - pm_sp * pm_sp, 0.0) / n_sp)
    assert bool(np.all(np.abs(pm_sp - p_sp) < 3.5 * pse_sp + 1.0e-13))
