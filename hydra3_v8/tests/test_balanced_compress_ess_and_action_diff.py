from __future__ import annotations

try:
    from _balanced_compress_common import (
        _assert_compression_invariants,
        _f32_to_bf16_u16,
        _pack_w3_mean_bp,
        _soft_placement_utility_np,
        build_action_diff_compression_features_np,
        compress_worlds_two_stage_np,
        compute_compression_ess_stats,
        math,
        np,
    )
except ModuleNotFoundError:
    from hydra3_v8.tests._balanced_compress_common import (
        _assert_compression_invariants,
        _f32_to_bf16_u16,
        _pack_w3_mean_bp,
        _soft_placement_utility_np,
        build_action_diff_compression_features_np,
        compress_worlds_two_stage_np,
        compute_compression_ess_stats,
        math,
        np,
    )


def test_report6_compute_compression_ess_stats_and_two_stage_phi_stage1() -> None:
    """Breakthrough #7 (§14.6): ess_slot vs ess_hidden telemetry + distinct phi_stage1 two-stage."""
    # 1. Unique indices: ess_slot == ess_hidden identically (1D and 2D).
    idx_u = np.arange(32, dtype=np.int32)
    w_u = np.full(32, 1.0 / 32.0, dtype=np.float64)
    es_u, eh_u = compute_compression_ess_stats(idx_u, w_u)
    assert es_u.shape == () and eh_u.shape == ()
    assert math.isclose(float(es_u), 32.0, rel_tol=0.0, abs_tol=1.0e-12)
    assert math.isclose(float(eh_u), 32.0, rel_tol=0.0, abs_tol=1.0e-12)

    w_skew_u = np.array([0.5, 0.25, 0.15, 0.10, 0.0, 0.0], dtype=np.float64)
    idx_skew_u = np.array([10, 20, 30, 40, 10, 50], dtype=np.int32)
    es_su, eh_su = compute_compression_ess_stats(idx_skew_u, w_skew_u)
    exp_su = 1.0 / float(np.sum(w_skew_u * w_skew_u))
    assert math.isclose(float(es_su), exp_su, abs_tol=1.0e-12)
    assert math.isclose(float(eh_su), exp_su, abs_tol=1.0e-12)

    # 2. Replicated heavy world: 26 slots of world 7 + 3 slots of worlds {8,9,10} at 1/29 + 3 zero pads.
    idx_rep = np.array([7] * 26 + [8, 9, 10, 11, 12, 13], dtype=np.int32)
    w_rep = np.array([1.0 / 29.0] * 29 + [0.0, 0.0, 0.0], dtype=np.float64)
    es_r, eh_r = compute_compression_ess_stats(idx_rep, w_rep)
    exp_eh = 1.0 / ((26.0 / 29.0) ** 2 + 3.0 * (1.0 / 29.0) ** 2)
    assert math.isclose(float(es_r), 29.0, abs_tol=1.0e-12)
    assert math.isclose(float(eh_r), exp_eh, abs_tol=1.0e-12)
    assert float(es_r) > float(eh_r)

    # 3. Batched 2D including an all-zero invalid row.
    idx_2d = np.stack([idx_u, idx_rep, np.zeros(32, dtype=np.int32)], axis=0)
    w_2d = np.stack([w_u, w_rep, np.zeros(32, dtype=np.float64)], axis=0)
    es_2d, eh_2d = compute_compression_ess_stats(idx_2d, w_2d)
    assert es_2d.shape == (3,) and eh_2d.shape == (3,)
    assert math.isclose(float(es_2d[0]), 32.0, abs_tol=1.0e-12)
    assert math.isclose(float(eh_2d[0]), 32.0, abs_tol=1.0e-12)
    assert math.isclose(float(es_2d[1]), 29.0, abs_tol=1.0e-12)
    assert math.isclose(float(eh_2d[1]), exp_eh, abs_tol=1.0e-12)
    assert float(es_2d[2]) == 0.0 and float(eh_2d[2]) == 0.0

    # 4. Two-stage compression with distinct phi_stage0 (rank<=4) and phi_stage1 (rank<=2).
    rng = np.random.default_rng(6005)
    g_sz, k_prop = 12, 192
    worlds = rng.integers(0, 4, size=(g_sz, k_prop, 4, 37), dtype=np.uint8)
    wv = np.ones((g_sz, k_prop), dtype=np.uint8)
    wv[0, :] = 0  # invalid root
    log_w = rng.standard_normal((g_sz, k_prop)) * 2.3
    log_w[1, 0] = 6.0  # heavy world root
    phi0 = rng.standard_normal((g_sz, k_prop, 3))  # Stage 0: 4 actions -> 3 diffs (r <= 4)
    phi1 = rng.standard_normal((g_sz, k_prop, 1))  # Stage 1: 2 survivors -> 1 diff (r <= 2)

    res = compress_worlds_two_stage_np(
        worlds,
        wv,
        log_w,
        phi0,
        k_stage0=32,
        k_stage1=32,
        seed=6006,
        rank_cap_mode=True,
        phi_stage1=phi1,
    )
    # NamedTuple arity backward-compatible (11 fields), telemetry exposed via properties.
    assert len(res) == 11
    assert res.ess_slot_stage0[0] == 0.0 and res.ess_hidden_stage0[0] == 0.0
    assert res.ess_slot_stage1[0] == 0.0 and res.ess_hidden_stage1[0] == 0.0

    for g in range(1, g_sz):
        lw = log_w[g] - float(np.max(log_w[g]))
        p_g = np.exp(np.maximum(lw, -700.0))
        p_g /= float(np.sum(p_g))
        _assert_compression_invariants(p_g, phi0[g], res.idx_stage0[g], res.w_stage0[g], 32)
        _assert_compression_invariants(p_g, phi1[g], res.idx_stage1[g], res.w_stage1[g], 32)
        assert float(np.max(res.w_stage0[g])) <= 1.0 / 29.0 + 1.0e-12
        assert float(np.max(res.w_stage1[g])) <= 1.0 / 31.0 + 1.0e-12
        assert float(res.ess_slot_stage0[g]) >= 29.0 - 1.0e-9
        assert float(res.ess_slot_stage1[g]) >= 31.0 - 1.0e-9
        assert float(res.ess_slot_stage0[g]) >= float(res.ess_hidden_stage0[g]) - 1.0e-12
        assert float(res.ess_slot_stage1[g]) >= float(res.ess_hidden_stage1[g]) - 1.0e-12
    # Heavy world root 1 strictly separates slot ESS from hidden-world ESS.
    assert float(res.ess_slot_stage0[1]) > 2.0 * float(res.ess_hidden_stage0[1])
    assert float(res.ess_slot_stage1[1]) > 2.0 * float(res.ess_hidden_stage1[1])


def test_report6_action_diff_features_scoring_avoid4_and_rank_cap_e2e() -> None:
    """Breakthrough #6 + #7: dealer 6x vs 4x, multi-ron, Avoid4 cliff, and rank-cap exact preservation."""
    # Part 1: Exact dealer 6x vs non-dealer 4x, honba/kyotaku, multi-ron, high-bit face 33.
    g_sz, k_sz = 2, 4
    phys = np.zeros((g_sz, k_sz, 3, 4), dtype=np.uint32)
    tok = np.zeros((g_sz, 39, 128), dtype=np.uint16)

    for g in range(g_sz):
        for s in range(4):
            tok[g, 34 + s, 12] = _f32_to_bf16_u16(0.25)  # all 25,000 pts
        tok[g, 38, 7] = _f32_to_bf16_u16(0.5)  # South 1
    # Root 0: opp 0 is dealer, honba=2 (+600), kyotaku=1 (+1000).
    tok[0, 35, 4] = _f32_to_bf16_u16(1.0)
    tok[0, 38, 12] = _f32_to_bf16_u16(2.0 / 8.0)
    tok[0, 38, 13] = _f32_to_bf16_u16(1.0 / 4.0)
    # Root 1: no opp is dealer (Hero is dealer), honba=0, kyotaku=0.

    shortlist = np.array([[4, 10, 33, -1], [4, 10, 33, 20]], dtype=np.int32)

    # World k=0: opp 0 has legal Ron on face 4 with mean_bp=2000 (dealer 12k vs non-dealer 8k).
    phys[:, 0, 0, 1] = np.uint32(1 << 4)
    phys[:, 0, 0, 3] = _pack_w3_mean_bp(2000)

    # World k=1: opp 1 (non-dealer on both roots) has legal Ron on face 10 with mean_bp=240 (1000 pts).
    phys[:, 1, 1, 1] = np.uint32(1 << 10)
    phys[:, 1, 1, 3] = _pack_w3_mean_bp(240)

    # World k=2: multi-ron on face 33 (bit 3 in w2!) by opp 0 (bp=2000) AND opp 2 (bp=1000).
    phys[:, 2, 0, 2] = np.uint32(1 << 3)
    phys[:, 2, 0, 3] = _pack_w3_mean_bp(2000)
    phys[:, 2, 2, 2] = np.uint32(1 << 3)
    phys[:, 2, 2, 3] = _pack_w3_mean_bp(1000)

    # World k=3: single Ron on face 33 by opp 0 alone (bp=2000) for multi-ron dominance check.
    phys[:, 3, 0, 2] = np.uint32(1 << 3)
    phys[:, 3, 0, 3] = _pack_w3_mean_bp(2000)

    payoff = (90.0, 45.0, 0.0, -135.0)
    pay_arr = np.asarray(payoff, dtype=np.float64)
    phi_diff, ctrl_all = build_action_diff_compression_features_np(
        phys, tok, shortlist, payoff=payoff, incumbent_col=0
    )
    assert phi_diff.shape == (g_sz, k_sz, 3) and phi_diff.dtype == np.float64
    assert ctrl_all.shape == (g_sz, k_sz, 4) and ctrl_all.dtype == np.float64

    # Non-Ron worlds & padded slot -1 have exact 0.0 control value.
    assert ctrl_all[0, 0, 3] == 0.0
    assert ctrl_all[0, 1, 0] == 0.0
    assert ctrl_all[1, 0, 1] == 0.0

    # Exact score-transfer verification on root 0 k=0 (dealer 6x: 12000 + 600 honba, +1000 kyotaku).
    u_r0 = float(_soft_placement_utility_np(np.array([25000.0] * 4), np.array(0.5), pay_arr))
    sc_r0_k0 = np.array([25000.0 - 12600.0, 25000.0 + 13600.0, 25000.0, 25000.0])
    exp_r0_k0 = float(_soft_placement_utility_np(sc_r0_k0, np.array(0.5), pay_arr)) - u_r0
    assert math.isclose(float(ctrl_all[0, 0, 0]), exp_r0_k0, abs_tol=1.0e-12)

    # Exact score-transfer verification on root 1 k=0 (non-dealer 4x: 8000, 0 honba/kyotaku).
    sc_r1_k0 = np.array([25000.0 - 8000.0, 25000.0 + 8000.0, 25000.0, 25000.0])
    exp_r1_k0 = float(_soft_placement_utility_np(sc_r1_k0, np.array(0.5), pay_arr)) - u_r0
    assert math.isclose(float(ctrl_all[1, 0, 0]), exp_r1_k0, abs_tol=1.0e-12)
    assert ctrl_all[0, 0, 0] < ctrl_all[1, 0, 0] < 0.0  # dealer 6x + bonus strictly worse than 4x

    # Exact ceil-100 non-dealer 240bp -> 1000 pts on root 1 k=1.
    sc_r1_k1 = np.array([25000.0 - 1000.0, 25000.0, 25000.0 + 1000.0, 25000.0])
    exp_r1_k1 = float(_soft_placement_utility_np(sc_r1_k1, np.array(0.5), pay_arr)) - u_r0
    assert math.isclose(float(ctrl_all[1, 1, 1]), exp_r1_k1, abs_tol=1.0e-12)

    # Exact multi-ron on root 0 k=2: opp 0 (dealer, first winner) gets 12000+600+1000=13600,
    # opp 2 (non-dealer) gets 4000, Hero pays 12000+4000+600=16600.
    sc_r0_k2 = np.array([25000.0 - 16600.0, 25000.0 + 13600.0, 25000.0, 25000.0 + 4000.0])
    exp_r0_k2 = float(_soft_placement_utility_np(sc_r0_k2, np.array(0.5), pay_arr)) - u_r0
    assert math.isclose(float(ctrl_all[0, 2, 2]), exp_r0_k2, abs_tol=1.0e-12)
    assert ctrl_all[0, 2, 2] < ctrl_all[0, 3, 2] < 0.0  # double ron strictly worse than single ron

    # Paired differences check (`incumbent_col=0` and `incumbent_col=2`).
    for j, c in enumerate((1, 2, 3)):
        assert np.allclose(phi_diff[:, :, j], ctrl_all[:, :, c] - ctrl_all[:, :, 0], atol=1.0e-12)
    phi_inc2, _ = build_action_diff_compression_features_np(
        phys, tok, shortlist, payoff=payoff, incumbent_col=2
    )
    for j, c in enumerate((0, 1, 3)):
        assert np.allclose(phi_inc2[:, :, j], ctrl_all[:, :, c] - ctrl_all[:, :, 2], atol=1.0e-12)

    # Part 2: Avoid4 placement cliff sensitivity (Report #6 §13.3):
    # Losing 2,000 pts near 4th has strictly larger |C_m| than losing 8,000 pts safely in 2nd!
    tok_cliff = np.zeros((2, 39, 128), dtype=np.float32)
    # Root 0: Hero=14,500 (3rd, +1,000 above 4th), opps=[40,000, 32,000, 13,500], South 3 (0.75).
    tok_cliff[0, 34:38, 12] = np.array([14500.0, 40000.0, 32000.0, 13500.0]) / 100000.0
    tok_cliff[0, 38, 7] = 0.75
    # Root 1: Hero=33,000 (safely 2nd), opps=[45,000, 12,000, 10,000], South 3 (0.75).
    tok_cliff[1, 34:38, 12] = np.array([33000.0, 45000.0, 12000.0, 10000.0]) / 100000.0
    tok_cliff[1, 38, 7] = 0.75

    phys_cliff = np.zeros((2, 2, 3, 4), dtype=np.uint32)
    # Root 0 k=0: lose 2,000 pts (bp=500, non-dealer) to 4th place (opp 2).
    phys_cliff[0, 0, 2, 1] = np.uint32(1 << 5)
    phys_cliff[0, 0, 2, 3] = _pack_w3_mean_bp(500)
    # Root 1 k=0: lose 8,000 pts (bp=2000, non-dealer) to 1st place (opp 0).
    phys_cliff[1, 0, 0, 1] = np.uint32(1 << 5)
    phys_cliff[1, 0, 0, 3] = _pack_w3_mean_bp(2000)

    sl_cliff = np.array([[5, 6], [5, 6]], dtype=np.int32)
    _, ctrl_cliff = build_action_diff_compression_features_np(
        phys_cliff, tok_cliff, sl_cliff, payoff=payoff
    )
    loss_2k_near_4th = abs(float(ctrl_cliff[0, 0, 0]))
    loss_8k_safe_2nd = abs(float(ctrl_cliff[1, 0, 0]))
    assert loss_2k_near_4th > 10.0 * loss_8k_safe_2nd, (
        f"Expected Avoid4 cliff |C(-2k near 4th)|={loss_2k_near_4th:.2f} >> "
        f"|C(-8k safe 2nd)|={loss_8k_safe_2nd:.2f}"
    )

    # Part 3: per_world_ron_du direct override + M=2 / M=1 / M=0 shapes.
    rng = np.random.default_rng(6007)
    du_ov = rng.standard_normal((2, 4, 2))
    phi_ov, ctrl_ov = build_action_diff_compression_features_np(
        phys, tok, np.array([[4, 10], [4, 10]], dtype=np.int32), per_world_ron_du=du_ov
    )
    assert np.array_equal(ctrl_ov, du_ov)
    assert phi_ov.shape == (2, 4, 1)
    assert np.allclose(phi_ov[:, :, 0], du_ov[:, :, 1] - du_ov[:, :, 0], atol=1.0e-12)

    phi_m1, ctrl_m1 = build_action_diff_compression_features_np(
        phys, tok, np.array([[4], [10]], dtype=np.int32)
    )
    assert phi_m1.shape == (2, 4, 0) and ctrl_m1.shape == (2, 4, 1)

    # Part 4: End-to-end exact pathwise preservation of all 3 paired action differences
    # C_{1b}, C_{2b}, C_{3b} under rank_cap_mode=True with ESS_slot >= 29.0 (and >= 31.0 for M=2).
    g_e2e, k_e2e = 24, 192
    phys_e2e = np.zeros((g_e2e, k_e2e, 3, 4), dtype=np.uint32)
    tok_e2e = np.zeros((g_e2e, 39, 128), dtype=np.float32)
    sl_e2e = rng.integers(0, 34, size=(g_e2e, 4), dtype=np.int32)
    for g in range(g_e2e):
        # Ensure 4 distinct shortlist faces per root so all 3 action differences are active.
        sl_e2e[g] = rng.choice(34, size=4, replace=False).astype(np.int32)
        sc = rng.uniform(12000.0, 38000.0, size=4)
        tok_e2e[g, 34:38, 12] = (sc / 100000.0).astype(np.float32)
        tok_e2e[g, 35 + (g % 3), 4] = 1.0
        tok_e2e[g, 38, 7] = float(rng.uniform(0.1, 1.0))
        tok_e2e[g, 38, 12] = float(rng.integers(0, 4)) / 8.0
        tok_e2e[g, 38, 13] = float(rng.integers(0, 3)) / 4.0
        for o in range(3):
            # Populate realistic Ron events across the 4 shortlist tiles with varying bp.
            hit_worlds = rng.random(k_e2e) < 0.18
            for k in np.flatnonzero(hit_worlds).tolist():
                f_pick = int(sl_e2e[g, int(rng.integers(0, 4))])
                if f_pick < 32:
                    phys_e2e[g, k, o, 1] |= np.uint32(1 << f_pick)
                else:
                    phys_e2e[g, k, o, 2] |= np.uint32(1 << (2 + (f_pick - 32)))
                bp_pick = int(rng.choice([240, 480, 960, 2000, 3000]))
                phys_e2e[g, k, o, 3] = _pack_w3_mean_bp(bp_pick)

    phi4, ctrl4 = build_action_diff_compression_features_np(
        phys_e2e, tok_e2e, sl_e2e, payoff=payoff
    )
    phi2, _ = build_action_diff_compression_features_np(
        phys_e2e, tok_e2e, sl_e2e[:, :2], payoff=payoff
    )
    assert phi4.shape == (g_e2e, k_e2e, 3)
    assert phi2.shape == (g_e2e, k_e2e, 1)

    worlds_e2e = rng.integers(0, 4, size=(g_e2e, k_e2e, 4, 37), dtype=np.uint8)
    wv_e2e = np.ones((g_e2e, k_e2e), dtype=np.uint8)
    log_w_e2e = rng.standard_normal((g_e2e, k_e2e)) * 2.1
    log_w_e2e[0, 0] = 6.5  # strong heavy-world peak

    res_e2e = compress_worlds_two_stage_np(
        worlds_e2e,
        wv_e2e,
        log_w_e2e,
        phi4,
        k_stage0=32,
        k_stage1=32,
        seed=6008,
        rank_cap_mode=True,
        phi_stage1=phi2,
    )
    for g in range(g_e2e):
        lw = log_w_e2e[g] - float(np.max(log_w_e2e[g]))
        p_g = np.exp(np.maximum(lw, -700.0))
        p_g /= float(np.sum(p_g))

        # Exact pathwise preservation of all 3 paired action differences C_{1b}, C_{2b}, C_{3b}!
        for c in (1, 2, 3):
            diff_exact = float(p_g @ (ctrl4[g, :, c] - ctrl4[g, :, 0]))
            diff_comp = float(
                res_e2e.w_stage0[g]
                @ (ctrl4[g, res_e2e.idx_stage0[g], c] - ctrl4[g, res_e2e.idx_stage0[g], 0])
            )
            assert abs(diff_comp - diff_exact) < 1.0e-11
        assert float(np.max(res_e2e.w_stage0[g])) <= 1.0 / 29.0 + 1.0e-12
        assert float(res_e2e.ess_slot_stage0[g]) >= 29.0 - 1.0e-9

        # Stage 1 (2 survivors -> 1 paired difference): ESS_slot >= 31.0, max_w <= 1/31!
        diff1_exact = float(p_g @ (ctrl4[g, :, 1] - ctrl4[g, :, 0]))
        diff1_comp = float(
            res_e2e.w_stage1[g]
            @ (ctrl4[g, res_e2e.idx_stage1[g], 1] - ctrl4[g, res_e2e.idx_stage1[g], 0])
        )
        assert abs(diff1_comp - diff1_exact) < 1.0e-11
        assert float(np.max(res_e2e.w_stage1[g])) <= 1.0 / 31.0 + 1.0e-12
        assert float(res_e2e.ess_slot_stage1[g]) >= 31.0 - 1.0e-9


def test_wave74c_theorem115_arena_payoff_default_and_threading() -> None:
    """Lean Theorem #115: Arena (1.0, 0.6, 0.0, -1.2) default & explicit payoff=u4 threading."""
    import inspect
    from types import SimpleNamespace

    from hydra3_v8 import _runtime as rt
    from hydra3_v8 import blind_fork_eval as bfe
    from hydra3_v8 import search_v8_tpu as sv8

    sig = inspect.signature(build_action_diff_compression_features_np)
    assert sig.parameters["payoff"].default == (1.0, 0.6, 0.0, -1.2)

    rng = np.random.default_rng(7401)
    g_sz, k_prop = 3, 192
    phys = np.zeros((g_sz, k_prop, 3, 4), dtype=np.uint32)
    tok = np.zeros((g_sz, 39, 128), dtype=np.float32)
    sl = np.array([[4, 10, 22, 33], [1, 7, 15, 29], [2, 8, 19, 31]], dtype=np.int32)
    for g in range(g_sz):
        # Asymmetric scores so Arena (40:60:120) vs Tenhou (45:45:135) produce distinct ratios.
        tok[g, 34:38, 12] = np.array([29500.0, 32000.0, 22500.0, 16000.0], dtype=np.float32) / 1e5
        tok[g, 35 + (g % 3), 4] = 1.0
        tok[g, 38, 7] = 0.65
        for o in range(3):
            for k in np.flatnonzero(rng.random(k_prop) < 0.22).tolist():
                f_pick = int(sl[g, int(rng.integers(0, 4))])
                if f_pick < 32:
                    phys[g, k, o, 1] |= np.uint32(1 << f_pick)
                else:
                    phys[g, k, o, 2] |= np.uint32(1 << (2 + (f_pick - 32)))
                phys[g, k, o, 3] = _pack_w3_mean_bp(int(rng.choice([240, 480, 960, 2000])))

    phi_def, ctrl_def = build_action_diff_compression_features_np(phys, tok, sl)
    phi_arena, ctrl_arena = build_action_diff_compression_features_np(
        phys, tok, sl, payoff=(1.0, 0.6, 0.0, -1.2)
    )
    phi_pl120, ctrl_pl120 = build_action_diff_compression_features_np(
        phys, tok, sl, payoff=(90.0, 50.0, -10.0, -130.0)
    )
    _, ctrl_tenhou = build_action_diff_compression_features_np(
        phys, tok, sl, payoff=(90.0, 45.0, 0.0, -135.0)
    )
    assert np.array_equal(phi_def, phi_arena)
    assert np.array_equal(ctrl_def, ctrl_arena)
    # PL120 = 100 * Arena - 10 => exact affine scaling factor 100.0 on settlement deltas.
    assert np.allclose(ctrl_pl120, 100.0 * ctrl_def, rtol=1.0e-12, atol=1.0e-12)
    assert np.allclose(phi_pl120, 100.0 * phi_def, rtol=1.0e-12, atol=1.0e-12)
    # Tenhou has 1:1:3 spacing vs Arena 2:3:6 spacing, so not collinear even up to scalar rescaling.
    nz_t = np.abs(ctrl_def) > 1.0e-4
    ratios = ctrl_tenhou[nz_t] / ctrl_def[nz_t]
    assert float(np.ptp(ratios)) > 1.0

    # Custom payoff propagation through cube_compress_two_stage_packed_np & V8SearchEngine.
    custom_u4 = np.array([1.35, 0.35, -0.35, -1.35], dtype=np.float32)
    _, ctrl_custom = build_action_diff_compression_features_np(phys, tok, sl, payoff=custom_u4)
    assert not np.allclose(ctrl_custom, ctrl_def)

    worlds = np.zeros((g_sz, k_prop, 4, 37), dtype=np.uint8)
    for k in range(k_prop):
        worlds[:, k, 0, 0] = k
    wv = np.ones((g_sz, k_prop), dtype=np.uint8)
    lw = rng.standard_normal((g_sz, k_prop)) * 1.8

    s2_ctx: dict[str, object] = {}
    w_o, _, wt_o, _ = rt.cube_compress_two_stage_packed_np(
        worlds,
        wv,
        lw,
        phys,
        tok,
        64,
        7402,
        shortlist_tile_faces=sl,
        rank_cap_mode=True,
        use_action_diff_features=True,
        payoff=custom_u4,
        stage2_ctx_out=s2_ctx,
    )
    assert np.allclose(np.asarray(s2_ctx["ctrl_all"]), ctrl_custom, atol=1.0e-12)
    for g in range(g_sz):
        lw_g = lw[g] - float(np.max(lw[g]))
        p_g = np.exp(np.maximum(lw_g, -700.0))
        p_g /= float(np.sum(p_g))
        idx_s0 = w_o[g, :32, 0, 0].astype(np.intp)
        w_s0 = 2.0 * wt_o[g, :32]
        for c in (1, 2, 3):
            ex_d = float(p_g @ (ctrl_custom[g, :, c] - ctrl_custom[g, :, 0]))
            cp_d = float(w_s0 @ (ctrl_custom[g, idx_s0, c] - ctrl_custom[g, idx_s0, 0]))
            assert abs(cp_d - ex_d) < 1.0e-11

    class _MockMext:
        def sample_conserved_worlds_b1_b2_batch(
            self, _sp: object, sb_list: list[bytes], *_a: object, **kw: object
        ) -> dict[str, object]:
            gn = len(sb_list)
            kk = int(kw["K"])  # type: ignore[arg-type]
            return {
                "worlds_4x37": worlds[:gn, :kk].copy(),
                "world_valid": wv[:gn, :kk].copy(),
                "log_lik_delta": lw[:gn, :kk].copy(),
            }

        def compute_world_physics_batch(
            self, _sp: object, sb_list: list[bytes], w_in: np.ndarray, *_a: object
        ) -> np.ndarray:
            return phys[: len(sb_list), : int(w_in.shape[1])].copy()

    cfg = sv8.V8SearchConfig(
        cand_ckpt="a.st", opp_ckpt="b.st", k_worlds=64, k_prop=k_prop, resampler="rank_cube"
    )
    eng = sv8.V8SearchEngine(
        cfg=cfg,
        mext=_MockMext(),
        eval_pool=None,
        sp=SimpleNamespace(num_slots=2),
        root_actor_fn=lambda *_a: {},
        portfolio_infer_params=(),
        portfolio_rollout_jits=(),
        pub_splits={},
        rollout_buckets=(),
        wave_cap=64,
        u4_payoff=custom_u4,
        sharding=None,
        b2_logit_bias=0.0,
    )
    s2_eng: dict[str, object] = {}
    eng._sample_hard_worlds(
        [f"R{i}".encode() for i in range(g_sz)],
        tok,
        None,
        None,
        None,
        7403,
        shortlist_tile_faces=sl,
        rank_cube_stage2_ctx=s2_eng,
    )
    assert np.allclose(np.asarray(s2_eng["ctrl_all"]), ctrl_custom, atol=1.0e-12)

    # Also verify blind_fork_eval._sample_worlds_semi_oracle_chunk threads payoff -> cube_compress.
    seen_payoffs: list[object] = []
    orig_cc = rt.cube_compress_two_stage_packed_np

    def _spy_cc(
        *args: object, **kwargs: object
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        seen_payoffs.append(kwargs.get("payoff"))
        return orig_cc(*args, **kwargs)  # type: ignore[arg-type]

    rt.cube_compress_two_stage_packed_np = _spy_cc  # type: ignore[assignment]
    try:
        bfe._sample_worlds_semi_oracle_chunk(
            cfg=cfg,
            mext=_MockMext(),
            sp=SimpleNamespace(num_slots=2),
            mod=SimpleNamespace(
                hero_meta={},
                infonce_meta=None,
                infonce_jit=None,
                infonce_params=None,
                infonce_use_physics=False,
                sharding=None,
            ),
            b2_bias=0.0,
            sb_c=[f"R{i}".encode() for i in range(g_sz)],
            tok_c=tok,
            b1_c=None,
            b2_c=None,
            enc_c=None,
            seed_c=7404,
            ctm=np.zeros((g_sz, 34), dtype=np.uint8),
            sl_mask=np.zeros((g_sz, 34), dtype=np.uint8),
            sb_sn=None,
            sb_mk=None,
            w_true_c=worlds[:, 0].copy(),
            phys_true_c=phys[:, 0].copy(),
            wtv_c=np.ones((g_sz,), dtype=np.uint8),
            mode="tenpai_non_rii",
            shortlist_tile_faces=sl,
            payoff=custom_u4,
        )
    finally:
        rt.cube_compress_two_stage_packed_np = orig_cc  # type: ignore[assignment]
    assert len(seen_payoffs) == 1
    assert np.allclose(np.asarray(seen_payoffs[0], dtype=np.float32), custom_u4)
