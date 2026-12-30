from __future__ import annotations

try:
    from _balanced_compress_common import (
        _assert_compression_invariants,
        compress_worlds_two_stage_np,
        np,
        order_slots_stratified_prefix_np,
        pytest,
        randomized_moment_compress_1d,
        randomized_moment_compress_batch,
    )
except ModuleNotFoundError:
    from hydra3_v8.tests._balanced_compress_common import (
        _assert_compression_invariants,
        compress_worlds_two_stage_np,
        np,
        order_slots_stratified_prefix_np,
        pytest,
        randomized_moment_compress_1d,
        randomized_moment_compress_batch,
    )


def test_wave82c_theorem67_cube_stage_prefix_guards() -> None:
    """Lean Theorem #67: fail fast when cube resamplers truncate a sorted K//2 stage prefix."""
    from hydra3_v8 import _runtime as rt
    from hydra3_v8 import search_v8_tpu as sv8

    for mode in ("box_split_cube", "rank_cube"):
        with pytest.raises(ValueError, match="Thm #67"):
            sv8.V8SearchConfig(
                cand_ckpt="a.st",
                opp_ckpt="b.st",
                resampler=mode,
                k_worlds=64,
                seq_halving=True,
                shortlist_m=5,
            ).validate()
        with pytest.raises(ValueError, match="Thm #67"):
            sv8.V8SearchConfig(
                cand_ckpt="a.st",
                opp_ckpt="b.st",
                resampler=mode,
                k_worlds=128,
                adaptive_k=True,
                adaptive_k_min=32,
            ).validate()

        sv8.V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            resampler=mode,
            k_worlds=64,
            seq_halving=True,
            shortlist_m=4,
        ).validate()
        sv8.V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            resampler=mode,
            k_worlds=64,
            seq_halving=False,
            shortlist_m=6,
        ).validate()
        sv8.V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            resampler=mode,
            k_worlds=64,
            adaptive_k=True,
            adaptive_k_min=32,
        ).validate()

    # Legacy cube_compress=True alias resolves to box_split_cube and enforces identical Thm #67 guards.
    with pytest.raises(ValueError, match="Thm #67"):
        sv8.V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            cube_compress=True,
            k_worlds=64,
            seq_halving=True,
            shortlist_m=5,
        ).validate()
    with pytest.raises(ValueError, match="Thm #67"):
        sv8.V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            cube_compress=True,
            k_worlds=128,
            adaptive_k=True,
            adaptive_k_min=32,
        ).validate()
    sv8.V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        cube_compress=True,
        k_worlds=64,
        seq_halving=True,
        shortlist_m=4,
    ).validate()
    sv8.V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        cube_compress=True,
        k_worlds=64,
        adaptive_k=True,
        adaptive_k_min=32,
    ).validate()

    # Non-cube vdc resampler remains unrestricted under M>=5 seq_halving and small adaptive_k_min.
    sv8.V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        resampler="vdc",
        k_worlds=64,
        seq_halving=True,
        shortlist_m=6,
    ).validate()
    sv8.V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        resampler="vdc",
        k_worlds=128,
        adaptive_k=True,
        adaptive_k_min=32,
    ).validate()

    # allow_zero_k=True (k_worlds=0) bypasses world-stage guards cleanly.
    rt.validate_v8_config(
        sv8.V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            resampler="rank_cube",
            k_worlds=0,
            seq_halving=True,
            shortlist_m=6,
        ),
        sv8._VALID_OPP_TYPES,
        allow_zero_k=True,
    )


def test_wave118a_order_slots_stratified_prefix_parity_and_lean169_counterexample() -> None:
    """Lean #169: verify bit-exact parity on degenerate masks and exact prefix starvation fix."""
    # 1. Exact descending-sort starvation counterexample:
    # K=32, 24 ordinary w=0.038 (sum 0.912) + 8 rare w=0.011 (sum 0.088), total = 1.000.
    k_sz = 32
    w_ord = 0.038
    w_rare = 0.011
    weights = np.empty(k_sz, dtype=np.float64)
    rare_mask = np.zeros(k_sz, dtype=bool)
    # Interleave input indices arbitrarily so stable tie-breaking is exercised too.
    rare_src = np.array([2, 5, 9, 14, 18, 21, 27, 30], dtype=np.intp)
    rare_mask[rare_src] = True
    weights[~rare_mask] = w_ord
    weights[rare_mask] = w_rare
    assert abs(float(np.sum(weights)) - 1.0) < 1.0e-15

    # Standard descending sort (and rare_mask=None / all-False / all-True) gives 0/16 rare in prefix_16.
    desc_ref = np.argsort(-weights, kind="mergesort")
    assert np.array_equal(order_slots_stratified_prefix_np(weights, None, prefix_k=16), desc_ref)
    assert np.array_equal(
        order_slots_stratified_prefix_np(weights, np.zeros(k_sz, dtype=bool), prefix_k=16),
        desc_ref,
    )
    assert np.array_equal(
        order_slots_stratified_prefix_np(weights, np.ones(k_sz, dtype=bool), prefix_k=16),
        desc_ref,
    )
    assert int(np.sum(rare_mask[desc_ref[:8]])) == 0
    assert int(np.sum(rare_mask[desc_ref[:16]])) == 0
    assert float(np.sum(weights[desc_ref[:16]][rare_mask[desc_ref[:16]]])) == 0.0

    # Stratified prefix ordering fixes starvation across EVERY prefix 1 <= k <= 32.
    perm = order_slots_stratified_prefix_np(weights, rare_mask, prefix_k=16)
    perm_dup = order_slots_stratified_prefix_np(weights, rare_mask, prefix_k=16)
    assert np.array_equal(perm, perm_dup)
    assert perm.shape == (k_sz,)
    assert perm.dtype == np.intp
    assert len(set(perm.tolist())) == k_sz
    assert set(perm.tolist()) == set(range(k_sz))

    # Exact lossless multiset preservation: zero change to sum(w) and full-K expectation sum(w * phi).
    rng = np.random.default_rng(11801)
    phi = rng.standard_normal((k_sz, 7))
    w_ord_p = weights[perm]
    rm_ord_p = rare_mask[perm]
    assert abs(float(np.sum(w_ord_p)) - float(np.sum(weights))) < 1.0e-15
    assert float(np.max(np.abs(w_ord_p @ phi[perm] - weights @ phi))) < 1.0e-14

    # Lean #169 invariant: >= 1 rare world and rare_mass >= w_rare in EVERY prefix 1 <= k <= 32.
    for k in range(1, k_sz + 1):
        r_k = int(np.sum(rm_ord_p[:k]))
        m_k = float(np.sum(w_ord_p[:k][rm_ord_p[:k]]))
        assert r_k >= 1, f"prefix_{k} starved rare worlds"
        assert m_k >= w_rare - 1.0e-15, f"prefix_{k} rare mass {m_k} < {w_rare}"

    # Exact proportional share (25%) in prefix_8, prefix_16, and full K=32.
    assert int(np.sum(rm_ord_p[:8])) == 2
    assert int(np.sum(rm_ord_p[:16])) == 4
    assert int(np.sum(rm_ord_p[:32])) == 8

    # 2. Heterogeneous weights: heaviest positive-weight rare at slot 0, within-stratum descending.
    w_het = np.linspace(0.040, 0.032, 24, dtype=np.float64)
    w_rare_het = np.array(
        [0.005, 0.014, 0.009, 0.017, 0.006, 0.012, 0.008, 0.011], dtype=np.float64
    )
    w_full = np.empty(k_sz, dtype=np.float64)
    w_full[~rare_mask] = w_het
    w_full[rare_mask] = w_rare_het
    w_full /= float(np.sum(w_full))
    w_rare_max = float(np.max(w_full[rare_mask]))

    perm_h = order_slots_stratified_prefix_np(w_full, rare_mask, prefix_k=16)
    assert bool(rare_mask[perm_h[0]])
    assert abs(float(w_full[perm_h[0]]) - w_rare_max) < 1.0e-15
    w_h_ord = w_full[perm_h]
    rm_h_ord = rare_mask[perm_h]
    assert bool(np.all(np.diff(w_h_ord[rm_h_ord]) <= 0.0))
    assert bool(np.all(np.diff(w_h_ord[~rm_h_ord]) <= 0.0))
    for k in range(1, k_sz + 1):
        assert float(np.sum(w_h_ord[:k][rm_h_ord[:k]])) >= w_rare_max - 1.0e-15

    # 3. 2D batched parity: rows with no rare or all rare keep exact descending order; mixed stratify.
    w_2d = np.vstack([weights, w_full, weights, w_full])
    rm_2d = np.vstack(
        [
            np.zeros(k_sz, dtype=bool),
            rare_mask,
            np.ones(k_sz, dtype=bool),
            rare_mask,
        ]
    )
    perm_2d_none = order_slots_stratified_prefix_np(w_2d, None, prefix_k=16)
    assert np.array_equal(perm_2d_none, np.argsort(-w_2d, axis=1, kind="mergesort"))
    perm_2d = order_slots_stratified_prefix_np(w_2d, rm_2d, prefix_k=16)
    assert np.array_equal(perm_2d[0], np.argsort(-w_2d[0], kind="mergesort"))
    assert np.array_equal(perm_2d[1], perm_h)
    assert np.array_equal(perm_2d[2], np.argsort(-w_2d[2], kind="mergesort"))
    assert np.array_equal(perm_2d[3], perm_h)


def test_wave118a_order_slots_stratified_prefix_edge_cases_and_zero_padding() -> None:
    """Exhaustive sweep over (K, R, prefix_k), zero-weight padding, empty arrays, and validation."""
    rng = np.random.default_rng(11802)

    for k_sz in (1, 2, 7, 16, 32):
        w_base = rng.uniform(0.01, 0.05, size=k_sz)
        for r_cnt in range(k_sz + 1):
            rm = np.zeros(k_sz, dtype=bool)
            if r_cnt > 0:
                rare_idx = rng.choice(k_sz, size=r_cnt, replace=False)
                rm[rare_idx] = True
                # Force rare weights strictly below ordinary weights to stress starvation.
                w = np.where(rm, w_base * 0.2, w_base + 0.1)
            else:
                w = w_base.copy()
            for p_k in (1, 4, 8, 16, 32, 64):
                perm = order_slots_stratified_prefix_np(w, rm, prefix_k=p_k)
                assert perm.shape == (k_sz,)
                assert len(set(perm.tolist())) == k_sz
                if r_cnt == 0 or r_cnt == k_sz:
                    assert np.array_equal(perm, np.argsort(-w, kind="mergesort"))
                    continue
                p_eff = min(p_k, k_sz)
                o_cnt = k_sz - r_cnt
                expected_r_pref = min(
                    r_cnt,
                    p_eff,
                    max(1, p_eff - o_cnt, round((p_eff * r_cnt) / float(k_sz))),
                )
                assert bool(rm[perm[0]])
                assert float(w[perm[0]]) == float(np.max(w[rm]))
                assert int(np.sum(rm[perm[:p_eff]])) == expected_r_pref
                assert bool(np.all(np.diff(w[perm][rm[perm]]) <= 0.0))
                assert bool(np.all(np.diff(w[perm][~rm[perm]]) <= 0.0))

    # Zero-weight padded slots (even if flagged rare!) must stay at the tail after positive worlds.
    w_pad = np.array([0.30, 0.25, 0.20, 0.15, 0.06, 0.04, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    rm_pad = np.array([False, False, False, False, True, True, True, False, True, False])
    perm_pad = order_slots_stratified_prefix_np(w_pad, rm_pad, prefix_k=4)
    assert len(set(perm_pad.tolist())) == 10
    assert bool(np.all(w_pad[perm_pad[:6]] > 0.0))
    assert bool(np.all(w_pad[perm_pad[6:]] == 0.0))
    assert int(perm_pad[0]) == 4  # heaviest positive-weight rare slot (0.06)
    assert np.array_equal(perm_pad[6:], np.array([6, 7, 8, 9], dtype=np.intp))

    # Zero-weight-only rare slots fall back bit-exactly to standard descending sort.
    rm_zero_rare = np.array([False, False, False, False, False, False, True, True, False, False])
    assert np.array_equal(
        order_slots_stratified_prefix_np(w_pad, rm_zero_rare, prefix_k=4),
        np.argsort(-w_pad, kind="mergesort"),
    )

    # Empty shapes.
    assert order_slots_stratified_prefix_np(np.empty((0,), dtype=np.float64), None).shape == (0,)
    assert order_slots_stratified_prefix_np(
        np.empty((0, 8), dtype=np.float64), np.empty((0, 8), dtype=bool)
    ).shape == (0, 8)
    assert order_slots_stratified_prefix_np(
        np.empty((3, 0), dtype=np.float64), np.empty((3, 0), dtype=bool)
    ).shape == (3, 0)

    # Validation errors.
    with pytest.raises(ValueError, match="1D"):
        order_slots_stratified_prefix_np(np.ones((2, 2, 2)), None)
    with pytest.raises(ValueError, match="prefix_k"):
        order_slots_stratified_prefix_np(w_pad, rm_pad, prefix_k=0)
    with pytest.raises(ValueError, match="rare_mask"):
        order_slots_stratified_prefix_np(w_pad, np.zeros(5, dtype=bool))


def test_wave118a_rare_mask_wired_into_1d_batch_and_two_stage_compression() -> None:
    """Verify rare_mask wiring across 1D, batch, and two-stage compression with exact parity."""
    rng = np.random.default_rng(11803)
    g_sz, k_prop, k_tgt = 12, 192, 32

    # Construct a distribution where rare worlds have small total probability (~1.5% across 4
    # indicator features) so rank_cube puts ~28 ordinary worlds at equal 1/28 weight and pushes
    # the rare residual worlds into slots 28..31 under standard descending sort!
    p_batch = np.full((g_sz, k_prop), 1.0, dtype=np.float64)
    rare_batch = np.zeros((g_sz, k_prop), dtype=bool)
    phi_batch = np.zeros((g_sz, k_prop, 4), dtype=np.float64)
    for g in range(g_sz):
        rare_ids = np.array([3, 17, 61, 140], dtype=np.intp)
        rare_batch[g, rare_ids] = True
        p_batch[g, :] = 0.985 / float(k_prop - rare_ids.size)
        p_batch[g, rare_ids] = 0.015 / float(rare_ids.size)
        for col, r_i in enumerate(rare_ids.tolist()):
            phi_batch[g, r_i, col] = 1.0

    # 1. randomized_moment_compress_1d: bit-exact parity for None / all-False / all-True,
    # and lossless stratified placement when rare_mask is passed.
    i0_none, w0_none = randomized_moment_compress_1d(
        p_batch[0], phi_batch[0], k_tgt, 11810, rank_cap_mode=True
    )
    i0_false, w0_false = randomized_moment_compress_1d(
        p_batch[0],
        phi_batch[0],
        k_tgt,
        11810,
        rank_cap_mode=True,
        rare_mask=np.zeros(k_prop, dtype=bool),
    )
    i0_true, w0_true = randomized_moment_compress_1d(
        p_batch[0],
        phi_batch[0],
        k_tgt,
        11810,
        rank_cap_mode=True,
        rare_mask=np.ones(k_prop, dtype=bool),
    )
    assert np.array_equal(i0_none, i0_false) and np.array_equal(w0_none, w0_false)
    assert np.array_equal(i0_none, i0_true) and np.array_equal(w0_none, w0_true)
    # Standard descending sort starves prefix_16 completely (0/16 rare worlds!).
    assert int(np.sum(rare_batch[0, i0_none[:16]])) == 0

    i0_strat, w0_strat = randomized_moment_compress_1d(
        p_batch[0],
        phi_batch[0],
        k_tgt,
        11810,
        rank_cap_mode=True,
        rare_mask=rare_batch[0],
        prefix_k=16,
    )
    _assert_compression_invariants(p_batch[0], phi_batch[0], i0_strat, w0_strat, k_tgt)
    assert sorted(zip(i0_none.tolist(), w0_none.tolist())) == sorted(
        zip(i0_strat.tolist(), w0_strat.tolist())
    )
    assert bool(rare_batch[0, i0_strat[0]])
    assert int(np.sum(rare_batch[0, i0_strat[:8]])) >= 1
    assert int(np.sum(rare_batch[0, i0_strat[:16]])) >= 2

    # 2. randomized_moment_compress_batch: bit-exact parity + lossless prefix preservation.
    ib_none, wb_none = randomized_moment_compress_batch(
        p_batch, phi_batch, k_tgt, seed=11811, rank_cap_mode=True
    )
    ib_false, wb_false = randomized_moment_compress_batch(
        p_batch,
        phi_batch,
        k_tgt,
        seed=11811,
        rank_cap_mode=True,
        rare_mask=np.zeros_like(rare_batch),
    )
    assert np.array_equal(ib_none, ib_false) and np.array_equal(wb_none, wb_false)
    assert int(np.sum(rare_batch[np.arange(g_sz)[:, None], ib_none[:, :16]])) == 0

    ib_strat, wb_strat = randomized_moment_compress_batch(
        p_batch,
        phi_batch,
        k_tgt,
        seed=11811,
        rank_cap_mode=True,
        rare_mask=rare_batch,
        prefix_k=16,
    )
    for g in range(g_sz):
        _assert_compression_invariants(p_batch[g], phi_batch[g], ib_strat[g], wb_strat[g], k_tgt)
        assert sorted(zip(ib_none[g].tolist(), wb_none[g].tolist())) == sorted(
            zip(ib_strat[g].tolist(), wb_strat[g].tolist())
        )
        assert bool(rare_batch[g, ib_strat[g, 0]])
        assert int(np.sum(rare_batch[g, ib_strat[g, :16]])) == 2

    # Quiet r_eff==1 batch (pivotal path) also preserves bit-exact parity for all-False/None
    # and moves rare slots into prefix_16 when rare_mask is active.
    phi_zero = np.zeros((g_sz, k_prop, 0), dtype=np.float64)
    iq_none, wq_none = randomized_moment_compress_batch(p_batch, phi_zero, k_tgt, seed=11812)
    iq_false, wq_false = randomized_moment_compress_batch(
        p_batch, phi_zero, k_tgt, seed=11812, rare_mask=np.zeros_like(rare_batch)
    )
    assert np.array_equal(iq_none, iq_false) and np.array_equal(wq_none, wq_false)
    rare_q = np.zeros((g_sz, k_prop), dtype=bool)
    rare_q[:, 180:] = True  # tail proposal indices that pivotal outputs at the end
    iq_strat, wq_strat = randomized_moment_compress_batch(
        p_batch, phi_zero, k_tgt, seed=11812, rare_mask=rare_q, prefix_k=16
    )
    for g in range(g_sz):
        assert sorted(zip(iq_none[g].tolist(), wq_none[g].tolist())) == sorted(
            zip(iq_strat[g].tolist(), wq_strat[g].tolist())
        )
        if bool(np.any(rare_q[g, iq_none[g]])):
            assert bool(rare_q[g, iq_strat[g, 0]])

    # 3. compress_worlds_two_stage_np: payload & extra_arrays alignment + invalid-root safety.
    worlds = rng.integers(0, 4, size=(g_sz, k_prop, 4, 37), dtype=np.uint8)
    extra = rng.standard_normal((g_sz, k_prop, 3)).astype(np.float32)
    wv = np.ones((g_sz, k_prop), dtype=np.uint8)
    wv[2, :] = 0  # completely invalid root must stay zeroed safely
    log_w = np.log(p_batch)

    res_none = compress_worlds_two_stage_np(
        worlds,
        wv,
        log_w,
        phi_batch,
        k_stage0=k_tgt,
        k_stage1=k_tgt,
        seed=11813,
        extra_arrays=(extra,),
        rank_cap_mode=True,
    )
    res_false = compress_worlds_two_stage_np(
        worlds,
        wv,
        log_w,
        phi_batch,
        k_stage0=k_tgt,
        k_stage1=k_tgt,
        seed=11813,
        extra_arrays=(extra,),
        rank_cap_mode=True,
        rare_mask=np.zeros_like(rare_batch),
    )
    assert np.array_equal(res_none.idx_stage0, res_false.idx_stage0)
    assert np.array_equal(res_none.w_stage0, res_false.w_stage0)
    assert np.array_equal(res_none.idx_stage1, res_false.idx_stage1)
    assert np.array_equal(res_none.w_stage1, res_false.w_stage1)

    res_strat = compress_worlds_two_stage_np(
        worlds,
        wv,
        log_w,
        phi_batch,
        k_stage0=k_tgt,
        k_stage1=k_tgt,
        seed=11813,
        extra_arrays=(extra,),
        rank_cap_mode=True,
        rare_mask=rare_batch,
        prefix_k=16,
    )
    assert np.allclose(res_none.ess_slot_stage0, res_strat.ess_slot_stage0, atol=1.0e-12)
    assert np.allclose(res_none.ess_hidden_stage0, res_strat.ess_hidden_stage0, atol=1.0e-12)
    assert np.allclose(res_none.ess_slot_stage1, res_strat.ess_slot_stage1, atol=1.0e-12)
    assert np.allclose(res_none.ess_hidden_stage1, res_strat.ess_hidden_stage1, atol=1.0e-12)
    assert bool(np.all(res_strat.w_stage0[2] == 0.0))
    assert bool(np.all(res_strat.worlds_stage0[2] == 0))
    assert bool(np.all(res_strat.extra_stage0[0][2] == 0))

    for g in range(g_sz):
        if g == 2:
            continue
        for idx_s, w_s, wo_s, ex_s in (
            (
                res_strat.idx_stage0[g],
                res_strat.w_stage0[g],
                res_strat.worlds_stage0[g],
                res_strat.extra_stage0[0][g],
            ),
            (
                res_strat.idx_stage1[g],
                res_strat.w_stage1[g],
                res_strat.worlds_stage1[g],
                res_strat.extra_stage1[0][g],
            ),
        ):
            _assert_compression_invariants(p_batch[g], phi_batch[g], idx_s, w_s, k_tgt)
            assert bool(rare_batch[g, idx_s[0]])
            assert int(np.sum(rare_batch[g, idx_s[:16]])) == 2
            assert np.array_equal(wo_s, worlds[g, idx_s])
            assert np.array_equal(ex_s, extra[g, idx_s])

    # Validation errors on bad rare_mask shape / prefix_k.
    with pytest.raises(ValueError, match="rare_mask"):
        randomized_moment_compress_1d(p_batch[0], phi_batch[0], k_tgt, 0, rare_mask=np.zeros(4))
    with pytest.raises(ValueError, match="prefix_k"):
        randomized_moment_compress_1d(p_batch[0], phi_batch[0], k_tgt, 0, prefix_k=0)
    with pytest.raises(ValueError, match="rare_mask"):
        randomized_moment_compress_batch(p_batch, phi_batch, k_tgt, rare_mask=np.zeros((2, 2)))
    with pytest.raises(ValueError, match="prefix_k"):
        randomized_moment_compress_batch(p_batch, phi_batch, k_tgt, prefix_k=0)
    with pytest.raises(ValueError, match="rare_mask"):
        compress_worlds_two_stage_np(worlds, wv, log_w, phi_batch, rare_mask=np.zeros((2, 2)))
    with pytest.raises(ValueError, match="prefix_k"):
        compress_worlds_two_stage_np(worlds, wv, log_w, phi_batch, prefix_k=0)
