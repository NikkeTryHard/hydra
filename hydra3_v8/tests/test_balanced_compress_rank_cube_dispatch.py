from __future__ import annotations

try:
    from _balanced_compress_common import (
        _apply_stratified_slot_order_1d,
        _apply_stratified_slot_order_batch,
        _assert_compression_invariants,
        compress_worlds_two_stage_np,
        np,
        order_slots_stratified_prefix_np,
        pytest,
        randomized_moment_compress_1d,
        randomized_moment_compress_batch,
        sys,
    )
except ModuleNotFoundError:
    from hydra3_v8.tests._balanced_compress_common import (
        _apply_stratified_slot_order_1d,
        _apply_stratified_slot_order_batch,
        _assert_compression_invariants,
        compress_worlds_two_stage_np,
        np,
        order_slots_stratified_prefix_np,
        pytest,
        randomized_moment_compress_1d,
        randomized_moment_compress_batch,
        sys,
    )


def test_wave118a_hardening_phantom_dust_scale_invariance_sentinels_and_all_paths() -> None:
    """Wave-118C hardening regressions: dust snap, tiny weights, NaN/int masks, and all paths."""
    rng = np.random.default_rng(11809)

    # (a) Phantom simplex cancellation dust (<= 1e-14 relative) MUST stay at tail, NEVER slot 0.
    w_dust_only = np.array([0.4, 0.35, 0.25, 1.0e-16, 1.5e-15], dtype=np.float64)
    rm_dust_only = np.array([False, False, False, True, True], dtype=bool)
    perm_dust = order_slots_stratified_prefix_np(w_dust_only, rm_dust_only, prefix_k=4)
    assert np.array_equal(perm_dust, np.argsort(-w_dust_only, kind="mergesort"))
    assert not bool(rm_dust_only[perm_dust[0]])
    assert set(perm_dust[3:].tolist()) == {3, 4}

    w_real_plus_dust = np.array([0.45, 0.44, 0.10, 0.01, 1.0e-16], dtype=np.float64)
    rm_real_plus_dust = np.array([False, False, False, True, True], dtype=bool)
    perm_rpd = order_slots_stratified_prefix_np(w_real_plus_dust, rm_real_plus_dust, prefix_k=4)
    assert int(perm_rpd[0]) == 3  # real rare slot promoted
    assert int(perm_rpd[-1]) == 4  # phantom dust stays at tail

    w_2d_dust = np.vstack([w_dust_only, w_real_plus_dust])
    rm_2d_dust = np.vstack([rm_dust_only, rm_real_plus_dust])
    perm_2d_dust = order_slots_stratified_prefix_np(w_2d_dust, rm_2d_dust, prefix_k=4)
    assert np.array_equal(perm_2d_dust[0], perm_dust)
    assert np.array_equal(perm_2d_dust[1], perm_rpd)

    # (b) Scale invariance: tiny unnormalized positive weights [1e-20, 5e-21] still stratify!
    w_tiny = np.array([1.0e-20, 8.0e-21, 5.0e-21, 2.0e-21], dtype=np.float64)
    rm_tiny = np.array([False, False, True, True], dtype=bool)
    perm_tiny = order_slots_stratified_prefix_np(w_tiny, rm_tiny, prefix_k=2)
    assert int(perm_tiny[0]) == 2  # heaviest tiny rare (5e-21) at slot 0
    assert int(np.sum(rm_tiny[perm_tiny[:2]])) == 1
    assert np.array_equal(perm_tiny, np.array([2, 0, 3, 1], dtype=np.intp))

    # (c) NaN / -inf / -0.0 weights (even if flagged rare) stay at tail + uint8/int32 masks work.
    w_nonfin = np.array([0.5, 0.35, 0.15, np.nan, -np.inf, -0.0], dtype=np.float64)
    rm_bool = np.array([False, False, True, True, True, True], dtype=bool)
    perm_nf_b = order_slots_stratified_prefix_np(w_nonfin, rm_bool, prefix_k=3)
    perm_nf_u8 = order_slots_stratified_prefix_np(w_nonfin, rm_bool.astype(np.uint8), prefix_k=3)
    perm_nf_i32 = order_slots_stratified_prefix_np(w_nonfin, rm_bool.astype(np.int32), prefix_k=3)
    assert np.array_equal(perm_nf_b, perm_nf_u8)
    assert np.array_equal(perm_nf_b, perm_nf_i32)
    assert int(perm_nf_b[0]) == 2  # real rare 0.15 at slot 0
    assert set(perm_nf_b[:3].tolist()) == {0, 1, 2}
    assert set(perm_nf_b[3:].tolist()) == {3, 4, 5}

    # Defensive -1 sentinel & empty rare_mask guards in internal slot-order helpers.
    idx_sent = np.array([0, 1, -1, 2], dtype=np.int32)
    w_sent = np.array([0.5, 0.3, 0.15, 0.05], dtype=np.float64)
    rm_tail_true = np.array([False, False, False, True], dtype=bool)  # index -1 would wrap to True!
    out_i1, out_w1 = _apply_stratified_slot_order_1d(idx_sent, w_sent, rm_tail_true, 2)
    assert np.array_equal(out_i1, idx_sent) and np.array_equal(out_w1, w_sent)
    out_ib, out_wb = _apply_stratified_slot_order_batch(
        idx_sent[None, :], w_sent[None, :], rm_tail_true[None, :], 2
    )
    assert np.array_equal(out_ib[0], idx_sent) and np.array_equal(out_wb[0], w_sent)
    emp_i1, emp_w1 = _apply_stratified_slot_order_1d(
        idx_sent, w_sent, np.empty((0,), dtype=bool), 2
    )
    assert np.array_equal(emp_i1, idx_sent) and np.array_equal(emp_w1, w_sent)
    emp_ib, emp_wb = _apply_stratified_slot_order_batch(
        idx_sent[None, :], w_sent[None, :], np.empty((1, 0), dtype=bool), 2
    )
    assert np.array_equal(emp_ib[0], idx_sent) and np.array_equal(emp_wb[0], w_sent)

    # (d) Exercise same_r (d_eff > 6), box_split=False, valid_mask partial-support, and stage0_only.
    g_sz, k_prop, k_tgt = 8, 192, 32
    p_b = np.full((g_sz, k_prop), 1.0, dtype=np.float64)
    rare_b = np.zeros((g_sz, k_prop), dtype=bool)
    rare_ids = np.array([4, 21, 55, 111], dtype=np.intp)
    rare_b[:, rare_ids] = True
    p_b[:, :] = 0.985 / float(k_prop - rare_ids.size)
    p_b[:, rare_ids] = 0.015 / float(rare_ids.size)

    # d1. same_r path (d_eff=10 > 6 forces _compress_batch_box_split_same_r even in rank_cap_mode).
    phi_10 = rng.standard_normal((g_sz, k_prop, 10))
    for col, r_i in enumerate(rare_ids.tolist()):
        phi_10[:, :, col] = 0.0
        phi_10[:, r_i, col] = 1.0
    for rc_flag in (False, True):
        i_sr_n, w_sr_n = randomized_moment_compress_batch(
            p_b, phi_10, k_tgt, seed=11820, box_split=True, rank_cap_mode=rc_flag
        )
        i_sr_s, w_sr_s = randomized_moment_compress_batch(
            p_b,
            phi_10,
            k_tgt,
            seed=11820,
            box_split=True,
            rank_cap_mode=rc_flag,
            rare_mask=rare_b,
            prefix_k=16,
        )
        for g in range(g_sz):
            _assert_compression_invariants(p_b[g], phi_10[g], i_sr_s[g], w_sr_s[g], k_tgt)
            assert sorted(zip(i_sr_n[g].tolist(), w_sr_n[g].tolist())) == sorted(
                zip(i_sr_s[g].tolist(), w_sr_s[g].tolist())
            )
            assert bool(rare_b[g, i_sr_s[g, 0]])
            assert int(np.sum(rare_b[g, i_sr_s[g, :16]])) >= 1

    # d2. box_split=False (legacy _compress_batch_tree_fast and 1D _compress_core_1d).
    i_lf_n, w_lf_n = randomized_moment_compress_batch(
        p_b, phi_10, k_tgt, seed=11821, box_split=False
    )
    i_lf_s, w_lf_s = randomized_moment_compress_batch(
        p_b, phi_10, k_tgt, seed=11821, box_split=False, rare_mask=rare_b, prefix_k=16
    )
    for g in range(g_sz):
        _assert_compression_invariants(p_b[g], phi_10[g], i_lf_s[g], w_lf_s[g], k_tgt)
        assert sorted(zip(i_lf_n[g].tolist(), w_lf_n[g].tolist())) == sorted(
            zip(i_lf_s[g].tolist(), w_lf_s[g].tolist())
        )
        assert bool(rare_b[g, i_lf_s[g, 0]])

    i_1d_n, w_1d_n = randomized_moment_compress_1d(p_b[0], phi_10[0], k_tgt, 11822, box_split=False)
    i_1d_s, w_1d_s = randomized_moment_compress_1d(
        p_b[0], phi_10[0], k_tgt, 11822, box_split=False, rare_mask=rare_b[0], prefix_k=16
    )
    _assert_compression_invariants(p_b[0], phi_10[0], i_1d_s, w_1d_s, k_tgt)
    assert sorted(zip(i_1d_n.tolist(), w_1d_n.tolist())) == sorted(
        zip(i_1d_s.tolist(), w_1d_s.tolist())
    )
    assert bool(rare_b[0, i_1d_s[0]])

    # d3. valid_mask partial-support (4 roots with n_act=120 homogeneous sub-batch + 2 heterogeneous
    # 1D-fallback roots + 1 small-support root with n_act=12 + 1 all-masked root), with masked-out
    # indices deliberately marked rare_mask=True to verify invalid worlds are never promoted.
    vm = np.ones((g_sz, k_prop), dtype=bool)
    vm[0:4, 120:] = False  # homogeneous partial-support sub-batch (size >= 4)
    vm[4, 90:] = False  # heterogeneous partial-support -> 1D fallback
    vm[5, 75:] = False  # heterogeneous partial-support -> 1D fallback
    vm[6, 12:] = False  # small-support (n_act=12 < k_tgt=32) with zero padding
    vm[7, :] = False  # all-masked invalid root
    rare_vm = rare_b.copy()
    rare_vm[:, 150:] = True  # masked-out rare flags
    rare_vm[6, [1, 5]] = True
    p_vm = np.where(vm, p_b, 0.0)
    p_vm_norm = np.where(
        np.sum(p_vm, axis=1, keepdims=True) > 0.0,
        p_vm / np.maximum(np.sum(p_vm, axis=1, keepdims=True), 1.0e-300),
        0.0,
    )
    i_vm_n, w_vm_n = randomized_moment_compress_batch(
        p_b, phi_10[:, :, :4], k_tgt, seed=11823, valid_mask=vm, rank_cap_mode=True
    )
    i_vm_s, w_vm_s = randomized_moment_compress_batch(
        p_b,
        phi_10[:, :, :4],
        k_tgt,
        seed=11823,
        valid_mask=vm,
        rank_cap_mode=True,
        rare_mask=rare_vm,
        prefix_k=16,
    )
    assert bool(np.all(w_vm_s[7] == 0.0))
    for g in range(7):
        _assert_compression_invariants(p_vm_norm[g], phi_10[g, :, :4], i_vm_s[g], w_vm_s[g], k_tgt)
        assert sorted(zip(i_vm_n[g].tolist(), w_vm_n[g].tolist())) == sorted(
            zip(i_vm_s[g].tolist(), w_vm_s[g].tolist())
        )
        assert bool(np.all(vm[g, i_vm_s[g, w_vm_s[g] > 0.0]]))
        assert bool(rare_vm[g, i_vm_s[g, 0]])
        assert float(w_vm_s[g, 0]) > 1.0e-14
    # Under rank_cap_mode=False, small-support root 6 keeps all 20 zero-weight padded slots at 12..31.
    i_vm_nr, w_vm_nr = randomized_moment_compress_batch(
        p_b,
        phi_10[:, :, :4],
        k_tgt,
        seed=11823,
        valid_mask=vm,
        rank_cap_mode=False,
        rare_mask=rare_vm,
        prefix_k=16,
    )
    assert bool(np.all(w_vm_nr[6, :12] > 0.0))
    assert bool(np.all(w_vm_nr[6, 12:] == 0.0))
    assert bool(rare_vm[6, i_vm_nr[6, 0]])

    # d4. compress_worlds_two_stage_np with stage0_only=True (both k1==k0 and k1!=k0).
    worlds_s = rng.integers(0, 4, size=(g_sz, k_prop, 4, 37), dtype=np.uint8)
    wv_s = vm.astype(np.uint8)
    lw_s = np.log(np.maximum(p_b, 1.0e-300))
    res_s0_eq = compress_worlds_two_stage_np(
        worlds_s,
        wv_s,
        lw_s,
        phi_10[:, :, :4],
        k_stage0=32,
        k_stage1=32,
        seed=11824,
        rank_cap_mode=True,
        stage0_only=True,
        rare_mask=rare_vm,
        prefix_k=16,
    )
    assert np.array_equal(res_s0_eq.idx_stage0, res_s0_eq.idx_stage1)
    assert np.array_equal(res_s0_eq.w_stage0, res_s0_eq.w_stage1)
    assert np.array_equal(res_s0_eq.worlds_stage0, res_s0_eq.worlds_stage1)
    for g in range(7):
        assert bool(rare_vm[g, res_s0_eq.idx_stage0[g, 0]])
        assert np.array_equal(res_s0_eq.worlds_stage0[g], worlds_s[g, res_s0_eq.idx_stage0[g]])

    res_s0_ne = compress_worlds_two_stage_np(
        worlds_s,
        wv_s,
        lw_s,
        phi_10[:, :, :4],
        k_stage0=32,
        k_stage1=16,
        seed=11824,
        rank_cap_mode=True,
        stage0_only=True,
        rare_mask=rare_vm,
        prefix_k=16,
    )
    assert np.array_equal(res_s0_ne.idx_stage0, res_s0_eq.idx_stage0)
    assert np.array_equal(res_s0_ne.w_stage0, res_s0_eq.w_stage0)
    assert res_s0_ne.idx_stage1.shape == (g_sz, 16)
    assert bool(np.all(res_s0_ne.w_stage1 == 0.0))


def test_wave128a_get_cpp_rank_cube_batch_teardown_and_env_disable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Setting sys.modules['_mahcu_tpu_ext']=None or env disable must never poison lazy imports."""
    from types import SimpleNamespace

    import hydra3_v8.balanced_compress as bc

    baseline_fn = bc._get_cpp_rank_cube_batch()

    def _fake_fn(*_a: object, **_kw: object) -> dict[str, np.ndarray]:
        return {}

    fake_mod = SimpleNamespace(rank_cube_compress_batch=_fake_fn)
    real_import_module = bc.importlib.import_module
    import_calls = 0

    with monkeypatch.context() as mp_cold:

        def _fake_import_ok(name: str, package: str | None = None) -> object:
            nonlocal import_calls
            if name == "_mahcu_tpu_ext":
                import_calls += 1
                mp_cold.setitem(sys.modules, name, fake_mod)
                return fake_mod
            return real_import_module(name, package)

        mp_cold.delenv("HYDRA3_DISABLE_CPP_RANK_CUBE", raising=False)
        mp_cold.delitem(sys.modules, "_mahcu_tpu_ext", raising=False)
        mp_cold.setattr(bc, "_CPP_RC_TRIED_IMPORT", False)
        mp_cold.setattr(bc.importlib, "import_module", _fake_import_ok)

        path_before = list(sys.path)
        with monkeypatch.context() as mp_block:
            mp_block.setitem(sys.modules, "_mahcu_tpu_ext", None)
            assert bc._get_cpp_rank_cube_batch() is None
            assert bc._CPP_RC_TRIED_IMPORT is False
            assert import_calls == 0
            assert sys.path == path_before

        # Env disable skips import without poisoning cached state.
        with monkeypatch.context() as mp_env:
            mp_env.setenv("HYDRA3_DISABLE_CPP_RANK_CUBE", "1")
            assert bc._get_cpp_rank_cube_batch() is None
            assert bc._CPP_RC_TRIED_IMPORT is False
            assert import_calls == 0

        # Teardown deletes None & env override; lazy import recovers cleanly.
        assert bc._get_cpp_rank_cube_batch() is _fake_fn
        assert import_calls == 1
        assert bc._CPP_RC_TRIED_IMPORT is False

        # Second call hits sys.modules fast-path without re-importing.
        assert bc._get_cpp_rank_cube_batch() is _fake_fn
        assert import_calls == 1

        # Env disable overrides even an already-loaded module.
        with monkeypatch.context() as mp_env2:
            mp_env2.setenv("HYDRA3_DISABLE_CPP_RANK_CUBE", "1")
            assert bc._get_cpp_rank_cube_batch() is None
        assert bc._get_cpp_rank_cube_batch() is _fake_fn

    # Older module lacking rank_cube_compress_batch attribute falls back cleanly.
    with monkeypatch.context() as mp_old:
        mp_old.delenv("HYDRA3_DISABLE_CPP_RANK_CUBE", raising=False)
        mp_old.setitem(sys.modules, "_mahcu_tpu_ext", SimpleNamespace())
        assert bc._get_cpp_rank_cube_batch() is None

    # Genuine ImportError caches _CPP_RC_TRIED_IMPORT=True so repeat calls do not retry.
    fail_calls = 0

    def _fake_import_err(name: str, package: str | None = None) -> object:
        nonlocal fail_calls
        if name == "_mahcu_tpu_ext":
            fail_calls += 1
            raise ImportError("simulated missing _mahcu_tpu_ext")
        return real_import_module(name, package)

    with monkeypatch.context() as mp_err:
        mp_err.delenv("HYDRA3_DISABLE_CPP_RANK_CUBE", raising=False)
        mp_err.delitem(sys.modules, "_mahcu_tpu_ext", raising=False)
        mp_err.setattr(bc, "_CPP_RC_TRIED_IMPORT", False)
        mp_err.setattr(bc.importlib, "import_module", _fake_import_err)
        assert bc._get_cpp_rank_cube_batch() is None
        assert bc._CPP_RC_TRIED_IMPORT is True
        assert fail_calls == 1
        assert bc._get_cpp_rank_cube_batch() is None
        assert fail_calls == 1

    # Live teardown preserves original binding without re-running PyInit.
    with monkeypatch.context() as mp_live:
        mp_live.setitem(sys.modules, "_mahcu_tpu_ext", None)
        assert bc._get_cpp_rank_cube_batch() is None
    assert bc._get_cpp_rank_cube_batch() is baseline_fn


def test_wave128a_cpp_rank_cube_dispatch_contract_and_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify exact mocked C++ dispatch contract, RNG advancement, and Python fallback gates."""
    from types import SimpleNamespace

    calls: list[dict[str, object]] = []

    def _spy_rank_cube(
        p_in: np.ndarray,
        phi_in: np.ndarray,
        vm_in: np.ndarray | None,
        rm_in: np.ndarray | None,
        k_target: int,
        rank_cap_mode: bool,
        prefix_k: int,
        tol: float,
        seed: int,
        num_threads: int,
    ) -> dict[str, np.ndarray]:
        calls.append(
            {
                "p": p_in,
                "phi": phi_in,
                "vm": vm_in,
                "rm": rm_in,
                "k_target": k_target,
                "rank_cap_mode": rank_cap_mode,
                "prefix_k": prefix_k,
                "tol": tol,
                "seed": seed,
                "num_threads": num_threads,
            }
        )
        g_sz = int(p_in.shape[0])
        idx = np.broadcast_to(np.arange(k_target, dtype=np.int32), (g_sz, k_target)).copy()
        w = np.full((g_sz, k_target), 1.0 / float(k_target), dtype=np.float64)
        return {
            "indices": idx,
            "weights": w,
            "max_moment_err": np.zeros((g_sz,), dtype=np.float64),
            "effective_rank": np.ones((g_sz,), dtype=np.int32),
        }

    rng = np.random.default_rng(12801)
    g_sz, k_in, d_in, k_tgt = 6, 48, 8, 16
    # Non-contiguous slices test that C-contiguity is enforced before calling C++.
    p_nc = rng.uniform(0.1, 1.0, size=(g_sz, k_in * 2))[:, ::2]
    phi_nc = rng.standard_normal((g_sz, k_in * 2, d_in))[:, ::2, :]
    vm_nc = np.ones((g_sz, k_in * 2), dtype=bool)[:, ::2]
    rm_nc = np.zeros((g_sz, k_in * 2), dtype=bool)[:, ::2]
    rm_nc[:, 0] = True
    assert not p_nc.flags["C_CONTIGUOUS"]
    assert not phi_nc.flags["C_CONTIGUOUS"]

    monkeypatch.delenv("HYDRA3_DISABLE_CPP_RANK_CUBE", raising=False)
    monkeypatch.setitem(
        sys.modules, "_mahcu_tpu_ext", SimpleNamespace(rank_cube_compress_batch=_spy_rank_cube)
    )

    # 1. Exact dispatch contract + C-contiguity + RNG advancement across repeated calls.
    shared_rng = np.random.default_rng(12802)
    idx1, w1 = randomized_moment_compress_batch(
        p_nc,
        phi_nc,
        k_tgt,
        rng=shared_rng,
        valid_mask=vm_nc,
        rare_mask=rm_nc,
        box_split=True,
        rank_cap_mode=True,
        prefix_k=8,
        tol=2.0e-12,
    )
    idx2, w2 = randomized_moment_compress_batch(
        p_nc,
        phi_nc,
        k_tgt,
        rng=shared_rng,
        valid_mask=vm_nc,
        rare_mask=rm_nc,
        box_split=True,
        rank_cap_mode=False,
        prefix_k=12,
        tol=1.0e-12,
    )
    assert len(calls) == 2
    assert idx1.shape == (g_sz, k_tgt) and idx1.dtype == np.int32
    assert w1.shape == (g_sz, k_tgt) and w1.dtype == np.float64
    assert idx2.shape == (g_sz, k_tgt) and w2.shape == (g_sz, k_tgt)
    c0, c1 = calls[0], calls[1]
    assert np.asarray(c0["p"]).flags["C_CONTIGUOUS"]
    assert np.asarray(c0["phi"]).flags["C_CONTIGUOUS"]
    assert np.asarray(c0["vm"]).flags["C_CONTIGUOUS"]
    assert np.asarray(c0["rm"]).flags["C_CONTIGUOUS"]
    assert c0["k_target"] == k_tgt
    assert c0["rank_cap_mode"] is True and c1["rank_cap_mode"] is False
    assert c0["prefix_k"] == 8 and c1["prefix_k"] == 12
    assert c0["tol"] == 2.0e-12 and c1["tol"] == 1.0e-12
    assert c0["num_threads"] == 0 and c1["num_threads"] == 0
    assert isinstance(c0["seed"], int) and 0 <= c0["seed"] < (1 << 63)
    assert c0["seed"] != c1["seed"]

    # Determinism: same integer seed derives identical cpp_seed.
    calls.clear()
    randomized_moment_compress_batch(p_nc, phi_nc, k_tgt, seed=7777, rank_cap_mode=True)
    randomized_moment_compress_batch(p_nc, phi_nc, k_tgt, seed=7777, rank_cap_mode=True)
    assert len(calls) == 2
    assert calls[0]["seed"] == calls[1]["seed"]
    assert calls[0]["vm"] is None and calls[0]["rm"] is None

    # Non-finite active phi raises ValueError BEFORE invoking C++.
    calls.clear()
    phi_bad = phi_nc.copy()
    phi_bad[0, 3, 2] = np.nan
    with pytest.raises(ValueError, match="finite"):
        randomized_moment_compress_batch(p_nc, phi_bad, k_tgt, seed=1)
    assert not calls

    # Two-stage compression also dispatches both stages with independent seeds (and 1 on stage0_only).
    calls.clear()
    worlds = np.zeros((g_sz, k_in, 4, 37), dtype=np.uint8)
    wv = np.ones((g_sz, k_in), dtype=np.uint8)
    lw = rng.standard_normal((g_sz, k_in))
    compress_worlds_two_stage_np(
        worlds, wv, lw, phi_nc, k_stage0=k_tgt, k_stage1=k_tgt, seed=12803, rank_cap_mode=True
    )
    assert len(calls) == 2
    assert calls[0]["seed"] != calls[1]["seed"]

    calls.clear()
    compress_worlds_two_stage_np(
        worlds,
        wv,
        lw,
        phi_nc,
        k_stage0=k_tgt,
        k_stage1=k_tgt,
        seed=12803,
        rank_cap_mode=True,
        stage0_only=True,
    )
    assert len(calls) == 1

    # 2. Fallback gates: C++ spy MUST NOT be called on any ineligible call.
    calls.clear()
    p_u = np.full((2, k_in), 1.0 / k_in, dtype=np.float64)
    phi_s = rng.standard_normal((2, k_in, 4))

    # (a) HYDRA3_DISABLE_CPP_RANK_CUBE=1
    with monkeypatch.context() as mp_dis:
        mp_dis.setenv("HYDRA3_DISABLE_CPP_RANK_CUBE", "1")
        i_d, w_d = randomized_moment_compress_batch(p_u, phi_s, k_tgt, seed=10)
        _assert_compression_invariants(p_u[0], phi_s[0], i_d[0], w_d[0], k_tgt)
    assert not calls

    # (b) retain_top_m > 0
    i_r, w_r = randomized_moment_compress_batch(p_u, phi_s, k_tgt, seed=11, retain_top_m=2)
    _assert_compression_invariants(p_u[0], phi_s[0], i_r[0], w_r[0], k_tgt)
    assert not calls

    # (c) box_split=False
    i_b, w_b = randomized_moment_compress_batch(p_u, phi_s, k_tgt, seed=12, box_split=False)
    _assert_compression_invariants(p_u[0], phi_s[0], i_b[0], w_b[0], k_tgt)
    assert not calls

    # (d) D > 31
    phi_d32 = rng.standard_normal((2, 64, 32))
    p_64 = np.full((2, 64), 1.0 / 64.0, dtype=np.float64)
    i_32, w_32 = randomized_moment_compress_batch(p_64, phi_d32, 40, seed=13)
    _assert_compression_invariants(p_64[0], phi_d32[0], i_32[0], w_32[0], 40)
    assert not calls

    # (e) Rank overflow D >= k_target preserves all D moments via Python fallback.
    phi_ov = rng.standard_normal((2, 32, 10))
    p_32 = np.full((2, 32), 1.0 / 32.0, dtype=np.float64)
    i_ov, w_ov = randomized_moment_compress_batch(p_32, phi_ov, 8, seed=14)
    _assert_compression_invariants(p_32[0], phi_ov[0], i_ov[0], w_ov[0], 8)
    assert not calls

    # (f) K > 256
    p_260 = np.full((2, 260), 1.0 / 260.0, dtype=np.float64)
    phi_260 = rng.standard_normal((2, 260, 4))
    i_260, w_260 = randomized_moment_compress_batch(p_260, phi_260, 32, seed=15)
    _assert_compression_invariants(p_260[0], phi_260[0], i_260[0], w_260[0], 32)
    assert not calls

    # (g) k_target > 128
    p_140 = np.full((2, 140), 1.0 / 140.0, dtype=np.float64)
    phi_140 = rng.standard_normal((2, 140, 2))
    i_140, w_140 = randomized_moment_compress_batch(p_140, phi_140, 129, seed=16)
    _assert_compression_invariants(p_140[0], phi_140[0], i_140[0], w_140[0], 129)
    assert not calls
