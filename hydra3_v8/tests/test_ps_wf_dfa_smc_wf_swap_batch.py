from __future__ import annotations

try:
    from _ps_wf_dfa_smc_common import (
        _enumerate_conserved_allocs,
        _sample_deal,
        compute_allocation_log_target_np,
        locally_balanced_swap_transition_probs_np,
        math,
        np,
        pytest,
        run_wf_swap_rejuv_batch_fast_np,
        sys,
    )
except ModuleNotFoundError:
    from hydra3_v8.tests._ps_wf_dfa_smc_common import (
        _enumerate_conserved_allocs,
        _sample_deal,
        compute_allocation_log_target_np,
        locally_balanced_swap_transition_probs_np,
        math,
        np,
        pytest,
        run_wf_swap_rejuv_batch_fast_np,
        sys,
    )


def test_wf_swap_batch_lazy_import_lock_and_mocked_cpp_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify PEP 489 concurrent-import lock, non-poisoning, and mocked C++ dispatch contract."""
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    import hydra3_v8.ps_wf_dfa_smc as smc

    baseline_fn = smc._get_cpp_wf_swap_batch()
    calls: list[dict[str, object]] = []

    def _spy_wf(
        init_u8: np.ndarray,
        lp_f64: np.ndarray | None,
        forb_u8: np.ndarray | None,
        p_steps: int,
        beta: float,
        seed: int,
        include_initial: bool,
        num_threads: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        calls.append(
            {
                "init_shape": init_u8.shape,
                "init_dtype": init_u8.dtype,
                "lp_shape": None if lp_f64 is None else lp_f64.shape,
                "forb_shape": None if forb_u8 is None else forb_u8.shape,
                "p_steps": p_steps,
                "beta": beta,
                "seed": seed,
                "include_initial": include_initial,
                "num_threads": num_threads,
            }
        )
        g_sz, m_sz, _, f_sz = init_u8.shape
        st = np.broadcast_to(init_u8[:, :, None, :, :], (g_sz, m_sz, p_steps, 4, f_sz)).copy()
        return (
            st,
            np.zeros((g_sz, m_sz, p_steps), dtype=np.float64),
            np.zeros((g_sz, m_sz), np.int32),
        )

    fake_mod = SimpleNamespace(wf_swap_rejuv_batch=_spy_wf)
    real_import = smc.importlib.import_module
    import_calls = 0

    with monkeypatch.context() as mp_cold:

        def _fake_import_ok(name: str, package: str | None = None) -> object:
            nonlocal import_calls
            if name == "_mahcu_tpu_ext":
                import_calls += 1
                mp_cold.setitem(sys.modules, name, fake_mod)
                return fake_mod
            return real_import(name, package)

        mp_cold.delenv("HYDRA3_DISABLE_CPP_WF_SWAP", raising=False)
        mp_cold.delitem(sys.modules, "_mahcu_tpu_ext", raising=False)
        mp_cold.setattr(smc, "_CPP_WFS_TRIED_IMPORT", False)
        mp_cold.setattr(smc.importlib, "import_module", _fake_import_ok)

        path_before = list(sys.path)
        with monkeypatch.context() as mp_blk:
            mp_blk.setitem(sys.modules, "_mahcu_tpu_ext", None)
            assert smc._get_cpp_wf_swap_batch() is None
            assert smc._CPP_WFS_TRIED_IMPORT is False and import_calls == 0
            assert sys.path == path_before

        with monkeypatch.context() as mp_env:
            mp_env.setenv("HYDRA3_DISABLE_CPP_WF_SWAP", "1")
            assert smc._get_cpp_wf_swap_batch() is None
            assert smc._CPP_WFS_TRIED_IMPORT is False and import_calls == 0

        assert smc._get_cpp_wf_swap_batch() is _spy_wf and import_calls == 1
        assert smc._get_cpp_wf_swap_batch() is _spy_wf and import_calls == 1

        # Verify mocked C++ dispatch contract + fallback gates (use_cpp=False, F>34, >255, G=0).
        h0 = np.array([[[[1, 0, 1], [0, 1, 0], [1, 0, 0], [0, 1, 1]]]], dtype=np.int32)
        lp0 = np.zeros((1, 4, 3), dtype=np.float64)
        fb0 = np.zeros((1, 4, 3), dtype=bool)
        r_cpp = run_wf_swap_rejuv_batch_fast_np(
            h0,
            lp0,
            forbidden_zone_face=fb0,
            chain_length=3,
            beta=0.75,
            include_initial=True,
            seed=12345,
            num_threads=2,
            use_cpp=True,
        )
        assert r_cpp.used_cpp is True and len(calls) == 1
        assert calls[0] == {
            "init_shape": (1, 1, 4, 3),
            "init_dtype": np.uint8,
            "lp_shape": (1, 4, 3),
            "forb_shape": (1, 4, 3),
            "p_steps": 3,
            "beta": 0.75,
            "seed": 12345,
            "include_initial": True,
            "num_threads": 2,
        }
        assert run_wf_swap_rejuv_batch_fast_np(h0, lp0, use_cpp=False).used_cpp is False
        h_wide = np.zeros((1, 1, 4, 35), dtype=np.int32)
        h_wide[0, 0, 0, 0], h_wide[0, 0, 1, 1] = 1, 1
        assert (
            run_wf_swap_rejuv_batch_fast_np(h_wide, np.zeros((1, 4, 35)), use_cpp=True).used_cpp
            is False
        )
        h_big = np.array([[[[200, 100], [100, 200], [0, 0], [0, 0]]]], dtype=np.int64)
        assert (
            run_wf_swap_rejuv_batch_fast_np(h_big, np.zeros((1, 4, 2)), use_cpp=True).used_cpp
            is False
        )
        h_ovf = np.full((1, 1, 4, 2), 1 << 61, dtype=np.int64)
        r_ovf = run_wf_swap_rejuv_batch_fast_np(h_ovf, np.zeros((1, 4, 2)), use_cpp=True)
        assert r_ovf.used_cpp is False and r_ovf.states.dtype == np.int64
        assert int(np.min(r_ovf.states)) >= (1 << 61) - 4
        r_g0 = run_wf_swap_rejuv_batch_fast_np(
            np.empty((0, 4, 4, 3), dtype=np.uint8), np.empty((0, 4, 3), dtype=np.float64)
        )
        assert r_g0.used_cpp is False and r_g0.states.shape == (0, 4, 4, 4, 3)

    # PEP 489 concurrent import race: racers must block until exec_module binds symbol.
    phase1, allow_phase2 = threading.Event(), threading.Event()
    half_mod = SimpleNamespace()
    race_imports = 0
    with monkeypatch.context() as mp_race:

        def _two_phase(name: str, package: str | None = None) -> object:
            nonlocal race_imports
            if name == "_mahcu_tpu_ext":
                race_imports += 1
                mp_race.setitem(sys.modules, name, half_mod)
                phase1.set()
                assert allow_phase2.wait(timeout=5.0)
                half_mod.wf_swap_rejuv_batch = _spy_wf
                return half_mod
            return real_import(name, package)

        mp_race.delenv("HYDRA3_DISABLE_CPP_WF_SWAP", raising=False)
        mp_race.delitem(sys.modules, "_mahcu_tpu_ext", raising=False)
        mp_race.setattr(smc, "_CPP_WFS_TRIED_IMPORT", False)
        mp_race.setattr(smc.importlib, "import_module", _two_phase)
        n_racers = 4
        barrier = threading.Barrier(n_racers + 1)

        def _racer() -> object:
            assert phase1.wait(timeout=5.0)
            barrier.wait(timeout=5.0)
            return smc._get_cpp_wf_swap_batch()

        with ThreadPoolExecutor(max_workers=n_racers + 1) as ex:
            f0 = ex.submit(smc._get_cpp_wf_swap_batch)
            futs = [ex.submit(_racer) for _ in range(n_racers)]
            assert phase1.wait(timeout=5.0)
            barrier.wait(timeout=5.0)
            time.sleep(0.02)
            assert not any(f.done() for f in futs)
            allow_phase2.set()
            res_all = [f0.result(timeout=5.0), *[f.result(timeout=5.0) for f in futs]]
        assert race_imports == 1 and all(r is _spy_wf for r in res_all)

    # Genuine ImportError caches _CPP_WFS_TRIED_IMPORT=True; old module falls back cleanly.
    fail_calls = 0

    def _fail_import(name: str, package: str | None = None) -> object:
        nonlocal fail_calls
        if name == "_mahcu_tpu_ext":
            fail_calls += 1
            raise ImportError("simulated missing")
        return real_import(name, package)

    with monkeypatch.context() as mp_err:
        mp_err.delenv("HYDRA3_DISABLE_CPP_WF_SWAP", raising=False)
        mp_err.delitem(sys.modules, "_mahcu_tpu_ext", raising=False)
        mp_err.setattr(smc, "_CPP_WFS_TRIED_IMPORT", False)
        mp_err.setattr(smc.importlib, "import_module", _fail_import)
        assert smc._get_cpp_wf_swap_batch() is None and smc._CPP_WFS_TRIED_IMPORT is True
        assert smc._get_cpp_wf_swap_batch() is None and fail_calls == 1
    with monkeypatch.context() as mp_old:
        mp_old.delenv("HYDRA3_DISABLE_CPP_WF_SWAP", raising=False)
        mp_old.setitem(sys.modules, "_mahcu_tpu_ext", SimpleNamespace())
        assert smc._get_cpp_wf_swap_batch() is None
    assert smc._get_cpp_wf_swap_batch() is baseline_fn


def test_wf_swap_batch_numpy_fallback_conservation_masks_and_fail_closed() -> None:
    """Verify pure-NumPy batch helper conservation, masks, beta=0/None, and fail-closed checks."""
    rng = np.random.default_rng(13301)
    g_sz, m_sz, p_len, f_sz = 3, 6, 4, 34
    caps = np.array([13, 13, 13, 70], dtype=np.int64)
    inits = np.zeros((g_sz, m_sz, 4, f_sz), dtype=np.uint8)
    lp = rng.normal(0.0, 0.5, size=(g_sz, 4, f_sz))
    forb = np.zeros((g_sz, 4, f_sz), dtype=bool)
    for g in range(g_sz):
        sup = np.full(f_sz, 4, dtype=np.int64)
        for f in range(27):
            sup[f] -= 1
        for m in range(m_sz):
            inits[g, m] = _sample_deal(caps, sup, rng).astype(np.uint8)
        for z in range(3):
            empty_f = np.flatnonzero(np.all(inits[g, :, z, :] == 0, axis=0))
            if empty_f.size > 0:
                forb[g, z, empty_f[:2]] = True

    r1 = run_wf_swap_rejuv_batch_fast_np(
        inits, lp, forbidden_zone_face=forb, chain_length=p_len, beta=0.85, seed=77, use_cpp=False
    )
    r2 = run_wf_swap_rejuv_batch_fast_np(
        inits, lp, forbidden_zone_face=forb, chain_length=p_len, beta=0.85, seed=77, use_cpp=False
    )
    assert r1.used_cpp is False and r1.states.shape == (g_sz, m_sz, p_len, 4, f_sz)
    assert r1.states.dtype == np.uint8 and r1.accept_counts.dtype == np.int32
    assert np.array_equal(r1.states, r2.states) and np.array_equal(r1.log_targets, r2.log_targets)
    assert np.array_equal(r1.accept_counts, r2.accept_counts)
    assert float(np.mean(r1.accept_counts)) / float(p_len) > 0.25

    for g in range(g_sz):
        for m in range(m_sz):
            h0 = inits[g, m].astype(np.int64)
            sup0, cap0 = np.sum(h0, axis=0), np.sum(h0, axis=1)
            for p in range(p_len):
                hs = r1.states[g, m, p].astype(np.int64)
                assert np.array_equal(np.sum(hs, axis=0), sup0)
                assert np.array_equal(np.sum(hs, axis=1), cap0)
                assert not bool(np.any(hs[forb[g]] > 0))
                lt_ref, _, _ = compute_allocation_log_target_np(hs, lp[g], beta=0.85)
                assert math.isclose(float(r1.log_targets[g, m, p]), lt_ref, abs_tol=1.0e-12)

    r_b0 = run_wf_swap_rejuv_batch_fast_np(
        inits,
        None,
        forbidden_zone_face=forb,
        chain_length=3,
        beta=0.0,
        include_initial=True,
        seed=5,
        use_cpp=False,
    )
    assert np.array_equal(r_b0.states[:, :, 0], inits) and np.all(np.isfinite(r_b0.log_targets))

    bad_forb = forb.copy()
    nz0 = tuple(int(i) for i in np.argwhere(inits[0, 0] > 0)[0])
    bad_forb[0, nz0[0], nz0[1]] = True
    lp_nan = lp.copy()
    lp_nan[0, 0, 0] = math.nan
    for bad_fn in (
        lambda: run_wf_swap_rejuv_batch_fast_np(
            inits, lp, forbidden_zone_face=bad_forb, use_cpp=False
        ),
        lambda: run_wf_swap_rejuv_batch_fast_np(inits, None, beta=1.0, use_cpp=False),
        lambda: run_wf_swap_rejuv_batch_fast_np(inits, lp_nan, beta=0.0, use_cpp=False),
        lambda: run_wf_swap_rejuv_batch_fast_np(inits, lp, beta=-0.1, use_cpp=False),
        lambda: run_wf_swap_rejuv_batch_fast_np(inits, lp, chain_length=0, use_cpp=False),
        lambda: run_wf_swap_rejuv_batch_fast_np(inits, lp, num_threads=-1, use_cpp=False),
    ):
        with pytest.raises(ValueError):
            bad_fn()


def test_live_cpp_wf_swap_rejuv_batch_parity_and_determinism(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live C++23 wf_swap_rejuv_batch: 58-state DB parity vs NumPy, 1T==MT, conservation, errors."""
    import hydra3_v8.ps_wf_dfa_smc as smc

    monkeypatch.delenv("HYDRA3_DISABLE_CPP_WF_SWAP", raising=False)
    if smc._get_cpp_wf_swap_batch() is None:
        pytest.skip("_mahcu_tpu_ext.wf_swap_rejuv_batch not available in current Python ABI")

    # 1. Empirical 1-step transition parity against exact NumPy transition matrix (with & w/o mask).
    states = _enumerate_conserved_allocs((2, 1, 1, 2), (2, 2, 1, 1))
    lp4 = np.array(
        [
            [0.85, -0.4, 0.55, -0.15],
            [-0.3, 0.9, -0.6, 0.25],
            [0.45, 0.15, 0.7, -0.8],
            [-0.2, -0.1, 0.3, 0.6],
        ],
        dtype=np.float64,
    )
    fb4 = np.zeros((1, 4, 4), dtype=bool)
    fb4[0, 0, 0], fb4[0, 2, 3] = True, True
    alive_fb = [s for s in states if s[0, 0] == 0 and s[2, 3] == 0]
    for st_list, forb_arg, seed_v in ((states, None, 13311), (alive_fb, fb4, 13312)):
        k2i = {s.tobytes(): i for i, s in enumerate(st_list)}
        i0 = len(st_list) // 2
        efn_ref = (
            None
            if forb_arg is None
            else (lambda h, m=forb_arg[0]: -math.inf if bool(np.any(h[m] > 0)) else 0.0)
        )
        td = locally_balanced_swap_transition_probs_np(st_list[i0], lp4, energy_fn=efn_ref)
        ref_p = np.zeros(len(st_list), dtype=np.float64)
        for ns, pr in zip(td.next_states, td.probs.tolist()):
            ref_p[k2i[ns.astype(np.int64).tobytes()]] += pr
        nd = 4000
        init_b = np.broadcast_to(
            st_list[i0].astype(np.uint8)[None, None, :, :], (1, nd, 4, 4)
        ).copy()
        rc = run_wf_swap_rejuv_batch_fast_np(
            init_b,
            lp4[None, :, :],
            forbidden_zone_face=forb_arg,
            chain_length=1,
            beta=1.0,
            seed=seed_v,
            num_threads=4,
            use_cpp=True,
        )
        assert rc.used_cpp is True
        emp = np.zeros(len(st_list), dtype=np.int64)
        for k in range(nd):
            emp[k2i[rc.states[0, k, 0].astype(np.int64).tobytes()]] += 1
        se = np.sqrt(np.maximum(ref_p * (1.0 - ref_p), 1.0e-6) / float(nd))
        assert float(np.max(np.abs(emp / float(nd) - ref_p) / se)) < 4.0

    # 2. Realistic Mahjong batch (G=16, M=24, P=4, F=34): 1T==4T==MT, bool==u8, conservation, lt.
    rng = np.random.default_rng(13313)
    g_sz, m_sz, p_len, f_sz = 16, 24, 4, 34
    caps = np.array([13, 13, 13, 70], dtype=np.int64)
    inits = np.zeros((g_sz, m_sz, 4, f_sz), dtype=np.uint8)
    lp_m = rng.normal(0.0, 0.6, size=(g_sz, 4, f_sz))
    forb_m = np.zeros((g_sz, 4, f_sz), dtype=bool)
    for g in range(g_sz):
        sup = np.full(f_sz, 4, dtype=np.int64)
        for f in range(27):
            sup[f] -= 1
        for m in range(m_sz):
            inits[g, m] = _sample_deal(caps, sup, rng).astype(np.uint8)
        for z in range(3):
            empty_f = np.flatnonzero(np.all(inits[g, :, z, :] == 0, axis=0))
            if empty_f.size > 0:
                forb_m[g, z, empty_f[:2]] = True

    r1t = run_wf_swap_rejuv_batch_fast_np(
        inits,
        lp_m,
        forbidden_zone_face=forb_m,
        chain_length=p_len,
        beta=0.85,
        seed=999,
        num_threads=1,
        use_cpp=True,
    )
    r4t = run_wf_swap_rejuv_batch_fast_np(
        inits,
        lp_m,
        forbidden_zone_face=forb_m,
        chain_length=p_len,
        beta=0.85,
        seed=999,
        num_threads=4,
        use_cpp=True,
    )
    rmt = run_wf_swap_rejuv_batch_fast_np(
        inits,
        lp_m,
        forbidden_zone_face=forb_m.astype(np.uint8),
        chain_length=p_len,
        beta=0.85,
        seed=999,
        num_threads=0,
        use_cpp=True,
    )
    assert r1t.used_cpp is True and r4t.used_cpp is True and rmt.used_cpp is True
    for r_cmp in (r4t, rmt):
        assert np.array_equal(r1t.states, r_cmp.states)
        assert np.array_equal(r1t.log_targets, r_cmp.log_targets)
        assert np.array_equal(r1t.accept_counts, r_cmp.accept_counts)
    assert float(np.mean(r1t.accept_counts)) / float(p_len) > 0.25

    for g in range(g_sz):
        for m in range(m_sz):
            h0 = inits[g, m].astype(np.int64)
            sup0, cap0 = np.sum(h0, axis=0), np.sum(h0, axis=1)
            for p in range(p_len):
                hs = r1t.states[g, m, p].astype(np.int64)
                assert np.array_equal(np.sum(hs, axis=0), sup0)
                assert np.array_equal(np.sum(hs, axis=1), cap0)
                assert not bool(np.any(hs[forb_m[g]] > 0))
                if g < 2 and m < 4:
                    lt_ref, _, _ = compute_allocation_log_target_np(hs, lp_m[g], beta=0.85)
                    assert math.isclose(float(r1t.log_targets[g, m, p]), lt_ref, abs_tol=1.0e-12)

    # 3. include_initial=True, beta=0/log_pot=None, G=0, and fail-closed ValueError from C++.
    r_inc = run_wf_swap_rejuv_batch_fast_np(
        inits[:2, :4],
        None,
        forbidden_zone_face=forb_m[:2],
        chain_length=3,
        beta=0.0,
        include_initial=True,
        seed=17,
        use_cpp=True,
    )
    assert r_inc.used_cpp is True and np.array_equal(r_inc.states[:, :, 0], inits[:2, :4])
    assert np.all(np.isfinite(r_inc.log_targets))
    bad_forb = forb_m[:1].copy()
    nz0 = tuple(int(i) for i in np.argwhere(inits[0, 0] > 0)[0])
    bad_forb[0, nz0[0], nz0[1]] = True
    with pytest.raises(ValueError):
        run_wf_swap_rejuv_batch_fast_np(
            inits[:1, :2], lp_m[:1], forbidden_zone_face=bad_forb, use_cpp=True
        )
    cpp_fn = smc._get_cpp_wf_swap_batch()
    assert cpp_fn is not None
    st0, lt0, ac0 = cpp_fn(
        np.empty((0, 4, 4, 34), dtype=np.uint8),
        np.empty((0, 4, 34), dtype=np.float64),
        None,
        4,
        1.0,
        0,
    )
    assert st0.shape == (0, 4, 4, 4, 34) and lt0.shape == (0, 4, 4) and ac0.shape == (0, 4)
    lp_nan = lp_m[:1].copy()
    lp_nan[0, 0, 0] = math.nan
    for bad_raw in (
        lambda: cpp_fn(inits[:1, :2], lp_nan, None, 4, 1.0, 0),
        lambda: cpp_fn(inits[:1, :2], lp_nan, None, 4, 0.0, 0),
        lambda: cpp_fn(inits[:1, :2], None, None, 4, 1.0, 0),
        lambda: cpp_fn(inits[:1, :2], lp_m[:1], bad_forb, 4, 1.0, 0),
        lambda: cpp_fn(inits[:1, :2].astype(np.int32), lp_m[:1], None, 4, 1.0, 0),
        lambda: cpp_fn(inits[:1, :2], lp_m[:1], None, 0, 1.0, 0),
        lambda: cpp_fn(inits[:1, :2], lp_m[:1], None, 4, -0.1, 0),
        lambda: cpp_fn(inits[:1, :2], lp_m[:1], None, 4, 1.0, 0, False, -1),
    ):
        with pytest.raises(ValueError):
            bad_raw()
