from __future__ import annotations

try:
    from _bernoulli_ep_hook_common import (
        Any,
        SimpleNamespace,
        _make_mixed_4d_7d_parity_batch,
        bernoulli_deviance_trust_region_ep,
        math,
        np,
        pytest,
        rt,
        sv8,
        sys,
    )
except ModuleNotFoundError:
    from hydra3_v8.tests._bernoulli_ep_hook_common import (
        Any,
        SimpleNamespace,
        _make_mixed_4d_7d_parity_batch,
        bernoulli_deviance_trust_region_ep,
        math,
        np,
        pytest,
        rt,
        sv8,
        sys,
    )


def test_bernoulli_ep_cpp_fast_path_dispatch_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify apply_bernoulli_ep_np C++ packing, force_python, and fallback without C++ build."""
    lw_in, wv, phys_u32, phys_true_u32, b2_danger, b2_ten, sl_faces = (
        _make_mixed_4d_7d_parity_batch(g_sz=8, k_sz=48, seed=12301)
    )
    calls: list[dict[str, Any]] = []

    def _stub_bernoulli_ep_batch(
        p_prior_f64: np.ndarray,
        phi_u8_or_f64: np.ndarray,
        q_target_f64: np.ndarray,
        m_per_root_i32: np.ndarray,
        tau_scalar: float,
        eta_ess: float,
        max_iter: int = 40,
        tol: float = 1.0e-12,
        num_threads: int = 0,
    ) -> dict[str, np.ndarray]:
        assert p_prior_f64.flags.c_contiguous and p_prior_f64.dtype == np.float64
        assert phi_u8_or_f64.flags.c_contiguous and phi_u8_or_f64.dtype == np.uint8
        assert q_target_f64.flags.c_contiguous and q_target_f64.dtype == np.float64
        assert m_per_root_i32.flags.c_contiguous and m_per_root_i32.dtype == np.int32
        g_act, m_stride, k_sz = phi_u8_or_f64.shape
        assert p_prior_f64.shape == (g_act, k_sz)
        assert q_target_f64.shape == (g_act, m_stride)
        assert m_per_root_i32.shape == (g_act,)
        calls.append(
            {
                "g_act": g_act,
                "m_stride": m_stride,
                "k_sz": k_sz,
                "tau": tau_scalar,
                "eta": eta_ess,
                "max_iter": max_iter,
                "tol": tol,
                "num_threads": num_threads,
            }
        )
        delta_lw = np.zeros((g_act, k_sz), dtype=np.float64)
        lam_eff = np.zeros((g_act, m_stride), dtype=np.float64)
        kl_div = np.zeros((g_act,), dtype=np.float64)
        ess_ratio = np.zeros((g_act,), dtype=np.float64)
        tr_active = np.zeros((g_act,), dtype=np.uint8)
        converged = np.ones((g_act,), dtype=np.uint8)
        for i in range(g_act):
            mi = int(m_per_root_i32[i])
            phi_km = phi_u8_or_f64[i, :mi, :].T.astype(np.float64)
            ep = bernoulli_deviance_trust_region_ep(
                p_prior_f64[i],
                phi_km,
                q_target_f64[i, :mi],
                tau=tau_scalar,
                eta_ess=eta_ess,
                max_iter=max_iter,
                tol=tol,
            )
            delta_lw[i] = phi_km @ ep.lam_eff
            lam_eff[i, :mi] = ep.lam_eff
            kl_div[i] = ep.kl_div
            ess_ratio[i] = ep.ess_ratio
            tr_active[i] = np.uint8(1 if ep.trust_region_active else 0)
            converged[i] = np.uint8(1 if ep.converged else 0)
        return {
            "delta_lw_f64": delta_lw,
            "lam_eff_f64": lam_eff,
            "kl_div_f64": kl_div,
            "ess_ratio_f64": ess_ratio,
            "tr_active_u8": tr_active,
            "converged_u8": converged,
        }

    monkeypatch.setitem(
        sys.modules,
        "_mahcu_tpu_ext",
        SimpleNamespace(bernoulli_ep_batch=_stub_bernoulli_ep_batch),
    )

    for inc_ten, tau, eta_ess in ((False, 3.0, 0.12), (True, 3.5, 0.10)):
        calls.clear()
        tel_fast = sv8.V8SearchTelemetry()
        tel_py = sv8.V8SearchTelemetry()
        lw_fast, tilt_fast = rt.apply_bernoulli_ep_np(
            lw_in,
            wv,
            phys_u32,
            b2_danger,
            sl_faces,
            tau=tau,
            eta_ess=eta_ess,
            temp=1.2,
            telemetry=tel_fast,
            phys_true_u32=phys_true_u32,
            include_tenpai=inc_ten,
            b2_tenpai_h=b2_ten if inc_ten else None,
        )
        assert len(calls) == 1
        lw_py, tilt_py = rt.apply_bernoulli_ep_np(
            lw_in,
            wv,
            phys_u32,
            b2_danger,
            sl_faces,
            tau=tau,
            eta_ess=eta_ess,
            temp=1.2,
            telemetry=tel_py,
            phys_true_u32=phys_true_u32,
            include_tenpai=inc_ten,
            b2_tenpai_h=b2_ten if inc_ten else None,
            force_python=True,
        )
        assert len(calls) == 1
        _, _, valid = rt._softmax_valid_p_norm_np(wv, lw_in, 1.2)
        assert np.all(lw_fast[~valid] == -np.inf)
        assert np.max(np.abs(lw_fast[valid] - lw_py[valid])) <= 1.0e-13
        assert np.max(np.abs(tilt_fast - tilt_py)) <= 1.0e-13
        assert tel_fast.bernoulli_ep_roots == tel_py.bernoulli_ep_roots
        assert tel_fast.bernoulli_ep_tr_hits == tel_py.bernoulli_ep_tr_hits
        assert abs(tel_fast.bernoulli_ep_kl_sum - tel_py.bernoulli_ep_kl_sum) <= 1.0e-13
        assert (
            abs(tel_fast.bernoulli_ep_ess_ratio_sum - tel_py.bernoulli_ep_ess_ratio_sum) <= 1.0e-13
        )

    # Fallback when m_max > 8 (exceeds C++ kMaxConstraints=8): must stay in Python.
    calls.clear()
    sl_wide = np.broadcast_to(np.arange(9, dtype=np.int32)[None, :], (8, 9)).copy()
    lw_w_auto = rt.apply_bernoulli_ep_np(
        lw_in, wv, phys_u32, b2_danger, sl_wide, tau=2.0, eta_ess=0.70
    )
    lw_w_py = rt.apply_bernoulli_ep_np(
        lw_in, wv, phys_u32, b2_danger, sl_wide, tau=2.0, eta_ess=0.70, force_python=True
    )
    assert len(calls) == 0
    assert np.array_equal(lw_w_auto, lw_w_py)

    # Fallback when an older _mahcu_tpu_ext module lacks bernoulli_ep_batch.
    monkeypatch.setitem(sys.modules, "_mahcu_tpu_ext", SimpleNamespace())
    lw_old, tilt_old = rt.apply_bernoulli_ep_np(
        lw_in,
        wv,
        phys_u32,
        b2_danger,
        sl_faces,
        tau=2.0,
        eta_ess=0.70,
        phys_true_u32=phys_true_u32,
        include_tenpai=True,
        b2_tenpai_h=b2_ten,
    )
    lw_ref, tilt_ref = rt.apply_bernoulli_ep_np(
        lw_in,
        wv,
        phys_u32,
        b2_danger,
        sl_faces,
        tau=2.0,
        eta_ess=0.70,
        phys_true_u32=phys_true_u32,
        include_tenpai=True,
        b2_tenpai_h=b2_ten,
        force_python=True,
    )
    assert np.array_equal(lw_old, lw_ref)
    assert np.array_equal(tilt_old, tilt_ref)


def test_bernoulli_ep_cpp_vs_python_parity() -> None:
    """Compare C++ _mahcu_tpu_ext.bernoulli_ep_batch fast-path vs force_python=True (<= 1e-11)."""
    cpp_fn = rt._get_cpp_bernoulli_ep_batch()
    if cpp_fn is None:
        pytest.skip("_mahcu_tpu_ext.bernoulli_ep_batch not available in current build")

    lw_in, wv, phys_u32, phys_true_u32, b2_danger, b2_ten, sl_faces = (
        _make_mixed_4d_7d_parity_batch(g_sz=32, k_sz=96, seed=12307)
    )
    temp = 1.15
    _, _, valid = rt._softmax_valid_p_norm_np(wv, lw_in, temp)

    # Test mixed 4-D & 7-D across unconstrained, active trust-region, eta=0, and eta=+inf.
    cases = (
        (False, 2.0, 0.70),
        (False, 4.5, 0.06),
        (True, 2.0, 0.70),
        (True, 4.5, 0.08),
        (True, 2.5, 0.0),
        (True, 2.5, math.inf),
    )
    saw_tr_hit = False
    for inc_ten, tau, eta_ess in cases:
        tel_cpp = sv8.V8SearchTelemetry()
        tel_py = sv8.V8SearchTelemetry()
        lw_cpp, tilt_cpp = rt.apply_bernoulli_ep_np(
            lw_in,
            wv,
            phys_u32,
            b2_danger,
            sl_faces,
            tau=tau,
            eta_ess=eta_ess,
            temp=temp,
            telemetry=tel_cpp,
            phys_true_u32=phys_true_u32,
            include_tenpai=inc_ten,
            b2_tenpai_h=b2_ten if inc_ten else None,
            force_python=False,
        )
        lw_py, tilt_py = rt.apply_bernoulli_ep_np(
            lw_in,
            wv,
            phys_u32,
            b2_danger,
            sl_faces,
            tau=tau,
            eta_ess=eta_ess,
            temp=temp,
            telemetry=tel_py,
            phys_true_u32=phys_true_u32,
            include_tenpai=inc_ten,
            b2_tenpai_h=b2_ten if inc_ten else None,
            force_python=True,
        )

        assert np.all(lw_cpp[~valid] == -np.inf)
        assert np.all(lw_py[~valid] == -np.inf)
        assert float(np.max(np.abs(lw_cpp[valid] - lw_py[valid]))) <= 1.0e-11
        assert float(np.max(np.abs(tilt_cpp - tilt_py))) <= 1.0e-11
        # Zero-active roots (1, 2, 3) must remain exact no-ops.
        for g_zero in (1, 2, 3):
            assert tilt_cpp[g_zero] == 0.0
            assert tilt_py[g_zero] == 0.0
        assert tel_cpp.bernoulli_ep_roots == tel_py.bernoulli_ep_roots
        assert tel_cpp.bernoulli_ep_tr_hits == tel_py.bernoulli_ep_tr_hits
        assert abs(tel_cpp.bernoulli_ep_kl_sum - tel_py.bernoulli_ep_kl_sum) <= 1.0e-11
        assert (
            abs(tel_cpp.bernoulli_ep_ess_ratio_sum - tel_py.bernoulli_ep_ess_ratio_sum) <= 1.0e-11
        )
        if tel_cpp.bernoulli_ep_tr_hits > 0:
            saw_tr_hit = True
    assert saw_tr_hit

    # Direct C++ entrypoint check: uint8 vs float64 phi & 1T vs 4T determinism.
    p_prior, _, _ = rt._softmax_valid_p_norm_np(wv, lw_in, temp)
    rng = np.random.default_rng(12399)
    g_d, m_d, k_d = 24, 7, 96
    phi_u8 = (rng.random((g_d, m_d, k_d)) < 0.25).astype(np.uint8)
    phi_f64 = phi_u8.astype(np.float64)
    q_d = rng.uniform(0.05, 0.85, size=(g_d, m_d)).astype(np.float64)
    m_d_arr = np.asarray([0, 1, 4, 7] * (g_d // 4), dtype=np.int32)
    p_d = np.ascontiguousarray(p_prior[:g_d], dtype=np.float64)
    p_d[3] = np.full((k_d,), 1.0 / float(k_d), dtype=np.float64)

    out_u8_1t = cpp_fn(p_d, phi_u8, q_d, m_d_arr, 3.0, 0.15, 40, 1.0e-12, 1)
    out_u8_4t = cpp_fn(p_d, phi_u8, q_d, m_d_arr, 3.0, 0.15, 40, 1.0e-12, 4)
    out_f64_4t = cpp_fn(p_d, phi_f64, q_d, m_d_arr, 3.0, 0.15, 40, 1.0e-12, 4)
    for key in (
        "delta_lw_f64",
        "lam_eff_f64",
        "kl_div_f64",
        "ess_ratio_f64",
        "tr_active_u8",
        "converged_u8",
    ):
        assert np.array_equal(out_u8_1t[key], out_u8_4t[key])
        assert np.max(np.abs(out_u8_4t[key].astype(float) - out_f64_4t[key].astype(float))) <= 1e-12
    assert bool(np.all(out_u8_4t["converged_u8"] == 1))
    assert np.all(out_u8_4t["delta_lw_f64"][m_d_arr == 0] == 0.0)
    assert np.all(out_u8_4t["lam_eff_f64"][m_d_arr == 0] == 0.0)


def test_bernoulli_ep_genbutsu_boundary_cpp_vs_python_parity() -> None:
    """Genbutsu/boundary b2_danger in {0.0, 1.0} & steep targets match C++ vs Python (max_iter=40)."""
    if rt._get_cpp_bernoulli_ep_batch() is None:
        pytest.skip("_mahcu_tpu_ext.bernoulli_ep_batch not available in current build")

    lw_in, wv, phys_u32, phys_true_u32, b2_danger, b2_ten, sl_faces = (
        _make_mixed_4d_7d_parity_batch(g_sz=20, k_sz=96, seed=12345)
    )
    _, _, valid = rt._softmax_valid_p_norm_np(wv, lw_in, 1.0)

    # 1) Exact genbutsu (0.0) & certain-ron (1.0) at tau=1.0 plus steep interior targets: < 1e-9.
    b2_b01 = b2_danger.copy()
    b2_steep = b2_danger.copy()
    for g in range(20):
        b2_b01[g, :, 4] = 0.0
        b2_b01[g, :, 31] = 1.0 if (g % 2 == 0) else 0.0
        b2_steep[g, :, 4] = 1.0e-4
        b2_steep[g, :, 31] = 0.999 if (g % 2 == 0) else 1.0e-4
        b2_steep[g, :, 33] = 0.995 if (g % 3 == 0) else 5.0e-4
        b2_steep[g, :, 13] = 1.0e-4
        b2_steep[g, :, 32] = 0.999

    for b2_case, inc_ten, tau, eta_ess in (
        (b2_b01, False, 1.0, 0.70),
        (b2_b01, True, 1.0, 0.50),
        (b2_b01, True, 1.0, math.inf),
        (b2_steep, False, 2.0, 0.70),
        (b2_steep, True, 3.0, 0.50),
    ):
        tel_cpp = sv8.V8SearchTelemetry()
        tel_py = sv8.V8SearchTelemetry()
        lw_cpp, tilt_cpp = rt.apply_bernoulli_ep_np(
            lw_in,
            wv,
            phys_u32,
            b2_case,
            sl_faces,
            tau=tau,
            eta_ess=eta_ess,
            temp=1.0,
            telemetry=tel_cpp,
            phys_true_u32=phys_true_u32,
            include_tenpai=inc_ten,
            b2_tenpai_h=b2_ten if inc_ten else None,
            force_python=False,
        )
        lw_py, tilt_py = rt.apply_bernoulli_ep_np(
            lw_in,
            wv,
            phys_u32,
            b2_case,
            sl_faces,
            tau=tau,
            eta_ess=eta_ess,
            temp=1.0,
            telemetry=tel_py,
            phys_true_u32=phys_true_u32,
            include_tenpai=inc_ten,
            b2_tenpai_h=b2_ten if inc_ten else None,
            force_python=True,
        )
        p_cpp, _, _ = rt._softmax_valid_p_norm_np(wv, lw_cpp, 1.0)
        p_py, _, _ = rt._softmax_valid_p_norm_np(wv, lw_py, 1.0)
        assert np.all(lw_cpp[~valid] == -np.inf)
        assert np.all(lw_py[~valid] == -np.inf)
        assert float(np.max(np.abs(p_cpp - p_py))) < 1.0e-9
        assert float(np.max(np.abs(lw_cpp[valid] - lw_py[valid]))) < 1.0e-9
        assert float(np.max(np.abs(tilt_cpp - tilt_py))) < 1.0e-9
        assert tel_cpp.bernoulli_ep_roots == tel_py.bernoulli_ep_roots
        assert tel_cpp.bernoulli_ep_tr_hits == tel_py.bernoulli_ep_tr_hits
        assert abs(tel_cpp.bernoulli_ep_kl_sum - tel_py.bernoulli_ep_kl_sum) < 1.0e-9
        assert abs(tel_cpp.bernoulli_ep_ess_ratio_sum - tel_py.bernoulli_ep_ess_ratio_sum) < 1.0e-9

    # 2) Extreme conflicting {0.0, 1.0} boundaries at tau=2.0..3.0 (previously drifted > 5.0 at
    # max_iter=12; with max_iter=40 posterior probs/KL/ESS match < 1e-9 and logits < 1e-6).
    b2_extreme = b2_danger.copy()
    for g in range(20):
        b2_extreme[g, :, 4] = 0.0
        b2_extreme[g, :, 31] = 1.0 if (g % 2 == 0) else 0.0
        b2_extreme[g, :, 33] = 0.999 if (g % 3 == 0) else 0.0
        b2_extreme[g, :, 13] = 0.0
        b2_extreme[g, :, 32] = 1.0
        b2_extreme[g, :, 0] = 1.0e-4
    for inc_ten, tau, eta_ess in ((False, 2.5, 0.70), (True, 3.0, 0.50)):
        tel_cpp = sv8.V8SearchTelemetry()
        tel_py = sv8.V8SearchTelemetry()
        lw_cpp, tilt_cpp = rt.apply_bernoulli_ep_np(
            lw_in,
            wv,
            phys_u32,
            b2_extreme,
            sl_faces,
            tau=tau,
            eta_ess=eta_ess,
            temp=1.0,
            telemetry=tel_cpp,
            phys_true_u32=phys_true_u32,
            include_tenpai=inc_ten,
            b2_tenpai_h=b2_ten if inc_ten else None,
            force_python=False,
        )
        lw_py, tilt_py = rt.apply_bernoulli_ep_np(
            lw_in,
            wv,
            phys_u32,
            b2_extreme,
            sl_faces,
            tau=tau,
            eta_ess=eta_ess,
            temp=1.0,
            telemetry=tel_py,
            phys_true_u32=phys_true_u32,
            include_tenpai=inc_ten,
            b2_tenpai_h=b2_ten if inc_ten else None,
            force_python=True,
        )
        p_cpp, _, _ = rt._softmax_valid_p_norm_np(wv, lw_cpp, 1.0)
        p_py, _, _ = rt._softmax_valid_p_norm_np(wv, lw_py, 1.0)
        assert float(np.max(np.abs(p_cpp - p_py))) < 1.0e-9
        assert float(np.max(np.abs(lw_cpp[valid] - lw_py[valid]))) < 1.0e-6
        assert float(np.max(np.abs(tilt_cpp - tilt_py))) < 1.0e-6
        assert tel_cpp.bernoulli_ep_tr_hits == tel_py.bernoulli_ep_tr_hits
        assert abs(tel_cpp.bernoulli_ep_kl_sum - tel_py.bernoulli_ep_kl_sum) < 1.0e-9
        assert abs(tel_cpp.bernoulli_ep_ess_ratio_sum - tel_py.bernoulli_ep_ess_ratio_sum) < 1.0e-9


def test_get_cpp_bernoulli_ep_batch_none_teardown_recovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Setting sys.modules['_mahcu_tpu_ext']=None must not poison future lazy imports."""
    baseline_fn = rt._get_cpp_bernoulli_ep_batch()

    # 1) Cold-state block via sys.modules[name]=None -> teardown -> lazy import recovers cleanly
    # (mocking importlib.import_module avoids re-running nanobind PyInit on an already-loaded .so).
    import_calls = 0

    def _fake_fn(*_a: Any, **_kw: Any) -> dict[str, np.ndarray]:
        return {}

    fake_mod = SimpleNamespace(bernoulli_ep_batch=_fake_fn)
    real_import_module = rt.importlib.import_module

    with monkeypatch.context() as mp_cold:

        def _fake_import_ok(name: str, package: str | None = None) -> Any:
            nonlocal import_calls
            if name == "_mahcu_tpu_ext":
                import_calls += 1
                mp_cold.setitem(sys.modules, name, fake_mod)
                return fake_mod
            return real_import_module(name, package)

        mp_cold.delitem(sys.modules, "_mahcu_tpu_ext", raising=False)
        mp_cold.setattr(rt, "_CPP_BEP_TRIED_IMPORT", False)
        mp_cold.setattr(rt.importlib, "import_module", _fake_import_ok)

        path_before = list(sys.path)
        with monkeypatch.context() as mp_block:
            mp_block.setitem(sys.modules, "_mahcu_tpu_ext", None)
            assert rt._get_cpp_bernoulli_ep_batch() is None
            assert rt._CPP_BEP_TRIED_IMPORT is False
            assert import_calls == 0
            assert sys.path == path_before

        # Teardown deletes None from sys.modules; lazy import must recover cleanly.
        assert rt._get_cpp_bernoulli_ep_batch() is _fake_fn
        assert import_calls == 1
        assert rt._CPP_BEP_TRIED_IMPORT is False

        # Second call hits sys.modules fast-path without re-importing.
        assert rt._get_cpp_bernoulli_ep_batch() is _fake_fn
        assert import_calls == 1

    # 2) Genuine ImportError caches _CPP_BEP_TRIED_IMPORT=True so repeat calls do not retry.
    fail_calls = 0

    def _fake_import_err(name: str, package: str | None = None) -> Any:
        nonlocal fail_calls
        if name == "_mahcu_tpu_ext":
            fail_calls += 1
            raise ImportError("simulated missing _mahcu_tpu_ext")
        return real_import_module(name, package)

    with monkeypatch.context() as mp_err:
        mp_err.delitem(sys.modules, "_mahcu_tpu_ext", raising=False)
        mp_err.setattr(rt, "_CPP_BEP_TRIED_IMPORT", False)
        mp_err.setattr(rt.importlib, "import_module", _fake_import_err)
        assert rt._get_cpp_bernoulli_ep_batch() is None
        assert rt._CPP_BEP_TRIED_IMPORT is True
        assert fail_calls == 1
        assert rt._get_cpp_bernoulli_ep_batch() is None
        assert fail_calls == 1

    # 3) Live teardown on the real module preserves original binding without re-running PyInit.
    with monkeypatch.context() as mp_live_block:
        mp_live_block.setitem(sys.modules, "_mahcu_tpu_ext", None)
        assert rt._get_cpp_bernoulli_ep_batch() is None
    assert rt._get_cpp_bernoulli_ep_batch() is baseline_fn


def test_get_cpp_bernoulli_ep_batch_pep489_concurrent_first_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PEP 489 multi-phase concurrent first import blocks racers until exec_module finishes."""
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    real_import_module = rt.importlib.import_module
    phase1_inserted = threading.Event()
    allow_phase2 = threading.Event()
    import_calls = 0

    def _fake_fn(*_a: object, **_kw: object) -> dict[str, np.ndarray]:
        return {}

    half_mod = SimpleNamespace()

    with monkeypatch.context() as mp_race:

        def _two_phase_import(name: str, package: str | None = None) -> object:
            nonlocal import_calls
            if name == "_mahcu_tpu_ext":
                import_calls += 1
                # Phase 1: module object placed in sys.modules before exec_module binds symbols.
                mp_race.setitem(sys.modules, name, half_mod)
                phase1_inserted.set()
                assert allow_phase2.wait(timeout=5.0)
                # Phase 2: exec_module finishes binding bernoulli_ep_batch.
                half_mod.bernoulli_ep_batch = _fake_fn
                return half_mod
            return real_import_module(name, package)

        mp_race.delitem(sys.modules, "_mahcu_tpu_ext", raising=False)
        mp_race.setattr(rt, "_CPP_BEP_TRIED_IMPORT", False)
        mp_race.setattr(rt.importlib, "import_module", _two_phase_import)

        n_racers = 5
        racers_started = threading.Barrier(n_racers + 1)

        def _racer() -> object:
            assert phase1_inserted.wait(timeout=5.0)
            racers_started.wait(timeout=5.0)
            return rt._get_cpp_bernoulli_ep_batch()

        with ThreadPoolExecutor(max_workers=n_racers + 1) as ex:
            first_fut = ex.submit(rt._get_cpp_bernoulli_ep_batch)
            racer_futs = [ex.submit(_racer) for _ in range(n_racers)]
            try:
                assert phase1_inserted.wait(timeout=5.0)
                racers_started.wait(timeout=5.0)
                time.sleep(0.02)
                # No racer may finish early with None while exec_module is in progress.
                assert not any(f.done() for f in racer_futs)
            finally:
                allow_phase2.set()
            results = [first_fut.result(timeout=5.0)] + [f.result(timeout=5.0) for f in racer_futs]

        assert import_calls == 1
        assert len(results) == n_racers + 1
        assert all(fn is _fake_fn for fn in results)
        assert rt._CPP_BEP_TRIED_IMPORT is False
