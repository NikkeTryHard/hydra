from __future__ import annotations

try:
    from _balanced_compress_common import (
        _assert_compression_invariants,
        _sharp_weights,
        compute_compression_ess_stats,
        np,
        pytest,
        randomized_moment_compress_batch,
        sys,
        time,
    )
except ModuleNotFoundError:
    from hydra3_v8.tests._balanced_compress_common import (
        _assert_compression_invariants,
        _sharp_weights,
        compute_compression_ess_stats,
        np,
        pytest,
        randomized_moment_compress_batch,
        sys,
        time,
    )


def test_wave128a_live_cpp_rank_cube_moments_lean113_lean169_and_mt_determinism(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live C++23 rank_cube_compress_batch: moments < 1e-11, Lean #113, Lean #169, 1T == MT."""
    import hydra3_v8.balanced_compress as bc

    monkeypatch.delenv("HYDRA3_DISABLE_CPP_RANK_CUBE", raising=False)
    cpp_fn = bc._get_cpp_rank_cube_batch()
    if cpp_fn is None:
        pytest.skip("_mahcu_tpu_ext.rank_cube_compress_batch not available in current Python ABI")

    rng = np.random.default_rng(12809)
    g_sz, k_in, d_in, k_tgt = 64, 192, 12, 32
    p = np.empty((g_sz, k_in), dtype=np.float64)
    phi = np.zeros((g_sz, k_in, d_in), dtype=np.float64)
    vm = np.ones((g_sz, k_in), dtype=bool)
    rare = np.zeros((g_sz, k_in), dtype=bool)
    rare_ids = np.array([3, 19, 67, 131], dtype=np.intp)
    for g in range(g_sz):
        rare[g, rare_ids] = True
        if g % 4 == 0:
            p[g] = 0.985 / float(k_in - rare_ids.size)
            p[g, rare_ids] = 0.015 / float(rare_ids.size)
        else:
            p[g] = _sharp_weights(rng, k_in, scale=2.1)
            p[g, rare_ids] = 0.003
            p[g] /= float(np.sum(p[g]))
        if g % 5 == 0:
            vm[g, 168:] = False
            p[g, 168:] = np.nan
        phi[g] = rng.standard_normal((k_in, d_in))
        for col, r_i in enumerate(rare_ids.tolist()):
            phi[g, :, col] = 0.0
            phi[g, r_i, col] = 1.0
        if g % 6 == 1:
            phi[g, :, 6:] = phi[g, :, :6] @ rng.standard_normal((6, d_in - 6)) + 1.5
        if g % 8 == 0:
            phi[g] = 2.0  # quiet rank-1 root

    # 1. Bit-for-bit 1T == 4T == auto MT determinism + bool vs uint8 mask parity.
    out_1t = cpp_fn(p, phi, vm, rare, k_tgt, True, 16, 1.0e-12, 0x128A0001, 1)
    out_4t = cpp_fn(p, phi, vm, rare, k_tgt, True, 16, 1.0e-12, 0x128A0001, 4)
    out_mt = cpp_fn(p, phi, vm, rare, k_tgt, True, 16, 1.0e-12, 0x128A0001, 0)
    out_u8 = cpp_fn(
        p,
        phi,
        vm.astype(np.uint8),
        rare.astype(np.uint8),
        k_tgt,
        True,
        16,
        1.0e-12,
        0x128A0001,
        0,
    )
    for key in ("indices", "weights", "max_moment_err", "effective_rank"):
        assert np.array_equal(out_1t[key], out_4t[key]), f"1T != 4T on {key}"
        assert np.array_equal(out_1t[key], out_mt[key]), f"1T != auto MT on {key}"
        assert np.array_equal(out_1t[key], out_u8[key]), f"bool != uint8 mask on {key}"

    # 2. Moment conservation < 1e-11, Lean #113 cap, and Lean #169 rare_mask prefix invariance.
    out_raw = cpp_fn(p, phi, vm, None, k_tgt, True, 16, 1.0e-12, 0x128A0001, 0)
    out_zero_rm = cpp_fn(p, phi, vm, np.zeros_like(rare), k_tgt, True, 16, 1.0e-12, 0x128A0001, 0)
    assert np.array_equal(out_raw["indices"], out_zero_rm["indices"])
    assert np.array_equal(out_raw["weights"], out_zero_rm["weights"])

    es_cpp, _ = compute_compression_ess_stats(out_mt["indices"], out_mt["weights"])
    for g in range(g_sz):
        p_g = np.where(vm[g] & np.isfinite(p[g]) & (p[g] > 0.0), p[g], 0.0)
        p_g /= float(np.sum(p_g))
        idx_g = out_mt["indices"][g]
        w_g = out_mt["weights"][g]
        r_g = int(out_mt["effective_rank"][g])
        k0_g = k_tgt - r_g + 1
        _assert_compression_invariants(p_g, phi[g], idx_g, w_g, k_tgt, tol_moment=1.0e-11)
        assert float(out_mt["max_moment_err"][g]) < 1.0e-11
        assert float(np.max(w_g)) <= 1.0 / float(k0_g) + 1.0e-12
        assert float(es_cpp[g]) >= float(k0_g) - 1.0e-9
        assert sorted(zip(idx_g.tolist(), w_g.tolist())) == sorted(
            zip(out_raw["indices"][g].tolist(), out_raw["weights"][g].tolist())
        )
        pos_m = w_g > 1.0e-14
        r_cnt = int(np.sum(rare[g, idx_g[pos_m]]))
        o_cnt = int(np.sum(~rare[g, idx_g[pos_m]]))
        if r_cnt > 0 and o_cnt > 0:
            assert bool(rare[g, idx_g[0]])
            assert int(np.sum(rare[g, idx_g[:16]] & (w_g[:16] > 1.0e-14))) >= 1

    # 3. End-to-end randomized_moment_compress_batch matches invariants on live C++ fast-path.
    idx_e2e, w_e2e = randomized_moment_compress_batch(
        p, phi, k_tgt, seed=12810, valid_mask=vm, rare_mask=rare, rank_cap_mode=True, prefix_k=16
    )
    for g in range(g_sz):
        p_g = np.where(vm[g] & np.isfinite(p[g]) & (p[g] > 0.0), p[g], 0.0)
        p_g /= float(np.sum(p_g))
        _assert_compression_invariants(p_g, phi[g], idx_e2e[g], w_e2e[g], k_tgt, tol_moment=1.0e-11)

    # 4. Empty edge cases (G == 0, K == 0, D == 0) and strict C++ input validation.
    out_g0 = cpp_fn(
        np.zeros((0, 16), dtype=np.float64),
        np.zeros((0, 16, 4), dtype=np.float64),
        None,
        None,
        8,
        True,
        4,
        1.0e-12,
        0,
        0,
    )
    assert out_g0["indices"].shape == (0, 8) and out_g0["weights"].shape == (0, 8)
    assert out_g0["max_moment_err"].shape == (0,) and out_g0["effective_rank"].shape == (0,)

    out_k0 = cpp_fn(
        np.zeros((3, 0), dtype=np.float64),
        np.zeros((3, 0, 4), dtype=np.float64),
        None,
        None,
        8,
        True,
        4,
        1.0e-12,
        0,
        0,
    )
    assert out_k0["indices"].shape == (3, 8) and bool(np.all(out_k0["indices"] == 0))
    assert out_k0["weights"].shape == (3, 8) and bool(np.all(out_k0["weights"] == 0.0))

    with pytest.raises(ValueError, match="K"):
        cpp_fn(
            np.ones((1, 257), dtype=np.float64),
            np.zeros((1, 257, 1), dtype=np.float64),
            None,
            None,
            8,
        )
    with pytest.raises(ValueError, match="D"):
        cpp_fn(
            np.ones((1, 16), dtype=np.float64),
            np.zeros((1, 16, 32), dtype=np.float64),
            None,
            None,
            8,
        )
    with pytest.raises(ValueError, match="k_target"):
        cpp_fn(
            np.ones((1, 16), dtype=np.float64),
            np.zeros((1, 16, 2), dtype=np.float64),
            None,
            None,
            0,
        )
    with pytest.raises(ValueError, match="uint8 or bool"):
        cpp_fn(
            np.ones((1, 16), dtype=np.float64),
            np.zeros((1, 16, 2), dtype=np.float64),
            np.ones((1, 16), dtype=np.int32),
            None,
            8,
        )

    # 5. Live 6-thread concurrent execution parity against single-threaded reference.
    import ctypes
    import threading
    from concurrent.futures import ThreadPoolExecutor

    n_workers = 6
    seeds_mt = [0x128E0100 + t for t in range(n_workers)]
    refs_1t = [cpp_fn(p, phi, vm, rare, k_tgt, True, 16, 1.0e-12, s, 1) for s in seeds_mt]
    barrier = threading.Barrier(n_workers)

    def _run_worker(tid: int) -> None:
        barrier.wait(timeout=10.0)
        for _ in range(3):
            res = cpp_fn(p, phi, vm, rare, k_tgt, True, 16, 1.0e-12, seeds_mt[tid], 0)
            for key in ("indices", "weights", "max_moment_err", "effective_rank"):
                assert np.array_equal(res[key], refs_1t[tid][key]), (
                    f"worker {tid} mismatch on {key}"
                )

    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_run_worker, t) for t in range(n_workers)]
        for fut in futs:
            fut.result()

    # 6. DLPack lanes=2 vector uint8 mask must be rejected by both valid_mask and rare_mask.
    class _DLDevice(ctypes.Structure):
        _fields_ = [("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32)]

    class _DLDataType(ctypes.Structure):
        _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]

    class _DLTensor(ctypes.Structure):
        _fields_ = [
            ("data", ctypes.c_void_p),
            ("device", _DLDevice),
            ("ndim", ctypes.c_int32),
            ("dtype", _DLDataType),
            ("shape", ctypes.POINTER(ctypes.c_int64)),
            ("strides", ctypes.POINTER(ctypes.c_int64)),
            ("byte_offset", ctypes.c_uint64),
        ]

    class _DLManagedTensor(ctypes.Structure):
        _fields_ = [
            ("dl_tensor", _DLTensor),
            ("manager_ctx", ctypes.c_void_p),
            ("deleter", ctypes.c_void_p),
        ]

    _pycap_new = ctypes.pythonapi.PyCapsule_New
    _pycap_new.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
    _pycap_new.restype = ctypes.py_object

    class _Lanes2MaskDLPack:
        def __init__(self, rows: int, cols: int) -> None:
            self._buf = (ctypes.c_uint8 * (rows * cols * 2))()
            self._shape = (ctypes.c_int64 * 2)(rows, cols)
            self._strides = (ctypes.c_int64 * 2)(cols, 1)
            self._mt = _DLManagedTensor(
                _DLTensor(
                    ctypes.addressof(self._buf),
                    _DLDevice(1, 0),
                    2,
                    _DLDataType(1, 8, 2),
                    self._shape,
                    self._strides,
                    0,
                ),
                None,
                None,
            )

        def __dlpack_device__(self) -> tuple[int, int]:
            return (1, 0)

        def __dlpack__(self, stream: object = None) -> object:
            del stream
            return _pycap_new(ctypes.addressof(self._mt), b"dltensor", None)

    p_dl = np.full((2, 8), 1.0 / 8.0, dtype=np.float64)
    phi_dl = np.zeros((2, 8, 2), dtype=np.float64)
    with pytest.raises((ValueError, TypeError)):
        cpp_fn(p_dl, phi_dl, _Lanes2MaskDLPack(2, 8), None, 4)
    with pytest.raises((ValueError, TypeError)):
        cpp_fn(p_dl, phi_dl, None, _Lanes2MaskDLPack(2, 8), 4)


def test_wave128e_validate_phi_finite_warnings_and_concurrent_first_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wave-128E regressions: zero RuntimeWarnings on +/-inf or 1e307 phi + PEP 489 import lock."""
    import threading
    import warnings
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    import hydra3_v8.balanced_compress as bc

    # 1) +inf/-inf canceling phi raises ValueError with 0 warnings; finite 1e307 dispatches cleanly.
    spy_calls = 0

    def _spy_rc(
        p_in: np.ndarray,
        _phi_in: np.ndarray,
        _vm: np.ndarray | None,
        _rm: np.ndarray | None,
        k_target: int,
        *_rest: object,
    ) -> dict[str, np.ndarray]:
        nonlocal spy_calls
        spy_calls += 1
        g_n = int(p_in.shape[0])
        return {
            "indices": np.broadcast_to(np.arange(k_target, dtype=np.int32), (g_n, k_target)).copy(),
            "weights": np.full((g_n, k_target), 1.0 / float(k_target), dtype=np.float64),
            "max_moment_err": np.zeros((g_n,), dtype=np.float64),
            "effective_rank": np.ones((g_n,), dtype=np.int32),
        }

    p_ok = np.full((2, 16), 1.0 / 16.0, dtype=np.float64)
    with monkeypatch.context() as mp_spy:
        mp_spy.delenv("HYDRA3_DISABLE_CPP_RANK_CUBE", raising=False)
        mp_spy.setitem(
            sys.modules, "_mahcu_tpu_ext", SimpleNamespace(rank_cube_compress_batch=_spy_rc)
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")

            phi_cancel = np.zeros((2, 16, 4), dtype=np.float64)
            phi_cancel[0, 0, 0] = np.inf
            phi_cancel[0, 1, 0] = -np.inf
            with pytest.raises(ValueError, match="finite"):
                randomized_moment_compress_batch(p_ok, phi_cancel, 8, seed=12851)
            assert spy_calls == 0

            phi_large = np.full((2, 16, 4), 1.0e307, dtype=np.float64)
            idx_lg, w_lg = randomized_moment_compress_batch(p_ok, phi_large, 8, seed=12852)
            assert spy_calls == 1
            assert idx_lg.shape == (2, 8) and w_lg.shape == (2, 8)

            # Masked-out +/-inf/nan with active 1e307 must also dispatch cleanly with 0 warnings.
            vm_part = np.ones((2, 16), dtype=bool)
            vm_part[:, 12:] = False
            phi_masked = np.full((2, 16, 4), 1.0e307, dtype=np.float64)
            phi_masked[:, 12, :] = np.inf
            phi_masked[:, 13, :] = -np.inf
            phi_masked[:, 14:, :] = np.nan
            idx_mk, w_mk = randomized_moment_compress_batch(
                p_ok, phi_masked, 8, seed=12853, valid_mask=vm_part
            )
            assert spy_calls == 2
            assert idx_mk.shape == (2, 8) and w_mk.shape == (2, 8)

    # 2) PEP 489 multi-phase concurrent first import: racing threads block on _CPP_RC_IMPORT_LOCK
    # instead of returning None on a half-initialized module already inserted in sys.modules.
    real_import_module = bc.importlib.import_module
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
                # Phase 2: exec_module finishes binding rank_cube_compress_batch.
                half_mod.rank_cube_compress_batch = _fake_fn
                return half_mod
            return real_import_module(name, package)

        mp_race.delenv("HYDRA3_DISABLE_CPP_RANK_CUBE", raising=False)
        mp_race.delitem(sys.modules, "_mahcu_tpu_ext", raising=False)
        mp_race.setattr(bc, "_CPP_RC_TRIED_IMPORT", False)
        mp_race.setattr(bc.importlib, "import_module", _two_phase_import)

        n_racers = 5
        racers_started = threading.Barrier(n_racers + 1)

        def _racer() -> object:
            assert phase1_inserted.wait(timeout=5.0)
            racers_started.wait(timeout=5.0)
            return bc._get_cpp_rank_cube_batch()

        with ThreadPoolExecutor(max_workers=n_racers + 1) as ex:
            first_fut = ex.submit(bc._get_cpp_rank_cube_batch)
            racer_futs = [ex.submit(_racer) for _ in range(n_racers)]
            assert phase1_inserted.wait(timeout=5.0)
            racers_started.wait(timeout=5.0)
            time.sleep(0.02)
            # No racer may finish early with None while exec_module is in progress.
            assert not any(f.done() for f in racer_futs)
            allow_phase2.set()
            results = [first_fut.result(timeout=5.0)] + [f.result(timeout=5.0) for f in racer_futs]

        assert import_calls == 1
        assert all(fn is _fake_fn for fn in results)
        assert bc._CPP_RC_TRIED_IMPORT is False
