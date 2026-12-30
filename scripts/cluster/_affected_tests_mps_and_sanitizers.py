from __future__ import annotations

import ctypes as ct
import os
import signal
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path


def test_p2_03_and_p2_19_mps_cvd_spec_and_nvml_sched(monkeypatch, tmp_path: Path) -> None:
    import _gpu_sched
    import _mps

    two_gpus = ({0: "GPU-aaaa-1111", 1: "GPU-bbbb-2222"}, ["GPU-aaaa-1111", "GPU-bbbb-2222"])
    one_gpu = ({0: "GPU-aaaa-1111"}, ["GPU-aaaa-1111"])

    with monkeypatch.context() as mp:
        mp.setattr(_mps, "_enumerate_gpu_uuids", lambda: two_gpus)
        # Stop at first invalid/empty/out-of-range token: never expose trailing GPUs.
        assert _mps._resolve_cvd_uuids("0,99,1") == ["GPU-aaaa-1111"]
        assert _mps._resolve_cvd_uuids("0,invalid,1") == ["GPU-aaaa-1111"]
        assert _mps._resolve_cvd_uuids("0,,1") == ["GPU-aaaa-1111"]
        assert _mps._resolve_cvd_uuids(",1") == []
        assert _mps._resolve_cvd_uuids("GPU-") == []
        assert _mps._resolve_cvd_uuids("GPU-aaaa") == ["GPU-aaaa-1111"]
        for hide_val in ("", "-1", "None", "void", "99", ",1", "GPU-"):
            assert _mps._cvd_hides_all_gpus(hide_val) is True, hide_val
            assert _mps._resolve_target_gpus({"CUDA_VISIBLE_DEVICES": hide_val}) == ("", "", [], "")
        # Hide-all in mps_session skips MPS AND preserves CUDA_VISIBLE_DEVICES.
        mp.setattr(_mps.shutil, "which", lambda _n: "/usr/bin/nvidia-cuda-mps-control")
        mp.delenv("CUDA_MPS_PIPE_DIRECTORY", raising=False)
        mp.delenv("HYDRA3_NO_MPS", raising=False)
        mp.setenv("CUDA_VISIBLE_DEVICES", "None")
        with _mps.mps_session():
            assert os.environ.get("CUDA_VISIBLE_DEVICES") == "None"
            assert not os.environ.get("CUDA_MPS_PIPE_DIRECTORY")

    with monkeypatch.context() as mp:
        mp.setattr(_mps, "_enumerate_gpu_uuids", lambda: one_gpu)
        assert _mps._resolve_cvd_uuids("1,0") == []
        assert _mps._cvd_hides_all_gpus("1,0") is True

    # P2-19: strip_mps_env uses setdefault so explicit override isn't clobbered.
    env_ov = {
        "CUDA_VISIBLE_DEVICES": "2",
        _mps._ORIG_CVD_K: "1",
        _mps._PIPE_K: "/tmp/p",
    }
    _mps.strip_mps_env(env_ov)
    assert env_ov["CUDA_VISIBLE_DEVICES"] == "2" and env_ov[_mps._PIPE_K] == ""
    env_restore = {_mps._ORIG_CVD_K: "1", _mps._PIPE_K: "/tmp/p"}
    _mps.strip_mps_env(env_restore)
    assert env_restore["CUDA_VISIBLE_DEVICES"] == "1"

    # P2-19: active_gpu_selector prefers _TARGET_DEVICES_K over _ORIG_CVD_K and halts on `,1`.
    assert (
        _mps.active_gpu_selector({_mps._TARGET_DEVICES_K: "GPU-aaaa-1111", _mps._ORIG_CVD_K: "1"})
        == "GPU-aaaa-1111"
    )
    assert _mps.active_gpu_selector({"CUDA_VISIBLE_DEVICES": ",1"}) == 0

    # P2-19: pre-r595 absent state.json + pre-exported PROTO=3 must NOT invoke `-p 3`.
    with monkeypatch.context() as mp:
        mp.setenv(_mps._PROTO_K, "3")
        mp.setattr(_mps.shutil, "which", lambda _n: "/fake/mps-ctrl")
        mp.setattr(_mps, "_binary_supports_mps_v3", lambda _c: False)
        pipe_d = tmp_path / "no_state_pipe"
        pipe_d.mkdir()
        _, proto = _mps._resolve_ctrl_pipe_and_proto(str(pipe_d))
        assert proto == 2
        seen_cmds: list[list[str]] = []
        mp.setattr(_mps, "_run_out", lambda cmd, **_kw: seen_cmds.append(list(cmd)) or (0, ""))
        _mps._list_active_mps_clients("/fake/mps-ctrl", str(pipe_d), 3)
        assert seen_cmds and all("-p" not in c for c in seen_cmds)

    # P2-19: HYDRA3_MPS_PROTOCOL=2 rejects reusing warm v3 daemon.
    with monkeypatch.context() as mp:
        mp.setenv("HYDRA3_MPS_PROTOCOL", "2")
        assert _mps._proto_matches_requested(3) is False
        assert _mps._proto_matches_requested(2) is True

    # P2-19: _spawn_idle_reaper passes -E PATH=... to systemd-run.
    with monkeypatch.context() as mp:
        reaper_cmds: list[list[str]] = []
        mp.setattr(_mps, "_systemd_user_available", lambda: "/usr/bin/systemd-run")
        mp.setattr(_mps.shutil, "which", lambda _n: None)
        mp.setattr(_mps, "_run_q", lambda cmd, **_kw: reaper_cmds.append(list(cmd)) or 0)
        _mps._spawn_idle_reaper(str(tmp_path / "mps"), 60.0)
        assert reaper_cmds and any(arg.startswith("PATH=") for arg in reaper_cmds[0])

    # P2-19: _gpu_sched comma-split, halt on invalid first token, default device_index=None, MIG+ambiguity.
    with monkeypatch.context() as mp:
        mp.setenv("CUDA_VISIBLE_DEVICES", "1,0")
        assert _gpu_sched._resolve_gpu_selector() == 1
        assert _gpu_sched.NvmlMonitor()._idx == 1
        mp.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        mp.delenv("HYDRA3_MPS_TARGET_DEVICES", raising=False)
        mp.delenv("HYDRA3_MPS_ORIG_CUDA_VISIBLE_DEVICES", raising=False)
        assert _gpu_sched.NvmlMonitor()._idx == 0
    assert _gpu_sched._resolve_gpu_selector("1,2") == 1
    assert _gpu_sched._resolve_gpu_selector(",1") == 0
    assert _gpu_sched._resolve_gpu_selector("invalid,1") == 0
    assert _gpu_sched._resolve_gpu_selector("GPU-") == 0

    class _CFn:
        def __init__(self, fn) -> None:
            self._fn = fn
            self.argtypes = None
            self.restype = None

        def __call__(self, *args):
            return self._fn(*args)

    class _FakeNvml:
        def __init__(self, gpu_uuids: list[str], mig_map: dict[int, list[str]]) -> None:
            self._gpu_uuids = gpu_uuids
            self._mig_map = mig_map
            self.nvmlDeviceGetCount_v2 = _CFn(self._get_count)
            self.nvmlDeviceGetHandleByIndex_v2 = _CFn(self._get_handle)
            self.nvmlDeviceGetUUID = _CFn(self._get_uuid)
            self.nvmlDeviceGetMaxMigDeviceCount = _CFn(self._get_mig_cnt)
            self.nvmlDeviceGetMigDeviceHandleByIndex = _CFn(self._get_mig_handle)

        def _get_count(self, ptr) -> int:
            ptr._obj.value = len(self._gpu_uuids)
            return 0

        def _get_handle(self, idx: int, ptr) -> int:
            ptr._obj.value = 100 + idx
            return 0

        def _get_mig_cnt(self, dev, ptr) -> int:
            ptr._obj.value = len(self._mig_map.get(int(dev.value) - 100, []))
            return 0

        def _get_mig_handle(self, dev, mi: int, ptr) -> int:
            gidx = int(dev.value) - 100
            ptr._obj.value = 1000 + gidx * 10 + mi
            return 0

        def _get_uuid(self, dev, buf, _sz: int) -> int:
            v = int(dev.value)
            if v >= 1000:
                gidx = (v - 1000) // 10
                mi = (v - 1000) % 10
                u = self._mig_map[gidx][mi]
            else:
                u = self._gpu_uuids[v - 100]
            buf.value = u.encode("utf-8")
            return 0

    fake_lib = _FakeNvml(
        ["GPU-aaaa-1111", "GPU-aaaa-2222"],
        {0: ["MIG-xxxx-0001", "MIG-yyyy-0002"], 1: []},
    )
    mon = _gpu_sched.NvmlMonitor("MIG-xxxx")
    out_dev = ct.c_void_p()
    assert mon._lookup_uuid_prefix(fake_lib, "MIG-xxxx", out_dev) == 0
    assert mon._idx == "MIG-xxxx-0001" and out_dev.value == 1000
    assert mon._lookup_uuid_prefix(fake_lib, "GPU-aaaa", out_dev) == -1
    assert mon._lookup_uuid_prefix(fake_lib, "GPU-", out_dev) == -1


def test_p2_05_p2_16b_p2_18_and_swarm2_p1_04_gpu_sanitizers(monkeypatch, tmp_path: Path) -> None:
    import run_gpu_sanitizers as rgs

    # P2-18(b): HYDRA3_RACECHECK_MPS and HYDRA3_MPS_* excluded from cache env sig.
    with monkeypatch.context() as mp:
        mp.setenv("HYDRA3_RACECHECK_MPS", "1")
        mp.setenv("HYDRA3_MPS_PROTOCOL", "2")
        mp.setenv("HYDRA3_MPS_TARGET_DEVICES", "GPU-aaaa")
        amb = dict(rgs._ambient_hydra_env())
        assert "HYDRA3_RACECHECK_MPS" not in amb
        assert not any(k.startswith("HYDRA3_MPS_") for k in amb)

    # P2-18(c): _cmake_caches_compatible_for_memcheck fails closed on missing keys & MEMCHECK=OFF.
    b1 = tmp_path / "b1"
    b2 = tmp_path / "b2"
    b1.mkdir()
    b2.mkdir()
    base_cache = (
        "CMAKE_BUILD_TYPE:STRING=Release\n"
        "HYDRA3_CUDA_ARCHS:STRING=120a\n"
        "CMAKE_CUDA_ARCHITECTURES:STRING=75\n"
        "HYDRA3_HOST_ASAN:BOOL=OFF\n"
    )
    (b1 / "CMakeCache.txt").write_text(
        base_cache + "HYDRA3_DEVICE_SANITIZE_MEMCHECK:BOOL=OFF\n", encoding="utf-8"
    )
    (b2 / "CMakeCache.txt").write_text(
        base_cache + "HYDRA3_DEVICE_SANITIZE_MEMCHECK:BOOL=OFF\n", encoding="utf-8"
    )
    assert rgs._cmake_caches_compatible_for_memcheck(str(b1), str(b2)) is False
    (b2 / "CMakeCache.txt").write_text(base_cache, encoding="utf-8")
    assert rgs._cmake_caches_compatible_for_memcheck(str(b1), str(b2)) is False
    (b2 / "CMakeCache.txt").write_text(
        base_cache + "HYDRA3_DEVICE_SANITIZE_MEMCHECK:BOOL=ON\n", encoding="utf-8"
    )
    assert rgs._cmake_caches_compatible_for_memcheck(str(b1), str(b2)) is True
    # Missing HYDRA3_CUDA_ARCHS in both -> fail closed.
    (b1 / "CMakeCache.txt").write_text("CMAKE_BUILD_TYPE:STRING=Release\n", encoding="utf-8")
    (b2 / "CMakeCache.txt").write_text(
        "CMAKE_BUILD_TYPE:STRING=Release\nHYDRA3_DEVICE_SANITIZE_MEMCHECK:BOOL=ON\n",
        encoding="utf-8",
    )
    assert rgs._cmake_caches_compatible_for_memcheck(str(b1), str(b2)) is False

    # P2-18(a): _ninja_has_pending_work does NOT ignore Re-running CMake when needs_sanitize=False
    # and handles escaped spaces in bdir with cmake.verify_globs.
    standalone_bdir = tmp_path / "mahcu_standalone"
    standalone_bdir.mkdir()
    (standalone_bdir / "build.ninja").write_text("rule R\n  command = true\n", encoding="utf-8")
    with monkeypatch.context() as mp:
        mp.setattr(
            rgs.subprocess,
            "run",
            lambda cmd, **_kw: subprocess.CompletedProcess(
                cmd, 0, stdout="[1/1] Re-running CMake...\n", stderr=""
            ),
        )
        assert rgs._ninja_has_pending_work(str(standalone_bdir), ["bin_a"]) is True

    spaced_bdir = tmp_path / "my build dir"
    spaced_bdir.mkdir()
    (spaced_bdir / "build.ninja").write_text(
        "build build.ninja: RERUN_CMAKE /tmp/my$ build$ dir/CMakeFiles/cmake.verify_globs CMakeLists.txt\n",
        encoding="utf-8",
    )
    sanitized_contents: list[str] = []

    def _capture_ninja_manifest(cmd, **_kw):
        f_idx = cmd.index("-f") + 1
        sanitized_contents.append(Path(cmd[f_idx]).read_text(encoding="utf-8"))
        return subprocess.CompletedProcess(cmd, 0, stdout="ninja: no work to do.\n", stderr="")

    with monkeypatch.context() as mp:
        mp.setattr(rgs.subprocess, "run", _capture_ninja_manifest)
        assert rgs._ninja_has_pending_work(str(spaced_bdir), ["bin_a"]) is False
    assert sanitized_contents and "cmake.verify_globs" not in sanitized_contents[0]
    assert "/tmp/my$" not in sanitized_contents[0]

    # P2-16(b): expand_shards refuses partial-macro narrowing unless ALL cases matched.
    exe = str(tmp_path / "hydra3_cpp" / "hydra3_gtest_demo")
    job = rgs.BaseJob("memcheck", "hydra3_gtest_demo", exe, ("--gtest_brief=1",), ())
    caps = rgs.SanCaps(True, True, True, True, False, (2026, 4))
    shards_partial, _, _ = rgs.expand_shards(
        [job],
        {(exe, ""): ["DemoSuite.CaseAlpha", "ExpandedSuite.CaseGamma"]},
        {},
        18.0,
        64,
        True,
        "",
        False,
        str(tmp_path),
        "sig",
        caps,
        affected_gtest_filters={
            "hydra3_cpp/hydra3_gtest_demo": ("DemoSuite.CaseAlpha", "HEADER_MACRO.CaseGamma")
        },
        bdir=str(tmp_path),
    )
    assert len(shards_partial) == 1 and shards_partial[0].args == ("--gtest_brief=1",)

    # P2-05: _run_phase derives live mps_active=False when HYDRA3_NO_MPS=1 or mps_session fails.
    shard = rgs.ShardJob(
        "memcheck", "demo::A", exe, ("--gtest_brief=1",), (), ("k1",), (), 1.0, None, True
    )
    seen_disable_mps: list[bool] = []
    seen_mem_limits: list[int | None] = []

    def fake_run_shard(_slot, sh, *_a, disable_mps=False, mps_mem_limit_mb=None, **_kw):
        seen_disable_mps.append(disable_mps)
        seen_mem_limits.append(mps_mem_limit_mb)
        # Parallel fails with non-0, serial retry passes -> MUST NOT waive when mps_active=False!
        if len(seen_disable_mps) == 1:
            return sh, 1, 0.1, "transient failure", 10, 10
        return sh, 0, 0.1, "ok", 10, 10

    @contextmanager
    def _failed_mps():
        # Yields WITHOUT setting CUDA_MPS_PIPE_DIRECTORY (simulates failed MPS startup).
        yield

    class _DummyNvml:
        last_free_vram_mb = 8192

        def __init__(self, *_a, **_kw) -> None:
            pass

        def start(self) -> None:
            pass

        def poll_once(self) -> tuple[int, int, int]:
            return 12288, 8192, 4096

        def job_usage_mb(self, _pgid: int) -> tuple[int, int]:
            return 0, 0

        def close(self) -> None:
            pass

    failed_out: list[str] = []
    flaky_out: list[str] = []
    with monkeypatch.context() as mp:
        mp.delenv("CUDA_MPS_PIPE_DIRECTORY", raising=False)
        mp.delenv("HYDRA3_NO_MPS", raising=False)
        mp.setattr(rgs, "mps_session", _failed_mps)
        mp.setattr(rgs, "NvmlMonitor", _DummyNvml)
        mp.setattr(rgs, "run_shard", fake_run_shard)
        rgs._run_phase(
            "mem/init/sync",
            [shard],
            1,
            1024,
            1024,
            "/bin/true",
            caps,
            2,
            0,
            8,
            30.0,
            False,
            {},
            str(tmp_path / "timings.json"),
            failed_out,
            flaky_out,
            [],
            use_mps=True,
        )
    assert seen_disable_mps == [True, True]
    assert seen_mem_limits == [None, None]
    assert flaky_out == [] and any("non-mps" in f for f in failed_out)

    # Swarm 2 P1-04(a): SIGTERM during non-MPS phase raises SystemExit(143) and kills active child.
    spawned_pids: list[int] = []

    def _run_sleeper_shard(_slot, sh, *_a, active_procs=None, proc_lock=None, on_spawn=None, **_kw):
        p = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        spawned_pids.append(p.pid)
        if active_procs is not None and proc_lock is not None:
            with proc_lock:
                active_procs.add(p)
        if on_spawn is not None:
            on_spawn(p.pid)
        # Deliver SIGTERM to the main thread once the child is registered and running.
        threading.Timer(0.05, os.kill, args=(os.getpid(), signal.SIGTERM)).start()
        try:
            out, _ = p.communicate(timeout=30)
            return sh, p.returncode, 0.1, out or "", 0, 0
        finally:
            if active_procs is not None and proc_lock is not None:
                with proc_lock:
                    active_procs.discard(p)

    with monkeypatch.context() as mp:
        mp.setattr(rgs, "NvmlMonitor", _DummyNvml)
        mp.setattr(rgs, "run_shard", _run_sleeper_shard)
        exit_code = None
        try:
            rgs._run_phase(
                "racecheck",
                [shard],
                1,
                1024,
                1024,
                "/bin/true",
                caps,
                2,
                0,
                8,
                30.0,
                False,
                {},
                str(tmp_path / "timings2.json"),
                [],
                [],
                [],
                use_mps=False,
            )
        except SystemExit as exc:
            exit_code = exc.code
        assert exit_code == 128 + signal.SIGTERM
        assert len(spawned_pids) == 1
        time.sleep(0.05)
        try:
            os.killpg(spawned_pids[0], 0)
            still_alive = True
        except ProcessLookupError:
            still_alive = False
        assert still_alive is False

    # Swarm 2 P1-04(b): Double-signal resilience in Phase-1 MPS teardown kills & reaps active
    # child BEFORE phase_ctx.__exit__() releases the MPS lease.
    mps_events: list[str] = []
    mps_spawned: list[subprocess.Popen[str]] = []

    @contextmanager
    def _tracking_mps():
        prev_pipe = os.environ.get("CUDA_MPS_PIPE_DIRECTORY")
        os.environ["CUDA_MPS_PIPE_DIRECTORY"] = str(tmp_path / "fake_mps_pipe")
        mps_events.append("mps_enter")
        try:
            yield
        finally:
            # Every spawned child MUST already be dead & reaped before MPS lease release!
            assert mps_spawned and all(p.poll() is not None for p in mps_spawned)
            mps_events.append("mps_exit")
            if prev_pipe is None:
                os.environ.pop("CUDA_MPS_PIPE_DIRECTORY", None)
            else:
                os.environ["CUDA_MPS_PIPE_DIRECTORY"] = prev_pipe

    def _run_mps_sleeper(_slot, sh, *_a, active_procs=None, proc_lock=None, on_spawn=None, **_kw):
        p = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        mps_spawned.append(p)
        if active_procs is not None and proc_lock is not None:
            with proc_lock:
                active_procs.add(p)
        if on_spawn is not None:
            on_spawn(p.pid)
        sig_timer = threading.Timer(0.05, os.kill, args=(os.getpid(), signal.SIGTERM))
        sig_timer.start()
        try:
            out, _ = p.communicate(timeout=30)
            return sh, p.returncode, 0.1, out or "", 0, 0
        finally:
            sig_timer.cancel()
            if active_procs is not None and proc_lock is not None:
                with proc_lock:
                    active_procs.discard(p)

    with monkeypatch.context() as mp:
        mp.delenv("HYDRA3_NO_MPS", raising=False)
        mp.setattr(rgs, "mps_session", _tracking_mps)
        mp.setattr(rgs, "NvmlMonitor", _DummyNvml)
        mp.setattr(rgs, "run_shard", _run_mps_sleeper)

        def _interrupt_mps_term(pid: int) -> list[int]:
            mps_events.append(f"mps_term:{pid}")
            raise KeyboardInterrupt("simulated 2nd signal during MPS teardown")

        mp.setattr(rgs, "mps_terminate_client_tree", _interrupt_mps_term)
        got_exc: BaseException | None = None
        try:
            rgs._run_phase(
                "mem/init/sync",
                [shard],
                1,
                1024,
                1024,
                "/bin/true",
                caps,
                2,
                0,
                8,
                30.0,
                False,
                {},
                str(tmp_path / "timings3.json"),
                [],
                [],
                [],
                use_mps=True,
            )
        except (KeyboardInterrupt, SystemExit) as exc:
            got_exc = exc
        assert got_exc is not None
        assert mps_events[0] == "mps_enter"
        assert mps_events[-1] == "mps_exit"
        assert any(ev.startswith("mps_term:") for ev in mps_events)
        assert len(mps_spawned) == 1 and mps_spawned[0].poll() is not None
