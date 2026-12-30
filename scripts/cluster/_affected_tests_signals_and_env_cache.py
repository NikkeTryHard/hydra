from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from _affected_tests_common import ROOT


def test_p2_har_02_03_07_08_and_p3_har_02_mt_signals_uuid_mps_and_env_cache(
    monkeypatch, tmp_path: Path
) -> None:
    import _mps
    import run_gpu_sanitizers as rgs
    import run_test_fast

    # P3-HAR-02: HYDRA3_AFFECTED_NO_COMMENT_SKIP is excluded from sanitizer cache ambient env.
    assert "HYDRA3_AFFECTED_NO_COMMENT_SKIP" in rgs._RUNNER_CONTROL_ENV_KEYS
    with monkeypatch.context() as mp:
        mp.setenv("HYDRA3_AFFECTED_NO_COMMENT_SKIP", "1")
        assert all(k != "HYDRA3_AFFECTED_NO_COMMENT_SKIP" for k, _ in rgs._ambient_hydra_env())

    # P2-HAR-03: active_gpu_selector expands unique abbreviated GPU-/MIG- UUID prefixes.
    full_gpu0 = "GPU-1111aaaa-2222-3333-4444-555566667777"
    full_gpu1 = "GPU-9999bbbb-2222-3333-4444-555566667777"
    full_mig0 = "MIG-1111aaaa-0000-1111-2222-333344445555"
    with monkeypatch.context() as mp:
        mp.setattr(
            _mps,
            "_enumerate_gpu_uuids",
            lambda: ({0: full_gpu0, 1: full_gpu1}, [full_gpu0, full_gpu1, full_mig0]),
        )
        assert _mps.active_gpu_selector({"CUDA_VISIBLE_DEVICES": "GPU-1111"}) == full_gpu0
        assert _mps.active_gpu_selector({"CUDA_VISIBLE_DEVICES": "MIG-1111"}) == full_mig0
        assert _mps.active_gpu_selector({"CUDA_VISIBLE_DEVICES": full_gpu1}) == full_gpu1
        assert _mps.active_gpu_selector({"CUDA_VISIBLE_DEVICES": "GPU-"}) == 0
    # Ambiguous prefix MUST NOT guess the wrong GPU.
    ambig_a = "GPU-aaaa1111-0000-0000-0000-000000000001"
    ambig_b = "GPU-aaaa2222-0000-0000-0000-000000000002"
    with monkeypatch.context() as mp:
        mp.setattr(
            _mps, "_enumerate_gpu_uuids", lambda: ({0: ambig_a, 1: ambig_b}, [ambig_a, ambig_b])
        )
        assert _mps.active_gpu_selector({"CUDA_VISIBLE_DEVICES": "GPU-aaaa"}) == "GPU-aaaa"

    # P2-HAR-08: HYDRA3_MPS_PROTOCOL=3 reuses healthy fallback v2 daemon on pre-r595 hosts,
    # and _stop_persistent_mps_locked passes v2 env (no PROTO=3) into v2 quit fallback.
    with monkeypatch.context() as mp:
        mp.setenv("HYDRA3_MPS_PROTOCOL", "3")
        mp.setattr(_mps, "_supports_mps_v3", lambda _c: False)
        assert _mps._proto_matches_requested(2, "/fake/ctrl") is True
        assert _mps._proto_matches_requested(3, "/fake/ctrl") is False
        mp.setattr(_mps, "_supports_mps_v3", lambda _c: True)
        assert _mps._proto_matches_requested(2, "/fake/ctrl") is False
        assert _mps._proto_matches_requested(3, "/fake/ctrl") is True

    stale_root = tmp_path / "stale_v3_mps"
    stale_pipe = stale_root / "pipe"
    stale_pipe.mkdir(parents=True)
    _mps._write_state(
        str(stale_root),
        {"protocol": 3, "ctrl_pipe_dir": str(stale_pipe), "unit": ""},
    )
    quit_envs: list[dict[str, str]] = []
    with monkeypatch.context() as mp:
        mp.setenv(_mps._PROTO_K, "3")
        mp.setattr(_mps, "_binary_supports_mps_v3", lambda _c: False)
        mp.setattr(_mps, "_terminate_mps_daemons", lambda *_a, **_kw: None)
        mp.setattr(
            _mps,
            "_run_q",
            lambda _cmd, *, env=None, **_kw: quit_envs.append(dict(env or {})) or 0,
        )
        _mps._stop_persistent_mps_locked(str(stale_root), "/fake/ctrl")
    assert quit_envs and _mps._PROTO_K not in quit_envs[0]

    # P2-HAR-02 + P2-HAR-07: Real multi-threaded 2nd OS SIGTERM during kill_all_active MUST NOT
    # abort mps_terminate_client_tree(), MUST reap child before MPS exit, AND MUST close nvml_mon!
    nvml_closed = False
    bg_stop = threading.Event()

    class _ThreadedDummyNvml:
        def __init__(self, _sel=0) -> None:
            self.last_free_vram_mb = 8192
            self._thr: threading.Thread | None = None

        def start(self) -> None:
            self._thr = threading.Thread(target=lambda: bg_stop.wait(5.0), daemon=True)
            self._thr.start()

        def close(self) -> None:
            nonlocal nvml_closed
            nvml_closed = True
            bg_stop.set()
            if self._thr is not None:
                self._thr.join(timeout=1.0)

        def poll_once(self):
            return 12288, 8192, 0

        def register_job(self, *_a, **_kw) -> None:
            pass

        def unregister_job(self, *_a, **_kw):
            return 128, 256

        def job_usage_mb(self, _pgid: int):
            return 128, 256

    shard = rgs.ShardJob(
        "memcheck", "mt_sig_test", "/bin/true", (), (), ("k1",), (), 1.0, None, True
    )
    caps = rgs.SanCaps(True, True, True, True, False, (2026, 4))
    mps_term_completed: list[int] = []
    spawned: list[subprocess.Popen[str]] = []
    mps_exited_clean = False

    @contextmanager
    def _mt_mps():
        nonlocal mps_exited_clean
        prev_pipe = os.environ.get("CUDA_MPS_PIPE_DIRECTORY")
        os.environ["CUDA_MPS_PIPE_DIRECTORY"] = str(tmp_path / "mt_pipe")
        try:
            yield
        finally:
            mps_exited_clean = bool(spawned and all(p.poll() is not None for p in spawned))
            if prev_pipe is None:
                os.environ.pop("CUDA_MPS_PIPE_DIRECTORY", None)
            else:
                os.environ["CUDA_MPS_PIPE_DIRECTORY"] = prev_pipe

    def _mt_sleeper(_slot, sh, *_a, active_procs=None, proc_lock=None, on_spawn=None, **_kw):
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
        spawned.append(p)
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

    def _real_2nd_sigterm_mps_term(pid: int) -> list[int]:
        # Fire real OS SIGTERM from a background thread (bypasses pthread_sigmask on Linux!).
        t = threading.Thread(
            target=lambda: (time.sleep(0.02), os.kill(os.getpid(), signal.SIGTERM)),
            daemon=True,
        )
        t.start()
        time.sleep(0.12)
        t.join(timeout=1.0)
        mps_term_completed.append(pid)
        return [pid]

    with monkeypatch.context() as mp:
        mp.delenv("HYDRA3_NO_MPS", raising=False)
        mp.setattr(rgs, "mps_session", _mt_mps)
        mp.setattr(rgs, "NvmlMonitor", _ThreadedDummyNvml)
        mp.setattr(rgs, "run_shard", _mt_sleeper)
        mp.setattr(rgs, "mps_terminate_client_tree", _real_2nd_sigterm_mps_term)
        got_code: object = None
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
                str(tmp_path / "mt_timings.json"),
                [],
                [],
                [],
                use_mps=True,
            )
        except SystemExit as exc:
            got_code = exc.code
    assert got_code == 128 + signal.SIGTERM
    assert spawned and mps_term_completed == [spawned[0].pid]
    assert mps_exited_clean is True
    assert nvml_closed is True

    # P2-HAR-07: nvml_mon.close() MUST run even if poll_once() fails right after start().
    poll_fail_closed = False

    class _PollFailNvml:
        def __init__(self, _sel=0) -> None:
            self.last_free_vram_mb = None

        def start(self) -> None:
            pass

        def poll_once(self):
            raise SystemExit(128 + signal.SIGTERM)

        def close(self) -> None:
            nonlocal poll_fail_closed
            poll_fail_closed = True

    with monkeypatch.context() as mp:
        mp.setattr(rgs, "NvmlMonitor", _PollFailNvml)
        got_poll_exc: object = None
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
                str(tmp_path / "poll_fail_timings.json"),
                [],
                [],
                [],
                use_mps=False,
            )
        except SystemExit as exc:
            got_poll_exc = exc.code
    assert got_poll_exc == 128 + signal.SIGTERM and poll_fail_closed is True

    # P2-HAR-07: run_test_fast post-rc=0 orphan grace MUST NOT swallow SIGTERM.
    ready_file = tmp_path / "orphan_ready"
    orphan_code = (
        "import pathlib, subprocess, sys, time; "
        f"rf = {str(ready_file)!r}; "
        "subprocess.Popen([sys.executable, '-c', "
        "f'import pathlib, signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        'pathlib.Path({rf!r}).write_text("1"); time.sleep(30)\']); '
        "t0 = time.monotonic()\n"
        "while not pathlib.Path(rf).exists() and time.monotonic() - t0 < 5.0: time.sleep(0.01)\n"
        "sys.exit(0)"
    )
    orphan_pgid: list[int] = []
    real_tf_term = run_test_fast._terminate_proc_group

    def _sigterm_during_orphan_grace(p, *, use_mps: bool, grace_s: float = 1.5) -> None:
        orphan_pgid.append(p.pid)
        sig_timer = threading.Timer(0.05, os.kill, args=(os.getpid(), signal.SIGTERM))
        sig_timer.start()
        try:
            real_tf_term(p, use_mps=use_mps, grace_s=max(grace_s, 0.5))
        finally:
            sig_timer.cancel()

    with monkeypatch.context() as mp:
        mp.setattr(run_test_fast, "_terminate_proc_group", _sigterm_during_orphan_grace)
        orphan_exit: object = None
        try:
            run_test_fast._run_ctest_in_group([sys.executable, "-c", orphan_code], cwd=str(ROOT))
        except SystemExit as exc:
            orphan_exit = exc.code
    assert orphan_exit == 128 + signal.SIGTERM
    assert orphan_pgid and run_test_fast._pgid_has_live_procs(orphan_pgid[0]) is False

    # P2-HAR-07 (_mps._ephemeral_mps_session): 2nd SIGTERM during _stop_mps MUST NOT abort
    # _terminate_mps_daemons or env restoration.
    eph_term_called = False

    def _eph_run_q(cmd, *, env=None, inp=None, timeout=5.0):
        _ = cmd, env, timeout
        if inp == b"quit\n":
            t = threading.Thread(
                target=lambda: (time.sleep(0.02), os.kill(os.getpid(), signal.SIGTERM)),
                daemon=True,
            )
            t.start()
            time.sleep(0.10)
            t.join(timeout=1.0)
        return 0

    def _eph_term_daemons(_pipe: str, *, grace_s: float = 0.5) -> None:
        nonlocal eph_term_called
        _ = grace_s
        eph_term_called = True

    with monkeypatch.context() as mp:
        mp.setenv("TMPDIR", str(tmp_path))
        mp.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        mp.delenv(_mps._PIPE_K, raising=False)
        mp.setattr(_mps, "_binary_supports_mps_v3", lambda _c: False)
        mp.setattr(_mps, "_run_q", _eph_run_q)
        mp.setattr(_mps, "_terminate_mps_daemons", _eph_term_daemons)
        eph_exit: object = None
        try:
            with _mps._ephemeral_mps_session("/fake/ctrl"):
                assert _mps._PIPE_K in os.environ
                os.kill(os.getpid(), signal.SIGTERM)
        except SystemExit as exc:
            eph_exit = exc.code
        assert eph_exit == 128 + signal.SIGTERM
        assert eph_term_called is True
        assert _mps._PIPE_K not in os.environ
