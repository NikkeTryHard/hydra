"""CUDA MPS session lifecycle, daemon startup/stop, and idle reaper entry points."""

from __future__ import annotations

import atexit
import fcntl
import itertools
import os
import shutil
import signal
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from subprocess import DEVNULL, Popen
from tempfile import TemporaryDirectory

try:
    import _mps as _pkg
    from _mps.client import (
        _CTRL_PIPE_K,
        _LOG_K,
        _MEM_LIMIT_K,
        _MPS_DIR_PREFIX,
        _MPS_UNIT,
        _ORIG_CVD_K,
        _OWNER_FILE,
        _PIPE_K,
        _PROTO_K,
        _SERVER_NAME,
        _TARGET_DEVICES_K,
        DEFAULT_MPS_IDLE_TTL_S,
    )
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import _mps as _pkg
    from _mps.client import (
        _CTRL_PIPE_K,
        _LOG_K,
        _MEM_LIMIT_K,
        _MPS_DIR_PREFIX,
        _MPS_UNIT,
        _ORIG_CVD_K,
        _OWNER_FILE,
        _PIPE_K,
        _PROTO_K,
        _SERVER_NAME,
        _TARGET_DEVICES_K,
        DEFAULT_MPS_IDLE_TTL_S,
    )

_LEASE_SEQ = itertools.count(1)


def _mps_is_healthy(ctrl: str, ctrl_pipe: str, client_pipe: str, proto: int) -> bool:
    daemons, _ = _pkg._find_pids_with_mps_pipe(ctrl_pipe)
    if not daemons or not os.path.isdir(ctrl_pipe):
        return False
    env = _pkg._mps_ctrl_env(ctrl_pipe, proto)
    if proto == 3:
        if (
            not _pkg._binary_supports_mps_v3(ctrl)
            or not client_pipe
            or not os.path.isdir(client_pipe)
        ):
            return False
        rc, out = _pkg._run_out([ctrl, "-p", "3", "server", "get", _SERVER_NAME, "status"], env=env)
        val = out.strip().splitlines()[-1].split(":")[-1].strip().upper() if out.strip() else ""
        return rc == 0 and val in {"READY", "BUSY", "ACTIVE", "PENDING", "INITIALIZING"}
    cmd2 = _pkg._mps_ctrl_cmd(ctrl, 2)
    rc, out = _pkg._run_out(cmd2, env=env, inp=b"get_server_list\n")
    if rc != 0:
        return False
    for ln in out.splitlines():
        if ln.strip().isdigit():
            _, st = _pkg._run_out(cmd2, env=env, inp=f"get_server_status {ln.strip()}\n".encode())
            if "FAULT" in st.upper():
                return False
    return True


def _stop_persistent_mps_locked(root: str, ctrl: str | None, *, default_unit: str = "") -> None:
    st = _pkg._read_state(root)
    ctrl_pipe = str(st.get("ctrl_pipe_dir") or os.path.join(root, "pipe"))
    proto, unit = _pkg._infer_proto_and_unit(root, st, ctrl_pipe, default_unit=default_unit)
    if ctrl and os.path.isdir(ctrl_pipe):
        if proto == 3 and _pkg._binary_supports_mps_v3(ctrl):
            _pkg._run_q([ctrl, "-p", "3", "-q"], env=_pkg._mps_ctrl_env(ctrl_pipe, 3))
        else:
            _pkg._run_q(
                _pkg._mps_ctrl_cmd(ctrl, 2), env=_pkg._mps_ctrl_env(ctrl_pipe, 2), inp=b"quit\n"
            )
    if unit and (sctl := shutil.which("systemctl")):
        _pkg._run_q([sctl, "--user", "stop", unit])
        _pkg._run_q([sctl, "--user", "reset-failed", unit])
    _pkg._terminate_mps_daemons(ctrl_pipe, grace_s=0.4)
    if os.path.isdir(ctrl_pipe):
        with suppress(OSError), os.scandir(ctrl_pipe) as ents:
            for e in ents:
                with suppress(OSError):
                    if e.is_dir(follow_symlinks=False):
                        shutil.rmtree(e.path, ignore_errors=True)
                    else:
                        os.unlink(e.path)
    with suppress(OSError):
        os.unlink(os.path.join(root, "state.json"))


def _start_persistent_mps_locked(
    root: str,
    ctrl: str,
    *,
    scope_tag: str = "",
    norm_cvd: str = "",
    resolved_uuids: list[str] | None = None,
    daemon_cvd: str = "",
    mps_unit: str = _MPS_UNIT,
) -> dict[str, object] | None:
    ctrl_pipe, log_dir = os.path.join(root, "pipe"), os.path.join(root, "log")
    uuids = list(resolved_uuids) if resolved_uuids else []
    for d in (root, ctrl_pipe, log_dir, os.path.join(root, "leases")):
        os.makedirs(d, mode=0o700, exist_ok=True)
        with suppress(OSError):
            os.chmod(d, 0o700)

    if _pkg._supports_mps_v3(ctrl):
        ok, unit = _pkg._launch_mps_daemon(
            ctrl,
            ctrl_pipe,
            log_dir,
            3,
            use_systemd=True,
            daemon_cvd=daemon_cvd,
            unit_name=mps_unit,
        )
        if ok:
            env3 = _pkg._mps_ctrl_env(ctrl_pipe, 3)
            deadline = time.monotonic() + 2.0
            ready = False
            while time.monotonic() < deadline:
                if _pkg._run_q([ctrl, "-p", "3", "server", "list"], env=env3, timeout=2.0) == 0:
                    ready = True
                    break
                time.sleep(0.03)
            if ready:
                ccmd = [ctrl, "-p", "3", "server", "create", _SERVER_NAME, f"--uid={os.getuid()}"]
                if uuids:
                    ccmd.append(f"--allowed-devices={','.join(uuids)}")
                if _pkg._run_q(ccmd, env=env3) == 0:
                    _, pout = _pkg._run_out(
                        [ctrl, "-p", "3", "server", "get", _SERVER_NAME, "pipe-directory"], env=env3
                    )
                    raw_p = pout.strip().splitlines()[-1].strip() if pout.strip() else ""
                    if raw_p and not os.path.isdir(raw_p) and ":" in raw_p:
                        raw_p = raw_p.split(":", 1)[1].strip()
                    cli_pipe = (
                        raw_p
                        if (raw_p and os.path.isdir(raw_p))
                        else os.path.join(ctrl_pipe, _SERVER_NAME)
                    )
                    if os.path.isdir(cli_pipe):
                        st: dict[str, object] = {
                            "protocol": 3,
                            "ctrl_pipe_dir": ctrl_pipe,
                            "client_pipe_dir": cli_pipe,
                            "log_dir": log_dir,
                            "server_name": _SERVER_NAME,
                            "unit": unit,
                            "gpu_scope": scope_tag,
                            "cuda_visible_devices": norm_cvd,
                            "allowed_devices": uuids,
                            "started_at": time.time(),
                        }
                        _pkg._write_state(root, st)
                        return st
        _pkg._stop_persistent_mps_locked(root, ctrl, default_unit=mps_unit)

    ok2, unit2 = _pkg._launch_mps_daemon(
        ctrl,
        ctrl_pipe,
        log_dir,
        2,
        use_systemd=True,
        daemon_cvd=daemon_cvd,
        unit_name=mps_unit,
    )
    if not ok2:
        return None
    deadline = time.monotonic() + 1.5
    while time.monotonic() < deadline:
        if os.listdir(ctrl_pipe) and _pkg._mps_is_healthy(ctrl, ctrl_pipe, ctrl_pipe, 2):
            st2: dict[str, object] = {
                "protocol": 2,
                "ctrl_pipe_dir": ctrl_pipe,
                "client_pipe_dir": ctrl_pipe,
                "log_dir": log_dir,
                "server_name": "",
                "unit": unit2,
                "gpu_scope": scope_tag,
                "cuda_visible_devices": norm_cvd,
                "allowed_devices": uuids,
                "started_at": time.time(),
            }
            _pkg._write_state(root, st2)
            return st2
        time.sleep(0.02)
    _pkg._stop_persistent_mps_locked(root, ctrl, default_unit=mps_unit)
    return None


def _spawn_idle_reaper(root: str, ttl_s: float) -> None:
    if ttl_s <= 0.0:
        return
    _, reaper_unit = _pkg._default_units_for_root(root)
    cmd = [sys.executable, os.path.abspath(__file__), "--reaper", root, f"{ttl_s:.1f}"]
    if srun := _pkg._systemd_user_available():
        if sctl := shutil.which("systemctl"):
            if _pkg._run_q([sctl, "--user", "is-active", "--quiet", reaper_unit], timeout=2.0) == 0:
                return
            _pkg._run_q([sctl, "--user", "reset-failed", reaper_unit], timeout=2.0)
        eflags = ["-E", f"PATH={os.environ['PATH']}"] if "PATH" in os.environ else []
        scmd = [
            srun,
            "--user",
            "--quiet",
            "--collect",
            f"--unit={reaper_unit}",
            "--slice=app.slice",
            "--service-type=simple",
            *eflags,
            "--",
            *cmd,
        ]
        if _pkg._run_q(scmd, timeout=3.0) == 0:
            return
    with suppress(OSError):
        Popen(
            cmd,
            stdin=DEVNULL,
            stdout=DEVNULL,
            stderr=DEVNULL,
            start_new_session=True,
            close_fds=True,
        )


def _run_idle_reaper(root: str, ttl_s: float) -> int:
    os.makedirs(root, mode=0o700, exist_ok=True)
    with open(os.path.join(root, "reaper.lock"), "a+", encoding="utf-8") as rlock:
        try:
            fcntl.flock(rlock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return 0
        ctrl = shutil.which("nvidia-cuda-mps-control")
        poll_s = min(30.0, max(5.0, ttl_s / 6.0))
        idle_since: float | None = None
        try:
            while True:
                time.sleep(poll_s)
                st = _pkg._read_state(root)
                ctrl_pipe = str(st.get("ctrl_pipe_dir") or os.path.join(root, "pipe"))
                proto, _ = _pkg._infer_proto_and_unit(root, st, ctrl_pipe)
                if not _pkg._find_pids_with_mps_pipe(ctrl_pipe)[0]:
                    return 0
                leases = _pkg._prune_and_count_leases(os.path.join(root, "leases"))
                clients = (
                    _pkg._list_active_mps_clients(ctrl, ctrl_pipe, proto)[0]
                    if (ctrl and os.path.isdir(ctrl_pipe))
                    else set()
                )
                if leases > 0 or clients:
                    idle_since = None
                    continue
                now = time.monotonic()
                idle_since = now if idle_since is None else idle_since
                if now - idle_since >= ttl_s:
                    with open(os.path.join(root, "control.lock"), "a+", encoding="utf-8") as clk:
                        fcntl.flock(clk.fileno(), fcntl.LOCK_EX)
                        try:
                            st2 = _pkg._read_state(root)
                            cp2 = str(st2.get("ctrl_pipe_dir") or os.path.join(root, "pipe"))
                            p2, _ = _pkg._infer_proto_and_unit(root, st2, cp2)
                            c2 = (
                                _pkg._list_active_mps_clients(ctrl, cp2, p2)[0]
                                if (ctrl and os.path.isdir(cp2))
                                else set()
                            )
                            if (
                                _pkg._prune_and_count_leases(os.path.join(root, "leases")) == 0
                                and not c2
                            ):
                                _pkg._stop_persistent_mps_locked(root, ctrl)
                                return 0
                        finally:
                            fcntl.flock(clk.fileno(), fcntl.LOCK_UN)
                    idle_since = None
        finally:
            with suppress(OSError):
                fcntl.flock(rlock.fileno(), fcntl.LOCK_UN)


@contextmanager
def _ephemeral_mps_session(ctrl: str, pinned_mem_limit_mb: float | None = None) -> Iterator[None]:
    ev = os.environ
    base = ev.get("TMPDIR") or os.path.expanduser("~/tmp")
    os.makedirs(base, exist_ok=True)
    _, norm_cvd, _, daemon_cvd = _pkg._resolve_target_gpus(ev)
    if ev.get("CUDA_VISIBLE_DEVICES") is not None and not norm_cvd:
        yield
        return
    with TemporaryDirectory(prefix=_MPS_DIR_PREFIX, dir=base, ignore_cleanup_errors=True) as root:
        with suppress(OSError):
            os.chmod(root, 0o700)
            st = _pkg._read_proc_starttime(os.getpid()) or ""
            _pkg._write_text_atomic(os.path.join(root, _OWNER_FILE), f"{os.getpid()} {st}\n")
        mps = {_PIPE_K: f"{root}/pipe", _LOG_K: f"{root}/log"}
        for d in mps.values():
            os.makedirs(d, mode=0o700, exist_ok=True)
        saved_keys = (
            _PIPE_K,
            _LOG_K,
            _CTRL_PIPE_K,
            _PROTO_K,
            _MEM_LIMIT_K,
            "CUDA_VISIBLE_DEVICES",
            _ORIG_CVD_K,
            _TARGET_DEVICES_K,
        )
        prev = {k: ev.get(k) for k in saved_keys}
        daemon_env = {**_pkg._mps_ctrl_env(mps[_PIPE_K], 2), _LOG_K: mps[_LOG_K]}
        if daemon_cvd:
            daemon_env["CUDA_VISIBLE_DEVICES"] = daemon_cvd
        cmd2 = _pkg._mps_ctrl_cmd(ctrl, 2)
        ok = _pkg._run_q([*cmd2, "-d"], env=daemon_env) == 0
        if ok:
            end = time.monotonic() + 0.5
            while not os.listdir(mps[_PIPE_K]) and time.monotonic() < end:
                time.sleep(0.01)
            ev.update(mps)
            ev[_CTRL_PIPE_K] = mps[_PIPE_K]
            # Ephemeral daemons run v2; never let a pre-exported v3 protocol break clients.
            ev.pop(_PROTO_K, None)
            if norm_cvd:
                if prev["CUDA_VISIBLE_DEVICES"] is not None:
                    ev[_ORIG_CVD_K] = prev["CUDA_VISIBLE_DEVICES"]
                ev[_TARGET_DEVICES_K] = daemon_cvd
                ev.pop("CUDA_VISIBLE_DEVICES", None)
            _pkg.apply_mps_mem_limit(ev, pinned_mem_limit_mb)
        stopped = False

        def _stop_mps() -> None:
            nonlocal stopped
            if stopped:
                return
            stopped = True
            with _pkg.defer_termination_signals():
                if ok:
                    _pkg._run_q(cmd2, env=_pkg._mps_ctrl_env(mps[_PIPE_K], 2), inp=b"quit\n")
                _pkg._terminate_mps_daemons(mps[_PIPE_K], grace_s=0.5)

        atexit.register(_stop_mps)
        prev_sig = signal.getsignal(signal.SIGTERM)
        with suppress(ValueError, OSError):
            signal.signal(signal.SIGTERM, lambda s, _f: (_ for _ in ()).throw(SystemExit(128 + s)))
        try:
            yield
        finally:
            try:
                with _pkg.defer_termination_signals():
                    atexit.unregister(_stop_mps)
                    try:
                        _stop_mps()
                    finally:
                        for k, old_v in prev.items():
                            ev.pop(k, None) if old_v is None else ev.__setitem__(k, old_v)
            finally:
                with suppress(ValueError, OSError):
                    signal.signal(signal.SIGTERM, prev_sig)


@contextmanager
def mps_session(
    *, pinned_mem_limit_mb: float | None = None, ephemeral: bool | None = None
) -> Iterator[None]:
    """Attach caller env to persistent private Hydra3 MPS v3/v2 (or ephemeral if requested)."""
    ev = os.environ
    ctrl = shutil.which("nvidia-cuda-mps-control")
    _pkg.apply_fast_cuda_env(ev)
    if not ctrl or ev.get("HYDRA3_NO_MPS") == "1" or ev.get(_PIPE_K):
        yield
        return
    scope_tag, norm_cvd, resolved_uuids, daemon_cvd = _pkg._resolve_target_gpus(ev)
    if ev.get("CUDA_VISIBLE_DEVICES") is not None and not norm_cvd:
        yield
        return
    _pkg.reap_leaked_mps_servers()
    use_eph = (
        ephemeral
        if ephemeral is not None
        else (ev.get("HYDRA3_MPS_EPHEMERAL") == "1" or ev.get("HYDRA3_MPS_PERSIST") == "0")
    )
    if use_eph:
        with _pkg._ephemeral_mps_session(ctrl, pinned_mem_limit_mb=pinned_mem_limit_mb):
            yield
        return

    root = _pkg.get_persistent_mps_root(scope_tag)
    mps_unit, _ = _pkg._default_units_for_root(root)
    leases_dir = os.path.join(root, "leases")
    os.makedirs(leases_dir, mode=0o700, exist_ok=True)
    with suppress(OSError):
        os.chmod(root, 0o700)
        os.chmod(leases_dir, 0o700)
    try:
        ttl_s = float(ev.get("HYDRA3_MPS_IDLE_TTL_S", str(DEFAULT_MPS_IDLE_TTL_S)))
    except ValueError:
        ttl_s = DEFAULT_MPS_IDLE_TTL_S

    state: dict[str, object] | None = None
    lease_path = ""
    with open(os.path.join(root, "control.lock"), "a+", encoding="utf-8") as lock_f:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        try:
            other_leases = _pkg._prune_and_count_leases(leases_dir)
            st = _pkg._read_state(root)
            cp = str(st.get("ctrl_pipe_dir") or os.path.join(root, "pipe"))
            cli_p = str(st.get("client_pipe_dir") or cp)
            proto, _ = _pkg._infer_proto_and_unit(root, st, cp, default_unit=mps_unit)
            if (
                st
                and _pkg._proto_matches_requested(proto, ctrl)
                and _pkg._state_matches_scope(st, scope_tag, norm_cvd, resolved_uuids)
                and _pkg._mps_is_healthy(ctrl, cp, cli_p, proto)
            ):
                state = st
            elif other_leases == 0:
                _pkg._stop_persistent_mps_locked(root, ctrl, default_unit=mps_unit)
                state = _pkg._start_persistent_mps_locked(
                    root,
                    ctrl,
                    scope_tag=scope_tag,
                    norm_cvd=norm_cvd,
                    resolved_uuids=resolved_uuids,
                    daemon_cvd=daemon_cvd,
                    mps_unit=mps_unit,
                )
            else:
                end = time.monotonic() + 3.0
                while time.monotonic() < end:
                    st = _pkg._read_state(root)
                    if st and _pkg._state_matches_scope(st, scope_tag, norm_cvd, resolved_uuids):
                        cp = str(st.get("ctrl_pipe_dir") or os.path.join(root, "pipe"))
                        cli_p = str(st.get("client_pipe_dir") or cp)
                        proto, _ = _pkg._infer_proto_and_unit(root, st, cp, default_unit=mps_unit)
                        if _pkg._proto_matches_requested(proto, ctrl) and _pkg._mps_is_healthy(
                            ctrl, cp, cli_p, proto
                        ):
                            state = st
                            break
                    if _pkg._prune_and_count_leases(leases_dir) == 0:
                        _pkg._stop_persistent_mps_locked(root, ctrl, default_unit=mps_unit)
                        state = _pkg._start_persistent_mps_locked(
                            root,
                            ctrl,
                            scope_tag=scope_tag,
                            norm_cvd=norm_cvd,
                            resolved_uuids=resolved_uuids,
                            daemon_cvd=daemon_cvd,
                            mps_unit=mps_unit,
                        )
                        break
                    time.sleep(0.1)
            if state is not None:
                pid_st = _pkg._read_proc_starttime(os.getpid()) or "0"
                lease_path = os.path.join(
                    leases_dir, f"{os.getpid()}_{pid_st}_{next(_LEASE_SEQ)}.lease"
                )
                _pkg._write_text_atomic(lease_path, f"{os.getpid()} {pid_st}\n")
        finally:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)

    if state is None:
        yield
        return

    _pkg._spawn_idle_reaper(root, ttl_s)
    saved_keys = (
        _PIPE_K,
        _LOG_K,
        _CTRL_PIPE_K,
        _PROTO_K,
        _MEM_LIMIT_K,
        "CUDA_VISIBLE_DEVICES",
        _ORIG_CVD_K,
        _TARGET_DEVICES_K,
    )
    prev = {k: ev.get(k) for k in saved_keys}
    ev[_PIPE_K] = str(state["client_pipe_dir"])
    ev[_LOG_K] = str(state["log_dir"])
    ev[_CTRL_PIPE_K] = str(state["ctrl_pipe_dir"])
    if int(str(state.get("protocol", 2))) == 3:
        ev[_PROTO_K] = "3"
    elif _pkg._binary_supports_mps_v3(ctrl):
        ev[_PROTO_K] = "2"
    else:
        ev.pop(_PROTO_K, None)
    if norm_cvd:
        # Per NVIDIA MPS docs, clear client CUDA_VISIBLE_DEVICES after daemon filtering so
        # non-zero ordinals (e.g. CUDA_VISIBLE_DEVICES=1) are never double-remapped.
        if prev["CUDA_VISIBLE_DEVICES"] is not None:
            ev[_ORIG_CVD_K] = prev["CUDA_VISIBLE_DEVICES"]
        ev[_TARGET_DEVICES_K] = daemon_cvd
        ev.pop("CUDA_VISIBLE_DEVICES", None)
    _pkg.apply_mps_mem_limit(ev, pinned_mem_limit_mb)

    released = False

    def _release_lease() -> None:
        nonlocal released
        if released:
            return
        released = True
        if lease_path:
            with suppress(OSError):
                os.unlink(lease_path)

    atexit.register(_release_lease)
    prev_sig = signal.getsignal(signal.SIGTERM)
    with suppress(ValueError, OSError):
        signal.signal(signal.SIGTERM, lambda s, _f: (_ for _ in ()).throw(SystemExit(128 + s)))
    try:
        yield
    finally:
        try:
            with _pkg.defer_termination_signals():
                atexit.unregister(_release_lease)
                try:
                    _release_lease()
                finally:
                    for k, old_v in prev.items():
                        ev.pop(k, None) if old_v is None else ev.__setitem__(k, old_v)
        finally:
            with suppress(ValueError, OSError):
                signal.signal(signal.SIGTERM, prev_sig)


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "--reaper":
        raise SystemExit(_run_idle_reaper(sys.argv[2], float(sys.argv[3])))
    if len(sys.argv) >= 2 and sys.argv[1] == "--reap-leaked":
        print(f"reaped={_pkg.reap_leaked_mps_servers()}")
        raise SystemExit(0)
