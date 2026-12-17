"""Scoped CUDA MPS session with clean signal teardown and optimal CUDA cache env defaults."""

from __future__ import annotations

import atexit
import os
import shutil
import signal
import time
from contextlib import contextmanager, suppress
from subprocess import DEVNULL, SubprocessError, run
from tempfile import TemporaryDirectory

# 4 GiB CUDA JIT/finalization cache avoids eviction thrashing (default is 1 GiB).
DEFAULT_CUDA_CACHE_MAXSIZE = "4294967296"
_OWNER_FILE = "owner.pid"
_MPS_DIR_PREFIX = "hydra3-mps-"


def apply_fast_cuda_env(env: dict[str, str] | os._Environ[str]) -> None:
    """Set lossless CUDA runtime defaults if not already overridden by the caller."""
    env.setdefault("CUDA_MODULE_LOADING", "LAZY")
    env.setdefault("CUDA_CACHE_MAXSIZE", DEFAULT_CUDA_CACHE_MAXSIZE)


def _read_proc_starttime(pid: int) -> str | None:
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8", errors="replace") as f:
            stat_txt = f.read()
        rparen = stat_txt.rfind(")")
        if rparen < 0:
            return None
        fields = stat_txt[rparen + 2 :].split()
        return fields[19] if len(fields) > 19 else None
    except OSError:
        return None


def _pid_is_alive(pid: int, expected_starttime: str | None = None) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    if expected_starttime:
        cur_st = _read_proc_starttime(pid)
        if cur_st is not None and cur_st != expected_starttime:
            return False
    return True


def _is_mps_daemon_pid(pid: int) -> bool:
    with suppress(OSError), open(f"/proc/{pid}/comm", encoding="utf-8", errors="replace") as f:
        if f.read().strip().startswith("nvidia-cuda-mps"):
            return True
    with suppress(OSError), open(f"/proc/{pid}/cmdline", "rb") as f:
        argv0 = f.read().split(b"\0", 1)[0].decode("utf-8", errors="replace")
        if os.path.basename(argv0).startswith("nvidia-cuda-mps"):
            return True
    return False


def _find_pids_with_mps_pipe(pipe_dir: str) -> tuple[list[int], list[int]]:
    """Return `(daemon_pids, client_pids)` whose /proc/<pid>/environ matches `pipe_dir`."""
    needle = f"CUDA_MPS_PIPE_DIRECTORY={pipe_dir}".encode()
    self_pid = os.getpid()
    daemon_pids: list[int] = []
    client_pids: list[int] = []
    try:
        entries = os.scandir("/proc")
    except OSError:
        return daemon_pids, client_pids
    with entries:
        for entry in entries:
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            if pid == self_pid:
                continue
            try:
                with open(f"/proc/{pid}/environ", "rb") as f:
                    env_bytes = f.read()
            except OSError:
                continue
            if needle not in env_bytes.split(b"\0"):
                continue
            if _is_mps_daemon_pid(pid):
                daemon_pids.append(pid)
            else:
                client_pids.append(pid)
    return daemon_pids, client_pids


def _wait_pids_gone(pipe_dir: str, timeout_s: float) -> list[int]:
    deadline = time.monotonic() + timeout_s
    while True:
        daemons, _ = _find_pids_with_mps_pipe(pipe_dir)
        if not daemons or time.monotonic() >= deadline:
            return daemons
        time.sleep(0.02)


def _terminate_mps_daemons(pipe_dir: str, *, grace_s: float = 0.5) -> None:
    """Kill any MPS control/server PIDs bound to `pipe_dir` before unlinking the pipe dir."""
    daemons = _wait_pids_gone(pipe_dir, grace_s)
    if not daemons:
        return
    for pid in daemons:
        with suppress(ProcessLookupError, PermissionError, OSError):
            os.kill(pid, signal.SIGTERM)
    daemons = _wait_pids_gone(pipe_dir, 0.5)
    if not daemons:
        return
    for pid in daemons:
        with suppress(ProcessLookupError, PermissionError, OSError):
            os.kill(pid, signal.SIGKILL)
    _wait_pids_gone(pipe_dir, 0.3)


def _reap_stale_mps_dirs(base: str) -> None:
    """Safely reap dead stale hydra3-mps-* dirs only when owner is dead and no live clients exist."""
    now = time.time()
    try:
        entries = list(os.scandir(base))
    except OSError:
        return
    for entry in entries:
        if not entry.name.startswith(_MPS_DIR_PREFIX):
            continue
        with suppress(OSError):
            if not entry.is_dir(follow_symlinks=False):
                continue
            owner_path = os.path.join(entry.path, _OWNER_FILE)
            has_owner_file = os.path.isfile(owner_path)
            if has_owner_file:
                with open(owner_path, encoding="utf-8", errors="replace") as f:
                    raw = f.read().strip().split()
                if raw and raw[0].isdigit():
                    owner_pid = int(raw[0])
                    owner_st = raw[1] if len(raw) > 1 else None
                    if _pid_is_alive(owner_pid, owner_st):
                        continue
            pipe_dir = os.path.join(entry.path, "pipe")
            daemons, clients = _find_pids_with_mps_pipe(pipe_dir)
            if clients:
                continue
            age_s = now - entry.stat(follow_symlinks=False).st_mtime
            if not has_owner_file:
                # Legacy dir without owner.pid: never race a brand-new sibling session.
                if daemons and os.path.isdir(pipe_dir) and age_s < 60.0:
                    continue
                if not daemons and age_s < 10.0:
                    continue
            if daemons:
                _terminate_mps_daemons(pipe_dir, grace_s=0.1)
            shutil.rmtree(entry.path, ignore_errors=True)


@contextmanager
def mps_session():
    pipe_k, log_k = "CUDA_MPS_PIPE_DIRECTORY", "CUDA_MPS_LOG_DIRECTORY"
    ctrl, ev, dn = shutil.which("nvidia-cuda-mps-control"), os.environ, DEVNULL
    apply_fast_cuda_env(ev)
    if not ctrl or ev.get("HYDRA3_NO_MPS") == "1" or ev.get(pipe_k):
        yield
        return
    os.makedirs(base := ev.get("TMPDIR") or os.path.expanduser("~/tmp"), exist_ok=True)
    _reap_stale_mps_dirs(base)
    with TemporaryDirectory(prefix=_MPS_DIR_PREFIX, dir=base, ignore_cleanup_errors=True) as root:
        with suppress(OSError):
            st = _read_proc_starttime(os.getpid()) or ""
            with open(os.path.join(root, _OWNER_FILE), "w", encoding="utf-8") as f:
                f.write(f"{os.getpid()} {st}\n")
        mps = {pipe_k: f"{root}/pipe", log_k: f"{root}/log"}
        list(map(os.mkdir, mps.values()))
        ok, old_log = False, ({log_k: ev[log_k]} if log_k in ev else {})
        with suppress(OSError):
            ok = (
                run([ctrl, "-d"], check=False, env={**ev, **mps}, stdout=dn, stderr=dn).returncode
                == 0
            )
        if ok:
            end = time.monotonic() + 0.3
            while not os.listdir(mps[pipe_k]) and time.monotonic() < end:
                time.sleep(0.01)
            ev.update(mps)

        stopped = False

        def _stop_mps() -> None:
            nonlocal stopped
            if stopped:
                return
            stopped = True
            if ok:
                with suppress(OSError, SubprocessError):
                    run(
                        [ctrl],
                        check=False,
                        env={**ev, **mps},
                        input=b"quit\n",
                        stdout=dn,
                        stderr=dn,
                        timeout=5,
                    )
            _terminate_mps_daemons(mps[pipe_k], grace_s=0.5)

        atexit.register(_stop_mps)
        prev_sigterm = signal.getsignal(signal.SIGTERM)

        def _on_sigterm(signum: int, _frame: object) -> None:
            # Unwind caller cleanup (e.g. kill_all_active()) BEFORE finally: runs _stop_mps().
            raise SystemExit(128 + signum)

        with suppress(ValueError, OSError):
            signal.signal(signal.SIGTERM, _on_sigterm)

        try:
            yield
        finally:
            with suppress(ValueError, OSError):
                signal.signal(signal.SIGTERM, prev_sigterm)
            atexit.unregister(_stop_mps)
            _stop_mps()
            if ok:
                list(map(ev.pop, mps, (None, None)))
                ev.update(old_log)
