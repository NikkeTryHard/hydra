"""Persistent zero-leak CUDA MPS v3/v2 session manager and fast CUDA runtime defaults."""

from __future__ import annotations

import atexit
import csv
import fcntl
import io
import itertools
import json
import math
import os
import shutil
import signal
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from subprocess import DEVNULL, PIPE, Popen, SubprocessError, run
from tempfile import TemporaryDirectory

DEFAULT_CUDA_CACHE_MAXSIZE = "4294967296"
DEFAULT_CUBLASLT_HEURISTICS_CACHE_CAPACITY = "1024"
DEFAULT_MPS_IDLE_TTL_S = 900.0

_PIPE_K = "CUDA_MPS_PIPE_DIRECTORY"
_LOG_K = "CUDA_MPS_LOG_DIRECTORY"
_PROTO_K = "CUDA_MPS_PROTOCOL_VERSION"
_CTRL_PIPE_K = "HYDRA3_MPS_CONTROL_PIPE_DIRECTORY"
_MEM_LIMIT_K = "CUDA_MPS_PINNED_DEVICE_MEM_LIMIT"
_OWNER_FILE = "owner.pid"
_MPS_DIR_PREFIX = "hydra3-mps-"
_SERVER_NAME = "hydra3"
_MPS_UNIT = "hydra3-mps.service"
_REAPER_UNIT = "hydra3-mps-reaper.service"
_PROTECTED_PIPES = frozenset({"/tmp/nvidia-mps", "/run/nvidia-mps", "/var/run/nvidia-mps"})
_LEASE_SEQ = itertools.count(1)
_V3_SUPPORT_CACHE: dict[str, bool] = {}


def _run_q(
    cmd: list[str],
    *,
    env: dict[str, str] | None = None,
    inp: bytes | None = None,
    timeout: float = 5.0,
) -> int:
    with suppress(OSError, SubprocessError):
        return run(
            cmd, input=inp, env=env, stdout=DEVNULL, stderr=DEVNULL, timeout=timeout, check=False
        ).returncode
    return -1


def _run_out(
    cmd: list[str],
    *,
    env: dict[str, str] | None = None,
    inp: bytes | None = None,
    timeout: float = 3.0,
) -> tuple[int, str]:
    with suppress(OSError, SubprocessError):
        p = run(cmd, input=inp, env=env, stdout=PIPE, stderr=DEVNULL, timeout=timeout, check=False)
        return p.returncode, p.stdout.decode("utf-8", errors="replace")
    return -1, ""


def apply_fast_cuda_env(env: dict[str, str] | os._Environ[str]) -> None:
    """Set lossless CUDA 13.5 runtime defaults if not already overridden by the caller."""
    env.setdefault("CUDA_MODULE_LOADING", "LAZY")
    env.setdefault("CUDA_CACHE_MAXSIZE", DEFAULT_CUDA_CACHE_MAXSIZE)
    env.setdefault("CUDA_NSIGHT_PERF_FORCE_DISABLE_CUDA_TRACING", "1")
    env.setdefault("CUBLASLT_HEURISTICS_CACHE_CAPACITY", DEFAULT_CUBLASLT_HEURISTICS_CACHE_CAPACITY)


def format_mps_mem_limit(limit_mb: float, device: int | str = 0) -> str:
    """Format per-client `CUDA_MPS_PINNED_DEVICE_MEM_LIMIT` string (e.g. `0=6144M`)."""
    val = float(limit_mb)
    if not (math.isfinite(val) and val > 0.0):
        raise ValueError(f"limit_mb must be finite and > 0, got {limit_mb!r}")
    return f"{device}={max(64, int(val))}M"


def apply_mps_mem_limit(
    env: dict[str, str] | os._Environ[str], limit_mb: float | None, device: int | str = 0
) -> None:
    """Apply optional per-client `CUDA_MPS_PINNED_DEVICE_MEM_LIMIT` cap to `env`."""
    if limit_mb is not None and float(limit_mb) > 0.0:
        env[_MEM_LIMIT_K] = format_mps_mem_limit(limit_mb, device)


def _is_protected_mps_pipe(pipe_dir: str) -> bool:
    if not pipe_dir or not pipe_dir.strip():
        return True
    norm, real = os.path.normpath(pipe_dir), os.path.realpath(pipe_dir)
    prot = {os.path.normpath(p) for p in _PROTECTED_PIPES} | {
        os.path.realpath(p) for p in _PROTECTED_PIPES
    }
    return norm in prot or real in prot


def get_persistent_mps_root() -> str:
    """Return private persistent MPS dir (`$XDG_RUNTIME_DIR/hydra3-mps` or `~/tmp/hydra3-mps`)."""
    xdg = os.environ.get("XDG_RUNTIME_DIR", "").strip()
    if xdg and os.path.isdir(xdg) and os.access(xdg, os.W_OK | os.X_OK):
        cand = os.path.join(xdg, "hydra3-mps")
    else:
        cand = os.path.join(os.path.expanduser("~/tmp"), "hydra3-mps")
    if _is_protected_mps_pipe(cand):
        return os.path.join(os.path.expanduser("~/tmp"), f"hydra3-mps-uid{os.getuid()}")
    return cand


def _is_hydra3_legacy_mps_pipe(pipe_dir: str) -> bool:
    return any(part.startswith(_MPS_DIR_PREFIX) for part in Path(os.path.normpath(pipe_dir)).parts)


def _read_proc_stat_fields(pid: int) -> list[str]:
    with suppress(OSError):
        raw = Path(f"/proc/{pid}/stat").read_text("utf-8", "replace")
        if (rp := raw.rfind(")")) >= 0:
            return raw[rp + 2 :].split()
    return []


def _read_proc_starttime(pid: int) -> str | None:
    f = _read_proc_stat_fields(pid)
    return f[19] if len(f) > 19 else None


def _read_proc_pgid(pid: int) -> int | None:
    f = _read_proc_stat_fields(pid)
    if len(f) > 2:
        with suppress(ValueError):
            return int(f[2])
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
    with suppress(OSError):
        if Path(f"/proc/{pid}/comm").read_text("utf-8", "replace").startswith("nvidia-cuda-mps"):
            return True
    with suppress(OSError):
        a0 = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0", 1)[0]
        return os.path.basename(a0.decode("utf-8", "replace")).startswith("nvidia-cuda-mps")
    return False


def _read_proc_env_var(pid: int, key: str) -> str | None:
    prefix = f"{key}=".encode()
    with suppress(OSError):
        for entry in Path(f"/proc/{pid}/environ").read_bytes().split(b"\0"):
            if entry.startswith(prefix):
                return entry[len(prefix) :].decode("utf-8", errors="replace")
    return None


def _find_pids_with_mps_pipe(pipe_dir: str) -> tuple[list[int], list[int]]:
    """Return `(daemon_pids, client_pids)` owned by `$UID` bound to `pipe_dir`."""
    ntgt, rtgt = os.path.normpath(pipe_dir), os.path.realpath(pipe_dir)
    self_pid, my_uid = os.getpid(), os.getuid()
    daemons: list[int] = []
    clients: list[int] = []
    with suppress(OSError), os.scandir("/proc") as entries:
        for ent in entries:
            if not ent.name.isdigit() or (pid := int(ent.name)) == self_pid:
                continue
            try:
                if ent.stat(follow_symlinks=False).st_uid != my_uid:
                    continue
            except OSError:
                continue
            val = _read_proc_env_var(pid, _PIPE_K)
            if not val:
                continue
            nv, rv = os.path.normpath(val), os.path.realpath(val)
            if (
                nv in (ntgt, rtgt)
                or rv == rtgt
                or nv.startswith(ntgt + os.sep)
                or rv.startswith(rtgt + os.sep)
            ):
                (daemons if _is_mps_daemon_pid(pid) else clients).append(pid)
    return daemons, clients


def _wait_pids_gone(pipe_dir: str, timeout_s: float) -> list[int]:
    deadline = time.monotonic() + timeout_s
    while True:
        daemons, _ = _find_pids_with_mps_pipe(pipe_dir)
        if not daemons or time.monotonic() >= deadline:
            return daemons
        time.sleep(0.02)


def _terminate_mps_daemons(pipe_dir: str, *, grace_s: float = 0.5) -> None:
    """Terminate MPS control/server PIDs bound to `pipe_dir` cleanly (SIGTERM -> SIGKILL)."""
    daemons = _wait_pids_gone(pipe_dir, grace_s)
    for sig, wait_s in ((signal.SIGTERM, 0.5), (signal.SIGKILL, 0.3)):
        if not daemons:
            return
        for pid in daemons:
            with suppress(ProcessLookupError, PermissionError, OSError):
                os.kill(pid, sig)
        daemons = _wait_pids_gone(pipe_dir, wait_s)


def _reap_stale_mps_dirs(base: str, *, dry_run: bool = False) -> list[int]:
    """Reap dead legacy `hydra3-mps-*` dirs when owner is dead and 0 live clients exist."""
    now, reaped = time.time(), []
    try:
        entries = list(os.scandir(base))
    except OSError:
        return reaped
    for ent in entries:
        if not ent.name.startswith(_MPS_DIR_PREFIX):
            continue
        with suppress(OSError):
            if not ent.is_dir(follow_symlinks=False):
                continue
            owner_p = os.path.join(ent.path, _OWNER_FILE)
            has_owner = os.path.isfile(owner_p)
            if has_owner:
                toks = Path(owner_p).read_text("utf-8", "replace").split()
                if (
                    toks
                    and toks[0].isdigit()
                    and _pid_is_alive(int(toks[0]), toks[1] if len(toks) > 1 else None)
                ):
                    continue
            pipe_dir = os.path.join(ent.path, "pipe")
            daemons, clients = _find_pids_with_mps_pipe(pipe_dir)
            if clients:
                continue
            age = now - ent.stat(follow_symlinks=False).st_mtime
            if not has_owner and (
                (daemons and os.path.isdir(pipe_dir) and age < 60.0) or (not daemons and age < 10.0)
            ):
                continue
            if daemons:
                reaped.extend(daemons)
                if not dry_run:
                    _terminate_mps_daemons(pipe_dir, grace_s=0.1)
            if not dry_run:
                shutil.rmtree(ent.path, ignore_errors=True)
    return reaped


def reap_leaked_mps_servers(
    *, dry_run: bool = False, extra_scan_dirs: tuple[str, ...] = ()
) -> list[int]:
    """Reap leaked `$UID`-owned legacy `hydra3-mps-*` / deleted-dir MPS daemons safely.

    Never touches `/tmp/nvidia-mps`, `/run/nvidia-mps`, unset pipe dirs, active persistent
    `$XDG_RUNTIME_DIR/hydra3-mps`, or `hydra3-riichi-dev.service`.
    """
    my_uid, self_pid, now = os.getuid(), os.getpid(), time.time()
    persist_pipe = os.path.realpath(os.path.join(get_persistent_mps_root(), "pipe"))
    pipe_daemons: dict[str, list[int]] = {}
    client_pipes: set[str] = set()
    with suppress(OSError), os.scandir("/proc") as entries:
        for ent in entries:
            if not ent.name.isdigit() or (pid := int(ent.name)) == self_pid:
                continue
            try:
                if ent.stat(follow_symlinks=False).st_uid != my_uid:
                    continue
            except OSError:
                continue
            if not (val := _read_proc_env_var(pid, _PIPE_K)):
                continue
            if _is_mps_daemon_pid(pid):
                pipe_daemons.setdefault(val, []).append(pid)
            else:
                client_pipes.update((os.path.normpath(val), os.path.realpath(val)))

    ctrl = shutil.which("nvidia-cuda-mps-control")
    reaped: set[int] = set()
    for raw_pipe, dpids in pipe_daemons.items():
        if _is_protected_mps_pipe(raw_pipe):
            continue
        norm_p, real_p = os.path.normpath(raw_pipe), os.path.realpath(raw_pipe)
        if real_p == persist_pipe or real_p.startswith(persist_pipe + os.sep):
            continue
        is_legacy, dir_gone = _is_hydra3_legacy_mps_pipe(raw_pipe), not os.path.isdir(raw_pipe)
        if (not is_legacy and not dir_gone) or norm_p in client_pipes or real_p in client_pipes:
            continue
        parent = os.path.dirname(norm_p)
        if is_legacy and os.path.isdir(parent):
            owner_p = os.path.join(parent, _OWNER_FILE)
            if os.path.isfile(owner_p):
                with suppress(OSError):
                    toks = Path(owner_p).read_text("utf-8", "replace").split()
                    if (
                        toks
                        and toks[0].isdigit()
                        and _pid_is_alive(int(toks[0]), toks[1] if len(toks) > 1 else None)
                    ):
                        continue
            elif os.path.isdir(raw_pipe):
                with suppress(OSError):
                    if now - os.stat(parent).st_mtime < 60.0:
                        continue
        elif (
            dir_gone
            and not is_legacy
            and any(
                (now - os.stat(f"/proc/{p}").st_mtime) < 60.0
                for p in dpids
                if os.path.exists(f"/proc/{p}")
            )
        ):
            continue
        reaped.update(dpids)
        if dry_run:
            continue
        if os.path.isdir(raw_pipe) and ctrl:
            _run_q([ctrl], env={**os.environ, _PIPE_K: raw_pipe}, inp=b"quit\n", timeout=2.0)
        for sig, wait_s in ((signal.SIGTERM, 0.3), (signal.SIGKILL, 0.0)):
            for dpid in dpids:
                if _pid_is_alive(dpid):
                    with suppress(ProcessLookupError, PermissionError, OSError):
                        os.kill(dpid, sig)
            end = time.monotonic() + wait_s
            while wait_s > 0 and any(_pid_is_alive(p) for p in dpids) and time.monotonic() < end:
                time.sleep(0.02)
        if is_legacy and os.path.basename(parent).startswith(_MPS_DIR_PREFIX):
            shutil.rmtree(parent, ignore_errors=True)

    scan_dirs = {
        os.path.expanduser("~/tmp"),
        *(
            d
            for d in (os.environ.get("TMPDIR"), os.environ.get("XDG_RUNTIME_DIR"), *extra_scan_dirs)
            if d
        ),
    }
    for sdir in sorted(scan_dirs):
        if os.path.isdir(sdir):
            reaped.update(_reap_stale_mps_dirs(sdir, dry_run=dry_run))
    return sorted(reaped)


def _supports_mps_v3(ctrl: str) -> bool:
    if os.environ.get("HYDRA3_MPS_PROTOCOL", "").strip() == "2":
        return False
    if ctrl not in _V3_SUPPORT_CACHE:
        _, out = _run_out([ctrl, "--help"], timeout=5.0)
        _V3_SUPPORT_CACHE[ctrl] = "--protocol" in out
    return _V3_SUPPORT_CACHE[ctrl]


def _read_state(root: str) -> dict[str, object]:
    with suppress(OSError, json.JSONDecodeError):
        data = json.loads(Path(root, "state.json").read_text("utf-8"))
        if isinstance(data, dict):
            return data
    return {}


def _write_state(root: str, state: dict[str, object]) -> None:
    fd, tmp = tempfile.mkstemp(dir=root, prefix=".state_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(state, f, separators=(",", ":"))
        os.replace(tmp, os.path.join(root, "state.json"))
    except BaseException:
        with suppress(OSError):
            os.unlink(tmp)
        raise


def _resolve_ctrl_pipe_and_proto(pipe_dir: str | None) -> tuple[str, int]:
    cand = pipe_dir or os.environ.get(_CTRL_PIPE_K) or os.environ.get(_PIPE_K) or ""
    if not cand:
        return "", 2
    norm = os.path.normpath(cand)
    for anc in (norm, os.path.dirname(norm), os.path.dirname(os.path.dirname(norm))):
        if st := _read_state(anc):
            cp, cli = str(st.get("ctrl_pipe_dir", "")), str(st.get("client_pipe_dir", ""))
            ncp = os.path.normpath(cp) if cp else ""
            if ncp and (norm in (ncp, os.path.normpath(cli)) or norm.startswith(ncp + os.sep)):
                return cp, int(str(st.get("protocol", 2)))
    return norm, (3 if os.environ.get(_PROTO_K, "").strip() == "3" else 2)


def _collect_tree_and_pgid_pids(root_pid: int) -> set[int]:
    if root_pid <= 0:
        return set()
    my_uid, self_pid = os.getuid(), os.getpid()
    found, stack = set(), [root_pid]
    while stack:
        pid = stack.pop()
        if pid <= 0 or pid in found or not os.path.isdir(tdir := f"/proc/{pid}/task"):
            continue
        found.add(pid)
        with suppress(OSError), os.scandir(tdir) as ents:
            for e in ents:
                with suppress(OSError):
                    toks = Path(e.path, "children").read_text("utf-8").split()
                    stack.extend(int(t) for t in toks if t.isdigit() and int(t) not in found)
    with suppress(OSError), os.scandir("/proc") as ents:
        for ent in ents:
            if not ent.name.isdigit() or (pid := int(ent.name)) in found or pid == self_pid:
                continue
            try:
                if ent.stat(follow_symlinks=False).st_uid != my_uid:
                    continue
            except OSError:
                continue
            if _read_proc_pgid(pid) == root_pid:
                found.add(pid)
    return {p for p in found if p != self_pid and not _is_mps_daemon_pid(p)}


def _parse_v3_client_pids(csv_text: str) -> set[int]:
    pids: set[int] = set()
    rows = list(csv.reader(io.StringIO(csv_text.strip())))
    if not rows:
        return pids
    hdr = [c.strip().lower() for c in rows[0]]
    col = next((i for i, h in enumerate(hdr) if h == "pid" or h.endswith("pid")), -1)
    for row in rows[1 if col >= 0 else 0 :]:
        if 0 <= col < len(row) and row[col].strip().isdigit():
            pids.add(int(row[col].strip()))
        elif col < 0:
            for cell in row:
                if cell.strip().isdigit():
                    pids.add(int(cell.strip()))
                    break
    return pids


def _list_active_mps_clients(ctrl: str, ctrl_pipe: str, proto: int) -> tuple[set[int], list[int]]:
    if proto == 3:
        env3 = {**os.environ, _PIPE_K: ctrl_pipe, _PROTO_K: "3"}
        rc, out = _run_out([ctrl, "-p", "3", "client", "list", "--all", "--format=csv"], env=env3)
        if rc == 0:
            return _parse_v3_client_pids(out), []
    env2 = {**os.environ, _PIPE_K: ctrl_pipe, _PROTO_K: "2"}
    _, srv_out = _run_out([ctrl, "-p", "2"], env=env2, inp=b"get_server_list\n")
    srvs = [int(ln.strip()) for ln in srv_out.splitlines() if ln.strip().isdigit()]
    clients: set[int] = set()
    for spid in srvs:
        _, cli_out = _run_out([ctrl, "-p", "2"], env=env2, inp=f"get_client_list {spid}\n".encode())
        clients.update(int(ln.strip()) for ln in cli_out.splitlines() if ln.strip().isdigit())
    return clients, srvs


def mps_terminate_client_tree(root_pid: int, pipe_dir: str | None = None) -> list[int]:
    """Terminate MPS clients in `pgid == root_pid` before any `SIGKILL` (prevents MPS fault)."""
    target_pids = _collect_tree_and_pgid_pids(root_pid)
    ctrl = shutil.which("nvidia-cuda-mps-control")
    ctrl_pipe, proto = _resolve_ctrl_pipe_and_proto(pipe_dir)
    if not target_pids or not ctrl or not ctrl_pipe or not os.path.isdir(ctrl_pipe):
        return []
    active_clients, srvs = _list_active_mps_clients(ctrl, ctrl_pipe, proto)
    matched = sorted(target_pids & active_clients)
    if not matched:
        return []
    terminated: list[int] = []
    if proto == 3 and not srvs:
        env3 = {**os.environ, _PIPE_K: ctrl_pipe, _PROTO_K: "3"}
        for pid in matched:
            if _run_q([ctrl, "-p", "3", "client", "terminate", str(pid)], env=env3) == 0:
                terminated.append(pid)
    else:
        env2 = {**os.environ, _PIPE_K: ctrl_pipe, _PROTO_K: "2"}
        for spid in srvs:
            for pid in matched:
                if (
                    _run_q(
                        [ctrl, "-p", "2"], env=env2, inp=f"terminate_client {spid} {pid}\n".encode()
                    )
                    == 0
                    and pid not in terminated
                ):
                    terminated.append(pid)
    return terminated


def _prune_and_count_leases(leases_dir: str) -> int:
    live = 0
    if not os.path.isdir(leases_dir):
        return 0
    with suppress(OSError), os.scandir(leases_dir) as ents:
        for ent in ents:
            if not ent.name.endswith(".lease"):
                continue
            alive = False
            with suppress(OSError):
                toks = Path(ent.path).read_text("utf-8", "replace").split()
                if toks and toks[0].isdigit():
                    alive = _pid_is_alive(int(toks[0]), toks[1] if len(toks) > 1 else None)
            if alive:
                live += 1
            else:
                with suppress(OSError):
                    os.unlink(ent.path)
    return live


def _systemd_user_available() -> str | None:
    if os.environ.get("HYDRA3_MPS_NO_SYSTEMD") == "1" or not (srun := shutil.which("systemd-run")):
        return None
    if os.environ.get("XDG_RUNTIME_DIR") or os.path.exists(f"/run/user/{os.getuid()}/bus"):
        return srun
    return None


def _launch_mps_daemon(
    ctrl: str, ctrl_pipe: str, log_dir: str, proto: int, *, use_systemd: bool
) -> tuple[bool, str]:
    base_env: dict[str, str] = {
        _PIPE_K: ctrl_pipe,
        _LOG_K: log_dir,
        _PROTO_K: str(proto),
        "CUDA_MODULE_LOADING": os.environ.get("CUDA_MODULE_LOADING", "LAZY"),
        "CUDA_CACHE_MAXSIZE": os.environ.get("CUDA_CACHE_MAXSIZE", DEFAULT_CUDA_CACHE_MAXSIZE),
        "CUDA_NSIGHT_PERF_FORCE_DISABLE_CUDA_TRACING": "1",
    }
    for k in ("PATH", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES"):
        if k in os.environ:
            base_env[k] = os.environ[k]
    pargs = ["-p", str(proto)] if _supports_mps_v3(ctrl) or proto == 3 else []
    if use_systemd and (srun := _systemd_user_available()):
        if sctl := shutil.which("systemctl"):
            _run_q([sctl, "--user", "stop", _MPS_UNIT])
            _run_q([sctl, "--user", "reset-failed", _MPS_UNIT])
        eflags = [tok for k, v in base_env.items() for tok in ("-E", f"{k}={v}")]
        cmd = [
            srun,
            "--user",
            "--quiet",
            "--collect",
            f"--unit={_MPS_UNIT}",
            "--slice=app.slice",
            "--service-type=simple",
            "-p",
            "KillMode=control-group",
            "-p",
            "OOMScoreAdjust=500",
            *eflags,
            "--",
            ctrl,
            *pargs,
            "-f",
        ]
        if _run_q(cmd) == 0:
            return True, _MPS_UNIT
    with suppress(OSError, SubprocessError):
        p = Popen(
            [ctrl, *pargs, "-d"],
            env={**os.environ, **base_env},
            stdin=DEVNULL,
            stdout=DEVNULL,
            stderr=DEVNULL,
            start_new_session=True,
            close_fds=True,
        )
        return p.wait(timeout=5) == 0, ""
    return False, ""


def _mps_is_healthy(ctrl: str, ctrl_pipe: str, client_pipe: str, proto: int) -> bool:
    daemons, _ = _find_pids_with_mps_pipe(ctrl_pipe)
    if not daemons or not os.path.isdir(ctrl_pipe):
        return False
    env = {**os.environ, _PIPE_K: ctrl_pipe, _PROTO_K: str(proto)}
    if proto == 3:
        if not client_pipe or not os.path.isdir(client_pipe):
            return False
        rc, out = _run_out([ctrl, "-p", "3", "server", "get", _SERVER_NAME, "status"], env=env)
        val = out.strip().splitlines()[-1].split(":")[-1].strip().upper() if out.strip() else ""
        return rc == 0 and val in {"READY", "BUSY", "ACTIVE", "PENDING"}
    rc, out = _run_out([ctrl, "-p", "2"], env=env, inp=b"get_server_list\n")
    if rc != 0:
        return False
    for ln in out.splitlines():
        if ln.strip().isdigit():
            _, st = _run_out(
                [ctrl, "-p", "2"], env=env, inp=f"get_server_status {ln.strip()}\n".encode()
            )
            if "FAULT" in st.upper():
                return False
    return True


def _stop_persistent_mps_locked(root: str, ctrl: str | None) -> None:
    st = _read_state(root)
    ctrl_pipe = str(st.get("ctrl_pipe_dir") or os.path.join(root, "pipe"))
    proto, unit = int(str(st.get("protocol", 2))), str(st.get("unit", ""))
    if ctrl and os.path.isdir(ctrl_pipe):
        env = {**os.environ, _PIPE_K: ctrl_pipe, _PROTO_K: str(proto)}
        if proto == 3:
            _run_q([ctrl, "-p", "3", "-q"], env=env)
        else:
            _run_q([ctrl, "-p", "2"], env=env, inp=b"quit\n")
    if unit and (sctl := shutil.which("systemctl")):
        _run_q([sctl, "--user", "stop", unit])
        _run_q([sctl, "--user", "reset-failed", unit])
    _terminate_mps_daemons(ctrl_pipe, grace_s=0.4)
    if os.path.isdir(ctrl_pipe):
        with suppress(OSError), os.scandir(ctrl_pipe) as ents:
            for e in ents:
                shutil.rmtree(e.path, ignore_errors=True) if e.is_dir(
                    follow_symlinks=False
                ) else os.unlink(e.path)
    with suppress(OSError):
        os.unlink(os.path.join(root, "state.json"))


def _start_persistent_mps_locked(root: str, ctrl: str) -> dict[str, object] | None:
    ctrl_pipe, log_dir = os.path.join(root, "pipe"), os.path.join(root, "log")
    for d in (root, ctrl_pipe, log_dir, os.path.join(root, "leases")):
        os.makedirs(d, mode=0o700, exist_ok=True)
        with suppress(OSError):
            os.chmod(d, 0o700)

    if _supports_mps_v3(ctrl):
        ok, unit = _launch_mps_daemon(ctrl, ctrl_pipe, log_dir, 3, use_systemd=True)
        if ok:
            env3 = {**os.environ, _PIPE_K: ctrl_pipe, _PROTO_K: "3"}
            deadline = time.monotonic() + 2.0
            ready = False
            while time.monotonic() < deadline:
                if _run_q([ctrl, "-p", "3", "server", "list"], env=env3, timeout=2.0) == 0:
                    ready = True
                    break
                time.sleep(0.03)
            if ready:
                ccmd = [ctrl, "-p", "3", "server", "create", _SERVER_NAME, f"--uid={os.getuid()}"]
                if cvd := os.environ.get("CUDA_VISIBLE_DEVICES", "").strip():
                    ccmd.append(f"--allowed-devices={cvd}")
                if _run_q(ccmd, env=env3) == 0:
                    _, pout = _run_out(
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
                            "started_at": time.time(),
                        }
                        _write_state(root, st)
                        return st
        _stop_persistent_mps_locked(root, ctrl)

    ok2, unit2 = _launch_mps_daemon(ctrl, ctrl_pipe, log_dir, 2, use_systemd=True)
    if not ok2:
        return None
    deadline = time.monotonic() + 1.5
    while time.monotonic() < deadline:
        if os.listdir(ctrl_pipe) and _mps_is_healthy(ctrl, ctrl_pipe, ctrl_pipe, 2):
            st2: dict[str, object] = {
                "protocol": 2,
                "ctrl_pipe_dir": ctrl_pipe,
                "client_pipe_dir": ctrl_pipe,
                "log_dir": log_dir,
                "server_name": "",
                "unit": unit2,
                "started_at": time.time(),
            }
            _write_state(root, st2)
            return st2
        time.sleep(0.02)
    _stop_persistent_mps_locked(root, ctrl)
    return None


def _spawn_idle_reaper(root: str, ttl_s: float) -> None:
    if ttl_s <= 0.0:
        return
    cmd = [sys.executable, os.path.abspath(__file__), "--reaper", root, f"{ttl_s:.1f}"]
    if srun := _systemd_user_available():
        if sctl := shutil.which("systemctl"):
            if _run_q([sctl, "--user", "is-active", "--quiet", _REAPER_UNIT], timeout=2.0) == 0:
                return
            _run_q([sctl, "--user", "reset-failed", _REAPER_UNIT], timeout=2.0)
        scmd = [
            srun,
            "--user",
            "--quiet",
            "--collect",
            f"--unit={_REAPER_UNIT}",
            "--slice=app.slice",
            "--service-type=simple",
            "--",
            *cmd,
        ]
        if _run_q(scmd, timeout=3.0) == 0:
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
                st = _read_state(root)
                ctrl_pipe = str(st.get("ctrl_pipe_dir") or os.path.join(root, "pipe"))
                proto = int(str(st.get("protocol", 2)))
                if not _find_pids_with_mps_pipe(ctrl_pipe)[0]:
                    return 0
                leases = _prune_and_count_leases(os.path.join(root, "leases"))
                clients = (
                    _list_active_mps_clients(ctrl, ctrl_pipe, proto)[0]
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
                            c2 = (
                                _list_active_mps_clients(ctrl, ctrl_pipe, proto)[0]
                                if (ctrl and os.path.isdir(ctrl_pipe))
                                else set()
                            )
                            if (
                                _prune_and_count_leases(os.path.join(root, "leases")) == 0
                                and not c2
                            ):
                                _stop_persistent_mps_locked(root, ctrl)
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
    with TemporaryDirectory(prefix=_MPS_DIR_PREFIX, dir=base, ignore_cleanup_errors=True) as root:
        with suppress(OSError):
            os.chmod(root, 0o700)
            st = _read_proc_starttime(os.getpid()) or ""
            Path(root, _OWNER_FILE).write_text(f"{os.getpid()} {st}\n", encoding="utf-8")
        mps = {_PIPE_K: f"{root}/pipe", _LOG_K: f"{root}/log"}
        for d in mps.values():
            os.makedirs(d, mode=0o700, exist_ok=True)
        prev = {k: ev.get(k) for k in (_PIPE_K, _LOG_K, _CTRL_PIPE_K, _MEM_LIMIT_K)}
        ok = _run_q([ctrl, "-d"], env={**ev, **mps}) == 0
        if ok:
            end = time.monotonic() + 0.5
            while not os.listdir(mps[_PIPE_K]) and time.monotonic() < end:
                time.sleep(0.01)
            ev.update(mps)
            ev[_CTRL_PIPE_K] = mps[_PIPE_K]
            apply_mps_mem_limit(ev, pinned_mem_limit_mb)
        stopped = False

        def _stop_mps() -> None:
            nonlocal stopped
            if stopped:
                return
            stopped = True
            if ok:
                _run_q([ctrl], env={**ev, **mps}, inp=b"quit\n")
            _terminate_mps_daemons(mps[_PIPE_K], grace_s=0.5)

        atexit.register(_stop_mps)
        prev_sig = signal.getsignal(signal.SIGTERM)
        with suppress(ValueError, OSError):
            signal.signal(signal.SIGTERM, lambda s, _f: (_ for _ in ()).throw(SystemExit(128 + s)))
        try:
            yield
        finally:
            with suppress(ValueError, OSError):
                signal.signal(signal.SIGTERM, prev_sig)
            atexit.unregister(_stop_mps)
            _stop_mps()
            for k, old_v in prev.items():
                ev.pop(k, None) if old_v is None else ev.__setitem__(k, old_v)


@contextmanager
def mps_session(
    *, pinned_mem_limit_mb: float | None = None, ephemeral: bool | None = None
) -> Iterator[None]:
    """Attach caller env to persistent private Hydra3 MPS v3/v2 (or ephemeral if requested)."""
    ev = os.environ
    ctrl = shutil.which("nvidia-cuda-mps-control")
    apply_fast_cuda_env(ev)
    if (
        not ctrl
        or ev.get("HYDRA3_NO_MPS") == "1"
        or ev.get(_PIPE_K)
        or ev.get("CUDA_VISIBLE_DEVICES") == ""
    ):
        yield
        return
    reap_leaked_mps_servers()
    use_eph = (
        ephemeral
        if ephemeral is not None
        else (ev.get("HYDRA3_MPS_EPHEMERAL") == "1" or ev.get("HYDRA3_MPS_PERSIST") == "0")
    )
    if use_eph:
        with _ephemeral_mps_session(ctrl, pinned_mem_limit_mb=pinned_mem_limit_mb):
            yield
        return

    root = get_persistent_mps_root()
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
            other_leases = _prune_and_count_leases(leases_dir)
            st = _read_state(root)
            cp = str(st.get("ctrl_pipe_dir") or os.path.join(root, "pipe"))
            cli_p, proto = str(st.get("client_pipe_dir") or cp), int(str(st.get("protocol", 2)))
            if st and _mps_is_healthy(ctrl, cp, cli_p, proto):
                state = st
            elif other_leases == 0:
                _stop_persistent_mps_locked(root, ctrl)
                state = _start_persistent_mps_locked(root, ctrl)
            else:
                end = time.monotonic() + 3.0
                while time.monotonic() < end:
                    if st and _mps_is_healthy(ctrl, cp, cli_p, proto):
                        state = st
                        break
                    time.sleep(0.1)
            if state is not None:
                pid_st = _read_proc_starttime(os.getpid()) or "0"
                lease_path = os.path.join(
                    leases_dir, f"{os.getpid()}_{pid_st}_{next(_LEASE_SEQ)}.lease"
                )
                Path(lease_path).write_text(f"{os.getpid()} {pid_st}\n", encoding="utf-8")
        finally:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)

    if state is None:
        yield
        return

    _spawn_idle_reaper(root, ttl_s)
    prev = {k: ev.get(k) for k in (_PIPE_K, _LOG_K, _CTRL_PIPE_K, _PROTO_K, _MEM_LIMIT_K)}
    ev[_PIPE_K] = str(state["client_pipe_dir"])
    ev[_LOG_K] = str(state["log_dir"])
    ev[_CTRL_PIPE_K] = str(state["ctrl_pipe_dir"])
    ev[_PROTO_K] = str(state["protocol"])
    apply_mps_mem_limit(ev, pinned_mem_limit_mb)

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
        with suppress(ValueError, OSError):
            signal.signal(signal.SIGTERM, prev_sig)
        atexit.unregister(_release_lease)
        _release_lease()
        for k, old_v in prev.items():
            ev.pop(k, None) if old_v is None else ev.__setitem__(k, old_v)


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "--reaper":
        raise SystemExit(_run_idle_reaper(sys.argv[2], float(sys.argv[3])))
    if len(sys.argv) >= 2 and sys.argv[1] == "--reap-leaked":
        print(f"reaped={reap_leaked_mps_servers()}")
        raise SystemExit(0)
