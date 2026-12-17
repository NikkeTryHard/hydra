"""Persistent zero-leak CUDA MPS v3/v2 session manager and fast CUDA runtime defaults."""

from __future__ import annotations

import atexit
import csv
import ctypes as ct
import fcntl
import hashlib
import io
import itertools
import json
import math
import os
import re
import shutil
import signal
import sys
import tempfile
import threading
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, suppress
from pathlib import Path
from subprocess import DEVNULL, PIPE, Popen, SubprocessError, run
from tempfile import TemporaryDirectory
from types import FrameType
from typing import Any

DEFAULT_CUDA_CACHE_MAXSIZE = "4294967296"
DEFAULT_CUBLASLT_HEURISTICS_CACHE_CAPACITY = "1024"
DEFAULT_MPS_IDLE_TTL_S = 900.0

_PIPE_K = "CUDA_MPS_PIPE_DIRECTORY"
_LOG_K = "CUDA_MPS_LOG_DIRECTORY"
_PROTO_K = "CUDA_MPS_PROTOCOL_VERSION"
_CTRL_PIPE_K = "HYDRA3_MPS_CONTROL_PIPE_DIRECTORY"
_MEM_LIMIT_K = "CUDA_MPS_PINNED_DEVICE_MEM_LIMIT"
_ORIG_CVD_K = "HYDRA3_MPS_ORIG_CUDA_VISIBLE_DEVICES"
_TARGET_DEVICES_K = "HYDRA3_MPS_TARGET_DEVICES"
_MPS_STRIP_KEYS = (
    _PIPE_K,
    _LOG_K,
    _PROTO_K,
    _CTRL_PIPE_K,
    "CUDA_MPS_CONTROL_PIPE_DIRECTORY",
    _MEM_LIMIT_K,
    "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE",
    "CUDA_MPS_ENABLE_PER_CTX_DEVICE_MULTIPROCESSOR_PARTITIONING",
    "CUDA_MPS_CLIENT_PRIORITY",
    _TARGET_DEVICES_K,
)
_GPU_LINE_RE = re.compile(r"^GPU\s+(\d+)\s*:.*?\(UUID:\s*([^\s)]+)\)")
_ANY_UUID_RE = re.compile(r"\(UUID:\s*((?:GPU|MIG)-[^\s)]+)\)")
_OWNER_FILE = "owner.pid"
_MPS_DIR_PREFIX = "hydra3-mps-"
_SERVER_NAME = "hydra3"
_MPS_UNIT = "hydra3-mps.service"
_REAPER_UNIT = "hydra3-mps-reaper.service"
_PROTECTED_PIPES = frozenset({"/tmp/nvidia-mps", "/run/nvidia-mps", "/var/run/nvidia-mps"})
_BARE_UUID_PREFIXES = frozenset({"GPU-", "MIG-", "MIG-GPU-"})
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


@contextmanager
def defer_termination_signals() -> Iterator[None]:
    """Process-wide deferral for `SIGINT`/`SIGTERM` on the main thread during critical teardown.

    Unlike `pthread_sigmask` (which only masks the calling thread and can be bypassed in
    multi-threaded processes when the OS delivers a signal to a background thread), installing
    a process-wide Python signal handler guarantees teardown finishes uninterrupted before
    replaying any deferred signal through the previously installed handler.
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    deferred: list[tuple[int, FrameType | None]] = []
    prev_handlers: dict[int, Any] = {}

    def _record(sig: int, frame: FrameType | None) -> None:
        deferred.append((sig, frame))

    for sig in (signal.SIGINT, signal.SIGTERM):
        with suppress(ValueError, OSError):
            prev_handlers[sig] = signal.signal(sig, _record)
    try:
        yield
    finally:
        for sig, prev in prev_handlers.items():
            with suppress(ValueError, OSError):
                signal.signal(sig, prev)
        seen: set[int] = set()
        for sig, frame in deferred:
            if sig in seen:
                continue
            seen.add(sig)
            prev = prev_handlers.get(sig)
            if callable(prev):
                prev(sig, frame)
            elif prev == signal.SIG_DFL:
                os.kill(os.getpid(), sig)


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


def strip_mps_env(env: dict[str, str] | os._Environ[str]) -> None:
    """Clear all MPS v2/v3 env vars from `env` and blank `CUDA_MPS_PIPE_DIRECTORY`."""
    orig_cvd = env.pop(_ORIG_CVD_K, None)
    if orig_cvd is not None:
        env.setdefault("CUDA_VISIBLE_DEVICES", orig_cvd)
    for k in _MPS_STRIP_KEYS:
        env.pop(k, None)
    for k in [k for k in env if k.startswith("CUDA_MPS_")]:
        env.pop(k, None)
    env[_PIPE_K] = ""


def active_gpu_selector(env: Mapping[str, str] | None = None) -> int | str:
    """Resolve `CUDA_VISIBLE_DEVICES` to first GPU UUID (`str`) or physical index (`int`), else `0`."""
    src = os.environ if env is None else env
    raw = src.get("CUDA_VISIBLE_DEVICES")
    if raw is None:
        raw = src.get(_TARGET_DEVICES_K) or src.get(_ORIG_CVD_K) or ""
    tok = raw.split(",", 1)[0].strip()
    if tok.isascii() and tok.isdigit():
        return int(tok)
    if tok.startswith(("GPU-", "MIG-")) and tok not in _BARE_UUID_PREFIXES:
        _, all_uuids = _enumerate_gpu_uuids()
        if tok in all_uuids:
            return tok
        matches = [u for u in all_uuids if u.startswith(tok)]
        if len(matches) == 1:
            return matches[0]
        return tok
    return 0


def _parse_nvidia_smi_l(text: str) -> tuple[dict[int, str], list[str]]:
    by_idx: dict[int, str] = {}
    all_uuids: list[str] = []
    for line in text.splitlines():
        if m := _GPU_LINE_RE.match(line.strip()):
            by_idx[int(m.group(1))] = m.group(2)
        for u in _ANY_UUID_RE.findall(line):
            if u not in all_uuids:
                all_uuids.append(u)
    return by_idx, all_uuids


def _enumerate_gpu_uuids() -> tuple[dict[int, str], list[str]]:
    clean_env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
    rc, out = _run_out(["nvidia-smi", "-L"], env=clean_env, timeout=5.0)
    if rc == 0 and out.strip():
        by_idx, all_uuids = _parse_nvidia_smi_l(out)
        if by_idx or all_uuids:
            return by_idx, all_uuids
    by_idx, all_uuids = {}, []
    with suppress(OSError, AttributeError):
        lib = ct.CDLL("libnvidia-ml.so.1")
        lib.nvmlInit_v2.restype = lib.nvmlShutdown.restype = ct.c_int
        lib.nvmlDeviceGetCount_v2.argtypes = [ct.POINTER(ct.c_uint)]
        lib.nvmlDeviceGetCount_v2.restype = ct.c_int
        lib.nvmlDeviceGetHandleByIndex_v2.argtypes = [ct.c_uint, ct.POINTER(ct.c_void_p)]
        lib.nvmlDeviceGetHandleByIndex_v2.restype = ct.c_int
        lib.nvmlDeviceGetUUID.argtypes = [ct.c_void_p, ct.c_char_p, ct.c_uint]
        lib.nvmlDeviceGetUUID.restype = ct.c_int
        if lib.nvmlInit_v2() == 0:
            try:
                cnt = ct.c_uint(0)
                if lib.nvmlDeviceGetCount_v2(ct.byref(cnt)) == 0:
                    for i in range(int(cnt.value)):
                        dev = ct.c_void_p()
                        if lib.nvmlDeviceGetHandleByIndex_v2(i, ct.byref(dev)) != 0:
                            continue
                        buf = ct.create_string_buffer(96)
                        if lib.nvmlDeviceGetUUID(dev, buf, len(buf)) == 0:
                            u = buf.value.decode("utf-8", errors="replace").strip()
                            if u:
                                by_idx[i] = u
                                if u not in all_uuids:
                                    all_uuids.append(u)
            finally:
                lib.nvmlShutdown()
    return by_idx, all_uuids


def _parse_cvd(raw: str | None) -> tuple[bool, list[str], list[str]]:
    """Parse `CUDA_VISIBLE_DEVICES` per CUDA spec: halt at the first invalid/out-of-range/ambiguous token.

    Returns `(is_restricted, valid_tokens, resolved_uuids)`.
    """
    if raw is None:
        return False, [], []
    if not raw.strip():
        return True, [], []
    enumerated = False
    by_idx: dict[int, str] = {}
    all_uuids: list[str] = []
    valid_toks: list[str] = []
    resolved: list[str] = []
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            break
        is_idx = tok.isascii() and tok.isdigit()
        is_uuid = tok.startswith(("GPU-", "MIG-")) and tok not in _BARE_UUID_PREFIXES
        if not (is_idx or is_uuid):
            break
        if not enumerated:
            by_idx, all_uuids = _enumerate_gpu_uuids()
            enumerated = True
        if by_idx or all_uuids:
            val: str | None = None
            if is_idx:
                val = by_idx.get(int(tok))
            elif tok in all_uuids:
                val = tok
            else:
                matches = [u for u in all_uuids if u.startswith(tok)]
                if len(matches) == 1:
                    val = matches[0]
            if val is None:
                break
            valid_toks.append(tok)
            if val not in resolved:
                resolved.append(val)
        else:
            valid_toks.append(tok)
    return True, valid_toks, resolved


def _cvd_hides_all_gpus(cvd: str | None) -> bool:
    is_restricted, valid_toks, _ = _parse_cvd(cvd)
    return is_restricted and not valid_toks


def _resolve_cvd_uuids(cvd: str) -> list[str]:
    return _parse_cvd(cvd)[2]


def _resolve_target_gpus(env: Mapping[str, str]) -> tuple[str, str, list[str], str]:
    """Return `(scope_tag, norm_cvd, resolved_uuids, daemon_cvd)` for caller's GPU selection."""
    is_restricted, valid_toks, resolved_uuids = _parse_cvd(env.get("CUDA_VISIBLE_DEVICES"))
    if not is_restricted or not valid_toks:
        return "", "", [], ""
    norm_cvd = ",".join(valid_toks)
    daemon_cvd = ",".join(resolved_uuids) if resolved_uuids else norm_cvd
    scope_tag = f"gpu-{hashlib.sha256(daemon_cvd.encode('utf-8')).hexdigest()[:12]}"
    return scope_tag, norm_cvd, resolved_uuids, daemon_cvd


def _default_units_for_root(root: str) -> tuple[str, str]:
    norm = os.path.normpath(root)
    if os.path.basename(os.path.dirname(norm)) == "scopes" and (tag := os.path.basename(norm)):
        return f"hydra3-mps-{tag}.service", f"hydra3-mps-reaper-{tag}.service"
    return _MPS_UNIT, _REAPER_UNIT


def _is_protected_mps_pipe(pipe_dir: str) -> bool:
    if not pipe_dir or not pipe_dir.strip():
        return True
    norm, real = os.path.normpath(pipe_dir), os.path.realpath(pipe_dir)
    prot = {os.path.normpath(p) for p in _PROTECTED_PIPES} | {
        os.path.realpath(p) for p in _PROTECTED_PIPES
    }
    return norm in prot or real in prot


def get_persistent_mps_root(gpu_scope: str = "") -> str:
    """Return private persistent MPS dir (`$XDG_RUNTIME_DIR/hydra3-mps` or `~/tmp/hydra3-mps`)."""
    xdg = os.environ.get("XDG_RUNTIME_DIR", "").strip()
    if xdg and os.path.isdir(xdg) and os.access(xdg, os.W_OK | os.X_OK):
        cand = os.path.join(xdg, "hydra3-mps")
    else:
        cand = os.path.join(os.path.expanduser("~/tmp"), "hydra3-mps")
    if _is_protected_mps_pipe(cand):
        cand = os.path.join(os.path.expanduser("~/tmp"), f"hydra3-mps-uid{os.getuid()}")
    if gpu_scope:
        return os.path.join(cand, "scopes", gpu_scope)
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
    fields = _read_proc_stat_fields(pid)
    if fields:
        if fields[0] in {"Z", "X", "x"}:
            return False
        return not (expected_starttime and len(fields) > 19 and fields[19] != expected_starttime)
    with suppress(OSError):
        for ln in Path(f"/proc/{pid}/status").read_text("utf-8", "replace").splitlines():
            if ln.startswith("State:"):
                st_tok = ln.split(":", 1)[1].strip()
                if st_tok.startswith(("Z", "X", "x")):
                    return False
                break
    return not (os.path.isdir("/proc") and not os.path.exists(f"/proc/{pid}"))


def _proc_age_lt(pid: int, now: float, max_age_s: float) -> bool:
    with suppress(OSError):
        return (now - os.stat(f"/proc/{pid}").st_mtime) < max_age_s
    return False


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
    persist_root = os.path.realpath(get_persistent_mps_root())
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
        if real_p == persist_root or real_p.startswith(persist_root + os.sep):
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
        elif dir_gone and not is_legacy and any(_proc_age_lt(p, now, 60.0) for p in dpids):
            continue
        reaped.update(dpids)
        if dry_run:
            continue
        if os.path.isdir(raw_pipe) and ctrl:
            _run_q(
                _mps_ctrl_cmd(ctrl, 2),
                env=_mps_ctrl_env(raw_pipe, 2),
                inp=b"quit\n",
                timeout=2.0,
            )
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


def _binary_supports_mps_v3(ctrl: str) -> bool:
    if ctrl not in _V3_SUPPORT_CACHE:
        _, out = _run_out([ctrl, "--help"], timeout=5.0)
        _V3_SUPPORT_CACHE[ctrl] = "--protocol" in out
    return _V3_SUPPORT_CACHE[ctrl]


def _supports_mps_v3(ctrl: str) -> bool:
    if os.environ.get("HYDRA3_MPS_PROTOCOL", "").strip() == "2":
        return False
    return _binary_supports_mps_v3(ctrl)


def _proto_matches_requested(proto: int, ctrl: str | None = None) -> bool:
    req = os.environ.get("HYDRA3_MPS_PROTOCOL", "").strip()
    if req == "2":
        return proto == 2
    if req == "3":
        if ctrl is not None and not _supports_mps_v3(ctrl):
            return proto == 2
        return proto == 3
    return True


def _mps_ctrl_cmd(ctrl: str, proto: int = 2) -> list[str]:
    """Return `[ctrl, '-p', str(proto)]` only when MPS v3 protocol selection is supported."""
    if _binary_supports_mps_v3(ctrl):
        return [ctrl, "-p", str(proto)]
    return [ctrl]


def _mps_ctrl_env(ctrl_pipe: str, proto: int) -> dict[str, str]:
    env = dict(os.environ)
    env[_PIPE_K] = ctrl_pipe
    if proto == 3:
        env[_PROTO_K] = "3"
    else:
        # Clear any pre-exported CUDA_MPS_PROTOCOL_VERSION=3 so v2 control calls speak v2.
        env.pop(_PROTO_K, None)
    return env


def _write_text_atomic(path: str, text: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(dir=parent, prefix=".tmp_", suffix=".pid")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        with suppress(OSError):
            os.unlink(tmp)
        raise


def _infer_proto_and_unit(
    root: str, st: dict[str, object], ctrl_pipe: str, *, default_unit: str = ""
) -> tuple[int, str]:
    proto: int | None = None
    if "protocol" in st:
        with suppress(ValueError, TypeError):
            p = int(str(st["protocol"]))
            if p in (2, 3):
                proto = p
    if proto is None:
        daemons, _ = _find_pids_with_mps_pipe(ctrl_pipe)
        for dpid in daemons:
            pv = (_read_proc_env_var(dpid, _PROTO_K) or "").strip()
            if pv == "3":
                proto = 3
                break
            if pv == "2":
                proto = 2
                break
    if proto is None:
        proto = 2
    if "unit" in st:
        unit = str(st.get("unit") or "").strip()
    else:
        unit = default_unit or _default_units_for_root(root)[0]
    return proto, unit


def _state_matches_scope(
    st: dict[str, object], scope_tag: str, norm_cvd: str, resolved_uuids: list[str]
) -> bool:
    if str(st.get("gpu_scope", "")) != scope_tag:
        return False
    if resolved_uuids:
        raw_allowed = st.get("allowed_devices")
        if isinstance(raw_allowed, list) and [str(x) for x in raw_allowed] != resolved_uuids:
            return False
    elif norm_cvd and str(st.get("cuda_visible_devices", "")) != norm_cvd:
        return False
    return True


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
                return cp, _infer_proto_and_unit(anc, st, cp)[0]
    if os.environ.get(_PROTO_K, "").strip() == "3":
        ctrl = shutil.which("nvidia-cuda-mps-control")
        if ctrl and _binary_supports_mps_v3(ctrl):
            return norm, 3
    return norm, 2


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
    if proto == 3 and _binary_supports_mps_v3(ctrl):
        env3 = _mps_ctrl_env(ctrl_pipe, 3)
        rc, out = _run_out([ctrl, "-p", "3", "client", "list", "--all", "--format=csv"], env=env3)
        if rc == 0:
            return _parse_v3_client_pids(out), []
    env2 = _mps_ctrl_env(ctrl_pipe, 2)
    cmd2 = _mps_ctrl_cmd(ctrl, 2)
    _, srv_out = _run_out(cmd2, env=env2, inp=b"get_server_list\n")
    srvs = [int(ln.strip()) for ln in srv_out.splitlines() if ln.strip().isdigit()]
    clients: set[int] = set()
    for spid in srvs:
        _, cli_out = _run_out(cmd2, env=env2, inp=f"get_client_list {spid}\n".encode())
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
    if proto == 3 and not srvs and _binary_supports_mps_v3(ctrl):
        env3 = _mps_ctrl_env(ctrl_pipe, 3)
        for pid in matched:
            if _run_q([ctrl, "-p", "3", "client", "terminate", str(pid)], env=env3) == 0:
                terminated.append(pid)
    else:
        env2 = _mps_ctrl_env(ctrl_pipe, 2)
        cmd2 = _mps_ctrl_cmd(ctrl, 2)
        for spid in srvs:
            for pid in matched:
                if (
                    _run_q(cmd2, env=env2, inp=f"terminate_client {spid} {pid}\n".encode()) == 0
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
    ctrl: str,
    ctrl_pipe: str,
    log_dir: str,
    proto: int,
    *,
    use_systemd: bool,
    daemon_cvd: str = "",
    unit_name: str = _MPS_UNIT,
) -> tuple[bool, str]:
    base_env: dict[str, str] = {
        _PIPE_K: ctrl_pipe,
        _LOG_K: log_dir,
        "CUDA_MODULE_LOADING": os.environ.get("CUDA_MODULE_LOADING", "LAZY"),
        "CUDA_CACHE_MAXSIZE": os.environ.get("CUDA_CACHE_MAXSIZE", DEFAULT_CUDA_CACHE_MAXSIZE),
        "CUDA_NSIGHT_PERF_FORCE_DISABLE_CUDA_TRACING": "1",
    }
    if proto == 3:
        base_env[_PROTO_K] = "3"
    elif _binary_supports_mps_v3(ctrl):
        base_env[_PROTO_K] = "2"
    for k in ("PATH", "LD_LIBRARY_PATH"):
        if k in os.environ:
            base_env[k] = os.environ[k]
    if daemon_cvd:
        base_env["CUDA_VISIBLE_DEVICES"] = daemon_cvd
    cmd_base = [ctrl, "-p", "3"] if proto == 3 else _mps_ctrl_cmd(ctrl, 2)
    if use_systemd and (srun := _systemd_user_available()):
        if sctl := shutil.which("systemctl"):
            _run_q([sctl, "--user", "stop", unit_name])
            _run_q([sctl, "--user", "reset-failed", unit_name])
        eflags = [tok for k, v in base_env.items() for tok in ("-E", f"{k}={v}")]
        cmd = [
            srun,
            "--user",
            "--quiet",
            "--collect",
            f"--unit={unit_name}",
            "--slice=app.slice",
            "--service-type=simple",
            "-p",
            "KillMode=control-group",
            "-p",
            "OOMScoreAdjust=500",
            *eflags,
            "--",
            *cmd_base,
            "-f",
        ]
        if _run_q(cmd) == 0:
            return True, unit_name
    proc_env = {**os.environ, **base_env}
    if proto == 2 and not _binary_supports_mps_v3(ctrl):
        proc_env.pop(_PROTO_K, None)
    if not daemon_cvd:
        proc_env.pop("CUDA_VISIBLE_DEVICES", None)
    with suppress(OSError, SubprocessError):
        p = Popen(
            [*cmd_base, "-d"],
            env=proc_env,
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
    env = _mps_ctrl_env(ctrl_pipe, proto)
    if proto == 3:
        if not _binary_supports_mps_v3(ctrl) or not client_pipe or not os.path.isdir(client_pipe):
            return False
        rc, out = _run_out([ctrl, "-p", "3", "server", "get", _SERVER_NAME, "status"], env=env)
        val = out.strip().splitlines()[-1].split(":")[-1].strip().upper() if out.strip() else ""
        return rc == 0 and val in {"READY", "BUSY", "ACTIVE", "PENDING", "INITIALIZING"}
    cmd2 = _mps_ctrl_cmd(ctrl, 2)
    rc, out = _run_out(cmd2, env=env, inp=b"get_server_list\n")
    if rc != 0:
        return False
    for ln in out.splitlines():
        if ln.strip().isdigit():
            _, st = _run_out(cmd2, env=env, inp=f"get_server_status {ln.strip()}\n".encode())
            if "FAULT" in st.upper():
                return False
    return True


def _stop_persistent_mps_locked(root: str, ctrl: str | None, *, default_unit: str = "") -> None:
    st = _read_state(root)
    ctrl_pipe = str(st.get("ctrl_pipe_dir") or os.path.join(root, "pipe"))
    proto, unit = _infer_proto_and_unit(root, st, ctrl_pipe, default_unit=default_unit)
    if ctrl and os.path.isdir(ctrl_pipe):
        if proto == 3 and _binary_supports_mps_v3(ctrl):
            _run_q([ctrl, "-p", "3", "-q"], env=_mps_ctrl_env(ctrl_pipe, 3))
        else:
            _run_q(_mps_ctrl_cmd(ctrl, 2), env=_mps_ctrl_env(ctrl_pipe, 2), inp=b"quit\n")
    if unit and (sctl := shutil.which("systemctl")):
        _run_q([sctl, "--user", "stop", unit])
        _run_q([sctl, "--user", "reset-failed", unit])
    _terminate_mps_daemons(ctrl_pipe, grace_s=0.4)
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

    if _supports_mps_v3(ctrl):
        ok, unit = _launch_mps_daemon(
            ctrl,
            ctrl_pipe,
            log_dir,
            3,
            use_systemd=True,
            daemon_cvd=daemon_cvd,
            unit_name=mps_unit,
        )
        if ok:
            env3 = _mps_ctrl_env(ctrl_pipe, 3)
            deadline = time.monotonic() + 2.0
            ready = False
            while time.monotonic() < deadline:
                if _run_q([ctrl, "-p", "3", "server", "list"], env=env3, timeout=2.0) == 0:
                    ready = True
                    break
                time.sleep(0.03)
            if ready:
                ccmd = [ctrl, "-p", "3", "server", "create", _SERVER_NAME, f"--uid={os.getuid()}"]
                if uuids:
                    ccmd.append(f"--allowed-devices={','.join(uuids)}")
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
                            "gpu_scope": scope_tag,
                            "cuda_visible_devices": norm_cvd,
                            "allowed_devices": uuids,
                            "started_at": time.time(),
                        }
                        _write_state(root, st)
                        return st
        _stop_persistent_mps_locked(root, ctrl, default_unit=mps_unit)

    ok2, unit2 = _launch_mps_daemon(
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
        if os.listdir(ctrl_pipe) and _mps_is_healthy(ctrl, ctrl_pipe, ctrl_pipe, 2):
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
            _write_state(root, st2)
            return st2
        time.sleep(0.02)
    _stop_persistent_mps_locked(root, ctrl, default_unit=mps_unit)
    return None


def _spawn_idle_reaper(root: str, ttl_s: float) -> None:
    if ttl_s <= 0.0:
        return
    _, reaper_unit = _default_units_for_root(root)
    cmd = [sys.executable, os.path.abspath(__file__), "--reaper", root, f"{ttl_s:.1f}"]
    if srun := _systemd_user_available():
        if sctl := shutil.which("systemctl"):
            if _run_q([sctl, "--user", "is-active", "--quiet", reaper_unit], timeout=2.0) == 0:
                return
            _run_q([sctl, "--user", "reset-failed", reaper_unit], timeout=2.0)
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
                proto, _ = _infer_proto_and_unit(root, st, ctrl_pipe)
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
                            st2 = _read_state(root)
                            cp2 = str(st2.get("ctrl_pipe_dir") or os.path.join(root, "pipe"))
                            p2, _ = _infer_proto_and_unit(root, st2, cp2)
                            c2 = (
                                _list_active_mps_clients(ctrl, cp2, p2)[0]
                                if (ctrl and os.path.isdir(cp2))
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
    _, norm_cvd, _, daemon_cvd = _resolve_target_gpus(ev)
    if ev.get("CUDA_VISIBLE_DEVICES") is not None and not norm_cvd:
        yield
        return
    with TemporaryDirectory(prefix=_MPS_DIR_PREFIX, dir=base, ignore_cleanup_errors=True) as root:
        with suppress(OSError):
            os.chmod(root, 0o700)
            st = _read_proc_starttime(os.getpid()) or ""
            _write_text_atomic(os.path.join(root, _OWNER_FILE), f"{os.getpid()} {st}\n")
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
        daemon_env = {**_mps_ctrl_env(mps[_PIPE_K], 2), _LOG_K: mps[_LOG_K]}
        if daemon_cvd:
            daemon_env["CUDA_VISIBLE_DEVICES"] = daemon_cvd
        cmd2 = _mps_ctrl_cmd(ctrl, 2)
        ok = _run_q([*cmd2, "-d"], env=daemon_env) == 0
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
            apply_mps_mem_limit(ev, pinned_mem_limit_mb)
        stopped = False

        def _stop_mps() -> None:
            nonlocal stopped
            if stopped:
                return
            stopped = True
            with defer_termination_signals():
                if ok:
                    _run_q(cmd2, env=_mps_ctrl_env(mps[_PIPE_K], 2), inp=b"quit\n")
                _terminate_mps_daemons(mps[_PIPE_K], grace_s=0.5)

        atexit.register(_stop_mps)
        prev_sig = signal.getsignal(signal.SIGTERM)
        with suppress(ValueError, OSError):
            signal.signal(signal.SIGTERM, lambda s, _f: (_ for _ in ()).throw(SystemExit(128 + s)))
        try:
            yield
        finally:
            try:
                with defer_termination_signals():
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
    apply_fast_cuda_env(ev)
    if not ctrl or ev.get("HYDRA3_NO_MPS") == "1" or ev.get(_PIPE_K):
        yield
        return
    scope_tag, norm_cvd, resolved_uuids, daemon_cvd = _resolve_target_gpus(ev)
    if ev.get("CUDA_VISIBLE_DEVICES") is not None and not norm_cvd:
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

    root = get_persistent_mps_root(scope_tag)
    mps_unit, _ = _default_units_for_root(root)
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
            cli_p = str(st.get("client_pipe_dir") or cp)
            proto, _ = _infer_proto_and_unit(root, st, cp, default_unit=mps_unit)
            if (
                st
                and _proto_matches_requested(proto, ctrl)
                and _state_matches_scope(st, scope_tag, norm_cvd, resolved_uuids)
                and _mps_is_healthy(ctrl, cp, cli_p, proto)
            ):
                state = st
            elif other_leases == 0:
                _stop_persistent_mps_locked(root, ctrl, default_unit=mps_unit)
                state = _start_persistent_mps_locked(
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
                    st = _read_state(root)
                    if st and _state_matches_scope(st, scope_tag, norm_cvd, resolved_uuids):
                        cp = str(st.get("ctrl_pipe_dir") or os.path.join(root, "pipe"))
                        cli_p = str(st.get("client_pipe_dir") or cp)
                        proto, _ = _infer_proto_and_unit(root, st, cp, default_unit=mps_unit)
                        if _proto_matches_requested(proto, ctrl) and _mps_is_healthy(
                            ctrl, cp, cli_p, proto
                        ):
                            state = st
                            break
                    if _prune_and_count_leases(leases_dir) == 0:
                        _stop_persistent_mps_locked(root, ctrl, default_unit=mps_unit)
                        state = _start_persistent_mps_locked(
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
                pid_st = _read_proc_starttime(os.getpid()) or "0"
                lease_path = os.path.join(
                    leases_dir, f"{os.getpid()}_{pid_st}_{next(_LEASE_SEQ)}.lease"
                )
                _write_text_atomic(lease_path, f"{os.getpid()} {pid_st}\n")
        finally:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)

    if state is None:
        yield
        return

    _spawn_idle_reaper(root, ttl_s)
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
    elif _binary_supports_mps_v3(ctrl):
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
        try:
            with defer_termination_signals():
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
        print(f"reaped={reap_leaked_mps_servers()}")
        raise SystemExit(0)
