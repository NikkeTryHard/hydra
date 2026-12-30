"""CUDA MPS client environment, GPU selection, and client termination helpers."""

from __future__ import annotations

import csv
import ctypes as ct
import hashlib
import io
import math
import os
import re
import shutil
import signal
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, suppress
from pathlib import Path
from subprocess import DEVNULL, PIPE, SubprocessError, run
from types import FrameType
from typing import Any

import _mps as _pkg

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
        _, all_uuids = _pkg._enumerate_gpu_uuids()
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
    rc, out = _pkg._run_out(["nvidia-smi", "-L"], env=clean_env, timeout=5.0)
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
            by_idx, all_uuids = _pkg._enumerate_gpu_uuids()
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
            if _pkg._read_proc_pgid(pid) == root_pid:
                found.add(pid)
    return {p for p in found if p != self_pid and not _pkg._is_mps_daemon_pid(p)}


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
    if proto == 3 and _pkg._binary_supports_mps_v3(ctrl):
        env3 = _pkg._mps_ctrl_env(ctrl_pipe, 3)
        rc, out = _pkg._run_out(
            [ctrl, "-p", "3", "client", "list", "--all", "--format=csv"], env=env3
        )
        if rc == 0:
            return _parse_v3_client_pids(out), []
    env2 = _pkg._mps_ctrl_env(ctrl_pipe, 2)
    cmd2 = _pkg._mps_ctrl_cmd(ctrl, 2)
    _, srv_out = _pkg._run_out(cmd2, env=env2, inp=b"get_server_list\n")
    srvs = [int(ln.strip()) for ln in srv_out.splitlines() if ln.strip().isdigit()]
    clients: set[int] = set()
    for spid in srvs:
        _, cli_out = _pkg._run_out(cmd2, env=env2, inp=f"get_client_list {spid}\n".encode())
        clients.update(int(ln.strip()) for ln in cli_out.splitlines() if ln.strip().isdigit())
    return clients, srvs


def mps_terminate_client_tree(root_pid: int, pipe_dir: str | None = None) -> list[int]:
    """Terminate MPS clients in `pgid == root_pid` before any `SIGKILL` (prevents MPS fault)."""
    target_pids = _collect_tree_and_pgid_pids(root_pid)
    ctrl = shutil.which("nvidia-cuda-mps-control")
    ctrl_pipe, proto = _pkg._resolve_ctrl_pipe_and_proto(pipe_dir)
    if not target_pids or not ctrl or not ctrl_pipe or not os.path.isdir(ctrl_pipe):
        return []
    active_clients, srvs = _pkg._list_active_mps_clients(ctrl, ctrl_pipe, proto)
    matched = sorted(target_pids & active_clients)
    if not matched:
        return []
    terminated: list[int] = []
    if proto == 3 and not srvs and _pkg._binary_supports_mps_v3(ctrl):
        env3 = _pkg._mps_ctrl_env(ctrl_pipe, 3)
        for pid in matched:
            if _pkg._run_q([ctrl, "-p", "3", "client", "terminate", str(pid)], env=env3) == 0:
                terminated.append(pid)
    else:
        env2 = _pkg._mps_ctrl_env(ctrl_pipe, 2)
        cmd2 = _pkg._mps_ctrl_cmd(ctrl, 2)
        for spid in srvs:
            for pid in matched:
                if (
                    _pkg._run_q(cmd2, env=env2, inp=f"terminate_client {spid} {pid}\n".encode())
                    == 0
                    and pid not in terminated
                ):
                    terminated.append(pid)
    return terminated
