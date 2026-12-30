"""CUDA MPS daemon process discovery, state, protocol, and launch helpers."""

from __future__ import annotations

import json
import os
import shutil
import signal
import tempfile
import time
from contextlib import suppress
from pathlib import Path
from subprocess import DEVNULL, Popen, SubprocessError

import _mps as _pkg

from .client import (
    _CTRL_PIPE_K,
    _LOG_K,
    _MPS_DIR_PREFIX,
    _MPS_UNIT,
    _OWNER_FILE,
    _PIPE_K,
    _PROTO_K,
    DEFAULT_CUDA_CACHE_MAXSIZE,
)

_V3_SUPPORT_CACHE: dict[str, bool] = {}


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
                    _pkg._terminate_mps_daemons(pipe_dir, grace_s=0.1)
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
    persist_root = os.path.realpath(_pkg.get_persistent_mps_root())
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
        if _pkg._is_protected_mps_pipe(raw_pipe):
            continue
        norm_p, real_p = os.path.normpath(raw_pipe), os.path.realpath(raw_pipe)
        if real_p == persist_root or real_p.startswith(persist_root + os.sep):
            continue
        is_legacy, dir_gone = _pkg._is_hydra3_legacy_mps_pipe(raw_pipe), not os.path.isdir(raw_pipe)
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
            _pkg._run_q(
                _pkg._mps_ctrl_cmd(ctrl, 2),
                env=_pkg._mps_ctrl_env(raw_pipe, 2),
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
        _, out = _pkg._run_out([ctrl, "--help"], timeout=5.0)
        _V3_SUPPORT_CACHE[ctrl] = "--protocol" in out
    return _V3_SUPPORT_CACHE[ctrl]


def _supports_mps_v3(ctrl: str) -> bool:
    if os.environ.get("HYDRA3_MPS_PROTOCOL", "").strip() == "2":
        return False
    return _pkg._binary_supports_mps_v3(ctrl)


def _proto_matches_requested(proto: int, ctrl: str | None = None) -> bool:
    req = os.environ.get("HYDRA3_MPS_PROTOCOL", "").strip()
    if req == "2":
        return proto == 2
    if req == "3":
        if ctrl is not None and not _pkg._supports_mps_v3(ctrl):
            return proto == 2
        return proto == 3
    return True


def _mps_ctrl_cmd(ctrl: str, proto: int = 2) -> list[str]:
    """Return `[ctrl, '-p', str(proto)]` only when MPS v3 protocol selection is supported."""
    if _pkg._binary_supports_mps_v3(ctrl):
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
        unit = default_unit or _pkg._default_units_for_root(root)[0]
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
        if ctrl and _pkg._binary_supports_mps_v3(ctrl):
            return norm, 3
    return norm, 2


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
    elif _pkg._binary_supports_mps_v3(ctrl):
        base_env[_PROTO_K] = "2"
    for k in ("PATH", "LD_LIBRARY_PATH"):
        if k in os.environ:
            base_env[k] = os.environ[k]
    if daemon_cvd:
        base_env["CUDA_VISIBLE_DEVICES"] = daemon_cvd
    cmd_base = [ctrl, "-p", "3"] if proto == 3 else _pkg._mps_ctrl_cmd(ctrl, 2)
    if use_systemd and (srun := _pkg._systemd_user_available()):
        if sctl := shutil.which("systemctl"):
            _pkg._run_q([sctl, "--user", "stop", unit_name])
            _pkg._run_q([sctl, "--user", "reset-failed", unit_name])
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
        if _pkg._run_q(cmd) == 0:
            return True, unit_name
    proc_env = {**os.environ, **base_env}
    if proto == 2 and not _pkg._binary_supports_mps_v3(ctrl):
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
